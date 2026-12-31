"""Offline distributional forecast from causal traffic histories, with numeric-only checkpoints."""
from pathlib import Path

import numpy as np

from training.traffic_dataset import BAND_M, CLASSES, HORIZONS
from training.traffic_math import checked, straight_line


def features(history):
    """Ego-relative state plus changes in the observed two seconds, with left/right symmetry."""
    h = checked(history)
    last = h[:, -1]
    ego, gap, v, front, leader, rear, follower, lit, _ = last.T
    closing = v-ego
    x = [ego, gap, v, front, leader, rear, follower, lit, closing, v-leader,
         follower-v, np.abs(gap), (front-4.43)/np.maximum(v, .5),
         h[:, :, 7].mean(axis=1), np.count_nonzero(np.diff(h[:, :, 7]), axis=1)]
    for t in HORIZONS:
        x.append(gap+t*closing)
    for steps in (1, 3, 6, 10, 20):
        delta = (last-h[:, -1-steps])*(10./steps)
        x.extend([delta[:, k] for k in (0, 2, 4, 6, 7)])
    return np.ascontiguousarray(np.column_stack(x), dtype='<f4')


def fit(x, y, codes, *, trees=64, leaf=6, seed=20261231):
    """Learn the joint distribution of departures from constant velocity.

    Each leaf keeps its training examples. Averaging leaf distributions gives
    equal mass to each tree without averaging away opposite driver reactions.
    """
    from sklearn.ensemble import ExtraTreesRegressor

    z = features(x)
    if (y.shape != (len(z), len(HORIZONS), 3) or codes.shape != y.shape[:2]
            or not np.all(np.isfinite(y)) or codes.dtype.kind not in 'iu'
            or np.any(codes < 0) or np.any(codes >= len(CLASSES))):
        raise ValueError('Expected aligned, finite motion and separation outcomes')
    residual = y-straight_line(x)
    values = residual.reshape(len(z), -1)
    encoded = np.eye(len(CLASSES))[codes].reshape(len(z), -1)
    # Use training targets only for split selection, never for input features.
    target = np.column_stack((values/np.maximum(values.std(axis=0), .02), encoded))
    estimator = ExtraTreesRegressor(n_estimators=trees, max_features=.8, max_depth=20,
                                    min_samples_leaf=leaf, n_jobs=1, random_state=seed)
    estimator.fit(z, target)
    arrays = dict(residual=residual)
    roots, nodes, cuts, tables = [], [], [], []
    base = 0
    for j, tree in enumerate(estimator.estimators_):
        t = tree.tree_
        ids = tree.apply(z)
        order = np.argsort(ids, kind='stable')
        sizes = np.bincount(ids, minlength=t.node_count)
        begin = np.cumsum(sizes)-sizes+j*len(z)
        nodes.append(np.column_stack((t.feature, t.children_left+base, t.children_right+base, begin, sizes)))
        cuts.append(t.threshold)
        tables.append(order)
        roots.append(base)
        base += t.node_count
    arrays.update(roots=np.asarray(roots, dtype='<i4'), nodes=np.vstack(nodes).astype('<i4'),
                  cuts=np.concatenate(cuts), members=np.concatenate(tables).astype('<i4'))
    return arrays


def leaves(model, z):
    node = model['nodes']
    idx = np.tile(model['roots'], (len(z), 1))
    for _ in range(21):
        row, col = np.nonzero(node[idx, 4] == 0)
        if not len(row):
            return idx
        ii = idx[row, col]
        right = z[row, node[ii, 0]] > model['cuts'][ii]
        idx[row, col] = node[ii, np.where(right, 2, 1)]
    raise ValueError('Invalid tree depth or checkpoint')


def projected_classes(initial, gaps):
    """Apply learned motion to the present position before counting gap outcomes.

    Only the three forecast endpoints are available at inference. Keep a crossing
    latched at later horizons, even when the actor has moved back again.
    """
    changed = abs(gaps)-abs(initial)
    crossed = np.maximum.accumulate(np.sign(gaps) != np.sign(initial), axis=1)
    return np.select((crossed, changed < -BAND_M, changed > BAND_M), (3, 0, 2), default=1)


def distribution(model, starts, sizes, gap, baseline):
    # Combine duplicate leaf members so one training row has a single weight.
    offset = np.cumsum(sizes)-sizes
    idx = np.arange(sizes.sum()) + np.repeat(starts-offset, sizes)
    ids, inverse = np.unique(model['members'][idx], return_inverse=True)
    weight = np.bincount(inverse, weights=np.repeat(1./sizes, sizes))/len(sizes)
    r = model['residual'][ids]
    order = np.argsort(r, axis=0)
    mass = np.cumsum(weight[order], axis=0)
    # Use a stable empirical inverse CDF. Ties at an exact half choose the lower median.
    indices = np.stack([(mass < q-1e-12).sum(axis=0) for q in (.05, .50, .95)])
    quantiles = np.take_along_axis(r, np.take_along_axis(order, indices, axis=0), axis=0)
    classes = projected_classes(gap, baseline[None, :, 2]+r[:, :, 2])
    probabilities = np.stack([np.bincount(a, weights=weight, minlength=len(CLASSES)) for a in classes.T])
    return quantiles, probabilities


def predict(model, x):
    """Marginal 5th/50th/95th percentiles and empirical four-way probabilities."""
    z = features(x)
    distinct, rows, index = np.unique(z, axis=0, return_index=True, return_inverse=True)
    base = straight_line(x)
    lookup = model['nodes'][leaves(model, distinct), 3:]
    estimates = [distribution(model, group[:, 0], group[:, 1], x[i, -1, 1], base[i])
                 for group, i in zip(lookup, rows, strict=True)]
    q, p = (np.stack(a)[index] for a in zip(*estimates))
    q += base[:, None]
    q[:, :, :, :2] = np.maximum(q[:, :, :, :2], 0.)
    return q, p


def save(path, model):
    with Path(path).open('xb') as stream:
        np.savez_compressed(stream, **model)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}
