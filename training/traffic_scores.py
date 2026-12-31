"""Paired offline motion, uncertainty and rear approach diagnostics."""
import numpy as np

from training.traffic_audit import require
from training.traffic_dataset import ANCHORS, HORIZONS
from training.traffic_scenarios import FAMILIES, MODES

PER_WORLD = len(MODES)*len(ANCHORS)
METHODS = ('constant', 'idm', 'response', 'learned')
ALPHA = .10
CROSSING = 3


def validate(v, n):
    require(set(v) == set(METHODS), 'All comparators required')
    for q, p in v.values():
        require(q.shape == (n, 3, len(HORIZONS), 3) and p.shape == (n, len(HORIZONS), 4)
                and np.all(np.isfinite(q)) and np.all(np.diff(q, axis=1) >= 0)
                and np.all(np.isfinite(p)) and np.all(p >= 0) and np.allclose(p.sum(axis=-1), 1.),
                'Invalid point, range or probability')


def padding(predictions, y):
    """Empirical validation widening, separately for each comparator and horizon.

    The original mathematical bounds are a scenario range, not 90% statistical
    intervals. Equalizing the development target permits comparing widths and
    misses. This does not calibrate or modify any driving gate.
    """
    validate(predictions, len(y))
    out = {}
    for name, (q, _) in predictions.items():
        miss = np.maximum(q[:, 0, :, 0]-y[:, :, 0], y[:, :, 0]-q[:, 2, :, 0])
        out[name] = np.maximum(0., np.quantile(miss, 1.-ALPHA, axis=0, method='higher')).tolist()
    return out


def intervals(lo, hi, y):
    below, above = np.maximum(lo-y, 0.), np.maximum(y-hi, 0.)
    return dict(coverage=np.mean((below+above) == 0., axis=0).tolist(),
                width_m=np.mean(hi-lo, axis=0).tolist(),
                interval_score_m=np.mean(hi-lo+(2/ALPHA)*(below+above), axis=0).tolist())


def summary(x, y, codes, prediction, margins):
    q, p = prediction
    err = abs(q[:, 1]-y)
    lo, hi, truth = q[:, 0, :, 0], q[:, 2, :, 0], y[:, :, 0]
    behind = x[:, -1, 1] < 0.
    closing = behind & (x[:, -1, 2] > x[:, -1, 0])
    crossed = behind[:, None] & (codes == CROSSING)
    # A reporting threshold for a forecast event, never a driving rule.
    flagged = p[:, :, CROSSING] >= .5-1e-12
    return dict(n=len(y), displacement_mae_m=err[:, :, 0].mean(0).tolist(),
                displacement_p95_m=np.quantile(err[:, :, 0], .95, axis=0).tolist(),
                speed_mae_mps=err[:, :, 1].mean(0).tolist(), gap_mae_m=err[:, :, 2].mean(0).tolist(),
                gap_brier=np.square(p-np.eye(4)[codes]).sum(-1).mean(0).tolist(),
                raw=intervals(lo, hi, truth),
                widened=intervals(np.maximum(0., lo-margins), hi+margins, truth),
                rear_windows=int(behind.sum()), rear_crossings=crossed.sum(0).tolist(),
                rear_misses=(crossed & ~flagged).sum(0).tolist(),
                rear_false_alarms=(behind[:, None] & ~crossed & flagged).sum(0).tolist(),
                rear_brier=(np.square(p[behind, :, CROSSING]-crossed[behind]).mean(0).tolist()
                            if behind.any() else None),
                rear_closing_windows=int(closing.sum()),
                rear_upper_misses=(closing[:, None] & (truth > hi+margins)).sum(0).tolist())


def paired_difference(a, b, truth, n_families, *, repeats=2000):
    """Keep every overlapping window and response variant with its parent world."""
    diff = abs(a[:, 1, :, 0]-truth[:, :, 0])-abs(b[:, 1, :, 0]-truth[:, :, 0])
    if not len(diff) or len(diff) % (n_families*PER_WORLD):
        raise ValueError('Whole balanced worlds required for resampling')
    blocks = diff.reshape(n_families, -1, PER_WORLD, len(HORIZONS)).mean(2)
    rng = np.random.default_rng(20261231)
    samples = np.zeros((repeats, len(HORIZONS)))
    for group in blocks:
        ix = rng.integers(len(group), size=(repeats, len(group)))
        samples += group[ix].mean(1)/n_families
    return dict(delta_m=diff.mean(0).tolist(), ci95_m=np.quantile(samples, [.025, .975], axis=0).T.tolist(),
                worlds=len(diff)//PER_WORLD, bootstrap_draws=repeats)


def score(split, x, y, codes, values, margins):
    validate(values, len(x))
    names = FAMILIES[split]
    groups = dict(all=np.arange(len(x)))
    groups.update(zip(names, np.array_split(groups['all'], len(names)), strict=True))
    # These cuts are descriptive, not admission thresholds. Braking is retrospective.
    rear = x[:, -1, 1] < 0
    groups['fast_rear'] = np.flatnonzero(rear & (x[:, -1, 2]-x[:, -1, 0] > 3.))
    groups['braking'] = np.flatnonzero(y[:, 1, 1] < x[:, -1, 2]-2.)
    groups['signal_onset'] = np.flatnonzero((x[:, -1, 7] == 1.) & (x[:, :-1, 7].sum(1) == 0))
    tables = {}
    for group, idx in groups.items():
        tables[group] = {name: summary(x[idx], y[idx], codes[idx], (q[idx], p[idx]), np.array(margins[name]))
                         for name, (q, p) in values.items()} if len(idx) else None
    comparison = {name: paired_difference(values['learned'][0], values[name][0], y, len(names))
                  for name in METHODS if name != 'learned'}
    return dict(split=split, horizons_s=HORIZONS, scopes=tables, learned_minus_reference=comparison,
                calibration='validation expansion for 90% marginal displacement coverage',
                metric='displacement MAE in meters at each horizon', lower_is_better=True)
