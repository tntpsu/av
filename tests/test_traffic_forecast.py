"""Offline comparators, conditional forecasts and locked evaluation boundaries."""
import numpy as np
import pytest

from training.traffic_audit import audit, load_development, read
from training.traffic_dataset import build, features, PAST
from training.traffic_evaluate import challenge, freeze, verify_freeze
from training.traffic_forest import fit, leaves, load, predict, projected_classes, save
from training.traffic_math import comparisons, straight_line
from training.traffic_scenarios import draw, MODES, simulate, START
from training.traffic_scores import paired_difference, summary, padding
from training.traffic_train import train, verified, write


@pytest.fixture(scope='module')
def small(tmp_path_factory):
    d = tmp_path_factory.mktemp('traffic-fixture')
    root = d/'data'
    build(root, seed=500, worlds=4)
    proof = d/'proof.json'
    write(proof, audit(root))
    return root, proof


def window():
    s = draw('train', 'parallel', 9, 2)
    return features(np.stack([simulate(s, m)[START+PAST] for m in MODES]))


def test_matched_start_cannot_reveal_hidden_response():
    x = window()
    assert np.array_equal(x[1], x[3])
    result = comparisons(x)
    for q, p in result.values():
        assert np.array_equal(q[1], q[3]) and np.array_equal(p[1], p[3])
        assert np.allclose(p.sum(axis=-1), 1.)
        assert np.all(np.diff(q, axis=1) >= 0.)
    branch = result['response'][0]
    assert np.all(branch[0, 0] == branch[0, -1])
    assert branch[1, 0, 2, 0] < branch[1, 2, 2, 0]
    assert np.allclose(result['idm'][0][0], result['idm'][0][1])


def test_constant_speed_and_coincident_crossing():
    x = window().astype(float)
    x[:, -1, :3] = [8., -3., 10.]
    result = comparisons(x)
    assert np.allclose(straight_line(x)[0], [[10., 10., -1.], [30., 10., 3.], [50., 10., 7.]])
    assert np.array_equal(result['constant'][1][0].argmax(axis=1), [0, 3, 3])
    assert np.array_equal(projected_classes(-4., np.array([[-3., .1, -2.], [-8., -5., -2.]])),
                          [[1, 3, 3], [2, 1, 0]])


@pytest.mark.parametrize('bad', ['shape', 'speed', 'identity', 'gap', 'signal', 'finite'])
def test_reject_unsupported_history(bad):
    x = window()
    if bad == 'shape':
        x = x[:, :-1]
    elif bad == 'speed':
        x[0, 0, 0] = -1
    elif bad == 'identity':
        x[1, 5, 8] *= -1
    elif bad == 'gap':
        x[0, 0, 3] = 3.
    elif bad == 'signal':
        x[0, 1, 7] = .5
    else:
        x[1, 6, 2] = np.nan
    with pytest.raises(ValueError):
        comparisons(x)
    with pytest.raises(ValueError):
        predict({}, x)


def test_empirical_distribution_keeps_identical_histories_with_opposite_outcomes(tmp_path):
    x = np.repeat(window()[1:2], 12, axis=0)
    y = straight_line(x)
    y[:6, :, 0] -= 1.
    y[6:, :, 0] += 1.
    k = np.ones((len(y), 3), dtype=np.uint8)
    model = fit(x, y, k, trees=3, leaf=2)
    q, p = predict(model, x[:2])
    assert np.allclose(q[:, 2, :, 0]-q[:, 0, :, 0], 2.)
    assert np.allclose(p.sum(-1), 1.)
    save(tmp_path/'checkpoint.npz', model)
    restored = load(tmp_path/'checkpoint.npz')
    assert all(np.array_equal(a, b) for a, b in zip((q, p), predict(restored, x[:2]), strict=True))
    with pytest.raises(FileExistsError):
        save(tmp_path/'checkpoint.npz', model)


def test_checkpoint_tree_traversal_matches_training_backend(small, monkeypatch):
    from sklearn.ensemble import ExtraTreesRegressor
    from training.traffic_forest import features as transform
    x, y, c = load_development(*small)
    original = ExtraTreesRegressor.fit
    fitted = []
    def record(self, *args, **kwargs):
        fitted.append(self)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(ExtraTreesRegressor, 'fit', record)
    model = fit(x, y, c, trees=5, leaf=3)
    z = transform(x)
    assert np.array_equal(leaves(model, z)-model['roots'], fitted[0].apply(z))
    xx = x[:8].copy()
    xx[:, :, 8] *= -1.
    assert np.array_equal(predict(model, x[:8])[0], predict(model, xx)[0])


def test_bad_labels_cannot_fit(small):
    x, y, c = load_development(*small)
    with pytest.raises(ValueError):
        fit(x, y[:-1], c)
    c[0, 2] = 4
    with pytest.raises(ValueError):
        fit(x, y, c)


def test_interval_widening_does_not_change_points_and_counts_rear_misses():
    x = window().astype(float)
    x[:, -1, :3] = [8., -5., 10.]
    values = comparisons(x)
    q, p = values['constant']
    y = q[:, 1].copy()
    y[:, :, 0] += 2
    with pytest.raises(ValueError, match='All comparators'):
        padding(values, y)
    # Identical sample forecasts isolate the margin and scoring arithmetic.
    margin = padding(dict(values, learned=(q, p)), y)['constant']
    assert margin == [2., 2., 2.]
    row = summary(x, y, np.full((len(x), 3), 3), (q, p), np.asarray(margin))
    assert row['rear_crossings'] == [4, 4, 4]
    assert row['rear_misses'] == [4, 0, 0]
    assert row['displacement_mae_m'] == [2., 2., 2.]
    assert row['widened']['coverage'] == [1., 1., 1.]
    assert row['raw']['coverage'] == [0., 0., 0.]
    assert row['raw']['interval_score_m'] == [40., 40., 40.]


def test_resampling_is_by_whole_world():
    a = np.zeros((64, 3, 3, 3))
    b = np.ones_like(a)
    y = a[:, 0]
    result = paired_difference(a, b, y, 2, repeats=16)
    assert result['worlds'] == 4 and result['ci95_m'] == [[-1., -1.]]*3
    with pytest.raises(ValueError):
        paired_difference(a[:-1], b[:-1], y[:-1], 2)


def test_frozen_evaluation_requires_verified_evidence_and_is_write_once(small, tmp_path):
    root, proof = small
    out = tmp_path/'model'
    receipt = train(root, proof, out)
    assert receipt['fit_split'] == 'train' and not receipt['command_authority']
    with pytest.raises(ValueError):
        load_development(root, proof, 'test')
    digest = freeze(root, proof, out)
    with pytest.raises(ValueError, match='digest'):
        challenge(root, proof, out, 'a'*64)
    assert not (out/'test').exists()
    scores = challenge(root, proof, out, digest)
    assert scores['scopes']['all']['learned']['n'] == 128
    assert read(out/'test/completed.json')['qualification_credit'] is False
    with pytest.raises(FileExistsError):
        challenge(root, proof, out, digest)
    with (out/'forest.npz').open('ab') as f:
        f.write(b'drift')
    with pytest.raises(ValueError, match='changed'):
        verify_freeze(root, proof, out, digest)
    with pytest.raises(ValueError, match='changed'):
        verified(root, proof, out)
