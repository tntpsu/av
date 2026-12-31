"""Offline traffic data integrity, causal windows and branch controls."""
from dataclasses import replace
import json

import numpy as np
import pytest

from training.traffic_audit import audit, check_arrays, load_development, separated
from training.traffic_dataset import (ANCHORS, FEATURES, HORIZONS, PAST, build, features, labels,
                                      recipe, validate_paths)
from training.traffic_scenarios import (DURATION, FAMILIES, HZ, MODES, RAW, START, draw, simulate)


def branches(s):
    return np.array([simulate(s, mode) for mode in MODES])


@pytest.mark.parametrize('split,name', [(k, f) for k, names in FAMILIES.items() for f in names])
def test_repeatable_simulation_identical_input_and_control(split, name):
    s = draw(split, name, 5, 0)
    assert draw(split, name, 5, 0) == s
    assert s.group != draw(split, name, 6, 0).group
    data = branches(s)
    validate_paths(data, s)
    assert np.array_equal(data[1], simulate(s, 'open'))
    x = features(data[:, START+PAST])
    assert x.shape == (4, 21, len(FEATURES))
    assert np.array_equal(x[1], x[2]) and np.array_equal(x[2], x[3])
    assert np.count_nonzero(x[0] != x[2]) == 1
    assert np.array_equal(data[0, :, :8], data[2, :, :8])
    assert np.all(data[:, :, 9] == -1)


def test_neither_hidden_policy_nor_future_motion_enters_features():
    s = draw('train', 'parallel', 9, 3)
    p = branches(s)
    q = branches(replace(s, bounds=replace(s.bounds, delay_s=.05, delta_mps=2.)))
    x = features(p[:, START+PAST])
    assert np.array_equal(x, features(q[:, START+PAST]))
    assert not np.array_equal(labels(q)[0], labels(p)[0])
    assert len(FEATURES) == 9
    assert all('desired' not in k and 'mode' not in k and 'seed' not in k for k in FEATURES)
    # Opposite responses to the same evidence have different measured outcomes.
    assert labels(p)[0][1, 0, -1, 2] > labels(p)[0][3, 0, -1, 2]


def test_signal_withdrawal_and_repetition_change_visible_context():
    for split, family, expected in (('train', 'signal_cancelled', [1, -1]),
                                    ('validation', 'signal_repeated', [1, -1, 1])):
        q = simulate(draw(split, family, 4, 0), 'hold')
        toggles = np.diff(q[:, 8])
        assert toggles[toggles != 0].tolist() == expected


@pytest.mark.parametrize('end,expected', [(-2., 0), (-4., 1), (-5., 1), (-6., 1), (-8., 2), (1., 3)])
def test_crossing_is_not_a_widening_gap(end, expected):
    path = np.zeros((1, DURATION*HZ+1, len(RAW)))
    path[0, :, 2] = -5.
    path[0, START+HZ:, 2] = end
    assert labels(path)[1][0, 0, 0] == expected
    path[0, START+1, 2] = .1
    assert labels(path)[1][0, 0, 0] == 3


@pytest.mark.parametrize('fault', ['leak', 'missing', 'clock', 'speed', 'control', 'identity', 'overlap'])
def test_inconsistent_motion_is_rejected(fault):
    s = draw('train', 'parallel', 3, 0)
    p = branches(s)
    if fault == 'leak':
        p[2, 1, 3] += .1
    elif fault == 'missing':
        p[1, -1, 5] = np.nan
    elif fault == 'clock':
        p = p[:, :-1]
    elif fault == 'speed':
        p[1, -1, 3] = -1
    elif fault == 'control':
        p[0, START, 8] = 1.
    elif fault == 'identity':
        p[1, -1, 9] = 1
    else:
        p[:, :, 4] = p[:, :, 2]+4.
        p[:, :, 5] = p[:, :, 3]
    with pytest.raises(ValueError):
        validate_paths(p, s)


@pytest.mark.parametrize('field', ['history', 'forecast', 'class'])
def test_wrong_source_tick_and_incorrect_labels_rejected(field):
    p = branches(draw('train', 'braking_wave', 1, 1))
    x = features(p[:, np.array(ANCHORS)[:, None]+PAST]).reshape(-1, len(PAST), len(FEATURES))
    m, k = labels(p)
    m, k = m.reshape(-1, len(HORIZONS), 3), k.reshape(-1, len(HORIZONS))
    check_arrays(p[None], x, m, k, 1)
    if field == 'history':
        x[0, -1, 2] += .1
    elif field == 'forecast':
        m[1, 0, 2] += .1
    else:
        k[2, 1] = (k[2, 1]+1) % 4
    with pytest.raises(ValueError):
        check_arrays(p[None], x, m, k, 1)


def test_split_leakage_or_invalid_recipe_rejected():
    with pytest.raises(ValueError, match='overlap'):
        separated({'old'}, {'new', 'old'}, 'history')
    with pytest.raises(ValueError):
        draw('train', 'double_brake', 1, 0)
    for seed, count in ((1, 0), (1, 6), (True, 4), (-2, 8), (1, 100000)):
        with pytest.raises(ValueError):
            recipe(seed, count)


def test_package_integrity_and_sealed_test_set(tmp_path):
    root, proof = tmp_path/'data', tmp_path/'audit.json'
    build(root, seed=42, worlds=4)
    with pytest.raises(FileExistsError):
        build(root, seed=42, worlds=4)
    report = audit(root)
    assert report['cross_split_overlaps'] == 0 and report['qualification_credit'] is False
    proof.write_text(json.dumps(report))
    x, m, k = load_development(root, proof)
    assert x.shape == (512, 21, 9) and m.shape == (512, 3, 3) and k.shape == (512, 3)
    with pytest.raises(ValueError, match='development'):
        load_development(root, proof, 'test')
    proof.write_text(json.dumps(dict(report, replayed_all_with_scalar_reference=False)))
    with pytest.raises(ValueError, match='replay'):
        load_development(root, proof)
    proof.write_text(json.dumps(report))
    with (root/'train/history.npy').open('ab') as f:
        f.write(b'changed')
    with pytest.raises(ValueError, match='changed'):
        load_development(root, proof)


def test_coverage_counts_one_set_of_matched_futures_per_world(tmp_path):
    from training.traffic_report import report
    a, b = (tmp_path/k for k in ('a', 'b'))
    build(a, seed=12, worlds=4)
    build(b, seed=12, worlds=4)
    assert (a/'manifest.json').read_bytes() == (b/'manifest.json').read_bytes()
    proof = tmp_path/'audit.json'
    proof.write_text(json.dumps(audit(a)))
    report(a, proof, tmp_path/'report')
    coverage = json.loads((tmp_path/'report/coverage.json').read_bytes())
    assert set(coverage['families']) == set(FAMILIES['train'])
    assert all(sum(counts.values()) == 512 for counts in coverage['train']['counts'])
    assert all(0 <= count <= 32 for count in coverage['train']['changed_outcomes'])
    page = (tmp_path/'report/index.html').read_text()
    assert page.count('<details ') == len(FAMILIES['train'])
    assert page.count('<svg ') == len(FAMILIES['train'])
    assert '<script' not in page and 'double_brake' not in page
