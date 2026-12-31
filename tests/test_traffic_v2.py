"""Regression coverage for the second offline study. All training here uses tiny temporary draws."""
from dataclasses import replace

import numpy as np
import pytest

from training import traffic_audit, traffic_dataset, traffic_evaluate, traffic_forest, traffic_math, traffic_train
from training import traffic_v2_audit as audit, traffic_v2_data as data, traffic_v2_evaluate as evaluate
from training import traffic_v2_report as report, traffic_v2_train as train
from training.traffic_audit import read
from training.traffic_dataset import PAST, features, validate_paths
from training.traffic_scenarios import MODES, START
from training.traffic_train import write
from training.traffic_v2_scenarios import FAMILIES, draw, simulate


@pytest.mark.parametrize("split,name", [(s, f) for s, names in FAMILIES.items() for f in names])
def test_paired_v2_paths(split, name):
    s = draw(split, name, 41, 0)
    assert s == draw(split, name, 41, 0)
    assert s.group != draw(split, name, 42, 0).group
    paths = np.stack([simulate(s, mode) for mode in MODES])
    validate_paths(paths, s)
    x = features(paths[:, START+PAST])
    assert np.array_equal(x[1], x[2]) and np.array_equal(x[1], x[3])
    assert np.count_nonzero(x[0] != x[1]) == 1
    with pytest.raises(ValueError, match="different split"):
        draw("train" if split != "train" else "test", name, 41, 0)


def test_new_events_are_distinct_and_future_cannot_leak():
    s = draw("test", "harder_repeat", 101, 1)
    assert s.lead_events[2][2] < s.lead_events[0][2] < 0 < s.lead_events[1][2]
    x = simulate(s, "hold")
    control = simulate(replace(s, lead_events=()), "hold")
    assert np.array_equal(x[:START+1], control[:START+1])
    assert not np.array_equal(x[:, 3], control[:, 3])
    rear = draw("test", "rear_two_stage", 101, 1)
    assert rear.gap < 0 and len(rear.actor_events) == 2 and min(e[-1] for e in rear.actor_events) > 0
    fast = draw("test", "fast_lift_retry", 101, 1)
    assert fast.speed-fast.ego >= 4. and fast.actor_events[0][-1] < 0 < fast.actor_events[1][-1]


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    d = tmp_path_factory.mktemp("paired")
    s = train.Study(d/"prior", d/"prior.json", d/"prior_fit", d/"current", d/"current.json", d/"run")
    traffic_dataset.build(s.old_data, seed=1001, worlds=4)
    write(s.old_proof, traffic_audit.audit(s.old_data))
    old = s.old_data, s.old_proof, s.old_run
    traffic_train.train(*old)
    s = replace(s, v1_freeze=traffic_evaluate.freeze(*old))
    data.build(s.data, seed=2010, worlds=4)
    write(s.proof, audit.audit(s.data, s.old_data))
    train.train(s)
    return s


def test_prior_and_new_releases_must_be_audited(study):
    with pytest.raises(ValueError, match="development"):
        study.development("test")
    with pytest.raises(ValueError, match="digest"):
        replace(study, v1_freeze="0"*64).baseline()
    bad = study.run/"no_replay.json"
    write(bad, dict(read(study.proof), replayed_all_with_scalar_reference=False))
    with pytest.raises(ValueError, match="replay"):
        replace(study, proof=bad).development("train")
    assert read(study.run/"training.json")["counts"] == [8*64, 12*64]


def test_idm_adjustment_uses_identical_observations(study):
    x, y, _ = study.development("train")
    old, model = train.models(study)
    assert np.allclose(model["residual"][-len(x):], y-train.neutral(x))
    x = x[:16]
    ref = traffic_math.comparisons(x)
    assert np.array_equal(train.neutral(x), ref["idm"][0][:, 1])
    values = evaluate.predict(study, (old, model), x, "test")
    assert set(values) == set(evaluate.MAIN)
    for key, expected in (("v1", traffic_forest.predict(old, x)), ("v2", train.predict(model, x)),
                          ("response", ref["response"])):
        for a, b in zip(values[key], expected, strict=True):
            assert np.array_equal(a, b)
            assert np.array_equal(a[4], a[8]) and np.array_equal(a[4], a[12])
    q, p = values["v2"]
    assert np.all(np.diff(q, axis=1) >= 0) and np.all(q[..., :2] >= 0)
    assert np.allclose(p.sum(axis=-1), 1.)
    assert np.all(np.diff(p[:, :, 3], axis=1) >= -1e-12)


def test_locked_evaluation_is_single_use_and_paired(study, tmp_path):
    digest = evaluate.freeze(study)
    with pytest.raises(ValueError, match="digest"):
        evaluate.challenge(study, "0"*64)
    assert not (study.run/"test").exists()
    frozen = evaluate.verify(study, digest)
    assert set(frozen["pad_m"]) == set(evaluate.MAIN)
    assert "data_only" in read(study.run/"validation/metrics.json")["scopes"]["all"]
    result = evaluate.challenge(study, digest)
    assert result["worlds"]["all"] == 24
    assert all(result["worlds"][name] == 4 for name in FAMILIES["test"])
    assert result["qualification_credit"] is result["command_authority"] is False
    scores = result["scopes"]["all"]
    assert set(scores) == set(evaluate.MAIN)
    for name in ("response", "v1"):
        d = result["v2_minus_reference"][name]
        assert d["worlds"] == 24
        assert np.allclose(d["delta_m"], np.subtract(scores["v2"]["displacement_mae_m"],
                                                      scores[name]["displacement_mae_m"]))
    assert read(study.run/"test/completed.json")["freeze_sha256"] == digest
    with pytest.raises(FileExistsError):
        evaluate.challenge(study, digest)
    page = tmp_path/"comparison.html"
    report.render(study, digest, page)
    assert "__PAYLOAD__" not in page.read_text() and "rear_two_stage" in page.read_text()
    with pytest.raises(FileExistsError):
        report.render(study, digest, page)
    with pytest.raises(ValueError, match="digest"):
        report.render(study, "0"*64, tmp_path/"invalid.html")


def test_tamper_rejection(study, tmp_path):
    import shutil
    d = tmp_path/"changed"
    shutil.copytree(study.run, d)
    with (d/"forest.npz").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="Changed model"):
        train.models(replace(study, run=d))
    root = tmp_path/"changed_data"
    shutil.copytree(study.data, root)
    with (root/"test/history.npy").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="Changed split"):
        replace(study, data=root).development("train")
