"""Historical explanation and measured overlap cannot become new driving credit."""
from copy import deepcopy
from types import SimpleNamespace
import hashlib
import json

import h5py
import pytest

from tools.decision_diagnostics import analyze, reconstruct, summarize
from tests.test_exit_diagnostics import example
from av_stack.exit_diagnostics import describe
from tests.test_physics_clock import snapshot
from tests import test_exit_yield_runtime as yield_helpers

scene = yield_helpers.scene
inputs = yield_helpers.inputs


def test_overlap_does_not_count_duplicate_epochs_or_bridge_an_observation_gap():
    times = [10.0, 10.0, 10.05, 11.1, 11.15]
    diagnostics = []
    for t in times:
        v = example()
        v["row"]["time_s"] = t
        v["observation"] = SimpleNamespace(**vars(v["observation"]))
        v["observation"].t = t
        v["yield_plan"]["time_s"] = t
        diagnostics.append(describe(**v))
    r = summarize(times, diagnostics, max_observation_gap_s=0.2)
    assert r["proposal_gap_pass_navigation_wait_s"] == pytest.approx(0.1)
    assert r["unobserved_interval_s"] == pytest.approx(1.05)
    assert r["excess_complete_maneuver_delay_s"] is None
    assert r["earlier_closed_loop_outcome"] == "unqualified"


def test_source_epoch_disagreement_is_not_retimed():
    a = describe(**example())
    b = deepcopy(a)
    with pytest.raises(ValueError, match="source epoch"):
        summarize([10.0, 10.05], [a, b], max_observation_gap_s=0.2)


def test_reconstruction_leaves_unrecorded_future_speed_and_timers_unknown(scene):
    r, o, raw = inputs(scene)
    values = example()
    cfg = deepcopy(scene[0])
    cfg["track"] = dict(lane_change_permitted=True)
    feedback = dict(
        local_candidate_eligible=True,
        physical_lane_index=1,
        target_lane_index=1,
        road_id="main",
        mean=[450.0, 0.0, 0.0, 0.0],
    )
    d = reconstruct(
        row=values["row"],
        feedback=feedback,
        decision=values["decision"],
        time_s=10.0,
        speed=8.0,
        cfg=cfg,
        network=r.network,
        speed_context=values["speed_context"],
    )
    assert d["speed_plan"]["design_free_flow_mps"] is None
    assert d["speed_plan"]["minimum_commit_mps"] is None
    assert d["timing"]["confirmation_elapsed_s"] is None
    assert d["whole_maneuver_feasibility"] == "not_evaluated"
    assert d["reconstruction_limits"]
    feedback["local_candidate_eligible"] = False
    d = reconstruct(
        row=values["row"],
        feedback=feedback,
        decision=values["decision"],
        time_s=10.0,
        speed=8.0,
        cfg=cfg,
        network=r.network,
        speed_context=values["speed_context"],
    )
    assert d["checks"] == {} and d["outcome"] == "unavailable"


def recording(path, *, include_diagnostics=True):
    cfg = dict(
        behavior=dict(route_intent=dict(mode="exit")),
        perception=dict(lane_feedback=dict(observer=dict(max_unobserved_s=0.2))),
    )
    rows = []
    for t in [10.0, 10.05, 10.1]:
        v = example()
        v["row"]["time_s"] = t
        v["observation"] = SimpleNamespace(**vars(v["observation"]))
        v["observation"].t = t
        v["yield_plan"]["time_s"] = t
        row = v["row"]
        if include_diagnostics:
            row["decision_diagnostics"] = describe(**v)
        rows.append(json.dumps(row))
    with h5py.File(path, "w") as f:
        f["meta/runtime_config_json"] = [json.dumps(cfg)]
        f["vehicle/unity_frame_count"] = [300, 301, 302]
        f["vehicle/physics_clock_json"] = [
            snapshot("vehicle", -1, frame, t)
            for frame, t in zip([300, 301, 302], [10.0, 10.05, 10.1])
        ]
        f["control/route_intent_json"] = rows


def test_recorded_report_is_read_only_and_never_claims_full_maneuver_readiness(tmp_path):
    p = tmp_path / "recording.h5"
    recording(p)
    before = hashlib.sha256(p.read_bytes()).hexdigest()
    r = analyze(p, mode="recorded", output=tmp_path / "result")
    assert hashlib.sha256(p.read_bytes()).hexdigest() == before == r["source_sha256"]
    assert r["status"] == "OBSERVED" and r["qualifies_new_driving_behavior"] is False
    assert r["proposal_gap_pass_navigation_wait_s"] == pytest.approx(0.1)
    assert (tmp_path / "result/diagnostics.jsonl.gz").is_file()
    with pytest.raises(ValueError, match="Output must be new"):
        analyze(p, mode="recorded", output=tmp_path / "result")


def test_missing_recorded_diagnostics_cannot_silently_become_fresh_evidence(tmp_path):
    p = tmp_path / "recording.h5"
    recording(p, include_diagnostics=False)
    with pytest.raises(ValueError, match="Missing recorded diagnostics"):
        analyze(p, mode="recorded", output=tmp_path / "result")
