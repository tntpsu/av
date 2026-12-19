"""Recorded counterfactuals cannot use future observations or earn driving credit."""
from copy import deepcopy
import hashlib
import json

import h5py
import pytest

from tests import test_exit_yield_runtime as helpers
from tools.coupled_exit_assessment import analyze, assess_snapshot

scene = helpers.scene


def current(scene):
    r, o, b = helpers.inputs(scene)
    y = r.speed_constraint(o, b, 8.2, 12.0)
    row = r.last_intent
    row["yield_plan"] = y
    row["decision_diagnostics"] = {
        "speed_plan": dict(final_owner="exit_yield", design_free_flow_mps=12.0, current_mps=8.0)
    }
    cfg = deepcopy(r.config)
    cfg["track"] = dict(
        lane_change_permitted=True,
        connected_source_yaml=r.track_yaml_source,
        route_topology=r.network.topology.snapshot(),
    )
    feedback = dict(
        time_s=10.0,
        road_id="main",
        mean=[400.0, 0.0, 0.0, 0.0],
        covariance=[[1e-6 if i == j else 0 for j in range(4)] for i in range(4)],
        position_bound_3sigma_m=0.003,
        heading_displacement_bound_3sigma_m=0.003,
        delivery_reserve_m=0.03,
        local_candidate_eligible=True,
        physical_lane_index=1,
        target_lane_index=1,
    )
    args = dict(
        now=10.0,
        row=row,
        feedback=feedback,
        positions=b["trafficActorStationM"],
        speeds=b["trafficActorSpeedMps"],
        desired_speeds=b["trafficActorDesiredSpeedMps"],
        reactions=b["trafficActorReaction"],
        cfg=cfg,
        network=r.network,
        actor_lanes=r.yield_runtime.lanes,
        clock_verified=True,
    )
    return args, b


def test_actual_production_reference_is_conditional_and_does_not_mutate_input(scene):
    args, _ = current(scene)
    before = deepcopy({k: v for k, v in args.items() if k != "network"})
    result = assess_snapshot(**args)
    assert result["profile_result"] in ("blocked", "conditional_pass")
    assert result["counterfactual"]["selected_pair"] == ["traffic/20", "traffic/19"]
    assert result["counterfactual"]["path"]["from_lane"] == 1
    assert (
        result["whole_maneuver_feasibility"] == "not_evaluated"
        and result["command_authority"] is False
    )
    assert result["checks"]["stronger_future_longitudinal_constraints"]["status"] == "not_evaluated"
    assert before == {k: v for k, v in args.items() if k != "network"}


def test_future_scenario_speed_profiles_are_not_inputs(scene):
    args, _ = current(scene)
    original = assess_snapshot(**args)
    args["cfg"]["track"]["connected_source_yaml"] = "FUTURE PROFILE MUST NEVER BE READ HERE"
    assert assess_snapshot(**args) == original


@pytest.mark.parametrize(
    "fault", ["clock", "rear", "epoch", "covariance", "missing_actor", "clipped_cap"]
)
def test_unknown_input_never_becomes_a_passing_profile(scene, fault):
    args, _ = current(scene)
    if fault == "clock":
        args["clock_verified"] = False
    elif fault == "rear":
        args["row"]["traffic"]["rear"] = False
    elif fault == "epoch":
        args["feedback"]["time_s"] += 0.02
    elif fault == "covariance":
        args["feedback"]["covariance"][0][0] = -1
    elif fault == "missing_actor":
        args["positions"].pop()
    else:
        args["row"]["decision_diagnostics"]["speed_plan"]["final_owner"] = "acc"
    assert assess_snapshot(**args)["profile_result"] == "unavailable"


def test_no_request_or_no_proposal_remains_not_applicable(scene):
    args, _ = current(scene)
    args["row"]["requested"] = False
    assert assess_snapshot(**args)["profile_result"] == "not_applicable"
    args["row"]["requested"] = True
    args["row"]["yield_plan"]["cap_mps"] = None
    assert assess_snapshot(**args)["profile_result"] == "not_applicable"


def fixture_recording(path, scene):
    args, b = current(scene)
    with h5py.File(path, "w") as f:
        f["meta/runtime_config_json"] = [json.dumps(args["cfg"])]
        f["vehicle/physics_clock_json"] = [b["physicsClockJson"]] * 2
        f["vehicle/unity_frame_count"] = [300] * 2
        f["control/route_intent_json"] = [json.dumps(args["row"])] * 2
        f["control/lane_feedback_json"] = [json.dumps(args["feedback"])] * 2
        for key, values in (
            ("station_m", args["positions"]),
            ("speed_mps", args["speeds"]),
            ("desired_speed_mps", args["desired_speeds"]),
            ("reaction", args["reactions"]),
        ):
            f["vehicle/traffic_actor_" + key] = [values, values]


def test_cli_selected_frame_is_causal_and_source_is_unchanged(tmp_path, scene):
    p = tmp_path / "source.h5"
    fixture_recording(p, scene)
    before = hashlib.sha256(p.read_bytes()).hexdigest()
    first = analyze(p, frames=[0], output=tmp_path / "first")
    assert hashlib.sha256(p.read_bytes()).hexdigest() == before == first["source_sha256"]
    assert first["results"][0]["assessment"]["profile_result"] in ("blocked", "conditional_pass")
    with h5py.File(p, "r+") as f:
        f["vehicle/traffic_actor_station_m"][1] = [-999] * 24
        f["vehicle/traffic_actor_speed_mps"][1] = [99] * 24
        f["control/route_intent_json"][1] = "BROKEN FUTURE ROW"
        f["control/lane_feedback_json"][1] = "BROKEN FUTURE ROW"
        f["vehicle/physics_clock_json"][1] = "BROKEN FUTURE CLOCK"
    second = analyze(p, frames=[0], output=tmp_path / "second")
    assert first["results"] == second["results"]
    assert not second["qualifies_earlier_maneuver"]
    assert second["evidence_scope"] == "historical_offline_reference_counterfactual"
    with pytest.raises(ValueError, match="Output must be new"):
        analyze(p, frames=[0], output=tmp_path / "second")
    with pytest.raises(ValueError):
        analyze(p, frames=[0, 0], output=tmp_path / "duplicate")
