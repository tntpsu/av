"""Observations must explain decisions without gaining command authority."""
from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace
import json
import pickle
import pytest

from av_stack.exit_diagnostics import describe
from behavior.lane_change import (
    LaneChangeConfig,
    LaneChangePlanner,
    LaneChangeObservation,
    LaneTraffic,
)
from perception.junction_feedback import json_value
from route_execution_contract import validate_decision_diagnostics, validate_exit_row
from tests import test_exit_runtime as runtime_helpers
from tests import test_exit_yield_runtime as yield_helpers

assets = runtime_helpers.assets
scene = yield_helpers.scene
inputs = yield_helpers.inputs


def example(reason="not_permitted", **changes):
    cfg = LaneChangeConfig(enabled=True)
    obs = LaneChangeObservation(
        10.0,
        450.0,
        8.0,
        12.0,
        3,
        3.6,
        1,
        1,
        LaneTraffic(),
        permitted=False,
        mandatory_target_lane=1,
    )
    row = dict(
        state="approach",
        reason="outside_derived_preparation_distance",
        source_available=True,
        requested=True,
        time_s=10.0,
        traffic=dict(fresh=True, front=True, side=True, rear=True),
        preparation=dict(lane_sequence_distance_m=134.0, preparation_distance_m=158.0),
        distance_to_decision_m=250.0,
    )
    decision = SimpleNamespace(
        reason=reason, state="keep", candidate_lane=-1, in_lane_predicted_s=4.0
    )
    values = dict(
        row=row,
        decision=decision,
        observation=obs,
        cfg=cfg,
        goal_lane=2,
        road_permitted=True,
        speed_context=dict(
            final_longitudinal_owner_code="exit_yield", final_longitudinal_target_mps=6.0
        ),
        yield_plan=dict(
            time_s=10.0,
            target_gap_currently_safe=True,
            state="matching",
            pair=["20", "19"],
            cap_mps=6.0,
            desired_cap_mps=8.0,
        ),
    )
    values.update(changes)
    return values


def test_navigation_policy_is_separate_from_road_permission_and_current_gap():
    r = describe(**example())
    assert r["checks"]["navigation_admission"]["status"] == "fail"
    assert r["checks"]["mapped_lane_permission"]["status"] == "pass"
    assert r["proposal_current_gap"]["status"] == "pass"
    assert r["checks"]["lane_change_current_gap"]["status"] == "not_evaluated"
    assert r["checks"]["maneuver_time"]["status"] == "not_evaluated"
    assert r["whole_maneuver_feasibility"] == "not_evaluated"
    assert r["actual_lane_request"] == 1 and r["requested_goal_lane"] == 2
    assert r["future_profile_alignment"]["status"] == "not_evaluated"
    assert r["future_profile_alignment"]["route_speed_constraint_in_time_prediction"] is False
    validate_decision_diagnostics(r)


@pytest.mark.parametrize(
    "reason,check,status",
    [
        ("unsafe_follower", "lane_change_current_gap", "fail"),
        ("unsafe_leader", "maneuver_time", "not_evaluated"),
        ("below_min_speed", "minimum_speed", "fail"),
        ("infeasible_budget", "maneuver_time", "fail"),
        ("regime_not_lmpc", "control_regime", "fail"),
        ("confirming", "confirmation", "fail"),
        ("committed", "confirmation", "pass"),
    ],
)
def test_describes_actual_evaluation_order(reason, check, status):
    r = describe(**example(reason))
    assert r["checks"][check]["status"] == status
    assert r["command_authority"] is False
    validate_decision_diagnostics(r)


def test_optional_speed_model_rejection_is_not_a_new_lane_change_veto():
    values = example("confirming")
    values["row"].update(state="prepare_exit", reason="within_derived_preparation_distance")
    values["yield_plan"] = dict(state="unavailable", reason="unmodeled_native_actor_dynamics")
    values["speed_context"]["final_longitudinal_owner_code"] = "acc"
    r = describe(**values)
    assert r["optional_speed_proposal"]["unavailable_is_lane_change_veto"] is False
    assert r["blockers"] == ["confirmation"]
    assert r["proposal_current_gap"]["status"] == "not_evaluated"


def test_does_not_invent_missing_or_stale_proposal_results():
    values = example()
    values["yield_plan"]["time_s"] = 9.0
    assert describe(**values)["proposal_current_gap"]["status"] == "not_evaluated"
    values["row"]["time_s"] = 9.0
    assert describe(**values)["outcome"] == "unavailable"


@pytest.mark.parametrize(
    "bad",
    [
        dict(command_authority=True),
        dict(read_only=False),
        dict(whole_maneuver_feasibility="ready"),
        dict(future_profile_alignment=dict(status="pass")),
        dict(blockers=["made_up"]),
    ],
)
def test_contract_rejects_authority_or_invented_readiness(bad):
    r = describe(**example())
    r.update(bad)
    with pytest.raises(ValueError):
        validate_decision_diagnostics(r)


def test_observer_is_idempotent_and_does_not_modify_any_input():
    values = example()
    before = deepcopy(values)
    a = describe(**values)
    b = describe(**values)
    assert a == b
    assert vars(values["decision"]) == vars(before["decision"])
    assert values["row"] == before["row"] and values["yield_plan"] == before["yield_plan"]
    assert values["observation"] == before["observation"]


def test_twin_production_planners_remain_identical_with_observer_on_one_side():
    cfg = LaneChangeConfig(enabled=True)
    a = LaneChangePlanner(cfg)
    b = LaneChangePlanner(deepcopy(cfg))
    for k in range(220):
        v = example("confirming")
        obs = replace(
            v["observation"],
            t=10 + k * 0.05,
            station_m=450 + k * 0.4,
            mandatory_target_lane=2,
            permitted=True,
        )
        da, db = a.step(obs), b.step(deepcopy(obs))
        v.update(observation=obs, decision=da)
        v["row"].update(
            time_s=obs.t, state="prepare_exit", reason="within_derived_preparation_distance"
        )
        v["yield_plan"]["time_s"] = obs.t
        before = pickle.dumps(a)
        describe(**v, prepare_since=a.prepare_since, cooldown_until=a.cooldown_until)
        assert before == pickle.dumps(a)
        assert json_value(asdict(da)) == json_value(asdict(db))


def test_runtime_recording_contains_current_diagnostics_and_rejects_stale_snapshot(scene):
    r, o, raw = inputs(scene)
    r.prepare_lane(o, raw)
    v = example()
    v["row"] = r.last_intent
    v["observation"] = replace(v["observation"], station_m=400.0)
    planner = SimpleNamespace(prepare_since=float("nan"), cooldown_until=0.0)
    r.note_decision(planner, v["observation"], v["decision"], True, v["speed_context"])
    row = json.loads(r.observe_json(o, {}, raw))
    validate_exit_row(row)
    assert row["decision_diagnostics"]["checks"]["navigation_admission"]["status"] == "fail"
    r._decision_diagnostics["time_s"] = 9.0
    row = json.loads(r.observe_json(o, {}, raw))
    assert row["decision_diagnostics"]["outcome"] == "unavailable"


def test_diagnostic_fault_is_visible_and_does_not_change_route_or_planner(scene, monkeypatch):
    import av_stack.exit_diagnostics as module

    r, o, raw = inputs(scene)
    r.prepare_lane(o, raw)
    prior = deepcopy(r.last_intent)
    planner = SimpleNamespace(prepare_since=4.0, cooldown_until=0.0)
    before = vars(planner).copy()

    def broken(**kwargs):
        raise RuntimeError("injected diagnostic failure")

    monkeypatch.setattr(module, "describe", broken)
    r.note_decision(planner, example()["observation"], example()["decision"], True, {})
    assert r.last_intent == prior and vars(planner) == before
    row = json.loads(r.observe_json(o, {}, raw))
    validate_exit_row(row)
    assert row["decision_diagnostics"]["outcome"] == "unavailable"
    assert r._decision_diagnostics["reason"] == "diagnostic_error:RuntimeError"


def test_unavailable_camera_does_not_reuse_a_passing_snapshot(scene):
    r, o, raw = inputs(scene)
    r._decision_diagnostics = describe(**example())
    o._camera_lane_snapshot["local_candidate_eligible"] = False
    row = json.loads(r.observe_json(o, {}, raw))
    validate_exit_row(row)
    assert row["decision_diagnostics"]["checks"] == {}
    assert row["decision_diagnostics"]["outcome"] == "unavailable"


def test_real_writer_commands_are_identical_when_diagnostics_fail(assets, monkeypatch):
    from tests.test_exit_writers import fixture
    import av_stack.exit_diagnostics as module
    import numpy as np

    commands = []
    for broken in (False, True):
        owner, raw, meta = fixture(assets, "lmpc")
        if broken:

            def fail(**kwargs):
                raise RuntimeError("injected observer fault")

            monkeypatch.setattr(module, "describe", fail)
        owner._process_frame(
            np.zeros((480, 640, 3), np.uint8),
            10.013,
            raw,
            camera_frame_id=21,
            camera_frame_meta=meta,
        )
        commands.append(owner.bridge.set_control_command.call_args.kwargs)
        if broken:
            assert (
                owner._exit_route_runtime._decision_diagnostics["reason"]
                == "diagnostic_error:RuntimeError"
            )
    for key in ("steering", "throttle", "brake", "target_lane_index"):
        assert commands[0][key] == commands[1][key]


def test_completed_branch_is_not_reported_as_waiting_for_root_traffic():
    v = example()
    v["row"].update(
        state="exit_following", reason="continuous_camera_pose_on_requested_chart", traffic={}
    )
    v["road_permitted"] = False
    r = describe(**v)
    assert r["outcome"] == "following_requested_exit"
    assert r["blockers"] == []
    assert r["checks"]["traffic_coverage"]["status"] == "not_applicable"


def test_no_candidate_means_speed_floor_was_checked_but_gap_was_not():
    r = describe(**example("no_candidate_lane"))
    assert r["checks"]["minimum_speed"]["status"] == "pass"
    assert r["checks"]["lane_change_current_gap"]["status"] == "not_evaluated"
