"""Prediction must use actual state and private production owners."""
from dataclasses import replace
from copy import deepcopy
import pickle
from pathlib import Path
import re

import pytest

from av_stack.config import load_config
from av_stack.lane_change_reference import LaneChangePath
from behavior.coordinated_prediction import (
    CommandSample,
    FirstControl,
    MotionInput,
    rollout,
    seed_actuator,
    NATIVE_RADAR_MAX_RANGE_M,
)
from behavior.exit_yield import YieldActor
from behavior.exit_yield import ExitYieldPlanner, YieldObservation
from behavior.lane_change import LaneChangeConfig, abort_reachable, change_duration_s
from control.radar_sensor import ForwardRadarSensor
from control.longitudinal_plant import PointMassPlant
from tests.acc_closedloop_harness import build_acc_controller, build_longitudinal_controller


def scene():
    cfg = load_config()
    lon = build_longitudinal_controller(cfg)
    lon.seed_speed_filter_on_first_frame = True
    for _ in range(20):
        lon.compute_control(current_speed=8, reference_velocity=8, dt=0.05, current_curvature=0.0)
    acc = build_acc_controller(cfg)
    sensor = ForwardRadarSensor(
        gap_alpha=cfg["acc"]["gap_alpha"],
        rate_alpha=cfg["acc"]["rate_alpha"],
        range_offset_m=cfg["acc"]["radar_range_offset_m"],
    )
    path = LaneChangePath.minimum_jerk(300, 0, 3.6, 65, 1, 2, design_speed_mps=12, t0=10)
    actors = (
        YieldActor("target-front", 2, 350, 8, 9, True),
        YieldActor("target-rear", 2, 250, 8, 9, True),
    )
    history = tuple(CommandSample(9.75 + i * 0.05, 0.02, 0.0) for i in range(6))
    first = FirstControl(6.0, -0.4, "FREE_FLOW", 0.0, False)
    obs = MotionInput(
        10.0,
        300.0,
        8.0,
        12.0,
        3,
        3.6,
        1,
        2,
        actors,
        path,
        history,
        ((0.0, 12.0), (2000.0, 12.0)),
        6.0,
        -0.4,
        "target-front",
        first,
    )
    return obs, dict(
        longitudinal=lon,
        acc=acc,
        sensor=sensor,
        lane_cfg=LaneChangeConfig.from_config(cfg),
        config=cfg,
    )


def test_actual_speed_is_not_replaced_by_the_requested_reference():
    obs, owners = scene()
    result = rollout(obs, **owners, horizon_s=2.0)
    assert result["trace"][0]["speed_mps"] == 8
    assert result["trace"][0]["target_mps"] == 6
    assert result["trace"][1]["speed_mps"] != 6
    assert result["command_authority"] is False and result["qualified_for_admission"] is False


def test_live_state_and_inputs_are_not_stepped_or_modified():
    obs, owners = scene()
    before = pickle.dumps((obs, owners))
    a = rollout(obs, **owners, horizon_s=1.0)
    assert pickle.dumps((obs, owners)) == before
    assert rollout(obs, **owners, horizon_s=1.0) == a


def test_reactive_traffic_changes_speed_from_current_leader_state():
    obs, owners = scene()
    actors = (YieldActor("slow", 2, 355, 3, 9, True), YieldActor("fast", 2, 330, 10, 12, True))
    obs = replace(obs, actors=actors, cap_mps=None, selected_lead_id=None)
    result = rollout(obs, **owners, horizon_s=1.0)
    after = {a.id: a for a in result["trace"][-1]["actors"]}
    assert after["fast"].speed_mps < 10 and after["slow"].speed_mps > 3


def test_future_radar_keeps_the_native_return_beyond_the_acc_parameter():
    obs, owners = scene()
    assert owners["config"]["acc"]["detection_range_m"] == 60.0
    obs = replace(
        obs,
        actors=(YieldActor("far-current-lead", 1, 380.0, 8.0, 9.0, True),),
        cap_mps=None,
        selected_lead_id=None,
        first_control=FirstControl(8.0, 0.0, "ACC_ACTIVE", 0.0, True),
    )
    result = rollout(obs, **owners, horizon_s=0.2)
    # A fabricated loss would switch to the12m/s road ceiling. The native
    # producer still sees this80m lead and ACC continues its current target.
    assert result["trace"][1]["target_mps"] < 9.0
    assert owners["config"]["acc"]["detection_range_m"] == 60.0
    native = (
        Path(__file__).resolve().parents[1] / "unity/AVSimulation/Assets/Scripts/AVBridge.cs"
    ).read_text()
    declared = float(re.search(r"public float radarMaxRangeM = ([0-9.]+)f;", native)[1])
    assert NATIVE_RADAR_MAX_RANGE_M == declared == 250.0
    with pytest.raises(ValueError, match="native radar"):
        rollout(replace(obs, radar_max_range_m=60.0), **owners, horizon_s=0.2)


def test_stronger_front_constraint_can_override_a_matching_reference():
    obs, owners = scene()
    actors = obs.actors + (YieldActor("own-stop", 1, 330, 0, 0, True),)
    result = rollout(replace(obs, actors=actors), **owners, horizon_s=3.0)
    assert any(row.get("target_mps", 12) < 6 for row in result["trace"])
    assert result["trace"][-1]["speed_mps"] < 8


def test_current_estop_is_preserved_in_prediction():
    obs, owners = scene()
    obs = replace(obs, first_control=replace(obs.first_control, estop=True, final_target_mps=0.0))
    result = rollout(obs, **owners, horizon_s=0.5)
    assert all(row["brake"] == 1 and row["throttle"] == 0 for row in result["trace"][:-1])


def test_actuator_history_is_seeded_before_the_new_command_is_appended():
    model = PointMassPlant(actuator_lag_frames=2)
    history = tuple(CommandSample(9.8 + i * 0.05, 0.1 * (i + 1), 0.0) for i in range(4))
    seed_actuator(model, history, 10.0, 0.05)
    assert model._delayed(0.9, 0.0, 0.05) == pytest.approx((0.3, 0.0))


def test_prediction_can_start_on_the_remaining_part_of_an_existing_path():
    obs, owners = scene()
    obs = replace(obs, station_m=310.0)
    result = rollout(obs, **owners, horizon_s=0.5)
    assert result["trace"][0]["offset_m"] == pytest.approx(obs.path.offset(310.0))


@pytest.mark.parametrize("control_dt", [0.034, 0.07])
def test_first_command_uses_the_exact_current_controller_inputs(control_dt):
    obs, owners = scene()
    first = replace(
        obs.first_control,
        control_dt_s=control_dt,
        curvature_per_m=0.006,
        min_speed_floor_mps=5.0,
        grade_rad=0.001,
    )
    obs = replace(obs, first_control=first)
    controller = deepcopy(owners["longitudinal"])
    expected = controller.compute_control(
        current_speed=obs.speed_mps,
        reference_velocity=first.final_target_mps,
        reference_accel=first.reference_accel_mps2,
        dt=control_dt,
        current_curvature=first.curvature_per_m,
        min_speed_floor=first.min_speed_floor_mps,
        grade_rad=first.grade_rad,
        acc_state_code=first.acc_state,
        idm_accel_mps2=first.idm_accel_mps2,
        reference_accel_is_idm=first.reference_accel_is_idm,
    )
    actual = rollout(obs, **owners, horizon_s=0.1)["trace"][0]
    assert (actual["throttle"], actual["brake"]) == pytest.approx(expected, abs=1e-12)


def test_keep_forecast_preserves_the_live_yielding_policy_and_never_steps_it():
    obs, owners = scene()
    actor = YieldActor("blocker", 2, 330, 9, 9, True)
    yo = YieldObservation(10, 300, 10, 12, 1, 2, 500, 60, (actor,), 1.0)
    policy = ExitYieldPlanner(owners["lane_cfg"], reference_accel_mps2=0.6, reference_jerk_mps3=1.0)
    policy.pair = (actor.id, None)
    policy.cap, policy.last_time, policy.last_actors = 10.0, 10.0, yo.actors
    policy.last = dict(state="yielding")
    obs = replace(
        obs,
        speed_mps=10.0,
        actors=yo.actors,
        cap_mps=10.0,
        cap_accel_mps2=0.0,
        selected_lead_id=actor.id,
        target_lane=1,
        path=replace(obs.path, y1=0, to_lane=1),
        first_control=replace(obs.first_control, final_target_mps=10, reference_accel_mps2=0),
    )
    before = pickle.dumps(policy)
    prediction = rollout(obs, **owners, yield_policy=policy, yield_observation=yo, horizon_s=2)
    assert pickle.dumps(policy) == before
    assert all(p["offset_m"] == 0 for p in prediction["trace"])
    assert any(p.get("yield_state") == "yielding" for p in prediction["trace"])
    assert prediction["trace"][-2]["target_mps"] < 10


def test_default_horizon_covers_a_complete_path_at_the_existing_speed_floor():
    obs, owners = scene()
    result = rollout(obs, **owners)
    assert result["trace"][-1]["time_s"] >= obs.path.length_m / 6


def test_reachable_two_phase_return_uses_the_same_private_motion_owners():
    obs, owners = scene()
    station = obs.path.u0 + 0.15 * obs.path.length_m
    _, remaining = change_duration_s(owners["lane_cfg"], 3.6, 12, None)
    reachable, _, _, back = abort_reachable(
        owners["lane_cfg"], obs.path, station, 0, 1, 3.6, 12, remaining, t=obs.time_s
    )
    assert reachable
    obs = replace(obs, station_m=station, origin_lane=2, target_lane=1, path=back)
    before = pickle.dumps((obs, owners))
    prediction = rollout(obs, **owners, horizon_s=2)
    assert prediction["trace"][0]["offset_m"] == pytest.approx(back.offset(station))
    assert prediction["trace"][-1]["speed_mps"] >= 0
    assert pickle.dumps((obs, owners)) == before


def test_private_cancel_drops_matching_policy_after_the_exact_current_command():
    obs, owners = scene()
    policy = ExitYieldPlanner(owners["lane_cfg"], reference_accel_mps2=0.6, reference_jerk_mps3=3)
    policy.cap, policy.last_time, policy.last_actors = 6.0, obs.time_s, obs.actors
    policy.pair = (obs.actors[0].id, obs.actors[1].id)
    yo = YieldObservation(
        obs.time_s, obs.station_m, obs.speed_mps, 12, 1, 2, 400, 65, obs.actors, 0.01, finished=True
    )
    hold = replace(obs.path, y1=0, to_lane=1)
    obs = replace(obs, path=hold, target_lane=1)
    before = pickle.dumps((policy, yo))
    result = rollout(obs, **owners, yield_policy=policy, yield_observation=yo, horizon_s=1)
    assert result["trace"][0]["target_mps"] == 6
    assert result["trace"][1]["yield_state"] == "idle"
    assert pickle.dumps((policy, yo)) == before


@pytest.mark.parametrize(
    "fault",
    ["missing_history", "stale_history", "identity", "scripted", "reference_actor", "epoch"],
)
def test_unknown_input_cannot_generate_a_motion_prediction(fault):
    obs, owners = scene()
    if fault == "missing_history":
        obs = replace(obs, command_history=())
    elif fault == "stale_history":
        obs = replace(obs, command_history=obs.command_history[:1])
    elif fault == "identity":
        obs = replace(obs, actors=obs.actors + (obs.actors[0],))
    elif fault == "scripted":
        obs = replace(obs, actors=(replace(obs.actors[0], reactive=False),) + obs.actors[1:])
    elif fault == "reference_actor":
        obs = replace(obs, selected_lead_id=None)
    else:
        obs = replace(obs, command_history=(replace(obs.command_history[0], time_s=11.0),))
    with pytest.raises(ValueError):
        rollout(obs, **owners, horizon_s=0.5)
