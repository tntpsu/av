"""Shadow model observations must never alter owners or authorize a crossing."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import json
import pickle
from types import SimpleNamespace
import time
import uuid

import numpy as np
import pytest

from behavior.lane_change import LaneChangeObservation, LaneChangePlanner, LaneTraffic
from behavior.coordinated_prediction import FirstControl
from control.radar_sensor import ForwardRadarSensor
from control.speed_governor import build_speed_governor
from trajectory.velocity_profiler import VelocityProfile, VelocityProfiler, VelocityProfilerConfig
from route_execution_contract import resolved_exit_config, validate_exit_row
from tests import test_exit_yield_runtime as helpers
from tests import test_exit_runtime as runtime_helpers
from tests.acc_closedloop_harness import build_acc_controller, build_longitudinal_controller
from av_stack.lane_change_reference import LaneChangePath
from behavior.coordinated_prediction import validate

scene = helpers.scene
assets = runtime_helpers.assets
active_runtimes = []


@pytest.fixture(autouse=True)
def close_background_observers():
    yield
    for runtime in active_runtimes:
        runtime.close()
    active_runtimes.clear()


def completed(r):
    deadline = time.monotonic() + 15.0
    while r.coordination_runtime.ready is None and time.monotonic() < deadline:
        r.coordination_runtime.poll()
        time.sleep(0.01)
    assert r.coordination_runtime.ready is not None, r.coordination_runtime.last
    return r.coordination_runtime.ready


def inputs(scene):
    cfg = deepcopy(scene[0])
    cfg["behavior"]["route_intent"]["coordination_mode"] = "shadow"
    r, o, b = helpers.inputs((cfg, scene[1]))
    active_runtimes.append(r.coordination_runtime)
    o.recorder = SimpleNamespace(
        output_file=Path(cfg["behavior"]["route_intent"]["surface_path"]).parent
        / ("unit-observer-" + uuid.uuid4().hex + ".h5"),
        frame_count=0,
    )
    b["trafficActorDesiredSpeedMps"] = list(r.coordination_runtime.fixed_desired)
    o.controller = SimpleNamespace(longitudinal_controller=build_longitudinal_controller(cfg))
    o.acc_controller = build_acc_controller(cfg)
    o.acc_sensor = ForwardRadarSensor(range_offset_m=cfg["acc"]["radar_range_offset_m"])
    stations = np.arange(0.0, 3001.0)
    o._velocity_profile_base = VelocityProfile(
        stations,
        np.full(len(stations), 12.0),
        3000.0,
        False,
        np.zeros(len(stations)),
        np.full(len(stations), 12.0),
    )
    o._velocity_profile = o._velocity_profile_base
    o._velocity_profiler = VelocityProfiler(VelocityProfilerConfig(0.981, 0.6, 3.0, 12, 0, 1))
    o._velocity_profiler_shadow_mode = False
    o.original_target_speed = 12.0
    o.speed_governor = build_speed_governor(cfg["trajectory"], cfg["trajectory"]["speed_planner"])
    o.speed_governor.speed_planner.reset(8.0, timestamp=10.0)
    o.emergency_stop_latched = False
    b.update(acc_state_code="FREE_FLOW", acc_active=0.0, acc_idm_accel_mps2=0.0)
    y = r.speed_constraint(o, b, 8.2, 12.0)
    gov = dict(
        planned_accel=0.0,
        final_longitudinal_target_mps=y["cap_mps"],
        final_longitudinal_owner_code="exit_yield",
        exit_yield_accel_mps2=y["cap_accel_mps2"],
    )
    obs = LaneChangeObservation(
        10.0, 400.0, 8.0, 12.0, 3, 3.6, 1, 1, LaneTraffic(), mandatory_target_lane=1
    )
    planner = LaneChangePlanner(r.lane_cfg)
    decision = planner.step(obs)
    for i in range(10):
        r.coordination_runtime.note_command(9.5 + 0.05 * i, dict(throttle=0.02, brake=0.0))
    r._prediction_context = (obs, decision)
    return r, o, b, gov, obs, planner, decision


@pytest.mark.parametrize('offset, eligible', [
    (-1., False), (-6.730260793119669e-11, False), (0., True), (.5, True), (60., False),
])
def test_continuation_dispatch_obeys_the_consumers_existing_complete_path_interval(scene, offset, eligible):
    r, owner, raw, gov, obs, _, _ = inputs(scene)
    path = LaneChangePath.minimum_jerk(obs.station_m, 0., 3.6, 60., 1, 2,
                                      design_speed_mps=12., t0=obs.t)
    obs = replace(obs, station_m=path.u0+offset)
    decision = SimpleNamespace(state='changing', reason='tracking', path=path)
    before = pickle.dumps((obs, path, owner.controller, r.yield_runtime.planner))
    first = FirstControl(gov['final_longitudinal_target_mps'],
                         gov['exit_yield_accel_mps2'], 'FREE_FLOW', 0., False)
    job = r.coordination_runtime.snapshot(owner, obs, decision, gov, raw, first)
    if eligible:
        assert job is not None and job['role'] == 'executed_continuation'
        validate(job['input'])
        assert job['input'].station_m == obs.station_m and job['input'].path == path
    else:
        assert job is None
        assert r.coordination_runtime.last['reason'] == 'remaining_production_path_required'
        assert r.coordination_runtime.worker is None
    assert before == pickle.dumps((obs, path, owner.controller, r.yield_runtime.planner))


def test_shadow_is_explicit_and_default_is_off(scene):
    r, _, _ = helpers.inputs(scene)
    assert r.coordination_runtime is None
    cfg = deepcopy(scene[0]["behavior"]["route_intent"])
    cfg["coordination_mode"] = "enabled"
    with pytest.raises(ValueError):
        resolved_exit_config(cfg)
    cfg["coordination_mode"] = "shadow"
    cfg["yield_behind"] = False
    with pytest.raises(ValueError):
        resolved_exit_config(cfg)


def test_private_live_owners_are_not_mutated_and_schema_stays_non_authoritative(scene):
    r, o, b, gov, obs, planner, decision = inputs(scene)
    before = pickle.dumps(
        (o.controller, o.acc_controller, o.acc_sensor, planner, r.yield_runtime.planner)
    )
    r.note_prediction(
        o,
        gov,
        b,
        FirstControl(
            gov["final_longitudinal_target_mps"],
            gov["exit_yield_accel_mps2"],
            "FREE_FLOW",
            0.0,
            False,
        ),
    )
    completed(r)
    assert r.coordination_runtime.last["state"] == "shadow", r.coordination_runtime.last
    assert (
        pickle.dumps(
            (o.controller, o.acc_controller, o.acc_sensor, planner, r.yield_runtime.planner)
        )
        == before
    )
    row = json.loads(r.observe_json(o, dict(throttle=0.02, brake=0.0), b))
    assert row["coordination_prediction"]["qualified_for_admission"] is False
    assert row["coordination_prediction"]["role"] == "counterfactual_commit_now"
    from tools.coordinated_prediction_validation import completed_artifact

    artifact = completed_artifact(row["coordination_prediction"], o.recorder.output_file)
    keep = artifact["continuation_forecast"]
    assert keep["role"] == "executed_keep"
    assert keep["future_speed_owners"] == "production_copies"
    assert keep["future_yield_owner"] == "production_copy"
    assert validate_exit_row(row) is row
    row["coordination_prediction"]["qualified_for_admission"] = True
    with pytest.raises(ValueError):
        validate_exit_row(row)


def test_prediction_failure_is_visible_without_changing_actual_owners(scene, monkeypatch):
    r, o, b, gov, obs, planner, decision = inputs(scene)
    before = pickle.dumps((o.controller, planner, r.yield_runtime.planner))

    def fail(*args, **kwargs):
        raise RuntimeError("test prediction failure")

    monkeypatch.setattr(r.coordination_runtime, "freeze_snapshot", fail)
    r.note_prediction(
        o,
        gov,
        b,
        FirstControl(
            gov["final_longitudinal_target_mps"],
            gov["exit_yield_accel_mps2"],
            "FREE_FLOW",
            0.0,
            False,
        ),
    )
    assert r.coordination_runtime.last["state"] == "unavailable"
    assert "prediction_error:RuntimeError" in r.coordination_runtime.last["reason"]
    assert pickle.dumps((o.controller, planner, r.yield_runtime.planner)) == before


def test_unavailable_current_clock_does_not_reemit_a_previous_forecast(scene):
    r, o, b, gov, obs, _, decision = inputs(scene)
    r.note_prediction(
        o,
        gov,
        b,
        FirstControl(
            gov["final_longitudinal_target_mps"],
            gov["exit_yield_accel_mps2"],
            "FREE_FLOW",
            0.0,
            False,
        ),
    )
    completed(r)
    assert r.coordination_runtime.last["state"] == "shadow"
    b["physicsClockJson"] = ""
    row = json.loads(r.observe_json(o, dict(throttle=0.0, brake=0.5), b))
    assert row["coordination_prediction"]["state"] == "unavailable"
    assert "trace" not in row["coordination_prediction"]


def test_future_actor_scripts_cannot_be_treated_as_fixed_current_desired_speed(scene):
    r, o, b, gov, obs, _, decision = inputs(scene)
    r.coordination_runtime.fixed_desired = (None,) + r.coordination_runtime.fixed_desired[1:]
    r.note_prediction(
        o,
        gov,
        b,
        FirstControl(
            gov["final_longitudinal_target_mps"],
            gov["exit_yield_accel_mps2"],
            "FREE_FLOW",
            0.0,
            False,
        ),
    )
    assert r.coordination_runtime.last["state"] == "unavailable"
    assert r.coordination_runtime.last["reason"] == "fixed_current_desired_speed_domain_required"


def test_snapshot_stays_frozen_when_live_control_state_changes_after_dispatch(scene):
    r, o, b, gov, _, _, _ = inputs(scene)
    before = o.controller.longitudinal_controller.last_speed
    r.note_prediction(
        o,
        gov,
        b,
        FirstControl(
            gov["final_longitudinal_target_mps"],
            gov["exit_yield_accel_mps2"],
            "FREE_FLOW",
            0.0,
            False,
        ),
    )
    o.controller.longitudinal_controller.last_speed = 99.0
    reference = completed(r)
    snapshot = pickle.loads(
        (o.recorder.output_file.parent / reference["input_relative_path"]).read_bytes()
    )
    assert snapshot["owners"]["longitudinal"].last_speed == before
    assert o.controller.longitudinal_controller.last_speed == 99.0
    # A completed old snapshot stays explicitly historical when delivered.
    row = r.coordination_runtime.recording_result(10.2)
    assert row["source_time_s"] == 10.0 and row["recorded_time_s"] == 10.2
    assert "trace" not in row
    assert r.coordination_runtime.recording_result(10.3)["state"] == "not_sampled"


def test_clock_reversal_cancels_older_background_state(scene):
    r, o, b, gov, _, _, _ = inputs(scene)
    r.note_prediction(
        o,
        gov,
        b,
        FirstControl(
            gov["final_longitudinal_target_mps"],
            gov["exit_yield_accel_mps2"],
            "FREE_FLOW",
            0.0,
            False,
        ),
    )
    completed(r)
    r.coordination_runtime.note_command(1.0, dict(throttle=0.0, brake=0.0))
    assert r.coordination_runtime.worker is None
    assert r.coordination_runtime.ready is None
    assert r.coordination_runtime.recording_result(1.0)["state"] != "shadow"


def test_real_writer_commands_are_identical_under_a_prediction_fault(assets, monkeypatch):
    from tests.test_exit_writers import fixture
    from av_stack.exit_coordination import ExitCoordinationRuntime

    commands = []
    for broken in (False, True):
        owner, raw, meta = fixture(assets, "lmpc")
        if broken:
            runtime = ExitCoordinationRuntime(owner._exit_route_runtime)

            def fail(*args, **kwargs):
                raise RuntimeError("injected prediction fault")

            monkeypatch.setattr(runtime, "note", fail)
            owner._exit_route_runtime.coordination_runtime = runtime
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
                "prediction_error:RuntimeError"
                in owner._exit_route_runtime.coordination_runtime.last["reason"]
            )
    for key in ("steering", "throttle", "brake", "target_lane_index"):
        assert commands[0][key] == commands[1][key]
