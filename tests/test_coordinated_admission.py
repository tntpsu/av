"""Runtime boundaries for a fully assessed, same-epoch exit candidate."""
from copy import deepcopy
from dataclasses import replace
import pickle

import pytest

from behavior.coordinated_assessment import ErrorEnvelope
from behavior.coordination_evidence import QualifiedEnvelope
from tests import test_exit_coordination_runtime as helpers

scene = helpers.scene
active = []


@pytest.fixture(autouse=True)
def close_workers():
    yield
    for runtime in active:
        runtime.close()
    active.clear()


def setup(scene):
    r, o, b, g, obs, planner, decision = helpers.inputs(scene)
    active.append(r.coordination_runtime)
    o.config = r.config
    o.safety_config = r.config["safety"]
    b["speed"] = 12.0
    o.speed_governor.speed_planner.reset(12.0, timestamp=10.0)
    for _ in range(100):
        o.controller.longitudinal_controller.compute_control(
            current_speed=12.0, reference_velocity=12.0, dt=0.05, current_curvature=0.0
        )
    b["trafficActorStationM"] = [1000.0 + 50 * i for i in range(24)]
    # Reproduce the new native nearest-actor pairing from these current
    # fixture actors. The real dispatcher decodes this table as well.
    b["gtLaneDesiredSpeedSchema"] = 1
    for side in ("Leader", "Follower"):
        for field in ("GapM", "SpeedMps", "DesiredSpeedMps"):
            b["gtLane" + side + field] = [-1.] * 3
    for i, lane in enumerate(r.yield_runtime.lanes):
        delta = b["trafficActorStationM"][i] - obs.station_m
        side = "Leader" if delta >= 0 else "Follower"
        gaps = b["gtLane" + side + "GapM"]
        if gaps[lane] < 0 or abs(delta) < gaps[lane]:
            gaps[lane] = abs(delta)
            b["gtLane" + side + "SpeedMps"][lane] = b["trafficActorSpeedMps"][i]
            b["gtLane" + side + "DesiredSpeedMps"][lane] = b["trafficActorDesiredSpeedMps"][i]
    r.yield_runtime.planner.reset()
    assert r.speed_constraint(o, b, 12.0, 12.0)["cap_mps"] is None
    target, permitted = r.prepare_lane(o, b)
    assert not permitted and target == 1 and r.last_intent["state"] == "approach"
    g = dict(
        g,
        planned_accel=0.0,
        final_longitudinal_owner_code="speed_governor",
        final_longitudinal_target_mps=12.0,
    )
    from behavior.lane_change import LaneTraffic
    obs = replace(obs, speed_mps=12.0, permitted=permitted, mandatory_target_lane=target,
                  traffic=LaneTraffic.from_gt_lane_table(b, range_offset_m=r.config["acc"]["radar_range_offset_m"]))
    runtime = r.coordination_runtime
    # Synthetic qualification only inside unit tests. Native startup cannot
    # create one: it must use the independent source-bound receipt loader.
    runtime.qualification = QualifiedEnvelope(
        ErrorEnvelope(12, 0.1, 0.2, 0, 0.6, 0, 1, 0.05, 0, 0.15, 0.01),
        "a" * 64,
        {},
        6.0,
        13.0,
        15.0,
    )
    return (
        r,
        o,
        b,
        g,
        obs,
        planner,
        dict(velocity=12.0, curvature=0.0),
        dict(control_dt=0.05, smoothed_grade=0.0),
    )


def test_complete_candidate_can_prepare_before_the_old_navigation_window(scene):
    r, o, b, g, obs, planner, reference, fv = setup(scene)
    runtime = r.coordination_runtime
    before = pickle.dumps(
        (o.controller, o.acc_controller, o.acc_sensor, planner, r.yield_runtime.planner)
    )
    result = runtime.admission(o, obs, g, b, reference, fv, True)
    assert runtime.assessment["result"] == "pass", runtime.assessment
    assert result.permitted and result.mandatory_target_lane == 2
    assert result.coordinated_timing is not None
    assert r.last_intent["state"] == "prepare_exit"
    assert runtime.assessment["original_navigation_state"] == "approach"
    # The private model did not step any controller or live speed policy.
    assert (
        pickle.dumps(
            (o.controller, o.acc_controller, o.acc_sensor, planner, r.yield_runtime.planner)
        )
        == before
    )
    assert planner.step(result).reason == "confirming"


@pytest.mark.parametrize(
    "fault",
    [
        "qualification",
        "legacy_preferences",
        "boolean_preferences",
        "missing_current_preferences",
        "road",
        "history",
        "camera_uncertainty",
        "desired_speed",
        "first_epoch",
        "no_request",
        "current_gap",
        "failure",
        "cold_rolling",
        "cold_rolling_override",
        "cold_rolling_native",
    ],
)
def test_unknown_or_ineligible_candidate_retains_the_existing_owner(scene, fault, monkeypatch):
    r, o, b, g, obs, planner, reference, fv = setup(scene)
    runtime = r.coordination_runtime
    road = True
    if fault == "qualification":
        runtime.qualification = None
    elif fault == "boolean_preferences":
        b["gtLaneDesiredSpeedSchema"] = True
        r.yield_runtime.current_observation = replace(
            r.yield_runtime.current_observation, desired_speed_schema=True
        )
    elif fault == "legacy_preferences":
        b["gtLaneDesiredSpeedSchema"] = 0
    elif fault == "missing_current_preferences":
        r.yield_runtime.current_observation = replace(
            r.yield_runtime.current_observation, desired_speed_schema=0
        )
    elif fault == "road":
        road = False
    elif fault == "history":
        runtime.history.clear()
    elif fault == "camera_uncertainty":
        o._camera_lane_snapshot["covariance"][0][0] = 1.0
    elif fault == "desired_speed":
        r.yield_runtime.current_observation = replace(
            r.yield_runtime.current_observation,
            actors=(replace(r.yield_runtime.current_observation.actors[0], desired_speed_mps=20.0),)
            + r.yield_runtime.current_observation.actors[1:],
        )
    elif fault == "first_epoch":
        fv = None
    elif fault == "no_request":
        r.last_intent["requested"] = False
    elif fault == "current_gap":
        obs.traffic.add(2, -1.0, 15.0, ahead=False)
    elif fault == "cold_rolling":
        r.track["ego_initial_speed_mps"] = 8.0
    elif fault == "cold_rolling_override":
        o._track_ego_initial_speed_mps = 8.0
    elif fault == "cold_rolling_native":
        b["egoInitialSpeedMps"] = 8.0
    else:

        def fail(*a, **k):
            raise RuntimeError("injected private prediction failure")

        monkeypatch.setattr("behavior.coordinated_options.evaluate", fail)
    before = pickle.dumps(
        (o.controller, o.acc_controller, o.acc_sensor, planner, r.yield_runtime.planner)
    )
    assert runtime.admission(o, obs, g, b, reference, fv, road) is obs
    assert runtime.assessment["result"] == "unavailable"
    if fault in ("legacy_preferences", "missing_current_preferences", "boolean_preferences"):
        assert runtime.assessment["reason"] == "current_driver_preferences_unavailable"
    assert (
        pickle.dumps(
            (o.controller, o.acc_controller, o.acc_sensor, planner, r.yield_runtime.planner)
        )
        == before
    )


def test_supported_infeasibility_remains_a_veto_after_navigation_opens(scene, monkeypatch):
    from behavior.coordinated_options import evaluate

    r, o, b, g, obs, planner, reference, fv = setup(scene)
    runtime = r.coordination_runtime

    def too_late(job, **kwargs):
        return evaluate(job, **dict(kwargs, deadline_station_m=350.0))

    monkeypatch.setattr("behavior.coordinated_options.evaluate", too_late)
    obs = replace(obs, permitted=True, mandatory_target_lane=2)
    r.last_intent["state"] = "prepare_exit"
    result = runtime.admission(o, obs, g, b, reference, fv, True)
    assert runtime.assessment["result"] == "blocked"
    assert result.permitted and result.coordinated_departure_required
    assert result.coordinated_timing is None
    assert planner.step(result).path is None
    assert planner.step(replace(result, t=result.t+2., station_m=result.station_m+24.)).path is None
    assert runtime.assessment["primary"]["checks"]["deadline"]["status"] == "fail"


def test_enabled_startup_refuses_a_missing_receipt(scene, tmp_path):
    from av_stack.exit_route import ExitRouteRuntime

    cfg = deepcopy(scene[0])
    cfg["behavior"]["route_intent"].update(
        coordination_mode="enabled", coordination_qualification=str(tmp_path / "missing.json")
    )
    with pytest.raises(OSError):
        ExitRouteRuntime(cfg, scene[1])
