"""Source binding and final speed ownership for opt-in exit yielding."""
from copy import deepcopy
from pathlib import Path
import pytest

from av_stack.config import load_config
from av_stack.exit_route import ExitRouteRuntime
from tools.export_connected_drive import export
from tests.test_exit_runtime import owner, raw
from tests.exit_yield_harness import run
from route_execution_contract import resolved_exit_config


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    root = Path(__file__).resolve().parents[1]
    track = root / "tracks/exits/o4_yield_behind_exit.yml"
    a = export(
        track,
        root / "tests/fixtures/o4_junction_mounted_surface_spec.yml",
        tmp_path_factory.mktemp("yield-scene") / "assets",
        request_station_m=400.0,
    )
    cfg = load_config(a["overlay"])
    cfg["behavior"]["route_intent"]["yield_behind"] = True
    cfg["perception"]["lane_feedback"]["observer"]["max_unobserved_s"] = 0.2
    return cfg, track


def inputs(scene):
    r = ExitRouteRuntime(deepcopy(scene[0]), scene[1])
    o = owner(r, station=400.0, lane=1)
    o._camera_lane_snapshot["covariance"] = [[1e-6, 0.0], [0.0, 1e-6]]
    b = raw()
    b["speed"] = 8.0
    b.update(
        trafficActorStationM=[1500.0 + 50 * i for i in range(24)],
        trafficActorSpeedMps=[8.0] * 24,
        trafficActorDesiredSpeedMps=[9.0] * 24,
        trafficActorReaction=[1.0] * 24,
    )
    for i, s in [(20, 399.0), (19, 354.0), (21, 444.0), (12, 445.0), (11, 370.0)]:
        b["trafficActorStationM"][i] = s
    return r, o, b


def test_current_native_arrays_bind_identity_and_station_uncertainty(scene):
    r, o, b = inputs(scene)
    plan = r.speed_constraint(o, b, 8.2, 12.0)
    assert plan["pair"] == ["traffic/20", "traffic/19"]
    assert plan["initial_blockage"]["unsafe_reason"]
    assert plan["lane_change_authority"] is False


@pytest.mark.parametrize("fault", ["actor_missing", "covariance", "clock", "camera", "rear"])
def test_bad_source_clears_live_proposal(scene, fault):
    r, o, b = inputs(scene)
    assert r.speed_constraint(o, b, 8.2, 12.0)["cap_mps"] is not None
    if fault == "actor_missing":
        b["trafficActorStationM"].pop()
    elif fault == "covariance":
        o._camera_lane_snapshot.pop("covariance")
    elif fault == "clock":
        b["physicsClockJson"] = ""
    elif fault == "camera":
        o._camera_lane_snapshot["local_candidate_eligible"] = False
    else:
        b.pop("gtLaneFollowerGapM")
    assert r.speed_constraint(o, b, 8.2, 12.0)["cap_mps"] is None
    assert r.yield_runtime.planner.pair is None


def test_flag_is_strict_and_default_path_has_no_speed_proposal(scene):
    cfg = deepcopy(scene[0])
    cfg["behavior"]["route_intent"].pop("yield_behind")
    r = ExitRouteRuntime(cfg, scene[1])
    assert r.yield_runtime is None and r.speed_constraint(None, {}, 8.0, 12.0) is None
    cfg["behavior"]["route_intent"]["yield_behind"] = "true"
    with pytest.raises(ValueError):
        resolved_exit_config(cfg["behavior"]["route_intent"])


def test_actual_final_resolver_propagates_lower_cap_and_retains_stronger_acc(scene):
    import av_stack.orchestrator as module

    cls = next(
        c
        for c in vars(module).values()
        if isinstance(c, type) and "_pf_resolve_longitudinal_target" in vars(c)
    )
    r, o, b = inputs(scene)
    o._exit_route_runtime = r
    applied = []
    o._set_planner_target_speed = applied.append
    g = dict(
        governor_target_speed_mps=12.0,
        free_flow_target_speed_mps=12.0,
        acc_target_speed_mps=8.2,
        acc_state_code="ACC_ACTIVE",
    )
    out = cls._pf_resolve_longitudinal_target(o, g, b)
    assert out["final_longitudinal_owner_code"] == "exit_yield"
    assert applied[-1] == out["final_longitudinal_target_mps"] == 8.0
    out = cls._pf_resolve_longitudinal_target(o, dict(g, acc_target_speed_mps=4.0), b)
    assert out["final_longitudinal_owner_code"] == "acc"
    assert applied[-1] == 4.0


def test_closed_loop_slowdown_earns_same_actor_behind_gap(scene):
    import yaml

    cfg = scene[0]
    track = yaml.safe_load(scene[1].read_text())
    off = run(track, cfg, enabled=False, duration=65.0, request_station=400.0)
    on = run(track, cfg, enabled=True, duration=65.0, request_station=400.0)
    assert not any(r["lc_reason"] == "committed" for r in off)
    commits = [r for r in on if r["lc_reason"] == "committed"]
    assert len(commits) == 1 and on[-1]["physical"] == 2
    initial = next(r for r in on if r["yield_plan"]["state"] == "yielding")
    committed = commits[0]
    actor = int(initial["yield_plan"]["pair"][0].split("/")[-1])
    assert committed["actors"][actor][0] > committed["station"]
    assert (
        min(r["speed"] for r in on if initial["t"] <= r["t"] <= committed["t"])
        < initial["speed"] - 0.5
    )
    assert committed["yield_plan"]["target_gap_currently_safe"]


def test_custom_actor_dynamics_cannot_use_global_idm_forecast(scene):
    from av_stack.exit_yield import ExitYieldRuntime

    r, o, b = inputs(scene)
    r.track["traffic_actors"][20]["idm_time_headway_s"] = 4.0
    r.yield_runtime = ExitYieldRuntime(r)
    assert r.speed_constraint(o, b, 8.2, 12.0)["cap_mps"] is None
    assert r.yield_runtime.last["reason"] == "unmodeled_native_actor_dynamics"
    assert r._monitor_epoch is None  # unsupported advice cannot advance route timers


def test_current_native_driver_source_is_bound_into_the_yield_observation(scene):
    r,o,b=inputs(scene)
    b['gtLaneDesiredSpeedSchema']=1
    plan=r.speed_constraint(o,b,8.2,12.)
    current=r.yield_runtime.current_observation
    assert current.desired_speed_schema==plan['desired_speed_schema']==1
    table=r.yield_runtime.planner._traffic(current,current.station_m,current.actors)
    assert table.follower(2).desired_speed_mps==9.


def test_legacy_yield_observation_retains_unobserved_driver_preferences(scene):
    r,o,b=inputs(scene)
    r.speed_constraint(o,b,8.2,12.)
    current=r.yield_runtime.current_observation
    assert current.desired_speed_schema==0
    table=r.yield_runtime.planner._traffic(current,current.station_m,current.actors)
    assert table.follower(2).desired_speed_mps is None
