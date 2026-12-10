"""Route speed proposals must earn a real behind-gap without owning a crossing."""
from dataclasses import replace
import math
import pytest
from behavior.exit_yield import ExitYieldPlanner, YieldActor, YieldObservation
from behavior.lane_change import LaneChangeConfig


def planner():
    return ExitYieldPlanner(
        LaneChangeConfig(enabled=True), reference_accel_mps2=0.6, reference_jerk_mps3=0.7
    )


def observation(**changes):
    actors = (
        YieldActor("alongside", 2, 299.0, 8.0, 9.0, True),
        YieldActor("target-rear", 2, 254.0, 8.0, 9.0, True),
        YieldActor("target-front", 2, 344.0, 8.0, 9.0, True),
        YieldActor("own-front", 1, 345.0, 8.0, 9.0, True),
        YieldActor("own-rear", 1, 270.0, 8.0, 9.0, True),
    )
    base = YieldObservation(0.0, 300.0, 8.0, 12.0, 1, 2, 400.0, 140.0, actors, 1.01)
    return replace(base, **changes)


def test_blockage_selects_gap_behind_same_adjacent_actor():
    p = planner()
    r = p.step(observation(), 8.2)
    assert r["state"] == "yielding"
    assert r["pair"] == ["alongside", "target-rear"]
    assert r["initial_blockage"]["unsafe_reason"]
    assert r["predicted_ready_s"] > 0
    assert r["lane_change_authority"] is False


def test_reference_slew_reduces_speed_with_existing_comfort_limits():
    p = planner()
    r = p.step(observation(), 8.2)
    previous = r["cap_mps"]
    a = 0.0
    for i in range(1, 21):
        now = 0.05 * i
        o = observation(
            time_s=now,
            station_m=300 + 8 * now,
            actors=tuple(
                replace(x, station_m=x.station_m + x.speed_mps * now) for x in observation().actors
            ),
        )
        r = p.step(o, 8.2)
        assert 0 <= previous - r["cap_mps"] <= 0.6 * 0.05 + 1e-9
        assert abs(r["cap_accel_mps2"] - a) <= 0.7 * 0.05 + 1e-9
        previous = r["cap_mps"]
        a = r["cap_accel_mps2"]
    assert previous < 7.8


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"requested": False}, "no_active_request"),
        ({"supported": False}, "unsupported_source_or_lane"),
        ({"distance_to_decision_m": 100.0}, "insufficient_remaining_road"),
        ({"finished": True}, "no_active_request"),
    ],
)
def test_no_unqualified_proposal(changes, reason):
    r = planner().step(observation(**changes), 8.2)
    assert r["cap_mps"] is None and r["reason"] == reason


def test_available_gap_does_not_trigger_route_slowdown():
    o = observation(actors=(YieldActor("far", 2, 380.0, 8.0, 9.0, True),))
    assert planner().step(o, 8.2)["cap_mps"] is None


def test_fast_current_lane_follower_prevents_planned_slowdown():
    o = observation()
    o = replace(
        o,
        actors=tuple(
            replace(a, station_m=291.0, speed_mps=20.0, desired_speed_mps=20.0)
            if a.id == "own-rear"
            else a
            for a in o.actors
        ),
    )
    assert planner().step(o, 8.2)["cap_mps"] is None


def test_tight_long_platoon_has_no_reachable_internal_slot():
    actors = tuple(YieldActor(str(i), 2, 300.0 + 25 * i, 8.0, 9.0, True) for i in range(-8, 5))
    r = planner().step(observation(actors=actors), 8.2)
    assert r["cap_mps"] is None and r["reason"] == "no_reachable_behind_gap"


def test_duplicate_epoch_does_not_integrate_slew_and_conflicting_traffic_cancels():
    p = planner()
    o = observation()
    a = p.step(o, 8.2)
    assert p.step(o, 8.2) == a
    bad = replace(o, actors=tuple(replace(x, speed_mps=x.speed_mps + 0.1) for x in o.actors))
    assert p.step(bad, 8.2)["reason"] == "conflicting_traffic_epoch"


def test_expired_history_or_reversed_clock_cannot_keep_a_cap():
    p = planner()
    p.step(observation(), 8.2)
    assert p.step(observation(time_s=1.0), 8.2)["reason"] == "observation_gap"
    assert p.step(observation(time_s=0.5), 8.2)["reason"] == "clock_reversed"


@pytest.mark.parametrize("bad", [math.nan, math.inf, -1.0])
def test_invalid_own_state_is_unavailable(bad):
    assert planner().step(observation(speed_mps=bad), 8.2)["cap_mps"] is None


def test_stronger_acc_stop_wins_over_route_proposal():
    p = planner()
    p.step(observation(), 8.2)
    assert p.step(observation(time_s=0.05), 0.0)["cap_mps"] is None


def test_ramp_settles_without_terminal_jerk_spike():
    p = planner()
    p.cap = 8.0
    previous = 8.0
    a = 0.0
    for i in range(400):
        p._slew(6.0, 0.05)
        assert abs(p.cap_accel - a) <= 0.7 * 0.05 + 1e-9
        assert abs(p.cap_accel) <= 0.6 + 1e-9
        assert 6.0 - 1e-5 <= p.cap <= previous + 1e-6
        previous, a = p.cap, p.cap_accel
    assert abs(p.cap - 6.0) < 1e-4


def test_same_epoch_request_cancellation_cannot_reuse_cached_cap():
    p = planner()
    o = observation()
    p.step(o, 8.2)
    assert p.step(replace(o, requested=False), 8.2)["cap_mps"] is None


@pytest.mark.parametrize("actor_id", ["alongside", "target-rear", "own-rear", "own-front"])
def test_unmodeled_scripted_traffic_cannot_trigger_gap_creation(actor_id):
    o = observation()
    o = replace(
        o, actors=tuple(replace(a, reactive=False) if a.id == actor_id else a for a in o.actors)
    )
    r = planner().step(o, 8.2)
    assert r["cap_mps"] is None and r["reason"] == "unsupported_traffic_reaction"
