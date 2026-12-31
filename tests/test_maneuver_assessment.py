"""A current safe gap is not a certificate for a whole speed/path candidate."""
from dataclasses import replace
import math
import pickle

import pytest

from av_stack.lane_change_reference import LaneChangePath
from behavior.exit_yield import ExitYieldPlanner
from behavior.lane_change import (
    LaneChangeConfig,
    LaneTraffic,
    change_duration_s,
    mobil_terms,
    in_lane_path_fraction,
)
from behavior.maneuver_assessment import AssessmentActor, SpeedKnot, SpeedRamp, assess, bounds
from behavior.matching_reference import matching_reference


def constant(speed=12.0, horizon=12.0):
    return SpeedRamp((SpeedKnot(0.0, speed, 0.0), SpeedKnot(horizon, speed, 0.0)))


def inputs(**changes):
    cfg = LaneChangeConfig(
        enabled=True, tracking_overhead_ratio=0.5, in_time_prediction="idm_following"
    )
    duration, _ = change_duration_s(cfg, 3.6, 12.0, ((0, 0), (1000, 0)))
    path = LaneChangePath.minimum_jerk(300, 0, 3.6, duration * 12, 1, 2, design_speed_mps=12)
    result = dict(
        ramp=constant(),
        path=path,
        actors=(),
        cfg=cfg,
        lane_count=3,
        lane_width_m=3.6,
        station_bound_m=0.0,
        lateral_bound_m=0.0,
        deadline_station_m=700.0,
        crossing_permitted=True,
        source_verified=True,
        reference_accel_limit_mps2=3.0,
        reference_jerk_limit_mps3=0.7,
        free_flow_mps=12.0,
        straight_road=True,
    )
    result.update(changes)
    return result


def actor(station=350, speed=12, **changes):
    a = AssessmentActor("target", 2, station, speed, 12, 0, 0)
    return replace(a, **changes)


def test_exact_constant_jerk_distance_and_arrival():
    ramp = SpeedRamp((SpeedKnot(0, 2, 0), SpeedKnot(2, 4, 2)))
    assert ramp.at(1) == pytest.approx((2 + 1 / 6, 2.5, 1))
    assert ramp.at(2) == pytest.approx((4 + 8 / 6, 4, 2))
    assert ramp.arrival(2 + 1 / 6) == pytest.approx(1)
    assert ramp.arrival(100) is None
    with pytest.raises(ValueError):
        ramp.at(2.1)


def test_positive_is_conditional_and_inputs_are_immutable():
    args = inputs(actors=(actor(station=400), actor(station=200, id="rear")))
    before = pickle.dumps(args)
    result = assess(**args)
    assert result["profile_result"] == "conditional_pass"
    assert result["command_authority"] is False
    assert result["whole_maneuver_feasibility"] == "not_evaluated"
    for key in (
        "future_error_growth",
        "vehicle_speed_tracking",
        "recovery",
        "execution_confirmation",
    ):
        assert result["checks"][key]["status"] == "not_evaluated"
    assert pickle.dumps(args) == before
    assert assess(**args) == result


def test_same_path_has_different_arrival_under_actual_speed_profile():
    fast = assess(**inputs())
    slow = assess(**inputs(ramp=constant(4)))
    assert fast["checks"]["target_lane_time"]["status"] == "pass"
    assert slow["checks"]["target_lane_time"]["status"] == "fail"
    assert slow["checks"]["profile_completion"]["status"] == "fail"


def test_existing_in_lane_ruler_is_distinct_from_rotated_body_containment():
    args = inputs()
    result = assess(**args)
    expected = in_lane_path_fraction(args["cfg"], 3.6) * args["path"].length_m / 12
    assert result["metrics"]["target_lane_time_s"] == pytest.approx(expected)
    assert result["metrics"]["whole_body_target_time_upper_s"] > expected
    assert "whole_body_time" not in result["checks"]


def test_reference_jerk_limit_uses_the_same_ramp():
    ramp = SpeedRamp((SpeedKnot(0, 8, 0), SpeedKnot(1, 8.5, 1), SpeedKnot(12, 19.5, 1)))
    result = assess(**inputs(ramp=ramp))
    assert result["checks"]["reference_jerk"]["status"] == "fail"


def test_left_and_right_paths_share_the_same_assessment():
    args = inputs()
    right = assess(**args)
    args["path"] = replace(args["path"], to_lane=0, y1=-3.6)
    left = assess(**args)
    assert left == right


def test_current_gap_pass_becomes_unsafe_during_deceleration():
    tr = LaneTraffic()
    tr.add(2, 45.535, 12, ahead=False)
    cfg = inputs()["cfg"]
    assert mobil_terms(cfg, 12, 12, 1, 2, tr).safe
    ramp = SpeedRamp((SpeedKnot(0, 12, -1), SpeedKnot(6, 6, -1), SpeedKnot(12, 0, -1)))
    result = assess(**inputs(ramp=ramp, actors=(actor(station=250),)))
    assert result["checks"]["traffic_braking"]["status"] == "fail"
    assert result["checks"]["traffic_braking"]["time_s"] > 0


def test_fast_target_rear_is_rejected():
    result = assess(**inputs(actors=(actor(station=270, speed=22),)))
    assert result["profile_result"] == "blocked"
    assert result["checks"]["traffic_braking"]["status"] == "fail"


def test_ego_overspeed_does_not_raise_its_own_free_flow_target():
    result = assess(**inputs(ramp=constant(16), actors=(actor(station=500, speed=16, lane=1),)))
    assert result["checks"]["traffic_braking"]["status"] == "fail"


def test_follower_desired_speed_is_not_replaced_by_egos_free_flow():
    result = assess(**inputs(actors=(actor(station=200, speed=12, desired_speed_mps=6, lane=1),)))
    assert result["checks"]["traffic_braking"]["status"] == "fail"


def test_interval_checks_catch_actor_crossing_between_sparse_knots():
    # At the endpoints the cars are separated longitudinally; at the middle
    # they share a station while the entire body is still in its origin lane.
    result = assess(**inputs(actors=(actor(station=250, speed=32, lane=1),)))
    assert result["checks"]["reference_body_clearance"]["status"] == "fail"
    assert result["metrics"]["minimum_body_gap_lower_m"] < 0


def test_rotated_body_enters_target_band_before_center_crosses_divider():
    args = inputs()
    path = args["path"]
    # A stationary alongside actor conflicts during initial target-lane body
    # overlap; checking only the ego centre's lane would miss the overlap.
    t = path.length_m * 0.47 / 12
    assert path.offset(300 + 12 * t) < 3.6 / 2
    station = 300 + 12 * t
    result = assess(**inputs(actors=(actor(station=station, speed=0),)))
    assert result["checks"]["reference_body_clearance"]["status"] == "fail"


def test_old_lane_follower_is_checked_while_body_overlaps_old_lane():
    result = assess(**inputs(actors=(actor(station=280, speed=24, lane=1),)))
    assert result["checks"]["traffic_braking"]["status"] == "fail"


def test_mixed_lateral_acceleration_term_is_in_upper_bound():
    args = inputs()
    ramp = SpeedRamp((SpeedKnot(0, 4, 1), SpeedKnot(8, 12, 1)))
    result = assess(**inputs(ramp=ramp))
    path = args["path"]
    sample = 4.0
    distance, speed, accel = ramp.at(sample)
    exact = (
        abs(
            path.slope_rate(path.u0 + distance) * speed**2
            + path.slope(path.u0 + distance) * accel
        )
        * 1.5
    )
    assert result["metrics"]["lateral_acceleration_upper_mps2"] >= exact
    assert abs(path.slope(path.u0 + distance) * accel) > 0


@pytest.mark.parametrize(
    "change,key",
    [
        ({"crossing_permitted": False}, "mapped_crossing"),
        ({"deadline_station_m": 320.0}, "deadline"),
        ({"reference_accel_limit_mps2": 0.1}, "reference_acceleration"),
    ],
)
def test_existing_limits_are_not_relaxed(change, key):
    ramp = SpeedRamp((SpeedKnot(0, 8, 0.5), SpeedKnot(12, 14, 0.5)))
    result = assess(**inputs(ramp=ramp, **change))
    assert result["checks"][key]["status"] == "fail"


@pytest.mark.parametrize("change", [{"source_verified": False}, {"straight_road": False}])
def test_unknown_source_or_unsupported_road_is_unavailable(change):
    result = assess(**inputs(**change))
    assert result["profile_result"] == "unavailable" and result["checks"] == {}


@pytest.mark.parametrize(
    "knots",
    [
        (SpeedKnot(0, 8, 0), SpeedKnot(0, 8, 0)),
        (SpeedKnot(1, 8, 0), SpeedKnot(2, 8, 0)),
        (SpeedKnot(0, 8, 0), SpeedKnot(2, 9, 0)),
        (SpeedKnot(0, math.nan, 0), SpeedKnot(2, 9, 0)),
        (SpeedKnot(0, 1, -3), SpeedKnot(2, 1, 3)),
    ],
)
def test_invalid_profiles_cannot_be_assessed(knots):
    with pytest.raises(ValueError):
        SpeedRamp(knots)


def test_duplicate_identity_and_missing_error_bounds_are_rejected():
    with pytest.raises(ValueError):
        assess(**inputs(actors=(actor(), actor())))
    with pytest.raises(ValueError):
        assess(**inputs(station_bound_m=None))


def test_declared_future_error_growth_can_only_reduce_clearance():
    a = actor(station=410)
    nominal = assess(**inputs(actors=(a,)))
    bounded = assess(
        **inputs(actors=(replace(a, process_accel_bound_mps2=1),), own_process_accel_bound_mps2=0.5)
    )
    assert (
        bounded["metrics"]["minimum_body_gap_lower_m"]
        < nominal["metrics"]["minimum_body_gap_lower_m"]
    )
    assert bounded["whole_maneuver_feasibility"] == "not_evaluated"


def test_polynomial_extrema_include_an_interior_conflict():
    assert bounds((2, -4, 1), 0, 4) == pytest.approx((-2, 2))


def test_matching_forecast_uses_exact_production_slew_without_mutation():
    cfg = inputs()["cfg"]
    p = ExitYieldPlanner(cfg, reference_accel_mps2=0.6, reference_jerk_mps3=0.7)
    p.cap = 6.1
    p.cap_accel = -0.12
    before = pickle.dumps(p)
    ramp = matching_reference(
        cfg,
        cap_mps=p.cap,
        cap_accel_mps2=p.cap_accel,
        match_mps=8,
        reference_accel_mps2=0.6,
        reference_jerk_mps3=0.7,
        horizon_s=6,
        dt=0.1,
    )
    assert pickle.dumps(p) == before
    for knot in ramp.knots[1:]:
        p._slew(8, 0.1)
        assert (knot.speed_mps, knot.acceleration_mps2) == pytest.approx(
            (p.cap, p.cap_accel), abs=1e-12
        )
    assert ramp.knots[-1].speed_mps > 7.9
