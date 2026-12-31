"""Qualified timing replaces one prediction, preserving all admission gates."""
from dataclasses import replace

import pytest

from av_stack.config import load_config
from behavior.lane_change import (
    LaneChangeConfig,
    LaneChangeObservation,
    LaneChangePlanner,
    LaneTraffic,
    CoordinatedTiming,
    change_duration_s,
)


def candidate():
    cfg = LaneChangeConfig.from_config(load_config())
    o = LaneChangeObservation(
        10.0, 400.0, 6.5, 12.0, 3, 3.6, 1, 1, LaneTraffic(), permitted=True, mandatory_target_lane=2
    )
    o.traffic.add(1, 15.0, 6.5)
    duration, _ = change_duration_s(cfg, 3.6, 6.5, None)
    proof = CoordinatedTiming(10.0, 400.0, 6.5, 12.0, 1, 2, 3, 3.6, duration * 12.0, 5.4, "a" * 64)
    return cfg, o, proof


def test_model_time_obeys_the_original_bar_and_confirmation():
    cfg, o, proof = candidate()
    p = LaneChangePlanner(cfg)
    assert p.step(replace(o, coordinated_timing=proof)).reason == "confirming"
    o = replace(o, t=o.t + cfg.confirm_s, station_m=o.station_m + 6.5 * cfg.confirm_s)
    proof = replace(proof, time_s=o.t, station_m=o.station_m)
    assert p.step(replace(o, coordinated_timing=proof)).reason == "committed"
    assert p.last.in_lane_predicted_s == 5.4
    assert (
        LaneChangePlanner(cfg)
        .step(replace(o, coordinated_timing=replace(proof, in_lane_upper_s=5.6)))
        .reason
        == "infeasible_budget"
    )


@pytest.mark.parametrize(
    "fault",
    [
        "time",
        "station",
        "speed",
        "flow",
        "origin",
        "target",
        "lanes",
        "width",
        "length",
        "hash",
        "nan",
        "dict",
    ],
)
def test_stale_or_mismatched_timing_uses_the_existing_prediction(fault):
    cfg, o, proof = candidate()
    updates = {
        "time": dict(time_s=9.0),
        "station": dict(station_m=399.0),
        "speed": dict(speed_mps=7.0),
        "flow": dict(free_flow_mps=13.0),
        "origin": dict(origin_lane=0),
        "target": dict(target_lane=0),
        "lanes": dict(lane_count=4),
        "width": dict(lane_width_m=4.0),
        "length": dict(length_m=2.0),
        "hash": dict(qualification_sha256="bad"),
        "nan": dict(in_lane_upper_s=float("nan")),
    }
    bad = {} if fault == "dict" else replace(proof, **updates[fault])
    baseline = LaneChangePlanner(cfg).step(o)
    result = LaneChangePlanner(cfg).step(replace(o, coordinated_timing=bad))
    assert result.reason == baseline.reason == "infeasible_budget"
    assert result.in_lane_predicted_s == baseline.in_lane_predicted_s


@pytest.mark.parametrize("fault", ["permission", "speed", "current_gap", "regime"])
def test_valid_model_timing_does_not_bypass_other_owners(fault):
    cfg, o, proof = candidate()
    if fault == "permission":
        o = replace(o, permitted=False)
        expected = "not_permitted"
    elif fault == "speed":
        o = replace(o, speed_mps=5.9)
        proof = replace(proof, speed_mps=5.9)
        expected = "below_min_speed"
    elif fault == "current_gap":
        o.traffic.add(2, -2.0, 15.0, ahead=False)
        expected = "unsafe_follower"
    else:
        o = replace(o, regime_is_lmpc=False)
        expected = "regime_not_lmpc"
    assert LaneChangePlanner(cfg).step(replace(o, coordinated_timing=proof)).reason == expected
