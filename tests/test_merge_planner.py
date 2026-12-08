"""Advisory planning contracts and independent geometric negative controls."""
from dataclasses import replace
import json
import math

import numpy as np
import pytest

from av_stack.config import load_config
from behavior.lane_change import LaneChangeConfig, LaneChangePlanner, LaneChangeObservation
from behavior.merge_planner import (
    MergeActor,
    MergeExecutionReceipt,
    MergeGapPlanner,
    MergeObservation,
    MergeTrafficSnapshot,
    MergeWindow,
)
from behavior.route_intent import TrafficCoverage
from perception.lane_state import ObserverSettings
from trajectory.velocity_profiler import VelocityProfiler, VelocityProfilerConfig


def make_planner(*, window=None, curves=None, limits=None):
    config = load_config("config/acc_highway.yaml")
    lane = LaneChangeConfig.from_config(config)
    cfg = config["trajectory"]["velocity_profiler"]
    owner = VelocityProfiler(
        VelocityProfilerConfig(
            a_lat_max_mps2=lane.lateral_accel_budget_mps2,
            a_lon_accel_mps2=cfg["a_lon_accel_mps2"],
            a_lon_brake_mps2=cfg["a_lon_brake_mps2"],
            v_max_mps=12.0,
            min_speed_mps=3.0,
            sample_spacing_m=1.0,
            posted_limit_ceiling=True,
        )
    )
    base = owner.build_profile(curves or [], 400.0, False, limits=limits)
    window = window or MergeWindow(
        "ramp_to_main", "common-chart", "main", 0, 1, 2, 3.6, 100.0, 300.0, 295.0
    )
    planner = MergeGapPlanner(
        window,
        base,
        owner,
        lane,
        profile_frame_id="common-chart",
        max_input_age_s=ObserverSettings(
            **config["perception"]["lane_feedback"]["observer"]
        ).max_unobserved_s,
        ego_length_m=4.43,
    )
    return planner, base, owner, lane


def own(**changes):
    return replace(MergeObservation(10.0, 10.0, 100.0, 12.0, 12.0, "common-chart"), **changes)


def traffic(*actors, **changes):
    return replace(
        MergeTrafficSnapshot(
            "common-chart",
            "main",
            1,
            TrafficCoverage("gt_lane_table", 10.0, True, True, True, "unknown"),
            tuple(actors),
            source_lane_clear=True,
        ),
        **changes
    )


def test_known_empty_gap_is_useful_but_has_no_command_or_physical_authority():
    planner, *_ = make_planner()
    result = planner.evaluate(own(), traffic())
    assert result.state == "ready" and result.gap_clear and result.source_available
    assert result.speed_constraint_mps == 12 and result.lane_change_length_m > 40
    assert not result.command_authority and not result.physical_merge_qualified
    assert result.simulated_assistance and result.traffic_source == "gt_lane_table"
    json.dumps(result.as_record(), allow_nan=False)


def test_approach_uses_profile_and_never_claims_to_be_at_the_merge_early():
    planner, *_ = make_planner()
    result = planner.evaluate(own(station_m=0.0, speed_mps=8.0), traffic())
    assert result.state == "approach" and result.arrival_time_s > 8
    assert result.entry_station_m == 100 and result.entry_speed_mps <= 12
    assert result.speed_proposal.initial_acceleration_mps2() <= 2 + 1e-9


def test_observed_slow_flow_produces_a_real_lower_speed_gap_match():
    planner, *_ = make_planner()
    result = planner.evaluate(
        own(station_m=0.0, speed_mps=8.0),
        traffic(MergeActor("leader", 55.0, 8.0), MergeActor("follower", -40.0, 8.0)),
    )
    assert result.state == "approach" and result.gap_clear
    assert result.speed_constraint_mps == pytest.approx(8.0)
    assert result.slot == ("leader", "follower") and result.safety_margin_mps2 >= 0


@pytest.mark.parametrize(
    "actor",
    [
        MergeActor("alongside", 100.0, 12.0),
        MergeActor("fast-follower", 85.0, 25.0),
        MergeActor("stopped-leader", 125.0, 0.0),
        MergeActor("crossing", 70.0, 24.0),
    ],
)
def test_body_overlap_fast_followers_and_stopped_queue_never_become_ready(actor):
    planner, *_ = make_planner()
    result = planner.evaluate(own(), traffic(actor))
    assert result.state == "wait" and not result.gap_clear
    assert result.safe_hold_feasible and result.speed_constraint_mps == 0


def test_forward_gap_claim_is_not_trusted():
    planner, *_ = make_planner()
    empty = traffic()
    claimed = replace(empty.coverage, gap="clear")
    result = planner.evaluate(
        own(), traffic(MergeActor("alongside", 100.0, 12.0), coverage=claimed)
    )
    assert result.state == "wait" and not result.gap_clear


@pytest.mark.parametrize("field", ["front", "side", "rear"])
def test_missing_coverage_cannot_be_interpreted_as_empty_road(field):
    planner, *_ = make_planner()
    snapshot = traffic()
    result = planner.evaluate(
        own(), replace(snapshot, coverage=replace(snapshot.coverage, **{field: False}))
    )
    assert result.state == "unavailable" and not result.source_available and not result.gap_clear


@pytest.mark.parametrize("epoch", [9.0, 10.01, None])
def test_stale_future_or_missing_traffic_epoch_is_rejected(epoch):
    planner, *_ = make_planner()
    snapshot = traffic()
    result = planner.evaluate(
        own(), replace(snapshot, coverage=replace(snapshot.coverage, observed_time_s=epoch))
    )
    assert result.state == "unavailable" and not result.gap_clear


@pytest.mark.parametrize(
    "changes", [{"frame_id": "other"}, {"road_id": "ramp"}, {"lane": 0}, {"lane": True}]
)
def test_cross_road_and_frame_mismatches_are_unavailable(changes):
    planner, *_ = make_planner()
    result = planner.evaluate(own(), traffic(**changes))
    assert result.state == "unavailable" and not result.gap_clear


@pytest.mark.parametrize(
    "changes",
    [
        {"source_available": False},
        {"source_available": 1},
        {"observed_time_s": 9.0},
        {"observed_time_s": 10.01},
        {"frame_id": "other"},
        {"speed_mps": float("nan")},
        {"station_m": float("inf")},
        {"time_s": True},
    ],
)
def test_bad_own_state_has_no_readiness_or_feasible_profile_claim(changes):
    planner, *_ = make_planner()
    result = planner.evaluate(own(**changes), traffic())
    assert result.state == "unavailable" and not result.source_available and not result.gap_clear
    assert result.speed_proposal is None and not result.safe_hold_feasible
    json.dumps(result.as_record(), allow_nan=False)


@pytest.mark.parametrize(
    "actors",
    [
        (MergeActor("same", 0, 10), MergeActor("same", 200, 10)),
        (MergeActor("", 100, 10),),
        (MergeActor("a", math.nan, 10),),
        (MergeActor("a", 100, -1),),
        (MergeActor("a", 100, True),),
        (MergeActor("a", 100, 10, 0),),
    ],
)
def test_invalid_actor_batches_fail_closed(actors):
    planner, *_ = make_planner()
    result = planner.evaluate(own(), traffic(*actors))
    assert result.state == "unavailable" and not result.gap_clear


def test_actor_order_does_not_change_the_selected_gap():
    planner, *_ = make_planner()
    actors = (MergeActor("ahead", 300, 12), MergeActor("behind", -100, 12))
    a = planner.evaluate(own(), traffic(*actors))
    b = planner.evaluate(own(), traffic(*reversed(actors)))
    assert a.as_record() == b.as_record()


def test_input_profiles_and_shared_owner_limits_are_not_mutated():
    planner, base, owner, lane = make_planner()
    before = base.speeds_mps.copy()
    planner.evaluate(own(), traffic(MergeActor("block", 100, 12)))
    assert np.array_equal(base.speeds_mps, before)
    assert owner.config.v_max_mps == 12 and lane.tracking_overhead_ratio == 0.5
    base.speeds_mps[:] = 0
    assert (
        planner.evaluate(
            own(time_s=11, observed_time_s=11),
            traffic(coverage=TrafficCoverage("gt_lane_table", 11, True, True, True)),
        ).state
        == "ready"
    )


def test_permission_and_short_merge_window_are_real_negative_controls():
    planner, *_ = make_planner(
        window=MergeWindow(
            "ramp_to_main", "common-chart", "main", 0, 1, 2, 3.6, 100, 300, 295, False
        )
    )
    assert planner.evaluate(own(), traffic()).state == "wait"
    planner, *_ = make_planner(
        window=MergeWindow("ramp_to_main", "common-chart", "main", 0, 1, 2, 3.6, 100, 120, 119)
    )
    result = planner.evaluate(own(), traffic())
    assert result.state != "ready" and not result.gap_clear


def test_too_late_hold_is_reported_infeasible_without_an_impossible_stop_promise():
    planner, *_ = make_planner()
    result = planner.evaluate(own(station_m=290.0), traffic(MergeActor("block", 290, 12)))
    assert result.state == "unavailable" and result.reason == "safe_hold_unreachable"
    assert not result.safe_hold_feasible and result.speed_proposal is None


def test_an_interior_posted_limit_remains_a_ceiling():
    planner, base, *_ = make_planner(limits=[{"start_m": 0, "end_m": 400, "v_limit_mps": 9.0}])
    result = planner.evaluate(own(speed_mps=9.0, free_flow_speed_mps=9.0), traffic())
    assert result.state == "ready" and result.entry_speed_mps <= 9
    assert max(result.speed_proposal.speeds_mps) <= 9


def test_gap_evidence_preserves_its_original_age():
    planner, *_ = make_planner()
    snapshot = traffic(coverage=TrafficCoverage("gt_lane_table", 9.9, True, True, True))
    a = planner.evaluate(own(), snapshot)
    b = planner.evaluate(own(time_s=10.2, observed_time_s=10.2), snapshot)
    assert a.state == "ready" and a.traffic_age_s == pytest.approx(0.1)
    assert b.state == "unavailable" and not b.gap_clear


def test_conflicting_or_reversed_traffic_epochs_are_not_new_gap_evidence():
    planner, *_ = make_planner()
    assert planner.evaluate(own(), traffic()).state == "ready"
    conflict = planner.evaluate(own(), traffic(MergeActor("new", 300, 12)))
    assert conflict.state == "unavailable" and not conflict.gap_clear
    reversed_epoch = planner.evaluate(
        own(time_s=10.05, observed_time_s=10.05),
        traffic(coverage=TrafficCoverage("gt_lane_table", 9.99, True, True, True)),
    )
    assert reversed_epoch.state == "unavailable" and not reversed_epoch.gap_clear


def test_own_epoch_conflicts_and_forged_free_flow_are_rejected():
    planner, *_ = make_planner()
    assert planner.evaluate(own(), traffic()).state == "ready"
    assert planner.evaluate(own(station_m=101), traffic()).state == "unavailable"
    planner, *_ = make_planner()
    assert planner.evaluate(own(free_flow_speed_mps=100), traffic()).state == "unavailable"


def execution_at_commit():
    planner, _, _, lane = make_planner()
    executor = LaneChangePlanner(lane)
    for t in [10.0, 10.5, 11.0]:
        obs = own(time_s=t, observed_time_s=t, station_m=100 + 12 * (t - 10))
        snapshot = traffic(coverage=TrafficCoverage("gt_lane_table", t, True, True, True))
        assert planner.evaluate(obs, snapshot).state == "ready"
        decision = executor.step(
            LaneChangeObservation(
                t,
                obs.station_m,
                12,
                12,
                2,
                3.6,
                0,
                0,
                planner.lane_traffic(obs, snapshot),
                permitted=True,
                mandatory_target_lane=1,
            )
        )
    assert decision.reason == "committed"
    return planner, obs, snapshot, decision


@pytest.mark.parametrize(
    "changes", [{"connection_id": "wrong"}, {"time_s": 12.0}, {"source": "unverified_executor"}]
)
def test_execution_requires_current_matching_attribution(changes):
    planner, obs, snapshot, decision = execution_at_commit()
    receipt = MergeExecutionReceipt("ramp_to_main", obs.time_s, decision)
    result = planner.evaluate(obs, snapshot, execution=replace(receipt, **changes))
    assert result.state == "unavailable" and not result.command_authority
    assert planner.evaluate(obs, snapshot, execution=receipt).state == "executor_changing"


def test_a_bad_first_receipt_cannot_arm_a_later_unmatched_execution():
    planner, obs, snapshot, decision = execution_at_commit()
    bad = MergeExecutionReceipt("ramp_to_main", obs.time_s, replace(decision, target_lane=0))
    assert planner.evaluate(obs, snapshot, execution=bad).state == "unavailable"
    unmatched = replace(bad, decision=replace(decision, reason="changing"))
    assert planner.evaluate(obs, snapshot, execution=unmatched).state == "unavailable"
    good = replace(bad, decision=decision)
    assert planner.evaluate(obs, snapshot, execution=good).state == "executor_changing"
    assert planner.evaluate(obs, snapshot).state == "unavailable"


def test_reference_paths_cannot_silently_change_mid_execution():
    planner, obs, snapshot, decision = execution_at_commit()
    assert (
        planner.evaluate(
            obs, snapshot, execution=MergeExecutionReceipt("ramp_to_main", obs.time_s, decision)
        ).state
        == "executor_changing"
    )
    changed = replace(
        decision, reason="changing", path=replace(decision.path, u0=decision.path.u0 + 1)
    )
    result = planner.evaluate(
        obs, snapshot, execution=MergeExecutionReceipt("ramp_to_main", obs.time_s, changed)
    )
    assert result.state == "unavailable"


@pytest.mark.parametrize(
    "changes",
    [
        {"length_m": math.nan},
        {"length_m": -1.0},
        {"from_lane": 1},
        {"to_lane": 0},
        {"y0": 0.0},
        {"y1": 0.0},
    ],
)
def test_initial_execution_rejects_malformed_or_wrong_lane_path(changes):
    planner, obs, snapshot, decision = execution_at_commit()
    forged = replace(decision, path=replace(decision.path, **changes))
    receipt = MergeExecutionReceipt("ramp_to_main", obs.time_s, forged)
    assert planner.evaluate(obs, snapshot, execution=receipt).state == "unavailable"


@pytest.mark.parametrize("changes", [{"y1": 0.0}, {"slope0": 0.1}])
def test_same_extent_path_cannot_silently_change_shape(changes):
    planner, obs, snapshot, decision = execution_at_commit()
    receipt = MergeExecutionReceipt("ramp_to_main", obs.time_s, decision)
    assert planner.evaluate(obs, snapshot, execution=receipt).state == "executor_changing"
    forged = replace(decision, reason="changing", path=replace(decision.path, **changes))
    assert (
        planner.evaluate(obs, snapshot, execution=replace(receipt, decision=forged)).state
        == "unavailable"
    )


def test_actual_body_lengths_affect_readiness():
    planner, *_ = make_planner()
    assert planner.evaluate(own(), traffic(MergeActor("car", 140, 12))).state == "ready"
    planner, *_ = make_planner()
    assert planner.evaluate(own(), traffic(MergeActor("bus", 140, 12, 30))).state == "wait"


def test_left_and_right_merge_directions_have_identical_clear_gap_rules():
    planner, *_ = make_planner(
        window=MergeWindow("ramp_to_main", "common-chart", "main", 1, 0, 2, 3.6, 100, 300, 295)
    )
    result = planner.evaluate(own(), traffic(lane=0))
    assert result.state == "ready" and result.gap_clear


def test_between_node_interior_overlap_is_not_missed_by_endpoint_checks():
    planner, _, owner, lane = make_planner()
    coarse = VelocityProfiler(replace(owner.config, sample_spacing_m=100))
    base = coarse.build_profile([], 400, False)
    planner = MergeGapPlanner(
        planner.window,
        base,
        coarse,
        lane,
        profile_frame_id="common-chart",
        max_input_age_s=0.2,
        ego_length_m=4.43,
    )
    obs = own(speed_mps=8.0)
    snapshot = traffic(MergeActor("follower", 93, 9.5))
    coverage = planner._sources(obs, snapshot)
    candidate, reason = planner._candidate(obs, snapshot, coverage, 12.0)
    assert candidate is None and reason == "forecast_body_overlap_or_crossing"
    # Independent quadratic: ego8→12over100m, follower9.5m/s starts7mback.
    # Both ends can be separated while an interior point overlaps the body.
    endpoint_speed = 8 + (12 - 8) * (61.75 / 100)
    acceleration = (endpoint_speed**2 - 8**2) / (2 * 61.75)
    end_time = 2 * 61.75 / (8 + endpoint_speed)
    vertex = 1.5 / acceleration

    def delta(t):
        return -7 + 1.5 * t - 0.5 * acceleration * t * t

    assert delta(0) < -4.43 and delta(end_time) < -4.43 and abs(delta(vertex)) < 4.43


def test_untyped_missing_inputs_fail_closed_without_raising():
    planner, *_ = make_planner()
    assert planner.evaluate(None, traffic()).state == "unavailable"
    assert planner.evaluate(own(), None).state == "unavailable"


def test_an_upcoming_posted_limit_bounds_the_requested_merge_speed():
    planner, *_ = make_planner(limits=[{"start_m": 100, "end_m": 400, "v_limit_mps": 9.0}])
    result = planner.evaluate(own(station_m=0.0, speed_mps=8.0), traffic())
    assert result.state == "approach" and result.speed_constraint_mps <= 9
    assert result.entry_speed_mps <= 9


@pytest.mark.parametrize("clear", [False, None, 1])
def test_unknown_or_occupied_source_ramp_does_not_inherit_target_lane_clearance(clear):
    planner, *_ = make_planner()
    result = planner.evaluate(own(), traffic(source_lane_clear=clear))
    assert result.state == "unavailable" and not result.gap_clear
    assert not result.safe_hold_feasible and result.speed_proposal is None
