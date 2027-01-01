"""Coupled actual-motion assessment witnesses and safety negatives."""
from dataclasses import replace
from copy import deepcopy

import pytest

from av_stack.config import load_config
from av_stack.lane_change_reference import LaneChangePath
from behavior.lane_change import LaneChangeConfig, mobil_terms, LaneTraffic
from behavior.coordinated_assessment import ErrorEnvelope, assess
from behavior.coordinated_assessment import polynomial_enclosure, quadratic_bounds
from behavior.maneuver_assessment import bounds
from behavior.exit_yield import YieldActor
from behavior.lane_change import abort_reachable, change_duration_s
import numpy as np


def scene(speed=8.0, accel=0.0, actors=(), horizon=12.0):
    cfg = LaneChangeConfig.from_config(load_config())
    path = LaneChangePath.minimum_jerk(300, 0, 3.6, 62, 1, 2, design_speed_mps=12, t0=10)
    trace = []
    for i in range(round(horizon / 0.05) + 1):
        t = 0.05 * i
        trace.append(
            dict(
                time_s=t,
                station_m=300 + speed * t + accel * t * t / 2,
                speed_mps=speed + accel * t,
                estop=False,
                actors=[
                    dict(
                        id=str(k),
                        lane=lane,
                        station_m=s + v * t + a * t * t / 2,
                        speed_mps=v + a * t,
                        desired_speed_mps=desired,
                    )
                    for k, (lane, s, v, a, desired) in enumerate(actors)
                ],
            )
        )
    return dict(
        prediction=dict(trace=trace),
        path=path,
        envelope=ErrorEnvelope(12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        cfg=cfg,
        lane_count=3,
        lane_width_m=3.6,
        lateral_bound_m=0.10,
        deadline_station_m=700,
        crossing_permitted=True,
        source_verified=True,
        free_flow_mps=12.0,
        straight_road=True,
    )


def test_same_actual_speed_timeline_drives_time_clearance_and_completion():
    kw = scene(actors=((2, 450, 8, 0, 9), (2, 200, 8, 0, 9)))
    original = deepcopy(kw)
    result = assess(**kw)
    assert result["result"] == "conditional_pass"
    assert result["metrics"]["completion_time_s"] > result["metrics"]["target_lane_time_s"]
    assert result["metrics"]["target_lane_time_s"] <= 5.5
    assert result["qualified_for_admission"] is False
    assert kw == original


def test_live_blocked_candidate_skips_unused_recovery_but_diagnostics_retain_it(monkeypatch):
    from tests.test_coordinated_prediction import scene as motion_scene
    from behavior.coordinated_options import evaluate
    import behavior.coordinated_options as options
    obs, owners = motion_scene()
    job = dict(input=obs, owners=owners)
    original = options.rollout
    calls = []
    def counted(*a, **kw):
        calls.append(1)
        return original(*a, **kw)
    monkeypatch.setattr(options, 'rollout', counted)
    kw = dict(envelope=scene()['envelope'], lateral_bound_m=.1,
        deadline_station_m=0, crossing_permitted=True)
    live = evaluate(job, **kw, skip_blocked_recovery=True)
    assert len(calls)==1 and live['primary']['result']=='blocked'
    assert live['recovery'] is None and live['recovery_kind']=='not_evaluated_primary_blocked'
    calls.clear()
    recorded = evaluate(job, **kw)
    assert len(calls)==2 and recorded['recovery'] is not None
    assert recorded['primary']==live['primary']


def test_live_passing_candidate_still_requires_a_separate_recovery(monkeypatch):
    from tests.test_coordinated_prediction import scene as motion_scene
    from behavior.coordinated_options import evaluate
    import behavior.coordinated_options as options
    obs, owners = motion_scene()
    obs = replace(obs, speed_mps=12., actors=(), cap_mps=None, cap_accel_mps2=0.,
        selected_lead_id=None, first_control=replace(obs.first_control,
            final_target_mps=12., reference_accel_mps2=0.))
    calls = []
    original = options.rollout
    def counted(*a, **kw):
        calls.append(1)
        return original(*a, **kw)
    monkeypatch.setattr(options, 'rollout', counted)
    result=evaluate(dict(input=obs,owners=owners), envelope=scene()['envelope'],
        lateral_bound_m=.1,deadline_station_m=700,crossing_permitted=True,skip_blocked_recovery=True)
    assert result['primary']['result']=='conditional_pass', result['primary']
    assert len(calls)==2 and result['recovery'] is not None


def test_accelerating_actual_motion_can_pass_where_constant_current_speed_fails():
    constant = assess(**scene(speed=6.5))
    accelerating = assess(**scene(speed=6.5, accel=0.4))
    assert constant["checks"]["target_lane_time"]["status"] == "fail"
    assert accelerating["checks"]["target_lane_time"]["status"] == "pass"


def test_current_safe_rear_becomes_unsafe_under_evolving_motion():
    kw = scene(actors=((2, 280, 8, 1, 15),))
    traffic = LaneTraffic()
    traffic.add(2, -15.5, 8, ahead=False)
    assert mobil_terms(kw["cfg"], 8, 12, 1, 2, traffic).safe
    frozen = assess(**scene(actors=((2, 280, 8, 0, 15),)))
    evolving = assess(**kw)
    assert frozen["result"] == "conditional_pass"
    assert evolving["result"] == "blocked"
    assert evolving["checks"]["traffic_braking"]["status"] == "fail"


def test_slowdown_is_checked_against_the_own_lane_follower():
    kw = scene(speed=8, accel=-0.6, actors=((1, 283, 8, 0, 12),))
    result = assess(**kw)
    assert result["checks"]["traffic_braking"]["status"] == "fail"


def test_gentle_slowdown_does_not_add_a_follower_veto_after_leaving_its_lane():
    result = assess(**scene(speed=8, accel=-0.15, actors=((1, 280, 8, 0, 9),)))
    assert result["checks"]["traffic_braking"]["status"] == "pass"


@pytest.mark.parametrize("fault", ["permission", "deadline", "road", "horizon", "uncertainty"])
def test_each_missing_complete_maneuver_condition_blocks(fault):
    kw = scene()
    if fault == "permission":
        kw["crossing_permitted"] = False
        check = "mapped_crossing"
    elif fault == "deadline":
        kw["deadline_station_m"] = 350
        check = "deadline"
    elif fault == "road":
        kw["lateral_bound_m"] = 3
        check = "road_body_clearance"
    elif fault == "horizon":
        kw = scene(horizon=3)
        check = "profile_completion"
    else:
        kw = scene(actors=((2, 340, 8, 0, 9),))
        kw["envelope"] = replace(kw["envelope"], actor_station_m=40)
        check = "body_clearance"
    assert assess(**kw)["checks"][check]["status"] == "fail"


@pytest.mark.parametrize("fault", ["missing_envelope", "identity", "motion", "source", "curve"])
def test_invalid_source_or_inconsistent_timeline_is_unknown_not_an_empty_gap(fault):
    kw = scene(actors=((2, 450, 8, 0, 9),))
    if fault == "missing_envelope":
        kw["envelope"] = None
    elif fault == "identity":
        kw["prediction"]["trace"][2]["actors"][0]["id"] = "other"
    elif fault == "motion":
        kw["prediction"]["trace"][2]["station_m"] += 1
    elif fault == "source":
        kw["source_verified"] = False
    else:
        kw["straight_road"] = False
    with pytest.raises(ValueError):
        assess(**kw)


def test_interval_optimization_preserves_continuous_polynomial_extrema():
    rng = np.random.default_rng(10)
    for degree in (2, 5):
        for _ in range(20):
            polynomial = rng.normal(size=degree + 1)
            start, end = sorted(rng.uniform(-2, 2, size=2))
            actual = polynomial_enclosure(polynomial)(start, end)
            assert actual == pytest.approx(bounds(polynomial, start, end), abs=1e-10)
            if degree == 2:
                assert quadratic_bounds(polynomial, start, end) == pytest.approx(actual, abs=1e-10)


def test_live_frozen_actors_and_recorded_actors_have_identical_assessment():
    kw = scene(actors=((2, 450, 8, 0, 9),))
    expected = assess(**kw)
    for point in kw["prediction"]["trace"]:
        point["actors"] = [YieldActor(**a, reactive=True) for a in point["actors"]]
    before = deepcopy(kw)
    assert assess(**kw) == expected
    assert kw == before


def test_a_safe_origin_hold_does_not_require_departure_or_full_return_completion():
    kw = scene(speed=0, horizon=3)
    kw["path"] = replace(kw["path"], y1=0, to_lane=1)
    kw["recovery"] = True
    for point in kw["prediction"]["trace"]:
        point["estop"] = True
    result = assess(**kw)
    assert result["result"] == "conditional_pass"
    assert result["checks"]["profile_completion"]["status"] == "not_applicable"
    assert "target_lane_time" not in result["checks"]


def test_a_return_cannot_enter_an_origin_lane_follower():
    kw = scene(speed=8, actors=((1, 296, 8, 0, 12),))
    kw.update(path=replace(kw["path"], y1=0, to_lane=1), recovery=True)
    result = assess(**kw)
    assert result["checks"]["body_clearance"]["status"] == "fail"


def test_two_phase_return_checks_continuous_turnaround_and_existing_phase_budgets():
    kw = scene(speed=8, horizon=8)
    path = kw["path"]
    station = path.u0 + 0.16 * path.length_m
    _, remaining = change_duration_s(kw["cfg"], 3.6, 12, None)
    reachable, _, _, back = abort_reachable(
        kw["cfg"], path, station, 0, 1, 3.6, 12, remaining, t=10
    )
    assert reachable
    for p in kw["prediction"]["trace"]:
        p["station_m"] += station - path.u0
    kw.update(path=back, recovery=True)
    result = assess(**kw)
    assert result["result"] == "conditional_pass", result
    # Extra body uncertainty can invalidate the same geometric recovery.
    kw["lateral_bound_m"] = 1.0
    assert assess(**kw)["checks"]["recovery_lane_containment"]["status"] == "fail"


def test_continuation_does_not_restart_the_original_in_lane_timer():
    kw = scene(speed=5)
    kw["continuation"] = True
    result = assess(**kw)
    assert result["checks"]["target_lane_time"]["status"] == "not_applicable"


def canceled_hold():
    kw = scene(actors=((1, 313, 8, 0, 9),))
    kw.update(path=replace(kw["path"], y1=0, to_lane=1), recovery=True)
    kw["prediction"]["future_yield_owner"] = "production_copy"
    for point in kw["prediction"]["trace"]:
        point["yield_state"] = "idle"
    return kw


def test_cancel_hold_retains_existing_acc_braking_owner_and_all_body_checks():
    kw = canceled_hold()
    assert assess(**kw)["checks"]["traffic_braking"]["status"] == "fail"
    kw["existing_acc_hold"] = True
    result = assess(**kw)
    assert result["result"] == "conditional_pass"
    assert result["checks"]["traffic_braking"]["status"] == "not_applicable"
    assert result["checks"]["body_clearance"]["status"] == "pass"
    kw["envelope"] = replace(kw["envelope"], actor_station_m=10)
    assert assess(**kw)["checks"]["body_clearance"]["status"] == "fail"


@pytest.mark.parametrize("fault", ["crossing", "yielding", "unknown_owner", "not_recovery"])
def test_only_proven_canceled_constant_lane_can_use_existing_acc_hold(fault):
    kw = canceled_hold()
    kw["existing_acc_hold"] = True
    if fault == "crossing":
        kw["path"] = scene()["path"]
    elif fault == "yielding":
        kw["prediction"]["trace"][2]["yield_state"] = "yielding"
    elif fault == "unknown_owner":
        kw["prediction"]["future_yield_owner"] = "matching_reference_only"
    else:
        kw["recovery"] = False
    with pytest.raises(ValueError, match="canceled production policy"):
        assess(**kw)
