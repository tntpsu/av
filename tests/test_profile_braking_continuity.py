"""C38 moving-profile boundary in the live governor and the private forecast."""
from dataclasses import replace
import pickle

import numpy as np
import pytest

from behavior.coordinated_prediction import FirstControl, SpeedOwners, rollout
from control.speed_governor import SpeedGovernor, SpeedGovernorConfig
from tests.test_coordinated_prediction import scene
from trajectory.speed_planner import SpeedPlannerConfig
from trajectory.velocity_profiler import VelocityProfile, VelocityProfiler, VelocityProfilerConfig


def governor(**changes):
    config = SpeedGovernorConfig(speed_owner_mode="unified_profile")
    result = SpeedGovernor(
        replace(config, **changes),
        SpeedPlannerConfig(max_jerk=0.5, cap_tracking_enabled=True, sync_under_target=False),
    )
    # Last planner state of the original opening-gap keep-lane forecast.
    result.speed_planner.reset(10.058228496388175, 0.0)
    result.speed_planner._last_accel = -1.3818150318530678
    return result


def advance(gov, time, target, slope, *, limit=12.0, shadow=False):
    return gov.compute_target_speed(
        track_speed_limit=limit, curvature=0.0, preview_curvature=None,
        perception_horizon_m=20.0, current_speed=9.7808, timestamp=time,
        profile_speed=target, profile_accel_mps2=slope, profile_shadow_mode=shadow,
    )


@pytest.mark.parametrize("delta", [-1e-4, 0.0, 1e-4])
def test_original_braking_step_on_both_sides_of_the_clamp(delta):
    # The recorded cap was just 0.00000965 m/s above the unconstrained step.
    cap = 9.99038314819336 + delta
    out = advance(governor(), 0.0500107, cap, -1.399)
    assert out.target_speed == pytest.approx(cap)
    assert -1.36 < out.planned_accel < -1.35
    assert abs(out.planned_jerk) <= 0.5 + 1e-9


@pytest.mark.parametrize("acceleration", [None, 0.0, 1.0, np.nan, np.inf, -np.inf])
def test_no_deceleration_carry_without_a_finite_falling_profile(acceleration):
    out = advance(governor(), 0.05, 10.0, acceleration)
    assert out.target_speed == 10.0
    assert out.planned_accel == 0.0


def test_only_the_binding_profile_can_supply_deceleration():
    assert advance(governor(), 0.05, 10.0, -0.3).planned_accel == -0.3
    assert advance(governor(), 0.05, 10.1, -0.3, limit=10.0).planned_accel == 0.0
    assert advance(governor(), 0.05, 10.0, -0.3, limit=10.0, shadow=True).planned_accel == 0.0
    legacy = governor(speed_owner_mode="legacy_chain", speed_planner_speed_limit_bias=0.0)
    assert advance(legacy, 0.05, 10.0, -0.3).planned_accel == 0.0


@pytest.mark.parametrize("target", [9.99, 10.0])
@pytest.mark.parametrize("next_speed", [10.2, None, "level"])
def test_end_or_withdrawal_of_braking_does_not_drag_speed_down(target, next_speed):
    gov = governor()
    assert advance(gov, 0.05, target, -1.4).planned_accel < -1.3
    result = advance(gov, 0.1, target if next_speed == "level" else next_speed, 0.0)
    assert result.target_speed >= target
    assert result.planned_accel >= 0.0


def test_braking_continues_for_a_tighter_ceiling_after_profile_contact():
    gov = governor()
    advance(gov, 0.05, 10.0, -1.4)
    out = advance(gov, 0.1, 8.0, -1.0)
    assert out.target_speed <= 8.05
    assert out.planned_accel < -1.3


@pytest.mark.parametrize("target", [9.2, 9.95])
def test_slope_cannot_relax_braking_outside_the_hard_ceiling(target):
    regular = advance(governor(), 0.05, target, None)
    with_slope = advance(governor(), 0.05, target, -0.1)
    assert regular.planned_accel < -1.38
    assert regular.target_speed <= target + 0.05
    assert with_slope == regular


def test_cap_tracking_disabled_retains_the_original_clamp():
    gov = governor()
    gov.speed_planner.config.cap_tracking_enabled = False
    assert advance(gov, 0.05, 10.0, -1.4).planned_accel == 0.0


def profiler():
    return VelocityProfiler(VelocityProfilerConfig(1.0, 1.2, 1.8, 12., 3., 1.))


def test_spatial_acceleration_uses_same_segment_as_the_speed():
    p = VelocityProfile(np.array([0., 2., 6., 7.]), np.array([10., 10., 9., 10.]),
                        7., False, np.zeros(4), np.full(4, 12.))
    vp = profiler()
    for station, speed, accel in [(-1., 10., 0.), (1., 10., 0.), (2., 10., -2.5),
                                  (4., 9.5, -2.375), (6., 9., 9.), (8., 10., 0.)]:
        assert vp.lookup_speed_and_accel(p, station) == (speed, accel)
        assert vp.lookup_speed(p, station) == speed
    assert vp.lookup_speed_and_accel(replace(p, is_loop=True), 11.) == (9.5, -2.375)


def test_private_rollout_uses_active_profile_and_leaves_live_owners_untouched():
    obs, owners = scene()
    obs = replace(obs, actors=(), cap_mps=None, selected_lead_id=None,
                  first_control=FirstControl(10.0, -1.38, "FREE_FLOW", 0., False))
    vp = profiler()
    base = vp.build_profile([], 500., False)
    active = replace(base, speeds_mps=np.clip(10.05 - 0.1 * (base.stations_m - 300.), 8., 12.))
    owners["speed_owners"] = SpeedOwners(governor(), vp, base, active, 12., False)
    before = pickle.dumps(owners)
    result = rollout(obs, **owners, horizon_s=0.2)
    point = result["trace"][1]
    target, accel = vp.lookup_speed_and_accel(active, point["station_m"])
    assert point["target_mps"] == pytest.approx(target)
    assert point["reference_accel_mps2"] == pytest.approx(accel)
    assert accel < -0.9
    assert pickle.dumps(owners) == before


@pytest.mark.parametrize("clock", [
    ((0.05, 0.05),),  # forecast grid
    ((0.05, 0.02), (1/30, 0.06), (0.05, 0.06), (1/30, 0.02)),  # render and physics
])
def test_braking_approach_stays_continuous_across_clock_phase(clock):
    gov = governor()
    gov.speed_planner.reset(12.0, 0.0)
    vp = VelocityProfiler(replace(profiler().config, posted_limit_ceiling=True,
                                  j_lon_brake_mps3=0.5))
    profile = vp.build_profile([], 200., False, limits=[
        dict(start_m=0., end_m=100., v_limit_mps=12.),
        dict(start_m=100., end_m=200., v_limit_mps=6.5),
    ])
    t, station, speed = 0., 35., 12.
    acceleration = []
    for i in range(220):
        control_dt, physics_dt = clock[i % len(clock)]
        t += control_dt
        station += speed * physics_dt
        speed, slope = vp.lookup_speed_and_accel(profile, station)
        out = gov.compute_target_speed(
            track_speed_limit=12., curvature=0., preview_curvature=None,
            perception_horizon_m=20., current_speed=speed, timestamp=t,
            profile_speed=speed, profile_accel_mps2=slope, profile_shadow_mode=False,
        )
        assert speed <= out.target_speed <= speed + 0.05 + 1e-9
        acceleration.append(out.planned_accel)
    assert min(acceleration) < -1.4
    assert out.target_speed == 6.5
    assert acceleration[-1] == 0.
    # A reference can release at a knot, but never erase a full braking
    # ramp in one step. The one-metre segments here span at most 1/6.5 s.
    assert max(np.diff(acceleration)) < 0.25
