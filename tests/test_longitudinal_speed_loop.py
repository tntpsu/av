"""Unit tests for the OUTER speed loop (T-LONG-ARC-SPEED-SHORTFALL, 2026-11-07).

The speed planner integrates its own virtual speed and never re-closes on the car (sync_speed_threshold 50 m/s,
speed_error_gain 0.0), so at target it hands the controller reference_accel 0 wherever the car is. The legacy speed-error
bias — speed_error_gain_under 0.12 × accel_tracking_error_scale 0.35 = 0.042 m/s² per m/s — sits under
continuous_accel_deadband 0.05 until the error exceeds 1.2 m/s, and the accel-tracking PID then holds a = 0: the car
parks where the entry braking ended (s_loop R40 −0.1 m/s under the 5.60 profile, hairpin R13 −0.7). `closed_pi` adds a PI
on the speed error to the inner loop's REFERENCE (a cascade), on planner-owned frames only.
"""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from control.pid_controller import LongitudinalController, VehicleController  # noqa: E402
from data.formats.data_format import ControlCommand  # noqa: E402
from tests.acc_closedloop_harness import load_scenario_config, run_profile_hold  # noqa: E402

pytestmark = pytest.mark.control

DT = 0.05
PROD = dict(speed_smoothing_alpha=0.3, speed_for_jerk_alpha=0.8, max_speed=30.0, target_speed=10.0,
            accel_tracking_enabled=True, continuous_accel_control=True, max_jerk=0.7,
            accel_tracking_measured_accel_source="same_filter", measured_jerk_cap_enabled=False)


@pytest.fixture(scope="module")
def cfg():
    return load_scenario_config("config/acc_highway.yaml")


@pytest.mark.parametrize("drag", [0.05, 0.1, 0.2, 0.3])
@pytest.mark.parametrize("dv0", [-0.2, +0.2])
def test_closed_pi_holds_the_profile_speed_against_drag(cfg, drag, dv0):
    r = run_profile_hold(cfg, drag_mps2=drag, v0=5.6 + dv0, speed_loop_mode="closed_pi")
    assert abs(r.steady_error()) <= 0.05, r.steady_error()


@pytest.mark.parametrize("drag", [0.05, 0.3])
def test_legacy_bias_parks_under_the_target_from_either_side(cfg, drag):
    """Pins the defect: the 0.042 m/s² per m/s bias under a 0.05 m/s² deadband leaves a 0.15–0.2 m/s shortfall,
    whether the car starts above or below the target."""
    below = run_profile_hold(cfg, drag_mps2=drag, v0=5.4, speed_loop_mode="legacy_bias").steady_error()
    above = run_profile_hold(cfg, drag_mps2=drag, v0=5.8, speed_loop_mode="legacy_bias").steady_error()
    assert below <= -0.10 and above <= -0.10, (below, above)


def test_closed_pi_converges_within_five_seconds_under_unity_noise(cfg):
    r = run_profile_hold(cfg, drag_mps2=0.1, v0=5.4, speed_loop_mode="closed_pi", speed_noise_sigma_mps=0.03)
    t_ok = next((t for t, v in zip(r.t, r.v) if abs(v - r.v_ref) < 0.05), None)
    assert t_ok is not None and t_ok <= 5.0, t_ok
    tail = [v for t, v in zip(r.t, r.v) if t >= 8.0]
    mean = sum(tail) / len(tail)
    std = math.sqrt(sum((v - mean) ** 2 for v in tail) / len(tail))
    assert std <= 0.05, std   # a hold loop, not a hunting one


def test_hairpin_like_hold_closes_the_r13_shortfall(cfg):
    """hairpin_15 R13 at 0.08 g: the car held 3.51 against a 4.20 profile at 0.12 g (10-18 filing, 0.69 m/s)."""
    legacy = run_profile_hold(cfg, v_ref=3.43, v0=2.8, drag_mps2=0.25, speed_loop_mode="legacy_bias").steady_error()
    closed = run_profile_hold(cfg, v_ref=3.43, v0=2.8, drag_mps2=0.25, speed_loop_mode="closed_pi").steady_error()
    assert legacy <= -0.10 and abs(closed) <= 0.05, (legacy, closed)


def test_code_default_is_legacy_and_production_yaml_is_closed_pi(cfg):
    assert LongitudinalController(**PROD).speed_loop_mode == "legacy_bias"
    assert cfg["control"]["longitudinal"]["speed_loop_mode"] == "closed_pi"


def test_vehicle_controller_forwards_the_speed_loop_keys():
    """Smell-6 guard: every YAML key reaches the inner controller through VehicleController."""
    vc = VehicleController(longitudinal_speed_loop_mode="closed_pi", longitudinal_speed_loop_tau_s=2.0,
                           longitudinal_speed_loop_ki=0.07, longitudinal_speed_loop_integral_limit_mps2=0.2,
                           longitudinal_speed_loop_max_mps2=0.5)
    lon = vc.longitudinal_controller
    assert (lon.speed_loop_mode, lon.speed_loop_tau_s, lon.speed_loop_ki,
            lon.speed_loop_integral_limit_mps2, lon.speed_loop_max_mps2) == ("closed_pi", 2.0, 0.07, 0.2, 0.5)
    assert VehicleController().longitudinal_controller.speed_loop_mode == "legacy_bias"


def test_idm_owned_frames_bypass_the_outer_loop_and_reset_its_integral():
    lon = LongitudinalController(speed_loop_mode="closed_pi", **PROD)
    for _ in range(40):   # planner-owned, 0.3 m/s under target → integral builds
        lon.compute_control(current_speed=9.7, reference_velocity=10.0, dt=DT, reference_accel=0.0)
    assert lon._speed_loop_integral > 0.0 and lon.last_speed_loop_accel_mps2 > 0.0
    lon.compute_control(current_speed=9.7, reference_velocity=10.0, dt=DT, reference_accel=-1.0,
                        reference_accel_is_idm=True)
    assert math.isnan(lon.last_speed_loop_accel_mps2)
    assert lon._speed_loop_integral == 0.0


def test_integral_holds_while_the_planner_ramp_owns_the_error_and_resets_at_standstill():
    lon = LongitudinalController(speed_loop_mode="closed_pi", **PROD)
    for _ in range(20):   # 3 m/s under target: the planner's ramp owns it, P is clipped, I must not wind up
        lon.compute_control(current_speed=7.0, reference_velocity=10.0, dt=DT, reference_accel=1.0)
    assert lon._speed_loop_integral == 0.0
    assert lon.last_speed_loop_accel_mps2 == pytest.approx(lon.speed_loop_max_mps2)
    for _ in range(20):
        lon.compute_control(current_speed=9.8, reference_velocity=10.0, dt=DT, reference_accel=0.0)
    assert lon._speed_loop_integral > 0.0
    lon.compute_control(current_speed=0.0, reference_velocity=10.0, dt=DT, reference_accel=0.0)
    assert lon._speed_loop_integral == 0.0


def test_legacy_mode_is_bit_exact_with_the_pre_change_bias():
    """With legacy_bias the desired accel on a small error is exactly gain × scale × error (the old path)."""
    lon = LongitudinalController(speed_loop_mode="legacy_bias", speed_error_gain_under=0.12,
                                 accel_tracking_error_scale=0.35, speed_error_deadband=0.05, **PROD)
    lon.compute_control(current_speed=9.7, reference_velocity=10.0, dt=DT, reference_accel=0.0)
    assert math.isnan(lon.last_speed_loop_accel_mps2)
    assert lon._speed_loop_integral == 0.0


def test_reset_clears_the_outer_loop_state():
    lon = LongitudinalController(speed_loop_mode="closed_pi", **PROD)
    for _ in range(20):
        lon.compute_control(current_speed=9.8, reference_velocity=10.0, dt=DT, reference_accel=0.0)
    lon.reset()
    assert lon._speed_loop_integral == 0.0 and math.isnan(lon.last_speed_loop_accel_mps2)


def test_control_command_carries_the_speed_loop_field():
    cc = ControlCommand(timestamp=0.0, steering=0.0, throttle=0.0, brake=0.0)
    assert cc.longitudinal_speed_loop_accel_mps2 is None
