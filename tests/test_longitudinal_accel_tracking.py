"""Unit tests for the accel-tracking inner loop's acceleration measurement (T-ACC-G2-APPROACH-AUTHORITY-UNMASKED,
2026-11-04). The PID compared reference_accel against (this frame's 0.3-EMA speed − LAST frame's 0.8-EMA speed) / dt,
which is a·(lag_slow + 1 − lag_fast) ≈ 4.6·a, not an acceleration. One filter's consecutive values give a true quotient."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from control.pid_controller import LongitudinalController, VehicleController  # noqa: E402
from data.formats.data_format import ControlCommand  # noqa: E402

pytestmark = pytest.mark.control

DT = 0.05
PROD = dict(speed_smoothing_alpha=0.3, speed_for_jerk_alpha=0.8, max_speed=30.0, target_speed=10.0,
            accel_tracking_enabled=True, continuous_accel_control=True, max_jerk=0.7)


def _ramp(source, decel=-2.0, frames=40, v0=10.0):
    lon = LongitudinalController(accel_tracking_measured_accel_source=source, **PROD)
    seen = []
    for i in range(frames):
        v = max(0.0, v0 + decel * i * DT)
        lon.compute_control(current_speed=v, reference_velocity=v0 + decel * frames * DT, dt=DT, reference_accel=decel)
        seen.append(lon.last_accel_tracking_measured_mps2)
    return seen


def test_same_filter_measures_the_true_acceleration():
    seen = _ramp("same_filter")
    settled = seen[15:]
    assert all(abs(x - (-2.0)) < 0.2 for x in settled), settled[:5]


def test_legacy_cross_filter_is_scaled_by_the_lag_difference():
    """Pins the 2026-02-10 defect as history: lag(0.8 EMA) + 1 frame − lag(0.3 EMA) = 4 + 1 − 0.43 ≈ 4.6 frames."""
    seen = _ramp("cross_filter_legacy")
    ratio = sum(seen[15:]) / len(seen[15:]) / -2.0
    assert 3.5 <= ratio <= 5.5, ratio


def test_code_default_is_legacy_and_first_frame_is_zero():
    lon = LongitudinalController(**PROD)
    assert lon.accel_tracking_measured_accel_source == "cross_filter_legacy"
    assert math.isnan(lon.last_accel_tracking_measured_mps2)
    lon2 = LongitudinalController(accel_tracking_measured_accel_source="same_filter", **PROD)
    lon2.compute_control(current_speed=10.0, reference_velocity=10.0, dt=DT, reference_accel=0.0)
    assert lon2.last_accel_tracking_measured_mps2 == 0.0      # no previous frame yet
    lon2.reset()
    assert math.isnan(lon2.last_accel_tracking_measured_mps2)


def test_vehicle_controller_forwards_the_source():
    """Smell-6 guard: the YAML key must reach the inner controller through VehicleController."""
    vc = VehicleController(longitudinal_accel_tracking_measured_accel_source="same_filter")
    assert vc.longitudinal_controller.accel_tracking_measured_accel_source == "same_filter"
    assert VehicleController().longitudinal_controller.accel_tracking_measured_accel_source == "cross_filter_legacy"


def test_control_command_carries_the_measured_accel_field():
    cc = ControlCommand(timestamp=0.0, steering=0.0, throttle=0.0, brake=0.0)
    assert cc.longitudinal_accel_tracking_measured_mps2 is None


def _jerky_series(cap_enabled):
    """Brake-only deceleration with ±0.08 m/s speed jitter (Unity's 20 Hz speed is this noisy): the measured jerk is
    tens of m/s³ against max_jerk 0.7, so with the cap on the brake is scaled down on a large share of frames."""
    import random
    rng = random.Random(3)
    lon = LongitudinalController(accel_tracking_measured_accel_source="same_filter", measured_jerk_cap_enabled=cap_enabled,
                                 brake_rate_limit=1.0, throttle_rate_limit=1.0, **PROD)
    capped, brakes = 0, []
    for i in range(80):
        v = max(0.0, 10.0 - 2.0 * i * DT) + rng.gauss(0.0, 0.08)
        _, brake = lon.compute_control(current_speed=v, reference_velocity=0.0, dt=DT, reference_accel=-2.0)
        capped += int(lon.last_jerk_capped)
        brakes.append(brake)
    return capped, brakes


def test_measured_jerk_cap_scales_the_brake_on_speed_jitter_and_the_switch_retires_it():
    capped_on, brakes_on = _jerky_series(True)
    capped_off, brakes_off = _jerky_series(False)
    assert capped_on >= 15 and capped_off == 0, (capped_on, capped_off)
    assert sum(brakes_off[20:]) > sum(brakes_on[20:]), (sum(brakes_off[20:]), sum(brakes_on[20:]))


def test_measured_jerk_cap_code_default_is_legacy_and_forwarded():
    assert LongitudinalController().measured_jerk_cap_enabled is True
    assert VehicleController(longitudinal_measured_jerk_cap_enabled=False).longitudinal_controller.measured_jerk_cap_enabled is False

