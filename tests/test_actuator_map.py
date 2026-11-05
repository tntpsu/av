"""tools/actuator_map.py — the brake actuator map identification (T-ACC-BRAKE-ACTUATOR-SATURATION, 2026-11-04).

A proportional plant (decel = 5·b) must read 'proportional'; the WheelCollider step plant (any input → −4.5) must read
'STEP RESPONSE'; the per-frame mask shared by the hotspot / issue detector / layer flag must mark exactly the frames
where a small request was delivered hard.
"""
from __future__ import annotations

import numpy as np
import pytest

from tools import actuator_map as am


def _drive(step_plant: bool, *, n: int = 600, dt: float = 0.05, brake_level: float = 0.03):
    """Ego at ~5 m/s; a brake pulse of `brake_level` every 60 frames for 10 frames, throttle otherwise 0.1."""
    t = np.arange(n) * dt
    brake = np.zeros(n); throttle = np.full(n, 0.10)
    for k in range(0, n, 60):
        brake[k + 20:k + 30] = brake_level
        throttle[k + 20:k + 30] = 0.0
    v = np.empty(n); v[0] = 5.0
    for i in range(1, n):
        b = brake[i - 1]
        a = (7.0 * throttle[i - 1]) + ((-4.5 if b > 0 else 0.0) if step_plant else -am.PROPORTIONAL_DECEL_PER_UNIT_MPS2 * b)
        v[i] = max(0.0, v[i - 1] + a * dt)
    return v, t, brake, throttle


def test_proportional_plant_reads_proportional():
    v, t, b, th = _drive(step_plant=False)
    r = am.brake_response(v, t, b, th)
    assert r["step_response"] is False and r["small_request"]["n"] >= am.STEP_MIN_FRAMES
    assert r["small_request"]["p50"] == pytest.approx(-0.15, abs=0.05)       # 5 · 0.03
    assert r["coast"]["n"] == 0                                                # throttle never fully off while coasting
    assert "proportional" in r["summary"]
    assert not am.step_frames_mask(v, t, b, th).any()


def test_step_plant_reads_step_response_and_mask_marks_the_dips():
    v, t, b, th = _drive(step_plant=True)
    r = am.brake_response(v, t, b, th)
    assert r["step_response"] is True and r["small_request"]["p50"] == pytest.approx(-4.5, abs=0.05)
    assert "STEP RESPONSE" in r["summary"]
    assert r["onset"]["n_onsets"] == 10 and r["onset"]["p50_by_lag"][0] == pytest.approx(-4.5, abs=0.05)
    m = am.step_frames_mask(v, t, b, th)
    # 10-frame pulses, 5-frame window → 6 window starts per pulse; the step plant bleeds speed so the last pulses dip under 1 m/s
    assert 40 <= m.sum() <= 60, m.sum()
    assert all(b[i] > 0 for i in np.where(m)[0])


def test_not_exercised_is_neither_pass_nor_step():
    n = 200; t = np.arange(n) * 0.05
    v = np.full(n, 12.0); b = np.zeros(n); th = np.full(n, 0.2)
    r = am.brake_response(v, t, b, th)
    assert r["step_response"] is False and r["small_request"]["n"] == 0 and "not exercised" in r["summary"]


def test_applied_field_distinguishes_the_arms():
    v, t, b, th = _drive(step_plant=False)
    legacy = am.brake_response(v, t, b, th, applied=np.zeros_like(v))
    assert legacy["applied"]["all_zero"] is True
    new = am.brake_response(v, t, b, th, applied=-am.PROPORTIONAL_DECEL_PER_UNIT_MPS2 * b)
    assert new["applied"]["all_zero"] is False and new["applied"]["p50_applied"] == pytest.approx(-0.15, abs=1e-6)
    assert "deceleration-request arm" in am.format_text(new) and "legacy wheel-torque arm" in am.format_text(legacy)


def test_measured_accel_is_forward_difference_with_nan_tail():
    a = am.measured_accel([0.0, 1.0, 3.0], [0.0, 0.5, 1.0])
    assert a[0] == pytest.approx(2.0) and a[1] == pytest.approx(4.0) and np.isnan(a[2])
    assert np.isnan(am.measured_accel([1.0, 2.0], [1.0, 1.0])).all()           # non-advancing clock
