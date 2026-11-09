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


# ── throttle near the posted limit (T-UNITY-SPEED-PREVENTION-BAND, 2026-11-08) ────────────────────────────────────────

def _near_limit(legacy: bool, n: int = 400, limit: float = 6.706):
    t = np.arange(n) * 0.05
    v = np.full(n, 0.975 * limit if legacy else 0.999 * limit) + 0.005 * np.sin(t)
    lim = np.full(n, limit); cmd = np.full(n, 0.04)
    if legacy:
        eff = np.where(v > 0.98 * limit, 0.0, cmd * 0.15)
    else:
        eff = cmd.copy()
    return v, lim, cmd, eff, t


def test_throttle_band_reads_the_legacy_band_and_the_clamp_only_plant():
    v, lim, cmd, eff, _ = _near_limit(legacy=True)
    r = am.throttle_band_response(v, lim, cmd, eff)
    assert r["legacy_band"] is True and r["delivery_median"] < 0.2 and 0.97 <= r["v_ratio_median"] <= 0.98, r
    v, lim, cmd, eff, _ = _near_limit(legacy=False)
    r = am.throttle_band_response(v, lim, cmd, eff)
    assert r["legacy_band"] is False and abs(r["delivery_median"] - 1.0) < 1e-9 and r["cut_frac"] == 0.0, r


def test_throttle_band_is_none_without_the_field_and_not_judged_below_the_band():
    v, lim, cmd, eff, _ = _near_limit(legacy=False)
    assert am.throttle_band_response(v, lim, cmd, None) is None
    assert am.throttle_band_response(v, lim, cmd, np.full_like(eff, np.nan)) is None
    r = am.throttle_band_response(v * 0.5, lim, cmd, eff)                  # v/limit 0.5: outside the band
    assert r["n"] == 0 and r["legacy_band"] is False and np.isnan(r["delivery_median"])


def test_clamp_events_counts_runs_and_the_largest_cut():
    n = 300; t = np.arange(n) * 0.05; act = np.zeros(n); act[100:114] = 1; act[250:252] = 1
    cut = np.zeros(n); cut[100:114] = 0.38; cut[250:252] = 0.05
    r = am.clamp_events(act, t, speed=np.full(n, 4.0), clamp_cut=cut)
    assert r["frames"] == 16 and r["runs"] == 2 and r["max_cut_mps"] == pytest.approx(0.38) and abs(r["frac"] - 16 / 300) < 1e-9
    assert am.clamp_events(None, t)["frames"] == 0


# ── tyre limit cycle (T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS, 2026-11-08) ────────────────────────────────────────────────────

def _slip_trace(limit_cycle: bool, n: int = 600, v0: float = 6.4):
    """Steady 6.4 m/s cruise; the legacy single-step tyre alternates ±0.45 forward slip every frame on all four wheels."""
    t = np.arange(n) * 0.035
    v = np.full(n, v0) + (0.1 * np.sign(np.sin(np.arange(n) * np.pi)) if limit_cycle else 0.0)
    if limit_cycle:
        slip = (0.45 * np.where(np.arange(n) % 2 == 0, 1.0, -1.0))[:, None] * np.ones((n, 4))
    else:
        slip = np.full((n, 4), 0.004) * np.where(np.arange(n)[:, None] % 3 == 0, 1.0, -1.0)
    thr = np.full(n, 0.04); brk = np.zeros(n)
    return v, slip, thr, brk


def test_wheel_slip_by_speed_reads_the_legacy_limit_cycle_and_a_clean_tyre():
    v, slip, thr, brk = _slip_trace(True)
    r = am.wheel_slip_by_speed(v, slip, thr, brk)
    assert r["limit_cycle"] is True and r["worst"]["slip_median"] == pytest.approx(0.45, abs=0.01) and r["worst"]["speed_lo"] == 6.0
    assert r["worst"]["sign_flip_frac"] > 0.9 and "limit cycle" in r["summary"]
    v, slip, thr, brk = _slip_trace(False)
    r = am.wheel_slip_by_speed(v, slip, thr, brk)
    assert r["limit_cycle"] is False and r["bins"] and r["bins"][0]["slip_median"] < 0.01 and "steady" in r["summary"]


def test_wheel_slip_by_speed_ignores_pedal_transients_and_is_none_without_the_field():
    v, slip, thr, brk = _slip_trace(True)
    thr_hard = np.full_like(thr, 0.5)                               # launching: slip is legitimate, not judged
    r = am.wheel_slip_by_speed(v, slip, thr_hard, brk)
    assert r["limit_cycle"] is False and not r["bins"]
    assert am.wheel_slip_by_speed(v, None, thr, brk) is None
    r1 = am.wheel_slip_by_speed(v, slip.mean(axis=1), thr, brk)   # 1-D slip accepted
    assert r1["limit_cycle"] is True
