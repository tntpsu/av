"""
Oscillation growth on a stationary operating point (T-METRIC-OSC-GROWTH-END-WINDOW, 2026-11-09).

The Control layer's "Oscillation Growth" deduction used to be fitted on ``control/mpc_e_lat`` (the LOOKAHEAD quantity)
over straight-only windows with one regression across the whole run: it scored the end-of-run arc phase and the launch
ramp, compared different straights with each other, and was blind to the real growing 0.5 Hz LMPC oscillation on
constant-radius arcs. ``drive_summary_core.oscillation_envelope_growth`` now fits the demeaned at-car envelope within
stretches of constant curvature and speed, and a stretch counts only when its envelope rises monotonically.

Synthetic tier: what must and must not trip. Real-recording tier: the 2026-11-08 hill_highway / mixed_radius
recordings that fixed the constants (skipped when not on disk, like the lint test's real-file tier).
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

import tools.drive_summary_core as dsc
from tools.drive_summary_core import analyze_recording_summary, oscillation_envelope_growth
from tools.scoring_registry import (
    OSCILLATION_AMPLITUDE_GROWTH_THRESHOLD_MPS,
    OSCILLATION_GROWTH_MIN_WINDOWS,
    OSCILLATION_GROWTH_MONOTONE_RHO_MIN,
    OSCILLATION_GROWTH_WINDOWS,
    OSCILLATION_STATIONARY_ACCEL_MPS2,
    OSCILLATION_STATIONARY_DKAPPA,
    OSCILLATION_STATIONARY_KAPPA_SIGN,
    OSCILLATION_STATIONARY_SETTLE_S,
)

RECORDINGS = Path(__file__).resolve().parents[1] / "data" / "recordings"
DT = 0.035  # the nightly's mean frame period


def _t(duration_s: float) -> np.ndarray:
    return np.arange(0.0, duration_s, DT)


def _growth_penalty(summary: dict) -> float:
    for d in summary["layer_score_breakdown"]["Control"]["deductions"]:
        if d["name"] == "Oscillation Growth":
            return float(d["value"])
    raise AssertionError("no Oscillation Growth deduction in the Control breakdown")


# ── synthetic tier: the function ──────────────────────────────────────────────────────────────────────────────


def test_registry_defaults_are_the_measured_constants():
    assert OSCILLATION_GROWTH_WINDOWS == "stationary"
    assert OSCILLATION_STATIONARY_SETTLE_S == 3.0
    assert OSCILLATION_STATIONARY_ACCEL_MPS2 == 0.25
    assert OSCILLATION_STATIONARY_DKAPPA == 0.001
    assert OSCILLATION_GROWTH_MIN_WINDOWS == 5
    assert OSCILLATION_GROWTH_MONOTONE_RHO_MIN == 0.7
    assert OSCILLATION_STATIONARY_KAPPA_SIGN == "signed"     # kill-switch: "abs"


def test_growing_sine_at_constant_speed_trips():
    """The existing fixture (0.02 + 0.004 t amplitude, 0.5 Hz): RMS slope 0.004/√2 ≈ 0.0028 m/s."""
    t = np.arange(300) * 0.1
    e = (0.02 + 0.004 * t) * np.sin(2 * np.pi * 0.5 * t)
    r = oscillation_envelope_growth(e, t, None, np.zeros_like(t))
    assert r["oscillation_growth_windows"] == "stationary"
    assert r["oscillation_growth_measurable"] is True
    assert r["oscillation_rms_growth_slope_mps"] == pytest.approx(0.0028, abs=0.0004)
    assert r["oscillation_amplitude_runaway"] is True
    assert len(r["oscillation_stretches"]) == 1 and r["oscillation_stretches"][0]["growing"] is True
    assert r["oscillation_zero_crossing_rate_hz"] == pytest.approx(1.0, abs=0.6)   # 0.5 Hz → 1 crossing / s per window


def test_exponential_growth_after_30s_on_a_long_straight_trips():
    t = _t(60.0)
    amp = 0.01 * np.exp(np.maximum(0.0, t - 30.0) / 8.0)
    r = oscillation_envelope_growth(amp * np.sin(2 * np.pi * 0.5 * t), t, np.zeros_like(t), np.full(t.size, 12.0))
    assert r["oscillation_rms_growth_slope_mps"] > 0.002
    assert r["oscillation_stretches"][0]["rho"] > OSCILLATION_GROWTH_MONOTONE_RHO_MIN


def test_growth_on_a_constant_radius_arc_trips():
    """An arc is a stationary operating point too — the straight-only metric was blind here."""
    t = _t(60.0)
    kappa = np.full(t.size, 0.0100)        # R100, the hill_highway arc
    bias = 0.15                            # arc tracking offset: not an amplitude
    amp = 0.01 + 0.003 * t
    e = bias + amp * np.sin(2 * np.pi * 0.5 * t)
    r = oscillation_envelope_growth(e, t, kappa, np.full(t.size, 8.9))
    assert r["oscillation_growth_measurable"] is True
    assert r["oscillation_rms_growth_slope_mps"] == pytest.approx(0.003 / np.sqrt(2), rel=0.15)
    assert r["oscillation_stretches"][0]["kappa"] == pytest.approx(0.0100)
    assert r["oscillation_stretches"][0]["growing"] is True


def test_launch_ramp_with_speed_proportional_noise_does_not_trip():
    """Amplitude ∝ speed while the car accelerates 0 → 12 m/s, then constant: no stationary window during the ramp."""
    t = _t(60.0)
    v = np.minimum(12.0, 1.0 * t)
    e = 0.002 * v * np.sin(2 * np.pi * 0.5 * t)
    r = oscillation_envelope_growth(e, t, np.zeros_like(t), v)
    assert r["oscillation_growth_measurable"] is True
    assert abs(r["oscillation_rms_growth_slope_mps"]) < 1e-4
    assert all(st["t0_s"] >= 12.0 - 1e-6 for st in r["oscillation_stretches"]), "ramp windows must be excluded"


def test_arc_exit_decaying_transient_does_not_trip():
    """κ 0.01 until 20 s then straight; a 0.3 m overshoot decays with τ 1.5 s: a disturbance response, not growth."""
    t = _t(60.0)
    kappa = np.where(t < 20.0, 0.01, 0.0)
    e = np.where(t >= 20.0, 0.3 * np.exp(-(t - 20.0) / 1.5) * np.cos(2 * np.pi * 0.4 * (t - 20.0)), 0.0)
    r = oscillation_envelope_growth(e, t, kappa, np.full(t.size, 10.0))
    assert r["oscillation_rms_growth_slope_mps"] <= 0.0
    for st in r["oscillation_stretches"]:
        assert not st["growing"]
        # the first stationary window starts only after the settle margin past the arc exit
        assert st["t0_s"] >= 20.0 + OSCILLATION_STATIONARY_SETTLE_S - 1e-6 or st["t1_s"] <= 20.0 - OSCILLATION_STATIONARY_SETTLE_S + 1e-6


def test_burst_that_recovers_is_gated_by_the_monotone_rule():
    """s_loop 132536's R40 burst (0.08 → 0.75 → 0.18 m): a least-squares slope is positive, Spearman rho is not."""
    t = _t(40.0)
    env = 0.01 + 0.25 * np.exp(-((t - 20.0) ** 2) / (2 * 2.0 ** 2))   # burst mid-stretch: rises, then recovers
    e = env * np.sin(2 * np.pi * 0.5 * t)
    r = oscillation_envelope_growth(e, t, np.full(t.size, 0.025), np.full(t.size, 5.5))
    st = r["oscillation_stretches"][0]
    assert st["slope_mps"] > 0.0, "the raw least-squares slope is positive — that is the trap"
    assert st["rho"] < OSCILLATION_GROWTH_MONOTONE_RHO_MIN
    assert st["growing"] is False
    assert r["oscillation_rms_growth_slope_mps"] == 0.0


def test_two_flat_segments_at_different_amplitudes_are_not_compared():
    """mixed_radius: 18 quiet launch windows then one noisier straight 35 s later scored −3 … −7 as 'growth'."""
    t = _t(60.0)
    kappa = np.where((t >= 20.0) & (t < 30.0), 0.01, 0.0)          # an arc separates two straights
    amp = np.where(t < 20.0, 0.002, 0.08)
    e = amp * np.sin(2 * np.pi * 0.5 * t)
    r = oscillation_envelope_growth(e, t, kappa, np.full(t.size, 12.0))
    assert len([st for st in r["oscillation_stretches"] if st["scorable"]]) == 2
    assert all(not st["growing"] for st in r["oscillation_stretches"])
    assert abs(r["oscillation_rms_growth_slope_mps"]) < 1e-4


def test_not_measurable_without_a_stretch_of_min_windows():
    t = _t(30.0)
    kappa = (np.floor(t / 4.0) % 2) * 0.01   # operating point changes every 4 s: no stretch reaches 5 windows
    r = oscillation_envelope_growth(0.01 * np.sin(2 * np.pi * 0.5 * t), t, kappa, np.full(t.size, 10.0))
    assert r["oscillation_growth_measurable"] is False
    assert r["oscillation_rms_growth_slope_mps"] == 0.0
    assert all(st["n_windows"] < OSCILLATION_GROWTH_MIN_WINDOWS for st in r["oscillation_stretches"])


def test_stretch_table_schema():
    t = _t(30.0)
    r = oscillation_envelope_growth(0.01 * np.sin(2 * np.pi * 0.5 * t), t, np.zeros_like(t), np.full(t.size, 10.0))
    st = r["oscillation_stretches"][0]
    for key in ("t0_s", "t1_s", "frame_start", "frame_end", "n_windows", "kappa", "speed_mps", "rms_start_m",
                "rms_end_m", "rms_mean_m", "slope_mps", "rho", "zero_crossing_rate_hz", "scorable", "growing"):
        assert key in st, key
    assert 0 <= st["frame_start"] < st["frame_end"] < t.size
    assert r["oscillation_curve_suppressed"] is False


def test_legacy_mode_reproduces_the_2026_04_metric():
    """Kill-switch: mpc_e_lat on MPC frames, straight-only windows, one regression — the numbers the inline block gave."""
    t = np.arange(300) * 0.1
    e_car = 0.01 * np.sin(2 * np.pi * 0.5 * t)
    kappa = np.where(t < 10.0, 0.0, 0.01)
    mpc_e = (0.05 + 0.01 * t) * np.sin(2 * np.pi * 0.5 * t)   # the lookahead quantity, growing
    mpc_gt = np.ones_like(t)
    legacy = oscillation_envelope_growth(e_car, t, kappa, np.full(t.size, 8.0), mode="legacy_straight",
                                         mpc_e_lat=mpc_e, mpc_using_ground_truth=mpc_gt,
                                         gt_path_curvature=np.full(t.size, 0.005))
    # straight windows are t < 10 s only; the fit is on mpc_e there
    straight = t < 10.0
    expected_rms = []
    s = 0.0
    while s + 2.0 <= t[-1] + 1e-9:
        m = (t >= s) & (t < s + 2.0) & straight
        if m.sum() >= 3:
            expected_rms.append((s + 1.0, float(np.sqrt(np.mean(mpc_e[m] ** 2)))))
        s += 1.0
    xs, ys = zip(*expected_rms)
    assert legacy["oscillation_growth_windows"] == "legacy_straight"
    assert legacy["oscillation_rms_windows_count"] == len(expected_rms)
    assert legacy["oscillation_rms_growth_slope_mps"] == pytest.approx(np.polyfit(xs, ys, 1)[0], abs=1e-9)
    sg = np.sign(mpc_e)
    assert legacy["oscillation_zero_crossing_rate_hz"] == pytest.approx(np.sum(sg[1:] * sg[:-1] < 0) / (t[-1] - t[0]), abs=1e-9)
    assert legacy["oscillation_curve_fraction"] == 1.0
    stationary = oscillation_envelope_growth(e_car, t, kappa, np.full(t.size, 8.0), mode="stationary",
                                             mpc_e_lat=mpc_e, mpc_using_ground_truth=mpc_gt)
    assert abs(stationary["oscillation_rms_growth_slope_mps"]) < 1e-4, "the at-car series is flat; mpc_e_lat is ignored"


def test_scorer_follows_the_registry_switch(tmp_path: Path, monkeypatch):
    """analyze_recording_summary reads OSCILLATION_GROWTH_WINDOWS at call time (kill-switch flips both modes)."""
    n = 1200
    t = np.arange(n) * 0.05
    e = (0.02 + 0.002 * t) * np.sin(2 * np.pi * 0.5 * t)
    path = tmp_path / "growth.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=t)
        f.create_dataset("vehicle/speed", data=np.full(n, 10.0, dtype=np.float32))
        f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=e.astype(np.float32))
        f.create_dataset("control/heading_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/total_error", data=e.astype(np.float32))
        f.create_dataset("control/pid_integral", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/emergency_stop", data=np.zeros(n, dtype=np.int8))
        f.create_dataset("control/curvature_map_abs", data=np.zeros(n, dtype=np.float32))
    s_stat = analyze_recording_summary(path, analyze_to_failure=False)
    cs = s_stat["control_smoothness"]
    assert cs["oscillation_growth_windows"] == "stationary"
    assert cs["oscillation_growth_measurable"] is True
    assert cs["oscillation_stretches"][0]["growing"] is True
    assert _growth_penalty(s_stat) > 0.0
    monkeypatch.setattr(dsc, "OSCILLATION_GROWTH_WINDOWS", "legacy_straight")
    s_leg = analyze_recording_summary(path, analyze_to_failure=False)
    assert s_leg["control_smoothness"]["oscillation_growth_windows"] == "legacy_straight"
    assert s_leg["control_smoothness"]["oscillation_rms_growth_slope_mps"] == pytest.approx(
        0.002 / np.sqrt(2), rel=0.1)   # both modes agree on a single growing straight at constant speed
    assert _growth_penalty(s_leg) == pytest.approx(_growth_penalty(s_stat), abs=0.5)


# ── real-recording tier: the 2026-11-08 set that fixed the constants ──────────────────────────────────────────

# Control "Oscillation Growth" deduction under the stationary metric (plan table, 2026-11-09). The legacy metric gave
# 8.3 / 2.4 / 8.0 / 0 on the four hill runs (inverted: 164254's R100 arc grows 0.08 → 0.19 m p2p, 192742 grows nowhere)
# and 7.0 / 5.5 / 4.6 / 4.1 / 2.9 on the five mixed runs (18 launch windows vs one later straight).
EXPECTED_2026_11_08 = {
    "recording_20261108_192742.h5": 4.30,
    "recording_20261108_192326.h5": 8.29,
    "recording_20261108_132650.h5": 12.09,
    "recording_20261108_164254.h5": 8.20,
    "recording_20261108_115331.h5": 0.0,
    "recording_20261108_133821.h5": 0.0,
    "recording_20261108_163838.h5": 0.0,
    "recording_20261107_143609.h5": 7.77,
    "recording_20261103_155628.h5": 0.0,
    "recording_20261104_204044.h5": 0.0,
    "recording_20261105_001121.h5": 0.0,
    "recording_20261108_192906.h5": 0.0,
}


@pytest.mark.parametrize("name,expected", sorted(EXPECTED_2026_11_08.items()))
def test_the_2026_11_08_recordings_score_the_measured_deduction(name: str, expected: float):
    path = RECORDINGS / name
    if not path.is_file():
        pytest.skip(f"{name} not on disk")
    if OSCILLATION_GROWTH_WINDOWS != "stationary":
        pytest.skip("stationary metric switched off")
    s = analyze_recording_summary(path, analyze_to_failure=False)
    assert _growth_penalty(s) == pytest.approx(expected, abs=0.3)
    cs = s["control_smoothness"]
    assert cs["oscillation_growth_measurable"] is True
    if expected > 0:
        assert any(st["growing"] for st in cs["oscillation_stretches"])
        assert cs["oscillation_rms_growth_slope_mps"] > OSCILLATION_AMPLITUDE_GROWTH_THRESHOLD_MPS


def test_lane_change_manoeuvre_frames_are_not_a_stationary_operating_point(monkeypatch):
    """T-METRIC-OSC-GROWTH-LANE-CHANGE-WINDOW (2026-11-14): an abort / lane-change swing inside a κ-0 straight read as a GROWING envelope (L3 Control
    −0.7 / −3.0 on every run). Windows whose settle-padded span touches a manoeuvre frame are excluded; the legacy switch keeps them."""
    t = np.arange(400) * 0.1
    e = 0.004 * np.sin(2 * np.pi * 0.5 * t)
    sw = (t >= 20.0) & (t < 24.0)
    e[sw] += 0.6 * np.sin(np.pi * (t[sw] - 20.0) / 4.0) ** 2           # the abort swing, then back
    ramp = (t >= 10.0) & (t < 20.0)
    e[ramp] *= 1.0 + 3.0 * (t[ramp] - 10.0) / 10.0                    # pre-swing envelope rising into it (as the commit + abort build up)
    mask = (t >= 19.0) & (t < 26.0)
    r_new = oscillation_envelope_growth(e, t, None, np.zeros_like(t), exclude_mask=mask)
    for st in r_new["oscillation_stretches"]:                         # no stationary window may sit within the settle margin of a manoeuvre frame
        a, b = float(t[int(st["frame_start"])]), float(t[int(st["frame_end"])])
        assert b < 19.0 - OSCILLATION_STATIONARY_SETTLE_S + 2.5 or a > 26.0 + OSCILLATION_STATIONARY_SETTLE_S - 2.5
    centres_new = r_new["oscillation_stationary_windows_count"]
    monkeypatch.setattr(dsc, "OSCILLATION_GROWTH_EXCLUDE_MANOEUVRES", False)
    r_old = oscillation_envelope_growth(e, t, None, np.zeros_like(t), exclude_mask=mask)
    assert r_old["oscillation_stationary_windows_count"] > centres_new
    r_none = oscillation_envelope_growth(e, t, None, np.zeros_like(t))
    assert r_none["oscillation_stationary_windows_count"] == r_old["oscillation_stationary_windows_count"]      # identity without a mask / with the switch off


# ── T-METRIC-OSC-GROWTH-KAPPA-SIGN (2026-11-17): a +R → −R reversal is a change of operating point ───────────────


def _s_reversal(a0: float, t_rev: float, a1: float):
    """|κ| 0.025 from a0 to a1 with the sign flipping at t_rev (s_loop's +R40 → −R40), straights either side."""
    t = _t(60.0)
    kabs = np.where((t >= a0) & (t < a1), 0.025, 0.0)
    return t, kabs, np.where(t < t_rev, 1.0, -1.0) * kabs


def test_same_radius_reversal_transient_is_not_growth(monkeypatch):
    """A quiet first arc, then the reversal's entry transient decaying on the second: on |κ| the two arcs are one stretch and the step
    between them reads as a rising envelope (20261117_103735: ρ 0.70, −15 Control). Signed, no stretch crosses the reversal."""
    t, kabs, gt = _s_reversal(20.0, 30.0, 37.0)
    e = np.where((t >= 20.0) & (t < 30.0), 0.004 * np.sin(2 * np.pi * 0.5 * t), 0.0)
    post = (t >= 30.0) & (t < 37.0)
    e[post] = 0.09 * np.exp(-(t[post] - 30.0) / 25.0) * np.sin(2 * np.pi * 0.35 * (t[post] - 30.0))
    v = np.full(t.size, 6.8)
    r = oscillation_envelope_growth(e, t, kabs, v, gt_path_curvature=gt)
    assert r["oscillation_stationary_kappa_sign"] == "signed"
    assert not any(st["t0_s"] < 30.0 < st["t1_s"] for st in r["oscillation_stretches"])
    assert r["oscillation_rms_growth_slope_mps"] == 0.0 and r["oscillation_amplitude_runaway"] is False
    assert all(st["kappa"] >= 0.0 for st in r["oscillation_stretches"])          # the table keeps |κ|
    monkeypatch.setattr(dsc, "OSCILLATION_STATIONARY_KAPPA_SIGN", "abs")
    r_old = oscillation_envelope_growth(e, t, kabs, v, gt_path_curvature=gt)
    assert r_old["oscillation_stationary_kappa_sign"] == "abs"
    spanning = [st for st in r_old["oscillation_stretches"] if st["t0_s"] < 30.0 < st["t1_s"]]
    assert len(spanning) == 1 and spanning[0]["growing"] is True
    assert r_old["oscillation_rms_growth_slope_mps"] > OSCILLATION_AMPLITUDE_GROWTH_THRESHOLD_MPS


def test_limit_cycle_on_one_arc_of_an_s_still_trips(monkeypatch):
    """The other direction: a growing oscillation on the first arc and a quiet second arc. On |κ| the pooled stretch is non-monotone
    and the limit cycle is missed; signed, the first arc is its own operating point and trips."""
    t, kabs, gt = _s_reversal(5.0, 35.0, 55.0)
    e = np.where((t >= 5.0) & (t < 35.0), (0.01 + 0.003 * (t - 5.0)) * np.sin(2 * np.pi * 0.5 * t), 0.0)
    v = np.full(t.size, 6.8)
    r = oscillation_envelope_growth(e, t, kabs, v, gt_path_curvature=gt)
    first = [st for st in r["oscillation_stretches"] if st["kappa"] > 0 and st["t1_s"] < 35.0]
    assert len(first) == 1 and first[0]["growing"] is True
    assert r["oscillation_amplitude_runaway"] is True
    assert r["oscillation_rms_growth_slope_mps"] == pytest.approx(0.003 / np.sqrt(2), rel=0.15)
    monkeypatch.setattr(dsc, "OSCILLATION_STATIONARY_KAPPA_SIGN", "abs")
    r_old = oscillation_envelope_growth(e, t, kabs, v, gt_path_curvature=gt)
    assert not any(st["growing"] for st in r_old["oscillation_stretches"])


def test_unsigned_or_missing_gt_curvature_is_the_legacy_test():
    """A GT curvature with no negative sample (an unsigned field, a one-way loop) or no GT field: the legacy windows, bit for bit."""
    t, kabs, gt = _s_reversal(5.0, 35.0, 55.0)
    e = 0.02 * np.sin(2 * np.pi * 0.5 * t)
    v = np.full(t.size, 6.8)
    r_unsigned = oscillation_envelope_growth(e, t, kabs, v, gt_path_curvature=np.abs(gt))
    r_none = oscillation_envelope_growth(e, t, kabs, v)
    assert r_unsigned["oscillation_stationary_kappa_sign"] == r_none["oscillation_stationary_kappa_sign"] == "abs"
    assert r_unsigned["oscillation_stretches"] == r_none["oscillation_stretches"]


S_LOOP_REVERSAL_RUNS = ("recording_20261117_103735.h5", "recording_20261117_103353.h5", "recording_20261116_030341.h5", "recording_20261113_194944.h5")


@pytest.mark.parametrize("name", S_LOOP_REVERSAL_RUNS)
def test_s_loop_reversal_is_not_one_stretch(name: str, monkeypatch):
    """Real tier: the four s_loop runs whose +R40 → −R40 stretch read ρ 0.66–0.70 on |κ|. Signed, no stretch holds both signs of GT κ."""
    path = RECORDINGS / name
    if not path.is_file():
        pytest.skip(f"{name} not on disk")
    s = analyze_recording_summary(path, analyze_to_failure=False)
    cs = s["control_smoothness"]
    assert cs["oscillation_stationary_kappa_sign"] == "signed"
    assert _growth_penalty(s) == 0.0
    with h5py.File(path, "r") as f:
        gk = np.asarray(f["ground_truth/path_curvature"][:], dtype=float)
    for st in cs["oscillation_stretches"]:
        seg = gk[int(st["frame_start"]):int(st["frame_end"]) + 1]
        assert not (np.any(seg > 1e-3) and np.any(seg < -1e-3)), st
    if name == "recording_20261117_103735.h5":
        monkeypatch.setattr(dsc, "OSCILLATION_STATIONARY_KAPPA_SIGN", "abs")
        assert _growth_penalty(analyze_recording_summary(path, analyze_to_failure=False)) == pytest.approx(15.0, abs=0.1)
