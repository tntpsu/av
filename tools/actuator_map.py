"""Brake actuator map — what deceleration the plant delivers for a brake input, by speed (T-ACC-BRAKE-ACTUATOR-SATURATION).

Why this exists (2026-11-04). The longitudinal controller emits ``brake = |a| / max_decel`` and the closed-loop harness
plant assumed ``decel = 4.5 · brake``; Unity's WheelCollider path delivered −3.8 m/s² one frame after ANY brake input above
0.005 at speeds below ~9 m/s (the tyre friction limit, same as brake 1.0). Close following of a slow lead limit-cycled for
25 days (highway_h6_close_gap 7.2 m/s³, hill_g1) and nothing flagged it, because every detector read the command, not the
actuator. This module identifies the map from a recording so the contract is a one-liner to check:

    contract (CarController.brakeAsDecelRequest, 2026-11-04):  decel = brake_input · PROPORTIONAL_DECEL_PER_UNIT_MPS2

Consumers: ``tools/analyze/brake_actuator_map.py`` (CLI, ``--all-tracks``), ``invariant_lint.check_brake_gain_by_speed``
(WARN on a step response), ``drive_summary_core`` hotspot attribution (``plant_actuator_nonlinearity``), the PhilViz issue
detector / triage pattern / layer-health flag, and ``acc_pipeline_analysis`` card 6. Pure numpy; no HDF5 reads except the
small ``brake_input_arrays`` helper.

Brake INPUT is read from ``vehicle/brake_torque / 5000`` (CarController reports ``brakeInput · brakeForce``, a reporting-only
scale) because that is what Unity received; ``control/brake`` is the fallback. Measured acceleration is the forward
difference of ``vehicle/speed`` on ``vehicle/unity_time``, so the brake at frame i is paired with the deceleration that
follows it.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

BRAKE_INPUT_SCALE = 5000.0                 # vehicle/brake_torque = brakeInput * CarController.brakeForce (reporting only)
PROPORTIONAL_DECEL_PER_UNIT_MPS2 = 5.0     # the contract: brake 1.0 = 5 m/s² (measured friction limit); brake b = 5·b
SMALL_BRAKE_INPUT_MAX = 0.05               # the controller's smallest outputs (overspeed floor 0.03, |a|/2.4) live here
STEP_DECEL_MPS2 = -2.0                     # a small request delivering more than this is a step response (contract: ≥ −0.25)
STEP_MIN_FRAMES = 20
STEP_SPEED_RANGE_MPS = (1.0, 9.0)          # where the WheelCollider lock bit; graded above
HOTSPOT_BRAKE_MAX = 0.10                   # per-frame predicate (hotspot / issue / layer flag) is a little wider than the lint
STEP_WINDOW_FRAMES = 5                     # per-frame speed on the loop clock is ±2.5 m/s² noisy (p5/p95 while coasting); a 5-frame
                                           # (~0.2 s) slope separates the plants cleanly: 227 vs 0 frames on the 11-03 / 11-04 h6 runs
STEP_WINDOW_MIN_POSITIVE_FRAC = 0.4        # the controller interleaves 0.00x and 0 with its small requests; ≥ 2 of 5 frames > 0 is enough
BRAKE_BINS: Tuple[Tuple[float, float], ...] = ((0.0, 0.005), (0.005, 0.02), (0.02, 0.04), (0.04, 0.07), (0.07, 0.12),
                                               (0.12, 0.25), (0.25, 0.5), (0.5, 1.01))
SPEED_BINS: Tuple[Tuple[float, float], ...] = ((1.0, 3.0), (3.0, 9.0), (9.0, 16.0), (16.0, 40.0))
ONSET_LAGS = (0, 1, 2, 3, 4, 5)


def _f(a) -> Optional[np.ndarray]:
    if a is None:
        return None
    arr = np.asarray(a, dtype=float).reshape(-1)
    return arr if arr.size else None


def measured_accel(speed, time) -> np.ndarray:
    """Forward-difference acceleration (m/s²) per frame; the last frame and non-advancing clocks are NaN."""
    v, t = _f(speed), _f(time)
    n = min(len(v), len(t))
    a = np.full(n, np.nan)
    if n < 2:
        return a
    dt = np.diff(t[:n])
    good = dt > 1e-3
    a[:-1][good] = np.diff(v[:n])[good] / dt[good]
    return a


def brake_input_arrays(f, n: Optional[int] = None) -> Tuple[Optional[np.ndarray], str]:
    """(brake input 0..1, source) from an open HDF5 recording: Unity's received input when recorded, else the command."""
    if "vehicle/brake_torque" in f:
        bt = np.asarray(f["vehicle/brake_torque"][:n], dtype=float).reshape(-1)
        if np.isfinite(bt).any() and np.nanmax(np.abs(bt)) > 0:
            return np.clip(bt / BRAKE_INPUT_SCALE, 0.0, 1.0), "vehicle/brake_torque/5000"
    if "control/brake" in f:
        return np.clip(np.asarray(f["control/brake"][:n], dtype=float).reshape(-1), 0.0, 1.0), "control/brake"
    return None, "absent"


def step_frames_mask(speed, time, brake_input, throttle=None, *, brake_max: float = HOTSPOT_BRAKE_MAX,
                     decel_mps2: float = STEP_DECEL_MPS2, speed_min: float = STEP_SPEED_RANGE_MPS[0],
                     window: int = STEP_WINDOW_FRAMES) -> np.ndarray:
    """Per-frame: a SMALL brake request (0 < b ≤ brake_max, throttle off) sustained over ``window`` frames whose speed
    slope is at or beyond ``decel_mps2`` while moving. Under the proportional contract that cannot happen (0.10 → −0.5);
    it is the plant's step response. The window is what makes it usable per frame: single-frame speed differences on the
    loop clock are ±2.5 m/s² noisy. Shared by the hotspot attribution, the issue detector and the layer-health flag."""
    v, b, t = _f(speed), _f(brake_input), _f(time)
    n = min(len(v), len(b), len(t))
    v, b, t = v[:n], b[:n], t[:n]
    th = _f(throttle)
    th = th[:n] if th is not None else np.zeros(n)
    w = max(1, int(window))
    m = np.zeros(n, dtype=bool)
    if n <= w:
        return m
    small_ok = (b <= brake_max) & (th <= 0.01)
    positive = b > 0.0
    # every frame of the window is throttle-off with brake ≤ brake_max, and enough of them carry a request
    run = np.ones(n - w, dtype=bool)
    n_pos = np.zeros(n - w)
    for k in range(w):
        run &= small_ok[k:n - w + k]
        n_pos += positive[k:n - w + k]
    run &= n_pos >= STEP_WINDOW_MIN_POSITIVE_FRAC * w
    dt = t[w:] - t[:-w]
    slope = np.full(n - w, np.nan)
    good = dt > 1e-3
    slope[good] = (v[w:] - v[:-w])[good] / dt[good]
    m[:n - w] = run & (v[:-w] > speed_min) & np.isfinite(slope) & (slope <= decel_mps2)
    return m


def brake_response(speed, time, brake_input, throttle=None, applied=None) -> Dict:
    """Identify the brake map from one recording.

    Returns coast decel (brake 0, throttle 0), the decel p25/p50/p75 per (speed bin × brake-input bin), the onset response
    (decel 0..5 frames after a brake onset), the small-request verdict (``step_response``), and — when
    ``vehicle/brake_accel_applied_mps2`` is present — applied-vs-measured agreement.
    """
    v, b = _f(speed), _f(brake_input)
    a = measured_accel(speed, time)
    n = min(len(v), len(b), len(a))
    v, b, a = v[:n], b[:n], a[:n]
    th = _f(throttle)
    th = th[:n] if th is not None else None
    ok = np.isfinite(a) & (v > STEP_SPEED_RANGE_MPS[0])
    throttle_off = (th <= 0.01) if th is not None else np.ones(n, dtype=bool)

    def q(mask) -> Dict:
        k = int(mask.sum())
        if k == 0:
            return {"n": 0, "p25": None, "p50": None, "p75": None}
        return {"n": k, "p25": float(np.percentile(a[mask], 25)), "p50": float(np.percentile(a[mask], 50)),
                "p75": float(np.percentile(a[mask], 75))}

    coast = q(ok & (b <= 0.0) & throttle_off)
    bins = []
    for slo, shi in SPEED_BINS:
        sm = ok & (v >= slo) & (v < shi)
        for blo, bhi in BRAKE_BINS:
            bm = sm & (b > blo) & (b <= bhi)
            if bm.sum() >= 5:
                bins.append({"speed_mps": [slo, shi], "brake": [blo, min(bhi, 1.0)], **q(bm)})

    onsets = np.where((b[1:] > 0.005) & (b[:-1] <= 0.005))[0] + 1
    onset = {"n_onsets": int(len(onsets)), "p50_by_lag": []}
    for lag in ONSET_LAGS:
        idx = onsets + lag
        idx = idx[idx < n]
        vals = a[idx][np.isfinite(a[idx])]
        onset["p50_by_lag"].append(float(np.median(vals)) if len(vals) else None)

    lo, hi = STEP_SPEED_RANGE_MPS
    small_mask = ok & throttle_off & (b > 0.0) & (b <= SMALL_BRAKE_INPUT_MAX) & (v >= lo) & (v < hi)
    small = {**q(small_mask), "speed_range_mps": [lo, hi], "brake_max": SMALL_BRAKE_INPUT_MAX,
             "contract_decel_at_brake_max": -PROPORTIONAL_DECEL_PER_UNIT_MPS2 * SMALL_BRAKE_INPUT_MAX}
    step = bool(small["n"] >= STEP_MIN_FRAMES and small["p50"] is not None and small["p50"] <= STEP_DECEL_MPS2)

    applied_out = None
    ap = _f(applied)
    if ap is not None:
        ap = ap[:n]
        am = ok & (b > 0.0) & np.isfinite(ap)
        if am.sum() >= 5:
            corr = float(np.corrcoef(ap[am], a[am])[0, 1]) if np.std(ap[am]) > 1e-9 and np.std(a[am]) > 1e-9 else None
            applied_out = {"n": int(am.sum()), "p50_applied": float(np.median(ap[am])), "p50_measured": float(np.median(a[am])),
                           "corr": corr, "all_zero": bool(np.nanmax(np.abs(ap[am])) < 1e-6)}

    if small["n"] < STEP_MIN_FRAMES:
        verdict = f"not exercised: {small['n']} frames with brake ≤ {SMALL_BRAKE_INPUT_MAX} at {lo:g}–{hi:g} m/s (need {STEP_MIN_FRAMES})"
    elif step:
        verdict = (f"STEP RESPONSE: brake ≤ {SMALL_BRAKE_INPUT_MAX} at {lo:g}–{hi:g} m/s delivers p50 {small['p50']:.2f} m/s² "
                   f"(n={small['n']}; contract −{PROPORTIONAL_DECEL_PER_UNIT_MPS2:g}·b ≥ {small['contract_decel_at_brake_max']:.2f})")
    else:
        verdict = (f"proportional: brake ≤ {SMALL_BRAKE_INPUT_MAX} at {lo:g}–{hi:g} m/s delivers p50 {small['p50']:.2f} m/s² "
                   f"(n={small['n']}; contract ≥ {small['contract_decel_at_brake_max']:.2f})")
    return {"n": n, "coast": coast, "bins": bins, "onset": onset, "small_request": small, "step_response": step,
            "applied": applied_out, "summary": verdict}


def format_text(resp: Dict, *, brake_source: str = "") -> str:
    lines = [f"Brake actuator response ({resp['n']} frames{'; input ' + brake_source if brake_source else ''})",
             f"  verdict: {resp['summary']}"]
    c = resp["coast"]
    lines.append(f"  coast (brake 0, throttle 0, moving): n={c['n']} p50 {c['p50']:+.2f} m/s²" if c["n"] else
                 "  coast (brake 0, throttle 0, moving): no frames")
    o = resp["onset"]
    if o["n_onsets"]:
        lags = "  ".join(f"+{lag}:{(f'{p:.2f}' if p is not None else '-'):>6s}" for lag, p in zip(ONSET_LAGS, o["p50_by_lag"]))
        lines.append(f"  decel after brake onset (p50, {o['n_onsets']} onsets, frames): {lags}")
    if resp["bins"]:
        lines.append(f"  {'speed m/s':>10s} {'brake in':>12s} {'n':>5s} {'p25':>7s} {'p50':>7s} {'p75':>7s}   contract")
        for bn in resp["bins"]:
            s, br = bn["speed_mps"], bn["brake"]
            mid = 0.5 * (br[0] + br[1])
            lines.append(f"  {s[0]:>4g}–{s[1]:<5g} {br[0]:>5g}–{br[1]:<6g} {bn['n']:>5d} {bn['p25']:>7.2f} {bn['p50']:>7.2f} {bn['p75']:>7.2f}   "
                         f"{-PROPORTIONAL_DECEL_PER_UNIT_MPS2 * mid:>6.2f}")
    ap = resp.get("applied")
    if ap:
        lines.append(f"  applied (vehicle/brake_accel_applied_mps2) vs measured: n={ap['n']} p50 {ap['p50_applied']:+.2f} vs "
                     f"{ap['p50_measured']:+.2f} m/s²" + (f", corr {ap['corr']:.2f}" if ap["corr"] is not None else "")
                     + ("  [ALL ZERO — legacy wheel-torque arm]" if ap["all_zero"] else "  [deceleration-request arm]"))
    return "\n".join(lines)
