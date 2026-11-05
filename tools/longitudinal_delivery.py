"""IDM demand delivery and the accel-tracking measurement contract (T-ACC-G2-APPROACH-AUTHORITY-UNMASKED, 2026-11-04).

Why this exists. For nine months the longitudinal controller's accel-tracking PID compared ``reference_accel`` against
``(this frame's 0.3-EMA speed − LAST frame's 0.8-EMA speed) / dt`` — the difference of two differently lagged copies of
one signal, ≈ 4.6× the true acceleration. The loop pushed back against its own braking (delivered ≈ 45 % of any
reference) and throttled toward a decelerating lead; hill_g2 lost its TTC margin the moment the brake plant became
proportional. Every G2 recording carried the signature (delivered/IDM ≈ 0.5 while IDM asked ≥ 1 m/s²; the same on H5)
and no tool read it. These predicates make the two contracts one-liners:

    delivery contract:     while ACC is active and IDM asks for ≤ IDM_BRAKING_THRESHOLD_MPS2, the measured deceleration is
                           ≥ DELIVERY_RATIO_OK of the demand (p50) and the throttle is off on all but a few frames
    measurement contract:  control/longitudinal_accel_tracking_measured_mps2 (what the inner loop compared against) is the
                           true acceleration — ratio p50 within MEASUREMENT_RATIO_OK over |a| > MEASUREMENT_MIN_ACCEL_MPS2 (2026-11-04/05 recordings:
                           stops 0.96–1.08, steady following 0.75–0.80)

Consumers: ``invariant_lint.check_accel_tracking_measurement`` (WARN on a mis-scaled estimate), ``acc_pipeline_analysis``
card 7 (IDM demand delivery), the PhilViz issue types ``inner_loop_measurement_mismatch`` / ``throttle_into_decelerating_lead``,
the ``accel_tracking_measurement_mismatch`` triage pattern and the ``throttle_into_lead`` layer-health flag. Pure numpy.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

IDM_BRAKING_THRESHOLD_MPS2 = -1.0          # IDM clearly asks to brake. At −0.5 the uphill speed-hold frames (gravity already −0.49)
                                           # dominate and every arm reads ≈ 0.1; at −1.0 the arms separate: legacy 0.51 / inner-loop
                                           # fix 0.56 / both fixes 0.85–0.89 on the 2026-11-04 G2 recordings (H5 legacy 0.45).
DELIVERY_MIN_FRAMES = 20
DELIVERY_RATIO_OK = 0.7                    # measured decel / IDM demand (p50)
THROTTLE_ON = 0.02
THROTTLE_WHILE_BRAKING_MAX_FRAC = 0.10     # throttle > THROTTLE_ON while IDM < threshold
MEASUREMENT_MIN_ACCEL_MPS2 = 1.0           # steady-following transients (h6/g1) decorrelate the recorded speed from the controller's
                                           # sample: ratio 0.66–0.70 at 0.5, 0.75–0.80 at 1.0; stops read 0.96–1.08 at either
MEASUREMENT_MIN_FRAMES = 20
MEASUREMENT_RATIO_OK: Tuple[float, float] = (0.5, 1.6)   # the 2026-02-10 cross-filter formula reads ≈ 4.6
MEASUREMENT_MISMATCH_RATIO = 2.5           # per-frame |PID-measured| / |true| above this is a mismatch frame
MEASUREMENT_MISMATCH_RUN_FRAMES = 10       # one issue per run of this many frames
OVERSPEED_PIN_DEFAULT_MPS2 = 0.18 * 2.4    # overspeed_brake_max · max_decel → accel_cmd_raw pinned at −0.432
PIN_TOL_MPS2 = 0.02
SMOOTH_WINDOW_S = 0.3                      # frame-to-frame speed on the loop clock is ±2 m/s² noisy


def _f(a) -> Optional[np.ndarray]:
    if a is None:
        return None
    arr = np.asarray(a, dtype=float).reshape(-1)
    return arr if arr.size else None


def smoothed_accel(speed, time, window_s: float = SMOOTH_WINDOW_S) -> np.ndarray:
    """Central-difference acceleration smoothed over ``window_s`` (m/s²); NaN where the clock does not advance."""
    v, t = _f(speed), _f(time)
    n = min(len(v), len(t))
    v, t = v[:n], t[:n]
    if n < 3:
        return np.full(n, np.nan)
    a = np.gradient(v, t)
    dt = float(np.median(np.diff(t))) if n > 1 else 0.0
    k = max(1, int(round(window_s / dt))) if dt > 1e-4 else 1
    if k > 1:
        a = np.convolve(a, np.ones(k) / k, mode="same")
    return a


def idm_delivery(speed, time, idm, *, acc_active=None, throttle=None, brake=None, accel_cmd_raw=None,
                 pin_mps2: float = OVERSPEED_PIN_DEFAULT_MPS2, idm_threshold: float = IDM_BRAKING_THRESHOLD_MPS2) -> Dict:
    """How much of IDM's braking demand the stack delivered, and what it did instead."""
    v, t, d = _f(speed), _f(time), _f(idm)
    out: Dict = {"n": 0, "verdict": "not_exercised", "idm_threshold_mps2": idm_threshold, "pin_mps2": pin_mps2}
    if v is None or t is None or d is None:
        out["summary"] = "IDM delivery: fields absent"
        return out
    n = min(len(v), len(t), len(d))
    a = smoothed_accel(v[:n], t[:n])
    d = d[:n]
    m = np.isfinite(d) & (d < idm_threshold) & np.isfinite(a)
    act = _f(acc_active)
    if act is not None:
        m &= act[:n] > 0.5
    out["n"] = int(m.sum())
    if out["n"] < DELIVERY_MIN_FRAMES:
        out["summary"] = f"IDM delivery: not exercised ({out['n']} frames with IDM < {idm_threshold} m/s², need {DELIVERY_MIN_FRAMES})"
        return out
    out["delivered_ratio_p50"] = float(np.median(a[m] / d[m]))
    out["idm_p50"] = float(np.median(d[m]))
    out["measured_decel_p50"] = float(-np.median(a[m]))
    thr = _f(throttle)
    out["throttle_frac"] = float(np.mean(thr[:n][m] > THROTTLE_ON)) if thr is not None else float("nan")
    brk = _f(brake)
    out["brake_zero_frac"] = float(np.mean(brk[:n][m] <= 0.0)) if brk is not None else float("nan")
    raw = _f(accel_cmd_raw)
    out["pinned_frac"] = float(np.mean(np.abs(raw[:n][m] + pin_mps2) < PIN_TOL_MPS2)) if raw is not None else float("nan")
    ok = out["delivered_ratio_p50"] >= DELIVERY_RATIO_OK and (np.isnan(out["throttle_frac"]) or out["throttle_frac"] <= THROTTLE_WHILE_BRAKING_MAX_FRAC)
    out["verdict"] = "ok" if ok else "under_delivered"
    out["summary"] = (f"IDM delivery ({out['n']} frames, IDM p50 {out['idm_p50']:.2f} m/s²): delivered/IDM p50 {out['delivered_ratio_p50']:.2f} "
                      f"(contract ≥ {DELIVERY_RATIO_OK}); throttle on {out['throttle_frac']:.0%} (≤ {THROTTLE_WHILE_BRAKING_MAX_FRAC:.0%}); "
                      f"brake 0 on {out['brake_zero_frac']:.0%}; accel_cmd_raw pinned at −{pin_mps2:.2f} on {out['pinned_frac']:.0%} → {out['verdict'].upper()}")
    return out


def measurement_ratio(pid_measured, speed, time, *, min_accel: float = MEASUREMENT_MIN_ACCEL_MPS2) -> Dict:
    """p50 of (what the inner loop compared against) / (true acceleration) over frames that accelerate."""
    pm, v, t = _f(pid_measured), _f(speed), _f(time)
    out: Dict = {"n": 0, "verdict": "absent", "ratio_ok": MEASUREMENT_RATIO_OK}
    if pm is None or v is None or t is None or not np.isfinite(pm).any():
        out["summary"] = "inner-loop measurement: field absent (recorded since 2026-11-04)"
        return out
    n = min(len(pm), len(v), len(t))
    a = smoothed_accel(v[:n], t[:n])
    sel = np.isfinite(pm[:n]) & np.isfinite(a) & (np.abs(a) > min_accel)
    out["n"] = int(sel.sum())
    if out["n"] < MEASUREMENT_MIN_FRAMES:
        out["verdict"] = "not_exercised"
        out["summary"] = f"inner-loop measurement: not exercised ({out['n']} frames with |a| > {min_accel}, need {MEASUREMENT_MIN_FRAMES})"
        return out
    out["ratio_p50"] = float(np.median(pm[:n][sel] / a[sel]))
    lo, hi = MEASUREMENT_RATIO_OK
    out["verdict"] = "ok" if lo <= out["ratio_p50"] <= hi else "mismatch"
    out["summary"] = (f"inner-loop measurement ({out['n']} frames): PID-measured / true accel p50 {out['ratio_p50']:.2f} "
                      f"(contract {lo}–{hi}; the 2026-02-10 cross-filter formula gives ≈ 4.6) → {out['verdict'].upper()}")
    return out


def mismatch_runs(pid_measured, speed, time, *, ratio: float = MEASUREMENT_MISMATCH_RATIO,
                  min_accel: float = MEASUREMENT_MIN_ACCEL_MPS2, min_run: int = MEASUREMENT_MISMATCH_RUN_FRAMES) -> List[Tuple[int, int]]:
    """(start, end) frame runs where the inner loop's acceleration is > ``ratio`` × the true one."""
    pm, v, t = _f(pid_measured), _f(speed), _f(time)
    if pm is None or v is None or t is None:
        return []
    n = min(len(pm), len(v), len(t))
    a = smoothed_accel(v[:n], t[:n])
    bad = np.isfinite(pm[:n]) & np.isfinite(a) & (np.abs(a) > min_accel) & (np.abs(pm[:n]) > ratio * np.abs(a)) & (np.sign(pm[:n]) == np.sign(a))
    runs: List[Tuple[int, int]] = []
    start = None
    for i, b in enumerate(bad):
        if b and start is None:
            start = i
        elif not b and start is not None:
            if i - start >= min_run:
                runs.append((start, i - 1))
            start = None
    if start is not None and n - start >= min_run:
        runs.append((start, n - 1))
    return runs


def throttle_into_lead_mask(throttle, idm, acc_active=None, *, idm_threshold: float = IDM_BRAKING_THRESHOLD_MPS2,
                            throttle_on: float = THROTTLE_ON) -> np.ndarray:
    thr, d = _f(throttle), _f(idm)
    if thr is None or d is None:
        return np.zeros(0, dtype=bool)
    n = min(len(thr), len(d))
    m = (thr[:n] > throttle_on) & np.isfinite(d[:n]) & (d[:n] < idm_threshold)
    act = _f(acc_active)
    if act is not None:
        m &= act[:n] > 0.5
    return m


def throttle_into_lead_onsets(throttle, idm, acc_active=None, **kw) -> np.ndarray:
    """Frame indices where a throttle-while-IDM-brakes episode begins."""
    m = throttle_into_lead_mask(throttle, idm, acc_active, **kw)
    if not m.size:
        return np.zeros(0, dtype=int)
    onsets = np.where(m[1:] & ~m[:-1])[0] + 1
    if m[0]:
        onsets = np.concatenate(([0], onsets))
    return onsets.astype(int)


def format_text(delivery: Dict, measurement: Optional[Dict] = None) -> str:
    lines = [delivery.get("summary", "")]
    if measurement is not None:
        lines.append(measurement.get("summary", ""))
    return "\n".join(x for x in lines if x)
