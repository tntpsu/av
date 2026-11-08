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

    speed-hold contract (T-LONG-ARC-SPEED-SHORTFALL, 2026-11-07): on planner-owned STEADY frames (owner profile/planner,
                           |κ| not changing, |reference_accel| small) the car holds target_speed_final — median v − target
                           within ±HOLD_ERR_OK_MPS and the share of frames that sit > HOLD_ERR_MIN_MPS off target with
                           the command inside the deadband (the outer loop has no authority) ≤ HOLD_DEAD_ZONE_FRAC_OK.
                           ``speed_hold_authority()``; consumers ``invariant_lint.check_speed_hold_authority``,
                           analyze_drive_overall §28b, issue type ``speed_hold_shortfall``, triage ``outer_speed_loop_inactive``,
                           layer-health flag ``speed_hold_dead_zone``.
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
HOLD_ERR_MIN_MPS = 0.10                    # a steady frame this far off target is a shortfall frame
HOLD_ERR_OK_MPS = 0.05                     # |median(v − target)| on steady planner-owned frames (closed_pi holds 0.02–0.04 on the harness)
HOLD_DEAD_ZONE_FRAC_OK = 0.25              # reported only (not a verdict input since Phase G): legacy s_loop 11-07 0.4–0.9, closed_pi 0.1–0.7
HOLD_DEADBAND_MPS2 = 0.05                  # control.longitudinal.continuous_accel_deadband
HOLD_REF_ACCEL_MAX_MPS2 = 0.15             # planner at target (its ramp is over) — recorded reference_accel_mps2 since 2026-11-07
HOLD_MIN_FRAMES = 40
HOLD_STEADY_KAPPA_RATE = 0.0005            # |dκ/frame| below this the curvature is steady (not entry/exit)
HOLD_STEADY_TARGET_RATE = 0.02             # |d target_speed_final / frame| (m/s) below this the target is steady (not the launch ramp)
HOLD_MIN_SPEED_MPS = 1.0
PLANNER_OWNERS = ("profile", "planner", "target_limit", "posted_limit")   # speed_owner_binding labels the governor owns (ACC frames excluded via acc_active); posted_limit since 2026-11-08
HOLD_JUDGED_OWNERS = ("profile", "planner", "target_limit")   # owners whose hold error is JUDGED; posted_limit frames are reported as v/limit (the Unity plant holds
                                                                # 0.90–0.98 of a posted limit by its own speedPrevention band — T-UNITY-SPEED-PREVENTION-BAND)
POSTED_LIMIT_BACKSTOP_WARN_FRAC = 0.05     # runtime backstop binding above this = YAML/Unity disagreement; 1–2 % is odometer offset at segment boundaries
POSTED_LIMIT_UNBOUND_TOL_MPS = 0.10        # target_speed_final above vehicle/speed_limit by more than this = the owner chain did not bind the posted limit
POSTED_LIMIT_UNBOUND_WARN_FRAC = 0.02      # fraction of moving frames; the legacy chain reads 0.39 on hairpin_15, 0.00 everywhere else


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


def speed_hold_authority(speed, target_final, owner, accel_cmd_raw, *, curvature=None, reference_accel=None, acc_active=None, speed_limit=None,
                         throttle=None, throttle_effective=None,
                         deadband: float = HOLD_DEADBAND_MPS2, err_min: float = HOLD_ERR_MIN_MPS,
                         min_frames: int = HOLD_MIN_FRAMES) -> Dict:
    """Speed-hold contract on planner-owned steady frames (T-LONG-ARC-SPEED-SHORTFALL, 2026-11-07).

    Steady = owner in PLANNER_OWNERS and not acc_active, speed > HOLD_MIN_SPEED_MPS, |d target/frame| < HOLD_STEADY_TARGET_RATE, |dκ/frame| < HOLD_STEADY_KAPPA_RATE when curvature is
    given, |reference_accel| < HOLD_REF_ACCEL_MAX_MPS2 when given (the planner's ramp is over, it asks for ~0).
    Returns median / p10 of v − target, the dead-zone fraction (frames > err_min off target whose command sits inside
    the deadband — reported, not judged) and a verdict: 'ok', 'shortfall' (|median| > HOLD_ERR_OK_MPS),
    'not_exercised' (< min_frames) or 'absent' (fields missing).
    The legacy stack read median −0.09 … −0.13 / dead-zone 0.5+ on s_loop's R40 arcs; closed_pi holds ±0.05 on the harness.
    `speed_limit` (vehicle/speed_limit, 2026-11-08): the hold target is min(target_final, posted limit) — the same quantity the
    SpeedCompliance scorer uses. Before T-LONG-POSTED-LIMIT-NOT-IN-TARGET the owner chain never bound the posted limit, so a
    legacy hairpin recording reads target 12.0 on straights posted at 6.71 and Unity's clamp holds the car there (p10 −5.37 without
    the min)."""
    v = _f(speed); tgt = _f(target_final); cmd = _f(accel_cmd_raw)
    if v is None or tgt is None or owner is None or cmd is None:
        return {"verdict": "absent", "frames": 0, "summary": "speed / target_speed_final / speed_owner_binding / accel_cmd_raw missing"}
    lim = _f(speed_limit)
    limit_bound_frac = 0.0
    if lim is not None and len(lim) >= len(tgt):
        lim = lim[:len(tgt)]
        _use = np.isfinite(lim) & (lim > 0.1) & (lim < tgt - 1e-6)
        limit_bound_frac = float(np.mean(_use)) if len(_use) else 0.0
        tgt = np.where(_use, lim, tgt)
    own = np.asarray([o.decode() if isinstance(o, (bytes, np.bytes_)) else str(o) for o in np.asarray(owner).reshape(-1)])
    n = min(len(v), len(tgt), len(own), len(cmd))
    v, tgt, own, cmd = v[:n], tgt[:n], own[:n], cmd[:n]
    steady = np.isin(own, PLANNER_OWNERS) & (v > HOLD_MIN_SPEED_MPS) & np.isfinite(tgt) & (tgt > 0.1)
    aa = _f(acc_active)
    if aa is not None and len(aa) >= n:
        steady &= ~(aa[:n] > 0.5)          # ACC-owned frames: the owner resolver, not the governor, set the target
    # the target itself must be steady (not the launch ramp or a profile step): |d target / frame| < 0.02 m/s
    steady &= np.abs(np.gradient(np.nan_to_num(tgt))) < HOLD_STEADY_TARGET_RATE
    k = _f(curvature)
    if k is not None and len(k) >= n:
        dk = np.abs(np.gradient(k[:n]))
        steady &= dk < HOLD_STEADY_KAPPA_RATE
    ra = _f(reference_accel)
    if ra is not None and len(ra) >= n:
        ra = ra[:n]
        steady &= ~np.isfinite(ra) | (np.abs(np.nan_to_num(ra)) < HOLD_REF_ACCEL_MAX_MPS2)
    # posted-limit-owned frames: JUDGED on the 2026-11-08 player (the plant applies the commanded throttle up to the hard clamp —
    # `throttle_effective` present and ≥ 0.5 of the command near the limit); REPORTED, not judged, on a legacy player, whose
    # speed-prevention band (throttle × 0.15 above 0.90 of the limit, 0 above 0.98) held the car at ≈ 0.975 whatever the stack asked.
    limit_owned = steady & (own == "posted_limit")
    limit_txt = ""
    plant_delivers = False
    if limit_owned.any() and throttle is not None and throttle_effective is not None:
        try:
            from tools.actuator_map import throttle_band_response
        except ImportError:  # pragma: no cover
            from actuator_map import throttle_band_response  # type: ignore
        band = throttle_band_response(v, lim if lim is not None else tgt, _f(throttle), _f(throttle_effective), min_frames=5)
        plant_delivers = bool(band is not None and np.isfinite(band.get("delivery_median", np.nan)) and not band["legacy_band"])
    if int(limit_owned.sum()) >= min_frames and not plant_delivers:
        ratio = v[limit_owned] / np.where(tgt[limit_owned] > 0.1, tgt[limit_owned], np.nan)
        limit_txt = (f"; posted-limit-owned frames {int(limit_owned.sum())}: v/limit median {np.nanmedian(ratio):.3f} "
                     f"(p10 {np.nanpercentile(ratio, 10):.3f}; reported, not judged — legacy player: Unity's band holds 0.90–0.98 of a posted limit)")
    if not plant_delivers:
        steady &= ~limit_owned
    else:
        limit_txt = f"; {int(limit_owned.sum())} posted-limit-owned frames judged (plant delivers the commanded throttle)"
    if int(steady.sum()) < min_frames:
        return {"verdict": "not_exercised", "frames": int(steady.sum()), "limit_frames": int(limit_owned.sum()),
                "summary": f"only {int(steady.sum())} judged planner-owned steady frames (need {min_frames}){limit_txt}"}
    err = v[steady] - tgt[steady]
    off = np.abs(err) > err_min
    dead = off & (np.abs(cmd[steady]) < deadband)
    dead_frac = float(dead.sum() / max(1, off.sum())) if off.any() else 0.0
    med = float(np.median(err)); p10 = float(np.percentile(err, 10))
    # Verdict on the MEDIAN only. The dead-zone fraction is reported, not judged: in the closed_pi cascade a frame can sit
    # off target with a small command while the inner loop is already delivering the correction (its noisy per-frame
    # measurement decides the sign), so a per-frame authority test misreads a working loop (11-07 Phase G: hwy −0.04 median
    # with 68 % "dead" frames). The legacy stack is identified by the median (−0.08 … −0.25) and by the fraction anyway.
    shortfall = abs(med) > HOLD_ERR_OK_MPS
    _tgt_name = "target" if limit_bound_frac < 0.01 else f"min(target, posted limit; limit lower on {100 * limit_bound_frac:.0f} % of frames)"
    summary = (f"planner-owned steady frames {int(steady.sum())}: v − {_tgt_name} median {med:+.2f} m/s (p10 {p10:+.2f}); "
               f"{100 * off.mean():.0f} % of them > {err_min:.2f} m/s off target, {100 * dead_frac:.0f} % of those with the "
               f"command inside the {deadband:.2f} m/s² deadband{limit_txt}")
    return {"verdict": "shortfall" if shortfall else "ok", "frames": int(steady.sum()), "err_median_mps": med, "err_p10_mps": p10,
            "off_target_frac": float(off.mean()), "dead_zone_frac": dead_frac, "limit_bound_frac": limit_bound_frac,
            "limit_frames": int(limit_owned.sum()), "summary": summary,
            "ok": {"err_median_abs_max": HOLD_ERR_OK_MPS, "dead_zone_frac_max": HOLD_DEAD_ZONE_FRAC_OK}}


def posted_limit_unbound(speed, target_final, speed_limit, *, acc_active=None, tol: float = POSTED_LIMIT_UNBOUND_TOL_MPS,
                         min_speed: float = HOLD_MIN_SPEED_MPS) -> Dict:
    """Fraction of moving, non-ACC frames whose target_speed_final exceeds the posted limit (vehicle/speed_limit) by > tol
    (T-LONG-POSTED-LIMIT-NOT-IN-TARGET, 2026-11-08). The owner chain must bind min(config target, posted limit); when it does
    not, Unity's CarController clamp supplies the compliance while the stack saturates against it (hairpin straights: target 12.0,
    posted 6.71, throttle pinned at the 0.45 cap, outer loop at +0.6 m/s²). Returns {'verdict': 'ok' | 'unbound' | 'absent',
    'frac', 'frames', 'max_excess_mps', 'summary'}; the WARN threshold is POSTED_LIMIT_UNBOUND_WARN_FRAC."""
    v = _f(speed); tgt = _f(target_final); lim = _f(speed_limit)
    if v is None or tgt is None or lim is None:
        return {"verdict": "absent", "frac": 0.0, "frames": 0, "summary": "speed / target_speed_final / speed_limit missing"}
    n = min(len(v), len(tgt), len(lim)); v, tgt, lim = v[:n], tgt[:n], lim[:n]
    moving = (v > min_speed) & np.isfinite(tgt) & np.isfinite(lim) & (lim > 0.1)
    aa = _f(acc_active)
    if aa is not None and len(aa) >= n:
        moving &= ~(aa[:n] > 0.5)
    if int(moving.sum()) < HOLD_MIN_FRAMES:
        return {"verdict": "absent", "frac": 0.0, "frames": int(moving.sum()), "summary": f"only {int(moving.sum())} moving planner frames"}
    excess = tgt[moving] - lim[moving]
    over = excess > tol
    frac = float(over.mean())
    verdict = "unbound" if frac > POSTED_LIMIT_UNBOUND_WARN_FRAC else "ok"
    summary = (f"target_speed_final above the posted limit by > {tol:.2f} m/s on {100 * frac:.0f} % of {int(moving.sum())} moving frames"
               + (f" (max excess {float(excess.max()):+.2f} m/s)" if over.any() else ""))
    return {"verdict": verdict, "frac": frac, "frames": int(moving.sum()), "max_excess_mps": float(excess.max()) if len(excess) else 0.0,
            "summary": summary}

