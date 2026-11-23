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

from typing import Dict, List, Optional, Sequence, Tuple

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


# ---------------------------------------------------------------------------
# Throttle near the posted limit + hard clamp (T-UNITY-SPEED-PREVENTION-BAND, 2026-11-08)
# ---------------------------------------------------------------------------
BAND_RATIO_MIN = 0.90                      # v / posted limit above which Unity's legacy band attenuated the throttle (×0.15; 0 above 0.98)
BAND_THROTTLE_CMD_MIN = 0.02               # a command this small says nothing about delivery
BAND_DELIVERY_LEGACY_MAX = 0.35            # median throttle_effective / throttle_cmd below this = the legacy band (reads ≈ 0.15 or 0). The clamp-only player reads
                                           # 0.46–1.02: Unity's per-second throttle slew (0.7/s) lags the stack's short pulses, so delivery is < 1 on pulsed commands
                                           # (hill's 30 mph straights 0.46–0.52 on 2026-11-08) — not a band
BAND_MIN_FRAMES = 20
CLAMP_WARN_FRAC = 0.01                     # hard clamp firing on more than this fraction of moving frames AND trimming more than CLAMP_WARN_CUT_MPS: the stack is not holding the limit
CLAMP_WARN_CUT_MPS = 0.10                  # a car holding exactly the posted limit rides the clamp by a few hundredths (hairpin 0.06–0.07 m/s on the sub-stepped tyre) — benign
CLAMP_ARRIVAL_WARN_MPS = 0.35              # arriving at a posted-limit step-down more than this over the NEW limit: brakeDecelMax 5.0 m/s² × the 0.070 s long frame is all the brake
                                           # removes between two recorded frames, so the hard clamp took the rest in one physics step (T-LINT-CLAMP-CUT-SAMPLED, 2026-11-23)
LIMIT_STEP_MIN_MPS = 0.2                   # rejects float noise in the recorded limit; a 1 mph posted change is 0.45 m/s


def throttle_band_response(speed, speed_limit, throttle_cmd, throttle_effective, *, ratio_min: float = BAND_RATIO_MIN,
                           cmd_min: float = BAND_THROTTLE_CMD_MIN, min_frames: int = BAND_MIN_FRAMES) -> Optional[Dict]:
    """How much of the commanded throttle the plant applied near the posted limit (v/limit > ratio_min, cmd > cmd_min).

    Returns None when `throttle_effective` is absent (a player before the 2026-11-08 rebuild — the arm key) or when fewer than
    `min_frames` frames qualify. Otherwise {'n', 'delivery_median' (effective / cmd), 'cut_frac' (effective ≈ 0 while cmd > cmd_min
    above 0.98), 'v_ratio_median', 'legacy_band' (delivery < BAND_DELIVERY_LEGACY_MAX)}. The legacy band reads ≈ 0.15 / 0; the
    clamp-only player ≈ 1.0 (the per-second slew is the only difference between command and delivery)."""
    v, lim, cmd, eff = _f(speed), _f(speed_limit), _f(throttle_cmd), _f(throttle_effective)
    if v is None or lim is None or cmd is None or eff is None:
        return None
    n = min(len(v), len(lim), len(cmd), len(eff)); v, lim, cmd, eff = v[:n], lim[:n], cmd[:n], eff[:n]
    ok = np.isfinite(eff) & np.isfinite(lim) & (lim > 0.1) & (v > 1.0)
    if not np.isfinite(eff[ok]).any():
        return None
    ratio = np.where(ok, v / np.where(lim > 0.1, lim, np.nan), np.nan)
    sel = ok & (ratio > ratio_min) & (cmd > cmd_min)
    if int(sel.sum()) < min_frames:
        return {"n": int(sel.sum()), "delivery_median": float("nan"), "cut_frac": float("nan"), "v_ratio_median": float("nan"),
                "legacy_band": False, "summary": f"only {int(sel.sum())} frames above {ratio_min:.2f} of the posted limit with throttle > {cmd_min}"}
    delivery = eff[sel] / cmd[sel]
    cut = sel & (ratio > 0.98) & (eff < 0.005)
    d_med = float(np.median(delivery)); cut_frac = float(cut.sum() / max(1, (sel & (ratio > 0.98)).sum()))
    legacy = d_med < BAND_DELIVERY_LEGACY_MAX
    summary = (f"above {ratio_min:.2f} of the posted limit the plant applied {100 * d_med:.0f} % of the commanded throttle "
               f"({int(sel.sum())} frames; v/limit median {float(np.nanmedian(ratio[sel])):.3f}; throttle cut on {100 * cut_frac:.0f} % of frames above 0.98)")
    return {"n": int(sel.sum()), "delivery_median": d_med, "cut_frac": cut_frac, "v_ratio_median": float(np.nanmedian(ratio[sel])),
            "legacy_band": bool(legacy), "summary": summary}


def limit_step_arrivals(speed, speed_limit, clamp_cut=None, *, min_step_mps: float = LIMIT_STEP_MIN_MPS) -> List[Dict]:
    """Each posted-limit step-down: the speed on the last frame under the OLD limit minus the NEW limit — what the car carried into it.

    Speed and limit are states, so this reads the same whatever the sample phase. `vehicle/speed_clamp_cut_mps` is the cut of ONE
    FixedUpdate and reaches a recording only when a sample lands on that step: on 2026-11-22/23 it caught 1 of hairpin_15's 12
    step-downs and 0 of mixed_radius's 8, for an arrival 0.66–1.85 m/s over the new limit on every one (T-LINT-CLAMP-CUT-SAMPLED).
    `recorded_cut_mps` is that field within one frame of the step (the cut and the limit are not sampled on the same physics step)."""
    v, lim = _f(speed), _f(speed_limit)
    if v is None or lim is None:
        return []
    n = min(len(v), len(lim)); v, lim = v[:n], lim[:n]
    cut = _f(clamp_cut)
    out: List[Dict] = []
    for i in np.where(np.r_[False, (lim[:-1] - lim[1:]) > min_step_mps])[0]:
        if not (lim[i] > 0.1 and np.isfinite(v[i - 1]) and v[i - 1] > 1.0):
            continue
        out.append({"frame": int(i), "limit_from_mps": float(lim[i - 1]), "limit_to_mps": float(lim[i]), "arrival_speed_mps": float(v[i - 1]),
                    "excess_mps": float(v[i - 1] - lim[i]),
                    "recorded_cut_mps": float(np.nanmax(cut[i - 1:i + 2])) if cut is not None and len(cut) > i and np.isfinite(cut[i - 1:i + 2]).any() else 0.0})
    return out


def clamp_events(speed_clamp_active, time, speed=None, clamp_cut=None, speed_limit=None) -> Dict:
    """Hard velocity clamp firings: frames, fraction of moving frames, runs, max cut (m/s). The clamp is the one plant-side
    limit; it should fire only where a posted-limit step is reached before the stack's odometer sees it (segment boundaries).

    With `speed_limit`: `arrivals` / `max_arrival_excess_mps` (limit_step_arrivals) and `max_cut_steady_mps` — the largest recorded cut
    AWAY from a limit step, where every physics step cuts alike and a per-frame sample is representative. `max_cut_mps` stays the raw
    maximum: at a step it is a lower bound that depends on the sample phase, never a verdict."""
    act, t = _f(speed_clamp_active), _f(time)
    if act is None or t is None:
        return {"frames": 0, "frac": 0.0, "runs": 0, "max_cut_mps": 0.0, "max_cut_steady_mps": 0.0, "step_downs": 0,
                "max_arrival_excess_mps": 0.0, "arrivals": [], "summary": "speed_clamp_active missing"}
    n = min(len(act), len(t)); act = act[:n] > 0.5
    moving = np.ones(n, dtype=bool)
    v = _f(speed)
    if v is not None and len(v) >= n:
        moving = v[:n] > 1.0
    frames = int((act & moving).sum()); frac = float(frames / max(1, moving.sum()))
    runs = int(np.sum(np.diff(np.concatenate([[0], act.astype(int)])) == 1))
    cut = _f(clamp_cut)
    have_cut = cut is not None and len(cut) >= n
    max_cut = float(np.nanmax(cut[:n][act])) if have_cut and act.any() else 0.0
    arrivals = limit_step_arrivals(v[:n], np.asarray(speed_limit, dtype=float).reshape(-1)[:n], cut) if v is not None and speed_limit is not None else []
    steady = act.copy()
    for a in arrivals:
        steady[max(0, a["frame"] - 1): a["frame"] + 2] = False
    max_cut_steady = float(np.nanmax(cut[:n][steady])) if have_cut and steady.any() else 0.0
    max_arrival = max((a["excess_mps"] for a in arrivals), default=0.0)
    summary = f"hard clamp fired on {frames} frames ({100 * frac:.1f} % of moving; {runs} run(s); max cut {max_cut_steady:.2f} m/s)"
    if arrivals:
        seen = sum(1 for a in arrivals if a["recorded_cut_mps"] > CLAMP_WARN_CUT_MPS)
        summary += (f"; {len(arrivals)} posted-limit step-down(s), arrival {max_arrival:+.2f} m/s vs the new limit at worst "
                    f"(the per-step cut field recorded {seen} of them)")
    return {"frames": frames, "frac": frac, "runs": runs, "max_cut_mps": max_cut, "max_cut_steady_mps": max_cut_steady,
            "step_downs": len(arrivals), "max_arrival_excess_mps": float(max_arrival), "arrivals": arrivals, "summary": summary}


# ---------------------------------------------------------------------------
# Tyre limit cycle — WheelCollider forward slip by speed bin (T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS, 2026-11-08)
# ---------------------------------------------------------------------------
SLIP_SPEED_BINS: Tuple[Tuple[float, float], ...] = tuple((float(lo), float(lo + 1)) for lo in range(3, 16))
SLIP_LIMIT_CYCLE_MEDIAN = 0.10             # |forward slip| median in a bin above this = the tyre is hunting (legacy player 0.41–0.49; clean 0.002–0.01)
SLIP_STEADY_THROTTLE_MAX = 0.15
SLIP_STEADY_BRAKE_MAX = 0.10
SLIP_BIN_MIN_FRAMES = 60


def wheel_slip_by_speed(speed, forward_slip, throttle=None, brake=None, *, bins=SLIP_SPEED_BINS,
                        min_frames: int = SLIP_BIN_MIN_FRAMES) -> Optional[Dict]:
    """Median |forward slip| (mean over the four wheels) per 1 m/s speed bin on steady frames (throttle < 0.15, brake < 0.1), the
    per-frame slip-sign flip fraction, and `limit_cycle` = any populated bin above SLIP_LIMIT_CYCLE_MEDIAN. None when the slip
    field is absent. The legacy single-step player reads 0.41–0.49 in the 5–9 m/s bins with the sign flipping on ~45 % of
    consecutive frames (wheels alternately spinning and locking against the body); a correctly integrated tyre reads < 0.02."""
    v = _f(speed)
    if v is None or forward_slip is None:
        return None
    fs = np.asarray(forward_slip, dtype=float)
    if fs.ndim == 2:
        slip_mean = fs.mean(axis=1); sign = np.sign(fs[:, 0])
    else:
        slip_mean = fs.reshape(-1); sign = np.sign(slip_mean)
    n = min(len(v), len(slip_mean)); v, slip_mean, sign = v[:n], slip_mean[:n], sign[:n]
    steady = np.ones(n, dtype=bool)
    th, br = _f(throttle), _f(brake)
    if th is not None and len(th) >= n:
        steady &= th[:n] < SLIP_STEADY_THROTTLE_MAX
    if br is not None and len(br) >= n:
        steady &= br[:n] < SLIP_STEADY_BRAKE_MAX
    steady &= np.isfinite(slip_mean)
    out_bins = []
    worst = None
    for lo, hi in bins:
        m = steady & (v >= lo) & (v < hi)
        if int(m.sum()) < min_frames:
            continue
        med = float(np.median(np.abs(slip_mean[m])))
        flips = float(np.mean(sign[m][1:] != sign[m][:-1])) if m.sum() > 1 else 0.0
        out_bins.append({"speed_lo": lo, "speed_hi": hi, "n": int(m.sum()), "slip_median": med, "sign_flip_frac": flips})
        if med > SLIP_LIMIT_CYCLE_MEDIAN and (worst is None or med > worst["slip_median"]):
            worst = out_bins[-1]
    limit_cycle = worst is not None
    cyc = [b for b in out_bins if b["slip_median"] > SLIP_LIMIT_CYCLE_MEDIAN]
    if limit_cycle:
        summary = (f"tyre limit cycle: |forward slip| median {worst['slip_median']:.2f} at {worst['speed_lo']:.0f}–{worst['speed_hi']:.0f} m/s "
                   f"(sign flips on {100 * worst['sign_flip_frac']:.0f} % of frames); band {cyc[0]['speed_lo']:.0f}–{cyc[-1]['speed_hi']:.0f} m/s "
                   f"over {len(cyc)} bin(s)")
    elif out_bins:
        summary = f"tyre steady: |forward slip| median ≤ {max(b['slip_median'] for b in out_bins):.3f} across {len(out_bins)} speed bin(s)"
    else:
        summary = "no speed bin with enough steady frames"
    return {"bins": out_bins, "limit_cycle": bool(limit_cycle), "worst": worst, "summary": summary}

