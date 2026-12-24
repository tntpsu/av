#!/usr/bin/env python3
"""LaneCompliance — was the car in the lane it was supposed to be in, and did it change lanes well?

Phase 0 of T-CAP-MULTILANE-HIGHWAY (2026-11-08): the scoring layer BEFORE any lane-change behaviour exists — the
SpeedCompliance lesson (nothing scored speed until 2026-10-11 and three months of "passing" runs drove at half the allowed
speed). The reference is one integer per frame, ``control/target_lane_index``, which the behaviour layer (Phase 3) will write;
until it exists the layer is ABSENT from the score (seven-layer weights unchanged, every existing recording scores
identically) and this module reports what the layer WOULD score with target = the configured ego lane.

Every lateral quantity is measured AT THE CAR from ``ground_truth/selected_lane_cross_track_road_frame_at_car`` (the scorer's
lateral-error frame since 2026-09-28), never from the lookahead lane lines; every rate is differentiated on a uniform grid
(T-METRIC-ACC-JERK-CADENCE-JITTER); every duration is in seconds. Two lanes (N = 2) at ±lane_width/2 until Phase 1 records
``ground_truth/lane_count`` / ``lane_width_m``; the lane width is the median GT lane-line spacing (fallback 3.6 m), exactly as
``drive_summary_core.gt_out_of_lane_mask`` derives its half-width.

Metrics: ``time_in_target_lane_frac`` (|cross-track to the target-lane centre| ≤ half_width − ego half-width, eligible frames
= after start-up, moving); ``lane_changes`` (each change of the target: success = in the target lane within
LANE_CHANGE_T_MAX_S and held LANE_CHANGE_HOLD_S; aborted = the target reverts first; failed otherwise); ``unintended_crossings``
(≥ 3 consecutive frames outside the target lane while the target is unchanged, outside manoeuvre windows);
``lateral_accel_p95_mps2`` over the manoeuvre windows (scored; ``lateral_jerk_p95_mps3`` is report-only — a third
derivative of a 28 Hz sampled position is quantisation noise; an IMU-grade lateral signal arrives with Phase 1); ``min_lead_gap_m`` during manoeuvres (the accepted lead only — every
actor arrives with Phase 1; labelled "lead only").

Usage:
    python3 tools/lane_compliance.py <recording.h5>
    from tools.lane_compliance import compute_lane_compliance, score_lane_compliance
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import h5py
import numpy as np

STARTUP_S = 10.0                 # same start-up exclusion as speed_utilization
MIN_SPEED_MPS = 1.0
MIN_ELIGIBLE_FRAMES = 60
CROSSING_MIN_FRAMES = 3
LANE_COUNT_DEFAULT = 2
LANE_WIDTH_FALLBACK_M = 3.6
RATE_GRID_S = 0.10               # lateral rates are differentiated on a 10 Hz uniform grid after a 0.5 s moving average: a sampled
RATE_SMOOTH_S = 0.50             # position at 28 Hz with mm quantisation and clock jitter supports a second derivative (accel), not a third

F_TIME = "vehicle/unity_time"
F_TIME_LEGACY = "vehicle/timestamps"
F_SPEED = "vehicle/speed"
F_SEL_IDX = "ground_truth/selected_lane_index"
F_EGO_IDX = "ground_truth/ego_lane_index"
F_SEL_OFF = "ground_truth/selected_lane_center_offset_road_frame"
F_EGO_OFF = "ground_truth/ego_lane_center_offset_road_frame"
F_CT_SEL = "ground_truth/selected_lane_cross_track_road_frame_at_car"
F_LEFT = "ground_truth/left_lane_line_x"
F_RIGHT = "ground_truth/right_lane_line_x"
F_GAP = "vehicle/radar_fwd_distance_m"
F_LANE_COUNT = "ground_truth/lane_count"          # Phase 1
F_LANE_WIDTH = "ground_truth/lane_width_m"        # Phase 1
F_TARGET = "control/target_lane_index"             # Phase 2
F_REF_SOURCE = "control/lane_reference_source"     # Phase 2: 'lane_model' | 'unity_selected' | ''
F_REF_CT = "control/lane_reference_cross_track_m"  # Phase 2: the at-car reference handed to the controller (+right)
F_RFO = "vehicle/road_frame_lateral_offset"
LANE_REFERENCE_IDENTITY_TOL_M = 0.001              # lane_model reference == Unity's selected-lane cross-track while target == selected


def _reg():
    try:
        from tools import scoring_registry as reg
    except ImportError:  # tools/ on sys.path
        import scoring_registry as reg  # type: ignore
    return reg


def _pose_clock():
    try:
        from tools import pose_clock as pc
    except ImportError:  # tools/ on sys.path
        import pose_clock as pc  # type: ignore
    return pc


def _str_arr(f: h5py.File, key: str, n: int):
    if key not in f:
        return None
    raw = f[key][:n]
    return np.asarray([x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x) for x in raw])


def _arr(f: h5py.File, key: str, n: int) -> Optional[np.ndarray]:
    if key not in f:
        return None
    a = np.asarray(f[key][:n], dtype=float)
    return a if a.size == n else None


def lane_width_from_lines(left, right, fallback: float = LANE_WIDTH_FALLBACK_M) -> float:
    """Median GT lane-line spacing where plausible (1–10 m, |x| < 20) — the OOL check's half-width rule, doubled."""
    if left is None or right is None:
        return float(fallback)
    left = np.asarray(left, dtype=float); right = np.asarray(right, dtype=float)
    width = right - left
    ok = np.isfinite(width) & (width >= 1.0) & (width <= 10.0) & (np.abs(left) < 20.0) & (np.abs(right) < 20.0)
    return float(np.median(width[ok])) if ok.any() else float(fallback)


def lane_center_offset(lane_index, lane_count: int, lane_width_m: float) -> np.ndarray:
    """Road-frame centre offset (+right) of lane i for N lanes: (i − (N−1)/2) · width. N = 2: lane 0 → −w/2, lane 1 → +w/2."""
    return (np.asarray(lane_index, dtype=float) - (lane_count - 1) / 2.0) * float(lane_width_m)


TARGET_LANE_COMMAND_LATENCY_WARN_S = 0.25           # commit → Unity's selected lane (T-LANE-CHANGE-COMMIT-TRANSPORT, 2026-11-18)


def target_lane_command_latency(f: h5py.File) -> Dict:
    """Time from each change of the commanded target lane to Unity's selected lane following it (the commit's transport delay).

    `unapplied` counts changes Unity never showed before the target changed again (or the run ended). Both fields are sampled on the
    stack's frames, so one frame of the figure is the state's own way back.
    """
    if F_TARGET not in f or F_SEL_IDX not in f or F_TIME not in f:
        return {"status": "absent"}
    n = min(f[F_TARGET].shape[0], f[F_SEL_IDX].shape[0], f[F_TIME].shape[0])
    tgt, sel, t = (np.asarray(f[k][:n]).astype(float) for k in (F_TARGET, F_SEL_IDX, F_TIME))
    idx = [i for i in range(1, n) if tgt[i] != tgt[i - 1] and tgt[i] >= 0 and tgt[i - 1] >= 0]
    from tools.exit_execution import active_config,verified_coordinate_changes
    if active_config(f) is not None:
        chart_changes=verified_coordinate_changes(f)
        idx=[i for i in idx if i not in chart_changes]
    if not idx:
        return {"status": "no_change", "n_changes": 0}
    lat, frames, unapplied = [], [], 0
    for j, i in enumerate(idx):
        end = idx[j + 1] if j + 1 < len(idx) else n
        hit = np.flatnonzero(sel[i:end] == tgt[i])
        if hit.size == 0:
            unapplied += 1
            continue
        lat.append(round(float(t[i + hit[0]] - t[i]), 3))
        frames.append(int(hit[0]))
    return {"status": "ok", "n_changes": len(idx), "latency_s": lat, "latency_frames": frames, "unapplied": unapplied,
            "max_latency_s": max(lat) if lat else None}


def _uniform(t: np.ndarray, x: np.ndarray, h: float = RATE_GRID_S):
    t = np.asarray(t, float); x = np.asarray(x, float)
    ok = np.isfinite(t) & np.isfinite(x)
    t, x = t[ok], x[ok]
    if t.size < 4 or t[-1] - t[0] < 4 * h:
        return None, None
    tu = t[0] + h * np.arange(int(np.floor((t[-1] - t[0]) / h)) + 1)
    return tu, np.interp(tu, t, x)


def lateral_rates(t, ct) -> Dict[str, float]:
    """Lateral acceleration (scored) and jerk (report-only) of the cross-track to the target lane: 10 Hz uniform grid, 0.5 s moving
    average on position, then second / third differences. The accel p95 of a 3.6 m cosine change over 4 s reads ≈ 1.1 m/s² (closed
    form A/2·(π/T)²); the jerk at this sampling is dominated by position quantisation and clock jitter — scored only when an
    IMU-grade lateral signal is recorded (Phase 1)."""
    tu, xu = _uniform(t, ct)
    if tu is None:
        return {"accel_p95": float("nan"), "jerk_p95": float("nan")}
    h = float(tu[1] - tu[0]); k = max(1, int(round(RATE_SMOOTH_S / h)))
    if xu.size > k:
        xu = np.convolve(xu, np.ones(k) / k, mode="same")
    trim = k
    a = np.diff(xu, n=2) / h ** 2
    j = np.diff(xu, n=3) / h ** 3
    a = a[trim:-trim] if a.size > 2 * trim + 2 else a
    j = j[trim:-trim] if j.size > 2 * trim + 2 else j
    return {"accel_p95": float(np.percentile(np.abs(a), 95)) if a.size else float("nan"),
            "jerk_p95": float(np.percentile(np.abs(j), 95)) if j.size else float("nan")}


def compute_lane_compliance(path: str | Path, *, target_field: Optional[str] = None) -> Optional[Dict]:
    reg = _reg()
    target_field = target_field or reg.LANE_TARGET_FIELD
    with h5py.File(path, "r") as f:
        tkey = F_TIME if F_TIME in f else F_TIME_LEGACY
        need = (tkey, F_SPEED, F_SEL_IDX, F_EGO_IDX, F_SEL_OFF, F_CT_SEL)
        if any(k not in f for k in need):
            return {"status": "absent", "scored": False, "missing": [k for k in need if k not in f]}
        n = min(len(f[k]) for k in need)
        t = _arr(f, tkey, n); v = _arr(f, F_SPEED, n)
        sel_idx = _arr(f, F_SEL_IDX, n); ego_idx = _arr(f, F_EGO_IDX, n)
        sel_off = _arr(f, F_SEL_OFF, n); ct_sel = _arr(f, F_CT_SEL, n)
        left = _arr(f, F_LEFT, n); right = _arr(f, F_RIGHT, n)
        gap = _arr(f, F_GAP, n)
        scored = target_field in f
        tgt = _arr(f, target_field, n) if scored else None
        reason = _str_arr(f, "control/lane_change_reason", n)                      # Phase 4 (2026-11-14): the planner's own account of an abort
        margin = _arr(f, "control/lane_change_safety_margin_mps2", n) if "control/lane_change_safety_margin_mps2" in f else None
        lane_count = int(np.nanmax(_arr(f, F_LANE_COUNT, n))) if F_LANE_COUNT in f else LANE_COUNT_DEFAULT
        lane_width = float(np.nanmedian(_arr(f, F_LANE_WIDTH, n))) if F_LANE_WIDTH in f else lane_width_from_lines(left, right)
        clock = _pose_clock().pose_clock(f, n)
        connected_errors=connected_widths=None;chart_changes=set()
        from tools.exit_execution import active_config,independent_target_errors,verified_coordinate_changes
        route_configuration=active_config(f)
        purpose_report=None
        if ((route_configuration or {}).get('response_prediction') or {}).get('return_experiment_path'):
            from tools.physical_returns import analyze_returns
            purpose_report=analyze_returns(f)
        if route_configuration is not None and scored:
            connected_errors,connected_widths=independent_target_errors(f,n)
            chart_changes=verified_coordinate_changes(f)
    if any(a is None for a in (t, v, sel_idx, ego_idx, sel_off, ct_sel)) or (scored and tgt is None):
        return {"status": "absent", "scored": False, "missing": ["length mismatch"]}
    # Phase 2 (2026-11-11): −1 = no LaneModel on that frame (pre-launch / missing GT) → the ego lane, never a clamp to lane 0.
    target = (np.where(np.isfinite(tgt) & (tgt >= 0), np.round(tgt), np.round(ego_idx)).astype(int) if scored else np.round(ego_idx).astype(int))
    target_source = "control/target_lane_index" if scored else "ego lane (report-only)"
    half = lane_width / 2.0
    in_band = half - float(reg.EGO_HALF_WIDTH_M)
    # cross-track to the TARGET lane centre: car road-frame position = selected offset + selected cross-track
    ct_target = ct_sel + (sel_off - lane_center_offset(target, lane_count, lane_width))
    if connected_errors is not None:
        ct_target=connected_errors
        in_band=connected_widths/2.-float(reg.EGO_HALF_WIDTH_M)
        target_source+=' (independent connected world projection)'
    in_target = np.isfinite(ct_target) & (np.abs(ct_target) <= in_band)
    t0 = float(t[0])
    eligible = ((t - t0) >= STARTUP_S) & (v > MIN_SPEED_MPS) & np.isfinite(ct_target)
    n_el = int(eligible.sum())
    if n_el < MIN_ELIGIBLE_FRAMES:
        return {"status": "insufficient", "scored": scored, "target_source": target_source, "n_eligible": n_el,
                "lane_width_m": lane_width, "lane_count": lane_count}
    # lane-change events
    changes: List[Dict] = []
    windows: List[tuple] = []
    abort_returns: List[Dict] = []; return_windows: List[tuple] = []; last_justified_abort = None          # Phase 4 (2026-11-14)
    T_MAX = float(reg.LANE_CHANGE_T_MAX_S); HOLD = float(reg.LANE_CHANGE_HOLD_S)
    censor_run_end = str(getattr(reg, "LANE_CHANGE_RUN_END_CENSORING", "failed")) == "incomplete"
    purpose_returns={v['revert_frame']:v for v in (purpose_report or {}).get('accepted',[])
        if purpose_report.get('status')=='PASS' and v.get('physical_return_verified') is True}
    consumed_purpose_returns=set()
    idx_changes = [i for i in np.where(np.diff(target) != 0)[0] + 1 if i not in chart_changes]
    for i in idx_changes:
        if i in consumed_purpose_returns:
            continue  # the independently verified return is the same maneuver
        if not eligible[i]:
            continue
        prev_lane = int(target[i - 1]); new_lane = int(target[i])
        t_start = float(t[i])
        outcome, t_done, j_end = "failed", float("nan"), None
        j = i
        holding_at_run_end = False
        while j < n and (t[j] - t_start) <= T_MAX + HOLD:
            if target[j] != new_lane:                      # target reverted / moved again before completion
                outcome = "aborted" if target[j] == prev_lane else "superseded"
                j_end = j
                break
            if in_target[j]:
                # held for HOLD s?
                k = j
                while k + 1 < n and in_target[k + 1] and target[k + 1] == new_lane and (t[k + 1] - t[j]) < HOLD:
                    k += 1
                if (t[k] - t[j]) >= HOLD - 1e-9 or (k + 1 < n and in_target[k + 1] and (t[k + 1] - t[j]) >= HOLD):
                    t_done = float(t[j] - t_start)
                    outcome = "success" if t_done <= T_MAX else "failed"
                    j_end = k
                    break
                if k == n - 1 and (t[j] - t_start) <= T_MAX:
                    holding_at_run_end = True              # in lane in time, hold unbroken on the last frame: neither held nor failed
                j = k + 1
                continue
            j += 1
        # 2026-11-17 (T-LANE-CHANGE-RUN-END-CENSORED): no outcome was observed and success was still reachable when the recording stopped
        if censor_run_end and j_end is None and (holding_at_run_end or (t[n - 1] - t_start) < T_MAX):
            outcome = "incomplete"
            j_end = n - 1
        if j_end is None:
            j_end = min(n - 1, int(np.searchsorted(t, t_start + T_MAX)))
        if outcome=="aborted" and j_end in purpose_returns:
            proof=purpose_returns[j_end]
            if (proof['return_path']['from_lane']==new_lane and proof['return_path']['to_lane']==prev_lane
                    and proof['settled_frame']<n):
                consumed_purpose_returns.add(j_end)
                outcome="cancelled_verified"
                t_done=float(proof['completion_s'])
                j_end=proof['settled_frame']
        justified = False
        if outcome == "aborted" and str(getattr(reg, "LANE_CHANGE_ABORT_SCORING", "legacy")) == "justified_unpenalised" and reason is not None:
            # Phase 4 (2026-11-14): the planner aborted because its safety term failed mid-change (an accelerating follower / a braking leader) —
            # correct behaviour, recorded as `aborted_follower` / `aborted_leader` with a negative margin; not a failure of the manoeuvre
            seg = reason[i:j_end + 1]
            just_idx = np.where(np.isin(seg, ("aborted_follower", "aborted_leader")))[0]
            if len(just_idx):
                k_ = i + int(just_idx[0])
                justified = (margin is None) or (not np.isfinite(margin[k_])) or (margin[k_] < 0.05)
        if justified:
            outcome = "aborted_justified"
            last_justified_abort = (int(j_end), prev_lane, new_lane)
        # the reference RETURNING to the origin lane right after a justified abort is the abort's second half, not a change: the car is already in that lane
        if (last_justified_abort is not None and prev_lane == last_justified_abort[2] and new_lane == last_justified_abort[1]
                and (t[i] - t[last_justified_abort[0]]) <= T_MAX and in_target[i]):
            abort_returns.append({"frame": int(i), "t_s": round(t_start - t0, 2)})
            return_windows.append((int(i), int(min(n - 1, np.searchsorted(t, t[j_end] + 1.0)))))
            last_justified_abort = None
            continue
        changes.append({"frame": int(i), "t_s": round(t_start - t0, 2), "from": prev_lane, "to": new_lane, "outcome": outcome,
                        "completion_s": None if not np.isfinite(t_done) else round(t_done, 2)})
        windows.append((int(i), int(min(n - 1, np.searchsorted(t, t[j_end] + 1.0)))))
    in_window = np.zeros(n, dtype=bool)
    for a, b in windows + return_windows:
        in_window[a:b + 1] = True
    # unintended crossings: runs ≥ CROSSING_MIN_FRAMES outside the target lane, target unchanged, outside manoeuvre windows,
    # after the car has been in lane once
    # 2026-11-14 (T-LANE-CHANGE-ABORT-REACHABLE-SET, LANE_CHANGE_ABORT_WINDOW_SCORING "safety"): once a justified abort has reverted the target to the
    # ORIGIN lane, the body must stay in it — the crossing test runs inside that part of the window (and the return window) against the origin lane
    abort_safety = np.zeros(n, dtype=bool)
    purpose_safety = np.zeros(n,dtype=bool)
    for c,(a,b) in zip(changes,windows):
        if c['outcome']=='cancelled_verified':
            proof=next(v for v in purpose_returns.values() if a<=v['revert_frame']<=b)
            purpose_safety[proof['revert_frame']:b+1]=True
    abort_window_safety = str(getattr(reg, "LANE_CHANGE_ABORT_WINDOW_SCORING", "comfort")) == "safety"
    if abort_window_safety:
        for c, (a, b) in zip(changes, windows):
            if c["outcome"] == "aborted_justified":
                abort_safety[a:b + 1] |= (target[a:b + 1] == int(c["from"]))
        for (a, b) in return_windows:
            abort_safety[a:b + 1] = True
    out = eligible & ~in_target & (~in_window | abort_safety | purpose_safety)
    stable = np.ones(n, dtype=bool); stable[1:] = target[1:] == target[:-1]
    out &= stable
    # a crossing is a departure FROM the target lane: the car must have been in the target lane since the last target change
    # (a car still sitting in the old lane after a failed change is the failed change, already penalised, not a crossing)
    seen_in = np.zeros(n, dtype=bool); flag = False
    for k in range(n):
        if k > 0 and target[k] != target[k - 1]:
            flag = False
        if in_target[k] and eligible[k]:
            flag = True
        seen_in[k] = flag
    out &= seen_in
    crossings: List[Dict] = []
    i = 0
    while i < n:
        if out[i]:
            j = i
            while j + 1 < n and out[j + 1]:
                j += 1
            if j - i + 1 >= CROSSING_MIN_FRAMES:
                crossings.append({"frame": int(i), "end_frame": int(j), "t_s": round(float(t[i] - t0), 2),
                                  "max_excess_m": round(float(np.max(np.abs(ct_target[i:j + 1])-in_band[i:j + 1])) if np.ndim(in_band) else float(np.max(np.abs(ct_target[i:j + 1]))-in_band), 3),
                                  "during_abort": bool(abort_safety[i])})
            i = j + 1
        else:
            i += 1
    # rates over manoeuvre windows
    # the comfort term is the CAR's lateral acceleration: differentiate its road-frame offset (continuous), not the cross-track to the target lane, which
    # jumps a lane width when the target reverts inside an abort's window (2026-11-14: a justified abort read 72 m/s² and lost the 30-point comfort cap)
    car_off = ct_sel + sel_off
    # 2026-11-14: a justified abort is an EVASIVE manoeuvre (its arrest is designed to the evasive budget) — the comfort term reads PLANNED manoeuvres only
    rated = [w for c, w in zip(changes, windows) if not (abort_window_safety and c["outcome"] == "aborted_justified")]
    # 2026-12-01: the car's offset is a POSE — differentiated on the physics clock it was computed on, not the render stamp (tools/pose_clock.py)
    rates = [lateral_rates(*_pose_clock().pose_window(clock, t, car_off, a, b)) for a, b in rated if b - a >= 8]
    accs = [r["accel_p95"] for r in rates if np.isfinite(r["accel_p95"])]
    jerks = [r["jerk_p95"] for r in rates if np.isfinite(r["jerk_p95"])]
    accel_p95 = float(max(accs)) if accs else float("nan")
    jerk_p95 = float(max(jerks)) if jerks else float("nan")
    gaps = [np.nanmin(gap[a:b + 1]) for a, b in windows if gap is not None and np.isfinite(gap[a:b + 1]).any()]
    min_gap = float(min(gaps)) if gaps else float("nan")
    # 2026-11-14 (Phase 4): the manoeuvre frames of a SUCCESSFUL change (commit → in lane and held) are excluded from the time-in-target fraction when the
    # registry says so — they are the sanctioned change, not non-compliance (a second change per run, the keep-right return, failed the layer under "legacy").
    _tit_mask = eligible.copy()
    if str(getattr(reg, "LANE_TIME_IN_TARGET_EXCLUDES_MANOEUVRE", "legacy")) == "successful_changes":
        for c, (a, b) in zip(changes, windows):
            if c["outcome"] in ("success", "aborted_justified", "incomplete", "cancelled_verified"):
                _tit_mask[a:b + 1] = False
        for (a, b) in return_windows:                                       # the returns of justified aborts
            _tit_mask[a:b + 1] = False
    tit = float(np.mean(in_target[_tit_mask])) if _tit_mask.any() else float(np.mean(in_target[eligible]))
    return {
        "status": "ok", "scored": scored, "target_source": target_source, "lane_count": lane_count, "lane_width_m": lane_width,
        "in_band_m": float(np.nanmin(in_band)) if np.ndim(in_band) else in_band, "n_eligible": n_el, "eligible_pct": 100.0 * n_el / n,
        "time_in_target_lane_frac": tit, "ct_target_abs_p95_m": float(np.percentile(np.abs(ct_target[eligible]), 95)),
        "lane_changes": changes, "n_changes": len(changes),
        **({"n_cancelled_verified":sum(c['outcome']=='cancelled_verified' for c in changes),
            "purpose_cancellation_physical":purpose_report} if purpose_report is not None else {}),
        "n_success": sum(c["outcome"] == "success" for c in changes),
        "n_aborted_justified": sum(c["outcome"] == "aborted_justified" for c in changes), "abort_returns": abort_returns,
        "n_failed": sum(c["outcome"] in ("failed", "superseded") for c in changes),
        "n_incomplete": sum(c["outcome"] == "incomplete" for c in changes),
        "n_aborted": sum(c["outcome"] == "aborted" for c in changes),
        "unintended_crossings": crossings, "n_unintended_crossings": len(crossings),
        "n_abort_crossings": sum(1 for c in crossings if c.get("during_abort")),
        "lateral_accel_p95_mps2": accel_p95, "lateral_jerk_p95_mps3": jerk_p95, "min_lead_gap_m": min_gap,
        "lateral_rate_clock": clock["clock"], "lateral_rate_clock_reason": clock["reason"],
    }


def _soft(raw: float, cap: float) -> float:
    raw = max(0.0, float(raw))
    return float(cap * (1.0 - np.exp(-raw / cap))) if cap > 0 else 0.0


def score_lane_compliance(s: Optional[Dict]) -> Optional[Dict]:
    """LaneCompliance layer deductions (soft-knee). None unless the recording carries the target-lane field and has enough
    eligible frames — the layer is then absent and the seven-layer weights apply unchanged."""
    reg = _reg()
    if s is None or s.get("status") != "ok" or not s.get("scored"):
        return None
    tit_pct = 100.0 * float(s["time_in_target_lane_frac"])
    pen_tit = _soft((reg.LANE_TIME_IN_TARGET_FREE_FRAC * 100.0 - tit_pct) * reg.LANE_TIME_IN_TARGET_PENALTY_PER_PCT,
                    reg.LANE_TIME_IN_TARGET_PENALTY_CAP)
    n_bad = int(s["n_failed"]) + int(s["n_aborted"])
    pen_chg = _soft(n_bad * reg.LANE_CHANGE_FAIL_PENALTY, reg.LANE_CHANGE_FAIL_PENALTY_CAP)
    acc = float(s["lateral_accel_p95_mps2"]); jerk = float(s["lateral_jerk_p95_mps3"])
    pen_acc = _soft((acc - reg.LANE_CHANGE_LATERAL_ACCEL_P95_MAX) * reg.LANE_LATERAL_ACCEL_PENALTY_PER_MPS2,
                    reg.LANE_LATERAL_ACCEL_PENALTY_CAP) if np.isfinite(acc) else 0.0
    pen_cross = _soft(int(s["n_unintended_crossings"]) * reg.LANE_UNINTENDED_CROSSING_PENALTY, reg.LANE_UNINTENDED_CROSSING_PENALTY_CAP)
    gap = float(s["min_lead_gap_m"])
    deductions = [
        {"name": "Time in target lane", "value": pen_tit, "limit": f">={reg.LANE_TIME_IN_TARGET_FREE_FRAC:.2f} of eligible time",
         "observed": f"{tit_pct:.1f}% ({s['n_eligible']} eligible frames; |ct| p95 {s['ct_target_abs_p95_m']:.2f} m)"},
        {"name": "Lane changes failed / aborted", "value": pen_chg, "limit": "0",
         "observed": f"{s['n_success']} success / {s['n_failed']} failed / {s['n_aborted']} aborted of {s['n_changes']}" + (f" (+ {s['n_aborted_justified']} justified abort(s), unpenalised)" if s.get("n_aborted_justified") else "")
                     + (f" (+ {s['n_incomplete']} incomplete at the run end, unscored)" if s.get("n_incomplete") else "")
                     + (f" (+ {s['n_cancelled_verified']} physically verified purpose cancellation(s), ordinary comfort)" if s.get("n_cancelled_verified") else "")},
        {"name": "Lateral accel P95 during lane changes", "value": pen_acc, "limit": f"<={reg.LANE_CHANGE_LATERAL_ACCEL_P95_MAX:.1f} m/s² (10 Hz grid)",
         "observed": (f"{acc:.2f} m/s² (jerk {jerk:.1f} m/s³ report-only — needs an IMU-grade lateral signal, Phase 1)" if np.isfinite(acc) else "n/a (no manoeuvre)")},
        {"name": "Unintended lane crossings", "value": pen_cross, "limit": "0", "observed": f"{s['n_unintended_crossings']}"},
        {"name": "Min gap to lead during lane changes (lead only; every actor from Phase 1)", "value": 0.0,
         "limit": f">={reg.LANE_CHANGE_MIN_GAP_M:.0f} m (reserved)", "observed": f"{gap:.1f} m" if np.isfinite(gap) else "n/a"},
    ]
    total = pen_tit + pen_chg + pen_acc + pen_cross
    return {"score": max(0.0, 100.0 - total), "deductions": deductions, "time_in_target_lane_frac": s["time_in_target_lane_frac"],
            "n_changes": s["n_changes"], "n_unintended_crossings": s["n_unintended_crossings"],
            "lateral_accel_p95_mps2": acc, "lateral_jerk_p95_mps3": jerk}


def format_summary(s: Optional[Dict]) -> str:
    if s is None or s.get("status") == "absent":
        miss = ", ".join((s or {}).get("missing", [])) if s else "no recording"
        return f"   Lane Compliance: n/a (GT lane fields absent: {miss})"
    if s.get("status") != "ok":
        return f"   Lane Compliance: n/a ({s.get('status')}; eligible frames {s.get('n_eligible', 0)}; target {s.get('target_source')})"
    acc = s["lateral_accel_p95_mps2"]; jerk = s["lateral_jerk_p95_mps3"]; gap = s["min_lead_gap_m"]
    sc = score_lane_compliance(s)
    tag = f"SCORED {sc['score']:.1f}" if sc else "report-only (control/target_lane_index absent — the behaviour layer has not written it yet)"
    return (f"   Lane Compliance [{tag}]: target = {s['target_source']}; in target lane {100 * s['time_in_target_lane_frac']:.1f}% of "
            f"{s['n_eligible']} eligible frames (|ct| p95 {s['ct_target_abs_p95_m']:.2f} m, lane width {s['lane_width_m']:.2f}, "
            f"{s['lane_count']} lanes) · changes {s['n_changes']} ({s['n_success']} ok / {s['n_failed']} failed / {s['n_aborted']} aborted"
            f"{' / %d incomplete at the run end' % s['n_incomplete'] if s.get('n_incomplete') else ''}"
            f"{' / %d verified purpose cancellation(s), ordinary comfort' % s['n_cancelled_verified'] if s.get('n_cancelled_verified') else ''}) · "
            f"unintended crossings {s['n_unintended_crossings']} · lateral accel P95 during changes "
            f"{'%.2f m/s²' % acc if np.isfinite(acc) else 'n/a'} (jerk {'%.1f m/s³' % jerk if np.isfinite(jerk) else 'n/a'}, report-only; "
            f"pose clock {s.get('lateral_rate_clock', 'render_stamp')}) · "
            f"min lead gap {'%.1f m' % gap if np.isfinite(gap) else 'n/a'} (lead only)")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__); return 2
    s = compute_lane_compliance(argv[1])
    print(format_summary(s))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))


def lane_reference_identity(f) -> Dict:
    """T-CAP-MULTILANE-HIGHWAY Phase 2 (2026-11-11): on frames where the controller's reference came from the LaneModel and the target lane
    equals Unity's selected lane, `control/lane_reference_cross_track_m` must equal `ground_truth/selected_lane_cross_track_road_frame_at_car`
    (both are road-frame offset − the same lane's centre offset). Returns {status, n_checked, n_bad, max_abs_diff_m, bad_frames, source_counts};
    status 'absent' without the Phase 2 fields, 'no_lane_model_frames' when the source was never lane_model, else 'ok' / 'mismatch'."""
    if F_REF_CT not in f or F_REF_SOURCE not in f or F_CT_SEL not in f:
        return {"status": "absent", "n_checked": 0, "n_bad": 0, "max_abs_diff_m": float("nan"), "bad_frames": [], "source_counts": {}}
    n = len(f[F_REF_CT])
    ref = np.asarray(f[F_REF_CT][:n], dtype=float)
    src = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in f[F_REF_SOURCE][:n]])
    sel_ct = _arr(f, F_CT_SEL, n)
    tgt = _arr(f, F_TARGET, n); sel = _arr(f, F_SEL_IDX, n)
    counts = {str(k): int(v) for k, v in zip(*np.unique(src, return_counts=True))}
    m = (src == "lane_model") & np.isfinite(ref) & np.isfinite(sel_ct)
    if tgt is not None and sel is not None:
        m &= np.isfinite(tgt) & np.isfinite(sel) & (np.round(tgt) == np.round(sel))
    if not m.any():
        return {"status": "no_lane_model_frames", "n_checked": 0, "n_bad": 0, "max_abs_diff_m": float("nan"), "bad_frames": [], "source_counts": counts}
    d = np.abs(ref - sel_ct)
    bad = m & (d > LANE_REFERENCE_IDENTITY_TOL_M)
    return {"status": "ok" if not bad.any() else "mismatch", "n_checked": int(m.sum()), "n_bad": int(bad.sum()),
            "max_abs_diff_m": float(np.nanmax(d[m])), "bad_frames": [int(i) for i in np.where(bad)[0][:50]], "source_counts": counts}

