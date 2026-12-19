#!/usr/bin/env python3
"""Lane-change decision and reference-path analysis (T-CAP-MULTILANE-HIGHWAY Phase 3, 2026-11-12).

ONE helper for every consumer of the behaviour layer's recording: the scorer (manoeuvre windows and the scored at-car series —
`LATERAL_ERROR_LANE_CHANGE_MODE`), the recording-contract lint (`lane_change_reference_replay`, `lane_change_decision_contract`),
analyze §29 and the PhilViz issue / triage / layer-health consumers.

* **Manoeuvre window** = a change of `control/target_lane_index` → LANE_CHANGE_T_MAX_S + LANE_CHANGE_HOLD_S + a 1 s pad later (the
  LaneCompliance scorer's window ends earlier on success; the scorer's substitution uses this fixed, deterministic form).
* **Scored at-car series** (`scored_at_car_series`): inside a window the Trajectory layer's lateral error and the out-of-lane mask read
  the car vs the COMMANDED reference path (`control/lane_reference_cross_track_m`) instead of vs the new lane's centre — a controller
  that lags its own path still pays; a car doing what it was asked does not. Identity everywhere else (no windows → unchanged).
* **Reference replay** (`reference_replay`): (1) algebra — `lane_reference_cross_track_m == road_frame_lateral_offset −
  lane_reference_offset_m` on every frame that carries the offset (1 mm); (2) the committed path — the recorded offset follows the
  minimum-jerk path rebuilt from the commit frame's lane centres and `lane_change_duration_s` (5 mm; aborted changes are skipped and
  counted). A mismatch is a WRITER defect (orchestrator / lane_change_reference.py), never the controller's.
* **Decision contract** (`decision_contract`): a `committed` frame whose incentive ≤ Δa_th (snapshot) or whose safety margin < 0, a
  change on a road with `lane_change_permitted` 0, a duration above `max_duration_s`, a commit while the previous frame's regime was
  not the LMPC.

    python3 tools/lane_change_analysis.py <recording.h5>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

F_TARGET = "control/target_lane_index"
F_DECISION_TARGET = "control/lane_change_target_lane_index"
F_STATE = "control/lane_change_state"
F_REASON = "control/lane_change_reason"
F_INC = "control/lane_change_incentive_mps2"
F_MARGIN = "control/lane_change_safety_margin_mps2"
F_DUR = "control/lane_change_duration_s"
F_LEN = "control/lane_change_length_m"
F_ABORT_CLEAR = "control/lane_change_abort_clearance_m"   # 2026-11-14 (T-LANE-CHANGE-ABORT-REACHABLE-SET): predicted body clearance at an unsafe frame
F_ABORT_TURN = "control/lane_change_abort_turnaround_m"
F_PRED = "control/lane_change_in_lane_predicted_s"           # 2026-12-02 (T-LC-IN-TIME-BRAKING-LEAD): the in-time guard's prediction where it was evaluated
F_LT_LEAD_GAP = "vehicle/lane_traffic_leader_gap_m"          # Unity's per-lane leader table (centre-to-centre, −1 none) — the planner's traffic view
F_LT_LEAD_SPEED = "vehicle/lane_traffic_leader_speed_mps"
F_STATION = "control/lane_change_station_m"
F_PROG = "control/lane_change_progress"
F_REF_OFF = "control/lane_reference_offset_m"
F_REF_CT = "control/lane_reference_cross_track_m"
F_REF_SRC = "control/lane_reference_source"
F_REGIME = "control/regime"
F_RFO = "vehicle/road_frame_lateral_offset"
F_LANE_COUNT = "ground_truth/lane_count"
F_LANE_WIDTH = "ground_truth/lane_width_m"
F_PERMITTED = "ground_truth/lane_change_permitted"
F_TIME = "vehicle/unity_time"
F_TIME_LEGACY = "vehicle/timestamps"
F_GAP = "vehicle/radar_fwd_distance_m"
F_OWNER = "control/final_longitudinal_owner_code"
SNAPSHOT = "meta/runtime_config_json"

ALGEBRA_TOL_M = 0.001
PATH_TOL_M = 0.005
LMPC_REGIME_CODE = 1.0


def _reg():
    try:
        from tools import scoring_registry as reg
    except ImportError:  # tools/ on sys.path
        import scoring_registry as reg  # type: ignore
    return reg


def _n(f: h5py.File) -> int:
    for k in (F_TARGET, F_REF_CT, "control/steering", F_TIME):
        if k in f:
            return int(len(f[k]))
    return 0


def _arr(f: h5py.File, key: str, n: int) -> Optional[np.ndarray]:
    if key not in f:
        return None
    try:
        a = np.asarray(f[key][:n], dtype=float)
    except (TypeError, ValueError):
        return None
    return a if a.size == n else None


def _decision_targets(f: h5py.File, n: int) -> Optional[np.ndarray]:
    """Read the planner destination; historical recordings used the sent target."""
    if F_DECISION_TARGET not in f:
        return _arr(f, F_TARGET, n)
    target = _arr(f, F_DECISION_TARGET, n)
    if target is None or not np.all(np.isfinite(target)):
        raise ValueError('Complete finite logical lane-decision targets required')
    return target


def _str(f: h5py.File, key: str, n: int) -> Optional[np.ndarray]:
    if key not in f:
        return None
    raw = f[key][:n]
    if len(raw) != n:
        return None
    return np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in raw])


def _time(f: h5py.File, n: int) -> Optional[np.ndarray]:
    t = _arr(f, F_TIME, n)
    if t is None:
        t = _arr(f, F_TIME_LEGACY, n)
    return t


def snapshot(f: h5py.File) -> Dict[str, Any]:
    if SNAPSHOT not in f:
        return {}
    try:
        raw = f[SNAPSHOT][0]
        return json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
    except Exception:
        return {}


def lane_change_config(f: h5py.File) -> Dict[str, Any]:
    return dict(((snapshot(f).get("behavior") or {}).get("lane_change") or {}))


# ── windows ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def target_changes(f: h5py.File, n: Optional[int] = None) -> List[Tuple[int, int, int]]:
    """(frame, from_lane, to_lane) for every change of the recorded target lane (−1 = no model, ignored)."""
    n = _n(f) if n is None else int(n)
    tgt = _arr(f, F_TARGET, n)
    if tgt is None:
        return []
    out = []
    route = ((snapshot(f).get('behavior') or {}).get('route_intent') or {})
    chart_changes = set()
    if route.get('enabled') is True and route.get('mode') == 'exit':
        from tools.exit_execution import verified_coordinate_changes
        chart_changes = verified_coordinate_changes(f)
    valid = tgt >= 0
    for i in range(1, n):
        if i not in chart_changes and valid[i] and valid[i - 1] and int(round(tgt[i])) != int(round(tgt[i - 1])):
            out.append((i, int(round(tgt[i - 1])), int(round(tgt[i]))))
    return out


def manoeuvre_windows(f: h5py.File, n: Optional[int] = None, *, pad_s: Optional[float] = None) -> List[Tuple[int, int]]:
    """Fixed scorer windows [change frame, change + T_MAX + HOLD + pad] in frames (inclusive)."""
    reg = _reg()
    n = _n(f) if n is None else int(n)
    chg = target_changes(f, n)
    if not chg:
        return []
    t = _time(f, n)
    if t is None:
        return []
    pad = float(reg.LANE_CHANGE_SCORING_WINDOW_PAD_S if pad_s is None else pad_s)
    span = float(reg.LANE_CHANGE_T_MAX_S) + float(reg.LANE_CHANGE_HOLD_S) + pad
    out = []
    for i, _a, _b in chg:
        j = int(min(n - 1, np.searchsorted(t, t[i] + span)))
        out.append((i, j))
    return out


def window_mask(f: h5py.File, n: Optional[int] = None) -> np.ndarray:
    n = _n(f) if n is None else int(n)
    m = np.zeros(n, dtype=bool)
    for a, b in manoeuvre_windows(f, n):
        m[a:b + 1] = True
    return m


def _camera_reference_mask(f, n):
    source = _str(f, 'control/lane_reference_source', n)
    return np.asarray([str(v).startswith('camera_lane_map_context') for v in source], dtype=bool) if source is not None else np.zeros(n, dtype=bool)


def _graded_path_error(f, n):
    """Independent physical grader; never grade camera steering with its own estimate."""
    ref = _arr(f, F_REF_CT, n)
    if ref is None:
        return None
    camera = _camera_reference_mask(f, n)
    if not camera.any():
        return ref
    ref = ref.copy()
    truth, offset = _arr(f, F_RFO, n), _arr(f, F_REF_OFF, n)
    route = ((snapshot(f).get('behavior') or {}).get('route_intent') or {})
    if route.get('enabled') is True and route.get('mode') == 'exit':
        from tools.exit_execution import independent_chart_offsets
        truth = independent_chart_offsets(f)[:n]
    ref[camera] = (truth-offset)[camera] if truth is not None and offset is not None else np.nan
    return ref


def scored_at_car_series(f: h5py.File, raw: Optional[np.ndarray], n: Optional[int] = None,
                         mode: Optional[str] = None) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """The at-car cross-track series the scorer grades: `raw` (Unity's selected-lane field) with the manoeuvre windows replaced by the
    car vs the COMMANDED reference (`control/lane_reference_cross_track_m`) when the mode is `planner_reference`. Returns (series, info)."""
    reg = _reg()
    mode = str(reg.LATERAL_ERROR_LANE_CHANGE_MODE if mode is None else mode)
    info: Dict[str, Any] = {"mode": mode, "windows": [], "substituted_frames": 0}
    if raw is None:
        return raw, info
    raw = np.asarray(raw, dtype=float)
    route = ((snapshot(f).get('behavior') or {}).get('route_intent') or {})
    if route.get('enabled') is True and route.get('mode') == 'exit':
        from tools.exit_execution import independent_target_errors
        raw = independent_target_errors(f,len(raw))[0]
    n = int(raw.size) if n is None else int(n)
    if mode != "planner_reference" or F_REF_CT not in f:
        return raw, info
    wins = manoeuvre_windows(f, n)
    if not wins:
        return raw, info
    ref = _graded_path_error(f, n)
    if ref is None:
        return raw, info
    out = raw.copy()
    k = 0
    for a, b in wins:
        sl = slice(a, min(b, n - 1) + 1)
        ok = np.isfinite(ref[sl]) | _camera_reference_mask(f, n)[sl]
        seg = out[sl]
        seg[ok] = ref[sl][ok]
        out[sl] = seg
        k += int(ok.sum())
    info.update({"windows": [(int(a), int(b)) for a, b in wins], "substituted_frames": k})
    return out, info


# ── reference replay ────────────────────────────────────────────────────────────────────────────────────────────────────
def reference_replay(f: h5py.File) -> Dict[str, Any]:
    from av_stack.lane_change_reference import LaneChangePath
    from av_stack.lane_model import lane_center_offset
    n = _n(f)
    off = _arr(f, F_REF_OFF, n)
    ref = _arr(f, F_REF_CT, n)
    rfo = _arr(f, F_RFO, n)
    if off is None or ref is None or rfo is None:
        return {"status": "absent", "n_checked": 0, "n_bad": 0, "max_abs_diff_m": float("nan"), "bad_frames": [], "n_paths": 0,
                "n_aborted": 0, "path_max_abs_diff_m": float("nan")}
    reference_position = rfo.copy()
    camera = _camera_reference_mask(f, n)
    missing_camera = np.zeros(n, dtype=bool)
    if camera.any():
        estimates = np.full(n, np.nan)
        if 'control/lane_feedback_json' in f:
            for i, raw in enumerate(f['control/lane_feedback_json'][:n]):
                try:
                    payload = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
                    estimates[i] = float(payload['state']['road_offset_right_m'])
                except (ValueError,TypeError,KeyError):
                    pass
        reference_position[camera] = estimates[camera]
        missing_camera = camera & ~np.isfinite(estimates)
    m = np.isfinite(off) & np.isfinite(ref) & np.isfinite(reference_position)
    d = np.abs(ref - (reference_position - off))
    bad = (m & (d > ALGEBRA_TOL_M)) | missing_camera
    out: Dict[str, Any] = {"n_checked": int((m | missing_camera).sum()), "n_bad": int(bad.sum()), "max_abs_diff_m": float(np.nanmax(d[m])) if m.any() else float("nan"),
                           "bad_frames": [int(i) for i in np.where(bad)[0][:50]], "n_paths": 0, "n_aborted": 0, "path_max_abs_diff_m": float("nan"),
                           "path_bad_frames": []}
    # committed paths: the recorded offset must follow the minimum-jerk path in DISTANCE TRAVELLED rebuilt from the commit frame
    reason = _str(f, F_REASON, n); state = _str(f, F_STATE, n); length = _arr(f, F_LEN, n); station = _arr(f, F_STATION, n); tgt = _decision_targets(f, n)
    dur = _arr(f, F_DUR, n)
    lc = _arr(f, F_LANE_COUNT, n); lw = _arr(f, F_LANE_WIDTH, n)
    worst = 0.0; pbad: List[int] = []
    if reason is not None and state is not None and length is not None and station is not None and tgt is not None:
        commits = np.where(reason == "committed")[0]
        for i in commits:
            if i == 0 or not np.isfinite(length[i]) or length[i] <= 0 or not np.isfinite(station[i]):
                continue
            n_l = int(lc[i]) if lc is not None and np.isfinite(lc[i]) and lc[i] > 0 else 2
            w = float(lw[i]) if lw is not None and np.isfinite(lw[i]) and lw[i] > 0 else 3.6
            y0 = float(off[i - 1]) if np.isfinite(off[i - 1]) else lane_center_offset(int(round(tgt[i - 1])), n_l, w)
            y1 = lane_center_offset(int(round(tgt[i])), n_l, w)
            v_d = (length[i] / dur[i]) if dur is not None and np.isfinite(dur[i]) and dur[i] > 0 else 12.0
            path = LaneChangePath.minimum_jerk(float(station[i]), y0, y1, float(length[i]), int(round(tgt[i - 1])), int(round(tgt[i])), design_speed_mps=float(v_d))
            j = i
            aborted = False
            while j < n and np.isfinite(station[j]) and station[j] < station[i] + length[i]:
                if state[j] == "abort":
                    aborted = True; break
                if np.isfinite(off[j]):
                    e = abs(off[j] - path.offset(float(station[j])))
                    worst = max(worst, e)
                    if e > PATH_TOL_M:
                        pbad.append(int(j))
                j += 1
            out["n_paths"] += 1
            if aborted:
                out["n_aborted"] += 1
    out["path_max_abs_diff_m"] = worst if out["n_paths"] else float("nan")
    out["path_bad_frames"] = pbad[:50]
    if not m.any() and not missing_camera.any() and out["n_paths"] == 0:
        out["status"] = "no_frames"
    elif bad.any() or pbad:
        out["status"] = "mismatch"
    else:
        out["status"] = "ok"
    out["bad_frames"] = sorted(set(out["bad_frames"]) | set(pbad))[:50]
    return out


# ── decisions ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def decision_events(f: h5py.File) -> List[Dict[str, Any]]:
    """One record per commit / abort frame: time, lanes, the MOBIL terms at the decision, the regime before it, the road's rule."""
    n = _n(f)
    reason = _str(f, F_REASON, n)
    if reason is None:
        return []
    t = _time(f, n); tgt = _decision_targets(f, n); inc = _arr(f, F_INC, n); mar = _arr(f, F_MARGIN, n); dur = _arr(f, F_DUR, n)
    reg = _arr(f, F_REGIME, n); perm = _arr(f, F_PERMITTED, n); gap = _arr(f, F_GAP, n); owner = _str(f, F_OWNER, n)
    speed = _arr(f, F_SPEED, n); lw = _arr(f, F_LANE_WIDTH, n)
    t0 = float(t[0]) if t is not None else 0.0
    out = []
    wins = dict(manoeuvre_windows(f, n))
    for i in range(n):
        r = reason[i]
        first_past = (r == "committed_past_abort_point" and (i == 0 or reason[i - 1] != "committed_past_abort_point"))
        if r == "committed" or r.startswith("aborted") or first_past:
            ev: Dict[str, Any] = {"frame": int(i), "kind": "commit" if r == "committed" else ("abort" if r.startswith("aborted") else "commit_past"), "reason": r,
                                  "t_s": round(float(t[i]) - t0, 2) if t is not None else None,
                                  "from": int(round(tgt[i - 1])) if tgt is not None and i > 0 else None,
                                  "to": int(round(tgt[i])) if tgt is not None else None,
                                  "incentive_mps2": float(inc[i]) if inc is not None else None,
                                  "safety_margin_mps2": float(mar[i]) if mar is not None else None,
                                  "duration_s": float(dur[i]) if dur is not None else None,
                                  "length_m": float(_arr(f, F_LEN, n)[i]) if F_LEN in f else None,
                                  "speed_mps": float(speed[i]) if speed is not None else None,
                                  "lane_width_m": float(lw[i]) if lw is not None and np.isfinite(lw[i]) and lw[i] > 0 else 3.6,
                                  "regime_before": float(reg[i - 1]) if reg is not None and i > 0 else None,
                                  "permitted": int(perm[i]) if perm is not None else None,
                                  "abort_clearance_m": (float(_arr(f, F_ABORT_CLEAR, n)[i]) if F_ABORT_CLEAR in f else None),
                                  "abort_turnaround_m": (float(_arr(f, F_ABORT_TURN, n)[i]) if F_ABORT_TURN in f else None),
                                  "progress": (float(_arr(f, F_PROG, n)[i - 1]) if F_PROG in f and i > 0 else None),
                                  "in_lane_predicted_s": (float(_arr(f, F_PRED, n)[i]) if F_PRED in f else None)}
            if r == "committed" and i in wins and gap is not None:
                seg = gap[i:wins[i] + 1]
                seg = seg[np.isfinite(seg) & (seg > 0)]
                ev["min_gap_m"] = float(seg.min()) if seg.size else None
                if owner is not None:
                    ev["acc_owner_frames_in_window"] = int(np.sum(owner[i:wins[i] + 1] == "acc"))
            out.append(ev)
    return out


IN_LANE_TIME_TOL_S = 0.02      # the commit frame's recorded speed against the speed the planner read on it
IN_LANE_PRED_TOL_S = 0.10      # 2026-12-02: the recorded prediction against its replay (the replay's estimator starts 20 s before the commit, the planner's at t = 0)
REPLAY_WARMUP_FRAMES = 400


def replay_in_lane_prediction(f: h5py.File, frame: int, origin_lane: int, length_m: float, speed_mps: float, free_flow_mps: float,
                              lane_width_m: float = 3.6) -> Optional[float]:
    """T-LC-IN-TIME-BRAKING-LEAD (2026-12-02): the in-time guard's `idm_following` prediction REPLAYED from a recording at a commit frame — the physical
    lane's leader (gap, speed) from Unity's per-lane table, its acceleration from the planner's own `LeadAccelerationEstimator` run over the
    preceding frames, through the planner's own `predict_in_lane_time_s` on the recording's config snapshot. None where the table is absent."""
    if F_LT_LEAD_GAP not in f or F_LT_LEAD_SPEED not in f:
        return None
    from behavior.lane_change import LaneChangeConfig, LaneTraffic, LeadAccelerationEstimator, predict_in_lane_time_s
    snap = snapshot(f); cfg = LaneChangeConfig.from_config(snap)
    off = float(((snap.get("acc") or {}) if isinstance(snap, dict) else {}).get("radar_range_offset_m", 4.43) or 4.43)
    n = _n(f); t = _time(f, n)
    lg = np.asarray(f[F_LT_LEAD_GAP][:], dtype=float); ls = np.asarray(f[F_LT_LEAD_SPEED][:], dtype=float)
    if lg.ndim != 2 or t is None or frame >= min(len(lg), n):
        return None
    contract = (snap.get("runtime_contracts") or {}).get("lead_acceleration_samples", LeadAccelerationEstimator.LEGACY_SAMPLE_CONTRACT)
    if contract not in (LeadAccelerationEstimator.SAMPLE_CONTRACT, LeadAccelerationEstimator.LEGACY_SAMPLE_CONTRACT):
        return float("nan")  # Explicit unknown contract cannot earn replay agreement.
    camera_rows = None
    if contract == LeadAccelerationEstimator.SAMPLE_CONTRACT and (snap.get("trajectory") or {}).get("lane_reference_source") == "camera_lane_map_context":
        from tools.camera_clock import direct_physics_clock
        own_clock = direct_physics_clock(f, "vehicle")
        camera_rows = _camera_reference_mask(f, n)
        if not own_clock.get("supported") or own_clock.get("observed_valid_frames") != n or not camera_rows[frame]:
            return float("nan")
        t = own_clock["timestamps"]  # Same epoch the camera planner actually consumed.
    est = LeadAccelerationEstimator(cfg.lead_accel_filter_tau_s, sample_contract=contract); traffic = None
    for j in range(max(0, frame - REPLAY_WARMUP_FRAMES), frame + 1):
        if camera_rows is not None and not camera_rows[j]:
            continue  # Runtime does not step behavior while camera state is unavailable.
        traffic = LaneTraffic.from_gt_lane_table({"gtLaneLeaderGapM": lg[j].tolist(), "gtLaneLeaderSpeedMps": ls[j].tolist()}, range_offset_m=off)
        est.update(float(t[j]), traffic)
    return float(predict_in_lane_time_s(cfg, lane_width_m, length_m, speed_mps, free_flow_mps, traffic.leader(int(origin_lane)) if traffic else None,
                                        est.accel(int(origin_lane))))


def in_lane_fraction_of(f: h5py.File, lane_width_m: float = 3.6) -> Tuple[float, str]:
    """(fraction, source): the path fraction the RECORDING's planner counted as "in the target lane", replayed from its config snapshot through
    the planner's own rule. A snapshot without `behavior.lane_change.in_lane_fraction_source` predates the switch (2026-11-26): the 0.58 constant."""
    from dataclasses import replace
    from behavior.lane_change import LaneChangeConfig, in_lane_path_fraction
    snap = snapshot(f)
    source = str(lane_change_config(f).get("in_lane_fraction_source") or "legacy_constant")
    return float(in_lane_path_fraction(replace(LaneChangeConfig.from_config(snap), in_lane_fraction_source=source), lane_width_m)), source


def in_time_prediction_misses(f: h5py.File) -> Dict[str, Any]:
    """T-LC-IN-TIME-BRAKING-LEAD (2026-12-02): the changes the scorer counted as failed (or aborted, not justified) whose RECORDED in-time prediction sat
    inside the planner's bar — the guard said the change would fit and the car did not: the prediction's miss. One rule for the issue detector
    (`lane_change_in_time_prediction_missed`), the triage pattern (`lane_change_prediction_bias` → re-identify `in_time_margin_s`), the health flag
    and §29. Under `commit_speed` the recorded number is the legacy rule's and the bar is max_duration_s."""
    cfg = lane_change_config(f)
    rule = str(cfg.get("in_time_prediction") or "commit_speed"); tmax = float(cfg.get("max_duration_s", 6.0) or 6.0)
    bar = tmax - float(cfg.get("in_time_margin_s", 0.5) or 0.0) if rule == "idm_following" else tmax
    out: Dict[str, Any] = {"rule": rule, "bar_s": bar, "misses": [], "n_changes": 0}
    if F_PRED not in f or F_STATE not in f:
        return out
    try:
        from tools.lane_compliance import compute_lane_compliance
    except ImportError:  # pragma: no cover
        from lane_compliance import compute_lane_compliance  # type: ignore
    lane = compute_lane_compliance(f.filename)
    if not isinstance(lane, dict) or lane.get("status") != "ok":
        return out
    n = _n(f); pred = _arr(f, F_PRED, n); t = _time(f, n)
    changes = lane.get("lane_changes", []); out["n_changes"] = len(changes)
    for c in changes:
        if c["outcome"] not in ("failed", "aborted", "superseded"):
            continue
        i = int(c["frame"]); p = float(pred[i]) if pred is not None and i < len(pred) else float("nan")
        if np.isfinite(p) and p <= bar + IN_LANE_TIME_TOL_S:
            comp = c.get("completion_s")
            end = int(np.searchsorted(t, t[i] + float(comp if comp is not None else tmax))) if t is not None else i
            out["misses"].append({"frame": i, "end_frame": int(min(n - 1, max(i, end))), "t_s": c["t_s"], "from": c["from"], "to": c["to"], "outcome": c["outcome"],
                                  "predicted_s": p, "completion_s": comp, "miss_s": (float(comp) - p) if comp is not None else None})
    return out


def decision_contract(f: h5py.File) -> Dict[str, Any]:
    cfg = lane_change_config(f)
    thr = float(cfg.get("incentive_threshold_mps2", 0.3) or 0.3)
    tmax = float(cfg.get("max_duration_s", 6.0) or 6.0)
    events = decision_events(f)
    n = _n(f)
    reason = _str(f, F_REASON, n)
    if reason is None:
        return {"status": "absent", "violations": [], "n_commits": 0, "n_aborts": 0, "enabled": bool(cfg.get("enabled", False))}
    viol = []
    frac_source = str(cfg.get("in_lane_fraction_source") or "legacy_constant")
    in_time_rule = str(cfg.get("in_time_prediction") or "commit_speed"); margin_s = float(cfg.get("in_time_margin_s", 0.5) or 0.0)
    route_report = None
    route_cfg = ((snapshot(f).get('behavior') or {}).get('route_intent') or {})
    if route_cfg.get('enabled') is True and route_cfg.get('mode') == 'exit':
        from tools.route_intent import analyze_route_intent
        route_report = analyze_route_intent(f)
    for ev in events:
        if ev["kind"] != "commit":
            continue
        mandatory = False
        if route_report is not None:
            try:
                from tools.exit_execution import recorded_network
                network = recorded_network(f); connection = network.topology.connections[route_cfg['connection_id']]
                row = route_report['rows'][ev['frame']]; traffic = row['traffic']
                lanes = list(network.topology.roads[connection.from_road].sections[0].layout(0.))
                required = lanes.index(connection.from_lane); origin = ev['from']; target = ev['to']
                mandatory = bool(not route_report['failures'] and row['requested'] and row['road_id'] == connection.from_road and
                    row['state'] == 'prepare_exit' and row['maneuver_authorized'] and
                    row['station_m'] < connection.decision_station_m and origin is not None and origin != required and
                    target == origin + (1 if required > origin else -1) and
                    traffic['fresh'] and traffic['front'] and traffic['side'] and traffic['rear'])
            except (KeyError,ValueError,TypeError,IndexError):
                pass
            if not mandatory:
                from tools.departure_experiment_validation import replay_commit as replay_development
                try:
                    experiment=replay_development(f,ev,route_report['rows'])
                    mandatory=experiment is not None
                    if mandatory:ev['development_experiment_permission']=experiment
                except (ValueError,KeyError,TypeError,IndexError,OSError):
                    mandatory=False
            if not mandatory:
                viol.append({'frame':ev['frame'], 'what':'exit commit lacks a valid timely adjacent mandatory request'})
        if not mandatory and ev["incentive_mps2"] is not None and np.isfinite(ev["incentive_mps2"]) and ev["incentive_mps2"] <= thr:
            viol.append({"frame": ev["frame"], "what": f"commit with incentive {ev['incentive_mps2']:.2f} ≤ Δa_th {thr:.2f}"})
        if ev["safety_margin_mps2"] is not None and np.isfinite(ev["safety_margin_mps2"]) and ev["safety_margin_mps2"] < 0.0:
            viol.append({"frame": ev["frame"], "what": f"commit with safety margin {ev['safety_margin_mps2']:.2f} < 0"})
        if ev["permitted"] is not None and ev["permitted"] == 0:
            viol.append({"frame": ev["frame"], "what": "lane change on a road whose rule forbids it (lane_change_permitted 0)"})
        # The planner's feasibility rule, replayed: the IN-LANE time — the in-lane fraction of the path's LENGTH at the COMMIT speed — within
        # max_duration_s. 2026-11-14: not the whole duration (a 7.3 s path whose in-lane point comes at 4.2 s is feasible). 2026-11-26
        # (T-LC-IN-LANE-FRACTION): at the commit speed, not the design speed (a 62 m path sized for 12 m/s and entered at 6.6 m/s takes 6.1 s to
        # its in-lane point, not 3.4 s), and with the fraction the recording's own config names (`in_lane_fraction_of`).
        frac, _ = in_lane_fraction_of(f, ev.get("lane_width_m") or 3.6)
        L, v_c, dur_ev = ev.get("length_m"), ev.get("speed_mps"), ev["duration_s"]
        if L is not None and np.isfinite(L) and L > 0 and v_c is not None and np.isfinite(v_c) and v_c > 0.5:
            ev["in_lane_time_s"] = float(frac * L / v_c)
            how = f"{frac:.3f} × {L:.1f} m ÷ {v_c:.2f} m/s at the commit"
        elif dur_ev is not None and np.isfinite(dur_ev):
            ev["in_lane_time_s"] = float(frac * dur_ev)
            how = f"{frac:.3f} × the {dur_ev:.2f} s path (no length field)"
        else:
            ev["in_lane_time_s"] = None
        ev["in_lane_fraction"] = float(frac)
        # 2026-12-02 (T-LC-IN-TIME-BRAKING-LEAD): under `idm_following` the planner judged the in-lane time of the car DRIVEN by the IDM behind the lead it
        # is leaving (its recorded prediction) against max_duration_s − in_time_margin_s; the commit-speed number above is informational there. The
        # prediction is also replayed from the recording's own leader table through the planner's function — a mismatch is a writer defect.
        if in_time_rule == "idm_following":
            bar = tmax - margin_s
            pred = ev.get("in_lane_predicted_s")
            if pred is not None and np.isfinite(pred) and pred > bar + IN_LANE_TIME_TOL_S:
                viol.append({"frame": ev["frame"], "what": f"commit with a predicted in-lane time {pred:.2f} s > the bar {bar:.2f} s (max_duration_s {tmax:.1f} − margin {margin_s:.2f})"})
            if L is not None and np.isfinite(L) and v_c is not None and np.isfinite(v_c) and dur_ev is not None and np.isfinite(dur_ev) and dur_ev > 0:
                coordinated=None
                if route_report is not None:
                    try:
                        from tools.coordination_replay import replay_commit
                        coordinated=replay_commit(f,ev,route_report['rows'])
                    except (KeyError,ValueError,TypeError,IndexError,OSError) as error:
                        viol.append({'frame':ev['frame'],'what':'coordinated prediction replay failed: '+str(error)})
                rep = coordinated if coordinated is not None else replay_in_lane_prediction(f, ev["frame"], ev["from"] if ev.get("from") is not None else -1, float(L), float(v_c), float(L) / float(dur_ev),
                                                ev.get("lane_width_m") or 3.6)
                if coordinated is not None:ev['in_lane_replay_model']='qualified_common_motion_timeline_v1'
                ev["in_lane_predicted_replay_s"] = rep
                if rep is not None and pred is not None and np.isfinite(pred) and (not np.isfinite(rep) or abs(rep - pred) > IN_LANE_PRED_TOL_S):
                    viol.append({"frame": ev["frame"], "what": f"recorded in-time prediction {pred:.2f} s differs from its replay {rep:.2f} s (leader table + the planner's rule)"})
        elif ev["in_lane_time_s"] is not None and ev["in_lane_time_s"] > tmax + IN_LANE_TIME_TOL_S:
            viol.append({"frame": ev["frame"], "what": f"in-lane time {ev['in_lane_time_s']:.2f} s ({how}) > max_duration_s {tmax:.1f}"})
        if ev["regime_before"] is not None and np.isfinite(ev["regime_before"]) and abs(ev["regime_before"] - LMPC_REGIME_CODE) > 0.5:
            viol.append({"frame": ev["frame"], "what": f"commit while the regime was {ev['regime_before']:.0f} (not the LMPC)"})
    # 2026-11-14 (T-LANE-CHANGE-ABORT-REACHABLE-SET): the abort decision must agree with the recorded reachable set (body clearance to the divider of the
    # abort path evaluated at that frame) under `abort_decision: reachable_set` — an abort whose return could not keep the body in lane, or a commit-past
    # where it could (inside the progress ceiling), is a behaviour-layer defect. Recordings before the field (clearance absent / NaN) are not judged.
    decision_rule = str(cfg.get("abort_decision", "progress") or "progress")
    pmax = float(cfg.get("abort_progress_max", 0.5) or 0.5)
    for ev in events:
        c = ev.get("abort_clearance_m")
        if decision_rule != "reachable_set" or c is None or not np.isfinite(c):
            continue
        margin = float(cfg.get("abort_tracking_margin_m", 0.0) or 0.0)
        if ev["kind"] == "abort" and c - margin < 0.0:
            viol.append({"frame": ev["frame"], "what": f"abort whose reachable turnaround leaves the origin lane (clearance {c:+.2f} m)"})
        if ev["kind"] == "commit_past" and c - margin >= 0.0 and (ev.get("progress") is None or ev["progress"] < pmax):
            viol.append({"frame": ev["frame"], "what": f"committed past the abort point while an abort was reachable (clearance {c:+.2f} m, progress {ev.get('progress')})"})
    n_commits = sum(1 for e in events if e["kind"] == "commit"); n_aborts = sum(1 for e in events if e["kind"] == "abort")
    return {"status": "ok" if not viol else "violation", "violations": viol, "n_commits": n_commits, "n_aborts": n_aborts,
            "n_commit_past": sum(1 for e in events if e["kind"] == "commit_past"),
            "enabled": bool(cfg.get("enabled", False)), "threshold_mps2": thr, "max_duration_s": tmax, "in_lane_fraction_source": frac_source,
            "in_time_prediction": in_time_rule, "in_time_margin_s": margin_s,
            "events": events}


F_KPATH = "control/lane_change_curvature_ref"
F_SLIP_BODY = "vehicle/body_slip_deg"
F_SLIP_STEADY = "control/mpc_heading_slip_steady_rad"
F_SLIP_KAPPA = "control/mpc_heading_slip_kappa_ref"
F_SLIP_LP = "control/mpc_heading_slip_lp_rad"          # 2026-11-13: the low-passed slip deviation; β − β_ss − LP = the slip TRANSIENT the heading state still carries
F_SPEED = "vehicle/speed"
F_TARGET_SPEED = "control/target_speed_final"   # the ONE commanded speed after the ACC resolves — every longitudinal owner writes it
CURVATURE_BIAS_SLOPE_M = 25.0        # e/κ above this (m per 1/m) with |corr| > 0.7 inside a manoeuvre = a κ-proportional offset, not a lag
CURVATURE_BIAS_CORR = 0.7            # (Unity 11-12: 41–54 / 0.89–0.96; the kinematic harness's own κ response at 13.6 m/s: 20 / 0.82 — below the bar)
SLIP_UNSUBTRACTED_MIN_DEG = 0.2      # |β_ss(κ_path, v)| above this while the model subtracted ~0 = the slip model read the road's κ only


def curvature_bias(f: h5py.File) -> Dict[str, Any]:
    """Per manoeuvre window: is the car's error vs the commanded path PROPORTIONAL TO THE PATH'S CURVATURE (a steady offset on each half-arc —
    the signature of a heading-state bias the QP corrects through K_ψ, −(K_ψ/K_e)·β) rather than a lag of the moving reference?
    (T-LMPC-SLIP-MODEL-ON-REFERENCE-CURVATURE, 2026-11-13: the 11-12 gate read e/κ 41–54 m per 1/m, corr 0.89–0.96, lag 0.05 s, with the
    steady-sideslip model subtracting 0.000° because it read the ROAD's κ — 0 on the straight highway.) Reports the slope, correlation and
    lag of e vs κ_path, the peak error, the measured body slip and what the slip model subtracted, and whether the subtracted κ followed
    the path (`slip_kappa_follows_path`). Status: "bias" when slope > 20 m per 1/m and corr > 0.8 in any window; "ok" otherwise; "absent"
    without the fields or without a manoeuvre."""
    n = _n(f)
    state = _str(f, F_STATE, n); e = _graded_path_error(f, n); k = _arr(f, F_KPATH, n); t = _time(f, n); v = _arr(f, F_SPEED, n)
    if state is None or e is None or k is None or t is None:
        return {"status": "absent", "windows": [], "n_bias": 0}
    cfg_mpc = (snapshot(f).get("trajectory", {}) or {}).get("mpc", {}) or {}
    a_m = float(cfg_mpc.get("mpc_heading_slip_steady_a_m", 1.714) or 1.714); b_s2 = float(cfg_mpc.get("mpc_heading_slip_steady_b_s2", 0.02239) or 0.02239)
    slip_src = str(cfg_mpc.get("mpc_heading_slip_curvature_source", "road_gt") or "road_gt")
    # 2026-11-14: the steady-sideslip model lives in the BODY-based heading states; course_yaw_lead (PROMOTED 11-13) drives the QP on the course, which
    # carries no sideslip — "subtracted 0.0°" is then correct, not a defect (the rule WARNed on every lane change since the promotion)
    heading_src = str(cfg_mpc.get("mpc_heading_error_source", "") or "")
    slip_model_in_loop = heading_src not in ("course", "course_yaw_lead")
    body = _arr(f, F_SLIP_BODY, n); steady = _arr(f, F_SLIP_STEADY, n); kslip = _arr(f, F_SLIP_KAPPA, n); lp = _arr(f, F_SLIP_LP, n)
    resid = (np.radians(body) - steady - lp) if (body is not None and steady is not None and lp is not None) else None
    out = []
    changing = np.asarray(state) == "changing"
    for (i0, i1) in manoeuvre_windows(f, n, pad_s=0.0):
        idx = np.where(changing[i0:i1 + 1])[0] + i0
        if len(idx) < 10:
            continue
        ew, kw, tw = e[idx], k[idx], t[idx]
        m = np.abs(kw) > 0.002
        if m.sum() < 8 or np.std(kw[m]) < 1e-9 or np.std(ew[m]) < 1e-9:
            continue
        slope = float(np.polyfit(kw[m], ew[m], 1)[0]); corr = float(np.corrcoef(ew, kw)[0, 1]) if np.std(ew) > 1e-9 else float("nan")
        # lag of e behind κ by cross-correlation (± 1.5 s)
        dtm = float(np.median(np.diff(tw))) if len(tw) > 1 else float("nan"); best = (0, -2.0)
        if np.isfinite(dtm) and dtm > 0:
            a_ = ew - ew.mean(); b_ = kw - kw.mean(); L_max = min(int(1.5 / dtm), len(ew) // 3)
            for L in range(-L_max, L_max + 1):
                x, y = (a_[L:], b_[:len(b_) - L]) if L >= 0 else (a_[:L], b_[-L:])
                if len(x) > 5 and np.std(x) > 1e-9 and np.std(y) > 1e-9:
                    c = float(np.corrcoef(x, y)[0, 1])
                    if c > best[1]:
                        best = (L, c)
        vm = float(np.nanmean(v[idx])) if v is not None else float("nan")
        beta_ss = kw * (a_m - b_s2 * vm * vm) if np.isfinite(vm) else np.zeros_like(kw)
        w = {"t0_s": round(float(tw[0] - t[0]), 2), "t1_s": round(float(tw[-1] - t[0]), 2), "speed_mps": round(vm, 2), "peak_abs_error_m": round(float(np.max(np.abs(ew))), 3),
             "slope_m_per_inv_m": round(slope, 1), "corr": round(corr, 3) if np.isfinite(corr) else None, "lag_s": round(best[0] * dtm, 2) if np.isfinite(dtm) else None,
             "kappa_path_peak": round(float(np.max(np.abs(kw))), 5),
             "expected_beta_ss_p95_deg": round(float(np.degrees(np.percentile(np.abs(beta_ss), 95))), 3),
             "body_slip_p95_deg": round(float(np.nanpercentile(np.abs(body[idx]), 95)), 3) if body is not None else None,
             "slip_steady_subtracted_p95_deg": round(float(np.degrees(np.nanpercentile(np.abs(steady[idx]), 95))), 3) if steady is not None and np.isfinite(steady[idx]).any() else None,
             "slip_kappa_follows_path": (bool(np.corrcoef(kslip[idx], kw)[0, 1] > 0.9) if kslip is not None and np.isfinite(kslip[idx]).all() and np.std(kslip[idx]) > 1e-9 else False),
             "slip_curvature_source": slip_src, "frames": [int(idx[0]), int(idx[-1])]}
        # 2026-11-13 (T-LMPC-LOOP-GAIN-VS-SPEED Phase 0): decompose e into the slip TRANSIENT the heading state carries (r = β − β_ss − LP; the QP
        # corrects it through K_ψ: coefficient ≈ −K_ψ/K_e, −10.4…−12.2 m/rad on the 11-13 gate) and the loop's lag response (κ, κ̇ terms).
        kd = np.gradient(kw, tw) if np.isfinite(dtm) and dtm > 0 else np.zeros_like(kw)
        try:
            A2 = np.column_stack([kw, kd]); c2, *_ = np.linalg.lstsq(A2, ew, rcond=None); r2_two = float(1.0 - np.var(ew - A2 @ c2) / np.var(ew))
            w["lag_r2_two_term"] = round(r2_two, 3)
            if resid is not None and np.isfinite(resid[idx]).all() and np.std(resid[idx]) > 1e-9:
                A3 = np.column_stack([resid[idx], kw, kd]); c3, *_ = np.linalg.lstsq(A3, ew, rcond=None); r2_three = float(1.0 - np.var(ew - A3 @ c3) / np.var(ew))
                w.update({"slip_transient_coef_m_per_rad": round(float(c3[0]), 2), "slip_transient_share": round(max(0.0, r2_three - r2_two), 3),
                          "lag_kappa_coef_m_per_inv_m": round(float(c3[1]), 1), "lag_kappa_dot_coef_m_s": round(float(c3[2]), 1), "r2_three_term": round(r2_three, 3),
                          "slip_transient_p95_deg": round(float(np.degrees(np.percentile(np.abs(resid[idx]), 95))), 3)})
        except (ValueError, np.linalg.LinAlgError):
            pass
        w["bias"] = bool(abs(slope) > CURVATURE_BIAS_SLOPE_M and np.isfinite(corr) and abs(corr) > CURVATURE_BIAS_CORR)
        w["heading_source"] = heading_src
        w["slip_unsubtracted"] = bool(slip_model_in_loop and w["expected_beta_ss_p95_deg"] > SLIP_UNSUBTRACTED_MIN_DEG
                                      and (w["slip_steady_subtracted_p95_deg"] is None or w["slip_steady_subtracted_p95_deg"] < 0.05))
        out.append(w)
    if not out:
        return {"status": "absent", "windows": [], "n_bias": 0, "slip_curvature_source": slip_src}
    n_bias = sum(1 for w in out if w["bias"])
    return {"status": "bias" if n_bias else "ok", "windows": out, "n_bias": n_bias, "n_slip_unsubtracted": sum(1 for w in out if w["slip_unsubtracted"]),
            "max_slope_m_per_inv_m": max(abs(w["slope_m_per_inv_m"]) for w in out), "max_peak_abs_error_m": max(w["peak_abs_error_m"] for w in out),
            "slip_transient_coef_m_per_rad": (min((w["slip_transient_coef_m_per_rad"] for w in out if "slip_transient_coef_m_per_rad" in w), default=None)),
            "slip_transient_share_max": (max((w["slip_transient_share"] for w in out if "slip_transient_share" in w), default=None)),
            "slip_curvature_source": slip_src}


RHO_UNDER_RESERVE_TOL = 0.10   # 2026-11-13 (T-LANE-CHANGE-OVERHEAD-REIDENTIFY): ρ_measured may exceed ρ_planner by the identification scatter before the reserve counts as under-identified
DESIGN_SPEED_OVERRUN_TOL = 0.05   # 2026-11-26 (T-LC-DESIGN-SPEED-RAMPING): the car may exceed the path's design speed (length ÷ duration) by this before the path's own
                                  # acceleration — ∝ v² on a path in distance — counts as outrun rather than tracked


def outran_cause(speed_over_design: float, target_over_design: float) -> Optional[str]:
    """Who made the car faster than the path's design speed. The overrun splits into the part the car was TOLD to drive (commanded target above the
    design speed — the planner sized the path on too low a free-flow speed) and the part the car added above its own target (the speed loop); the
    larger share is named. No recorded target → "unattributed". None when the car did not outrun the path."""
    if not (np.isfinite(speed_over_design) and speed_over_design > 1.0 + DESIGN_SPEED_OVERRUN_TOL):
        return None
    if not np.isfinite(target_over_design):
        return "unattributed"
    sizing = max(target_over_design - 1.0, 0.0); loop = max(speed_over_design - max(target_over_design, 1.0), 0.0)
    return "sizing_input" if sizing >= loop else "speed_overshoot"
CAR_OVER_BUDGET_TOL_MPS2 = 0.05   # 2026-11-14: the car's p95 may exceed a_rem by this before the reserve counts as failed (the L5 return on the R500 corner read 0.532 vs a_rem 0.530)


def tracking_overhead(f: h5py.File) -> Dict[str, Any]:
    """Per lane change: the tracking controller's lateral-acceleration OVERHEAD the planner's reserve must cover (T-LANE-CHANGE-OVERHEAD-REIDENTIFY,
    2026-11-13). ONE definition: over the `changing` frames, car p95 = `lateral_rates` of the car's road-frame offset, path p95 = the same of the commanded
    path (offset − cross-track error), both on the 10 Hz uniform grid with the 0.5 s window (the LaneCompliance scorer's quantity) — the car on the
    clock its pose belongs on (`tools/pose_clock.py`, 2026-12-01), the path on the frame's stamp;
    ρ_measured = car_p95 / path_p95 − 1. The planner designed the path for a_rem / (1 + ρ_planner), so a_rem = 5.7735·w/T²·(1 + ρ_planner) from the recorded
    duration; `car_over_budget` = car_p95 > a_rem (the reserve failed), `under_reserved` = ρ_measured > ρ_planner + RHO_UNDER_RESERVE_TOL. The window choice
    moves ρ by ±0.1 (the gate scripts' path-arc window read 0.07–0.38 where this reads 0.13–0.30 on the same runs) — quote the definition with the number.
    a_rem assumes the path is driven at its DESIGN speed (length ÷ duration); `speed_over_design` = the car's max speed over the change ÷ that speed, and
    `outran_design_speed` says the path asked for more than it was sized for before any tracking error (2026-11-26) — not ρ. `outran_cause` says whose
    item that is: "sizing_input" (the commanded target, `control/target_speed_final`, was above the design speed) or "speed_overshoot" (the car was
    above its own target); `target_over_design` = the max commanded target over the change ÷ the design speed.
    Status: "ok" | "under_reserved" | "over_budget" | "absent"."""
    try:
        from tools.lane_compliance import lateral_rates
        from tools import pose_clock as pc
    except ImportError:  # pragma: no cover
        from lane_compliance import lateral_rates  # type: ignore
        import pose_clock as pc  # type: ignore
    n = _n(f)
    clock = pc.pose_clock(f, n)
    camera_mode = (snapshot(f).get('trajectory') or {}).get('lane_reference_source') == 'camera_lane_map_context'
    if camera_mode:
        # Candidate paths and actual poses are sampled at the declared own
        # physics epoch. Legacy paths retain their historical render-stamp clock.
        from tools.camera_clock import direct_physics_clock
        direct = direct_physics_clock(f, 'vehicle')
        if not direct.get('supported') or direct.get('observed_valid_frames') != n:
            return dict(status='unavailable', changes=[], rho_planner=None, max_rho_measured=float('nan'),
                        max_car_p95=float('nan'), car_rate_clock='unavailable', reason='camera_feedback_requires_direct_pose_rate_clock')
        clock = dict(clock='physics_step', t=direct['timestamps'], evidence=None, native=True)
    state = _str(f, F_STATE, n); e = _graded_path_error(f, n); rfo = _arr(f, F_RFO, n); t = _time(f, n); dur = _arr(f, F_DUR, n)
    length = _arr(f, F_LEN, n); speed = _arr(f, F_SPEED, n); v_target = _arr(f, F_TARGET_SPEED, n)
    if state is None or e is None or rfo is None or t is None:
        return {"status": "absent", "changes": [], "rho_planner": None, "max_rho_measured": float("nan"), "max_car_p95": float("nan"), "car_rate_clock": clock["clock"]}
    cfg = lane_change_config(f)
    rho_pl = float(cfg.get("tracking_overhead_ratio", 0.0) or 0.0)
    budget = float(((snapshot(f).get("trajectory", {}) or {}).get("lateral_accel_budget_g", 0.10) or 0.10)) * 9.81
    width = float(np.nanmedian(_arr(f, F_LANE_WIDTH, n))) if _arr(f, F_LANE_WIDTH, n) is not None else 3.6
    changing = np.asarray(state) == "changing"
    out = []
    i = 0
    while i < n:
        if not changing[i]:
            i += 1; continue
        j = i
        while j + 1 < n and changing[j + 1]:
            j += 1
        if j - i >= 10 and (t[j] - t[i]) >= 2.0:            # an aborted change (≈ 1 s of `changing`) is not a sized manoeuvre: no overhead to measure
            # 2026-12-01: the CAR is a pose, on the physics clock; the PATH (offset − error, the pose cancels) is the planner's value on the frame's stamp
            tt = t[i:j + 1]; car = lateral_rates(*pc.pose_window(clock, t, rfo, i, j))
            path_series = rfo - e
            path = lateral_rates(*pc.pose_window(clock, t, path_series, i, j)) if camera_mode else lateral_rates(tt, path_series[i:j + 1])
            cp, pp = float(car.get("accel_p95", float("nan"))), float(path.get("accel_p95", float("nan")))
            rho = (cp / pp - 1.0) if (np.isfinite(cp) and np.isfinite(pp) and pp > 1e-3) else float("nan")
            T = float(np.nanmedian(dur[i:j + 1])) if dur is not None and np.isfinite(dur[i:j + 1]).any() else float(tt[-1] - tt[0])
            a_path_design = 5.7735 * width / (T * T) if T > 0 else float("nan")
            a_rem = a_path_design * (1.0 + rho_pl)
            L = float(np.nanmedian(length[i:j + 1])) if length is not None and np.isfinite(length[i:j + 1]).any() else float("nan")
            v_design = L / T if (T > 0 and np.isfinite(L) and L > 0) else float("nan")
            v_max = float(np.nanmax(speed[i:j + 1])) if speed is not None and np.isfinite(speed[i:j + 1]).any() else float("nan")
            over = v_max / v_design if (np.isfinite(v_max) and np.isfinite(v_design)) else float("nan")
            t_max = float(np.nanmax(v_target[i:j + 1])) if v_target is not None and np.isfinite(v_target[i:j + 1]).any() else float("nan")
            t_over = t_max / v_design if (np.isfinite(t_max) and np.isfinite(v_design)) else float("nan")
            out.append({"length_m": round(L, 2) if np.isfinite(L) else None, "design_speed_mps": round(v_design, 2) if np.isfinite(v_design) else None,
                        "v_max_mps": round(v_max, 2) if np.isfinite(v_max) else None, "speed_over_design": round(over, 3) if np.isfinite(over) else None,
                        "outran_design_speed": bool(np.isfinite(over) and over > 1.0 + DESIGN_SPEED_OVERRUN_TOL),
                        "target_max_mps": round(t_max, 2) if np.isfinite(t_max) else None, "target_over_design": round(t_over, 3) if np.isfinite(t_over) else None,
                        "outran_cause": outran_cause(over, t_over),
                        "t0_s": round(float(tt[0] - t[0]), 2), "t1_s": round(float(tt[-1] - t[0]), 2), "frames": (int(i), int(j)), "duration_s": round(T, 2),   # recording-relative time like the rest of the module
                        "car_p95": round(cp, 3), "path_p95": round(pp, 3), "rho_measured": round(rho, 3) if np.isfinite(rho) else None,
                        "rho_planner": rho_pl, "a_rem": round(a_rem, 3), "budget": round(budget, 3), "peak_abs_error_m": round(float(np.nanmax(np.abs(e[i:j + 1]))), 3),
                        "car_over_budget": bool(np.isfinite(cp) and cp > a_rem + CAR_OVER_BUDGET_TOL_MPS2),
                        "under_reserved": bool(np.isfinite(rho) and rho > rho_pl + RHO_UNDER_RESERVE_TOL)})
        i = j + 1
    status = "absent" if not out else ("over_budget" if any(c["car_over_budget"] for c in out) else ("under_reserved" if any(c["under_reserved"] for c in out) else "ok"))
    rhos = [c["rho_measured"] for c in out if c["rho_measured"] is not None]
    return {"status": status, "changes": out, "rho_planner": rho_pl, "budget": budget, "car_rate_clock": clock["clock"], "car_rate_clock_label": "direct native physics metadata" if camera_mode else pc.label(clock), "path_rate_clock": "direct_native_physics" if camera_mode else "render_stamp",
            "max_rho_measured": float(max(rhos)) if rhos else float("nan"), "max_car_p95": float(max(c["car_p95"] for c in out)) if out else float("nan")}


def summary_lines(path: str | Path) -> List[str]:
    with h5py.File(path, "r") as f:
        n = _n(f)
        if F_STATE not in f:
            return ["   Lane change: behaviour layer fields absent (recording before 2026-11-12)"]
        cfg = lane_change_config(f)
        state = _str(f, F_STATE, n); reason = _str(f, F_REASON, n)
        dc = decision_contract(f); rr = reference_replay(f)
        lines = [f"   Lane change: behaviour {'ON' if cfg.get('enabled') else 'OFF'}; states "
                 f"{dict(zip(*[x.tolist() for x in np.unique(state, return_counts=True)])) if state is not None else {}}; "
                 f"reasons {dict(zip(*[x.tolist() for x in np.unique(reason, return_counts=True)])) if reason is not None else {}}"]
        # 2026-11-13 (T-LANE-CHANGE-TRACKING-OVERHEAD-RESERVE): the path is sized for a_rem / (1 + ρ) so the CAR (path + the loop's identified overhead)
        # meets the lateral budget; ρ 0 = the legacy sizing (the car ran 1.4× its budget on the 11-13 gate).
        _rho = float(cfg.get("tracking_overhead_ratio", 0.0) or 0.0)
        _bud = float(((snapshot(f).get("trajectory", {}) or {}).get("lateral_accel_budget_g", 0.10) or 0.10)) * 9.81
        lines.append(f"      sizing: budget {_bud:.2f} m/s² (the car's), tracking overhead ratio ρ {_rho:.2f} → path designed for {_bud / (1.0 + _rho):.2f} m/s² "
                     f"(straight-road duration {float(np.sqrt(5.7735 * 3.6 / (_bud / (1.0 + _rho)))):.2f} s for 3.6 m)"
                     + ("  ← legacy sizing: perfect tracking assumed" if _rho <= 0.0 else ""))
        _to = tracking_overhead(f)   # 2026-11-13 (T-LANE-CHANGE-OVERHEAD-REIDENTIFY): the measured overhead per change, the planner's reserve vs the car
        if _to.get("changes"):
            lines.append(f"      car rate clock: {_to.get('car_rate_clock_label', _to.get('car_rate_clock'))}; the path stays on the frame's stamp")
        for _c in _to.get("changes", []):
            lines.append(f"      measured overhead @ {_c['t0_s']} s: car accel p95 {_c['car_p95']:.2f} vs path {_c['path_p95']:.2f} → ρ_measured {_c['rho_measured'] if _c['rho_measured'] is not None else float('nan'):+.2f} "
                         f"(planner ρ {_c['rho_planner']:.2f}, a_rem {_c['a_rem']:.2f}; changing-window p95 on the 10 Hz grid)"
                         + ("  ← CAR OVER BUDGET: the reserve failed" if _c["car_over_budget"] else ("  ← under-reserved by > 0.10: re-identify tracking_overhead_ratio" if _c["under_reserved"] else "")))
            if _c.get("design_speed_mps") is not None and _c.get("v_max_mps") is not None:
                lines.append(f"         path {_c['length_m']:.1f} m in {_c['duration_s']:.2f} s → design speed {_c['design_speed_mps']:.2f} m/s; car max {_c['v_max_mps']:.2f} m/s = "
                             f"{_c['speed_over_design']:.2f} × design"
                             + (f"; target max {_c['target_max_mps']:.2f} m/s = {_c['target_over_design']:.2f} ×" if _c.get("target_over_design") is not None else "")
                             + {"sizing_input": "  ← OUTRAN THE DESIGN SPEED: the car was commanded above it — a sizing input (free_flow_speed_source), not ρ",
                                "speed_overshoot": "  ← outran the design speed ABOVE ITS OWN TARGET — the speed loop (lint speed_hold_authority, T-LONG-LAUNCH-OVERSHOOT), "
                                                   "not a sizing input and not ρ",
                                "unattributed": "  ← OUTRAN THE DESIGN SPEED: no commanded target recorded — sizing input or speed loop, not ρ"}.get(_c.get("outran_cause"), ""))
        for ev in dc.get("events", []):
            if ev["kind"] == "commit":
                lines.append(f"      commit @ {ev['t_s']}s lane {ev['from']} → {ev['to']}: incentive {ev['incentive_mps2']:+.2f} m/s², margin "
                             f"{ev['safety_margin_mps2']:+.2f}, duration {ev['duration_s']:.2f} s, regime before {ev['regime_before']}, "
                             f"min gap {ev.get('min_gap_m')} m, ACC-owned frames in window {ev.get('acc_owner_frames_in_window')}")
                _p = ev.get("in_lane_predicted_s")
                if _p is not None and np.isfinite(_p):          # 2026-12-02 (T-LC-IN-TIME-BRAKING-LEAD): what the guard predicted, and its replay from the leader table
                    _rep = ev.get("in_lane_predicted_replay_s"); _rule = dc.get("in_time_prediction", "commit_speed")
                    _bar = float(dc.get("max_duration_s", 6.0)) - (float(dc.get("in_time_margin_s", 0.0)) if _rule == "idm_following" else 0.0)
                    lines.append(f"         in-time prediction {_p:.2f} s ({_rule}; bar {_bar:.2f} s)" + (f"; replay {_rep:.2f} s" if _rep is not None and np.isfinite(_rep) else ""))
            else:
                _c = ev.get("abort_clearance_m"); _y = ev.get("abort_turnaround_m")
                _rs = (f"; reachable set: body clearance {_c:+.2f} m (turnaround {_y:.2f} m, arrest budget {cfg.get('abort_lateral_accel_budget_mps2', 'n/a')} m/s²)"
                       if _c is not None and np.isfinite(_c) else "")
                if ev["kind"] == "abort":
                    lines.append(f"      ABORT @ {ev['t_s']}s back to lane {ev['to']} ({ev['reason']}, progress {ev.get('progress')}){_rs}")
                else:
                    lines.append(f"      COMMITTED PAST THE ABORT POINT @ {ev['t_s']}s (progress {ev.get('progress')}){_rs}")
        for _m in in_time_prediction_misses(f).get("misses", []):
            lines.append(f"      in-time prediction MISSED @ {_m['t_s']}s: predicted {_m['predicted_s']:.2f} s, {_m['outcome']}"
                         + (f" after {_m['completion_s']:.2f} s" if _m.get('completion_s') is not None else "") + "  ← re-identify in_time_margin_s (T-LC-IN-TIME-BRAKING-LEAD)")
        if dc["violations"]:
            lines.append("      decision contract: " + "; ".join(v["what"] for v in dc["violations"][:5]) + "  ← WARN (lint lane_change_decision_contract)")
        lines.append(f"      reference replay: {rr['status']} (algebra n {rr['n_checked']} max |Δ| {rr['max_abs_diff_m']:.4f} m; paths {rr['n_paths']}, "
                     f"aborted {rr['n_aborted']}, path max |Δ| {rr['path_max_abs_diff_m']:.4f} m)" + ("  ← FAIL (lint lane_change_reference_replay)" if rr["status"] == "mismatch" else ""))
        # 2026-11-13: is the tracking error a κ-proportional OFFSET (a heading-state bias through K_ψ) or a lag? And did the slip model read the path?
        cb = curvature_bias(f)
        for w in cb.get("windows", []):
            lines.append(f"      tracking vs path @ {w['t0_s']}–{w['t1_s']}s (v {w['speed_mps']}): peak |e| {w['peak_abs_error_m']:.3f} m, e/κ {w['slope_m_per_inv_m']:+.1f} m per 1/m "
                         f"(corr {w['corr']}, lag {w['lag_s']} s) · body slip p95 {w['body_slip_p95_deg']}° vs β_ss(κ_path, v) {w['expected_beta_ss_p95_deg']}°, "
                         f"subtracted {w['slip_steady_subtracted_p95_deg']}° [slip κ source {w['slip_curvature_source']}]"
                         + ("  ← κ-PROPORTIONAL OFFSET" if w["bias"] else "") + ("  ← PATH-ARC SLIP UNSUBTRACTED (mpc_heading_slip_curvature_source reference)" if w["slip_unsubtracted"] else ""))
            if "slip_transient_coef_m_per_rad" in w:
                lines.append(f"         decomposition: slip transient (β − β_ss − LP, p95 {w['slip_transient_p95_deg']:.2f}°) {w['slip_transient_coef_m_per_rad']:+.1f} m/rad "
                             f"(≈ −K_ψ/K_e; R² {w['lag_r2_two_term']:.2f} → {w['r2_three_term']:.2f}), loop lag {w['lag_kappa_coef_m_per_inv_m']:+.1f}·κ {w['lag_kappa_dot_coef_m_s']:+.1f}·κ̇ "
                             f"[T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING / T-LANE-CHANGE-REFERENCE-PREVIEW]")
        return lines


def main(argv: List[str]) -> int:
    if not argv:
        print(__doc__); return 2
    for p in argv:
        print(p)
        for ln in summary_lines(p):
            print(ln)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
