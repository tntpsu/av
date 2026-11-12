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
F_STATE = "control/lane_change_state"
F_REASON = "control/lane_change_reason"
F_INC = "control/lane_change_incentive_mps2"
F_MARGIN = "control/lane_change_safety_margin_mps2"
F_DUR = "control/lane_change_duration_s"
F_LEN = "control/lane_change_length_m"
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
    valid = tgt >= 0
    for i in range(1, n):
        if valid[i] and valid[i - 1] and int(round(tgt[i])) != int(round(tgt[i - 1])):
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
    n = int(raw.size) if n is None else int(n)
    if mode != "planner_reference" or F_REF_CT not in f:
        return raw, info
    wins = manoeuvre_windows(f, n)
    if not wins:
        return raw, info
    ref = _arr(f, F_REF_CT, n)
    if ref is None:
        return raw, info
    out = raw.copy()
    k = 0
    for a, b in wins:
        sl = slice(a, min(b, n - 1) + 1)
        ok = np.isfinite(ref[sl])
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
    m = np.isfinite(off) & np.isfinite(ref) & np.isfinite(rfo)
    d = np.abs(ref - (rfo - off))
    bad = m & (d > ALGEBRA_TOL_M)
    out: Dict[str, Any] = {"n_checked": int(m.sum()), "n_bad": int(bad.sum()), "max_abs_diff_m": float(np.nanmax(d[m])) if m.any() else float("nan"),
                           "bad_frames": [int(i) for i in np.where(bad)[0][:50]], "n_paths": 0, "n_aborted": 0, "path_max_abs_diff_m": float("nan"),
                           "path_bad_frames": []}
    # committed paths: the recorded offset must follow the minimum-jerk path in DISTANCE TRAVELLED rebuilt from the commit frame
    reason = _str(f, F_REASON, n); state = _str(f, F_STATE, n); length = _arr(f, F_LEN, n); station = _arr(f, F_STATION, n); tgt = _arr(f, F_TARGET, n)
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
    if not m.any() and out["n_paths"] == 0:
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
    t = _time(f, n); tgt = _arr(f, F_TARGET, n); inc = _arr(f, F_INC, n); mar = _arr(f, F_MARGIN, n); dur = _arr(f, F_DUR, n)
    reg = _arr(f, F_REGIME, n); perm = _arr(f, F_PERMITTED, n); gap = _arr(f, F_GAP, n); owner = _str(f, F_OWNER, n)
    t0 = float(t[0]) if t is not None else 0.0
    out = []
    wins = dict(manoeuvre_windows(f, n))
    for i in range(n):
        r = reason[i]
        if r == "committed" or r.startswith("aborted"):
            ev: Dict[str, Any] = {"frame": int(i), "kind": "commit" if r == "committed" else "abort", "reason": r,
                                  "t_s": round(float(t[i]) - t0, 2) if t is not None else None,
                                  "from": int(round(tgt[i - 1])) if tgt is not None and i > 0 else None,
                                  "to": int(round(tgt[i])) if tgt is not None else None,
                                  "incentive_mps2": float(inc[i]) if inc is not None else None,
                                  "safety_margin_mps2": float(mar[i]) if mar is not None else None,
                                  "duration_s": float(dur[i]) if dur is not None else None,
                                  "length_m": float(_arr(f, F_LEN, n)[i]) if F_LEN in f else None,
                                  "regime_before": float(reg[i - 1]) if reg is not None and i > 0 else None,
                                  "permitted": int(perm[i]) if perm is not None else None}
            if r == "committed" and i in wins and gap is not None:
                seg = gap[i:wins[i] + 1]
                seg = seg[np.isfinite(seg) & (seg > 0)]
                ev["min_gap_m"] = float(seg.min()) if seg.size else None
                if owner is not None:
                    ev["acc_owner_frames_in_window"] = int(np.sum(owner[i:wins[i] + 1] == "acc"))
            out.append(ev)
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
    for ev in events:
        if ev["kind"] != "commit":
            continue
        if ev["incentive_mps2"] is not None and np.isfinite(ev["incentive_mps2"]) and ev["incentive_mps2"] <= thr:
            viol.append({"frame": ev["frame"], "what": f"commit with incentive {ev['incentive_mps2']:.2f} ≤ Δa_th {thr:.2f}"})
        if ev["safety_margin_mps2"] is not None and np.isfinite(ev["safety_margin_mps2"]) and ev["safety_margin_mps2"] < 0.0:
            viol.append({"frame": ev["frame"], "what": f"commit with safety margin {ev['safety_margin_mps2']:.2f} < 0"})
        if ev["permitted"] is not None and ev["permitted"] == 0:
            viol.append({"frame": ev["frame"], "what": "lane change on a road whose rule forbids it (lane_change_permitted 0)"})
        if ev["duration_s"] is not None and np.isfinite(ev["duration_s"]) and ev["duration_s"] > tmax + 1e-6:
            viol.append({"frame": ev["frame"], "what": f"path duration {ev['duration_s']:.2f} s > max_duration_s {tmax:.1f}"})
        if ev["regime_before"] is not None and np.isfinite(ev["regime_before"]) and abs(ev["regime_before"] - LMPC_REGIME_CODE) > 0.5:
            viol.append({"frame": ev["frame"], "what": f"commit while the regime was {ev['regime_before']:.0f} (not the LMPC)"})
    n_commits = sum(1 for e in events if e["kind"] == "commit"); n_aborts = sum(1 for e in events if e["kind"] == "abort")
    return {"status": "ok" if not viol else "violation", "violations": viol, "n_commits": n_commits, "n_aborts": n_aborts,
            "enabled": bool(cfg.get("enabled", False)), "threshold_mps2": thr, "max_duration_s": tmax, "events": events}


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
        for ev in dc.get("events", []):
            if ev["kind"] == "commit":
                lines.append(f"      commit @ {ev['t_s']}s lane {ev['from']} → {ev['to']}: incentive {ev['incentive_mps2']:+.2f} m/s², margin "
                             f"{ev['safety_margin_mps2']:+.2f}, duration {ev['duration_s']:.2f} s, regime before {ev['regime_before']}, "
                             f"min gap {ev.get('min_gap_m')} m, ACC-owned frames in window {ev.get('acc_owner_frames_in_window')}")
            else:
                lines.append(f"      ABORT @ {ev['t_s']}s back to lane {ev['to']} ({ev['reason']})")
        if dc["violations"]:
            lines.append("      decision contract: " + "; ".join(v["what"] for v in dc["violations"][:5]) + "  ← WARN (lint lane_change_decision_contract)")
        lines.append(f"      reference replay: {rr['status']} (algebra n {rr['n_checked']} max |Δ| {rr['max_abs_diff_m']:.4f} m; paths {rr['n_paths']}, "
                     f"aborted {rr['n_aborted']}, path max |Δ| {rr['path_max_abs_diff_m']:.4f} m)" + ("  ← FAIL (lint lane_change_reference_replay)" if rr["status"] == "mismatch" else ""))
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
