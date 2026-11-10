"""Two LMPC steering writers, one actuator — reference bookkeeping (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3, 2026-11-10).

The orchestrator writes LMPC steering from TWO paths: the camera-frame writer (`VehicleController.compute_control`, whose
e_lat is chosen by `trajectory.mpc.mpc_e_lat_reference_mode`) and the inter-frame writer (`compute_interframe_steering`,
fired on 20 Hz vehicle-state packets, always the at-car error). In production the camera writer steers to Unity's lookahead field (`mpc_e_lat_reference_mode:
lookahead_gt_legacy`), which on every LMPC frame of the 11-09 hill runs equals

    mpc_e_lat = e_car + Ld·sin ψ − ½·Ld²·κ_mpc        (Ld = vehicle/ground_truth_lookahead_distance, 6.0 m; residual std ≤ 0.03 m)

so the two writers disagreed by a constant 0.157 m on R100, and the car settled at −w_cam·gap where w_cam is the fraction of
time the camera command held the actuator (asleep 34/70 ms cadence ≈ 0.5 → −0.08 m; awake regular 50 ms 0 … 0.3 by phase lock
→ 0 … −0.05). One at-car reference for both writers (`at_car_gt_legacy`, cost off) was measured in Unity on 2026-11-10 — gap 0, the
offset becomes the model's load (hill +0.02 asleep / +0.03…+0.075 awake, mixed R200 −0.10, sweeping +0.06) — and was NOT promoted on
its own ±0.03 m gate (tasks.md). This module measures the two references, their gap on arcs, the implied camera hold fraction and the
hold-model prediction, for the lint check `lmpc_writer_reference_gap`, analyze §3 (`ref_gap=`) / §26, and the PhilViz issue / triage /
layer-health consumers. Every consumer reads this helper; none re-derives the gap.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import h5py
import numpy as np

from tools.lmpc_dispatch import ARC_KAPPA_MIN, KAPPA_MAP_ABS, LINEAR_MPC_CODE, REGIME, SNAPSHOT, SPEED

CAMERA_E_LAT = "control/mpc_e_lat"                       # the camera writer's QP e_lat (MPC convention, + = car right)
CAMERA_SOURCE = "control/mpc_e_lat_reference_source"     # 'lookahead_gt' | 'at_car_gt' | 'frenet_linearized' | fallback
INTERFRAME_E_LAT = "control/interframe_last_e_lat"       # the inter-frame writer's last e_lat this cycle (at-car, MPC convention)
INTERFRAME_COUNT = "control/interframe_updates_this_cycle"
INTERFRAME_DT = "control/interframe_dt_actual"
INTERFRAME_STEERING = "control/interframe_steering_sent"  # recorded since 2026-11-10 (NaN when no inter-frame send that cycle)
AT_CAR_ROAD_FRAME = "control/mpc_gt_cross_track_road_frame_at_car_m"   # car offset, + right (= MPC e_lat convention)
AT_CAR_GT = "ground_truth/selected_lane_cross_track_road_frame_at_car"
HEADING_ERR = "control/mpc_gt_heading_error_rad"
GT_LOOKAHEAD = "vehicle/ground_truth_lookahead_distance"
KAPPA_MPC = "control/mpc_kappa_ref"                      # the QP's curvature (mpc_curvature_sign applied)
PREVIEW_LD = "control/mpc_preview_ld_m"                  # recorded since 2026-11-10: the Ld both writers' cost used (0 = cost off)
UNITY_TIME = "vehicle/unity_time"

GAP_WARN_M = 0.03          # mean |camera − inter-frame| reference gap on arc frames above which the two writers disagree
MIN_ARC_STRETCH_S = 5.0    # a stretch of LMPC arc frames shorter than this is not summarised
STRETCH_TRIM_S = 3.0       # settle margin trimmed from both ends of a stretch
GT_LOOKAHEAD_DEFAULT_M = 6.0


def _snapshot(f: h5py.File) -> Dict[str, Any]:
    if SNAPSHOT not in f:
        return {}
    try:
        raw = f[SNAPSHOT][0]
        return json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
    except Exception:
        return {}


def reference_arms(f_or_cfg) -> Dict[str, Any]:
    """{reference_mode, lookahead_cost, lookahead_cost_source, interframe_enabled, interframe_source} from a snapshot or a config dict.

    `control.interframe_extrapolation.enabled` is in the snapshot since 2026-11-10 (the snapshot's control section carried only
    lateral / longitudinal / regime before). On a recording without the key the inter-frame arm is read from the recorded activity
    (`control/interframe_active` / `interframe_updates_this_cycle`: any send ⇒ enabled) and labelled `interframe_source='recorded'`."""
    is_file = not isinstance(f_or_cfg, dict)
    cfg = _snapshot(f_or_cfg) if is_file else f_or_cfg
    m = (cfg.get("trajectory") or {}).get("mpc") or {}
    ife = ((cfg.get("control") or {}).get("interframe_extrapolation") or {})
    if "enabled" in ife:
        if_enabled, if_src = bool(ife.get("enabled")), "snapshot"
    elif is_file and INTERFRAME_COUNT in f_or_cfg:
        if_enabled, if_src = bool(np.nansum(np.asarray(f_or_cfg[INTERFRAME_COUNT][:], dtype=float)) > 0), "recorded"
    else:
        if_enabled, if_src = True, "assumed"
    return {"reference_mode": str(m.get("mpc_e_lat_reference_mode", "")),
            "lookahead_cost": bool(m.get("mpc_lookahead_cost_enabled", False)),
            "lookahead_cost_source": str(m.get("mpc_lookahead_cost_distance_source", "planner")),
            "interframe_enabled": if_enabled, "interframe_source": if_src}


def _arr(f: h5py.File, key: str, n: int, fill: float = np.nan) -> np.ndarray:
    if key not in f:
        return np.full(n, fill, dtype=float)
    a = np.asarray(f[key][:], dtype=float)
    if len(a) != n:
        out = np.full(n, fill, dtype=float)
        out[: min(n, len(a))] = a[:n]
        return out
    return a


def writer_references(f: h5py.File) -> Dict[str, Any]:
    """Per-frame references of the two writers and the geometry identity.

    Keys: n_frames, camera_e_lat, camera_source (str array), interframe_e_lat (NaN where the writer did not fire this cycle),
    interframe_fired (bool), interframe_count, at_car (MPC convention), heading_rad, ld_m, kappa_mpc, geometry_pred
    (e_car + Ld·sin ψ − ½Ld²κ_mpc), identity_residual (camera − geometry_pred on lookahead_gt frames, NaN elsewhere),
    gap (camera − inter-frame where fired), lmpc_mask, arc_mask, preview_ld (NaN before 2026-11-10), arms, present (bool).
    """
    n = int(f[UNITY_TIME].shape[0]) if UNITY_TIME in f else (int(f[CAMERA_E_LAT].shape[0]) if CAMERA_E_LAT in f else 0)
    present = CAMERA_E_LAT in f and INTERFRAME_COUNT in f and n > 0
    cam = _arr(f, CAMERA_E_LAT, n)
    if CAMERA_SOURCE in f:
        src = np.asarray(f[CAMERA_SOURCE][:]).astype(str)
        if len(src) != n:
            s2 = np.full(n, "", dtype=object); s2[: min(n, len(src))] = src[:n]; src = s2.astype(str)
    else:
        src = np.full(n, "", dtype=str)
    count = _arr(f, INTERFRAME_COUNT, n, 0.0)
    fired = np.nan_to_num(count) > 0
    if_e = _arr(f, INTERFRAME_E_LAT, n)
    if_e = np.where(fired, if_e, np.nan)
    at_car = _arr(f, AT_CAR_ROAD_FRAME, n)
    if np.all(np.isnan(at_car)) and AT_CAR_GT in f:
        at_car = _arr(f, AT_CAR_GT, n)
    psi = _arr(f, HEADING_ERR, n, 0.0)
    ld = _arr(f, GT_LOOKAHEAD, n, GT_LOOKAHEAD_DEFAULT_M)
    ld = np.where(np.isfinite(ld) & (ld > 0), ld, GT_LOOKAHEAD_DEFAULT_M)
    kappa = _arr(f, KAPPA_MPC, n, 0.0)
    geometry_pred = at_car + ld * np.sin(np.nan_to_num(psi)) - 0.5 * ld ** 2 * np.nan_to_num(kappa)
    residual = np.where(src == "lookahead_gt", cam - geometry_pred, np.nan)
    gap = np.where(fired, cam - if_e, np.nan)
    regime = _arr(f, REGIME, n, -1.0)
    lmpc = np.nan_to_num(regime, nan=-1.0).astype(int) == LINEAR_MPC_CODE
    kmap = _arr(f, KAPPA_MAP_ABS, n, 0.0)
    arc = np.nan_to_num(kmap) >= ARC_KAPPA_MIN
    preview = _arr(f, PREVIEW_LD, n)
    return {"n_frames": n, "present": bool(present), "camera_e_lat": cam, "camera_source": src, "interframe_e_lat": if_e,
            "interframe_fired": fired, "interframe_count": np.nan_to_num(count), "at_car": at_car, "heading_rad": psi,
            "ld_m": ld, "kappa_mpc": kappa, "geometry_pred": geometry_pred, "identity_residual": residual, "gap": gap,
            "lmpc_mask": lmpc, "arc_mask": arc, "preview_ld": preview, "arms": reference_arms(f),
            "unity_time": _arr(f, UNITY_TIME, n), "speed": _arr(f, SPEED, n)}


def arc_stretches(refs: Dict[str, Any]) -> List[Dict[str, int]]:
    """Contiguous LMPC arc stretches (|κ_map| ≥ ARC_KAPPA_MIN) longer than MIN_ARC_STRETCH_S, trimmed by STRETCH_TRIM_S each end."""
    m = refs["lmpc_mask"] & refs["arc_mask"]
    t = refs["unity_time"]
    idx = np.where(m)[0]
    if idx.size == 0 or not np.all(np.isfinite(t)):
        return []
    splits = np.where(np.diff(idx) > 5)[0]
    out = []
    for seg in np.split(idx, splits + 1):
        if seg.size < 2 or t[seg[-1]] - t[seg[0]] < MIN_ARC_STRETCH_S:
            continue
        keep = seg[(t[seg] >= t[seg[0]] + STRETCH_TRIM_S) & (t[seg] <= t[seg[-1]] - STRETCH_TRIM_S)]
        if keep.size >= 10:
            out.append({"frame_start": int(keep[0]), "frame_end": int(keep[-1])})
    return out


def hold_model_w_cam(refs: Dict[str, Any], start: int, end: int) -> float:
    """Count model of the camera command's hold fraction over [start, end]: with k inter-frame sends in a cycle of length T the
    camera command holds T/(k+1); cycles are weighted by their length. Labelled an ESTIMATE — the real hold depends on where the
    state packet lands inside the cycle (phase-locked under the regular 50 ms cadence), which the recording does not time-resolve."""
    t = refs["unity_time"][start:end + 1]
    k = refs["interframe_count"][start:end + 1]
    if len(t) < 3 or not np.all(np.isfinite(t)):
        return float("nan")
    T = np.diff(t)
    kk = k[1:]
    if T.sum() <= 0:
        return float("nan")
    return float(np.sum(T / (kk + 1.0)) / np.sum(T))


def stretch_summary(refs: Dict[str, Any], start: int, end: int) -> Dict[str, Any]:
    """Means over [start, end]: both references, their gap, the at-car offset, the implied and modelled camera hold fractions."""
    sl = slice(start, end + 1)
    cam = refs["camera_e_lat"][sl]; ife = refs["interframe_e_lat"][sl]; car = refs["at_car"][sl]
    fired = refs["interframe_fired"][sl]
    gap = float(np.nanmean(refs["gap"][sl])) if fired.any() else float("nan")
    cam_m = float(np.nanmean(cam)); car_m = float(np.nanmean(car))
    implied = float(-car_m / gap) if np.isfinite(gap) and abs(gap) > 1e-3 else float("nan")
    w_model = hold_model_w_cam(refs, start, end)
    pred = float(-w_model * gap) if np.isfinite(gap) and np.isfinite(w_model) else float("nan")
    src = refs["camera_source"][sl]
    src_main = str(max(set(src.tolist()), key=src.tolist().count)) if len(src) else ""
    return {"frame_start": int(start), "frame_end": int(end), "n": int(end - start + 1),
            "t0_s": float(refs["unity_time"][start] - refs["unity_time"][0]) if np.isfinite(refs["unity_time"][0]) else float("nan"),
            "t1_s": float(refs["unity_time"][end] - refs["unity_time"][0]) if np.isfinite(refs["unity_time"][0]) else float("nan"),
            "kappa_mpc": float(np.nanmean(refs["kappa_mpc"][sl])), "speed_mps": float(np.nanmean(refs["speed"][sl])),
            "camera_source": src_main, "camera_e_lat_mean": cam_m,
            "interframe_e_lat_mean": float(np.nanmean(ife)) if fired.any() else float("nan"),
            "at_car_mean": car_m, "gap_mean": gap, "interframe_fired_frac": float(fired.mean()),
            "implied_w_cam": implied, "model_w_cam": w_model, "predicted_offset_model": pred,
            "geometry_gap_pred": float(np.nanmean(-0.5 * refs["ld_m"][sl] ** 2 * refs["kappa_mpc"][sl]
                                                   + refs["ld_m"][sl] * np.sin(np.nan_to_num(refs["heading_rad"][sl])))),
            "preview_ld_m": float(np.nanmean(refs["preview_ld"][sl])) if np.isfinite(refs["preview_ld"][sl]).any() else float("nan")}


def writer_gap_report(f: h5py.File) -> Dict[str, Any]:
    """Run-level summary for lint / triage / analyze.

    Keys: present, arms, n_lmpc, n_lmpc_arc, interframe_fired_frac (LMPC frames), camera_source_main, arc_gap_mean (camera −
    inter-frame on LMPC arc frames where the inter-frame writer fired; NaN when it never fired), identity_residual_std (lookahead_gt
    frames), stretches (list of stretch_summary), verdict in {'absent', 'no_lmpc', 'no_interframe', 'no_arc_frames', 'one_reference',
    'two_references'}.
    """
    refs = writer_references(f)
    if not refs["present"]:
        return {"present": False, "verdict": "absent", "arms": refs["arms"], "stretches": [], "arc_gap_mean": float("nan")}
    lm = refs["lmpc_mask"]
    arc = lm & refs["arc_mask"]
    fired = refs["interframe_fired"]
    gap_frames = arc & fired
    arc_gap = float(np.nanmean(refs["gap"][gap_frames])) if gap_frames.any() else float("nan")
    res = refs["identity_residual"][lm]
    res_std = float(np.nanstd(res)) if np.isfinite(res).any() else float("nan")
    src = refs["camera_source"][lm]
    src_main = str(max(set(src.tolist()), key=src.tolist().count)) if src.size else ""
    stretches = [stretch_summary(refs, s["frame_start"], s["frame_end"]) for s in arc_stretches(refs)]
    if not lm.any():
        verdict = "no_lmpc"
    elif not (lm & fired).any():
        verdict = "no_interframe"
    elif not gap_frames.any():
        verdict = "no_arc_frames"
    elif np.isfinite(arc_gap) and abs(arc_gap) > GAP_WARN_M:
        verdict = "two_references"
    else:
        verdict = "one_reference"
    return {"present": True, "arms": refs["arms"], "n_lmpc": int(lm.sum()), "n_lmpc_arc": int(arc.sum()),
            "interframe_fired_frac": float(fired[lm].mean()) if lm.any() else float("nan"),
            "camera_source_main": src_main, "arc_gap_mean": arc_gap, "identity_residual_std": res_std,
            "stretches": stretches, "verdict": verdict,
            "preview_ld_m": float(np.nanmean(refs["preview_ld"][lm])) if lm.any() and np.isfinite(refs["preview_ld"][lm]).any() else float("nan")}


def stretch_gap_label(refs_or_report: Dict[str, Any], start: int, end: int) -> str:
    """`ref_gap=+0.157` style token for analyze §3 stretch lines (empty when the inter-frame writer never fired in the stretch)."""
    refs = refs_or_report if "camera_e_lat" in refs_or_report else None
    if refs is None:
        return ""
    s = stretch_summary(refs, start, end)
    if not np.isfinite(s["gap_mean"]):
        return ""
    return f"ref_gap={s['gap_mean']:+.3f}"


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="LMPC writer references (camera vs inter-frame) per arc stretch")
    ap.add_argument("recordings", nargs="+")
    a = ap.parse_args(argv)
    for p in a.recordings:
        with h5py.File(p, "r") as f:
            r = writer_gap_report(f)
        arms = r["arms"]
        print(f"{p}: {r['verdict']}  camera={r.get('camera_source_main', '')} mode={arms['reference_mode']} la_cost={arms['lookahead_cost']}"
              f"({arms['lookahead_cost_source']}) interframe={'on' if arms['interframe_enabled'] else 'OFF'}  "
              f"arc gap {r['arc_gap_mean']:+.3f} m  identity residual std {r.get('identity_residual_std', float('nan')):.3f}")
        for s in r["stretches"]:
            print(f"   {s['t0_s']:5.1f}–{s['t1_s']:5.1f} s κ_mpc {s['kappa_mpc']:+.4f} v {s['speed_mps']:4.1f}  cam {s['camera_e_lat_mean']:+.3f} "
                  f"if {s['interframe_e_lat_mean']:+.3f} gap {s['gap_mean']:+.3f} (geom {s['geometry_gap_pred']:+.3f})  at-car {s['at_car_mean']:+.3f}  "
                  f"w_cam implied {s['implied_w_cam']:.2f} / count-model {s['model_w_cam']:.2f} → pred {s['predicted_offset_model']:+.3f}  "
                  f"if-fired {s['interframe_fired_frac']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
