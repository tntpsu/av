"""LMPC command chain and plant gain per arc (T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2, 2026-11-10).

Traces the steering command in ONE unit system — normalised to the speed-dependent maximum steer angle that BOTH the QP
(`MPCSolver._max_steer_at_speed`, the Unity Lerp 30° → 16° over 0–12 m/s) and Unity (`maxSteerAtSpeedDeg`) use:

    QP output (control/mpc_steering_normalized)  ──×scale──►  sent (control/steering, control/interframe_steering_sent)
    ──► Unity input (vehicle/steering_input)  ──×δmax(v)──►  desired° (vehicle/desired_steer_angle)  ──plant──►  wheel°

On every LMPC arc of the 2026-11-10 one-reference recordings the chain read: QP −0.162 → sent −0.113 (×0.70 =
`control.lateral.max_steering`, applied to both writers) → Unity −0.1005 → wheel 2.03° at δmax 19.8°, and the wheel the arc
needs gives the plant's steer-to-yaw wheelbase L_eff = tan(wheel)/κ = 3.54–3.67 m against the model's 2.5 m (÷ 0.78 gain
ratio = 3.21). The 0.78 "actuator gain ratio" was that 0.70 × the plant's 1.02–1.07 DC gain. This module computes, per arc
stretch: the implied L_eff, the interface ratio (Unity input ÷ QP output), the writers' command ratio (inter-frame ÷ camera),
the plant DC gain (wheel ÷ desired) and the heading bias — for lint `lmpc_command_interface`, analyze §26, PhilViz and the
real-tier tests. Every consumer reads this helper.
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np

from tools.lmpc_dispatch import KAPPA_MAP_ABS, LINEAR_MPC_CODE, REGIME, SNAPSHOT, SPEED
from tools.lmpc_writers import INTERFRAME_COUNT, INTERFRAME_STEERING, UNITY_TIME, arc_stretches, writer_references

QP_OUTPUT = "control/mpc_steering_normalized"      # recorded since 2026-11-10 (the camera writer's QP output before the interface)
COMMAND_SCALE = "control/mpc_command_scale"        # recorded since 2026-11-10 (0.7 legacy / 1.0 speed_map)
CAMERA_SENT = "control/steering"                   # the camera writer's final command (Unity-norm)
UNITY_INPUT = "vehicle/steering_input"
UNITY_MAX_DEG = "vehicle/max_steer_angle_deg_at_speed"
DESIRED_DEG = "vehicle/desired_steer_angle"
WHEEL_DEG = "vehicle/wheel_steer_angle_actual"
HEADING = "control/mpc_e_heading"
POSITION = "vehicle/position"                      # world (x, y, z); the travel direction is its central difference (course from positions)
CAR_HEADING = "vehicle/car_heading_deg"            # Unity body heading, deg
ROAD_HEADING = "vehicle/road_heading_deg"          # Unity road tangent at the car's station, deg
COURSE_DELTA = "vehicle/course_delta_deg"          # recorded since 2026-11-10 evening: course − road, deg, + right (NaN = pre-rebuild player)
BODY_SLIP = "vehicle/body_slip_deg"                # recorded since 2026-11-10 evening: body − course, deg, + right
MODEL_LEFF = "control/mpc_leff_value"

INTERFACE_BAND = (0.95, 1.05)     # camera sent ÷ QP output — one unit system means 1.0 (legacy: 0.70 = control.lateral.max_steering)
LEFF_BAND = (0.90, 1.10)          # implied plant L_eff ÷ model L_eff
WRITER_BAND = (0.95, 1.05)        # inter-frame command ÷ camera command at the same state
HEADING_SLIP_BAND_DEG = 0.10      # |ψ fed to the QP − (course − road)| on a steady arc; the kinematic model's ψ is the course (body slip is 0.06–0.39° on the 11-10 arcs)
WRITER_ABS_MIN = 0.005            # a ratio outside the band only counts when the commands differ by at least this (sweeping's 0.042 vs 0.044 is noise)


def _snapshot(f: h5py.File) -> Dict[str, Any]:
    if SNAPSHOT not in f:
        return {}
    try:
        raw = f[SNAPSHOT][0]
        return json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
    except Exception:
        return {}


def model_arms(f_or_cfg) -> Dict[str, Any]:
    """{output_units, max_steering, plant_gain_model, plant_leff_m, wheelbase_m, actuator_gain_ratio, model_leff_m} from a snapshot / cfg."""
    cfg = f_or_cfg if isinstance(f_or_cfg, dict) else _snapshot(f_or_cfg)
    m = (cfg.get("trajectory") or {}).get("mpc") or {}
    lat = (cfg.get("control") or {}).get("lateral") or {}
    units = str(m.get("mpc_output_units", "normalized_legacy"))
    mode = str(m.get("mpc_plant_gain_model", "kinematic"))
    L = float(m.get("mpc_wheelbase_m", 2.5) or 2.5)
    leff_cfg = float(m.get("mpc_plant_leff_m", 0.0) or 0.0)
    g = float(m.get("mpc_actuator_gain_ratio", 1.0) or 1.0)
    act = bool(m.get("mpc_actuator_model_enabled", False))
    # the model's steady steer-to-yaw gain: L_eff ÷ g (the actuator row scales the command by g before the heading row)
    model_leff = (leff_cfg if (mode == "measured_leff" and leff_cfg > 0) else L)
    model_dc_leff = model_leff / (g if (act and g > 0) else 1.0)
    return {"output_units": units, "max_steering": float(lat.get("max_steering", 0.7) or 0.7), "plant_gain_model": mode,
            "heading_error_source": str(m.get("mpc_heading_error_source", "body")),
"heading_slip_steady_model": str(m.get("mpc_heading_slip_steady_model", "none") or "none"),
            "heading_slip_curvature_source": str(m.get("mpc_heading_slip_curvature_source", "road_gt") or "road_gt"),   # 2026-11-13: road_gt | reference (road + lane-change path)
            "heading_slip_steady_a_m": m.get("mpc_heading_slip_steady_a_m"), "heading_slip_steady_b_s2": m.get("mpc_heading_slip_steady_b_s2"),   # 2026-11-13: the identified pair (1.714 / 0.02239; 1.647 / 0.02034 = 11-11)
            "heading_lead_filter_tau_s": m.get("mpc_heading_lead_filter_tau_s"), "heading_lead_source": m.get("mpc_heading_lead_source"), "heading_lead_reference": m.get("mpc_heading_lead_reference"),   # stage 1c: path_extrapolated | at_car
            "map_odometer_correction": (cfg.get("trajectory") or {}).get("map_odometer_lane_offset_correction"),   # 2026-11-13 T-MAP-ODOMETER-LEADS-GT: True = centreline station ds/(1 + κ·e); None/False = legacy   # 2026-11-13 PM: course_yaw_lead
            "plant_leff_m": leff_cfg, "wheelbase_m": L, "actuator_gain_ratio": g, "actuator_model_enabled": act,
            "model_leff_m": model_leff, "model_dc_leff_m": model_dc_leff,
            "expected_interface": 1.0 if units == "speed_map" else float(lat.get("max_steering", 0.7) or 0.7)}


def _arr(f: h5py.File, key: str, n: int) -> np.ndarray:
    if key not in f:
        return np.full(n, np.nan)
    a = np.asarray(f[key][:], dtype=float)
    if len(a) != n:
        out = np.full(n, np.nan); out[: min(n, len(a))] = a[:n]; return out
    return a


def heading_vs_course(f: h5py.File, n: int, half_window: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """(travel − road, body − travel) in degrees per frame; the travel direction is the central difference of the world position
    over ±half_window frames (≈ ±0.14 s). On a steady arc the travel direction IS the course: the kinematic heading error is
    atan(ė/v) = 0 there, so travel − road reads the GT road tangent's own bias (−0.002° on the 11-10 arcs after the centred tangent)
    and body − travel the car's sideslip (T-GT-HEADING-IS-BODY-NOT-COURSE, 2026-11-10)."""
    nan = np.full(n, np.nan)
    if POSITION not in f or CAR_HEADING not in f or ROAD_HEADING not in f:
        return nan, nan
    pos = np.asarray(f[POSITION][:], dtype=float)
    if pos.ndim != 2 or pos.shape[0] != n or pos.shape[1] < 3:
        return nan, nan
    car = _arr(f, CAR_HEADING, n); road = _arr(f, ROAD_HEADING, n)
    h = max(1, int(half_window))
    travel = np.full(n, np.nan)
    dx = pos[2 * h:, 0] - pos[:-2 * h, 0]; dz = pos[2 * h:, 2] - pos[:-2 * h, 2]
    moving = (dx * dx + dz * dz) > 0.01
    tr = np.degrees(np.arctan2(dx, dz))
    travel[h:n - h] = np.where(moving, tr, np.nan)

    def _wrap(a: np.ndarray) -> np.ndarray:
        return (a + 180.0) % 360.0 - 180.0
    return _wrap(travel - road), _wrap(car - travel)


HEADING_STATE = "control/mpc_heading_state_rad"       # recorded since 2026-11-11 PM: the helper's output BOTH writers were driven on (NaN = older file)
BODY_HEADING_DEG = "vehicle/heading_delta_deg"
ARC_EXIT_STATE_ERROR_WARN_DEG = 1.0                   # |heading state − body| over the 3 s after a κ step-down onto a straight (legacy filter: hairpin 2.8°)
ARC_EXIT_STEP_KAPPA = 0.01
ARC_EXIT_WINDOW_S = 3.0


def arc_exit_state_errors(f: h5py.File) -> Dict[str, Any]:
    """Heading-state error after each tight-arc exit (T-LMPC-HEADING-SLIP-MEMORY-AT-ARC-EXIT, 2026-11-11): mean |state − body| over the
    3 s after a map-κ step-down > 0.01 that lands on a straight (κ < 0.005) — the ideal state there is the body heading (no slip). The state
    is `control/mpc_heading_state_rad` when recorded, else the implied −`control/mpc_e_heading` (the QP's sign). Legacy filter: hairpin 2.84°
    (a 3 s memory of the arc's +5° slip); the κ-scheduled steady model 0.44°."""
    out = {"present": False, "exits": [], "truncated_exits": [], "max_error_deg": float("nan"), "verdict": "absent", "state_source": "none"}
    if "vehicle/unity_time" not in f or KAPPA_MAP_ABS not in f or BODY_HEADING_DEG not in f:
        return out
    ut = np.asarray(f["vehicle/unity_time"][:], dtype=float); t = ut - ut[0]; n = len(t)
    k = np.nan_to_num(np.asarray(f[KAPPA_MAP_ABS][:n], dtype=float)); body = np.radians(np.asarray(f[BODY_HEADING_DEG][:n], dtype=float))
    state = None
    if HEADING_STATE in f:
        st = np.asarray(f[HEADING_STATE][:n], dtype=float)
        if np.isfinite(st).mean() > 0.5:
            state, out["state_source"] = st, "recorded"
    if state is None and HEADING in f:
        state, out["state_source"] = -np.asarray(f[HEADING][:n], dtype=float), "implied_from_mpc_e_heading"
    if state is None:
        return out
    regime = np.asarray(f["control/regime"][:n], dtype=float) if "control/regime" in f else None
    out["present"] = True
    for i in np.where(np.r_[False, (k[:-1] - k[1:]) > ARC_EXIT_STEP_KAPPA])[0]:
        if k[i] >= 0.005:
            continue
        m = (t >= t[i]) & (t <= t[i] + ARC_EXIT_WINDOW_S)
        if regime is not None and not np.any(regime[m] == 1):
            continue                      # the LMPC never drove this exit — its heading state is not in the loop there
        err = np.degrees(np.abs(state[m] - body[m]))
        rec = {"t0_s": float(t[i]), "frame_start": int(i), "frame_end": int(np.where(m)[0][-1]),
               "error_deg": float(np.mean(err)), "max_error_deg": float(np.max(err))}
        if t[-1] < t[i] + ARC_EXIT_WINDOW_S:
            # The run ended inside the window: the mean of the transient's first part is not the 3 s mean the bar was set on — listed, not
            # judged (T-LINT-ARC-EXIT-WINDOW-TRUNCATED, 2026-11-23: hairpin's 59.2 s exit of a 60 s run read 1.66–1.86° over 0.8 s where the
            # same runs' full-window exit reads 0.75–0.83°, and whether it was counted at all turned on a few frames).
            rec["window_s"] = float(t[-1] - t[i]); out["truncated_exits"].append(rec)
            continue
        out["exits"].append(rec)
    if out["exits"]:
        out["max_error_deg"] = float(max(e["error_deg"] for e in out["exits"]))
        out["verdict"] = "memory" if out["max_error_deg"] > ARC_EXIT_STATE_ERROR_WARN_DEG else "ok"
    else:
        out["verdict"] = "no_lmpc_arc_exits"
    return out


def stretch_slip_label(report_or_f, start: int, end: int) -> str:
    """`slip=+0.39°` for the arc stretch covering [start, end] (body − travel), empty elsewhere — analyze §3's stretch token."""
    rep = report_or_f if isinstance(report_or_f, dict) else arc_plant_gain(report_or_f)
    for s in rep.get("stretches", []):
        if s["frame_start"] <= start and end <= s["frame_end"] and np.isfinite(s.get("body_slip_deg", float("nan"))):
            return f"slip={s['body_slip_deg']:+.2f}°"
    return ""


def _heading_lead_conflicts(f) -> int:
    """Total pre-steer conflict frames of the course lead (lint `lmpc_heading_lead`, stage 1c); 0 when not on the course_yaw_lead arm."""
    try:
        try:
            from tools.debug_visualizer.backend.invariant_lint import heading_lead_analysis as _hla
        except ImportError:  # pragma: no cover
            import sys as _sys, pathlib as _pl
            _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1] / "tools" / "debug_visualizer"))
            from backend.invariant_lint import heading_lead_analysis as _hla  # type: ignore
        return int(_hla(f).get("conflict_frames", 0) or 0)
    except Exception:  # pragma: no cover
        return 0


def arc_plant_gain(f: h5py.File) -> Dict[str, Any]:
    """Per LMPC arc stretch: κ, v, wheel°, δmax°, Unity input, camera / inter-frame sent, QP output, implied L_eff, ratios."""
    refs = writer_references(f)
    n = refs["n_frames"]
    arms = model_arms(f)
    if n == 0 or SPEED not in f:
        return {"present": False, "arms": arms, "stretches": [], "verdict": "absent"}
    k = np.nan_to_num(_arr(f, KAPPA_MAP_ABS, n))
    kq = np.nan_to_num(refs["kappa_mpc"])
    v = _arr(f, SPEED, n); wheel = _arr(f, WHEEL_DEG, n); mx = _arr(f, UNITY_MAX_DEG, n); des = _arr(f, DESIRED_DEG, n)
    inp = _arr(f, UNITY_INPUT, n); cam = _arr(f, CAMERA_SENT, n); ifs = _arr(f, INTERFRAME_STEERING, n); qp = _arr(f, QP_OUTPUT, n)
    psi = _arr(f, HEADING, n); scale_rec = _arr(f, COMMAND_SCALE, n)
    travel_minus_road, body_minus_travel = heading_vs_course(f, n)
    course_rec = _arr(f, COURSE_DELTA, n)
    fired = refs["interframe_fired"]
    qp_source = "recorded" if np.isfinite(qp).any() else "reconstructed"
    if qp_source == "reconstructed":
        qp = cam / (arms["expected_interface"] if arms["expected_interface"] > 0 else 1.0)
    out = []
    for s in arc_stretches(refs):
        a, b = s["frame_start"], s["frame_end"]; sl = slice(a, b + 1)
        kk = float(np.nanmean(k[sl])); w_deg = float(np.nanmean(np.abs(wheel[sl]))); d_deg = float(np.nanmean(np.abs(des[sl])))
        leff = float(math.tan(math.radians(w_deg)) / kk) if kk > 1e-4 and np.isfinite(w_deg) else float("nan")
        cam_m = float(np.nanmean(cam[sl])); inp_m = float(np.nanmean(inp[sl])); qp_m = float(np.nanmean(qp[sl]))
        if_m = float(np.nanmean(ifs[sl][fired[sl]])) if (fired[sl] & np.isfinite(ifs[sl])).any() else float("nan")
        # the interface ratio: the camera writer's SENT command ÷ its QP output (the code's own scale — 0.70 legacy, 1.0 speed_map);
        # `vehicle/steering_input` at a camera frame is whatever Unity held at the state sample (often the previous inter-frame
        # command), so it measures the hold mix, not the interface — reported separately as unity_over_camera.
        ok = np.isfinite(cam[sl]) & np.isfinite(qp[sl]) & (np.abs(qp[sl]) > 0.02)
        interface = float(np.nanmedian(cam[sl][ok] / qp[sl][ok])) if ok.sum() >= 5 else float("nan")
        unity_over_camera = (inp_m / cam_m) if abs(cam_m) > 1e-3 else float("nan")
        both = fired[sl] & np.isfinite(ifs[sl]) & (np.abs(cam[sl]) > 0.02)
        writer_ratio = float(np.nanmedian(ifs[sl][both] / cam[sl][both])) if both.sum() >= 5 else float("nan")
        out.append({"frame_start": int(a), "frame_end": int(b),
                    "t0_s": float(refs["unity_time"][a] - refs["unity_time"][0]), "t1_s": float(refs["unity_time"][b] - refs["unity_time"][0]),
                    "kappa_map": kk, "kappa_mpc": float(np.nanmean(kq[sl])), "speed_mps": float(np.nanmean(v[sl])),
                    "wheel_deg": w_deg, "desired_deg": d_deg, "max_steer_deg": float(np.nanmean(mx[sl])),
                    "plant_dc_gain": (w_deg / d_deg) if d_deg > 0.05 else float("nan"),
                    "implied_leff_m": leff, "model_leff_m": arms["model_leff_m"], "model_dc_leff_m": arms["model_dc_leff_m"],
                    "leff_ratio": (leff / arms["model_dc_leff_m"]) if np.isfinite(leff) and arms["model_dc_leff_m"] > 0 else float("nan"),
                    "qp_output_mean": qp_m, "qp_source": qp_source, "camera_sent_mean": cam_m, "interframe_sent_mean": if_m,
                    "unity_input_mean": inp_m, "interface_ratio": interface, "expected_interface": arms["expected_interface"],
                    "unity_over_camera": unity_over_camera,
                    "writer_cmd_ratio": writer_ratio, "heading_bias_deg": float(math.degrees(np.nanmean(psi[sl]))) if np.isfinite(psi[sl]).any() else float("nan"),
                    "travel_minus_road_deg": float(np.nanmean(travel_minus_road[sl])) if np.isfinite(travel_minus_road[sl]).any() else float("nan"),
                    "body_slip_deg": float(np.nanmean(body_minus_travel[sl])) if np.isfinite(body_minus_travel[sl]).any() else float("nan"),
                    "course_delta_recorded_deg": float(np.nanmean(course_rec[sl])) if np.isfinite(course_rec[sl]).any() else float("nan"),
                    "at_car_mean": float(np.nanmean(refs["at_car"][sl])), "command_scale_recorded": float(np.nanmean(scale_rec[sl])) if np.isfinite(scale_rec[sl]).any() else float("nan")})
    for s_ in out:
        s_["qp_heading_minus_course_deg"] = (s_["heading_bias_deg"] - s_["travel_minus_road_deg"]
                                             if np.isfinite(s_["heading_bias_deg"]) and np.isfinite(s_["travel_minus_road_deg"]) else float("nan"))
    if not out:
        verdict = "no_arc_frames"
        heading_verdict = "no_arc_frames"
    else:
        hq = np.nanmedian([abs(s_["qp_heading_minus_course_deg"]) for s_ in out])
        heading_verdict = ("unmeasured" if not np.isfinite(hq) else
                           "qp_heading_is_course" if hq <= HEADING_SLIP_BAND_DEG else "qp_heading_carries_body_slip")
        bad = []
        itf = np.nanmedian([s["interface_ratio"] for s in out]); lr = np.nanmedian([s["leff_ratio"] for s in out]); wr = np.nanmedian([s["writer_cmd_ratio"] for s in out])
        if np.isfinite(itf) and not (INTERFACE_BAND[0] <= itf <= INTERFACE_BAND[1]):
            bad.append("interface")
        if np.isfinite(lr) and not (LEFF_BAND[0] <= lr <= LEFF_BAND[1]):
            bad.append("plant_leff")
        wd = np.nanmedian([abs(s["interframe_sent_mean"] - s["camera_sent_mean"]) for s in out])
        if np.isfinite(wr) and not (WRITER_BAND[0] <= wr <= WRITER_BAND[1]) and np.isfinite(wd) and wd >= WRITER_ABS_MIN:
            bad.append("writer_split")
        verdict = "model_matches_plant" if not bad else "mismatch:" + "+".join(bad)
    exits = arc_exit_state_errors(f)
    return {"present": True, "arms": arms, "stretches": out, "verdict": verdict, "qp_source": qp_source,
            "heading_verdict": heading_verdict, "heading_source": arms["heading_error_source"],
            "gt_curvature_horizontal": (int(np.nanmax(f["vehicle/path_curvature_horizontal_projection"][:].astype(float))) if "vehicle/path_curvature_horizontal_projection" in f and len(f["vehicle/path_curvature_horizontal_projection"]) else 0),   # 2026-11-13: 1 = plan-view GT κ (rebuilt player); 0 = legacy 3-D formula
            "heading_lead_p95_deg": (float(np.degrees(np.nanpercentile(np.abs(f["control/mpc_heading_lead_term_rad"][:].astype(float)), 95))) if "control/mpc_heading_lead_term_rad" in f and np.isfinite(f["control/mpc_heading_lead_term_rad"][:].astype(float)).any() else float("nan")),   # 2026-11-13 PM
            "heading_lead_presteer_conflict_frames": _heading_lead_conflicts(f),   # 2026-11-13 evening (stage 1c): frames where the lead opposed the upcoming turn before a κ step
            "arc_exit_verdict": exits["verdict"], "arc_exit_max_deg": exits["max_error_deg"], "arc_exits": exits["exits"], "arc_exits_truncated": exits["truncated_exits"], "arc_exit_state_source": exits["state_source"],
            "body_slip_deg": float(np.nanmedian([s_["body_slip_deg"] for s_ in out])) if out else float("nan"),
            "qp_heading_minus_course_deg": float(np.nanmedian([s_["qp_heading_minus_course_deg"] for s_ in out])) if out else float("nan"),
            "interface_ratio": float(np.nanmedian([s["interface_ratio"] for s in out])) if out else float("nan"),
            "leff_ratio": float(np.nanmedian([s["leff_ratio"] for s in out])) if out else float("nan"),
            "implied_leff_m": float(np.nanmedian([s["implied_leff_m"] for s in out])) if out else float("nan"),
            "writer_cmd_ratio": float(np.nanmedian([s["writer_cmd_ratio"] for s in out])) if out else float("nan"),
            "plant_dc_gain": float(np.nanmedian([s["plant_dc_gain"] for s in out])) if out else float("nan")}


def stretch_leff_label(report_or_f, start: int, end: int) -> str:
    """`leff=3.54` token for analyze §3 arc stretch lines (empty off arcs)."""
    rep = report_or_f if isinstance(report_or_f, dict) else arc_plant_gain(report_or_f)
    for s in rep.get("stretches", []):
        if s["frame_start"] <= start <= s["frame_end"] or start <= s["frame_start"] <= end:
            return f"leff={s['implied_leff_m']:.2f}" if np.isfinite(s["implied_leff_m"]) else ""
    return ""


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="LMPC command chain + plant steer-to-yaw gain per arc")
    ap.add_argument("recordings", nargs="+")
    a = ap.parse_args(argv)
    for p in a.recordings:
        with h5py.File(p, "r") as f:
            r = arc_plant_gain(f)
        m = r["arms"]
        print(f"{p}: {r['verdict']}  units={m['output_units']} (expected interface {m['expected_interface']:.2f}) model {m['plant_gain_model']} "
              f"L {m['model_leff_m']:.2f} g {m['actuator_gain_ratio']:.2f} → DC L_eff {m['model_dc_leff_m']:.2f} | implied L_eff {r.get('implied_leff_m', float('nan')):.2f} "
              f"interface {r.get('interface_ratio', float('nan')):.3f} writers {r.get('writer_cmd_ratio', float('nan')):.3f} plant DC {r.get('plant_dc_gain', float('nan')):.3f} [{r.get('qp_source','')}]")
        for s in r["stretches"]:
            print(f"   {s['t0_s']:5.1f}–{s['t1_s']:5.1f}s κ {s['kappa_map']:.4f} v {s['speed_mps']:4.1f}: wheel {s['wheel_deg']:.2f}° / δmax {s['max_steer_deg']:.1f}° → L_eff {s['implied_leff_m']:.2f} "
                  f"(model DC {s['model_dc_leff_m']:.2f}, ratio {s['leff_ratio']:.2f})  QP {s['qp_output_mean']:+.4f} cam {s['camera_sent_mean']:+.4f} if {s['interframe_sent_mean']:+.4f} "
                  f"Unity {s['unity_input_mean']:+.4f}  interface {s['interface_ratio']:.3f} (Unity/cam {s['unity_over_camera']:.2f})  writers {s['writer_cmd_ratio']:.3f}  "
                  f"ψ_qp {s['heading_bias_deg']:+.2f}°  course−road {s['travel_minus_road_deg']:+.3f}°  body slip {s['body_slip_deg']:+.2f}°  at-car {s['at_car_mean']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
