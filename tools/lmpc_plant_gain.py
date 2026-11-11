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
from typing import Any, Dict, List, Optional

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
MODEL_LEFF = "control/mpc_leff_value"

INTERFACE_BAND = (0.95, 1.05)     # camera sent ÷ QP output — one unit system means 1.0 (legacy: 0.70 = control.lateral.max_steering)
LEFF_BAND = (0.90, 1.10)          # implied plant L_eff ÷ model L_eff
WRITER_BAND = (0.95, 1.05)        # inter-frame command ÷ camera command at the same state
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
                    "at_car_mean": float(np.nanmean(refs["at_car"][sl])), "command_scale_recorded": float(np.nanmean(scale_rec[sl])) if np.isfinite(scale_rec[sl]).any() else float("nan")})
    if not out:
        verdict = "no_arc_frames"
    else:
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
    return {"present": True, "arms": arms, "stretches": out, "verdict": verdict, "qp_source": qp_source,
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
                  f"Unity {s['unity_input_mean']:+.4f}  interface {s['interface_ratio']:.3f} (Unity/cam {s['unity_over_camera']:.2f})  writers {s['writer_cmd_ratio']:.3f}  ψ {s['heading_bias_deg']:+.2f}°  at-car {s['at_car_mean']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
