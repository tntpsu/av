"""Steady-sideslip model identification and heading-state replay (T-LMPC-HEADING-SLIP-MEMORY-AT-ARC-EXIT, 2026-11-11).

The LMPC's heading state is body − w·(β_ss + LP(β − β_ss)) with β = body − course (Unity's `body_slip_deg`) and the steady sideslip in the
bicycle form β_ss = κ·(a − b·v²), κ the signed GT road curvature at the car (+left). `fit()` identifies a and b on the settled constant-κ
arcs of one or more recordings. The regression runs in y = β/κ = a − b·v² — the quantity the helper multiplies κ by — one equal-weight point per
arc (`space="ratio"`, 2026-11-13, T-LMPC-SLIP-MODEL-REFIT-HIGH-SPEED): 17 settled road arcs (ten 11-11 six-track + seven ACC-scenario arcs at
11.3–15.0 m/s) give a 1.714 m, b 0.02239 s², y rms 0.070 m, the 49-s 15.0 m/s arcs within 1 %. The 2026-11-11 identification regressed β itself
(`space="beta"`: lstsq weights each arc by κ², so the hairpin's two ±4–5° rows set both constants — a 1.647, b 0.02034, rms 0.22° in β but every
LMPC-driven arc under-predicted 12–28 % in the ratio). These are this player's constants, like mpc_plant_leff_m; re-identify after any tyre /
mass / stiffness change. Lane-change windows are VALIDATION data (κ_car/κ_path 1.26, β lags κ_path 0.2 s), never identification data. `replay()` runs the legacy filter
(LP of the whole slip) and the model on a recording and reports the heading-state error after every κ step-down (an arc exit, ideal = the
body heading on the straight) and on each settled arc (ideal = body − the measured mean slip).

    python3 tools/lmpc_heading_slip_model.py fit rec1.h5 rec2.h5 ...        # a, b, per-arc ratio residuals (--space beta = the 11-11 regression)
    python3 tools/lmpc_heading_slip_model.py replay rec.h5 [--a A --b B]   # exit / arc errors, legacy vs model
"""
from __future__ import annotations

import argparse
import sys
from typing import Dict, List, Sequence, Tuple

import h5py
import numpy as np

A_M_2026_11_11 = 1.647          # β-space regression on the ten 11-11 arcs (the record; kill-switch overlay exp_ab_heading_slip_2026_11_12.yaml)
B_S2_2026_11_11 = 0.02034
A_M_2026_11_13 = 1.714          # ratio-space regression on 17 settled road arcs 3.6–15.0 m/s (the base since 2026-11-13)
B_S2_2026_11_13 = 0.02239
A_M_DEFAULT, B_S2_DEFAULT = A_M_2026_11_13, B_S2_2026_11_13
TAU_S = 3.0
SETTLE_S = 1.5
MIN_ARC_S = 4.0
STEP_DOWN_KAPPA = 0.01
EXIT_WINDOW_S = 3.0

F_SLIP = "vehicle/body_slip_deg"
F_BODY = "vehicle/heading_delta_deg"
F_COURSE = "vehicle/course_delta_deg"
F_KAPPA_ABS = "control/curvature_map_abs"
F_KAPPA_GT = "ground_truth/path_curvature"
F_KAPPA_PATH = "control/lane_change_curvature_ref"     # 2026-11-13: the lane-change path's κ (+left), 0 when idle / absent before 2026-11-12


def _load(f: h5py.File) -> Dict[str, np.ndarray]:
    ut = np.asarray(f["vehicle/unity_time"][:], dtype=float)
    g = lambda k: np.asarray(f[k][:], dtype=float)
    return {"ut": ut, "t": ut - ut[0], "slip_deg": g(F_SLIP), "body": np.radians(g(F_BODY)), "course": np.radians(g(F_COURSE)),
            "yaw": -g("vehicle/angular_velocity")[:, 1] if "vehicle/angular_velocity" in f else None,     # r + left (Unity: negative y = left turn)
            "v": g("vehicle/speed"), "k_abs": g(F_KAPPA_ABS), "k_gt": g(F_KAPPA_GT),
            "k_path": g(F_KAPPA_PATH) if F_KAPPA_PATH in f else np.zeros(len(ut)),
            "ct": g("ground_truth/selected_lane_cross_track_road_frame_at_car") if "ground_truth/selected_lane_cross_track_road_frame_at_car" in f else None}


def settled_arcs(d: Dict[str, np.ndarray]) -> List[Tuple[int, int, np.ndarray]]:
    """(start, end, settled-frame mask) for each constant-κ stretch ≥ MIN_ARC_S with κ ≥ 0.002 and a steady slip (std < 1°)."""
    t, k = d["t"], d["k_abs"]; n = len(t); out = []; i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(k[j + 1] - k[i]) < 1e-4:
            j += 1
        if t[j] - t[i] >= MIN_ARC_S and k[i] >= 0.002:
            m = (t >= t[i] + SETTLE_S) & (t <= t[j] - SETTLE_S)
            if m.sum() > 5 and d["slip_deg"][m].std() < 1.0:
                out.append((i, j, m))
        i = j + 1
    return out


def fit(paths: Sequence[str], space: str = "ratio") -> Dict[str, object]:
    """Identify a, b of β_ss = κ·(a − b·v²) on the settled arcs of `paths`. `space="ratio"` (default since 2026-11-13) regresses y = β/κ on
    [1, −v²] — one equal-weight point per arc in the quantity the helper multiplies κ by; `space="beta"` regresses β on [κ, −κ·v²] (the
    2026-11-11 identification: each arc weighted by κ², the two hairpin rows dominate). Both residuals are reported either way."""
    rows = []
    for p in paths:
        with h5py.File(p, "r") as f:
            d = _load(f)
            for i, j, m in settled_arcs(d):
                k = float(np.sign(np.mean(d["k_gt"][m])) * d["k_abs"][i]); s_rad = float(np.radians(d["slip_deg"][m].mean()))
                rows.append({"file": p.split("/")[-1], "kappa_signed": k, "speed": float(d["v"][m].mean()), "slip_deg": float(np.degrees(s_rad)),
                             "y_m": s_rad / k, "settled_s": float(d["t"][j] - d["t"][i])})
    if len(rows) < 2:
        return {"a_m": float("nan"), "b_s2": float("nan"), "rms_deg": float("nan"), "rms_y_m": float("nan"), "space": space, "rows": rows}
    K = np.array([r["kappa_signed"] for r in rows]); V = np.array([r["speed"] for r in rows]); S = np.radians([r["slip_deg"] for r in rows]); Y = S / K
    if space == "beta":
        A = np.column_stack([K, -K * V ** 2]); coef, *_ = np.linalg.lstsq(A, S, rcond=None)
    else:
        A = np.column_stack([np.ones_like(V), -V ** 2]); coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    y_pred = coef[0] - coef[1] * V ** 2; pred = K * y_pred
    for r, pr, yp in zip(rows, pred, y_pred):
        r["predicted_deg"] = float(np.degrees(pr)); r["residual_deg"] = r["slip_deg"] - r["predicted_deg"]
        r["predicted_y_m"] = float(yp); r["ratio"] = float(r["y_m"] / yp) if abs(yp) > 1e-9 else float("nan")
    return {"a_m": float(coef[0]), "b_s2": float(coef[1]), "space": space,
            "rms_deg": float(np.degrees(np.sqrt(np.mean((S - pred) ** 2)))), "rms_y_m": float(np.sqrt(np.mean((Y - y_pred) ** 2))),
            "tangent_speed_mps": float(np.sqrt(coef[0] / coef[1])) if coef[0] > 0 and coef[1] > 0 else float("nan"), "rows": rows}


def heading_state(d: Dict[str, np.ndarray], a_m: float, b_s2: float, model: str, tau: float = TAU_S, kappa_source: str = "road_gt",
                  lead_tau_f: float = 0.10) -> Dict[str, np.ndarray]:
    """Replay the orchestrator helper's arithmetic frame by frame on Unity time. `kappa_source` (2026-11-13, T-LMPC-SLIP-MODEL-ON-REFERENCE-
    CURVATURE): `road_gt` schedules β_ss on the road's κ alone (legacy); `reference` on road + lane-change path — the curvature the car drives.
    `model="course_yaw_lead"` (stage 1b): the course error plus T(v)·LP(ψ̇), ψ̇ = r_IMU − v·κ_ref from `vehicle/angular_velocity` — what the new state
    would have fed the QP on this recording (needs `yaw` in d)."""
    ut, v = d["ut"], d["v"]; n = len(ut)
    beta = d["body"] - d["course"]
    x = np.clip((v - 1.0) / 2.0, 0.0, 1.0); w = x * x * (3.0 - 2.0 * x)
    k_sched = d["k_gt"] + (d.get("k_path", np.zeros(n)) if kappa_source == "reference" else 0.0)
    if model == "course_yaw_lead":
        from control.sideslip_plant import SideslipLead
        L = SideslipLead(); yaw = d.get("yaw")
        if yaw is None:
            yaw = np.zeros(n)
        psi_dot = -(yaw - v * (d["k_gt"] + d.get("k_path", np.zeros(n))))          # +right heading-error rate (yaw + left)
        lp = np.zeros(n); cur = psi_dot[0]; term = np.zeros(n)
        for i in range(n):
            if i > 0:
                dt = ut[i] - ut[i - 1]
                if dt > 2.0:
                    cur = psi_dot[i]
                elif dt > 0.0 and lead_tau_f > 0.0:
                    cur += (dt / (lead_tau_f + dt)) * (psi_dot[i] - cur)
            lp[i] = cur; term[i] = L.T(float(v[i])) * cur
        course_err = d["course"]
        return {"state": w * course_err + (1.0 - w) * d["body"] + term, "steady": np.zeros(n), "lp": np.zeros(n), "beta": beta, "lead_term": term}
    steady = k_sched * (a_m - b_s2 * v ** 2) if model == "kappa_scheduled" else np.zeros(n)
    dev = beta - steady
    lp = np.zeros(n); cur = dev[0]
    for i in range(1, n):
        dt = ut[i] - ut[i - 1]
        if dt > 2.0:
            cur = dev[i]
        elif dt > 0.0:
            cur += (dt / (tau + dt)) * (dev[i] - cur)
        lp[i] = cur
    return {"state": d["body"] - w * (lp + steady), "steady": steady, "lp": lp, "beta": beta}


def exit_errors(d: Dict[str, np.ndarray], state: np.ndarray) -> List[Dict[str, float]]:
    """Mean |state − body| (deg) over EXIT_WINDOW_S after each κ step-down > STEP_DOWN_KAPPA that lands on a straight (κ < 0.005)."""
    t, k = d["t"], d["k_abs"]; out = []
    for i in np.where(np.r_[False, (k[:-1] - k[1:]) > STEP_DOWN_KAPPA])[0]:
        if k[i] >= 0.005:
            continue
        m = (t >= t[i]) & (t <= t[i] + EXIT_WINDOW_S)
        out.append({"t0_s": float(t[i]), "frame": int(i), "error_deg": float(np.mean(np.abs(np.degrees(state[m] - d["body"][m])))),
                    "max_error_deg": float(np.max(np.abs(np.degrees(state[m] - d["body"][m]))))})
    return out


def lane_change_windows(d: Dict[str, np.ndarray]) -> List[Tuple[int, int]]:
    """Contiguous frame spans where the lane-change path's κ is non-zero (a manoeuvre's arcs)."""
    k = np.asarray(d.get("k_path", np.zeros(len(d["t"]))), dtype=float); active = np.abs(k) > 1e-6
    out = []; i = 0; n = len(k)
    while i < n:
        if active[i]:
            j = i
            while j + 1 < n and active[j + 1]:
                j += 1
            if j - i >= 10:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def path_arc_slip(d: Dict[str, np.ndarray], a_m: float = A_M_DEFAULT, b_s2: float = B_S2_DEFAULT) -> List[Dict[str, float]]:
    """Per lane-change window: the measured body slip against the bicycle model on the PATH's κ — the per-run fitted (a − b·v²) by regression
    of β on κ_path vs the model's, the ratio, and the heading-state residual |β − subtracted| p95 under `road_gt` and `reference`. VALIDATION
    data, not identification data: a change is a 4.7 s transient on which the car curves 1.26 × the path (κ_car/κ_path) and β lags κ_path by
    0.2 s, so the ratio reads 1.07–1.14 against the 2026-11-13 constants on the 06:xx gate (1.22–1.29 against the 11-11 pair, which under-read
    the settled 15 m/s road arcs by 12 % — T-LMPC-SLIP-MODEL-REFIT-HIGH-SPEED). `high_speed_residual` flags |ratio − 1| > 0.25."""
    out = []
    beta = d["body"] - d["course"]
    for i, j in lane_change_windows(d):
        sl = slice(i, j + 1); k = d["k_path"][sl]; b = beta[sl]; v = float(np.mean(d["v"][sl]))
        if np.std(k) < 1e-9:
            continue
        fitted = float(np.polyfit(k, b, 1)[0])                      # β ≈ fitted · κ_path  → fitted = (a − b·v²)_measured
        model = a_m - b_s2 * v * v
        row = {"t0_s": float(d["t"][i]), "t1_s": float(d["t"][j]), "speed_mps": v, "kappa_path_peak": float(np.max(np.abs(k))),
               "slip_p95_deg": float(np.degrees(np.percentile(np.abs(b), 95))), "fitted_a_minus_bv2_m": fitted, "model_a_minus_bv2_m": float(model),
               "ratio_measured_over_model": float(fitted / model) if abs(model) > 1e-9 else float("nan"), "corr_slip_kappa": float(np.corrcoef(b, k)[0, 1])}
        for src in ("road_gt", "reference"):
            hs = heading_state(d, a_m, b_s2, "kappa_scheduled", kappa_source=src)
            row[f"residual_p95_deg_{src}"] = float(np.degrees(np.percentile(np.abs(b[:] - hs["lp"][sl] - hs["steady"][sl]), 95)))
        row["high_speed_residual"] = bool(np.isfinite(row["ratio_measured_over_model"]) and abs(row["ratio_measured_over_model"] - 1.0) > 0.25)
        out.append(row)
    return out


def replay(path: str, a_m: float = A_M_DEFAULT, b_s2: float = B_S2_DEFAULT, kappa_source: str = "road_gt") -> Dict[str, object]:
    with h5py.File(path, "r") as f:
        d = _load(f)
    res = {}
    res["path_arcs"] = path_arc_slip(d, a_m, b_s2)   # 2026-11-13: lane-change windows (empty on a recording without a change)
    for model in ("none", "kappa_scheduled"):
        hs = heading_state(d, a_m, b_s2, model, kappa_source=kappa_source)
        arcs = []
        for i, j, m in settled_arcs(d):
            fast = hs["beta"][m] - hs["lp"][m] - hs["steady"][m]
            corr = float(np.corrcoef(fast, np.gradient(d["ct"], d["t"])[m])[0, 1]) if d["ct"] is not None and fast.std() > 1e-9 else float("nan")
            arcs.append({"t0_s": float(d["t"][i]), "kappa": float(d["k_abs"][i]), "speed": float(d["v"][m].mean()),
                         "steady_err_deg": float(np.degrees(np.mean(hs["beta"][m]) - np.mean(hs["lp"][m] + hs["steady"][m]))), "fast_corr": corr})
        res[model] = {"exits": exit_errors(d, hs["state"]), "arcs": arcs}
    return res


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["fit", "replay"]); ap.add_argument("paths", nargs="+")
    ap.add_argument("--a", type=float, default=A_M_DEFAULT); ap.add_argument("--b", type=float, default=B_S2_DEFAULT)
    ap.add_argument("--space", choices=["ratio", "beta"], default="ratio", help="fit: regress y = β/κ (ratio, 2026-11-13) or β (beta, the 11-11 identification)")
    ap.add_argument("--source", choices=["road_gt", "reference"], default="road_gt", help="κ the steady-slip model is scheduled on (2026-11-13)")
    args = ap.parse_args(argv[1:])
    if args.cmd == "fit":
        r = fit(args.paths, space=args.space)
        print(f"β_ss = κ·(a − b·v²) [{r['space']} space]:  a = {r['a_m']:.3f} m   b = {r['b_s2']:.5f} s²   rms β {r['rms_deg']:.2f}°   rms y = β/κ {r['rms_y_m']:.3f} m   tangent speed {r.get('tangent_speed_mps', float('nan')):.1f} m/s")
        for row in r["rows"]:
            print(f"   {row['file'][:28]:28s} κ {row['kappa_signed']:+.4f} v {row['speed']:5.2f} ({row['settled_s']:4.1f} s)  slip {row['slip_deg']:+6.2f}°  pred {row.get('predicted_deg', float('nan')):+6.2f}°  res {row.get('residual_deg', float('nan')):+5.2f}°   y {row['y_m']:+6.2f} m  ratio {row.get('ratio', float('nan')):.2f}")
        return 0
    for p in args.paths:
        r = replay(p, args.a, args.b, kappa_source=args.source)
        print(f"== {p.split('/')[-1]}")
        for pa in r.get("path_arcs", []):
            print(f"   lane-change arcs {pa['t0_s']:.1f}–{pa['t1_s']:.1f} s v {pa['speed_mps']:.1f}: slip p95 {pa['slip_p95_deg']:.2f}° (corr κ_path {pa['corr_slip_kappa']:+.2f}); "
                  f"(a − b·v²) measured {pa['fitted_a_minus_bv2_m']:+.2f} m vs model {pa['model_a_minus_bv2_m']:+.2f} (ratio {pa['ratio_measured_over_model']:.2f}"
                  + (" ← TRANSIENT-MANOEUVRE RESIDUAL > 25 % (validation window, not a plant error by itself)" if pa["high_speed_residual"] else "") + f"); heading-state residual p95 road_gt {pa['residual_p95_deg_road_gt']:.2f}° / reference {pa['residual_p95_deg_reference']:.2f}°")
        for model, rr in r.items():
            if model == "path_arcs":          # the lane-change validation rows printed above (a list, not a model's dict) — 2026-11-13 crash fix
                continue
            ex = " ".join(f"t{e['t0_s']:.1f}s {e['error_deg']:.2f}°" for e in rr["exits"]) or "(no arc exit onto a straight)"
            ar = " ".join(f"{a['steady_err_deg']:+.2f}°" for a in rr["arcs"]); fc = " ".join(f"{a['fast_corr']:+.2f}" for a in rr["arcs"])
            print(f"   {model:16s} exits: {ex} | arc steady err: {ar} | corr(fast, ė): {fc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
