"""Steady-sideslip model identification and heading-state replay (T-LMPC-HEADING-SLIP-MEMORY-AT-ARC-EXIT, 2026-11-11).

The LMPC's heading state is body − w·(β_ss + LP(β − β_ss)) with β = body − course (Unity's `body_slip_deg`) and the steady sideslip in the
bicycle form β_ss = κ·(a − b·v²), κ the signed GT road curvature at the car (+left). `fit()` identifies a and b on the settled constant-κ
arcs of one or more recordings (2026-11-11, ten arcs across six tracks: a 1.647 m, b 0.02034 s², rms 0.22°, sign change at 9.0 m/s — these
are this player's constants, like mpc_plant_leff_m; re-identify after any tyre / mass / stiffness change). `replay()` runs the legacy filter
(LP of the whole slip) and the model on a recording and reports the heading-state error after every κ step-down (an arc exit, ideal = the
body heading on the straight) and on each settled arc (ideal = body − the measured mean slip).

    python3 tools/lmpc_heading_slip_model.py fit rec1.h5 rec2.h5 ...        # a, b, per-arc residuals
    python3 tools/lmpc_heading_slip_model.py replay rec.h5 [--a A --b B]   # exit / arc errors, legacy vs model
"""
from __future__ import annotations

import argparse
import sys
from typing import Dict, List, Sequence, Tuple

import h5py
import numpy as np

A_M_2026_11_11 = 1.647
B_S2_2026_11_11 = 0.02034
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


def _load(f: h5py.File) -> Dict[str, np.ndarray]:
    ut = np.asarray(f["vehicle/unity_time"][:], dtype=float)
    g = lambda k: np.asarray(f[k][:], dtype=float)
    return {"ut": ut, "t": ut - ut[0], "slip_deg": g(F_SLIP), "body": np.radians(g(F_BODY)), "course": np.radians(g(F_COURSE)),
            "v": g("vehicle/speed"), "k_abs": g(F_KAPPA_ABS), "k_gt": g(F_KAPPA_GT),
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


def fit(paths: Sequence[str]) -> Dict[str, object]:
    rows = []
    for p in paths:
        with h5py.File(p, "r") as f:
            d = _load(f)
            for i, j, m in settled_arcs(d):
                rows.append({"file": p.split("/")[-1], "kappa_signed": float(np.sign(np.mean(d["k_gt"][m])) * d["k_abs"][i]),
                             "speed": float(d["v"][m].mean()), "slip_deg": float(d["slip_deg"][m].mean())})
    if len(rows) < 2:
        return {"a_m": float("nan"), "b_s2": float("nan"), "rms_deg": float("nan"), "rows": rows}
    K = np.array([r["kappa_signed"] for r in rows]); V = np.array([r["speed"] for r in rows]); S = np.radians([r["slip_deg"] for r in rows])
    A = np.column_stack([K, -K * V ** 2]); coef, *_ = np.linalg.lstsq(A, S, rcond=None)
    pred = A @ coef
    for r, pr in zip(rows, pred):
        r["predicted_deg"] = float(np.degrees(pr)); r["residual_deg"] = r["slip_deg"] - r["predicted_deg"]
    return {"a_m": float(coef[0]), "b_s2": float(coef[1]), "rms_deg": float(np.degrees(np.sqrt(np.mean((S - pred) ** 2)))),
            "tangent_speed_mps": float(np.sqrt(coef[0] / coef[1])) if coef[0] > 0 and coef[1] > 0 else float("nan"), "rows": rows}


def heading_state(d: Dict[str, np.ndarray], a_m: float, b_s2: float, model: str, tau: float = TAU_S) -> Dict[str, np.ndarray]:
    """Replay the orchestrator helper's arithmetic frame by frame on Unity time."""
    ut, v = d["ut"], d["v"]; n = len(ut)
    beta = d["body"] - d["course"]
    x = np.clip((v - 1.0) / 2.0, 0.0, 1.0); w = x * x * (3.0 - 2.0 * x)
    steady = d["k_gt"] * (a_m - b_s2 * v ** 2) if model == "kappa_scheduled" else np.zeros(n)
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


def replay(path: str, a_m: float = A_M_2026_11_11, b_s2: float = B_S2_2026_11_11) -> Dict[str, object]:
    with h5py.File(path, "r") as f:
        d = _load(f)
    res = {}
    for model in ("none", "kappa_scheduled"):
        hs = heading_state(d, a_m, b_s2, model)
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
    ap.add_argument("--a", type=float, default=A_M_2026_11_11); ap.add_argument("--b", type=float, default=B_S2_2026_11_11)
    args = ap.parse_args(argv[1:])
    if args.cmd == "fit":
        r = fit(args.paths)
        print(f"β_ss = κ·(a − b·v²):  a = {r['a_m']:.3f} m   b = {r['b_s2']:.5f} s²   rms {r['rms_deg']:.2f}°   tangent speed {r.get('tangent_speed_mps', float('nan')):.1f} m/s")
        for row in r["rows"]:
            print(f"   {row['file'][:28]:28s} κ {row['kappa_signed']:+.4f} v {row['speed']:5.2f}  slip {row['slip_deg']:+6.2f}°  pred {row.get('predicted_deg', float('nan')):+6.2f}°  res {row.get('residual_deg', float('nan')):+5.2f}°")
        return 0
    for p in args.paths:
        r = replay(p, args.a, args.b)
        print(f"== {p.split('/')[-1]}")
        for model, rr in r.items():
            ex = " ".join(f"t{e['t0_s']:.1f}s {e['error_deg']:.2f}°" for e in rr["exits"]) or "(no arc exit onto a straight)"
            ar = " ".join(f"{a['steady_err_deg']:+.2f}°" for a in rr["arcs"]); fc = " ".join(f"{a['fast_corr']:+.2f}" for a in rr["arcs"])
            print(f"   {model:16s} exits: {ex} | arc steady err: {ar} | corr(fast, ė): {fc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
