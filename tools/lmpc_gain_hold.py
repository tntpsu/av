"""Hold the validated LMPC loop gain across a plant-model correction (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 2, 2026-11-10).

A 2DOF MPC's steady state is the model's, but its FEEDBACK gain is set by the state weights against the model's input gain.
Today's weights (q_lat 1.0, q_heading 10, κ-gain 150) were validated on a loop whose model over-stated the plant's DC gain
(L 2.5 / g 0.78 = 3.21 m vs the plant's 3.6 m) AND whose command was scaled ×0.7 on the way to Unity — so the loop ran at
≈ 0.63 of its designed gain (journal #70's s). Correcting the model and the interface would put the loop at the design gain
(×1.6) with weights never validated there. This tool measures the QP's steady DC gains K_e (command per m of at-car error)
and K_ψ (per rad of heading error) in UNITY-norm units for the production arm and a candidate arm, and finds the single
state-weight scale w (q_lat, q_heading, q_lat_kappa_gain × w) that reproduces today's Unity-domain gains on the candidate —
a derivation, not a tuning. Direction and magnitude only: the oracle is not a margin instrument (journal #71); Unity in both
cadence regimes certifies.

    python3 tools/lmpc_gain_hold.py            # production vs the plan's candidate; prints the K table and the scan
    python3 tools/lmpc_gain_hold.py gains [--kappa 0.0048] [--speeds 9.9,12,14.5]   # 2026-11-13: the production loop's gains vs SPEED —
        cmd0 (the QP's converged command at e = ψ = 0) against the feedforward the path needs, atan(L_eff·κ)/δmax(v) (ratio 1.000 = the steady
        command IS the model's inverse: no FF under-delivery), K_e, K_ψ, K_ψ/K_e, and the effective r_steer_rate / q_lat the schedules produce.
        T-LMPC-LOOP-GAIN-VS-SPEED Phase 0: K_e 0.453 → 0.284/m from 9.9 → 14.5 m/s is the κv² fade (q_lat 1.72 → 1.20) + the saturating steer map,
        not a defect — no schedule arm moves the lane-change error.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from control.mpc_controller import MPCController  # noqa: E402

OPERATING_POINTS: Dict[str, Tuple[float, float]] = {   # (κ left +, speed)
    "hill R100 @ 8.8": (0.010, 8.8), "mixed R200 @ 12": (-0.005, 12.0), "sweeping R300 @ 12": (0.0033, 12.0),
    "straight @ 12": (0.0, 12.0), "straight @ 8.8": (0.0, 8.8),
}
E_PROBE_M = 0.05
PSI_PROBE_RAD = 0.01
STEPS = 80
DT = 0.05
ACCEPT_REL = 0.10
WEIGHT_KEYS = ("mpc_q_lat", "mpc_q_heading", "mpc_q_lat_kappa_gain")

TODAY = dict(mpc_output_units="normalized_legacy", mpc_plant_gain_model="kinematic", mpc_actuator_gain_ratio=0.78, mpc_actuator_model_enabled=True,
             mpc_feedforward_wheelbase_m=3.65, mpc_ff_decomposition_actuator_consistent=False, mpc_actuator_state_source="measured")   # the 2026-11-09 production LMPC (LEGACY_INTERFACE)
CANDIDATE = dict(mpc_output_units="speed_map", mpc_plant_gain_model="measured_leff", mpc_plant_leff_m=3.6, mpc_actuator_gain_ratio=1.0,
                 mpc_actuator_model_enabled=True, mpc_feedforward_wheelbase_m=0.0, mpc_ff_decomposition_actuator_consistent=True, mpc_actuator_state_source="command")
# The actuator-row feedforward substitution (ff_decomposition_actuator_consistent) is part of the candidate: without it the
# actuator QP double-counts δ_ff (zero-error command 1.5–2.0× the model need) — the 0.7 interface had been cancelling that.


def _cfg(base: dict, overrides: dict, w: float = 1.0) -> dict:
    cfg = copy.deepcopy(base)
    m = cfg["trajectory"]["mpc"]
    m.update(overrides)
    m["mpc_e_lat_reference_mode"] = "at_car_gt_legacy"
    m["mpc_lookahead_cost_enabled"] = False
    m["mpc_actuator_speed_gate_mps"] = 0.0
    if w != 1.0:
        for k in WEIGHT_KEYS:
            m[k] = float(m.get(k, 0.0)) * w
    return cfg


def interface_scale(cfg: dict) -> float:
    m = cfg["trajectory"]["mpc"]
    if str(m.get("mpc_output_units", "normalized_legacy")) == "speed_map":
        return 1.0
    return float(cfg["control"]["lateral"].get("max_steering", 0.7))


def steady_command(cfg: dict, kappa: float, v: float, e: float = 0.0, psi: float = 0.0, steps: int = STEPS) -> float:
    """The production controller's converged normalised command at a held (e, ψ) on a constant arc (its own warm start)."""
    c = MPCController(cfg)
    last = 0.0
    for _ in range(steps):
        r = c.compute_steering(e_lat=e, e_heading=psi, current_speed=v, last_delta_norm=last, kappa_ref=kappa,
                               v_target=v, v_max=15.0, dt=DT)
        last = float(r["steering_normalized"])
    return last


def dc_gains(cfg: dict, points: Dict[str, Tuple[float, float]] = OPERATING_POINTS) -> Dict[str, Dict[str, float]]:
    """Per operating point: cmd0 (e=ψ=0), K_e, K_ψ — in UNITY-norm units (QP output × interface scale)."""
    s = interface_scale(cfg)
    out = {}
    for name, (k, v) in points.items():
        c0 = steady_command(cfg, k, v)
        ke = (steady_command(cfg, k, v, e=E_PROBE_M) - steady_command(cfg, k, v, e=-E_PROBE_M)) / (2 * E_PROBE_M)
        kp = (steady_command(cfg, k, v, psi=PSI_PROBE_RAD) - steady_command(cfg, k, v, psi=-PSI_PROBE_RAD)) / (2 * PSI_PROBE_RAD)
        out[name] = {"cmd0_unity": c0 * s, "K_e_unity_per_m": ke * s, "K_psi_unity_per_rad": kp * s, "interface": s}
    return out


def mismatch(ref: Dict[str, Dict[str, float]], cand: Dict[str, Dict[str, float]]) -> Tuple[float, List[str]]:
    """Worst relative error over points and both gains, with the offending cells."""
    worst, cells = 0.0, []
    for name in ref:
        for key in ("K_e_unity_per_m", "K_psi_unity_per_rad"):
            a, b = ref[name][key], cand[name][key]
            if abs(a) < 1e-6:
                continue
            rel = abs(b - a) / abs(a)
            worst = max(worst, rel)
            if rel > ACCEPT_REL:
                cells.append(f"{name} {key.split('_')[1]} {rel:.0%}")
    return worst, cells


def scan(base: dict, today: dict = TODAY, candidate: dict = CANDIDATE, ws: Sequence[float] = tuple(np.round(np.arange(0.20, 1.21, 0.05), 2)),
         verbose: bool = True) -> Dict[str, object]:
    ref = dc_gains(_cfg(base, today))
    rows = []
    best = None
    for w in ws:
        cand = dc_gains(_cfg(base, candidate, w))
        worst, cells = mismatch(ref, cand)
        rows.append((w, worst, cells, cand))
        if best is None or worst < best[1]:
            best = (w, worst, cells, cand)
    if verbose:
        print("== today (legacy interface ×0.7, L 2.5, g 0.78, double-counted FF) — Unity-norm DC gains ==")
        for n, r in ref.items():
            print(f"  {n:20s} cmd0 {r['cmd0_unity']:+.4f}  K_e {r['K_e_unity_per_m']:+.3f}/m  K_psi {r['K_psi_unity_per_rad']:+.3f}/rad")
        print("== candidate (speed_map, L_eff 3.6, g 1.0, consistent FF row) × weight scale w ==")
        for w, worst, cells, cand in rows:
            print(f"  w {w:4.2f}: worst rel {worst:5.1%}" + (f"  over: {', '.join(cells[:4])}" if cells else "  ALL WITHIN 10 %"))
        w, worst, cells, cand = best
        print(f"== best w {w:.2f} (worst {worst:.1%}) ==")
        for n, r in cand.items():
            print(f"  {n:20s} cmd0 {r['cmd0_unity']:+.4f}  K_e {r['K_e_unity_per_m']:+.3f}/m  K_psi {r['K_psi_unity_per_rad']:+.3f}/rad")
    return {"reference": ref, "rows": rows, "best_w": best[0], "best_worst_rel": best[1], "accepted": best[1] <= ACCEPT_REL}


def gains_vs_speed(cfg: dict, kappa: float = 0.0048, speeds: Sequence[float] = (9.9, 12.0, 14.5)) -> List[Dict[str, float]]:
    """Per speed on a constant arc κ: the QP's converged zero-error command vs the path's feedforward need, the DC gains and the effective weights.
    `ff_ratio` 1.000 means the loop's steady command is the model's inverse (a 2DOF MPC's steady state is the model's); a ratio ≠ 1 is a FF
    under-delivery — a κ-proportional steady error of (1 − ratio)·FF/K_e. Production cfg must carry the actuator model (one solver)."""
    c = MPCController(cfg); solver = getattr(c, "solver", c)
    rows = []
    for v in speeds:
        cmd0 = steady_command(cfg, kappa, v)
        ke = (steady_command(cfg, kappa, v, e=E_PROBE_M) - steady_command(cfg, kappa, v, e=-E_PROBE_M)) / (2 * E_PROBE_M)
        kp = (steady_command(cfg, kappa, v, psi=PSI_PROBE_RAD) - steady_command(cfg, kappa, v, psi=-PSI_PROBE_RAD)) / (2 * PSI_PROBE_RAD)
        dmax = float(solver._max_steer_at_speed(v)); leff = float(solver._ff_wheelbase_for(v))
        ff = float(np.arctan(leff * kappa) / dmax) * (-1.0 if float(cfg["trajectory"]["mpc"].get("mpc_curvature_sign", 1.0)) < 0 else 1.0)
        rows.append({"speed_mps": float(v), "kappa": float(kappa), "cmd0": float(cmd0), "ff_need": ff, "ff_ratio": float(cmd0 / ff) if abs(ff) > 1e-9 else float("nan"),
                     "K_e_per_m": float(ke), "K_psi_per_rad": float(kp), "K_psi_over_K_e_m_per_rad": float(kp / ke) if abs(ke) > 1e-9 else float("nan"),
                     "delta_max_deg": float(np.degrees(dmax)), "L_eff_m": leff,
                     "r_steer_rate_eff": float(solver._get_effective_r_steer_rate(v, kappa)), "q_lat_eff": float(solver._get_effective_q_lat(kappa, v))})
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    from tests.test_lateral_sign_contract import _production_cfg
    argv = list(sys.argv[1:] if argv is None else argv)
    base = _production_cfg()
    if argv and argv[0] == "gains":
        import argparse
        ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--kappa", type=float, default=0.0048); ap.add_argument("--speeds", default="9.9,12,14.5")
        a = ap.parse_args(argv)
        for r in gains_vs_speed(base, a.kappa, [float(x) for x in a.speeds.split(",")]):
            print(f"  v {r['speed_mps']:4.1f} κ {r['kappa']:+.4f}: cmd0 {r['cmd0']:+.4f} vs FF need {r['ff_need']:+.4f} (ratio {r['ff_ratio']:.3f})  K_e {r['K_e_per_m']:+.3f}/m  K_ψ {r['K_psi_per_rad']:+.3f}/rad  "
                  f"K_ψ/K_e {r['K_psi_over_K_e_m_per_rad']:.1f} m/rad  δmax {r['delta_max_deg']:.1f}°  L_eff {r['L_eff_m']:.2f}  r_steer_rate_eff {r['r_steer_rate_eff']:.2f}  q_lat_eff {r['q_lat_eff']:.2f}")
        return 0
    res = scan(base)
    print("ACCEPTED" if res["accepted"] else "STOP: no single weight scale holds every gain within 10 %")
    return 0 if res["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
