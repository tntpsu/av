"""Sideslip plant identification for the lateral harness (T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING stage 1a, 2026-11-13).

The kinematic harness plant has no sideslip: its heading IS its course, so it cannot show the mechanism journal #74 found (the pure course state
unstable because the slip's fast part is the loop's yaw-rate lead) nor the lane-change overhead measured 11-13 (the slip TRANSIENT the heading state
carries, corrected through K_ψ). This module holds ONE 2-DOF linear bicycle (v_y, r) with EFFECTIVE constants pinned by two Unity facts:
  (1) the steer-to-yaw wheelbase tan(wheel)/κ_car is 3.60 ± 0.07 at 9.8, 12 and 15 m/s (speed-INDEPENDENT → understeer gradient K_us = 0 →
      l_r/C_f = l_f/C_r), and
  (2) the steady sideslip law β_ss/κ = a − b·v² with a = 1.714 m, b = 0.02239 s² (17 settled arcs; `tools/lmpc_heading_slip_model.py`):
      a = l_r, b = m·l_f/(C_r·L).
With m 1500 kg and L = 3.6: l_r 1.714, l_f 1.886, C_r = m·l_f/(b·L) = 35.1 kN/rad, C_f = C_r·l_r/l_f = 31.9 kN/rad. These are the constants the car
BEHAVES with (tyre slip at both axles), not the prefab's geometry (CarController declares 2.5 m) — like `mpc_plant_leff_m`. The one free constant is
the effective yaw inertia Iz, which sets the slip's LEAD over the car's curvature (Unity: β leads κ_car by ≈ 0.3–0.5 s at 10–12 m/s, ≈ 0 at 5 m/s);
`fit_iz` identifies it from recordings by matching the regression β ≈ c₁·β_ss(κ_car, v) + c₂·κ̇_car (lead = c₂/c₁) between Unity and the model.
The config's `mpc_vehicle_*` / `mpc_tire_*` constants (m 1500, Iz 2428, l_f = l_r 1.125, C_f 36.7k, C_r 71.8k) are the OLD tyre's sysid: they give
β_ss/κ = 1.125 − 0.0104·v² and L_eff 2.5 → 4.5 m — wrong on both facts.

    python3 tools/sideslip_plant_fit.py rec1.h5 rec2.h5 ...    # Unity lead per recording, the model's lead per Iz, the fitted Iz_eff
"""
from __future__ import annotations

import argparse
import sys
from typing import Dict, List, Sequence, Tuple

import h5py
import numpy as np

from control.sideslip_plant import (A_M, B_S2, L_EFF_M, MASS_KG, BicycleConstants, NEUTRAL_BICYCLE_2026_11_13, SideslipLead,  # noqa: F401 — the model lives in control/ since 2026-11-13 PM
                                     bicycle_step, simulate_step_steer, lead_regression, model_lead)


def unity_lead(path: str, t_min: float = 10.0) -> Dict[str, float]:
    """The regression on a recording: β = body − course (vehicle/body_slip_deg), κ_car = yaw rate / v, frames after t_min with v > 2."""
    with h5py.File(path, "r") as f:
        ut = f["vehicle/unity_time"][:].astype(float); t = ut - ut[0]
        beta = np.radians(f["vehicle/body_slip_deg"][:].astype(float)); v = f["vehicle/speed"][:].astype(float)
        yaw = f["vehicle/angular_velocity"][:, 1].astype(float)
    m = (t > t_min) & (v > 2.0)
    kc = -yaw[m] / np.maximum(v[m], 0.5)         # Unity: negative y = left turn → κ_car + left
    beta_m = beta[m]
    # body_slip_deg is + right (body right of course); the identified law is in the same convention with κ + left — no flip
    r = lead_regression(t[m], beta_m, kc, v[m]); r.update({"speed_mean": float(v[m].mean()), "n": int(m.sum()), "file": path.split("/")[-1]})
    return r


def fit_iz(unity_rows: Sequence[Dict[str, float]], base: BicycleConstants = NEUTRAL_BICYCLE_2026_11_13, grid: Sequence[float] = tuple(range(1500, 8001, 250))) -> Dict[str, object]:
    """Iz_eff minimising Σ (lead_model(v_i) − lead_unity_i)² over recordings whose regression is well conditioned (R² ≥ 0.8, v ≥ 8 m/s)."""
    rows = [r for r in unity_rows if np.isfinite(r.get("lead_s", float("nan"))) and r.get("r2", 0) >= 0.8 and r.get("speed_mean", 0) >= 8.0]
    best = None
    for iz in grid:
        c = BicycleConstants(Iz=float(iz))
        err = sum((model_lead(c, r["speed_mean"])["lead_s"] - r["lead_s"]) ** 2 for r in rows) if rows else float("nan")
        if best is None or err < best[1]:
            best = (float(iz), err)
    return {"iz_eff": best[0] if best else float("nan"), "sse": best[1] if best else float("nan"), "rows_used": rows}


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("paths", nargs="*"); ap.add_argument("--iz", type=float, default=None)
    a = ap.parse_args(argv[1:])
    c0 = NEUTRAL_BICYCLE_2026_11_13; aa, bb = c0.steady_law()
    print(f"neutral bicycle (effective): m {c0.m:.0f} kg  l_f {c0.lf:.3f}  l_r {c0.lr:.3f}  C_f {c0.Cf:.0f}  C_r {c0.Cr:.0f} N/rad  → β_ss/κ = {aa:.3f} − {bb:.5f}·v²  (Unity {A_M} − {B_S2}),  L_eff {c0.l_eff(5):.2f} / {c0.l_eff(15):.2f} m at 5 / 15 m/s (Unity 3.60)")
    rows = [unity_lead(p) for p in a.paths]
    for r in rows:
        print(f"   Unity {r['file'][:28]:28s} v {r['speed_mean']:4.1f}: gain {r['gain']:+.2f}  lead {r['lead_s']:+.3f} s  R² {r['r2']:.2f}  (n {r['n']})")
    fit = fit_iz(rows) if rows else {"iz_eff": float("nan"), "rows_used": []}
    iz = a.iz if a.iz is not None else (fit["iz_eff"] if np.isfinite(fit["iz_eff"]) else c0.Iz)
    c = BicycleConstants(Iz=float(iz))
    print(f"Iz_eff {iz:.0f} kg·m² ({'fitted on ' + str(len(fit['rows_used'])) + ' recordings' if rows and np.isfinite(fit['iz_eff']) else 'default'}); model lead per speed:")
    for v in (5.0, 9.9, 12.0, 14.5):
        ml = model_lead(c, v); print(f"   v {v:4.1f}: gain {ml['gain']:+.2f}  lead {ml['lead_s']:+.3f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
