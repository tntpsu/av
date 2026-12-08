"""The sideslip plant the car BEHAVES as — the one source for the harness's dynamic plant, the identification tool and the LMPC's heading lead
(T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING, 2026-11-13).

A 2-DOF linear bicycle (v_y, r) with EFFECTIVE constants pinned by two Unity facts: the steer-to-yaw wheelbase tan(wheel)/κ_car is 3.60 ± 0.07 at 9.8,
12 and 15 m/s (speed-independent → neutral steer, l_r/C_f = l_f/C_r) and the steady sideslip law β_ss/κ = a − b·v² with a 1.714 m, b 0.02239 s²
(a = l_r, b = m·l_f/(C_r·L)). With m 1500 kg and L 3.6: l_r 1.714, l_f 1.886, C_r 35.1 kN/rad, C_f 31.9 kN/rad. Iz_eff 4000 kg·m² is fitted on the
slip's LEAD over the car's curvature (Unity 0.37–0.43 s at 12 m/s; `tools/sideslip_plant_fit.py`). These are the constants the car behaves with, not
the prefab's geometry (CarController declares 2.5 m); the config's `mpc_vehicle_*` / `mpc_tire_*` set is the OLD tyre's sysid and does not describe
this car. `SideslipLead` evaluates T(v) — the lead the body heading's sideslip transient used to hand the LMPC for free — for `mpc_heading_error_source:
course_yaw_lead`. Re-fit after any tyre / mass change.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Sequence, Tuple

import numpy as np

A_M = 1.714            # β_ss = κ·(a − b·v²), the 2026-11-13 identification
B_S2 = 0.02239
L_EFF_M = 3.6
MASS_KG = 1500.0


@dataclass(frozen=True)
class BicycleConstants:
    m: float = MASS_KG
    lf: float = L_EFF_M - A_M                       # 1.886
    lr: float = A_M                                 # 1.714
    Cr: float = MASS_KG * (L_EFF_M - A_M) / (B_S2 * L_EFF_M)   # 35.1 kN/rad
    Cf: float = MASS_KG * (L_EFF_M - A_M) / (B_S2 * L_EFF_M) * A_M / (L_EFF_M - A_M)   # C_r·l_r/l_f = 31.9 kN/rad (K_us = 0)
    Iz: float = 4000.0                              # effective, fitted 2026-11-13 on five recordings (lead 0.40 s at 12 m/s vs Unity 0.37–0.43; Unity GT Iz 2428)

    @property
    def L(self) -> float:
        return self.lf + self.lr

    def steady_law(self) -> Tuple[float, float]:
        """(a, b) of β_ss/κ = a − b·v²."""
        return self.lr, self.m * self.lf / (self.Cr * self.L)

    def l_eff(self, v: float) -> float:
        """tan(δ)/κ_ss = L + K_us·v²."""
        return self.L + (self.m / self.L) * (self.lr / self.Cf - self.lf / self.Cr) * v * v


NEUTRAL_BICYCLE_2026_11_13 = BicycleConstants()


def bicycle_step(c: BicycleConstants, vx: float, vy: float, r: float, delta_rad: float, dt: float) -> Tuple[float, float]:
    """One forward-Euler step of the 2-DOF linear bicycle in a LEFT-positive frame: δ, v_y, r all + for a left turn. Returns (v_y, r)."""
    vx = max(float(vx), 0.5)
    af = delta_rad - (vy + c.lf * r) / vx
    ar = -(vy - c.lr * r) / vx
    Fyf = c.Cf * af
    Fyr = c.Cr * ar
    vy_dot = (Fyf + Fyr) / c.m - vx * r
    r_dot = (c.lf * Fyf - c.lr * Fyr) / c.Iz
    return vy + vy_dot * dt, r + r_dot * dt


def simulate_step_steer(c: BicycleConstants, v: float, delta_rad: float = 0.02, dt: float = 0.05, T: float = 8.0, t_step: float = 1.0) -> Dict[str, np.ndarray]:
    n = int(T / dt); vy = 0.0; r = 0.0; t = np.arange(n) * dt
    beta = np.zeros(n); yaw = np.zeros(n)
    for i in range(n):
        d = delta_rad if t[i] >= t_step else 0.0
        vy, r = bicycle_step(c, v, vy, r, d, dt)
        beta[i] = np.arctan2(vy, v); yaw[i] = r
    return {"t": t, "beta": beta, "r": yaw, "kappa_car": yaw / v}


def lead_regression(t: np.ndarray, beta: np.ndarray, kappa_car: np.ndarray, v: np.ndarray, a: float = A_M, b: float = B_S2) -> Dict[str, float]:
    """β ≈ c₁·β_ss(κ_car, v) + c₂·κ̇_car; lead = c₂/c₁ (s, + = β leads the car's curvature). The regressor's sign is aligned so c₁ > 0 reads
    'the steady law's gain'; `gain` is c₁, `lead_s` is c₂/c₁."""
    bss = kappa_car * (a - b * v * v); kd = np.gradient(kappa_car, t)
    if np.std(bss) < 1e-12 or np.std(beta) < 1e-12:
        return {"gain": float("nan"), "lead_s": float("nan"), "r2": float("nan")}
    A = np.column_stack([bss, kd]); c, *_ = np.linalg.lstsq(A, beta, rcond=None)
    r2 = 1.0 - np.var(beta - A @ c) / np.var(beta)
    return {"gain": float(c[0]), "lead_s": float(c[1] / c[0]) if abs(c[0]) > 1e-12 else float("nan"), "r2": float(r2)}




def model_lead(c: BicycleConstants, v: float) -> Dict[str, float]:
    s = simulate_step_steer(c, v); m = s["t"] > 0.8
    return lead_regression(s["t"][m], s["beta"][m], s["kappa_car"][m], np.full(m.sum(), v))


@lru_cache(maxsize=32)
def _lead_table(constants, speeds):
    # Frozen parameters identify the exact deterministic response table.
    # Cache scalars; each consumer still owns its mutable NumPy arrays.
    values = [max(0.0, float(model_lead(constants, float(v))["lead_s"])) for v in speeds]
    return tuple(value if np.isfinite(value) else 0.0 for value in values)


class SideslipLead:
    """T(v): the identified plant's sideslip lead (s) as a function of speed — the regression lead c₂/c₁ of β on [β_ss(κ_car), κ̇_car] on the model's
    step response, tabulated once over a speed grid and interpolated (clipped ≥ 0). At 12 m/s 0.40 s, 9.9 → 0.23, 14.5 → 0.70, ≤ 5 → ≈ 0."""

    def __init__(self, constants: BicycleConstants = NEUTRAL_BICYCLE_2026_11_13, speeds: Sequence[float] = tuple(np.arange(2.0, 20.01, 1.0))):
        self.constants = constants
        self._v = np.asarray(speeds, dtype=float)
        self._t = np.array(_lead_table(constants, tuple(self._v)))

    def T(self, v: float) -> float:
        v = float(v)
        if not np.isfinite(v) or v <= self._v[0]:
            return float(self._t[0]) if v > 1.0 else 0.0
        return float(np.interp(v, self._v, self._t))

    def table(self) -> Dict[float, float]:
        return {float(a): float(b) for a, b in zip(self._v, self._t)}
