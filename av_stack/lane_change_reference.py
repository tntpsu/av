"""The lane-change reference PATH (T-CAP-MULTILANE-HIGHWAY Phase 3, 2026-11-12).

A lane change is the controller's reference moving from one lane centre to the next along a smooth path, and the path hands EVERY
lateral writer three quantities, never the offset alone: the reference offset y (road frame, +right), the reference heading relative to
the road tangent (+right, the convention of Unity's `headingDeltaDeg`) and the reference curvature (+left, the orchestrator's
convention). An offset without its heading and curvature is a reference the LMPC's heading term fights and its feedforward never sees.

The path is a quintic in DISTANCE TRAVELLED u (metres since the commit), not in time: y(u) = y0 + (y1 − y0)·(10τ³ − 15τ⁴ + 6τ⁵),
τ = u/L. Its heading atan(dy/du) and curvature −y″/(1 + y′²)^{3/2} are geometry — independent of the car's speed. The first build was
parameterised in time (y(t)); its heading reference atan(ẏ/v) then GREW as the car braked behind the lead it was about to pass, coupling
the lateral reference to the longitudinal state, and the LMPC's QP stopped converging on every braking lane change (harness, 2026-11-12:
153 of 280 solves inaccurate, the car 4 m off the path; with the heading frozen at the commit speed the same loop tracked within 0.32 m).
A geometric path has no such coupling: a slower car simply takes longer and its lateral acceleration falls as v².

The LENGTH comes from physics: at the design speed v_d the minimum-jerk profile's peak lateral acceleration is (10/√3)·w·v_d²/L², so
L = v_d·√((10/√3)·w / a) for the lateral acceleration budget a that remains after the road's own κ·v² (`trajectory.lateral_accel_budget_g`
— the ONE lateral comfort owner, the same number that sets the curve speeds). At 0.10 g on a straight, 3.6 m takes 4.60 s at the design
speed (L = 4.60·v_d). A car that speeds up after the commit sees (v/v_d)² of the budget: the ACC keeps the old lead until the divider,
so the outer loop's ≤ 0.6 m/s² authority bounds that to ≈ 1.4× on a slow commit.

ONE module for the orchestrator (`_lane_reference_cross_track`, `_lmpc_heading_error_rad`, the camera writer's `gt_heading_error_rad`,
both writers' curvature) and for the harness (`tests/lane_change_harness.py`): the sign of each quantity is pinned by a mirrored
closed-loop test, never by hand.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, Optional, Sequence, Tuple

G_MPS2 = 9.80665
MIN_JERK_PEAK_ACCEL_FACTOR = 10.0 / math.sqrt(3.0)   # 5.7735: peak |ÿ| of the minimum-jerk profile = factor · w / T² (T = L / v_d)
SPEED_FLOOR_MPS = 0.5


def duration_from_budget(width_m: float, a_budget_mps2: float, *, t_min_s: float = 1.0) -> float:
    """Minimum-jerk duration at the design speed whose peak lateral acceleration equals the budget: T = √(5.7735·w / a). ∞ without budget."""
    w = abs(float(width_m))
    a = float(a_budget_mps2)
    if not (a > 0.0) or w <= 0.0:
        return float("inf")
    return max(float(t_min_s), math.sqrt(MIN_JERK_PEAK_ACCEL_FACTOR * w / a))


def length_from_budget(width_m: float, a_budget_mps2: float, design_speed_mps: float, *, t_min_s: float = 1.0) -> float:
    """Path length L = v_d · T_budget (metres); ∞ without budget."""
    T = duration_from_budget(width_m, a_budget_mps2, t_min_s=t_min_s)
    return max(float(design_speed_mps), SPEED_FLOOR_MPS) * T if math.isfinite(T) else float("inf")


def in_lane_fraction(lane_width_m: float, body_width_m: float) -> float:
    """The fraction τ of a minimum-jerk change's LENGTH at which the body is wholly inside the target lane: the centre is then within
    W/2 − b/2 of the target centre, so p = ½ + b/(2W) of the offset is done, and τ solves 10τ³ − 15τ⁴ + 6τ⁵ = p (monotone on [0, 1]).
    A 3.6 m lane: b 1.8 → p 0.75, τ 0.6406 (the scorer's in-lane point, `EGO_HALF_WIDTH_M` 0.9); b 1.9 → τ 0.650."""
    p = min(1.0, max(0.5, 0.5 + 0.5 * max(float(body_width_m), 0.0) / max(float(lane_width_m), 1e-6)))
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if 10.0 * mid ** 3 - 15.0 * mid ** 4 + 6.0 * mid ** 5 < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@lru_cache(maxsize=512, typed=True)
def _quintic_coeffs(y0: float, v0: float, a0: float, y1: float, L: float) -> Tuple[float, float, float, float, float, float]:
    """y(u) = Σ c_k u^k with y(0)=y0, y'(0)=v0, y''(0)=a0, y(L)=y1, y'(L)=0, y''(L)=0 (derivatives w.r.t. u)."""
    L2, L3, L4, L5 = L * L, L ** 3, L ** 4, L ** 5
    c0, c1, c2 = y0, v0, 0.5 * a0
    dy = y1 - (c0 + c1 * L + c2 * L2)
    dv = -(c1 + 2.0 * c2 * L)
    da = -(2.0 * c2)
    c3 = (10.0 * dy - 4.0 * dv * L + 0.5 * da * L2) / L3
    c4 = (-15.0 * dy + 7.0 * dv * L - da * L2) / L4
    c5 = (6.0 * dy - 3.0 * dv * L + 0.5 * da * L2) / L5
    return c0, c1, c2, c3, c4, c5


@dataclass(frozen=True)
class LaneChangePath:
    """A quintic lateral reference path in distance travelled: from offset `y0` (with initial slope / curvature-rate) at station `u0` to the
    lane centre `y1` at `u0 + length_m`. Offsets are road-frame, +right; slopes are dy/du."""
    u0: float
    length_m: float
    y0: float
    y1: float
    from_lane: int
    to_lane: int
    design_speed_mps: float = 12.0        # the speed the length was designed for (peak accel = budget at this speed)
    t0: float = float("nan")              # Unity time of the commit (diagnostics only)
    slope0: float = 0.0                   # dy/du at u0 (0 from rest; matched on an abort)
    curv0: float = 0.0                    # d²y/du² at u0

    @staticmethod
    def minimum_jerk(u0: float, y0: float, y1: float, length_m: float, from_lane: int, to_lane: int, *, design_speed_mps: float,
                     t0: float = float("nan")) -> "LaneChangePath":
        return LaneChangePath(u0=float(u0), length_m=float(length_m), y0=float(y0), y1=float(y1), from_lane=int(from_lane),
                              to_lane=int(to_lane), design_speed_mps=float(design_speed_mps), t0=float(t0))

    @property
    def duration_s(self) -> float:
        """Nominal duration at the design speed."""
        return self.length_m / max(self.design_speed_mps, SPEED_FLOOR_MPS)

    def _coeffs(self):
        return _quintic_coeffs(self.y0, self.slope0, self.curv0, self.y1, max(self.length_m, 1e-6))

    def tau_u(self, u: float) -> float:
        return min(max(float(u) - self.u0, 0.0), self.length_m)

    def progress(self, u: float) -> float:
        return self.tau_u(u) / max(self.length_m, 1e-9)

    def active(self, u: float) -> bool:
        return self.u0 <= float(u) < self.u0 + self.length_m

    def finished(self, u: float) -> bool:
        return float(u) >= self.u0 + self.length_m

    def offset(self, u: float) -> float:
        s = self.tau_u(u)
        c = self._coeffs()
        return c[0] + c[1] * s + c[2] * s ** 2 + c[3] * s ** 3 + c[4] * s ** 4 + c[5] * s ** 5

    def slope(self, u: float) -> float:
        """dy/du (dimensionless), 0 outside the active span."""
        if not self.active(u):
            return 0.0
        s = self.tau_u(u)
        c = self._coeffs()
        return c[1] + 2.0 * c[2] * s + 3.0 * c[3] * s ** 2 + 4.0 * c[4] * s ** 3 + 5.0 * c[5] * s ** 4

    def slope_rate(self, u: float) -> float:
        """d²y/du² (1/m), 0 outside the active span."""
        if not self.active(u):
            return 0.0
        s = self.tau_u(u)
        c = self._coeffs()
        return 2.0 * c[2] + 6.0 * c[3] * s + 12.0 * c[4] * s ** 2 + 20.0 * c[5] * s ** 3

    def heading_rad(self, u: float, speed_mps: Optional[float] = None) -> float:
        """Reference heading relative to the road tangent, +right (the sign of Unity's headingDeltaDeg): atan(dy/du). Geometry — the
        speed argument is accepted for call-site symmetry and ignored."""
        return math.atan(self.slope(u))

    def curvature(self, u: float, speed_mps: Optional[float] = None) -> float:
        """Reference curvature, +left (the orchestrator's convention): a path bending to the right (y″ > 0) has negative curvature."""
        yp = self.slope(u)
        return -self.slope_rate(u) / (1.0 + yp * yp) ** 1.5

    def lateral_accel(self, u: float, speed_mps: float) -> float:
        """Lateral acceleration of a car following the path at `speed_mps` (m/s²): y″·v²."""
        v = float(speed_mps)
        return self.slope_rate(u) * v * v

    def peak_lateral_accel(self, speed_mps: Optional[float] = None) -> float:
        """Peak |ÿ| at the design speed (closed form for a from-rest profile; sampled for a matched-state one)."""
        v = float(self.design_speed_mps if speed_mps is None else speed_mps)
        if self.slope0 == 0.0 and self.curv0 == 0.0:
            T = self.length_m / max(v, SPEED_FLOOR_MPS)
            return MIN_JERK_PEAK_ACCEL_FACTOR * abs(self.y1 - self.y0) / max(T, 1e-9) ** 2
        return max(abs(self.lateral_accel(self.u0 + k * self.length_m / 200.0, v)) for k in range(201))

    def reversed_from(self, u: float, y_target: float, length_m: float, to_lane: int, *, t: float = float("nan")) -> "LaneChangePath":
        """An abort: a new path from this path's CURRENT state (offset, slope, slope rate) to `y_target` — continuous in position, heading
        and curvature, so the controllers see no step."""
        return LaneChangePath(u0=float(u), length_m=float(length_m), y0=self.offset(u), y1=float(y_target), from_lane=self.to_lane,
                              to_lane=int(to_lane), design_speed_mps=self.design_speed_mps, t0=float(t), slope0=self.slope(u),
                              curv0=self.slope_rate(u))

    def to_dict(self) -> Dict[str, Any]:
        return {"u0": self.u0, "length_m": self.length_m, "y0": self.y0, "y1": self.y1, "from_lane": self.from_lane, "to_lane": self.to_lane,
                "design_speed_mps": self.design_speed_mps, "t0": self.t0, "slope0": self.slope0, "curv0": self.curv0}


@dataclass(frozen=True)
class TwoPhaseReturnPath:
    """An abort's return as TWO quintics (T-LANE-CHANGE-ABORT-PATH-SIZING, 2026-11-14): `arrest` — from the current state (offset, slope, slope
    rate) to REST at the turnaround offset, the shortest within the path budget; then `back` — a from-rest minimum-jerk return to the origin
    lane centre at the same budget. A single quintic from the moving state straight to the far target spends its budget on the end
    constraints and carries the car ~1 m further into the aborted lane first (Unity 11-14: 1.03 m legacy, 0.83–0.99 m budget-bounded); the
    physics of an abort is to arrest the lateral velocity (ẏ²/2a) and come back. Same interface as LaneChangePath for every consumer."""
    arrest: LaneChangePath
    back: LaneChangePath

    @property
    def u0(self) -> float: return self.arrest.u0
    @property
    def length_m(self) -> float: return self.arrest.length_m + self.back.length_m
    @property
    def y0(self) -> float: return self.arrest.y0
    @property
    def y1(self) -> float: return self.back.y1
    @property
    def from_lane(self) -> int: return self.arrest.from_lane
    @property
    def to_lane(self) -> int: return self.back.to_lane
    @property
    def design_speed_mps(self) -> float: return self.arrest.design_speed_mps
    @property
    def t0(self) -> float: return self.arrest.t0
    @property
    def slope0(self) -> float: return self.arrest.slope0
    @property
    def curv0(self) -> float: return self.arrest.curv0
    @property
    def turnaround_offset(self) -> float: return self.arrest.y1
    @property
    def duration_s(self) -> float: return self.length_m / max(self.design_speed_mps, SPEED_FLOOR_MPS)

    def _seg(self, u: float) -> LaneChangePath:
        return self.arrest if float(u) < self.back.u0 else self.back

    def tau_u(self, u: float) -> float: return min(max(float(u) - self.u0, 0.0), self.length_m)
    def progress(self, u: float) -> float: return self.tau_u(u) / max(self.length_m, 1e-9)
    def active(self, u: float) -> bool: return self.u0 <= float(u) < self.u0 + self.length_m
    def finished(self, u: float) -> bool: return float(u) >= self.u0 + self.length_m
    def offset(self, u: float) -> float: return self._seg(u).offset(u)
    def slope(self, u: float) -> float: return self._seg(u).slope(u) if self.active(u) else 0.0
    def slope_rate(self, u: float) -> float: return self._seg(u).slope_rate(u) if self.active(u) else 0.0
    def heading_rad(self, u: float, speed_mps: Optional[float] = None) -> float: return math.atan(self.slope(u))

    def curvature(self, u: float, speed_mps: Optional[float] = None) -> float:
        yp = self.slope(u)
        return -self.slope_rate(u) / (1.0 + yp * yp) ** 1.5

    def lateral_accel(self, u: float, speed_mps: float) -> float: return self.slope_rate(u) * float(speed_mps) ** 2

    def peak_lateral_accel(self, speed_mps: Optional[float] = None) -> float:
        v = float(self.design_speed_mps if speed_mps is None else speed_mps)
        return max(self.arrest.peak_lateral_accel(v), self.back.peak_lateral_accel(v))

    def to_dict(self) -> Dict[str, Any]:
        return {"two_phase": True, "arrest": self.arrest.to_dict(), "back": self.back.to_dict(), "u0": self.u0, "length_m": self.length_m,
                "y0": self.y0, "y1": self.y1, "from_lane": self.from_lane, "to_lane": self.to_lane, "design_speed_mps": self.design_speed_mps, "t0": self.t0}


ARREST_T_MIN_S = 0.5     # the shortest arrest considered (half a second at the design speed)
ARREST_T_MAX_S = 8.0


def arrest_then_return(path: LaneChangePath, u: float, y_target: float, to_lane: int, a_path_mps2: float, design_speed_mps: float, *,
                       a_arrest_mps2: Optional[float] = None, t: float = float("nan")) -> TwoPhaseReturnPath:
    """Build the two-phase return from `path`'s state at station u. Phase 1 (arrest): a quintic from (y, y′, y″) at u to rest at
    y + y′·L₁/2 (the displacement of a slope decaying linearly to zero), L₁ the shortest in [v·0.5 s, v·8 s] whose peak lateral acceleration
    at the design speed is within max(a_path, the car's CURRENT |y″|·v² — an abort at the min-jerk accel peak cannot start below it).
    Peak accel is monotone decreasing in L₁ for this family, so a bisection finds it. Phase 2 (back): the standard from-rest minimum-jerk
    return over `length_from_budget` at the same budget. Continuous in offset, slope and slope rate at u and at the turnaround."""
    v = max(float(design_speed_mps), SPEED_FLOOR_MPS)
    y_u, s0, c0 = path.offset(u), path.slope(u), path.slope_rate(u)
    # T-LANE-CHANGE-ABORT-REACHABLE-SET (2026-11-14): the ARREST is an evasive manoeuvre and may be designed to its own budget (`a_arrest_mps2`, the
    # planner's abort_lateral_accel_budget_mps2 = the scored comfort limit); the RETURN stays at the planned change's budget. None = the legacy arrest at a_path.
    a_arrest = float(a_arrest_mps2) if (a_arrest_mps2 is not None and float(a_arrest_mps2) > 0.0) else float(a_path_mps2)
    bound = max(a_arrest, abs(c0) * v * v * 1.02, 1e-6)

    def arrest_for(L1: float) -> LaneChangePath:
        return LaneChangePath(u0=float(u), length_m=float(L1), y0=y_u, y1=y_u + 0.5 * s0 * L1, from_lane=path.to_lane, to_lane=int(to_lane),
                              design_speed_mps=v, t0=float(t), slope0=s0, curv0=c0)

    lo, hi = v * ARREST_T_MIN_S, v * ARREST_T_MAX_S
    if arrest_for(hi).peak_lateral_accel(v) > bound:
        L1 = hi
    elif arrest_for(lo).peak_lateral_accel(v) <= bound:
        L1 = lo
    else:
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if arrest_for(mid).peak_lateral_accel(v) <= bound:
                hi = mid
            else:
                lo = mid
        L1 = hi
    arrest = arrest_for(L1)
    L2 = length_from_budget(abs(float(y_target) - arrest.y1), float(a_path_mps2), v)
    if not math.isfinite(L2):
        L2 = v * ARREST_T_MAX_S
    back = LaneChangePath.minimum_jerk(arrest.u0 + arrest.length_m, arrest.y1, float(y_target), L2, path.to_lane, int(to_lane), design_speed_mps=v, t0=float(t))
    return TwoPhaseReturnPath(arrest=arrest, back=back)


def path_curvature_over_horizon(path: Optional[LaneChangePath], u: float, distances_m: Sequence[float]) -> Optional[list]:
    """The path's curvature at each horizon distance d ahead of the car (station u + d). None when idle."""
    if path is None or not path.active(u):
        return None
    return [path.curvature(float(u) + float(d)) for d in distances_m]


def apply_to_reference(reference_point: Dict[str, Any], path: Optional[LaneChangePath], u: float) -> float:
    """Add the path's curvature to the reference point's at-car curvature and its signed horizon (both LMPC feedforward sources). Returns
    the at-car curvature added (0.0 when idle). The offset and heading are applied where those quantities are formed (the lane reference
    helper and the heading helpers) so every writer reads one path."""
    # The regime router asks whether the ROAD is too curved for LMPC. Retain
    # that independent geometry before adding maneuver curvature to the shared
    # actuator reference. These owned fields must not survive an idle path.
    reference_point.pop('road_curvature_horizon_signed', None)
    reference_point.pop('road_curvature_horizon_distances', None)
    if path is None or not path.active(u):
        return 0.0
    k = path.curvature(u)
    cur = reference_point.get("curvature")
    if isinstance(cur, (int, float)) and math.isfinite(float(cur)):
        reference_point["curvature"] = float(cur) + k
    else:
        reference_point["curvature"] = k
    hs = reference_point.get("curvature_horizon_signed")
    hd = reference_point.get("curvature_horizon_distances")
    if hs is not None and hd is not None and len(hs) == len(hd) and len(hs) > 0:
        reference_point['road_curvature_horizon_signed'] = [float(a) for a in hs]
        reference_point['road_curvature_horizon_distances'] = [float(d) for d in hd]
        add = path_curvature_over_horizon(path, u, hd)
        reference_point["curvature_horizon_signed"] = [float(a) + float(b) for a, b in zip(hs, add)]
    return k
