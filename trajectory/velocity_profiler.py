"""
Velocity profiler: pre-computed speed profile over a reference path.

Replaces the reactive curve preview / curve cap / anticipation score chain
with a physics-based forward+backward kinematic pass over track geometry.

Algorithm (3-pass):
  1. Curvature-limited: v(s) = sqrt(a_lat_max / κ(s)) at each station
  2. Backward pass: enforce braking feasibility from upcoming constraints
  3. Forward pass: enforce acceleration feasibility from current speed

The result is a dense (station, speed) array that the controller indexes
by odometer each frame. ACC / lead-vehicle constraints are injected as
additional v_max(s) bounds and the profile is rebuilt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


G = 9.81  # m/s²
MPH_TO_MPS = 0.44704


def _posted_speed_mps(values: dict, mph_aliases: tuple[str, ...]) -> Optional[float]:
    # Native TrackLoader accepts both canonical units in authoring order.
    # Preserve the historical mph aliases when neither canonical key is given.
    result = None
    for key, value in values.items():
        if value is not None and key in ("speed_limit", "speed_limit_mph"):
            result = float(value) * (MPH_TO_MPS if key == "speed_limit_mph" else 1.0)
    if result is None:
        for key in mph_aliases:
            if values.get(key) is not None:
                return float(values[key]) * MPH_TO_MPS
    return result


def posted_limits_from_track_config(cfg: dict) -> list[dict]:
    """Per-segment posted speed limits from a track YAML dict, as [{start_m, end_m, v_limit_mps}].

    Walks `segments` exactly like the orchestrator's curves loader (arc length = R·rad(angle), straight = length) so
    stations line up with the curvature list. Native canonical `speed_limit` is m/s and
    `speed_limit_mph` is mph; a positive segment limit overrides the road limit,
    including mixed units. Historical mph aliases remain supported.
    T-LONG-POSTED-LIMIT-NOT-IN-TARGET (2026-11-08): until then the posted limit never entered the owner chain.
    """
    cfg = cfg or {}
    default_limit = _posted_speed_mps(cfg, ("target_speed_mph", "default_speed_mph"))
    limits: list[dict] = []
    cursor = 0.0
    for segment in cfg.get("segments", []) or []:
        seg = segment or {}
        seg_type = str(seg.get("type", "straight")).strip().lower()
        if seg_type == "arc":
            radius_m = float(seg.get("radius", 0.0) or 0.0)
            angle_deg = float(seg.get("angle_deg", seg.get("angle", 0.0)) or 0.0)
            seg_len = max(0.0, abs(radius_m) * math.radians(abs(angle_deg)))
        else:
            seg_len = max(0.0, float(seg.get("length_m", seg.get("length", 0.0)) or 0.0))
        limit = _posted_speed_mps(seg, ("speed_mph", "target_speed_mph"))
        if limit is None or limit <= 0.0:
            limit = default_limit
        if limit is not None and limit > 0.0 and seg_len > 0.0:
            limits.append({"start_m": float(cursor), "end_m": float(cursor + seg_len),
                           "v_limit_mps": limit})
        cursor += seg_len
    return limits


@dataclass
class VelocityProfilerConfig:
    """Physics parameters for profile construction."""

    a_lat_max_mps2: float      # lateral accel budget (m/s²), e.g. 0.20g * 9.81
    a_lon_accel_mps2: float    # max longitudinal acceleration (forward pass)
    a_lon_brake_mps2: float    # max comfortable braking (backward pass)
    v_max_mps: float           # global speed limit (from target_speed)
    min_speed_mps: float       # floor speed (comfort_governor_min_speed)
    sample_spacing_m: float    # profile resolution (from track YAML)
    # T-LONG-POSTED-LIMIT-NOT-IN-TARGET (2026-11-08): when True, the per-segment posted limit v_lim(s) from the track YAML is a
    # per-station ceiling in Pass 1 (the backward pass then shapes the approach to a lower posted segment at a_lon_brake).
    # False = legacy: the only ceiling is v_max_mps (the config target) and Unity's CarController clamp supplies compliance.
    posted_limit_ceiling: bool = False
    # Derived from the active SpeedPlanner's existing jerk limits, not a
    # second comfort setting. Zero preserves the legacy kinematic profile.
    j_lon_brake_mps3: float = 0.0


@dataclass
class VelocityProfile:
    """Pre-computed speed profile over a reference path."""

    stations_m: np.ndarray     # (N,) monotonic station values
    speeds_mps: np.ndarray     # (N,) target speed at each station
    total_length_m: float
    is_loop: bool

    # Diagnostics (same shape as stations_m)
    kappa_abs: np.ndarray      # (N,) absolute curvature at each station
    v_curvature: np.ndarray    # (N,) curvature-only speed (before kinematic passes)
    v_limit: Optional[np.ndarray] = None   # (N,) posted-limit ceiling per station (None when not applied)


class VelocityProfiler:
    """Builds and queries a velocity profile from track geometry."""

    def __init__(self, config: VelocityProfilerConfig) -> None:
        self.config = config

    # ------------------------------------------------------------------
    # Profile construction
    # ------------------------------------------------------------------

    def build_profile(
        self,
        curves: list[dict],
        total_length_m: float,
        is_loop: bool,
        limits: Optional[list[dict]] = None,
    ) -> VelocityProfile:
        """Build a velocity profile from track curve segments.

        Args:
            curves: list of dicts with keys {start_m, end_m, curvature_abs, direction_sign}.
                    Only arc segments; straights are implicit (κ=0).
            total_length_m: total track length in metres.
            is_loop: whether the track loops back to the start.
            limits: optional posted-limit segments {start_m, end_m, v_limit_mps} (posted_limits_from_track_config);
                    applied as a per-station ceiling only when config.posted_limit_ceiling is True.

        Returns:
            VelocityProfile with dense (station, speed) arrays.
        """
        cfg = self.config
        ds = cfg.sample_spacing_m

        # --- Pass 0: build station + curvature arrays ---
        n = max(2, int(math.ceil(total_length_m / ds)) + 1)
        stations = np.linspace(0.0, total_length_m, n)
        if cfg.posted_limit_ceiling and limits and cfg.j_lon_brake_mps3 > 0.0:
            # Keep physical limit boundaries even at non-grid stations.
            boundaries = [float(c[key]) for c in limits for key in ("start_m", "end_m")
                          if 0.0 <= float(c[key]) <= total_length_m]
            stations = np.unique(np.r_[stations, boundaries])
        kappa = self._sample_curvature(stations, curves)

        # --- Pass 1: curvature-limited speed ---
        # v = sqrt(a_lat / κ), clamped to [min_speed, v_max]
        safe_kappa = np.maximum(kappa, 1e-6)
        v_curv = np.sqrt(cfg.a_lat_max_mps2 / safe_kappa)
        v_curv = np.clip(v_curv, cfg.min_speed_mps, cfg.v_max_mps)
        # On straights (κ ≈ 0) the sqrt blows up → already clamped to v_max
        v = v_curv.copy()

        # --- Pass 1b: posted-limit ceiling v_lim(s) (T-LONG-POSTED-LIMIT-NOT-IN-TARGET, 2026-11-08) ---
        # The posted limit is the same object as v_max — a ceiling — indexed by station. Passes 2–3 then shape the
        # approach to a lower posted segment with the same comfort decel they use for curves.
        v_limit: Optional[np.ndarray] = None
        if getattr(cfg, "posted_limit_ceiling", False) and limits:
            v_limit = self._sample_limits(stations, limits, cfg.v_max_mps)
            v = np.minimum(v, v_limit)
            if cfg.j_lon_brake_mps3 > 0.0:
                v = self._posted_braking_approaches(v, stations, v_limit, total_length_m, is_loop)

        # --- Pass 2: backward pass (braking feasibility) ---
        v = self._backward_pass(v, stations, cfg.a_lon_brake_mps2, is_loop)

        # --- Pass 3: forward pass (acceleration feasibility) ---
        v = self._forward_pass(v, stations, cfg.a_lon_accel_mps2, is_loop)

        return VelocityProfile(
            stations_m=stations,
            speeds_mps=v,
            total_length_m=total_length_m,
            is_loop=is_loop,
            kappa_abs=kappa,
            v_curvature=v_curv,
            v_limit=v_limit,
        )

    # ------------------------------------------------------------------
    # Runtime lookup
    # ------------------------------------------------------------------

    def lookup_speed(self, profile: VelocityProfile, odometer_m: float) -> float:
        """Interpolate the target speed at the odometer station."""
        return self.lookup_speed_and_accel(profile, odometer_m)[0]

    def lookup_speed_and_accel(
        self, profile: VelocityProfile, odometer_m: float
    ) -> tuple[float, float]:
        """Return v(s) and its tangential acceleration v(s) * dv/ds.

        Use the same segment for both, including the outgoing segment at
        interior knots. Outside the sampled span the speed is constant.
        """
        s = odometer_m
        if profile.is_loop and profile.total_length_m > 0:
            s = s % profile.total_length_m

        stations = profile.stations_m
        speeds = profile.speeds_mps

        # Clamp to profile range
        if s < stations[0]:
            return float(speeds[0]), 0.0
        if s >= stations[-1]:
            return float(speeds[-1]), 0.0

        # Binary search + linear interpolation
        idx = int(np.searchsorted(stations, s, side="right")) - 1
        s0, s1 = stations[idx], stations[idx + 1]
        v0, v1 = speeds[idx], speeds[idx + 1]
        if s1 <= s0:
            return float(v0), 0.0
        t = (s - s0) / (s1 - s0)
        speed = float(v0 + t * (v1 - v0))
        return speed, float(speed * (v1 - v0) / (s1 - s0))

    def lookup_limit(self, profile: VelocityProfile, odometer_m: float) -> float:
        """Posted-limit ceiling v_lim at a station (NaN when the profile carries none). Step function, no interpolation:
        a posted limit changes at a segment boundary, it does not ramp."""
        if profile.v_limit is None:
            return float("nan")
        s = odometer_m
        if profile.is_loop and profile.total_length_m > 0:
            s = s % profile.total_length_m
        stations = profile.stations_m
        idx = int(np.searchsorted(stations, s, side="right")) - 1
        idx = max(0, min(idx, len(stations) - 1))
        return float(profile.v_limit[idx])

    # ------------------------------------------------------------------
    # Dynamic constraint (ACC / lead vehicle)
    # ------------------------------------------------------------------

    def rebuild_with_constraint(
        self,
        base_profile: VelocityProfile,
        constraint_station_m: float,
        constraint_speed_mps: float,
        *,
        vectorized_open_profile: bool = False,
    ) -> VelocityProfile:
        """Rebuild profile with an additional speed constraint (e.g. lead vehicle).

        Inserts v_max = min(v_existing, constraint_speed) at the constraint
        station, then re-runs backward+forward passes.
        """
        cfg = self.config
        v = base_profile.speeds_mps.copy()
        stations = base_profile.stations_m

        # Apply point constraint (spread over a small window for smoothness)
        s = constraint_station_m
        if base_profile.is_loop and base_profile.total_length_m > 0:
            s = s % base_profile.total_length_m
        idx = int(np.searchsorted(stations, s, side="right")) - 1
        idx = max(0, min(idx, len(v) - 1))
        v[idx] = min(v[idx], max(0.0, constraint_speed_mps))

        # Re-run kinematic passes
        if vectorized_open_profile:
            if (base_profile.is_loop or cfg.a_lon_brake_mps2 <= 0
                    or cfg.a_lon_accel_mps2 <= 0 or len(v) < 2
                    or not np.all(np.isfinite(stations)) or not np.all(np.diff(stations) > 0)
                    or not np.all(np.isfinite(v)) or not np.all(v >= 0)):
                raise ValueError("Vectorized rebuild requires a finite open monotone profile")
            # The same recurrences in squared speed: a suffix/prefix minimum
            # propagates every constraint exactly as the scalar passes do.
            # Use relative stations to reduce cancellation at large odometers.
            distance = stations - stations[0]
            brake = 2.0 * cfg.a_lon_brake_mps2 * distance
            squared = np.minimum.accumulate((v * v + brake)[::-1])[::-1] - brake
            accel = 2.0 * cfg.a_lon_accel_mps2 * distance
            squared = np.minimum.accumulate(np.maximum(0.0, squared) - accel) + accel
            v = np.sqrt(np.maximum(0.0, squared))
        else:
            v = self._backward_pass(v, stations, cfg.a_lon_brake_mps2, base_profile.is_loop)
            v = self._forward_pass(v, stations, cfg.a_lon_accel_mps2, base_profile.is_loop)

        return VelocityProfile(
            stations_m=stations.copy(),
            speeds_mps=v,
            total_length_m=base_profile.total_length_m,
            is_loop=base_profile.is_loop,
            kappa_abs=base_profile.kappa_abs,
            v_curvature=base_profile.v_curvature,
            v_limit=base_profile.v_limit,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _posted_braking_approaches(self, speeds, stations, limits, total_length, is_loop):
        """Lower the existing ceiling on approaches to posted-limit reductions.

        Each approach starts/ends at zero acceleration and uses the existing
        comfortable deceleration and the planner's guaranteed jerk allowance.
        Other constraints still take their minimum and the original kinematic
        passes still run; this is not an independent runtime speed owner.
        """
        cfg = self.config
        if not (math.isfinite(cfg.j_lon_brake_mps3) and cfg.j_lon_brake_mps3 > 0
                and math.isfinite(cfg.a_lon_brake_mps2) and cfg.a_lon_brake_mps2 > 0):
            raise ValueError("Posted braking requires finite positive acceleration and jerk limits")
        result = speeds.copy()
        drops = [(float(stations[i]), float(limits[i - 1]), float(limits[i]))
                 for i in range(1, len(stations)) if limits[i] < limits[i - 1]]
        if is_loop and total_length > 0 and limits[0] < limits[-1]:
            drops.append((0.0, float(limits[-1]), float(limits[0])))
        for boundary, before, after in drops:
            distance = boundary - stations
            if is_loop and total_length > 0:
                distance = np.mod(distance, total_length)
            mask = distance >= 0
            ceiling = self._braking_approach_speed(before, after, cfg.a_lon_brake_mps2,
                                                   cfg.j_lon_brake_mps3, distance[mask])
            result[mask] = np.minimum(result[mask], ceiling)
        return result

    @staticmethod
    def _braking_approach_speed(before, after, brake, jerk, distance_remaining):
        """Invert the analytic three-phase (-jerk, hold, +jerk) braking path."""
        delta = before - after
        ramp = min(brake / jerk, math.sqrt(delta / jerk))
        peak = jerk * ramp
        hold = max(0.0, delta / peak - ramp)
        duration = 2 * ramp + hold
        length = .5 * (before + after) * duration
        v1 = before - .5 * jerk * ramp ** 2
        s1 = before * ramp - jerk * ramp ** 3 / 6
        v2 = v1 - peak * hold
        s2 = s1 + v1 * hold - .5 * peak * hold ** 2

        def at(time):
            t1 = np.minimum(time, ramp)
            t2 = np.clip(time - ramp, 0, hold)
            t3 = np.clip(time - ramp - hold, 0, ramp)
            station = (before * t1 - jerk * t1 ** 3 / 6
                       + v1 * t2 - .5 * peak * t2 ** 2
                       + v2 * t3 - .5 * peak * t3 ** 2 + jerk * t3 ** 3 / 6)
            speed = before - .5 * jerk * t1 ** 2 - peak * t2 - peak * t3 + .5 * jerk * t3 ** 2
            return station, speed

        travelled = np.clip(length - distance_remaining, 0, length)
        low, high = np.zeros_like(travelled), np.full_like(travelled, duration)
        # Monotone distance, including a zero-speed endpoint. Forty bisections
        # keep inversion error below native float station precision.
        for _ in range(40):
            mid = .5 * (low + high)
            below = at(mid)[0] < travelled
            low = np.where(below, mid, low)
            high = np.where(below, high, mid)
        speed = at(.5 * (low + high))[1]
        return np.where(distance_remaining >= length, before,
                        np.where(distance_remaining <= 0, after, speed))

    @staticmethod
    def _sample_curvature(stations: np.ndarray, curves: list[dict]) -> np.ndarray:
        """Sample absolute curvature at each station from segment list.

        Segments are assumed non-overlapping and sorted by start_m.
        Stations not inside any arc segment get κ=0 (straight).
        """
        kappa = np.zeros(len(stations), dtype=np.float64)
        if not curves:
            return kappa

        # Build sorted arrays for vectorised lookup
        starts = np.array([c["start_m"] for c in curves], dtype=np.float64)
        ends = np.array([c["end_m"] for c in curves], dtype=np.float64)
        kappas = np.array([c["curvature_abs"] for c in curves], dtype=np.float64)

        # For each station, find which segment (if any) it falls in
        # searchsorted gives the index where station would be inserted into starts
        seg_idx = np.searchsorted(starts, stations, side="right") - 1

        for i in range(len(stations)):
            si = seg_idx[i]
            if 0 <= si < len(curves):
                if stations[i] < ends[si]:
                    kappa[i] = kappas[si]

        return kappa

    @staticmethod
    def _sample_limits(stations: np.ndarray, limits: list[dict], v_max: float) -> np.ndarray:
        """Posted-limit ceiling at each station; v_max where no segment covers the station."""
        v_lim = np.full(len(stations), float(v_max), dtype=np.float64)
        if not limits:
            return v_lim
        starts = np.array([c["start_m"] for c in limits], dtype=np.float64)
        ends = np.array([c["end_m"] for c in limits], dtype=np.float64)
        vals = np.array([c["v_limit_mps"] for c in limits], dtype=np.float64)
        seg_idx = np.searchsorted(starts, stations, side="right") - 1
        for i in range(len(stations)):
            si = seg_idx[i]
            if 0 <= si < len(limits) and stations[i] < ends[si] + 1e-9:
                v_lim[i] = min(vals[si], float(v_max))
        return v_lim

    @staticmethod
    def _backward_pass(
        v: np.ndarray,
        stations: np.ndarray,
        a_brake: float,
        is_loop: bool,
    ) -> np.ndarray:
        """Backward kinematic pass: enforce braking feasibility.

        v(i) = min(v(i), sqrt(v(i+1)² + 2·a_brake·Δs))
        """
        n = len(v)
        # Single backward sweep
        for i in range(n - 2, -1, -1):
            ds = stations[i + 1] - stations[i]
            v_brake_sq = v[i + 1] ** 2 + 2.0 * a_brake * ds
            if v_brake_sq > 0:
                v[i] = min(v[i], math.sqrt(v_brake_sq))

        # For loop tracks: one extra wrap (last → first boundary)
        if is_loop and n >= 2:
            ds_wrap = stations[-1] - stations[-2]  # approximate wrap spacing
            v_brake_sq = v[0] ** 2 + 2.0 * a_brake * ds_wrap
            if v_brake_sq > 0:
                v_from_wrap = math.sqrt(v_brake_sq)
                if v_from_wrap < v[-1]:
                    v[-1] = v_from_wrap
                    # Propagate backward one more full sweep
                    for i in range(n - 2, -1, -1):
                        ds = stations[i + 1] - stations[i]
                        v_brake_sq = v[i + 1] ** 2 + 2.0 * a_brake * ds
                        if v_brake_sq > 0:
                            v[i] = min(v[i], math.sqrt(v_brake_sq))

        return v

    @staticmethod
    def _forward_pass(
        v: np.ndarray,
        stations: np.ndarray,
        a_accel: float,
        is_loop: bool,
    ) -> np.ndarray:
        """Forward kinematic pass: enforce acceleration feasibility.

        v(i) = min(v(i), sqrt(v(i-1)² + 2·a_accel·Δs))
        """
        n = len(v)
        # Single forward sweep
        for i in range(1, n):
            ds = stations[i] - stations[i - 1]
            v_accel_sq = v[i - 1] ** 2 + 2.0 * a_accel * ds
            if v_accel_sq > 0:
                v[i] = min(v[i], math.sqrt(v_accel_sq))

        # For loop tracks: wrap from last → first
        if is_loop and n >= 2:
            ds_wrap = stations[1] - stations[0]  # approximate wrap spacing
            v_accel_sq = v[-1] ** 2 + 2.0 * a_accel * ds_wrap
            if v_accel_sq > 0:
                v_from_wrap = math.sqrt(v_accel_sq)
                if v_from_wrap < v[0]:
                    v[0] = v_from_wrap
                    # Propagate forward one more full sweep
                    for i in range(1, n):
                        ds = stations[i] - stations[i - 1]
                        v_accel_sq = v[i - 1] ** 2 + 2.0 * a_accel * ds
                        if v_accel_sq > 0:
                            v[i] = min(v[i], math.sqrt(v_accel_sq))

        return v
