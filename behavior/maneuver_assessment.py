"""Conditional reference-plan assessment. No planner state or command authority.

The ramp is the same explicit ramp for timing, clearance and acceleration.
Passing checks describe that reference under the declared actor model. They
cannot certify future tracking, traffic uncertainty, recovery or execution.
"""
from bisect import bisect_right
from dataclasses import dataclass, field
import math

import numpy as np

from av_stack.lane_change_reference import LaneChangePath
from av_stack.lane_model import lane_center_offset
from behavior.lane_change import LaneChangeConfig, PREDICT_DT_S, in_lane_path_fraction
from control.acc_controller import idm_acceleration


def finite(value, minimum=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Explicit finite numbers required")
    if minimum is not None and value < minimum:
        raise ValueError("Input outside declared domain")
    return float(value)


def bounds(coefficients, start, end):
    """Extrema of a polynomial on a closed interval, including interior roots."""
    derivative = np.polynomial.polynomial.polyder(coefficients)
    roots = np.polynomial.polynomial.polyroots(derivative) if np.any(derivative) else []
    points = [start, end] + [
        float(z.real) for z in roots if abs(z.imag) < 1e-8 and start < z.real < end
    ]
    values = np.polynomial.polynomial.polyval(points, coefficients)
    return float(min(values)), float(max(values))


@dataclass(frozen=True)
class SpeedKnot:
    time_s: float
    speed_mps: float
    acceleration_mps2: float


@dataclass(frozen=True)
class SpeedRamp:
    """Piecewise constant jerk; speed and distance are integrated exactly."""

    knots: tuple[SpeedKnot, ...]
    distances_m: tuple[float, ...] = field(init=False)

    def __post_init__(self):
        if not isinstance(self.knots, tuple) or len(self.knots) < 2:
            raise ValueError("An immutable, complete speed ramp is required")
        distance = [0.0]
        for k in self.knots:
            if not isinstance(k, SpeedKnot):
                raise ValueError("Explicit speed knots required")
            finite(k.time_s, 0)
            finite(k.speed_mps, 0)
            finite(k.acceleration_mps2)
        if self.knots[0].time_s != 0:
            raise ValueError("Ramp starts at zero relative time")
        for before, after in zip(self.knots, self.knots[1:]):
            dt = after.time_s - before.time_s
            if dt <= 0:
                raise ValueError("Strictly increasing ramp epochs required")
            jerk = (after.acceleration_mps2 - before.acceleration_mps2) / dt
            expected = before.speed_mps + before.acceleration_mps2 * dt + jerk * dt * dt / 2
            if not math.isclose(after.speed_mps, expected, rel_tol=1e-9, abs_tol=1e-8):
                raise ValueError("Speed and acceleration knots describe different futures")
            if bounds((before.speed_mps, before.acceleration_mps2, jerk / 2), 0, dt)[0] < -1e-9:
                raise ValueError("Ramp reverses between knots")
            distance.append(
                distance[-1]
                + before.speed_mps * dt
                + before.acceleration_mps2 * dt * dt / 2
                + jerk * dt**3 / 6
            )
        object.__setattr__(self, "distances_m", tuple(distance))

    def segment(self, index):
        k, end = self.knots[index : index + 2]
        dt = end.time_s - k.time_s
        jerk = (end.acceleration_mps2 - k.acceleration_mps2) / dt
        return k, dt, jerk

    def at(self, time_s):
        time_s = finite(time_s, 0)
        if time_s > self.knots[-1].time_s:
            raise ValueError("No extrapolation beyond the explicit profile")
        index = min(len(self.knots) - 2, bisect_right([k.time_s for k in self.knots], time_s) - 1)
        k, _, jerk = self.segment(index)
        dt = time_s - k.time_s
        speed = k.speed_mps + k.acceleration_mps2 * dt + jerk * dt * dt / 2
        distance = (
            self.distances_m[index]
            + k.speed_mps * dt
            + k.acceleration_mps2 * dt**2 / 2
            + jerk * dt**3 / 6
        )
        return distance, speed, k.acceleration_mps2 + jerk * dt

    def arrival(self, distance_m):
        distance_m = finite(distance_m, 0)
        if distance_m > self.distances_m[-1] + 1e-9:
            return None
        lo, hi = 0.0, self.knots[-1].time_s
        for _ in range(50):
            middle = (lo + hi) / 2
            if self.at(middle)[0] < distance_m:
                lo = middle
            else:
                hi = middle
        return hi

    def intervals(self):
        # Subdivide using the production prediction grid. Each subinterval is
        # still enclosed continuously; knots are retained exactly. A long
        # constant-speed segment must not become one giant lateral rectangle.
        for index in range(len(self.knots) - 1):
            knot, duration, jerk = self.segment(index)
            count = max(1, math.ceil(duration / PREDICT_DT_S))
            for part in range(count):
                start = knot.time_s + duration * part / count
                end = knot.time_s + duration * (part + 1) / count
                distance, speed, acceleration = self.at(start)
                yield SpeedKnot(start, speed, acceleration), end - start, jerk, distance


@dataclass(frozen=True)
class AssessmentActor:
    id: str
    lane: int
    station_m: float
    speed_mps: float
    desired_speed_mps: float
    station_bound_m: float
    speed_bound_mps: float
    # None means the future process envelope is unqualified, never zero.
    process_accel_bound_mps2: float | None = None
    length_m: float = 4.5
    width_m: float = 2.0


def unavailable(reason):
    return dict(
        schema_version="coupled_reference_assessment_v1",
        command_authority=False,
        whole_maneuver_feasibility="not_evaluated",
        profile_result="unavailable",
        reason=reason,
        checks={},
        metrics={},
    )


def assess(
    *,
    ramp,
    path,
    actors,
    cfg,
    lane_count,
    lane_width_m,
    station_bound_m,
    lateral_bound_m,
    deadline_station_m,
    crossing_permitted,
    source_verified,
    reference_accel_limit_mps2,
    reference_jerk_limit_mps3,
    free_flow_mps,
    own_process_accel_bound_mps2=None,
    straight_road=False
):
    """Conservative whole-interval checks of one adjacent, from-rest reference.

    Current error bounds are included, while missing future growth is labeled
    unknown. Frozen-current-velocity actor extrapolation is not a prediction
    of IDM reactions. All results remain non-authoritative and conditional.
    """
    if source_verified is not True:
        return unavailable("current_source_not_verified")
    if straight_road is not True:
        return unavailable("curved_road_composition_not_qualified")
    if (
        not isinstance(ramp, SpeedRamp)
        or not isinstance(path, LaneChangePath)
        or not isinstance(cfg, LaneChangeConfig)
    ):
        raise ValueError("Production path/config and explicit ramp required")
    if type(lane_count) is not int or lane_count < 2 or not isinstance(actors, tuple):
        raise ValueError("Declared immutable lane/actor inputs required")
    if any(type(lane) is not int for lane in (path.from_lane, path.to_lane)):
        raise ValueError("Explicit integer path lanes required")
    if (
        min(
            finite(cfg.car_width_m, 0),
            finite(cfg.max_duration_s, 0),
            finite(cfg.lateral_accel_budget_mps2, 0),
            finite(cfg.b_safe_mps2, 0),
        )
        <= 0
    ):
        raise ValueError("Existing positive vehicle/model limits required")
    finite(cfg.tracking_overhead_ratio, 0)
    finite(cfg.in_time_margin_s, 0)
    if cfg.in_time_prediction not in ("idm_following", "commit_speed"):
        raise ValueError("Unknown production in-time model")
    width = finite(lane_width_m, 0)
    if width <= 0 or not (0 <= path.from_lane < lane_count and 0 <= path.to_lane < lane_count):
        raise ValueError("Invalid lane geometry")
    if abs(path.from_lane - path.to_lane) != 1 or path.slope0 != 0 or path.curv0 != 0:
        return unavailable("adjacent_from_rest_path_required")
    for value in (path.u0, path.length_m, path.y0, path.y1, path.design_speed_mps):
        finite(value)
    if path.length_m <= 0 or path.design_speed_mps <= 0:
        raise ValueError("Positive path length/design speed required")
    for lane, y in ((path.from_lane, path.y0), (path.to_lane, path.y1)):
        if not math.isclose(y, lane_center_offset(lane, lane_count, width), abs_tol=1e-8):
            raise ValueError("Path and actor lane frames differ")
    sb, lb = finite(station_bound_m, 0), finite(lateral_bound_m, 0)
    deadline = finite(deadline_station_m, 0)
    free_flow = finite(free_flow_mps, 0)
    if free_flow <= 0:
        raise ValueError("Separate positive ego free-flow input required")
    accel_limit = finite(reference_accel_limit_mps2, 0)
    jerk_limit = finite(reference_jerk_limit_mps3, 0)
    if min(accel_limit, jerk_limit) <= 0 or type(crossing_permitted) is not bool:
        raise ValueError("Existing positive limits and explicit crossing permission required")
    if own_process_accel_bound_mps2 is not None:
        finite(own_process_accel_bound_mps2, 0)
    ids = set()
    for actor in actors:
        if (
            not isinstance(actor, AssessmentActor)
            or not isinstance(actor.id, str)
            or not actor.id.strip()
            or actor.id in ids
        ):
            raise ValueError("Complete unique actor identities required")
        ids.add(actor.id)
        if type(actor.lane) is not int or not 0 <= actor.lane < lane_count:
            raise ValueError("Actor outside the common lane frame")
        for value in (
            actor.station_m,
            actor.speed_mps,
            actor.desired_speed_mps,
            actor.station_bound_m,
            actor.speed_bound_mps,
            actor.length_m,
            actor.width_m,
        ):
            finite(value, 0)
        if min(actor.length_m, actor.width_m) <= 0:
            raise ValueError("Explicit positive actor footprint required")
        if actor.process_accel_bound_mps2 is not None:
            finite(actor.process_accel_bound_mps2, 0)
    checks = {}

    def note(name, passed, reason, time_s=None):
        old = checks.get(name)
        if old is None or old["status"] != "fail" and not passed:
            checks[name] = dict(status="pass" if passed else "fail", reason=reason, time_s=time_s)

    note("mapped_crossing", crossing_permitted, "declared_map_crossing")
    completion = ramp.arrival(path.length_m)
    note("profile_completion", completion is not None, "explicit_profile_reaches_path_end")
    note(
        "deadline",
        path.u0 + path.length_m + sb + 4.43 / 2 <= deadline,
        "whole_reference_body_before_decision_station",
    )
    note("reference_body_clearance", True, "whole_interval_footprints")
    note("traffic_braking", True, "existing_idm_braking_limit")
    note("lateral_acceleration", True, "path_speed_and_acceleration_with_tracking_reserve")
    note("reference_acceleration", True, "existing_longitudinal_reference_limit")
    note("reference_jerk", True, "existing_longitudinal_reference_limit")
    note("road_body_clearance", True, "whole_interval_body_inside_declared_road")
    coefficients = path._coeffs()
    slope_coeff = np.polynomial.polynomial.polyder(coefficients)
    rate_coeff = np.polynomial.polynomial.polyder(slope_coeff)
    minimum_gap = None
    minimum_braking = None
    max_lateral = 0.0
    target_time = None
    end_time = completion if completion is not None else ramp.knots[-1].time_s
    # Track suffix containment: an early numerical touch is not completion.
    target_intervals = []
    for k, duration, jerk, s0 in ramp.intervals():
        if k.time_s >= end_time:
            break
        duration = min(duration, end_time - k.time_s)
        end = k.time_s + duration
        travel = (s0, k.speed_mps, k.acceleration_mps2 / 2, jerk / 6)
        s1 = float(np.polynomial.polynomial.polyval(duration, travel))
        vmin, vmax = bounds((k.speed_mps, k.acceleration_mps2, jerk / 2), 0, duration)
        amax = max(abs(k.acceleration_mps2), abs(k.acceleration_mps2 + jerk * duration))
        note(
            "reference_acceleration",
            amax <= accel_limit + 1e-8,
            "existing_longitudinal_reference_limit",
            k.time_s,
        )
        note(
            "reference_jerk",
            abs(jerk) <= jerk_limit + 1e-8,
            "existing_longitudinal_reference_limit",
            k.time_s,
        )
        q0, q1 = min(s0, path.length_m), min(s1, path.length_m)
        ymin, ymax = bounds(coefficients, q0, q1)
        slopes = bounds(slope_coeff, q0, q1)
        slope = max(abs(v) for v in slopes)
        second = max(abs(v) for v in bounds(rate_coeff, q0, q1))
        own_growth = (
            0.0
            if own_process_accel_bound_mps2 is None
            else own_process_accel_bound_mps2 * end**2 / 2
        )
        half_long = 4.43 / 2 + cfg.car_width_m / 2 * slope
        # sin(atan(slope)) <= abs(slope); cos <= 1: conservative rectangle.
        half_lat = cfg.car_width_m / 2 + 4.43 / 2 * slope + lb
        lower, upper = ymin - half_lat, ymax + half_lat
        road_half = lane_count * width / 2
        note(
            "road_body_clearance",
            lower >= -road_half and upper <= road_half,
            "whole_interval_body_inside_declared_road",
            k.time_s,
        )
        target_center = lane_center_offset(path.to_lane, lane_count, width)
        target_intervals.append(
            (
                k.time_s,
                end,
                lower >= target_center - width / 2 and upper <= target_center + width / 2,
            )
        )
        # y(t)'' = y(s)'' v(t)^2 + y(s)' a(t). Keeping independent extrema
        # sacrifices cancellation, yielding an upper bound for the interval.
        lateral = (second * vmax**2 + slope * amax) * (1 + cfg.tracking_overhead_ratio)
        max_lateral = max(max_lateral, lateral)
        note(
            "lateral_acceleration",
            lateral <= cfg.lateral_accel_budget_mps2 + 1e-8,
            "path_speed_and_acceleration_with_tracking_reserve",
            k.time_s,
        )
        for actor in actors:
            center = lane_center_offset(actor.lane, lane_count, width)
            if upper < center - actor.width_m / 2 or lower > center + actor.width_m / 2:
                continue
            relative = (
                actor.station_m + actor.speed_mps * k.time_s - path.u0 - s0,
                actor.speed_mps - k.speed_mps,
                -k.acceleration_mps2 / 2,
                -jerk / 6,
            )
            rmin, rmax = bounds(relative, 0, duration)
            growth = (
                0.0
                if actor.process_accel_bound_mps2 is None
                else actor.process_accel_bound_mps2 * end**2 / 2
            )
            error = sb + own_growth + actor.station_bound_m + actor.speed_bound_mps * end + growth
            center_gap = min(abs(rmin), abs(rmax)) if rmin * rmax > 0 else 0.0
            gap = center_gap - half_long - actor.length_m / 2 - error
            minimum_gap = gap if minimum_gap is None else min(minimum_gap, gap)
            note("reference_body_clearance", gap > 0, "whole_interval_actor:" + actor.id, k.time_s)
            if gap <= 0:
                note("traffic_braking", False, "body_conflict_actor:" + actor.id, k.time_s)
                continue
            speed_error = actor.speed_bound_mps + (actor.process_accel_bound_mps2 or 0) * end
            own_speed_error = (own_process_accel_bound_mps2 or 0) * end
            if rmin > 0:
                leader_v = max(0.0, actor.speed_mps - speed_error)
                ego_v = vmax + own_speed_error
                demand = idm_acceleration(cfg.idm, ego_v, free_flow, gap, ego_v - leader_v)
            else:
                follower_v = actor.speed_mps + speed_error
                demand = idm_acceleration(
                    cfg.idm,
                    follower_v,
                    actor.desired_speed_mps,
                    gap,
                    follower_v - max(0, vmin - own_speed_error),
                )
            margin = demand + cfg.b_safe_mps2
            minimum_braking = margin if minimum_braking is None else min(minimum_braking, margin)
            note("traffic_braking", margin >= 0, "whole_interval_actor:" + actor.id, k.time_s)
    for start, end, inside in reversed(target_intervals):
        if not inside:
            break
        target_time = start
    bar = cfg.max_duration_s - (
        cfg.in_time_margin_s if cfg.in_time_prediction == "idm_following" else 0
    )
    # Preserve the existing owner's in-lane ruler and timing bar. Rotated-body
    # containment is a separate occupancy measurement, never a new time veto.
    criterion_time = ramp.arrival(in_lane_path_fraction(cfg, width) * path.length_m)
    note(
        "target_lane_time",
        criterion_time is not None and criterion_time <= bar,
        "production_in_lane_ruler_on_explicit_speed_profile",
        criterion_time,
    )
    qualified_growth = own_process_accel_bound_mps2 is not None and all(
        a.process_accel_bound_mps2 is not None for a in actors
    )
    checks["future_error_growth"] = dict(
        status="pass" if qualified_growth else "not_evaluated",
        reason="caller_declared_bounds" if qualified_growth else "future_process_bounds_missing",
    )
    for name in ("vehicle_speed_tracking", "recovery", "execution_confirmation"):
        checks[name] = dict(status="not_evaluated", reason="outside_reference_assessment_scope")
    return dict(
        schema_version="coupled_reference_assessment_v1",
        command_authority=False,
        whole_maneuver_feasibility="not_evaluated",
        profile_result="blocked"
        if any(v["status"] == "fail" for v in checks.values())
        else "conditional_pass",
        prediction_model="explicit_ego_ramp_frozen_current_actor_velocity",
        body_model="conservative_rotated_rectangle_on_straight_road",
        checks=checks,
        metrics=dict(
            completion_time_s=completion,
            target_lane_time_s=criterion_time,
            whole_body_target_time_upper_s=target_time,
            in_time_bar_s=bar,
            completion_station_m=path.u0 + path.length_m,
            minimum_body_gap_lower_m=minimum_gap,
            minimum_braking_margin_lower_mps2=minimum_braking,
            lateral_acceleration_upper_mps2=max_lateral,
        ),
    )
