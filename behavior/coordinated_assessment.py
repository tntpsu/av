"""Conditional common-timeline assessment of model motion and future error tubes.

Inputs are completed private predictions, production geometric paths and explicit
future error envelopes. Admission requires a separately qualified source-bound
envelope and existing owners.
"""
from dataclasses import dataclass
import math
import numpy as np

from av_stack.lane_change_reference import LaneChangePath, TwoPhaseReturnPath
from av_stack.lane_model import lane_center_offset
from behavior.lane_change import LaneChangeConfig, in_lane_path_fraction
from behavior.exit_yield import YieldActor
from behavior.maneuver_assessment import finite
from control.acc_controller import idm_acceleration
from behavior.actor_motion_kernel import native_validated_actors


@dataclass(frozen=True)
class ErrorEnvelope:
    horizon_s: float
    own_station_m: float
    own_station_rate_mps: float
    own_station_accel_mps2: float
    own_speed_mps: float
    own_speed_rate_mps2: float
    actor_station_m: float
    actor_station_rate_mps: float
    actor_station_accel_mps2: float
    actor_speed_mps: float
    actor_speed_rate_mps2: float

    def __post_init__(self):
        for value in self.__dict__.values():
            finite(value, 0)
        if self.horizon_s <= 0:
            raise ValueError("Positive qualified envelope horizon required")

    def at(self, time_s):
        if not 0 <= time_s <= self.horizon_s + 1e-8:
            raise ValueError("No extrapolation beyond envelope")
        return (
            self.own_station_m
            + self.own_station_rate_mps * time_s
            + self.own_station_accel_mps2 * time_s**2 / 2,
            self.own_speed_mps + self.own_speed_rate_mps2 * time_s,
            self.actor_station_m
            + self.actor_station_rate_mps * time_s
            + self.actor_station_accel_mps2 * time_s**2 / 2,
            self.actor_speed_mps + self.actor_speed_rate_mps2 * time_s,
        )


def polynomial_enclosure(coefficients):
    coefficients = tuple(float(v) for v in coefficients)
    derivative = tuple(i * coefficients[i] for i in range(1, len(coefficients)))
    roots = np.polynomial.polynomial.polyroots(derivative) if any(derivative) else []
    stationary = tuple(float(z.real) for z in roots if abs(z.imag) < 1e-8)

    def evaluate(x):
        result = 0.0
        for coefficient in reversed(coefficients):
            result = result * x + coefficient
        return result

    def enclose(start, end):
        values = [evaluate(start), evaluate(end)]
        values.extend(evaluate(x) for x in stationary if start < x < end)
        return min(values), max(values)

    return enclose


def quadratic_bounds(coefficients, start, end):
    a, b, c = coefficients

    def evaluate(x):
        return a + x * (b + c * x)

    values = [evaluate(start), evaluate(end)]
    if c and start < -b / (2 * c) < end:
        values.append(evaluate(-b / (2 * c)))
    return min(values), max(values)


def path_enclosures(path):
    parts = (path.arrest, path.back) if isinstance(path, TwoPhaseReturnPath) else (path,)
    result = []
    for part in parts:
        coefficients = part._coeffs()
        slope = tuple(i * coefficients[i] for i in range(1, len(coefficients)))
        second = tuple(i * slope[i] for i in range(1, len(slope)))
        result.append(
            (
                part,
                polynomial_enclosure(coefficients),
                polynomial_enclosure(slope),
                polynomial_enclosure(second),
            )
        )
    return result


def geometry_bounds(path, lower_s, upper_s, enclosures=None):
    """Continuous lateral range and derivative extrema, including phase joins."""
    offsets = [path.offset(lower_s), path.offset(upper_s)]
    max_slope = max_second = 0.0
    for part, offset_bound, slope_bound, second_bound in (
        path_enclosures(path) if enclosures is None else enclosures
    ):
        start = max(lower_s, part.u0)
        end = min(upper_s, part.u0 + part.length_m)
        if end < start:
            continue
        q0, q1 = start - part.u0, end - part.u0
        offsets.extend(offset_bound(q0, q1))
        max_slope = max(max_slope, *(abs(v) for v in slope_bound(q0, q1)))
        max_second = max(max_second, *(abs(v) for v in second_bound(q0, q1)))
    return min(offsets), max(offsets), max_slope, max_second


def body_half_extents(cfg, slope, lateral_bound_m):
    """One conservative rotated-body enclosure for timeline and source views."""
    return (4.43 / 2 + cfg.car_width_m / 2 * slope,
            cfg.car_width_m / 2 + 4.43 / 2 * slope + lateral_bound_m)


def _validated_point_python(point, lane_count):
    actors = []
    for actor in point["actors"]:
        if not isinstance(actor, (dict, YieldActor)):
            raise ValueError("Explicit evolving actor state required")
        a = actor if isinstance(actor, dict) else vars(actor)
        if (
            not isinstance(a["id"], str)
            or not a["id"]
            or type(a["lane"]) is not int
            or not 0 <= a["lane"] < lane_count
        ):
            raise ValueError("Actor outside identity/lane frame")
        for value in (a["station_m"], a["speed_mps"], a["desired_speed_mps"]):
            # The original strict finite/nonnegative check. Its converted
            # return value was unused; avoid three dispatches per actor/row.
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Explicit finite numbers required")
            if value < 0:
                raise ValueError("Input outside declared domain")
        actors.append(a)
    return dict(point, actors=actors)


def _validated_point(point, lane_count):
    actors = native_validated_actors(point['actors'], lane_count, YieldActor)
    if actors is None:
        return _validated_point_python(point, lane_count)
    return dict(point, actors=actors)


def _assess_timeline(
    *,
    first,
    stop_on_failure=False,
    path,
    envelope,
    cfg,
    lane_count,
    lane_width_m,
    lateral_bound_m,
    deadline_station_m,
    crossing_permitted,
    source_verified,
    free_flow_mps,
    straight_road,
    recovery=False,
    continuation=False,
    existing_acc_hold=False,
    response_domain=None
):
    """Assess actual model motion with evolving actor states on one timeline.

    A declared envelope is not its qualification: a separately source-bound
    holdout and runtime source/domain validation must authorize later use.
    """
    if source_verified is not True:
        raise ValueError("Current common source/frame must be verified")
    if straight_road is not True:
        raise ValueError("Curved-road composition is outside this model domain")
    if not isinstance(cfg, LaneChangeConfig):
        raise ValueError("Production lane-change configuration required")
    if not isinstance(path, (LaneChangePath, TwoPhaseReturnPath)):
        raise ValueError("Production path required")
    if not isinstance(envelope, ErrorEnvelope):
        raise ValueError("Explicit future error envelope required")
    if type(lane_count) is not int or lane_count < 2 or finite(lane_width_m, 0) <= 0:
        raise ValueError("Explicit straight-road lane frame required")
    finite(lateral_bound_m, 0)
    if finite(free_flow_mps, 0) <= 0:
        raise ValueError("Separate positive free-flow speed required")
    for value in (path.u0, path.length_m, path.y0, path.y1):
        finite(value)
    if path.length_m <= 0 or any(
        type(lane) is not int or not 0 <= lane < lane_count
        for lane in (path.from_lane, path.to_lane)
    ):
        raise ValueError("Path outside explicit lane frame")
    if type(crossing_permitted) is not bool:
        raise ValueError("Explicit mapped permission required")
    first = _validated_point(first, lane_count)
    if first['time_s'] != 0:
        raise ValueError("Complete motion timeline required")
    if stop_on_failure and (recovery or continuation or existing_acc_hold):
        raise ValueError("Early rejection is only for a new departure")
    truncated = False
    last_time = first['time_s']
    checks = {}

    def note(name, passed, reason, time_s=None):
        if name not in checks or checks[name]["status"] != "fail" and not passed:
            checks[name] = dict(status="pass" if passed else "fail", reason=reason, time_s=time_s)

    note("mapped_crossing", crossing_permitted, "existing_mapped_permission")
    note("body_clearance", True, "whole_interval_footprints")
    note("traffic_braking", True, "existing_idm_braking_limit")
    complete = target = None
    minimum_gap = minimum_braking = None
    maximum_lateral = 0.0
    path_end = path.u0 + path.length_m
    threshold = path.u0 + in_lane_path_fraction(cfg, lane_width_m) * path.length_m
    road_half = lane_count * lane_width_m / 2
    lane_centers = tuple(lane_center_offset(lane, lane_count, lane_width_m)
                         for lane in range(lane_count))
    initial_ids = [a["id"] for a in first["actors"]]
    enclosures = path_enclosures(path)
    if len(set(initial_ids)) != len(initial_ids):
        raise ValueError("Duplicate actor identity")
    before = first
    while True:
        after = yield
        if after is None:
            break
        after = _validated_point(after, lane_count)
        last_time = after['time_s']
        start, end = before["time_s"], after["time_s"]
        dt = end - start
        if not 0 < dt <= 0.2 + 1e-8:
            raise ValueError("Complete bounded prediction grid required")
        own_error, speed_error, actor_error, actor_speed_error = envelope.at(end)
        s0, s1 = before["station_m"], after["station_m"]
        v0, v1 = before["speed_mps"], after["speed_mps"]
        for value in (s0, s1, v0, v1):
            finite(value, 0)
        if s1 < s0 or not math.isclose(s1 - s0, (v0 + v1) * dt / 2, abs_tol=1e-7):
            raise ValueError("Inconsistent ego position/speed timeline")
        if target is None and s1 - own_error >= threshold:
            target = end
        if complete is None and s1 - own_error >= path_end:
            complete = end
        lo, hi, slope, _ = geometry_bounds(path, s0 - own_error, s1 + own_error, enclosures)
        half_long, half_lat = body_half_extents(cfg, slope, lateral_bound_m)
        lo, hi = lo - half_lat, hi + half_lat
        note(
            "road_body_clearance",
            lo >= -road_half and hi <= road_half,
            "continuous_rotated_body",
            start,
        )
        if recovery:
            center = lane_centers[path.to_lane]
            note(
                "recovery_lane_containment",
                lo >= center - lane_width_m / 2 and hi <= center + lane_width_m / 2,
                "whole_return_or_hold_stays_in_origin_lane",
                start,
            )
        accel = (v1 - v0) / dt
        vmax, vmin = max(v0, v1) + speed_error, max(0.0, min(v0, v1) - speed_error)
        # Preserve the existing planned-acceleration/tracking-reserve owner.
        # The error tube below bounds traffic/body/timing, while this check
        # assesses nominal model motion plus the existing tracking reserve.
        _, _, nominal_slope, nominal_second = geometry_bounds(path, s0, s1, enclosures)
        arrest = isinstance(path, TwoPhaseReturnPath) and s0 < path.back.u0
        reserve = 1.0 if arrest else 1 + cfg.tracking_overhead_ratio
        lateral = (nominal_second * max(v0, v1) ** 2 + nominal_slope * abs(accel)) * reserve
        budget = (
            (
                cfg.abort_lateral_accel_budget_mps2
                or cfg.path_accel_budget_mps2(cfg.lateral_accel_budget_mps2)
            )
            if arrest
            else cfg.lateral_accel_budget_mps2
        )
        maximum_lateral = max(maximum_lateral, lateral)
        note(
            "lateral_acceleration",
            lateral <= budget + 1e-8,
            "nominal_model_and_existing_phase_tracking_budget",
            start,
        )
        if not recovery:
            note(
                "normal_motion",
                not before.get("estop", False) and not after.get("estop", False),
                "no_predicted_estop_for_new_crossing",
                start,
            )
        if [a["id"] for a in before["actors"]] != initial_ids or [
            a["id"] for a in after["actors"]
        ] != initial_ids:
            raise ValueError("Actor identity changes inside prediction")
        for a, b in zip(before["actors"], after["actors"]):
            if response_domain is None:
                if a["lane"] != b["lane"] or a["desired_speed_mps"] != b["desired_speed_mps"]:
                    raise ValueError("Unsupported actor lane/desired-speed change")
                braking_preference=a["desired_speed_mps"]
            else:
                from behavior.response_braking import minimum_preference
                braking_preference=minimum_preference(response_domain,a,b,dt)
            center = lane_centers[a["lane"]]
            if hi < center - 1.0 or lo > center + 1.0:
                continue
            relative = (
                a["station_m"] - s0,
                (b["station_m"] - a["station_m"]) / dt - v0,
                -accel / 2,
            )
            rlo, rhi = quadratic_bounds(relative, 0, dt)
            center_gap = min(abs(rlo), abs(rhi)) if rlo * rhi > 0 else 0.0
            gap = center_gap - half_long - 4.5 / 2 - own_error - actor_error
            minimum_gap = gap if minimum_gap is None else min(minimum_gap, gap)
            note("body_clearance", gap > 0, "actor:" + a["id"], start)
            if gap <= 0:
                note("traffic_braking", False, "body_conflict:" + a["id"], start)
                continue
            avmin = max(0.0, min(a["speed_mps"], b["speed_mps"]) - actor_speed_error)
            avmax = max(a["speed_mps"], b["speed_mps"]) + actor_speed_error
            if rlo > 0:
                demand = idm_acceleration(cfg.idm, vmax, free_flow_mps, gap, vmax - avmin)
            else:
                demand = idm_acceleration(cfg.idm, avmax, braking_preference, gap, avmax - vmin)
            margin = demand + cfg.b_safe_mps2
            minimum_braking = margin if minimum_braking is None else min(minimum_braking, margin)
            note("traffic_braking", margin >= 0, "actor:" + a["id"], start)
        if stop_on_failure and any(v['status'] == 'fail' for v in checks.values()):
            truncated = True
            break
        if complete is not None and not recovery:
            break
        before = after
    if truncated:
        checks['remaining_assessment'] = dict(status='not_evaluated',
            reason='departure_already_blocked_by_existing_interval_check', time_s=last_time)
    else:
        if not recovery:
            note("profile_completion", complete is not None, "whole_selected_path_reached", complete)
        else:
            checks["profile_completion"] = dict(
                status="not_applicable",
                reason="bounded_return_or_safe_hold;no_departure_required",
                time_s=complete,
            )
        if not recovery:
            bar = cfg.max_duration_s - (
                cfg.in_time_margin_s if cfg.in_time_prediction == "idm_following" else 0.0
            )
            if not continuation:
                note(
                    "target_lane_time",
                    target is not None and target <= bar,
                    "unchanged_production_in_lane_ruler_and_bar",
                    target,
                )
            else:
                checks["target_lane_time"] = dict(
                    status="not_applicable",
                    reason="existing_commit_owns_original_time_budget",
                    time_s=target,
                )
            error = envelope.at(complete if complete is not None else last_time)[0]
            note(
                "deadline",
                deadline_station_m is not None and path_end + 4.43 / 2 + error <= deadline_station_m,
                "whole_body_before_decision",
            )
        if existing_acc_hold:
            # Canceling a lowering request while holding the original lane adds no
            # crossing or new braking demand. Existing ACC/stop remains the owner;
            # bounded whole-body clearance and containment above remain mandatory.
            # Crossing/return candidates retain the unchanged imposed-braking bar.
            checks["traffic_braking"] = dict(
                status="not_applicable",
                reason="cancel_adds_no_lowering_or_lane_exposure;existing_acc_stop_owner",
                time_s=None,
            )
    result = dict(
        schema_version="coupled_motion_assessment_v1",
        command_authority=False,
        qualified_for_admission=False,
        result="blocked"
        if any(v["status"] == "fail" for v in checks.values())
        else "conditional_pass",
        checks=checks,
        metrics=dict(
            completion_time_s=complete,
            target_lane_time_s=target,
            minimum_body_gap_lower_m=minimum_gap,
            minimum_braking_margin_lower_mps2=minimum_braking,
            lateral_acceleration_upper_mps2=maximum_lateral,
        ),
        missing_qualification=[
            "independent_future_error_holdout",
            "source_bound_runtime_admission",
            "fresh_physical_continuation_and_recovery",
        ],
    )
    if truncated:
        result.update(assessment_complete=False, assessment_interval_end_s=last_time)
    return result


class DepartureAssessment:
    """Consume the exact rollout intervals; a failed check grants no authority.

    Passing candidates retain the original full rollout and assessment result.
    This object belongs to one current immutable job, never a later epoch.
    """
    def __init__(self, **arguments):
        self.arguments = arguments
        self.machine = None
        self.result = None

    def interval(self, before, after):
        if self.machine is None:
            self.machine = _assess_timeline(first=before, stop_on_failure=True, **self.arguments)
            next(self.machine)
        if self.result is None:
            try:
                self.machine.send(after)
            except StopIteration as done:
                self.result = done.value
        else:
            # The original assessor validates every row, even after completion.
            _validated_point(after, self.arguments['lane_count'])
        return self.result is not None and self.result['result'] == 'blocked'

    def finish(self):
        if self.machine is None:
            raise ValueError('Complete motion timeline required')
        if self.result is None:
            try:
                self.machine.send(None)
            except StopIteration as done:
                self.result = done.value
        return self.result


def assess(
    *, prediction, path, envelope, cfg, lane_count, lane_width_m,
    lateral_bound_m, deadline_station_m, crossing_permitted, source_verified,
    free_flow_mps, straight_road, recovery=False, continuation=False,
    existing_acc_hold=False,response_domain=None,
):
    """Full diagnostic/replay assessment, including complete row validation."""
    arguments = dict(path=path, envelope=envelope, cfg=cfg, lane_count=lane_count,
        lane_width_m=lane_width_m, lateral_bound_m=lateral_bound_m,
        deadline_station_m=deadline_station_m, crossing_permitted=crossing_permitted,
        source_verified=source_verified, free_flow_mps=free_flow_mps,
        straight_road=straight_road, recovery=recovery, continuation=continuation,
        existing_acc_hold=existing_acc_hold,response_domain=response_domain)
    trace = list(prediction['trace'])
    if len(trace) < 2 or trace[0]['time_s'] != 0:
        raise ValueError('Complete motion timeline required')
    if arguments.get('existing_acc_hold', False) and not (
        arguments.get('recovery') is True
        and isinstance(arguments['path'], LaneChangePath)
        and arguments['path'].from_lane == arguments['path'].to_lane
        and arguments['path'].y0 == arguments['path'].y1
        and arguments['path'].slope0 == arguments['path'].curv0 == 0
        and prediction.get('future_yield_owner') == 'production_copy'
        and len(trace) >= 3
        and all(p.get('yield_state') == 'idle' for p in trace[1:-1])
    ):
        raise ValueError('Existing ACC hold requires a canceled production policy and constant lane')
    machine = _assess_timeline(first=trace[0], **arguments)
    next(machine)
    for index, after in enumerate([*trace[1:], None], start=1):
        try:
            machine.send(after)
        except StopIteration as done:
            # The machine validates every consumed endpoint. Preserve full
            # validation after path completion too, without validating the
            # same endpoint twice before assessment.
            for remaining in trace[index + 1:]:
                _validated_point(remaining, lane_count)
            return done.value
    raise AssertionError('Assessment did not terminate')
