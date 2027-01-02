"""Private coupled rollout of production speed owners and supported IDM actors.

This predicts model response, not command authority. Calibration, future error
bounds and recovery qualification are separate requirements for admission.
No scenario profiles or future recorded values are accepted by this interface.
"""
from bisect import bisect_right
import collections
from copy import deepcopy
from dataclasses import dataclass, replace
import math

from av_stack.lane_change_reference import LaneChangePath, TwoPhaseReturnPath
from av_stack.lane_model import lane_center_offset
from behavior.exit_yield import ExitYieldPlanner, YieldActor
from behavior.lane_change import LaneChangeConfig, PREDICT_DT_S, PREDICT_HORIZON_S
from control.acc_controller import idm_acceleration
from control.longitudinal_plant import PointMassPlant
from behavior.actor_motion_kernel import native_step

# Existing private-player producer, AVBridge.cs: radarMaxRangeM. This is
# source-bound in the model identity and native acquisition manifest. The
# ACC controller's detection_range_m is a different controller parameter.
NATIVE_RADAR_MAX_RANGE_M = 250.0
NATIVE_RADAR_ASSOCIATION_HALF_ANGLE_DEG = 12.0
NATIVE_RADAR_HEADING_DELTA_MAX_DEG = 60.0
NATIVE_RADAR_MIN_ARC_AHEAD_M = 1.0
NATIVE_EGO_HALF_WIDTH_M = 0.95
NATIVE_EGO_HALF_LENGTH_M = 4.43 / 2


def predicted_forward_radar(actors, station, speed, offset, heading, lane_count, lane_width, target_lane):
    """Noise-free AVBridge return for the supported straight, level road frame.

    Native selection precedes visibility: an out-of-cone closest candidate
    produces no return rather than a fallback to another visible actor. Both
    body-occupied and selected lanes are candidates. Within this2D domain, the
    native hold cannot extend the12-degree association cone: its azimuth
    confidence beyond12degrees is below0.35 with18-degree scaling. Random
    sensor noise and future tracking error retain their qualified envelopes.
    """
    body_half_width = (NATIVE_EGO_HALF_WIDTH_M * abs(math.cos(heading))
                       + NATIVE_EGO_HALF_LENGTH_M * abs(math.sin(heading)))
    front = min((a for a in actors if a.station_m > station and
                 (a.lane == target_lane or
                  abs(offset-lane_center_offset(a.lane,lane_count,lane_width))
                  < lane_width/2 + body_half_width)),
                key=lambda a:a.station_m, default=None)
    empty = dict(radar_fwd_detected=False,radar_fwd_distance_m=0.,
                 radar_fwd_range_rate_mps=0.,radar_fwd_snr=0.)
    if front is None:
        return empty
    ds = front.station_m-station
    lateral = lane_center_offset(front.lane,lane_count,lane_width)-offset
    distance = math.hypot(ds,lateral)
    heading = (heading+math.pi)%(2*math.pi)-math.pi
    azimuth = math.atan2(lateral,ds)-heading
    if (ds <= NATIVE_RADAR_MIN_ARC_AHEAD_M or distance > NATIVE_RADAR_MAX_RANGE_M
            or abs(heading) > math.radians(NATIVE_RADAR_HEADING_DELTA_MAX_DEG)
            or abs(azimuth) > math.radians(NATIVE_RADAR_ASSOCIATION_HALF_ANGLE_DEG)):
        return empty
    return dict(radar_fwd_detected=True,radar_fwd_distance_m=distance,
                radar_fwd_range_rate_mps=speed-front.speed_mps*math.cos(heading),
                radar_fwd_snr=900./max(.1,distance*distance))


def number(value, *, nonnegative=False):
    if type(value) not in (int, float) or not math.isfinite(value) or nonnegative and value < 0:
        raise ValueError("Explicit finite prediction state required")
    return float(value)


@dataclass(frozen=True)
class CommandSample:
    time_s: float
    throttle: float
    brake: float


@dataclass(frozen=True)
class FirstControl:
    """Already resolved current epoch, before the longitudinal controller call."""

    final_target_mps: float
    reference_accel_mps2: float | None
    acc_state: str
    idm_accel_mps2: float
    reference_accel_is_idm: bool
    estop: bool = False
    control_dt_s: float = 0.05
    curvature_per_m: float | None = 0.0
    min_speed_floor_mps: float | None = None
    grade_rad: float = 0.0


@dataclass(frozen=True)
class MotionInput:
    time_s: float
    station_m: float
    speed_mps: float
    free_flow_mps: float
    lane_count: int
    lane_width_m: float
    origin_lane: int
    target_lane: int
    actors: tuple[YieldActor, ...]
    path: LaneChangePath | TwoPhaseReturnPath
    command_history: tuple[CommandSample, ...]
    # Static, source-bound road speed ceiling; not a future actor schedule.
    ceiling: tuple[tuple[float, float], ...]
    cap_mps: float | None
    cap_accel_mps2: float
    selected_lead_id: str | None
    first_control: FirstControl
    radar_max_range_m: float = NATIVE_RADAR_MAX_RANGE_M


@dataclass(frozen=True)
class SpeedOwners:
    """Current production objects; rollout owns copies of all mutable state."""

    governor: object
    profiler: object
    base_profile: object
    active_profile: object
    track_limit_mps: float
    profile_shadow: bool


def validate(o):
    if o.radar_max_range_m != NATIVE_RADAR_MAX_RANGE_M:
        raise ValueError("Unsupported native radar producer range")
    for value in (o.time_s, o.station_m, o.speed_mps, o.free_flow_mps, o.lane_width_m):
        number(value, nonnegative=True)
    if min(o.free_flow_mps, o.lane_width_m) <= 0 or type(o.lane_count) is not int:
        raise ValueError("Positive common lane frame required")
    if (
        any(
            type(lane) is not int or not 0 <= lane < o.lane_count
            for lane in (o.origin_lane, o.target_lane)
        )
        or abs(o.origin_lane - o.target_lane) > 1
    ):
        raise ValueError("Same or adjacent integer lanes required")
    if (
        not isinstance(o.path, (LaneChangePath, TwoPhaseReturnPath))
        or (o.path.from_lane, o.path.to_lane) != (o.origin_lane, o.target_lane)
        or not o.path.u0 <= o.station_m < o.path.u0 + o.path.length_m
    ):
        raise ValueError("Current source and path origin differ")
    if (
        not isinstance(o.actors, tuple)
        or not isinstance(o.command_history, tuple)
        or not isinstance(o.ceiling, tuple)
    ):
        raise ValueError("Immutable current observation required")
    ids = set()
    for a in o.actors:
        if not isinstance(a, YieldActor) or not a.id or a.id in ids or a.reactive is not True:
            raise ValueError("Unique supported reactive actor identities required")
        ids.add(a.id)
        if type(a.lane) is not int or not 0 <= a.lane < o.lane_count:
            raise ValueError("Actor lane outside frame")
        for value in (a.station_m, a.speed_mps, a.desired_speed_mps):
            number(value, nonnegative=True)
    if o.selected_lead_id is not None and o.selected_lead_id not in ids:
        raise ValueError("Selected matching actor missing")
    if o.cap_mps is not None and o.selected_lead_id is None:
        raise ValueError("A reference cap requires its current matching actor")
    if o.cap_mps is not None:
        number(o.cap_mps, nonnegative=True)
    number(o.cap_accel_mps2)
    previous = -math.inf
    for c in o.command_history:
        if not isinstance(c, CommandSample):
            raise ValueError("Explicit actuator history required")
        number(c.time_s, nonnegative=True)
        if not previous < c.time_s <= o.time_s or not 0 <= c.throttle <= 1 or not 0 <= c.brake <= 1:
            raise ValueError("Invalid actuator history")
        previous = c.time_s
    if len(o.ceiling) < 2:
        raise ValueError("Complete static road ceiling required")
    previous = -math.inf
    for s, v in o.ceiling:
        number(s, nonnegative=True)
        number(v, nonnegative=True)
        if s <= previous:
            raise ValueError("Road ceiling stations must increase")
        previous = s
    if o.ceiling[0][0] > o.station_m or o.ceiling[-1][0] < o.path.u0 + o.path.length_m:
        raise ValueError("Road ceiling does not cover candidate")
    f = o.first_control
    if (
        not isinstance(f, FirstControl)
        or type(f.reference_accel_is_idm) is not bool
        or type(f.estop) is not bool
    ):
        raise ValueError("Explicit first-epoch ownership required")
    number(f.final_target_mps, nonnegative=True)
    if f.reference_accel_mps2 is not None:
        number(f.reference_accel_mps2)
    number(f.idm_accel_mps2)
    if not 0 < number(f.control_dt_s) <= 0.25:
        raise ValueError("Current controller interval outside supported domain")
    for value in (f.curvature_per_m, f.min_speed_floor_mps):
        if value is not None:
            number(value)
    number(f.grade_rad)


def ceiling_at(points, station):
    i = max(0, min(len(points) - 2, bisect_right([p[0] for p in points], station) - 1))
    s0, v0 = points[i]
    s1, v1 = points[i + 1]
    fraction = max(0.0, min(1.0, (station - s0) / (s1 - s0)))
    speed = v0 + fraction * (v1 - v0)
    return speed, speed * (v1 - v0) / (s1 - s0)


def seed_actuator(plant, history, now, dt):
    frames = plant.lag_frames(dt)
    # _delayed appends the new command before reading the oldest element.
    # Seed the pre-append queue, ending at the previous control epoch.
    earliest = now - (frames + 1) * dt
    if not history or history[0].time_s > earliest + 1e-9 or now - history[-1].time_s > 0.2:
        raise ValueError("Current actuator history does not cover model lag")
    times = [c.time_s for c in history]
    values = []
    for k in range(frames + 1):
        time = earliest + k * dt
        c = history[max(0, bisect_right(times, time) - 1)]
        values.append((c.throttle, c.brake))
    plant._buf = collections.deque(values, maxlen=frames + 1)
    plant._buf_frames = frames


def _actor_step_python(actors, station, speed, offset, obs, cfg, dt, *, lane_centers=None):
    """Native fixed-lane leader selection, synchronous current-state IDM step."""
    rows = {lane: [] for lane in range(obs.lane_count)}
    for actor in actors:
        rows[actor.lane].append(actor)
    if lane_centers is None:
        lane_centers = tuple(lane_center_offset(lane, obs.lane_count, obs.lane_width_m)
                             for lane in range(obs.lane_count))
    leaders = {}
    for lane, values in rows.items():
        ordered = sorted(values, key=lambda a: a.station_m)
        ego_in_lane = abs(offset - lane_centers[lane]) < obs.lane_width_m / 2 + 0.95
        for i, a in enumerate(ordered):
            leader = ordered[i + 1] if i + 1 < len(ordered) else None
            gap = math.inf if leader is None else leader.station_m - a.station_m
            lv = 0.0 if leader is None else leader.speed_mps
            # This is the producer's response rule, not the physical body
            # clearance test: AVBridge.UpdateReactiveTrafficLeaders.
            if (
                ego_in_lane
                and 0 < station - a.station_m < gap
            ):
                gap, lv = station - a.station_m, speed
            leaders[a.id] = (gap, lv)
    result = []
    demands = []
    for a in actors:
        gap, lv = leaders[a.id]
        demand = idm_acceleration(
            cfg.idm,
            a.speed_mps,
            a.desired_speed_mps,
            1e6 if not math.isfinite(gap) else max(0, gap - 4.43),
            a.speed_mps - lv if math.isfinite(gap) else 0.0,
        )
        velocity = max(0.0, a.speed_mps + demand * dt)
        result.append(
            YieldActor(
                a.id, a.lane, a.station_m + velocity * dt, velocity, a.desired_speed_mps, True
            )
        )
        demands.append(demand)
    return tuple(result), tuple(demands)


def actor_step(actors, station, speed, offset, obs, cfg, dt, *, lane_centers=None):
    """Same synchronous update; unsupported kernel inputs use the reference."""
    if lane_centers is None:
        lane_centers = tuple(lane_center_offset(lane, obs.lane_count, obs.lane_width_m)
                             for lane in range(obs.lane_count))
    scalars = (station, speed, offset, obs.lane_width_m, dt, cfg.idm.max_accel_mps2,
               cfg.idm.comfortable_decel_mps2, cfg.idm.min_gap_m, cfg.idm.time_headway_s)
    supported = (all(type(v) in (int, float) for v in scalars)
                 and all(type(a) is YieldActor and type(a.id) is str for a in actors)
                 and len({a.id for a in actors}) == len(actors))
    values = native_step(actors, station, speed, offset, obs.lane_width_m,
                         lane_centers, dt, cfg) if supported else None
    if values is None:
        return _actor_step_python(actors, station, speed, offset, obs, cfg, dt,
                                  lane_centers=lane_centers)
    return (tuple(YieldActor(a.id, a.lane, row[0], row[1], a.desired_speed_mps, True)
                  for a, row in zip(actors, values)), tuple(row[2] for row in values))


def prediction_horizon(o, lane_cfg, horizon_s=None):
    """The existing full-path horizon, shared with current-job reply checks."""
    return (
        min(
            PREDICT_HORIZON_S,
            max(
                lane_cfg.max_duration_s + lane_cfg.in_time_margin_s,
                (o.path.u0 + o.path.length_m - o.station_m)
                / max(0.5, lane_cfg.min_speed_ratio * o.free_flow_mps)
                + lane_cfg.in_time_margin_s,
            ),
        )
        if horizon_s is None
        else number(horizon_s, nonnegative=True)
    )


def rollout(
    observation,
    *,
    longitudinal,
    acc,
    sensor,
    lane_cfg,
    config,
    plant=None,
    horizon_s=None,
    dt=PREDICT_DT_S,
    speed_owners=None,
    yield_policy=None,
    yield_observation=None,
    yield_request_window=None,
    yield_preparation_context=None,
    stop_after_interval=None,
    driver_response=None,
):
    """Copy only the supplied owners; never step or alter live objects."""
    o = observation
    if not isinstance(lane_cfg, LaneChangeConfig):
        raise ValueError("Production lane configuration required")
    validate(o)
    number(dt, nonnegative=True)
    if dt <= 0 or dt > 0.2:
        raise ValueError("Supported bounded forecast step required")
    horizon = prediction_horizon(o, lane_cfg, horizon_s)
    if horizon <= 0:
        raise ValueError("Positive prediction horizon required")
    lon, ac, radar = deepcopy(longitudinal), deepcopy(acc), deepcopy(sensor)
    future = deepcopy(speed_owners)
    if future is not None:
        if (
            not isinstance(future, SpeedOwners)
            or future.governor.config.speed_owner_mode != "unified_profile"
            or future.governor.speed_planner is None
            or future.governor.speed_planner._last_time is None
        ):
            raise ValueError("Current unified production speed planner required")
        governor_time = number(future.governor.speed_planner._last_time)
        profile = future.active_profile
    policy = deepcopy(yield_policy)
    if (policy is None) != (yield_observation is None):
        raise ValueError("Yield policy requires its current observation")
    if yield_request_window is not None:
        from behavior.preparation_window import PreparationWindow
        if (type(yield_request_window) is not PreparationWindow or policy is None
            or o.origin_lane != o.target_lane or o.origin_lane != yield_request_window.physical_lane):
            raise ValueError('Explicit keep-lane preparation policy and observation required')
        yield_request_window.apply(yield_observation)
    context=deepcopy(yield_preparation_context)
    if context is not None:
        from behavior.preparation_window import PreparationContext
        if type(context) is not PreparationContext or yield_request_window is None:
            raise ValueError('Preparation geometry requires its explicit keep-lane window')
    idle_window = (yield_request_window is not None and not yield_request_window.active(o.time_s)
        and policy.cap is None and policy.pair is None
        and (policy.last_time is None or policy.last_time <= o.time_s))
    if policy is not None and (
        (policy.last_time != o.time_s and not idle_window) or yield_observation.time_s != o.time_s
    ):
        raise ValueError("Yield policy epoch differs from motion source")
    model = deepcopy(plant) if plant is not None else PointMassPlant()
    seed_actuator(model, o.command_history, o.time_s, dt)
    lon_cfg = config["control"]["longitudinal"]
    acc_cfg = config["acc"]
    reference = ExitYieldPlanner(
        lane_cfg,
        reference_accel_mps2=lon_cfg["speed_loop_max_mps2"],
        reference_jerk_mps3=lon_cfg["max_jerk"],
    )
    reference.cap = o.cap_mps
    reference.cap_accel = o.cap_accel_mps2
    response = deepcopy(driver_response)
    if response is not None:
        from behavior.response_hypotheses import ConditionalDriver
        if type(response) is not ConditionalDriver:
            raise ValueError("Explicit private conditional driver model required")
    actors = o.actors if response is None else response.bind(o)
    lane_centers = tuple(lane_center_offset(lane, o.lane_count, o.lane_width_m)
                         for lane in range(o.lane_count))
    s, v = o.station_m, o.speed_mps
    elapsed = 0.0
    latched = o.first_control.estop
    trace = []
    last_demand = tuple(0.0 for _ in actors)
    previous_finished = False
    stopped = False
    while elapsed < horizon - 1e-9:
        step = min(dt, horizon - elapsed)
        offset = o.path.offset(s)
        if elapsed == 0:
            f = o.first_control
            target, refacc, state, idm, routed = (
                f.final_target_mps,
                f.reference_accel_mps2,
                f.acc_state,
                f.idm_accel_mps2,
                f.reference_accel_is_idm,
            )
        else:
            physical = max(
                0, min(o.lane_count - 1, round(offset / o.lane_width_m + (o.lane_count - 1) / 2))
            )
            reading = radar.read_frame(predicted_forward_radar(
                actors,s,v,offset,o.path.heading_rad(s),o.lane_count,o.lane_width_m,o.target_lane))
            if future is not None:
                profile_speed, profile_accel_mps2 = future.profiler.lookup_speed_and_accel(profile, s)
                go = future.governor.compute_target_speed(
                    track_speed_limit=future.track_limit_mps,
                    curvature=0.0,
                    preview_curvature=None,
                    perception_horizon_m=config["trajectory"]["lookahead_distance"],
                    current_speed=v,
                    timestamp=governor_time + elapsed,
                    profile_speed=profile_speed,
                    profile_accel_mps2=profile_accel_mps2,
                    profile_shadow_mode=future.profile_shadow,
                )
                ceiling, planned = go.target_speed, go.planned_accel
            else:
                ceiling, planned = ceiling_at(o.ceiling, s)
            ao = ac.compute_target_speed(
                ego_speed=v,
                free_flow_target=ceiling,
                reading=reading,
                dt=step if acc_cfg.get("use_measured_dt") else 1 / 30,
            )
            state = ao.state.value
            idm = ao.idm_accel_mps2
            active = state not in ("", "FREE_FLOW", "DETECTION_LOSS", "CUTOUT") or ao.request_estop
            target = min(ceiling, max(0.0, ao.target_speed)) if active else ceiling
            if future is not None:
                profile = (
                    future.profiler.rebuild_with_constraint(
                        future.base_profile,
                        s + reading.gap_m,
                        ao.lead_speed_estimate_mps,
                        vectorized_open_profile=True,
                    )
                    if active and reading.detected and reading.gap_m > 0
                    else future.base_profile
                )
            latched = latched or ao.request_estop
            routed = bool(
                lon_cfg.get("acc_idm_accel_routing_enabled")
                and not lon_cfg.get("acc_idm_accel_routing_shadow_mode", True)
                and ao.acc_active
                and (idm < 0 or lon_cfg.get("acc_idm_accel_routing_positive"))
            )
            refacc = idm if routed else planned
            if policy is not None:
                moving = o.origin_lane != o.target_lane and not previous_finished
                yo = replace(
                    yield_observation,
                    time_s=o.time_s + elapsed,
                    station_m=s,
                    speed_mps=v,
                    actors=yield_request_window.actors(yield_observation,actors) if yield_request_window is not None else actors,
                    changing=moving,
                    current_lane=physical,
                    distance_to_decision_m=yield_observation.distance_to_decision_m
                    - (s - o.station_m),
                    finished=yield_observation.finished
                    or (o.origin_lane != o.target_lane and previous_finished),
                )
                if context is not None:yo=context.apply(yo)
                if yield_request_window is not None:yo=yield_request_window.apply(yo)
                proposal = policy.step(yo, target)
                cap = proposal.get("cap_mps")
                if cap is not None and 0 <= cap < target:
                    target = cap
                    if refacc is None or proposal["cap_accel_mps2"] < refacc:
                        refacc = proposal["cap_accel_mps2"]
                        routed = False
            elif reference.cap is not None and not previous_finished:
                lead = next(a for a in actors if a.id == o.selected_lead_id)
                match = max(
                    lane_cfg.min_speed_ratio * o.free_flow_mps, min(o.free_flow_mps, lead.speed_mps)
                )
                reference._slew(match, step)
                if 0 <= reference.cap < target:
                    target = reference.cap
                    if refacc is None or reference.cap_accel < refacc:
                        refacc = reference.cap_accel
                        routed = False
        throttle, brake = lon.compute_control(
            current_speed=v,
            reference_velocity=target,
            reference_accel=refacc,
            reference_accel_is_idm=routed,
            dt=o.first_control.control_dt_s if elapsed == 0 else step,
            current_curvature=(
                o.first_control.curvature_per_m if elapsed == 0 else o.path.curvature(s)
            ),
            min_speed_floor=o.first_control.min_speed_floor_mps if elapsed == 0 else None,
            grade_rad=o.first_control.grade_rad,
            acc_state_code=state,
            idm_accel_mps2=idm,
            emergency_relax_enabled=bool(
                lon_cfg.get("acc_idm_accel_routing_emergency_relax_in_estate", False)
            ),
            emergency_decel_floor=lon_cfg.get("acc_idm_accel_routing_emergency_decel_floor", -3.0),
            emergency_jerk_max=lon_cfg.get("acc_idm_accel_routing_emergency_jerk_max", 4.0),
            acc_idm_accel_floor_mode=lon_cfg.get("acc_idm_accel_floor_mode", "off"),
            acc_idm_accel_floor_states=tuple(lon_cfg.get("acc_idm_accel_floor_states", ()) or ()),
            acc_idm_accel_floor_min_negative=lon_cfg.get("acc_idm_accel_floor_min_negative", 0.0),
        )
        if latched:
            throttle, brake = 0.0, 1.0
        elif state == "EMERGENCY_BRAKE" and lon_cfg.get(
            "acc_idm_accel_routing_b1_hard_brake_bypass", False
        ):
            throttle, brake = 0.0, 1.0
        trace.append(
            dict(
                time_s=elapsed,
                station_m=s,
                speed_mps=v,
                target_mps=target,
                reference_accel_mps2=refacc,
                yield_state=policy.last.get("state") if policy is not None else None,
                throttle=throttle,
                brake=brake,
                actors=actors,
                actor_accels_mps2=last_demand,
                offset_m=offset,
                estop=latched,
            )
        )
        # Both endpoints must include their own epoch's resolved ACC/estop
        # state, just as in the full trace. The next private command has been
        # computed but not stepped when a failing interval stops evaluation.
        if (stop_after_interval is not None and len(trace) > 1
                and stop_after_interval(trace[-2], trace[-1])):
            trace.pop()
            stopped = True
            break
        previous_finished = o.path.finished(s)
        next_v = model.step(v, throttle, brake, 0.0, step)
        if response is not None:
            actors = response.advance(actors, s, offset, o, step)
        actors, last_demand = actor_step(actors, s, v, offset, o, lane_cfg, step,
                                       lane_centers=lane_centers)
        s += 0.5 * (v + next_v) * step
        v = next_v
        elapsed += step
    trace.append(
        dict(
            time_s=elapsed,
            station_m=s,
            speed_mps=v,
            actors=actors,
            actor_accels_mps2=last_demand,
            offset_m=o.path.offset(s),
            estop=latched,
        )
    )
    if stop_after_interval is not None and not stopped:
        stop_after_interval(trace[-2], trace[-1])
    return dict(
        schema_version="coupled_motion_prediction_v1",
        source_time_s=o.time_s,
        command_authority=False,
        qualified_for_admission=False,
        model="identified_point_mass_production_longitudinal_acc_radar_and_current_idm_traffic",
        future_speed_owners="production_copies" if future is not None else "static_ceiling_only",
        future_yield_owner="production_copy" if policy is not None else "matching_reference_only",
        source_desired_speed_schema=yield_observation.desired_speed_schema if policy is not None else None,
        missing_qualification=[
            "future_model_error_envelope",
            "continuation_recovery",
            "native_holdout",
        ],
        trace=trace,
    )
