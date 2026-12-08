"""Advisory common-frame merge planning; never writes a vehicle command."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import math

import numpy as np

from behavior.lane_change import (
    LaneChangeConfig,
    LaneChangeDecision,
    LaneTraffic,
    change_duration_s,
    in_lane_path_fraction,
)
from av_stack.lane_change_reference import LaneChangePath, TwoPhaseReturnPath
from av_stack.lane_model import lane_center_offset
from behavior.route_intent import TrafficCoverage
from control.acc_controller import idm_acceleration
from trajectory.velocity_profiler import VelocityProfile, VelocityProfiler


def _number(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value) or minimum is not None and value < minimum:
        raise ValueError(f"Invalid {name}")
    return value


def _identity(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be explicit")
    return value


@dataclass(frozen=True)
class MergeWindow:
    connection_id: str
    frame_id: str
    target_road_id: str
    source_lane: int
    target_lane: int
    lane_count: int
    lane_width_m: float
    start_m: float
    end_m: float
    hold_m: float
    permitted: bool = True

    def __post_init__(self):
        for name in ("connection_id", "frame_id", "target_road_id"):
            _identity(getattr(self, name), name)
        for name in ("source_lane", "target_lane", "lane_count"):
            if type(getattr(self, name)) is not int:
                raise ValueError("Lane identities must be integers")
        if not (
            0 <= self.source_lane < self.lane_count
            and 0 <= self.target_lane < self.lane_count
            and abs(self.target_lane - self.source_lane) == 1
        ):
            raise ValueError("A merge proposal requires declared adjacent lanes")
        _number(self.lane_width_m, "lane width", 0)
        for name in ("start_m", "end_m", "hold_m"):
            _number(getattr(self, name), name, 0)
        if not self.start_m < self.hold_m <= self.end_m or self.lane_width_m <= 0:
            raise ValueError("Invalid merge/holding geometry")
        if type(self.permitted) is not bool:
            raise ValueError("Road permission must be explicit")


@dataclass(frozen=True)
class MergeActor:
    id: str
    station_m: float
    speed_mps: float
    length_m: float = 4.43
    station_uncertainty_m: float = 0.0
    speed_uncertainty_mps: float = 0.0


@dataclass(frozen=True)
class MergeTrafficSnapshot:
    frame_id: str
    road_id: str
    lane: int
    coverage: TrafficCoverage
    actors: tuple[MergeActor, ...] = ()
    source_lane_clear: bool = False


@dataclass(frozen=True)
class MergeObservation:
    """State aligned to time_s; observed_time_s preserves its own-input anchor."""

    time_s: float
    observed_time_s: float
    station_m: float
    speed_mps: float
    free_flow_speed_mps: float
    frame_id: str
    source_available: bool = True
    station_uncertainty_m: float = 0.0
    speed_uncertainty_mps: float = 0.0
    footprint_extra_m: float = 0.0
    uncertainty_model: str = "exact_declared"


@dataclass(frozen=True)
class MergeExecutionReceipt:
    connection_id: str
    time_s: float
    decision: LaneChangeDecision
    source: str = "production_lane_change_planner_harness"


@dataclass(frozen=True)
class SpeedProposal:
    stations_m: tuple[float, ...]
    speeds_mps: tuple[float, ...]
    terminal_station_m: float
    ceiling_mps: float

    def initial_acceleration_mps2(self):
        if len(self.stations_m) < 2:
            return 0.0
        return (self.speeds_mps[1] ** 2 - self.speeds_mps[0] ** 2) / (
            2 * (self.stations_m[1] - self.stations_m[0])
        )


@dataclass(frozen=True)
class MergePlan:
    state: str
    reason: str
    connection_id: str
    time_s: float
    speed_constraint_mps: float
    constraint_station_m: float
    safe_hold_feasible: bool
    source_available: bool
    gap_clear: bool = False
    entry_station_m: float | None = None
    arrival_time_s: float | None = None
    entry_speed_mps: float | None = None
    lane_change_length_m: float | None = None
    safety_margin_mps2: float | None = None
    minimum_gap_m: float | None = None
    slot: tuple[str | None, str | None] = (None, None)
    traffic_source: str = "unavailable"
    traffic_age_s: float | None = None
    simulated_assistance: bool = False
    executor_reason: str | None = None
    execution_source: str | None = None
    abort_clearance_m: float | None = None
    speed_proposal: SpeedProposal | None = None
    forecast_horizon_s: float | None = None

    @property
    def command_authority(self):
        return False

    @property
    def physical_merge_qualified(self):
        return False

    def as_record(self):
        row = asdict(self)
        row.pop("speed_proposal")
        row.update(
            schema_version="merge_planner_advisory_v1",
            command_authority=False,
            physical_merge_qualified=False,
            prediction_model="constant_velocity_traffic_profile_ego",
            evidence_scope="headless_planning_only",
            requires_external_safety_handling=self.state in ("unavailable", "past_abort_point"),
        )
        return row


class MergeGapPlanner:
    """Select a conservative speed ceiling and assess its predicted merge gap."""

    def __init__(
        self,
        window: MergeWindow,
        base_profile: VelocityProfile,
        profile_owner: VelocityProfiler,
        lane_change: LaneChangeConfig,
        *,
        profile_frame_id: str,
        max_input_age_s: float,
        ego_length_m: float,
    ):
        if profile_frame_id != window.frame_id:
            raise ValueError("Speed profile and merge frame differ")
        self.window = window
        self.profile_owner = VelocityProfiler(deepcopy(profile_owner.config))
        self.lane_change = deepcopy(lane_change)
        self.max_input_age_s = _number(max_input_age_s, "source age limit", 0)
        self.ego_length_m = _number(ego_length_m, "ego length", 0)
        if self.max_input_age_s <= 0 or self.ego_length_m <= 0:
            raise ValueError("Positive age and body dimensions required")
        if window.lane_width_m <= self.lane_change.car_width_m:
            raise ValueError("Car does not fit declared lane")
        cfg = self.profile_owner.config
        for name in (
            "a_lat_max_mps2",
            "a_lon_accel_mps2",
            "a_lon_brake_mps2",
            "v_max_mps",
            "sample_spacing_m",
        ):
            if _number(getattr(cfg, name), name, 0) <= 0:
                raise ValueError("Positive profile limits required")
        if self.lane_change.b_safe_mps2 <= 0 or not self.lane_change.enabled:
            raise ValueError("Existing enabled lane-change safety owner required")
        self.base_profile = deepcopy(base_profile)
        p = self.base_profile
        if p.is_loop or len(p.stations_m) < 2:
            raise ValueError("An open common-frame speed profile is required")
        for values in (p.stations_m, p.speeds_mps, p.kappa_abs, p.v_curvature):
            if len(values) != len(p.stations_m) or not np.isfinite(values).all():
                raise ValueError("Incomplete/non-finite profile")
        if (
            np.any(np.diff(p.stations_m) <= 0)
            or np.any(p.speeds_mps < 0)
            or np.any(p.kappa_abs < 0)
            or p.stations_m[0] > window.start_m
            or p.stations_m[-1] < window.end_m
        ):
            raise ValueError("Profile does not cover the declared merge")
        if p.v_limit is not None and (
            len(p.v_limit) != len(p.stations_m)
            or not np.isfinite(p.v_limit).all()
            or np.any(p.speeds_mps > p.v_limit + 1e-9)
        ):
            raise ValueError("Invalid posted-limit profile")
        if np.any(p.speeds_mps > cfg.v_max_mps + 1e-9):
            raise ValueError("Profile exceeds its owner ceiling")
        self._last_own = None
        self._last_traffic = None
        self._last_ready = None
        self._active_execution = False
        self._execution_path = None

    def _own_source(self, obs):
        if not isinstance(obs, MergeObservation):
            raise ValueError("Explicit own-state observation required")
        now = _number(obs.time_s, "own decision time", 0)
        observed = _number(obs.observed_time_s, "own observation time", 0)
        _number(obs.station_m, "own station", 0)
        _number(obs.speed_mps, "own speed", 0)
        bounds = [
            _number(getattr(obs, key), key, 0)
            for key in ("station_uncertainty_m", "speed_uncertainty_mps", "footprint_extra_m")
        ]
        if obs.uncertainty_model not in ("exact_declared", "camera_current_3sigma_ideal_profile"):
            raise ValueError("Unknown own forecast uncertainty model")
        if any(bounds) and obs.uncertainty_model != "camera_current_3sigma_ideal_profile":
            raise ValueError("Nonzero own uncertainty requires its explicit forecast model")
        if _number(obs.free_flow_speed_mps, "free flow speed", 0) <= 0:
            raise ValueError("Free flow speed must be positive")
        if type(obs.source_available) is not bool or not obs.source_available:
            raise ValueError("Own state unavailable")
        if not 0 <= now - observed <= self.max_input_age_s:
            raise ValueError("Own observation stale/future")
        if obs.frame_id != self.window.frame_id:
            raise ValueError("Wrong own common frame")
        if not self.base_profile.stations_m[0] <= obs.station_m <= self.window.hold_m:
            raise ValueError("Own station outside supported merge/holding interval")
        if (
            obs.free_flow_speed_mps
            > self.profile_owner.lookup_speed(self.base_profile, obs.station_m) + 1e-8
        ):
            raise ValueError("Free flow source exceeds the supplied profile")
        if self._last_own is not None:
            if (
                now < self._last_own.time_s
                or now == self._last_own.time_s
                and obs != self._last_own
            ):
                raise ValueError("Own state epoch is reversed or conflicting")
        self._last_own = obs

    def _sources(self, obs, traffic, *, require_complete=True):
        self._own_source(obs)
        now = obs.time_s
        w = self.window
        if not isinstance(traffic, MergeTrafficSnapshot):
            raise ValueError("Explicit target-traffic snapshot required")
        if (
            obs.frame_id != w.frame_id
            or traffic.frame_id != w.frame_id
            or traffic.road_id != w.target_road_id
            or type(traffic.lane) is not int
            or traffic.lane != w.target_lane
        ):
            raise ValueError("Wrong common frame or target road/lane")
        if not isinstance(traffic.coverage, TrafficCoverage):
            raise ValueError("Explicit traffic coverage required")
        coverage = traffic.coverage.snapshot(now, self.max_input_age_s)
        if not coverage["fresh"] or coverage["source"] == "unavailable":
            raise ValueError("Fresh declared traffic evidence required")
        if type(traffic.source_lane_clear) is not bool or not traffic.source_lane_clear:
            raise ValueError("Source-ramp approach clearance is not explicitly established")
        if not isinstance(traffic.actors, tuple):
            raise ValueError("Actor snapshot must be immutable")
        ids = set()
        for actor in traffic.actors:
            if not isinstance(actor, MergeActor):
                raise ValueError("Explicit actor observations required")
            _identity(actor.id, "actor ID")
            if actor.id in ids:
                raise ValueError("Duplicate actor identity")
            ids.add(actor.id)
            _number(actor.station_m, "actor station")
            _number(actor.speed_mps, "actor speed", 0)
            _number(actor.station_uncertainty_m, "actor position uncertainty", 0)
            _number(actor.speed_uncertainty_mps, "actor speed uncertainty", 0)
            if _number(actor.length_m, "actor length", 0) <= 0:
                raise ValueError("Actor length must be positive")
        stamp = traffic.coverage.observed_time_s
        payload = (
            traffic.frame_id,
            traffic.road_id,
            traffic.lane,
            coverage["source"],
            coverage["front"],
            coverage["side"],
            coverage["rear"],
            traffic.source_lane_clear,
            tuple(
                sorted(
                    (
                        a.id,
                        a.station_m,
                        a.speed_mps,
                        a.length_m,
                        a.station_uncertainty_m,
                        a.speed_uncertainty_mps,
                    )
                    for a in traffic.actors
                )
            ),
        )
        if self._last_traffic is not None:
            epoch, previous = self._last_traffic
            if stamp < epoch or stamp == epoch and payload != previous:
                raise ValueError("Traffic epoch is reversed or conflicting")
        self._last_traffic = (stamp, payload)
        if require_complete and not all(coverage[k] for k in ("front", "side", "rear")):
            raise ValueError("Fresh complete front/side/rear coverage required")
        return coverage

    def _template(self, obs, *, ceiling=None, stop=None):
        p, w = self.base_profile, self.window
        extra = [obs.station_m, w.start_m, w.end_m, w.hold_m]
        if stop is not None:
            extra.append(stop)
        stations = np.unique(np.concatenate((p.stations_m, extra)))
        stations = stations[stations >= obs.station_m]
        speeds = np.interp(stations, p.stations_m, p.speeds_mps)
        if ceiling is not None:
            speeds[stations >= w.start_m] = np.minimum(speeds[stations >= w.start_m], ceiling)
        limits = (
            None
            if p.v_limit is None
            else np.array([self.profile_owner.lookup_limit(p, float(s)) for s in stations])
        )
        profile = replace(
            p,
            stations_m=stations,
            speeds_mps=speeds,
            kappa_abs=np.interp(stations, p.stations_m, p.kappa_abs),
            v_curvature=np.interp(stations, p.stations_m, p.v_curvature),
            v_limit=limits,
        )
        if stop is not None:
            profile = self.profile_owner.rebuild_with_constraint(profile, stop, 0.0)
        return self.profile_owner.rebuild_with_constraint(profile, obs.station_m, obs.speed_mps)

    @staticmethod
    def _segments(profile, start, end):
        if end <= start + 1e-10:
            return [], 0.0
        stations = np.unique(
            np.concatenate(
                (
                    [start, end],
                    profile.stations_m[(profile.stations_m > start) & (profile.stations_m < end)],
                )
            )
        )
        speeds = np.interp(stations, profile.stations_m, profile.speeds_mps)
        result, time = [], 0.0
        for s0, s1, v0, v1 in zip(stations[:-1], stations[1:], speeds[:-1], speeds[1:]):
            if v0 + v1 <= 0:
                return None, math.inf
            duration = 2 * (s1 - s0) / (v0 + v1)
            acceleration = (v1 * v1 - v0 * v0) / (2 * (s1 - s0))
            result.append((time, float(s0), float(v0), float(duration), float(acceleration)))
            time += duration
        return result, time

    def _proposal(self, profile, terminal, ceiling):
        kept = profile.stations_m <= terminal
        return SpeedProposal(
            tuple(float(x) for x in profile.stations_m[kept]),
            tuple(float(x) for x in profile.speeds_mps[kept]),
            float(terminal),
            float(ceiling),
        )

    def _hold(self, obs):
        if obs.station_uncertainty_m or obs.speed_uncertainty_mps or obs.footprint_extra_m:
            return False, self.window.hold_m, None
        cfg = self.profile_owner.config
        required = obs.speed_mps**2 / (2 * cfg.a_lon_brake_mps2)
        stop = min(self.window.hold_m, obs.station_m + required)
        profile = self._template(obs, stop=stop)
        feasible = self.profile_owner.lookup_speed(profile, obs.station_m) >= obs.speed_mps - 1e-8
        return feasible, stop, self._proposal(profile, stop, 0.0) if feasible else None

    def lane_traffic(self, obs, traffic):
        """Current common-frame target traffic for the unchanged lane-change owner."""
        coverage = self._sources(obs, traffic)
        result = LaneTraffic()
        for actor in traffic.actors:
            delta = actor.station_m + actor.speed_mps * coverage["age_s"] - obs.station_m
            gap = max(0.0, abs(delta) - (self.ego_length_m + actor.length_m) / 2)
            result.add(
                self.window.target_lane,
                gap if delta >= 0 else -gap,
                actor.speed_mps,
                ahead=delta >= 0,
            )
        return result

    def _candidate(self, obs, traffic, coverage, ceiling):
        cfg, w = self.lane_change, self.window
        profile = self._template(obs, ceiling=ceiling)
        if self.profile_owner.lookup_speed(profile, obs.station_m) < obs.speed_mps - 1e-8:
            return None, "speed_constraint_unreachable"
        minimum = cfg.min_speed_ratio * obs.free_flow_speed_mps
        entry = max(w.start_m, obs.station_m)
        choices = [entry] + [float(s) for s in profile.stations_m if entry < s <= w.end_m]
        entry = next(
            (s for s in choices if self.profile_owner.lookup_speed(profile, s) >= minimum), None
        )
        if entry is None:
            return None, "below_existing_lane_change_speed"
        speed = self.profile_owner.lookup_speed(profile, entry)
        entry_free_flow = min(
            obs.free_flow_speed_mps, self.profile_owner.lookup_speed(self.base_profile, entry)
        )
        design = max(speed, entry_free_flow)
        horizon = tuple(
            (float(s - entry), float(k))
            for s, k in zip(profile.stations_m, profile.kappa_abs)
            if s >= entry
        )
        duration, _ = change_duration_s(cfg, w.lane_width_m, design, horizon)
        if not math.isfinite(duration):
            return None, "lateral_budget_unavailable"
        length = duration * design
        if entry + length > w.end_m + 1e-9:
            return None, "merge_window_too_short"
        _, arrival = self._segments(profile, obs.station_m, entry)
        segments, total = self._segments(profile, entry, entry + length)
        _, in_lane = self._segments(
            profile, entry, entry + length * in_lane_path_fraction(cfg, w.lane_width_m)
        )
        allowed = cfg.max_duration_s - (
            cfg.in_time_margin_s if cfg.in_time_prediction == "idm_following" else 0
        )
        if segments is None or not math.isfinite(arrival) or in_lane > allowed:
            return None, "existing_in_lane_time_limit"
        margin, minimum_gap = cfg.b_safe_mps2, None
        front, rear = [], []
        for actor in traffic.actors:
            actor_now = actor.station_m + actor.speed_mps * coverage["age_s"]
            initial_delta = actor_now + actor.speed_mps * arrival - entry
            half = (self.ego_length_m + actor.length_m) / 2
            ahead = initial_delta >= 0
            (front if ahead else rear).append((abs(initial_delta), actor.id))
            for t0, s0, v0, dt, accel in segments:
                delta0 = actor_now + actor.speed_mps * (arrival + t0) - s0
                probes = [0.0, dt]
                if abs(accel) > 1e-12:
                    vertex = (actor.speed_mps - v0) / accel
                    if 0 < vertex < dt:
                        probes.append(vertex)
                deltas = [delta0 + (actor.speed_mps - v0) * t - 0.5 * accel * t * t for t in probes]
                clearance = (min(deltas) if ahead else -max(deltas)) - half
                horizon = arrival + t0 + dt
                clearance -= (
                    obs.station_uncertainty_m
                    + obs.speed_uncertainty_mps * horizon
                    + obs.footprint_extra_m
                    + actor.station_uncertainty_m
                    + actor.speed_uncertainty_mps * (coverage["age_s"] + horizon)
                )
                if clearance <= 0:
                    return None, "forecast_body_overlap_or_crossing"
                minimum_gap = clearance if minimum_gap is None else min(minimum_gap, clearance)
                v1 = v0 + accel * dt
                free_flow = min(
                    obs.free_flow_speed_mps,
                    self.profile_owner.lookup_speed(self.base_profile, s0),
                    self.profile_owner.lookup_speed(
                        self.base_profile, s0 + v0 * dt + 0.5 * accel * dt * dt
                    ),
                )
                if ahead:
                    worst_v = max(v0, v1) + obs.speed_uncertainty_mps
                    leader_min = max(0.0, actor.speed_mps - actor.speed_uncertainty_mps)
                    demand = idm_acceleration(
                        cfg.idm, worst_v, free_flow, clearance, worst_v - leader_min
                    )
                else:
                    demand = idm_acceleration(
                        cfg.idm,
                        actor.speed_mps + actor.speed_uncertainty_mps,
                        free_flow,
                        clearance,
                        actor.speed_mps
                        + actor.speed_uncertainty_mps
                        - max(0.0, min(v0, v1) - obs.speed_uncertainty_mps),
                    )
                margin = min(margin, demand + cfg.b_safe_mps2)
                if margin < 0:
                    return None, "unsafe_predicted_leader" if ahead else "unsafe_predicted_follower"
        slot = (min(front)[1] if front else None, min(rear)[1] if rear else None)
        return (
            dict(
                profile=profile,
                ceiling=ceiling,
                entry=entry,
                speed=speed,
                arrival=arrival,
                length=length,
                full_time=arrival + total,
                margin=margin,
                minimum_gap=minimum_gap,
                slot=slot,
            ),
            None,
        )

    def _path_identity(self, path):
        parts = (path.arrest, path.back) if isinstance(path, TwoPhaseReturnPath) else (path,)
        identities = []
        for part in parts:
            if not isinstance(part, LaneChangePath):
                raise ValueError("Unknown executor path segment")
            for name in ("u0", "t0", "length_m", "design_speed_mps"):
                value = _number(getattr(part, name), name, 0)
                if name in ("length_m", "design_speed_mps") and value <= 0:
                    raise ValueError("Positive executor path length/design speed required")
            for name in ("y0", "y1", "slope0", "curv0"):
                _number(getattr(part, name), name)
            for name in ("from_lane", "to_lane"):
                value = getattr(part, name)
                if type(value) is not int or not 0 <= value < self.window.lane_count:
                    raise ValueError("Invalid executor path lane")
            identities.append(
                tuple(
                    getattr(part, name)
                    for name in (
                        "u0",
                        "length_m",
                        "t0",
                        "from_lane",
                        "to_lane",
                        "y0",
                        "y1",
                        "slope0",
                        "curv0",
                        "design_speed_mps",
                    )
                )
            )
        return tuple(identities)

    def _execution(self, obs, traffic, coverage, receipt, hold):
        if (
            receipt.connection_id != self.window.connection_id
            or receipt.time_s != obs.time_s
            or receipt.source != "production_lane_change_planner_harness"
            or not isinstance(receipt.decision, LaneChangeDecision)
        ):
            raise ValueError("Wrong execution attribution/epoch")
        decision = receipt.decision
        if decision.state not in ("changing", "abort", "cooldown"):
            return None
        if decision.state != "cooldown" and decision.path is None:
            raise ValueError("Executor path missing")
        if decision.path is not None and not isinstance(
            decision.path, (LaneChangePath, TwoPhaseReturnPath)
        ):
            raise ValueError("Unknown executor path type")
        identity = None if decision.path is None else self._path_identity(decision.path)
        if decision.path is not None:
            target_offset = lane_center_offset(
                decision.target_lane, self.window.lane_count, self.window.lane_width_m
            )
            if (
                decision.path.to_lane != decision.target_lane
                or abs(decision.path.y1 - target_offset) > 1e-8
            ):
                raise ValueError("Executor path does not end in its declared target lane")
        if not self._active_execution:
            source_offset = lane_center_offset(
                self.window.source_lane, self.window.lane_count, self.window.lane_width_m
            )
            if (
                decision.reason != "committed"
                or self._last_ready is None
                or self._last_ready.time_s != obs.time_s
                or decision.path.from_lane != self.window.source_lane
                or abs(decision.path.y0 - source_offset) > 1e-8
                or decision.path.t0 != obs.time_s
                or decision.path.u0 < self.window.start_m
                or decision.path.u0 + decision.path.length_m > self.window.end_m + 1e-8
                or decision.path.length_m > self._last_ready.lane_change_length_m + 1e-8
            ):
                raise ValueError("Execution does not match a current ready proposal")
        if decision.state == "abort":
            if decision.target_lane != self.window.source_lane or not decision.reason.startswith(
                ("aborted_", "aborting")
            ):
                raise ValueError("Invalid abort receipt")
            if decision.reason.startswith("aborted_") and (
                not math.isfinite(decision.abort_clearance_m) or decision.abort_clearance_m < 0
            ):
                raise ValueError("Abort lacks a reachable-return receipt")
            state = "abort"
        elif decision.state == "cooldown":
            state = "executor_settling"
        else:
            if decision.target_lane != self.window.target_lane or decision.reason not in (
                "committed",
                "changing",
                "committed_past_abort_point",
            ):
                raise ValueError("Wrong merge target receipt")
            state = (
                "past_abort_point"
                if decision.reason == "committed_past_abort_point"
                else "executor_changing"
            )
        clearance = decision.abort_clearance_m
        ceiling = min(
            self._last_ready.speed_constraint_mps,
            obs.free_flow_speed_mps,
            self.profile_owner.config.v_max_mps,
        )
        profile = self._template(obs, ceiling=ceiling)
        if self.profile_owner.lookup_speed(profile, obs.station_m) < obs.speed_mps - 1e-8:
            raise ValueError("Committed speed ceiling is no longer reachable")
        path = decision.path
        if self._active_execution and decision.state != "cooldown":
            if decision.reason.startswith("aborted_"):
                if path.u0 != obs.station_m or path.t0 != obs.time_s:
                    raise ValueError("Abort path does not start at its recorded epoch/station")
            elif identity != self._execution_path:
                raise ValueError("Executor path changed without an attributed abort")
        self._active_execution = True
        self._execution_path = identity
        return MergePlan(
            state,
            decision.reason,
            self.window.connection_id,
            obs.time_s,
            ceiling,
            self.window.end_m,
            hold[0],
            True,
            traffic_source=coverage["source"],
            traffic_age_s=coverage["age_s"],
            simulated_assistance=coverage["simulated_assistance"],
            executor_reason=decision.reason,
            execution_source=receipt.source,
            abort_clearance_m=clearance if math.isfinite(clearance) else None,
            speed_proposal=self._proposal(profile, self.window.end_m, ceiling),
        )

    def evaluate(
        self,
        obs: MergeObservation,
        traffic: MergeTrafficSnapshot,
        *,
        execution: MergeExecutionReceipt | None = None,
    ) -> MergePlan:
        hold = (False, self.window.hold_m, None)
        try:
            self._own_source(obs)
            coverage = self._sources(obs, traffic, require_complete=False)
            hold = self._hold(obs)
            if not all(coverage[k] for k in ("front", "side", "rear")):
                raise ValueError("Fresh complete front/side/rear coverage required")
            if execution is not None:
                result = self._execution(obs, traffic, coverage, execution, hold)
                if result is not None:
                    return result
            if self._active_execution:
                raise ValueError("Active merge requires a current execution receipt")
            if not self.window.permitted:
                reason, candidate = "road_permission_missing", None
            else:
                ceiling = min(
                    obs.free_flow_speed_mps,
                    self.profile_owner.config.v_max_mps,
                    self.profile_owner.lookup_speed(
                        self.base_profile, max(obs.station_m, self.window.start_m)
                    ),
                )
                minimum = self.lane_change.min_speed_ratio * obs.free_flow_speed_mps
                speeds = {ceiling, min(obs.speed_mps, ceiling)}
                speeds.update(min(a.speed_mps, ceiling) for a in traffic.actors)
                candidate, reason = None, "no_valid_merge_speed"
                for speed in sorted((s for s in speeds if s >= minimum and s > 0), reverse=True):
                    candidate, reason = self._candidate(obs, traffic, coverage, speed)
                    if candidate is not None:
                        break
            if candidate is None:
                return MergePlan(
                    "wait" if hold[0] else "unavailable",
                    reason
                    if hold[0]
                    else (
                        "uncertain_hold_unqualified"
                        if obs.station_uncertainty_m
                        or obs.speed_uncertainty_mps
                        or obs.footprint_extra_m
                        else "safe_hold_unreachable"
                    ),
                    self.window.connection_id,
                    obs.time_s,
                    0.0,
                    hold[1],
                    hold[0],
                    True,
                    traffic_source=coverage["source"],
                    traffic_age_s=coverage["age_s"],
                    simulated_assistance=coverage["simulated_assistance"],
                    speed_proposal=hold[2],
                )
            state = "ready" if candidate["entry"] <= obs.station_m + 1e-9 else "approach"
            result = MergePlan(
                state,
                "fresh_computed_gap",
                self.window.connection_id,
                obs.time_s,
                candidate["ceiling"],
                candidate["entry"],
                hold[0],
                True,
                gap_clear=True,
                entry_station_m=candidate["entry"],
                arrival_time_s=candidate["arrival"],
                entry_speed_mps=candidate["speed"],
                lane_change_length_m=candidate["length"],
                safety_margin_mps2=candidate["margin"],
                minimum_gap_m=candidate["minimum_gap"],
                slot=candidate["slot"],
                traffic_source=coverage["source"],
                traffic_age_s=coverage["age_s"],
                simulated_assistance=coverage["simulated_assistance"],
                speed_proposal=self._proposal(
                    candidate["profile"], self.window.end_m, candidate["ceiling"]
                ),
                forecast_horizon_s=candidate["full_time"],
            )
            if state == "ready":
                self._last_ready = result
            return result
        except (ValueError, TypeError, AttributeError, OverflowError) as error:
            stamp = getattr(obs, "time_s", None)
            now = (
                stamp
                if not isinstance(stamp, bool)
                and isinstance(stamp, (int, float))
                and math.isfinite(stamp)
                else 0.0
            )
            return MergePlan(
                "unavailable",
                str(error),
                self.window.connection_id,
                now,
                0.0,
                hold[1],
                hold[0],
                False,
                speed_proposal=hold[2],
            )
