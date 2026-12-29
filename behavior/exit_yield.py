"""Receding route-speed proposals; lane-change admission remains with MOBIL.

Forecasts use current constant-speed simulator traffic for gap search only.
They cannot authorize a crossing. Current measured gaps and the existing
confirmation, in-time, road-budget and abort owners remain mandatory.
"""
from dataclasses import dataclass
import math

from behavior.lane_change import LaneTraffic, mobil_terms, PREDICT_HORIZON_S
from control.acc_controller import idm_acceleration


@dataclass(frozen=True)
class YieldActor:
    id: str
    lane: int
    station_m: float
    speed_mps: float
    desired_speed_mps: float
    reactive: bool


@dataclass(frozen=True)
class YieldObservation:
    time_s: float
    station_m: float
    speed_mps: float
    free_flow_mps: float
    current_lane: int
    target_lane: int
    distance_to_decision_m: float
    required_lane_distance_m: float
    actors: tuple
    position_bound_m: float
    requested: bool = True
    supported: bool = True
    changing: bool = False
    finished: bool = False
    desired_speed_schema: int = 0


class ExitYieldPlanner:
    """Lowering-only speed reference, with no path/target-lane writer."""

    def __init__(
        self, lane_change, *, reference_accel_mps2, reference_jerk_mps3, max_epoch_gap_s=0.2
    ):
        self.cfg = lane_change
        self.accel = float(reference_accel_mps2)
        self.jerk = float(reference_jerk_mps3)
        self.max_epoch_gap_s = float(max_epoch_gap_s)
        if (
            not 0 < self.accel <= self.cfg.b_safe_mps2
            or not self.jerk > 0
            or not self.max_epoch_gap_s > 0
        ):
            raise ValueError("Existing positive comfort/reference limits required")
        self.reset()

    def reset(self):
        self.pair = None
        self.cap = None
        self.cap_accel = 0.0
        self.last_time = None
        self.last_actors = None
        self.last = dict(state="idle", reason="initial", cap_mps=None)
        self.initial = None

    def _clear(self, obs, reason, state="idle"):
        self.pair = None
        self.cap = None
        self.cap_accel = 0.0
        self.initial = None
        self.last = self._record(obs, state, reason, None)
        return self.last

    def _record(self, obs, state, reason, cap, **extra):
        return dict(
            schema_version="exit_yield_v1",
            time_s=obs.time_s,
            state=state,
            reason=reason,
            cap_mps=cap,
            cap_accel_mps2=self.cap_accel,
            pair=None if self.pair is None else list(self.pair),
            initial_blockage=self.initial,
            target_lane=obs.target_lane,
            speed_constraint_only=True,
            lane_change_authority=False,
            forecast_model="current_constant_speed_gap_search_only",
            desired_speed_schema=(obs.desired_speed_schema
                if type(obs.desired_speed_schema) is int and obs.desired_speed_schema in (0, 1) else None),
            assistance="complete_current_root_simulator_traffic",
            **extra,
        )

    @staticmethod
    def _validate(o):
        values = (
            o.time_s,
            o.station_m,
            o.speed_mps,
            o.free_flow_mps,
            o.distance_to_decision_m,
            o.required_lane_distance_m,
            o.position_bound_m,
        )
        if not all(type(v) in (float, int) and math.isfinite(v) for v in values):
            raise ValueError("Finite own-state and road budget required")
        if min(o.time_s, o.station_m, o.speed_mps, o.position_bound_m) < 0 or o.free_flow_mps <= 0:
            raise ValueError("Invalid own-state")
        if not isinstance(o.actors, tuple) or any(
            type(v) is not int or v < 0 for v in (o.current_lane, o.target_lane)
        ):
            raise ValueError("Immutable traffic and explicit lanes required")
        if type(o.desired_speed_schema) is not int or o.desired_speed_schema not in (0, 1):
            raise ValueError("Unsupported current driver preference source")
        if o.desired_speed_schema == 1 and any(not isinstance(a, YieldActor) or not a.reactive for a in o.actors):
            raise ValueError("Observed IDM driver preference source is incomplete")
        ids = set()
        for a in o.actors:
            if not isinstance(a, YieldActor) or not a.id or a.id in ids:
                raise ValueError("Complete unique traffic identities required")
            ids.add(a.id)
            if type(a.lane) is not int or a.lane < 0 or type(a.reactive) is not bool:
                raise ValueError("Explicit lane and reaction required")
            station, speed, desired = a.station_m, a.speed_mps, a.desired_speed_mps
            if not (math.isfinite(station) and math.isfinite(speed) and math.isfinite(desired)):
                raise ValueError("Finite traffic state required")
            if station < 0 or speed < 0 or desired < 0:
                raise ValueError("Unknown traffic cannot become an empty gap")

    def _traffic(self, o, station, actors, seconds=0.0):
        result = LaneTraffic()
        for a in actors:
            delta = a.station_m + a.speed_mps * seconds - station
            # Native center station has a1m projection bound. Include the
            # actual2x4.5m actor body against the4.43m ego and own-state bound.
            gap = max(0.0, abs(delta) - 4.465 - o.position_bound_m)
            result.add(a.lane, gap if delta >= 0 else -gap, a.speed_mps, ahead=delta >= 0,
                       desired_speed_mps=a.desired_speed_mps if o.desired_speed_schema == 1 and a.reactive else None)
        return result

    def _safe(self, o, station, speed, actors, seconds=0.0):
        tr = self._traffic(o, station, actors, seconds)
        return mobil_terms(self.cfg, speed, o.free_flow_mps, o.current_lane, o.target_lane, tr)

    def _rear_safe(self, o, desired_cap, horizon):
        rear = [a for a in o.actors if a.lane == o.current_lane and a.station_m < o.station_m]
        if not rear:
            return True
        rear = max(rear, key=lambda a: a.station_m)
        s, v = o.station_m, o.speed_mps
        rs, rv = rear.station_m, rear.speed_mps
        dt = 0.1
        for _ in range(max(1, math.ceil(horizon / dt))):
            # Immediate full bounded deceleration is conservative relative to
            # the jerk-limited reference used by the real speed owner.
            a_ego = max(-self.accel, min(self.accel, (desired_cap - v) / dt))
            gap = s - rs - 4.465 - o.position_bound_m
            if gap <= 0:
                return False
            demand = idm_acceleration(
                self.cfg.idm, rv, max(rear.desired_speed_mps, 0.5), gap, rv - v
            )
            if demand < -self.cfg.b_safe_mps2:
                return False
            a_rear = demand if rear.reactive else 0.0
            s += max(0.0, v * dt + 0.5 * a_ego * dt * dt)
            rs += max(0.0, rv * dt + 0.5 * a_rear * dt * dt)
            v = max(0.0, v + a_ego * dt)
            rv = max(0.0, rv + a_rear * dt)
        return True

    def _yield_position(self, o, floor, seconds):
        brake_time = max(0.0, (o.speed_mps - floor) / self.accel)
        b = min(seconds, brake_time)
        return (
            o.station_m + o.speed_mps * b - 0.5 * self.accel * b * b + floor * max(0.0, seconds - b)
        )

    def _center(self, o, lead, rear, seconds=0.0):
        ls = lead.station_m + lead.speed_mps * seconds
        if rear is not None:
            return 0.5 * (ls + rear.station_m + rear.speed_mps * seconds)
        v = min(lead.speed_mps, o.free_flow_mps)
        p = self.cfg.idm
        # Lead-only target follows the existing IDM equilibrium, not a
        # scenario-specific slot distance.
        if lead.speed_mps >= o.free_flow_mps:
            # No finite same-speed equilibrium exists at the ego's free-flow
            # speed. Search a transient slot using the actual opening rate
            # and the existing bounded reference deceleration instead. This
            # is only a search target; _safe, rear safety and full departure
            # assessment still decide whether any maneuver is admissible.
            desired_gap = p.min_gap_m + max(0.0, v * p.time_headway_s +
                v * (v - lead.speed_mps) / (2 * math.sqrt(
                    p.max_accel_mps2 * p.comfortable_decel_mps2)))
            equilibrium = desired_gap / math.sqrt(self.accel / p.max_accel_mps2)
        else:
            equilibrium = (p.min_gap_m + v * p.time_headway_s) / math.sqrt(
                max(1e-3, 1 - (v / o.free_flow_mps) ** 4)
            )
        return ls - equilibrium - 4.465 - o.position_bound_m

    def _select(self, o, target, floor):
        remaining = o.distance_to_decision_m - o.required_lane_distance_m
        horizon = min(PREDICT_HORIZON_S, remaining / max(floor, 0.5))
        if horizon <= self.cfg.confirm_s:
            return None
        # Prefer the nearest gap behind the ego, never an acceleration into a
        # gap ahead. The actors' actual profiles are deliberately not read.
        ordered = sorted(target, key=lambda a: a.station_m)
        candidates = []
        for i, lead in enumerate(ordered):
            rear = ordered[i - 1] if i else None
            match = min(lead.speed_mps, o.free_flow_mps)
            if match < floor:
                continue
            center = self._center(o, lead, rear)
            if center >= o.station_m - o.position_bound_m:
                continue
            for k in range(1, math.floor(horizon / 0.25) + 1):
                tau = 0.25 * k
                station = self._yield_position(o, floor, tau)
                desired = self._center(o, lead, rear, tau)
                # Matching acceleration loses relative distance; allow it to
                # start before reaching the slot center.
                recovery = max(0.0, match - floor) ** 2 / (2 * self.accel)
                if station - desired > recovery + o.position_bound_m:
                    continue
                if self._safe(o, desired, match, target, tau).safe:
                    candidates.append((tau, o.station_m - center, lead, rear))
                    break
        for tau, _, lead, rear in sorted(candidates, key=lambda c: (c[0], c[1], c[2].id)):
            if self._rear_safe(o, floor, tau + self.cfg.max_duration_s):
                return lead.id, None if rear is None else rear.id, tau
        return None

    def _closing_rear_risk(self, o, target, normal_target):
        """Current-speed gap-search warning, never departure authority."""
        if o.desired_speed_schema != 1:
            return None
        rear = max((a for a in target if a.station_m < o.station_m),
                   key=lambda a: a.station_m, default=None)
        speed = min(o.speed_mps, float(normal_target))
        if rear is None or rear.speed_mps <= speed:
            return None
        remaining = o.distance_to_decision_m - o.required_lane_distance_m
        horizon = min(self.cfg.max_duration_s + self.cfg.confirm_s,
                      remaining / max(o.speed_mps, float(normal_target), .5))
        for k in range(1, math.floor(horizon / .25) + 1):
            seconds = .25 * k
            station = o.station_m + speed * seconds
            if rear.station_m + rear.speed_mps * seconds >= station:
                break
            terms = self._safe(o, station, speed, target, seconds)
            if not terms.safe and terms.unsafe_reason == 'unsafe_follower':
                return dict(actor_id=rear.id, time_s=seconds,
                            model='current_constant_speed_gap_search_only')
        return None

    def _ordinary_gap_time(self, o, target, normal_target):
        """Decline optional slowing when ordinary progress clears traffic.

        No crossing is authorized here. Use only an observed current driver
        source, target cars already behind within the position bound, and no
        current origin-lane leader. Project each rear car at the greater of
        its actual/current desired speed; keep ordinary ego progress at the
        smaller of current speed and the existing stronger target.
        """
        if o.desired_speed_schema != 1 or not target:
            return None
        low = min(o.speed_mps, float(normal_target))
        high = max(o.speed_mps, float(normal_target))
        if any(a.lane == o.current_lane and
               a.station_m >= o.station_m - o.position_bound_m for a in o.actors):
            return None
        if any(a.station_m >= o.station_m - o.position_bound_m or
               max(a.speed_mps, a.desired_speed_mps) >= low for a in target):
            return None
        upper = tuple(YieldActor(a.id, a.lane, a.station_m,
                                 max(a.speed_mps, a.desired_speed_mps),
                                 a.desired_speed_mps, a.reactive) for a in target)
        remaining = o.distance_to_decision_m - o.required_lane_distance_m
        horizon = min(PREDICT_HORIZON_S, remaining / max(high, 0.5))
        for k in range(1, math.floor(horizon / 0.25) + 1):
            tau = 0.25 * k
            if self._safe(o, o.station_m + low * tau, low, upper, tau).safe:
                return tau
        return None

    def _slew(self, desired, dt):
        # Critically damped reference, with its time scale derived from the
        # existing acceleration/jerk limits. Do not snap acceleration to zero
        # at the cap: that would violate the jerk bound at the end of a ramp.
        omega = self.jerk / self.accel
        error = desired - self.cap
        jerk = max(-self.jerk, min(self.jerk, omega * omega * error - 2 * omega * self.cap_accel))
        before = self.cap_accel
        self.cap_accel = max(-self.accel, min(self.accel, before + jerk * dt))
        self.cap += 0.5 * (before + self.cap_accel) * dt

    def step(self, o, normal_target):
        try:
            self._validate(o)
        except (ValueError, TypeError):
            return self._clear(o, "invalid_observation", "unavailable")
        if (
            type(normal_target) not in (float, int)
            or not math.isfinite(normal_target)
            or normal_target < 0
        ):
            return self._clear(o, "invalid_normal_target", "unavailable")
        if not o.requested or o.finished or not o.supported:
            return self._clear(
                o,
                "no_active_request"
                if not o.requested or o.finished
                else "unsupported_source_or_lane",
                "idle" if o.supported else "unavailable",
            )
        payload = tuple(o.actors)
        if self.last_time is not None:
            if o.time_s < self.last_time:
                self.last_time, self.last_actors = o.time_s, payload
                return self._clear(o, "clock_reversed", "unavailable")
            if o.time_s == self.last_time:
                if payload != self.last_actors:
                    return self._clear(o, "conflicting_traffic_epoch", "unavailable")
                return dict(self.last)
        if self.last_time is not None and o.time_s - self.last_time > self.max_epoch_gap_s:
            self.last_time, self.last_actors = o.time_s, payload
            return self._clear(o, "observation_gap", "unavailable")
        dt = 0.0 if self.last_time is None else o.time_s - self.last_time
        self.last_time, self.last_actors = o.time_s, payload
        if not o.requested or o.finished:
            return self._clear(o, "no_active_request")
        if not o.supported or abs(o.target_lane - o.current_lane) != 1 and not o.changing:
            return self._clear(o, "unsupported_source_or_lane", "unavailable")
        floor = self.cfg.min_speed_ratio * o.free_flow_mps
        if normal_target < floor:
            return self._clear(o, "normal_safety_constraint")
        if o.speed_mps < floor and self.pair is None:
            return self._clear(o, "below_planning_speed")
        if o.distance_to_decision_m <= o.required_lane_distance_m and not o.changing:
            return self._clear(o, "insufficient_remaining_road")
        target = tuple(a for a in o.actors if a.lane == o.target_lane)
        if any(not a.reactive for a in o.actors if a.lane in (o.current_lane, o.target_lane)):
            # This gap-creation model is qualified for IDM traffic. A scripted
            # actor has no car-following response contract; preserve the normal
            # lane-change/abort behavior instead of altering its trigger.
            return self._clear(o, "unsupported_traffic_reaction", "unavailable")
        current_terms = self._safe(o, o.station_m, o.speed_mps, target)
        predicted_ready = None
        anticipated = None
        if self.pair is None:
            if current_terms.safe:
                anticipated = self._closing_rear_risk(o, target, normal_target)
                if anticipated is None:
                    return self._clear(o, "gap_already_available")
            ordinary_ready = self._ordinary_gap_time(o, target, normal_target)
            if ordinary_ready is not None:
                result = self._clear(o, "ordinary_motion_opens_gap")
                result.update(ordinary_gap_ready_s=ordinary_ready,
                              normal_target_mps=float(normal_target),
                              target_gap_currently_safe=False)
                return result
            selected = self._select(o, target, floor)
            if selected is None:
                return self._clear(o, "no_reachable_behind_gap")
            lead_id, rear_id, predicted_ready = selected
            self.pair = (lead_id, rear_id)
            self.cap = min(float(normal_target), o.speed_mps)
            self.initial = dict(
                time_s=o.time_s,
                station_m=o.station_m,
                speed_mps=o.speed_mps,
                unsafe_reason=current_terms.unsafe_reason,
                current_gap_safe=current_terms.safe,
                anticipated_follower_risk=anticipated,
            )
        by_id = {a.id: a for a in target}
        lead = by_id.get(self.pair[0])
        rear = None if self.pair[1] is None else by_id.get(self.pair[1])
        if (
            lead is None
            or self.pair[1] is not None
            and (rear is None or rear.station_m >= lead.station_m)
        ):
            return self._clear(o, "selected_actor_missing", "unavailable")
        match = min(o.free_flow_mps, lead.speed_mps)
        center = self._center(o, lead, rear)
        recovery = max(0.0, match - o.speed_mps) ** 2 / (2 * self.accel)
        matching = o.changing or o.station_m - center <= recovery + o.position_bound_m
        desired = min(float(normal_target), max(floor, match) if matching else floor)
        if not o.changing and not self._rear_safe(
            o, desired, self.cfg.max_duration_s + self.cfg.confirm_s
        ):
            return self._clear(o, "current_lane_follower_would_brake_hard")
        # The normal safety owner already clips the applied reference. Keep
        # this inactive proposal synchronized to that ceiling so its later
        # release cannot expose a wound-up speed/acceleration state.
        if self.cap > float(normal_target):
            self.cap = float(normal_target)
            # Keep valid braking progress toward a lower yield target. Only
            # unserved positive acceleration can wind up behind this ceiling;
            # clearing negative state repeatedly stalls the braking ramp.
            self.cap_accel = min(0.0, self.cap_accel)
        self._slew(desired, dt)
        cap = min(float(normal_target), max(0.0, self.cap))
        tr = self._traffic(o, o.station_m, target)
        self.last = self._record(
            o,
            "matching" if matching else "yielding",
            "selected_behind_gap",
            cap,
            desired_cap_mps=desired,
            normal_target_mps=float(normal_target),
            reference_cap_mps=self.cap,
            predicted_ready_s=predicted_ready,
            target_gap_currently_safe=current_terms.safe,
            current_front_gap_bound_m=None
            if tr.leader(o.target_lane) is None
            else tr.leader(o.target_lane).gap_m,
            current_rear_gap_bound_m=None
            if tr.follower(o.target_lane) is None
            else tr.follower(o.target_lane).gap_m,
        )
        return dict(self.last)
