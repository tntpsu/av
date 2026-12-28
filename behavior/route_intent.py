"""Passive navigation observations. This module has no command/path writer."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math

from av_stack.road_topology import RoadTopology, number
from behavior.lane_change import LaneChangeConfig, change_duration_s

from route_intent_contract import SCHEMA, STATES


@dataclass(frozen=True)
class TrafficCoverage:
    source: str = "unavailable"
    observed_time_s: float | None = None
    front: bool = False
    side: bool = False
    rear: bool = False
    gap: str = "unknown"

    def snapshot(self, now_s, max_age_s):
        if self.source not in ("unavailable", "gt_lane_table", "surround_tracks"):
            raise ValueError("Unknown traffic coverage source")
        if self.gap not in ("unknown", "blocked", "clear"):
            raise ValueError("Unknown traffic gap assessment")
        if any(type(value) is not bool for value in (self.front, self.side, self.rear)):
            raise ValueError("Coverage fields require explicit booleans")
        age = None if self.observed_time_s is None else now_s - number(self.observed_time_s, "traffic epoch")
        fresh = age is not None and 0 <= age <= max_age_s
        complete = self.source != "unavailable" and self.front and self.side and self.rear and fresh
        return dict(source=self.source, observed_time_s=self.observed_time_s, age_s=age,
                    front=self.front, side=self.side, rear=self.rear, fresh=fresh,
                    gap=self.gap, decision_supported=bool(complete and self.gap == "clear"),
                    simulated_assistance=self.source == "gt_lane_table")


@dataclass(frozen=True)
class RouteObservation:
    time_s: float
    road_id: str
    lane_id: str
    station_m: float
    speed_mps: float
    design_speed_mps: float
    lane_feedback_source: str
    position_source: str
    source_available: bool = True
    road_frame_verified: bool = False
    kappa_horizon: tuple[tuple[float, float], ...] | None = None
    traffic: TrafficCoverage = field(default_factory=TrafficCoverage)
    execution_connection_id: str | None = None
    execution_state: str | None = None


def adjacent_preparation_lane(current_lane, exit_lane, lane_count):
    """The next lane toward the route goal; never request a skipped lane."""
    if (type(lane_count) is not int or lane_count < 1
            or any(type(lane) is not int or not 0 <= lane < lane_count
                   for lane in (current_lane, exit_lane))):
        raise ValueError("Exit preparation requires known lanes in the current topology")
    if current_lane == exit_lane:
        return current_lane
    return current_lane + (1 if exit_lane > current_lane else -1)


def preparation_budget(observation, section, sequence, cfg):
    speed = max(observation.speed_mps, observation.design_speed_mps, .5)
    distance = 0.0
    layout = section.layout(observation.station_m)
    for origin, target in zip(sequence, sequence[1:]):
        # The existing minimum-jerk/remaining-road-budget owner sizes every
        # adjacent move. Route intent does not introduce steering gains.
        width = abs(layout[target][0] - layout[origin][0])
        duration, _ = change_duration_s(cfg, width, speed, observation.kappa_horizon)
        if not math.isfinite(duration) or duration > cfg.max_duration_s:
            return None
        distance += speed * (duration + cfg.confirm_s + cfg.min_dwell_s)
    deceleration = number(cfg.idm.comfortable_decel_mps2, "IDM comfortable deceleration", minimum=0)
    if deceleration <= 0:
        raise ValueError("Holding model requires positive deceleration")
    holding = speed * speed / (2 * deceleration)
    if not math.isfinite(distance + holding):
        return None
    return dict(lane_sequence=list(sequence), required_changes=len(sequence) - 1,
                lane_sequence_distance_m=distance, holding_distance_m=holding,
                preparation_distance_m=distance + holding,
                holding_model="idm_comfortable_deceleration", design_speed_mps=speed)


class PassiveRouteIntent:
    def __init__(self, topology: RoadTopology, connection_id: str, lane_change: LaneChangeConfig,
                 *, max_input_age_s: float):
        if connection_id not in topology.connections:
            raise ValueError("Route references an unknown connection")
        if topology.connections[connection_id].kind not in ("exit", "merge"):
            raise ValueError("Passive route goal must be an exit or merge")
        self.topology = topology
        self.connection = topology.connections[connection_id]
        self.cfg = deepcopy(lane_change)
        self.max_input_age_s = number(max_input_age_s, "traffic freshness deadline", minimum=0)
        if self.max_input_age_s <= 0:
            raise ValueError("Traffic freshness deadline must be positive")
        self.reset()

    def reset(self):
        self._previous = None
        self._last_result = None
        self._missed = False

    def unavailable(self, reason):
        return dict(schema_version=SCHEMA, mode="passive", command_authority=False,
                    maneuver_authorized=False, connection_id=self.connection.id,
                    state="unavailable", reason=str(reason), source_available=False)

    def _preparation(self, observation, section, sequence):
        return preparation_budget(observation,section,sequence,self.cfg)

    def step(self, observation: RouteObservation):
        obs, connection = observation, self.connection
        now = number(obs.time_s, "native route epoch", minimum=0)
        station = number(obs.station_m, "route station", minimum=0)
        number(obs.speed_mps, "own speed", minimum=0)
        number(obs.design_speed_mps, "design speed", minimum=0)
        if obs.kappa_horizon is not None:
            previous_distance = -1.0
            for distance, curvature in obs.kappa_horizon:
                distance = number(distance, 'map preview distance', minimum=0)
                number(curvature, 'map preview curvature')
                if distance <= previous_distance:
                    raise ValueError('Map preview distances must increase')
                previous_distance = distance
        if type(obs.source_available) is not bool or type(obs.road_frame_verified) is not bool:
            raise ValueError("Route source flags require explicit booleans")
        if not obs.source_available:
            return self.unavailable("lane_state_unavailable")
        if obs.lane_feedback_source not in ("camera_lane_map_context", "lane_model", "unity_selected"):
            raise ValueError("Unknown lane feedback source")
        if obs.position_source not in ("assisted_gnss_map_station", "estimated_localization"):
            raise ValueError("Unknown localization source")
        traffic = obs.traffic.snapshot(now, self.max_input_age_s)
        if self._previous is not None:
            if now < self._previous.time_s:
                raise ValueError("Route clock reversed; explicit reset required")
            if now == self._previous.time_s:
                if obs != self._previous:
                    raise ValueError("Conflicting route observation at one native epoch")
                return deepcopy(self._last_result)
        road = self.topology.roads.get(obs.road_id)
        if road is None:
            raise ValueError("Route observation has an unknown road")
        section = road.section(station)
        if obs.lane_id not in section.layout(station) or section.layout(station)[obs.lane_id][1] <= 0:
            raise ValueError("Route observation has an absent/closed lane")
        result = dict(schema_version=SCHEMA, mode="passive", command_authority=False,
                      maneuver_authorized=False, connection_id=connection.id, kind=connection.kind,
                      time_s=now, road_id=obs.road_id, lane_id=obs.lane_id, station_m=station,
                      lane_feedback_source=obs.lane_feedback_source, position_source=obs.position_source,
                      road_frame_verified=obs.road_frame_verified, source_available=True,
                      traffic=traffic, execution_state=obs.execution_state,
                      execution_connection_id=obs.execution_connection_id,
                      target_road_id=connection.to_road, target_lane_id=connection.to_lane,
                      required_from_lane_id=connection.from_lane,
                      distance_to_decision_m=connection.decision_station_m - station,
                      preparation=None, assistance=[])
        if obs.position_source == "assisted_gnss_map_station":
            result["assistance"].append("assisted_gnss_map_station")
        if obs.lane_feedback_source != "camera_lane_map_context":
            result["assistance"].append("privileged_lateral_reference")
        if traffic['simulated_assistance']:
            result["assistance"].append("gt_lane_table")
        if obs.execution_state not in (None, "committed", "abort"):
            raise ValueError("Unknown route execution state")
        if obs.execution_state and obs.execution_connection_id != connection.id:
            raise ValueError("Unrelated lane changes cannot become route execution")

        if self._missed:
            state, reason = "missed_exit", "missed_exit_latched"
        elif obs.road_id == connection.to_road:
            if not obs.road_frame_verified or obs.lane_id != connection.to_lane:
                state, reason = "unavailable", "destination_frame_or_lane_unverified"
            else:
                state, reason = "completed", "observed_verified_destination_frame"
        elif obs.road_id != connection.from_road:
            state, reason = "unavailable", "outside_requested_route"
        elif obs.execution_state == "abort":
            state, reason = "abort", "explicit_matching_executor_abort"
        elif obs.execution_state == "committed":
            state, reason = "merge_committed" if connection.kind == "merge" else "exit_selected", "explicit_matching_executor_commit"
        elif connection.kind == "exit" and station >= connection.from_station_m:
            self._missed = True
            state, reason = "missed_exit", "still_on_source_road_after_connection"
        else:
            try:
                sequence = section.sequence(obs.lane_id, connection.from_lane)
            except ValueError:
                sequence = ()
            preparation = self._preparation(obs, section, sequence) if sequence else None
            result["preparation"] = preparation
            if connection.kind == "merge":
                if station > connection.from_station_m:
                    state, reason = "merge_wait", "past_connection_without_destination_frame"
                elif obs.lane_id != connection.from_lane:
                    state, reason = "merge_wait", "not_in_required_source_lane"
                elif station < connection.decision_station_m:
                    state, reason = "merge_approach", "approaching_merge_decision"
                elif traffic['decision_supported']:
                    state, reason = "merge_ready", "fresh_declared_gap_assessment"
                else:
                    state, reason = "merge_wait", "coverage_stale_unknown_or_gap_not_clear"
            elif obs.lane_id == connection.from_lane:
                if station < connection.decision_station_m:
                    state, reason = "exit_selected", "observed_in_exit_lane"
                else:
                    state, reason = "exit_selected", "past_lane_change_deadline_already_in_exit_lane"
            elif station >= connection.decision_station_m:
                self._missed = True
                state, reason = "missed_exit", "past_lane_change_deadline"
            elif preparation is None:
                state, reason = "prepare_exit", "lane_sequence_or_budget_unavailable"
            else:
                distance = connection.decision_station_m - station
                crossed = section.crossed_boundaries(sequence)
                lane_distance = preparation['lane_sequence_distance_m']
                blocked = (not set(crossed) <= section.crossable or
                           self.topology.crossing_blocked(obs.road_id, crossed, station, station + lane_distance))
                if distance < lane_distance:
                    self._missed = True
                    state, reason = "missed_exit", "lane_sequence_cannot_finish_before_deadline"
                elif blocked:
                    state, reason = "prepare_exit", "waiting_for_permitted_boundary_crossing"
                elif distance > preparation['preparation_distance_m']:
                    state, reason = "approach", "outside_derived_preparation_distance"
                else:
                    state, reason = "prepare_exit", "within_derived_preparation_distance"
        result.update(state=state, reason=reason)
        if state == "unavailable":
            result['source_available'] = False
        self._previous, self._last_result = obs, deepcopy(result)
        return result
