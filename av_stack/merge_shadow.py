"""Source-bound world projection for advisory merge studies, never controls."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math

import numpy as np

from av_stack.road_network import EPS, RoadNetwork, wrap
from behavior.merge_planner import (
    MergeActor,
    MergeGapPlanner,
    MergeObservation,
    MergeTrafficSnapshot,
)
from behavior.route_intent import TrafficCoverage
from physics_clock_contract import parse_physics_clock


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def number(value, name, minimum=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Invalid {name}")
    if minimum is not None and value < minimum:
        raise ValueError(f"Invalid {name}")
    return float(value)


def vector(value, name):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"Explicit three-vector required: {name}")
    return np.array([number(v, name) for v in value])


def fields(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"Explicit {name} fields required")


@dataclass(frozen=True)
class ProjectedBody:
    id: str
    road_id: str
    lane_id: str
    station_m: float
    lateral_m: float
    station_speed_mps: float
    lateral_speed_mps: float
    minimum_station_m: float
    maximum_station_m: float


@dataclass(frozen=True)
class CommonProjection:
    id: str
    frame_road_id: str
    station_m: float
    lateral_m: float
    station_speed_mps: float
    lateral_speed_mps: float
    minimum_station_m: float
    maximum_station_m: float


def project_body(network, body, road_id, window):
    """Project declared ground-plane body corners; never choose its road.

    Corner containment certifies the complete rectangle only in the straight
    uniform corridor required by MergeWorldShadow. Curved projection is math
    support, without a curved-body containment/forecast qualification.
    """
    fields(
        body,
        (
            "id",
            "road_id",
            "lane_id",
            "position_m",
            "velocity_mps",
            "heading_rad",
            "length_m",
            "width_m",
            "position_uncertainty_m",
            "speed_uncertainty_mps",
            "heading_uncertainty_rad",
        ),
        "body",
    )
    if not isinstance(body["id"], str) or not body["id"].strip() or len(body["id"]) > 120:
        raise ValueError("Persistent body identity required")
    if body["road_id"] != road_id or road_id not in network.curves:
        raise ValueError("Wrong declared body road")
    curve = network.curves[road_id]
    position, velocity = vector(body["position_m"], "position"), vector(
        body["velocity_mps"], "velocity"
    )
    heading = number(body["heading_rad"], "heading")
    length, width = number(body["length_m"], "length", 0), number(body["width_m"], "width", 0)
    if length <= 0 or width <= 0:
        raise ValueError("Positive body dimensions required")
    for name in ("position_uncertainty_m", "speed_uncertainty_mps", "heading_uncertainty_rad"):
        if number(body[name], name, 0) != 0:
            raise ValueError("Nonzero uncertainty needs a qualified interval prediction adapter")
    station, lateral = curve.project(position, window)
    frame = curve.frame(station)
    scale = 1 + frame.curvature_left_per_m * lateral
    if scale <= EPS or abs(velocity[1]) > EPS:
        raise ValueError("Unsupported projected motion")
    forward = np.array([math.sin(heading), 0.0, math.cos(heading)])
    right = np.array([math.cos(heading), 0.0, -math.sin(heading)])
    corners = [
        curve.project(position + a * length / 2 * forward + b * width / 2 * right, window)
        for a in (-1, 1)
        for b in (-1, 1)
    ]
    for s, d in [(station, lateral), *corners]:
        layout = curve.road.section(s).layout(s)
        if body["lane_id"] not in layout:
            raise ValueError("Body lane absent from declared road")
        center, lane_width = layout[body["lane_id"]]
        if lane_width <= 0 or abs(d - center) > lane_width / 2 + EPS:
            raise ValueError("Body straddles or leaves its declared lane")
    return ProjectedBody(
        body["id"],
        road_id,
        body["lane_id"],
        station,
        lateral,
        float(np.dot(velocity, frame.tangent) / scale),
        float(np.dot(velocity, frame.right)),
        min(s for s, _ in corners),
        max(s for s, _ in corners),
    )


class MergeWorldShadow:
    """Consume complete declared world batches; expose advisory rows only."""

    def __init__(
        self, network: RoadNetwork, planner: MergeGapPlanner, *, source_window, target_window
    ):
        self.network, self.planner = network, planner
        w = planner.window
        self.connection = network.topology.connections[w.connection_id]
        c = self.connection
        if (
            c.kind != "merge"
            or c.to_road != w.target_road_id
            or w.frame_id != f"merge:{network.source_sha256}:{c.id}"
            or w.lane_count != 2
        ):
            raise ValueError("Planner and connected merge frame disagree")
        self.source = network.curves[c.from_road]
        self.target = network.curves[c.to_road]
        self.source_window = self.source.validate_window(source_window)
        self.target_window = self.target.validate_window(target_window)
        # One straight, uniform section per interval; never sample across a bend/taper.
        for curve, window, lane in (
            (self.source, self.source_window, c.from_lane),
            (self.target, self.target_window, c.to_lane),
        ):
            if not any(
                s.start_m <= window[0] and window[1] <= s.end_m and s.curvature_right_per_m == 0
                for s in curve.segments
            ):
                raise ValueError("Advisory world planning requires straight supported intervals")
            section = curve.road.section(window[0])
            if window[1] > section.end_m or section.layout(window[0]) != section.layout(window[1]):
                raise ValueError("Advisory world planning requires a uniform lane section")
            if abs(section.layout(window[0])[lane][1] - w.lane_width_m) > EPS:
                raise ValueError("Corridor widths disagree")
        target_offset = self.target.road.section(w.start_m).layout(w.start_m)[c.to_lane][0]
        source_stations = []
        for station in self.source_window:
            frame = self.source.lane_frame(station, c.from_lane)
            s, d = self.target.project(frame.point, self.target_window)
            expected = (w.source_lane - w.target_lane) * w.lane_width_m
            if (
                abs(wrap(frame.heading_right_rad - self.target.frame(s).heading_right_rad)) > EPS
                or abs(d - target_offset - expected) > EPS
            ):
                raise ValueError("Ramp and target are not distinct adjacent parallel lanes")
            source_stations.append(s)
        half_body = planner.ego_length_m / 2
        if not (
            source_stations[0]
            <= w.start_m - half_body
            < w.hold_m
            <= w.end_m + half_body
            <= source_stations[1]
        ):
            raise ValueError("Declared corridor cannot support the complete merge window")
        source_section = self.source.road.section(self.source_window[0])
        target_section = self.target.road.section(self.target_window[0])
        source_index = [lane.id for lane in source_section.lanes].index(c.from_lane)
        target_index = [lane.id for lane in target_section.lanes].index(c.to_lane)
        right_ramp = w.source_lane > w.target_lane
        if source_index != (0 if right_ramp else len(source_section.lanes) - 1) or target_index != (
            len(target_section.lanes) - 1 if right_ramp else 0
        ):
            raise ValueError("Cross-road corridor must join the outer neighboring road edges")
        source_boundary = source_section.boundaries[source_index + (0 if right_ramp else 1)]
        target_boundary = target_section.boundaries[target_index + (1 if right_ramp else 0)]
        shift = self.source_window[0] - source_stations[0]
        if network.topology.crossing_blocked(
            c.from_road,
            [source_boundary],
            w.start_m + shift - half_body,
            w.end_m + shift + half_body,
        ) or network.topology.crossing_blocked(
            c.to_road, [target_boundary], w.start_m - half_body, w.end_m + half_body
        ):
            raise ValueError("Merge corridor intersects a mapped no-cross area")
        self.last_batch = None
        self.own_id = None
        self.body_dimensions = {}

    def _common(self, body):
        c = self.connection
        point, velocity = vector(body["position_m"], "position"), vector(
            body["velocity_mps"], "velocity"
        )
        s, d = self.target.project(point, self.target_window)
        frame = self.target.frame(s)
        if (
            abs(wrap(body["heading_rad"] - frame.heading_right_rad)) > EPS
            or abs(float(np.dot(velocity, frame.right))) > EPS
            or float(np.dot(velocity, frame.tangent)) < 0
        ):
            raise ValueError(
                "Nonparallel or opposite-direction body requires another forecast model"
            )
        return CommonProjection(
            body["id"],
            c.to_road,
            s,
            d,
            float(np.dot(velocity, frame.tangent)),
            0.0,
            s - body["length_m"] / 2,
            s + body["length_m"] / 2,
        )

    def observe(self, packet, now_s):
        w, c = self.planner.window, self.connection
        base = dict(
            schema_version="merge_world_shadow_v1",
            connection_id=c.id,
            map_sha256=self.network.source_sha256,
            command_authority=False,
            physical_merge_qualified=False,
            acquisition_qualified=False,
            assistance=[
                "simulator_world_actor_snapshot",
                "simulator_own_ground_pose",
                "analytic_map",
            ],
            projections=[],
            input_sha256=None,
        )
        try:
            now = number(now_s, "decision time", 0)
            # Snapshot caller-owned values; canonical JSON rejects non-finite payloads.
            raw = encoded(packet)
            if len(raw.encode()) > 2_000_000:
                raise ValueError("World batch exceeds the bounded schema size")
            packet = json.loads(raw)
            base["input_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
            fields(
                packet,
                (
                    "schema_version",
                    "map_sha256",
                    "connection_id",
                    "origin",
                    "batch_id",
                    "unity_frame_count",
                    "physics_clock_json",
                    "coverage",
                    "own",
                    "actors",
                ),
                "packet",
            )
            if (
                packet["schema_version"] != "merge_world_batch_v1"
                or packet["map_sha256"] != self.network.source_sha256
                or packet["connection_id"] != c.id
            ):
                raise ValueError("Wrong world batch schema/map/connection")
            if packet["origin"] not in ("synthetic_fixture", "native_unqualified"):
                raise ValueError("Explicit unqualified acquisition origin required")
            base["origin"] = packet["origin"]
            for key in ("batch_id", "unity_frame_count"):
                if type(packet[key]) is not int or packet[key] < 0:
                    raise ValueError("Invalid batch/frame identity")
            parsed = parse_physics_clock(
                packet["physics_clock_json"],
                expected_kind="vehicle",
                expected_unity_frame_count=packet["unity_frame_count"],
            )
            if parsed.clock is None or not parsed.clock.pose_clock_supported:
                raise ValueError("Supported original vehicle clock required")
            epoch = parsed.clock.physics_time_s
            age = now - epoch
            if not 0 <= age <= self.planner.max_input_age_s:
                raise ValueError("World batch is stale/future")
            coverage = packet["coverage"]
            fields(
                coverage,
                ("source_complete", "target_front", "target_side", "target_rear"),
                "coverage",
            )
            if any(type(v) is not bool for v in coverage.values()):
                raise ValueError("Explicit coverage booleans required")
            if not isinstance(packet["actors"], list) or len(packet["actors"]) > 1000:
                raise ValueError("Explicit bounded complete actor list required")
            own = project_body(self.network, packet["own"], c.from_road, self.source_window)
            if self.own_id is not None and own.id != self.own_id:
                raise ValueError("Own body identity changed within the observation episode")
            if (
                own.lane_id != c.from_lane
                or abs(packet["own"]["length_m"] - self.planner.ego_length_m) > EPS
            ):
                raise ValueError("Own ramp lane/body differs from the planner")
            if abs(packet["own"]["width_m"] - self.planner.lane_change.car_width_m) > EPS:
                raise ValueError("Own body width differs from its safety owner")
            common_own = self._common(packet["own"])
            current_body = dict(
                packet["own"],
                position_m=(
                    vector(packet["own"]["position_m"], "position")
                    + age * vector(packet["own"]["velocity_mps"], "velocity")
                ).tolist(),
            )
            project_body(self.network, current_body, c.from_road, self.source_window)
            projected, target_actors, source_occupied, ids = [], [], False, {own.id}
            for body in packet["actors"]:
                if not isinstance(body, dict) or body.get("road_id") not in (
                    c.from_road,
                    c.to_road,
                ):
                    raise ValueError("Unknown actor road cannot be omitted from coverage")
                road = body["road_id"]
                p = project_body(
                    self.network,
                    body,
                    road,
                    self.source_window if road == c.from_road else self.target_window,
                )
                if p.id in ids:
                    raise ValueError("Conflicting/duplicate actor identity")
                ids.add(p.id)
                common = self._common(body)
                projected.append(dict(declared=asdict(p), common=asdict(common)))
                if road == c.from_road:
                    if p.lane_id != c.from_lane:
                        raise ValueError("Wrong source-ramp lane")
                    source_occupied = True
                else:
                    if p.lane_id != c.to_lane:
                        raise ValueError("Wrong target traffic lane")
                    target_actors.append(
                        MergeActor(
                            p.id, common.station_m, common.station_speed_mps, body["length_m"]
                        )
                    )
            identity = (epoch, packet["batch_id"], base["input_sha256"])
            dimensions = {
                body["id"]: (body["length_m"], body["width_m"])
                for body in [packet["own"], *packet["actors"]]
            }
            if any(
                key in self.body_dimensions and value != self.body_dimensions[key]
                for key, value in dimensions.items()
            ):
                raise ValueError("Persistent body identity has conflicting dimensions")
            if self.last_batch is not None:
                old_epoch, old_id, old_hash = self.last_batch
                if (
                    epoch < old_epoch
                    or packet["batch_id"] < old_id
                    or epoch == old_epoch
                    and identity != self.last_batch
                    or epoch > old_epoch
                    and packet["batch_id"] <= old_id
                ):
                    raise ValueError("World epoch/batch is reversed or conflicting")
            self.last_batch = identity
            self.own_id = own.id
            self.body_dimensions.update(dimensions)
            station = common_own.station_m + age * common_own.station_speed_mps
            obs = MergeObservation(
                now,
                epoch,
                station,
                common_own.station_speed_mps,
                self.planner.profile_owner.lookup_speed(self.planner.base_profile, station),
                w.frame_id,
            )
            snapshot = MergeTrafficSnapshot(
                w.frame_id,
                c.to_road,
                w.target_lane,
                TrafficCoverage(
                    "gt_lane_table",
                    epoch,
                    coverage["target_front"],
                    coverage["target_side"],
                    coverage["target_rear"],
                ),
                tuple(target_actors),
                source_lane_clear=coverage["source_complete"] and not source_occupied,
            )
            plan = self.planner.evaluate(obs, snapshot)
            if plan.gap_clear:
                # Bound traffic extrapolation to the same straight mapped interval.
                proposal = plan.speed_proposal
                terminal = plan.entry_station_m + plan.lane_change_length_m
                nodes = np.unique(
                    np.r_[
                        proposal.stations_m[0],
                        terminal,
                        [s for s in proposal.stations_m if proposal.stations_m[0] < s < terminal],
                    ]
                )
                speeds = np.interp(nodes, proposal.stations_m, proposal.speeds_mps)
                horizon = sum(
                    2 * (b - a) / (v0 + v1)
                    for a, b, v0, v1 in zip(nodes[:-1], nodes[1:], speeds[:-1], speeds[1:])
                )
                for actor in target_actors:
                    if not (
                        self.target_window[0] <= actor.station_m - actor.length_m / 2
                        and actor.station_m + actor.speed_mps * (age + horizon) + actor.length_m / 2
                        <= self.target_window[1]
                    ):
                        raise ValueError("Forecast leaves the declared target map support")
            base.update(
                time_s=now,
                observed_time_s=epoch,
                input_age_s=age,
                own_projection=dict(declared=asdict(own), common=asdict(common_own)),
                projections=sorted(projected, key=lambda row: row["declared"]["id"]),
                coverage=coverage,
                advisory=plan.as_record(),
            )
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            OverflowError,
            ZeroDivisionError,
        ) as error:
            base["advisory"] = dict(
                state="unavailable",
                reason=str(error),
                gap_clear=False,
                source_available=False,
                command_authority=False,
                physical_merge_qualified=False,
                safe_hold_feasible=False,
                requires_external_safety_handling=True,
            )
        return base
