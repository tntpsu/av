"""Static lane connectivity for O4, declared inside the existing track YAML.

The root road reuses the track's existing segments. Other roads declare segments
in the same format. This contract describes geometry; it grants no steering or
localization authority. Rendering branches and transferring an estimated frame
are separate release gates.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
import re
from types import MappingProxyType
from typing import Mapping

from av_stack.track_geometry import lane_layout

SCHEMA = "road_topology_v1"


def number(value, name, *, minimum=None):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise ValueError(f"Invalid {name}")
    return result


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,119}", value):
        raise ValueError(f"Invalid topology identifier: {value!r}")
    return value


def fields(value, allowed, name):
    if not isinstance(value, Mapping) or set(value) - set(allowed):
        raise ValueError(f"Invalid {name} fields")


def pair(value, name, *, minimum=None):
    values = value if isinstance(value, (list, tuple)) else (value, value)
    if len(values) != 2:
        raise ValueError(f"{name} requires a scalar or two endpoint values")
    return tuple(number(v, name, minimum=minimum) for v in values)


def geometry_length(segments):
    """Plan-view station, using the same straight/arc segment units as TrackPath."""
    if not isinstance(segments, list) or not segments:
        raise ValueError("Road requires existing straight/arc segments")
    total = 0.0
    for segment in segments:
        if not isinstance(segment, Mapping):
            raise ValueError("Invalid road segment")
        kind = segment.get("type", "straight")
        if kind == "straight":
            length = number(segment.get("length"), "segment length", minimum=0)
        elif kind == "arc":
            radius = number(segment.get("radius"), "arc radius", minimum=0)
            angle = number(segment.get("angle_deg", segment.get("angle")), "arc angle", minimum=0)
            if segment.get("direction", "left") not in ("left", "right") or radius == 0:
                raise ValueError("Invalid arc direction/radius")
            length = radius * math.radians(angle)
        else:
            raise ValueError(f"Unsupported road segment: {kind}")
        if length <= 0:
            raise ValueError("Road segments must have positive length")
        total += length
    return total


@dataclass(frozen=True)
class Lane:
    id: str
    width: tuple[float, float]


@dataclass(frozen=True)
class LaneSection:
    id: str
    start_m: float
    end_m: float
    left_edge_m: tuple[float, float]
    lanes: tuple[Lane, ...]
    boundaries: tuple[str, ...]
    crossable: frozenset[str]

    def layout(self, station_m):
        f = (number(station_m, "station") - self.start_m) / (self.end_m - self.start_m)
        if not -1e-9 <= f <= 1 + 1e-9:
            raise ValueError("Station outside lane section")
        f = min(1.0, max(0.0, f))
        cursor = self.left_edge_m[0] + f * (self.left_edge_m[1] - self.left_edge_m[0])
        result = {}
        for lane in self.lanes:
            width = lane.width[0] + f * (lane.width[1] - lane.width[0])
            result[lane.id] = (cursor + width / 2, width)
            cursor += width
        return result

    def sequence(self, origin, destination):
        names = [lane.id for lane in self.lanes]
        if origin not in names or destination not in names:
            raise ValueError("Required lane is absent from current section")
        a, b = names.index(origin), names.index(destination)
        step = 1 if b >= a else -1
        return tuple(names[i] for i in range(a, b + step, step))

    def crossed_boundaries(self, sequence):
        names = [lane.id for lane in self.lanes]
        return tuple(self.boundaries[max(names.index(a), names.index(b))]
                     for a, b in zip(sequence, sequence[1:]))


@dataclass(frozen=True)
class Road:
    id: str
    length_m: float
    sections: tuple[LaneSection, ...]

    def station(self, station_m):
        """Normalize only the same 1e-8m roundoff accepted at section joins."""
        station_m = number(station_m, "road station")
        if station_m < -1e-8 or station_m > self.length_m + 1e-8:
            raise ValueError("Station beyond road")
        return min(self.length_m, max(0., station_m))

    def section(self, station_m):
        station_m = self.station(station_m)
        for section in self.sections:
            if section.start_m <= station_m < section.end_m:
                return section
        return self.sections[-1]  # the exact open-road endpoint


@dataclass(frozen=True)
class Connection:
    id: str
    kind: str
    from_road: str
    from_lane: str
    from_station_m: float
    to_road: str
    to_lane: str
    to_station_m: float
    decision_station_m: float


@dataclass(frozen=True)
class NoCrossArea:
    id: str
    road: str
    start_m: float
    end_m: float
    boundaries: frozenset[str]


@dataclass(frozen=True)
class RoadTopology:
    root_road_id: str
    roads: Mapping[str, Road]
    connections: Mapping[str, Connection]
    no_cross_areas: tuple[NoCrossArea, ...]
    _declaration_json: str
    _root_geometry_json: str
    geometry_sha256: str

    @classmethod
    def from_track(cls, track):
        layout = lane_layout(track)
        declaration = deepcopy(track.get("route_topology"))
        if declaration is None:
            root = "mainline"
            boundaries = [f"{root}/boundary/{i}" for i in range(layout.lanes + 1)]
            declaration = dict(schema_version=SCHEMA, root_road_id=root, roads={root: dict(sections=[dict(
                id="main", start_m=0, end_m=geometry_length(track.get("segments")),
                left_edge_m=-layout.lanes * layout.lane_width_m / 2,
                lanes=[dict(id=f"{root}/lane/{i}", width_m=layout.lane_width_m) for i in range(layout.lanes)],
                boundary_ids=boundaries,
                crossable_boundary_ids=boundaries[1:-1] if layout.lane_change_permitted else [])])},
                connections=[], no_cross_areas=[])
        fields(declaration, ("schema_version", "root_road_id", "roads", "connections", "no_cross_areas"), "topology")
        if declaration.get("schema_version") != SCHEMA:
            raise ValueError("Unsupported road topology schema")
        root = identifier(declaration.get("root_road_id"))
        raw_roads = declaration.get("roads")
        if not isinstance(raw_roads, Mapping) or root not in raw_roads:
            raise ValueError("Missing root road")
        roads, lane_owners, boundary_owners = {}, {}, {}
        geometry = {root: deepcopy(track.get("segments"))}
        for road_id, raw in raw_roads.items():
            identifier(road_id)
            fields(raw, ("sections", "segments"), "road")
            if road_id == root and "segments" in raw:
                raise ValueError("Root geometry must reuse the track segments")
            segments = track.get("segments") if road_id == root else raw.get("segments")
            length = geometry_length(segments)
            geometry[road_id] = deepcopy(segments)
            raw_sections = raw.get("sections")
            if not isinstance(raw_sections, list) or not raw_sections:
                raise ValueError("Road requires lane sections")
            sections, seen_sections = [], set()
            for raw_section in raw_sections:
                fields(raw_section, ("id", "start_m", "end_m", "left_edge_m", "lanes",
                                     "boundary_ids", "crossable_boundary_ids"), "lane section")
                sid = identifier(raw_section.get("id"))
                if sid in seen_sections:
                    raise ValueError("Duplicate lane section ID")
                seen_sections.add(sid)
                start = number(raw_section.get("start_m"), "section start", minimum=0)
                end = number(raw_section.get("end_m"), "section end", minimum=0)
                expected_start = sections[-1].end_m if sections else 0.0
                if abs(start - expected_start) > 1e-8 or end <= start or end > length + 1e-8:
                    raise ValueError("Lane sections must cover the road without gaps or overlap")
                lane_rows = raw_section.get("lanes")
                if not isinstance(lane_rows, list) or not lane_rows:
                    raise ValueError("Section requires lanes")
                lanes = []
                for row in lane_rows:
                    fields(row, ("id", "width_m"), "lane")
                    lid = identifier(row.get("id"))
                    width = pair(row.get("width_m"), "lane width", minimum=0)
                    if max(width) == 0 or lid in {lane.id for lane in lanes}:
                        raise ValueError("Duplicate or zero-width lane")
                    if lane_owners.setdefault(lid, road_id) != road_id:
                        raise ValueError("Lane ID cannot silently change road frame")
                    lanes.append(Lane(lid, width))
                boundaries = raw_section.get("boundary_ids")
                crossable = raw_section.get("crossable_boundary_ids", [])
                if not isinstance(boundaries, list) or len(boundaries) != len(lanes) + 1:
                    raise ValueError("Each lane needs two ordered boundaries")
                boundaries = tuple(identifier(v) for v in boundaries)
                if len(set(boundaries)) != len(boundaries) or not isinstance(crossable, list):
                    raise ValueError("Invalid boundary IDs")
                for bid in boundaries:
                    if boundary_owners.setdefault(bid, road_id) != road_id:
                        raise ValueError("Boundary ID cannot silently change road frame")
                if not set(crossable) <= set(boundaries[1:-1]):
                    raise ValueError("Only declared internal boundaries can be crossable")
                section = LaneSection(sid, start, end, pair(raw_section.get("left_edge_m"), "left edge"),
                                      tuple(lanes), boundaries, frozenset(crossable))
                if sections:
                    previous = sections[-1]
                    before, after = previous.layout(start), section.layout(start)
                    if any(before[lid][1] > 1e-8 for lid in set(before) - set(after)):
                        raise ValueError("A disappearing lane must taper to zero width")
                    if any(after[lid][1] > 1e-8 for lid in set(after) - set(before)):
                        raise ValueError("A new lane must begin at zero width")
                    for lid in set(before) & set(after):
                        if any(abs(a - b) > 1e-7 for a, b in zip(before[lid], after[lid])):
                            raise ValueError("Persistent lane geometry jumps at section boundary")
                        ia = [v.id for v in previous.lanes].index(lid)
                        ib = [v.id for v in section.lanes].index(lid)
                        if previous.boundaries[ia:ia + 2] != section.boundaries[ib:ib + 2]:
                            raise ValueError("Persistent lane boundaries changed identity")
                sections.append(section)
            if abs(sections[-1].end_m - length) > 1e-8:
                raise ValueError("Lane sections do not cover road end")
            roads[road_id] = Road(road_id, length, tuple(sections))

        connections = {}
        raw_connections = declaration.get("connections", [])
        if not isinstance(raw_connections, list):
            raise ValueError("Connections must be a list")
        for raw in raw_connections:
            fields(raw, ("id", "kind", "from_road", "from_lane", "from_station_m", "to_road", "to_lane",
                         "to_station_m", "decision_station_m"), "connection")
            cid = identifier(raw.get("id"))
            if cid in connections or raw.get("kind") not in ("continue", "exit", "merge"):
                raise ValueError("Duplicate or invalid connection")
            connection = Connection(cid, raw["kind"], identifier(raw.get("from_road")), identifier(raw.get("from_lane")),
                                    number(raw.get("from_station_m"), "connection station", minimum=0),
                                    identifier(raw.get("to_road")), identifier(raw.get("to_lane")),
                                    number(raw.get("to_station_m"), "destination station", minimum=0),
                                    number(raw.get("decision_station_m"), "decision station", minimum=0))
            if connection.decision_station_m > connection.from_station_m:
                raise ValueError("Decision must precede the connection")
            for rid, lid, station in [(connection.from_road, connection.from_lane, connection.from_station_m),
                                      (connection.to_road, connection.to_lane, connection.to_station_m)]:
                if rid not in roads or lid not in roads[rid].section(station).layout(station):
                    raise ValueError("Connection references an unknown road/lane")
                if roads[rid].section(station).layout(station)[lid][1] <= 0:
                    raise ValueError("Connection cannot use a closed lane")
            roads[connection.from_road].section(connection.decision_station_m)
            connections[cid] = connection
        areas = []
        raw_areas = declaration.get("no_cross_areas", [])
        if not isinstance(raw_areas, list):
            raise ValueError("No-cross areas must be a list")
        for raw in raw_areas:
            fields(raw, ("id", "road", "start_m", "end_m", "boundary_ids"), "no-cross area")
            aid, rid = identifier(raw.get("id")), identifier(raw.get("road"))
            start, end = number(raw.get("start_m"), "no-cross start", minimum=0), number(raw.get("end_m"), "no-cross end", minimum=0)
            boundaries = raw.get("boundary_ids")
            if rid not in roads or start >= end or end > roads[rid].length_m or aid in {a.id for a in areas}:
                raise ValueError("Invalid no-cross interval")
            if not isinstance(boundaries, list) or not boundaries:
                raise ValueError("No-cross area requires boundaries")
            if any(boundary_owners.get(b) != rid for b in boundaries):
                raise ValueError("No-cross boundary is outside its road")
            areas.append(NoCrossArea(aid, rid, start, end, frozenset(boundaries)))
        encoded = json.dumps(declaration, sort_keys=True, separators=(",", ":"), allow_nan=False)
        geometry_hash = hashlib.sha256(json.dumps(geometry, sort_keys=True, allow_nan=False).encode()).hexdigest()
        return cls(root, MappingProxyType(roads), MappingProxyType(connections), tuple(areas), encoded,
                   json.dumps(geometry[root], sort_keys=True, allow_nan=False), geometry_hash)

    def snapshot(self):
        return dict(schema_version=SCHEMA, declaration=json.loads(self._declaration_json),
                    root_segments=json.loads(self._root_geometry_json),
                    declaration_sha256=hashlib.sha256(self._declaration_json.encode()).hexdigest(),
                    geometry_sha256=self.geometry_sha256, branch_control_supported=False)

    def crossing_blocked(self, road, boundaries, start_m, end_m):
        return any(a.road == road and set(boundaries) & a.boundaries
                   and start_m < a.end_m and end_m >= a.start_m for a in self.no_cross_areas)

    def supports_uniform_root(self, track):
        """The current renderer/observer support only their existing uniform root."""
        expected = lane_layout(track)
        sections = self.roads[self.root_road_id].sections
        ids = tuple(lane.id for lane in sections[0].lanes)
        for section in sections:
            if tuple(lane.id for lane in section.lanes) != ids or len(ids) != expected.lanes:
                return False
            for station in (section.start_m, section.end_m):
                for i, (center, width) in enumerate(section.layout(station).values()):
                    if abs(width - expected.lane_width_m) > 1e-8:
                        return False
                    if abs(center - (i - (expected.lanes - 1) / 2) * expected.lane_width_m) > 1e-8:
                        return False
        return True
