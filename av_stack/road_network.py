"""Connected, analytic map charts in Unity coordinates; no driving authority.

Station is plan-view arc length. Headings are right-positive from +Z. Connected
lane points and tangents determine a road's rigid placement; curvature continuity
is reported separately. Flat straight/arc maps are supported in this first slice.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from types import MappingProxyType, SimpleNamespace

import numpy as np

from av_stack.road_topology import RoadTopology, number

SCHEMA = 'road_network_geometry_v1'
EPS = 1e-8  # Numerical identity tolerance, not a driving/clearance allowance.


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class Frame:
    point: tuple[float, float, float]
    heading_right_rad: float
    curvature_left_per_m: float

    @property
    def tangent(self):
        return np.array([math.sin(self.heading_right_rad), 0., math.cos(self.heading_right_rad)])

    @property
    def right(self):
        return np.array([math.cos(self.heading_right_rad), 0., -math.sin(self.heading_right_rad)])


@dataclass(frozen=True)
class Placement:
    origin: tuple[float, float, float] = (0., 0., 0.)
    heading_right_rad: float = 0.

    def apply(self, point):
        x, y, z = point
        c, s = math.cos(self.heading_right_rad), math.sin(self.heading_right_rad)
        return np.array(self.origin) + [c*x+s*z, y, -s*x+c*z]


@dataclass(frozen=True)
class Segment:
    start_m: float
    end_m: float
    origin: tuple[float, float, float]
    heading_right_rad: float
    curvature_right_per_m: float

    def frame(self, station):
        u = station-self.start_m
        h, k = self.heading_right_rad, self.curvature_right_per_m
        if k == 0:
            delta = [u*math.sin(h), 0., u*math.cos(h)]
        else:
            delta = [(math.cos(h)-math.cos(h+k*u))/k, 0., (math.sin(h+k*u)-math.sin(h))/k]
        return Frame(tuple(np.array(self.origin)+delta), h+k*u, -k)


@dataclass(frozen=True,init=False)
class RoadCurve:
    road: object
    segments: tuple[Segment,...]
    placement: Placement

    def __init__(self, road, segments, placement=Placement()):
        object.__setattr__(self,'road',road)
        object.__setattr__(self,'placement',placement)
        built, station, pose = [], 0., Frame((0., 0., 0.), 0., 0.)
        for raw in segments:
            if number(raw.get('grade', 0), 'map grade') != 0:
                raise ValueError('Connected chart geometry requires flat roads; grade smoothing is not modeled')
            if raw.get('type', 'straight') == 'straight':
                length, k = number(raw.get('length'), 'length', minimum=0), 0.
            else:
                radius = number(raw.get('radius'), 'radius', minimum=0)
                length = radius*math.radians(number(raw.get('angle_deg', raw.get('angle')), 'angle'))
                k = (1 if raw.get('direction', 'left') == 'right' else -1)/radius
            segment = Segment(station, station+length, pose.point, pose.heading_right_rad, k)
            built.append(segment)
            station += length
            pose = segment.frame(station)
        object.__setattr__(self,'segments',tuple(built))

    def placed(self, placement):
        result = object.__new__(RoadCurve)
        object.__setattr__(result,'road',self.road)
        object.__setattr__(result,'segments',self.segments)
        object.__setattr__(result,'placement',placement)
        return result

    def frame(self, station):
        station = self.road.station(station)  # Same numerical endpoint convention as topology.
        segment = next((v for v in self.segments if v.start_m <= station < v.end_m), self.segments[-1])
        local = segment.frame(station)
        return Frame(tuple(self.placement.apply(local.point)),
                     wrap(local.heading_right_rad+self.placement.heading_right_rad), local.curvature_left_per_m)

    def lane_frame(self, station, lane_id):
        section = self.road.section(station)
        layout = section.layout(station)
        if lane_id not in layout or layout[lane_id][1] <= 0:
            raise ValueError('Connection lane is closed or absent')
        offset, _ = layout[lane_id]
        width_rate = (section.left_edge_m[1]-section.left_edge_m[0])/(section.end_m-section.start_m)
        for lane in section.lanes:
            rate = (lane.width[1]-lane.width[0])/(section.end_m-section.start_m)
            if lane.id == lane_id:
                width_rate += rate/2
                break
            width_rate += rate
        frame = self.frame(station)
        a, b = 1+frame.curvature_left_per_m*offset, width_rate
        if a <= 0:
            raise ValueError('Offset lane folds its road coordinate chart')
        heading_delta = math.atan2(b, a)
        delta_rate = -b*frame.curvature_left_per_m*b/(a*a+b*b)
        return Frame(tuple(np.array(frame.point)+offset*frame.right), wrap(frame.heading_right_rad+heading_delta),
                     (frame.curvature_left_per_m-delta_rate)/math.hypot(a,b))

    def world_point(self, station, offset):
        frame = self.frame(station)
        return np.array(frame.point)+number(offset, 'lateral offset')*frame.right

    def project(self, point, window):
        """Unique perpendicular foot in an explicit local station window.

        A clamped endpoint with longitudinal residual is not a valid chart. No
        nearest-station guess resolves intersections or repeated turns silently.
        """
        point = np.asarray(point, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError('Invalid map point')
        lo, hi = self.validate_window(window)
        # Rotate into the road's local analytic frame.
        local = Placement((0.,0.,0.), -self.placement.heading_right_rad).apply(point-np.array(self.placement.origin))
        candidates = []
        for segment in self.segments:
            a, b = max(lo, segment.start_m), min(hi, segment.end_m)
            if a > b:
                continue
            k, h = segment.curvature_right_per_m, segment.heading_right_rad
            origin = np.array(segment.origin)
            stations = [a,b]
            if k == 0:
                tangent = np.array([math.sin(h),0.,math.cos(h)])
                stations.append(float(np.clip(segment.start_m+np.dot(local-origin,tangent),a,b)))
            else:
                center = origin+np.array([math.cos(h)/k,0.,-math.sin(h)/k])
                radial = local-center
                if math.hypot(radial[0],radial[2]) < EPS:
                    raise ValueError('Arc center has no unique road projection')
                angle = math.atan2(k*radial[2],-k*radial[0])
                ha, hb = h+k*(a-segment.start_m), h+k*(b-segment.start_m)
                first = math.ceil((min(ha,hb)-angle)/math.tau-EPS)
                last = math.floor((max(ha,hb)-angle)/math.tau+EPS)
                if last-first > 10000:
                    raise ValueError('Projection window contains too many revolutions')
                stations += [segment.start_m+(angle+n*math.tau-h)/k for n in range(first,last+1)]
            for station in stations:
                if not a-EPS <= station <= b+EPS:
                    continue
                station = min(b,max(a,station))
                frame = self.frame(station)
                delta = point-np.array(frame.point)
                residual = float(np.dot(delta,frame.tangent))
                if abs(residual) > EPS or abs(delta[1]) > EPS:
                    continue
                offset = float(np.dot(delta,frame.right))
                candidates.append((float(np.dot(delta,delta)),station,offset))
        if not candidates:
            raise ValueError('Point has no perpendicular foot inside the declared chart window')
        candidates.sort()
        best = candidates[0]
        if any(abs(v[1]-best[1]) > EPS and abs(v[0]-best[0]) <= EPS for v in candidates[1:]):
            raise ValueError('Ambiguous road projection')
        frame = self.frame(best[1])
        if 1+frame.curvature_left_per_m*best[2] <= EPS:
            raise ValueError('Singular/folded destination Frenet chart')
        return best[1],best[2]

    def validate_window(self, window):
        if not isinstance(window,(tuple,list)) or len(window)!=2:
            raise ValueError('An explicit two-station chart window is required')
        lo,hi = [number(v,'chart window',minimum=0) for v in window]
        if not lo < hi <= self.road.length_m+EPS:
            raise ValueError('Invalid chart window')
        return lo,min(hi,self.road.length_m)

    def smooth_support(self, station, radius):
        lo,hi = station-radius,station+radius
        if lo<0 or hi>self.road.length_m:
            return False
        for before,after in zip(self.segments,self.segments[1:]):
            if lo <= before.end_m <= hi and before.curvature_right_per_m != after.curvature_right_per_m:
                return False
        return True


@dataclass(frozen=True,init=False)
class RoadNetwork:
    topology: RoadTopology
    curves: object
    _source_json: str
    source_sha256: str

    def __init__(self, topology, curves, source):
        object.__setattr__(self,'topology',topology)
        object.__setattr__(self,'curves',MappingProxyType(curves))
        encoded = json.dumps(source,sort_keys=True,separators=(',',':'),allow_nan=False)
        object.__setattr__(self,'_source_json',encoded)
        object.__setattr__(self,'source_sha256',hashlib.sha256(encoded.encode()).hexdigest())

    @classmethod
    def from_track(cls, track):
        if track.get('template') or track.get('loop_connector'):
            raise ValueError('Connected geometry requires explicit straight/arc roads without loop connectors')
        topology = RoadTopology.from_track(track)
        declaration = topology.snapshot()['declaration']
        raw_curves = {rid:RoadCurve(road,track['segments'] if rid==topology.root_road_id else declaration['roads'][rid]['segments'])
                      for rid,road in topology.roads.items()}
        root = topology.root_road_id
        origin = tuple(number(track.get('start_'+v,0),'root start')+number(track.get('offset_'+v,0),'root offset') for v in ('x','y','z'))
        placed = {root:raw_curves[root].placed(Placement(origin,math.radians(number(track.get('start_heading_deg',0),'root heading'))))}
        while len(placed)<len(raw_curves):
            changed = False
            for connection in topology.connections.values():
                ends = [(connection.from_road,connection.from_lane,connection.from_station_m),
                        (connection.to_road,connection.to_lane,connection.to_station_m)]
                for known,unknown in (ends,ends[::-1]):
                    rid,lid,station = known
                    target,tlane,tstation = unknown
                    if rid not in placed or target in placed:
                        continue
                    a = placed[rid].lane_frame(station,lid)
                    b = raw_curves[target].lane_frame(tstation,tlane)
                    heading = wrap(a.heading_right_rad-b.heading_right_rad)
                    shift = np.array(a.point)-Placement((0.,0.,0.),heading).apply(b.point)
                    placed[target] = raw_curves[target].placed(Placement(tuple(shift),heading))
                    changed = True
            if not changed:
                raise ValueError('Unanchored/disconnected road geometry')
        result = cls(topology,placed,deepcopy(track))
        for seam in result.seams():
            if seam['position_error_m']>EPS or abs(seam['heading_error_rad'])>EPS:
                raise ValueError('Connected map has incompatible repeated/cyclic lane anchors')
        return result

    def seams(self):
        result = []
        for c in self.topology.connections.values():
            a = self.curves[c.from_road].lane_frame(c.from_station_m,c.from_lane)
            b = self.curves[c.to_road].lane_frame(c.to_station_m,c.to_lane)
            jump = b.curvature_left_per_m-a.curvature_left_per_m
            result.append(dict(connection_id=c.id,from_road=c.from_road,to_road=c.to_road,
                from_station_m=c.from_station_m,to_station_m=c.to_station_m,
                position_error_m=float(np.linalg.norm(np.array(a.point)-b.point)),
                heading_error_rad=wrap(b.heading_right_rad-a.heading_right_rad),
                lane_curvature_jump_per_m=jump,curvature_continuous=abs(jump)<=EPS,
                branch_control_supported=False))
        return result

    def reframe(self, connection_id, station, offset, destination_window):
        if connection_id not in self.topology.connections:
            raise ValueError('Unknown map connection')
        c = self.topology.connections[connection_id]
        source,target = self.curves[c.from_road],self.curves[c.to_road]
        a = source.frame(station)
        if 1+a.curvature_left_per_m*offset <= EPS:
            raise ValueError('Singular/folded source Frenet chart')
        point = source.world_point(station,offset)
        s,d = target.project(point,destination_window)
        b = target.frame(s)
        source_scale,target_scale = 1+a.curvature_left_per_m*offset,1+b.curvature_left_per_m*d
        j = np.eye(4)
        j[:2,:2] = [[np.dot(b.tangent,a.tangent)*source_scale/target_scale,np.dot(b.tangent,a.right)/target_scale],
                     [np.dot(b.right,a.tangent)*source_scale,np.dot(b.right,a.right)]]
        return s,d,j

    def sample(self, road_id, spacing_m=1.):
        spacing = number(spacing_m,'sample spacing',minimum=0)
        if spacing <= 0:
            raise ValueError('Sample spacing must be positive')
        curve = self.curves[road_id]
        stations = {0.,curve.road.length_m}
        for segment in curve.segments:
            ratio = (segment.end_m-segment.start_m)/spacing
            if not math.isfinite(ratio) or ratio>1_000_000-len(stations):
                raise ValueError('Requested map sampling exceeds its bounded export size')
            steps = max(1,math.ceil(ratio))
            stations.update(np.linspace(segment.start_m,segment.end_m,steps+1).tolist())
        stations.update(s.start_m for s in curve.road.sections)
        for c in self.topology.connections.values():
            if c.from_road==road_id:stations.add(curve.road.station(c.from_station_m))
            if c.to_road==road_id:stations.add(curve.road.station(c.to_station_m))
        stations = np.array(sorted(stations))
        if len(stations)>1_000_000:
            raise ValueError('Requested map sampling exceeds its bounded export size')
        points = np.array([curve.frame(s).point for s in stations])
        surface = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        return stations,points,surface

    def road_model(self, road_id, spacing_m=1.,line_width_m=.2):
        """Adapt a uniform road to the existing camera LaneMap input contract."""
        curve = self.curves[road_id]
        sections = curve.road.sections
        initial = sections[0].layout(0.)
        if any(section.layout(station)!=initial for section in sections for station in (section.start_m,section.end_m)):
            raise ValueError('Existing camera LaneMap requires a uniform lane layout')
        widths = [v[1] for v in initial.values()]
        if any(abs(v-widths[0])>EPS for v in widths) or abs(sections[0].left_edge_m[0]+len(widths)*widths[0]/2)>EPS:
            raise ValueError('Existing camera LaneMap requires equal centered lanes')
        line_width = number(line_width_m,'paint width',minimum=0)
        if line_width<=0:
            raise ValueError('Paint width must be positive')
        stations,points,surface = self.sample(road_id,spacing_m)
        normals = np.array([curve.frame(s).right for s in stations])
        boundaries = {}
        for i in range(len(widths)+1):
            offset = (i-len(widths)/2)*widths[0]
            center = points+normals*offset
            boundaries[i] = (None,None,surface,np.stack([center-normals*line_width/2,center+normals*line_width/2],axis=1))
        return SimpleNamespace(points=points,distances=surface,lanes=len(widths),lane_width=widths[0],boundaries=boundaries,
                               plan_stations=stations,curve=curve,road_id=road_id)

    def snapshot(self, spacing_m=1.):
        roads = []
        for rid,curve in self.curves.items():
            stations,points,surface = self.sample(rid,spacing_m)
            sections = []
            for station in stations:
                section = curve.road.section(station)
                frame = curve.frame(station)
                layout = section.layout(station)
                sections.append(dict(station_m=float(station),lanes=[dict(id=lid,center_m=center,width_m=width,
                    point=dict(zip(('x','y','z'),curve.world_point(station,center)))) for lid,(center,width) in layout.items()],
                    boundary_ids=list(section.boundaries),crossable_boundary_ids=sorted(section.crossable)))
            roads.append(dict(id=rid,length_plan_m=curve.road.length_m,
                points=[dict(zip(('x','y','z'),point)) for point in points],
                headings_right_rad=[curve.frame(s).heading_right_rad for s in stations],
                curvatures_left_per_m=[curve.frame(s).curvature_left_per_m for s in stations],
                plan_stations_m=stations.tolist(),surface_stations_m=surface.tolist(),cross_sections=sections))
        return dict(schema_version=SCHEMA,source_sha256=self.source_sha256,root_road_id=self.topology.root_road_id,
                    branch_control_supported=False,roads=roads,connections=self.seams())
