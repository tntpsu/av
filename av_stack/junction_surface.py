"""Offline source-bound junction meshes; geometry alone grants no driving authority.

Shapely is imported only by this opt-in export module. A surface specification
styles existing map geometry; it cannot introduce a second road centerline.
"""
from __future__ import annotations

import hashlib
import json
import math
import numpy as np
import shapely
from shapely.geometry import Polygon, LineString
from av_stack.road_topology import fields, identifier, number

SCHEMA = 'road_junction_surface_v1'
SPEC_SCHEMA = 'road_junction_surface_spec_v1'
MESH_GRID_M = 2**-11  # Binary grid; exact float32 coordinates within 8 km.


def polygons(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == 'Polygon':
        return [geometry]
    if hasattr(geometry, 'geoms'):
        return [p for g in geometry.geoms for p in polygons(g)]
    return []


def checked(geometry, label):
    if geometry.is_empty or not geometry.is_valid or geometry.area <= 0:
        raise ValueError(f'Invalid or empty {label}')
    return geometry


def edges(curve, station):
    layout = list(curve.road.section(station).layout(station).values())
    return layout[0][0]-layout[0][1]/2, layout[-1][0]+layout[-1][1]/2


def mesh(geometry, height, identity, kind):
    """Constrained triangles retain concavities and holes; check area closure."""
    original = shapely.union_all(polygons(geometry))
    geometry = checked(shapely.set_precision(original, MESH_GRID_M), 'quantized mesh')
    if max(abs(v) for v in geometry.bounds)/MESH_GRID_M >= 2**24:
        raise ValueError('World coordinates exceed the exact float mesh grid; rebase the map')
    triangles = list(shapely.constrained_delaunay_triangles(geometry).geoms)
    if abs(sum(t.area for t in triangles)-geometry.area) > max(1e-7, geometry.area*1e-10):
        raise ValueError('Triangulation failed area closure')
    vertices, indices, lookup = [], [], {}
    for triangle in triangles:
        xyz = list(triangle.exterior.coords)[:3]
        # Unity's upward winding: positive X/Z signed area points down.
        if (xyz[1][0]-xyz[0][0])*(xyz[2][1]-xyz[0][1])-(xyz[1][1]-xyz[0][1])*(xyz[2][0]-xyz[0][0]) > 0:
            xyz.reverse()
        for x, z in xyz:
            key = (float(x), float(z))
            if key not in lookup:
                lookup[key] = len(vertices)
                vertices.append(dict(x=key[0], y=float(height), z=key[1]))
            indices.append(lookup[key])
    if len(vertices) > 300_000:
        raise ValueError('Surface exceeds mesh vertex budget')
    return dict(id=identity, kind=kind, vertices=vertices, triangles=indices, area_m2=float(geometry.area),
                quantization_area_change_m2=float(geometry.symmetric_difference(original).area))


def specification(raw, network):
    fields(raw, ('schema_version', 'paint_width_m', 'dash_length_m', 'dash_gap_m', 'hatch_spacing_m', 'gores', 'paint_lift_m'), 'surface specification')
    if raw.get('schema_version') != SPEC_SCHEMA:
        raise ValueError('Unsupported junction surface specification')
    values = {key: number(raw.get(key), key, minimum=0) for key in ('paint_width_m','dash_length_m','dash_gap_m','hatch_spacing_m')}
    if any(not .01 <= value <= 100 for value in values.values()) or values['paint_width_m'] > .5 or values['hatch_spacing_m'] < 2*values['paint_width_m']:
        raise ValueError('Surface style must have positive, bounded paint dimensions')
    values['paint_lift_m'] = number(raw.get('paint_lift_m', .012), 'paint lift', minimum=0)
    if not .001 <= values['paint_lift_m'] <= .1:
        raise ValueError('Paint lift must be within .001..0.1 metre')
    gores, seen = raw.get('gores'), set()
    if not isinstance(gores, list):
        raise ValueError('Surface requires an explicit gore list (may be empty)')
    for gore in gores:
        fields(gore, ('id','connection_id','end_station_m'), 'physical gore')
        gid = identifier(gore.get('id'))
        if gid in seen:
            raise ValueError('Duplicate physical gore ID')
        seen.add(gid)
        connection = network.topology.connections.get(gore.get('connection_id'))
        if connection is None or connection.kind != 'exit' or connection.to_station_m != 0:
            raise ValueError('Physical gore requires an exit starting at branch station zero')
        end = number(gore.get('end_station_m'), 'gore end', minimum=0)
        network.curves[connection.to_road].road.station(end)
        if end <= 0:
            raise ValueError('Gore end must be after the connection')
    return values


def physical_gore(network, declaration, spacing):
    """Find the first separated edges, then fill only the intervening wedge.

    Bounded projection on the declared source chart provides the opposite edge.
    Left and right exits are supported. Crossings/backtracking and repeated
    separation are rejected rather than repaired into an arbitrary polygon.
    """
    c = network.topology.connections[declaration['connection_id']]
    source, branch = network.curves[c.from_road], network.curves[c.to_road]
    end = float(declaration['end_station_m'])
    initial = source.road.section(c.from_station_m).layout(c.from_station_m)
    index = list(initial).index(c.from_lane)
    if len(initial) == 1:
        raise ValueError('Gore source needs an unambiguous outer exit lane')
    if index not in (0, len(initial)-1):
        raise ValueError('Gore connection must use an outer lane')
    side = -1 if index == 0 else 1

    def pair(s):
        offset = edges(branch, s)[0 if side == 1 else 1]
        point = branch.world_point(s, offset)
        station, lateral = source.project(point, (c.from_station_m, source.road.length_m))
        source_offset = edges(source, station)[1 if side == 1 else 0]
        return side*(lateral-source_offset), source.world_point(station, source_offset)[[0,2]], point[[0,2]], station

    stations = np.linspace(0, end, max(2, math.ceil(end/spacing)+1))
    gaps = [pair(s)[0] for s in stations]
    positives = [i for i,gap in enumerate(gaps) if gap > 1e-7]
    if not positives or positives[0] == 0 or any(g <= 0 for g in gaps[positives[0]:]):
        raise ValueError('Physical gore must have exactly one forward separation')
    first = positives[0]
    lo, hi = stations[first-1], stations[first]
    for _ in range(55):
        mid = (lo+hi)/2
        if pair(mid)[0] > 0: hi = mid
        else: lo = mid
    tip = (lo+hi)/2
    samples = np.r_[tip, stations[first:]]
    pairs = [pair(s) for s in samples]
    if any(b[3] <= a[3] for a,b in zip(pairs,pairs[1:])):
        raise ValueError('Gore source projection must progress monotonically')
    shape = checked(Polygon([p[1] for p in pairs]+[p[2] for p in pairs[:0:-1]]), 'physical gore wedge')
    return shape, dict(id=declaration['id'], connection_id=c.id, side='right' if side==1 else 'left',
                       tip_branch_station_m=float(tip), tip_source_station_m=float(pairs[0][3]),
                       end_branch_station_m=end, area_m2=float(shape.area),
                       polygon_xz=[list(p) for p in shape.exterior.coords], no_cross=True)


def native_boundary_paths(network, style, payload):
    """Use native rendered dashes, not a guessed phase or a second centerline."""
    if payload.get('schema_version')!='native_root_rendered_paint_v1':
        raise ValueError('Unsupported native paint input')
    for key in ('paint_width_m','dash_length_m','dash_gap_m','paint_lift_m'):
        if abs(number(payload.get(key),key)-style[key])>1e-6:
            raise ValueError('Native paint style differs from the surface specification')
    curve=network.curves[network.topology.root_road_id]
    ids=curve.road.sections[0].boundaries
    expected=set(range(1,len(ids)-1));actual=payload.get('boundaries')
    if not isinstance(actual,list) or len(actual)!=len(expected):
        raise ValueError('Native paint must cover exactly the root internal boundaries')
    result,maximum,seen={},0.,set()
    for boundary in actual:
        index=boundary.get('boundary_index')
        if isinstance(index,bool) or index not in expected or index in seen:
            raise ValueError('Invalid native boundary ownership')
        seen.add(index);paths=[]
        for raw in boundary.get('paths',[]):
            points=np.array([[number(p.get(k),'native paint coordinate') for k in ('x','y','z')] for p in raw.get('points',[])])
            if points.ndim!=2 or points.shape[1]!=3 or not 2<=len(points)<=100_000:
                raise ValueError('Invalid native paint path')
            previous=-math.inf
            for point in points:
                ground=point.copy();ground[1]=curve.frame(0).point[1]
                try:
                    station,offset=curve.project(ground,(0.,curve.road.length_m))
                except ValueError:
                    # A native float endcap can lie micrometres beyond an open
                    # chart. Validate that physical endpoint within the same
                    # fixed 1mm geometry bound; never wrap/project a body pose.
                    endpoints=[]
                    for endpoint in (0.,curve.road.length_m):
                        frame=curve.frame(endpoint);delta=ground-np.array(frame.point)
                        if abs(float(delta@frame.tangent))<=.001:
                            endpoints.append((endpoint,float(delta@frame.right)))
                    if len(endpoints)!=1:raise
                    station,offset=endpoints[0]
                layout=list(curve.road.section(station).layout(station).values())
                target=edges(curve,station)[0]+sum(v[1] for v in layout[:index])
                expected_point=curve.world_point(station,target);expected_point[1]+=style['paint_lift_m']
                deviation=float(np.linalg.norm(point-expected_point))
                maximum=max(maximum,deviation)
                if deviation>.001 or station<=previous:
                    raise ValueError('Native paint violates the fixed map-deviation/progression bound')
                previous=station
            paths.append(points)
        if not paths:raise ValueError('Native paint boundary has no rendered support')
        result[ids[index]]=tuple(paths)
    return result,maximum


def build_surface(network, raw_spec, *, spacing_m=.5, include_boundaries=False, native_paint=None):
    style = specification(raw_spec, network)
    spacing = number(spacing_m, 'surface sampling spacing', minimum=0)
    if not .05 <= spacing <= 1:
        raise ValueError('Surface spacing must be within .05..1 metre')
    native_paths,native_deviation=({},None) if native_paint is None else native_boundary_paths(network,style,native_paint)
    width = style['paint_width_m']
    heights = [c.frame(0).point[1] for c in network.curves.values()]
    if max(heights)-min(heights) > 1e-8:
        raise ValueError('Junction surface requires a single flat elevation')
    height = heights[0]
    pavement, samples, bound = {}, {}, 0.
    for rid, curve in network.curves.items():
        stations,_,_ = network.sample(rid, spacing)
        if len(stations) > 100_000:
            raise ValueError('Surface sampling exceeds its offline budget')
        # A discontinuous lane section must not create a hidden cap or paint jump.
        for left,right in zip(curve.road.sections,curve.road.sections[1:]):
            if left.layout(left.end_m) != right.layout(right.start_m) or left.boundaries != right.boundaries:
                raise ValueError('Surface requires continuous lane layout and boundary IDs')
        samples[rid] = stations
        side_points = [[curve.world_point(s, edges(curve,s)[side])[[0,2]] for s in stations] for side in (0,1)]
        pavement[rid] = checked(Polygon(side_points[0]+side_points[1][::-1]), f'{rid} pavement')
        # Interpolation remainder <= max|p''|*ds^2/8 for constant-curvature,
        # linear-offset segments. Samples include every segment/section boundary.
        for a,b in zip(stations, stations[1:]):
            k = abs(curve.frame((a+b)/2).curvature_left_per_m)
            ea, eb = edges(curve,a),edges(curve,b)
            max_d = max(abs(d) for d in ea+eb)
            slope = max(abs(y-x)/(b-a) for x,y in zip(ea,eb))
            if k*max_d >= 1:
                raise ValueError('Folded road surface normals')
            bound = max(bound,(k*(1+k*max_d)+2*k*slope)*(b-a)**2/8)
    gores, gore_records = [], []
    road_union = shapely.union_all(list(pavement.values()))
    for declaration in raw_spec['gores']:
        shape, record = physical_gore(network,declaration,spacing)
        # Gore and road edges have independently sampled chords. Subtract the
        # exact rendered road union, so no drivable triangle is labeled gore.
        shape = checked(shape.difference(road_union), 'clipped physical gore')
        record.pop('polygon_xz')
        record['polygons_xz'] = [[list(p) for p in poly.exterior.coords] for poly in polygons(shape)]
        record['area_m2'] = float(shape.area)
        if any(shape.intersection(other).area > 1e-5 for other in gores):
            raise ValueError('Physical gores overlap')
        gores.append(shape); gore_records.append(record)
    surface = checked(shapely.union_all(list(pavement.values())+gores), 'unioned pavement')
    paint, ownership, visible_boundaries, visible_nonboundary_paint = [], [], [], []
    for rid, curve in network.curves.items():
        stations = samples[rid]
        others = shapely.union_all([p for other,p in pavement.items() if other != rid])
        ids = curve.road.sections[0].boundaries
        if curve.road.length_m/(style['dash_length_m']+style['dash_gap_m']) > 100_000:
            raise ValueError('Dash style exceeds offline interval budget')
        for index, bid in enumerate(ids):
            exterior = index in (0,len(ids)-1)
            pieces = []
            if bid in native_paths:
                lines=[LineString(points[:,[0,2]]) for points in native_paths[bid]]
            else:
                # Plan-view phases are the explicit default; native matched
                # capture may supply source-bound rendered root dash paths.
                intervals = [(0.,curve.road.length_m)] if exterior else [(s,min(s+style['dash_length_m'],curve.road.length_m))
                    for s in np.arange(0.,curve.road.length_m,style['dash_length_m']+style['dash_gap_m'])]
                lines=[]
                for start,end in intervals:
                    support = np.r_[start,stations[(stations>start)&(stations<end)],end]
                    positions=[]
                    for station in support:
                        section=curve.road.section(station);layout=list(section.layout(station).values())
                        offset=edges(curve,station)[0]+sum(v[1] for v in layout[:index])
                        positions.append(curve.world_point(station,offset)[[0,2]])
                    lines.append(LineString(positions))
            visible_paths=[]
            for line in lines:
                if exterior and not others.is_empty:
                    line=line.difference(others.buffer(-width/2))
                if include_boundaries:
                    def parts(g):
                        if g.is_empty:return []
                        if g.geom_type=='LineString':return [g]
                        return [part for child in getattr(g,'geoms',()) for part in parts(child)]
                    visible_paths.extend([[[float(x),height+style['paint_lift_m'],float(z)] for x,z in part.coords] for part in parts(line) if part.length>0])
                ribbon=line.buffer(width/2,cap_style='flat',join_style='mitre')
                if not ribbon.is_empty:pieces.append(ribbon)
            shape = shapely.union_all(pieces)
            paint.extend(polygons(shape))
            ownership.append(dict(road_id=rid,boundary_id=bid,style='solid' if exterior else 'dashed',visible_area_m2=float(shape.area)))
            if include_boundaries:
                visible_boundaries.append(dict(road_id=rid,boundary_id=bid,style='solid' if exterior else 'dashed',paths_world_xyz=visible_paths))
    # White diagonal gore hatching. The polygon is also exported independently
    # as a no-cross region; a triangle in the asphalt mesh grants no route access.
    for shape,declaration in zip(gores,raw_spec['gores']):
        hatch_paths=[]
        c = network.topology.connections[declaration['connection_id']]
        anchor = network.curves[c.from_road].frame(c.from_station_m)
        angle = anchor.heading_right_rad+math.pi/4
        direction = np.array([math.sin(angle),math.cos(angle)])
        normal = np.array([direction[1],-direction[0]])
        origin = np.array(anchor.point)[[0,2]]
        minx,minz,maxx,maxz = shape.bounds
        corners = np.array([[x,z] for x in (minx,maxx) for z in (minz,maxz)])-origin
        lo,hi = float(np.min(corners@normal)),float(np.max(corners@normal))
        step = style['hatch_spacing_m']
        if (hi-lo)/step > 100_000: raise ValueError('Hatch style exceeds offline interval budget')
        span = float(np.max(np.linalg.norm(corners,axis=1)))+1
        for intercept in np.arange(math.floor(lo/step)*step,hi+step,step):
            center = origin+normal*intercept
            line = LineString([center-direction*span,center+direction*span])
            paint.extend(polygons(line.buffer(width/2, cap_style='flat').intersection(shape)))
            if include_boundaries:
                clipped=line.intersection(shape)
                segments=[clipped] if clipped.geom_type=='LineString' else list(getattr(clipped,'geoms',()))
                hatch_paths.extend([[[float(x),height+style['paint_lift_m'],float(z)] for x,z in part.coords]
                    for part in segments if part.geom_type=='LineString' and part.length>0])
        if include_boundaries:
            visible_nonboundary_paint.append(dict(id=declaration['id']+'/hatching',kind='gore_hatch',
                connection_id=c.id,paths_world_xyz=hatch_paths))
    painted = checked(shapely.union_all(paint), 'paint')
    meshes = [mesh(surface,height,'junction/pavement','pavement'),mesh(painted,height+style['paint_lift_m'],'junction/paint','paint')]
    roundtrip = max(float(np.max(np.linalg.norm(np.array([[v[k] for k in ('x','y','z')] for v in m['vertices']])-
                     np.array([[v[k] for k in ('x','y','z')] for v in m['vertices']],dtype=np.float32).astype(float),axis=1))) for m in meshes)
    quantization_bound = MESH_GRID_M/math.sqrt(2)
    if bound+quantization_bound+roundtrip > .001:
        raise ValueError('Surface sampling/float error exceeds one millimetre development bound')
    result = dict(schema_version=SCHEMA,source_sha256=network.source_sha256,branch_control_supported=False,
        route_completion_qualified=False,meshes=meshes,gores=gore_records,boundary_ownership=ownership,
        sampling=dict(max_plan_spacing_m=spacing,road_edge_interpolation_bound_m=bound,mesh_grid_m=MESH_GRID_M,
                      grid_vertex_displacement_bound_m=quantization_bound,max_float_roundtrip_error_m=roundtrip,
                      total_road_edge_error_bound_m=bound+quantization_bound+roundtrip),
        implementation=dict(shapely=shapely.__version__,geos=shapely.geos_version_string),
        note='Opt-in static preview only. No image membership, station covariance or driving qualification.')

    if native_paint is not None:
        result['native_paint_map_deviation_m']=native_deviation
        result['native_paint_total_error_bound_m']=native_deviation+bound+quantization_bound+roundtrip
        if result['native_paint_total_error_bound_m']>.001:raise ValueError('Native paint exceeds the fixed total mesh/map error bound')
    if include_boundaries:
        result.update(visibility_schema='visible_paint_boundaries_v1',paint_lift_m=style['paint_lift_m'],
                      visible_boundaries=visible_boundaries,visible_nonboundary_paint=visible_nonboundary_paint,boundary_projection_qualified_for_control=False)
    return result
