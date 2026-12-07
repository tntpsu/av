"""Mesh area/visibility/source tests, independent of driving qualification."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from shapely.geometry import Point, Polygon
import shapely
import yaml
from av_stack.road_network import RoadNetwork
from av_stack.junction_surface import build_surface, mesh, specification, physical_gore

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def track():return yaml.safe_load((ROOT/'tests/fixtures/o4_road_network_geometry.yml').read_text())


@pytest.fixture(scope='module')
def spec():return yaml.safe_load((ROOT/'tests/fixtures/o4_junction_surface_spec.yml').read_text())


@pytest.fixture(scope='module')
def network(track):return RoadNetwork.from_track(track)


@pytest.fixture(scope='module')
def surface(network,spec):return build_surface(network,spec)


def shape(part):
    vertices=np.array([[v['x'],v['z']] for v in part['vertices']])
    return shapely.union_all([Polygon(vertices[t]) for t in np.array(part['triangles']).reshape(-1,3)])


@pytest.fixture(scope='module')
def shapes(surface):return {m['kind']:shape(m) for m in surface['meshes']}


def test_no_driving_authority_and_mesh_precision(surface):
    assert surface['branch_control_supported'] is False
    assert surface['route_completion_qualified'] is False
    assert 0 < surface['sampling']['total_road_edge_error_bound_m'] < .001
    for part in surface['meshes']:
        v=np.array([[p[k] for k in ('x','y','z')] for p in part['vertices']])
        # X/Z are exact after conversion, not merely close to the original.
        np.testing.assert_array_equal(v[:,[0,2]],v[:,[0,2]].astype(np.float32).astype(float))
        t=np.array(part['triangles']).reshape(-1,3)
        up=np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])[:,1]
        assert (up>0).all()
        assert abs(up.sum()/2-part['area_m2']) < 1e-6
        assert abs(shape(part).area-part['area_m2']) < 1e-5  # triangles do not double-cover the join


def test_mesh_concavity_and_hole_not_filled():
    region=Polygon([(0,0),(8,0),(8,8),(4,4),(0,8)],holes=[[(1,1),(2,1),(2,2),(1,2)]])
    part=mesh(region,0,'test','pavement')
    assert shape(part).symmetric_difference(region).area < 1e-10
    assert not shape(part).contains(Point(1.5,1.5))
    assert not shape(part).contains(Point(4,7))


def test_camera_sees_opening_without_false_solid_edge(network,shapes):
    paint=shapes['paint']; root=network.curves['main']; branch=network.curves['exit']
    def painted(curve,s,d):return paint.distance(Point(curve.world_point(s,d)[[0,2]])) < .002
    assert painted(root,760,5.4)  # normal mainline edge before fork
    assert not painted(root,860,5.4)  # root edge inside branch opening
    assert not painted(branch,60,-1.8)  # branch inner edge still inside main pavement
    assert painted(branch,110,-1.8)  # emerged inner edge defines the gore
    assert painted(branch,110,1.8)
    assert painted(root,780,1.8)  # internal dashed boundary
    assert not painted(root,785,1.8)  # dash gap remains a gap


def test_union_covers_roads_and_gore_independently(network,surface,shapes):
    road=shapes['pavement']
    for curve in network.curves.values():
        for s in np.linspace(.1,curve.road.length_m-.1,67):
            layout=list(curve.road.section(s).layout(s).values())
            for d,w in layout:
                assert road.buffer(.001).covers(Point(curve.world_point(s,d)[[0,2]]))
    record=surface['gores'][0]
    assert record['no_cross'] is True
    assert record['tip_source_station_m'] == pytest.approx(890,abs=1e-7)
    gore=shapely.union_all([Polygon(p) for p in record['polygons_xz']])
    assert road.buffer(.001).covers(gore)
    assert gore.area > 400
    # Independent analytic lane interior samples cannot be classified as gore.
    for rid in ('main','exit'):
        curve=network.curves[rid]
        for s in np.linspace(0,curve.road.length_m,100):
            for d,w in curve.road.section(s).layout(s).values():
                assert not gore.contains(Point(curve.world_point(s,d)[[0,2]]))


def test_dense_exact_edge_is_within_sampling_certificate(network,surface,shapes):
    error=surface['sampling']['total_road_edge_error_bound_m']
    boundary=shapes['pavement'].boundary
    # Far from overlap/gore, independently evaluate analytic road-edge points.
    curve=network.curves['main']
    for s in np.linspace(1040,1250,1003):
        p=curve.world_point(s,-5.4)[[0,2]]
        assert boundary.distance(Point(p)) <= error


@pytest.mark.parametrize('defect', ['unknown','zero','tiny_hatch','gore_kind','gore_end','duplicate','interior_lane'])
def test_invalid_styles_and_gore_never_export(track,spec,defect):
    t=deepcopy(track); s=deepcopy(spec)
    if defect=='unknown':s['arbitrary_geometry']={}
    if defect=='zero':s['paint_width_m']=0
    if defect=='tiny_hatch':s['hatch_spacing_m']=1e-100
    if defect=='gore_kind':s['gores'][0]['connection_id']='merge_1'
    if defect=='gore_end':s['gores'][0]['end_station_m']=2
    if defect=='duplicate':s['gores'].append(deepcopy(s['gores'][0]))
    if defect=='interior_lane':t['route_topology']['connections'][0]['from_lane']='main/lane/1'
    with pytest.raises(ValueError):build_surface(RoadNetwork.from_track(t),s)


@pytest.mark.parametrize('spacing', [0,.001,2,float('nan')])
def test_unbounded_sampling_rejected(network,spec,spacing):
    with pytest.raises(ValueError):build_surface(network,spec,spacing_m=spacing)


def test_left_exit_has_mirrored_gore(track,spec):
    t=deepcopy(track); t['route_topology']['connections'][0]['from_lane']='main/lane/0'
    t['route_topology']['roads']['exit']['segments'][1]['direction']='left'
    n=RoadNetwork.from_track(t)
    gore,record=physical_gore(n,spec['gores'][0],.5)
    assert record['side']=='left'
    assert record['tip_source_station_m']==pytest.approx(890,abs=1e-7)
    assert gore.area>400


def test_surface_rigid_placement_changes_no_area(track,spec,surface):
    t=deepcopy(track); t['start_heading_deg']=-23; t['start_x']=30; t['start_z']=20
    other=build_surface(RoadNetwork.from_track(t),spec)
    # Quantization follows world axes; tolerate its declared sub-mm displacement.
    for a,b in zip(surface['meshes'],other['meshes']):
        assert abs(a['area_m2']-b['area_m2']) < .2
    assert other['gores'][0]['area_m2']==pytest.approx(surface['gores'][0]['area_m2'],abs=1e-6)


def test_cli_pins_both_sources_and_never_overwrites(tmp_path):
    output=tmp_path/'surface.json'
    track=ROOT/'tests/fixtures/o4_road_network_geometry.yml'; spec=ROOT/'tests/fixtures/o4_junction_surface_spec.yml'
    args=[sys.executable,str(ROOT/'tools/analyze/export_junction_surface.py'),str(track),'--spec',str(spec),'--export',str(output)]
    result=subprocess.run(args,cwd=ROOT,text=True,capture_output=True)
    assert result.returncode==0,result.stderr+result.stdout
    p=json.loads(output.read_text()); before=output.read_bytes()
    assert p['source_file_sha256']==hashlib.sha256(track.read_bytes()).hexdigest()
    assert p['specification_file_sha256']==hashlib.sha256(spec.read_bytes()).hexdigest()
    assert json.loads(result.stdout)['artifact_sha256']==hashlib.sha256(before).hexdigest()
    assert subprocess.run(args,cwd=ROOT,capture_output=True).returncode==2
    assert output.read_bytes()==before
