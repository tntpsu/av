"""Independent geometry, coordinate derivatives and representation gates."""
from copy import deepcopy
import math

import numpy as np
import pytest

from av_stack.road_network import RoadNetwork
from tests.test_route_topology import track


def network_track():
    raw=track()
    raw.update(start_x=17,start_y=2,start_z=-25,offset_x=3,offset_y=1,offset_z=7,start_heading_deg=37)
    return raw


def curved_track():
    raw=track()
    raw['route_topology']['roads']['exit']['segments']=[dict(type='arc',radius=180,angle_deg=30,direction='right'),
        dict(type='straight',length=250-180*math.pi/6)]
    return raw


def test_anchor_placement_matches_independent_unity_axes_with_root_translation_rotation():
    raw=network_track();n=RoadNetwork.from_track(raw)
    theta=math.radians(37)
    tangent=np.array([math.sin(theta),0,math.cos(theta)])
    right=np.array([math.cos(theta),0,-math.sin(theta)])
    origin=np.array([20.,3.,-18.])
    expected=origin+800*tangent+3.6*right
    assert n.curves['exit'].frame(0).point==pytest.approx(expected,abs=1e-10)
    assert n.curves['exit'].frame(80).point==pytest.approx(expected+80*tangent,abs=1e-10)
    # The ramp is anchored backwards from its final lane join, not at world zero.
    assert n.curves['ramp'].frame(0).point==pytest.approx(origin+200*tangent+3.6*right,abs=1e-10)
    assert all(s['position_error_m']<1e-9 and abs(s['heading_error_rad'])<1e-9 for s in n.seams())
    assert all(s['curvature_continuous'] for s in n.seams())
    before=n.snapshot(20)
    raw['segments'][0]['length']=99
    n.snapshot(20)['roads'].clear()
    assert n.snapshot(20)==before


@pytest.mark.parametrize('direction,sign',[('left',-1),('right',1)])
def test_arc_frame_and_offset_curvature_use_exact_plan_station(direction,sign):
    raw=track();raw['segments'][1]['direction']=direction
    n=RoadNetwork.from_track(raw)
    u=100.;h=sign*u/500
    f=n.curves['main'].frame(1100)
    assert f.point==pytest.approx([sign*500*(1-math.cos(h)),0,1000+500*math.sin(abs(h))],abs=1e-9)
    assert f.heading_right_rad==pytest.approx(h)
    lane=n.curves['main'].lane_frame(1100,'main/lane/2')
    assert lane.curvature_left_per_m==pytest.approx((-sign/500)/(1-sign*3.6/500))
    # Endpoint must not wrap to the road start.
    end=n.curves['main'].frame(n.curves['main'].road.length_m)
    assert end.point!=n.curves['main'].frame(0).point


def test_tangent_continuity_does_not_claim_curvature_continuity():
    n=RoadNetwork.from_track(curved_track())
    exit_seam=next(s for s in n.seams() if s['connection_id']=='exit_1')
    assert exit_seam['position_error_m']<1e-9
    assert abs(exit_seam['heading_error_rad'])<1e-9
    assert not exit_seam['curvature_continuous']
    assert exit_seam['lane_curvature_jump_per_m']==pytest.approx(-1/180)
    assert not exit_seam['branch_control_supported']


@pytest.mark.parametrize('raw',[network_track(),curved_track()])
@pytest.mark.parametrize('station,offset',[(800.5,3.62),(805.,3.7),(820.,3.4)])
def test_projection_reconstructs_world_point_and_jacobian_matches_finite_differences(raw,station,offset):
    n=RoadNetwork.from_track(raw)
    s,d,j=n.reframe('exit_1',station,offset,(0,100))
    assert n.curves['main'].world_point(station,offset)==pytest.approx(n.curves['exit'].world_point(s,d),abs=1e-8)
    eps=1e-4
    for column in range(2):
        a=np.array([station,offset]);b=a.copy();a[column]+=eps;b[column]-=eps
        x=np.array(n.reframe('exit_1',*a,(0,100))[:2]);y=np.array(n.reframe('exit_1',*b,(0,100))[:2])
        assert j[:2,column]==pytest.approx((x-y)/(2*eps),abs=2e-8)
    assert j[2:,2:]==pytest.approx(np.eye(2))
    assert np.count_nonzero(j[2:,:2])==0


@pytest.mark.parametrize('defect',['disconnected','cycle','grade','connector','template','bad_root'])
def test_unsupported_or_inconsistent_map_is_rejected(defect):
    raw=track();decl=raw['route_topology']
    if defect=='disconnected':decl['connections']=[decl['connections'][0]]
    elif defect=='cycle':
        extra=deepcopy(decl['connections'][0]);extra.update(id='bad_second_join',from_station_m=900,to_station_m=10)
        decl['connections'].append(extra)
    elif defect=='grade':raw['segments'][0]['grade']=.02
    elif defect=='connector':raw['loop_connector']=True
    elif defect=='template':raw['template']='oval'
    else:raw['start_heading_deg']=float('nan')
    with pytest.raises(ValueError):RoadNetwork.from_track(raw)


def test_projection_rejects_window_clipping_ambiguity_and_folding():
    n=RoadNetwork.from_track(track())
    with pytest.raises(ValueError,match='foot'):n.curves['exit'].project([3.6,0,799],(0,100))
    with pytest.raises(ValueError,match='window'):n.curves['exit'].project([3.6,0,801],None)
    raw=track();raw['segments']=[dict(type='arc',radius=100,angle_deg=720,direction='right')]
    raw['route_topology']['roads']['main']['sections'][0]['end_m']=400*math.pi
    raw['route_topology']['connections'][0].update(from_station_m=200,decision_station_m=100)
    raw['route_topology']['connections'][1]['to_station_m']=300
    n=RoadNetwork.from_track(raw)
    point=n.curves['main'].world_point(50,0)
    with pytest.raises(ValueError,match='Ambiguous'):n.curves['main'].project(point,(0,1200))
    with pytest.raises(ValueError,match='center'):n.curves['main'].project([100,0,0],(0,100))


def test_existing_camera_map_uses_connected_analytic_frames_and_road_local_paint():
    from perception.road_handoff import NetworkLaneMap
    n=RoadNetwork.from_track(network_track());m=NetworkLaneMap(n,'exit')
    for s in (0.,20.,250.):
        center,right,grade=m.frame(s);f=n.curves['exit'].frame(s)
        assert center==pytest.approx(f.point)
        assert right==pytest.approx(f.right)
        assert grade==0
    assert m.lanes==1
    assert m.to_plan(m.to_surface(100))==pytest.approx(100)
    assert m.boundary_local(0,20)[:,0]==pytest.approx(-1.8)


def test_taper_lane_tangent_and_curvature_match_independent_geometric_derivatives():
    from tests.test_route_topology import taper_track
    raw=taper_track()
    raw['segments']=[dict(type='arc',radius=100,angle_deg=math.degrees(2),direction='left')]
    n=RoadNetwork.from_track(raw);curve=n.curves['road'];s=50.;h=.001
    def point(station):
        d=curve.road.section(station).layout(station)['road/l1'][0]
        return curve.world_point(station,d)
    derivative=(point(s+h)-point(s-h))/(2*h)
    angle=math.atan2(derivative[0],derivative[2])
    f=curve.lane_frame(s,'road/l1')
    assert f.heading_right_rad==pytest.approx(angle,abs=1e-9)
    a,b=curve.lane_frame(s-h,'road/l1'),curve.lane_frame(s+h,'road/l1')
    curvature=-(b.heading_right_rad-a.heading_right_rad)/(2*h*np.linalg.norm(derivative))
    assert f.curvature_left_per_m==pytest.approx(curvature,abs=1e-9)
    with pytest.raises(ValueError):n.road_model('road')


def test_geometry_is_immutable_and_excessive_sampling_is_rejected_before_allocation():
    from dataclasses import FrozenInstanceError
    n=RoadNetwork.from_track(track())
    with pytest.raises(FrozenInstanceError):n.curves['main'].placement=None
    with pytest.raises(TypeError):n.curves['other']=n.curves['main']
    with pytest.raises(ValueError,match='bounded'):n.sample('main',1e-100)


def test_declared_endpoint_roundoff_matches_the_existing_section_join_tolerance():
    n=RoadNetwork.from_track(curved_track())
    curve=n.curves['exit']
    assert curve.road.length_m<250
    assert curve.road.section(250)==curve.road.sections[-1]
    assert curve.frame(250)==curve.frame(curve.road.length_m)
    assert curve.validate_window((0,250))[1]==curve.road.length_m
    with pytest.raises(ValueError):curve.frame(250.000001)


def test_export_matches_checked_in_native_contract_and_cli_preserves_existing_outputs(tmp_path):
    import hashlib,json,subprocess,sys
    from pathlib import Path
    path=Path('tests/fixtures/o4_road_network_geometry.yml')
    payload=RoadNetwork.from_track(__import__('yaml').safe_load(path.read_bytes())).snapshot(20)
    payload['source_file_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    # Numeric map points use the same geometric identity tolerance as the
    # resolver; source hashes/IDs remain exact. libm output is not a byte ABI.
    from av_stack.road_network import EPS
    def compare(actual,expected):
        if isinstance(actual,dict):
            assert set(actual)==set(expected)
            for key in actual:compare(actual[key],expected[key])
        elif isinstance(actual,list):
            assert len(actual)==len(expected)
            for a,b in zip(actual,expected):compare(a,b)
        elif isinstance(actual,float) or isinstance(expected,float):
            assert actual==pytest.approx(expected,rel=0,abs=EPS)
        else:assert actual==expected
    compare(payload,json.loads(path.with_suffix('.json').read_text()))
    exported=tmp_path/'network.json';preview=tmp_path/'network.png'
    command=[sys.executable,'tools/analyze/analyze_road_network.py',str(path),'--export',str(exported),
             '--preview',str(preview),'--spacing','20','--json']
    process=subprocess.run(command,text=True,capture_output=True)
    assert process.returncode==0,process.stderr
    assert json.loads(process.stdout)['status']=='PASS'
    assert json.loads(exported.read_text())==payload and preview.stat().st_size>1000
    before=exported.read_bytes(),preview.read_bytes()
    process=subprocess.run(command,text=True,capture_output=True)
    assert process.returncode==2 and json.loads(process.stdout)['status']=='FAIL'
    assert (exported.read_bytes(),preview.read_bytes())==before
