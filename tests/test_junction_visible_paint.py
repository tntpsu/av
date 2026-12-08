from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
import yaml
from av_stack.road_network import RoadNetwork
from av_stack.junction_surface import build_surface
from perception.junction_paint import VisiblePaintMap,predict_unique_rows,clip_path
from perception.lane_geometry import Calibration

ROOT=Path(__file__).resolve().parents[1]
TRACK=ROOT/'tests/fixtures/o4_road_network_geometry.yml'
SPEC=ROOT/'tests/fixtures/o4_junction_mounted_surface_spec.yml'


@pytest.fixture(scope='module')
def setup():
    network=RoadNetwork.from_track(yaml.safe_load(TRACK.read_bytes()));spec=yaml.safe_load(SPEC.read_bytes())
    payload=build_surface(network,spec,include_boundaries=True)
    payload['source_file_sha256']=hashlib.sha256(TRACK.read_bytes()).hexdigest();payload['specification_file_sha256']=hashlib.sha256(SPEC.read_bytes()).hexdigest()
    return network,spec,payload


def reader(network,payload):return VisiblePaintMap(network,payload,expected_track_sha256=payload['source_file_sha256'],expected_specification_sha256=payload['specification_file_sha256'])


def calibration():
    return Calibration(640,480,float(np.degrees(2*np.arctan(4/3*np.tan(np.deg2rad(84.93/2))))),84.93)


def test_open_fork_has_no_phantom_near_root_edge(setup):
    n,_,p=setup;m=reader(n,p)
    assert not m.local_paths('main/b3','main',860,forward_window_m=(-2,20))
    assert m.local_paths('exit/b1','main',860,forward_window_m=(-2,20))
    heading=n.curves['main'].frame(860).heading_right_rad
    root=m.project_paths('main/b3','main',860,calibration(),[0,1,0],offset_right_m=3.6,body_heading_world_right_rad=heading)
    assert np.isnan(predict_unique_rows(root,[300])[0])


def test_dash_support_is_not_interpolated_across_gap(setup):
    n,_,p=setup;m=reader(n,p)
    frame=n.curves['main'].frame(10)
    paths=m.project_paths('main/b2','main',10,calibration(),[0,1,0],offset_right_m=3.6,body_heading_world_right_rad=frame.heading_right_rad)
    from perception.lane_geometry import project
    # Station15.5 is inside the explicitly declared3m+1m gap [15,16].
    uv=project(np.array([[-1.8,.05,5.5]]),calibration(),[0,1,0],0,0)
    assert np.isnan(predict_unique_rows(paths,[uv[0,1]])[0])


def test_overlap_keeps_both_persistent_boundary_identities(setup):
    n,_,p=setup;m=reader(n,p);phi=n.curves['main'].frame(810).heading_right_rad
    predictions=[]
    for bid in ('main/b3','exit/b1'):
        paths=m.project_paths(bid,'main',810,calibration(),[0,1,0],offset_right_m=3.6,body_heading_world_right_rad=phi)
        predictions.append(predict_unique_rows(paths,[300]))
    np.testing.assert_allclose(predictions[0],predictions[1],atol=1e-8)
    assert np.isfinite(predictions[0]).all()
    assert m.boundaries['main/b3'].road_id=='main' and m.boundaries['exit/b1'].road_id=='exit'
    assert not m.qualified_for_control and not m.road_membership_verified


def test_immutable_source_paths_and_boundaries(setup):
    n,_,p=setup;m=reader(n,p)
    a=m.boundaries['main/b0'].paths_world_xyz[0]
    with pytest.raises(ValueError):a[0,0]=12
    with pytest.raises(ValueError):a.setflags(write=True)
    with pytest.raises(TypeError):m.boundaries['invented']=None


def test_ambiguous_and_absent_projected_rows_are_unavailable():
    a=np.array([[10.,0],[10.,20]]);b=np.array([[12.,0],[12.,20]])
    assert np.isnan(predict_unique_rows((a,b),[10])[0])
    assert np.isnan(predict_unique_rows((a,),[25])[0])
    assert predict_unique_rows((a,a),[10])[0]==10


def test_clipping_preserves_separate_connected_pieces():
    path=np.array([[0,0,0],[1,0,5],[2,0,10],[3,0,5],[4,0,0]],float)
    parts=clip_path(path,2,4)
    assert len(parts)==2
    assert all(np.all((p[:,2]>=2)&(p[:,2]<=4)) for p in parts)


@pytest.mark.parametrize('defect',['schema','source','authority','qualified','missing','duplicate','owner','nan','hash'])
def test_invalid_visible_paint_never_loads(setup,tmp_path,defect):
    n,_,original=setup;p=deepcopy(original)
    if defect=='schema':p['visibility_schema']='future'
    if defect=='source':p['source_sha256']='a'*64
    if defect=='authority':p['branch_control_supported']=True
    if defect=='qualified':p['boundary_projection_qualified_for_control']=True
    if defect=='missing':p['visible_boundaries'].pop()
    if defect=='duplicate':p['visible_boundaries'].append(deepcopy(p['visible_boundaries'][0]))
    if defect=='owner':p['visible_boundaries'][0]['road_id']='exit'
    if defect=='nan':p['visible_boundaries'][0]['paths_world_xyz'][0][0][0]=float('nan')
    if defect=='hash':
        path=tmp_path/'paint.json';path.write_text(json.dumps(p))
        with pytest.raises(ValueError):VisiblePaintMap.load_file(n,path,expected_artifact_sha256='0'*64,expected_track_sha256=p['source_file_sha256'],expected_specification_sha256=p['specification_file_sha256'])
    else:
        with pytest.raises(ValueError):reader(n,p)


def native_fixture(network,spec):
    c=network.curves['main'];rows=[]
    for index,d in ((1,-1.8),(2,1.8)):
        points=[]
        for s in (99.5,100.,100.5,101.):
            p=c.world_point(s,d);p[1]+=.05;points.append(dict(zip(('x','y','z'),p)))
        rows.append(dict(boundary_index=index,paths=[dict(points=points)]))
    return dict(schema_version='native_root_rendered_paint_v1',paint_width_m=.2,dash_length_m=3,dash_gap_m=1,paint_lift_m=.05,boundaries=rows)


def test_native_dash_path_replaces_nominal_phase_without_changing_map(setup):
    n,spec,_=setup;native=native_fixture(n,spec);p=build_surface(n,spec,include_boundaries=True,native_paint=native)
    b=next(b for b in p['visible_boundaries'] if b['boundary_id']=='main/b2')
    assert len(b['paths_world_xyz'])==1
    expected=n.curves['main'].world_point(99.5,1.8);expected[1]+=.05
    np.testing.assert_allclose(b['paths_world_xyz'][0][0],expected,atol=1e-8)
    assert p['native_paint_total_error_bound_m']<.001


@pytest.mark.parametrize('defect',['width','owner','progression','deviation','lift'])
def test_native_paint_input_cannot_override_geometry_contract(setup,defect):
    n,spec,_=setup;native=native_fixture(n,spec)
    if defect=='width':native['paint_width_m']=.4
    if defect=='owner':native['boundaries'][0]['boundary_index']=3
    if defect=='progression':native['boundaries'][0]['paths'][0]['points'].reverse()
    if defect=='deviation':native['boundaries'][0]['paths'][0]['points'][1]['x']+=.01
    if defect=='lift':native['paint_lift_m']=.012
    with pytest.raises(ValueError):build_surface(n,spec,include_boundaries=True,native_paint=native)


def test_missing_source_pins_are_not_accepted_as_unknown_equal_values(setup):
    n,_,p=setup
    with pytest.raises(ValueError):VisiblePaintMap(n,p,expected_track_sha256=None,expected_specification_sha256=None)


def test_projection_reuses_static_calibration_validation(setup):
    n,_,p=setup;m=reader(n,p)
    with pytest.raises(ValueError):m.project_paths('main/b0','main',10,Calibration(0,480,100,85),[0,1,0],offset_right_m=3.6,body_heading_world_right_rad=0)


@pytest.mark.parametrize('seed',range(8))
def test_monotone_vector_clipping_preserves_general_geometry_at_window_edges(seed):
    from perception.junction_paint import _clip_path_general
    rng=np.random.default_rng(seed)
    z=np.cumsum(rng.uniform(.01,3.,200))-100.
    path=np.column_stack([rng.normal(size=200),rng.normal(size=200),z])
    for lo,hi in ((-2.,40.),(z[10],z[120]),(z[5]+1e-13,z[180]-1e-13),(1000.,1100.)):
        actual=clip_path(path,lo,hi);expected=_clip_path_general(path,lo,hi)
        assert len(actual)==len(expected)
        assert all(np.array_equal(a,b) for a,b in zip(actual,expected))


def test_gore_support_is_rendered_paint_and_never_a_boundary(setup):
    import shapely
    from shapely.geometry import Polygon,LineString
    n,spec,p=setup;m=reader(n,p)
    assert m.nonboundary_paint and not(set(m.nonboundary_paint)&set(m.boundaries))
    mesh=next(v for v in p['meshes'] if v['kind']=='paint');vertices=np.array([[v['x'],v['z']] for v in mesh['vertices']]);triangles=np.array(mesh['triangles']).reshape(-1,3)
    painted=shapely.union_all([Polygon(vertices[tri]) for tri in triangles])
    tolerance=p['sampling']['total_road_edge_error_bound_m']
    for record in m.nonboundary_paint.values():
        assert record.style=='gore_hatch'
        for path in record.paths_world_xyz:
            assert LineString(path[:,[0,2]]).difference(painted.buffer(tolerance)).length<1e-7
            with pytest.raises(ValueError):path[0,0]+=1
    # Additional support metadata does not alter the rendered mesh or collider.
    assert build_surface(n,spec,include_boundaries=False)['meshes']==p['meshes']


@pytest.mark.parametrize('defect',['boundary_identity','owner','nan'])
def test_invalid_nonboundary_support_is_rejected(setup,defect):
    n,_,original=setup;p=deepcopy(original);record=p['visible_nonboundary_paint'][0]
    if defect=='boundary_identity':record['id']=p['visible_boundaries'][0]['boundary_id']
    if defect=='owner':record['connection_id']='nonexistent'
    if defect=='nan':record['paths_world_xyz'][0][0][0]=float('nan')
    with pytest.raises(ValueError):reader(n,p)



def test_registered_sparse_paint_case_changes_paint_not_physical_pavement(setup):
    from perception.lane_geometry import project
    n,_,normal=setup;path=ROOT/'tests/fixtures/o4_junction_sparse_surface_spec.yml'
    sparse=build_surface(n,yaml.safe_load(path.read_bytes()),include_boundaries=True)
    sparse.update(source_file_sha256=normal['source_file_sha256'],specification_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    m=reader(n,sparse)
    assert next(v for v in sparse['meshes'] if v['kind']=='pavement')==next(v for v in normal['meshes'] if v['kind']=='pavement')
    assert next(v['area_m2'] for v in sparse['meshes'] if v['kind']=='paint')<next(v['area_m2'] for v in normal['meshes'] if v['kind']=='paint')
    phi=n.curves['main'].frame(10).heading_right_rad
    paths=m.project_paths('main/b2','main',10,calibration(),[0,1,0],offset_right_m=3.6,body_heading_world_right_rad=phi)
    row=project(np.array([[-1.8,.05,3.5]]),calibration(),[0,1,0],0.,0.)[0,1]
    assert np.isnan(predict_unique_rows(paths,[row])[0])
