from pathlib import Path
import hashlib
import numpy as np
import pytest
import yaml
from av_stack.road_network import RoadNetwork
from av_stack.junction_surface import build_surface
from perception.junction_paint import VisiblePaintMap,predict_unique_rows
from perception.junction_association import JunctionBoundaryAssociator
from perception.lane_association import AssociationPrior
from perception.lane_geometry import Calibration,LaneEvidence,project

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def setup():
    track=ROOT/'tests/fixtures/o4_road_network_geometry.yml';spec=ROOT/'tests/fixtures/o4_junction_mounted_surface_spec.yml';n=RoadNetwork.from_track(yaml.safe_load(track.read_bytes()));p=build_surface(n,yaml.safe_load(spec.read_bytes()),include_boundaries=True)
    p['source_file_sha256']=hashlib.sha256(track.read_bytes()).hexdigest();p['specification_file_sha256']=hashlib.sha256(spec.read_bytes()).hexdigest()
    m=VisiblePaintMap(n,p,expected_track_sha256=p['source_file_sha256'],expected_specification_sha256=p['specification_file_sha256'])
    c=Calibration(640,480,float(np.degrees(2*np.arctan(4/3*np.tan(np.deg2rad(84.93/2))))),84.93)
    return n,m,c


def evidence(setup,station,left_id,right_id,*,offset=3.62,yaw=.012,rows=np.arange(280.,360.,4)):
    n,m,c=setup;phi=n.curves['main'].frame(station).heading_right_rad
    sides=[]
    for bid in (left_id,right_id):
        paths=m.project_paths(bid,'main',station,c,[0,1,0],offset_right_m=offset,body_heading_world_right_rad=phi+yaw)
        x=predict_unique_rows(paths,rows);good=np.isfinite(x);sides.append((rows[good],x[good]))
    return LaneEvidence(sides[0][0],sides[0][1],sides[1][1],10.,42,right_rows_px=sides[1][0])


def prior(setup,station):return AssociationPrior(3.6,setup[0].curves['main'].frame(station).heading_right_rad,.05,.01)


def test_unique_root_pair_reuses_image_fit_and_preserves_epoch(setup):
    e=evidence(setup,100,'main/b2','main/b3');r=JunctionBoundaryAssociator(setup[1]).fit(e,setup[2],'main',100,[0,1,0],prior(setup,100))
    assert r['available'],r
    assert r['pose']['observed_boundary_ids']==dict(left='main/b2',right='main/b3')
    assert r['pose']['offset_right_m']==pytest.approx(3.62,abs=1e-5)
    assert r['observation_frame_id']==42 and r['observation_capture_time_s']==10
    assert not r['qualified_for_control'] and not r['station_covariance_qualified']


def test_shared_root_exit_stripe_retains_competing_identities(setup):
    e=evidence(setup,810,'main/b2','main/b3',offset=3.6,yaw=0);r=JunctionBoundaryAssociator(setup[1]).fit(e,setup[2],'main',810,[0,1,0],prior(setup,810))
    assert not r['available'] and r['reason']=='ambiguous_visible_boundary_identity',r
    assert {'main/b3','exit/b1'} <= {c['observed_boundary_ids']['right'] for c in r['candidates']}
    assert not r['road_membership_verified']


def test_one_image_pair_can_use_paint_from_different_roads(setup):
    e=evidence(setup,860,'main/b2','exit/b1');r=JunctionBoundaryAssociator(setup[1]).fit(e,setup[2],'main',860,[0,1,0],prior(setup,860))
    assert r['available'],r
    assert r['pose']['observed_boundary_ids']==dict(left='main/b2',right='exit/b1')
    assert r['pose']['offset_right_m']==pytest.approx(3.62,abs=.002)


def test_removed_edge_cannot_be_accepted_as_observed_paint(setup):
    n,m,c=setup;rows=np.arange(300.,360.,4);z=(c.ride_height_m+c.mount_height_m-.05)/(np.tan(np.deg2rad(c.vertical_fov_deg/2))*(rows-c.height/2)/(c.height/2))
    curves=[]
    for d in (1.8,5.4):curves.append(project(np.column_stack([np.full(len(z),d),np.full(len(z),.05),z]),c,[0,1,0],3.6,0)[:,0])
    e=LaneEvidence(rows,curves[0],curves[1],10.,42);r=JunctionBoundaryAssociator(m).fit(e,c,'main',860,[0,1,0],prior(setup,860))
    assert not r['available'],r
    assert all(candidate['observed_boundary_ids']['right']!='main/b3' for candidate in r['candidates'])


def test_no_image_support_and_invalid_uncertainty_cannot_initialize_pose(setup):
    e=LaneEvidence(np.array([]),np.array([]),np.array([]),10.,42);a=JunctionBoundaryAssociator(setup[1])
    assert not a.fit(e,setup[2],'main',100,[0,1,0],prior(setup,100))['available']
    with pytest.raises(ValueError):a.fit(e,setup[2],'main',100,[0,1,0],AssociationPrior(3.6,0,0,.01))


def test_mixed_observed_right_paint_retains_pose_without_inventing_identity(setup):
    n,m,c=setup;station=875;phi=n.curves['main'].frame(station).heading_right_rad;offset=3.62;yaw=.012
    left=evidence(setup,station,'main/b2','exit/b1',offset=offset,yaw=yaw,rows=np.arange(258.,348.,3))
    xs=[];ys=[]
    for bid,rows in [('exit/b0',np.arange(258.,273.,3)),('exit/b1',np.arange(300.,348.,3))]:
        paths=m.project_paths(bid,'main',station,c,[0,1,0],offset_right_m=offset,body_heading_world_right_rad=phi+yaw)
        x=predict_unique_rows(paths,rows);ok=np.isfinite(x);xs.extend(x[ok]);ys.extend(rows[ok])
    e=LaneEvidence(left.rows_px,left.left_x_px,np.array(xs),10.,42,right_rows_px=np.array(ys))
    matcher=JunctionBoundaryAssociator(m);baseline=matcher.fit(e,c,'main',station,[0,1,0],prior(setup,station))
    result=matcher.fit(e,c,'main',station,[0,1,0],prior(setup,station),retain_partial_identity_pose=True)
    assert not baseline['available'] and not result['available']
    assert result['reason']=='visible_pose_candidates_identity_unresolved',result
    anchors=[p for p in result['partial_pose_candidates'] if p['covariance_measurement_sides']==['left']]
    assert anchors and abs(anchors[0]['offset_right_m']-offset)<.002
    assert anchors[0]['unresolved_boundary_sides']==['right']
    assert {'exit/b0','exit/b1'} <= set(anchors[0]['possible_unresolved_boundary_ids'])
    assert anchors[0]['observed_boundary_ids']['right'] is None
    assert anchors[0]['inferred_boundary_sides']==[] and anchors[0]['observed_boundary_sides']==['left']
    assert anchors[0]['input_observed_boundary_sides']==['left','right'] and anchors[0]['observed_boundaries']==1
    assert not anchors[0]['qualified_for_control'] and not result['road_membership_verified']


def test_partial_mode_cannot_ignore_unexplained_removed_edge(setup):
    n,m,c=setup;rows=np.arange(300.,360.,4);z=(c.ride_height_m+c.mount_height_m-.05)/(np.tan(np.deg2rad(c.vertical_fov_deg/2))*(rows-c.height/2)/(c.height/2))
    x=[project(np.column_stack([np.full(len(z),d),np.full(len(z),.05),z]),c,[0,1,0],3.6,0)[:,0] for d in (1.8,5.4)]
    result=JunctionBoundaryAssociator(m).fit(LaneEvidence(rows,x[0],x[1],10.,42),c,'main',860,[0,1,0],prior(setup,860),retain_partial_identity_pose=True)
    assert not result['available'] and not result['partial_pose_candidates']


def test_invalid_gravity_keeps_existing_unavailable_decision(setup):
    result=JunctionBoundaryAssociator(setup[1]).fit(evidence(setup,100,'main/b2','main/b3'),setup[2],'main',100,[0,0,0],prior(setup,100))
    assert not result['available'] and not result['candidates']


def test_gore_hatching_can_explain_unresolved_pixels_but_never_anchor_lane(setup):
    n,m,c=setup;station=930.;offset=3.62;yaw=.012
    left=evidence(setup,station,'main/b2','main/b3',offset=offset,yaw=yaw,rows=np.arange(288.,361.,2.))
    phi=n.curves['main'].frame(station).heading_right_rad;observed=[]
    for identity in m.nonboundary_paint:
        for path in m.project_paths(identity,'main',station,c,[0,1,0],offset_right_m=offset,body_heading_world_right_rad=phi+yaw):
            for a,b in zip(path,path[1:]):
                points=a+np.linspace(0,1,30)[:,None]*(b-a)
                observed.extend(points[(points[:,1]>=288)&(points[:,1]<=360)&(points[:,0]>320)&(points[:,0]<640)])
    observed=np.asarray(observed);assert len(observed)>=6 and np.ptp(observed[:,1])>=20
    e=LaneEvidence(left.rows_px,left.left_x_px,observed[:,0],10.,42,right_rows_px=observed[:,1])
    result=JunctionBoundaryAssociator(m).fit(e,c,'main',station,[0,1,0],prior(setup,station),retain_partial_identity_pose=True)
    anchors=[v for v in result['partial_pose_candidates'] if v['observed_boundary_ids']['left']=='main/b2']
    assert anchors,result
    assert anchors[0]['observed_boundary_ids']['right'] is None
    assert anchors[0]['possible_unresolved_nonboundary_paint_ids']
    assert abs(anchors[0]['offset_right_m']-offset)<.002
    assert not result['road_membership_verified'] and not result['qualified_for_control']
    unsupported=LaneEvidence(left.rows_px,left.left_x_px,observed[:,0]+1000,10.,43,right_rows_px=observed[:,1])
    rejected=JunctionBoundaryAssociator(m).fit(unsupported,c,'main',station,[0,1,0],prior(setup,station),retain_partial_identity_pose=True)
    assert not rejected['candidates'] and not rejected['partial_pose_candidates']


@pytest.mark.parametrize('seed',range(8))
def test_vector_paint_distance_matches_disconnected_segment_oracle(seed):
    from perception.junction_association import visible_segment_distance
    rng=np.random.default_rng(seed);points=rng.normal(size=(53,2))*20
    paths=[rng.normal(size=(rng.integers(2,100),2))*20 for _ in range(5)]
    paths[0][2]=np.nan;paths[1][2]=paths[1][1]
    expected=np.full(len(points),np.inf)
    for path in paths:
        for a,b in zip(path,path[1:]):
            if not np.isfinite(a).all() or not np.isfinite(b).all():continue
            delta=b-a;length=delta@delta
            if length<=1e-12:continue
            fraction=np.clip((points-a)@delta/length,0.,1.)
            expected=np.minimum(expected,np.linalg.norm(points-(a+fraction[:,None]*delta),axis=1))
    np.testing.assert_allclose(visible_segment_distance(points,paths),expected,atol=1e-12,rtol=1e-12)
    assert np.isinf(visible_segment_distance(points,[])).all()
    assert visible_segment_distance(np.array([[5.,0.]]),[np.array([[0.,0.],[1.,0.]]),np.array([[9.,0.],[10.,0.]])])[0]==4.
