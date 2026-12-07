"""Paint identity changes independently of the lane containing the car."""
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from perception.lane_association import LaneMap, BoundaryAssociator, AssociationPrior
from perception.lane_geometry import Calibration, LaneEvidence, MapContext, fit_lane

CAL=Calibration(640,480,101.33174,84.93)


def road():
    points=np.array([[0.,0.,0.],[0.,0.,100.],[0.,0.,200.],[0.,0.,300.]])
    stations=np.array([0.,100.,200.,300.]);boundaries={}
    for i in range(4):
        paint=points.copy();paint[:,0]=(i-1.5)*3.6
        boundaries[i]=(None,None,stations,np.stack([paint,paint],axis=1))
    return SimpleNamespace(points=points,distances=stations,lanes=3,lane_width=3.6,boundaries=boundaries)


def evidence(d,yaw,pair=(1,2),time=10.,fid=1,station=20.):
    rotation=Rotation.from_euler('y',yaw).as_matrix()
    camera=np.array([d,.797,station])+rotation@np.array([0.,1.2,0.])
    values=[]
    for boundary in pair:
        if boundary is None:values.append((np.array([]),np.array([])));continue
        z=np.linspace(station+1,station+80,4000)
        world=np.column_stack([np.full(len(z),(boundary-1.5)*3.6),np.zeros(len(z)),z])
        local=(world-camera)@rotation
        x=320+local[:,0]/local[:,2]*640/(2*np.tan(np.deg2rad(CAL.horizontal_fov_deg/2)))
        y=240-local[:,1]/local[:,2]*480/(2*np.tan(np.deg2rad(CAL.vertical_fov_deg/2)))
        mask=(local[:,2]>.5)&(x>=0)&(x<=640)&(y>=288)&(y<=360)
        assert mask.sum()>24
        order=np.argsort(y[mask]);ys=y[mask][order];xs=x[mask][order]
        rows=np.linspace(ys.min(),ys.max(),24);values.append((rows,np.interp(rows,ys,xs)))
    return LaneEvidence(values[0][0],values[0][1],values[1][1],time,fid,values[1][0])


@pytest.mark.parametrize('d,yaw,pair',[(3.6,0.,(2,3)),(2.8,-.12,(1,2)),(1.,-.15,(1,2)),(0.,0.,(1,2)),(1.,.15,(2,3)),(3.6,0.,(2,3))])
def test_target_pair_can_appear_before_car_crosses_divider_and_origin_pair_before_return(d,yaw,pair):
    lane_map=LaneMap(road());tracker=BoundaryAssociator(lane_map)
    prior=AssociationPrior(d-.03,yaw+.003,.05,.01)
    result=tracker.fit(evidence(d,yaw,pair),CAL,20.,[0.,1.,0.],prior)
    assert result['available'],result
    assert result['pose']['offset_right_m']==pytest.approx(d,abs=.003)
    assert result['pose']['body_heading_world_right_rad']==pytest.approx(yaw,abs=.0005)
    assert result['pose']['observed_boundary_ids']==dict(left=pair[0],right=pair[1])
    if d==2.8:
        assert lane_map.containing_lane(d)==2 and pair==(1,2)


@pytest.mark.parametrize('pair',[(None,2),(1,None)])
def test_one_observed_edge_stays_one_edge_with_explicit_inference(pair):
    tracker=BoundaryAssociator(LaneMap(road()));result=tracker.fit(evidence(0.,.03,pair),CAL,20.,[0.,1.,0.],AssociationPrior(.01,.028,.05,.01))
    assert result['available'],result
    pose=result['pose'];assert pose['observed_boundaries']==1
    assert len(pose['inferred_boundary_sides'])==1
    assert pose['observed_boundary_ids']==dict(left=pair[0],right=pair[1])
    assert pose['offset_right_m']==pytest.approx(0.,abs=.003)
    assert np.linalg.eigvalsh(pose['jacobian_covariance_unit_px']).min()>0


def test_occluded_interior_markers_can_leave_a_nonadjacent_visible_span():
    tracker=BoundaryAssociator(LaneMap(road()));result=tracker.fit(evidence(0.,0.,(0,3)),CAL,20.,[0.,1.,0.],AssociationPrior(.01,0.,.05,.01))
    assert result['available'],result
    assert result['pose']['observed_boundary_ids']==dict(left=0,right=3)
    assert result['pose']['offset_right_m']==pytest.approx(0.,abs=.003)


def test_ambiguous_absolute_lane_is_unavailable_without_a_trustworthy_prior():
    result=BoundaryAssociator(LaneMap(road())).fit(evidence(0.,0.,(1,2)),CAL,20.,[0.,1.,0.],AssociationPrior(0.,0.,10.,.1))
    assert not result['available'] and result['reason']=='ambiguous_boundary_identity'


def test_configured_spawn_lane_prior_resolves_initial_translation_ambiguity():
    lane_map=LaneMap(road());prior=AssociationPrior(lane_map.lane_center(2),0.,3.6/6,.35/3)
    result=BoundaryAssociator(lane_map).fit(evidence(3.63,0.,(2,3)),CAL,20.,[0.,1.,0.],prior)
    assert result['available'],result
    assert result['pose']['offset_right_m']==pytest.approx(3.63,abs=.003)


def test_inconsistent_or_insufficient_observations_are_not_synthesized_into_a_pair():
    empty=LaneEvidence(np.array([]),np.array([]),np.array([]),10.,1,np.array([]))
    result=BoundaryAssociator(LaneMap(road())).fit(empty,CAL,20.,[0.,1.,0.],AssociationPrior(0.,0.,.05,.01))
    assert not result['available'] and result['reason']=='no_supported_observed_boundary'



def test_temporal_retention_is_fast_only_for_a_consistent_recent_identity():
    from perception.lane_association import TemporalBoundaryAssociator
    tracker=TemporalBoundaryAssociator(LaneMap(road()))
    prior=AssociationPrior(3.6,0.,.05,.01)
    first=tracker.fit(evidence(3.6,0.,(2,3),time=10.),CAL,20.,[0.,1.,0.],prior)
    assert first['available'] and first['association_method']=='full_static_map_hypothesis_search'
    same=tracker.fit(evidence(3.6,0.,(2,3),time=10.05,fid=2),CAL,20.,[0.,1.,0.],prior)
    assert same['available'] and same['association_method']=='temporal_retention'
    assert len(same['candidates'])==1
    # The target paint pair can enter the image before the body lane changes.
    changed=tracker.fit(evidence(2.8,-.12,(1,2),time=10.1,fid=3),CAL,20.,[0.,1.,0.],AssociationPrior(2.8,-.12,.05,.01))
    assert changed['available'] and changed['association_method']=='full_static_map_hypothesis_search'
    assert changed['pose']['observed_boundary_ids']==dict(left=1,right=2)
    one=tracker.fit(evidence(2.8,-.12,(None,2),time=10.15,fid=4),CAL,20.,[0.,1.,0.],AssociationPrior(2.8,-.12,.05,.01))
    assert one['available'] and one['association_method']=='temporal_retention'
    assert one['pose']['observed_boundary_ids']==dict(left=None,right=2)
    assert one['pose']['inferred_boundary_sides']==['left']
    stale=tracker.fit(evidence(2.8,-.12,(None,2),time=10.4,fid=5),CAL,20.,[0.,1.,0.],AssociationPrior(2.8,-.12,.05,.01))
    assert stale['available'] and stale['association_method']=='full_static_map_hypothesis_search'
