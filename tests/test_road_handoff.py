"""Retained image/clock/source, full covariance and unavailable controller gates."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from av_stack.road_network import RoadNetwork
from perception.road_handoff import NetworkLaneMap, StationUncertainty, prepare_handoff, prepare_camera_handoff
from perception.lane_state import LaneStateObserver, MotionSample, LaneObservation, ObserverSettings
from tests.test_route_topology import track
from tests.test_road_network import curved_track


def observer_and_station(raw=None, *, station_m=800.5, settings=None):
    n=RoadNetwork.from_track(raw or track());f=n.curves['main'].frame(station_m)
    observer=LaneStateObserver(settings)
    m=MotionSample(10,6,0,0,f.heading_right_rad,f.curvature_left_per_m,'main')
    o=LaneObservation(10,100,3.62,.01,.025,.008,'main','road-frame:main',True,
                      assistance=('camera pixels','simulated gyro','assisted_gnss_map_station'))
    observer.update(m,o)
    p=np.zeros((4,4));p[0,0]=.03**2;p[1:,1:]=observer._p
    p[0,1]=p[1,0]=.00015;p[0,2]=p[2,0]=.000015
    s=StationUncertainty(10,'main',station_m,'assisted_gnss_map_station','synthetic_declared_covariance',p)
    return n,observer,s


def test_calibrated_systematic_floors_are_carried_into_the_covariance_transform():
    settings=ObserverSettings(initial_slip_sigma_rad=.001,position_uncertainty_floor_m=.04,
        body_uncertainty_floor_rad=.015,course_uncertainty_floor_rad=.03)
    n,o,s=observer_and_station(curved_track(),settings=settings)
    result=prepare(n,o,s)
    receipt=result.receipt();effective=np.array(receipt['source_effective_covariance'])
    added=np.array(receipt['systematic_floor_variance_added'])
    assert np.all(added>=0) and np.all(added[1:]>0)
    assert effective[1,1]>=.04**2 and effective[2,2]>=.015**2
    assert np.linalg.eigvalsh(effective-s.joint_covariance).min()>=-1e-15
    assert result.joint_covariance==pytest.approx(result.jacobian@effective@result.jacobian.T)
    assert result.observer.settings==o.settings


def prepare(n,o,s,**kw):
    return prepare_handoff(o,n,'exit_1',s,source_window=(790,850),destination_window=(0,80),**kw)


def test_transferred_candidate_keeps_cross_covariance_body_slip_evidence_and_native_age():
    n,o,s=observer_and_station(curved_track())
    before=deepcopy(o.__dict__);p=s.joint_covariance.copy()
    candidate=prepare(n,o,s);new=candidate.observer
    assert candidate.joint_covariance==pytest.approx(candidate.jacobian@p@candidate.jacobian.T)
    assert candidate.joint_covariance[0,2]!=0
    assert new._p==pytest.approx(candidate.joint_covariance[1:,1:])
    assert new._x[1:]==pytest.approx(o._x[1:],abs=0)
    assert new._observation==o._observation  # No fabricated destination measurement.
    assert new._observation.road_id=='main'
    assert new._motion.time_s==o._motion.time_s
    assert new.settings==o.settings
    assert new._motion.road_id=='exit'
    assert new.predict(10).state is None
    receipt=candidate.receipt()
    assert receipt['coordinate_transform_verified']
    assert not receipt['road_frame_verified'] and not receipt['road_membership_verified']
    assert not receipt['command_authority'] and not receipt['maneuver_authorized']
    assert receipt['observation_frame_id']==100 and receipt['measurement_age_s']==0
    assert o._x==pytest.approx(before['_x']) and o._p==pytest.approx(before['_p'])
    assert o._motion==before['_motion'] and o._observation==before['_observation']
    assert s.joint_covariance==pytest.approx(p)
    with pytest.raises(ValueError):candidate.joint_covariance[0,0]=0
    # Advancing own motion does not turn the earlier accepted image into a new
    # destination image or renew its absolute freshness deadline.
    o.update(replace(o._motion,time_s=10.1))
    held_p=np.zeros((4,4));held_p[0,0]=.03**2;held_p[1:,1:]=o._p
    held_station=replace(s,time_s=10.1,station_m=801.1,joint_covariance=held_p)
    held=prepare(n,o,held_station)
    assert held.observer._motion.time_s==10.1
    assert held.observer._observation.time_s==10
    assert held.receipt()['measurement_age_s']==pytest.approx(.1)
    assert held.observer.predict(10.1).state is None


def test_new_image_is_required_and_normal_innovation_deadline_cannot_be_bypassed():
    n,o,s=observer_and_station();candidate=prepare(n,o,s);new=candidate.observer
    assert new.update(new._motion).state is None
    duplicate=replace(o._observation,road_id='exit',association_id='road-frame:exit',road_offset_right_m=.02)
    result=new.update(new._motion,duplicate)
    assert not result.observation_accepted and result.state is None
    new_image=replace(duplicate,time_s=10.02,frame_id=101)
    motion=replace(new._motion,time_s=10.02)
    result=new.update(motion,new_image)
    assert result.observation_accepted and result.state is not None
    assert result.state.observation_frame_id==101
    assert result.state.road_offset_right_m==pytest.approx(.0212,abs=.004)
    assert 'camera pixels' in result.state.assistance
    assert new._controller_feedback_blocked_reason=='branch_handoff_station_propagation_not_qualified'
    assert new.predict(10.221).state is None
    new.reset()
    assert new._controller_feedback_blocked_reason  # Reset cannot grant a branch release.


@pytest.mark.parametrize('defect',['zero_station_variance','negative','asymmetric','wrong_marginal','nan','missing_model',
    'wrong_epoch','wrong_road','unknown_source','outside_window','unsupported_source','unsupported_target','stale','wrong_map'])
def test_invalid_handoff_is_transactional_and_never_renews_or_shrinks_state(defect):
    n,o,s=observer_and_station()
    if defect in ('zero_station_variance','negative','asymmetric','wrong_marginal','nan'):
        p=s.joint_covariance.copy()
        if defect=='zero_station_variance':p[0,:]=p[:,0]=0
        elif defect=='negative':p[0,0]=-1
        elif defect=='asymmetric':p[0,1]+=.01
        elif defect=='wrong_marginal':p[1:,1:]*=.5
        else:p[0,0]=float('nan')
        s=replace(s,joint_covariance=p)
    elif defect=='missing_model':s=replace(s,uncertainty_model='')
    elif defect=='wrong_epoch':s=replace(s,time_s=10.01)
    elif defect=='wrong_road':s=replace(s,road_id='ramp')
    elif defect=='unknown_source':s=replace(s,source='groundTruthLaneOffset')
    elif defect=='outside_window':s=replace(s,station_m=900)
    elif defect=='unsupported_source':s=replace(s,station_m=790.01)
    elif defect=='unsupported_target':s=replace(s,station_m=800.001)
    elif defect=='stale':o._observation=replace(o._observation,time_s=9.5)
    else:o._motion=replace(o._motion,map_heading_right_rad=.1)
    before=deepcopy(o.__dict__)
    with pytest.raises(ValueError):prepare(n,o,s)
    assert o._x==pytest.approx(before['_x']) and o._p==pytest.approx(before['_p'])
    assert o._motion==before['_motion'] and o._observation==before['_observation']


def test_actual_pixel_fit_on_destination_uses_retained_prior_and_never_enables_controller_feedback():
    from perception.lane_estimator import CameraLaneEstimator
    from perception.lane_inputs import LaneSensorSample
    from tests.test_lane_association import evidence,CAL
    n=RoadNetwork.from_track(track());owner=CameraLaneEstimator(NetworkLaneMap(n,'main'),'main',2,retain_boundary_identity=True)
    owner.add_sensor(LaneSensorSample(9.6,6,.05,0,(0,1,0),798.1,'main',480,9.6,.02))
    owner.add_sensor(LaneSensorSample(10,6,0,0,(0,1,0),800.5,'main',500,10,.02))
    assert owner.observe(evidence(3.62,.01,(2,3),time=10,fid=100,station=800.5),CAL)
    p=np.zeros((4,4));p[0,0]=.03**2;p[1:,1:]=owner.observer._p
    station=StationUncertainty(10,'main',800.5,'assisted_gnss_map_station','synthetic_declared_covariance',p)
    old_image=owner.observer._observation
    candidate,prepared=prepare_camera_handoff(owner,n,'exit_1',station,source_window=(790,850),destination_window=(0,80))
    assert candidate.observer._observation==old_image
    assert candidate.snapshot(10)['effective_source']=='camera_lane_unavailable'
    assert candidate.sensors[0].road_id=='main' and candidate.sensors[0].time_s==9.6
    assert candidate.sensors[-1].road_id=='exit' and candidate.sensors[-1].time_s==10
    assert candidate._at(10)[0].recent_abs_yaw_rate_radps==pytest.approx(.05)
    candidate.add_sensor(LaneSensorSample(10.04,6,0,0,(0,1,0),.74,'exit',502,10.04,.02))
    assert candidate.observe(evidence(3.62,.01,(2,3),time=10.04,fid=101,station=800.74),CAL),candidate.last_image_reason
    result=candidate.snapshot(10.04)
    assert result['state']['observation_frame_id']==101
    assert result['state']['road_offset_right_m']==pytest.approx(.02,abs=.003)
    assert result['observed_boundary_ids']==dict(left=0,right=1)
    assert not result['local_candidate_eligible']
    assert result['reason']=='branch_handoff_station_propagation_not_qualified'
    assert owner.road_id=='main' and owner.observer._observation==old_image
    assert owner.sensors[-1].road_id=='main'
