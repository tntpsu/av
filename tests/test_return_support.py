"""Measured return source identity, uncertainty and observer isolation."""
from copy import deepcopy
from dataclasses import replace
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from av_stack.config import load_config
from av_stack.lane_change_reference import LaneChangePath
from behavior.coordinated_assessment import body_half_extents
from behavior.lane_change import LaneChangeConfig
from behavior.return_support import assess_source, capture_source
from tests.test_physics_clock import snapshot


def source_and_motion():
    cfg=LaneChangeConfig.from_config(load_config())
    speed=9.;body=.02;vy=-.1
    state=dict(time_s=10.,observation_time_s=9.98,observation_frame_id=200,
        measurement_age_s=10.-9.98,road_offset_right_m=.1,body_heading_world_right_rad=body,
        body_heading_reference_right_rad=body,course_heading_reference_right_rad=body-math.asin(vy/speed),
        lateral_velocity_body_left_mps=vy,position_sigma_m=.031,body_heading_sigma_rad=.0045,
        course_heading_sigma_rad=.005,course_observable=True,capture_alignment_verified=True,
        uncertainty_model='test_joint_state')
    p=np.diag([1e-6,.031**2,.0045**2,.02**2]);p[2,3]=p[3,2]=1e-5
    camera=dict(schema_version='camera_lane_estimate_v1',effective_source='camera_lane_map_context',
        local_candidate_eligible=True,input_physics_time_s=10.,feedback_deadline_physics_s=10.2,
        observation_time_s=9.98,observation_frame_id=200,road_id='main',mean=[300.,.1,body,vy],
        covariance=p.tolist(),own_horizontal_speed_mps=speed,privileged_lateral_feedback_used=False,state=state)
    raw=dict(unityFrameCount=220,physicsClockJson=snapshot('vehicle',-1,220,10.))
    path=LaneChangePath.minimum_jerk(294.,0.,3.6,46.,1,2,design_speed_mps=9.,t0=9.33)
    motion=SimpleNamespace(time_s=10.,station_m=300.,speed_mps=speed,lane_count=3,lane_width_m=3.6,
        origin_lane=1,target_lane=2,path=path)
    return camera,raw,motion,cfg


def test_shared_enclosure_contains_rotated_physical_body_corners():
    cfg=LaneChangeConfig.from_config(load_config())
    for slope in [0.,.001,.2,1.2]:
        for bound in [0.,.1,.293]:
            longitudinal,lateral=body_half_extents(cfg,slope,bound)
            for angle in np.linspace(-math.atan(slope),math.atan(slope),11):
                for x,z in [(x,z) for x in [-cfg.car_width_m/2,cfg.car_width_m/2] for z in [-2.215,2.215]]:
                    right=x*math.cos(angle)+z*math.sin(angle)
                    forward=z*math.cos(angle)-x*math.sin(angle)
                    assert abs(right)+bound<=lateral+1e-12
                    assert abs(forward)<=longitudinal+1e-12


def test_capture_is_detached_and_whitelisted_without_privileged_motion():
    c,raw,_,_=source_and_motion();c['private_truth']={'yaw':123};raw['private_driver_mode']='poison'
    packet=capture_source(c,raw);saved=deepcopy(packet)
    c['mean'][1]=99;c['covariance'][1][1]=99;c['state']['time_s']=0
    assert packet==saved and 'private_truth' not in packet['camera']
    assert 'private_driver_mode' not in packet


def test_live_camera_snapshot_uses_actual_reference_owner_when_trace_flag_is_absent():
    c,raw,m,cfg=source_and_motion();c.pop('privileged_lateral_feedback_used')
    assert assess_source(capture_source(c,raw),m,cfg)['state']=='unavailable'
    receipt=capture_source(c,raw,feedback_source='camera_lane_map_context_change_path')
    assert assess_source(receipt,m,cfg)['state']=='current_source_observed'
    receipt['active_lateral_feedback_source']='lane_model'
    assert assess_source(receipt,m,cfg)['state']=='unavailable'


def test_fingerprint_binds_speed_uncertainty_floor_and_existing_planner_reserve():
    c,raw,m,cfg=source_and_motion()
    a=assess_source(capture_source(c,raw),m,cfg)['source_sha256']
    c['state']['course_heading_sigma_rad']=.008
    b=assess_source(capture_source(c,raw),m,cfg)['source_sha256']
    d=assess_source(capture_source(c,raw),m,replace(cfg,abort_tracking_margin_m=.21))['source_sha256']
    assert len({a,b,d})==3


def test_mirrored_measured_departure_has_mirrored_motion_and_equal_clearance():
    c,raw,m,cfg=source_and_motion();a=assess_source(capture_source(c,raw),m,cfg)
    for i in (1,2,3):c['mean'][i]*=-1
    for k in ('road_offset_right_m','body_heading_world_right_rad','body_heading_reference_right_rad',
              'course_heading_reference_right_rad','lateral_velocity_body_left_mps'):c['state'][k]*=-1
    m.path=replace(m.path,y1=-3.6,to_lane=0);m.target_lane=0
    b=assess_source(capture_source(c,raw),m,cfg)
    assert b['state']=='current_source_observed'
    assert b['current_origin_body_clearance_3sigma_m']==a['current_origin_body_clearance_3sigma_m']
    assert b['nominal_return_origin_clearance_m']==pytest.approx(a['nominal_return_origin_clearance_m'],abs=1e-12)
    assert b['current_lateral_speed_interval_3sigma_mps']==pytest.approx([-x for x in reversed(a['current_lateral_speed_interval_3sigma_mps'])])


def test_measured_motion_and_nominal_return_are_explicitly_separate():
    c,raw,m,cfg=source_and_motion();packet=capture_source(c,raw);before=deepcopy((packet,m.__dict__,cfg))
    r=assess_source(packet,m,cfg)
    assert r['state']=='current_source_observed',r
    assert r['planner_reference_reachable'] is True
    assert r['current_lateral_speed_right_mps']!=0 and r['current_origin_body_clearance_3sigma_m']>0
    assert r['measured_reference_offset_error_m']!=0 and r['source']['covariance']==c['covariance']
    assert not r['future_lateral_dynamics_qualified'] and not r['qualified_for_admission'] and not r['command_authority']
    assert (packet,m.__dict__,cfg)==before
    json.dumps(r,allow_nan=False)


@pytest.mark.parametrize('fault',['expired','clock_missing','clock_epoch','clock_frame','bool_frame',
    'camera_epoch','state_epoch','future_image','image_id','image_age','mean_station','mean_pose',
    'cov_short','cov_asymmetric','cov_negative','cov_nan','cov_boolean','mean_boolean',
    'camera_unavailable','truth_fallback','truth_boolean_lookalike','unobservable_course','unaligned_capture','speed','body_course','path_finished'])
def test_unavailable_current_source_never_becomes_a_return_claim(fault):
    c,raw,m,cfg=source_and_motion()
    if fault=='expired':c['feedback_deadline_physics_s']=9.99
    elif fault=='clock_missing':raw['physicsClockJson']=''
    elif fault=='clock_epoch':raw['physicsClockJson']=snapshot('vehicle',-1,220,9.98)
    elif fault=='clock_frame':raw['unityFrameCount']=221
    elif fault=='bool_frame':raw['unityFrameCount']=True
    elif fault=='camera_epoch':c['input_physics_time_s']=9.98
    elif fault=='state_epoch':c['state']['time_s']=9.98
    elif fault=='future_image':c['observation_time_s']=10.1
    elif fault=='image_id':c['state']['observation_frame_id']=201
    elif fault=='image_age':c['state']['measurement_age_s']=0.
    elif fault=='mean_station':c['mean'][0]+=1
    elif fault=='mean_pose':c['mean'][1]+=.1
    elif fault=='cov_short':c['covariance'].pop()
    elif fault=='cov_asymmetric':c['covariance'][1][2]=.1
    elif fault=='cov_negative':c['covariance'][1][1]=-1.
    elif fault=='cov_nan':c['covariance'][1][1]=float('nan')
    elif fault=='cov_boolean':c['covariance'][1][1]=True
    elif fault=='mean_boolean':c['mean'][1]=True
    elif fault=='camera_unavailable':c['local_candidate_eligible']=False
    elif fault=='truth_fallback':c['privileged_lateral_feedback_used']=True
    elif fault=='truth_boolean_lookalike':c['privileged_lateral_feedback_used']=0
    elif fault=='unobservable_course':c['state']['course_observable']=False
    elif fault=='unaligned_capture':c['state']['capture_alignment_verified']=False
    elif fault=='speed':c['own_horizontal_speed_mps']=8.
    elif fault=='body_course':c['state']['course_heading_reference_right_rad']+=.1
    elif fault=='path_finished':m.path=replace(m.path,u0=100.)
    r=assess_source(capture_source(c,raw),m,cfg)
    assert r['state']=='unavailable' and 'source_sha256' not in r
    assert not r['command_authority'] and not r['qualified_for_admission']


def test_source_fingerprint_changes_with_covariance_and_retains_cross_terms():
    c,raw,m,cfg=source_and_motion();c['state']['course_heading_sigma_rad']=0.
    first=assess_source(capture_source(c,raw),m,cfg)
    c['covariance'][2][3]=c['covariance'][3][2]=-1e-5
    second=assess_source(capture_source(c,raw),m,cfg)
    assert second['state']=='current_source_observed'
    assert first['source_sha256']!=second['source_sha256']
    assert second['projected_course_sigma_rad']>first['projected_course_sigma_rad']
    assert second['source']['covariance'][2][3]==-1e-5


def test_larger_camera_uncertainty_reduces_current_and_nominal_containment():
    c,raw,m,cfg=source_and_motion();a=assess_source(capture_source(c,raw),m,cfg)
    c['covariance'][1][1]=.15**2
    b=assess_source(capture_source(c,raw),m,cfg)
    assert b['current_origin_body_clearance_3sigma_m']<a['current_origin_body_clearance_3sigma_m']
    assert b['nominal_return_origin_clearance_m']<a['nominal_return_origin_clearance_m']


def test_executed_return_uses_its_actual_path_without_planning_another_abort():
    c,raw,m,cfg=source_and_motion();first=assess_source(capture_source(c,raw),m,cfg)
    from av_stack.lane_change_reference import TwoPhaseReturnPath
    ret=first['return_path'];m.path=TwoPhaseReturnPath(LaneChangePath(**ret['arrest']),LaneChangePath(**ret['back']))
    r=assess_source(capture_source(c,raw),m,cfg)
    assert r['existing_return_selected'] is True and r['return_path']==ret
    assert r['planner_reference_reachable'] is None
