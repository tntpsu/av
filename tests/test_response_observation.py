from copy import deepcopy
import json
import pytest
from behavior.response_observation import decode_observation


def transition(seq,time_s,target,*,accepted=True,command_seq=1,deadline=10.2,reason='accepted_command'):
    return dict(event_seq=seq,physics_time_s=time_s,unity_frame_count=int(time_s*50),
        target_lane=target,side=1 if target>=0 else 0,accepted=accepted,
        trace_session='session',trace_seq=command_seq,feedback_deadline_physics_s=deadline,reason=reason)


def scene():
    clock=dict(schema='unity_physics_clock_v1',source_kind='vehicle',source_frame_id=-1,
        unity_frame_count=500,simulation_time_s=10.01,physics_time_s=10.,fixed_delta_time_s=.02,
        in_fixed_step=False,interpolation_mode=0,direct_body_attachment=True,ground_truth_mode=False,
        body_is_kinematic=False,pose_clock_supported=True)
    receipt=dict(schema='native_applied_indication_v1',physics_time_s=10.,unity_frame_count=500,
        target_lane=2,side=1,episode_start_physics_s=9.,state_change_physics_s=9.,origin='accepted_command',accepted=True,source_fresh=True,
        trace_session='session',trace_seq=4,feedback_deadline_physics_s=10.2,
        last_event_seq=1,dropped_before_seq=0,events=[transition(1,9.,2)])
    raw=dict(unityFrameCount=500,physicsClockJson=json.dumps(clock),speed=9.,
        trafficActorStationM=[400.,250.],trafficActorSpeedMps=[9.,9.],trafficActorReaction=[1.,1.],
        egoAppliedIndicationJson=json.dumps(receipt))
    camera=dict(local_candidate_eligible=True,input_physics_time_s=10.,physical_lane_index=1,
        mean=[300.,0.,0.,0.],covariance=[[1e-6,0.,0.,0.],[0.,1e-6,0.,0.],[0.,0.,1e-6,0.],[0.,0.,0.,1e-6]])
    return raw,camera


def decode(raw,camera,**kw):
    return decode_observation(raw,camera,actor_lanes=(1,2),lane_count=3,**kw)


def test_complete_current_decision_input_uses_assisted_station_camera_lane_and_native_kinematics():
    raw,camera=scene();r=decode(raw,camera)
    assert r.own_station_m==300 and r.physical_lane==1 and r.indication.trace_seq==4
    assert [(a.id,a.lane,a.station_m,a.speed_mps) for a in r.actors]==[
        ('traffic/0',1,400,9),('traffic/1',2,250,9)]


@pytest.mark.parametrize('field',[
    'trafficActorDesiredSpeedMps','gtLaneDesiredSpeedSchema','gtLaneLeaderDesiredSpeedMps',
    'gtLaneFollowerDesiredSpeedMps','trafficDriverResponseObservationJson',
    'trafficDriverResponseAuditJson','gap_response_mode','speed_profile','phase','role',
    'capable','offsetMps','baseDesiredMps','effectiveDesiredMps','ageS'])
@pytest.mark.parametrize('poison',[None,True,float('nan'),{'future_schedule':'secret'},'malformed-json'])
def test_all_excluded_intent_and_future_fields_leave_decision_input_identical(field,poison):
    raw,camera=scene();expected=decode(raw,camera);raw[field]=poison
    assert decode(raw,camera)==expected


@pytest.mark.parametrize('key,value',[
    ('trafficActorStationM',[400.]),('trafficActorSpeedMps',[9.,9.,9.]),
    ('trafficActorSpeedMps',[9.,float('nan')]),('trafficActorReaction',[1.,0.]),
    ('trafficActorReaction',[True,1.]),('unityFrameCount',501),('physicsClockJson','bad')])
def test_incomplete_or_mixed_source_never_becomes_an_empty_gap(key,value):
    raw,camera=scene();raw[key]=value
    with pytest.raises(ValueError):decode(raw,camera)


@pytest.mark.parametrize('key,value',[
    ('local_candidate_eligible',False),('physical_lane_index',True),
    ('input_physics_time_s',10.02),('mean',[float('nan'),0,0,0])])
def test_camera_source_remains_required(key,value):
    raw,camera=scene();camera[key]=value
    with pytest.raises(ValueError):decode(raw,camera)


@pytest.mark.parametrize('key,value',[
    ('physics_time_s',9.98),('unity_frame_count',499),('accepted',False),
    ('trace_session',''),('trace_seq',0),('trace_seq',True),
    ('feedback_deadline_physics_s',9.99),('episode_start_physics_s',10.1),
    ('target_lane',3),('side',0),('origin','requested_intention')])
def test_only_actual_fresh_applied_indication_can_seed_a_response(key,value):
    raw,camera=scene();p=json.loads(raw['egoAppliedIndicationJson']);p[key]=value
    raw['egoAppliedIndicationJson']=json.dumps(p)
    with pytest.raises(ValueError):decode(raw,camera)


def test_cancelled_expired_command_cannot_retain_an_indication():
    raw,camera=scene();p=json.loads(raw['egoAppliedIndicationJson'])
    p.update(target_lane=-1,side=0,episode_start_physics_s=None,state_change_physics_s=10.,
        feedback_deadline_physics_s=9.9,accepted=False,reason='physics_source_unavailable',trace_seq=5,
        last_event_seq=2,events=[*p['events'],transition(2,10.,-1,accepted=False,command_seq=5,deadline=9.9,reason='physics_source_unavailable')])
    raw['egoAppliedIndicationJson']=json.dumps(p)
    assert decode(raw,camera).indication.target_lane==-1
    p['episode_start_physics_s']=9.;raw['egoAppliedIndicationJson']=json.dumps(p)
    with pytest.raises(ValueError):decode(raw,camera)


def test_probe_is_explicit_characterization_input_and_never_accepted_command_identity():
    raw,camera=scene();p=json.loads(raw['egoAppliedIndicationJson'])
    p.update(origin='native_probe',trace_session='',trace_seq=0,feedback_deadline_physics_s=-1)
    for event in p['events']:event.update(trace_session='',trace_seq=0,feedback_deadline_physics_s=-1)
    raw['egoAppliedIndicationJson']=json.dumps(p)
    with pytest.raises(ValueError):decode(raw,camera)
    assert decode(raw,camera,allow_probe=True).indication.origin=='native_probe'
    p['trace_seq']=False;raw['egoAppliedIndicationJson']=json.dumps(p)
    with pytest.raises(ValueError):decode(raw,camera,allow_probe=True)
