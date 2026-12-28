"""Synthetic reader mechanism checks; these are not native qualification drives."""
from copy import deepcopy
from dataclasses import asdict
import json
import math

import h5py
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from av_stack.lane_change_reference import LaneChangePath,TwoPhaseReturnPath
from tests.test_return_experiment_validation import registered,parent_registered,departure_scene,prepared_scene,issued
from tests.test_physics_clock import snapshot
from tools.physical_returns import analyze_returns
from tools.exit_execution import body_corners


def make_return(path,route,monkeypatch,*,fault=None):
    import tools.command_clock
    import tools.physical_returns
    raw,camera,original,record=issued(route)
    ret=TwoPhaseReturnPath(LaneChangePath(**record['source']['measured_support']['return_path']['arrest']),
        LaneChangePath(**record['source']['measured_support']['return_path']['back']))
    t=145.+np.arange(851)*.04;frame=int(np.argmin(abs(t-158.)));assert t[frame]==158.
    station=1006.+9*(t-158.)
    end=ret.u0+ret.length_m
    offset=np.array([ret.offset(s) for s in station])
    offset+=np.clip(1-(station-ret.u0)/ret.length_m,0,1)*(.1-ret.y0)
    # Prior departure, rather than applying the return before its own source.
    before=t<158.;offset[before]=np.maximum(0.,.1+.25*(t[before]-158.))
    sideways=np.gradient(offset,t)
    yaw=np.arctan2(sideways,9.);yaw+=np.exp(-abs(t-158.))*(.02-yaw[frame])
    root=route.network.curves[route.topology.root_road_id];base=root.frame(0.)
    positions=np.array([root.world_point(float(s),float(d)) for s,d in zip(station,offset)])
    velocity=np.outer(np.full(len(t),9.),base.tangent)+np.outer(sideways,base.right)
    rotations=Rotation.from_euler('y',(yaw+base.heading_right_rad)[:,None]).as_quat()
    depart=int(np.searchsorted(t,157.4));revert=frame+1;finish=int(np.searchsorted(station,end))
    states=['keep']*len(t);reasons=['no_incentive']*len(t)
    for i in range(depart,frame):states[i]='changing';reasons[i]='changing'
    reasons[depart]='committed'
    for i in range(frame,finish):states[i]='abort';reasons[i]='aborting'
    reasons[frame]='cancelled_by_request'
    for i in range(finish,len(t)):states[i]='cooldown'
    sent=np.ones(len(t));sent[depart:revert]=2
    logical=sent.copy();logical[frame]=1
    selected=sent.copy()
    feedback=[];rows=[{} for _ in t];indications=[]
    signal=json.loads(raw['egoAppliedIndicationJson'])
    first_time=float(t[revert]);first_seq=2
    event=dict(event_seq=2,physics_time_s=first_time,unity_frame_count=int(first_time*50),
        target_lane=-1,side=0,accepted=True,trace_session='unit',trace_seq=first_seq,
        feedback_deadline_physics_s=158.2,reason='accepted_command')
    frames=[int(round(v*50)) for v in t]
    for i,(now,s,d) in enumerate(zip(t,station,offset)):
        c=deepcopy(camera);c.update(input_physics_time_s=float(now),mean=[float(s),float(d),float(yaw[i]),0.],
            feedback_deadline_physics_s=float(now+.2),observation_time_s=float(now-.02),observation_frame_id=frames[i]-1)
        c['state'].update(time_s=float(now),observation_time_s=float(now-.02),observation_frame_id=frames[i]-1,
            measurement_age_s=float(now-(now-.02)),road_offset_right_m=float(d))
        feedback.append(c)
        p=deepcopy(signal);p.update(physics_time_s=float(now),unity_frame_count=frames[i],feedback_deadline_physics_s=float(now+.2))
        if i>=revert:
            p.update(target_lane=-1,side=0,episode_start_physics_s=-1,state_change_physics_s=first_time,
                trace_session='unit',trace_seq=first_seq,feedback_deadline_physics_s=158.2,
                last_event_seq=2,events=[*signal['events'],event])
        indications.append(p)
    feedback[frame]=deepcopy(camera)
    rows[frame]={'return_experiment':record}
    cfg=deepcopy(route.config);cfg['track']=dict(route_topology=route.snapshot(),connected_source_yaml=route.track_yaml_source)
    applied=[dict(status='verified',session='unit',command_seq=1,physics_time_s=157.8,
        source_feedback=dict(executed_lane_change_path=original,return_experiment_sha256=record['manifest_sha256']))]
    for i in range(revert,len(t)):
        c=deepcopy(feedback[i]);c.update(executed_lane_change_path=ret.to_dict() if station[i]<end else None,
            return_experiment_sha256=record['manifest_sha256'],target_lane_index=1,origin_lane_index=1,
            purpose_cancellation_request_id=record['request_id'] if i==revert else '',
            indication_request=dict(target_lane=-1,side=0))
        if i==revert:c.update(input_physics_time_s=158.,feedback_deadline_physics_s=158.2)
        applied.append(dict(status='verified',session='unit',command_seq=first_seq+i-revert,
            physics_time_s=float(t[i]),source_feedback=c))
    report=dict(pass_metadata_gate=True,applied=applied)
    if fault=='no_applied_return':applied[1]['source_feedback']['purpose_cancellation_request_id']=''
    elif fault=='wrong_applied_path':applied[1]['source_feedback']['executed_lane_change_path']=original
    elif fault=='wrong_native_command':event['trace_seq']=99999
    elif fault=='no_native_cancel':
        for p in indications[revert:]:p.update(target_lane=2,side=1,last_event_seq=1,events=signal['events'],episode_start_physics_s=9.,state_change_physics_s=9.)
    elif fault=='refreshed_deadline':applied[1]['source_feedback']['feedback_deadline_physics_s']=158.24
    elif fault=='no_physical_distance':positions[:]=root.world_point(1006.,.1)
    elif fault=='off_lane':positions[frame+2]=root.world_point(station[frame+2],1.1)
    elif fault=='rotated_body_outside':rotations[frame+2]=Rotation.from_euler('y',math.pi/2).as_quat()
    elif fault=='no_actual_outward_motion':velocity[frame]=9.*base.tangent
    elif fault=='false_camera_motion':positions[frame]=root.world_point(station[frame],.3)
    elif fault=='wrong_planner_acceptance':record['planner_result']['accepted']=False
    elif fault=='wrong_actual_decision':reasons[frame]='aborted_follower'
    elif fault=='no_native_ack':selected[revert:]=2
    elif fault=='premature_path_hold':applied[2]['source_feedback']['executed_lane_change_path']=None
    elif fault=='other_target_owner':applied[2]['source_feedback']['target_lane_index']=2
    elif fault=='no_inward_return':velocity[frame:]=np.outer(np.ones(len(t)-frame)*.2,base.right)+np.outer(np.ones(len(t)-frame)*9.,base.tangent)
    elif fault=='body_frozen_inside':positions[frame:]=np.array([root.world_point(s,.1) for s in station[frame:]])
    elif fault=='short_hold':
        keep=finish+10;t=t[:keep];frames=frames[:keep]
    elif fault=='nonphysical_clock':frames[frame]+=1
    elif fault=='wrong_chart':feedback[frame+2]['road_id']='exit'
    elif fault=='source_self_rehash':
        from av_stack.departure_experiment import digest
        record['source']['source_input']['camera']['mean'][1]+=.001
        record['source_sha256']=digest(record['source']);record['request']['source_sha256']=record['source_sha256']
    elif fault=='unproven_clock':report['pass_metadata_gate']=False
    # Common provenance is exercised separately by its own actual schema tests.
    # This synthetic fixture isolates the source/body/outcome reader and earns
    # no native driving/availability/uncertainty qualification credit.
    monkeypatch.setattr(tools.command_clock,'analyze_command_clock',lambda f:report)
    monkeypatch.setattr(tools.physical_returns,'analyze_command_clock',lambda f:report)
    n=len(t)
    with h5py.File(path,'w') as f:
        f['meta/runtime_config_json']=[json.dumps(cfg)]
        f['meta/source_config_json']=[json.dumps(route.config)]
        f['control/route_intent_json']=[json.dumps(v) for v in rows[:n]]
        f['control/lane_feedback_json']=[json.dumps(v) for v in feedback[:n]]
        f['control/lane_change_reason']=np.array(reasons[:n],dtype='S32')
        f['control/lane_change_state']=np.array(states[:n],dtype='S16')
        f['control/lane_change_target_lane_index']=logical[:n]
        f['control/target_lane_index']=sent[:n]
        f['ground_truth/selected_lane_index']=selected[:n]
        f['ground_truth/ego_lane_index']=np.ones(n)
        f['ground_truth/selected_lane_center_offset_road_frame']=(selected[:n]-1)*3.6
        f['ground_truth/ego_lane_center_offset_road_frame']=np.zeros(n)
        f['ground_truth/selected_lane_cross_track_road_frame_at_car']=offset[:n]-(selected[:n]-1)*3.6
        f['ground_truth/lane_count']=np.full(n,3)
        f['ground_truth/lane_width_m']=np.full(n,3.6)
        f['vehicle/radar_fwd_distance_m']=np.full(n,100.)
        f['vehicle/unity_frame_count']=frames
        clocks=[snapshot('vehicle',-1,int(round(v*50)),float(v)) for v in t]
        clocks[frame]=raw['physicsClockJson']
        f['vehicle/physics_clock_json']=clocks
        f['vehicle/speed']=np.full(n,9.)
        f['vehicle/unity_time']=t
        f['vehicle/position']=positions[:n]
        f['vehicle/rotation']=rotations[:n]
        # Actual packet semantics are explicit; the old placeholder is never
        # mistaken for world motion even though this fixture's root is rotated.
        from data.native_body_motion import capture as capture_native_body
        f['vehicle/velocity']=np.tile([0.,0.,9.],(n,1))
        f['vehicle/native_body_motion_json']=[capture_native_body(dict(
            unityFrameCount=int(frames[i]),physicsClockJson=clocks[i],
            position=dict(zip('xyz',positions[i].tolist())),
            rotation=dict(zip('xyzw',rotations[i].tolist())),
            velocity=dict(zip('xyz',velocity[i].tolist())),speed=9.)) for i in range(n)]
        f['vehicle/ego_applied_indication_json']=[json.dumps(p) for p in indications[:n]]
        f['vehicle/response_departure_experiment_json']=[raw['responseDepartureExperimentJson']]*n
        f['vehicle/traffic_actor_count']=np.full(n,3)
        for name,key in [('station_m','trafficActorStationM'),('speed_mps','trafficActorSpeedMps'),('reaction','trafficActorReaction')]:
            f['vehicle/traffic_actor_'+name]=[raw[key]+[-1.]]*n
    return path,frame,finish


def test_current_source_actual_application_distance_and_hold_are_all_required(registered,tmp_path,monkeypatch):
    route,_,_=registered;path,frame,finish=make_return(tmp_path/'return.h5',route,monkeypatch)
    with h5py.File(path) as f:result=analyze_returns(f)
    assert result['status']=='PASS',result
    from tools.debug_visualizer.backend.invariant_lint import check_physical_purpose_return
    with h5py.File(path) as f:assert check_physical_purpose_return(f)['severity']=='PASS'
    assert len(result['accepted'])==1 and result['physical_return_verified']
    from tools.physical_returns import assess_registered_returns
    with h5py.File(path) as f:
        registered_result=assess_registered_returns(f,dict(family='recovery',permissions={'return':{}}))
    assert registered_result['status']=='PASS' and registered_result['applicable']
    assert registered_result['accepted']==result['accepted'] and registered_result['physical_return_verified']
    actual=result['accepted'][0]
    assert actual['decision_frame']==frame and actual['finish_frame']==finish
    assert actual['completion_s']>1. and actual['hold_s']==2.
    assert actual['settled_frame']>actual['finish_frame'] and actual['ordinary_comfort_required']


@pytest.mark.parametrize('fault',['no_applied_return','wrong_applied_path','wrong_native_command','no_native_cancel',
    'refreshed_deadline','no_physical_distance','off_lane','rotated_body_outside','no_actual_outward_motion',
    'false_camera_motion','wrong_planner_acceptance','wrong_actual_decision','no_native_ack','premature_path_hold',
    'other_target_owner','no_inward_return','body_frozen_inside','short_hold','nonphysical_clock','wrong_chart',
    'source_self_rehash','unproven_clock'])
def test_labels_and_partial_evidence_cannot_establish_a_physical_return(registered,tmp_path,monkeypatch,fault):
    route,_,_=registered;path,_,_=make_return(tmp_path/'return.h5',route,monkeypatch,fault=fault)
    with h5py.File(path) as f:result=analyze_returns(f)
    assert result['status']=='FAIL' and not result['physical_return_verified'],result
    from tools.physical_returns import assess_registered_returns
    with h5py.File(path) as f:
        registered_result=assess_registered_returns(f,dict(family='recovery',permissions={'return':{}}))
    assert registered_result['status']=='FAIL' and not registered_result['physical_return_verified']


def test_body_factor_preserves_original_corner_arithmetic():
    for heading in (-.2,0.,.2):
        rotation=Rotation.from_euler('y',heading);right=rotation.apply([1,0,0]);forward=rotation.apply([0,0,1]);p=np.array([3.,1.,50.])
        original=np.asarray([p+sx*1.9/2*right+sz*4.43/2*forward for sx,sz in ((-1,-1),(-1,1),(1,1),(1,-1))])
        assert np.array_equal(body_corners(p,right,forward,1.9),original)


def test_legacy_data_gets_no_new_return_credit(tmp_path):
    with h5py.File(tmp_path/'legacy.h5','w') as f:
        assert analyze_returns(f)['status']=='SKIP'


def test_only_a_complete_physical_return_gets_explicit_purpose_outcome(registered,tmp_path,monkeypatch):
    from tools.lane_compliance import compute_lane_compliance,score_lane_compliance,format_summary
    route,_,_=registered;path,_,_=make_return(tmp_path/'scored.h5',route,monkeypatch)
    stats=compute_lane_compliance(path);score=score_lane_compliance(stats)
    assert stats['n_changes']==1 and stats['n_success']==0 and stats['n_cancelled_verified']==1,stats
    assert stats['lane_changes'][0]['outcome']=='cancelled_verified'
    assert stats['n_aborted_justified']==0 and stats['n_aborted']==0 and stats['n_failed']==0
    assert np.isfinite(stats['lateral_accel_p95_mps2']) and score['score']>=95
    assert 'ordinary comfort' in format_summary(stats)


def test_forged_or_unapplied_purpose_keeps_original_abort_penalty(registered,tmp_path,monkeypatch):
    from tools.lane_compliance import compute_lane_compliance,score_lane_compliance
    route,_,_=registered;path,_,_=make_return(tmp_path/'forged.h5',route,monkeypatch,fault='wrong_native_command')
    stats=compute_lane_compliance(path)
    assert stats['purpose_cancellation_physical']['status']=='FAIL'
    assert stats['n_cancelled_verified']==0 and stats['n_aborted']==1
    assert score_lane_compliance(stats)['score']<95


def test_planned_purpose_return_keeps_original_ordinary_comfort_deduction(registered,tmp_path,monkeypatch):
    from tools.lane_compliance import compute_lane_compliance,score_lane_compliance
    from tools import scoring_registry as reg
    route,_,_=registered;path,_,_=make_return(tmp_path/'uncomfortable.h5',route,monkeypatch)
    with h5py.File(path,'r+') as f:
        t=f['vehicle/unity_time'][:];mask=(t>158.2)&(t<159.4)
        wiggle=np.where(mask,.16*np.sin(2*np.pi*3*(t-158.2)),0.)
        base=route.network.curves['main'].frame(0.)
        f['vehicle/position'][:]+=np.outer(wiggle,base.right)
        f['ground_truth/selected_lane_cross_track_road_frame_at_car'][:]+=wiggle
        # This synthetic physical perturbation is the original raw pose too;
        # do not accidentally test a contradictory source packet instead of
        # the unchanged ordinary-comfort deduction.
        packets=[json.loads(v) for v in f['vehicle/native_body_motion_json'][:]]
        for i,packet in enumerate(packets):packet['position_m']=f['vehicle/position'][i].tolist()
        f['vehicle/native_body_motion_json'][:]=[json.dumps(v) for v in packets]
    stats=compute_lane_compliance(path);score=score_lane_compliance(stats)
    assert stats['n_cancelled_verified']==1 and stats['n_aborted_justified']==0,stats
    assert stats['lateral_accel_p95_mps2']>reg.LANE_CHANGE_LATERAL_ACCEL_P95_MAX
    assert score['score']<95
    assert next(d for d in score['deductions'] if d['name']=='Lateral accel P95 during lane changes')['value']>0


@pytest.mark.parametrize('heading',[0.,.3,1.2,-.6])
def test_native_position_resolution_never_turns_constant_lateral_position_into_return(heading):
    from tools.physical_returns import projected_native_position_interval
    direction=np.array([math.sin(heading),0.,math.cos(heading)])
    right=np.array([math.cos(heading),0.,-math.sin(heading)])
    origin=np.array([1000.,0.,-1000.])
    positions=origin+np.outer(np.linspace(0.,200.,100),direction)+.1*right
    lo,hi=projected_native_position_interval(positions,origin,right)
    assert np.max(lo)<=np.min(hi)  # all source intervals contain the same offset
    actual=positions.copy();actual[-1]-=.01*right
    moved_lo,moved_hi=projected_native_position_interval(actual,origin,right)
    assert np.max(moved_lo)>moved_hi[-1]


@pytest.mark.parametrize('after_deadline',[False,True])
@pytest.mark.parametrize('fault',[None,'no_continuation','cancelled_indication','forced_return','late_physics','ack_deadline','ack_session','ack_sequence','ack_side','source_side','future_receipt'])
def test_real_late_request_keeps_verified_continuation_without_return_credit(registered,tmp_path,monkeypatch,fault,after_deadline):
    import hashlib
    import tools.command_clock
    import tools.physical_returns
    from av_stack.exit_route import ExitRouteRuntime
    from tests.test_return_experiment import active,step
    route,_,manifest=registered;cfg=deepcopy(route.config)
    manifest=dict(manifest,request_condition='resolved_unreachable')
    file=tmp_path/'late.json';file.write_text(json.dumps(manifest))
    cfg['behavior']['route_intent']['response_prediction'].update(return_experiment_path=str(file),
        return_experiment_sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    late=ExitRouteRuntime(cfg,route.track_path)
    try:
        rt,owner,raw,obs,_=active(late,.35)
        owner._camera_lane_snapshot['feedback_deadline_physics_s']=158.12
        original=asdict(owner._lane_change_path);camera=deepcopy(owner._camera_lane_snapshot)
        camera['reference_source']=owner._lane_reference_source_used
        owner._camera_lane_snapshot['reference_source']=camera['reference_source']
        admitted,decision=step(rt,owner,raw,obs)
        assert admitted.cancellation is not None and decision.reason=='committed_past_abort_point'
        record=deepcopy(late.last_intent['return_experiment'])
        prior=dict(status='verified',session='session',command_seq=3,physics_time_s=157.8,
            source_feedback=dict(executed_lane_change_path=original,return_experiment_sha256=rt.return_experiment.sha256))
        feedback=dict(camera,executed_lane_change_path=original,target_lane_index=2,
            return_experiment_sha256=rt.return_experiment.sha256,indication_request=dict(target_lane=2,side=1))
        current=dict(status='verified',session='session',command_seq=5,physics_time_s=158.04,source_feedback=feedback)
        if fault=='cancelled_indication':feedback['indication_request']['target_lane']=-1
        if fault=='forced_return':feedback['executed_lane_change_path']={'two_phase':True}
        observed_time=158.14 if after_deadline else 158.04
        observed_frame=int(round(observed_time*50))
        if fault=='late_physics':current['physics_time_s']=158.14
        if fault=='source_side':feedback['indication_request']['side']=-1
        if fault=='future_receipt':current['physics_time_s']=observed_time+.02
        report=dict(pass_metadata_gate=True,applied=[prior]+([] if fault=='no_continuation' else [current]))
        monkeypatch.setattr(tools.command_clock,'analyze_command_clock',lambda f:report)
        monkeypatch.setattr(tools.physical_returns,'analyze_command_clock',lambda f:report)
        config=deepcopy(late.config);config['track']=dict(route_topology=late.snapshot(),connected_source_yaml=late.track_yaml_source)
        next_signal=json.loads(raw['egoAppliedIndicationJson']);next_signal.update(physics_time_s=observed_time,unity_frame_count=observed_frame,trace_seq=5,feedback_deadline_physics_s=158.12)
        if after_deadline:next_signal.update(source_fresh=False,reason='held_accepted_intention')
        if fault=='ack_deadline':next_signal['feedback_deadline_physics_s']=158.10
        if fault=='ack_session':next_signal['trace_session']='foreign'
        if fault=='ack_sequence':next_signal['trace_seq']=999
        if fault=='ack_side':next_signal['side']=-1
        with h5py.File(tmp_path/'late.h5','w') as f:
            f['meta/runtime_config_json']=[json.dumps(config)];f['meta/source_config_json']=[json.dumps(late.config)]
            f['control/route_intent_json']=[json.dumps(dict(return_experiment=record)),json.dumps({})]
            f['control/lane_feedback_json']=[json.dumps(camera),json.dumps(camera)]
            f['control/lane_change_reason']=[b'committed_past_abort_point']*2
            f['control/lane_change_target_lane_index']=[2,2]
            f['vehicle/unity_frame_count']=[7900,observed_frame]
            f['vehicle/physics_clock_json']=[raw['physicsClockJson'],snapshot('vehicle',-1,observed_frame,observed_time)]
            f['vehicle/ego_applied_indication_json']=[raw['egoAppliedIndicationJson'],json.dumps(next_signal)]
            f['vehicle/response_departure_experiment_json']=[raw['responseDepartureExperimentJson']]*2
            f['vehicle/speed']=[9.,9.];f['vehicle/traffic_actor_count']=[3,3]
            for name,key in [('station_m','trafficActorStationM'),('speed_mps','trafficActorSpeedMps'),('reaction','trafficActorReaction')]:
                f['vehicle/traffic_actor_'+name]=[raw[key]+[-1.]]*2
            result=analyze_returns(f)
        assert result['status']==('PASS' if fault is None else 'FAIL'),result
        assert not result['physical_return_verified'] and not result['accepted']
        if fault is None:assert len(result['declined'])==1
    finally:late.close()


@pytest.mark.parametrize('stale',[False,True])
def test_identical_body_epoch_duplicate_has_one_outcome_but_later_stale_label_fails(registered,tmp_path,monkeypatch,stale):
    route,_,_=registered;path,frame,_=make_return(tmp_path/'duplicate.h5',route,monkeypatch)
    with h5py.File(path,'r+') as f:
        if stale:
            rows=f['control/route_intent_json'][:];rows[frame+1]=rows[frame]
            f['control/route_intent_json'][:]=rows
            reasons=f['control/lane_change_reason'][:];reasons[frame+1]=reasons[frame]
            f['control/lane_change_reason'][:]=reasons
        else:
            keys=[];f.visititems(lambda k,v:keys.append(k) if isinstance(v,h5py.Dataset) and k.startswith(('vehicle/','control/','ground_truth/')) else None)
            for key in keys:
                values=f[key][:];dtype=f[key].dtype
                values=np.concatenate([values[:frame+1],values[frame:frame+1],values[frame+1:]])
                del f[key];f.create_dataset(key,data=values,dtype=dtype)
        result=analyze_returns(f)
    assert result['status']==('FAIL' if stale else 'PASS'),result
    if not stale:assert len(result['accepted'])==1
