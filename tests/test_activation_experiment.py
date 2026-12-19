"""Role/range uncertainty, actual application clocks and common-writer evidence."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from av_stack.activation_experiment import SCHEMA, SCOPE, load_experiment, source_proof
from av_stack.departure_experiment import digest
from av_stack.exit_route import ExitRouteRuntime
from av_stack.signal_experiment import base_identity
from behavior.coordination_evidence import production_model_identity
from indication_contract import command_fields
from response_prediction_contract import config
from tests.test_departure_experiment import departure_scene, registered as parent_registered, current
from tests.test_signal_experiment import prepared_scene
from tests.test_response_observation import transition
from tools.response_activation_validation import assess_activation


@pytest.fixture
def registered(tmp_path, parent_registered):
    old, _, _ = parent_registered
    cfg = deepcopy(old.config)
    s = cfg['behavior']['route_intent']['response_prediction']
    parent = old.coordination_runtime.departure_experiment
    base = base_identity(cfg)
    value = dict(schema=SCHEMA, partition='development', scope=SCOPE, case_id=parent.value['case_id'],
        departure_manifest_sha256=parent.sha256, track_sha256=old.track_sha256,
        surface_sha256=old.cfg['surface_sha256'], domain_sha256=s['domain_sha256'],
        model_config_sha256=base['config_sha256'], model_sources_sha256=digest(base['source_sha256']),
        native_tree=parent.value['native_tree'], initial_relative_role=1, start_time_s=60., end_time_s=100.)
    path = tmp_path/'activation.json';path.write_text(json.dumps(value))
    s.update(activation_experiment_path=str(path),activation_experiment_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    route = ExitRouteRuntime(cfg, old.track_path)
    try:yield route,path,value
    finally:route.close()


def inactive(route, now=80., gap=30.):
    rt,o,raw,obs,p = current(route, now)
    applied = json.loads(raw['egoAppliedIndicationJson'])
    applied.update(target_lane=-1,side=0,episode_start_physics_s=-1,state_change_physics_s=0.,
        last_event_seq=0,dropped_before_seq=0,events=[])
    raw['egoAppliedIndicationJson']=json.dumps(applied)
    raw['trafficActorStationM'][1]=1000.+gap
    p['new_departure_allowed']=False
    raw['responseDepartureExperimentJson']=json.dumps(p)
    return rt,o,raw,obs,p


def acknowledged(route, when=80.1, *, applied_time=80.04, deadline=80.2):
    rt,o,raw,obs,p=inactive(route,when)
    e=transition(1,applied_time,2,command_seq=123,deadline=deadline)
    receipt=json.loads(raw['egoAppliedIndicationJson'])
    receipt.update(target_lane=2,side=1,episode_start_physics_s=applied_time,state_change_physics_s=applied_time,
        trace_seq=124,last_event_seq=1,events=[e])
    raw['egoAppliedIndicationJson']=json.dumps(receipt)
    return rt,o,raw,obs,p,e


def test_real_loader_keeps_common_production_identity_but_binds_actual_child(registered):
    route,_,_=registered;rt=route.coordination_runtime
    assert rt.activation_experiment is not None and rt.qualification is None
    assert not route.yield_runtime.speed_control_active
    assert rt.model_configuration['response_activation_experiment_sha256']==rt.activation_experiment.sha256
    assert production_model_identity(route.config)==base_identity(route.config)
    assert rt.model_identity!=base_identity(route.config)


@pytest.mark.parametrize('role,gap',[(1,30.),(-1,-30.)])
def test_first_signal_is_selected_from_current_geometry_not_nominal_time(registered,role,gap):
    route,_,_=registered;rt,o,raw,_,_=inactive(route,80.,gap)
    rt.activation_experiment.value['initial_relative_role']=role
    before=deepcopy((o._camera_lane_snapshot,o._lane_model,raw))
    request=rt.indication_request(o,raw)
    assert request['target_lane']==2 and request['activation']['state']=='candidate'
    proof=request['activation']['source']
    lo,hi=proof['relative_station_interval_m']
    assert lo<gap<hi and (lo>0 if role==1 else hi<0)
    assert request['activation']['source_sha256']==digest(proof)
    assert (o._camera_lane_snapshot,o._lane_model,raw)==before
    assert not rt.activation_experiment.activated and rt.qualification is None
    assert command_fields(request,o._camera_lane_snapshot,80.2)['indication_target_lane']==2


@pytest.mark.parametrize('gap',[-30.,0.,2.,74.,76.])
def test_ambiguous_wrong_or_out_of_range_role_never_starts_signal(registered,gap):
    route,_,_=registered;rt,o,raw,_,_=inactive(route,gap=gap)
    assert rt.indication_request(o,raw)['target_lane']==-1
    assert not rt.activation_experiment.candidates


@pytest.mark.parametrize('now',[59.9,99.9,100.,110.])
def test_whole_original_application_window_must_fit_registered_window(registered,now):
    route,_,_=registered;rt,o,raw,_,_=inactive(route,now)
    assert rt.indication_request(o,raw)['target_lane']==-1


@pytest.mark.parametrize('fault',['missing_raw','missing_actor','missing_native','stale_camera','long_deadline','wrong_frame',
    'wrong_clock','native_violation','native_committed','own_over_cap','actor_over_cap','different_lane','wrong_chart','prior_on'])
def test_current_native_camera_and_complete_registry_are_required(registered,fault):
    route,_,_=registered;rt,o,raw,_,p=inactive(route)
    if fault=='missing_raw':raw=None
    elif fault=='missing_actor':raw['trafficActorStationM'].pop()
    elif fault=='missing_native':raw['responseDepartureExperimentJson']=''
    elif fault=='stale_camera':o._camera_lane_snapshot['local_candidate_eligible']=False
    elif fault=='long_deadline':o._camera_lane_snapshot['feedback_deadline_physics_s']=80.3
    elif fault=='wrong_frame':raw['unityFrameCount']+=1
    elif fault=='wrong_clock':o._camera_lane_snapshot['input_physics_time_s']=79.98
    elif fault=='native_violation':p['violations']=1
    elif fault=='native_committed':p['committed']=True
    elif fault=='own_over_cap':raw['speed']=13.1
    elif fault=='actor_over_cap':raw['trafficActorSpeedMps'][1]=20.
    elif fault=='different_lane':o._camera_lane_snapshot['physical_lane_index']=2
    elif fault=='wrong_chart':route.estimator.inner.road_id='exit'
    elif fault=='prior_on':raw=acknowledged(route)[2]
    if raw is not None and fault not in ('missing_native','prior_on'):raw['responseDepartureExperimentJson']=json.dumps(p)
    assert rt.indication_request(o,raw)['target_lane']==-1
    assert not rt.activation_experiment.activated


@pytest.mark.parametrize('field',['trafficDriverResponseObservationJson','trafficDriverResponseAuditJson','phase','role','mode',
    'trafficActorDesiredSpeedMps','future_profile','effectiveDesiredMps'])
def test_private_intent_and_future_fields_cannot_select_initial_role(registered,field):
    route,_,_=registered;rt,o,raw,_,_=inactive(route)
    before=rt.indication_request(o,raw)
    raw[field]={'forged_mode':'favorable','role':-1,'speed':float('nan')}
    assert rt.indication_request(o,raw)==before


@pytest.mark.parametrize('observed_at',[80.1,81.,90.])
def test_late_receipt_of_original_on_time_application_stays_valid(registered,observed_at):
    route,_,_=registered;rt,o,raw,_,_=inactive(route)
    rt.indication_request(o,raw)
    rt,o,raw,_,_,event=acknowledged(route,observed_at)
    request=rt.indication_request(o,raw)
    assert request['target_lane']==2 and request['activation']['state']=='applied'
    child=rt.activation_experiment
    assert child.activated and child.receipt['first_applied_event']==event
    assert child.keep_program(rt.departure_experiment).events[0]==(80.04,2)
    assert child.keep_program(rt.departure_experiment).events[1]==(195.,-1)
    assert command_fields(request,o._camera_lane_snapshot,observed_at+.2)['indication_target_lane']==2
    # A lagging passive observer cannot cancel an established fresh camera intention.
    assert rt.indication_request(o,None)['target_lane']==2
    o._camera_lane_snapshot['local_candidate_eligible']=False
    assert rt.indication_request(o,None)['target_lane']==-1


@pytest.mark.parametrize('fault',['late_application','renewed_deadline','foreign_target','foreign_side','changed_first_event'])
def test_receipt_cannot_extend_original_candidate_authority(registered,fault):
    route,_,_=registered;rt,o,raw,_,_=inactive(route);rt.indication_request(o,raw)
    rt,o,raw,_,_,e=acknowledged(route,81.)
    p=json.loads(raw['egoAppliedIndicationJson'])
    if fault=='late_application':
        e['physics_time_s']=80.21;e['unity_frame_count']=4010;p.update(episode_start_physics_s=80.21,state_change_physics_s=80.21)
    elif fault=='renewed_deadline':e['feedback_deadline_physics_s']=81.2
    elif fault=='foreign_target':e['target_lane']=0;p['target_lane']=0
    elif fault=='foreign_side':e['side']=-1;p['side']=-1
    else:e['event_seq']=2;p['last_event_seq']=2;p['dropped_before_seq']=1
    p['events']=[e];raw['egoAppliedIndicationJson']=json.dumps(p)
    assert rt.indication_request(o,raw)['target_lane']==-1
    assert not rt.activation_experiment.activated


def test_each_new_candidate_uses_its_own_current_source_and_deadline(registered):
    route,_,_=registered;rt,o,raw,_,_=inactive(route);a=rt.indication_request(o,raw)
    rt,o,raw,_,_=inactive(route,80.05,gap=1.)
    assert rt.indication_request(o,raw)['target_lane']==-1
    rt,o,raw,_,_=inactive(route,80.1,gap=30.)
    b=rt.indication_request(o,raw)
    assert a['activation']['source_sha256']!=b['activation']['source_sha256']
    assert a['activation']['source']['feedback_deadline_physics_s']==80.2
    assert b['activation']['source']['feedback_deadline_physics_s']==80.3
    # Latest-wins application binds that command's immutable deadline.
    rt,o,raw,_,_,_=acknowledged(route,81.,applied_time=80.14,deadline=80.3)
    assert rt.indication_request(o,raw)['activation']['state']=='applied'


@pytest.mark.parametrize('fault',['deadline','time','station','physical','hash'])
def test_common_command_rejects_candidate_from_another_source(registered,fault):
    route,_,_=registered;rt,o,raw,_,_=inactive(route);r=rt.indication_request(o,raw)
    feedback=deepcopy(o._camera_lane_snapshot);deadline=80.2
    if fault=='deadline':deadline=80.3;feedback['feedback_deadline_physics_s']=deadline
    elif fault=='time':feedback['input_physics_time_s']=80.01
    elif fault=='station':feedback['mean'][0]+=1.
    elif fault=='physical':feedback['physical_lane_index']=2
    else:r['activation']['source_sha256']='0'*64
    with pytest.raises(ValueError):command_fields(r,feedback,deadline)


@pytest.mark.parametrize('fault',['parent','world','model','scope','partition','case','role_bool','role_zero','window','before_parent','after_departure','unknown','bytes'])
def test_changed_or_unscoped_child_is_rejected(registered,fault):
    route,path,v=registered;rt=route.coordination_runtime;s=deepcopy(rt.settings)
    if fault=='bytes':path.write_text(path.read_text()+' ')
    else:
        if fault=='parent':v['departure_manifest_sha256']='0'*64
        elif fault=='world':v['track_sha256']='0'*64
        elif fault=='model':v['model_sources_sha256']='0'*64
        elif fault=='scope':v['scope']='driving_permission'
        elif fault=='partition':v['partition']='independent_holdout'
        elif fault=='case':v['case_id']='other'
        elif fault=='role_bool':v['initial_relative_role']=True
        elif fault=='role_zero':v['initial_relative_role']=0
        elif fault=='window':v['end_time_s']=v['start_time_s']
        elif fault=='before_parent':v['start_time_s']=59.
        elif fault=='after_departure':v['end_time_s']=155.
        else:v['unknown']=True
        path.write_text(json.dumps(v));s['activation_experiment_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):load_experiment(route,s,rt.departure_experiment)


@pytest.mark.parametrize('fault',['no_parent','partial','enabled','off','other_owner'])
def test_child_config_cannot_enable_or_replace_a_command_owner(registered,fault):
    route,_,_=registered;s=deepcopy(route.cfg['response_prediction'])
    if fault=='no_parent':s.pop('departure_experiment_path');s.pop('departure_experiment_sha256')
    elif fault=='partial':s.pop('activation_experiment_sha256')
    elif fault in ('enabled','off'):s['mode']=fault
    else:
        s.pop('departure_experiment_path');s.pop('departure_experiment_sha256')
        s.update(signal_experiment_path='elsewhere',signal_experiment_sha256='b'*64)
    with pytest.raises(ValueError):config(s)


def audit_recording(tmp_path, route):
    rt,o,raw,_,_=inactive(route,10.)
    sources=[deepcopy(raw)]
    rt,o,raw,_,_=inactive(route,80.)
    r=rt.indication_request(o,raw);feedback=dict(deepcopy(o._camera_lane_snapshot),indication_request=r)
    sources.append(deepcopy(raw))
    rt,o,raw,_,_,event=acknowledged(route,81.)
    assert rt.indication_request(o,raw)['activation']['state']=='applied'
    sources.append(deepcopy(raw))
    enqueued=dict(stage='enqueued',session='session',command_seq=123,source=dict(writer='camera',feedback=feedback))
    stages=[dict(stage=stage,event_seq=i,session='session',command_seq=123,deadline_physics_s=80.2,
        physics_time_s=80.04,unity_frame_count=event['unity_frame_count'],in_fixed_step=stage=='physics_input')
        for i,stage in enumerate(('received','input_update','physics_input'),1)]
    path=tmp_path/'activation.h5'
    with h5py.File(path,'w') as f:
        f.create_dataset('vehicle/control_client_events_json',data=[json.dumps(dict(events=[enqueued]))])
        f.create_dataset('vehicle/command_trace_events_json',data=[json.dumps(dict(events=stages))])
        for raw_field,hdf in [('physicsClockJson','physics_clock_json'),('egoAppliedIndicationJson','ego_applied_indication_json'),
            ('responseDepartureExperimentJson','response_departure_experiment_json')]:
            f.create_dataset('vehicle/'+hdf,data=[s[raw_field] for s in sources])
        f.create_dataset('vehicle/traffic_actor_count',data=[3]*len(sources))
        for raw_field,hdf in [('speed','speed'),('trafficActorStationM','traffic_actor_station_m'),
            ('trafficActorSpeedMps','traffic_actor_speed_mps'),('trafficActorReaction','traffic_actor_reaction')]:
            data=np.asarray([s[raw_field] for s in sources],dtype=np.float32)
            if raw_field!='speed':data=np.pad(data,((0,0),(0,29)),constant_values=-1.)
            f.create_dataset('vehicle/'+hdf,data=data)
    return path


def audit(f, route):
    rt=route.coordination_runtime;child=rt.activation_experiment;parent=rt.departure_experiment
    return assess_activation(f,child.value,child.sha256,parent.value,parent.sha256,rt.domain)


def test_independent_hdf_audit_binds_real_source_and_native_first_application(registered,tmp_path):
    route,_,_=registered;path=audit_recording(tmp_path,route)
    with h5py.File(path,'r') as f:report=audit(f,route)
    assert report['status']=='PASS' and not report['failures'] and not report['authority'], report['failures']
    assert report['receipt']==route.coordination_runtime.activation_experiment.receipt
    assert report['source']['relative_station_interval_m'][0]>0


@pytest.mark.parametrize('fault',['missing_source','source_body','source_speed','source_actor','source_parent','command_parent',
    'command_source_time','command_deadline','native_deadline','native_stage','not_fixed','wrong_frame','wrong_first_seq','second_episode','history_gap'])
def test_independent_audit_refuses_false_or_partial_first_signal_evidence(registered,tmp_path,fault):
    route,_,_=registered;path=audit_recording(tmp_path,route)
    with h5py.File(path,'r+') as f:
        if fault in ('missing_source','source_body'):
            p=json.loads(f['vehicle/physics_clock_json'][1]);p['unity_frame_count']+=1
            f['vehicle/physics_clock_json'][1]=json.dumps(p)
        elif fault=='source_speed':f['vehicle/speed'][1]=1.
        elif fault=='source_actor':f['vehicle/traffic_actor_station_m'][1,1]+=10.
        elif fault=='source_parent':
            p=json.loads(f['vehicle/response_departure_experiment_json'][1]);p['manifest_sha256']='0'*64
            f['vehicle/response_departure_experiment_json'][1]=json.dumps(p)
        elif fault.startswith('command_'):
            p=json.loads(f['vehicle/control_client_events_json'][0]);fb=p['events'][0]['source']['feedback']
            if fault=='command_parent':fb['indication_request']['experiment_sha256']='0'*64
            elif fault=='command_source_time':fb['input_physics_time_s']=80.01
            else:fb['feedback_deadline_physics_s']=81.2
            f['vehicle/control_client_events_json'][0]=json.dumps(p)
        elif fault.startswith('native_') or fault in ('not_fixed','wrong_frame'):
            p=json.loads(f['vehicle/command_trace_events_json'][0])
            if fault=='native_deadline':p['events'][-1]['deadline_physics_s']=81.2
            elif fault=='native_stage':p['events'].pop()
            elif fault=='not_fixed':p['events'][-1]['in_fixed_step']=False
            else:p['events'][-1]['unity_frame_count']+=1
            f['vehicle/command_trace_events_json'][0]=json.dumps(p)
        else:
            p=json.loads(f['vehicle/ego_applied_indication_json'][2])
            if fault=='wrong_first_seq':p['events'][0]['event_seq']=2
            elif fault=='history_gap':p['dropped_before_seq']=1
            else:p['events'].append(dict(p['events'][0],event_seq=2,physics_time_s=80.5))
            f['vehicle/ego_applied_indication_json'][2]=json.dumps(p)
        assert audit(f,route)['status']=='NOT_MET'


@pytest.mark.parametrize('writer',['camera','interframe'])
def test_actual_common_queue_keeps_original_candidate_source_and_controls(registered,writer):
    import queue
    from bridge.client import UnityBridgeClient
    route,_,_=registered;rt,o,raw,_,_=inactive(route)
    feedback=dict(deepcopy(o._camera_lane_snapshot),indication_request=rt.indication_request(o,raw))
    client=UnityBridgeClient.__new__(UnityBridgeClient);client._control_queue=queue.Queue(1);client._control_dropped=0
    client.set_control_command(.125,.2,.05,trace_context=dict(writer=writer,feedback=feedback),feedback_deadline_physics_s=80.2)
    sent=client._control_queue.get_nowait()
    assert sent['indication_target_lane']==2 and sent['indication_side']==1
    assert (sent['steering'],sent['throttle'],sent['brake'])==(.125,.2,.05)
    assert sent['feedback_deadline_physics_s']==80.2 and sent['trace_session'] and sent['trace_seq']>0
    assert 'activation' not in sent


def test_initial_child_never_replaces_independent_departure_clearance_or_recovery(registered):
    route,_,_=registered;rt,o,raw,obs,p=inactive(route,156.)
    p['new_departure_allowed']=True;raw['responseDepartureExperimentJson']=json.dumps(p)
    # Independent full-horizon clearance alone cannot bypass the unexercised child.
    raw['trafficActorStationM'][1]=1500.
    admitted=rt.admission(o,obs,{},raw,None,{},True)
    assert not admitted.permitted and admitted.mandatory_target_lane is None
    assert not rt.departure_experiment.last['experiment_permission']
    assert rt.qualification is None
    # Existing execution/recovery owners retain their original priority.
    for state in ('changing','abort'):
        o._lane_change_decision.state=state
        assert rt.admission(o,obs,{},raw,None,{},True)==obs


def test_actual_cancellation_is_one_shot_and_cannot_start_another_episode(registered):
    route,_,_=registered;rt,o,raw,_,_=inactive(route);rt.indication_request(o,raw)
    rt,o,raw,_,_,e=acknowledged(route,81.);rt.indication_request(o,raw)
    p=json.loads(raw['egoAppliedIndicationJson'])
    cancel=transition(2,80.8,-1,command_seq=125,deadline=81.)
    p.update(target_lane=-1,side=0,episode_start_physics_s=-1,state_change_physics_s=80.8,
        last_event_seq=2,events=[e,cancel])
    raw['egoAppliedIndicationJson']=json.dumps(p)
    assert rt.indication_request(o,raw)['target_lane']==-1 and rt.activation_experiment.ended
    assert rt.indication_request(o,None)['target_lane']==-1


def test_all_24_actors_remain_in_the_uncertainty_source(registered):
    from dataclasses import replace
    route,_,_=registered;rt,o,raw,_,_=inactive(route)
    parent=deepcopy(rt.departure_experiment.value)
    lanes=[i//8 for i in range(24)];lanes[20]=2
    parent.update(actor_lanes=lanes,actor_speed_upper_mps=[parent['actor_speed_upper_mps'][0]]*24)
    domain=replace(rt.domain,responder_id='traffic/20',base_preferences=tuple(('traffic/'+str(i),9.) for i in range(24)))
    raw['trafficActorStationM']=[100.+80*i for i in range(24)];raw['trafficActorStationM'][20]=1030.
    raw['trafficActorSpeedMps']=[9.]*24;raw['trafficActorReaction']=[1.]*24
    p=json.loads(raw['responseDepartureExperimentJson']);p['actor_speed_upper_mps']=parent['actor_speed_upper_mps']
    raw['responseDepartureExperimentJson']=json.dumps(p)
    proof=source_proof(raw,o._camera_lane_snapshot,rt.activation_experiment.value,rt.activation_experiment.sha256,
        parent,rt.departure_experiment.sha256,domain)
    assert len(proof['observation']['actors'])==24 and proof['responder_id']=='traffic/20'
    assert proof['relative_station_interval_m'][0]>0
    raw['trafficActorSpeedMps'][0]=20.
    with pytest.raises(ValueError):source_proof(raw,o._camera_lane_snapshot,rt.activation_experiment.value,
        rt.activation_experiment.sha256,parent,rt.departure_experiment.sha256,domain)


def complete_packet():
    """Synthetic full-grid packet; no measured drive/qualification credit."""
    from tests.test_response_validation import packet
    from behavior.lane_change import PREDICT_DT_S
    p=packet()
    for branch in p['forecasts'].values():
        first=deepcopy(branch['trace'][0]);trace=[]
        for i in range(241):
            point=deepcopy(first);t=i*PREDICT_DT_S;point['time_s']=t
            point['station_m']=first['station_m']+first['speed_mps']*t
            for a,original in zip(point['actors'],first['actors']):a['station_m']=original['station_m']+original['speed_mps']*t
            trace.append(point)
        branch['trace']=trace
    return p


@pytest.mark.parametrize('fault',[None,'child','receipt','before_application','program','authority'])
def test_prediction_projection_requires_the_verified_actual_first_episode(registered,tmp_path,fault):
    from tools.response_prediction_validation import project_truth_branch
    from tests.test_response_validation import packet
    route,_,_=registered;path=audit_recording(tmp_path,route)
    with h5py.File(path,'r') as f:verified=audit(f,route)
    assert verified['status']=='PASS',verified['failures']
    rt=route.coordination_runtime;p=complete_packet();p.update(source_time_s=81.,
        response_departure_experiment_sha256=rt.departure_experiment.sha256,response_departure_selected=False,
        response_signal_policy='keep_signal_program',response_signal_program=json.loads(json.dumps(asdict(rt.activation_experiment.keep_program(rt.departure_experiment)))),
        response_activation_experiment_sha256=rt.activation_experiment.sha256,response_activation=deepcopy(verified['receipt']))
    for b in p['forecasts'].values():b['source_time_s']=81.
    expected=deepcopy(p['response_signal_program'])
    if fault=='child':p['response_activation_experiment_sha256']='0'*64
    elif fault=='receipt':p['response_activation']['first_applied_event']['trace_seq']+=1
    elif fault=='before_application':p['source_time_s']=80.
    elif fault=='program':p['response_signal_program']['events'][0][0]=60.
    elif fault=='authority':p['command_authority']=True
    kwargs=dict(expected_departure_sha256=rt.departure_experiment.sha256,expected_program=expected,
        departure_selected_only=False,expected_activation_sha256=rt.activation_experiment.sha256,
        expected_activation_receipt=verified['receipt'])
    if fault is None:
        result=project_truth_branch(p,'open','accepted_command',**kwargs)
        assert result['state']=='shadow' and result['graded_truth_branch']=='open'
        assert set(p['forecasts'])=={'open','hold','close'} and result['command_authority'] is False
    else:
        with pytest.raises(ValueError):project_truth_branch(p,'open','accepted_command',**kwargs)


from tests.test_exit_coordination_runtime import scene as legacy_scene


def test_actual_role_activation_flows_into_real_full_three_branch_forecast(registered,legacy_scene):
    from dataclasses import replace
    from av_stack.response_prediction import calculate_response_snapshot
    from behavior.coordinated_prediction import FirstControl
    from tests import test_exit_coordination_runtime as legacy
    old,owner,_,gov,obs,_,_=legacy.inputs(legacy_scene)
    try:
        route,_,_=registered;rt=route.coordination_runtime
        owner._exit_route_runtime=route;owner.config=route.config;owner.safety_config=route.config['safety']
        for i in range(10):rt.note_command(79.5+.05*i,dict(throttle=.02,brake=0.))
        for when,active in ((80.,False),(80.08,True)):
            previous=rt.response_history.last
            if active:_,source,raw,_,_,_=acknowledged(route,when)
            else:_,source,raw,_,_=inactive(route,when)
            rt.response_history.last=previous
            owner._camera_lane_snapshot.update(source._camera_lane_snapshot,state=dict(time_s=when))
            owner._camera_lane_snapshot['mean'][0]=1000.+9*(when-80.)
            owner._lane_model.lane_change_permitted=True;owner._lane_model.target_lane_index=1
            raw['trafficActorStationM']=[2100.+9*(when-80.),1030.+9*(when-80.),100.+9*(when-80.)]
            request=rt.indication_request(owner,raw)
            assert request['target_lane']==2
            assert route.speed_constraint(owner,raw,9.,9.)['reason']=='response_model_observation_only'
        obs=replace(obs,t=80.08,station_m=1000.72,speed_mps=9.,free_flow_speed_mps=9.)
        decision=SimpleNamespace(state='keep',reason='keep')
        job=rt.snapshot(owner,obs,decision,gov,raw,FirstControl(9.,0.,'FREE_FLOW',0.,False))
        assert job is not None,rt.last
        assert job['response_activation']==rt.activation_experiment.receipt
        assert job['response_signal_program'].events[0]==(80.04,2)
        result=calculate_response_snapshot(job)
        assert result['response_activation']==job['response_activation']
        assert result['response_activation_experiment_sha256']==rt.activation_experiment.sha256
        assert result['response_signal_program']['events'][0]==(80.04,2)
        assert result['command_authority'] is False and result['qualified_for_admission'] is False
        assert set(result['forecasts'])=={'open','hold','close'}
        assert all(len(v['trace'])==241 and v['trace'][-1]['time_s']==12. for v in result['forecasts'].values())
    finally:old.close()


def test_public_prediction_analyzer_consumes_actual_role_audit_before_reading_futures(registered,tmp_path,monkeypatch):
    import yaml
    from tools import response_prediction_validation as validation
    from tools.response_prediction_validation import analyze
    from tests.test_response_validation import packet
    route,_,_=registered;rt=route.coordination_runtime;recording=audit_recording(tmp_path,route)
    track_source=Path(route.track_path).read_text()
    world=yaml.safe_load(track_source)
    assert [a.get('gap_response_mode','off') for a in world['traffic_actors']]==['off','open','off']
    cfg=deepcopy(route.config);cfg['track']=dict(connected_source_yaml=track_source)
    with h5py.File(recording,'r+') as f:
        f['meta/runtime_config_json']=[json.dumps(cfg)]
        f['vehicle/traffic_driver_response_audit_json']=[json.dumps(dict(modes=[0,1,0],actorIds=[0,1,2]))]*3
    case=dict(schema='driver_response_validation_case_v1',partition='development',id=rt.departure_experiment.value['case_id'],
        truth_branch='open',signal_origin='accepted_command',track_sha256=route.track_sha256,
        domain_sha256=rt.settings['domain_sha256'],departure_experiment_sha256=rt.departure_experiment.sha256,
        activation_experiment_sha256=rt.activation_experiment.sha256,
        source_selection='current_applied_indication_or_evolving_response_episode')
    case_path=tmp_path/'case.json';case_path.write_text(json.dumps(case))
    def forecasts(raw,output,*,project_prediction,purpose_withdrawal_sha256):
        assert not Path(output).exists(), 'Original forecast grader requires a new output directory'
        # This narrow API wiring test supplies no measured forecast/drive credit.
        p=complete_packet();p.update(source_time_s=81.,response_departure_experiment_sha256=rt.departure_experiment.sha256,
            response_departure_selected=False,response_signal_policy='keep_signal_program',
            response_signal_program=json.loads(json.dumps(asdict(rt.activation_experiment.keep_program(rt.departure_experiment)))),
            response_activation_experiment_sha256=rt.activation_experiment.sha256,response_activation=deepcopy(rt.activation_experiment.receipt))
        for b in p['forecasts'].values():b['source_time_s']=81.
        assert project_prediction(p)['state']=='shadow'
        out=Path(output);out.mkdir(parents=True,exist_ok=True);(out/'errors.json').write_text('[]')
        return dict(first_command_absolute_error=dict(count=0),source_sha256=hashlib.sha256(Path(raw).read_bytes()).hexdigest())
    monkeypatch.setattr(validation,'analyze_executed',forecasts)
    result=analyze(recording,tmp_path/'analysis',case_path,case_sha256=hashlib.sha256(case_path.read_bytes()).hexdigest())
    assert result['initial_role_activation']['status']=='PASS'
    assert result['status']=='NOT_MET' and result['scored_future_points']==0
    assert result['qualified_for_admission'] is False


@pytest.mark.parametrize('fault',[None,'changed_startup_settings','changed_raw_source'])
def test_source_sign_clock_lint_uses_original_recording_and_preserves_scope(registered,tmp_path,fault):
    from tools.debug_visualizer.backend.invariant_lint import check_response_activation_source
    route,_,_=registered;path=audit_recording(tmp_path,route)
    cfg=deepcopy(route.config)
    with h5py.File(path,'r+') as f:
        f['meta/runtime_config_json']=[json.dumps(cfg)]
        if fault=='changed_startup_settings':
            cfg['behavior']['route_intent']['response_prediction']['activation_experiment_sha256']='0'*64
        f['meta/source_config_json']=[json.dumps(cfg)]
        if fault=='changed_raw_source':f['vehicle/traffic_actor_station_m'][1,1]+=10.
        result=check_response_activation_source(f)
        assert result['severity']==('PASS' if fault is None else 'FAIL'),result
        if fault is None:assert result['value']['authority'] is False


@pytest.mark.parametrize('fault',[None,'active','moving','after_window_start','after_first_command','foreign_field'])
def test_only_exact_inactive_native_default_can_be_startup(registered,tmp_path,fault):
    route,_,_=registered;path=audit_recording(tmp_path,route)
    with h5py.File(path,'r+') as f:
        for name in list(f['vehicle'].keys()):
            data=f['vehicle/'+name][:]
            if len(data)==3:
                del f['vehicle/'+name]
                f.create_dataset('vehicle/'+name,data=np.concatenate((data[:1],data),axis=0))
        index=1 if fault=='after_first_command' else 0
        t=65. if fault=='after_window_start' else 20. if fault=='after_first_command' else 1.
        clock=json.loads(f['vehicle/physics_clock_json'][index]);clock.update(physics_time_s=t,unity_frame_count=int(t*50))
        f['vehicle/physics_clock_json'][index]=json.dumps(clock)
        packet=dict(schema='native_applied_indication_v1',origin='accepted_command',trace_session='',reason='',
            physics_time_s=t,unity_frame_count=int(t*50),state_change_physics_s=0.,episode_start_physics_s=-1.,
            feedback_deadline_physics_s=-1.,target_lane=-1,side=0,accepted=False,source_fresh=False,
            trace_seq=0,last_event_seq=0,dropped_before_seq=0,events=[])
        if fault=='active':packet.update(target_lane=2,side=1,episode_start_physics_s=t,state_change_physics_s=t)
        if fault=='foreign_field':packet['claimed_authority']=True
        f['vehicle/ego_applied_indication_json'][index]=json.dumps(packet)
        f['vehicle/speed'][index]=6. if fault=='moving' else 0.
    with h5py.File(path,'r') as f:result=audit(f,route)
    assert result['status']==('PASS' if fault is None else 'NOT_MET'),result
    if fault is None:
        assert result['inactive_startup_rows']==[0]
        assert result['authority'] is False
        assert result['receipt']['first_applied_event']['trace_seq']==123


def test_ambiguous_new_source_waits_without_cancelling_an_inflight_candidate(registered):
    route,_,_=registered;rt,o,raw,_,_=inactive(route,80.,30.)
    first=rt.indication_request(o,raw);original=deepcopy(first['activation']['source'])
    rt,o,raw,_,_=inactive(route,80.02,1.)
    pending=rt.indication_request(o,raw)
    assert pending['target_lane']==-1 and pending['side']==0
    assert pending['hold_applied_indication'] is True and pending['activation']['state']=='awaiting_application'
    assert pending['activation']['original_source_sha256']==digest(original)
    assert pending['activation']['original_deadline_physics_s']==original['feedback_deadline_physics_s']
    assert rt.activation_experiment.receipt is None and not rt.activation_experiment.activated
    assert rt.activation_experiment.candidates[0]==original
    assert command_fields(pending,o._camera_lane_snapshot,80.22)['indication_hold_applied'] is True
    from bridge.server import ControlCommand
    payload=command_fields(pending,o._camera_lane_snapshot,80.22)
    transport=ControlCommand(steering=0.,throttle=0.,brake=0.,**payload)
    assert transport.model_dump()['indication_hold_applied'] is True
    assert transport.indication_target_lane==-1 and transport.indication_side==0
    with pytest.raises(ValueError):rt.activation_experiment.keep_program(rt.departure_experiment)
    rt,o,raw,_,_,event=acknowledged(route,80.1,applied_time=80.04,deadline=80.2)
    applied=rt.indication_request(o,raw)
    assert applied['target_lane']==2 and applied['activation']['state']=='applied'
    assert 'hold_applied_indication' not in applied
    assert rt.activation_experiment.receipt['first_applied_event']==event


@pytest.mark.parametrize('fault',['failed','ended','parent_cancel'])
def test_pending_hold_never_overrides_a_terminal_owner_or_explicit_cancellation(registered,fault):
    route,_,_=registered;rt,o,raw,_,_=inactive(route,80.,30.)
    rt.indication_request(o,raw)
    rt,o,raw,_,_=inactive(route,80.02,1.)
    if fault=='failed':rt.activation_experiment.failed='invalid_original_receipt'
    elif fault=='ended':rt.activation_experiment.ended=True
    else:rt.departure_experiment.value['signal_end_time_s']=80.01
    request=rt.indication_request(o,raw)
    assert request['target_lane']==-1 and not request.get('hold_applied_indication',False)
    assert 'indication_hold_applied' not in command_fields(request,o._camera_lane_snapshot,80.22)


@pytest.mark.parametrize('fault',['target','owner','manifest','source','deadline','flag','activation_type'])
def test_pending_transport_cannot_be_repurposed_into_a_new_signal_or_unbound_hold(registered,fault):
    route,_,_=registered;rt,o,raw,_,_=inactive(route,80.,30.)
    rt.indication_request(o,raw);rt,o,raw,_,_=inactive(route,80.02,1.)
    request=rt.indication_request(o,raw)
    if fault=='target':request.update(target_lane=2,side=1)
    elif fault=='owner':request['experiment_owner']='unregistered'
    elif fault=='manifest':request['activation']['manifest_sha256']='invalid'
    elif fault=='source':request['activation']['original_source_sha256']='invalid'
    elif fault=='deadline':request['activation']['original_deadline_physics_s']=float('nan')
    elif fault=='flag':request['hold_applied_indication']=1
    else:request['activation']=[]
    with pytest.raises(ValueError):command_fields(request,o._camera_lane_snapshot,80.22)
