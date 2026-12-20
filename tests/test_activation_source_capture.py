"""Original-input capture and independent earliest-source replay contracts."""
from copy import deepcopy
from dataclasses import asdict
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from av_stack.activation_experiment import RAW_FIELDS,source_proof
from av_stack.departure_experiment import digest
from av_stack.orchestrator import AVStack
from tools.response_activation_validation import assess_earliest_activation
from tools.response_prediction_validation import project_truth_branch
from tests.test_activation_experiment import (
    registered,parent_registered,departure_scene,prepared_scene,inactive,acknowledged,
    audit_recording,audit,complete_packet,
)


def captured_recording(tmp_path,route):
    """Upgrade the synthetic legacy reader fixture to the actual common schema."""
    path=audit_recording(tmp_path,route)
    with h5py.File(path,'r+') as f:
        batch=json.loads(f['vehicle/control_client_events_json'][0]);event=batch['events'][0]
        fb=event['source']['feedback'];raw=fb['indication_request']['activation']['source']['source_input']
        fb.update(activation_native_input=deepcopy(raw),road_id='main',target_lane_index=1)
        event['source']['vehicle']=dict(unity_frame_count=raw['unityFrameCount'],physics_clock_json=raw['physicsClockJson'])
        f['vehicle/control_client_events_json'][0]=json.dumps(batch)
    return path


def earliest(path,route):
    rt=route.coordination_runtime
    with h5py.File(path,'r') as f:
        return assess_earliest_activation(f,rt.activation_experiment.value,rt.activation_experiment.sha256,
            rt.departure_experiment.value,rt.departure_experiment.sha256,rt.domain,root_road_id='main')


@pytest.mark.parametrize('writer',['camera','interframe'])
def test_both_actual_trace_writers_capture_independent_whitelisted_native_input(registered,writer):
    route,_,_=registered;rt,owner,raw,_,_=inactive(route)
    owner.config=route.config;owner._exit_route_runtime=route
    owner.bridge=SimpleNamespace(require_new_camera_prefetch_frames=False)
    raw['trafficActorGapResponseMode']=['poison-private-intent']*3
    raw['futureActorTrajectory']=[dict(speed_mps=0.)]
    original=deepcopy(raw)
    context=AVStack._camera_lane_trace_context(owner,writer,raw)
    feedback=context['feedback'];capture=feedback['activation_native_input']
    assert set(capture)==set(RAW_FIELDS)
    assert capture=={k:original[k] for k in RAW_FIELDS}
    assert capture==feedback['indication_request']['activation']['source']['source_input']
    assert context['vehicle']['unity_frame_count']==capture['unityFrameCount']
    assert context['vehicle']['physics_clock_json']==capture['physicsClockJson']
    assert raw==original and not rt.activation_experiment.activated
    raw['trafficActorStationM'][1]+=1000.
    assert capture['trafficActorStationM']==original['trafficActorStationM']
    assert feedback['indication_request']['activation']['source']['source_input']['trafficActorStationM']==original['trafficActorStationM']


def test_original_native_capture_supports_an_interframe_epoch_without_camera_row(registered,tmp_path):
    route,_,_=registered;path=captured_recording(tmp_path,route)
    with h5py.File(path,'r+') as f:
        for name in list(f['vehicle']):
            if name in ('control_client_events_json','command_trace_events_json'):continue
            key='vehicle/'+name;values=f[key][:];dtype=f[key].dtype;del f[key]
            f.create_dataset(key,data=np.delete(values,1,axis=0),dtype=dtype)
        report=audit(f,route)
    assert report['status']=='PASS',report['failures']
    assert report['source_capture_basis']=='independent_common_native_input_v1'
    report=earliest(path,route)
    assert report['status']=='PASS',report['failures']
    assert report['earliest_eligible_source']['source_time_s']==80.
    assert report['future_motion_used_for_selection'] is False


@pytest.mark.parametrize('fault',['capture_body','common_frame','common_clock','missing_capture'])
def test_independent_capture_cannot_be_replaced_by_self_reported_role_proof(registered,tmp_path,fault):
    route,_,_=registered;path=captured_recording(tmp_path,route)
    with h5py.File(path,'r+') as f:
        batch=json.loads(f['vehicle/control_client_events_json'][0]);source=batch['events'][0]['source'];fb=source['feedback']
        if fault=='capture_body':fb['activation_native_input']['trafficActorStationM'][1]+=10.
        elif fault=='common_frame':source['vehicle']['unity_frame_count']+=1
        elif fault=='common_clock':source['vehicle']['physics_clock_json']='{}'
        else:del fb['activation_native_input']
        f['vehicle/control_client_events_json'][0]=json.dumps(batch)
    report=earliest(path,route)
    assert report['status']=='NOT_MET' and report['failures']


def add_source(path,route,now,*,withhold=False,already_applied=False):
    rt=route.coordination_runtime
    with h5py.File(path,'r+') as f:
        batch=json.loads(f['vehicle/control_client_events_json'][0]);event=deepcopy(batch['events'][0])
        if already_applied:_,owner,raw,_,_,_=acknowledged(route,when=now,applied_time=80.04)
        else:_,owner,raw,_,_=inactive(route,now)
        fb=deepcopy(owner._camera_lane_snapshot);fb.update(road_id='main',target_lane_index=1,
            activation_native_input={k:deepcopy(raw[k]) for k in RAW_FIELDS})
        request=deepcopy(event['source']['feedback']['indication_request'])
        if already_applied:request['activation']=dict(state='applied',**deepcopy(rt.activation_experiment.receipt))
        else:
            proof=source_proof(raw,fb,rt.activation_experiment.value,rt.activation_experiment.sha256,
                rt.departure_experiment.value,rt.departure_experiment.sha256,rt.domain)
            request['activation']=dict(state='candidate',manifest_sha256=rt.activation_experiment.sha256,
                source_sha256=digest(proof),source=proof)
        if withhold:request.update(target_lane=-1,side=0,activation=dict(state='inactive'))
        fb['indication_request']=request;event.update(command_seq=122 if not already_applied else 124,event_seq=99)
        event['source']=dict(writer='interframe',feedback=fb,vehicle=dict(unity_frame_count=raw['unityFrameCount'],
            physics_clock_json=raw['physicsClockJson']))
        batch['events'].append(event);f['vehicle/control_client_events_json'][0]=json.dumps(batch)


@pytest.mark.parametrize('withhold',[False,True])
def test_earliest_published_source_is_replayed_independently_of_later_application(registered,tmp_path,withhold):
    route,_,_=registered;path=captured_recording(tmp_path,route)
    add_source(path,route,79.9,withhold=withhold)
    report=earliest(path,route)
    assert report['earliest_eligible_source']['source_time_s']==79.9
    assert report['first_application']['source']['time_s']==80.
    assert report['status']==('NOT_MET' if withhold else 'PASS'),report['failures']
    assert ('eligible_current_source_did_not_publish_its_immediate_registered_candidate' in report['failures'])==withhold


def test_actual_application_visible_to_second_publisher_at_same_epoch_is_not_a_new_candidate(registered,tmp_path):
    route,_,_=registered;path=captured_recording(tmp_path,route)
    add_source(path,route,80.04,already_applied=True)
    report=earliest(path,route)
    assert report['status']=='PASS',report['failures']
    assert len(report['already_applied_same_epoch_sources'])==1
    assert len(report['eligible_sources'])==1


def source_packet(route,when):
    rt=route.coordination_runtime;p=complete_packet();p.update(source_time_s=when,
        response_departure_experiment_sha256=rt.departure_experiment.sha256,response_departure_selected=False,
        response_signal_policy='keep_signal_program',
        response_signal_program=json.loads(json.dumps(asdict(rt.activation_experiment.keep_program(rt.departure_experiment)))),
        response_activation_experiment_sha256=rt.activation_experiment.sha256,
        response_activation=deepcopy(rt.activation_experiment.receipt))
    for b in p['forecasts'].values():b['source_time_s']=when
    kwargs=dict(expected_departure_sha256=rt.departure_experiment.sha256,expected_program=deepcopy(p['response_signal_program']),
        departure_selected_only=True,expected_activation_sha256=rt.activation_experiment.sha256,
        expected_activation_receipt=deepcopy(rt.activation_experiment.receipt),preselection_keep_end_s=285.)
    return p,kwargs


@pytest.mark.parametrize('when,eligible',[(81.,True),(272.95,True),(273.,False),(273.05,False),(285.,False)])
def test_preselection_keep_uses_prospective_full_horizon_before_earliest_departure_window(registered,tmp_path,when,eligible):
    route,_,_=registered;audit_recording(tmp_path,route);p,kwargs=source_packet(route,when);original=deepcopy(p)
    result=project_truth_branch(p,'open','accepted_command',**kwargs)
    assert (result['state']=='shadow')==eligible
    assert p==original and len(p['forecasts'])==3
    assert all(len(b['trace'])==241 for b in p['forecasts'].values())
    if eligible:assert result['registered_preselection_policy']=='full_original_horizon_before_earliest_departure_window'


@pytest.mark.parametrize('branch',['open','hold','close'])
@pytest.mark.parametrize('fault',['short_tail','interior_gap','wrong_spacing','nonfinite'])
def test_every_retained_branch_requires_original_12s_grid_even_if_not_the_truth_branch(registered,tmp_path,branch,fault):
    route,_,_=registered;audit_recording(tmp_path,route);p,kwargs=source_packet(route,81.)
    trace=p['forecasts'][branch]['trace']
    if fault=='short_tail':trace.pop()
    elif fault=='interior_gap':del trace[120]
    elif fault=='wrong_spacing':trace[120]['time_s']+=.001
    else:trace[120]['time_s']=float('nan')
    with pytest.raises(ValueError,match='complete original 12-second'):project_truth_branch(p,'open','accepted_command',**kwargs)


@pytest.mark.parametrize('writer',['camera','interframe'])
def test_independent_capture_survives_actual_activation_until_window_closes(registered,writer):
    route,_,_=registered;rt,owner,raw,_,_=inactive(route)
    rt.indication_request(owner,raw)
    rt,owner,raw,_,_,_=acknowledged(route,when=80.04,applied_time=80.04)
    assert rt.indication_request(owner,raw)['activation']['state']=='applied'
    assert rt.activation_experiment.activated
    owner.config=route.config;owner._exit_route_runtime=route
    owner.bridge=SimpleNamespace(require_new_camera_prefetch_frames=False)
    context=AVStack._camera_lane_trace_context(owner,writer,raw)
    assert context['feedback']['activation_native_input']=={k:raw[k] for k in RAW_FIELDS}
    assert context['feedback']['indication_request']['activation']['state']=='applied'


def test_same_epoch_capture_cannot_claim_a_different_actual_first_application(registered,tmp_path):
    route,_,_=registered;path=captured_recording(tmp_path,route)
    add_source(path,route,80.04,already_applied=True)
    with h5py.File(path,'r+') as f:
        batch=json.loads(f['vehicle/control_client_events_json'][0]);fb=batch['events'][-1]['source']['feedback']
        raw=fb['activation_native_input'];applied=json.loads(raw['egoAppliedIndicationJson'])
        applied['events'][0]['trace_seq']+=10;raw['egoAppliedIndicationJson']=json.dumps(applied)
        f['vehicle/control_client_events_json'][0]=json.dumps(batch)
    report=earliest(path,route)
    assert report['status']=='NOT_MET'
    assert 'same_epoch_actual_first_application_identity_differs' in report['failures']
