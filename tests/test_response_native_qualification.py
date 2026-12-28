"""Synthetic receipt fixtures exercise gates; they confer no driving credit."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import queue
from types import SimpleNamespace

import h5py
import pytest

from behavior.coordination_evidence import digest
from behavior.response_evidence import verify_qualification,load_qualification
from behavior.response_native_qualification import NativeQualification,command_fields,OPERATING_CONTRACT
from control.acc_controller import ACCParams
from response_prediction_contract import config,load_domain
from tests.test_response_holdout_registration import registered


@pytest.fixture
def qualified(registered):
    path,r,cfg,_=registered
    from av_stack.departure_experiment import idm_speed_ceiling
    settings=cfg['behavior']['route_intent']['response_prediction'];domain,lanes=load_domain(settings)
    probe=Path(r['native_operating_probe']['path']).read_text();step=json.loads(probe)['physics_step_s']
    identity=r['production_model_identity'];idm=ACCParams.from_config(cfg['acc'])
    scope=dict(schema='native_response_qualification_scope_v1',operating_contract=OPERATING_CONTRACT,
        native_tree=r['native_tree'],domain_sha256=settings['domain_sha256'],
        model_config_sha256=identity['config_sha256'],model_sources_sha256=digest(identity['source_sha256']),
        physics_step_s=step,maximum_source_gap_s=domain.maximum_source_gap_s,minimum_own_speed_mps=6.,
        maximum_own_speed_mps=domain.maximum_own_speed_mps,maximum_actor_speed_mps=domain.maximum_actor_speed_mps,
        own_body_length_m=5.,actor_body_length_m=5.,body_width_m=2.5,own_station_error_m=.1,actor_station_error_m=1.,
        actor_lanes=list(lanes),actor_idm_max_accel_mps2=[idm.max_accel_mps2]*len(lanes),
        actor_speed_upper_mps=[idm_speed_ceiling(base,domain.bounds.delta_mps,idm.max_accel_mps2,step) for _,base in domain.base_preferences],
        idm_comfortable_decel_mps2=idm.comfortable_decel_mps2,idm_min_gap_m=idm.min_gap_m,idm_time_headway_s=idm.time_headway_s)
    cells=[]
    for c in r['cells']:
        roles=['executed_keep'] if c['family']=='keep' else ['executed_commit','executed_continuation'] if c['family']=='departure' else ['executed_recovery']
        row={k:deepcopy(c[k]) for k in ('id','regime','truth_branch','initial_relative_role','family','producer_model_identity','model_configuration')}
        row.update(status='PASS',physical_source_pass=True,envelope_violations=0,scored_future_points=100,maximum_horizon_s=12.,
            signal_origin='accepted_command',scored_roles=roles,recording_sha256=digest(c['id']),assessment_sha256=digest('assessment'+c['id']),
            prospective_case_sha256=c['validation_case']['sha256'])
        for name in ('acquisition_receipt_sha256','physical_assessment_sha256','source_assessment_sha256','mechanism_assessment_sha256','errors_sha256'):
            row[name]=digest(name+c['id'])
        cells.append(row)
    text=path.read_text()
    p=dict(schema_version='driver_response_holdout_qualification_v2',status='PASS',partition='independent_holdout',
        driving_release_complete=False,model_identity=identity,domain_sha256=settings['domain_sha256'],
        response_domain=json.loads(json.dumps(asdict(domain))),policy=r['policy'],prospective_policy_sha256=r['prospective_policy_sha256'],
        cells=cells,prospective_cell_ids=[c['id'] for c in cells],development_recording_sha256=r['development_recording_sha256'],
        registration_json=text,registration_sha256=hashlib.sha256(text.encode()).hexdigest(),
        native_operating_probe_json=probe,native_scope=scope)
    return p,cfg,domain,lanes


def verify(fixture):
    p,cfg,domain,lanes=fixture;raw=json.dumps(p).encode()
    envelope=verify_qualification(raw,cfg,domain)
    return NativeQualification.from_verified_receipt(raw,envelope,domain,lanes),envelope


def native_packet(gate,time_s=10.,frame=300):
    s=gate.scope
    return dict(schema='native_response_qualification_v1',qualification_sha256=gate.receipt_sha256,
        native_tree=s['native_tree'],domain_sha256=s['domain_sha256'],model_config_sha256=s['model_config_sha256'],
        model_sources_sha256=s['model_sources_sha256'],physics_time_s=time_s,unity_frame_count=frame,
        native_samples=2,violations=0,bounds_valid=True,source_supported=True,root_reporting_chart=True,
        actor_speed_upper_mps=s['actor_speed_upper_mps'],operating_contract=OPERATING_CONTRACT)


def test_verified_scope_matches_current_native_receipt_and_preserves_original_envelope(qualified):
    gate,envelope=verify(qualified);p,cfg,domain,lanes=qualified
    assert envelope.identity==p['model_identity'] and envelope.maximum_speed_mps==13.
    packet=native_packet(gate)
    assert gate.check_current(dict(responseQualificationJson=json.dumps(packet)),frame=300,time_s=10.)==packet


def test_all_registered_extra_drives_must_pass_and_cannot_replace_required_keys(qualified,registered):
    p,cfg,domain,_=qualified;_,r,_,save=registered
    for original in list(r['cells']):
        if original['family']!='keep':continue
        extra=deepcopy(original);extra['id']+='-coupled'
        case=json.loads(Path(original['validation_case']['path']).read_text());case['id']=extra['id']
        permission=json.loads(Path(original['permissions']['signal']['path']).read_text());permission['case_id']=extra['id']
        ref=save(extra['id']+'-permission.json',permission);extra['permissions']['signal']=ref
        case['signal_experiment_sha256']=ref['sha256'];extra['validation_case']=save(extra['id']+'-case.json',case)
        extra['model_configuration']['response_signal_experiment_sha256']=ref['sha256']
        extra['producer_model_identity']['config_sha256']=digest(extra['model_configuration']);r['cells'].append(extra)
        row=deepcopy(next(c for c in p['cells'] if c['id']==original['id']))
        for key in ('id','model_configuration','producer_model_identity'):row[key]=deepcopy(extra[key])
        row['prospective_case_sha256']=extra['validation_case']['sha256'];row['recording_sha256']=digest(extra['id'])
        p['cells'].append(row);p['prospective_cell_ids'].append(extra['id'])
    p['registration_json']=json.dumps(r);p['registration_sha256']=hashlib.sha256(p['registration_json'].encode()).hexdigest()
    assert len(p['cells'])==48 and verify(qualified)[0]
    p['cells'][-1]['envelope_violations']=1
    with pytest.raises(ValueError):verify_qualification(json.dumps(p).encode(),cfg,domain)
    p['cells'][-1]['envelope_violations']=0
    p['cells']=[c for c in p['cells'] if c['id']!='independent-0']
    with pytest.raises(ValueError):verify_qualification(json.dumps(p).encode(),cfg,domain)


def test_legacy_analysis_receipt_cannot_acquire_native_driving_authority(qualified):
    from tests.test_response_integration import receipt
    _,cfg,domain,lanes=qualified
    legacy=receipt(cfg);raw=json.dumps(legacy).encode();envelope=verify_qualification(raw,cfg,domain)
    with pytest.raises(ValueError,match='native'):
        NativeQualification.from_verified_receipt(raw,envelope,domain,lanes)


@pytest.mark.parametrize('fault',['registration_hash','registration_partition','source_pin','model_identity','missing_cell',
    'extra_unregistered','development','case_sha','actual_producer','actual_configuration','horizon','evidence_hash',
    'native_probe','native_tree','native_step','native_limit','actor_limit','actor_registry','idm_trait','idm_accel',
    'body','policy','error','partial_phase'])
def test_runtime_reader_rejects_incomplete_foreign_or_relaxed_qualification(qualified,fault):
    p,cfg,domain,_=qualified
    if fault.startswith('registration_') or fault=='source_pin':
        r=json.loads(p['registration_json'])
        if fault=='registration_hash':p['registration_sha256']='0'*64
        else:
            if fault=='registration_partition':r['partition']='development'
            else:r['source_sha256'][next(iter(r['source_sha256']))]='0'*64
            p['registration_json']=json.dumps(r);p['registration_sha256']=hashlib.sha256(p['registration_json'].encode()).hexdigest()
    elif fault=='model_identity':p['model_identity']=dict(p['model_identity'],config_sha256='0'*64)
    elif fault=='missing_cell':p['cells'].pop()
    elif fault=='extra_unregistered':p['cells'].append(dict(p['cells'][0],id='not-registered'))
    elif fault=='development':p['development_recording_sha256']=[p['cells'][0]['recording_sha256']]
    elif fault=='case_sha':p['cells'][0]['prospective_case_sha256']='0'*64
    elif fault=='actual_producer':p['cells'][0]['producer_model_identity']=dict(p['model_identity'],config_sha256='0'*64)
    elif fault=='actual_configuration':p['cells'][0]['model_configuration']['control']['foreign_parameter']=1
    elif fault=='horizon':p['cells'][0]['maximum_horizon_s']=11.95
    elif fault=='evidence_hash':p['cells'][0].pop('acquisition_receipt_sha256')
    elif fault=='native_probe':p['native_operating_probe_json']+=' '
    elif fault=='native_tree':p['native_scope']['native_tree']='f'*40
    elif fault=='native_step':p['native_scope']['physics_step_s']=.02
    elif fault=='native_limit':p['native_scope']['maximum_own_speed_mps']=10.
    elif fault=='actor_limit':p['native_scope']['actor_speed_upper_mps'][0]+=.001
    elif fault=='actor_registry':p['native_scope']['actor_lanes'].append(2)
    elif fault=='idm_trait':p['native_scope']['idm_time_headway_s']=2.
    elif fault=='idm_accel':p['native_scope']['actor_idm_max_accel_mps2'][0]=3.
    elif fault=='body':p['native_scope']['body_width_m']=3.
    elif fault=='policy':p['policy']=dict(p['policy'],actor_speed_mps=.3)
    elif fault=='error':p['cells'][0]['envelope_violations']=1
    else:p['cells'][0]['scored_roles']=[]
    with pytest.raises(ValueError):verify_qualification(json.dumps(p).encode(),cfg,domain)


@pytest.mark.parametrize('fault',['hash','tree','domain','config','sources','time','frame','bool_frame','samples','violations',
    'bounds','source','root','actor_bounds','missing'])
def test_new_admission_requires_exact_current_native_source(qualified,fault):
    gate,_=verify(qualified);p=native_packet(gate)
    if fault=='missing':raw={}
    else:
        fields={'hash':'qualification_sha256','tree':'native_tree','domain':'domain_sha256','config':'model_config_sha256',
            'sources':'model_sources_sha256','time':'physics_time_s','frame':'unity_frame_count','bool_frame':'unity_frame_count',
            'samples':'native_samples','violations':'violations','bounds':'bounds_valid','source':'source_supported',
            'root':'root_reporting_chart','actor_bounds':'actor_speed_upper_mps'}
        p[fields[fault]]={'hash':'0'*64,'tree':'0'*40,'domain':'0'*64,'config':'0'*64,'sources':'0'*64,'time':9.98,
            'frame':299,'bool_frame':True,'samples':0,'violations':1,'bounds':False,'source':False,'root':False,
            'actor_bounds':[15.1]}[fault]
        raw=dict(responseQualificationJson=json.dumps(p))
    with pytest.raises((ValueError,json.JSONDecodeError)):gate.check_current(raw,frame=300,time_s=10.)


@pytest.mark.parametrize('fault',['missing_hash','bad_hash','missing_path'])
def test_enabled_configuration_requires_explicit_receipt_path_and_hash(qualified,fault):
    p,cfg,_,_=qualified;s=dict(cfg['behavior']['route_intent']['response_prediction'],mode='enabled',qualification_path='/qualified.json',qualification_sha256='a'*64)
    s.pop('qualification_sha256' if fault=='missing_hash' else 'qualification_path' if fault=='missing_path' else 'no-key',None)
    if fault=='bad_hash':s['qualification_sha256']='invalid'
    with pytest.raises(ValueError):config(s)


def test_receipt_file_hash_is_checked_before_any_model_receipt_is_accepted(qualified,tmp_path):
    p,cfg,domain,_=qualified;file=tmp_path/'receipt.json';file.write_text(json.dumps(p))
    s=cfg['behavior']['route_intent']['response_prediction'];s.update(qualification_path=str(file),qualification_sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    assert load_qualification(file,cfg,domain).maximum_speed_mps==13.
    file.write_text(file.read_text()+' ')
    with pytest.raises(ValueError,match='hash'):load_qualification(file,cfg,domain)


def test_common_command_queue_carries_exact_qualification_and_path_epoch(qualified):
    from av_stack.lane_change_reference import LaneChangePath
    from bridge.client import UnityBridgeClient
    gate,_=verify(qualified)
    path=LaneChangePath.minimum_jerk(300.,0.,3.6,50.,1,2,design_speed_mps=9.,t0=10.)
    feedback=gate.command_context(path)
    client=UnityBridgeClient.__new__(UnityBridgeClient);client._control_queue=queue.Queue(maxsize=1);client._control_dropped=0
    client.set_control_command(.1,.2,0.,target_lane_index=2,feedback_deadline_physics_s=10.2,trace_context=dict(writer='camera',feedback=feedback))
    command=client._control_queue.get_nowait()
    assert command['response_qualification_sha256']==gate.receipt_sha256
    assert command['response_path_epoch']==feedback['response_path_epoch'] and command['response_path_epoch']
    assert gate.command_context(None)['response_path_epoch']==''
    from dataclasses import replace
    assert gate.command_context(replace(path,length_m=path.length_m+1.))['response_path_epoch']!=feedback['response_path_epoch']
    assert command_fields({})=={}
    for broken in [dict(response_qualification_sha256='a'*64),dict(response_path_epoch='path'),dict(feedback,response_qualification_sha256='invalid')]:
        with pytest.raises(ValueError):command_fields(broken)


@pytest.mark.parametrize('writer',['camera','interframe'])
def test_both_actual_trace_writers_share_the_same_path_and_receipt(qualified,writer):
    from av_stack.orchestrator import AVStack
    from av_stack.lane_change_reference import LaneChangePath
    gate,_=verify(qualified)
    path=LaneChangePath.minimum_jerk(300.,0.,3.6,50.,1,2,design_speed_mps=9.,t0=10.)
    response=SimpleNamespace(native_qualification=gate)
    route=SimpleNamespace(coordination_runtime=response,command_context=lambda:dict(command_road_id='main',connection_id='exit',track_sha256='b'*64))
    owner=SimpleNamespace(_camera_lane_snapshot={},_lane_model=None,_lane_change_path=path,_exit_route_runtime=route,
        bridge=SimpleNamespace(require_new_camera_prefetch_frames=False),config={})
    context=AVStack._camera_lane_trace_context(owner,writer,{})
    assert {k:context['feedback'][k] for k in gate.command_context(path)}==gate.command_context(path)


def test_native_receipt_round_trips_real_async_recorder_without_changing_legacy_channels(qualified,tmp_path):
    from data.formats.data_format import RecordingFrame,ControlCommand
    from data.recorder import DataRecorder
    from tests.test_recorder_lane_change_fields import _vs
    gate,_=verify(qualified);rec=DataRecorder(str(tmp_path),recording_name='native-qualification-contract');rows=[]
    for i in range(3):
        row=json.dumps(native_packet(gate,time_s=10.+i*.02,frame=300+i));rows.append(row)
        state=_vs(float(i));state.response_qualification_json=row
        rec.record_frame(RecordingFrame(timestamp=float(i),frame_id=i,vehicle_state=state,
            control_command=ControlCommand(timestamp=float(i),steering=0.,throttle=.1,brake=0.)))
    rec.close()
    with h5py.File(rec.output_file,'r') as f:
        assert f['vehicle/response_qualification_json'].asstr()[:].tolist()==rows
        assert f['vehicle/response_departure_experiment_json'].asstr()[:].tolist()==['']*3
        assert f['control/throttle'][:].tolist()==pytest.approx([.1]*3)
