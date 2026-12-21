"""Real recorder / source-reader wiring; synthetic files earn no drive credit."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import pytest

from av_stack.config import load_config
from behavior.coordination_evidence import digest,file_sha,model_config,production_model_config,production_model_identity
from data.recorder import DataRecorder
from tools.response_design_inputs import assemble_case
from tools.response_holdout_registration import recorded_producer_configuration,verify_recording
from tests.test_response_design_inputs import physical_worlds


def recorded_case(tmp_path,physical_worlds,kind='ahead_departure',partition='development',*,native_observation_policy=None):
    _,worlds,domain,scope=physical_worlds
    common=load_config();common['behavior']['route_intent']=dict(response_prediction=dict(
        mode='shadow',domain_path=domain['path'],domain_sha256=domain['sha256']))
    checkpoint=tmp_path/'never-executed.pt';checkpoint.write_bytes(b'Synthetic test only')
    pins={};cell,cfg=assemble_case(tmp_path/'case','synthetic_producer','awake',kind,worlds[kind]['assets'],
        domain,scope,production_model_identity(common),production_model_config(common),'a'*40,pins,
        dict(path=str(checkpoint),sha256=file_sha(checkpoint)),6*1024**3)
    case_path=Path(cell['validation_case']['path']);case=json.loads(case_path.read_bytes());case['partition']=partition
    # This source/config fixture intentionally has no native receipt channel.
    # Keep its legacy reader contract explicit even though new live cases opt in.
    if native_observation_policy is None:case.pop('native_observation_policy',None)
    else:case['native_observation_policy']=native_observation_policy
    case_path.write_text(json.dumps(case));pins[str(case_path)]=file_sha(case_path);cell['validation_case']['sha256']=file_sha(case_path)
    rec=DataRecorder(str(tmp_path/'recordings'),recording_name='synthetic_producer')
    rec.write_runtime_config_snapshot(cfg,track=dict(connected_source_yaml=Path(cell['world']['path']).read_text()))
    raw=Path(rec.output_file);rec.close()
    with h5py.File(raw,'r+') as f:
        f.attrs['metadata']=json.dumps(dict(recording_provenance=dict(recorded_at_utc='2026-12-19T12:00:00Z',
            duration_target_s=350.,run_end_reason='duration')))
        clocks=f['vehicle/physics_clock_json'];clocks.resize((2,))
        clocks[:]=[json.dumps(dict(physics_time_s=t)) for t in (0.,350.)]
    plan=dict(schema='driver_response_selective_design_v1' if partition=='development' else 'driver_response_holdout_registration_v1',
        partition=partition,created_at='2026-12-19T11:00:00Z',cells=[cell],source_sha256=pins,domain=domain,
        development_recording_sha256=['0'*64],production_model_identity=cell['producer_model_identity'],_original_path='/synthetic/registration.json')
    from response_prediction_contract import load_domain
    parsed=load_domain(dict(domain_path=domain['path'],domain_sha256=domain['sha256']))[0]
    return raw,plan,cell,case,cfg,parsed,scope


@pytest.mark.parametrize('kind',['ahead_departure','off_no_request'])
def test_real_recorder_complete_startup_preserves_full_registered_identity(tmp_path,physical_worlds,kind):
    raw,plan,cell,case,cfg,_,_=recorded_case(tmp_path,physical_worlds,kind)
    before=file_sha(raw)
    with h5py.File(raw,'r') as f:
        dashboard=json.loads(f['meta/runtime_config_json'][0])
        assert digest(model_config(dashboard))!=digest(cell['model_configuration'])
        original=recorded_producer_configuration(f)
        assert digest(model_config(original))==digest(cell['model_configuration'])
        assert original=={k:v for k,v in cfg.items() if not str(k).startswith('_')}
        if kind!='off_no_request':
            bound=verify_recording(plan,'a'*64,case,cell['validation_case']['sha256'],original,before,json.loads(f.attrs['metadata']))
            assert bound['registered_cell']['id']==cell['id']
    assert file_sha(raw)==before


@pytest.mark.parametrize('fault',['missing_startup','missing_runtime','two_startups','duplicate_field','wrong_shape',
    'response_mode','permission_hash','dashboard_numeric','startup_numeric','both_numeric','boolean_numeric'])
def test_original_snapshot_or_exact_producer_drift_cannot_be_reconstructed(tmp_path,physical_worlds,fault):
    raw,plan,cell,case,_,_,_=recorded_case(tmp_path,physical_worlds)
    with h5py.File(raw,'r+') as f:
        if fault.startswith('missing_'):del f['meta/'+('source' if fault=='missing_startup' else 'runtime')+'_config_json']
        elif fault=='two_startups':
            line=f['meta/source_config_json'][0];del f['meta/source_config_json'];f['meta/source_config_json']=[line,line]
        elif fault=='duplicate_field':f['meta/source_config_json'][0]='{"control":{},"control":{}}'
        elif fault=='wrong_shape':f['meta/source_config_json'][0]='[]'
        else:
            names=['source_config_json','runtime_config_json'] if fault in ('both_numeric','boolean_numeric') else [
                'source_config_json' if fault=='startup_numeric' else 'runtime_config_json']
            for name in names:
                v=json.loads(f['meta/'+name][0])
                if fault=='response_mode':v['behavior']['route_intent']['response_prediction']['mode']='off'
                elif fault=='permission_hash':v['behavior']['route_intent']['response_prediction']['activation_experiment_sha256']='0'*64
                elif fault=='boolean_numeric':v['control']['regime']['stanley_tight_curve_routing']=int(v['control']['regime']['stanley_tight_curve_routing'])
                else:v['acc']['idm_max_accel_mps2']+=.01
                f['meta/'+name][0]=json.dumps(v)
    with h5py.File(raw,'r') as f,pytest.raises(ValueError):
        original=recorded_producer_configuration(f)
        verify_recording(plan,'a'*64,case,cell['validation_case']['sha256'],original,file_sha(raw),json.loads(f.attrs['metadata']))


@pytest.mark.parametrize('partition',['development','independent_holdout'])
def test_whole_drive_collector_uses_real_source_and_routes_the_correct_data_api(tmp_path,physical_worlds,monkeypatch,partition):
    from tools import response_holdout_qualification as q
    from tools import response_prediction_validation as prediction
    import tools.exit_execution,tools.exit_traffic,tools.response_activation_validation,tools.physical_returns
    raw,plan,cell,_,_,_,_=recorded_case(tmp_path,physical_worlds,partition=partition)
    # This test stops at the prediction boundary; physical analysis is a spy.
    cell['collection'].update(physical_case_id='synthetic',surface=dict(path=str(raw)),physical_registry=dict(path=str(raw)))
    monkeypatch.setattr(q,'verify_acquisition',lambda *a:dict(recording=dict(path=str(raw),sha256=file_sha(raw))))
    monkeypatch.setattr(q,'original_recording',lambda *a:raw)
    monkeypatch.setattr(tools.exit_execution,'recorded_network',lambda f:SimpleNamespace(topology=SimpleNamespace(root_road_id='root')))
    monkeypatch.setattr(tools.response_activation_validation,'assess_earliest_activation',lambda *a,**k:dict(status='PASS'))
    monkeypatch.setattr(tools.physical_returns,'analyze_returns',lambda f:dict(status='PASS',accepted=[],declined=[]))
    monkeypatch.setattr(tools.exit_traffic,'analyze',lambda *a,**k:dict(status='PASS'))
    class ReachedPrediction(Exception):pass
    def inspect(recording,output,case_path,**kwargs):
        assert recording==raw and kwargs['case_sha256']==cell['validation_case']['sha256']
        if partition=='development':assert set(kwargs)=={'case_sha256'}
        else:assert kwargs['registration_path']==plan['_original_path'] and kwargs['registration_sha256']=='a'*64
        raise ReachedPrediction
    monkeypatch.setattr(prediction,'analyze',inspect)
    with pytest.raises(ReachedPrediction):q.grade_case(plan,'a'*64,cell,{}, {},'b'*64,tmp_path/'grade')


def test_off_collector_uses_complete_real_recorder_config_before_source_audit(tmp_path,physical_worlds,monkeypatch):
    from tools import response_selective_design as s
    raw,plan,cell,_,_,domain,scope=recorded_case(tmp_path,physical_worlds,'off_no_request')
    monkeypatch.setattr(s,'verify_acquisition',lambda *a:dict(recording=dict(path=str(raw),sha256=file_sha(raw))))
    monkeypatch.setattr(s,'original_recording',lambda *a:raw)
    monkeypatch.setattr(s,'laboratory_context',lambda *a:(domain,scope['actor_lanes'],scope))
    class ReachedSourceAudit(Exception):pass
    def inspect(*a):raise ReachedSourceAudit
    monkeypatch.setattr(s,'assess_off_control',inspect)
    with pytest.raises(ReachedSourceAudit):s.grade_off_control(plan,'a'*64,cell,{}, {},'b'*64,tmp_path/'grade')


@pytest.mark.parametrize('fault',['case_partition','registration_schema'])
def test_direct_recording_binding_cannot_mix_development_and_independent_partitions(tmp_path,physical_worlds,fault):
    raw,plan,cell,case,cfg,_,_=recorded_case(tmp_path,physical_worlds)
    if fault=='case_partition':case['partition']='independent_holdout'
    else:plan['schema']='driver_response_holdout_registration_v1'
    with h5py.File(raw,'r') as f,pytest.raises(ValueError,match='partitions'):
        verify_recording(plan,'a'*64,case,cell['validation_case']['sha256'],cfg,file_sha(raw),json.loads(f.attrs['metadata']))


@pytest.mark.parametrize('fault',['none','physical_failure','source_failure','missing_report',
    'changed_status','changed_metric','typed_metric'])
def test_off_collector_binds_original_canonical_physical_report(tmp_path,physical_worlds,monkeypatch,fault):
    """Real recorded startup; physical/source spies isolate report publication."""
    import numpy as np
    from tools import response_selective_design as s
    from tools.exit_traffic import clean
    raw,plan,cell,_,_,domain,scope=recorded_case(tmp_path,physical_worlds,'off_no_request')
    receipt=tmp_path/'synthetic-receipt.json';receipt.write_text('{}')
    cell['collection'].update(physical_case_id='synthetic-only',surface=dict(path=str(raw)),physical_registry=dict(path=str(raw)))
    monkeypatch.setattr(s,'verify_acquisition',lambda *a:dict(recording=dict(path=str(raw),sha256=file_sha(raw))))
    monkeypatch.setattr(s,'original_recording',lambda *a:raw)
    monkeypatch.setattr(s,'laboratory_context',lambda *a:(domain,scope['actor_lanes'],scope))
    monkeypatch.setattr(s,'assess_off_control',lambda *a:dict(status='NOT_MET' if fault=='source_failure' else 'PASS',failures=[]))
    section=SimpleNamespace(layout=lambda _: {0:(-3.6,),1:(0.,),2:(3.6,)})
    root=SimpleNamespace(frame=lambda _:SimpleNamespace(point=np.zeros(3),right=np.array([1.,0.,0.])),
        road=SimpleNamespace(section=lambda _:section))
    import tools.exit_execution,tools.exit_traffic
    monkeypatch.setattr(tools.exit_execution,'recorded_network',lambda f:SimpleNamespace(
        topology=SimpleNamespace(root_road_id='root'),curves={'root':root}))
    api=dict(status='NOT_MET' if fault=='physical_failure' else 'PASS',
        failures=['original_physical_gate'] if fault=='physical_failure' else [],
        tracking_overhead=dict(rho=float('nan')),physical=dict(camera_availability_pct=100.),
        recording_sha256=file_sha(raw),diagnostic_number=1.)
    def physical(recording,**kwargs):
        assert recording==raw
        out=Path(kwargs['output']);out.mkdir(exist_ok=False)
        published=clean(api)
        if fault=='changed_status':published['status']='NOT_MET'
        if fault=='changed_metric':published['physical']['camera_availability_pct']=99.
        if fault=='typed_metric':published['diagnostic_number']=True
        if fault!='missing_report':(out/'report.json').write_text(json.dumps(published,allow_nan=False))
        return api
    monkeypatch.setattr(tools.exit_traffic,'analyze',physical)
    def grade():return s.grade_off_control(plan,'a'*64,cell,dict(receipt_path=str(receipt)),{},'b'*64,tmp_path/'grade')
    if fault=='missing_report':
        with pytest.raises(OSError):grade()
    elif fault in ('changed_status','changed_metric','typed_metric'):
        with pytest.raises(ValueError,match='canonical|published'):grade()
    else:
        result=grade();report=tmp_path/'grade/physical/report.json'
        assert result['status']==('NOT_MET' if fault!='none' else 'PASS')
        assert result['physical']==json.loads(report.read_bytes())
        assert result['physical']['tracking_overhead']['rho'] is None
        assert result['physical_assessment_sha256']==file_sha(report)
        assert result['independent_qualification_credit'] is False
        json.dumps(result,allow_nan=False)


def test_declared_native_truth_cannot_fall_back_to_legacy_off_recording(tmp_path,physical_worlds,monkeypatch):
    from data.native_observations import POLICY
    from tools import response_selective_design as s
    raw,plan,cell,_,_,domain,scope=recorded_case(tmp_path,physical_worlds,'off_no_request',native_observation_policy=POLICY)
    before=file_sha(raw)
    monkeypatch.setattr(s,'verify_acquisition',lambda *a:dict(recording=dict(path=str(raw),sha256=before)))
    monkeypatch.setattr(s,'original_recording',lambda *a:raw)
    monkeypatch.setattr(s,'laboratory_context',lambda *a:(domain,scope['actor_lanes'],scope))
    def forbidden(*a,**kwargs):raise AssertionError('Declared receipt policy must validate before the original source audit')
    monkeypatch.setattr(s,'assess_off_control',forbidden)
    with pytest.raises(ValueError,match='declared native receipt channel missing'):
        s.grade_off_control(plan,'a'*64,cell,{}, {},'b'*64,tmp_path/'grade')
    assert file_sha(raw)==before
