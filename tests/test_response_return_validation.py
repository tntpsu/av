"""Child-bound causal domains never fit or weaken future error envelopes."""
from copy import deepcopy
import hashlib,json

import h5py
import pytest

from behavior.lane_change import PREDICT_DT_S
from tests.test_response_validation import packet
from tests.test_coordinated_prediction_validation import recording
from tools.response_prediction_validation import project_truth_branch
from tools.coordinated_prediction_validation import analyze


def recovery():
    p=packet();p.update(role='executed_recovery',path=dict(arrest=dict(from_lane=2,to_lane=1),back=dict(from_lane=2,to_lane=1)),
        response_departure_experiment_sha256='d'*64,response_departure_selected=True,response_departure_completed=False,
        response_return_experiment_sha256='a'*64,response_signal_program=None,response_signal_policy='cancel_at_source',
        response_return_decision=dict(schema='return_experiment_decision_v1',time_s=10.,manifest_sha256='a'*64,request_id='actual-request'))
    for b in p['forecasts'].values():
        b.update(role=p['role'],path=deepcopy(p['path']))
        b['trace']=[dict(time_s=i*PREDICT_DT_S,station_m=100+8*i*PREDICT_DT_S,speed_mps=8.,
            actors=[dict(id='traffic/0',station_m=150+7*i*PREDICT_DT_S,speed_mps=7.)]) for i in range(241)]
    return p


def project(p,**overrides):
    kw=dict(expected_departure_sha256='d'*64,expected_return_sha256='a'*64,
        expected_return_request_id='actual-request',expected_return_path=recovery()['path'],expected_return_source_time_s=10.)
    kw.update(overrides)
    return project_truth_branch(p,'open','accepted_command',**kw)


def test_every_branch_has_full_original_horizon_and_the_actual_recovery_path():
    p=recovery();before=deepcopy(p);result=project(p)
    assert len(result['trace'])==241 and result['trace'][-1]['time_s']==12.
    assert result['role']=='executed_recovery' and result['response_signal_policy']=='cancel_at_source'
    assert p==before and set(p['forecasts'])=={'open','hold','close'}


@pytest.mark.parametrize('fault',['foreign_child','foreign_request','wrong_path','wrong_policy','before_source','stale_source',
    'missing_parent','partial_truth_grid','partial_other_grid','late_other_grid','pruned','qualified','wrong_mode'])
def test_source_or_partial_future_cannot_be_repaired_during_projection(fault):
    p=recovery();kw={}
    if fault=='foreign_child':p['response_return_experiment_sha256']='b'*64
    elif fault=='foreign_request':p['response_return_decision']['request_id']='forged'
    elif fault=='wrong_path':
        p['path']['back']['to_lane']=2
        for branch in p['forecasts'].values():branch['path']=deepcopy(p['path'])
    elif fault=='wrong_policy':p['response_signal_policy']='path_completion'
    elif fault=='before_source':kw['expected_return_source_time_s']=10.01
    elif fault=='stale_source':p['response_return_decision']['time_s']=9.98
    elif fault=='missing_parent':kw['expected_departure_sha256']=None;p['response_departure_experiment_sha256']=None
    elif fault=='partial_truth_grid':p['forecasts']['open']['trace'].pop()
    elif fault=='partial_other_grid':p['forecasts']['hold']['trace'].pop(50)
    elif fault=='late_other_grid':p['forecasts']['close']['trace'][50]['time_s']+=.01
    elif fault=='pruned':p['pruned_modes']=['close']
    elif fault=='qualified':p['forecasts']['hold']['qualified_for_admission']=True
    else:p['response_signal_origin']='native_probe'
    with pytest.raises(ValueError):project(p,**kw)


def _with_child(path,sha='a'*64):
    with h5py.File(path,'r+') as f:
        f['meta/runtime_config_json']=[json.dumps(dict(behavior=dict(route_intent=dict(response_prediction=dict(return_experiment_sha256=sha)))))]


@pytest.mark.parametrize('fault',[None,'foreign_hash','failed_physical_proof','packet_only_cut','recovery'])
def test_causal_end_is_independently_proved_and_never_applies_to_current_recovery(tmp_path,monkeypatch,fault):
    import tools.physical_returns
    raw=tmp_path/'source.h5';recording(raw,'executed_recovery' if fault=='recovery' else 'executed_commit')
    _with_child(raw)
    with h5py.File(raw,'r+') as f:
        rows=[json.loads(v) for v in f['control/route_intent_json'][:]]
        rows[0]['coordination_prediction']['trace'][1]['station_m']+=50.
        rows[0]['coordination_prediction']['trace'][2]['station_m']+=1000.
        # This raw self-claim has no authority, even if its timestamp fits.
        rows[0]['coordination_prediction']['executed_domain_end_time_s']=10.05
        f['control/route_intent_json'][:]=[json.dumps(v) for v in rows]
    proof=dict(status='FAIL' if fault=='failed_physical_proof' else 'PASS',accepted=[dict(
        source_time_s=10. if fault=='recovery' else 10.15,request_id='actual',first_physics_time_s=10.16,settled_time_s=12.)])
    monkeypatch.setattr(tools.physical_returns,'analyze_returns',lambda f:proof)
    sha='b'*64 if fault=='foreign_hash' else None if fault=='packet_only_cut' else 'a'*64
    before=hashlib.sha256(raw.read_bytes()).hexdigest()
    if fault in ('foreign_hash','failed_physical_proof'):
        with pytest.raises(ValueError):analyze(raw,tmp_path/'out',purpose_withdrawal_sha256=sha)
    else:
        result=analyze(raw,tmp_path/'out',purpose_withdrawal_sha256=sha)
        if fault in ('packet_only_cut','recovery'):
            assert result['scored_future_points']==2
            assert result['horizon_bands']['to_1s']['station_error_m']['maximum_abs']>1000.
        else:
            assert result['scored_future_points']==1
            assert result['horizon_bands']['to_1s']['station_error_m']['maximum_abs']>50.
            assert result['forecasts'][0]['external_purpose_cut_points']==1
            assert result['forecasts'][0]['causal_domain_end_time_s']==10.15
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==before


@pytest.mark.parametrize('selected',[False,True])
def test_child_controls_preserve_keep_signal_and_ordinary_continuation_domains(selected):
    from dataclasses import asdict
    from behavior.signal_program import DepartureSignalProgram
    program=json.loads(json.dumps(asdict(DepartureSignalProgram(3,1,2,((9.,2),(195.,-1)),210.))))
    p=recovery();p.update(role='executed_continuation' if selected else 'executed_keep',
        path=dict(from_lane=1,to_lane=2 if selected else 1),response_departure_selected=selected,
        response_signal_policy='path_completion' if selected else 'keep_signal_program',
        response_signal_program=None if selected else program,response_return_decision=dict(schema='return_experiment_decision_v1',time_s=10.,manifest_sha256='a'*64,request_id=''))
    for branch in p['forecasts'].values():branch.update(role=p['role'],path=deepcopy(p['path']))
    result=project_truth_branch(p,'open','accepted_command',expected_departure_sha256='d'*64,
        expected_return_sha256='a'*64,expected_program=program,departure_selected_only=selected)
    assert result['state']=='shadow' and result['role']==p['role'] and len(result['trace'])==241
