"""Prospective whole-case wrapper wiring; synthetic data grants no native credit."""
from copy import deepcopy
import hashlib,json

import h5py
import pytest

from tests.test_physical_returns import registered,parent_registered,departure_scene,prepared_scene,make_return
from tests.test_response_return_validation import recovery
from tools.response_prediction_validation import analyze


@pytest.mark.parametrize('fault',[None,'foreign_child','no_policy','wrong_selection','wrong_partition',
    'no_expectation','no_recovery','partial_primary','unsupported_primary','bad_error','later_full_cannot_rescue_primary','later_unsupported'])
def test_whole_case_binds_child_domain_and_first_recovery_before_error_statistics(registered,tmp_path,monkeypatch,fault):
    import tools.response_prediction_validation as validation
    route,_,_=registered;raw,frame,_=make_return(tmp_path/'whole.h5',route,monkeypatch)
    settings=route.cfg['response_prediction']
    case=dict(schema='driver_response_validation_case_v1',partition='development',id='synthetic-reader-case',
        truth_branch='open',signal_origin='accepted_command',track_sha256=route.track_sha256,
        domain_sha256=settings['domain_sha256'],departure_experiment_sha256=settings['departure_experiment_sha256'],
        return_experiment_sha256=settings['return_experiment_sha256'],
        source_selection='current_source_selected_departure_return_or_continuation',
        return_source_policy='independently_verified_external_purpose_v1',return_motion_expectation='return')
    if fault=='foreign_child':case['return_experiment_sha256']='f'*64
    elif fault=='no_policy':case.pop('return_source_policy')
    elif fault=='no_expectation':case.pop('return_motion_expectation')
    elif fault=='wrong_selection':case['source_selection']='current_source_selected_departure_or_continuation'
    elif fault=='wrong_partition':case['partition']='independent_holdout'
    with h5py.File(raw,'r+') as f:
        count=len(f['vehicle/speed'])
        f['vehicle/traffic_driver_response_audit_json']=[json.dumps(dict(modes=[0,1,0],actorIds=[0,1,2]))]*count
        request=json.loads(f['control/route_intent_json'][frame])['return_experiment']
    def observed(recording,output,*,project_prediction,purpose_withdrawal_sha256):
        assert purpose_withdrawal_sha256==settings['return_experiment_sha256']
        p=recovery();p.update(source_time_s=158.,path=deepcopy(request['source']['measured_support']['return_path']),
            response_departure_experiment_sha256=settings['departure_experiment_sha256'],
            response_return_experiment_sha256=settings['return_experiment_sha256'],
            response_return_decision=deepcopy(request))
        for b in p['forecasts'].values():b.update(source_time_s=158.,path=deepcopy(p['path']))
        assert project_prediction(p)['role']=='executed_recovery'
        errors=[dict(source_frame=frame,horizon_s=i*.05,station_error_m=0.,speed_error_mps=0.,
            max_actor_station_error_m=0.,max_actor_speed_error_mps=0.) for i in range(1,241)]
        info=dict(frame=frame,source_time_s=158.,role='executed_keep' if fault=='no_recovery' else 'executed_recovery',outside_domain_points=1 if fault=='unsupported_primary' else 0)
        if fault in ('partial_primary','later_full_cannot_rescue_primary'):errors.pop()
        if fault=='bad_error':errors[0]['station_error_m']=10000.
        infos=[info]
        if fault in ('later_full_cannot_rescue_primary','later_unsupported'):
            infos.append(dict(frame=frame+1,source_time_s=158.04,role='executed_recovery',outside_domain_points=1 if fault=='later_unsupported' else 0))
            errors.extend(dict(e,source_frame=frame+1,horizon_s=i*.05) for i,e in enumerate(errors[:240],1))
            if fault=='later_full_cannot_rescue_primary':errors.append(dict(errors[-1],source_frame=frame+1,horizon_s=12.))
        output.mkdir();(output/'errors.json').write_text(json.dumps(errors))
        return dict(source_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),forecasts=infos,
            first_command_absolute_error=dict(count=1,maximum_abs=0.))
    monkeypatch.setattr(validation,'analyze_executed',observed)
    case_path=tmp_path/'case.json';case_path.write_text(json.dumps(case));case_sha=hashlib.sha256(case_path.read_bytes()).hexdigest()
    before=hashlib.sha256(raw.read_bytes()).hexdigest()
    if fault in ('foreign_child','no_policy','no_expectation','wrong_selection','wrong_partition'):
        with pytest.raises(ValueError):analyze(raw,tmp_path/'out',case_path,case_sha256=case_sha)
    else:
        result=analyze(raw,tmp_path/'out',case_path,case_sha256=case_sha)
        assert result['status']==('PASS' if fault in (None,'later_unsupported') else 'NOT_MET'),result
        if fault=='bad_error':assert result['envelope_violations']>0
        elif fault not in (None,'later_unsupported'):
            assert result['envelope_violations']==0 and result['source_domain_failures']
        if fault=='later_unsupported':
            assert result['primary_recovery_source']['source_frame']==frame
            assert result['recovery_future_coverage'][1]['full_12s'] is False
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==before
