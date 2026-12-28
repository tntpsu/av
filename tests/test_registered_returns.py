"""Synthetic applicability contracts; these grant no driving or return credit."""
from copy import deepcopy
import json

import h5py
import pytest

from tools.physical_returns import analyze_returns,assess_registered_returns


def recording(path,*,source=None,runtime=None,route=None,feedback=None,reasons=None,frames=None):
    cfg=dict(behavior=dict(route_intent=dict(response_prediction=dict(mode='shadow'))))
    with h5py.File(path,'w') as f:
        f['meta/source_config_json']=[json.dumps(cfg if source is None else source)]
        f['meta/runtime_config_json']=[json.dumps(cfg if runtime is None else runtime)]
        f['control/route_intent_json']=[json.dumps(x) for x in ([{},{}] if route is None else route)]
        f['control/lane_feedback_json']=[json.dumps(x) for x in ([{},{}] if feedback is None else feedback)]
        f['control/lane_change_reason']=['','cooldown'] if reasons is None else reasons
        f['vehicle/unity_frame_count']=[10,11] if frames is None else frames
    return path


@pytest.mark.parametrize('family,permissions,mode',[
    ('departure',{'departure':{},'activation':{}},'shadow'),
    ('keep',{'departure':{},'activation':{}},'shadow'),('keep',{},'off')])
def test_registered_absence_needs_original_sources_and_grants_no_return_credit(tmp_path,family,permissions,mode):
    cfg=dict(behavior=dict(route_intent=dict(response_prediction=dict(mode=mode))))
    path=recording(tmp_path/'case.h5',source=cfg,runtime=cfg)
    with h5py.File(path) as f:
        assert analyze_returns(f)['status']=='SKIP'
        result=assess_registered_returns(f,dict(family=family,permissions=permissions))
    assert result['status']=='PASS' and result['not_applicable_verified']
    assert not result['physical_return_verified'] and not result['model_qualified'] and not result['applicable']
    assert result['accepted']==result['declined']==result['failures']==[]
    assert result['checked_source_rows']==2


@pytest.mark.parametrize('fault',[
    'missing_source','missing_runtime','missing_route','missing_feedback','missing_reasons','missing_native',
    'empty_history','unaligned_route','unaligned_feedback','unaligned_reasons','bad_route','bad_feedback',
    'bad_config','bad_config_shape','repeated_config','changed_settings','return_path','return_sha',
    'recorded_request','malformed_record','feedback_request','return_feedback_sha','two_phase',
    'route_two_phase','abort_state','row_cancel','cancel_reason','unknown_family','missing_permissions',
    'foreign_return_permission','recovery_without_permission','recovery_without_physical_return'])
def test_generic_skip_cannot_waive_missing_malformed_or_actual_return_evidence(tmp_path,fault):
    cell=dict(family='departure',permissions={'departure':{},'activation':{}})
    path=recording(tmp_path/'case.h5')
    with h5py.File(path,'r+') as f:
        def replace(key,value):
            del f[key];f[key]=value
        fields=dict(source='meta/source_config_json',runtime='meta/runtime_config_json',route='control/route_intent_json',
            feedback='control/lane_feedback_json',reasons='control/lane_change_reason',native='vehicle/unity_frame_count')
        if fault.startswith('missing_') and fault!='missing_permissions':del f[fields[fault[8:]]]
        elif fault=='empty_history':
            for key in fields.values():
                if not key.startswith('meta/'):replace(key,[])
        elif fault.startswith('unaligned_'):replace(fields[fault[10:]],['{}'])
        elif fault in ('bad_route','bad_feedback'):replace(fields[fault[4:]],['[]','{}'])
        elif fault=='bad_config':replace(fields['source'],['{invalid'])
        elif fault=='bad_config_shape':replace(fields['source'],['{}'])
        elif fault=='repeated_config':replace(fields['source'],['{}','{}'])
        elif fault in ('changed_settings','return_path','return_sha'):
            cfg=json.loads(f[fields['runtime']][0]);settings=cfg['behavior']['route_intent']['response_prediction']
            settings[dict(changed_settings='mode',return_path='return_experiment_path',return_sha='return_experiment_sha256')[fault]]='foreign'
            replace(fields['runtime'],[json.dumps(cfg)])
        elif fault in ('recorded_request','malformed_record','feedback_request'):
            key=fields['feedback' if fault=='feedback_request' else 'route']
            value=[] if fault=='malformed_record' else dict(result='issued',request_id='foreign')
            replace(key,[json.dumps(dict(return_experiment=value)),'{}'])
        elif fault=='return_feedback_sha':replace(fields['feedback'],[json.dumps(dict(return_experiment_sha256='a'*64)),'{}'])
        elif fault in ('two_phase','route_two_phase'):
            replace(fields['route' if fault=='route_two_phase' else 'feedback'],[json.dumps(dict(executed_lane_change_path=dict(two_phase=True))),'{}'])
        elif fault=='abort_state':replace(fields['route'],[json.dumps(dict(lane_change_state='abort')),'{}'])
        elif fault=='row_cancel':replace(fields['route'],[json.dumps(dict(lane_change_reason='cancelled_by_request')),'{}'])
        elif fault=='cancel_reason':replace(fields['reasons'],['','cancelled_by_request'])
        elif fault=='unknown_family':cell['family']='other'
        elif fault=='missing_permissions':del cell['permissions']
        elif fault=='foreign_return_permission':cell['permissions']['return']={}
        elif fault=='recovery_without_permission':cell['family']='recovery'
        elif fault=='recovery_without_physical_return':cell.update(family='recovery',permissions={'return':{}})
        else:raise AssertionError(fault)
        result=assess_registered_returns(f,cell)
    assert result['status']=='FAIL' and result['failures'],result
    assert not result['physical_return_verified'] and not result['not_applicable_verified']
