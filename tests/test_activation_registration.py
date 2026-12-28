"""Prospective coverage cannot be relabeled by the initial-role child."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from av_stack.activation_experiment import SCHEMA, SCOPE
from behavior.coordination_evidence import digest,file_sha
from tests.test_response_holdout_registration import registered as holdout_registered, ROOT, load


@pytest.mark.parametrize('fault',[None,'role','parent','window','source_pin','case_hash','partition','model','scope'])
def test_new_child_is_bound_to_frozen_coverage_and_its_original_reader(holdout_registered,fault):
    path,plan,cfg,save=holdout_registered
    cell=next(c for c in plan['cells'] if c['family']=='departure')
    parent_ref=cell['permissions']['departure'];parent=json.loads(Path(parent_ref['path']).read_text())
    value={k:parent[k] for k in ('case_id','track_sha256','surface_sha256','domain_sha256',
        'model_config_sha256','model_sources_sha256','native_tree')}
    value.update(schema=SCHEMA,scope=SCOPE,partition='development',departure_manifest_sha256=parent_ref['sha256'],
        initial_relative_role=cell['initial_relative_role'],start_time_s=60.,end_time_s=100.)
    if fault=='role':value['initial_relative_role']*=-1
    elif fault=='parent':value['departure_manifest_sha256']='0'*64
    elif fault=='window':value['end_time_s']=300.
    elif fault=='partition':value['partition']='independent_holdout'
    elif fault=='model':value['model_sources_sha256']='0'*64
    elif fault=='scope':value['scope']='model_qualification'
    ref=save('activation.json',value);cell['permissions']['activation']=ref
    cell['model_configuration']['response_activation_experiment_sha256']=ref['sha256']
    cell['producer_model_identity']['config_sha256']=digest(cell['model_configuration'])
    case=json.loads(Path(cell['validation_case']['path']).read_text())
    case['activation_experiment_sha256']='0'*64 if fault=='case_hash' else ref['sha256']
    cell['validation_case']=save('activation-case.json',case)
    if fault!='source_pin':
        plan['source_sha256'][str(ROOT/'tools/response_activation_validation.py')]=file_sha(ROOT/'tools/response_activation_validation.py')
    if fault is None:
        result=load(path,plan)
        actual=next(c for c in result['cells'] if c['id']==cell['id'])
        assert actual['permissions']['activation']==ref
        assert result['production_model_identity']==plan['production_model_identity']
        assert len(result['cells'])==36
    else:
        with pytest.raises(ValueError):load(path,plan)
