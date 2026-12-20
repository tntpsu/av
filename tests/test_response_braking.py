from copy import deepcopy
from dataclasses import replace
import pytest
from behavior.response_braking import minimum_preference
from behavior.response_hypotheses import ConditionalDriver
from tests.test_response_hypotheses import DOMAIN,history,motion
from behavior.coordinated_prediction import rollout


def test_interval_lower_bound_encloses_dense_conditional_native_law_samples():
    inp,owners=motion()
    for seed in history().freeze():
        fine=rollout(inp,**owners,driver_response=ConditionalDriver(seed,signal_policy='path_completion'),dt=.005,horizon_s=8.)
        points=fine['trace']
        for i in range(0,len(points)-10,10):
            a,b=points[i]['actors'][1],points[i+10]['actors'][1]
            lower=minimum_preference(DOMAIN,vars(a),vars(b),.05)
            assert all(p['actors'][1].desired_speed_mps>=lower for p in points[i:i+11])


@pytest.mark.parametrize('fault',['identity','lane','other_preference','range','rate','interval'])
def test_conditional_braking_never_accepts_unmodeled_actor_changes(fault):
    a=dict(id='traffic/1',lane=2,desired_speed_mps=9.);b=deepcopy(a);dt=.05
    if fault=='identity':b['id']='unknown'
    elif fault=='lane':b['lane']=1
    elif fault=='other_preference':a['id']=b['id']='traffic/0';b['desired_speed_mps']=8.9
    elif fault=='range':b['desired_speed_mps']=11.
    elif fault=='rate':b['desired_speed_mps']=9.1
    else:dt=1.
    with pytest.raises(ValueError):minimum_preference(DOMAIN,a,b,dt)
