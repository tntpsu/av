from copy import deepcopy
import pytest
from named_rear_attribution import named_actor_future_risk
from tests.test_coordinated_assessment import scene

def risk(kw,name='1'):
    prediction=kw.pop('prediction')
    return named_actor_future_risk(prediction,kw,name)

def test_origin_leader_failure_cannot_count_as_target_rear_risk():
    kw=scene(actors=((1,312.,8.,0.,9.),(2,200.,8.,0.,9.)))
    assert risk(deepcopy(kw),'0')['named_risk']
    assert not risk(deepcopy(kw),'1')['named_risk']

def test_actual_evolving_named_rear_risk_is_recognized():
    kw=scene(actors=((1,500.,8.,0.,9.),(2,280.,8.,1.,15.)))
    original=deepcopy(kw)
    assert risk(deepcopy(kw),'1')['named_risk']
    assert kw==original

def test_nontraffic_deadline_failure_cannot_count_as_rear_risk():
    kw=scene(actors=((2,100.,8.,0.,9.),));kw['deadline_station_m']=0.
    assert not risk(kw,'0')['named_risk']

@pytest.mark.parametrize('fault',['missing','duplicate'])
def test_missing_or_duplicate_actor_identity_is_rejected(fault):
    kw=scene(actors=((2,280.,8.,1.,15.),))
    point=kw['prediction']['trace'][3]
    point['actors']=[] if fault=='missing' else point['actors']*2
    with pytest.raises(ValueError,match='identity'):risk(kw,'0')
