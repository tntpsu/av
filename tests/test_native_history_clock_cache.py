"""Pure clock parsing cannot cache a measurement or suppress malformed sources."""
from copy import deepcopy
import json
import math
import pytest
from data.native_observations import _finite_clock_epoch, receive_history, HISTORY_CAPACITY
from tests.test_native_observation_truth import packet


@pytest.mark.parametrize('epoch',[None,True,False,[],{},'10.2',float('nan'),float('inf'),-float('inf')])
def test_invalid_original_clocks_and_latest_values_remain_present(epoch):
    value=packet(10.2,510);clock=json.loads(value['physicsClockJson']);clock['physics_time_s']=epoch
    value['physicsClockJson']=json.dumps(clock)
    for _ in range(2):
        result=receive_history([value],value,10.)
        assert result['rows'][0]['physicsClockJson']==value['physicsClockJson']
        through=result['through_physics_s']
        assert math.isnan(through) if type(epoch) is float and math.isnan(epoch) else through==epoch


@pytest.mark.parametrize('clock',['bad original','null','[]','{}',None,[],{},42])
def test_malformed_clock_text_or_type_is_not_repaired_or_discarded(clock):
    value=packet(10.2,510);value['physicsClockJson']=clock
    result=receive_history([value],value,10.)
    assert result['through_physics_s'] is None
    assert result['rows'][0]['physicsClockJson']==clock


def test_same_clock_never_reuses_body_values_and_outputs_are_independent():
    value=packet(10.2,510);original=deepcopy(value)
    one=receive_history([value],value,10.)
    value['speed']=17.;value['position']['x']=123.
    two=receive_history([value],value,10.)
    assert one['rows'][0]['speed']==original['speed']
    assert two['rows'][0]['speed']==17. and two['rows'][0]['position']['x']==123.
    two['rows'][0]['position']['x']=-999.
    assert value['position']['x']==123.


def test_cached_epoch_is_bound_to_entire_text_and_remains_bounded():
    _finite_clock_epoch.cache_clear()
    for i in range(2*HISTORY_CAPACITY+10):
        value=packet(10.+i*.02,500+i)
        result=receive_history([value],value,0.)
        assert result['through_physics_s']==10.+i*.02
    assert _finite_clock_epoch.cache_info().currsize<=2*HISTORY_CAPACITY
    before=_finite_clock_epoch.cache_info()
    value['physicsClockJson']=json.dumps(dict(physics_time_s=50.,padding='x'*4096))
    assert receive_history([value],value,0.)['through_physics_s']==50.
    assert _finite_clock_epoch.cache_info()==before


def test_mutable_invalid_latest_value_cannot_mutate_a_later_result():
    value=packet(10.2,510);value['physicsClockJson']='{"physics_time_s":[]}'
    one=receive_history([value],value,10.);one['through_physics_s'].append(999.)
    assert receive_history([value],value,10.)['through_physics_s']==[]
