import pytest
from ordinary_flow_proof import valid_source


@pytest.mark.parametrize('fault',[None,'slowing_cap','future_fast_driver','target_ahead','different_actual_command'])
def test_recorded_intent_cannot_replace_native_geometry_or_actual_normal_command(fault):
    x=dict(station=400.,speed=12.,bound=1.003,origin=1,target=2,
        actors=[dict(lane=2,station=390.,speed=9.,desired=9.)],normal=12.,
        applied=12.,owner='speed_governor',proposal=dict(cap_mps=None,lane_change_authority=False))
    if fault=='slowing_cap':x['proposal']['cap_mps']=6.
    elif fault=='future_fast_driver':x['actors'][0]['desired']=15.
    elif fault=='target_ahead':x['actors'][0]['station']=410.
    elif fault=='different_actual_command':x['applied']=6.
    assert valid_source(**x) is (fault is None)
