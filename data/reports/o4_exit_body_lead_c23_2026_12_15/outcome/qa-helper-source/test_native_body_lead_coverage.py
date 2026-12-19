import pytest
from native_body_lead_coverage import supports,coverage

@pytest.mark.parametrize('horizons,h,expected',[([.05,.1,.15],.1,True),([.05,.1,.15],.12,True),
    ([.05,.15],.12,False),([.05,.1],.01,False),([.05,.1],.11,False),([],1.,False)])
def test_native_epoch_needs_actual_scored_brackets_without_unscored_holes(horizons,h,expected):
    assert supports(horizons,h)==expected

def sample(epoch,time,**changes):
    s=dict(native_epoch=epoch,time_s=time,offset_m=2.,body_half_width_m=1.1,lane_width_m=3.6,
        track_age_ms=0.,qualified_forecasts=[1,2],changing=True,target_lane=2,radar_detected=True,radar_lane=1)
    s.update(changes);return s

def test_two_fully_supported_native_epochs_over_the_original_half_second_bar():
    assert coverage([sample(10,1.),sample(20,1.5)])['pass_coverage']

@pytest.mark.parametrize('changes',[dict(qualified_forecasts=[1]),dict(qualified_forecasts=[1,1]),
    dict(changing=False),dict(target_lane=1),dict(radar_detected=False),dict(radar_lane=2),
    dict(track_age_ms=1.),dict(offset_m=1.8),dict(offset_m=2.9),dict(offset_m=float('nan'))])
def test_missing_model_support_visibility_or_body_overlap_is_not_credit(changes):
    assert not coverage([sample(10,1.,**changes),sample(20,1.5,**changes)])['pass_coverage']

def test_duplicates_or_short_intervals_are_not_credit():
    assert not coverage([sample(10,1.),sample(10,2.)])['pass_coverage']
    assert not coverage([sample(10,1.),sample(20,1.49)])['pass_coverage']
