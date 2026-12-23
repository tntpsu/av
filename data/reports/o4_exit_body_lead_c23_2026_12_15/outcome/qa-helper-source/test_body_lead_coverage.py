import pytest
from body_lead_coverage import coverage

def sample(frame,time,**changes):
    v=dict(frame=frame,time_s=time,qualified=True,role='executed_continuation',changing=True,
        offset_m=2.,body_half_width_m=1.05,lane_width_m=3.6,target_lane=2,
        radar_detected=True,radar_lane=1,track_age_ms=0.)
    v.update(changes);return v

def test_actual_qualified_epochs_span_the_existing_coverage_window():
    assert coverage([sample(10,1.),sample(20,1.5)])['pass_coverage']

@pytest.mark.parametrize('changes',[dict(qualified=False),dict(role='counterfactual_commit_now'),
    dict(changing=False),dict(offset_m=1.8),dict(offset_m=2.86),dict(radar_lane=2),
    dict(radar_detected=False),dict(track_age_ms=1.),dict(offset_m=float('nan'))])
def test_labels_stale_returns_and_clear_or_uncrossed_bodies_cannot_earn_coverage(changes):
    assert not coverage([sample(10,1.,**changes),sample(20,1.5,**changes)])['pass_coverage']

def test_duplicate_source_or_too_short_span_cannot_earn_coverage():
    assert not coverage([sample(10,1.),sample(10,2.)])['pass_coverage']
    assert not coverage([sample(10,1.),sample(20,1.49)])['pass_coverage']
