"""Lead association follows the occupied body until the old lane is clear."""
import math
import pytest
from behavior.exit_yield import YieldActor
from behavior.coordinated_prediction import predicted_forward_radar

@pytest.mark.parametrize('offset,heading',[(1.8001,0.),(1.8365293606320745,math.radians(6.25)),
    (-1.8001,0.),(2.85,math.radians(3.))])
def test_old_lane_lead_remains_associated_after_the_center_crosses_the_divider(offset,heading):
    target=2 if offset>0 else 0
    actors=(YieldActor('old-lead',1,325.,7.5,7.5,True),
            YieldActor('target-front',target,400.,9.,9.,True))
    reading=predicted_forward_radar(actors,300.,8.,offset,heading,3,3.6,target)
    assert reading['radar_fwd_detected']
    assert reading['radar_fwd_distance_m']==pytest.approx(math.hypot(25.,offset))
    assert reading['radar_fwd_range_rate_mps']==pytest.approx(8.-7.5*math.cos(heading))

@pytest.mark.parametrize('offset',[2.75,2.9,3.6,-2.75,-2.9,-3.6])
def test_old_lane_is_released_once_the_body_has_cleared_it(offset):
    target=2 if offset>0 else 0
    actors=(YieldActor('old-lead',1,325.,7.5,7.5,True),
            YieldActor('target-front',target,400.,9.,9.,True))
    r=predicted_forward_radar(actors,300.,8.,offset,0.,3,3.6,target)
    assert r['radar_fwd_detected']
    assert r['radar_fwd_distance_m']==pytest.approx(math.hypot(100.,(3.6 if target==2 else -3.6)-offset))


def test_actual_visibility_gate_still_rejects_a_retained_lead_outside_the_cone():
    actors=(YieldActor('old-lead',1,325.,7.5,7.5,True),YieldActor('target',2,400.,9.,9.,True))
    r=predicted_forward_radar(actors,300.,8.,1.81,math.radians(30.),3,3.6,2)
    assert r['radar_fwd_detected'] is False
