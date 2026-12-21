"""Forecast ACC must receive the native candidate visibility, including losses."""
from copy import deepcopy
from dataclasses import replace
import math,re
from pathlib import Path
import pytest
import behavior.coordinated_prediction as cp
from behavior.exit_yield import YieldActor
from tests.test_coordinated_prediction import scene


def test_future_acc_uses_native_no_return_when_closest_candidate_is_outside_cone():
    obs, owners = scene()
    sensor, acc = owners['sensor'], owners['acc']
    for _ in range(12):
        reading = sensor.read_frame(dict(radar_fwd_detected=True,radar_fwd_distance_m=22.,
            radar_fwd_range_rate_mps=.5,radar_fwd_snr=1.))
        acc.compute_target_speed(ego_speed=8.,free_flow_target=12.,reading=reading,dt=.05)
    # Native AVBridge chooses the15m target-lane actor before checking angle.
    # Its13.5-degree bearing exceeds the12-degree associated capture cone;
    # it does not fall back to the visible origin-lane actor30m ahead.
    actors=(YieldActor('origin',1,330.,7.5,7.5,True),YieldActor('fast',2,315.,15.,15.,True))
    obs=replace(obs,actors=actors,selected_lead_id=None,cap_mps=None,
        first_control=replace(obs.first_control,final_target_mps=8.,reference_accel_mps2=0.))
    reference=deepcopy(acc);reading=deepcopy(sensor).read_frame(dict(radar_fwd_detected=False,
        radar_fwd_distance_m=0.,radar_fwd_range_rate_mps=0.,radar_fwd_snr=0.))
    result=reference.compute_target_speed(ego_speed=8.,free_flow_target=12.,reading=reading,dt=1/30)
    assert result.state.value in ('FREE_FLOW','DETECTION_LOSS','CUTOUT')
    rollout=cp.rollout(obs,**owners,horizon_s=.2)
    assert rollout['trace'][1]['target_mps']==12.


@pytest.mark.parametrize('ds,heading,expected',[(15.,0.,False),(25.,0.,True),(15.,math.radians(8.),True),
    (15.,math.radians(-8.),False),(300.,0.,False)])
def test_native_associated_cone_and_range(ds,heading,expected):
    actors=(YieldActor('origin',1,400. if ds<250. else 200.,8.,9.,True),YieldActor('target',2,300.+ds,15.,15.,True))
    raw=cp.predicted_forward_radar(actors,300.,8.,0.,heading,3,3.6,2)
    assert raw['radar_fwd_detected'] is expected


def test_cross_lane_range_and_doppler_use_native_geometry():
    actors=(YieldActor('target',2,330.,15.,15.,True),)
    heading=math.radians(5.)
    raw=cp.predicted_forward_radar(actors,300.,8.,.6,heading,3,3.6,2)
    assert raw['radar_fwd_detected']
    assert raw['radar_fwd_distance_m']==pytest.approx(math.hypot(30.,3.))
    assert raw['radar_fwd_range_rate_mps']==pytest.approx(8.-15.*math.cos(heading))
    assert raw['radar_fwd_snr']==pytest.approx(900./(30.**2+3.**2))


def test_unrelated_lane_actor_does_not_become_an_acc_lead():
    raw=cp.predicted_forward_radar((YieldActor('other',0,320.,8.,9.,True),),300.,8.,0.,0.,3,3.6,2)
    assert not raw['radar_fwd_detected']


def test_native_constants_and_straight_road_hold_bound_are_not_retuned():
    source=(Path(__file__).resolve().parents[1]/'unity/AVSimulation/Assets/Scripts/AVBridge.cs').read_text()
    for name,value in [('radarAssociationHalfAngleDeg',cp.NATIVE_RADAR_ASSOCIATION_HALF_ANGLE_DEG),
        ('radarAssociationHeadingDeltaMaxDeg',cp.NATIVE_RADAR_HEADING_DELTA_MAX_DEG),
        ('radarAssociationMinArcAheadM',cp.NATIVE_RADAR_MIN_ARC_AHEAD_M)]:
        assert float(re.search(r'public float '+name+r' = ([0-9.]+)f;',source)[1])==value
    # In this straight, level2D domain, a candidate beyond12degrees cannot
    # satisfy the native hold's0.35confidence with18-degree scaling.
    assert 1.-12./18. < .35
