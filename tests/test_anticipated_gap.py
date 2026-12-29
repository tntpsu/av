"""Prepare for an approaching follower before the measured gap becomes unsafe."""
from dataclasses import replace
import pytest
from av_stack.config import load_config
from behavior.exit_yield import ExitYieldPlanner, YieldActor, YieldObservation
from behavior.lane_change import LaneChangeConfig


def source():
    # C21 native source371: same rear actor independently causes a future-risk
    # veto, while the current-gap-only speed owner still returns no yield cap.
    return YieldObservation(16.09999429563492,400.3057327016046,
        8.093955039978027,12.,1,2,299.6942672983954,133.76562657973864,
        (YieldActor('traffic/0',1,421.9996643066406,7.49998140335083,7.5,True),
         YieldActor('traffic/1',2,348.99981689453125,14.88412094116211,15.,True)),
        1.003,desired_speed_schema=1)


def planner():
    cfg=load_config();lon=cfg['control']['longitudinal']
    return ExitYieldPlanner(LaneChangeConfig.from_config(cfg),
        reference_accel_mps2=lon['speed_loop_max_mps2'],
        reference_jerk_mps3=lon['max_jerk'])


@pytest.mark.parametrize('normal',[8.1,12.])
def test_closing_rear_triggers_gap_preparation_while_the_current_gap_is_still_safe(normal):
    p=planner();o=source();target=(o.actors[1],)
    assert p._safe(o,o.station_m,o.speed_mps,target).safe
    r=p.step(o,normal)
    assert r['state']=='yielding' and r['pair']==['traffic/1',None]
    assert r['cap_mps'] is not None
    assert r['initial_blockage']['current_gap_safe'] is True
    risk=r['initial_blockage']['anticipated_follower_risk']
    assert risk['actor_id']=='traffic/1' and 0<risk['time_s']<=p.cfg.max_duration_s+p.cfg.confirm_s
    assert r['lane_change_authority'] is False
    assert r['forecast_model']=='current_constant_speed_gap_search_only'


@pytest.mark.parametrize('fault',['legacy','receding','far_rear','already_ahead',
    'no_request','scripted','stronger_stop','insufficient_road','hazardous_origin_follower'])
def test_no_unnecessary_or_unsafe_new_gap_preparation(fault):
    p=planner();o=source();normal=8.1
    front,rear=o.actors
    if fault=='legacy':o=replace(o,desired_speed_schema=0)
    elif fault=='receding':o=replace(o,actors=(front,replace(rear,speed_mps=6.,desired_speed_mps=6.)))
    elif fault=='far_rear':o=replace(o,actors=(front,replace(rear,station_m=100.)))
    elif fault=='already_ahead':o=replace(o,actors=(front,replace(rear,station_m=450.)))
    elif fault=='no_request':o=replace(o,requested=False)
    elif fault=='scripted':o=replace(o,actors=(front,replace(rear,reactive=False)))
    elif fault=='stronger_stop':normal=0.
    elif fault=='insufficient_road':o=replace(o,distance_to_decision_m=o.required_lane_distance_m)
    else:o=replace(o,actors=o.actors+(YieldActor('origin-rear',1,395.,15.,15.,True),))
    result=p.step(o,normal)
    if fault=='legacy':
        assert not (result.get('initial_blockage') or {}).get('anticipated_follower_risk')
    else:
        assert result['cap_mps'] is None


def test_anticipation_keeps_the_existing_continuous_braking_and_duplicate_epoch_rules():
    p=planner();o=source();r=p.step(o,8.1)
    assert r['cap_mps'] is not None
    previous,accel=r['cap_mps'],r['cap_accel_mps2']
    for k in range(1,6):
        q=replace(o,time_s=o.time_s+.05*k,
            station_m=o.station_m+o.speed_mps*.05*k,
            actors=tuple(replace(a,station_m=a.station_m+a.speed_mps*.05*k) for a in o.actors))
        r=p.step(q,8.1)
        assert abs(r['cap_accel_mps2']-accel)<=p.jerk*.05+1e-9
        assert abs(r['cap_mps']-previous)<=p.accel*.05+1e-9
        assert p.step(q,8.1)==r
        previous,accel=r['cap_mps'],r['cap_accel_mps2']
    assert previous<o.speed_mps
