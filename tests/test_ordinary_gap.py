"""Keep ordinary progress when already passing all target-lane traffic."""
from dataclasses import replace
import pytest
from behavior.exit_yield import ExitYieldPlanner,YieldActor,YieldObservation
from behavior.lane_change import LaneChangeConfig


def source():
    # Original C20 follower-control frame285: all target cars are already
    # behind ego. A12m/s ordinary reference opens the gap, whereas the old
    # planner unnecessarily returns behind a9m/s car with a6m/s proposal.
    return YieldObservation(12.73999548611111,400.5163750526962,12.003,
        12.,1,2,299.4836249473038,133.7656265797386,
        (YieldActor('traffic/0',2,393.99969482421875,8.995145797729492,9.,True),
         YieldActor('traffic/1',2,345.99981689453125,8.717394828796387,9.,True),
         YieldActor('traffic/2',1,367.999755859375,12.097664833068848,15.,True)),
        1.003,desired_speed_schema=1)


def planner():
    return ExitYieldPlanner(LaneChangeConfig(enabled=True),reference_accel_mps2=.6,
                           reference_jerk_mps3=.7)


@pytest.mark.parametrize('speed,normal',[(12.003,12.),(12.4,12.),(11.,10.)])
def test_existing_ordinary_speed_opens_a_safe_gap_without_a_lower_route_cap(speed,normal):
    p=planner();o=replace(source(),speed_mps=speed)
    assert not p._safe(o,o.station_m,o.speed_mps,tuple(a for a in o.actors if a.lane==2)).safe
    r=p.step(o,normal)
    assert r['cap_mps'] is None and r['reason']=='ordinary_motion_opens_gap'
    assert r['ordinary_gap_ready_s']>0
    assert p.pair is None
    assert r['lane_change_authority'] is False and r['speed_constraint_only'] is True


@pytest.mark.parametrize('fault',['legacy','faster_preference','target_ahead',
    'uncertain_side','origin_leader','slower_normal','insufficient_road'])
def test_unknown_or_inapplicable_ordinary_progress_retains_the_existing_gap_search(fault):
    p=planner();o=source();normal=12.
    if fault=='legacy':o=replace(o,desired_speed_schema=0)
    elif fault=='faster_preference':o=replace(o,actors=(replace(o.actors[0],desired_speed_mps=15.),)+o.actors[1:])
    elif fault=='target_ahead':o=replace(o,actors=(replace(o.actors[0],station_m=o.station_m+10.),)+o.actors[1:])
    elif fault=='uncertain_side':o=replace(o,actors=(replace(o.actors[0],station_m=o.station_m-.5),)+o.actors[1:])
    elif fault=='origin_leader':o=replace(o,actors=o.actors+(YieldActor('front',1,450.,9.,9.,True),))
    elif fault=='slower_normal':normal=8.
    else:o=replace(o,distance_to_decision_m=o.required_lane_distance_m+2.)
    r=p.step(o,normal)
    assert r['reason']!='ordinary_motion_opens_gap'


def test_an_existing_selected_pair_is_not_discarded_by_the_new_optional_choice():
    p=planner();o=source();p.pair=('traffic/0','traffic/1');p.cap=10.;p.cap_accel=-.1
    r=p.step(o,12.)
    assert r['reason']=='selected_behind_gap' and r['pair']==['traffic/0','traffic/1']
