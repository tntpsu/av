"""A faster departing target car must not imply an unreachable equilibrium slot."""
from dataclasses import replace
import pytest
from av_stack.config import load_config
from behavior.exit_yield import ExitYieldPlanner, YieldActor, YieldObservation
from behavior.lane_change import LaneChangeConfig
from control.acc_controller import idm_acceleration


def planner():
    cfg=LaneChangeConfig.from_config(load_config())
    return ExitYieldPlanner(cfg,reference_accel_mps2=.6,reference_jerk_mps3=.7)


def scene():
    return YieldObservation(0.,520.,7.5,12.,1,2,180.,133.76562657973864,
        (YieldActor('origin-front',1,540.,7.5,7.5,True),
         YieldActor('passing',2,480.,15.,15.,True)),1.01)


@pytest.mark.parametrize('lead_speed',[12.,13.,15.])
def test_target_slot_for_equal_or_faster_lead_is_reachable_and_idm_bounded(lead_speed):
    p=planner();o=scene();lead=replace(o.actors[1],speed_mps=lead_speed,desired_speed_mps=lead_speed)
    center=p._center(o,lead,None)
    # A moving-away lead needs a finite transient slot, not an equilibrium
    # hundreds of metres behind a speed the ego can never match.
    assert 0 < lead.station_m-center < o.required_lane_distance_m
    gap=lead.station_m-center-4.465-o.position_bound_m
    demand=idm_acceleration(p.cfg.idm,o.free_flow_mps,o.free_flow_mps,
        gap,o.free_flow_mps-lead.speed_mps)
    assert demand >= -p.accel-1e-12


def test_blocking_fast_rear_has_a_reachable_lowering_only_behind_proposal():
    p=planner();o=scene()
    assert not p._safe(o,o.station_m,o.speed_mps,(o.actors[1],)).safe
    r=p.step(o,7.4)
    assert r['reason']=='selected_behind_gap'
    assert r['state']=='yielding' and r['pair']==['passing',None]
    assert 0 < r['predicted_ready_s'] <= 12.
    assert r['cap_mps'] <= 7.4
    assert r['lane_change_authority'] is False


def test_fast_origin_follower_still_vetoes_the_new_behind_proposal():
    p=planner();o=scene();o=replace(o,actors=o.actors+
        (YieldActor('origin-rear',1,510.,15.,15.,True),))
    assert p.step(o,7.4)['cap_mps'] is None


def test_faster_lead_with_current_clear_gap_still_does_not_cause_slowdown():
    p=planner();o=scene();o=replace(o,actors=(replace(o.actors[1],station_m=600.),))
    assert p.step(o,7.4)['cap_mps'] is None
