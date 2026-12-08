from dataclasses import replace
import pytest
from behavior.lane_change import LaneChangePlanner, LaneTraffic
from tests.test_lane_change_behavior import _cfg, _obs


def request(t, traffic=None, *, goal=2, physical=0, target=0, **kwargs):
    return replace(_obs(t, traffic or LaneTraffic(), physical=physical, target=target, **kwargs), mandatory_target_lane=goal)


def test_route_purpose_replaces_only_discretionary_utility_and_still_confirms():
    p=LaneChangePlanner(_cfg())
    assert p.step(_obs(0,LaneTraffic(),physical=0,target=0)).reason=='no_incentive'
    assert p.step(request(0)).reason=='confirming'
    assert p.step(request(.5)).reason=='confirming'
    committed=p.step(request(1))
    assert committed.reason=='committed' and committed.target_lane==1
    assert committed.path.from_lane==0 and committed.path.to_lane==1
    assert committed.safety_margin_mps2>=0


@pytest.mark.parametrize('side',['follower','leader'])
def test_mandatory_route_never_overrides_mobil_gap_safety(side):
    traffic=LaneTraffic();traffic.add(1,-8 if side=='follower' else 3,12 if side=='follower' else 0)
    p=LaneChangePlanner(_cfg());decision=p.step(request(0,traffic))
    assert decision.reason=='unsafe_'+side and decision.path is None and decision.target_lane==0


@pytest.mark.parametrize('kwargs,reason',[(dict(permitted=False),'not_permitted'),(dict(v=1),'below_min_speed'),(dict(lmpc=False),'regime_not_lmpc'),(dict(kappa=[(0,.02),(40,.02)]),'infeasible_budget')])
def test_mandatory_route_keeps_road_speed_regime_and_physical_budget_gates(kwargs,reason):
    decision=LaneChangePlanner(_cfg()).step(request(0,**kwargs))
    assert decision.reason==reason and decision.path is None


def test_reached_route_lane_does_not_offer_an_unrequested_discretionary_move():
    traffic=LaneTraffic();traffic.add(2,10,0)
    result=LaneChangePlanner(_cfg()).step(request(0,traffic,physical=2,target=2))
    assert result.reason=='no_candidate_lane' and result.target_lane==2 and result.path is None


@pytest.mark.parametrize('goal',[True,-1,3,1.2])
def test_malformed_or_out_of_topology_request_is_rejected(goal):
    with pytest.raises(ValueError):LaneChangePlanner(_cfg()).step(request(0,goal=goal))


def test_mandatory_commit_keeps_existing_reachable_abort():
    p=LaneChangePlanner(_cfg(abort_decision='reachable_set',abort_path_sizing='two_phase',abort_lateral_accel_budget_mps2=1.5))
    p.step(request(0));commit=p.step(request(1));assert commit.reason=='committed'
    traffic=LaneTraffic();traffic.add(1,-6,20)
    aborted=p.step(replace(request(1.05,traffic,target=1),station_m=commit.path.u0+.1))
    assert aborted.reason=='aborted_follower' and aborted.target_lane==0 and aborted.abort_clearance_m>=0
