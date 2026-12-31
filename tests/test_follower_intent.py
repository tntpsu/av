"""Current MOBIL evidence is independent of the forecast and native intent."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from av_stack.response_prediction import ResponseCoordinationRuntime
from behavior.exit_yield import YieldActor, YieldObservation
from behavior.lane_change import LaneChangeConfig, mobil_terms
from behavior.response_policy import ORIGINAL_POLICY
from tests.test_response_hypotheses import DOMAIN, history, observed


def sample(*, gap=325., own=12., speed=10.498, steps=70, leader=False):
    h = history(poison=True)
    for n in range(1, steps + 1):
        obs = observed(10. + n / 10., target=2, changed=9.95, poison=True)
        actors = (obs.actors[0], replace(obs.actors[1], speed_mps=speed,
                  station_m=obs.own_station_m + (gap if leader else -gap)))
        h.update(replace(obs, own_speed_mps=own, actors=actors))
    o = h.last
    actors = tuple(YieldActor(a.id, a.lane, a.station_m, a.speed_mps, 9., True) for a in o.actors)
    y = YieldObservation(o.time_s, o.own_station_m, own, 12., 1, 2, 900., 100., actors, 1.1)
    cfg = LaneChangeConfig()
    cfg = replace(cfg, idm=replace(cfg.idm, comfortable_decel_mps2=3.))
    route = SimpleNamespace(yield_runtime=SimpleNamespace(current_observation=y), lane_cfg=cfg,
                            config={'acc': {'radar_range_offset_m': 4.465}})
    rt = SimpleNamespace(domain=DOMAIN, response_history=h, route=route)
    raw = dict(unityFrameCount=o.unity_frame, trafficActorDesiredSpeedMps=[99., -1.],
               trafficDriverResponseAuditJson='must never be decoded')
    return rt, raw


def evaluate(rt, raw):
    traffic = ResponseCoordinationRuntime.planner_traffic(rt, raw)
    cfg = rt.route.lane_cfg
    o = rt.response_history.last
    terms = mobil_terms(cfg, o.own_speed_mps, 12., 1, 2, traffic)
    return traffic, terms


def test_separating_follower_retains_all_forecasts_and_the_original_brake_limit():
    rt, raw = sample()
    before = rt.response_history.freeze()
    assert [s.response.preference(9.) for s in before] == [7.5, 9., 10.5]
    traffic, terms = evaluate(rt, raw)
    assert traffic.follower(2).desired_speed_mps == 9.
    assert terms.safe and -3. < terms.a_new_follower_after < 0.
    assert rt.route.lane_cfg.b_safe_mps2 == 3.
    assert rt.response_history.freeze() == before
    assert evaluate(rt, {'unityFrameCount': raw['unityFrameCount']}) == (traffic, terms)


@pytest.mark.parametrize('gap,own,speed', [
    (10., 6.5, 10.5), (60., 8., 10.5), (325., 9., 10.5),
    (325., 11.6, 10.5), (7., 12., 10.5),
    (DOMAIN.maximum_actor_speed_mps * ORIGINAL_POLICY['horizon_s'], 12., 10.5),
])
def test_closing_ambiguous_or_reachable_gap_keeps_follower_veto(gap, own, speed):
    rt, raw = sample(gap=gap, own=own, speed=speed)
    traffic, terms = evaluate(rt, raw)
    assert traffic.follower(2).desired_speed_mps == 7.5
    assert not terms.safe and terms.unsafe_reason == 'unsafe_follower'


@pytest.mark.parametrize('changes', [dict(steps=36), dict(speed=9.15), dict(speed=11., own=13.)])
def test_no_correction_without_settled_consistent_speed(changes):
    rt, raw = sample(**changes)
    assert evaluate(rt, raw)[0].follower(2).desired_speed_mps == 7.5


def test_same_lane_leader_and_returning_response_do_not_gain_credit():
    rt, raw = sample(leader=True, gap=12.)
    assert evaluate(rt, raw)[0].leader(2).desired_speed_mps == 7.5
    rt, raw = sample()
    for state in rt.response_history.responses.values():
        state.release_requested = True
    assert evaluate(rt, raw)[0].follower(2).desired_speed_mps == 7.5


def test_unavailable_or_mismatched_history_retains_existing_kinematics_fallback():
    rt, raw = sample()
    raw.update(gtLaneLeaderGapM=[-1.]*3, gtLaneLeaderSpeedMps=[-1.]*3,
               gtLaneFollowerGapM=[-1.,-1.,7.], gtLaneFollowerSpeedMps=[-1.,-1.,13.])
    for mismatch in (True, False):
        if not mismatch:
            rt.response_history.unavailable_reason = 'source gap'
        traffic, terms = evaluate(rt, dict(raw, unityFrameCount=raw['unityFrameCount'] + int(mismatch)))
        assert traffic.follower(2).desired_speed_mps is None
        assert not terms.safe and terms.unsafe_reason == 'unsafe_follower'
