"""The current gap confirms over time; departure still needs a fresh full pass."""
from dataclasses import replace

import pytest

from behavior.lane_change import (LaneChangeConfig, LaneChangeObservation,
    LaneChangePlanner, LaneTraffic, CoordinatedTiming, change_duration_s)


def observation(t, *, required=True, permitted=True, goal=2, traffic=None):
    o = LaneChangeObservation(t=t, station_m=12.*t, speed_mps=12., free_flow_speed_mps=12.,
        lane_count=3, lane_width_m=3.6, physical_lane=1, current_target=1,
        traffic=traffic or LaneTraffic(), permitted=permitted, regime_is_lmpc=True,
        mandatory_target_lane=goal)
    # Works before the dataclass field exists, to reproduce the unsafe fallback.
    o.coordinated_departure_required = required
    return o


def planner():
    return LaneChangePlanner(LaneChangeConfig(enabled=True, confirm_s=1.))


def qualified(o, cfg):
    duration, _ = change_duration_s(cfg, o.lane_width_m, o.speed_mps, o.kappa_horizon)
    return replace(o, coordinated_timing=CoordinatedTiming(o.t, o.station_m, o.speed_mps,
        o.free_flow_speed_mps, o.physical_lane, o.mandatory_target_lane, o.lane_count,
        o.lane_width_m, duration*12., 4., 'a'*64))


def test_confirmed_current_gap_cannot_depart_without_current_full_trajectory():
    p = planner()
    for t in [0., .4, .8, 1.1, 2.]:
        d = p.step(observation(t))
        assert d.state == 'prepare' and d.target_lane == 1 and d.path is None
    assert p.prepare_since == 0. and p.prepare_lane == 2


def test_fresh_complete_pass_commits_after_existing_gap_confirmation_without_extra_dwell():
    p = planner()
    for t in [0., .4, .8, 1.1]:
        d = p.step(observation(t))
        assert d.path is None
    o = qualified(observation(1.2), p.cfg)
    d = p.step(o)
    assert d.reason == 'committed' and d.target_lane == 2
    assert d.path.u0 == o.station_m and d.path.t0 == o.t


def test_earlier_full_pass_cannot_be_reused_when_latest_candidate_is_blocked():
    p = planner()
    p.step(observation(0.))
    assert p.step(qualified(observation(.6), p.cfg)).reason == 'confirming'
    d = p.step(observation(1.1))
    assert d.path is None and d.state == 'prepare'
    assert p.step(qualified(observation(1.2), p.cfg)).reason == 'committed'


@pytest.mark.parametrize('fault', ['epoch', 'station', 'qualification', 'destination'])
def test_stale_or_mismatched_qualified_timing_cannot_use_legacy_fallback(fault):
    p = planner();p.step(observation(0.));p.step(observation(.6))
    o = qualified(observation(1.1), p.cfg)
    key, value = {'epoch': ('time_s', 0.), 'station': ('station_m', 0.),
                  'qualification': ('qualification_sha256', 'z'*64),
                  'destination': ('target_lane', 0)}[fault]
    o.coordinated_timing = replace(o.coordinated_timing, **{key:value})
    assert p.step(o).path is None
    assert p.step(qualified(observation(1.2), p.cfg)).reason == 'committed'


@pytest.mark.parametrize('fault', ['current_gap', 'road', 'regime', 'speed', 'goal'])
def test_existing_current_gap_and_eligibility_changes_restart_confirmation(fault):
    p = planner();p.step(observation(0.));p.step(observation(.6))
    o = observation(.8)
    if fault == 'current_gap':o.traffic.add(2, -1., 15., ahead=False)
    elif fault == 'road':o.permitted=False
    elif fault == 'regime':o.regime_is_lmpc=False
    elif fault == 'speed':o.speed_mps=1.
    else:o.mandatory_target_lane=0
    assert p.step(o).path is None
    assert p.step(qualified(observation(1.1), p.cfg)).path is None
    assert p.step(qualified(observation(2.2), p.cfg)).reason == 'committed'


def test_existing_confirmation_time_cannot_be_bypassed_by_a_full_pass():
    p = planner()
    assert p.step(qualified(observation(0.), p.cfg)).reason == 'confirming'
    assert p.step(qualified(observation(.999), p.cfg)).reason == 'confirming'
    assert p.step(qualified(observation(1.001), p.cfg)).reason == 'committed'


def test_existing_physical_time_bar_remains_a_veto():
    p = planner();p.step(observation(0.));p.step(observation(.6))
    o = qualified(observation(1.1), p.cfg)
    o.coordinated_timing = replace(o.coordinated_timing, in_lane_upper_s=7.)
    assert p.step(o).reason == 'infeasible_budget' and p.path is None


def test_off_and_shadow_keep_the_original_planner_rule():
    p = planner()
    assert p.step(observation(0., required=False)).reason == 'confirming'
    assert p.step(observation(1.1, required=False)).reason == 'committed'
