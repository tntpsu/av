"""Evidence boundaries for event collection, decision explanations and supervised candidates."""
from dataclasses import replace
import json

import numpy as np
import pytest

from tools.exit_hop_review import decision_events, evidence, gap_pair, load_result, observed_pass
from tools.exit_replay import (bind, camera_reason, close_encounters, example, forecast_residual,
                               opportunity_events, runs, samples)
from tools.exit_replay_report import checked, comparisons
from tools.response_design_inputs import sha, write


def row(time=2., commit=False):
    checks = {k: dict(status='pass') for k in ('mapped_lane_permission', 'traffic_coverage',
              'mapped_crossing', 'remaining_road', 'navigation_admission', 'minimum_speed',
              'maneuver_time', 'control_regime', 'lane_change_current_gap', 'confirmation')}
    diag = dict(time_s=time, physical_lane=0, read_only=True, command_authority=False, checks=checks,
                timing=dict(cooldown_remaining_s=0))
    assessment = dict(time_s=time, model_qualification_sha256='q', source_unity_frame_count=24,
                      exit_goal_lane=2, preparation_target_lane=1, path=dict(from_lane=0, to_lane=1),
                      branches=dict(open={}, hold={}, close={}), retained_modes=['open', 'hold', 'close'],
                      confirmation_basis='current_measured_gap_then_fresh_trajectory', result='pass',
                      current_gap_confirmation=dict(time_s=time, elapsed_s=1., required_s=1.,
                                                    target_lane=1, basis='existing_current_measured_gap'))
    return dict(row=dict(time_s=time, requested=True, source_available=True, decision_diagnostics=diag,
                         traffic=dict(fresh=True, rear=True, front=True, side=True),
                         coordination_decision=assessment),
                clock=dict(physics_time_s=time, unity_frame_count=24), hop=(0, 1), digest='q',
                pair=('traffic/12', 'traffic/11'), supported=True, commit=commit)


def test_confirmed_braking_and_gap_loss_are_reviewable():
    first, second, third = [evidence(**row(t)) for t in (2., 2.1, 2.2)]
    events = opportunity_events([first, second, replace(third, whole_candidate=False)],
                                [0., .1, 0.], .2)
    assert [e['kind'] for e in events] == ['unused_confirmed_window', 'braking_during_confirmed_wait']
    assert events[1]['time_s'] == 2.1
    events = decision_events([first, second, replace(third, committed=True)], [0., 0., .2], .2)
    assert [e['kind'] for e in events] == ['wait_after_confirmation']
    assert events[0]['duration_s'] == pytest.approx(.2)
    with pytest.raises(ValueError):
        decision_events([first, second], [np.nan, 0.], .2)


@pytest.mark.parametrize('mutation', ['epoch', 'stale', 'wrong_model', 'rear', 'modes', 'timing',
                                      'bounds', 'lane', 'pair', 'navigation', 'withdrawn', 'cooldown'])
def test_no_opportunity_from_partial_or_conflicting_signals(mutation):
    data = row(2.1)
    r = data['row']
    c, d = r['coordination_decision'], r['decision_diagnostics']
    if mutation == 'epoch':
        r['time_s'] = 0.
    if mutation == 'stale':
        c['source_unity_frame_count'] -= 1
    if mutation == 'wrong_model':
        c['model_qualification_sha256'] = 'unrelated'
    if mutation == 'rear':
        r['traffic']['rear'] = False
    if mutation == 'modes':
        c['branches'].pop('close')
    if mutation == 'timing':
        c['current_gap_confirmation']['elapsed_s'] = .9
    if mutation == 'bounds':
        data['supported'] = False
    if mutation == 'lane':
        c['path']['to_lane'] = 2
    if mutation == 'pair':
        data['pair'] = None
    if mutation == 'navigation':
        d['checks']['mapped_crossing']['status'] = 'not_evaluated'
    if mutation == 'withdrawn':
        r['requested'] = False
    if mutation == 'cooldown':
        d['timing']['cooldown_remaining_s'] = .01
    decisions = [evidence(**row()), evidence(**data), evidence(**row(2.2, True))]
    assert decision_events(decisions, [0., 1., 0.], .2) == []


def test_duplicate_tick_no_extra_wait_and_no_silent_unknown_commit():
    a, b = evidence(**row()), evidence(**row(2.1, True))
    assert decision_events([a, a, b], [1., 0., 0.], .2) == []
    assert decision_events([a, b, replace(b, committed=False)], [0.]*3, .2) == []
    assert decision_events([replace(b, pair=None)], [0.], .2)[0]['kind'] == 'unverified_commit'
    with pytest.raises(ValueError):
        decision_events([b, a], [0., 0.], .2)


def test_gap_identity_requires_two_unambiguous_sides():
    assert gap_pair([3, 6, -5], [1, 1, 1], 1, 1.) == ('traffic/0', 'traffic/2')
    assert gap_pair([3, 6, -5], [0, 1, 0], 1, 1.) == ('traffic/1', 'open_rear')
    assert gap_pair([3, 4], [1, 1], 1, 1.) is None
    assert gap_pair([.99], [1], 1, 1.) is None
    assert gap_pair([3], [0], 1, 1.) is None


@pytest.mark.parametrize('times,gaps,commit,observed', [
    ([0, .1, .2], [-2, .1, 2], .2, True), ([0, .1, .2], [2, 3, 4], .2, False),
    ([0, .1, .2], [-2, .1, 2], .1, False), ([0, .1, .4], [-2, .1, 2], .4, False),
    ([0, .1, .2, .3], [-2, 2, 0, 2], .3, False), ([0, .1, .2], [-2, 2, 4], 1., False),
])
def test_pass_requires_continuous_motion_and_an_ahead_margin(times, gaps, commit, observed):
    assert (observed_pass(np.array(times), np.array(gaps), commit, 1., .2) is not None) == observed


def test_proximity_does_not_count_normal_adjacent_pass():
    result = close_encounters(np.array([[0., 6., 6.2]]), np.array([0.]), [3.6, 0., 0.],
                              dict(body_width_m=2.5, actor_body_length_m=5.,
                                   own_station_error_m=.1, actor_station_error_m=1.),
                              np.array([1.25]), np.array([2.5]))
    assert result.tolist() == [[False, True, False]]


def test_health_support_is_not_inferred_from_speed():
    fb = dict(paint_identity_unique=True, pose_available=True, state=dict(clearance_budget_met=True),
              local_candidate_eligible=True)
    assert camera_reason(fb, 'healthy') == ''
    assert camera_reason(dict(fb, paint_identity_unique=False), 'healthy') == 'ambiguous_paint'
    assert camera_reason({}, 'healthy') == 'perception_support_missing'
    assert camera_reason(fb, 'unhealthy') == 'perception_support_missing'


def test_complete_forecasts_only_and_no_fitting():
    def point(t, s):
        return dict(time_s=t, actors=[dict(id='traffic/0', lane=1, station_m=s)])
    branches = {k: dict(source_time_s=0., trace=[point(0., 10.), point(2., s)])
                for k, s in zip(['open', 'hold', 'close'], [16., 18., 20.])}
    p = dict(command_authority=False, qualified_for_admission=False, source_time_s=0.,
             pruned_modes=[], forecasts=branches)
    assert forecast_residual(p, 0, 1, 10., 1., 17.)['outside_m'] == 2.
    assert forecast_residual(p, 0, 1, 10., 1., 14.)['outside_m'] == 0.
    for bad in (dict(p, command_authority=True), dict(p, pruned_modes=['open'])):
        with pytest.raises(ValueError):
            forecast_residual(bad, 0, 1, 10., 1., 14.)
    with pytest.raises(ValueError):
        forecast_residual(p, 0, 2, 10., 1., 14.)
    branches.pop('close')
    with pytest.raises(ValueError):
        forecast_residual(p, 0, 1, 10., 1., 14.)


def test_no_future_leakage_dedup_and_clock_gaps():
    t = np.insert(np.arange(65)/10, 20, 2.)
    station = t*9
    bad = np.zeros(len(t), bool)
    def get():
        return example(t, 20, t*0+8., station, t*0+9., t+5, .2, bad)
    first = get()
    assert first['history'][-1][1] == 0. and all(x[1] <= 0 for x in first['history'])
    assert len(first['history']) == 21
    assert first['future'][0]['cv_error_m'] == pytest.approx(0.)
    station[t > 2.] += 3.
    second = get()
    assert second['history'] == first['history']
    assert second['future'][1]['cv_error_m'] == pytest.approx(3.)
    bad[33] = True
    assert get() is None
    bad[33] = False
    t[40:] += 1.
    assert get() is None
    assert len(list(runs(t, bad, .2))) == 2


def test_actor_tick_dedup_and_grouping():
    t = np.arange(80)/10
    a = dict(events=[dict(time_s=2., kind=k) for k in ('confirm', 'brake')], actors=[0, 1],
             recording_sha256='drive', world_sha256='layout')
    state = np.column_stack([t, t])
    results = samples(a, t, t, state, state, state, .2, np.zeros(len(t), bool))
    assert len(results) == 2
    assert all(x['group'] == 'layout' and x['review_only'] and x['events'] == ['confirm', 'brake']
               for x in results)


def test_no_holdouts_or_qualification_import(tmp_path):
    case = tmp_path/'complete.json'
    write(case, dict(case='two_clear', status='PASS', qualification_credit=True))
    with pytest.raises(ValueError, match='development'):
        load_result(case)
    write(tmp_path/'index.json', dict(schema='development_decision_replay_v1', training_ready=True,
                                      command_authority=False, qualification_credit=False))
    with pytest.raises(ValueError, match='offline'):
        checked(tmp_path)
    raw = tmp_path/'review.json'
    write(raw, dict(case='one'))
    info = dict(file=raw.name, sha256=sha(raw))
    raw.write_text('{}')
    with pytest.raises(ValueError, match='changed'):
        bind(tmp_path, 'drive', info, {}, {})


def test_pair_only_compares_matched_complete_layouts():
    a = dict(scenario='baseline', original_passed=True, held_to_end=True, flags=[],
             revision='one', world_sha256='track', start_s=10., explanation={'signal_to_entry_s': 8.})
    b = dict(a, scenario='selective', explanation={'signal_to_entry_s': 7.})
    assert len(list(comparisons([a, b]))) == 1
    assert not list(comparisons([a, dict(b, world_sha256='other')]))
    assert not list(comparisons([a, dict(b, flags=['expired'])]))


def test_completed_two_hop_fixture_with_original_clocks(monkeypatch, tmp_path):
    """Exercise the reader end-to-end against synthetic telemetry, without issuing a receipt."""
    from types import SimpleNamespace
    import h5py
    from tools import exit_hop_review as hop
    from tools.response_design_inputs import pin

    def save(name, value):
        write(tmp_path/name, value)
        return pin(tmp_path/name, {})
    proof = save('model.json', dict(native_scope=dict(own_station_error_m=.1, actor_station_error_m=1.,
                                                     actor_lanes=[i//8 for i in range(24)]),
                                    operating_profile={}))
    digest = proof['sha256']
    inputs = save('inputs.json', dict(case='opening', partition='development', track_sha256='track',
                  qualification_credit=False, environment={'AV_RESPONSE_QUALIFICATION_SHA256': digest}))
    case = save('case.json', dict(partition='development', id='id', track_sha256='track', qualification=proof))
    entry = dict(id='id', receipt_path=str(tmp_path/'capture.json'), recording_directory=str(tmp_path))
    ex = save('ex.json', dict(case=case, inputs=inputs, evidence=proof, qualification_credit=False, entry=entry))
    path = tmp_path/'drive.h5'
    with h5py.File(path, 'w') as f:
        times = np.arange(10)/10
        registry = np.tile(100.+np.arange(24)*10, (10, 1))
        registry[:, 12] = [-5., -2., 0., 2., 5., 6., 7., 8., 9., 10.]
        registry[:, 20] = [-50., -40., -30., -20., -15., -10., -6., -2., 2., 4.]
        f['vehicle/traffic_actor_station_m'] = registry
        f['vehicle/position'] = np.zeros((10, 3))
        f['vehicle/traffic_actor_count'] = np.full(10, 24)
        f['vehicle/response_qualification_json'] = [b'{}']*10
        f['perception/perception_health_status'] = [b'healthy']*10
        f['control/brake'] = np.zeros(10)
        fb = dict(paint_identity_unique=True, pose_available=True, local_candidate_eligible=True,
                  state=dict(clearance_budget_met=True))
        f['control/lane_feedback_json'] = [json.dumps(fb)]*10
        f['control/lane_change_reason'] = [b'committed' if j in (4, 8) else b'waiting' for j in range(10)]
        f['vehicle/physics_clock_json'] = [json.dumps(row(t)['clock']) for t in times]
        rows = []
        for j, t in enumerate(times):
            x = row(t)['row']
            c = x['coordination_decision']
            c['model_qualification_sha256'] = digest
            if j >= 5:
                c['path'] = dict(from_lane=1, to_lane=2)
                c['preparation_target_lane'] = 2
                c['current_gap_confirmation']['target_lane'] = 2
                x['decision_diagnostics']['physical_lane'] = 1
            rows.append(json.dumps(x))
        f['control/route_intent_json'] = rows
    record = pin(path, {})
    receipt = save('capture.json', dict(partition='development', case='opening', recording=record,
                   execution=ex, qualification_credit=False, acquisition_valid=True))
    save('review.json', dict(case='opening', status='NOT_MET', qualification_credit=False,
         output_qualification_issued=False, capture=receipt, recording=record, clock=save('clock.json', {'times_s': [.6]}),
         physical=save('physical.json', {}), commit_seconds=[.4, .8], timing_expirations=1,
         first_whole_body_entry_seconds=[0., .5, .9], physical_exit=True, failures=['feedback expired']))
    frame = SimpleNamespace(point=np.zeros(3), tangent=np.array([1, 0, 0]), curvature_left_per_m=0)
    root = SimpleNamespace(segments=[0], frame=lambda _: frame)
    monkeypatch.setattr(hop, 'active_config', lambda f: dict(requested=True, track_sha256='track',
                        response_prediction=dict(qualification_sha256=digest, mode='enabled')))
    monkeypatch.setattr(hop, 'load_domain', lambda cfg: (SimpleNamespace(maximum_source_gap_s=.2),
                                                       tuple(i//8 for i in range(24))))
    monkeypatch.setattr(hop, 'recorded_network', lambda f: SimpleNamespace(curves={'main': root}))
    monkeypatch.setattr(hop, 'verify_isolated_writer', lambda f: None)
    monkeypatch.setattr(hop.NativeQualification, 'check_current', lambda *a, **kw: None)
    result = hop.load_result(tmp_path/'review.json')
    assert result['original_status'] == 'NOT_MET' and not result['qualification_credit']
    assert [h['passage']['crossing_s'] for h in result['hops']] == [.3, .8]
    assert [h['commit_s'] for h in result['hops']] == [.4, .8]
    assert [h['first_fully_supported_s'] for h in result['hops']] == [0., .5]
    assert sum(e['kind'] == 'feedback_expired' for e in result['events']) == 1
    path.write_bytes(b'invalid')
    with pytest.raises(ValueError, match='chain'):
        hop.load_result(tmp_path/'review.json')


def test_ramp_oracles_reject_wrong_order_or_unreachable_hold():
    from tools.onramp_preparation import inspect, scenarios
    cases = list(scenarios(dict(cases=[], geometry={})))
    a = dict(state='ready', time_s=3., slot=['neighbor', None], station_m=10., own_speed_mps=8.,
             physical_merge_qualified=False, command_authority=False, lane_change_reason='confirming',
             requires_external_safety_handling=False, safe_hold_feasible=True, reason='merge_window_too_short')
    b = dict(a, time_s=4., lane_change_reason='committed')
    result = dict(failures=[], trace=[a, b], committed_in_harness=True, aborted_in_harness=False,
                  independent_gap_checks=[dict(pass_gap=True)], pattern='awake_pattern', commit_time_s=4.)
    assert 'wrong_side_of_neighbor' in inspect(result, *cases[0])['failures']
    assert inspect(result, *cases[1])['failures'] == []
    assert 'short_window_hold' in inspect(result, *cases[2])['failures']
    a['command_authority'] = True
    assert 'authority' in inspect(result, *cases[1])['failures']
