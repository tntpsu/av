"""Early rejection uses the original interval proof; passing motion stays complete."""
from copy import deepcopy
from dataclasses import replace
import pickle

import pytest

from behavior.coordinated_assessment import DepartureAssessment, assess
from behavior.coordinated_options import evaluate
from behavior.coordinated_prediction import rollout
from behavior.exit_yield import YieldActor
from tests.test_coordinated_assessment import scene
from tests.test_coordinated_prediction import scene as motion_scene


@pytest.mark.parametrize('fault', ['future_rear', 'body', 'road', 'permission', 'estop'])
def test_failed_interval_stops_without_authorizing_an_incomplete_maneuver(fault):
    kw = scene(actors=((2, 280, 8, 1, 15),))
    if fault == 'body':
        kw = scene(actors=((1, 300, 8, 0, 9),))
    elif fault == 'road':
        kw['lateral_bound_m'] = 5
    elif fault == 'permission':
        kw['crossing_permitted'] = False
    elif fault == 'estop':
        kw['prediction']['trace'][3]['estop'] = True
    full = assess(**kw)
    assert full['result'] == 'blocked'
    arguments = {k: v for k, v in kw.items() if k != 'prediction'}
    checker = DepartureAssessment(**arguments)
    stopped = None
    for before, after in zip(kw['prediction']['trace'], kw['prediction']['trace'][1:]):
        if checker.interval(before, after):
            stopped = after['time_s']
            break
    early = checker.finish()
    assert early['result'] == 'blocked'
    assert early['command_authority'] is False
    assert early['assessment_complete'] is False
    assert stopped < kw['prediction']['trace'][-1]['time_s']
    failed = {k: v for k, v in early['checks'].items() if v['status'] == 'fail'}
    assert failed
    for name, check in failed.items():
        assert check == full['checks'][name]
    assert early['checks']['remaining_assessment']['status'] == 'not_evaluated'


def test_passing_intervals_keep_the_exact_full_assessment():
    kw = scene(actors=((2, 450, 8, 0, 9), (2, 200, 8, 0, 9)))
    checker = DepartureAssessment(**{k: v for k, v in kw.items() if k != 'prediction'})
    for before, after in zip(kw['prediction']['trace'], kw['prediction']['trace'][1:]):
        assert checker.interval(before, after) is False
    assert checker.finish() == assess(**kw)


def test_late_invalid_row_is_still_rejected_after_a_passing_completion():
    kw = scene()
    trace = deepcopy(kw['prediction']['trace'])
    trace[-1]['actors'] = [dict(id='unknown', lane=4, station_m=500,
                              speed_mps=8, desired_speed_mps=9)]
    checker = DepartureAssessment(**{k: v for k, v in kw.items() if k != 'prediction'})
    with pytest.raises(ValueError, match='identity/lane'):
        for before, after in zip(trace, trace[1:]):
            checker.interval(before, after)


def test_rollout_stops_on_original_interval_failure_and_keeps_exact_prefix():
    obs, owners = motion_scene()
    before = pickle.dumps((obs, owners))
    full = rollout(obs, **owners)
    kw = dict(envelope=scene()['envelope'], lateral_bound_m=5,
              deadline_station_m=700, crossing_permitted=True)
    result = evaluate(dict(input=obs, owners=owners), **kw, skip_blocked_recovery=True)
    assert result['primary']['result'] == 'blocked'
    assert result['recovery'] is None
    trace = result['prediction']['trace']
    assert len(trace) < len(full['trace'])
    for i, row in enumerate(trace):
        assert row == {key: full['trace'][i][key] for key in row}
    assert pickle.dumps((obs, owners)) == before


def test_passing_live_evaluation_keeps_full_horizon_and_independent_recovery():
    obs, owners = motion_scene()
    obs = replace(obs, speed_mps=12., actors=(), cap_mps=None, cap_accel_mps2=0.,
                  selected_lead_id=None, first_control=replace(obs.first_control,
                      final_target_mps=12., reference_accel_mps2=0.))
    job = dict(input=obs, owners=owners)
    kw = dict(envelope=scene()['envelope'], lateral_bound_m=.1,
              deadline_station_m=700, crossing_permitted=True)
    full = evaluate(job, **kw)
    live = evaluate(job, **kw, skip_blocked_recovery=True)
    assert live['primary']['result'] == 'conditional_pass'
    assert live == full


def test_future_estop_is_checked_at_the_exact_resolved_endpoint_epoch():
    obs, owners = motion_scene()
    obs = replace(obs, actors=(YieldActor('stopped-current-lead', 1, 312., 0., 0., True),),
                  cap_mps=None, selected_lead_id=None)
    job = dict(input=obs, owners=owners)
    kw = dict(envelope=scene()['envelope'], lateral_bound_m=.1,
              deadline_station_m=700, crossing_permitted=True)
    full = evaluate(job, **kw)
    assert any(p['estop'] for p in full['prediction']['trace'][1:])
    assert not full['prediction']['trace'][0]['estop']
    live = evaluate(job, **kw, skip_blocked_recovery=True)
    assert live['primary']['result'] == 'blocked'
    for name, check in live['primary']['checks'].items():
        if check['status'] == 'fail':
            assert check == full['primary']['checks'][name]
    for i, row in enumerate(live['prediction']['trace']):
        assert row == {key: full['prediction']['trace'][i][key] for key in row}
