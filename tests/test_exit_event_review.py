"""Evidence boundaries for the offline B05 reviewer."""
from dataclasses import replace
import json

import numpy as np
import pytest

from tools.exit_event_review import (
    Decision, confirmation_trace, intervals, opportunities, passages, sources, window,
)
from tools.response_design_inputs import sha, write


def clear(t, **changes):
    return replace(Decision(t, 0, 1, True, True, True, True, True, True,
                            pair=('traffic/12', 'traffic/11')), **changes)


def review(*rows):
    return opportunities(rows, maximum_gap_s=.2)


def test_measure_only_continuous_confirmed_wait_and_distinguish_loss():
    rows = [clear(0., confirmed=False), clear(.1), clear(.2)]
    waited, = review(*rows, clear(.3, committed=True))
    assert waited['kind'] == 'wait_after_confirmation'
    assert waited['duration_s'] == pytest.approx(.2)
    lost, = review(*rows, clear(.3, whole_candidate=False))
    assert lost['kind'] == 'unused_confirmed_window' and lost['duration_s'] == pytest.approx(.1)
    assert review(*rows) == []  # recording ends with no known disposition
    assert review(clear(0.), clear(.1, current_clear=False)) == []
    assert review(clear(0.), clear(.1), clear(.2, road_available=False))[0]['first_s'] == 0.


@pytest.mark.parametrize('change', [
    dict(pair=('traffic/13', 'traffic/12')), dict(pair=None), dict(origin=1, target=2),
    dict(whole_candidate=None), dict(road_available=None), dict(current_clear=None),
    dict(confirmed=False), dict(dwell_done=False), dict(requested=False),
])
def test_discontinuities_cannot_inherit_credit(change):
    assert review(clear(0.), clear(.05), clear(.1, **change), clear(.15, committed=True)) == []
    assert review(clear(.1), clear(.4, committed=True)) == []


@pytest.mark.parametrize('change,reason', [
    (dict(target=2), 'wrong_lane'), (dict(target=0), 'wrong_lane'),
    (dict(requested=False), 'no_request'), (dict(dwell_done=False), 'dwell'),
    (dict(current_clear=False), 'current_gap'), (dict(confirmed=False), 'confirmation'),
    (dict(whole_candidate=False), 'full_prediction'), (dict(road_available=False), 'road'),
])
def test_unsafe_or_unrequested_action_vs_missing_evidence(change, reason):
    event, = review(clear(1., committed=True, **change))
    assert event['kind'] == 'commit_against_gate' and event['rejected'] == [reason]
    event, = review(clear(1., committed=True, whole_candidate=None))
    assert event['kind'] == 'unverified_commit' and not event['rejected']


@pytest.mark.parametrize('bad', [clear(0.), clear(-.01), clear(.01, origin=True),
                                 clear(.01, confirmed=1), clear(float('nan'))])
def test_nonordered_or_ambiguous_decisions_rejected(bad):
    with pytest.raises(ValueError):
        review(clear(0.), bad)


def test_raw_clock_can_repeat_without_inflating_confirmation():
    trace = confirmation_trace([1., 1., 1.1, 1.15, 1.2, 1.3],
        ['confirming', 'confirming', 'not_permitted', 'confirming', 'confirming', 'committed'],
        [None, None, 'clearance_lost', None, None, None], .2)
    assert trace['commits'][0]['confirmation_to_commit_s'] == pytest.approx(.15)
    assert trace['resets'] == [dict(time_s=1.1, reason='clearance_lost')]
    gap = confirmation_trace([1., 1.3], ['confirming', 'committed'], [None, None], .2)
    assert gap['commits'][0]['confirmation_to_commit_s'] is None
    assert gap['resets'][0]['reason'] == 'evidence_gap'


def test_jitter_is_one_pass_and_gaps_never_join_actors():
    t = np.arange(7)*.05
    assert list(passages(t, [-2., .1, -.1, .2, 2., -2., 3.], 1.1, .2)) == [(0, 1, 4), (5, 6, 6)]
    assert list(passages([0., .1, .5], [-3., .1, 2.], 1.1, .2)) == []
    assert list(passages([0., .1], [-.1, .1], 1.1, .2)) == []
    with pytest.raises(ValueError):
        list(passages([0., .1], [-3., float('nan')], 1.1, .2))


def test_camera_review_indices_preserve_discontinuous_rows():
    times = np.array([0, .1, .2, .8, .85, .9])
    event = window(times, .85, .2, 'commit', 'planner')
    assert (event['first_row'], event['last_row']) == (3, 5)
    assert intervals(times, np.array([1, 1, 0, 1, 0, 1])) == [(0., .1), (.8, .8), (.9, .9)]


@pytest.mark.parametrize('fault', ['holdout', 'mismatched_actor_case', 'unindexed', 'altered', 'qualification', 'valid'])
def test_development_inputs_must_match_receipt_and_exclusions(tmp_path, fault):
    def ref(name, data):
        path = tmp_path / name
        write(path, data)
        return dict(path=str(path), sha256=sha(path))
    rec = dict(path=str(tmp_path/'file.h5'), sha256='a'*64)
    cell = dict(id='dev', validation_case=dict(sha256='b'*64))
    reg = ref('registration.json', dict(partition='holdout' if fault == 'holdout' else 'development', cells=[cell]))
    entry = dict(id='dev', receipt_path=str(tmp_path/'receipt.json'), recording_directory=str(tmp_path))
    acq = ref('outputs.json', dict(partition='development', registration_sha256=reg['sha256'], cells=[entry]))
    receipt = ref('receipt.json', dict(partition='development', case_id='dev', recording=rec, acquisition_valid=True,
        qualifying_full_milestone=fault == 'qualification', registration_sha256=reg['sha256'],
        acquisition_contract_sha256=acq['sha256'], prospective_case_sha256='b'*64))
    if fault == 'altered':
        (tmp_path/'receipt.json').write_text('{}')
    ref('mode-verdict.json', dict(mode='mode', qualification_credit=False, recording=rec, receipt=receipt, passed=False))
    plan = tmp_path/'study-plan.json'
    write(plan, dict(development_launch=reg, outputs=acq, scenarios=['mode'], qualification_credit=False, head='a'*40))
    ledger = dict(case_ids=['dev'], recording_sha256=[] if fault == 'unindexed' else [rec['sha256']],
                  recordings=[dict(**rec, case_ids=['wrong' if fault == 'mismatched_actor_case' else 'dev'],
                                   metadata_error=None)])
    if fault == 'valid':
        _, _, source = next(sources(plan, ledger))
        assert source['original_passed'] is False and source['recording_sha256'] == rec['sha256']
    else:
        with pytest.raises(ValueError):
            next(sources(plan, ledger))
