"""Campaign controls cannot turn a missing return into a cancelled signal pass."""
from copy import deepcopy
import pytest
from grade_design import return_counts, signal_end, prediction_assessment
from departure_evidence import assess
from test_departure_evidence import evidence


@pytest.mark.parametrize('fault', [None, 'missing_return', 'wrong_count', 'late_refusal', 'failed_audit'])
def test_registered_physical_outcome_counts_are_required(fault):
    case = dict(expected_purpose_returns=1, expected_late_refusals=0)
    proof = dict(status='PASS', accepted=[dict(source_time_s=157.)], declined=[])
    if fault == 'missing_return': proof['accepted'] = []
    if fault == 'wrong_count': proof['accepted'] *= 2
    if fault == 'late_refusal': proof['declined'] = [{}]
    if fault == 'failed_audit': proof['status'] = 'FAIL'
    assert return_counts(case, proof)['status'] == ('PASS' if fault is None else 'NOT_MET')


def test_return_signal_uses_verified_current_purpose_epoch_without_cooldown_substitution():
    case = dict(return_expectation='return', expected_commits=1)
    proof = dict(status='PASS', accepted=[dict(source_time_s=157.)])
    mechanism = dict(completion_frame=2)
    assert signal_end(case, {}, mechanism, proof, [155., 160., 165.]) == 157.
    for bad in [dict(status='FAIL', accepted=proof['accepted']), dict(status='PASS', accepted=[])]:
        with pytest.raises(ValueError): signal_end(case, {}, mechanism, bad, [155., 160., 165.])
    assert signal_end(dict(return_expectation='continuation', expected_commits=1), {}, mechanism, {}, [155., 160., 165.]) == 165.
    assert signal_end(dict(return_expectation='hold', expected_commits=0), dict(signal_end_time_s=195.), {}, {}, []) == 195.


@pytest.mark.parametrize('fault', [None, 'wrong_final_lane', 'missing_recovery_forecasts'])
def test_return_preserves_whole_drive_origin_tail_and_scored_recovery(fault):
    value = evidence()
    value['case'].update(expected_final_offset_m=0., required_forecast_roles=['executed_commit', 'executed_recovery'])
    value['own_offset'][:] = 0.
    value['forecasts'][1]['role'] = 'executed_recovery'
    if fault == 'wrong_final_lane': value['own_offset'][-1] = 3.6
    if fault == 'missing_recovery_forecasts': value['forecasts'][1]['role'] = 'executed_continuation'
    result = assess(**value)
    assert result['status'] == ('PASS' if fault is None else 'NOT_MET'), result


def test_prediction_prerequisite_error_remains_ungraded_failure(tmp_path, monkeypatch):
    import grade_design
    def unavailable(*args, **kwargs):
        raise ValueError('Complete physical return/continuation proof required')
    monkeypatch.setattr(grade_design, 'predict', unavailable)
    model, forecasts = prediction_assessment(tmp_path / 'source.h5', tmp_path,
        dict(validation_case='frozen-case', validation_case_sha256='frozen-hash'))
    assert model['status'] == 'NOT_MET' and model['evaluation_complete'] is False
    assert forecasts == [] and model['independent_qualification_credit'] is False
    assert model['error'] == 'Complete physical return/continuation proof required'


@pytest.mark.parametrize('status', ['PASS', 'NOT_MET'])
def test_prediction_outcome_and_every_forecast_are_preserved(tmp_path, monkeypatch, status):
    import json
    import grade_design
    original = dict(status=status, violations=17 if status == 'NOT_MET' else 0)
    forecasts = [dict(role='executed_recovery', scored_points=241), dict(role='executed_commit', scored_points=7)]
    def actual(*args, **kwargs):
        (tmp_path / 'report.json').write_text(json.dumps(dict(forecasts=forecasts)))
        return original
    monkeypatch.setattr(grade_design, 'predict', actual)
    model, observed = prediction_assessment(tmp_path / 'source.h5', tmp_path,
        dict(validation_case='frozen-case', validation_case_sha256='frozen-hash'))
    assert model is original and observed == forecasts
