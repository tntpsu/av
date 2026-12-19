"""A corrected scorer cannot replace its source owner or waive pending checks."""
from copy import deepcopy
import pytest
from grading_registration import REQUIRED_STEPS, validate_ci


@pytest.mark.parametrize('fault', [None, 'head', 'query_head', 'repo', 'run_pending',
    'run_failed', 'no_jobs', 'job_run', 'job_pending', 'job_failed', 'missing_step',
    'step_pending', 'step_failed'])
def test_exact_head_all_final_steps_required(fault):
    head = 'a' * 40
    ci = dict(head_sha=head, verification_query=dict(commit_sha=head, repo_full_name='tntpsu/av'),
        workflow_run=dict(id=335, status='completed', conclusion='success'),
        jobs=[dict(run_id=335, status='completed', conclusion='success',
            steps=[dict(name=s, status='completed', conclusion='success') for s in sorted(REQUIRED_STEPS)])])
    if fault == 'head': ci['head_sha'] = 'b' * 40
    if fault == 'query_head': ci['verification_query']['commit_sha'] = 'b' * 40
    if fault == 'repo': ci['verification_query']['repo_full_name'] = 'wrong/repo'
    if fault == 'run_pending': ci['workflow_run']['status'] = 'in_progress'
    if fault == 'run_failed': ci['workflow_run']['conclusion'] = 'failure'
    if fault == 'job_run': ci['jobs'][0]['run_id'] = 334
    if fault == 'job_pending': ci['jobs'][0]['status'] = 'in_progress'
    if fault == 'job_failed': ci['jobs'][0]['conclusion'] = 'failure'
    if fault == 'missing_step': ci['jobs'][0]['steps'].pop()
    if fault == 'step_pending': ci['jobs'][0]['steps'][0]['status'] = 'pending'
    if fault == 'step_failed': ci['jobs'][0]['steps'][0]['conclusion'] = 'failure'
    if fault == 'no_jobs': ci['jobs'] = []
    original = deepcopy(ci)
    if fault is None:
        assert validate_ci(ci, head) == ci
    else:
        with pytest.raises(AssertionError): validate_ci(ci, head)
    assert ci == original
