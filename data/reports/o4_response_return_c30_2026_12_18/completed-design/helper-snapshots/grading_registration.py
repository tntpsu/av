"""Separate, immutable offline grading owner for unchanged D3 acquisitions."""
from pathlib import Path
import json
import subprocess
import ssd_native_capture_lensfix as capture

D = Path(__file__).resolve().parent
RUNTIME = '1ab4b929ebeb08d0d00650c66a02eb380aa0c427'
GRADER = 'ec4a9e8086d9803c706bfec29f8bf9e5dac2ae28'
REQUIRED_STEPS = {'Run tests and coverage', 'Run solve-timing tests in isolation',
    'Scoring regression check', 'Verify platform guards before the full suite',
    'Enforce script runbook updates', 'Build exact actor motion kernel'}


def validate_ci(ci, head):
    assert ci['head_sha'] == ci['verification_query']['commit_sha'] == head
    assert ci['verification_query']['repo_full_name'] == 'tntpsu/av'
    run = ci['workflow_run']
    assert run['status'] == 'completed' and run['conclusion'] == 'success'
    jobs = ci['jobs']
    assert jobs and all(j['run_id'] == run['id'] and j['status'] == 'completed'
                       and j['conclusion'] == 'success' for j in jobs)
    steps = [s for j in jobs for s in j['steps']]
    assert REQUIRED_STEPS <= {s['name'] for s in steps}
    assert all(s['status'] == 'completed' and s['conclusion'] == 'success' for s in steps)
    return ci


def check_registration(base):
    plan_path = D / 'grading-plan.json'
    plan = json.loads(plan_path.read_text())
    freeze = json.loads((D / 'grading-freeze.json').read_text())
    assert plan['status'] == 'FROZEN_CORRECTED_DEVELOPMENT_GRADING'
    assert capture.sha(plan_path) == freeze['plan_sha256']
    assert base.resolve() == Path(plan['acquisition_base']).resolve()
    original = json.loads((base / 'plan.json').read_text())
    assert original['status'] == 'FROZEN_SELECTIVE_DESIGN'
    assert capture.sha(base / 'plan.json') == plan['acquisition_plan_sha256']
    assert original['head_sha'] == original['runtime_head_sha'] == plan['runtime_head_sha'] == RUNTIME
    assert plan['grader_head_sha'] == GRADER
    assert plan['case_ids'] == [c['id'] for c in original['cells']]
    assert plan['independent_qualification_credit'] is False
    assert plan['new_exit_authority'] is False and plan['fresh_capture_credit_for_regrading'] is False
    capture.check_source(original)
    capture.check_source(plan)
    for name, head in [('repo', RUNTIME), ('grader-repo', GRADER)]:
        root = (D / name).resolve()
        assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip() == head
        assert not subprocess.check_output(['git', 'diff', 'HEAD', '--name-only'], cwd=root, text=True).strip()
    for key, head in [('runtime_ci', RUNTIME), ('grader_ci', GRADER)]:
        validate_ci(json.loads(Path(plan[key]).read_text()), head)
    for e in plan['preserved_original_reports']:
        assert capture.sha(e['path']) == e['sha256']
        assert json.loads(Path(e['path']).read_text())['status'] == e['status']
    return plan
