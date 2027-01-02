"""Control-only sequence of frozen capture/grade tools; no new acceptance logic."""
from pathlib import Path
import subprocess
import sys
import json
import hashlib
import re

D = Path(__file__).resolve().parent
C = D / 'repo'
BASE = D / 'artifacts/holdout-body-lead-c23'
P = C / 'venv/bin/python'

def read(p):
    return json.loads(p.read_text())

def status(**kw):
    p = D / 'progress.json'
    data = read(p)
    data.update(kw)
    p.write_text(json.dumps(data, indent=2) + '\n')
    print(json.dumps(kw), flush=True)

def run(args, log):
    with (D / log).open('x') as f:
        subprocess.run([str(P), '-B', '-u', *args], cwd=D,
                       stdout=f, stderr=subprocess.STDOUT, check=True)

plan = read(BASE / 'plan.json')
ci = read(D / 'ci-receipt.json')
local = read(D / 'local-check-receipt.json')
assert local['status'] == 'PASS'
assert ci['status'] in ('PASS', 'IN_PROGRESS')
assert ci['requested_commit'] == local['requested_commit'] == plan['baseline_head']
assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=C, text=True).strip() == plan['baseline_head']
resume = '--resume-after-remote-pause' in sys.argv
if resume:
    previous = read(D / 'progress.json')
    assert previous['status'] == 'AWAKE_PASS_ASLEEP_BLOCKED_REMOTE'
    original = read(D / 'supervisor-contract.json')
    assert original['supervisor_sha256'] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert original['plan_sha256'] == hashlib.sha256((BASE / 'plan.json').read_bytes()).hexdigest()
else:
    assert not any((BASE / cell['id']).exists() for cell in plan['cells'])
contract = dict(plan=str(BASE / 'plan.json'),
                plan_sha256=hashlib.sha256((BASE / 'plan.json').read_bytes()).hexdigest(),
                supervisor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                cells=[c['id'] for c in plan['cells']],
                pause_rule='Before the first unacquired asleep cell, retain the valid awake prefix if active Jump Desktop sleep assertions remain. Resume only this unchanged source and unique unacquired cells; no functional retry.',
                policy='Local code checks precede shadow-only acquisition; exact-head hosted CI may finish concurrently. CI PASS and all twelve model checks remain prerequisites for enabled driving. Sequential acquisition then full frozen physical/source/model grading. Stop on first failure. No retries.')
if not resume:
    with (D / 'supervisor-contract.json').open('x') as f:
        json.dump(contract, f, indent=2)
        f.write('\n')
passed = []
try:
    for cell in contract['cells']:
        if (BASE / cell).exists():
            assert resume, 'A fresh sequence cannot overwrite an acquired cell'
            receipt = read(BASE / cell / 'receipt.json')
            result = read(BASE / 'incremental-checks' / (cell + '.json'))
            grade = read(BASE / cell / 'assessment/report.json')
            assert receipt['acquisition_valid'] and result['status'] == grade['status'] == 'PASS'
            assert read(BASE / cell / 'storage-admission.json')['plan_sha256'] == contract['plan_sha256']
            passed.append(cell)
            continue
        if cell.startswith('asleep_'):
            power = subprocess.check_output(['pmset', '-g', 'assertions'], text=True)
            active = [line for line in power.splitlines() if 'Jump' in line and
                      ('PreventSystemSleep' in line or 'PreventUserIdleSystemSleep' in line)]
            if active:
                status(status='AWAKE_PASS_ASLEEP_BLOCKED_REMOTE', phase='awaiting_remote_disconnect',
                       active_native_cell=None, grading_cell=None, model_cells_passed=passed,
                       native_captures=len(passed), remote_assertions=active)
                raise SystemExit(0)
        status(status='FRESH_MODEL_ACQUISITION', phase='capture', active_native_cell=cell,
               grading_cell=None, model_cells_passed=passed)
        run(['ssd_native_capture.py', str(BASE), cell], cell + '-capture.log')
        status(phase='grade', active_native_cell=None, grading_cell=cell,
               native_captures=len(passed) + 1)
        run(['assess_holdout.py', str(BASE), cell], cell + '-grade.log')
        run(['check_model_cell.py', str(BASE), cell], cell + '-model-check.log')
        result = read(BASE / 'incremental-checks' / (cell + '.json'))
        assert result['status'] == 'PASS', result
        passed.append(cell)
        status(model_cells_passed=passed, grading_cell=None)
    status(status='INDEPENDENT_MODEL_QUALIFICATION', phase='qualification', active_native_cell=None)
    script = "import sys,json;sys.path.insert(0,str(__import__('pathlib').Path('repo').resolve()));from tools.coordination_qualification import qualify;r=qualify(sys.argv[1],sys.argv[2]);print(json.dumps(r,indent=2));assert r['status']=='PASS',r.get('failures')"
    run(['-c', script, str(BASE / 'plan.json'), str(BASE / 'independent-qualification')],
        'independent-model-qualification.log')
    run(['audit_anticipation.py', str(BASE)], 'independent-anticipation-coverage.log')
    run(['audit_body_lead.py', str(BASE)], 'independent-body-lead-coverage.log')
    qpath = BASE / 'independent-qualification/qualification.json'
    q = read(qpath)
    assert q['status'] == 'PASS'
    status(status='MODEL_PASS_READY_FOR_ENABLED', phase=None, model_status='PASS',
           model_qualification=str(qpath),
           model_scored_future_points=sum(c['scored_future_points'] for c in q['cells']),
           active_native_cell=None)
except Exception as error:
    status(status='STOPPED_RETAINED_FAILURE', supervisor_error=repr(error))
    raise
