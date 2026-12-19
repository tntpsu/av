"""Sequential focused baseline; retain failures and never retry unchanged."""
from pathlib import Path
import json,subprocess,sys
D=Path(__file__).resolve().parent;B=D/'artifacts/safety-body-lead-c23';P=D/'repo/venv/bin/python'
sys.path.insert(0,str(D));from ssd_native_capture import check_source,sha,now,active_remote_connection
def read(p):return json.loads(p.read_text())
def state(**kw):
    p=D/'progress.json';v=read(p) if p.exists() else {};v.update(kw);p.write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(kw),flush=True)
def run(args,log):
    with (D/log).open('x') as f:subprocess.run([str(P),'-B','-u',*args],cwd=D,stdout=f,stderr=subprocess.STDOUT,check=True)
plan=read(B/'plan.json');check_source(plan);assert '99 passed' in (D/'safety-grader-checks.log').read_text()
assert '5 passed' in (D/'named-attribution-checks.log').read_text()
assert '5 passed' in (D/'ordinary-flow-checks.log').read_text()
assert read(D/'ci-receipt.json')['status']=='PASS'
assert read(D/'ci-receipt.json')['requested_commit']==plan['baseline_head']
assert read(Path(plan['model_qualification']))['status']=='PASS'
assert read(Path(plan['model_qualification']).parent.parent/'anticipation-coverage.json')['status']=='PASS'
assert read(Path(plan['model_qualification']).parent.parent/'body-lead-coverage.json')['status']=='PASS'
assert read(Path(plan['model_qualification']).parent.parent/'retained-fast-coverage.json')['status']=='PASS'
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=D/'repo',text=True).strip()==plan['baseline_head']
assert not any((B/c['id']).exists() for c in plan['cells'])
with (D/'baseline-execution-contract.json').open('x') as f:
    json.dump(dict(at=now().isoformat(),plan_sha256=sha(B/'plan.json'),supervisor_sha256=sha(Path(__file__)),cells=[c['id'] for c in plan['cells']],candidate_limit=1,stop_on_functional_failure=True),f,indent=2);f.write('\n')
passed=[]
try:
    for cell in plan['cells']:
        name=cell['id']
        if cell['regime']=='asleep' and active_remote_connection(subprocess.check_output(['pmset','-g','assertions'],text=True)):
            state(status='AWAKE_PREFIX_PASS_ASLEEP_BLOCKED_REMOTE',active_native_cell=None,safety_cells_passed=passed);raise SystemExit(4)
        state(status='SAFETY_BASELINE_ACQUISITION',phase='capture',active_native_cell=name,safety_cells_passed=passed)
        run(['ssd_native_capture.py',str(B),name],'safety-'+name+'-capture.log')
        state(phase='grade',active_native_cell=None,grading_cell=name,safety_native_captures=14+len(passed)+1,native_captures=14+len(passed)+1,model_qualification_captures=14)
        run(['assess_safety_with_attribution.py',str(B),name],'safety-'+name+'-grade.log')
        report=read(B/name/'assessment-v3/report.json');assert report['status']=='PASS' and not report['failures']
        passed.append(name);state(safety_cells_passed=passed,grading_cell=None)
    state(status='REGISTERED_SAFETY_BASELINE_PASS',phase=None,active_native_cell=None,safety_cells_passed=passed,full_b05_complete=False,next_phase='Preparation bindings and bounded driver-response diversity')
except Exception as error:
    state(status='STOPPED_RETAINED_BASELINE_FAILURE',active_native_cell=None,safety_cells_passed=passed,error=repr(error));raise
