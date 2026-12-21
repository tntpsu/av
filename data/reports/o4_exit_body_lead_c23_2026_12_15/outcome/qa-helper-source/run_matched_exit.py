from pathlib import Path
import json,subprocess,sys
D=Path(__file__).resolve().parent;B=D/'artifacts/matched-exit-c23';P=D/'repo/venv/bin/python'
from ssd_native_capture import check_source,now,sha
from campaign import next_allowed_start
def read(p):return json.loads(p.read_text())
def state(**kw):
    p=D/'progress.json';r=read(p);r.update(kw);p.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(kw),flush=True)
def run(args,name):
    with (D/name).open('x') as f:subprocess.run([str(P),'-B','-u',*args],cwd=D,stdout=f,stderr=subprocess.STDOUT,check=True)
plan=read(B/'plan.json');check_source(plan)
assert read(D/'progress.json')['status']=='REGISTERED_SAFETY_BASELINE_PASS'
assert read(D/'ci-receipt.json')['status']=='PASS'
assert read(D/'ci-receipt.json')['requested_commit']==plan['baseline_head']
with (D/'matched-execution-contract.json').open('x') as f:
    json.dump(dict(created_at=now().isoformat(),plan_sha256=sha(B/'plan.json'),supervisor_sha256=sha(Path(__file__)),
        stop_on_first_functional_failure=True,protected_window='01:30–05:30 America/New_York',unchanged_original_c12_matched_gates=True),f,indent=2);f.write('\n')
passed=[]
try:
    for cell in plan['cells']:
        t=now();allowed=next_allowed_start(t,cell['duration_s']+240)
        if allowed>t:
            state(status='MATCHED_PREFIX_RETAINED_PROTECTED_WINDOW',earliest_next_start=allowed.isoformat(),matched_cells_passed=passed,active_native_cell=None);raise SystemExit(4)
        name=cell['id'];state(status='MATCHED_EXIT_ACQUISITION',phase='capture',active_native_cell=name,grading_cell=None,matched_cells_passed=passed)
        run(['ssd_native_capture.py',str(B),name],'matched-'+name+'-capture.log')
        state(phase='grade',active_native_cell=None,grading_cell=name)
        run(['assess_matched_exit.py',str(B),name],'matched-'+name+'-grade.log')
        r=read(B/name/'assessment/report.json');assert r['status']=='PASS' and not r['failures']
        passed.append(name);state(matched_cells_passed=passed,grading_cell=None)
    state(status='TARGETED_TRAFFIC_EXIT_AND_CONTROLS_PASS',phase=None,active_native_cell=None,grading_cell=None,
        matched_cells_passed=passed,full_b05_complete=False)
except Exception as e:
    state(status='STOPPED_RETAINED_MATCHED_FAILURE',active_native_cell=None,error=repr(e),matched_cells_passed=passed);raise
