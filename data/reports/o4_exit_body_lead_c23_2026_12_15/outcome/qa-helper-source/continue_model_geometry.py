"""Resume only unacquired cells after the separately registered offline fix."""
from pathlib import Path
import json,subprocess,sys
D=Path(__file__).resolve().parent;C=D/'repo';B=D/'artifacts/holdout-body-lead-c23';P=C/'venv/bin/python'
from ssd_native_capture import check_source,sha,active_remote_connection
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def state(**kw):
    r=read(D/'progress.json');r.update(kw);write(D/'progress.json',r);print(json.dumps(kw),flush=True)
def run(args,name):
    with (D/name).open('x') as f:subprocess.run([str(P),'-B','-u',*args],cwd=D,stdout=f,stderr=subprocess.STDOUT,check=True)
plan=read(B/'plan.json');check_source(plan)
registration=read(D/'geometry-grader-registration.json')
assert registration['plan_sha256']==sha(B/'plan.json')
for p,h in registration['new_helpers_sha256'].items():assert sha(p)==h
assert read(D/'ci-receipt.json')['status']=='PASS'
assert read(D/'ci-receipt.json')['requested_commit']==plan['baseline_head']
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=C,text=True).strip()==plan['baseline_head']
passed=[]
try:
    for cell in plan['cells']:
        name=cell['id'];old=B/'incremental-checks'/(name+'.json');new=B/'incremental-checks-v2'/(name+'.json')
        if (B/name/'receipt.json').exists():
            receipt=read(B/name/'receipt.json');assert receipt['acquisition_valid'] and receipt['cell']==cell
            result=read(old if old.exists() else new)
            assert result['status']=='PASS' and read(B/name/'assessment/report.json')['status']=='PASS'
            assert read(B/name/'storage-admission.json')['plan_sha256']==registration['plan_sha256']
            passed.append(name);continue
        if cell['regime']=='asleep' and active_remote_connection(subprocess.check_output(['pmset','-g','assertions'],text=True)):
            state(status='AWAKE_PASS_ASLEEP_BLOCKED_REMOTE',active_native_cell=None,grading_cell=None,model_cells_passed=passed);raise SystemExit(4)
        state(status='FRESH_MODEL_ACQUISITION',phase='capture',active_native_cell=name,grading_cell=None,model_cells_passed=passed)
        run(['ssd_native_capture.py',str(B),name],'geometry-'+name+'-capture.log')
        state(phase='grade',active_native_cell=None,grading_cell=name)
        run(['assess_holdout.py',str(B),name],'geometry-'+name+'-grade.log')
        run(['check_model_cell_geometry_v2.py',str(B),name],'geometry-'+name+'-model-check.log')
        assert read(new)['status']=='PASS';passed.append(name);state(model_cells_passed=passed,grading_cell=None)
    state(status='INDEPENDENT_MODEL_QUALIFICATION',phase='qualification',active_native_cell=None)
    script="import sys,json;sys.path.insert(0,str(__import__('pathlib').Path('repo').resolve()));from tools.coordination_qualification import qualify;r=qualify(sys.argv[1],sys.argv[2]);print(json.dumps({'status':r['status'],'failures':r.get('failures')}));assert r['status']=='PASS'"
    run(['-c',script,str(B/'plan.json'),str(B/'independent-qualification')],'independent-model-qualification.log')
    run(['audit_anticipation.py',str(B)],'independent-anticipation-coverage.log')
    run(['audit_body_lead_geometry_v2.py',str(B)],'independent-body-lead-coverage.log')
    run(['audit_retained_fast_coverage.py',str(B)],'independent-retained-fast-coverage.log')
    check_source(plan)
    q=read(B/'independent-qualification/qualification.json')
    state(status='MODEL_PASS_READY_FOR_ENABLED',phase=None,grading_cell=None,model_status='PASS',model_cells_passed=passed,
        model_qualification=str(B/'independent-qualification/qualification.json'),model_scored_future_points=sum(c['scored_future_points'] for c in q['cells']),
        native_captures=len(passed),full_b05_complete=False)
except Exception as error:
    state(status='STOPPED_RETAINED_FAILURE',active_native_cell=None,supervisor_error=repr(error));raise
