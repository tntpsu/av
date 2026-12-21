from pathlib import Path
import json,sys,subprocess
D=Path(__file__).resolve().parent;C=D/'repo';P=C/'venv/bin/python'
B=D/'artifacts/holdout-body-lead-c23-final'
from ssd_native_capture import check_source,sha,active_remote_connection
from acquisition_lineage import validate
def read(p):return json.loads(p.read_text())
def state(**kw):
    p=D/'progress.json';r=read(p);r.update(kw);p.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(kw),flush=True)
def run(args,name):
    with (D/name).open('x') as f:subprocess.run([str(P),'-B','-u',*args],cwd=D,stdout=f,stderr=subprocess.STDOUT,check=True)
plan=read(B/'plan.json');check_source(plan);passed=[];retained=[]
assert read(D/'ci-receipt.json')['status']=='PASS'
try:
    for cell in plan['cells']:
        name=cell['id'];base=Path(plan['acquisition_lineage'][name]['plan']).parent
        if not (base/name/'receipt.json').exists():
            if cell['regime']=='asleep' and active_remote_connection(subprocess.check_output(['pmset','-g','assertions'],text=True)):
                state(status='AWAKE_PREFIX_PASS_ASLEEP_BLOCKED_REMOTE',active_native_cell=None,model_cells_passed=passed);raise SystemExit(4)
            state(status='FRESH_MODEL_ACQUISITION',phase='capture',active_native_cell=name,grading_cell=None,model_cells_passed=passed)
            run(['ssd_native_capture.py',str(base),name],'native-final-'+name+'-capture.log')
            state(phase='grade',active_native_cell=None,grading_cell=name)
            run(['assess_holdout.py',str(base),name],'native-final-'+name+'-grade.log')
            run(['check_model_cell_native.py',str(base),name],'native-final-'+name+'-model-check.log') if not name.endswith('_lead_retention_control') else subprocess.run(
                [str(P),'-B','check_model_cell_native.py',str(base),name],cwd=D,
                stdout=(D/('native-final-'+name+'-model-check.log')).open('x'),stderr=subprocess.STDOUT,check=False)
        receipt=read(base/name/'receipt.json');validate(plan,cell,receipt,base/name)
        assert read(base/name/'assessment/report.json')['status']=='PASS'
        checks=[base/'incremental-checks-native'/(name+'.json'),base/'incremental-checks-v3'/(name+'.json'),base/'incremental-checks-v2'/(name+'.json'),base/'incremental-checks'/(name+'.json')]
        result=read(next(p for p in checks if p.exists()))
        if result['status']!='PASS':
            assert name.endswith('_lead_retention_control')
            assert result['failures']==['native_occupied_old_lane_lead_retained'] and not result['envelope_violations']
            assert all(v for k,v in result['checks'].items() if k!='native_occupied_old_lane_lead_retained')
            retained.append(dict(id=name,original_extra_status='NOT_MET',reason='Exact dense control leaves radar visibility cone before the required extra half-second coverage. Original base physical/model gates all pass; extra failure retained, new positive family mandatory.'))
        passed.append(name);state(model_cells_passed=passed,retained_extra_failures=retained,active_native_cell=None,grading_cell=None)
    state(status='INDEPENDENT_MODEL_QUALIFICATION',phase='qualification',active_native_cell=None)
    run(['qualify_with_lineage.py',str(B)],'native-final-model-qualification.log')
    run(['audit_anticipation.py',str(B)],'native-final-anticipation-coverage.log')
    run(['audit_native_body_lead.py',str(B)],'native-final-body-lead-coverage.log')
    run(['audit_retained_fast_coverage.py',str(B)],'native-final-retained-fast-coverage.log')
    q=read(B/'independent-qualification/qualification.json');assert q['status']=='PASS'
    check_source(plan)
    state(status='MODEL_PASS_READY_FOR_ENABLED',phase=None,grading_cell=None,model_status='PASS',
        model_qualification=str(B/'independent-qualification/qualification.json'),model_cells_passed=passed,
        model_scored_future_points=sum(c['scored_future_points'] for c in q['cells']),native_captures=len(passed),retained_extra_failures=retained,full_b05_complete=False)
except Exception as e:
    state(status='STOPPED_RETAINED_FAILURE',active_native_cell=None,supervisor_error=repr(e));raise
