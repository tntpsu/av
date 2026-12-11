"""Run registered graders only after native acquisition is stopped."""
from pathlib import Path
import json,socket,subprocess,sys
import h5py
D=Path(__file__).resolve().parent;C=D/'repo'
base=Path(sys.argv[1]).resolve();selected=sys.argv[2:]
with socket.socket() as s:assert s.connect_ex(('127.0.0.1',8000))!=0,'Wait for acquisition to stop'
for name in selected:
    out=base/name;receipt=json.loads((out/'receipt.json').read_text());assert receipt['acquisition_valid']
    cell=receipt['cell'];surface=Path(cell['assets']['native_manifest']).parent/'surface.json'
    cmd=[sys.executable,str(C/'tools/analyze/analyze_exit_yield.py'),receipt['recordings'][0]['path'],
         '--case',cell['case']['id'],'--surface',str(surface),'--regime',cell['regime'],
         '--out-dir',str(out/'assessment')]
    with (out/'assessment-console.log').open('w') as log:
        r=subprocess.run(cmd,cwd=C,stdout=log,stderr=subprocess.STDOUT)
    p=out/'assessment/report.json'
    report=json.loads(p.read_text()) if p.exists() else {'status':'SOURCE_ERROR','failures':[(out/'assessment-console.log').read_text()[-2000:]]}
    diagnostic=[sys.executable,str(C/'tools/analyze/analyze_decision_diagnostics.py'),receipt['recordings'][0]['path'],'--mode','recorded','--output',str(out/'decision-assessment')]
    d=subprocess.run(diagnostic,cwd=C,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (out/'decision-assessment-console.log').write_text(d.stdout)
    if d.returncode:raise RuntimeError(d.stdout)
    diagnosis=json.loads((out/'decision-assessment/report.json').read_text())
    failures=[]
    with h5py.File(receipt['recordings'][0]['path'],'r') as f:
        rows=[json.loads(v) for v in f['control/route_intent_json'][:]]
        diags=[v['decision_diagnostics'] for v in rows]
        actual=[v.decode() for v in f['control/lane_change_reason'][:]]
        if any(v['reason'].startswith('diagnostic_error:') for v in diags):failures.append('diagnostic_error')
        evaluated=[i for i,v in enumerate(diags) if v['outcome']!='unavailable']
        if not evaluated:failures.append('observer_never_evaluated')
        if any(diags[i]['reason']!=actual[i] for i in evaluated):failures.append('actual_reason_disagrees')
        commits=[i for i,v in enumerate(actual) if v=='committed']
        if any(diags[i]['reason']!='committed' or diags[i]['outcome']!='committed' for i in commits):failures.append('commit_diagnostics_missing')
        if cell['case']['id']=='yield_behind' and diagnosis['proposal_gap_pass_navigation_wait_s']<=0:failures.append('navigation_overlap_not_exercised')
        if cell['case']['id']=='no_request' and not any(v['outcome']=='no_requested_maneuver' for v in diags):failures.append('no_request_not_explained')
        if cell['case']['id']=='no_gap' and not any(v['checks'].get('lane_change_current_gap',{}).get('status')=='fail' for v in diags):failures.append('unsafe_gap_not_explained')
    observer=dict(status='PASS' if not failures else 'NOT_MET',failures=failures,
        recorded_frames=len(diags),evaluated_frames=len(evaluated),commits=len(commits),
        current_gap_navigation_overlap_s=diagnosis['proposal_gap_pass_navigation_wait_s'],
        whole_maneuver_feasibility='not_evaluated',earlier_drive_qualified=False)
    (out/'observer-validation.json').write_text(json.dumps(observer,indent=2)+'\n')
    print('ASSESS',name,r.returncode,report['status'],report['failures'],'OBSERVER',observer['status'],failures,flush=True)
    if failures or report['status']!='PASS':raise RuntimeError('Registered design checks not met')
