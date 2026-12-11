"""Selected historical counterfactuals; never launches native simulation."""
from pathlib import Path
import hashlib,json,sys
import h5py

A=Path(__file__).resolve().parent;R=A/'repo'
sys.path.insert(0,str(R))
from tools.coupled_exit_assessment import analyze

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

prior=A.parent/'highway-rule-review-20261210'
published=json.loads((prior/'published-observer-recordings.json').read_text())
paths=set()
import subprocess
for name in subprocess.check_output(['git','ls-files'],cwd=R,text=True).splitlines():
    p=R/name
    if not name.startswith('data/reports/') and p.suffix in {'.py','.yaml','.yml','.json','.sh','.cs','.asmdef'}:
        paths.add(p)
for name in ('behavior/maneuver_assessment.py','behavior/matching_reference.py',
             'tools/coupled_exit_assessment.py','tools/analyze/analyze_coupled_exit.py',
             'tests/test_maneuver_assessment.py','tests/test_coupled_exit_replay.py'):
    paths.add(R/name)
paths.add(Path(__file__).resolve())
freeze={str(p):sha(p) for p in sorted(paths)}
plan=dict(purpose='offline reference assessment design; historical recordings only',
          baseline='f057bb2434135ee51d4a7d756b4d010d17a7eb76',source_sha256=freeze,cells=[])
for record in published['recordings']:
    path=Path(record['published']);assert sha(path)==record['sha256']
    with h5py.File(path,'r') as f:
        n=len(f['control/route_intent_json'])
        frames={0,n//2,n-1};last=-1e9;prior_key=None
        for i,value in enumerate(f['control/route_intent_json'][:]):
            row=json.loads(value);y=row.get('yield_plan') or {}
            if y.get('cap_mps') is None or row.get('state') not in ('approach','prepare_exit'):continue
            key=(row.get('state'),y.get('state'),y.get('target_gap_currently_safe'))
            now=row['time_s']
            if key!=prior_key or now-last>=1.0:
                frames.add(i);last=now
            prior_key=key
    plan['cells'].append(dict(id=record['cell'],recording=str(path),sha256=record['sha256'],frames=sorted(frames)))
(A/'artifacts/reference-replay-c2-plan.json').write_text(json.dumps(plan,indent=2)+'\n')
summary=[]
for cell in plan['cells']:
    report=analyze(cell['recording'],frames=cell['frames'],output=A/'reference-c2'/cell['id'])
    counts={}
    for row in report['results']:
        status=row['assessment']['profile_result'];counts[status]=counts.get(status,0)+1
    assert report['source_sha256']==cell['sha256']
    summary.append(dict(id=cell['id'],counts=counts,selected_frames=len(cell['frames']),
        source_sha256=report['source_sha256'],evidence_scope=report['evidence_scope']))
    print(cell['id'],counts,flush=True)
assert all(sha(p)==h for p,h in freeze.items())
old=json.loads((prior/'artifacts/observer-c1/plan.json').read_text())
assert all(sha(p)==h for p,h in old['source_sha256'].items())
(A/'reference-c2/summary.json').write_text(json.dumps(dict(status='ANALYZED',cells=summary,
    old_frozen_sources_preserved=len(old['source_sha256']),current_frozen_sources=len(freeze),
    fresh_driving_credit=False,whole_maneuver_feasibility='not_evaluated'),indent=2)+'\n')
