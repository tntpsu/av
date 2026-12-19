"""Read-only summaries and byte verification after all native captures finish."""
from pathlib import Path
import hashlib,json,socket,subprocess
D=Path(__file__).resolve().parent;C=(D/'repo').resolve();A=D/'artifacts'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2);f.write('\n')
with socket.socket() as s:assert s.connect_ex(('127.0.0.1',8000))!=0,'No verification during acquisition'
progress=read(D/'progress.json');assert progress['status']=='TARGETED_TRAFFIC_EXIT_AND_CONTROLS_PASS'
qpath=A/'holdout-body-lead-c23-final/independent-qualification/qualification.json';q=read(qpath)
assert q['status']=='PASS' and len(q['cells'])==14
safety=A/'safety-body-lead-c23';matched=A/'matched-exit-c23'
cases=[]
for root in [safety,matched]:
    plan=read(root/'plan.json')
    for cell in plan['cells']:
        folder=root/cell['id'];report=folder/('assessment-v3/report.json' if root==safety else 'assessment/report.json')
        r=read(report);assert r['status']=='PASS' and not r['failures']
        physical=r['physical'];detail=read(folder/'coordination-driving-evidence.json') if root==matched else None
        cases.append(dict(id=cell['id'],phase='safety' if root==safety else 'matched',status=r['status'],
            mode=cell.get('coordination_mode',cell['case'].get('coordination_mode')),regime=cell['regime'],
            physical_exit=physical['physical_exit_completed'],camera_pct=physical['native_moving_camera_availability_pct'],
            empirical_three_sigma_pct=physical['empirical_three_sigma_pct'],
            commits=physical['scenario_evidence']['commit_frames'],aborts=physical['scenario_evidence']['abort_frames'],
            supported_coordinated_commit_audits=r.get('supported_coordinated_commit_audits'),detail=detail,
            original_report=str(report),original_report_sha256=sha(report),receipt=str(folder/'receipt.json'),
            receipt_sha256=sha(folder/'receipt.json')))
assert len(cases)==18
# Check every original current runtime input; never execute archived snapshots.
local=read(D/'local-check-receipt.json');assert local['status']=='PASS'
for p,h in local['tested_source_sha256'].items():assert sha(p)==h,p
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=C,text=True).strip()==local['requested_commit']
assert subprocess.check_output(['git','status','--porcelain'],cwd=C,text=True).strip()=='?? venv'
plans=[A/'holdout-body-lead-c23/plan.json',A/'holdout-body-lead-c23-visibility/plan.json',
       A/'holdout-body-lead-c23-native/plan.json',A/'holdout-body-lead-c23-final/plan.json',safety/'plan.json',matched/'plan.json']
pins={}
for p in plans:
    for path,h in read(p)['source_sha256'].items():
        assert path not in pins or pins[path]==h
        pins[path]=h
for p,h in pins.items():assert sha(p)==h,p
print('SOURCE_PINS_VERIFIED',len(pins),flush=True)
roots=[A/'holdout-body-lead-c23',A/'holdout-body-lead-c23-visibility',A/'holdout-body-lead-c23-native',safety,matched]
items={};raw=[]
for base in roots:
    for p in base.glob('*/receipt.json'):
        receipt=read(p);assert receipt['acquisition_valid'] and not receipt['failures']
        assert len(receipt['recordings'])==1
        raw.extend(receipt['recordings'])
        for e in receipt['recordings']+receipt['sidecar_artifacts']:
            assert e['path'] not in items or items[e['path']]==e['sha256']
            assert sha(e['path'])==e['sha256'],e['path']
            items[e['path']]=e['sha256']
        print('VERIFIED',base.name,receipt['cell']['id'],flush=True)
assert len(raw)==33 and len({r['sha256'] for r in raw})==33
retained=read(D/'native-control-registration.json')['retired_two_actor_control']
failed=read(retained['receipt'])['recordings'][0]['sha256']
qualraw={read(A/'holdout-body-lead-c23-final'/c['id']/'receipt.json')['recordings'][0]['sha256'] for c in q['cells']}
assert len(qualraw)==14 and failed not in qualraw
ledger=dict(status='VERIFIED',raw_count=len(raw),artifact_count=len(items),raw_recordings=raw,
    items=[dict(path=p,sha256=h) for p,h in sorted(items.items())],source_pins_verified=len(pins),
    pickle_payloads_only_hashed_never_loaded=True,failed_two_actor_control_excluded_from_qualification=True)
write(D/'retained-artifacts.json',ledger)
body=read(qpath.parent.parent/'body-lead-coverage.json')
summary=dict(status='TARGETED_PASS',runtime_head=local['requested_commit'],implementation=local['runtime_implementation_commit'],
    model_status='PASS',model_cells=14,correlated_future_points=sum(c['scored_future_points'] for c in q['cells']),
    model_qualification=str(qpath),model_qualification_sha256=sha(qpath),envelope_violations=0,
    native_body_lead_coverage=[dict(id=c['id'],native_epochs=len(c['native_epochs']),span_s=c['span_s']) for c in body['cells']],
    runtime_ci=read(D/'ci-receipt.json'),safety_cases=14,matched_cases=4,cases=cases,
    minimum_camera_pct=min(c['camera_pct'] for c in cases),
    minimum_empirical_three_sigma_pct=min(v for c in cases for v in c['empirical_three_sigma_pct'].values()),
    retained_raw=33,retained_artifacts=len(items),
    retained_qa_failures=['Exact-zero geometry assertion corrected offline with original helpers/logs retained',
        'Original dense source-start coverage remains NOT_MET; native cone kept unchanged',
        'Two-front-actor control NOT_MET for missing rear/ego-following coverage; asleep arm unrun, no qualification credit',
        'Ambiguous clear-body unit expectation corrected at an unambiguously clear position, no helper/physical-predicate change'],
    full_b05_complete=False,release_status='DRAFT_NOT_PROMOTED',
    remaining=['Genuine own-lane follower hazard remains unexercised',
        'Bind multi-lane and curved exit preparation','Separate frozen full highway matrix',
        'Bounded surrounding-driver reactions with matching prediction/uncertainty, before on-ramp expansion'],
    assistance=['Camera lane feedback and mapped planning/localization','Ground-truth simulator front/side/rear traffic assistance'],
    recovery_scope='Scripted post-commit recovery is original-owner parity outside the new fixed-desired-speed model domain')
write(D/'outcome-summary.json',summary)
print(json.dumps({k:summary[k] for k in ['status','model_cells','correlated_future_points','safety_cases','matched_cases','minimum_camera_pct','minimum_empirical_three_sigma_pct','retained_raw','retained_artifacts']}),flush=True)
