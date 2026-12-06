"""Summarize archived first attempts without rebucketing invalid runs."""
import hashlib,json,h5py,math
from datetime import datetime
from pathlib import Path
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent
reg=json.loads((W/'o5-registry-cases.json').read_text());attempts={}
first=W/'o5-broader-20261205-phase1'
if (first/'results.json').exists():
 attempts[first.name]={'verdict':json.loads((first/'verdict.json').read_text()),'cells':json.loads((first/'results.json').read_text())}
for p in sorted(W.glob('o5-broader-20261205-phase*-awake-*')):
 if (p/'results.json').exists():
  attempts[p.name]={'verdict':json.loads((p/'verdict.json').read_text()) if (p/'verdict.json').exists() else {'verdict':'RUNNING'},'cells':json.loads((p/'results.json').read_text())}

prior=json.loads((R/'data/reports/o5_remaining_coverage_2026-12-05.json').read_text())['attempts']['o5-coverage-20261205-round2']['cells']
valid={}
for row in prior:
 row=dict(row)
 with h5py.File(row['recording'],'r') as f:
  tid=(json.loads(f.attrs['metadata']).get('recording_provenance') or {}).get('track_id')
 if tid not in {r[0] for r in reg}:raise ValueError('Prior recording has no registered identity')
 row['reported_track_alias']=row['track'];row['track']=tid
 if row['valid'] and row['coverage_pass'] and row['scenario_gate_exit']<2:valid[(tid,row['regime'])]=row
for attempt in attempts.values():
 for row in attempt['cells']:
  if row.get('valid') and row.get('quality_pass'):valid[(row['track'],row['regime'])]=row
assert all(tid in {r[0] for r in reg} for tid,regime in valid),'Unregistered alias in accepted coverage'
missing=[{'track':tid,'regime':regime} for tid,_,_ in reg for regime in ['awake','asleep'] if (tid,regime) not in valid]
report={'schema':'o5_broader_coverage_v1','written_at':datetime.now().isoformat(),'status':'PASS' if not missing else 'INCOMPLETE','registry_cases':len(reg),
 'valid_cells':len(valid),'awake_passes':sum(k[1]=='awake' for k in valid),'asleep_passes':sum(k[1]=='asleep' for k in valid),
 'missing_cells':missing,'attempts':attempts,'prior_lane_change_evidence':'data/reports/o5_remaining_coverage_2026-12-05.json','normalized_prior_cells':[row for row in valid.values() if 'reported_track_alias' in row],
 'warnings':[{'track':tid,'regime':regime,'recording':row['recording'],'ids':row['lint'].get('warn_ids',[])} for (tid,regime),row in valid.items() if row['lint']['WARN']],
 'minimum_perception':min(row['layers']['Perception'] for row in valid.values()),'minimum_layer':min(min(row['layers'].values()) for row in valid.values()),
 'active_checkpoint_sha256':hashlib.sha256((R/'data/segmentation_dataset/checkpoints/segnet_best.pt').read_bytes()).hexdigest(),
 'default_config_sha256':hashlib.sha256((R/'config/av_stack_config.yaml').read_bytes()).hexdigest(),
 'display_constraint':'User requested awake tests only while using the Mac; asleep gaps are pending, not passed.'}
def canonical(value):
 if isinstance(value,float) and not math.isfinite(value):return None
 if isinstance(value,dict):return {k:canonical(v) for k,v in value.items()}
 if isinstance(value,list):return [canonical(v) for v in value]
 return value
report['json_encoding']='Unmeasured nonfinite diagnostics encoded as null; raw attempt files preserved'
report=canonical(report)
(W/'o5_broader_coverage_2026-12-05.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:report[k] for k in ['status','registry_cases','valid_cells','awake_passes','asleep_passes','minimum_perception','minimum_layer']},indent=2))
