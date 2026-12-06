"""Publish only independently qualified captures; retain every excluded attempt outside the pool."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,math,shutil,socket,subprocess,sys
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
s=json.loads((W/'state.json').read_text());audit=json.loads((W/'matrix-audit.json').read_text());receipt_path=W/'activation/receipt.json';receipt=json.loads(receipt_path.read_text())
assert audit['status']=='PASS' and audit['cells']==78
assert receipt['status']=='AWAITING_VISUAL_REVIEW_AND_PUBLICATION' and receipt['default_probes']['status']=='PASS'
assert all(row['checkpoint_override'] is False and row['model_proof']['segmentation_checkpoint_resolved_path']==str((R/'data/segmentation_dataset/checkpoints/segnet_best.pt').resolve()) for row in receipt['default_probes']['default_probes'])
visual=json.loads((W/'activation/visual-review.json').read_text());assert visual['status']=='PASS'
assert sha(R/'data/segmentation_dataset/checkpoints/segnet_best.pt')==s['candidate_sha256']
assert sha(R/'config/av_stack_config.yaml')==s['config_sha256']
with socket.socket() as sock:assert sock.connect_ex(('127.0.0.1',8000))!=0
records=[Path(x['recording']) for x in audit['matrix']]+[Path(x['recording']) for x in receipt['default_probes']['default_probes']]
assert len(records)==len(set(records))==80
published=[]
for source in records:
 target=R/'data/recordings'/source.name;h=sha(source)
 if target.exists():assert sha(target)==h,'Existing recording name collision'
 else:shutil.copy2(source,target)
 assert sha(target)==h
 published.append({'source':str(source),'path':str(target),'sha256':h,'bytes':target.stat().st_size})
(W/'published-recordings.json').write_text(json.dumps(published,indent=2)+'\n')
# The canonical history tool appends using its unchanged scorer, then refreshes the operator report.
cmd=[str(R/'venv/bin/python'),'tools/analyze/suite_history.py','record',*[p['path'] for p in published]]
with (W/'suite-history-record.log').open('w') as log:rc=subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT,timeout=1200).returncode
assert rc==0
with (W/'suite-history-report.json').open('w') as output:rc=subprocess.run([str(R/'venv/bin/python'),'tools/analyze/suite_history.py','report','--json'],cwd=R,stdout=output,timeout=120).returncode
history=json.loads((W/'suite-history-report.json').read_text());assert rc==0,history['summary']
assert all(not history['summary'][k] for k in ['regressions','layer_drops','contract_fails','stale']),history['summary']
# Reuse the project's verbatim selector; prove each consumer sees candidate footage.
sys.path.insert(0,str(W.parent))
from check_production_freshness import latest_per_track
import h5py
latest=latest_per_track(str(R/'data/recordings'));freshness={};published_paths={x['path'] for x in published}
for tid,_,_ in json.loads((W/'registry.json').read_text()):
 path=Path(latest[tid]);assert str(path) in published_paths,tid
 with h5py.File(path,'r') as f:
  metadata=json.loads(f.attrs['metadata']);assert metadata['segmentation_checkpoint_loaded'] is True and metadata['segmentation_checkpoint_sha256']==s['candidate_sha256'],tid
  freshness[tid]={'recording':str(path),'mtime':path.stat().st_mtime,'model_sha256':metadata['segmentation_checkpoint_sha256'],'frames':len(f['vehicle/unity_time'])}
assert len(freshness)==39
(W/'production-freshness-after.json').write_text(json.dumps(freshness,indent=2)+'\n')
receipt.update(status='PROMOTED',promoted_at=datetime.now(ZoneInfo('America/New_York')).isoformat(),published_recordings=len(published),visual_review=visual)
receipt_path.write_text(json.dumps(receipt,indent=2,default=str)+'\n')
s.update(phase='PROMOTED; O5 registered both-regime coverage complete',promoted=True,o5_registered_criteria_met=True,candidate_cells_passed=78,active_cell=None,next=['O4 exits and on-ramp merges; no speed expansion','Preserve map/GT and rear-sensing limitations'])
(W/'state.json').write_text(json.dumps(s,indent=2)+'\n')
print(json.dumps({'status':'PROMOTED','published':len(published),'history':history['summary']},indent=2))
