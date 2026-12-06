"""Finalize only after all training/live processes ended; preserve state history."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,shutil,subprocess,sys
W=Path(__file__).resolve().parent;R=Path('/Users/philtullai/av')
assert (R/'data/segmentation_geometry_candidate_20261205_round8/result.json').exists()
for name in ['archive_session.py','update_memory.py']:
 subprocess.run([sys.executable,str(W/name)],cwd=W.parent,check=True)
report_path=R/'data/reports/o5_perception_precision_2026-12-05.json'
report=json.loads(report_path.read_text());assert report['rounds'][-1]['round']==8
state=json.loads((W/'IN_PROGRESS.json').read_text())
latest=report['rounds'][-1]
state.update(phase='Candidate study and available functional checks recorded; O5 remains active',
 completed_at=datetime.now(ZoneInfo('America/New_York')).isoformat(),training_session_id=None,
 preparation_session_id=None,collection_session_id=None,awake_pairs_session_id=None,final_report_written=True,final_memory_written=True,
 final_report=str(report_path),next=report['next'],offline_candidate_ready=report['rounds'][-1]['status']=='OFFLINE_READY',
 promoted=False,o5_complete=False,
 awake_drives_completed=sum(len(pair['rows']) for pair in report['awake_pairs']),
 last_selected={'round':latest['round'],'checkpoint':latest['selected_checkpoint'],'sha256':latest['selected_checkpoint_sha256'],
                'status':latest['status'],'test_consumed':latest['test_evaluation']=='selected_once',
                'test_worst_left_recall':latest['test']['worst_drive_left_edge_recall'] if latest['test'] else None})
(W/'IN_PROGRESS.json').write_text(json.dumps(state,indent=2)+'\n')
(W/'COMPLETED.json').write_text(json.dumps(state,indent=2)+'\n')
archive=Path(report['raw_artifacts'])/'work';digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for source in W.rglob('*'):
 if not source.is_file() or '__pycache__' in source.parts:continue
 target=archive/source.relative_to(W);target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists() and digest(target)!=digest(source):
  assert source==W/'IN_PROGRESS.json',str(source)
  old=target.with_name('IN_PROGRESS_before_finalize.json');assert not old.exists();shutil.copyfile(target,old)
  shutil.copyfile(source,target)
 elif not target.exists():shutil.copyfile(source,target)
hashes=json.loads((W/'memory-update-hashes.json').read_text())
assert all(digest(R/x['path'])==x['after'] for x in hashes)
old=json.loads((W/'before-final-memory/data/reports/experiment_journal.json').read_text())
new=json.loads((R/'data/reports/experiment_journal.json').read_text());assert new[:len(old)]==old
added=new[len(old):];keys=[x['session_key'] for x in added]
assert len(set(keys))==len(keys) and not set(keys)&{x.get('session_key') for x in old}
assert report['active_checkpoint_unchanged'] and not report['promoted']
assert all(digest(R/name)==sha for name,sha in report['installed_source_sha256'].items())
print(json.dumps({'status':'RECORDED','report':str(report_path),'report_sha256':digest(report_path),
 'new_journal_entries':len(new)-len(old),'latest_round':report['rounds'][-1]['status'],
 'awake_pairs':[(x['verdict']['status'],x['verdict']['completed']) for x in report['awake_pairs']],
 'active_april_unchanged':True,'o5_complete':False},indent=2))
