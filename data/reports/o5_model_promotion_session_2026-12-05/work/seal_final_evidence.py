"""Final read-back of installed state and immutable evidence after all work is complete."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,shutil,subprocess
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=R/'data/reports/o5_perception_model_promotion_2026-12-05.json';report=json.loads(p.read_text());s=json.loads((W/'state.json').read_text());assert report['promoted'] and s['promoted']
assert sha(R/'data/segmentation_dataset/checkpoints/segnet_best.pt')==s['candidate_sha256']
assert sha(Path(report['rollback_checkpoint']))==s['baseline_sha256']
assert sha(R/'config/av_stack_config.yaml')==s['config_sha256'] and (R/'CLAUDE.md').stat().st_size<=45000
for rel,h in s['implementation_sha256'].items():assert sha(R/rel)==h,rel
manifest=json.loads((W/'broader/manifest.json').read_text())
for group in ['implementation_sha256','overlay_sha256','track_sha256']:
 for rel,h in manifest[group].items():assert sha(R/rel)==h,rel
for row in report['activation']['compatibility']:assert sha(R/row['path'])==row['after']
for row in report['published_recordings']:assert sha(Path(row['path']))==row['sha256']
journal=json.loads((R/'data/reports/experiment_journal.json').read_text());old=json.loads((W/'experiment-journal-before.json').read_text());assert journal[:len(old)]==old
archive=Path(report['raw_artifacts']);target=archive/'final-memory';target.mkdir(exist_ok=False)
files=['CLAUDE.md','docs/agent/current_state.md','docs/agent/tasks.md','docs/agent/roadmap.md','docs/agent/README.md','docs/agent/architecture.md','training/TRAINING_GUIDE.md','docs/SCRIPT_RUNBOOK.md','data/reports/experiment_journal.json']
for rel in files:
 destination=target/rel;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(R/rel,destination)
receipt={'status':'COMPLETE','completed_at':datetime.now(ZoneInfo('America/New_York')).isoformat(),'report':str(p),'report_sha256':sha(p),'candidate_sha256':s['candidate_sha256'],'registry_cells':78,'default_probes':2,'journal_prior_entries_preserved':len(old),'journal_appended':len(journal)-len(old),'CLAUDE_bytes':(R/'CLAUDE.md').stat().st_size,'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),'committed_or_pushed':False,'final_memory_sha256':{rel:sha(R/rel) for rel in files}}
(W/'COMPLETED.json').write_text(json.dumps(receipt,indent=2)+'\n');(archive/'completed-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
