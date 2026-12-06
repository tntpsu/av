"""Write a new source-pinned report; never overwrite the earlier training/validation history."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,math,shutil
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
s=json.loads((W/'state.json').read_text());receipt=json.loads((W/'activation/receipt.json').read_text());assert receipt['status']=='PROMOTED' and s['promoted']
audit=json.loads((W/'matrix-audit.json').read_text());assert audit['status']=='PASS'
prior_path=R/'data/reports/o5_perception_precision_2026-12-05.json';prior=json.loads(prior_path.read_text())
phases={name:{'verdict':json.loads((W/name/'verdict.json').read_text()),'results':json.loads((W/name/'results.json').read_text())} for name in ['asleep-pairs','broader','continuation-awake','continuation-asleep']}
pairs={'awake':prior['awake_pairs'][-1],'asleep':phases['asleep-pairs']}
deltas={}
for mode,pair in pairs.items():
 rows=pair.get('rows',pair.get('results'));by_case={}
 for row in rows:by_case.setdefault(row['case'],{})[row['arm']]=row
 deltas[mode]={case:{key:arms['B']['layers'][key]-arms['A']['layers'][key] for key in arms['B']['layers']} for case,arms in by_case.items()}
archive=R/'data/reports/o5_model_promotion_session_2026-12-05';assert not archive.exists();archive.mkdir()
report={'schema':'o5_perception_model_promotion_v1','updated_at':datetime.now(ZoneInfo('America/New_York')).isoformat(),
 'promoted':True,'o5_registered_criteria_met':True,'active_checkpoint':str(R/'data/segmentation_dataset/checkpoints/segnet_best.pt'),
 'candidate_sha256':s['candidate_sha256'],'architecture':'segnet_rgb_refine_v1','rollback_checkpoint':receipt['rollback_path'],
 'rollback_sha256':s['baseline_sha256'],'production_config_sha256':s['config_sha256'],'production_config_unchanged':True,
 'source_pins':json.loads((W/'broader/manifest.json').read_text()),'training_report':{'path':str(prior_path),'sha256':sha(prior_path)},
 'invalid_attempt_diagnosis':dict(s['invalid_cause'],system_power_evidence_sha256=sha(W/'h7-system-power-evidence.txt')),
 'matrix':audit,'phase_results':phases,'matched_pair_layer_deltas':deltas,'activation':receipt,
 'published_recordings':json.loads((W/'published-recordings.json').read_text()),
 'production_latest_per_track':json.loads((W/'production-freshness-after.json').read_text()),
 'suite_history':json.loads((W/'suite-history-report.json').read_text())['summary'],
 'harness_checks':{'original_fixture_expectation_miss':json.loads((W/'harness-checks/verdict.json').read_text()),'corrected_checks':json.loads((W/'harness-checks-v2/verdict.json').read_text())},
 'limitations':['Both-regime evidence is one qualified drive per registered cell, plus selected paired comparisons and default probes; not a reliability-rate estimate.',
 'Controller, completion and rear traffic retain map/Unity-ground-truth support; this is not sensor-only driving or rear-camera/radar perception.',
 'Known road families and current scenery/weather only; consumed final-test drives are unavailable for future tuning.',
 'Geometry teacher conservatively excludes nearby traffic; occlusion training coverage remains unproven.',
 'Original map/odometer and throttle warnings retained; failed/invalid attempts remain separate and excluded from production captures.'],
 'next_outcome':'O4: exits and on-ramp merges at existing speed limits; no speed expansion.',
 'raw_artifacts':str(archive)}
def clean(v):
 if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
 if isinstance(v,list):return [clean(x) for x in v]
 if isinstance(v,float) and not math.isfinite(v):return None
 return v
path=R/'data/reports/o5_perception_model_promotion_2026-12-05.json';assert not path.exists();path.write_text(json.dumps(clean(report),indent=2,allow_nan=False)+'\n')
# Exact experiment drivers, original misses, logs and review outputs, excluding Python caches.
for source in W.rglob('*'):
 if source.is_file() and '__pycache__' not in source.parts:
  target=archive/'work'/source.relative_to(W);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
for relative in [*s['implementation_sha256'],*[row['path'] for row in receipt['compatibility']]]:
 source=R/relative;target=archive/'installed-source'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
shutil.copy2(Path(s['candidate']),archive/'selected-candidate.pt')
(archive/'report-receipt.json').write_text(json.dumps({'report':str(path),'sha256':sha(path),'selected_model_sha256':sha(archive/'selected-candidate.pt')},indent=2)+'\n')
print(json.dumps({'report':str(path),'sha256':sha(path),'archive':str(archive)},indent=2))
