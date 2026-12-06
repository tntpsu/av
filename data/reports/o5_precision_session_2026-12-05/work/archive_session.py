"""Preserve every bounded attempt and write an honest, source-pinned summary."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,math,shutil
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent
archive=R/'data/reports/o5_precision_session_2026-12-05'
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
active=R/'data/segmentation_dataset/checkpoints/segnet_best.pt'
assert digest(active)=='5ff60c6f7198827284d60d975468526d87c97af59dc760958b0570ca6d121734'
assert digest(R/'config/av_stack_config.yaml')=='ef016cefadbaf1b0d952380b7d7eb6a5761c01cb92d45c3c7da4932c81c56ba2'
def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
 if isinstance(x,list):return [clean(v) for v in x]
 if isinstance(x,float) and not math.isfinite(x):return None
 return x
rounds=[]
for n in range(2,9):
 p=R/f'data/segmentation_geometry_candidate_20261205_round{n}/result.json'
 if not p.exists():continue
 r=json.loads(p.read_text());config=p.parent/'config.json';recipe=json.loads(config.read_text())
 assert not r['active_checkpoint_changed'] and not r['initial_checkpoint_changed']
 assert digest(Path(r['best']['checkpoint']))==r['selected_checkpoint_sha256']
 rounds.append({'round':n,'result':str(p),'result_sha256':digest(p),'config_sha256':digest(config),
  'status':'OFFLINE_READY' if r['offline_candidate_ready'] else 'NOT_READY',
  'dataset_readiness':recipe['dataset_readiness'],'manifest':recipe['manifest'],'manifest_sha256':recipe['manifest_sha256'],
  'validation':r['best']['best']['validation'],'test_evaluation':r['test_evaluation'],
  'test':r.get('test'),'baseline_test':r.get('baseline_test'),
  'test_group_regressions':r.get('test_group_regressions'),
  'selected_checkpoint':r['best']['checkpoint'],'selected_checkpoint_sha256':r['selected_checkpoint_sha256'],
  'stop_reason':r['stop_reason'],'elapsed_s':r['elapsed_s'],
  'trials':len(r['runs']),'epochs':sum(len(json.loads((Path(x['checkpoint']).parent/'history.json').read_text())) for x in r['runs'])})
 assert (not r['offline_candidate_ready']) or r['test_evaluation']=='selected_once'
 destination=archive/f'round{n}_training';destination.mkdir(parents=True,exist_ok=True)
 for source in p.parent.rglob('*.json'):
  target=destination/source.relative_to(p.parent);target.parent.mkdir(parents=True,exist_ok=True)
  if target.exists():assert digest(target)==digest(source),str(target)
  else:shutil.copyfile(source,target)
 manifest=Path(recipe['manifest']);assert digest(manifest)==recipe['manifest_sha256']
 target=destination/'dataset_manifest.json'
 if target.exists():assert digest(target)==digest(manifest)
 else:shutil.copyfile(manifest,target)
assert rounds and rounds[-1]['round']>=5
for source in W.rglob('*'):
 if not source.is_file() or '__pycache__' in source.parts:continue
 target=archive/'work'/source.relative_to(W);target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():assert digest(target)==digest(source),str(target)
 else:shutil.copyfile(source,target)
source_files=['training/scripts/train_geometry_candidate.py','training/utils/segmentation_loss.py','perception/models/segmentation_model.py','tests/test_geometry_candidate.py','tests/test_segmentation_loss.py','tests/test_segmentation_refinement.py','training/utils/geometry_labels.py','training/scripts/prepare_geometry_dataset.py','tools/analyze/analyze_fiducial_reprojection_static.py','perception/inference.py','perception/lookahead_row.py','tools/analyze/segmentation_decoder_replay.py']
source_hashes={}
for name in source_files:
 source=R/name;target=archive/'installed-source'/name;target.parent.mkdir(parents=True,exist_ok=True)
 assert not target.exists();shutil.copyfile(source,target);source_hashes[name]=digest(source)
pairs=[]
for folder in sorted(W.glob('awake-pairs-round*')):
 if (folder/'verdict.json').exists():pairs.append({'folder':str(folder),'verdict':json.loads((folder/'verdict.json').read_text()),'rows':json.loads((folder/'results.json').read_text())})
tests=[]
for p in sorted(W.glob('*full-suite/nightly_pytest_summary.txt'),key=lambda p:p.stat().st_mtime):tests.append({'path':str(p),'sha256':digest(p),'summary':p.read_text()})
live_failed=bool(pairs and pairs[-1]['verdict']['status']!='PASS')
next_step=('Diagnose the first preserved live comparison miss before another prospective functional round; active April weights remain unchanged.' if live_failed else ('Complete broader candidate coverage and matched comparisons with the display asleep before promotion; keep active April weights until then.' if pairs else 'Complete source-pinned live comparison and broader candidate coverage in both regimes before promotion; keep active April weights until then.')) if rounds[-1]['status']=='OFFLINE_READY' else 'Diagnose the remaining training/validation defect before a new bounded round. Reserve a new final cohort if this test was consumed. Keep active April weights.'
report={'schema':'o5_perception_precision_v1','updated_at':datetime.now(ZoneInfo('America/New_York')).isoformat(),
 'active_checkpoint_unchanged':True,'active_checkpoint_sha256':digest(active),'production_config_unchanged':True,
 'production_config_sha256':digest(R/'config/av_stack_config.yaml'),'promoted':False,'o5_complete':False,
 'offline_gate':{'min_of_four':.8,'validation_gain_over_april':.002,'per_source_max_regression':.01,'ruler_changed':False},
 'rounds':rounds,'awake_pairs':pairs,'suite_checks':tests,
 'installed_source_sha256':source_hashes,
 'post_selection_geometry':json.loads((W/'round8-decoder-replay/summary.json').read_text()) if (W/'round8-decoder-replay/summary.json').exists() else None,
 'production_coverage':{'awake_pass':39,'asleep_pass':14,'asleep_pending':25,'changed_by_scratch_runs':False},
 'candidate_live_coverage':{'awake_candidate_drives':sum(row['arm']=='B' for pair in pairs for row in pair['rows']),'asleep_candidate_drives':0,'broader_coverage_complete':False},
 'limitations':['Current controller and lane completion retain map/ground-truth support.','Rear traffic comes from Unity ground truth, not a rear camera/radar.','Same known road families; fresh source drives do not prove new scenery/weather coverage.','Conservative traffic exclusions do not establish occlusion-training coverage.','Display-asleep live candidate validation remains pending; no promotion.'],
 'next':next_step,
 'raw_artifacts':str(archive)}
path=R/'data/reports/o5_perception_precision_2026-12-05.json'
assert not path.exists(),'Version the summary rather than overwrite an earlier verdict'
path.write_text(json.dumps(clean(report),indent=2,allow_nan=False)+'\n')
print(json.dumps({'report':str(path),'sha256':digest(path),'round_statuses':[(x['round'],x['status']) for x in rounds]},indent=2))
