"""Collect the four preregistered awake-only scratch holdout drives."""
from pathlib import Path
from datetime import datetime
import hashlib,json,os,socket,sys,time
W=Path(__file__).resolve().parent;R=Path('/Users/philtullai/av');sys.path[:0]=[str(R),str(W.parent)]
import h5py,numpy as np
from o5_coverage_helpers import run
from tools.cadence_pattern import recording_cadence
from tools.drive_summary_core import analyze_recording_summary
from tools.debug_visualizer.backend.invariant_lint import lint_path,track_end_reach
CASES=[('train_mixed_early', 'mixed_radius', 20, 100, 'train'), ('train_mixed_late', 'mixed_radius', 950, 45, 'train'), ('train_hairpin', 'hairpin_15', 60, 75, 'train'), ('train_hill', 'hill_highway', 20, 90, 'train'), ('val_mixed', 'mixed_radius', 1050, 45, 'val'), ('val_hairpin', 'hairpin_15', 120, 45, 'val'), ('val_hill', 'hill_highway', 450, 45, 'val'), ('test_3lane', 'highway_3lane', 3600, 75, 'test'), ('test_mixed', 'mixed_radius', 1100, 40, 'test'), ('test_hairpin', 'hairpin_15', 200, 45, 'test'), ('test_hill', 'hill_highway', 600, 45, 'test')]
OUT=W/'diverse-collection';OUT.mkdir(exist_ok=False)
recordings=R/'data/training_recordings/o5_diverse_round8_20261205';recordings.mkdir(parents=True,exist_ok=False)
assert not recordings.is_relative_to(R/'data/recordings')
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
config=digest(R/'config/av_stack_config.yaml');checkpoint=digest(R/'data/segmentation_dataset/checkpoints/segnet_best.pt');rows=[];failure=None
try:
 for i,(label,tid,start,duration,split) in enumerate(CASES):
  assert not 2<=datetime.now().hour<6,'Nightly window'
  with socket.socket() as sock:assert sock.connect_ex(('127.0.0.1',8000))!=0,'Bridge occupied'
  assert digest(R/'config/av_stack_config.yaml')==config and digest(R/'data/segmentation_dataset/checkpoints/segnet_best.pt')==checkpoint
  folder=OUT/label;folder.mkdir();before=set(recordings.glob('*.h5'))
  cmd=['caffeinate','-d','-u','-i',str(R/'start_av_stack.sh'),'--build-unity-player','--run-unity-player','--track-yaml',f'tracks/{tid}.yml','--start-distance',str(start),'--duration',str(duration),'--camera-stride','1','--recording_dir',str(recordings)]
  if i:cmd+=['--skip-unity-build-if-clean']
  (folder/'command.json').write_text(json.dumps(cmd));print('START',label,flush=True);rc=run(cmd,folder/'launch.log',duration+300)
  paths=set(recordings.glob('*.h5'))-before;assert rc==0 and len(paths)==1,'Launch/recording failure'
  rec=paths.pop();summary=analyze_recording_summary(rec);lint=lint_path(rec,summary=summary);cadence=recording_cadence(rec)
  with h5py.File(rec,'r') as f:
   meta=json.loads(f.attrs['metadata']);cfg=json.loads(f['meta/runtime_config_json'][0]);t=f['vehicle/unity_time'][:];n=len(t);elapsed=float(t[-1]-t[0]);end=track_end_reach(f)
   identity=(meta.get('recording_provenance') or {}).get('track_id');real=int(np.count_nonzero(f['camera/image_is_placeholder'][:]==0))
  assert identity==tid and meta['segmentation_checkpoint_sha256']==checkpoint
  assert cfg['track']['start_position_source']=='launch_option'
  assert cadence['pattern'] in ['awake-mixed','awake-regular'] and cadence['render_state']=='vsync-locked'
  natural=end.get('run_end_reason')=='track_end_open_path' and any(x['id']=='track_end_reach' and x['severity']=='PASS' for x in lint['findings'])
  assert n>=500 and real>=20 and (elapsed>=duration*.95 or natural and elapsed>=20)
  row={'track':tid,'split':split,'collection_label':label,'start_distance_m':start,'requested_duration_s':duration,'duration_s':elapsed,'recording':str(rec),'frames':n,'real_images':real,'cadence':cadence,'checkpoint_sha256':checkpoint,'layers':summary['layer_scores'],'safety_events':summary['executive_summary']['emergency_stops'],'lint':lint['summary'],'valid':True}
  rows.append(row);(OUT/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
  (folder/'summary.json').write_text(json.dumps(summary,indent=2,default=str));(folder/'lint.json').write_text(json.dumps(lint,indent=2,default=str))
  assert not row['safety_events'] and not lint['summary']['FAIL'],'Safety/contract failure'
  assert min(row['layers'].values())>=95,'Drive-quality gate missed'
  print('PASS',label,'P',row['layers']['Perception'],'warnings',lint['summary']['warn_ids'],flush=True)
except Exception as exc:failure=repr(exc);print('STOP',failure,flush=True)
finally:
 (OUT/'verdict.json').write_text(json.dumps({'status':'PASS' if not failure and len(rows)==11 else 'NOT_MET','failure':failure,'completed':len(rows),'planned':11,'config_sha256':config,'active_checkpoint_sha256':checkpoint},indent=2)+'\n')
 (OUT/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
if failure:raise SystemExit(1)
