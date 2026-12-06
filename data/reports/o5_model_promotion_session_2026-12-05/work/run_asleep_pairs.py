"""Five prospective asleep A/B pairs; candidate must already pass offline gates."""
from pathlib import Path
from datetime import datetime
import hashlib,json,math,socket,subprocess,sys,time
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent;sys.path[:0]=[str(R),str(W.parent)]
import h5py,numpy as np,torch
from o5_coverage_helpers import run
from tools.drive_summary_core import analyze_recording_summary
from tools.cadence_pattern import recording_cadence
from tools.debug_visualizer.backend.invariant_lint import lint_path
from tools.lane_compliance import compute_lane_compliance
CASE=[('L2','tracks/scenarios/highway_3lane_l2_pass_slow_lead.yml',90),('L3b','tracks/scenarios/highway_3lane_l3b_late_follower_commit_past.yml',90),('C1','tracks/scenarios/i79_nb_km37_c1_pass_and_return.yml',120),('hairpin','tracks/hairpin_15.yml',60),('hill','tracks/hill_highway.yml',90)]
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
model_result=json.loads((R/'data/segmentation_geometry_candidate_20261205_round8/result.json').read_text());assert model_result['offline_candidate_ready'],'Offline gate not passed'
models={'A':R/'data/segmentation_dataset/checkpoints/segnet_best.pt','B':Path(model_result['best']['checkpoint'])}
hashes={k:digest(v) for k,v in models.items()};assert hashes['B']==model_result['selected_checkpoint_sha256']
formats={k:torch.load(v,map_location='cpu',weights_only=True).get('format_version','simple_segnet_v1') for k,v in models.items()}
state=json.loads((W/'state.json').read_text())
assert all(digest(R/name)==sha for name,sha in state['implementation_sha256'].items())
config_hash=digest(R/'config/av_stack_config.yaml');source_hash=digest(R/'perception/models/segmentation_model.py');tracks={y:digest(R/y) for _,y,_ in CASE}
OUT=W/'asleep-pairs';OUT.mkdir(exist_ok=False);pool=R/'data/training_recordings/o5_model_validation_20261205/asleep-pairs';pool.mkdir(parents=True,exist_ok=False)
assert not pool.is_relative_to(R/'data/recordings')
rows=[];failure=None
try:
 for short,yaml,duration in CASE:
  for arm in ['A','B']:
   assert not (2<=datetime.now().hour<6 or datetime.now().hour==1 and datetime.now().minute>=30),'Nightly window'
   with socket.socket() as sock:assert sock.connect_ex(('127.0.0.1',8000))!=0,'Bridge occupied'
   assert all(digest(R/name)==sha for name,sha in state['implementation_sha256'].items())
   assert source_hash==digest(R/'perception/models/segmentation_model.py') and config_hash==digest(R/'config/av_stack_config.yaml')
   assert all(digest(models[k])==hashes[k] for k in models) and digest(R/yaml)==tracks[yaml]
   label=f'{arm}_{short}';folder=OUT/label;folder.mkdir();before=set(pool.glob('*.h5'))
   subprocess.run(['pmset','displaysleepnow'],check=True);time.sleep(2)
   cmd=['caffeinate','-i',str(R/'start_av_stack.sh'),'--build-unity-player','--run-unity-player','--track-yaml',yaml,'--duration',str(duration),'--camera-stride','1','--recording_dir',str(pool),'--segmentation-checkpoint',str(models[arm])]
   if len(rows)>0 and (len(rows)+1)%6:cmd+=['--skip-unity-build-if-clean']
   (folder/'command.json').write_text(json.dumps(cmd));print('START',label,flush=True)
   rc=run(cmd,folder/'launch.log',duration+300);paths=set(pool.glob('*.h5'))-before
   assert rc==0 and len(paths)==1,'Launch/recording failure'
   rec=paths.pop();summary=analyze_recording_summary(rec);lint=lint_path(rec,summary=summary);cadence=recording_cadence(rec);lc=compute_lane_compliance(rec)
   with h5py.File(rec,'r') as f:
    meta=json.loads(f.attrs['metadata']);cfg=json.loads(f['meta/runtime_config_json'][0]);clock=f['vehicle/unity_time'][:]
    elapsed=float(clock[-1]-clock[0]);n=len(clock);collisions=int(np.count_nonzero(f['vehicle/lead_collision_detected'][:]))
   failure_reasons=[]
   valid=((meta.get('recording_provenance') or {}).get('track_id')==Path(yaml).stem and meta.get('segmentation_checkpoint_loaded') is True and meta.get('segmentation_checkpoint_sha256')==hashes[arm]
    and cfg['perception'].get('lane_assignment')=='nearest_pair' and cfg['perception'].get('single_line_completion')=='lane_model_width'
    and cadence['pattern']=='asleep' and cadence['render_state']=='free-running' and n>=500 and elapsed>=.95*duration)
   valid=valid and meta.get('segmentation_checkpoint_architecture','simple_segnet_v1')==formats[arm]
   if not valid:failure_reasons.append('identity/settings/cadence/duration')
   p=summary['perception_quality'];layers=summary['layer_scores']
   if not all(math.isfinite(v) and v>=95 for v in layers.values()):failure_reasons.append('layer below 95 or unmeasured')
   if p['lane_pair_delivery_rate']<99 or p['lane_accuracy']['status']!='measured' or (p['lane_accuracy'].get('coverage_pct') or 0)<95:failure_reasons.append('perception delivery/measurement')
   if collisions or summary['executive_summary']['emergency_stops'] or lint['summary']['FAIL']:failure_reasons.append('safety/contract')
   scenario=None
   if short in ['L2','L3b','C1']:
    scenario=run([sys.executable,'tools/analyze/lane_change_scenario_gate.py',str(rec),'--json'],folder/'scenario_gate.log',90)
    if scenario not in [0,1]:failure_reasons.append('lane-change scenario gate')
   row={'case':short,'arm':arm,'recording':str(rec),'yaml':yaml,'checkpoint_sha256':hashes[arm],'checkpoint_architecture':meta.get('segmentation_checkpoint_architecture','simple_segnet_v1'),'valid':bool(valid),'frames':n,'duration_s':elapsed,'cadence':cadence,'layers':layers,'overall':summary['executive_summary']['overall_score'],'perception':p,'lane_compliance':lc,'scenario_gate_exit':scenario,'collisions':collisions,'emergency_stops':summary['executive_summary']['emergency_stops'],'lint':lint['summary'],'failures':failure_reasons,'pass':not failure_reasons}
   rows.append(row);(OUT/'results.json').write_text(json.dumps(rows,indent=2,default=str)+'\n')
   (folder/'summary.json').write_text(json.dumps(summary,indent=2,default=str));(folder/'lint.json').write_text(json.dumps(lint,indent=2,default=str))
   print('DONE',label,'P',layers['Perception'],'pass',row['pass'],'fail',failure_reasons,'warn',lint['summary']['warn_ids'],flush=True)
   assert not failure_reasons,'Paired gate missed; preserve first attempt'
   time.sleep(3)
except Exception as exc:failure=repr(exc);print('STOP',failure,flush=True)
finally:
 (OUT/'results.json').write_text(json.dumps(rows,indent=2,default=str)+'\n')
 (OUT/'verdict.json').write_text(json.dumps({'status':'PASS' if not failure and len(rows)==10 else 'NOT_MET','completed':len(rows),'planned':10,'failure':failure,'checkpoint_sha256':hashes,'config_sha256':config_hash,'model_source_sha256':source_hash,'scope':'Asleep comparisons; no promotion or sensor-only claim','track_yaml_sha256':tracks},indent=2)+'\n')
if failure:raise SystemExit(1)
