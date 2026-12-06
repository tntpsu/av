"""Prospective continuation after externally interrupted display timing; no auto retries."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,math,shutil,socket,subprocess,sys,time
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent;sys.path[:0]=[str(R),str(W),str(W.parent)]
import h5py
from assess_case import assess
from o5_coverage_helpers import run
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
state=json.loads((W/'state.json').read_text());registry=json.loads((W/'registry.json').read_text())
assert digest(W/'registry.json')==state['registry_sha256'],'Registry changed since preregistration'
candidate=Path(state['candidate']);sha=state['candidate_sha256'];arch='segnet_rgb_refine_v1'
assert json.loads((W/'asleep-pairs/verdict.json').read_text())['status']=='PASS'
assert json.loads((W/'harness-checks-v2/verdict.json').read_text())['status']=='PASS'
assert state['config_sha256']==digest(R/'config/av_stack_config.yaml') and sha==digest(candidate)
prior=json.loads((R/'data/reports/o5_perception_precision_2026-12-05.json').read_text())['awake_pairs'][-1]
new={'verdict':json.loads((W/'asleep-pairs/verdict.json').read_text()),'rows':json.loads((W/'asleep-pairs/results.json').read_text())}
credits=[]
for regime,pair in [('awake',prior),('asleep',new)]:
 assert pair['verdict']['status']=='PASS' and pair['verdict']['config_sha256']==state['config_sha256']
 assert pair['verdict']['checkpoint_sha256']['B']==sha
 assert pair['verdict']['model_source_sha256']==state['implementation_sha256']['perception/models/segmentation_model.py']
 for row in pair['rows']:
  if row['arm']!='B':continue
  tid=Path(row['yaml']).stem;entry=next(x for x in registry if x[0]==tid)
  assert row['valid'] and row['pass'] and row['checkpoint_sha256']==sha and row['checkpoint_architecture']==arch
  assert row['duration_s']>=.95*entry[2] and all(math.isfinite(v) and v>=95 for v in row['layers'].values())
  c=row['cadence'];assert (c['pattern']=='asleep' and c['render_state']=='free-running') if regime=='asleep' else (c['pattern'] in ['awake-mixed','awake-regular'] and c['render_state']=='vsync-locked')
  credits.append({'track':tid,'regime':regime,'recording':row['recording'],'source':'matched-pair','row':row})
assert len(credits)==10 and len({(r['track'],r['regime']) for r in credits})==10
regime_arg=sys.argv[1];assert regime_arg=='asleep'
for source in ['broader','continuation-awake','continuation-asleep']:
 p=W/source/'results.json'
 if p.exists():
  for row in json.loads(p.read_text()):
   if not row['quality_pass']:continue
   assert row['valid'] and row['regime'] in ['awake','asleep']
   assert not any(c['track']==row['track'] and c['regime']==row['regime'] for c in credits)
   credits.append({'track':row['track'],'regime':row['regime'],'recording':row['recording'],'source':source,'row':row})
assert len(credits)==len({(c['track'],c['regime']) for c in credits})
assert len(credits)==17 if regime_arg=='awake' else len(credits)>=17
out=W/('continuation-'+regime_arg);out.mkdir(exist_ok=False)
pool=R/('data/training_recordings/o5_model_validation_20261205/continuation-'+regime_arg);pool.mkdir(parents=True,exist_ok=False)
assert not pool.is_relative_to(R/'data/recordings')
track_hashes={y:digest(R/y) for _,y,_ in registry}
overlay_hashes={str(p.relative_to(R)):digest(p) for p in (R/'config').glob('*.yaml')}
runtime_files=['av_stack/orchestrator.py','control/pid_controller.py','trajectory/inference.py','trajectory/models/trajectory_planner.py','tools/perception_quality.py','tools/drive_summary_core.py','tools/scoring_registry.py','tools/debug_visualizer/backend/invariant_lint.py','data/recorder.py','tools/cadence_pattern.py','bridge/server.py','start_av_stack.sh']
runtime_files += [str(p.relative_to(R)) for p in (R/'unity/AVSimulation/Assets').rglob('*.cs')]
runtime_files += [str(p.relative_to(R)) for p in (R/'unity/AVSimulation/ProjectSettings').glob('*.asset')]
runtime_hashes={p:digest(R/p) for p in runtime_files}
code_hashes={**state['implementation_sha256'],**runtime_hashes}
original=json.loads((W/'broader/manifest.json').read_text())
assert code_hashes==original['implementation_sha256'] and track_hashes==original['track_sha256'] and overlay_hashes==original['overlay_sha256'],'Frozen source changed'
assert digest(W/'assess_case.py')==original['assessor_sha256'],'Assessor changed'
manifest={'phase':regime_arg,'previous_invalid_attempt':'broader/highway_h7_straight_catchup_asleep; externally woke at19:49:42; excluded','credits':credits,'registry':registry,'candidate_sha256':sha,'config_sha256':state['config_sha256'],
          'track_sha256':track_hashes,'overlay_sha256':overlay_hashes,'implementation_sha256':code_hashes,
          'runner_sha256':digest(Path(__file__)),'assessor_sha256':digest(W/'assess_case.py')}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
shutil.copyfile(Path(__file__),out/'runner.py');shutil.copyfile(W/'assess_case.py',out/'assess_case.py')
rows=[];failure=None
def write_progress(active=None):
 d=json.loads((W/'state.json').read_text());d.update(phase='continuation '+regime_arg+' running' if active else 'continuation '+regime_arg+' at case boundary',
  candidate_cells_passed=len(credits)+sum(x['quality_pass'] for x in rows),candidate_cells_planned=78,active_cell=active)
 (W/'state.json').write_text(json.dumps(d,indent=2)+'\n')
try:
 for regime in [regime_arg]:
  for tid,yml,duration in registry:
   if any(c['track']==tid and c['regime']==regime for c in credits):continue
   now=datetime.now(ZoneInfo('America/New_York'))
   assert not (2<=now.hour<6 or now.hour==1 and now.minute>=30),'Nightly window approaching'
   assert not (W/'stop_after_cell').exists(),'Requested stop at cell boundary'
   with socket.socket() as sock:assert sock.connect_ex(('127.0.0.1',8000))!=0,'Bridge busy; no displacement'
   assert digest(candidate)==sha and digest(R/'config/av_stack_config.yaml')==state['config_sha256']
   assert digest(R/'data/segmentation_dataset/checkpoints/segnet_best.pt')==state['baseline_sha256']
   assert all(digest(R/p)==v for p,v in code_hashes.items()),'Implementation changed during frozen validation'
   assert all(digest(R/p)==v for p,v in overlay_hashes.items()) and digest(R/yml)==track_hashes[yml]
   label=f'{tid}_{regime}';cell=out/label;cell.mkdir();before=set(pool.glob('*.h5'))
   cmd=[str(R/'start_av_stack.sh'),'--build-unity-player','--run-unity-player','--track-yaml',yml,
        '--duration',str(duration),'--camera-stride','1','--recording_dir',str(pool),'--segmentation-checkpoint',str(candidate)]
   if rows and (len(rows)+1)%6:cmd+=['--skip-unity-build-if-clean']
   if regime=='asleep':subprocess.run(['pmset','displaysleepnow'],check=True);time.sleep(2);cmd=['caffeinate','-i',*cmd]
   else:cmd=['caffeinate','-d','-u','-i',*cmd]
   (cell/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
   write_progress({'track':tid,'regime':regime,'requested_duration_s':duration,'started_at':now.isoformat()})
   power_before=subprocess.run(['pmset','-g','assertions'],capture_output=True,text=True);(cell/'power_before.txt').write_text(power_before.stdout+power_before.stderr)
   print(now.isoformat(),'START',label,flush=True);rc=run(cmd,cell/'launch.log',duration+300)
   finished=datetime.now(ZoneInfo('America/New_York'))
   power_after=subprocess.run(['pmset','-g','assertions'],capture_output=True,text=True);(cell/'power_after.txt').write_text(power_after.stdout+power_after.stderr)
   power_log=subprocess.run(['pmset','-g','log'],capture_output=True,text=True,timeout=30)
   display_events=[line for line in power_log.stdout.splitlines() if 'Display is turned' in line]
   (cell/'display_events.txt').write_text('\n'.join(display_events)+'\n')
   wakes=[]
   for line in display_events:
    if 'Display is turned on' not in line:continue
    event=datetime.strptime(line[:19],'%Y-%m-%d %H:%M:%S').replace(tzinfo=ZoneInfo('America/New_York'))
    if now<=event<=finished:wakes.append(line)

   paths=list(set(pool.glob('*.h5'))-before)
   row={'track':tid,'regime':regime,'yaml':yml,'requested_duration_s':duration,'launch_exit':rc,'started_at':now.isoformat(),
        'camera_stride':1,'valid':False,'quality_pass':False,'failures':[]}
   if rc or len(paths)!=1:
    row['failures']=['launch/recording failure'];rows.append(row);raise RuntimeError(f'{label}: launch failure')
   rec=paths[0];row['recording']=str(rec);rows.append(row)
   row.update(assess(rec,cell,regime,duration,tid,yml,sha,arch))
   with h5py.File(rec,'r') as f:
    m=json.loads(f.attrs['metadata']);stride=(m.get('recording_provenance') or {}).get('camera_stride')
   row['physical_display_wakes']=wakes
   if wakes:row['valid']=False;row['quality_pass']=False;row['failures'].append('Physical display woke during intended asleep cell')
   if stride!=1:row['valid']=False;row['quality_pass']=False;row['failures'].append('Full-rate camera setting missing')
   (out/'results.json').write_text(json.dumps(rows,indent=2,default=str)+'\n');write_progress()
   print('DONE',label,'P',row['layers']['Perception'],'pass',row['quality_pass'],'fail',row['failures'],'warn',row['lint']['warn_ids'],flush=True)
   assert row['quality_pass'],f'{label}: first qualifying attempt missed; preserve and diagnose'
   time.sleep(3)
except Exception as exc:
 failure=repr(exc)
 if rows and not rows[-1]['quality_pass'] and not rows[-1]['failures']:rows[-1]['failures'].append('assessment exception: '+failure)
 print('STOP',failure,flush=True)
finally:
 (out/'results.json').write_text(json.dumps(rows,indent=2,default=str)+'\n')
 verdict={'status':'PASS' if not failure and sum(c['regime']==regime_arg for c in credits)+len(rows)==39 else 'NOT_MET','failure':failure,
          'phase':regime_arg,'completed_new':len(rows),'credited':len(credits),'planned_total':78,'candidate_sha256':sha,'config_sha256':state['config_sha256']}
 (out/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n');print(json.dumps(verdict),flush=True)
 progress=json.loads((W/'state.json').read_text())
 progress.update(phase='continuation '+regime_arg+' '+verdict['status'],active_cell=None,
                 candidate_cells_passed=len(credits)+sum(x['quality_pass'] for x in rows),continuation_verdict=verdict)
 (W/'state.json').write_text(json.dumps(progress,indent=2)+'\n')
if failure:raise SystemExit(1)
