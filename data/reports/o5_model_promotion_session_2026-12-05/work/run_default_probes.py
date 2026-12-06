"""Verify the newly activated filename is actually used without a checkpoint override."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,os,shutil,socket,subprocess,sys,time
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent;sys.path[:0]=[str(R),str(W),str(W.parent)]
from assess_case import assess
from o5_coverage_helpers import run
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
s=json.loads((W/'state.json').read_text());receipt_path=W/'activation/receipt.json';receipt=json.loads(receipt_path.read_text())
assert receipt['status']=='AWAITING_DEFAULT_DRIVES_AND_VISUAL_REVIEW'
active=R/'data/segmentation_dataset/checkpoints/segnet_best.pt';backup=Path(receipt['rollback_path'])
assert sha(active)==s['candidate_sha256'] and sha(backup)==s['baseline_sha256']
out=W/'default-probes';out.mkdir(exist_ok=False);pool=R/'data/training_recordings/o5_model_validation_20261205/default-probes';pool.mkdir(exist_ok=False)
rows=[];failure=None
try:
 for regime in ['awake','asleep']:
  now=datetime.now(ZoneInfo('America/New_York'));assert not(2<=now.hour<6 or now.hour==1 and now.minute>=30)
  with socket.socket() as sock:assert sock.connect_ex(('127.0.0.1',8000))!=0,'Bridge busy'
  assert sha(active)==s['candidate_sha256'] and sha(R/'config/av_stack_config.yaml')==s['config_sha256']
  for rel,h in s['implementation_sha256'].items():assert sha(R/rel)==h
  cell=out/regime;cell.mkdir();before=set(pool.glob('*.h5'))
  cmd=[str(R/'start_av_stack.sh'),'--build-unity-player','--run-unity-player','--track-yaml','tracks/scenarios/highway_3lane_l2_pass_slow_lead.yml','--duration','90','--camera-stride','1','--recording_dir',str(pool)]
  if rows:cmd+=['--skip-unity-build-if-clean']
  if regime=='asleep':subprocess.run(['pmset','displaysleepnow'],check=True);time.sleep(2);cmd=['caffeinate','-i',*cmd]
  else:cmd=['caffeinate','-d','-u','-i',*cmd]
  assert '--segmentation-checkpoint' not in cmd
  (cell/'command.json').write_text(json.dumps(cmd,indent=2)+'\n');print('START default',regime,flush=True)
  rc=run(cmd,cell/'launch.log',390);paths=list(set(pool.glob('*.h5'))-before);assert rc==0 and len(paths)==1,(rc,paths)
  row=assess(paths[0],cell,regime,90,'highway_3lane_l2_pass_slow_lead','tracks/scenarios/highway_3lane_l2_pass_slow_lead.yml',s['candidate_sha256'],'segnet_rgb_refine_v1')
  row.update(regime=regime,recording=str(paths[0]),checkpoint_override=False);rows.append(row)
  (out/'results.json').write_text(json.dumps(rows,indent=2,default=str)+'\n')
  assert row['quality_pass'],row['failures'];print('PASS default',regime,row['layers'],flush=True)
except BaseException as exc:
 failure=repr(exc);tmp=active.with_name(active.name+'.o5-rollback-tmp');assert not tmp.exists();shutil.copy2(backup,tmp);os.replace(tmp,active)
 assert sha(active)==s['baseline_sha256'];receipt.update(status='ROLLED_BACK',failure=failure)
finally:
 verdict={'status':'PASS' if failure is None and len(rows)==2 else 'NOT_MET','failure':failure,'candidate_sha256':s['candidate_sha256'],'default_probes':rows}
 (out/'verdict.json').write_text(json.dumps(verdict,indent=2,default=str)+'\n');receipt['default_probes']=verdict
 if failure is None:receipt['status']='AWAITING_VISUAL_REVIEW_AND_PUBLICATION'
 receipt_path.write_text(json.dumps(receipt,indent=2,default=str)+'\n');print(json.dumps({k:v for k,v in verdict.items() if k!='default_probes'}),flush=True)
if failure:raise SystemExit(1)
