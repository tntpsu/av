"""Reversible default activation; refuses to run before the full independent audit."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,os,shutil,socket,subprocess,sys
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
s=json.loads((W/'state.json').read_text());audit=json.loads((W/'matrix-audit.json').read_text())
assert audit['status']=='PASS' and audit['cells']==78 and audit['candidate_sha256']==s['candidate_sha256']
with socket.socket() as sock:assert sock.connect_ex(('127.0.0.1',8000))!=0,'Unity drive active'
assert sha(R/'config/av_stack_config.yaml')==s['config_sha256']
for rel,h in s['implementation_sha256'].items():assert sha(R/rel)==h,rel
candidate=Path(s['candidate']);active=R/'data/segmentation_dataset/checkpoints/segnet_best.pt'
assert sha(candidate)==s['candidate_sha256'] and sha(active)==s['baseline_sha256']
out=W/'activation';out.mkdir(exist_ok=False)
receipt={'status':'PREPARING','started_at':datetime.now(ZoneInfo('America/New_York')).isoformat(),
 'old_sha256':s['baseline_sha256'],'new_sha256':s['candidate_sha256'],'config_sha256':s['config_sha256'],'compatibility':[]}
def save(): (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
def atomic_copy(source,target):
 tmp=target.with_name(target.name+'.o5-activation-tmp');assert not tmp.exists()
 shutil.copy2(source,tmp);assert sha(tmp)==sha(source);os.replace(tmp,target)
save()
# These changes only route two offline image tools through the already-tested canonical loader.
for row in json.loads((W/'compatibility-source.json').read_text()):
 p=R/row['path'];stage=W/'compatibility-stage'/row['path'];assert sha(p)==row['before'] and sha(stage)==row['after']
 atomic_copy(stage,p);receipt['compatibility'].append(row);save()
env=dict(os.environ);env['PATH']=str(R/'venv/bin')+os.pathsep+env.get('PATH','')
# Fixed validation image chosen before CLI smoke; no training/evaluation or sample selection.
input_plan=json.loads((W/'smoke-input-plan.json').read_text());image=Path(input_plan['image'])
assert sha(Path(input_plan['manifest']))==input_plan['manifest_sha256'] and sha(image)==input_plan['image_sha256']
input_dir=out/'smoke-input';(input_dir/'images').mkdir(parents=True)
shutil.copy2(image,input_dir/'images/frame.png');receipt['smoke_input']=input_plan;save()
from PIL import Image
smokes=[]
for model_name,checkpoint in [('April',active),('candidate',candidate)]:
 for tool_name,filename,width in [('preview','run_segmentation_inference_preview.py',512),('comparison','build_cv_model_comparison.py',1536)]:
  target=out/f'{tool_name}-{model_name}'
  cmd=[str(R/'venv/bin/python'),str(R/'tools/segmentation'/filename),'--dataset-dir',str(input_dir),'--checkpoint',str(checkpoint),'--output-dir',str(target),'--num-samples','1','--img-width','512','--img-height','256']
  with (out/f'{tool_name}-{model_name}.log').open('w') as log:rc=subprocess.run(cmd,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=120).returncode
  paths=list(target.glob('*.png'));assert rc==0 and len(paths)==1,(model_name,tool_name,rc)
  with Image.open(paths[0]) as img:assert img.size==(width,256),img.size
  smokes.append({'model':model_name,'tool':tool_name,'exit':rc,'output':str(paths[0]),'sha256':sha(paths[0])})
receipt['smokes']=smokes;save()
backup=active.with_name('segnet_legacy_5ff60c6f.pt')
if backup.exists():assert sha(backup)==s['baseline_sha256']
else:shutil.copy2(active,backup)
assert sha(backup)==s['baseline_sha256'];receipt['rollback_path']=str(backup);save()
try:
 atomic_copy(candidate,active);assert sha(active)==s['candidate_sha256'];receipt['status']='TRIAL_DEFAULT';save()
 suite=out/'full-suite'
 with (out/'full-suite-launch.log').open('w') as log:
  rc=subprocess.run(['bash','tools/nightly/run_suite.sh',str(suite)],cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=3000).returncode
 lines=(suite/'nightly_pytest_summary.txt').read_text();fields=dict(line.split('=',1) for line in lines.splitlines() if '=' in line)
 receipt['suite']={'wrapper_exit':rc,'summary':fields};save()
 assert rc==0 and fields['suite_exit']=='0' and fields['timing_exit']=='0' and fields['failed_ids']=='0',fields
 receipt['status']='AWAITING_DEFAULT_DRIVES_AND_VISUAL_REVIEW';save()
except BaseException as exc:
 atomic_copy(backup,active);assert sha(active)==s['baseline_sha256'];receipt['status']='ROLLED_BACK';receipt['failure']=repr(exc);save();raise
print(json.dumps(receipt,indent=2))
