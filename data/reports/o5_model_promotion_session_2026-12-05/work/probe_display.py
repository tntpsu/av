"""Non-verdict check of display-off timing before qualification drives."""
from pathlib import Path
import hashlib,json,socket,subprocess,sys,time
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent;sys.path[:0]=[str(R),str(W.parent)]
import h5py
from o5_coverage_helpers import run
from tools.cadence_pattern import recording_cadence
state=json.loads((W/'state.json').read_text());out=W/'display-probe';out.mkdir(exist_ok=False)
pool=R/'data/training_recordings/o5_model_validation_20261205/probe';pool.mkdir(parents=True,exist_ok=False)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(R/'config/av_stack_config.yaml')==state['config_sha256']
assert sha(R/'data/segmentation_dataset/checkpoints/segnet_best.pt')==state['baseline_sha256']
with socket.socket() as sock:assert sock.connect_ex(('127.0.0.1',8000))!=0,'Bridge busy'
def observation(name,args):
 p=subprocess.run(args,capture_output=True,text=True);(out/name).write_text(p.stdout+p.stderr);return p.returncode
observation('power_before.txt',['pmset','-g','assertions'])
subprocess.run(['pmset','displaysleepnow'],check=True);time.sleep(2)
observation('display_before.txt',['ioreg','-n','IODisplayWrangler','-r','-d','1','-w','0'])
cmd=['caffeinate','-i',str(R/'start_av_stack.sh'),'--build-unity-player','--run-unity-player','--track-yaml','tracks/highway_3lane.yml','--duration','30','--camera-stride','1','--recording_dir',str(pool),'--segmentation-checkpoint',str(R/'data/segmentation_dataset/checkpoints/segnet_best.pt')]
(out/'command.json').write_text(json.dumps(cmd,indent=2)+'\n');print('START non-verdict display-off cadence probe',flush=True)
rc=run(cmd,out/'launch.log',330);paths=list(pool.glob('*.h5'));fail=[];result={'role':'non-verdict cadence preflight','launch_exit':rc}
if rc or len(paths)!=1:fail.append('launch/recording failure')
else:
 rec=paths[0];cadence=recording_cadence(rec)
 with h5py.File(rec,'r') as f:
  m=json.loads(f.attrs['metadata']);t=f['vehicle/unity_time'][:];n=len(t);elapsed=float(t[-1]-t[0])
 result.update(recording=str(rec),cadence=cadence,frames=n,duration_s=elapsed,checkpoint_sha256=m.get('segmentation_checkpoint_sha256'))
 if (m.get('recording_provenance') or {}).get('track_id')!='highway_3lane' or m.get('segmentation_checkpoint_sha256')!=state['baseline_sha256']:fail.append('source/weight mismatch')
 if n<500 or elapsed<28.5:fail.append('insufficient timing evidence')
 if cadence['pattern']!='asleep' or cadence['render_state']!='free-running':fail.append('display-off timing not achieved')
observation('power_after.txt',['pmset','-g','assertions'])
observation('display_after.txt',['ioreg','-n','IODisplayWrangler','-r','-d','1','-w','0'])
result.update(status='PASS' if not fail else 'NOT_MET',failures=fail)
(out/'verdict.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
if fail:raise SystemExit(1)
