"""Sequential bounded acquisition; no assessment or encoding while native runs."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,os,shutil,signal,socket,subprocess,sys,time

D=Path(__file__).resolve().parent
C=D/'repo'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def now():return datetime.now(ZoneInfo('America/New_York'))
def check(plan):
    drift=[p for p,h in plan['source_sha256'].items() if not Path(p).is_file() or sha(p)!=h]
    if drift:raise ValueError('Source drift: '+str(drift))
def power(out,label):
    for n,cmd in [('power',['pmset','-g','assertions']),('display',['ioreg','-n','IODisplayWrangler','-r','-d','1','-w','0'])]:
        (out/f'{n}-{label}.txt').write_text(subprocess.check_output(cmd,text=True))

base=Path(sys.argv[1]).resolve();plan=json.loads((base/'plan.json').read_text())
player=Path(plan['player']).resolve()
assert player.is_relative_to((D/'artifacts/private-player').resolve()), 'Only private player may be launched'
assert (Path(str(player)+'.stamp').read_text().strip()==subprocess.check_output(['git','rev-parse','HEAD:unity/AVSimulation'],cwd=C,text=True).strip()), 'Native tree stamp mismatch'
assert not subprocess.check_output(['git','status','--porcelain','--','unity/AVSimulation/Assets','unity/AVSimulation/Packages','unity/AVSimulation/ProjectSettings'],cwd=C,text=True).strip(), 'Native source drift; do not allow an implicit build'
selected=sys.argv[2:];assert selected and len(set(selected))==len(selected)
cells={c['id']:c for c in plan['cells']};assert set(selected)<=set(cells)
batch=base/('batch-'+selected[0]);batch.mkdir(exist_ok=False)
results=[];error=None
try:
    check(plan)
    for name in selected:
        cell=cells[name];check(plan);n=now()
        assert not(2<=n.hour<5 or n.hour==5 and n.minute<30 or n.hour==1 and n.minute>=30),'Protected nightly window'
        assert shutil.disk_usage(C).free>=15*1024**3,'Disk reserve'
        with socket.socket() as s:assert s.connect_ex(('127.0.0.1',8000))!=0,'Bridge busy; no displacement'
        out=base/name;out.mkdir(exist_ok=False);pool=out/'recordings';pool.mkdir()
        a=cell['assets']
        cmd=[str(C/'start_av_stack.sh'),'--run-unity-player','--skip-unity-build-if-clean','--unity-build-path',plan['player'],
             '--track-yaml',a['track'],'--duration',str(cell['duration_s']),
             '--camera-stride','1','--config',a['overlay'],'--recording_dir',str(pool),
             '--gt-ego-station-continuous','true','--segmentation-checkpoint',plan['checkpoint']]
        env=os.environ.copy()
        for key in ['AV_JUNCTION_SHADOW_MANIFEST','AV_CONNECTED_ROAD_MANIFEST','AV_NATIVE_WORLD_CAPTURE_MANIFEST']:env.pop(key,None)
        env['AV_CONNECTED_ROAD_MANIFEST']=a['native_manifest']
        if cell['regime']=='asleep':subprocess.run(['pmset','displaysleepnow'],check=True);time.sleep(2);cmd=['caffeinate','-i',*cmd]
        else:cmd=['caffeinate','-d','-u','-i',*cmd]
        power(out,'before');write(out/'command.json',cmd);start=now()
        print('START',name,start.isoformat(),flush=True)
        with (out/'launch.log').open('w') as log:
            proc=subprocess.Popen(cmd,cwd=C,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:code=proc.wait(timeout=cell['duration_s']+300)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM);code=proc.wait(timeout=20)
        end=now();power(out,'after')
        player=Path('/Users/philtullai/Library/Logs/DefaultCompany/AVSimulation/Player.log')
        if player.exists():shutil.copyfile(player,out/'player.log')
        events=subprocess.check_output(['pmset','-g','log'],text=True)
        (out/'display-events.txt').write_text('\n'.join(x for x in events.splitlines() if 'Display is turned' in x)+'\n')
        wakes=[];interactions=[]
        for line in events.splitlines():
            try:t=datetime.strptime(line[:19],'%Y-%m-%d %H:%M:%S').replace(tzinfo=ZoneInfo('America/New_York'))
            except ValueError:continue
            if not start<=t<=end:continue
            if 'Display is turned on' in line:wakes.append(line)
            if ' Created ' in line and any(v in line for v in ['Codex Computer Use interaction','Jump Desktop Connect Remote Connection','Jump Desktop Connect virtual display active']):interactions.append(line)
        check(plan);records=list(pool.glob('*.h5'));fail=[]
        if code!=0:fail.append('launch_exit')
        if len(records)!=1:fail.append('recording_count')
        if 'Traceback (most recent call last)' in (out/'launch.log').read_text():fail.append('python_traceback')
        if interactions:fail.append('external_display_interaction')
        if cell['regime']=='asleep' and wakes:fail.append('physical_display_woke')
        row=dict(cell=cell,started_at=start.isoformat(),finished_at=end.isoformat(),
                 acquisition_valid=not fail,failures=fail,returncode=code,
                 physical_display_wakes=wakes,external_display_interactions=interactions,
                 recordings=[dict(path=str(p),sha256=sha(p)) for p in records],
                 purpose=plan['purpose'],qualifying_full_milestone=False)
        write(out/'receipt.json',row);results.append(row);write(batch/'results.json',results)
        print('CAPTURE',name,not fail,fail,flush=True)
        if fail:raise ValueError(fail)
except BaseException as e:error=repr(e)
write(batch/'verdict.json',dict(acquisition_complete=error is None and len(results)==len(selected),
      error=error,selected=selected,completed=len(results),functional_grade='PENDING',plan_sha256=sha(base/'plan.json')))
print('BATCH_FINISHED',error,flush=True)
raise SystemExit(0 if error is None else 3)
