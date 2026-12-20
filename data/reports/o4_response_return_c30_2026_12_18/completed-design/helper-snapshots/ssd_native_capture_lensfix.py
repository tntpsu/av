"""Sequential frozen Unity acquisition on the identified SSD; no live analysis.

Source/player pins, complete-output admission and live internal/external floors
are mandatory. Stop only the owned launch group; retain every interrupted file.
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import os
import plistlib
import shutil
import signal
import socket
import subprocess
import sys
import time

D=Path(__file__).resolve().parent
C=D/'repo'
UUID='15561FB0-BAE9-3A7D-90C8-3E00B7E70D5E'
MOUNT=Path('/Volumes/KINGSTON')
FLOOR=15*2**30


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write(p,value):
    with p.open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def now():
    return datetime.now(ZoneInfo('America/New_York'))


def check_source(plan):
    drift=[p for p,h in plan['source_sha256'].items() if not Path(p).is_file() or sha(p)!=h]
    if drift:
        raise ValueError('Frozen source drift: '+str(drift))


def storage_snapshot(root, expected_device=None):
    if not MOUNT.is_mount():
        raise OSError('SSD is not mounted; no internal fallback')
    info=plistlib.loads(subprocess.check_output(
        ['diskutil','info','-plist',str(MOUNT)],timeout=5))
    if info.get('VolumeUUID')!=UUID or not info.get('WritableVolume'):
        raise OSError('SSD identity or writability differs')
    device=MOUNT.stat().st_dev
    if expected_device is not None and device!=expected_device:
        raise OSError('SSD mount was replaced')
    if json.loads((MOUNT/'AV/.av-storage.json').read_text())['volume_uuid']!=UUID:
        raise OSError('SSD marker differs')
    if not root.is_absolute() or not root.resolve().is_relative_to(MOUNT/'AV/captures'):
        raise OSError('Output escapes the explicit SSD capture root')
    parent=root
    while not parent.exists():
        if parent.is_symlink():
            raise OSError('Output has an unavailable symlink')
        parent=parent.parent
    if parent.stat().st_dev!=device:
        raise OSError('Output is on a different filesystem')
    return dict(device=device,external_free=shutil.disk_usage(MOUNT).free,
                internal_free=shutil.disk_usage(C).free,volume_uuid=info['VolumeUUID'])


def require_space(snapshot,budget=0):
    if snapshot['internal_free']<FLOOR:
        raise OSError('Internal OS reserve is below15GiB')
    if snapshot['external_free']<FLOOR+budget:
        raise OSError('SSD reserve plus complete output budget is unavailable')


def stop_owned(proc):
    for sig in (signal.SIGTERM,signal.SIGKILL):
        try:
            os.killpg(proc.pid,sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=20 if sig==signal.SIGTERM else 5)
            try:
                os.killpg(proc.pid,0)
            except ProcessLookupError:
                return
        except subprocess.TimeoutExpired:
            pass


def power(out,label):
    for name,cmd in [('power',['pmset','-g','assertions']),
                     ('display',['ioreg','-n','IODisplayWrangler','-r','-d','1','-w','0'])]:
        (out/f'{name}-{label}.txt').write_text(subprocess.check_output(cmd,text=True))


def active_remote_connection(text):
    return any(('Jump Desktop Connection' in line or 'Jump Desktop Connect Remote Connection' in line
                or 'Jump Desktop Connect virtual display active' in line)
               and ('PreventSystemSleep' in line or 'PreventUserIdleSystemSleep' in line
                    or 'PreventUserIdleDisplaySleep' in line) for line in text.splitlines())


def recording_payloads(pool):
    return sorted(p for p in pool.glob('recording_*.h5') if p.is_file() and not p.is_symlink())


def acquire(base,name):
    plan=json.loads((base/'plan.json').read_text())
    cells={c['id']:c for c in plan['cells']}
    cell=cells[name]
    check_source(plan)
    player=Path(plan['player']).resolve()
    assert player==D/'artifacts/private-player/AVSimulation.app','Only new private app may launch'
    tree=subprocess.check_output(['git','rev-parse','HEAD:unity/AVSimulation'],cwd=C,text=True).strip()
    assert Path(str(player)+'.stamp').read_text().strip()==tree,'Native app tree stamp differs'
    assert not subprocess.check_output(['git','status','--porcelain','--',
        'unity/AVSimulation/Assets','unity/AVSimulation/Packages','unity/AVSimulation/ProjectSettings'],cwd=C,text=True).strip()
    assert (C/'venv/.deps_installed').is_file(),'Refuse dependency installation during capture'
    n=now()
    if (1,30)<=(n.hour,n.minute)<(5,30):
        raise RuntimeError('Protected nightly window; no displacement')
    with socket.socket() as s:
        if s.connect_ex(('127.0.0.1',8000))==0:
            raise RuntimeError('Bridge is busy; do not displace it')
    if cell['regime']=='asleep' and active_remote_connection(
            subprocess.check_output(['pmset','-g','assertions'],text=True)):
        raise RuntimeError('Asleep acquisition waits for remote connection to disconnect')
    root=Path(plan['capture_root'])
    snapshot=storage_snapshot(root)
    budget=sum(plan['storage_budget']['per_cell_reservation_bytes'][c['id']]
               for c in plan['cells'] if not (root/c['id']/'receipt.json').exists())
    require_space(snapshot,budget)
    root.mkdir(parents=True,exist_ok=True)
    out=root/name
    out.mkdir(exist_ok=False)
    pool=out/'recordings'
    pool.mkdir()
    alias=base/name
    if alias.is_symlink():
        assert alias.readlink()==out,'Original cell alias differs'
    else:
        alias.symlink_to(out,target_is_directory=True)
    a=cell['assets']
    cmd=[str(C/'start_av_stack.sh'),'--run-unity-player','--skip-unity-build-if-clean',
         '--unity-build-path',str(player),'--track-yaml',a['track'],
         '--duration',str(cell['duration_s']),'--camera-stride','1','--config',a['overlay'],
         '--recording_dir',str(pool),'--gt-ego-station-continuous','true',
         '--segmentation-checkpoint',plan['checkpoint']]
    env=os.environ.copy()
    for key in ['AV_JUNCTION_SHADOW_MANIFEST','AV_CONNECTED_ROAD_MANIFEST','AV_NATIVE_WORLD_CAPTURE_MANIFEST']:
        env.pop(key,None)
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
               OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
               AV_CONNECTED_ROAD_MANIFEST=a['native_manifest'])
    for key in ('AV_RESPONSE_DEPARTURE_EXPERIMENT','AV_RESPONSE_DEPARTURE_EXPERIMENT_SHA256'):
        env.pop(key,None)
    if cell['experiment_kind']=='departure':
        env.update(AV_RESPONSE_DEPARTURE_EXPERIMENT=cell['experiment_path'],AV_RESPONSE_DEPARTURE_EXPERIMENT_SHA256=cell['experiment_sha256'])
    if cell['regime']=='asleep':
        subprocess.run(['pmset','displaysleepnow'],check=True)
        time.sleep(2)
        cmd=['caffeinate','-i',*cmd]
    else:
        cmd=['caffeinate','-d','-u','-i',*cmd]
    power(out,'before')
    write(out/'command.json',cmd)
    write(out/'storage-admission.json',dict(snapshot=snapshot,budget_bytes=budget,
          reserve_bytes=FLOOR,plan_sha256=sha(base/'plan.json'),payload_discovery='recording_*.h5'))
    start=now()
    print('START',name,start.isoformat(),flush=True)
    reason=None
    interruption=[]
    previous={sig:signal.signal(sig,lambda received,frame:interruption.append(received))
              for sig in (signal.SIGINT,signal.SIGTERM)}
    proc=None
    try:
        with (out/'launch.log').open('w') as log:
            proc=subprocess.Popen(cmd,cwd=C,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            deadline=time.monotonic()+cell['duration_s']+300
            while proc.poll() is None:
                try:
                    require_space(storage_snapshot(root,snapshot['device']))
                except (OSError,subprocess.SubprocessError,ValueError) as error:
                    reason='storage_unavailable:'+str(error)
                if interruption:
                    reason='interrupted'
                if time.monotonic()>deadline:
                    reason='launch_timeout'
                if reason:
                    stop_owned(proc)
                    break
                time.sleep(1)
    finally:
        if proc is not None and proc.poll() is None:
            stop_owned(proc)
        for sig,handler in previous.items():
            signal.signal(sig,handler)
    end=now()
    control=base/'acquisition-control'
    control.mkdir(exist_ok=True)
    write(control/(name+'-process-finished.json'),dict(cell=name,started_at=start.isoformat(),
          finished_at=end.isoformat(),returncode=proc.returncode,storage_stop_reason=reason,
          output=str(out),plan_sha256=sha(base/'plan.json')))
    # The local control receipt survives even if the external disk disappeared.
    require_space(storage_snapshot(root,snapshot['device']))
    power(out,'after')
    log=Path('/Users/philtullai/Library/Logs/DefaultCompany/AVSimulation/Player.log')
    if log.exists():
        shutil.copyfile(log,out/'player.log')
    events=subprocess.check_output(['pmset','-g','log'],text=True)
    (out/'display-events.txt').write_text('\n'.join(x for x in events.splitlines()
        if 'Display is turned' in x)+'\n')
    wakes=[]
    interactions=[]
    for line in events.splitlines():
        try:
            t=datetime.strptime(line[:19],'%Y-%m-%d %H:%M:%S').replace(tzinfo=ZoneInfo('America/New_York'))
        except ValueError:
            continue
        if not start<=t<=end:
            continue
        if 'Display is turned on' in line:
            wakes.append(line)
        if ' Created ' in line and any(v in line for v in [
                'Codex Computer Use interaction','Jump Desktop Connect Remote Connection',
                'Jump Desktop Connect virtual display active']):
            interactions.append(line)
    check_source(plan)
    records=recording_payloads(pool)
    failures=[]
    if proc.returncode!=0:
        failures.append('launch_exit')
    if reason:
        failures.append(reason)
    if len(records)!=1:
        failures.append('recording_count')
    if 'Traceback (most recent call last)' in (out/'launch.log').read_text():
        failures.append('python_traceback')
    if interactions:
        failures.append('external_display_interaction')
    if cell['regime']=='asleep' and wakes:
        failures.append('physical_display_woke')
    receipt=dict(cell=cell,started_at=start.isoformat(),finished_at=end.isoformat(),
        acquisition_valid=not failures,failures=failures,returncode=proc.returncode,
        physical_display_wakes=wakes,external_display_interactions=interactions,
        recordings=[dict(path=str(p),sha256=sha(p)) for p in records],
        sidecar_artifacts=[dict(path=str(p),sha256=sha(p)) for p in sorted(pool.glob('*.coordination/**/*'))
                           if p.is_file() and not p.name.startswith('._')],
        purpose=plan['purpose'],qualifying_full_milestone=False,
        volume_uuid=UUID,storage_stop_reason=reason,storage_final=storage_snapshot(root,snapshot['device']))
    write(out/'receipt.json',receipt)
    print('CAPTURE',name,not failures,failures,flush=True)
    return 3 if failures else 0


if __name__=='__main__':
    assert len(sys.argv)==3,'Supply frozen plan directory and one unique cell ID'
    raise SystemExit(acquire(Path(sys.argv[1]).resolve(),sys.argv[2]))
