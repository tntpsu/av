"""Acquire one prospectively frozen response drive on the identified SSD.

No model analysis runs during capture. Only the owned process group is stopped;
failed and interrupted outputs remain intact and cannot earn qualification.
"""
from datetime import datetime,timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import plistlib
import shutil
import signal
import socket
import subprocess
import sys
import time
from zoneinfo import ZoneInfo
from tools.response_display_bootstrap import decode_power_output

ROOT=Path(__file__).resolve().parents[1]
MOUNT=Path('/Volumes/KINGSTON')
UUID='15561FB0-BAE9-3A7D-90C8-3E00B7E70D5E'
FLOOR=15*1024**3
EXECUTION_KEYS=frozenset(('schema','overlay','native_manifest','segmentation_checkpoint','reservation_bytes'))


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with Path(path).open('x') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())


def ref(path):return dict(path=str(path),sha256=sha(path))


def now():return datetime.now(ZoneInfo('America/New_York'))


def fits_window(when,seconds):
    if when.utcoffset() is None or type(seconds) not in (int,float) or not math.isfinite(seconds) or seconds<=0:
        raise ValueError('Aware local acquisition clock and positive complete time reservation required')
    local=when.astimezone(ZoneInfo('America/New_York'))
    if (1,30)<=(local.hour,local.minute)<(5,30):return False
    protected=local.replace(hour=1,minute=30,second=0,microsecond=0)
    if protected<=local:protected+=timedelta(days=1)
    return local+timedelta(seconds=seconds)<protected


def check_pins(pins):
    drift=[p for p,h in pins.items() if not Path(p).is_file() or sha(p)!=h]
    if drift:raise ValueError('Frozen acquisition source changed: '+str(drift))


def execution_contract(registration,cell):
    """Bind the actual launch inputs to the same original producer and world."""
    from tools.response_holdout_registration import _read_ref
    from av_stack.config import load_config
    from behavior.coordination_evidence import model_config,model_identity
    pins=registration['source_sha256'];execution=_read_ref(cell['collection']['execution'],pins)
    if (set(execution)!=EXECUTION_KEYS or execution['schema']!='response_native_capture_execution_v1'
            or type(execution['reservation_bytes']) is not int or execution['reservation_bytes']<=0):
        raise ValueError('Exact original native execution inputs and full output reservation required')
    paths={}
    for key in ('overlay','native_manifest','segmentation_checkpoint'):
        value=execution[key]
        if (type(value) is not dict or set(value)!={'path','sha256'} or not Path(value['path']).is_absolute()
                or pins.get(value['path'])!=value['sha256'] or sha(value['path'])!=value['sha256']):
            raise ValueError('Frozen actual launch input differs: '+key)
        paths[key]=Path(value['path'])
    cfg=load_config(paths['overlay']);route=cfg['behavior']['route_intent'];settings=route.get('response_prediction') or {}
    native=_read_ref(execution['native_manifest'],pins)
    if (native.get('schema_version')!='connected_road_driving_v1' or native.get('track')!=cell['world']['path']
            or native.get('track_sha256')!=cell['world']['sha256'] or route.get('requested') is not False
            or route.get('track_path')!=cell['world']['path'] or route.get('track_sha256')!=cell['world']['sha256']
            or settings.get('mode') not in ('off','shadow')
            or model_config(cfg)!=cell['model_configuration'] or model_identity(cfg)!=cell['producer_model_identity']):
        raise ValueError('Native launch world, request or actual producer differs from the frozen case')
    for key in ('track','geometry','surface'):
        value=native.get(key);expected=native.get(key+'_sha256')
        if not isinstance(value,str) or pins.get(value)!=expected or sha(value)!=expected:
            raise ValueError('Every actual native road asset must be frozen: '+key)
    if route.get('surface_sha256')!=native['surface_sha256']:
        raise ValueError('Python and native physical surface differ')
    for kind,value in cell['permissions'].items():
        if settings.get(kind+'_experiment_path')!=value['path'] or settings.get(kind+'_experiment_sha256')!=value['sha256']:
            raise ValueError('Actual launch permission differs from the frozen case')
    present={k.removesuffix('_experiment_path') for k in settings if k.endswith('_experiment_path')}
    if present!=set(cell['permissions']):raise ValueError('No extra or missing experimental launch owner permitted')
    return execution


def launch_command(registration,cell,entry,execution,duration,*,source_root=None):
    player=json.loads(Path(cell['collection']['private_player']['path']).read_bytes())
    command=[str(Path(source_root or ROOT)/'start_av_stack.sh'),'--run-unity-player','--skip-unity-build-if-clean',
        '--unity-build-path',player['source'],'--track-yaml',cell['world']['path'],
        '--render-clock','display' if cell['regime']=='awake' else 'software',
        '--duration',str(duration),'--duration-clock','recorded_physics','--camera-stride','1','--config',execution['overlay']['path'],
        '--recording_dir',entry['recording_directory'],'--gt-ego-station-continuous','true',
        '--segmentation-checkpoint',execution['segmentation_checkpoint']['path']]
    from tools.response_holdout_registration import _read_ref
    from data.native_observations import POLICY as NATIVE_OBSERVATION_POLICY
    case=_read_ref(cell['validation_case'],registration['source_sha256'])
    if case.get('native_observation_policy') not in (None,NATIVE_OBSERVATION_POLICY):
        raise ValueError('Unknown prospectively bound native observation policy')
    if case.get('native_observation_policy')==NATIVE_OBSERVATION_POLICY:
        command.append('--record-native-observations')
    if cell['regime']=='asleep':
        command.extend(['--capture-display-startup-receipt',str(Path(entry['receipt_path']).parent/'display-startup.json')])
    return ['caffeinate',*(['-d','-u','-i'] if cell['regime']=='awake' else ['-i']),*command]


def launch_environment(cell,execution,duration,command,*,operating_profile=None):
    # Preserve ordinary system setup without inheriting an old experiment or
    # qualification. Only these public capture values are written to evidence.
    env={k:v for k,v in os.environ.items() if not k.startswith('AV_')}
    public=dict(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OPENBLAS_NUM_THREADS='1',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',AV_REQUIRE_ACTOR_KERNEL='1',
        AV_DURATION_TARGET_S=str(duration),AV_RUN_COMMAND=json.dumps(command),AV_TRACK_ID=cell['id'],
        AV_CONNECTED_ROAD_MANIFEST=execution['native_manifest']['path'])
    if operating_profile is not None:
        from behavior.response_operating_profile import verify_profile
        from behavior.coordination_evidence import digest
        verify_profile(operating_profile)
        if cell['regime']!='awake':raise ValueError('Display-on profile cannot capture an asleep case')
        public.update(AV_RESPONSE_OPERATING_PROFILE=operating_profile['name'],
            AV_RESPONSE_OPERATING_PROFILE_SHA256=digest(operating_profile))
    if cell.get('design_kind')=='off_no_request':
        if cell['permissions']!={}:raise ValueError('No-request control cannot carry an experimental owner')
        # Source-bound negative-control declaration. This installs a native
        # command/car/reporting lock; it supplies no prediction or maneuver permission.
        public['AV_RESPONSE_NO_REQUEST_CONTROL']='1'
    if 'departure' in cell['permissions']:
        value=cell['permissions']['departure']
        public.update(AV_RESPONSE_DEPARTURE_EXPERIMENT=value['path'],AV_RESPONSE_DEPARTURE_EXPERIMENT_SHA256=value['sha256'])
    env.update(public)
    return env,public


def capture_environment(registration, entry, cell, execution, duration, command):
    """Derive the exact public launch values from registered inputs on both sides."""
    from behavior.response_operating_profile import registered_profile
    from data.native_observations import requires_isolated_writer
    from tools.response_holdout_registration import _read_ref
    env, public = launch_environment(cell, execution, duration, command,
                                     operating_profile=registered_profile(registration))
    case = _read_ref(cell['validation_case'], registration['source_sha256'])
    if requires_isolated_writer(case):
        if '--record-native-observations' not in command:
            raise ValueError('Isolated recording requires native observations')
        public['AV_ISOLATED_HDF5_WRITER'] = env['AV_ISOLATED_HDF5_WRITER'] = '1'
    if registration.get('partition') == 'development':
        purpose = registration.get('purpose')
        if purpose in ('buffered_player_log_development', 'isolated_recorder_development'):
            path = Path(entry['receipt_path']).parent / 'player.log'
            public['AV_DEVELOPMENT_PLAYER_LOG'] = env['AV_DEVELOPMENT_PLAYER_LOG'] = str(path)
        if purpose == 'isolated_recorder_development':
            public['AV_ISOLATED_HDF5_WRITER'] = env['AV_ISOLATED_HDF5_WRITER'] = '1'
    return env, public


def active_remote(text):
    names=('Jump Desktop Connection','Jump Desktop Connect Remote Connection',
        'Jump Desktop Connect virtual display active','Codex Computer Use interaction')
    return any(any(name in line for name in names) and any(kind in line for kind in
        ('PreventSystemSleep','PreventUserIdleSystemSleep','PreventUserIdleDisplaySleep')) for line in text.splitlines())


def storage_snapshot(root,expected_device=None):
    root=Path(root)
    if not MOUNT.is_mount():raise OSError('SSD is not mounted; internal capture fallback is forbidden')
    info=plistlib.loads(subprocess.check_output(['diskutil','info','-plist',str(MOUNT)],timeout=5))
    if info.get('VolumeUUID')!=UUID or not info.get('WritableVolume'):
        raise OSError('Actual SSD identity or writability differs')
    if json.loads((MOUNT/'AV/.av-storage.json').read_text())['volume_uuid']!=UUID:
        raise OSError('SSD storage marker differs')
    device=MOUNT.stat().st_dev
    if expected_device is not None and device!=expected_device:raise OSError('SSD mount was replaced during acquisition')
    if not root.is_absolute() or not root.resolve().is_relative_to((MOUNT/'AV/captures').resolve()):
        raise OSError('Explicit SSD capture root required')
    parent=root
    while not parent.exists():
        if parent.is_symlink():raise OSError('Output has an unavailable symlink')
        parent=parent.parent
    if parent.stat().st_dev!=device:raise OSError('Output is on a different filesystem')
    return dict(volume_uuid=UUID,device=device,capture_root=str(root),
        internal_available_bytes=shutil.disk_usage(ROOT).free,external_available_bytes=shutil.disk_usage(MOUNT).free)


def require_space(snapshot,reservation=0):
    if snapshot['internal_available_bytes']<FLOOR:raise OSError('Internal OS reserve is below15GiB')
    if snapshot['external_available_bytes']<FLOOR+reservation:raise OSError('SSD reserve and complete remaining output budget are unavailable')


def group_alive(proc):
    try:os.killpg(proc.pid,0);return True
    except ProcessLookupError:return False


def stop_owned(proc):
    for sig,timeout in ((signal.SIGTERM,20),(signal.SIGKILL,5)):
        try:os.killpg(proc.pid,sig)
        except ProcessLookupError:return
        try:proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:continue
        try:os.killpg(proc.pid,0)
        except ProcessLookupError:return


def exclusive_host():
    with socket.socket() as channel:
        if channel.connect_ex(('127.0.0.1',8000))==0:raise RuntimeError('Bridge is busy; existing work will not be displaced')
    processes=subprocess.check_output(['ps','-axo','pid=,command='],text=True)
    if any('/AVSimulation.app/Contents/MacOS/' in line or 'Unity.app/Contents/MacOS/Unity' in line for line in processes.splitlines()):
        raise RuntimeError('An existing simulator or Editor is active; no competing capture')


def power(out,label):
    for name,cmd in [('power',['pmset','-g','assertions']),('display',['ioreg','-n','IODisplayWrangler','-r','-d','1','-w','0'])]:
        (out/(name+'-'+label+'.txt')).write_bytes(subprocess.check_output(cmd))


def awake_console_observation():
    """Retain actual session evidence; display power is not proof of unlock."""
    from tools.response_display_bootstrap import current_console_session
    observation=dict(observed_at=now().isoformat(),session=None,failure=None)
    try:
        observation['session']=current_console_session()
        if observation['session']['locked'] is not False:
            observation['failure']='console_session_locked'
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
        observation['failure']='console_session_unavailable:'+str(error)
    return observation


def monitor_owned_capture(proc,root,device,duration,started,interruptions,console_samples=None):
    """Stop on the first original acquisition failure; never restart a drive."""
    reason=None
    while proc.poll() is None:
        try:require_space(storage_snapshot(root,device))
        except (OSError,ValueError,subprocess.SubprocessError) as error:reason='storage_unavailable:'+str(error)
        if console_samples is not None:
            observation=awake_console_observation();console_samples.append(observation)
            reason=reason or observation['failure']
        if interruptions:reason=reason or 'interrupted'
        if time.monotonic()-started>duration+300:reason=reason or 'launch_timeout'
        if reason:stop_owned(proc);break
        time.sleep(1)
    # Cover the final polling interval too, before acquisition's finish epoch.
    if console_samples is not None and reason is None:
        observation=awake_console_observation();console_samples.append(observation)
        reason=observation['failure']
    return reason


def display_events(text,start,end):
    wakes=[];interactions=[]
    for line in text.splitlines():
        try:stamp=datetime.strptime(line[:19],'%Y-%m-%d %H:%M:%S').replace(tzinfo=ZoneInfo('America/New_York'))
        except ValueError:continue
        # The power log has whole-second resolution. Reject every wake or
        # interaction whose original time interval could overlap acquisition.
        if stamp+timedelta(seconds=1)<=start or stamp>end:continue
        if 'Display is turned on' in line:wakes.append(line)
        if ' Created ' in line and any(name in line for name in ('Codex Computer Use interaction',
                'Jump Desktop Connect Remote Connection','Jump Desktop Connect virtual display active')):
            interactions.append(line)
    return wakes,interactions


def acquire(registration_path,registration_sha256,acquisition_path,acquisition_sha256,cell_id):
    """This entry point requires a complete independent freeze, not a draft plan."""
    from tools.response_holdout_registration import load_registration,_read_ref
    from tools.response_holdout_qualification import collection_contract,_acquisition_manifest
    registration=load_registration(registration_path,registration_sha256)
    collection_contract(registration)
    acquisition=_acquisition_manifest(acquisition_path,acquisition_sha256,registration,registration_sha256)
    return capture_case(registration,registration_sha256,acquisition,acquisition_sha256,cell_id,Path(acquisition_path).parent/'acquisition-control')


def capture_case(registration,registration_sha256,acquisition,acquisition_sha256,cell_id,control):
    """Shared acquisition engine; design callers must validate their own freeze."""
    from tools.response_holdout_registration import _read_ref
    from tools.response_holdout_qualification import original_recording,recording_payloads
    if registration.get('partition') not in ('development','independent_holdout'):
        raise ValueError('Explicit validated acquisition purpose required')
    cell=next(c for c in registration['cells'] if c['id']==cell_id)
    entry=next(c for c in acquisition['cells'] if c['id']==cell_id)
    execution=execution_contract(registration,cell);pins=registration['source_sha256']
    duration=_read_ref(cell['validation_case'],pins)['duration_s']
    if not fits_window(now(),duration+600):raise RuntimeError('Complete acquisition would overlap protected01:30–05:30jobs')
    check_pins(pins);exclusive_host()
    if not (ROOT/'venv/.deps_installed').is_file():raise RuntimeError('Dependencies must already be installed before capture')
    console=None
    if cell['regime']=='awake':
        from tools.response_display_bootstrap import current_console_session
        console=current_console_session()
        if console['locked']:raise RuntimeError('Awake acquisition waits for the user to unlock the Mac; display power alone is insufficient')
    if cell['regime']=='asleep' and active_remote(decode_power_output(subprocess.check_output(['pmset','-g','assertions']))):
        raise RuntimeError('Asleep acquisition waits for the active remote/display connection to disconnect')
    root=Path(acquisition['capture_root']);snapshot=storage_snapshot(root)
    remaining=[c for c in registration['cells'] if not Path(next(e for e in acquisition['cells'] if e['id']==c['id'])['receipt_path']).exists()]
    budget=sum(execution_contract(registration,c)['reservation_bytes'] for c in remaining)
    require_space(snapshot,budget)
    pool=Path(entry['recording_directory']);out=Path(entry['receipt_path']).parent
    if out==root or pool.parent!=out:raise ValueError('Each acquisition needs its own fresh output with adjacent original recording folder')
    out.mkdir(parents=True,exist_ok=False);pool.mkdir(exist_ok=False)
    if console is not None:write(out/'console-session-before.json',console)
    control=Path(control);control.mkdir(parents=True,exist_ok=True)
    command=launch_command(registration,cell,entry,execution,duration)
    env,public=capture_environment(registration,entry,cell,execution,duration,command)
    buffered = 'AV_DEVELOPMENT_PLAYER_LOG' in public
    write(out/'command.json',command);write(out/'environment.json',public)
    write(out/'storage-admission.json',dict(snapshot,reservation_bytes=budget))
    if not fits_window(now(),duration+600):raise RuntimeError('Preparation exhausted the complete protected-job reservation')
    # Awake native startup is outside the sleeping capture interval. The shell
    # waits for the owned player/camera, sleeps the displays, writes the witness,
    # and only THEN starts the controller and recorder. No recorded rows are cut.
    power(out,'bootstrap' if cell['regime']=='asleep' else 'before')
    launcher_start=now();start=launcher_start;monotonic_start=time.monotonic();proc=None;reason=None;interruptions=[]
    startup_failure=None;startup=None;startup_ref=None
    console_samples=[] if cell['regime']=='awake' else None
    previous={sig:signal.signal(sig,lambda signum,frame:interruptions.append(signum)) for sig in (signal.SIGINT,signal.SIGTERM)}
    try:
        with (out/'launch.log').open('x') as log:
            exclusive_host()
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            reason=monitor_owned_capture(proc,root,snapshot['device'],duration,monotonic_start,interruptions,console_samples)
    finally:
        if proc is not None and (proc.poll() is None or group_alive(proc)):
            if proc.poll() is not None and reason is None:reason='owned_children_outlived_launcher'
            stop_owned(proc)
        for sig,handler in previous.items():signal.signal(sig,handler)
        finish=now();monotonic_finish=time.monotonic();wall=monotonic_finish-monotonic_start
        if cell['regime']=='asleep':
            try:
                from tools.response_display_bootstrap import verify_witness
                startup=json.loads((out/'display-startup.json').read_bytes())
                stamp,mono=verify_witness(startup,expected_helper_sha256=sha(ROOT/'tools/response_display_bootstrap.py'))
                if not launcher_start<=stamp<=finish or not monotonic_start<=mono<=monotonic_finish:
                    raise ValueError('Sleeping capture startup is outside the owned launcher interval')
                start=stamp.astimezone(ZoneInfo('America/New_York'));wall=monotonic_finish-mono
                startup_ref=ref(out/'display-startup.json')
            except (OSError,ValueError,TypeError,KeyError) as error:
                startup_failure='display_startup_invalid:'+str(error)
            for kind in ('power','display'):
                before=out/(kind+'-before.txt')
                if not before.exists():shutil.copyfile(out/(kind+'-bootstrap.txt'),before)
        write(control/(cell_id+'-process-finished.json'),dict(case_id=cell_id,registration_sha256=registration_sha256,
            started_at=start.isoformat(),finished_at=finish.isoformat(),process_exit_code=None if proc is None else proc.returncode,
            launcher_started_at=launcher_start.isoformat(),display_startup_failure=startup_failure,
            stop_reason=reason,requested_duration_s=duration,observed_wall_duration_s=wall))
    power(out,'after')
    raw_power_log=subprocess.check_output(['pmset','-g','log'])
    (out/'power-log.raw').write_bytes(raw_power_log)
    events=decode_power_output(raw_power_log)
    wakes,interactions=display_events(events,start,finish)
    (out/'display-events.txt').write_text('\n'.join(wakes+interactions)+'\n')
    startup_wakes,startup_interactions=display_events(events,launcher_start,start)
    write(out/'startup-display-events.json',dict(launcher_started_at=launcher_start.isoformat(),
        capture_started_at=start.isoformat(),wakes=startup_wakes,interactions=startup_interactions,
        controller_and_recording_started_after_startup=True))
    if not buffered:
        player_log=Path.home()/'Library/Logs/DefaultCompany/AVSimulation/Player.log'
        if player_log.is_file():shutil.copyfile(player_log,out/'player.log')
    # Retain the exact bridge/client diagnostics before the next owned run can
    # replace them. This occurs only after acquisition has stopped.
    for name in ('av_bridge.log','av_stack.log'):
        original=ROOT/'tmp/logs'/name
        if original.is_file():shutil.copyfile(original,out/name)
    completion=storage_snapshot(root,snapshot['device']);require_space(completion)
    write(out/'storage-completion.json',completion)
    check_pins(pins)
    records=[p for p in recording_payloads(pool) if not p.is_symlink()]
    failures=[]
    if buffered:
        from tools.buffer_player_log import verified
        if not verified(out/'player.log'):
            failures.append('incomplete_player_log')
    if proc is None or proc.returncode!=0:failures.append('launch_exit')
    if reason:failures.append(reason)
    if startup_failure:failures.append(startup_failure)
    if len(records)!=1:failures.append('exactly_one_original_whole_recording')
    if interactions:failures.append('external_display_interaction')
    if cell['regime']=='asleep' and wakes:failures.append('physical_display_woke')
    if 'Traceback (most recent call last)' in (out/'launch.log').read_text(errors='replace'):failures.append('python_traceback')
    run_reason=None
    if len(records)==1:
        # Read primitives only after the owned capture has finished. Never load
        # the archived forecast-input/controller snapshots.
        import h5py
        with h5py.File(records[0],'r') as f:
            provenance=json.loads(f.attrs.get('metadata','{}')).get('recording_provenance',{})
            run_reason=provenance.get('run_end_reason')
            if public.get('AV_ISOLATED_HDF5_WRITER') == '1':
                from data.native_observations import verify_isolated_writer
                try:
                    verify_isolated_writer(f)
                except (KeyError, ValueError, TypeError, OSError) as error:
                    failures.append('isolated_writer:' + str(error))
            if provenance.get('duration_target_s')!=duration or run_reason!='duration':failures.append('original_duration_provenance')
        if cell['regime']=='asleep' and startup is not None:
            from tools.response_display_bootstrap import verify_recording_start
            try:verify_recording_start(records[0],startup)
            except (OSError,ValueError,KeyError,TypeError) as error:failures.append('pre_bootstrap_recording:'+str(error))
    receipt=dict(schema='driver_response_whole_drive_acquisition_v1',partition=registration['partition'],case_id=cell_id,
        registration_sha256=registration_sha256,acquisition_contract_sha256=acquisition_sha256,
        prospective_case_sha256=cell['validation_case']['sha256'],
        recording=ref(records[0]) if len(records)==1 else None,process_exit_code=None if proc is None else proc.returncode,
        stop_reason=reason or run_reason,started_at=start.isoformat(),finished_at=finish.isoformat(),
        requested_duration_s=duration,observed_wall_duration_s=wall,
        launch_command=ref(out/'command.json'),capture_environment=ref(out/'environment.json'),capture_log=ref(out/'launch.log'),
        power_log_raw=ref(out/'power-log.raw'),display_events=ref(out/'display-events.txt'),power_before=ref(out/'power-before.txt'),power_after=ref(out/'power-after.txt'),
        storage_admission=ref(out/'storage-admission.json'),storage_completion=ref(out/'storage-completion.json'),
        acquisition_valid=not failures,failures=failures,physical_display_wakes=wakes,external_display_interactions=interactions,
        qualifying_full_milestone=False)
    if cell['regime']=='asleep':
        receipt.update(display_startup=startup_ref,startup_display_events=ref(out/'startup-display-events.json'),
            launcher_started_at=launcher_start.isoformat())
    if console_samples is not None:
        write(out/'console-session-monitor.json',dict(schema='awake_console_acquisition_monitor_v1',
            initial_session=console,observations=console_samples,qualification_issued=False))
        receipt['console_session_monitor']=ref(out/'console-session-monitor.json')
    if len(records)==1:original_recording(entry,receipt)
    write(entry['receipt_path'],receipt)
    # No compression or housekeeping on the real-time controller or recorder.
    # Preserve the remaining drive budget and all original qualification files.
    from tools.development_storage import retain_development
    retain_development(registration,cell,receipt,FLOOR+budget-execution['reservation_bytes'])
    print(json.dumps(dict(case_id=cell_id,acquisition_valid=not failures,failures=failures)),flush=True)
    return receipt


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('registration','registration_sha256','acquisition','acquisition_sha256','case_id'):
        parser.add_argument('--'+name.replace('_','-'),required=True)
    args=parser.parse_args()
    result=acquire(args.registration,args.registration_sha256,args.acquisition,args.acquisition_sha256,args.case_id)
    raise SystemExit(0 if result['acquisition_valid'] else 3)
