"""Prepare an owned player and sleeping displays BEFORE controller/recording start.

The complete registered drive is recorded after this bootstrap. No frames from
an already running controller are discarded, and no physics/source gate changes.
"""
from datetime import datetime,timezone
from pathlib import Path
import argparse,ctypes,hashlib,json,math,os,plistlib,subprocess,sys,time
from urllib.request import urlopen
from urllib.error import URLError
from zoneinfo import ZoneInfo


def decode_power_output(raw):
    """Keep ASCII power-event markers while exposing non-UTF-8 bytes verbatim.

    pmset can append legacy-encoded device names. Never ignore their bytes:
    callers preserve the original output, and invalid UTF-8 is represented by
    explicit backslash escapes in the text used by the existing event parser.
    """
    if type(raw) is not bytes:raise TypeError('Original power-command bytes required')
    return raw.decode('utf-8',errors='backslashreplace')


def console_session(registry,uid):
    """Use explicit lock evidence bound to the current logged-in console user.

    macOS can omit the per-session marker after unlock. The explicit Root
    IOConsoleLocked boolean is usable with a completed, unique current login;
    absence alone is never interpreted as unlocked. Either true marker denies
    awake admission, including screen-saver/password-grace transitions.
    """
    missing=object()
    rows=[]
    def visit(value):
        if type(value) is dict:
            users=value.get('IOConsoleUsers')
            if type(users) is list:
                console=[r for r in users if type(r) is dict and r.get('kCGSSessionOnConsoleKey') is True]
                for row in console:
                    if row.get('kCGSSessionUserIDKey')==uid:
                        rows.append((row,value.get('IOConsoleLocked',missing),len(console)))
            for child in value.values():visit(child)
        elif type(value) is list:
            for child in value:visit(child)
    visit(registry)
    if len(rows)!=1 or rows[0][2]!=1:
        raise ValueError('Original current console session lock state unavailable')
    row,root,_=rows[0];session=row.get('CGSSessionScreenIsLocked',missing)
    if (any(v is not missing and type(v) is not bool for v in (root,session))
            or root is missing and session is missing
            or session is missing and row.get('kCGSessionLoginDoneKey') is not True):
        raise ValueError('Original current console session lock state unavailable')
    locked=any(v is True for v in (session,root))
    source='ioreg Root IOConsoleUsers' if root is missing else 'ioreg Root IOConsoleLocked + current IOConsoleUsers'
    return dict(schema='macos_console_session_v1',user_id=uid,on_console=True,
        locked=locked,source=source,
        observed_at=datetime.now(timezone.utc).isoformat())


def current_console_session():
    if sys.platform!='darwin':raise RuntimeError('Actual macOS console session required')
    raw=subprocess.check_output(['/usr/sbin/ioreg','-n','Root','-d','1','-a'],timeout=5)
    return console_session(plistlib.loads(raw),os.getuid())


def display_state():
    if sys.platform!='darwin':raise RuntimeError('Display bootstrap requires macOS')
    cg=ctypes.CDLL('/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics')
    cg.CGMainDisplayID.restype=ctypes.c_uint32
    cg.CGDisplayIsAsleep.argtypes=[ctypes.c_uint32];cg.CGDisplayIsAsleep.restype=ctypes.c_uint32
    cg.CGGetOnlineDisplayList.argtypes=[ctypes.c_uint32,ctypes.POINTER(ctypes.c_uint32),ctypes.POINTER(ctypes.c_uint32)]
    cg.CGGetOnlineDisplayList.restype=ctypes.c_int32
    ids=(ctypes.c_uint32*32)();count=ctypes.c_uint32()
    if cg.CGGetOnlineDisplayList(32,ids,ctypes.byref(count))!=0 or not 0<count.value<32:
        raise RuntimeError('Complete online display state is unavailable')
    return dict(main_display_id=int(cg.CGMainDisplayID()),
        displays=[dict(id=int(ids[i]),asleep=bool(cg.CGDisplayIsAsleep(ids[i]))) for i in range(count.value)])


def complete_display_state(state,asleep):
    rows=state.get('displays',[])
    return (bool(rows) and len({r.get('id') for r in rows})==len(rows)
        and state.get('main_display_id') in {r.get('id') for r in rows}
        and all(type(r.get('id')) is int and r['id']>0 and r.get('asleep') is asleep for r in rows))


def all_asleep(state):return complete_display_state(state,True)


def wake_for_player(receipt=None):
    # Finish the short activity assertion before launching the player. It is
    # outside capture; it never holds the display awake during the recorded drive.
    initial=display_state();start=datetime.now(timezone.utc);begin=time.monotonic();events=[]
    if any(r['asleep'] for r in initial['displays']):
        subprocess.run(['/usr/bin/caffeinate','-u','-t','2'],check=True,timeout=5)
        # Wait for the actual power notification before starting native physics.
        # A monitor may take several seconds to complete its wake transition.
        while time.monotonic()-begin<30.:
            text=decode_power_output(subprocess.check_output(['pmset','-g','log'],timeout=5))
            for line in text.splitlines():
                if 'Display is turned on' not in line:continue
                try:stamp=datetime.strptime(line[:19],'%Y-%m-%d %H:%M:%S').replace(tzinfo=ZoneInfo('America/New_York'))
                except ValueError:continue
                if stamp.timestamp()+1>=start.timestamp():events.append(line)
            if events and complete_display_state(display_state(),False):break
            time.sleep(.25)
        if not events:raise RuntimeError('Display did not finish waking before native player startup')
    state=display_state()
    if not complete_display_state(state,False):raise RuntimeError('Awake native bootstrap display state required')
    value=dict(schema='pre_player_awake_startup_v1',ready_at=datetime.now(timezone.utc).isoformat(),
        initial_display_state=initial,final_display_state=state,power_on_notifications=events,
        player_started=False,controller_started=False,recording_started=False)
    if receipt is not None:
        with Path(receipt).open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')
    return value


def camera_sample(bridge_url):
    if bridge_url not in ('http://localhost:8000','http://127.0.0.1:8000'):
        raise ValueError('The owned local bridge is required')
    with urlopen(bridge_url+'/api/camera/latest?camera_id=front_center',timeout=1) as stream:
        value=json.load(stream)
    # Do not retain the image: this is a startup/freshness witness, not inference.
    return {k:value.get(k) for k in ('frame_id','unity_frame_count','unity_time','latest_age_ms','camera_id')}


def fresh_camera(value):
    age=value.get('latest_age_ms')
    return (value.get('camera_id')=='front_center' and type(value.get('frame_id')) is int
        and value['frame_id']>=0 and type(value.get('unity_frame_count')) is int
        and value['unity_frame_count']>=0 and type(age) in (int,float) and math.isfinite(age) and 0<=age<=200.)


def prepare(player_pid,bridge_url,receipt,*,timeout_s=15.):
    if type(player_pid) is not int or player_pid<=0:raise ValueError('Owned native player PID required')
    path=Path(receipt).resolve()
    if path.exists() or not path.parent.is_dir():raise ValueError('New adjacent capture-startup receipt required')
    start=time.monotonic();first=None;samples=[]
    while time.monotonic()-start<timeout_s:
        os.kill(player_pid,0)
        try:sample=camera_sample(bridge_url)
        except (URLError,OSError,ValueError):time.sleep(.05);continue
        if fresh_camera(sample):
            if first is None:first=sample;samples.append(sample)
            elif sample['frame_id']>first['frame_id'] and sample['unity_frame_count']>first['unity_frame_count']:
                samples.append(sample);break
        time.sleep(.05)
    if len(samples)!=2:raise RuntimeError('Owned player did not publish advancing fresh camera frames before controller startup')
    subprocess.run(['pmset','displaysleepnow'],check=True,timeout=5)
    states=[];stable=0
    while time.monotonic()-start<timeout_s:
        os.kill(player_pid,0);state=display_state();states.append(state)
        stable=stable+1 if all_asleep(state) else 0
        if stable>=3:break
        time.sleep(.2)
    if stable<3:raise RuntimeError('Online displays did not reach a stable sleeping state before controller startup')
    # Original power witnesses are created here, before control/recording can
    # start. start_av_stack waits synchronously for this function to finish.
    for name,command in [('power',['pmset','-g','assertions']),
            ('display',['ioreg','-n','IODisplayWrangler','-r','-d','1','-w','0'])]:
        with (path.parent/(name+'-before.txt')).open('x') as stream:
            subprocess.run(command,stdout=stream,text=True,check=True,timeout=5)
    final_state=display_state()
    if not all_asleep(final_state):raise RuntimeError('Display woke before the startup witness was issued')
    value=dict(schema='pre_controller_display_startup_v1',player_pid=player_pid,
        helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        ready_at=datetime.now(timezone.utc).isoformat(),ready_monotonic_s=time.monotonic(),
        elapsed_bootstrap_s=time.monotonic()-start,camera_samples=samples,display_states=states,
        final_display_state=final_state,controller_started=False,recording_started=False,
        qualification_issued=False)
    awake_path=Path(str(path)+'.awake.json')
    if not awake_path.is_file():raise RuntimeError('Original awake pre-player bootstrap witness required')
    value['pre_player_awake_receipt']=dict(path=str(awake_path),sha256=hashlib.sha256(awake_path.read_bytes()).hexdigest())
    with path.open('x') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    print(json.dumps(dict(display_bootstrap='READY',receipt=str(path),controller_started=False)),flush=True)
    return value


def verify_witness(value,*,expected_helper_sha256):
    stamp=datetime.fromisoformat(value.get('ready_at',''))
    mono=value.get('ready_monotonic_s')
    if (value.get('schema')!='pre_controller_display_startup_v1' or stamp.utcoffset() is None
            or value.get('helper_sha256')!=expected_helper_sha256
            or type(mono) not in (int,float) or not math.isfinite(mono) or mono<=0
            or value.get('controller_started') is not False or value.get('recording_started') is not False
            or value.get('qualification_issued') is not False or not all_asleep(value.get('final_display_state',{}))):
        raise ValueError('Original pre-controller sleeping-display witness required')
    samples=value.get('camera_samples',[])
    if (len(samples)!=2 or not all(fresh_camera(s) for s in samples)
            or samples[1]['frame_id']<=samples[0]['frame_id']
            or samples[1]['unity_frame_count']<=samples[0]['unity_frame_count']):
        raise ValueError('Original advancing native camera startup witness required')
    awake=value.get('pre_player_awake_receipt',{})
    path=Path(awake.get('path',''))
    if not path.is_absolute() or hashlib.sha256(path.read_bytes()).hexdigest()!=awake.get('sha256'):
        raise ValueError('Original awake pre-player witness bytes required')
    record=json.loads(path.read_bytes())
    if (record.get('schema')!='pre_player_awake_startup_v1' or not complete_display_state(record.get('final_display_state',{}),False)
            or any(record.get(k) is not False for k in ('player_started','controller_started','recording_started'))
            or datetime.fromisoformat(record['ready_at'])>stamp):
        raise ValueError('Native player must start after the original awake bootstrap')
    return stamp,mono


def verify_recording_start(recording,value):
    """Read original primitive clocks; bootstrap must precede every input row."""
    import h5py
    with h5py.File(recording,'r') as f:
        metadata=json.loads(f.attrs['metadata']);stamp=datetime.fromisoformat(metadata['recording_start_time'])
        if stamp.utcoffset() is None:stamp=stamp.replace(tzinfo=ZoneInfo('America/New_York'))
        if stamp<datetime.fromisoformat(value['ready_at']):raise ValueError('Recorder started before display bootstrap')
        inputs=f['control/e2e_inputs_ready_mono_s'][:]
        valid=[float(t) for t in inputs if math.isfinite(float(t)) and float(t)>0]
        if not valid or min(valid)<value['ready_monotonic_s']:
            raise ValueError('A recorded driving input predates display bootstrap')
    return dict(status='PASS',recording_started_after_bootstrap=True,first_input_monotonic_s=min(valid))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--wake',action='store_true')
    parser.add_argument('--player-pid',type=int);parser.add_argument('--bridge-url');parser.add_argument('--receipt')
    args=parser.parse_args()
    if args.wake:wake_for_player(args.receipt)
    else:prepare(args.player_pid,args.bridge_url,args.receipt)


if __name__=='__main__':main()
