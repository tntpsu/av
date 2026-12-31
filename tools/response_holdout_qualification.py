"""Collect original whole-drive evidence before issuing a response qualification.

The collector runs the physical/source/model graders itself. A caller's PASS
label never substitutes for original recordings, complete coverage or errors.
"""
from datetime import datetime
from tools.response_display_bootstrap import decode_power_output
import itertools
import json
import math
from pathlib import Path
import subprocess
import hashlib
import io
import tarfile

from behavior.coordination_evidence import digest,file_sha,model_config,production_model_identity
from behavior.response_policy import ORIGINAL_POLICY
from tools.response_holdout_registration import load_registration,_read_ref,_json,_sha,_time,REQUIRED_COVERAGE,ROOT
from behavior.response_operating_profile import (
    QUALIFICATION_SCHEMA, registered_profile, required_core, required_coupled,
)

COLLECTION_SCHEMA='response_whole_drive_collection_case_v1'
COLLECTION_KEYS=frozenset(('schema','physical_registry','physical_case_id','surface','private_player',
    'native_preparation','coupled','source_capture_schema','source_revision','execution'))
EARLY_POLICY='current_keep_before_departure_window_or_selected_maneuver'
COUPLED_KEYS=frozenset(itertools.product(('awake','asleep'),('open','hold','close'),(-1,1)))


def _write(path,value):
    with Path(path).open('x') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def _source_closure(root,revision):
    """Bind actual executable sources at the frozen revision, allowing new prose."""
    if not isinstance(revision,str) or len(revision)!=40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('Exact frozen executable source revision required')
    names=subprocess.check_output(['git','ls-tree','-r','--name-only',revision],cwd=root,text=True).splitlines()
    roots=('av_stack/','behavior/','bridge/','control/','data/formats/','perception/','trajectory/','tools/')
    wanted=[n for n in names if (Path(n).suffix in ('.py','.c','.h','.sh') or n=='requirements.txt')
        and ('/' not in n or n.startswith(roots) or n.startswith('data/') and n.count('/')==1)]
    mandatory={'tools/response_holdout_qualification.py','tools/response_mechanism_validation.py',
        'tools/response_activation_validation.py','tools/response_prediction_validation.py','tools/response_native_capture.py'}
    if not mandatory<=set(wanted):raise ValueError('Frozen executable revision lacks the complete original collector')
    raw=subprocess.check_output(['git','archive','--format=tar',revision,'--',*wanted],cwd=root)
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:') as archive:
        return {str(root/e.name):hashlib.sha256(archive.extractfile(e).read()).hexdigest()
            for e in archive.getmembers() if e.isfile() and e.name in wanted}


def _player_context(registration,collection,*,source_root=None):
    """Verify actual binary files, loaded source pins, probe and build evidence."""
    source_root=Path(source_root) if source_root is not None else ROOT
    pins=registration['source_sha256'];player=_read_ref(collection['private_player'],pins)
    process=_read_ref(collection['native_preparation'],pins)
    if (player.get('schema')!='source_bound_private_player_v1' or player.get('status')!='PASS'
            or player.get('native_tree')!=registration['native_tree'] or player.get('fresh_native_build') is not True
            or player.get('drive_started') is not False or not player.get('files')
            or process.get('schema')!='c31_non_driving_native_preparation_v1'
            or process.get('status')!='PRIVATE_BUILD_AND_EDITOR_OPERATING_PROBE_PASS'
            or process.get('native_tree')!=registration['native_tree'] or process.get('drive_started') is not False
            or len(process.get('stages',[]))!=2
            or [s.get('stage') for s in process['stages']]!=['operating-probe','private-build']
            or any(s.get('exit_code')!=0 or _time(s['finished_at'])<_time(s['started_at']) for s in process['stages'])
            or player.get('probe_sha256')!=registration['native_operating_probe']['sha256']):
        raise ValueError('Actual non-driving build, source-stamped player and loaded operating probe required')
    source=Path(player['source']);backup=Path(player['backup'])
    if not source.is_absolute() or not backup.is_absolute() or source==backup:
        raise ValueError('Separate source/never-launched-backup player paths required')
    for app in (source,backup):
        stamp=Path(str(app)+'.stamp')
        if pins.get(str(stamp))!=file_sha(stamp) or stamp.read_text().strip()!=registration['native_tree']:
            raise ValueError('Private native source stamp differs')
    relative=[]
    for entry in player['files']:
        rel=Path(entry['relative_path']);relative.append(str(rel))
        if rel.is_absolute() or '..' in rel.parts or not _sha(entry['sha256']):
            raise ValueError('Exact relative native binary file identity required')
        p=source/rel;q=backup/rel
        if (pins.get(str(p))!=entry['sha256'] or pins.get(str(q))!=entry['sha256']
                or file_sha(p)!=entry['sha256'] or file_sha(q)!=entry['sha256']
                or (p.stat().st_dev,p.stat().st_ino)==(q.stat().st_dev,q.stat().st_ino)):
            raise ValueError('Original private player or independent backup changed')
    if (len(relative)!=len(set(relative))
            or set(relative)!={str(p.relative_to(source)) for p in source.rglob('*') if p.is_file()}
            or set(relative)!={str(p.relative_to(backup)) for p in backup.rglob('*') if p.is_file()}):
        raise ValueError('Complete original private player file inventory required')
    native=player.get('native_inputs')
    if type(native) is not dict or not native:
        raise ValueError('Complete native build input pins required')
    expected={n for n in subprocess.check_output(['git','ls-files','unity/AVSimulation'],cwd=source_root,text=True).splitlines() if (source_root/n).is_file()}
    if set(native)!=expected:raise ValueError('Original native build input inventory differs')
    for name,value in native.items():
        if pins.get(str(source_root/name))!=value or file_sha(source_root/name)!=value:
            raise ValueError('Native build input changed: '+name)
    for stage in process['stages']:
        log=Path(stage['log'])
        if pins.get(str(log))!=file_sha(log):raise ValueError('Original native preparation log changed')
        text=log.read_text(errors='replace')
        if 'Actually entering play mode now' in text:raise ValueError('Operating preparation unexpectedly entered play mode')
        if stage['stage']=='private-build' and 'BuildPlayerCLI: Build succeeded' not in text:
            raise ValueError('Actual native build success evidence absent')
    return player



def laboratory_context(registration):
    """Bind the intended exit registry rather than a smaller laboratory."""
    from response_prediction_contract import load_domain
    domain,lanes=load_domain(dict(domain_path=registration['domain']['path'],
        domain_sha256=registration['domain']['sha256']))
    if (lanes!=tuple(i//8 for i in range(24)) or domain.responder_id!='traffic/20'
            or domain.base_preferences!=tuple(('traffic/'+str(i),9.) for i in range(24))
            or domain.maximum_own_speed_mps!=13.):
        raise ValueError('Intended 24-actor three-lane traffic/20 constant-base9 domain required')
    return domain,lanes,_native_scope(registration,domain,lanes)


def laboratory_world(world,cell,case,parent,domain,lanes,scope):
    """Check actual authored physics before acquiring or reading future motion.

    These are the existing native/IDM assumptions, plus enough open root for
    every continuously present body through the complete registered future.
    They grant no motion permission and do not assert a successful maneuver.
    """
    def number(v):
        return type(v) in (int,float) and math.isfinite(v)
    if (world.get('loop',True) is not False or world.get('lanes')!=3 or world.get('ego_lane')!=1
            or world.get('lane_change_permitted') is not True
            or world.get('lead_vehicle',{}).get('enabled',False)
            or world.get('driver_signal_probe_lane',-1)!=-1):
        raise ValueError('Original nonlooping three-lane unprobed laboratory geometry required')
    actors=[a for a in world.get('traffic_actors',[]) if a.get('enabled',True)]
    if len(actors)!=24 or tuple(a.get('lane') for a in actors)!=lanes:
        raise ValueError('All 24 original ordered actor bodies must remain in the world')
    fixed={k:scope[k] for k in ('physics_step_s','maximum_own_speed_mps','actor_lanes',
        'actor_speed_upper_mps','own_body_length_m','actor_body_length_m','body_width_m',
        'own_station_error_m','actor_station_error_m')}
    fixed.update(origin_lane=1,target_lane=2,lane_count=3,horizon_s=ORIGINAL_POLICY['horizon_s'])
    if any(parent.get(k)!=v for k,v in fixed.items()):
        raise ValueError('Departure parent must retain the actual loaded clock, derived caps and original bodies/errors')
    bounds=dict(gap_response_delta_speed_mps=domain.bounds.delta_mps,
        gap_response_delay_s=domain.bounds.delay_s,gap_response_rate_mps2=domain.bounds.rate_mps2,
        gap_response_jerk_mps3=domain.bounds.jerk_mps3,gap_response_range_m=domain.bounds.range_m)
    # Native defaults are source-pinned. Match effective values, rather than
    # forcing redundant YAML settings when a native default already agrees.
    idm=dict(idm_comfortable_decel_mps2=(3.,scope['idm_comfortable_decel_mps2']),
        idm_min_gap_m=(2.,scope['idm_min_gap_m']),
        idm_time_headway_s=(1.5,scope['idm_time_headway_s']))
    starts=[]
    for i,a in enumerate(actors):
        mode=cell['truth_branch'] if i==20 else 'off'
        accel=a.get('idm_max_accel_mps2',-1.)
        if not number(accel):raise ValueError('Finite actual native IDM acceleration required')
        accel=accel if accel>0 else 2.
        if (a.get('reaction','scripted')!='idm' or a.get('travel_direction','same')!='same'
                or a.get('speed_profile')!={'type':'constant','speed_mps':9.}
                or a.get('gap_response_mode','off')!=mode
                or accel!=scope['actor_idm_max_accel_mps2'][i]
                or any(not number(a.get(k,d)) or a.get(k,d)!=v for k,(d,v) in idm.items())
                or a.get('gap_response_delta_speed_mps',0.)!=domain.bounds.delta_mps
                or i==20 and any(a.get(k,0.)!=v for k,v in bounds.items())):
            raise ValueError('Every actual actor must match the frozen native IDM, base, branch and response bounds')
        start=a.get('start_distance_m',40.)
        if not number(start):raise ValueError('Finite original actor spawn station required')
        starts.append(start)
    segments=world.get('segments',[])
    if not segments or any(s.get('type')!='straight' or s.get('grade',0.)!=0
            or not number(s.get('length')) or s['length']<=0 for s in segments):
        raise ValueError('Original level straight root segments required')
    limits=[world.get('speed_limit',0.)]+[s.get('speed_limit',world.get('speed_limit',0.)) for s in segments]
    if any(not number(v) or not 0<v<=scope['maximum_own_speed_mps'] for v in limits):
        raise ValueError('Actual authored road limits must remain within the loaded own-speed domain')
    duration=case.get('duration_s');own_start=world.get('start_distance')
    if not number(duration) or duration<=ORIGINAL_POLICY['horizon_s'] or not number(own_start):
        raise ValueError('Complete registered duration and explicit ego root spawn required')
    future=duration+ORIGINAL_POLICY['horizon_s']
    own_margin=math.hypot(scope['own_body_length_m'],scope['body_width_m'])/2+scope['own_station_error_m']
    actor_margin=math.hypot(scope['actor_body_length_m'],scope['body_width_m'])/2+scope['actor_station_error_m']
    if own_start<=own_margin or any(v<=actor_margin for v in starts):
        raise ValueError('Every original body must spawn fully on the open root')
    required=math.nextafter(max(own_start+scope['maximum_own_speed_mps']*future+own_margin,
        *(v+cap*future+actor_margin for v,cap in zip(starts,scope['actor_speed_upper_mps']))),math.inf)
    length=sum(s['length'] for s in segments)
    if length<=required:
        raise ValueError('Open root must cover every original actor through whole duration plus original12s future')
    return dict(actor_count=24,responder_id=domain.responder_id,root_length_m=length,
        required_open_root_length_m=required,all_actor_domain_checked=True,authority=False)


def collection_contract(registration,*,source_root=None):
    """Freeze every selection/grader/physical input before any futures are read."""
    source_root=Path(source_root) if source_root is not None else ROOT
    pins=registration['source_sha256']
    profile=registered_profile(registration)
    domain,lanes,scope=laboratory_context(registration)
    coupled=set();core=set();players={};physical={};revisions=set()
    for cell in registration['cells']:
        value=cell.get('collection')
        if (type(value) is not dict or set(value)!=COLLECTION_KEYS or value['schema']!=COLLECTION_SCHEMA
                or type(value['coupled']) is not bool or value['source_capture_schema']!='independent_common_native_input_v1'
                or type(value['physical_case_id']) is not str or not value['physical_case_id']):
            raise ValueError('Complete prospective whole-drive collection case required')
        revision=value['source_revision']
        if revision not in revisions:
            expected=_source_closure(source_root,revision)
            if any(pins.get(n)!=h or file_sha(n)!=h for n,h in expected.items()):
                raise ValueError('Complete original executable/grader source closure differs from the frozen revision')
            revisions.add(revision)
        if not {'departure','activation'}<=set(cell['permissions']):
            raise ValueError('Every new whole-drive case requires its independent departure/initial-role source owners')
        case=_read_ref(cell['validation_case'],pins)
        selection='current_applied_indication_or_evolving_response_episode' if cell['family']=='keep' else EARLY_POLICY
        if case.get('source_selection')!=selection:
            raise ValueError('Prospective complete pre-window keep/maneuver source policy required')
        if cell['family']=='recovery' and case.get('return_motion_expectation')!='return':
            raise ValueError('Recovery coverage requires an actual physical return')
        import yaml
        world=yaml.safe_load(Path(cell['world']['path']).read_bytes())
        laboratory_world(world,cell,case,_read_ref(cell['permissions']['departure'],pins),domain,lanes,scope)
        if value['coupled']:
            if cell['family']!='keep':raise ValueError('Registered extra coupled cohort is a keep control')
            coupled.add((cell['regime'],cell['truth_branch'],cell['initial_relative_role']))
        else:core.add((cell['regime'],cell['truth_branch'],cell['initial_relative_role'],cell['family']))
        registry=_read_ref(value['physical_registry'],pins);_read_ref(value['surface'],pins)
        matches=[c for c in registry.get('cases',[]) if c.get('id')==value['physical_case_id']]
        if len(matches)!=1:raise ValueError('Unique original physical case required')
        physical_case=matches[0]
        world=Path(physical_case['track']);world=world if world.is_absolute() else source_root/world
        if str(world)!=cell['world']['path'] or file_sha(world)!=cell['world']['sha256'] or physical_case.get('requested') is not False:
            raise ValueError('Physical grader case differs from the registered laboratory world')
        from tools.response_native_capture import execution_contract
        execution_contract(registration,cell)
        physical[cell['id']]=dict(registry=registry,case=physical_case)
        key=value['private_player']['sha256']
        if key not in players:players[key]=_player_context(registration,value,source_root=source_root)
    if core!=required_core(profile):
        raise ValueError('All 36 original non-coupled core keys are required; extra coupled controls cannot replace them')
    if coupled!=required_coupled(profile):
        raise ValueError('All twelve prebound coupled display/mode/initial-role controls are required')
    return dict(players=players,physical=physical)


def _acquisition_manifest(path,sha256,registration,registration_sha256,*,source_root=None):
    source_root=Path(source_root) if source_root is not None else ROOT
    if not _sha(sha256) or file_sha(path)!=sha256:raise ValueError('Exact prospective acquisition contract required')
    p=_json(Path(path).read_bytes())
    if (type(p) is not dict or set(p)!={'schema','partition','registration_sha256','created_at','capture_root','capture_helper','cells'}
            or p['schema']!='driver_response_acquisition_contract_v1' or p['partition']!=registration['partition']
            or p['registration_sha256']!=registration_sha256 or _time(p['created_at'])<_time(registration['created_at'])
            or not Path(p['capture_root']).is_absolute() or type(p['cells']) is not list
            or len(p['cells'])!=len(registration['cells'])
            or {c.get('id') for c in p['cells']}!={c['id'] for c in registration['cells']}):
        raise ValueError('Complete separately frozen independent acquisition roster required')
    helper=p['capture_helper']
    if (type(helper) is not dict or set(helper)!={'path','sha256'}
            or helper['path']!=str(source_root/'tools/response_native_capture.py')
            or registration['source_sha256'].get(helper['path'])!=helper['sha256']
            or file_sha(helper['path'])!=helper['sha256']):
        raise ValueError('Original acquisition helper source pin required')
    directories=[];receipts=[];case_folders=[]
    for c in p['cells']:
        if set(c)!={'id','recording_directory','receipt_path'} or any(not Path(c[k]).is_absolute() for k in ('recording_directory','receipt_path')):
            raise ValueError('Exact prospective acquisition folder and receipt paths required')
        for k in ('recording_directory','receipt_path'):
            if not Path(c[k]).is_relative_to(p['capture_root']):raise ValueError('Acquisition must remain on its registered SSD capture root')
        directory=Path(c['recording_directory']);receipt_path=Path(c['receipt_path'])
        if directory.parent!=receipt_path.parent or receipt_path.parent==Path(p['capture_root']):
            raise ValueError('Each fresh acquisition requires its own output folder and adjacent original recording folder')
        directories.append(directory.resolve());receipts.append(receipt_path.resolve());case_folders.append(receipt_path.parent.resolve())
    outputs=directories+receipts
    if len(case_folders)!=len(set(case_folders)) or len(outputs)!=len(set(outputs)) or any(a.is_relative_to(b) or b.is_relative_to(a)
            for i,a in enumerate(directories) for b in directories[i+1:]):
        raise ValueError('Every acquisition requires distinct nonoverlapping original physical output folders')
    if any(r.is_relative_to(d) for r in receipts for d in directories):
        raise ValueError('Acquisition receipts must remain separate from original recording payload folders')
    if any(not path.is_relative_to(Path(p['capture_root']).resolve()) for path in outputs):
        raise ValueError('Actual acquisition outputs must stay on their registered SSD root, including symlinks')
    return p


def _appledouble_recording_metadata(path):
    """Recognize a well-formed Mac metadata container, never another HDF."""
    import struct
    path=Path(path)
    if path.is_symlink() or not path.name.startswith('._recording_'):
        return False
    original=path.with_name(path.name[2:])
    if not original.is_file() or original.is_symlink():
        return False
    try:
        size=path.stat().st_size
        with path.open('rb') as stream:
            header=stream.read(26)
            if len(header)!=26:return False
            magic,version,_,count=struct.unpack('>II16sH',header)
            table_end=26+12*count
            if magic!=0x00051607 or version!=0x00020000 or not count or table_end>size:
                return False
            table=stream.read(12*count)
        if len(table)!=12*count:return False
        entries=list(struct.iter_unpack('>III',table))
        if len({i for i,_,_ in entries})!=count or any(i==0 or offset<table_end or offset+length>size for i,offset,length in entries):
            return False
        spans=sorted((offset,offset+length) for _,offset,length in entries if length)
        return all(a[1]<=b[0] for a,b in zip(spans,spans[1:]))
    except OSError:
        return False


def recording_payloads(folder):
    """List every HDF candidate while retaining verified Mac metadata files."""
    return sorted(p for p in Path(folder).glob('*.h5') if p.is_file() and not _appledouble_recording_metadata(p))


def original_recording(entry,receipt):
    """Bind the sole original runtime-named HDF without moving any source file."""
    value=receipt.get('recording')
    if type(value) is not dict or set(value)!={'path','sha256'} or not _sha(value['sha256']):
        raise ValueError('Original acquisition recording path and byte hash required')
    folder=Path(entry['recording_directory']);path=Path(value['path'])
    if (not path.is_absolute() or path.parent!=folder or path.is_symlink() or not path.is_file()
            or not path.name.startswith('recording_') or path.suffix!='.h5'
            or path.resolve().parent!=folder.resolve()):
        raise ValueError('Original runtime recording must stay in its exact prospective folder')
    payloads=recording_payloads(folder)
    if payloads!=[path] or any(p.is_symlink() for p in folder.glob('*.h5')):
        raise ValueError('Exactly one original whole recording required in the unique acquisition folder')
    return path


def verify_acquisition(cell,entry,acquisition,registration,registration_sha256,acquisition_sha256,*,source_root=None):
    """Receipt claims are checked against original bytes and later raw metadata."""
    r=_json(Path(entry['receipt_path']).read_bytes());path=original_recording(entry,r)
    if (r.get('schema')!='driver_response_whole_drive_acquisition_v1' or r.get('case_id')!=cell['id']
            or r.get('registration_sha256')!=registration_sha256 or r.get('acquisition_contract_sha256')!=acquisition_sha256
            or r.get('prospective_case_sha256')!=cell['validation_case']['sha256']
            or r.get('recording',{}).get('path')!=str(path) or r['recording'].get('sha256')!=file_sha(path)
            or type(r.get('process_exit_code')) is not int or r['process_exit_code']!=0 or r.get('stop_reason')!='duration'
            or r.get('partition')!=registration['partition'] or r.get('acquisition_valid') is not True
            or r.get('failures')!=[]
            or _time(r['started_at'])<=_time(acquisition['created_at']) or _time(r['finished_at'])<=_time(r['started_at'])):
        raise ValueError('Original unique completed acquisition receipt/raw/case binding required')
    duration=_read_ref(cell['validation_case'],registration['source_sha256'])['duration_s']
    wall=r.get('observed_wall_duration_s')
    if (r.get('requested_duration_s')!=duration or type(wall) not in (int,float)
            or not math.isfinite(wall) or wall<duration):
        raise ValueError('Original complete finite acquisition duration required')
    for key in ('launch_command','capture_environment','capture_log','storage_admission','storage_completion',
            'display_events','power_before','power_after'):
        ref=r.get(key)
        if type(ref) is not dict or set(ref)!={'path','sha256'} or not _sha(ref['sha256']) or file_sha(ref['path'])!=ref['sha256']:
            raise ValueError('Original hashed acquisition process/storage evidence required')
    command=_json(Path(r['launch_command']['path']).read_bytes())
    from tools.response_native_capture import execution_contract,launch_command,capture_environment,display_events,active_remote
    execution=execution_contract(registration,cell)
    expected_command=launch_command(registration,cell,entry,execution,duration,**({'source_root':source_root} if source_root is not None else {}))
    if command!=expected_command:
        raise ValueError('Actual complete launch differs from the frozen native/camera/world/duration inputs')
    environment=_json(Path(r['capture_environment']['path']).read_bytes())
    expected_environment = capture_environment(registration, entry, cell, execution, duration, expected_command)[1]
    if environment != expected_environment:
        raise ValueError('Actual public capture environment differs from original duration/permission/source inputs')
    from data.native_observations import requires_isolated_writer, verify_isolated_writer
    if requires_isolated_writer(_read_ref(cell['validation_case'], registration['source_sha256'])):
        import h5py
        with h5py.File(path, 'r') as recording:
            verify_isolated_writer(recording)
    if 'AV_DEVELOPMENT_PLAYER_LOG' in expected_environment:
        from tools.buffer_player_log import verified
        if not verified(Path(expected_environment['AV_DEVELOPMENT_PLAYER_LOG'])):
            raise ValueError('Original complete development player log required')
    start=_time(r['started_at']);finish=_time(r['finished_at'])
    if cell['regime']=='asleep':
        from tools.response_display_bootstrap import verify_witness,verify_recording_start
        expected_path=Path(entry['receipt_path']).parent/'display-startup.json'
        item=r.get('display_startup',{})
        if item.get('path')!=str(expected_path) or file_sha(expected_path)!=item.get('sha256'):
            raise ValueError('Original pre-controller sleeping-display receipt required')
        witness=_json(expected_path.read_bytes())
        stamp,_=verify_witness(witness,expected_helper_sha256=file_sha(Path(source_root or ROOT)/'tools/response_display_bootstrap.py'))
        if stamp!=start:raise ValueError('Capture must start at its original sleeping-display witness')
        verify_recording_start(path,witness)
        history=r.get('startup_display_events',{})
        if history.get('path')!=str(expected_path.parent/'startup-display-events.json') or file_sha(history['path'])!=history.get('sha256'):
            raise ValueError('Original separate native-startup power history required')
    wakes,interactions=display_events(Path(r['display_events']['path']).read_text(),start,finish)
    if 'power_log_raw' in r:
        raw=r['power_log_raw'];expected=Path(entry['receipt_path']).parent/'power-log.raw'
        if (type(raw) is not dict or set(raw)!={'path','sha256'} or raw['path']!=str(expected)
                or not _sha(raw['sha256']) or file_sha(expected)!=raw['sha256']):
            raise ValueError('Original complete raw power-log evidence changed')
        if display_events(decode_power_output(expected.read_bytes()),start,finish)!=(wakes,interactions):
            raise ValueError('Original complete power log differs from recorded display events')
    if (interactions or cell['regime']=='asleep' and (wakes or active_remote(decode_power_output(Path(r['power_before']['path']).read_bytes())))
            or r.get('physical_display_wakes')!=wakes or r.get('external_display_interactions')!=interactions):
        raise ValueError('Original display/remote acquisition evidence is invalid or differs from its receipt')
    if 'Traceback (most recent call last)' in Path(r['capture_log']['path']).read_text(errors='replace'):
        raise ValueError('Original acquisition log contains a Python failure')
    for key in ('storage_admission','storage_completion'):
        storage=_json(Path(r[key]['path']).read_bytes())
        if (storage.get('volume_uuid')!='15561FB0-BAE9-3A7D-90C8-3E00B7E70D5E'
                or storage.get('capture_root')!=acquisition['capture_root']
                or any(type(storage.get(k)) is not int or storage[k]<15*1024**3
                    for k in ('internal_available_bytes','external_available_bytes'))):
            raise ValueError('Original SSD identity and both 15GiB floors required')
    return r


def grade_case(registration,registration_sha256,cell,entry,acquisition,acquisition_sha256,output,*,source_root=None):
    """Execute every grader on original data, retaining all detailed outputs."""
    import h5py
    from tools.exit_traffic import analyze as physical_grade
    from tools.response_prediction_validation import analyze as prediction_grade
    from tools.response_activation_validation import assess_earliest_activation
    from tools.response_mechanism_validation import assess_mechanism
    from tools.physical_returns import assess_registered_returns
    from tools.exit_execution import recorded_network
    from response_prediction_contract import load_domain
    pins=registration['source_sha256'];out=Path(output);out.mkdir(parents=True,exist_ok=False)
    receipt=verify_acquisition(cell,entry,acquisition,registration,registration_sha256,acquisition_sha256,**({'source_root':source_root} if source_root is not None else {}))
    path=original_recording(entry,receipt);raw_sha=file_sha(path);case=_read_ref(cell['validation_case'],pins)
    domain,lanes=load_domain(dict(domain_path=registration['domain']['path'],domain_sha256=registration['domain']['sha256']))
    parent=_read_ref(cell['permissions']['departure'],pins);child=_read_ref(cell['permissions']['activation'],pins)
    with h5py.File(path,'r') as f:
        meta=_json(f.attrs.get('metadata','{}'))
        from tools.response_holdout_registration import verify_recording,recorded_producer_configuration
        cfg=recorded_producer_configuration(f)
        verify_recording(registration,registration_sha256,case,cell['validation_case']['sha256'],cfg,raw_sha,meta)
        clocks=[_json(x) for x in f['vehicle/physics_clock_json'][:]]
        span=clocks[-1]['physics_time_s']-clocks[0]['physics_time_s']
        if abs(span-case['duration_s'])>domain.maximum_source_gap_s:
            raise ValueError('Whole registered drive must cover its duration under the original source sampling bound')
        network=recorded_network(f)
        source=assess_earliest_activation(f,child,cell['permissions']['activation']['sha256'],parent,
            cell['permissions']['departure']['sha256'],domain,root_road_id=network.topology.root_road_id)
        returns=assess_registered_returns(f,cell)
        operating=None
        profile=registered_profile(registration)
        if profile is not None:
            from tools.response_operating_support import assess_operating_support
            operating=assess_operating_support(f,profile)
            _write(out/'operating-support-assessment.json',operating)
    _write(out/'source-assessment.json',source);_write(out/'physical-return-assessment.json',returns)
    physical=physical_grade(path,case_id=cell['collection']['physical_case_id'],
        surface_path=cell['collection']['surface']['path'],regime=cell['regime'],output=out/'physical',
        registry_path=cell['collection']['physical_registry']['path'])
    # Development is already bound above; it must never consume the separate
    # independent-holdout API or acquire independent qualification credit.
    binding=(dict(registration_path=registration['_original_path'],registration_sha256=registration_sha256)
        if case['partition']=='independent_holdout' else {})
    prediction=prediction_grade(path,out/'prediction',cell['validation_case']['path'],
        case_sha256=cell['validation_case']['sha256'],**binding,
        **({'registration_source_root':source_root} if source_root is not None and binding else {}))
    report=_json((out/'prediction/report.json').read_bytes());errors=_json((out/'prediction/errors.json').read_bytes())
    from tools.response_holdout_registration import verify_producer_contexts
    verify_producer_contexts(report,cell)
    with h5py.File(path,'r') as f:
        native_truth=None
        if case.get('native_observation_policy') is not None:
            from tools.response_native_observation_truth import load_native_truth
            native_truth=load_native_truth(f,case,domain,parent=parent,
                parent_sha256=cell['permissions']['departure']['sha256'])
        mechanism=assess_mechanism(f,cell,parent,cell['permissions']['departure']['sha256'],domain,source,report['forecasts'],returns,**({'native_truth':native_truth} if native_truth is not None else {}))
    _write(out/'mechanism-assessment.json',mechanism)
    # Recompute all original numerical grades; a report's PASS label is insufficient.
    from tools.coordination_qualification import grade_errors
    from behavior.coordinated_assessment import ErrorEnvelope
    violations=grade_errors(errors,ErrorEnvelope(**ORIGINAL_POLICY))
    failures=[]
    if operating is not None and operating['status']!='PASS':failures.append('operating_support')
    for name,value in (('source',source),('physical',physical),('prediction',prediction),('mechanism',mechanism),('physical_return',returns)):
        if value['status']!='PASS':failures.append(name)
    if violations or not errors or prediction['envelope_violations']!=len(violations):failures.append('original_future_errors')
    by_source={}
    for e in errors:by_source.setdefault(e['source_frame'],[]).append(e['horizon_s'])
    full_sources=[p for p in report['forecasts'] if p.get('scored_points',0)>0
        and max(by_source.get(p['frame'],[-1]))>=ORIGINAL_POLICY['horizon_s']-1e-8 and p.get('outside_domain_points')==0]
    if not full_sources:failures.append('complete_original_future_horizon')
    if file_sha(path)!=raw_sha:raise ValueError('Original raw recording changed during grading')
    result=dict(schema='response_whole_drive_assessment_v1',id=cell['id'],status='PASS' if not failures else 'NOT_MET',
        failures=failures,recording_sha256=raw_sha,prospective_case_sha256=cell['validation_case']['sha256'],
        regime=cell['regime'],truth_branch=cell['truth_branch'],initial_relative_role=cell['initial_relative_role'],family=cell['family'],
        producer_model_identity=cell['producer_model_identity'],model_configuration=cell['model_configuration'],
        signal_origin='accepted_command',scored_future_points=len(errors),envelope_violations=len(violations),
        physical_source_pass=not failures,scored_roles=mechanism['scored_roles'],maximum_horizon_s=max((e['horizon_s'] for e in errors),default=0.),
        complete_future_source_frames=[p['frame'] for p in full_sources],
        acquisition_receipt_sha256=file_sha(entry['receipt_path']),physical_assessment_sha256=file_sha(out/'physical/report.json'),
        source_assessment_sha256=file_sha(out/'source-assessment.json'),mechanism_assessment_sha256=file_sha(out/'mechanism-assessment.json'),
        errors_sha256=file_sha(out/'prediction/errors.json'),prediction_assessment_sha256=file_sha(out/'prediction/response-assessment.json'),
        original_policy=ORIGINAL_POLICY,raw_unchanged=True,driving_release_complete=False)
    if registered_profile(registration) is not None:
        result['coupled']=cell['collection']['coupled']
        result['operating_assessment_sha256']=file_sha(out/'operating-support-assessment.json')
    _write(out/'assessment.json',result)
    return dict(result,assessment_sha256=file_sha(out/'assessment.json'))


def _native_scope(registration,domain,lanes):
    from behavior.response_native_qualification import OPERATING_CONTRACT,verify_scope
    from control.acc_controller import ACCParams
    from av_stack.departure_experiment import idm_speed_ceiling
    idm=ACCParams.from_config(registration['production_model_configuration']['acc'])
    probe=_read_ref(registration['native_operating_probe'],registration['source_sha256']);identity=registration['production_model_identity']
    scope=dict(schema='native_response_qualification_scope_v1',operating_contract=OPERATING_CONTRACT,
        native_tree=registration['native_tree'],domain_sha256=registration['domain']['sha256'],model_config_sha256=identity['config_sha256'],
        model_sources_sha256=digest(identity['source_sha256']),physics_step_s=probe['physics_step_s'],
        maximum_source_gap_s=domain.maximum_source_gap_s,minimum_own_speed_mps=6.,maximum_own_speed_mps=domain.maximum_own_speed_mps,
        maximum_actor_speed_mps=domain.maximum_actor_speed_mps,own_body_length_m=5.,actor_body_length_m=5.,body_width_m=2.5,
        own_station_error_m=.1,actor_station_error_m=1.,actor_lanes=list(lanes),actor_idm_max_accel_mps2=[idm.max_accel_mps2]*len(lanes),
        actor_speed_upper_mps=[idm_speed_ceiling(base,domain.bounds.delta_mps,idm.max_accel_mps2,probe['physics_step_s']) for _,base in domain.base_preferences],
        idm_comfortable_decel_mps2=idm.comfortable_decel_mps2,idm_min_gap_m=idm.min_gap_m,idm_time_headway_s=idm.time_headway_s)
    return verify_scope(scope,registration,probe,domain,identity,lanes)


def qualify(registration_path,registration_sha256,acquisition_path,acquisition_sha256,output,*,continuation_path=None,continuation_sha256=None):
    """Only complete independent whole drives can produce a v2 receipt."""
    continuation=None;source_root=None;kwargs={}
    if continuation_path is not None or continuation_sha256 is not None:
        from tools.response_grader_continuation import load_continuation
        continuation=load_continuation(continuation_path,continuation_sha256)
        if (continuation['registration']!={'path':str(Path(registration_path).resolve()),'sha256':registration_sha256}
                or continuation['acquisition']!={'path':str(Path(acquisition_path).resolve()),'sha256':acquisition_sha256}):
            raise ValueError('Continuation cannot replace the original registration/acquisition')
        source_root=continuation['producer_root'];kwargs={'source_root':source_root}
    raw=Path(registration_path).read_bytes();registration=load_registration(registration_path,registration_sha256,**({'root':source_root} if source_root is not None else {}))
    collection_contract(registration,**kwargs)
    acquisition=_acquisition_manifest(acquisition_path,acquisition_sha256,registration,registration_sha256,**kwargs)
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    entries={e['id']:e for e in acquisition['cells']};results=[];used=set()
    # Private in-memory path is never written back into the frozen registration.
    context=dict(registration,_original_path=str(registration_path))
    for cell in registration['cells']:
        try:
            entry=entries[cell['id']]
            raw_sha=file_sha(original_recording(entry,_json(Path(entry['receipt_path']).read_bytes())))
            if raw_sha in used or raw_sha in registration['development_recording_sha256']:
                raise ValueError('Every independent whole recording must be unique and development-disjoint')
            used.add(raw_sha)
            value=grade_case(context,registration_sha256,cell,entries[cell['id']],acquisition,acquisition_sha256,out/cell['id'],**kwargs)
        except (ValueError,KeyError,TypeError,IndexError,OverflowError,OSError) as error:
            value=dict(id=cell['id'],status='NOT_MET',failures=['original_whole_drive_prerequisite_or_grade'],error=str(error))
            failure=out/cell['id'];failure.mkdir(exist_ok=True);_write(failure/'failure.json',value)
        results.append(value)
    passed=all(r['status']=='PASS' for r in results)
    summary=dict(schema='response_whole_drive_collection_v1',status='PASS' if passed else 'NOT_MET',
        registration_sha256=registration_sha256,acquisition_contract_sha256=acquisition_sha256,cells=results,
        qualification_issued=False,driving_release_complete=False)
    amendment=dict(path=str(Path(continuation_path).resolve()),sha256=continuation_sha256) if continuation is not None else None
    if amendment is not None:summary['grader_continuation']=amendment
    _write(out/'collection-report.json',summary)
    if not passed:return summary
    # Recheck all source pins after analysis and validate the receiver on the
    # exact prospective receipt bytes before publishing them.
    load_registration(registration_path,registration_sha256,**({'root':source_root} if source_root is not None else {}))
    if continuation is not None:load_continuation(continuation_path,continuation_sha256)
    from response_prediction_contract import load_domain
    from dataclasses import asdict
    from behavior.response_evidence import verify_qualification
    domain,lanes=load_domain(dict(domain_path=registration['domain']['path'],domain_sha256=registration['domain']['sha256']))
    common=registration['production_model_configuration']
    cfg={k:common[k] for k in ('control','acc','trajectory','safety')}
    cfg['behavior']=dict(lane_change=common['lane_change'],route_intent=dict(response_prediction=dict(mode='enabled',
        domain_path=registration['domain']['path'],domain_sha256=registration['domain']['sha256'])))
    profile=registered_profile(registration)
    if profile is not None:
        cfg['behavior']['route_intent']['response_prediction']['operating_profile']=profile['name']
    receipt=dict(schema_version='driver_response_holdout_qualification_v2',status='PASS',partition='independent_holdout',
        driving_release_complete=False,model_identity=registration['production_model_identity'],domain_sha256=registration['domain']['sha256'],
        response_domain=json.loads(json.dumps(asdict(domain))),policy=ORIGINAL_POLICY,prospective_policy_sha256=digest(ORIGINAL_POLICY),
        registration_json=raw.decode(),registration_sha256=registration_sha256,
        native_operating_probe_json=Path(registration['native_operating_probe']['path']).read_text(),native_scope=_native_scope(registration,domain,lanes),
        prospective_cell_ids=[c['id'] for c in registration['cells']],development_recording_sha256=registration['development_recording_sha256'],cells=results)
    if profile is not None:
        receipt.update(schema_version=QUALIFICATION_SCHEMA,operating_profile=profile,
            operating_profile_sha256=registration['operating_profile_sha256'])
    if amendment is not None:receipt['grader_continuation']=dict(amendment,contract=continuation)
    encoded=(json.dumps(receipt,indent=2,allow_nan=False)+'\n').encode()
    verify_qualification(encoded,cfg,domain)
    with (out/'qualification.json').open('xb') as stream:stream.write(encoded)
    _write(out/'issuance-receipt.json',dict(schema='response_qualification_issuance_v1',qualification_sha256=file_sha(out/'qualification.json'),
        collection_report_sha256=file_sha(out/'collection-report.json'),registration_sha256=registration_sha256,
        all_registered_cells_graded=True,driving_release_complete=False))
    return dict(summary,qualification_issued=True,qualification_sha256=file_sha(out/'qualification.json'))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('registration','registration_sha256','acquisition','acquisition_sha256','output'):
        parser.add_argument('--'+key.replace('_','-'),required=True)
    parser.add_argument('--continuation-path')
    parser.add_argument('--continuation-sha256')
    args=parser.parse_args()
    result=qualify(args.registration,args.registration_sha256,args.acquisition,args.acquisition_sha256,args.output)
    print(json.dumps(dict(status=result['status'],qualification_issued=result['qualification_issued'])))
    raise SystemExit(0 if result['qualification_issued'] else 3)
