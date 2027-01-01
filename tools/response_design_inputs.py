"""Assemble rejected drafts, then freeze checked fixed-eight design inputs.

Neither input generation nor freezing provides driving/model qualification.
No native player is launched by this module.
"""
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime,timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from behavior.response_operating_profile import (
    DISPLAY_ON_NAME, DESIGN_DRAFT_SCHEMA, DESIGN_SCHEMA, registered_profile, profile_fields,
)

ROOT=Path(__file__).resolve().parents[1]
DRAFT_SCHEMA='driver_response_selective_design_draft_v1'


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def pin(path,pins):
    path=Path(path).resolve();value=sha(path);pins[str(path)]=value
    return dict(path=str(path),sha256=value)


def save(path,value,pins):write(path,value);return pin(path,pins)


def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def read_ref(value):
    path=Path(value['path'])
    if not path.is_absolute() or sha(path)!=value['sha256']:raise ValueError('Original checked evidence changed')
    return path.read_bytes()


def development_ledger(roots,output,previous=None):
    """Hash original old/development HDFs; only primitive metadata is decoded."""
    from tools.response_native_capture import exclusive_host
    exclusive_host()
    import h5py
    entries={};ids=set();parents=[]
    if previous is not None:
        p=json.loads(Path(previous).read_bytes())
        if p.get('schema')!='response_development_ledger_v1':raise ValueError('Original development ledger required')
        entries={e['sha256']:e for e in p['recordings']};ids.update(p['case_ids']);parents.append(dict(path=str(Path(previous).resolve()),sha256=sha(previous)))
    seen=set()
    for root in roots:
        root=Path(root)
        paths=[root] if root.is_file() else root.rglob('*.h5')
        for path in paths:
            if not path.is_file():continue
            real=path.resolve()
            if str(real) in seen:continue
            seen.add(str(real));digest=sha(real);names={real.stem};metadata_error=None
            try:
                with h5py.File(real,'r') as f:
                    meta=json.loads(f.attrs.get('metadata','{}'));track=meta.get('recording_provenance',{}).get('track_id')
                    if isinstance(track,str) and track and track!='unknown':names.add(track)
                    if 'vehicle/response_departure_experiment_json' in f:
                        for row in f['vehicle/response_departure_experiment_json'][:128]:
                            if row.strip():
                                value=json.loads(row);cid=value.get('case_id')
                                if isinstance(cid,str) and cid:names.add(cid)
                                break
            except (OSError,ValueError,TypeError,KeyError) as error:metadata_error=str(error)
            ids.update(names)
            entries[digest]=dict(path=str(real),sha256=digest,case_ids=sorted(names),metadata_error=metadata_error)
    if not entries or not ids:raise ValueError('Nonempty original development exclusion ledger required')
    value=dict(schema='response_development_ledger_v1',created_at=datetime.now(timezone.utc).isoformat(),
        case_ids=sorted(ids),recording_sha256=sorted(entries),recordings=[entries[k] for k in sorted(entries)],
        previous_ledgers=parents,raw_modified=False,controller_snapshots_deserialized=False)
    write(output,value);return value


def assemble_case(folder,cid,regime,kind,assets,domain_ref,scope,common,common_config,native_tree,pins,checkpoint,reservation,*,operating_profile=None):
    """Build one actual config/permission/case chain, without acquiring data."""
    import yaml
    from av_stack.config import load_config
    from av_stack.departure_experiment import SCHEMA,SCOPE
    from av_stack.activation_experiment import SCHEMA as ACTIVATION_SCHEMA,SCOPE as ACTIVATION_SCOPE
    from av_stack.return_experiment import SCHEMA as RETURN_SCHEMA,SCOPE as RETURN_SCOPE
    from behavior.coordination_evidence import digest,model_config,model_identity
    from tools.response_holdout_registration import SELECTIVE_DESIGN_SPECS
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    branch,role,family,coupled=SELECTIVE_DESIGN_SPECS[kind];negative=kind=='off_no_request'
    overlay=yaml.safe_load(Path(assets['overlay']).read_bytes())
    settings=dict(mode='off') if negative else dict(mode='shadow',domain_path=domain_ref['path'],domain_sha256=domain_ref['sha256'])
    if operating_profile is not None:
        if operating_profile!=DISPLAY_ON_NAME or regime!='awake':raise ValueError('Supported awake design profile required')
        settings['operating_profile']=operating_profile
    overlay['behavior']['route_intent'].update(yield_behind=False,coordination_mode='off',response_prediction=settings)
    permissions={}
    if not negative:
        parent=dict(schema=SCHEMA,partition='development',scope=SCOPE,case_id=cid,track_sha256=assets['track_sha256'],
            surface_sha256=assets['surface_sha256'],domain_sha256=domain_ref['sha256'],model_config_sha256=common['config_sha256'],
            model_sources_sha256=digest(common['source_sha256']),native_tree=native_tree,origin_lane=1,target_lane=2,lane_count=3,
            start_time_s=285.,end_time_s=305.,horizon_s=12.,signal_start_time_s=60.,signal_end_time_s=330.,
            **{k:deepcopy(scope[k]) for k in ('physics_step_s','maximum_own_speed_mps','actor_speed_upper_mps','actor_lanes',
                'own_body_length_m','actor_body_length_m','body_width_m','own_station_error_m','actor_station_error_m')})
        permissions['departure']=save(folder/'departure.json',parent,pins)
        child={k:parent[k] for k in ('case_id','track_sha256','surface_sha256','domain_sha256','model_config_sha256','model_sources_sha256','native_tree')}
        activation=dict(child,schema=ACTIVATION_SCHEMA,partition='development',scope=ACTIVATION_SCOPE,
            departure_manifest_sha256=permissions['departure']['sha256'],initial_relative_role=role,start_time_s=60.,end_time_s=100.)
        permissions['activation']=save(folder/'activation.json',activation,pins)
        if family=='recovery':
            permission=dict(child,schema=RETURN_SCHEMA,partition='development',scope=RETURN_SCOPE,
                departure_manifest_sha256=permissions['departure']['sha256'],request_condition='resolved_reachable')
            permissions['return']=save(folder/'return.json',permission,pins)
        for name,value in permissions.items():settings.update({name+'_experiment_path':value['path'],name+'_experiment_sha256':value['sha256']})
    overlay_path=folder/'overlay.yml';overlay_path.write_text(yaml.safe_dump(overlay,sort_keys=False));overlay_ref=pin(overlay_path,pins)
    cfg=load_config(overlay_path);actual_config=model_config(cfg)
    expected=deepcopy(common_config)
    if negative:expected.pop('response_domain_sha256',None)
    for name,value in permissions.items():expected['response_'+name+'_experiment_sha256']=value['sha256']
    if digest(actual_config)!=digest(expected):raise ValueError('Actual case overlay changed frozen numerical configuration')
    from data.native_observations import ISOLATED_WRITER, POLICY as NATIVE_OBSERVATION_POLICY
    case=dict(schema='driver_response_validation_case_v1',partition='development',id=cid,truth_branch=branch,
        native_observation_policy=NATIVE_OBSERVATION_POLICY, native_recording_writer=ISOLATED_WRITER,
        signal_origin='accepted_command',duration_s=350.,track_sha256=assets['track_sha256'],domain_sha256=domain_ref['sha256'],
        source_selection='no_request_off_control' if negative else 'current_applied_indication_or_evolving_response_episode'
            if family=='keep' else 'current_keep_before_departure_window_or_selected_maneuver')
    for name,value in permissions.items():case[name+'_experiment_sha256']=value['sha256']
    if family=='recovery':case.update(return_motion_expectation='return',return_source_policy='independently_verified_external_purpose_v1')
    case_ref=save(folder/'validation-case.json',case,pins)
    execution=save(folder/'execution.json',dict(schema='response_native_capture_execution_v1',overlay=overlay_ref,
        native_manifest=pin(assets['native_manifest'],pins),segmentation_checkpoint=checkpoint,reservation_bytes=reservation),pins)
    return dict(id=cid,regime=regime,design_kind=kind,truth_branch=branch,initial_relative_role=role,family=family,
        world=pin(assets['track'],pins),permissions=permissions,validation_case=case_ref,model_configuration=actual_config,
        producer_model_identity=model_identity(cfg),collection=dict(coupled=coupled,execution=execution)),cfg


def prepare_draft(output,prefix,native_directory,checkpoint,ledger,*,source_revision=None,reservation_bytes=6*1024**3,operating_profile=None):
    if operating_profile not in (None,DISPLAY_ON_NAME):raise ValueError('Explicit supported operating profile required')
    from tools.response_native_capture import exclusive_host
    exclusive_host()
    from av_stack.config import load_config
    from behavior.coordination_evidence import digest,production_model_config,production_model_identity
    from behavior.driver_response_model import ResponseBounds
    from behavior.response_hypotheses import ResponseDomain
    from behavior.response_policy import ORIGINAL_POLICY
    from tools.response_holdout_qualification import _source_closure,_native_scope,_player_context,COLLECTION_SCHEMA
    from tools.response_design_scenes import export_design_worlds
    from tools.exit_traffic import MODEL_SHA,REGISTRY
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{2,100}',prefix):raise ValueError('Unique simple prospective case prefix required')
    if type(reservation_bytes) is not int or reservation_bytes<=0:raise ValueError('Complete positive per-case output reservation required')
    revision=source_revision or git('rev-parse','HEAD');closure=_source_closure(ROOT,revision)
    if str(Path(__file__).resolve()) not in closure or any(sha(p)!=h for p,h in closure.items()):
        raise ValueError('Commit the complete actual input assembler before preparing a source-bound draft')
    native=Path(native_directory).resolve();player_path=native/'private-player-receipt.json';process_path=native/'process-receipt.json';probe_path=native/'native-operating-probe.json'
    player=json.loads(player_path.read_bytes());process=json.loads(process_path.read_bytes());pins=dict(closure)
    tree=git('rev-parse',revision+':unity/AVSimulation')
    if player['native_tree']!=tree or process['native_tree']!=tree or sha(checkpoint)!=MODEL_SHA:
        raise ValueError('Original source-stamped native build/probe and frozen perception checkpoint required')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    ledger_value=json.loads(Path(ledger).read_bytes())
    if (ledger_value.get('schema')!='response_development_ledger_v1' or not ledger_value.get('case_ids')
            or not ledger_value.get('recording_sha256')):raise ValueError('Original nonempty development ledger required')
    pin(ledger,pins);checkpoint_ref=pin(checkpoint,pins)
    template=ROOT/'tests/fixtures/response_signal_keep.yml';specification=ROOT/'tests/fixtures/o4_junction_mounted_surface_spec.yml'
    for p in (ROOT/'config/av_stack_config.yaml',ROOT/'requirements.txt',template,specification):pin(p,pins)
    for name,value in player['native_inputs'].items():
        if sha(ROOT/name)!=value:raise ValueError('Native build input changed: '+name)
        pin(ROOT/name,pins)
    for app in (Path(player['source']),Path(player['backup'])):
        pin(str(app)+'.stamp',pins)
        for entry in player['files']:
            if sha(app/entry['relative_path'])!=entry['sha256']:raise ValueError('Original private player changed')
            pin(app/entry['relative_path'],pins)
    for stage in process['stages']:pin(stage['log'],pins)
    player_ref=pin(player_path,pins);process_ref=pin(process_path,pins);probe_ref=pin(probe_path,pins)
    domain=ResponseDomain('traffic/20',tuple(('traffic/'+str(i),9.) for i in range(24)),ResponseBounds(1.5,.75,1.,2.,75.),1.1,.2,13.,15.1)
    lanes=[i//8 for i in range(24)];domain_ref=save(out/'domain.json',dict(schema='driver_response_domain_v1',**asdict(domain),actor_lanes=lanes),pins)
    cfg=load_config();cfg['behavior']['route_intent']=dict(response_prediction=dict(mode='shadow',domain_path=domain_ref['path'],domain_sha256=domain_ref['sha256']))
    common_config=production_model_config(cfg);common=production_model_identity(cfg)
    plan=dict(schema=DRAFT_SCHEMA,partition='development',created_at=datetime.now(timezone.utc).isoformat(),policy=ORIGINAL_POLICY,
        prospective_policy_sha256=digest(ORIGINAL_POLICY),production_model_configuration=common_config,production_model_identity=common,
        domain=domain_ref,native_tree=tree,native_operating_probe=probe_ref,source_sha256=pins,
        development_recording_sha256=ledger_value['recording_sha256'],development_case_ids=ledger_value['case_ids'],cells=[])
    if operating_profile is not None:plan.update(schema=DESIGN_DRAFT_SCHEMA,**profile_fields())
    scope=_native_scope(plan,domain,lanes);_player_context(plan,dict(private_player=player_ref,native_preparation=process_ref))
    worlds=export_design_worlds(template,specification,out/'worlds',domain,scope)
    for value in worlds.values():
        assets=value['assets'];pin(assets['overlay'],pins)
        for p in Path(assets['native_manifest']).parent.rglob('*'):
            if p.is_file():pin(p,pins)
        pin(assets['track'],pins)
    registry=deepcopy(json.loads(REGISTRY.read_bytes()));pin(REGISTRY,pins);registry['cases']=[]
    registry.update(purpose='Fixed-eight source-bound response development; no dense traffic or independent model credit',
        construction_scope='24constant-base modeling actors; actual role/response/maneuver unverified',
        preparation_end_station_m=min(v['readiness']['connection_station_m'] for v in worlds.values())-100.)
    registry['levels']['response_lab24']=dict(actor_count=24,nearby_radius_m=75,minimum_nearby_cars=0,
        minimum_nearby_fraction=0,minimum_moving_preparation_s=10,minimum_responding_actors=0,
        minimum_response_duration_s=.5,speed_response_mps=.25,minimum_response_decel_mps2=.05,require_idm=True)
    for regime in (('awake',) if operating_profile is not None else ('awake','asleep')):
        for kind in ('behind_recovery','ahead_departure','coupled_keep','off_no_request'):
            cid=prefix+'_'+regime+'_'+kind;assets=worlds[kind]['assets']
            cell,_=assemble_case(out/'cases'/cid,cid,regime,kind,assets,domain_ref,scope,common,common_config,tree,pins,checkpoint_ref,reservation_bytes,operating_profile=operating_profile)
            cell['collection'].update(schema=COLLECTION_SCHEMA,physical_case_id=cid,private_player=player_ref,native_preparation=process_ref,
                source_revision=revision,source_capture_schema='current_no_request_native_history_v1' if kind=='off_no_request' else 'independent_common_native_input_v1',
                surface=pin(Path(assets['native_manifest']).parent/'surface.json',pins))
            plan['cells'].append(cell)
            registry['cases'].append(dict(id=cid,track=assets['track'],requested=False,physical_case='stay_mainline',level='response_lab24',
                require_ego_response=False,duration_s=350.,families=['controlled_response_development']))
    registry_ref=save(out/'physical-registry.json',registry,pins)
    for cell in plan['cells']:cell['collection']['physical_registry']=registry_ref
    # Self-hashing registration files are deliberately excluded from pins.
    write(out/'draft.json',plan)
    write(out/'draft-receipt.json',dict(schema='response_design_draft_assembly_v1',draft_sha256=sha(out/'draft.json'),
        case_count=len(plan['cells']),source_revision=revision,native_tree=tree,validation_complete=False,acquisition_frozen=False,
        model_qualification_issued=False,driving_release_complete=False))
    return plan


def pytest_summary(path):
    raw=Path(path).read_bytes();text=gzip.decompress(raw).decode() if str(path).endswith('.gz') else raw.decode()
    lines=[line for line in text.splitlines() if re.search(r'\b\d+ passed\b',line) and ' in ' in line]
    if not lines:raise ValueError('Original terminal pytest summary absent')
    line=lines[-1]
    def count(label):
        match=re.search(r'(\d+) '+label+r'\b',line);return int(match.group(1)) if match else 0
    result={name:count(name) for name in ('passed','failed','errors','skipped','xfailed','xpassed')}
    result['errors']=max(result['errors'],count('error'))
    return result


def verify_readiness(value,plan):
    """Read original local logs, prior native XML/source and exact-head CI."""
    if sys.platform!='darwin':raise ValueError('Original Mac checks on the complete unchanged executable source required')
    from tools.response_holdout_qualification import _source_closure
    revision=plan['cells'][0]['collection']['source_revision'];expected=_source_closure(ROOT,revision)
    if (value.get('schema')!='response_design_code_readiness_v1' or value.get('platform')!='darwin'
            or value.get('source_revision')!=revision or value.get('source_sha256')!=expected
            or any(sha(p)!=h for p,h in expected.items())):
        raise ValueError('Original Mac checks on the complete unchanged executable source required')
    ci=json.loads(read_ref(value['ci']))
    if (ci.get('schema')!='verified_exact_head_ci_v1' or ci.get('head_sha')!=revision
            or ci.get('workflow_run',{}).get('status')!='completed' or ci['workflow_run'].get('conclusion')!='success'
            or not ci.get('jobs') or any(j.get('conclusion')!='success' or j.get('status')!='completed'
                or any(s.get('conclusion')!='success' for s in j.get('steps',[])) for j in ci['jobs'])):
        raise ValueError('Original exact-head terminal CI success required before freeze')
    checks=value.get('checks')
    if type(checks) is not dict or set(checks)!={'full_python','isolated_timing','scoring_comfort'}:
        raise ValueError('All original required Mac code check receipts required')
    for name,row in checks.items():
        read_ref(row['log']);args=row.get('command',[])
        if (type(row.get('exit_code')) is not int or row['exit_code']!=0 or row.get('platform')!='darwin' or row.get('source_revision')!=revision
                or not isinstance(args,list) or 'pytest' not in args
                or any(a in args for a in ('-k','--ignore','--ignore-glob','--deselect','--lf'))):
            raise ValueError('Original complete code-check process/command binding required')
        result=pytest_summary(row['log']['path'])
        if result['passed']<=0 or result['failed'] or result['errors']:raise ValueError('Original code check did not pass')
        if name=='full_python' and (not {'tests','tests/'}&set(args) or 'not solve_timing' not in args
                or result['skipped']!=16 or result['xfailed']!=8):
            raise ValueError('Complete original Mac Python suite/known skips required')
        if name=='isolated_timing' and ('solve_timing' not in args or result['passed']<4 or result['skipped']):
            raise ValueError('All four original Mac timing cases required in isolation')
        if name=='scoring_comfort' and (result['passed']<83 or result['skipped'] or not {
                'test_scoring_regression.py','test_comfort_gate_replay.py','test_golden_witnesses.py'}<={Path(a).name for a in args}):
            raise ValueError('All original scoring/comfort/golden checks required')
    native=value.get('native_reuse',{});old=native['source_revision']
    if git('rev-parse',old+':unity/AVSimulation')!=plan['native_tree']:
        raise ValueError('Historical native tests cannot cover changed native input tree')
    documents={}
    for key in ('result','source_manifest'):
        item=native[key];relative=Path(item['relative_path'])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Original committed native evidence path required')
        raw=subprocess.check_output(['git','show',old+':'+str(relative)],cwd=ROOT)
        if hashlib.sha256(raw).hexdigest()!=item['sha256'] or sha(ROOT/relative)!=item['sha256']:
            raise ValueError('Original published native test evidence changed')
        documents[key]=gzip.decompress(raw) if str(relative).endswith('.gz') else raw
    result=ET.fromstring(documents['result'])
    cases=result.findall('.//test-case')
    if (result.get('result')!='Passed' or int(result.get('passed','0'))<219 or int(result.get('failed','1'))
            or int(result.get('skipped','1')) or len(cases)!=int(result.get('total','0'))
            or any(c.get('result')!='Passed' for c in cases)):
        raise ValueError('Original219native complete test result required')
    hashes=json.loads(documents['source_manifest'])
    required={'unity/AVSimulation/Assets/Scripts/ResponseQualification.cs',
        'unity/AVSimulation/Assets/Scripts/ControlCommandTrace.cs',
        'unity/AVSimulation/Assets/Editor/Tests/ResponseQualificationTests.cs'}
    if not required<=set(hashes) or any(sha(ROOT/p)!=h for p,h in hashes.items() if p.startswith('unity/AVSimulation/')):
        raise ValueError('Native tested source differs from current native inputs')
    return dict(schema='response_design_readiness_assessment_v1',status='PASS',source_revision=revision,
        native_tests_reused=int(result.get('passed')),native_tree=plan['native_tree'],model_qualification_issued=False)


def freeze_draft(draft_path,readiness_path,plan_path,acquisition_path,capture_root):
    from tools.response_holdout_registration import load_design_registration
    from tools.response_selective_design import validate_design_sources
    from tools.response_holdout_qualification import _acquisition_manifest
    for p in (plan_path,acquisition_path,Path(str(plan_path)+'.freeze.json')):
        if Path(p).exists():raise ValueError('Freeze outputs must be new; preserve all original drafts/freezes')
    draft=json.loads(Path(draft_path).read_bytes())
    profile=registered_profile(draft)
    if draft.get('schema')!=(DESIGN_DRAFT_SCHEMA if profile is not None else DRAFT_SCHEMA) or draft.get('partition')!='development':raise ValueError('Original rejected development draft required')
    ready=json.loads(Path(readiness_path).read_bytes());assessment=verify_readiness(ready,draft)
    plan=deepcopy(draft);plan.update(schema=DESIGN_SCHEMA if profile is not None else 'driver_response_selective_design_v1',created_at=datetime.now(timezone.utc).isoformat())
    pin(readiness_path,plan['source_sha256'])
    for row in ready['checks'].values():pin(row['log']['path'],plan['source_sha256'])
    pin(ready['ci']['path'],plan['source_sha256'])
    # Perform complete metadata/native/runtime/execution preflight BEFORE the
    # usable registration is published, using a separate provisional file.
    plan_path=Path(plan_path).resolve();acquisition_path=Path(acquisition_path).resolve();root=Path(capture_root)
    if not root.is_absolute():raise ValueError('Explicit prospective SSD root required')
    temporary=Path(str(plan_path)+'.preflight.json');write(temporary,plan)
    checked=load_design_registration(temporary,sha(temporary));validate_design_sources(checked)
    acquisition=dict(schema='driver_response_acquisition_contract_v1',partition='development',registration_sha256=sha(temporary),
        created_at=datetime.now(timezone.utc).isoformat(),capture_root=str(root),capture_helper=dict(path=str(ROOT/'tools/response_native_capture.py'),
            sha256=sha(ROOT/'tools/response_native_capture.py')),cells=[dict(id=c['id'],recording_directory=str(root/c['id']/'recordings'),
                receipt_path=str(root/c['id']/'receipt.json')) for c in plan['cells']])
    acquisition_temporary=Path(str(acquisition_path)+'.preflight.json');write(acquisition_temporary,acquisition)
    _acquisition_manifest(acquisition_temporary,sha(acquisition_temporary),checked,sha(temporary))
    # Copy exact preflighted bytes; keep provisional originals as audit evidence.
    with plan_path.open('xb') as stream:stream.write(temporary.read_bytes())
    with acquisition_path.open('xb') as stream:stream.write(acquisition_temporary.read_bytes())
    receipt=dict(schema='response_selective_freeze_v1',plan_sha256=sha(plan_path),acquisition_sha256=sha(acquisition_path),
        original_draft_sha256=sha(draft_path),readiness_sha256=sha(readiness_path),readiness=assessment,case_count=len(plan['cells']),
        source_bound_preflight=True,fresh_drives=0,model_qualification_issued=False,driving_release_complete=False)
    write(str(plan_path)+'.freeze.json',receipt);return receipt


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('ledger');a.add_argument('--root',action='append',required=True);a.add_argument('--output',required=True);a.add_argument('--previous')
    a=sub.add_parser('draft')
    for name in ('output','prefix','native_directory','checkpoint','ledger'):a.add_argument('--'+name.replace('_','-'),required=True)
    a.add_argument('--source-revision');a.add_argument('--reservation-bytes',type=int,default=6*1024**3)
    a.add_argument('--operating-profile',choices=[DISPLAY_ON_NAME])
    a=sub.add_parser('freeze')
    for name in ('draft','readiness','plan','acquisition','capture_root'):a.add_argument('--'+name.replace('_','-'),required=True)
    args=p.parse_args()
    if args.action=='ledger':result=development_ledger(args.root,args.output,args.previous)
    elif args.action=='draft':result=prepare_draft(args.output,args.prefix,args.native_directory,args.checkpoint,args.ledger,
        source_revision=args.source_revision,reservation_bytes=args.reservation_bytes,operating_profile=args.operating_profile)
    else:result=freeze_draft(args.draft,args.readiness,args.plan,args.acquisition,args.capture_root)
    print(json.dumps(dict(action=args.action,qualification_issued=False)))
