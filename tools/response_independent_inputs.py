"""Assemble and freeze complete independent inputs; never issue driving credit."""
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import json,re
from tools.response_design_inputs import sha,write,pin,save,git,read_ref,verify_readiness
from behavior.response_operating_profile import (
    DISPLAY_ON_NAME, DRAFT_SCHEMA as SCOPED_DRAFT_SCHEMA, REGISTRATION_SCHEMA,
    registered_profile, profile_fields,
)

ROOT=Path(__file__).resolve().parents[1]
DRAFT_SCHEMA='driver_response_independent_draft_v1'


def prospective_cases(manifest,case_prefix=None,*,operating_profile=None):
    """New disjoint case IDs may reuse unchanged physical world assets."""
    rows=deepcopy(manifest['cases'])
    if case_prefix is not None:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{2,100}',case_prefix):
            raise ValueError('Unique simple prospective independent case prefix required')
        for row in rows:
            row['id']=case_prefix+'_'+row['coverage_key']['regime']+'_'+row['scene_key']
    if len(rows)!=48 or len({r['id'] for r in rows})!=48:
        raise ValueError('All48 distinct prospective independent case IDs required')
    if operating_profile is not None:
        if operating_profile!=DISPLAY_ON_NAME:raise ValueError('Explicit supported operating profile required')
        rows=[r for r in rows if r['coverage_key']['regime']=='awake']
        if len(rows)!=24:raise ValueError('All24 original awake independent cases required')
    return rows


def verify_world_preflights(manifest_path,native_path,feasibility_path):
    from tools.response_native_input_probe import verify_probe
    from tools.response_independent_feasibility import assess_result
    from tools.response_independent_scenes import matrix
    manifest=json.loads(Path(manifest_path).read_bytes())
    cases=manifest.get('cases',[])
    def key(c):
        value=c['coverage_key']
        return tuple(value[k] for k in ('regime','truth_branch','initial_relative_role','family','coupled'))
    expected={tuple(s[k] for k in ('regime','truth_branch','initial_relative_role','family','coupled')) for s in matrix()}
    if (manifest.get('status')!='WORLD_ASSETS_ONLY' or len(cases)!=48 or len({c['id'] for c in cases})!=48
            or {key(c) for c in cases}!=expected or len(manifest.get('worlds',{}))!=24):
        raise ValueError('Complete unique 36-core plus12-coupled roster required')
    for c in cases:
        assets=manifest['worlds'][c['scene_key']]['assets']
        if c['track']!=assets['track'] or c['track_sha256']!=sha(c['track']) or c['track_sha256']!=assets['track_sha256']:
            raise ValueError('Prospective case/world identity changed')
    native=json.loads(Path(native_path).read_bytes());feasible=json.loads(Path(feasibility_path).read_bytes())
    for value in (native,feasible):
        if value.get('world_manifest')!={'path':str(Path(manifest_path).resolve()),'sha256':sha(manifest_path)}:
            raise ValueError('Preflight must bind this complete original world manifest')
    if (native.get('schema')!='source_bound_native_independent_input_preflight_v1'
            or native.get('status')!='NATIVE_INPUT_AND_MECHANISM_PREFLIGHT_PASS'
            or native.get('original_native_tree')!=git('rev-parse','HEAD:unity/AVSimulation')
            or sha(ROOT/'tools/response_native_input_probe.py')!=native['helper_source']['sha256']
            or sha(ROOT/'tools/ResponseIndependentInputProbe.cs')!=native['probe_source']['sha256']
            or json.loads(read_ref(native['process']))['exit_code']!=0):
        raise ValueError('Actual unchanged non-driving native probe required')
    verify_probe(manifest,json.loads(read_ref(native['native_report'])))
    if any(sha(ROOT/p)!=h for p,h in native['original_native_inputs'].items()):
        raise ValueError('Native source changed after input probe')
    if (feasible.get('schema')!='prospective_independent_feasibility_v1' or feasible.get('status')!='PASS'
            or feasible['helper']['sha256']!=sha(ROOT/'tools/response_independent_feasibility.py')
            or len(feasible.get('worlds',[]))!=24
            or {r['scene_key'] for r in feasible['worlds']}!=set(manifest['worlds'])):
        raise ValueError('Complete unchanged nominal feasibility reports required')
    for row in feasible['worlds']:
        result=json.loads(read_ref(row['report']));coverage=result['coverage_key']
        if result['track']!={'path':manifest['worlds'][row['scene_key']]['assets']['track'],
                'sha256':manifest['worlds'][row['scene_key']]['assets']['track_sha256']}:
            raise ValueError('Feasibility world changed')
        actual=assess_result(result['result'],family=coverage['family'],coupled=coverage['coupled'],
            mode=coverage['truth_branch'],role=coverage['initial_relative_role'])
        if actual!=row['assessment'] or actual!=result['assessment'] or actual['status']!='PASS':
            raise ValueError('Original complete nominal feasibility did not pass')
    return manifest,native,feasible

def assemble_independent_case(folder,cid,regime,spec,assets,domain_ref,scope,common,common_config,native_tree,pins,checkpoint,reservation,*,operating_profile=None):
    """Build one actual config/permission/case chain, without acquiring data."""
    import yaml
    from av_stack.config import load_config
    from av_stack.departure_experiment import SCHEMA,SCOPE
    from av_stack.activation_experiment import SCHEMA as ACTIVATION_SCHEMA,SCOPE as ACTIVATION_SCOPE
    from av_stack.return_experiment import SCHEMA as RETURN_SCHEMA,SCOPE as RETURN_SCOPE
    from behavior.coordination_evidence import digest,model_config,model_identity
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    branch=spec['truth_branch'];role=spec['initial_relative_role'];family=spec['family'];coupled=spec['coupled']
    negative=False
    overlay=yaml.safe_load(Path(assets['overlay']).read_bytes())
    settings=dict(mode='off') if negative else dict(mode='shadow',domain_path=domain_ref['path'],domain_sha256=domain_ref['sha256'])
    if operating_profile is not None:
        if operating_profile!=DISPLAY_ON_NAME or regime!='awake':raise ValueError('Supported awake profile required')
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
    case=dict(schema='driver_response_validation_case_v1',partition='independent_holdout',id=cid,truth_branch=branch,
        native_observation_policy=NATIVE_OBSERVATION_POLICY, native_recording_writer=ISOLATED_WRITER,
        signal_origin='accepted_command',duration_s=350.,track_sha256=assets['track_sha256'],domain_sha256=domain_ref['sha256'],
        source_selection='no_request_off_control' if negative else 'current_applied_indication_or_evolving_response_episode'
            if family=='keep' else 'current_keep_before_departure_window_or_selected_maneuver')
    for name,value in permissions.items():case[name+'_experiment_sha256']=value['sha256']
    if family=='recovery':case.update(return_motion_expectation='return',return_source_policy='independently_verified_external_purpose_v1')
    case_ref=save(folder/'validation-case.json',case,pins)
    execution=save(folder/'execution.json',dict(schema='response_native_capture_execution_v1',overlay=overlay_ref,
        native_manifest=pin(assets['native_manifest'],pins),segmentation_checkpoint=checkpoint,reservation_bytes=reservation),pins)
    return dict(id=cid,regime=regime,truth_branch=branch,initial_relative_role=role,family=family,
        world=pin(assets['track'],pins),permissions=permissions,validation_case=case_ref,model_configuration=actual_config,
        producer_model_identity=model_identity(cfg),collection=dict(coupled=coupled,execution=execution)),cfg


def prepare_draft(output,world_manifest,native_preflight,feasibility,base_plan,native_directory,checkpoint,ledger,*,reservation_bytes=4*1024**3,case_prefix=None,operating_profile=None):
    from tools.response_native_capture import exclusive_host
    from av_stack.config import load_config
    from behavior.coordination_evidence import digest,production_model_config,production_model_identity
    from behavior.response_policy import ORIGINAL_POLICY
    from tools.response_holdout_qualification import _source_closure,_player_context,laboratory_context,COLLECTION_SCHEMA
    from tools.exit_traffic import MODEL_SHA,REGISTRY
    exclusive_host()
    if type(reservation_bytes) is not int or reservation_bytes<=0:raise ValueError('Complete per-case reservation required')
    revision=git('rev-parse','HEAD');closure=_source_closure(ROOT,revision)
    if str(Path(__file__).resolve()) not in closure or git('status','--porcelain') or any(sha(p)!=h for p,h in closure.items()):
        raise ValueError('Commit and freeze complete actual independent assembler source first')
    worlds,native_check,feasible=verify_world_preflights(world_manifest,native_preflight,feasibility)
    cases=prospective_cases(worlds,case_prefix,operating_profile=operating_profile)
    base=json.loads(Path(base_plan).read_bytes());ledger_value=json.loads(Path(ledger).read_bytes())
    if (ledger_value.get('schema')!='response_development_ledger_v1' or not ledger_value.get('case_ids')
            or not ledger_value.get('recording_sha256') or set(c['id'] for c in cases)&set(ledger_value['case_ids'])):
        raise ValueError('Complete development-disjoint original ledger required')
    native=Path(native_directory).resolve();player_path=native/'private-player-receipt.json';process_path=native/'process-receipt.json';probe_path=native/'native-operating-probe.json'
    player=json.loads(player_path.read_bytes());process=json.loads(process_path.read_bytes());pins=dict(closure)
    tree=git('rev-parse','HEAD:unity/AVSimulation')
    if player['native_tree']!=tree or process['native_tree']!=tree or sha(checkpoint)!=MODEL_SHA:
        raise ValueError('Original source-stamped native build/probe and perception checkpoint required')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    for p in (world_manifest,native_preflight,feasibility,base_plan,ledger):pin(p,pins)
    for value in (native_check['process'],native_check['native_report'],native_check['probe_source'],native_check['helper_source'],feasible['helper']):
        read_ref(value);pin(value['path'],pins)
    for row in feasible['worlds']:read_ref(row['report']);pin(row['report']['path'],pins)
    checkpoint_ref=pin(checkpoint,pins)
    for name,value in player['native_inputs'].items():
        if sha(ROOT/name)!=value:raise ValueError('Original native build input changed: '+name)
        pin(ROOT/name,pins)
    for app in (Path(player['source']),Path(player['backup'])):
        pin(str(app)+'.stamp',pins)
        for entry in player['files']:
            if sha(app/entry['relative_path'])!=entry['sha256']:raise ValueError('Original private native player changed')
            pin(app/entry['relative_path'],pins)
    for stage in process['stages']:pin(stage['log'],pins)
    player_ref=pin(player_path,pins);process_ref=pin(process_path,pins);probe_ref=pin(probe_path,pins)
    (out/'domain.json').write_bytes(read_ref(base['domain']));domain_ref=pin(out/'domain.json',pins)
    cfg=load_config();cfg['behavior']['route_intent']=dict(response_prediction=dict(mode='shadow',domain_path=domain_ref['path'],domain_sha256=domain_ref['sha256']))
    common_config=production_model_config(cfg);common=production_model_identity(cfg)
    if common_config!=base['production_model_configuration'] or common!=base['production_model_identity']:
        raise ValueError('Completed eight design checks cannot cover a changed numerical model/configuration')
    plan=dict(schema=DRAFT_SCHEMA,partition='independent_holdout',created_at=datetime.now(timezone.utc).isoformat(),policy=ORIGINAL_POLICY,
        prospective_policy_sha256=digest(ORIGINAL_POLICY),production_model_configuration=common_config,production_model_identity=common,
        domain=domain_ref,native_tree=tree,native_operating_probe=probe_ref,source_sha256=pins,
        development_recording_sha256=ledger_value['recording_sha256'],development_case_ids=ledger_value['case_ids'],cells=[])
    if operating_profile is not None:
        if registered_profile(base) is None:raise ValueError('Matching display-on design source registration required')
        plan.update(schema=SCOPED_DRAFT_SCHEMA,**profile_fields())
    domain,lanes,scope=laboratory_context(plan);_player_context(plan,dict(private_player=player_ref,native_preparation=process_ref))
    for value in worlds['worlds'].values():
        assets=value['assets'];pin(assets['overlay'],pins);pin(assets['track'],pins)
        for p in Path(assets['native_manifest']).parent.rglob('*'):
            if p.is_file():pin(p,pins)
    registry=deepcopy(json.loads(REGISTRY.read_bytes()));pin(REGISTRY,pins);registry['cases']=[]
    registry.update(purpose='Independent full48 response qualification; no dense-traffic or exit claim',
        construction_scope='24constant-base modeling actors; actual role/response/maneuver requires whole-drive grading',
        preparation_end_station_m=min(v['readiness']['root_bounds']['root_length_m'] for v in worlds['worlds'].values())-100.)
    registry['levels']['response_lab24']=dict(actor_count=24,nearby_radius_m=75,minimum_nearby_cars=0,
        minimum_nearby_fraction=0,minimum_moving_preparation_s=10,minimum_responding_actors=0,
        minimum_response_duration_s=.5,speed_response_mps=.25,minimum_response_decel_mps2=.05,require_idm=True)
    # Fixed prospective order: finish the screen-off cases before screen-on.
    for item in sorted(cases,key=lambda c:(c['coverage_key']['regime']!='asleep',c['id'])):
        spec=item['coverage_key'];cid=item['id'];assets=worlds['worlds'][item['scene_key']]['assets']
        cell,_=assemble_independent_case(out/'cases'/cid,cid,spec['regime'],spec,assets,domain_ref,scope,common,common_config,tree,pins,checkpoint_ref,reservation_bytes,operating_profile=operating_profile)
        cell['collection'].update(schema=COLLECTION_SCHEMA,physical_case_id=cid,private_player=player_ref,native_preparation=process_ref,
            source_revision=revision,source_capture_schema='independent_common_native_input_v1',
            surface=pin(Path(assets['native_manifest']).parent/'surface.json',pins))
        plan['cells'].append(cell)
        registry['cases'].append(dict(id=cid,track=assets['track'],requested=False,physical_case='stay_mainline',level='response_lab24',
            require_ego_response=False,duration_s=350.,families=['independent_response_qualification']))
    registry_ref=save(out/'physical-registry.json',registry,pins)
    for cell in plan['cells']:cell['collection']['physical_registry']=registry_ref
    write(out/'draft.json',plan)
    write(out/'draft-receipt.json',dict(schema='response_independent_draft_assembly_v1',draft_sha256=sha(out/'draft.json'),
        case_count=len(plan['cells']),source_revision=revision,native_tree=tree,acquisition_frozen=False,model_qualification_issued=False,driving_release_complete=False))
    return plan


def freeze_draft(draft_path,readiness_path,plan_path,acquisition_path,capture_root):
    from tools.response_holdout_registration import load_registration
    from tools.response_holdout_qualification import collection_contract,_acquisition_manifest
    from tools.response_native_capture import storage_snapshot,require_space
    for p in (plan_path,acquisition_path,str(plan_path)+'.freeze.json',str(plan_path)+'.preflight.json',str(acquisition_path)+'.preflight.json'):
        if Path(p).exists():raise ValueError('Preserve original draft/freezes; all output paths must be new')
    draft=json.loads(Path(draft_path).read_bytes())
    profile=registered_profile(draft)
    if draft.get('schema')!=(SCOPED_DRAFT_SCHEMA if profile is not None else DRAFT_SCHEMA) or draft.get('partition')!='independent_holdout' or len(draft.get('cells',[]))!=(24 if profile is not None else 48):
        raise ValueError('Complete original rejected independent draft required')
    ready=json.loads(Path(readiness_path).read_bytes());assessment=verify_readiness(ready,draft)
    plan=deepcopy(draft);plan.update(schema=REGISTRATION_SCHEMA if profile is not None else 'driver_response_holdout_registration_v1',created_at=datetime.now(timezone.utc).isoformat())
    pin(readiness_path,plan['source_sha256']);pin(ready['ci']['path'],plan['source_sha256'])
    for row in ready['checks'].values():pin(row['log']['path'],plan['source_sha256'])
    root=Path(capture_root);temporary=Path(str(plan_path)+'.preflight.json');write(temporary,plan)
    checked=load_registration(temporary,sha(temporary));collection_contract(checked)
    acquisition=dict(schema='driver_response_acquisition_contract_v1',partition='independent_holdout',registration_sha256=sha(temporary),
        created_at=datetime.now(timezone.utc).isoformat(),capture_root=str(root),capture_helper=dict(path=str(ROOT/'tools/response_native_capture.py'),
            sha256=sha(ROOT/'tools/response_native_capture.py')),cells=[dict(id=c['id'],recording_directory=str(root/c['id']/'recordings'),
                receipt_path=str(root/c['id']/'receipt.json')) for c in plan['cells']])
    a_temp=Path(str(acquisition_path)+'.preflight.json');write(a_temp,acquisition)
    _acquisition_manifest(a_temp,sha(a_temp),checked,sha(temporary))
    budget=sum(json.loads(read_ref(c['collection']['execution']))['reservation_bytes'] for c in checked['cells'])
    snapshot=storage_snapshot(root);require_space(snapshot,budget)
    with Path(plan_path).open('xb') as stream:stream.write(temporary.read_bytes())
    with Path(acquisition_path).open('xb') as stream:stream.write(a_temp.read_bytes())
    receipt=dict(schema='response_independent_freeze_v1',plan_sha256=sha(plan_path),acquisition_sha256=sha(acquisition_path),
        original_draft_sha256=sha(draft_path),readiness_sha256=sha(readiness_path),readiness=assessment,case_count=len(plan['cells']),
        storage_admission=dict(snapshot,reservation_bytes=budget),source_bound_preflight=True,fresh_drives=0,
        model_qualification_issued=False,driving_release_complete=False)
    write(str(plan_path)+'.freeze.json',receipt);return receipt


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    draft=sub.add_parser('draft')
    for name in ('output','world_manifest','native_preflight','feasibility','base_plan','native_directory','checkpoint','ledger'):
        draft.add_argument('--'+name.replace('_','-'),required=True)
    draft.add_argument('--case-prefix')
    draft.add_argument('--operating-profile',choices=[DISPLAY_ON_NAME])
    freeze=sub.add_parser('freeze')
    for name in ('draft','readiness','plan','acquisition','capture_root'):freeze.add_argument('--'+name.replace('_','-'),required=True)
    args=vars(parser.parse_args());action=args.pop('action')
    if action=='draft':prepare_draft(**args)
    else:freeze_draft(args['draft'],args['readiness'],args['plan'],args['acquisition'],args['capture_root'])
    print(json.dumps(dict(action=action,qualification_issued=False)),flush=True)


if __name__=='__main__':main()

