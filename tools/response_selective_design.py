"""Run the fixed eight development drives without issuing qualification.

Positive cases use the original whole-drive graders. The matched off/no-request
control verifies absence of authority/response and ordinary physical quality;
it supplies no future-error or independent-model credit.
"""
import json
from pathlib import Path

from behavior.coordination_evidence import file_sha,model_config,digest
from tools.response_holdout_registration import (
    ROOT,_read_ref,_time,load_design_registration,selective_design_key,recorded_producer_configuration,
)
from tools.response_holdout_qualification import (
    COLLECTION_KEYS,COLLECTION_SCHEMA,EARLY_POLICY,_source_closure,_player_context,
    laboratory_context,laboratory_world,_acquisition_manifest,verify_acquisition,original_recording,grade_case,_write,
)
from behavior.response_operating_profile import registered_profile


def validate_design_sources(plan):
    """Real executable/native/world preflight after the metadata parser."""
    from av_stack.config import load_config
    from av_stack.exit_route import ExitRouteRuntime
    from tools.response_native_capture import execution_contract
    import yaml
    pins=plan['source_sha256'];domain,lanes,scope=laboratory_context(plan)
    profile=registered_profile(plan)
    own_path=str(Path(__file__).resolve())
    if pins.get(own_path)!=file_sha(own_path):raise ValueError('Actual selective capture/grader helper must be frozen')
    revisions=set();players=set()
    for cell in plan['cells']:
        selective_design_key(cell);value=cell.get('collection')
        if (type(value) is not dict or set(value)!=COLLECTION_KEYS or value['schema']!=COLLECTION_SCHEMA
                or type(value['coupled']) is not bool
                or value['source_capture_schema']!=('current_no_request_native_history_v1' if cell['design_kind']=='off_no_request'
                    else 'independent_common_native_input_v1')):
            raise ValueError('Complete original per-case collection/execution metadata required for design')
        revision=value['source_revision']
        if revision not in revisions:
            expected=_source_closure(ROOT,revision)
            if own_path not in expected or any(pins.get(n)!=h or file_sha(n)!=h for n,h in expected.items()):
                raise ValueError('Original selective executable/grader source closure differs')
            revisions.add(revision)
        case=_read_ref(cell['validation_case'],pins);negative=cell['design_kind']=='off_no_request'
        if negative:
            if case.get('source_selection')!='no_request_off_control' or cell['permissions']!={}:
                raise ValueError('Explicit no-request/off case with no experimental owner required')
            match=next(c for c in plan['cells'] if c['regime']==cell['regime'] and c['design_kind']=='behind_recovery')
            parent=_read_ref(match['permissions']['departure'],pins)
        else:
            required={'departure','activation'}|({'return'} if cell['family']=='recovery' else set())
            if set(cell['permissions'])!=required:raise ValueError('Original selective experimental owners required')
            selection='current_applied_indication_or_evolving_response_episode' if cell['family']=='keep' else EARLY_POLICY
            if case.get('source_selection')!=selection:raise ValueError('Original complete pre-window/maneuver selection required')
            if cell['family']=='recovery' and (case.get('return_motion_expectation')!='return'
                    or case.get('return_source_policy')!='independently_verified_external_purpose_v1'):
                raise ValueError('Selective recovery requires an actual source-bound return and its original external-purpose policy')
            parent=_read_ref(cell['permissions']['departure'],pins)
        world=yaml.safe_load(Path(cell['world']['path']).read_bytes())
        laboratory_world(world,cell,case,parent,domain,lanes,scope)
        registry=_read_ref(value['physical_registry'],pins);_read_ref(value['surface'],pins)
        matches=[c for c in registry.get('cases',[]) if c.get('id')==value['physical_case_id']]
        if len(matches)!=1:raise ValueError('Unique original physical design case required')
        physical=matches[0];track=Path(physical['track']);track=track if track.is_absolute() else ROOT/track
        if str(track)!=cell['world']['path'] or file_sha(track)!=cell['world']['sha256'] or physical.get('requested') is not False:
            raise ValueError('Original physical grader must use the exact unrequested laboratory world')
        execution=execution_contract(plan,cell);cfg=load_config(execution['overlay']['path'])
        route=cfg['behavior']['route_intent'];settings=route.get('response_prediction') or {}
        if route.get('coordination_mode')!='off' or route.get('yield_behind') is not False:
            raise ValueError('Separate experimental owner requires ordinary gap/coordination authority off')
        if settings.get('mode')!=('off' if negative else 'shadow'):
            raise ValueError('Actual positive shadow/off-control mode differs from the design')
        if profile is not None and settings.get('operating_profile')!=profile['name']:
            raise ValueError('Actual design operating profile differs from registration')
        runtime=None
        try:
            runtime=ExitRouteRuntime(cfg,cell['world']['path'])
            if negative and runtime.coordination_runtime is not None:
                raise ValueError('Off control unexpectedly retained a coordination runtime')
            if not negative and (runtime.coordination_runtime.activation_experiment is None
                    or runtime.coordination_runtime.qualification is not None):
                raise ValueError('Design requires its source owner without independent model admission')
        finally:
            if runtime is not None:runtime.close()
        key=value['private_player']['sha256']
        if key not in players:_player_context(plan,value);players.add(key)
    return dict(schema='response_selective_source_preflight_v1',status='PASS',case_count=len(plan['cells']),
        executable_revisions=sorted(revisions),native_players=len(players),independent_qualification_credit=False)


def assess_off_control(f,domain,lanes,scope,*,native_truth=None):
    """Inspect every original row/journal, rather than an annotated OFF label."""
    import numpy as np
    from behavior.response_observation import decode_indication
    from driver_response_contract import parse_observation
    from tools.response_activation_validation import _object,_journal,inactive_startup_indication
    failures=[];n=len(lanes);clocks=[_object(v) for v in f['vehicle/physics_clock_json'][:]]
    frames=[c['unity_frame_count'] for c in clocks];times=np.asarray([c['physics_time_s'] for c in clocks],float)
    count=np.asarray(f['vehicle/traffic_actor_count'][:],int);speed=np.asarray(f['vehicle/speed'][:],float)
    actors=np.asarray(f['vehicle/traffic_actor_speed_mps'][:,:n],float)
    source_times=times
    if native_truth is not None:
        from tools.response_native_observation_truth import bind_native_truth
        bind_native_truth(native_truth,f.filename)
        if not np.array_equal(native_truth.original_camera_times,times):
            raise ValueError('Native receipt source changed original off-control camera rows')
        source_times=native_truth.times
    if (len(times)<2 or len(count)!=len(times) or not np.all(count==n) or len(speed)!=len(times)
            or actors.shape!=(len(times),n) or not np.isfinite(times).all() or not np.isfinite(speed).all()
            or not np.isfinite(actors).all() or np.any(np.diff(times)<0) or np.any(np.diff(source_times)>domain.maximum_source_gap_s)
            or np.any(speed<0) or np.any(speed>scope['maximum_own_speed_mps'])
            or np.any(actors<0) or np.any(actors>scope['actor_speed_upper_mps'])):
        raise ValueError('Complete current original off-control body/actor history required')
    applied=f['vehicle/ego_applied_indication_json'][:];observed=f['vehicle/traffic_driver_response_observation_json'][:]
    audits=f['vehicle/traffic_driver_response_audit_json'][:];rows=f['control/route_intent_json'][:]
    if not len(applied)==len(observed)==len(audits)==len(rows)==len(times):
        raise ValueError('Complete off-control source/signal/decision histories required')
    initialized_sources=None;uninitialized_actor_rows=[]
    if native_truth is not None:
        # The bound native reader already verifies the real first profile
        # step, retained startup zeros, eventual initialization and absence of
        # partial/rewound initialization. Match the exact original camera
        # clock AND observation text; own-command startup is a separate clock.
        initialized_sources={}
        for packet in native_truth.source_packets:
            flags=packet['trafficActorDesiredSpeedInitialized']
            if (type(flags) is not list or len(flags)!=n or any(type(v) is not bool for v in flags)
                    or any(flags) and not all(flags)):
                raise ValueError('Complete uniform actual actor initialization flags required')
            key=(packet['physicsClockJson'],packet['trafficDriverResponseObservationJson'])
            ready=all(flags)
            if key in initialized_sources and initialized_sources[key]!=ready:
                raise ValueError('Conflicting original same-source actor initialization')
            initialized_sources[key]=ready
        if not any(initialized_sources.values()):
            raise ValueError('Original native actor initialization was never observed')
    text=lambda value:value.decode('utf-8') if isinstance(value,bytes) else value
    clock_text=f['vehicle/physics_clock_json'][:]
    subject=[k for k,_ in domain.base_preferences].index(domain.responder_id)
    modes=[0]*n;modes[subject]=1
    saw_command=False;startup=[]
    for i,(line,raw,audit,row) in enumerate(zip(applied,observed,audits,rows)):
        if line.strip():
            initial=(not saw_command and times[i]<60
                and inactive_startup_indication(_object(line),clocks[i],float(speed[i])))
            if initial:startup.append(i)
            else:
                p=decode_indication(line,time_s=float(times[i]),unity_frame=frames[i],lane_count=3)
                saw_command=True
                if p.target_lane!=-1 or p.side!=0 or p.last_event_seq!=0 or p.dropped_before_seq!=0 or p.events:
                    failures.append('off_control_has_actual_signal_episode')
        elif saw_command or times[i]>=60:failures.append('off_control_missing_actual_signal_history')
        o=parse_observation(raw,expected_frame=frames[i],actor_count=n)
        if (o['targetLane']!=-1 or o['side']!=0 or o['lit'] is not False or o['signalProbe'] is not False
                or any(any(a[k]!=0 for k in ('phase','role','ageS','offsetMps','offsetRateMps2')) for a in o['actors'])):
            failures.append('off_control_has_native_indication_or_response')
        ready=True
        if initialized_sources is not None:
            key=(text(clock_text[i]),text(raw))
            if key not in initialized_sources:
                raise ValueError('Original camera actor initialization source missing from bound native receipts')
            ready=initialized_sources[key]
            if not ready:
                uninitialized_actor_rows.append(i)
                if np.any(actors[i]!=0):failures.append('off_control_uninitialized_actor_motion')
        if (any(a['baseDesiredMps']!=(base if ready else 0) or a['effectiveDesiredMps']!=(base if ready else 0)
                or a['capable'] is not (j==subject) for j,(a,(_,base)) in enumerate(zip(o['actors'],domain.base_preferences)))
                or _object(audit)!=dict(schema=1,unityFrameCount=frames[i],actorIds=list(range(n)),modes=modes)):
            failures.append('off_control_foreign_native_actor_or_truth_registry')
        decision=_object(row)
        if (decision.get('requested') is True or decision.get('lane_change_reason')=='committed'
                or decision.get('lane_change_state') in ('changing','abort') or decision.get('coordination_prediction') is not None
                or decision.get('coordination_decision') is not None or decision.get('departure_experiment') is not None):
            failures.append('off_control_has_request_maneuver_or_prediction_authority')
    for name in ('response_departure_experiment_json','response_qualification_json'):
        values=f['vehicle/'+name][:]
        if len(values)!=len(times) or any(v.strip() for v in values):
            failures.append('off_control_has_native_experimental_or_qualified_permission')
    commands=[e for e in _journal(f,'vehicle/control_client_events_json','control_trace/tail_client_json') if e.get('stage')=='enqueued']
    if not commands:failures.append('off_control_missing_original_published_commands')
    for e in commands:
        feedback=e.get('source',{}).get('feedback',{});request=feedback.get('indication_request') or {}
        if (request.get('target_lane',-1)>=0 or request.get('experiment_sha256') is not None
                or feedback.get('response_qualification_sha256') is not None
                or feedback.get('return_experiment_sha256') is not None):
            failures.append('off_control_has_published_experimental_intent')
    return dict(schema='response_off_control_source_v1',status='PASS' if not failures else 'NOT_MET',
        failures=sorted(set(failures)),checked_rows=len(times),published_commands=len(commands),
        actual_signal_episodes=0 if not failures else None,actual_response_phases=0 if not failures else None,
        **({'inactive_startup_rows':startup} if startup else {}),
        **({'uninitialized_native_actor_rows':uninitialized_actor_rows} if uninitialized_actor_rows else {}),
        initial_actual_episode_role=None,model_predictions_scored=0,independent_qualification_credit=False,
        **({'native_observation_truth':native_truth.evidence()} if native_truth is not None else {}))


def grade_off_control(plan,plan_sha,cell,entry,acquisition,acquisition_sha,output):
    import h5py
    import numpy as np
    from tools.exit_traffic import analyze as physical_grade,clean
    from tools.exit_execution import recorded_network
    from tools.response_holdout_registration import _json
    out=Path(output);out.mkdir(parents=True,exist_ok=False);pins=plan['source_sha256']
    receipt=verify_acquisition(cell,entry,acquisition,plan,plan_sha,acquisition_sha)
    record=original_recording(entry,receipt);before=file_sha(record);case=_read_ref(cell['validation_case'],pins)
    domain,lanes,scope=laboratory_context(plan)
    with h5py.File(record,'r') as f:
        cfg=recorded_producer_configuration(f);meta=_json(f.attrs.get('metadata','{}'));p=meta.get('recording_provenance',{})
        settings=cfg.get('behavior',{}).get('route_intent',{}).get('response_prediction') or {}
        if (settings.get('mode')!='off' or digest(model_config(cfg))!=digest(cell['model_configuration'])
                or any(k.endswith(('_experiment_path','_experiment_sha256')) for k in settings)
                or cfg['behavior']['route_intent'].get('requested') is not False
                or _time(p.get('recorded_at_utc'))<=_time(plan['created_at'])
                or p.get('duration_target_s')!=case['duration_s'] or p.get('run_end_reason')!='duration'):
            raise ValueError('Actual off/no-request producer must match the prospective whole-drive control')
        times=np.asarray([_json(v)['physics_time_s'] for v in f['vehicle/physics_clock_json'][:]],float)
        if abs(times[-1]-times[0]-case['duration_s'])>domain.maximum_source_gap_s:
            raise ValueError('Complete original control duration required')
        native_truth=None
        if case.get('native_observation_policy') is not None:
            from tools.response_native_observation_truth import load_native_truth
            native_truth=load_native_truth(f,case,domain,scope=scope)
        audit=assess_off_control(f,domain,lanes,scope,**({'native_truth':native_truth} if native_truth is not None else {}))
        operating=None;profile=registered_profile(plan)
        if profile is not None:
            from tools.response_operating_support import assess_operating_support
            if settings.get('operating_profile')!=profile['name']:
                raise ValueError('Actual off-control operating profile differs from registration')
            operating=assess_operating_support(f,profile)
            _write(out/'operating-support-assessment.json',operating)
            if operating['status']!='PASS':
                audit['failures'].append('operating_support');audit['status']='NOT_MET'
        network=recorded_network(f);root=network.curves[network.topology.root_road_id];frame=root.frame(0.)
        offset=(np.asarray(f['vehicle/position'][:],float)-frame.point)@frame.right
        center=list(root.road.section(0.).layout(0.).values())[1][0]
        if not np.isfinite(offset).all() or np.any(abs(offset-center)>.3):
            audit['failures'].append('original_off_control_lane_continuation');audit['status']='NOT_MET'
    sidecars=[p for p in record.parent.glob('*.coordination/**/*') if p.is_file() and not p.name.startswith('._')]
    if sidecars:audit['failures'].append('off_control_contains_prediction_sidecars');audit['status']='NOT_MET'
    _write(out/'off-source-assessment.json',audit)
    physical_api=physical_grade(record,case_id=cell['collection']['physical_case_id'],surface_path=cell['collection']['surface']['path'],
        regime=cell['regime'],output=out/'physical',registry_path=cell['collection']['physical_registry']['path'])
    # The physical grader publishes its canonical JSON (optional unavailable
    # diagnostics are null). Bind that exact original report to the API output;
    # do not embed raw NaNs or accept a changed report's PASS label.
    physical_report=out/'physical/report.json'
    physical=_json(physical_report.read_bytes())
    if digest(physical)!=digest(clean(physical_api)):
        raise ValueError('Original canonical published physical report differs from the grader output')
    if file_sha(record)!=before:raise ValueError('Original off-control raw changed during grading')
    result=dict(schema='response_selective_off_assessment_v1',id=cell['id'],status='PASS' if audit['status']==physical['status']=='PASS' else 'NOT_MET',
        source=audit,physical=physical,recording_sha256=before,prospective_case_sha256=cell['validation_case']['sha256'],
        acquisition_receipt_sha256=file_sha(entry['receipt_path']),physical_assessment_sha256=file_sha(physical_report),model_predictions_scored=0,
        model_qualification_issued=False,independent_qualification_credit=False,driving_release_complete=False)
    if operating is not None:result['operating_assessment_sha256']=file_sha(out/'operating-support-assessment.json')
    _write(out/'assessment.json',result)
    return dict(result,assessment_sha256=file_sha(out/'assessment.json'))


def grade_design_cell(plan_path,plan_sha,acquisition_path,acquisition_sha,cell_id,output):
    if Path(output).exists():raise ValueError('Design grading output must be new; retained assessments remain unchanged')
    plan=load_design_registration(plan_path,plan_sha);validate_design_sources(plan)
    acquisition=_acquisition_manifest(acquisition_path,acquisition_sha,plan,plan_sha)
    cell=next(c for c in plan['cells'] if c['id']==cell_id);entry=next(c for c in acquisition['cells'] if c['id']==cell_id)
    context=dict(plan,_original_path=str(plan_path))
    try:
        if cell['design_kind']=='off_no_request':result=grade_off_control(context,plan_sha,cell,entry,acquisition,acquisition_sha,output)
        else:result=grade_case(context,plan_sha,cell,entry,acquisition,acquisition_sha,output)
    except FileExistsError:
        raise
    except (ValueError,KeyError,TypeError,IndexError,OverflowError,OSError) as error:
        failure=Path(output);failure.mkdir(parents=True,exist_ok=True)
        result=dict(id=cell_id,status='NOT_MET',failures=['original_selective_drive_prerequisite_or_grade'],error=str(error))
        _write(failure/'design-failure.json',result)
    result=dict(result,schema='response_selective_design_cell_v1',plan_sha256=plan_sha,acquisition_sha256=acquisition_sha,
        independent_qualification_credit=False,model_qualification_issued=False,driving_release_complete=False)
    _write(Path(output)/'design-report.json',result)
    return result


def run_design_cell(plan_path,plan_sha,acquisition_path,acquisition_sha,cell_id,output_root):
    from tools.response_native_capture import capture_case,fits_window,now
    plan=load_design_registration(plan_path,plan_sha);validate_design_sources(plan)
    acquisition=_acquisition_manifest(acquisition_path,acquisition_sha,plan,plan_sha)
    cells=plan['cells'];index=next(i for i,c in enumerate(cells) if c['id']==cell_id)
    out=Path(output_root)
    if (out/cell_id).exists():raise ValueError('Retain existing design output; select a new grading destination before capture')
    for prior in cells[:index]:
        report=out/prior['id']/'design-report.json';value=json.loads(report.read_text())
        assessment=out/prior['id']/'assessment.json'
        if (value.get('status')!='PASS' or value.get('plan_sha256')!=plan_sha or value.get('acquisition_sha256')!=acquisition_sha
                or value.get('assessment_sha256')!=file_sha(assessment)):
            raise ValueError('Earlier design cell incomplete/failed/different; do not continue or retry unchanged')
    cell=cells[index];case=_read_ref(cell['validation_case'],plan['source_sha256'])
    if not fits_window(now(),case['duration_s']+900):raise RuntimeError('Whole design capture/grading would overlap protected jobs')
    entry=next(c for c in acquisition['cells'] if c['id']==cell_id)
    if Path(entry['receipt_path']).exists():raise ValueError('Original capture already exists; grade or inspect it, never overwrite/retry it')
    receipt=capture_case(plan,plan_sha,acquisition,acquisition_sha,cell_id,Path(acquisition_path).parent/'acquisition-control')
    if not receipt['acquisition_valid']:return dict(status='NOT_MET',failures=receipt['failures'],independent_qualification_credit=False)
    return grade_design_cell(plan_path,plan_sha,acquisition_path,acquisition_sha,cell_id,out/cell_id)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('run','grade'))
    for name in ('plan','plan_sha256','acquisition','acquisition_sha256','case_id','output'):
        parser.add_argument('--'+name.replace('_','-'),required=True)
    args=parser.parse_args();operation=run_design_cell if args.action=='run' else grade_design_cell
    result=operation(args.plan,args.plan_sha256,args.acquisition,args.acquisition_sha256,args.case_id,args.output)
    print(json.dumps(dict(status=result['status'],independent_qualification_credit=False)))
    raise SystemExit(0 if result['status']=='PASS' else 3)
