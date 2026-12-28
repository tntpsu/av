"""Grade one prospectively bound truth branch; never choose by future fit."""
from copy import deepcopy
import hashlib,json,math
from pathlib import Path

import h5py,yaml

from behavior.coordinated_assessment import ErrorEnvelope
from behavior.response_evidence import ORIGINAL_POLICY
from tools.coordinated_prediction_validation import analyze as analyze_executed
from tools.coordination_qualification import grade_errors


def project_truth_branch(packet,truth_branch,signal_origin,*,expected_experiment_sha256=None,expected_program=None,expected_preparation_window=None,expected_departure_sha256=None,departure_selected_only=True,expected_return_sha256=None,expected_return_request_id=None,expected_return_path=None,expected_return_source_time_s=None,expected_activation_sha256=None,expected_activation_receipt=None,preselection_keep_end_s=None):
    if truth_branch not in ('open','hold','close'):raise ValueError('Prospectively bound response branch required')
    if not isinstance(packet,dict) or packet.get('state')!='shadow':return packet
    if (packet.get('response_schema_version')!='conditional_driver_response_forecast_v1'
        or packet.get('command_authority') is not False or packet.get('qualified_for_admission') is not False
        or packet.get('pruned_modes')!=[] or packet.get('response_signal_origin')!=signal_origin):
        raise ValueError('Complete non-authoritative response packet required')
    if packet.get('response_signal_experiment_sha256')!=expected_experiment_sha256:
        raise ValueError('Prospectively bound own signal experiment required')
    if expected_experiment_sha256 is not None:
        from behavior.signal_program import KeepSignalProgram
        if (signal_origin!='accepted_command' or packet.get('response_signal_policy')!='keep_signal_program'
            or KeepSignalProgram.parse(packet.get('response_signal_program'))!=KeepSignalProgram.parse(expected_program)):
            raise ValueError('Forecast own signal policy differs from registered experiment')
    elif packet.get('response_signal_program') is not None and expected_departure_sha256 is None:
        raise ValueError('Unregistered own signal program')
    from behavior.preparation_window import PreparationWindow,POLICY
    window=packet.get('response_preparation_window')
    if expected_preparation_window is None:
        if window is not None or packet.get('response_speed_policy') is not None:
            raise ValueError('Unregistered speed preparation policy')
    elif (expected_experiment_sha256 is None or type(window) is not dict
          or PreparationWindow(**window)!=PreparationWindow(**expected_preparation_window)
          or packet.get('response_speed_policy')!=POLICY):
        raise ValueError('Forecast speed policy differs from registered preparation experiment')
    if packet.get('response_departure_experiment_sha256')!=expected_departure_sha256:
        raise ValueError('Prospectively bound departure experiment required')
    if (packet.get('response_activation_experiment_sha256')!=expected_activation_sha256
            or packet.get('response_activation')!=expected_activation_receipt
            or expected_activation_sha256 is not None and (expected_departure_sha256 is None
                or type(expected_activation_receipt) is not dict
                or packet.get('source_time_s',-1)<expected_activation_receipt['first_applied_event']['physics_time_s'])):
        raise ValueError('Independently verified actual initial signal required')
    if packet.get('response_return_experiment_sha256')!=expected_return_sha256:
        raise ValueError('Prospectively bound return child required')
    if expected_return_sha256 is not None and expected_departure_sha256 is None:
        raise ValueError('Return child cannot replace independent departure permission')
    recovery=packet.get('role')=='executed_recovery'
    if recovery and expected_return_sha256 is not None:
        intent=packet.get('response_return_decision') or {}
        if (not expected_return_request_id or intent.get('request_id')!=expected_return_request_id
                or intent.get('manifest_sha256')!=expected_return_sha256
                or intent.get('schema')!='return_experiment_decision_v1'
                or type(expected_return_path) is not dict or set(expected_return_path)!={'arrest','back'}
                or packet.get('path')!=expected_return_path
                or type(expected_return_source_time_s) not in (int,float)
                or packet.get('source_time_s',-1)<expected_return_source_time_s
                or intent.get('time_s')!=packet.get('source_time_s')):
            raise ValueError('Recovery must belong to the independently verified actual purpose/path')
    if expected_departure_sha256 is not None:
        selected=packet.get('response_departure_selected')
        completed=packet.get('response_departure_completed',False)
        if type(completed) is not bool or completed and (not selected or packet.get('role')!='executed_keep'):
            raise ValueError('Current-source completed departure requires selected settling role')
        policy='cancel_at_source' if completed or (recovery and expected_return_sha256 is not None) else 'path_completion' if selected else 'keep_signal_program'
        if (signal_origin!='accepted_command' or packet.get('response_signal_policy')!=policy
            or type(selected) is not bool):
            raise ValueError('Actual selected-path departure policy required')
        from behavior.signal_program import DepartureSignalProgram
        if selected:
            if packet.get('response_signal_program') is not None or not departure_selected_only:
                raise ValueError('Unexpected selected departure policy or control maneuver')
        elif (expected_program is None or DepartureSignalProgram.parse(packet.get('response_signal_program'))!=DepartureSignalProgram.parse(expected_program)):
            raise ValueError('Source-bound preselection signal expiry required')
        if not selected and packet.get('role')!='executed_keep':
            raise ValueError('A physical departure source cannot be unselected')
    forecasts=packet.get('forecasts')
    if not isinstance(forecasts,dict) or set(forecasts)!={'open','hold','close'}:
        raise ValueError('Every retained conditional branch must remain in the artifact')
    for branch in forecasts.values():
        if (branch.get('source_time_s')!=packet.get('source_time_s') or branch.get('role')!=packet.get('role')
            or branch.get('path')!=packet.get('path') or branch.get('command_authority') is not False
            or branch.get('qualified_for_admission') is not False or not branch.get('trace')):
            raise ValueError('Conditional forecast identity differs from its source')
        if expected_return_sha256 is not None or expected_activation_sha256 is not None:
            from behavior.lane_change import PREDICT_DT_S
            grid=[p.get('time_s') for p in branch['trace']]
            expected=int(round(12./PREDICT_DT_S))+1
            if len(grid)!=expected or any(type(t) not in (int,float) or not math.isfinite(t)
                    or not math.isclose(t,i*PREDICT_DT_S,rel_tol=0,abs_tol=1e-8) for i,t in enumerate(grid)):
                raise ValueError('Every retained child forecast requires the complete original 12-second time grid')
    result=deepcopy(packet)
    result.pop('forecasts')
    result.update(deepcopy(forecasts[truth_branch]))
    result['graded_truth_branch']=truth_branch
    if expected_departure_sha256 is not None and departure_selected_only and not packet['response_departure_selected']:
        # Current-source selection, registered before acquisition. Preserve the
        # complete artifact and source checks; this forecast does not know a
        # later external experimental lane-change decision.
        early_keep=(type(preselection_keep_end_s) in (int,float) and math.isfinite(preselection_keep_end_s)
            and type(packet.get('source_time_s')) in (int,float)
            and packet['source_time_s']+ORIGINAL_POLICY['horizon_s']<preselection_keep_end_s
            and packet.get('role')=='executed_keep' and expected_activation_sha256 is not None)
        if not early_keep:
            result.update(state='outside_registered_domain',reason='before_selected_experimental_maneuver')
        else:result['registered_preselection_policy']='full_original_horizon_before_earliest_departure_window'
    return result


def analyze(recording,output,case_path,*,case_sha256,registration_path=None,registration_sha256=None,registration_source_root=None):
    """The frozen case file is required before reading any future motion."""
    raw=Path(case_path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=case_sha256:raise ValueError('Prospective response case changed')
    case=json.loads(raw)
    if (case.get('schema')!='driver_response_validation_case_v1' or case.get('partition') not in ('development','independent_holdout')
        or case.get('truth_branch') not in ('open','hold','close') or case.get('signal_origin') not in ('native_probe','accepted_command')
        or not isinstance(case.get('id'),str) or not case['id']):raise ValueError('Explicit prospective response validation case required')
    registration=None;binding=None
    if case['partition']=='independent_holdout':
        if registration_path is None or registration_sha256 is None:
            raise ValueError('Independent data requires its prospectively pinned complete registration')
        from tools.response_holdout_registration import load_registration
        # Offline scorer revalidation may verify an intact frozen producer in
        # its original checkout. It does not rebaseline any source pins or
        # issue qualification; the whole-drive collector still checks its own
        # complete frozen executable/grader closure before qualification.
        registration=load_registration(registration_path,registration_sha256,root=registration_source_root)
    elif registration_path is not None or registration_sha256 is not None or registration_source_root is not None:
        raise ValueError('Development data cannot be relabeled through a holdout registration')
    mode={'open':1,'hold':2,'close':3}[case['truth_branch']]
    native_truth=None
    from data.native_observations import SUPPORTED_POLICIES as NATIVE_OBSERVATION_POLICIES
    if case.get('native_observation_policy') not in (None,*NATIVE_OBSERVATION_POLICIES):
        raise ValueError('Unknown prospectively registered native observation policy')
    with h5py.File(recording,'r') as f:
        config=json.loads(f['meta/runtime_config_json'][0])
        if registration is not None:
            from tools.response_holdout_registration import verify_recording,recorded_producer_configuration
            from behavior.coordination_evidence import file_sha
            binding=verify_recording(registration,registration_sha256,case,case_sha256,recorded_producer_configuration(f),
                file_sha(recording),json.loads(f.attrs.get('metadata','{}')))
        track_source=config.get('track',{}).get('connected_source_yaml')
        if not isinstance(track_source,str) or hashlib.sha256(track_source.encode()).hexdigest()!=case['track_sha256']:
            raise ValueError('Source-bound native world differs from prospective response case')
        settings=config['behavior']['route_intent']['response_prediction']
        from response_prediction_contract import config as response_config
        settings=response_config(settings)
        departure_sha=settings.get('departure_experiment_sha256')
        if departure_sha is not None:
            if (case.get('departure_experiment_sha256')!=departure_sha or (case.get('partition')!='development' and binding is None)
                or case.get('source_selection') not in ('current_source_selected_departure_or_continuation','current_applied_indication_or_evolving_response_episode','current_source_selected_departure_return_or_continuation','current_keep_before_departure_window_or_selected_maneuver')):
                raise ValueError('Prospective development-only selected departure domain required')
            departure_raw=Path(settings['departure_experiment_path']).read_bytes()
            if hashlib.sha256(departure_raw).hexdigest()!=departure_sha:
                raise ValueError('Registered departure experiment changed')
            departure=json.loads(departure_raw)
            if (departure.get('track_sha256')!=case['track_sha256']
                or departure.get('domain_sha256')!=case['domain_sha256']):
                raise ValueError('Departure experiment world/domain differs')
        elif case.get('departure_experiment_sha256') is not None:
            raise ValueError('Unregistered departure validation case')
        return_sha=settings.get('return_experiment_sha256');return_report=None;return_request=None;return_path=None;return_source=None
        if return_sha is not None:
            expectation=case.get('return_motion_expectation')
            selection=('current_applied_indication_or_evolving_response_episode' if expectation=='hold'
                else 'current_source_selected_departure_return_or_continuation')
            if (case.get('return_experiment_sha256')!=return_sha or (case.get('partition')!='development' and binding is None)
                    or expectation not in ('return','continuation','hold')
                    or case.get('source_selection') not in (selection,'current_keep_before_departure_window_or_selected_maneuver')
                    or case.get('return_source_policy')!='independently_verified_external_purpose_v1'):
                raise ValueError('Prospectively declared return/external-purpose source domain required')
            raw_return=Path(settings['return_experiment_path']).read_bytes()
            if hashlib.sha256(raw_return).hexdigest()!=return_sha:
                raise ValueError('Registered return child changed')
            from tools.physical_returns import analyze_returns
            return_report=analyze_returns(f)
            if return_report['status']!='PASS':raise ValueError('Complete physical return/continuation proof required')
            condition=json.loads(raw_return)['request_condition']
            reasons=[v.decode() if isinstance(v,bytes) else str(v) for v in f['control/lane_change_reason'][:]]
            if expectation=='return':
                if condition!='resolved_reachable' or len(return_report['accepted'])!=1 or return_report['declined']:
                    raise ValueError('Registered physical return did not occur')
            elif expectation=='hold':
                native=[json.loads(v) for v in f['vehicle/response_departure_experiment_json'][:] if v.strip()]
                if return_report['accepted'] or return_report['declined'] or 'committed' in reasons or any(v.get('committed') is True for v in native):
                    raise ValueError('Registered holding control unexpectedly departed')
            elif (condition not in ('resolved_unreachable','disabled') or return_report['accepted']
                    or len(return_report['declined'])!=(1 if condition=='resolved_unreachable' else 0) or 'committed' not in reasons):
                raise ValueError('Registered continuation/late-refusal control differs')
            if return_report['accepted']:
                actual=return_report['accepted'][0];return_request=actual['request_id']
                return_path={k:actual['return_path'][k] for k in ('arrest','back')}
                return_source=actual['source_time_s']
        elif (case.get('return_experiment_sha256') is not None or case.get('return_source_policy') is not None
                or case.get('source_selection')=='current_source_selected_departure_return_or_continuation'):
            raise ValueError('Unregistered return/external-purpose validation domain')
        activation_sha=settings.get('activation_experiment_sha256');activation_report=None
        early_policy=case.get('source_selection')=='current_keep_before_departure_window_or_selected_maneuver'
        if early_policy and (activation_sha is None or departure_sha is None):
            raise ValueError('Pre-window keep policy requires its source-bound activation and departure window')
        if activation_sha is not None:
            if departure_sha is None or case.get('activation_experiment_sha256')!=activation_sha:
                raise ValueError('Prospective initial-role child and independent parent required')
            activation_raw=Path(settings['activation_experiment_path']).read_bytes()
            if hashlib.sha256(activation_raw).hexdigest()!=activation_sha:
                raise ValueError('Registered initial-role child changed')
            from tools.response_activation_validation import assess_activation
            from response_prediction_contract import load_domain
            activation_report=assess_activation(f,json.loads(activation_raw),activation_sha,departure,departure_sha,load_domain(settings)[0])
            if binding is not None and activation_report['initial_relative_role']!=binding['registered_cell']['initial_relative_role']:
                raise ValueError('Actual first-episode role differs from registered coverage')
            if activation_report['status']!='PASS':
                Path(output).mkdir(parents=True,exist_ok=False)
                (Path(output)/'activation-assessment.json').write_text(json.dumps(activation_report,indent=2,allow_nan=False)+'\n')
                raise ValueError('Original first-applied-signal role/source proof required')
        elif case.get('activation_experiment_sha256') is not None:
            raise ValueError('Unregistered initial-role validation case')
        departure_program=None
        if departure_sha is not None:
            from dataclasses import asdict
            from behavior.signal_program import DepartureSignalProgram
            departure_program=json.loads(json.dumps(asdict(DepartureSignalProgram(departure['lane_count'],departure['origin_lane'],departure['target_lane'],
                ((activation_report['receipt']['first_applied_event']['physics_time_s'] if activation_report is not None else departure['signal_start_time_s'],departure['target_lane']),(departure['signal_end_time_s'],-1)),departure['signal_end_time_s']+departure['horizon_s']))))
        kind='preparation' if 'preparation_experiment_path' in settings else 'signal'
        experiment_sha=settings.get(kind+'_experiment_sha256');program=None;window=None
        if case.get(kind+'_experiment_sha256')!=experiment_sha:
            raise ValueError('Prospective case and actual signal experiment differ')
        if experiment_sha is not None:
            source=Path(settings[kind+'_experiment_path']).read_bytes()
            if hashlib.sha256(source).hexdigest()!=experiment_sha:
                raise ValueError('Registered signal experiment source changed')
            experiment=json.loads(source);program=experiment['program']
            if kind=='preparation':
                from dataclasses import asdict
                from behavior.preparation_window import PreparationWindow,POLICY
                window=asdict(PreparationWindow(program['physical_lane'],program['target_lane'],**experiment['speed_window']))
                if (case.get('preparation_window')!=window or case.get('speed_policy')!=POLICY
                    or experiment.get('speed_policy')!=POLICY):
                    raise ValueError('Prospective bounded speed preparation policy required')
            if case['signal_origin']!='accepted_command' or case.get('signal_program')!=program:
                raise ValueError('Prospective actual-command program required')
        if settings['domain_sha256']!=case['domain_sha256']:raise ValueError('Response domain differs from prospective case')
        track=yaml.safe_load(track_source)
        actors=[a for a in track.get('traffic_actors',[]) if a.get('enabled',True)]
        if track.get('lead_vehicle',{}).get('enabled',False):actors.insert(0,track['lead_vehicle'])
        expected=[{'off':0,'open':1,'hold':2,'close':3}[a.get('gap_response_mode','off')] for a in actors]
        if expected.count(mode)!=1 or any(m not in (0,mode) for m in expected):raise ValueError('One registered truth response actor required')
        audits=f['vehicle/traffic_driver_response_audit_json'][:]
        if len(audits)!=len(f['vehicle/speed']) or not len(audits):raise ValueError('Complete native truth audit required')
        for line in audits:
            audit=json.loads(line)
            if audit.get('modes')!=expected or audit.get('actorIds')!=list(range(len(expected))):
                raise ValueError('Native audited world differs from the preregistered truth branch')
        if case.get('native_observation_policy') is not None:
            if departure_sha is None:
                raise ValueError('Receipt response truth requires its original registered departure parent')
            from response_prediction_contract import load_domain
            from tools.response_native_observation_truth import load_native_truth
            native_truth=load_native_truth(f,case,load_domain(settings)[0],
                parent=departure,parent_sha256=departure_sha)
    report=analyze_executed(recording,output,project_prediction=lambda p:project_truth_branch(p,case['truth_branch'],case['signal_origin'],expected_experiment_sha256=experiment_sha,expected_program=departure_program if departure_sha is not None else program,expected_preparation_window=window,expected_departure_sha256=departure_sha,departure_selected_only=case.get('source_selection') in ('current_source_selected_departure_or_continuation','current_source_selected_departure_return_or_continuation','current_keep_before_departure_window_or_selected_maneuver'),expected_return_sha256=return_sha,expected_return_request_id=return_request,expected_return_path=return_path,expected_return_source_time_s=return_source,expected_activation_sha256=activation_sha,expected_activation_receipt=activation_report['receipt'] if activation_report is not None else None,preselection_keep_end_s=departure['start_time_s'] if early_policy else None),purpose_withdrawal_sha256=return_sha,**({'native_truth':native_truth} if native_truth is not None else {}))
    if binding is not None:
        from tools.response_holdout_registration import verify_producer_contexts
        verify_producer_contexts(report,binding['registered_cell'])
    out=Path(output)
    if activation_report is not None:
        (out/'activation-assessment.json').write_text(json.dumps(activation_report,indent=2,allow_nan=False)+'\n')
    errors=json.loads((out/'errors.json').read_text())
    failures=grade_errors(errors,ErrorEnvelope(**ORIGINAL_POLICY))
    first=report['first_command_absolute_error']
    recovery_coverage=[];source_domain_failures=[];primary_recovery_source=None
    if return_report is not None and return_report['accepted']:
        for info in report['forecasts']:
            if info['role']!='executed_recovery':continue
            horizon=[e['horizon_s'] for e in errors if e['source_frame']==info['frame']]
            recovery_coverage.append(dict(source_frame=info['frame'],source_time_s=info['source_time_s'],
                full_12s=bool(horizon) and max(horizon)>=12.-1e-8 and info['outside_domain_points']==0))
        if recovery_coverage:
            primary_recovery_source=min(recovery_coverage,key=lambda v:(v['source_time_s'],v['source_frame']))
        if primary_recovery_source is None or not primary_recovery_source['full_12s']:
            source_domain_failures.append({'reason':'first_current_recovery_source_lacks_complete_12s_future'})
    passed=bool(errors) and not failures and not source_domain_failures and first.get('count',0)>0 and first['maximum_abs']<=1e-6
    result=dict(schema='driver_response_prediction_assessment_v1',status='PASS' if passed else 'NOT_MET',
        case=case,prospective_case_sha256=case_sha256,recording_sha256=report['source_sha256'],policy=ORIGINAL_POLICY,
        **({'independent_registration':binding} if binding is not None else {}),
        **({'offline_revalidation':dict(frozen_registration_source_root=str(Path(registration_source_root).resolve()),
            qualification_issued=False)} if registration_source_root is not None else {}),
        **({'physical_return_report':return_report,'recovery_future_coverage':recovery_coverage,'primary_recovery_source':primary_recovery_source,'source_domain_failures':source_domain_failures} if return_sha is not None else {}),
        **({'initial_role_activation':activation_report} if activation_report is not None else {}),
        scored_future_points=len(errors),envelope_violations=len(failures),violations=failures,
        truth_branch_policy='One prebound branch for every future point; other branches retained in original hashed artifacts',
        command_authority=False,qualified_for_admission=False)
    (out/'response-assessment.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result
