"""Grade one prospectively bound truth branch; never choose by future fit."""
from copy import deepcopy
import hashlib,json
from pathlib import Path

import h5py,yaml

from behavior.coordinated_assessment import ErrorEnvelope
from behavior.response_evidence import ORIGINAL_POLICY
from tools.coordinated_prediction_validation import analyze as analyze_executed
from tools.coordination_qualification import grade_errors


def project_truth_branch(packet,truth_branch,signal_origin,*,expected_experiment_sha256=None,expected_program=None,expected_preparation_window=None):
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
    elif packet.get('response_signal_program') is not None:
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
    forecasts=packet.get('forecasts')
    if not isinstance(forecasts,dict) or set(forecasts)!={'open','hold','close'}:
        raise ValueError('Every retained conditional branch must remain in the artifact')
    for branch in forecasts.values():
        if (branch.get('source_time_s')!=packet.get('source_time_s') or branch.get('role')!=packet.get('role')
            or branch.get('path')!=packet.get('path') or branch.get('command_authority') is not False
            or branch.get('qualified_for_admission') is not False or not branch.get('trace')):
            raise ValueError('Conditional forecast identity differs from its source')
    result=deepcopy(packet)
    result.pop('forecasts')
    result.update(deepcopy(forecasts[truth_branch]))
    result['graded_truth_branch']=truth_branch
    return result


def analyze(recording,output,case_path,*,case_sha256):
    """The frozen case file is required before reading any future motion."""
    raw=Path(case_path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=case_sha256:raise ValueError('Prospective response case changed')
    case=json.loads(raw)
    if (case.get('schema')!='driver_response_validation_case_v1' or case.get('partition') not in ('development','independent_holdout')
        or case.get('truth_branch') not in ('open','hold','close') or case.get('signal_origin') not in ('native_probe','accepted_command')
        or not isinstance(case.get('id'),str) or not case['id']):raise ValueError('Explicit prospective response validation case required')
    mode={'open':1,'hold':2,'close':3}[case['truth_branch']]
    with h5py.File(recording,'r') as f:
        config=json.loads(f['meta/runtime_config_json'][0])
        track_source=config.get('track',{}).get('connected_source_yaml')
        if not isinstance(track_source,str) or hashlib.sha256(track_source.encode()).hexdigest()!=case['track_sha256']:
            raise ValueError('Source-bound native world differs from prospective response case')
        settings=config['behavior']['route_intent']['response_prediction']
        from response_prediction_contract import config as response_config
        settings=response_config(settings)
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
    report=analyze_executed(recording,output,project_prediction=lambda p:project_truth_branch(p,case['truth_branch'],case['signal_origin'],expected_experiment_sha256=experiment_sha,expected_program=program,expected_preparation_window=window))
    out=Path(output);errors=json.loads((out/'errors.json').read_text())
    failures=grade_errors(errors,ErrorEnvelope(**ORIGINAL_POLICY))
    first=report['first_command_absolute_error']
    passed=bool(errors) and not failures and first.get('count',0)>0 and first['maximum_abs']<=1e-6
    result=dict(schema='driver_response_prediction_assessment_v1',status='PASS' if passed else 'NOT_MET',
        case=case,prospective_case_sha256=case_sha256,recording_sha256=report['source_sha256'],policy=ORIGINAL_POLICY,
        scored_future_points=len(errors),envelope_violations=len(failures),violations=failures,
        truth_branch_policy='One prebound branch for every future point; other branches retained in original hashed artifacts',
        command_authority=False,qualified_for_admission=False)
    (out/'response-assessment.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result
