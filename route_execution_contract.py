"""Lightweight explicit exit configuration/telemetry shared with the recorder."""
from copy import deepcopy
import math

SCHEMA='exit_route_execution_v1'
STATES=frozenset(('approach','prepare_exit','exit_selected','exit_following','missed_exit','abort','unavailable'))
CONFIG_KEYS=frozenset(('enabled','mode','connection_id','requested','request_station_m','track_path','track_sha256','surface_path','surface_sha256','specification_sha256','joint','localization_sigma_m','yield_behind','coordination_mode','coordination_qualification','response_prediction'))


def resolved_exit_config(raw):
    if not isinstance(raw,dict) or set(raw)-CONFIG_KEYS:raise ValueError('Unknown exit configuration')
    result=deepcopy(raw)
    if type(result.get('enabled')) is not bool or result.get('mode')!='exit':raise ValueError('Explicit exit mode/enabled flag required')
    result.setdefault('yield_behind',False)
    result.setdefault('coordination_mode','off')
    if result['coordination_mode'] not in ('off','shadow','enabled'):raise ValueError('Unknown coordination mode')
    if type(result['yield_behind']) is not bool:raise ValueError('Explicit yield flag required')
    if result['coordination_mode']!='off' and not result['yield_behind']:raise ValueError('Coordination requires the current yield observation adapter')
    if result['coordination_mode']=='enabled' and not isinstance(result.get('coordination_qualification'),str):raise ValueError('Enabled coordination requires independent model qualification')
    if 'response_prediction' in result:
        from response_prediction_contract import config as response_config
        result['response_prediction']=response_config(result['response_prediction'])
        if result['response_prediction']['mode']!='off' and result['coordination_mode']!='off':
            raise ValueError('One coordinated departure owner required')
    result.setdefault('requested',True);result.setdefault('request_station_m',0.)
    if type(result['requested']) is not bool:raise ValueError('Explicit exit request flag required')
    if not result['enabled']:return result
    for name in ('connection_id','track_path','surface_path'):
        if not isinstance(result.get(name),str) or not result[name]:raise ValueError('Missing exit source: '+name)
    for name in ('track_sha256','surface_sha256','specification_sha256'):
        value=result.get(name)
        if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):raise ValueError('Missing complete exit source fingerprint: '+name)
    for name in ('request_station_m','localization_sigma_m'):
        value=result.get(name)
        if type(value) not in (float,int) or not math.isfinite(value) or value<0 or name=='localization_sigma_m' and value==0:raise ValueError('Invalid exit scalar: '+name)
    joint=result.get('joint')
    if not isinstance(joint,dict) or set(joint)!={'station_speed_noise_mps_per_sqrt_hz','station_floor_sigma_m','station_uncertainty_model'}:raise ValueError('Explicit joint localization calibration required')
    if not isinstance(joint['station_uncertainty_model'],str) or not joint['station_uncertainty_model']:raise ValueError('Missing station uncertainty model')
    for name in ('station_speed_noise_mps_per_sqrt_hz','station_floor_sigma_m'):
        if type(joint[name]) not in (float,int) or not math.isfinite(joint[name]) or joint[name]<=0:raise ValueError('Invalid joint calibration')
    return result


def validate_exit_row(row):
    if (row.get('schema_version')!=SCHEMA or row.get('mode')!='exit' or row.get('command_authority') is not True or
        type(row.get('maneuver_authorized')) is not bool or row.get('physical_exit_qualified') is not False or row.get('road_frame_verified') is not False):
        raise ValueError('Active exit telemetry cannot self-certify physical road membership/completion')
    if row.get('state') not in STATES or type(row.get('source_available')) is not bool:raise ValueError('Invalid exit execution state/source')
    if row['state']=='unavailable' and (row['source_available'] or row['maneuver_authorized']):raise ValueError('Unavailable exit cannot authorize execution')
    if row['state']!='unavailable':
        if not row['source_available']:raise ValueError('Exit state lacks source')
        for key in ('time_s','station_m'):
            value=row.get(key)
            if type(value) not in (float,int) or not math.isfinite(value) or value<0:raise ValueError('Invalid native exit epoch/station')
    if 'decision_diagnostics' in row:validate_decision_diagnostics(row['decision_diagnostics'])
    if 'coordination_decision' in row:
        value=row['coordination_decision']
        if (not isinstance(value,dict) or value.get('schema_version')!='exit_coordination_decision_v1'
            or value.get('command_authority') is not False or value.get('time_s')!=row.get('time_s')
            or value.get('result') not in ('unavailable','blocked','pass')):
            raise ValueError('Coordinated assessment requires current source and separate execution owner')
        if value['result']=='pass':
            receipt=value.get('model_qualification_sha256')
            if (not isinstance(receipt,str) or len(receipt)!=64
                or any(c not in '0123456789abcdef' for c in receipt)
                or any(value.get(k,{}).get('result')!='conditional_pass' for k in ('primary','recovery'))):
                raise ValueError('Complete source-bound candidate and safe hold required')
    if 'coordination_prediction' in row:
        value=row['coordination_prediction']
        if not isinstance(value,dict) or value.get('schema_version')!='coupled_motion_prediction_v1' or value.get('command_authority') is not False or value.get('qualified_for_admission') is not False or value.get('state') not in ('unavailable','not_sampled','shadow'):
            raise ValueError('Shadow prediction cannot authorize admission')
        if value.get('delivery_kind')=='bounded_background_snapshot':
            source=value.get('source_time_s');recorded=value.get('recorded_time_s')
            if (type(source) not in (float,int) or type(recorded) not in (float,int)
                or not math.isfinite(source) or not math.isfinite(recorded) or not 0<=source<=recorded
                or type(value.get('source_recording_frame')) is not int or value['source_recording_frame']<0):
                raise ValueError('Background observation needs original and delivery identities')
    return row


def validate_decision_diagnostics(value):
    if (not isinstance(value,dict) or value.get('schema_version')!='exit_decision_diagnostics_v1'
        or value.get('command_authority') is not False or value.get('read_only') is not True
        or value.get('whole_maneuver_feasibility')!='not_evaluated'):
        raise ValueError('Decision diagnostics cannot authorize or certify a maneuver')
    now=value.get('time_s')
    if now is not None and (type(now) not in (int,float) or not math.isfinite(now) or now<0):
        raise ValueError('Invalid diagnostic source epoch')
    checks=value.get('checks')
    if not isinstance(checks,dict):raise ValueError('Diagnostic check states required')
    allowed={'pass','fail','not_evaluated','not_applicable'}
    if any(not isinstance(v,dict) or v.get('status') not in allowed for v in checks.values()):
        raise ValueError('Unknown diagnostic check status')
    if sorted(value.get('blockers',[]))!=sorted(k for k,v in checks.items() if v['status']=='fail'):
        raise ValueError('Diagnostic blockers disagree with check states')
    if value.get('future_profile_alignment',{}).get('status')!='not_evaluated':
        raise ValueError('This observer has no coupled future-profile assessment')
    return value
