"""Lightweight passive route schema shared by runtime and media/diagnostic tools."""
import json

SCHEMA = "passive_route_intent_v1"
STATES = frozenset(("approach", "prepare_exit", "exit_selected", "missed_exit", "merge_approach",
                    "merge_wait", "merge_ready", "merge_committed", "abort", "completed", "unavailable"))


def decode_route_intent(value):
    if isinstance(value, bytes):
        value = value.decode('utf-8')
    if not value:
        return None
    result = json.loads(str(value))
    if isinstance(result,dict) and result.get('schema_version')=='exit_route_execution_v1':
        from route_execution_contract import validate_exit_row
        return validate_exit_row(result)
    if not isinstance(result, dict) or result.get('schema_version') != SCHEMA:
        raise ValueError('Unknown route-intent schema')
    if (result.get('mode') != 'passive' or result.get('command_authority') is not False
            or result.get('maneuver_authorized') is not False):
        raise ValueError('Passive route telemetry cannot claim command authority')
    if result.get('state') not in STATES or type(result.get('source_available')) is not bool:
        raise ValueError('Invalid route-intent state/source')
    return result


def route_label(value):
    try:
        row = decode_route_intent(value)
    except (ValueError, TypeError, UnicodeError):
        return 'Route data invalid'
    if row is None:
        return ''
    labels = dict(approach='Approaching exit', prepare_exit='Prepare exit', exit_selected='In exit lane',
                  missed_exit='Missed exit', merge_approach='Approaching merge', merge_wait='Waiting to merge',
                  merge_ready='Merge gap ready', merge_committed='Merge committed', abort='Route maneuver aborted',
                  completed='Route connection observed', unavailable='Route state unavailable')
    if row['mode']=='exit':return ('Taking exit' if row['state']=='exit_following' else labels[row['state']])
    return labels[row['state']] + ' (passive)'
