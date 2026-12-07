"""Shared, non-scoring route-intent contract reader for CLI, lint and export."""
from collections import Counter
import json
import math

from route_intent_contract import decode_route_intent, route_label


def analyze_route_intent(recording):
    from av_stack.road_topology import RoadTopology
    from behavior.route_intent import TrafficCoverage
    failures, rows, counts = [], [], Counter()
    config = {}
    if 'meta/runtime_config_json' in recording:
        try:
            config = json.loads(recording['meta/runtime_config_json'][0])
            if not isinstance(config, dict):
                raise ValueError('Runtime configuration must be an object')
        except (TypeError, ValueError, UnicodeError, IndexError):
            config = {}
            failures.append(dict(row=None, reason='invalid_runtime_config'))
    route = ((config.get('behavior') or {}).get('route_intent') or {})
    if not isinstance(route, dict):
        route = {}
        failures.append(dict(row=None, reason='invalid_route_configuration'))
    requested = route.get('enabled') is True
    values = recording['control/route_intent_json'][:] if 'control/route_intent_json' in recording else []
    populated = any(bool(v) for v in values)
    if not requested and not populated:
        return dict(requested=False, supported=False, status='not_requested', failures=[], states={}, rows=[])
    if not requested or route.get('mode') != 'passive':
        failures.append(dict(row=None, reason='unexpected_or_nonpassive_route_telemetry'))
    topology, connection, freshness = None, None, None
    try:
        snap = config['track']['route_topology']
        topology = RoadTopology.from_track(dict(segments=snap['root_segments'], route_topology=snap['declaration']))
        rebuilt = topology.snapshot()
        if any(snap.get(k) != rebuilt[k] for k in ('schema_version', 'declaration_sha256', 'geometry_sha256')):
            raise ValueError('Topology snapshot/hash mismatch')
        connection = topology.connections[route['connection_id']]
        freshness = float(config['perception']['lane_feedback']['observer']['max_unobserved_s'])
        if not math.isfinite(freshness) or freshness <= 0:
            raise ValueError('Unknown traffic freshness contract')
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        topology, connection = None, None
        failures.append(dict(row=None, reason='invalid_recorded_topology_or_configuration', detail=str(exc)))
    if not len(values):
        failures.append(dict(row=None, reason='missing_route_intent_values'))
    if 'control/timestamps' in recording and len(values) != len(recording['control/timestamps']):
        failures.append(dict(row=None, reason='route_row_alignment'))
    previous_time = None
    for i, value in enumerate(values):
        try:
            row = decode_route_intent(value)
            if row is None or row.get('connection_id') != route.get('connection_id'):
                raise ValueError('Missing or mismatched route connection')
            counts[row['state']] += 1
            if row['state'] == 'unavailable':
                if row['source_available']:
                    raise ValueError('Unavailable route cannot claim an available source')
            else:
                if topology is None or connection is None or not row['source_available']:
                    raise ValueError('Missing validated route source')
                now, station = float(row['time_s']), float(row['station_m'])
                if not math.isfinite(now) or now < 0 or not math.isfinite(station):
                    raise ValueError('Invalid route clock/station')
                if previous_time is not None and now < previous_time:
                    raise ValueError('Route clock reversed in recording')
                previous_time = now
                section = topology.roads[row['road_id']].section(station)
                if row['lane_id'] not in section.layout(station):
                    raise ValueError('Recorded route lane absent from map')
                if row.get('lane_feedback_source') not in ('camera_lane_map_context', 'lane_model', 'unity_selected'):
                    raise ValueError('Unknown lateral source')
                if row.get('position_source') not in ('assisted_gnss_map_station', 'estimated_localization'):
                    raise ValueError('Unknown localization source')
                if row.get('kind') != connection.kind or row.get('target_road_id') != connection.to_road or row.get('target_lane_id') != connection.to_lane:
                    raise ValueError('Recorded intent disagrees with requested connection')
                if row['state'].startswith('merge_') and connection.kind != 'merge':
                    raise ValueError('Merge state attributed to a non-merge connection')
                if row['state'] in ('approach', 'prepare_exit', 'exit_selected', 'missed_exit') and connection.kind != 'exit':
                    raise ValueError('Exit state attributed to a non-exit connection')
                if row.get('execution_state') not in (None, 'committed', 'abort'):
                    raise ValueError('Unknown execution evidence')
                if row.get('execution_state') and row.get('execution_connection_id') != connection.id:
                    raise ValueError('Unrelated execution evidence')
                if row['state'] == 'merge_committed' and row.get('execution_state') != 'committed':
                    raise ValueError('Merge commitment lacks matching executor evidence')
                if row['state'] == 'abort' and row.get('execution_state') != 'abort':
                    raise ValueError('Abort lacks matching executor evidence')
                traffic = row['traffic']
                rebuilt_traffic = TrafficCoverage(traffic['source'], traffic['observed_time_s'],
                    traffic['front'], traffic['side'], traffic['rear'], traffic['gap']).snapshot(now, freshness)
                if any(traffic.get(k) != rebuilt_traffic[k] for k in rebuilt_traffic):
                    raise ValueError('Traffic coverage/age claim disagrees with its evidence')
                if traffic['simulated_assistance'] and 'gt_lane_table' not in row.get('assistance', []):
                    raise ValueError('Unreported simulated traffic assistance')
                if row['state'] == 'merge_ready' and not rebuilt_traffic['decision_supported']:
                    raise ValueError('Merge readiness lacks fresh front/side/rear gap coverage')
                if row['state'] == 'completed' and not (row.get('road_frame_verified') is True
                        and row['road_id'] == connection.to_road and row['lane_id'] == connection.to_lane):
                    raise ValueError('Route completion lacks a verified destination frame')
            rows.append(row)
        except (ValueError, KeyError, TypeError, IndexError, UnicodeError) as exc:
            failures.append(dict(row=i, reason='route_intent_contract', detail=str(exc)))
    return dict(requested=requested, supported=topology is not None,
                status='FAIL' if failures else 'WARN' if counts['unavailable'] else 'PASS',
                failures=failures, states=dict(counts), rows=rows,
                passive_only=True, command_authority=False)
