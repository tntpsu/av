"""Replay declared development permission from current recorded sources only.

No forecast, native preferred speed or serialized controller is loaded. This
recognizes a distinct experimental intent; it never qualifies an exit/model.
"""
from copy import deepcopy
import json
from types import SimpleNamespace

from av_stack.exit_route import ExitRouteRuntime
from behavior.lane_change import LaneChangeObservation,LaneTraffic


def replay_request(config,raw,camera,event,attribution):
    cfg=deepcopy(config)
    settings=cfg['behavior']['route_intent'].get('response_prediction') or {}
    if not settings.get('departure_experiment_path'):
        return None
    route=ExitRouteRuntime(cfg,cfg['behavior']['route_intent']['track_path'])
    try:
        runtime=route.coordination_runtime;experiment=runtime.departure_experiment
        if (experiment is None or runtime.qualification is not None or event['permitted']!=1
            or event['from']!=experiment.value['origin_lane'] or event['to']!=experiment.value['target_lane']
            or camera.get('physical_lane_index')!=event['from']
            or camera.get('road_id')!=route.topology.root_road_id):
            raise ValueError('Unsupported current experimental request')
        owner=SimpleNamespace(_camera_lane_snapshot=camera,_lane_change_decision=SimpleNamespace(state='keep'),
            _lane_model=SimpleNamespace(lane_count=experiment.value['lane_count'],lane_change_permitted=True))
        observation=LaneChangeObservation(camera['input_physics_time_s'],camera['mean'][0],raw['speed'],
            event['free_flow_mps'],experiment.value['lane_count'],event['lane_width_m'],event['from'],event['from'],LaneTraffic())
        admitted=experiment.admission(runtime,owner,observation,raw)
        if (not admitted.permitted or admitted.mandatory_target_lane!=event['to']
            or type(attribution) is not dict or attribution.get('experiment_permission') is not True
            or attribution.get('model_qualification') is not False
            or attribution.get('manifest_sha256')!=experiment.sha256 or attribution.get('time_s')!=observation.t):
            raise ValueError('Recorded experimental request lacks independently replayed current permission')
        return dict(schema='replayed_development_departure_permission_v1',manifest_sha256=experiment.sha256,
            time_s=observation.t,model_qualified=False,exit_qualified=False,experiment_only=True,
            separation=experiment.last['separation'])
    finally:route.close()


def replay_commit(f,event,rows):
    cfg=json.loads(f['meta/runtime_config_json'][0])
    settings=cfg.get('behavior',{}).get('route_intent',{}).get('response_prediction') or {}
    if not settings.get('departure_experiment_path'):return None
    if 'meta/source_config_json' not in f:
        raise ValueError('Complete recorded startup configuration required for departure replay')
    source=json.loads(f['meta/source_config_json'][0])
    source_settings=source.get('behavior',{}).get('route_intent',{}).get('response_prediction') or {}
    if source_settings!=settings:
        raise ValueError('Recorded startup and runtime departure settings differ')
    cfg=source
    frame=event['frame'];raw={}
    fields={'unityFrameCount':'unity_frame_count','physicsClockJson':'physics_clock_json','speed':'speed',
        'egoAppliedIndicationJson':'ego_applied_indication_json','responseDepartureExperimentJson':'response_departure_experiment_json',
        'trafficActorStationM':'traffic_actor_station_m','trafficActorSpeedMps':'traffic_actor_speed_mps','trafficActorReaction':'traffic_actor_reaction'}
    for key,field in fields.items():
        value=f['vehicle/'+field][frame]
        raw[key]=value.decode() if isinstance(value,bytes) else value.tolist() if hasattr(value,'tolist') else value
    count=int(f['vehicle/traffic_actor_count'][frame])
    for key in ('trafficActorStationM','trafficActorSpeedMps','trafficActorReaction'):raw[key]=raw[key][:count]
    camera=json.loads(f['control/lane_feedback_json'][frame])
    event=dict(event,free_flow_mps=float(event['length_m'])/float(event['duration_s']))
    return replay_request(cfg,raw,camera,event,rows[frame].get('departure_experiment'))
