"""Replay a purpose-withdrawal cause from independent original source fields.

This verifies the source and request only. It cannot award physical-return,
model-admission, comfort or lane-score credit. No archived controller is loaded.
"""
from copy import deepcopy
from dataclasses import asdict
import json
from types import SimpleNamespace

from av_stack.exit_route import ExitRouteRuntime
from av_stack.lane_change_reference import LaneChangePath
from behavior.lane_change import LaneChangeObservation, LaneChangePlanner, LaneTraffic


def replay_current_request(configuration, raw, camera, original_path, recorded):
    """The caller supplies the original recorded source and prior applied path.

    Reconstruct ordinary owners from source configuration, not archived objects.
    Compare the complete replay result: a rewritten self-hash is insufficient.
    """
    cfg=deepcopy(configuration)
    settings=cfg.get('behavior',{}).get('route_intent',{}).get('response_prediction') or {}
    if not settings.get('return_experiment_path'):
        raise ValueError('Prospectively registered return experiment required')
    route=ExitRouteRuntime(cfg,cfg['behavior']['route_intent']['track_path'])
    try:
        rt=route.coordination_runtime;experiment=rt.return_experiment;parent=rt.departure_experiment
        if type(recorded) is not dict or recorded.get('result')!='issued' or recorded.get('experiment_intent') is not True:
            raise ValueError('Actual recorded purpose withdrawal required')
        if (recorded.get('model_qualification') is not False
                or recorded.get('future_lateral_dynamics_qualified') is not False
                or recorded.get('manifest_sha256')!=experiment.sha256
                or recorded.get('departure_manifest_sha256')!=parent.sha256):
            raise ValueError('Return cause cannot substitute model or foreign permission')
        path=LaneChangePath(**original_path)
        planner=LaneChangePlanner(route.lane_cfg)
        planner.state='changing';planner.origin_lane=path.from_lane;planner.target=path.to_lane;planner.path=path
        parent.committed=True
        owner=SimpleNamespace(_camera_lane_snapshot=deepcopy(camera),_lane_change_planner=planner,
            _lane_change_decision=SimpleNamespace(state='changing',path=path),_lane_change_path=path,
            _lane_reference_source_used=camera.get('reference_source'),
            _lane_model=SimpleNamespace(lane_change_permitted=True,
                physical_lane_index=camera['physical_lane_index']))
        obs=LaneChangeObservation(camera['input_physics_time_s'],camera['mean'][0],raw['speed'],
            path.design_speed_mps,parent.value['lane_count'],recorded['request']['lane_width_m'],
            camera['physical_lane_index'],path.to_lane,LaneTraffic())
        result=experiment.admission(rt,owner,obs,raw,True)
        replay=experiment.last
        if (result.cancellation is None or asdict(result.cancellation)!=recorded.get('request')
                or any(replay.get(k)!=recorded.get(k) for k in
                    ('case_id','time_s','request_id','source_sha256','source','reason',
                     'resolved_outward_displacement_m','resolved_outward_speed_mps','planner_reference_reachable'))):
            raise ValueError('Recorded withdrawal differs from independently replayed current sources: '+str(replay.get('reason')))
        return dict(schema='replayed_development_return_cause_v1',source_verified=True,
            request_id=result.cancellation.request_id,source_sha256=replay['source_sha256'],
            request=asdict(result.cancellation),return_path=replay['source']['measured_support']['return_path'],
            physical_return_verified=False,model_qualified=False,score_authority=False)
    finally:
        route.close()


def source_row(f, frame):
    """Read original native values; recorder padding is not an extra actor."""
    fields={'unityFrameCount':'unity_frame_count','physicsClockJson':'physics_clock_json','speed':'speed',
        'egoAppliedIndicationJson':'ego_applied_indication_json','responseDepartureExperimentJson':'response_departure_experiment_json',
        'trafficActorStationM':'traffic_actor_station_m','trafficActorSpeedMps':'traffic_actor_speed_mps','trafficActorReaction':'traffic_actor_reaction'}
    raw={}
    for key,field in fields.items():
        value=f['vehicle/'+field][frame]
        raw[key]=value.decode() if isinstance(value,bytes) else value.tolist() if hasattr(value,'tolist') else value
    count=int(f['vehicle/traffic_actor_count'][frame])
    for key in ('trafficActorStationM','trafficActorSpeedMps','trafficActorReaction'):
        if len(raw[key])<count or any(v!=-1 for v in raw[key][count:]):
            raise ValueError('Current actor registry padding differs')
        raw[key]=raw[key][:count]
    return raw,json.loads(f['control/lane_feedback_json'][frame])


def audit_return_sources(f):
    """Bind replay to a prior independently verified physical command path."""
    if 'meta/runtime_config_json' not in f:return dict(status='SKIP',checked=0,failures=[])
    cfg=json.loads(f['meta/runtime_config_json'][0])
    settings=cfg.get('behavior',{}).get('route_intent',{}).get('response_prediction') or {}
    if not settings.get('return_experiment_path'):return dict(status='SKIP',checked=0,failures=[])
    from tools.command_clock import analyze_command_clock
    from behavior.lane_change import LaneChangeCancellation
    failures=[];checked=[]
    try:
        source=json.loads(f['meta/source_config_json'][0])
        if source['behavior']['route_intent']['response_prediction']!=settings:
            raise ValueError('Original startup and runtime return settings differ')
        rows=[json.loads(line) for line in f['control/route_intent_json'][:]]
        commands=analyze_command_clock(f)
        if commands.get('pass_metadata_gate') is not True:
            raise ValueError('Independent command/source provenance required')
        issued={}
        for frame,row in enumerate(rows):
            record=row.get('return_experiment') or {}
            if record.get('result')!='issued':continue
            identity=record.get('request_id')
            if identity in issued:
                if issued[identity][1]!=record:raise ValueError('Repeated request identity conflicts')
                continue
            issued[identity]=(frame,record)
        if len(issued)>1:raise ValueError('Development purpose withdrawal must remain one-shot')
        reasons=[line.decode() if isinstance(line,bytes) else str(line) for line in f['control/lane_change_reason'][:]]
        if 'cancelled_by_request' in reasons and not issued:
            raise ValueError('Cancellation label lacks a real source-bound request')
        for frame,record in issued.values():
            request=record['request']
            candidates=[]
            for command in commands['applied']:
                feedback=command.get('source_feedback') or {}
                path=feedback.get('executed_lane_change_path')
                if (command.get('status')=='verified' and command['physics_time_s']<request['time_s']
                        and feedback.get('return_experiment_sha256')==settings['return_experiment_sha256']
                        and type(path) is dict and not path.get('two_phase')):
                    if LaneChangeCancellation.path_digest(LaneChangePath(**path))==request['path_sha256']:
                        candidates.append((command['physics_time_s'],path))
            if not candidates:raise ValueError('No prior actually applied departure path matches this request')
            original=max(candidates,key=lambda x:x[0])[1]
            raw,camera=source_row(f,frame)
            if camera['input_physics_time_s']!=request['time_s']:
                raise ValueError('Request not on its original source row')
            replay=replay_current_request(source,raw,camera,original,record)
            checked.append(dict(frame=frame,**replay))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,OSError) as error:
        failures.append(str(error))
    return dict(status='FAIL' if failures else 'PASS',checked=len(checked),requests=checked,failures=failures,
        physical_return_verified=False,model_qualified=False,score_authority=False)
