"""Original input disagreement defeats even a rehashed cancellation label."""
from copy import deepcopy
from dataclasses import asdict
import json

import h5py
import pytest

from av_stack.departure_experiment import digest
from tests.test_return_experiment import registered, parent_registered, departure_scene, prepared_scene, active, step
from tools.return_experiment_validation import replay_current_request, audit_return_sources


def issued(route):
    rt,owner,raw,obs,_=active(route)
    path=asdict(owner._lane_change_path)
    camera=deepcopy(owner._camera_lane_snapshot)
    camera['reference_source']=owner._lane_reference_source_used
    owner._camera_lane_snapshot['reference_source']=camera['reference_source']
    admitted,decision=step(rt,owner,raw,obs)
    assert admitted.cancellation is not None
    return raw,camera,path,deepcopy(route.last_intent['return_experiment'])


def test_cause_is_replayed_from_original_sources_and_has_no_physical_or_score_authority(registered):
    route,_,_=registered;raw,camera,path,record=issued(route)
    record=json.loads(json.dumps(record))
    result=replay_current_request(route.config,raw,camera,path,record)
    assert result['source_verified'] is True
    assert result['request_id']==record['request_id']
    assert result['physical_return_verified'] is False and result['score_authority'] is False


@pytest.mark.parametrize('fault',['camera','native','actor','path','self_rehash','authority','request','label_only','foreign_child','deadline','station','width'])
def test_independent_current_source_replay_rejects_corruption_or_self_consistent_forgery(registered,fault):
    route,_,_=registered;raw,camera,path,record=issued(route)
    if fault=='camera':camera['mean'][1]+=.001
    elif fault=='native':raw['unityFrameCount']-=1
    elif fault=='actor':raw['trafficActorStationM'][1]-=1.
    elif fault=='path':path['length_m']+=.01
    elif fault=='self_rehash':
        record['source']['source_input']['camera']['mean'][1]+=.001
        record['source_sha256']=digest(record['source'])
        record['request']['source_sha256']=record['source_sha256']
    elif fault=='authority':record['model_qualification']=True
    elif fault=='request':record['request']['time_s']-=.02
    elif fault=='label_only':record=dict(result='issued',experiment_intent=True,reason='cancelled_by_request')
    elif fault=='foreign_child':record['manifest_sha256']='0'*64
    elif fault=='deadline':camera['feedback_deadline_physics_s']+=.02
    elif fault=='station':camera['mean'][0]+=.01
    else:record['request']['lane_width_m']+=.1
    with pytest.raises(ValueError):replay_current_request(route.config,raw,camera,path,record)


@pytest.mark.parametrize('fault',[None,'missing_original','startup_drift','wrong_applied_path','foreign_applied_child',
    'no_prior_physics','bad_clock_provenance','wrong_source_row','no_real_request','extra_request','padding'])
def test_hdf_reader_binds_actual_prior_path_and_original_inputs(registered,tmp_path,monkeypatch,fault):
    import tools.command_clock
    route,_,_=registered;raw,camera,path,record=issued(route)
    applied=dict(status='verified',physics_time_s=157.8,source_feedback=dict(
        executed_lane_change_path=path,return_experiment_sha256=record['manifest_sha256']))
    report=dict(pass_metadata_gate=True,applied=[applied])
    if fault=='wrong_applied_path':applied['source_feedback']['executed_lane_change_path']['length_m']+=1.
    if fault=='foreign_applied_child':applied['source_feedback']['return_experiment_sha256']='0'*64
    if fault=='no_prior_physics':applied['physics_time_s']=158.01
    if fault=='bad_clock_provenance':report['pass_metadata_gate']=False
    if fault=='wrong_source_row':camera['input_physics_time_s']-=.02
    config=deepcopy(route.config)
    if fault=='startup_drift':config['behavior']['route_intent']['response_prediction']['return_experiment_sha256']='0'*64
    rows=[dict(return_experiment=record)]
    if fault=='extra_request':
        other=deepcopy(record);other['request_id']+='2';rows.append(dict(return_experiment=other))
    if fault=='no_real_request':rows=[{}]
    monkeypatch.setattr(tools.command_clock,'analyze_command_clock',lambda f:report)
    with h5py.File(tmp_path/'source.h5','w') as f:
        f['meta/runtime_config_json']=[json.dumps(route.config).encode()]
        if fault!='missing_original':f['meta/source_config_json']=[json.dumps(config).encode()]
        f['control/route_intent_json']=[json.dumps(r).encode() for r in rows]
        f['control/lane_feedback_json']=[json.dumps(camera).encode()]
        f['control/lane_change_reason']=[b'cancelled_by_request']
        f['vehicle/unity_frame_count']=[raw['unityFrameCount']]
        f['vehicle/physics_clock_json']=[raw['physicsClockJson'].encode()]
        f['vehicle/ego_applied_indication_json']=[raw['egoAppliedIndicationJson'].encode()]
        f['vehicle/response_departure_experiment_json']=[raw['responseDepartureExperimentJson'].encode()]
        f['vehicle/speed']=[raw['speed']]
        f['vehicle/traffic_actor_count']=[3]
        for out,key in [('traffic_actor_station_m','trafficActorStationM'),('traffic_actor_speed_mps','trafficActorSpeedMps'),('traffic_actor_reaction','trafficActorReaction')]:
            f['vehicle/'+out]=[raw[key]+([0.] if fault=='padding' else [-1.])]
        result=audit_return_sources(f)
    assert result['status']==('PASS' if fault is None else 'FAIL'),result
    if fault is None:assert result['checked']==1 and result['physical_return_verified'] is False


def test_legacy_data_is_explicitly_unqualified_for_new_cause(tmp_path):
    with h5py.File(tmp_path/'legacy.h5','w') as f:
        assert audit_return_sources(f)['status']=='SKIP'


def test_actual_async_recorder_preserves_complete_source_without_truncation(registered,tmp_path,monkeypatch):
    import tools.command_clock
    from data.recorder import DataRecorder
    from data.formats.data_format import ControlCommand,RecordingFrame
    from tests.test_recorder_lane_change_fields import _vs
    from tools.debug_visualizer.backend.invariant_lint import check_return_experiment_source
    route,_,_=registered;raw,camera,path,record=issued(route)
    report=dict(pass_metadata_gate=True,applied=[dict(status='verified',physics_time_s=157.8,
        source_feedback=dict(executed_lane_change_path=path,return_experiment_sha256=record['manifest_sha256']))])
    monkeypatch.setattr(tools.command_clock,'analyze_command_clock',lambda f:report)
    recorder=DataRecorder(str(tmp_path),recording_name='actual-return-source')
    recorder.write_runtime_config_snapshot(route.config)
    vs=_vs(0,unity_frame_count=raw['unityFrameCount'],physics_clock_json=raw['physicsClockJson'],
        ego_applied_indication_json=raw['egoAppliedIndicationJson'],
        response_departure_experiment_json=raw['responseDepartureExperimentJson'],
        traffic_actor_station_m=raw['trafficActorStationM'],traffic_actor_speed_mps=raw['trafficActorSpeedMps'],
        traffic_actor_reaction=raw['trafficActorReaction'])
    vs.speed=9.
    command=ControlCommand(timestamp=158.,steering=.01,throttle=.1,brake=0.,
        lane_change_state='abort',lane_change_reason='cancelled_by_request',
        route_intent_json=json.dumps(dict(return_experiment=record)),lane_feedback_json=json.dumps(camera))
    recorder.record_frame(RecordingFrame(timestamp=158.,frame_id=0,vehicle_state=vs,control_command=command))
    recorder.close()
    with h5py.File(recorder.output_file) as f:
        saved=json.loads(f['control/route_intent_json'][0])['return_experiment']
        assert saved==record
        result=audit_return_sources(f)
        assert result['status']=='PASS' and result['checked']==1,result
        assert check_return_experiment_source(f)['severity']=='PASS'
        assert not result['score_authority'] and not result['physical_return_verified']


def test_real_control_view_finalizes_missing_flag_before_withdrawal_and_later_trace_replay(registered):
    from types import SimpleNamespace
    from av_stack.orchestrator import AVStack
    from av_stack.track_geometry import LaneLayout
    route, _, _ = registered
    rt, source, raw, obs, _ = active(route)
    owner = AVStack.__new__(AVStack)
    owner.__dict__.update(source.__dict__)
    owner.config = route.config
    owner._lane_target_index = obs.current_target
    owner._camera_lane_layout = LaneLayout(3, 3.6, 1, True)
    owner._camera_lane_estimator = lambda: route.estimator
    owner._camera_latest_sensor = SimpleNamespace(gravity_up_body=(0., 1., 0.))
    owner._track_odometer_m = obs.station_m
    state = owner._camera_lane_snapshot['state']
    state['course_heading_world_right_rad'] = state['body_heading_world_right_rad'] + state['course_heading_reference_right_rad'] - state['body_heading_reference_right_rad']
    owner.bridge = SimpleNamespace(require_new_camera_prefetch_frames=False)
    owner._camera_lane_snapshot.pop('privileged_lateral_feedback_used', None)
    owner._camera_lane_control_view(raw)
    path = asdict(owner._lane_change_path)
    admitted, decision = step(rt, owner, raw, obs)
    assert admitted.cancellation is not None
    record = json.loads(json.dumps(route.last_intent['return_experiment']))
    # This is the actual later command-trace producer, whose explicit flag
    # exposed the native mismatch. It must describe the same current source.
    camera = owner._camera_lane_trace_context('camera', raw)['feedback']
    result = replay_current_request(route.config, raw, camera, path, record)
    assert result['source_verified'] is True
    assert result['physical_return_verified'] is False
