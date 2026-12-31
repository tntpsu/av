"""Batch the same causal HTTP samples; never cache driving authority."""
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import MagicMock
from urllib.parse import urlencode

import numpy as np
import pytest
import bridge.server as server
from av_stack.orchestrator import AVStack
from bridge.client import UnityBridgeClient
from data.native_observations import HISTORY_KEY
from tests.test_camera_feedback_writers import drive_camera
from tests.test_fresh_camera_prefetch import asgi_get
from tests.test_native_observation_capture import client
from tests.test_own_sensor_catchup import own
from tests.test_physics_clock import snapshot


def owner():
    value=AVStack.__new__(AVStack)
    value.config={'trajectory':{'lane_reference_source':'camera_lane_map_context'}}
    value._camera_lane_estimator_instance=SimpleNamespace(sensors=[SimpleNamespace(time_s=10.)])
    value.bridge=MagicMock()
    return value


@pytest.mark.parametrize('parallel',[True,False])
def test_initial_fetch_requests_and_reuses_exact_early_history(parallel):
    value=owner();value._parallel_vehicle_state_fetch=parallel
    raw=dict(own(10.14),_camera_own_sensor_history=[own(10.+.02*i) for i in range(1,8)])
    value.bridge.get_latest_camera_and_vehicle_parallel.return_value=('image',raw,1.,2.)
    value.bridge.get_latest_vehicle_state.return_value=raw
    value._camera_lane_estimator=lambda:value._camera_lane_estimator_instance
    value._camera_lane_admit_own_history=MagicMock(return_value=6)
    result=value._fetch_legacy_ingest_inputs(include_vehicle=True)
    assert result[1] is raw
    called=value.bridge.get_latest_camera_and_vehicle_parallel if parallel else value.bridge.get_latest_vehicle_state
    assert called.call_args.kwargs=={'own_history_after_physics_s':10.}
    value.bridge.get_latest_vehicle_state.reset_mock()
    assert value._camera_lane_recover_pre_frame_history(raw)==6
    value.bridge.get_latest_vehicle_state.assert_not_called()
    value._camera_lane_admit_own_history.assert_called_once_with(raw,after_physics_s=10.,through_physics_s=10.14,include_endpoint=False)
    assert value._camera_early_history_receipt is None


@pytest.mark.parametrize('fault',['unbound','different_body','clock_changed','frame_changed','late_cursor','missing_history','bad_history','reuse'])
def test_unbound_or_changed_receipt_keeps_original_fetch_fallback(fault):
    value=owner();raw=dict(own(10.14),_camera_own_sensor_history=[])
    value._camera_lane_estimator=lambda:value._camera_lane_estimator_instance
    value._camera_lane_admit_own_history=MagicMock(return_value=6)
    value._bind_camera_early_history(raw,{'own_history_after_physics_s':10.})
    if fault=='unbound':value._camera_early_history_receipt=None
    if fault=='different_body':raw=deepcopy(raw)
    if fault=='clock_changed':
        raw['physicsClockJson']=snapshot('vehicle',-1,raw['unityFrameCount'],10.16,simulation_time_s=10.173)
    if fault=='frame_changed':
        raw['unityFrameCount']+=1
        raw['physicsClockJson']=snapshot('vehicle',-1,raw['unityFrameCount'],10.14,simulation_time_s=10.153)
    if fault=='late_cursor':value._camera_early_history_receipt=(raw,10.02,raw['physicsClockJson'],raw['unityFrameCount'])
    if fault=='missing_history':del raw['_camera_own_sensor_history']
    if fault=='bad_history':raw['_camera_own_sensor_history']=None
    if fault=='reuse':assert value._camera_lane_recover_pre_frame_history(raw)==6
    fallback=dict(own(10.18),_camera_own_sensor_history=[])
    value.bridge.get_latest_vehicle_state.return_value=fallback
    assert value._camera_lane_recover_pre_frame_history(raw)==6
    value.bridge.get_latest_vehicle_state.assert_called_once_with(own_history_after_physics_s=10.)
    assert value._camera_lane_admit_own_history.call_args.args==(fallback,)


@pytest.mark.parametrize('mode',['rollback','first_datum'])
def test_default_and_initialization_do_not_opt_in_or_create_an_observer(mode):
    value=owner();value._parallel_vehicle_state_fetch=True
    if mode=='rollback':value.config['trajectory']['lane_reference_source']='lane_model'
    else:value._camera_lane_estimator_instance.sensors=[]
    raw=own(10.14);value.bridge.get_latest_camera_and_vehicle_parallel.return_value=('image',raw,1.,2.)
    value._fetch_legacy_ingest_inputs()
    value.bridge.get_latest_camera_and_vehicle_parallel.assert_called_once_with()
    assert value._camera_early_history_receipt is None


def test_real_camera_command_is_identical_with_one_fewer_http_request():
    baseline,_=drive_camera();batched,_=drive_camera()
    history=[own(10.+i*.02) for i in range(1,10)]
    template=deepcopy(baseline._test_recorded_vehicle)
    early=dict(template,**own(10.14))
    late=dict(template,**own(10.18),_camera_own_sensor_history=history)
    new_early=dict(deepcopy(early),_camera_own_sensor_history=deepcopy(history[:7]))
    batched._bind_camera_early_history(new_early,{'own_history_after_physics_s':10.})
    for value,raw in [(baseline,early),(batched,new_early)]:
        value.bridge.get_latest_vehicle_state.reset_mock()
        value.bridge.get_latest_vehicle_state.return_value=deepcopy(late)
        fid=22;frame=1000+round(10.14*50)
        meta=dict(source_frame_id=fid,unity_frame_count=frame,capture_clock_json=snapshot('camera',fid,frame,10.14,simulation_time_s=10.153))
        value._process_frame(np.zeros((480,640,3),np.uint8),10.153,raw,camera_frame_id=fid,camera_frame_meta=meta)
    assert baseline.bridge.get_latest_vehicle_state.call_count==2
    assert batched.bridge.get_latest_vehicle_state.call_count==1
    before=baseline.bridge.set_control_command.call_args.kwargs
    after=batched.bridge.set_control_command.call_args.kwargs
    assert before==after
    assert before['trace_context']['feedback_source']=='camera_lane_map_context'
    assert baseline._camera_lane_snapshot==batched._camera_lane_snapshot


def test_actual_asgi_vehicle_receipt_keeps_native_recording_and_history_in_parallel(monkeypatch):
    queue=deque([own(10.+i*.02) for i in range(8)],maxlen=600)
    monkeypatch.setattr(server,'vehicle_state_queue',queue)
    monkeypatch.setattr(server,'latest_vehicle_state',queue[-1])
    bridge,_=client([]);recorded=[];queries=[]
    def get(url,**kwargs):
        queries.append(kwargs.get('params',{}))
        response=asyncio.run(asgi_get('/api/vehicle/state/latest',urlencode(kwargs.get('params',{})).encode()))
        assert response.status_code==200
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:json.loads(response.content))
    bridge._vehicle_parallel_session=SimpleNamespace(get=get)
    bridge.get_latest_camera_frame_with_metadata=lambda camera_id='front_center':('pixels',10.14,1,{})
    bridge.set_native_observation_sink(lambda raw:recorded.append(deepcopy(raw)))
    with ThreadPoolExecutor(max_workers=1) as pool:
        bridge._parallel_executor=pool
        result=bridge.get_latest_camera_and_vehicle_parallel(own_history_after_physics_s=10.,include_response_history=True)
    assert queries==[dict(own_history_after_physics_s=10.,include_response_history=True,native_observation_history=True)]
    raw=result[1]
    assert len(recorded)==1 and HISTORY_KEY in recorded[0] and HISTORY_KEY not in raw
    # Response capture preserves duplicate-body receipts for contradiction checks.
    assert len(raw['_camera_own_sensor_history'])==8
    assert raw['_camera_own_sensor_history'][-2]==raw['_camera_own_sensor_history'][-1]
    assert len(queue)==8 and server.latest_vehicle_state is queue[-1]
    assert raw['physicsClockJson']==queue[-1]['physicsClockJson']


def test_parallel_legacy_signature_and_invalid_history_do_not_launch_work():
    bridge=UnityBridgeClient.__new__(UnityBridgeClient)
    bridge._vehicle_parallel_session=object();bridge._sync_get_latest_vehicle_state=MagicMock(return_value={'speed':1.})
    bridge.get_latest_camera_frame_with_metadata=lambda camera_id='front_center':('pixels',1.,1,{})
    with ThreadPoolExecutor(max_workers=1) as pool:
        bridge._parallel_executor=pool
        bridge.get_latest_camera_and_vehicle_parallel()
        bridge._sync_get_latest_vehicle_state.assert_called_once_with(bridge._vehicle_parallel_session)
        bridge._sync_get_latest_vehicle_state.reset_mock()
        with pytest.raises(ValueError):bridge.get_latest_camera_and_vehicle_parallel(include_response_history=True)
        bridge._sync_get_latest_vehicle_state.assert_not_called()


def test_active_response_observer_keeps_explicit_response_history_request():
    from av_stack.response_prediction import ResponseCoordinationRuntime
    value=owner()
    value._exit_route_runtime=SimpleNamespace(coordination_runtime=ResponseCoordinationRuntime.__new__(ResponseCoordinationRuntime))
    assert value._camera_early_history_options()==dict(own_history_after_physics_s=10.,include_response_history=True)
    value._parallel_vehicle_state_fetch=True
    raw=dict(own(10.14),_camera_own_sensor_history=[])
    value.bridge.get_latest_camera_and_vehicle_parallel.return_value=('image',raw,1.,2.)
    value._fetch_legacy_ingest_inputs()
    value.bridge.get_latest_camera_and_vehicle_parallel.assert_called_once_with(own_history_after_physics_s=10.,include_response_history=True)


def test_first_datum_discards_any_old_binding_without_admitting_or_fetching():
    value=owner();value._camera_lane_estimator_instance.sensors=[]
    value._camera_lane_estimator=lambda:value._camera_lane_estimator_instance
    value._camera_lane_admit_own_history=MagicMock()
    raw=dict(own(10.14),_camera_own_sensor_history=[own(10.12)])
    value._bind_camera_early_history(raw,dict(own_history_after_physics_s=0.))
    assert value._camera_lane_recover_pre_frame_history(raw)==0
    assert value._camera_early_history_receipt is None
    value.bridge.get_latest_vehicle_state.assert_not_called()
    value._camera_lane_admit_own_history.assert_not_called()


def test_interframe_takes_current_advancing_response_only_once():
    stack = owner()
    raw = dict(own(10.04), _camera_own_sensor_history=[own(10.02)])
    stack._bind_camera_early_history(raw, dict(own_history_after_physics_s=10.))
    assert stack._interframe_camera_state(raw, 10.) is raw
    stack.bridge.get_latest_vehicle_state.assert_not_called()
    later = own(10.06)
    stack.bridge.get_latest_vehicle_state.return_value = later
    assert stack._interframe_camera_state(raw, 10.) is later
    stack.bridge.get_latest_vehicle_state.assert_called_once_with(own_history_after_physics_s=10.)


@pytest.mark.parametrize('fault', ['cursor', 'repeated', 'older', 'frame', 'clock',
                                   'bad_clock', 'other_body', 'missing', 'history', 'unsupported'])
def test_bad_interframe_receipt_uses_normal_refresh(fault):
    stack = owner()
    t = {'older': 9.98, 'repeated': 10.}.get(fault, 10.04)
    raw = dict(own(t), _camera_own_sensor_history=[own(10.02)])
    if fault == 'bad_clock':
        raw['physicsClockJson'] = '{}'
    if fault == 'unsupported':
        raw['physicsClockJson'] = snapshot('vehicle', -1, raw['unityFrameCount'], t,
                                            pose_clock_supported=False)
    stack._bind_camera_early_history(raw, dict(own_history_after_physics_s=10.))
    if fault == 'clock':
        raw['physicsClockJson'] = own(10.06)['physicsClockJson']
    if fault == 'frame':
        raw['unityFrameCount'] += 1
    if fault == 'other_body':
        raw = deepcopy(raw)
    if fault == 'history':
        raw.pop('_camera_own_sensor_history')
    if fault == 'missing':
        raw = None
    since = 10.02 if fault == 'cursor' else 10.
    stack.bridge.get_latest_vehicle_state.return_value = None
    assert stack._interframe_camera_state(raw, since) is None
    stack.bridge.get_latest_vehicle_state.assert_called_once_with(own_history_after_physics_s=since)
    assert stack._camera_early_history_receipt is None


def test_interframe_handoff_keeps_steering_braking_and_camera_deadline():
    from tests.test_camera_feedback_writers import interframe, stack_fixture

    _, reference = interframe()
    stack, _ = drive_camera('lmpc')
    _, raw, _ = stack_fixture()
    raw.update(unityFrameCount=304, unityTime=10.053, _camera_own_sensor_history=[],
               physicsClockJson=snapshot('vehicle', -1, 304, 10.04, simulation_time_s=10.053),
               position=dict(x=3.63, y=.797, z=20.8), gtStationM=20.8)
    stack.bridge.get_latest_vehicle_state.reset_mock()
    stack._bind_camera_early_history(raw, dict(own_history_after_physics_s=10.))
    stack._run_interframe_update(early_state=raw)
    stack.bridge.get_latest_vehicle_state.assert_not_called()
    assert stack.bridge.set_control_command.call_count == 2
    actual = stack.bridge.set_control_command.call_args.kwargs
    for key in ('steering', 'throttle', 'brake', 'feedback_deadline_physics_s'):
        assert actual[key] == pytest.approx(reference[key], abs=1e-10)
    for key in ('writer', 'feedback_source', 'camera', 'vehicle'):
        assert actual['trace_context'][key] == reference['trace_context'][key]


def test_interframe_cannot_replace_original_command_on_identical_camera_body():
    from tests.test_camera_feedback_writers import stack_fixture

    stack, original = drive_camera('lmpc')
    _, raw, _ = stack_fixture()
    stack.bridge.get_latest_vehicle_state.return_value = raw
    assert stack._last_full_frame_context['camera_vehicle_clock'] == raw['physicsClockJson']
    stack._run_interframe_update()
    assert stack.bridge.set_control_command.call_count == 1
    assert stack.bridge.set_control_command.call_args.kwargs is original
    assert stack._interframe_count_since_camera == 0
    raw.update(unityFrameCount=304, unityTime=10.053,
               physicsClockJson=snapshot('vehicle', -1, 304, 10.04, simulation_time_s=10.053),
               position=dict(x=3.63, y=.797, z=20.8), gtStationM=20.8)
    stack._run_interframe_update()
    assert stack.bridge.set_control_command.call_count == 2
    new = stack.bridge.set_control_command.call_args.kwargs
    assert new['trace_context']['writer'] == 'interframe'
    assert new['feedback_deadline_physics_s'] == original['feedback_deadline_physics_s']
