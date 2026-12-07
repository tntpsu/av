"""Actual buffered samples restore continuity; missing samples still fail closed."""
import asyncio,json
from collections import deque
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock
import numpy as np,pytest
import bridge.server as srv
from bridge.client import UnityBridgeClient
from physics_clock_contract import parse_physics_clock
from tests.test_fresh_camera_prefetch import asgi_get
from tests.test_physics_clock import snapshot
from tests.test_camera_feedback_writers import drive_camera


def own(t):
    frame=1000+round(t*50)
    return dict(unityFrameCount=frame,unityTime=t+.013,physicsClockJson=snapshot('vehicle',-1,frame,t,simulation_time_s=t+.013),
        position=dict(x=3.63,y=.797,z=20.4+(t-10.)*10),rotation=dict(x=0.,y=0.,z=0.,w=1.),
        angularVelocity=dict(x=0.,y=0.,z=0.),speed=10.,wheelSteerAngleActual=0.)


def test_history_response_is_opt_in_bounded_causal_whitelisted_and_nonconsuming(monkeypatch):
    samples=[own(t) for t in [10.,10.02,10.04,10.04,10.06,10.08]]
    for row in samples:row.update(roadFrameLateralOffset=999.,headingDeltaDeg=90.,velocity={'x':999.})
    latest=deepcopy(samples[-2]);queue=deque(samples,maxlen=600)
    monkeypatch.setattr(srv,'vehicle_state_queue',queue);monkeypatch.setattr(srv,'latest_vehicle_state',latest)
    async def run():
        legacy=await asgi_get('/api/vehicle/state/latest');assert json.loads(legacy.content)==latest
        response=await asgi_get('/api/vehicle/state/latest',b'own_history_after_physics_s=10')
        assert response.status_code==200
        payload=json.loads(response.content);history=payload.pop('_camera_own_sensor_history');assert payload==latest
        epochs=[parse_physics_clock(s['physicsClockJson'],expected_kind='vehicle').clock.physics_time_s for s in history]
        assert epochs==pytest.approx([10.02,10.04,10.06])
        allowed={'unityFrameCount','unityTime','physicsClockJson','position','rotation','angularVelocity','speed','wheelSteerAngleActual'}
        assert all(set(row)==allowed for row in history)
        assert list(queue)==samples and '_camera_own_sensor_history' not in latest
        for query in [b'own_history_after_physics_s=-1',b'own_history_after_physics_s=nan']:
            assert (await asgi_get('/api/vehicle/state/latest',query)).status_code==400
    asyncio.run(run())


def test_client_keeps_legacy_request_and_only_opts_into_history_with_cursor():
    client=UnityBridgeClient.__new__(UnityBridgeClient);client.base_url='http://test';response=MagicMock();response.json.return_value={'speed':10.}
    client.session=SimpleNamespace(get=MagicMock(return_value=response))
    assert client.get_latest_vehicle_state()=={'speed':10.}
    assert client.session.get.call_args.kwargs=={'timeout':.5}
    client.get_latest_vehicle_state(own_history_after_physics_s=10.2)
    assert client.session.get.call_args.kwargs=={'timeout':.5,'params':{'own_history_after_physics_s':10.2}}


def frame(owner,early,latest,capture,fid):
    raw=dict(own(early),groundTruthLaneCount=3,groundTruthLaneWidthM=3.6,groundTruthEgoLaneIndex=2,
        cameraHorizontalFOV=58.7155,cameraFieldOfView=45.,maxSteerAtSpeedDeg=25.,speedLimit=30.)
    # Match fixture camera calibration rather than use arbitrary FOV constants.
    from tests.test_lane_association import CAL
    raw.update(cameraHorizontalFOV=CAL.horizontal_fov_deg,cameraFieldOfView=CAL.vertical_fov_deg)
    newest=dict(raw,**own(latest));times=np.arange(early+.02,latest+.001,.02)
    newest['_camera_own_sensor_history']=[own(float(t)) for t in times]
    owner.bridge.get_latest_vehicle_state.return_value=newest
    camframe=1000+round(capture*50)
    meta=dict(source_frame_id=fid,unity_frame_count=camframe,capture_clock_json=snapshot('camera',fid,camframe,capture,simulation_time_s=capture+.013))
    owner._process_frame(np.zeros((480,640,3),np.uint8),early+.013,raw,camera_frame_id=fid,camera_frame_meta=meta)
    return owner.bridge.set_control_command.call_args.kwargs


def test_real_camera_writer_stops_on_old_image_then_recovers_with_buffered_native_history():
    owner,_=drive_camera()
    stopped=frame(owner,10.04,10.34,10.08,22)
    assert stopped['throttle']==0. and stopped['brake']>=.5
    assert stopped['trace_context']['feedback_source']=='camera_lane_unavailable'
    assert stopped['feedback_deadline_physics_s']==pytest.approx(10.34)
    assert stopped['trace_context']['feedback']['feedback_deadline_physics_s']==pytest.approx(10.34)
    assert owner._camera_lane_snapshot['state'] is None # .26s-old image never earns fresh authority.
    recovered=frame(owner,10.36,10.40,10.36,23)
    assert recovered['trace_context']['feedback_source']=='camera_lane_map_context'
    assert owner._camera_lane_snapshot['local_candidate_eligible']
    assert owner._camera_lane_snapshot['state']['observation_frame_id']==23
    assert recovered['trace_context']['feedback']['privileged_lateral_feedback_used'] is False
    assert max(b.time_s-a.time_s for a,b in zip(owner._camera_lane_estimator_instance.sensors,list(owner._camera_lane_estimator_instance.sensors)[1:]))<=.10+1e-9


def test_true_missing_native_history_stays_unavailable_instead_of_inventing_samples():
    owner,_=drive_camera();raw=dict(own(10.34),cameraHorizontalFOV=58.,cameraFieldOfView=45.)
    owner._camera_lane_ingest(raw)
    estimator=owner._camera_lane_estimator_instance
    from tests.test_lane_association import evidence,CAL
    assert not estimator.observe(evidence(3.63,0.,(2,3),time=10.34,fid=22,station=23.8),CAL)
    assert estimator.last_image_reason=='Association requires continuous causal own-sensor history'
    assert estimator.snapshot()['state'] is None


def test_interframe_unavailable_stop_keeps_the_native_deadline_contract():
    owner,_=drive_camera()
    owner.bridge.get_latest_vehicle_state.return_value=own(10.32)
    owner._run_interframe_update()
    command=owner.bridge.set_control_command.call_args.kwargs
    assert owner.bridge.set_control_command.call_count==2
    assert command['throttle']==0. and command['brake']>=.5
    assert command['trace_context']['feedback_source']=='camera_lane_unavailable'
    assert command['feedback_deadline_physics_s']==pytest.approx(10.32)
    assert command['trace_context']['feedback']['feedback_deadline_physics_s']==pytest.approx(10.32)
