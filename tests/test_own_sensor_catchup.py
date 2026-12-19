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
from tests.test_junction_estimator import rig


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


def frame(owner,early,latest,capture,fid,history=None):
    raw=dict(own(early),groundTruthLaneCount=3,groundTruthLaneWidthM=3.6,groundTruthEgoLaneIndex=2,
        cameraHorizontalFOV=58.7155,cameraFieldOfView=45.,maxSteerAtSpeedDeg=25.,speedLimit=30.)
    # Match fixture camera calibration rather than use arbitrary FOV constants.
    from tests.test_lane_association import CAL
    raw.update(cameraHorizontalFOV=CAL.horizontal_fov_deg,cameraFieldOfView=CAL.vertical_fov_deg)
    newest=dict(raw,**own(latest));times=np.arange(early+.02,latest+.001,.02)
    newest['_camera_own_sensor_history']=[own(float(t)) for t in times] if history is None else history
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


def test_pre_frame_native_history_is_consumed_before_the_current_early_sample():
    owner,_=drive_camera()
    owner.bridge.get_latest_vehicle_state.reset_mock()
    history=[own(t) for t in [10.02,10.04,10.06,10.08,10.10,10.12,10.14]]
    command=frame(owner,10.14,10.14,10.12,22,history=history)
    assert command['trace_context']['feedback_source']=='camera_lane_map_context'
    assert owner._camera_lane_snapshot['local_candidate_eligible']
    assert owner._camera_lane_snapshot['pre_frame_own_history_samples_admitted']==6
    assert owner.bridge.get_latest_vehicle_state.call_args_list[0].kwargs['own_history_after_physics_s']==pytest.approx(10.)
    sensors=list(owner._camera_lane_estimator_instance.sensors)
    assert max(b.time_s-a.time_s for a,b in zip(sensors,sensors[1:]))<=.10+1e-9


def test_interframe_writer_uses_buffered_motion_without_fabricating_a_new_image():
    owner,_=drive_camera()
    owner.bridge.get_latest_vehicle_state.reset_mock()
    latest=own(10.14)
    latest['_camera_own_sensor_history']=[own(t) for t in [10.02,10.04,10.06,10.08,10.10,10.12,10.14]]
    owner.bridge.get_latest_vehicle_state.return_value=latest
    owner._run_interframe_update()
    command=owner.bridge.set_control_command.call_args.kwargs
    assert command['trace_context']['feedback_source']=='camera_lane_map_context'
    assert command['trace_context']['feedback']['state']['observation_frame_id']==21
    assert command['trace_context']['feedback']['state']['time_s']==pytest.approx(10.14)
    assert owner.bridge.get_latest_vehicle_state.call_args.kwargs['own_history_after_physics_s']==pytest.approx(10.)


def test_braking_junction_localization_accepts_buffered_native_history(rig):
    """The observed 140 ms braking gap must retain its intermediate own samples."""
    from av_stack.orchestrator import AVStack
    from perception.junction_feedback import JunctionFeedback
    from perception.lane_estimator import ImageNoise

    base=4.
    def raw(t,station,speed):
        point=rig[0].curves['main'].world_point(station,3.6)
        return dict(own(t),speed=speed,position=dict(x=float(point[0]),y=float(point[1]),z=float(point[2])))

    def seeded():
        original=rig[3]
        feedback=JunctionFeedback(rig[1],'main',2,original.joint_settings,original.settings,ImageNoise(),
            localization_sigma_m=.001,delivery_horizon_s=.2,delivery_uncertainty_m=.0353)
        feedback.add_raw(raw(0.,850.,0.))
        feedback.inner.snapshot(0.) # registered stationary initialization
        for i in range(1,201):
            t=i/50
            feedback.add_raw(raw(t,850.+.75*t*t,1.5*t))
        posterior,_=feedback.inner._at(base)
        assert posterior.last_station_accepted
        feedback.inner.observer=posterior
        feedback.inner._prediction_cache.clear()
        return feedback

    station=850.+.75*base*base
    history=[raw(base+dt,station+6*dt-1.25*dt*dt,6.-2.5*dt)
             for dt in [.02,.04,.06,.08,.10,.12,.14]]
    latest=dict(history[-1],_camera_own_sensor_history=history)
    without=seeded()
    without.add_raw(latest)
    rejected=without.inner.snapshot(base+.14)
    assert not rejected['last_localization_accepted']
    assert rejected['localization_innovation_squared']>without.settings.innovation_squared_limit

    feedback=seeded()
    owner=SimpleNamespace(_camera_lane_estimator=lambda:feedback,_track_odometer_m=station,
                          _update_track_odometer=lambda raw:None,_exit_route_runtime=object(),
                          bridge=SimpleNamespace(get_latest_vehicle_state=MagicMock(return_value=latest)))
    owner._camera_lane_admit_own_history=lambda response,**kwargs:AVStack._camera_lane_admit_own_history(owner,response,**kwargs)
    assert AVStack._camera_lane_recover_pre_frame_history(owner,latest)==6
    feedback.add_raw(latest)
    accepted=feedback.inner.snapshot(base+.14)
    assert accepted['last_localization_accepted']
    assert accepted['localization_age_s']==pytest.approx(0.)
    assert accepted['localization_innovation_squared']<feedback.settings.innovation_squared_limit
    assert abs(accepted['mean'][0]-(station+6*.14-1.25*.14**2))<.003


def test_pre_frame_history_is_sorted_deduplicated_and_clipped_to_its_response():
    owner,_=drive_camera()
    future=own(10.12)
    invalid=dict(own(10.08),unityFrameCount=999999)
    response=dict(own(10.10),_camera_own_sensor_history=[own(10.06),own(10.04),
        own(10.04),invalid,future,own(10.02),own(10.08),own(10.10)])
    count=owner._camera_lane_admit_own_history(response,after_physics_s=10.,through_physics_s=10.14,include_endpoint=False)
    assert count==5
    sensors=[s for s in owner._camera_lane_estimator_instance.sensors if s.time_s>10.]
    assert [s.time_s for s in sensors]==[10.02,10.04,10.06,10.08,10.10]
    assert all(s.unity_frame_count!=999999 for s in sensors)


def test_pre_frame_history_cannot_advance_to_a_future_response_endpoint():
    owner,_=drive_camera()
    response=dict(own(10.20),_camera_own_sensor_history=[own(t) for t in [10.02,10.04,10.06,10.08,10.10,10.12,10.14,10.20]])
    owner.bridge.get_latest_vehicle_state.return_value=response
    assert owner._camera_lane_recover_pre_frame_history(own(10.14))==6
    assert owner._camera_lane_estimator_instance.sensors[-1].time_s==10.12


def test_invalid_own_history_is_rejected_before_odometer_mutation():
    owner,_=drive_camera()
    before=owner._track_odometer_m
    invalid=dict(own(10.02),speed=float('nan'))
    response=dict(own(10.04),_camera_own_sensor_history=[invalid])
    with pytest.raises(ValueError):
        owner._camera_lane_admit_own_history(response,after_physics_s=10.,through_physics_s=10.04)
    assert owner._track_odometer_m==before
    assert owner._camera_lane_estimator_instance.sensors[-1].time_s==pytest.approx(10.)


def test_buffer_unavailable_does_not_invent_a_continuous_history_or_fresh_image():
    owner,_=drive_camera()
    owner.bridge.get_latest_vehicle_state.side_effect=TimeoutError('unavailable')
    command=frame(owner,10.34,10.34,10.08,22)
    assert command['throttle']==0. and command['brake']>=.5
    assert command['trace_context']['feedback_source']=='camera_lane_unavailable'
    assert owner._camera_lane_snapshot['pre_frame_own_history_samples_admitted']==0
    assert owner._camera_lane_snapshot['state'] is None


def test_initialization_does_not_fetch_history_from_before_its_spawn():
    from av_stack.orchestrator import AVStack
    bridge=SimpleNamespace(get_latest_vehicle_state=MagicMock())
    owner=SimpleNamespace(_camera_lane_estimator=lambda:SimpleNamespace(sensors=[]),bridge=bridge)
    assert AVStack._camera_lane_recover_pre_frame_history(owner,own(10.))==0
    bridge.get_latest_vehicle_state.assert_not_called()
