"""Real buffered receipts close controller batching gaps without relaxing200ms."""
import asyncio,json,math
from collections import deque
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
import bridge.server as server
from bridge.client import UnityBridgeClient
from av_stack.orchestrator import AVStack
from av_stack.response_capture import request_options,observe
from behavior.response_hypotheses import ResponseHistory
from behavior.response_observation import decode_observation
from tests.test_own_sensor_catchup import own
from tests.test_fresh_camera_prefetch import asgi_get
from tests.test_physics_clock import snapshot
from tests.test_response_observation import transition
from tests.test_preparation_experiment import registered,prepared_scene

def native(t):
    p=own(t);frame=p['unityFrameCount'];active=t>=9.95
    p.update(trafficActorStationM=[400+9*(t-10),294+9*(t-10),230+9*(t-10)],
        trafficActorSpeedMps=[9.]*3,trafficActorReaction=[1.]*3)
    p['egoAppliedIndicationJson']=json.dumps(dict(schema='native_applied_indication_v1',physics_time_s=t,unity_frame_count=frame,
        target_lane=2 if active else -1,side=1 if active else 0,episode_start_physics_s=9.95 if active else -1,
        state_change_physics_s=9.95 if active else 0.,origin='accepted_command',accepted=True,source_fresh=True,
        trace_session='capture',trace_seq=frame,feedback_deadline_physics_s=t+.2,last_event_seq=1 if active else 0,dropped_before_seq=0,
        events=[dict(transition(1,9.95,2,deadline=10.15),unity_frame_count=1498)] if active else []))
    return p

def camera(t,capture=None):
    capture=t-.02 if capture is None else capture
    return dict(local_candidate_eligible=True,input_physics_time_s=t,observation_time_s=capture,
        feedback_deadline_physics_s=min(t+.2,capture+.2),physical_lane_index=1,
        mean=[300+9*(t-10),0.,0.,0.],covariance=[[.0001]])

def test_server_response_history_is_narrow_bounded_nonconsuming_and_keeps_conflicts(monkeypatch):
    a=native(10.04);bad=deepcopy(a);bad['trafficActorSpeedMps'][1]=8.
    latest=native(10.06);future=deepcopy(latest);future['unityFrameCount']+=1
    future['physicsClockJson']=snapshot('vehicle',-1,future['unityFrameCount'],10.06)
    rows=[native(10.),a,bad,latest,future,native(10.08)]
    for v in rows:v.update(trafficActorDesiredSpeedMps=[999.]*3,trafficDriverResponseObservationJson='private phase',future_profile='private')
    queue=deque(rows,maxlen=600);monkeypatch.setattr(server,'vehicle_state_queue',queue);monkeypatch.setattr(server,'latest_vehicle_state',latest)
    async def run():
        response=await asgi_get('/api/vehicle/state/latest',b'own_history_after_physics_s=10&include_response_history=true')
        assert response.status_code==200;history=json.loads(response.content)['_camera_own_sensor_history']
        assert [v['unityFrameCount'] for v in history]==[a['unityFrameCount'],a['unityFrameCount'],latest['unityFrameCount'],latest['unityFrameCount']]
        allowed={'unityFrameCount','unityTime','physicsClockJson','position','rotation','angularVelocity','speed','wheelSteerAngleActual',
            'trafficActorStationM','trafficActorSpeedMps','trafficActorReaction','egoAppliedIndicationJson'}
        assert all(set(v)==allowed for v in history)
        assert history[0]['trafficActorSpeedMps']!=history[1]['trafficActorSpeedMps']
        assert list(queue)==rows and '_camera_own_sensor_history' not in latest
        assert (await asgi_get('/api/vehicle/state/latest',b'include_response_history=true')).status_code==400
    asyncio.run(run())

def test_client_explicit_opt_in_and_legacy_request_stay_distinct():
    client=UnityBridgeClient.__new__(UnityBridgeClient);client.base_url='http://test'
    reply=MagicMock();reply.json.return_value={};client.session=SimpleNamespace(get=MagicMock(return_value=reply))
    client.get_latest_vehicle_state(own_history_after_physics_s=10.,include_response_history=True)
    assert client.session.get.call_args.kwargs['params']==dict(own_history_after_physics_s=10.,include_response_history=True)
    with pytest.raises(ValueError):client.get_latest_vehicle_state(include_response_history=True)
    with pytest.raises(ValueError):client.get_latest_vehicle_state(own_history_after_physics_s=10.,include_response_history=1)
    assert request_options(SimpleNamespace(),10.)==dict(own_history_after_physics_s=10.)

class Estimator:
    def __init__(self):
        self.inner=SimpleNamespace(observer=object());self.sensors=[SimpleNamespace(time_s=10.)]
        self.road_id='main';self.map=SimpleNamespace(lanes=3);self.captures=[]
    def add_raw(self,p):
        t=json.loads(p['physicsClockJson'])['physics_time_s'];s=SimpleNamespace(time_s=t,road_id='main')
        self.sensors.append(s);return True,s
    def snapshot(self,t):
        s=camera(t,9.99);s['local_candidate_eligible']=t<=s['feedback_deadline_physics_s']
        self.captures.append((t,s['observation_time_s']));return s

def seed(r):
    rt=r.coordination_runtime
    for t in (9.9,10.):assert rt.observe_source(native(t),camera(t),lane_count=3)
    return rt

def test_actual_own_history_adapter_closes_retained_220ms_gap_with_measured_rows(registered):
    r,_,_=registered;rt=seed(r);est=Estimator()
    o=SimpleNamespace(_exit_route_runtime=r,_camera_lane_estimator=lambda:est,_track_odometer_m=300.,_update_track_odometer=lambda p:None)
    assert request_options(o,10.)['include_response_history'] is True
    times=[10.04,10.08,10.12,10.16,10.22]
    response=dict(native(10.22),_camera_own_sensor_history=[native(t) for t in times])
    assert AVStack._camera_lane_admit_own_history(o,response,after_physics_s=10.,through_physics_s=10.22)==5
    assert rt.response_history.last.time_s==10.16 # expired old image at10.22 grants no history source
    assert all(capture<=t for t,capture in est.captures)
    assert rt.observe_source(native(10.22),camera(10.22,10.20),lane_count=3)
    expected=ResponseHistory(rt.domain)
    for t in (9.9,10.,10.04,10.08,10.12,10.16,10.22):
        expected.update(decode_observation(native(t),camera(t),actor_lanes=(1,2,1),lane_count=3))
    assert rt.response_history.freeze()==expected.freeze()
    assert rt.history_capture['unique_body_epochs']==7 and rt.response_history.unavailable_reason is None
    assert r.yield_runtime.current_observation is None and r.yield_runtime.planner.last_time is None
    assert not r.track['lane_change_permitted'] and rt.qualification is None

@pytest.mark.parametrize('fault',['no_rows','missing_actors','old_camera'])
def test_absent_or_unqualified_buffer_never_fabricates_a_continuous_history(registered,fault):
    r,_,_=registered;rt=seed(r);est=Estimator()
    if fault=='old_camera':est.snapshot=lambda t:camera(t,9.7)
    o=SimpleNamespace(_exit_route_runtime=r,_camera_lane_estimator=lambda:est,_track_odometer_m=300.,_update_track_odometer=lambda p:None)
    rows=[] if fault=='no_rows' else [native(t) for t in (10.04,10.08,10.12,10.16)]
    if fault=='missing_actors':
        for p in rows:p.pop('trafficActorSpeedMps')
    response=dict(native(10.22),_camera_own_sensor_history=rows)
    AVStack._camera_lane_admit_own_history(o,response,after_physics_s=10.,through_physics_s=10.22)
    assert not rt.observe_source(native(10.22),camera(10.22,10.20),lane_count=3)
    assert rt.response_history.unavailable_reason=='Response source history gap exceeded'
    with pytest.raises(ValueError):rt.response_history.freeze()

@pytest.mark.parametrize('fault',['future_image','expired','wrong_body','private_only','speed','physical'])
def test_passive_history_preserves_camera_epoch_domain_and_complete_current_data(registered,fault):
    r,_,_=registered;rt=seed(r);p=native(10.04);s=camera(10.04)
    if fault=='future_image':s['observation_time_s']=10.05
    elif fault=='expired':s['feedback_deadline_physics_s']=10.03
    elif fault=='wrong_body':s['input_physics_time_s']=10.02
    elif fault=='private_only':p.pop('trafficActorSpeedMps');p['trafficActorDesiredSpeedMps']=[9.]*3
    elif fault=='speed':p['speed']=math.nextafter(rt.domain.maximum_own_speed_mps,math.inf)
    else:s['physical_lane_index']=99
    assert not rt.observe_source(p,s,lane_count=3)
    assert rt.history_capture['last_error']

def test_duplicate_native_body_conflict_is_seen_by_response_observer(registered):
    r,_,_=registered;rt=seed(r);est=Estimator()
    o=SimpleNamespace(_exit_route_runtime=r,_camera_lane_estimator=lambda:est,_track_odometer_m=300.,_update_track_odometer=lambda p:None)
    a=native(10.04);b=deepcopy(a);b['trafficActorSpeedMps'][1]=8.
    AVStack._camera_lane_admit_own_history(o,dict(native(10.08),_camera_own_sensor_history=[a,b]),after_physics_s=10.,through_physics_s=10.08)
    assert rt.response_history.unavailable_reason=='Contradictory response state at one body epoch'

def test_passive_capture_cannot_initialize_or_reset_camera_state(registered):
    r,_,_=registered;rt=r.coordination_runtime;est=Estimator();est.inner.observer=None
    est.snapshot=MagicMock(side_effect=AssertionError('camera initialization forbidden'))
    assert not observe(r,native(10.),est,10.)
    est.snapshot.assert_not_called();assert rt.response_history.last is None

@pytest.mark.parametrize('connected',[False,True])
def test_same_measured_buffer_with_old_observer_wiring_control(registered,monkeypatch,connected):
    import av_stack.response_capture as capture
    r,_,_=registered;rt=seed(r);est=Estimator()
    o=SimpleNamespace(_exit_route_runtime=r,_camera_lane_estimator=lambda:est,_track_odometer_m=300.,_update_track_odometer=lambda p:None)
    response=dict(native(10.22),_camera_own_sensor_history=[native(t) for t in (10.04,10.08,10.12,10.16,10.22)])
    with monkeypatch.context() as patch:
        if not connected:patch.setattr(capture,'observe',lambda *a,**k:False)
        assert AVStack._camera_lane_admit_own_history(o,response,after_physics_s=10.,through_physics_s=10.22)==5
    accepted=rt.observe_source(native(10.22),camera(10.22,10.20),lane_count=3)
    assert accepted is connected
    if connected:assert rt.response_history.unavailable_reason is None
    else:assert rt.response_history.unavailable_reason=='Response source history gap exceeded'


def test_route_early_ingestion_captures_history_without_stepping_control_or_using_new_image(registered):
    r,_,_=registered;rt=seed(r);est=Estimator();r.estimator=est
    previous=dict(sentinel='current control camera view')
    o=SimpleNamespace(_camera_lane_snapshot=previous)
    assert r.ingest(o,native(10.04),sensor_only=True) is None
    assert rt.response_history.last.time_s==10.04
    assert est.captures==[(10.04,9.99)] and o._camera_lane_snapshot is previous
    assert r.yield_runtime.planner.last_time is None and r.yield_runtime.current_observation is None
