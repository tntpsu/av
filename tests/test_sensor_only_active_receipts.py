"""Sensor-only timer fan-out cannot supply camera or maneuver authority."""
from collections import deque
from copy import deepcopy
from dataclasses import asdict,replace
import json,math
from unittest.mock import Mock

import pytest
from av_stack.response_capture import observe
from behavior.response_hypotheses import ResponseHistory
from behavior.response_observation import decode_observation
from perception.junction_state import StationObservation
from perception.lane_inputs import sensor_from_bridge
from tests.test_preparation_experiment import registered,prepared_scene
from tests.test_response_history_capture import native,camera,seed,Estimator
from tests.test_active_response_continuation import scalar,cancelled,full


def bind(route,t,packet=None,station=None):
    est=route.estimator;p=native(t) if packet is None else packet
    s=scalar(t,route)
    station=station or StationObservation(t,p['unityFrameCount'],s.source_road_id,
        s.station_m,s.sigma_m,s.source,s.uncertainty_model)
    own=sensor_from_bridge(p,s.station_m,s.source_road_id)
    est.inner.sensors=deque([(own,station)],maxlen=512)
    if est.inner.observer is None:est.inner.observer=object()
    return p,est


@pytest.mark.parametrize('age',[0.,2.,15.])
def test_sensor_only_active_receipts_skip_lateral_queries_and_match_all_original_timers(registered,age):
    route,_,_=registered;rt=seed(route);ref=ResponseHistory(rt.domain)
    for t in (9.9,10.):ref.update(full(t))
    original=route.estimator.inner.observer
    query=Mock(side_effect=AssertionError('No lateral snapshot for unchanged sensor-only timers'))
    route.estimator.snapshot=query
    for i in range(1,round((age+.4)/.02)+1):
        t=10.+i*.02;p,est=bind(route,t)
        if original is None:original=est.inner.observer
        assert observe(route,p,est,t,sensor_only=True)
        ref.update(full(t))
        assert {m:asdict(s) for m,s in rt.response_history.responses.items()}=={m:asdict(s) for m,s in ref.responses.items()}
    query.assert_not_called();assert est.inner.observer is original
    assert rt.history_capture['sensor_only_active_receipts']==round((age+.4)/.02)
    with pytest.raises(ValueError,match='fresh qualified camera'):rt.response_history.freeze()
    assert route.yield_runtime.current_observation is None and rt.qualification is None
    assert route.yield_runtime.planner.last_time is None
    assert rt.observe_source(p,camera(t),lane_count=3)
    assert rt.response_history.freeze()==ref.freeze()


def test_real_image_callback_still_requires_the_current_full_camera_snapshot(registered):
    route,_,_=registered;rt=seed(route);t=10.04;p,est=bind(route,t)
    est.snapshot=Mock(return_value=camera(t))
    assert observe(route,p,est,t,sensor_only=True)
    est.snapshot.assert_not_called()
    with pytest.raises(ValueError,match='fresh qualified camera'):rt.response_history.freeze()
    assert observe(route,p,est,t)
    est.snapshot.assert_called_once_with(t)
    assert rt.response_history.freeze()
    p,est=bind(route,10.08);bad=camera(10.08);bad['physical_lane_index']=99
    assert not observe(route,p,est,10.08,snapshot=bad,sensor_only=True)


@pytest.mark.parametrize('fault',['initial','inactive','release_pending','missing_branch','new_event','new_session','cancelled'])
def test_initial_or_changed_episode_uses_original_camera_path_without_invented_activation(registered,fault):
    route,_,_=registered;rt=route.coordination_runtime
    if fault!='initial':seed(route)
    if fault=='inactive':rt.response_history.active_target=-1
    if fault=='release_pending':next(iter(rt.response_history.responses.values())).release_requested=True
    if fault=='missing_branch':rt.response_history.responses.pop(next(iter(rt.response_history.responses)))
    t=10.04;p=native(t)
    if fault in ('new_event','new_session'):
        indication=json.loads(p['egoAppliedIndicationJson'])
        if fault=='new_event':indication['last_event_seq']=2
        else:indication['trace_session']='foreign'
        p['egoAppliedIndicationJson']=json.dumps(indication)
    if fault=='cancelled':p=cancelled(t,10.02)
    p,est=bind(route,t,p)
    est.snapshot=Mock(return_value=camera(t))
    observe(route,p,est,t,sensor_only=True)
    est.snapshot.assert_called_once_with(t)
    assert rt.history_capture.get('sensor_only_active_receipts',0)==0
    if fault=='initial':assert rt.response_history.last is None


@pytest.mark.parametrize('fault',['future','wrong_frame','wrong_road','wrong_sigma','missing_station','missing_actors','private_only','real_gap','contradiction'])
def test_scalar_optimization_keeps_source_fallback_and_hard_continuity_rejections(registered,fault):
    route,_,_=registered;rt=seed(route)
    t=10.22 if fault=='real_gap' else 10.04;p,est=bind(route,t)
    sample,station=est.inner.sensors[-1]
    if fault=='future':station=replace(station,time_s=t+.02)
    if fault=='wrong_frame':station=replace(station,frame_id=station.frame_id+1)
    if fault=='wrong_road':station=replace(station,source_road_id='foreign')
    if fault=='wrong_sigma':station=replace(station,sigma_m=.1)
    if fault=='missing_station':station=None
    if fault in ('missing_actors','private_only'):p.pop('trafficActorSpeedMps')
    if fault=='private_only':p['trafficActorDesiredSpeedMps']=[9.]*3
    if fault=='contradiction':
        assert observe(route,p,est,t,sensor_only=True)
        p=deepcopy(p);p['trafficActorSpeedMps'][1]=8.
    est.inner.sensors=deque([(sample,station)],maxlen=512)
    est.snapshot=Mock(return_value=camera(t))
    result=observe(route,p,est,t,sensor_only=True)
    est.snapshot.assert_called_once_with(t)
    if fault in ('missing_actors','private_only','real_gap','contradiction'):assert not result
    if fault in ('real_gap','contradiction'):
        assert rt.response_history.unavailable_reason
        with pytest.raises(ValueError):rt.response_history.freeze()


def test_legacy_estimator_and_uninitialized_joint_never_take_the_scalar_optimization(registered):
    route,_,_=registered;rt=seed(route);est=Estimator()
    assert observe(route,native(10.04),est,10.04,sensor_only=True)
    assert est.captures==[(10.04,9.99)]
    joint=route.estimator;joint.inner.observer=None;joint.snapshot=Mock()
    assert not observe(route,native(10.08),joint,10.08,sensor_only=True)
    joint.snapshot.assert_not_called()
