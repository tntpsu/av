"""Exact latched timers from real body receipts; never a replacement camera."""
from collections import deque
from copy import deepcopy
from dataclasses import asdict,replace
import json,math
from types import SimpleNamespace
import pytest

from av_stack.response_capture import observe
from behavior.response_hypotheses import ResponseHistory
from behavior.response_observation import (ActiveResponseContinuation,ScalarStationReceipt,
    decode_active_continuation,decode_observation)
from perception.junction_state import StationObservation
from perception.lane_inputs import sensor_from_bridge
from tests.test_preparation_experiment import registered,prepared_scene
from tests.test_response_history_capture import native,camera,seed


LANES=(1,2,1)


def scalar(t,route=None):
    p=native(t)
    return ScalarStationReceipt(t,p['unityFrameCount'],route.topology.root_road_id if route else 'main',
        300.+9*(t-10.),route.estimator.localization_sigma_m if route else .001,
        'assisted_gnss_map_station',route.estimator.inner.joint_settings.station_uncertainty_model if route else 'measured-test-source')


def full(t,physical=1):
    c=camera(t);c['physical_lane_index']=physical
    return decode_observation(native(t),c,actor_lanes=LANES,lane_count=3)


def history(domain):
    h=ResponseHistory(domain)
    for t in (9.9,10.):h.update(full(t))
    return h


@pytest.mark.parametrize('age',[0.,.2,1.,5.,15.,50.])
@pytest.mark.parametrize('physical',[1,2])
def test_each_mode_matches_original_observed_timers_exactly_and_rejoins_only_with_camera(registered,age,physical):
    route,_,_=registered;reference=history(route.coordination_runtime.domain);actual=history(reference.domain)
    for i in range(1,round(age/.02)+1):
        o=full(10.+i*.02);reference.update(o);actual.update(o)
    base=actual.last.time_s
    for dt in (.04,.08,.12,.16,.22,.30,.38):
        t=base+dt
        reference.update(full(t))
        receipt=decode_active_continuation(native(t),scalar(t),actor_lanes=LANES,lane_count=3)
        actual.continue_active(receipt)
        assert not hasattr(receipt,'physical_lane') and not hasattr(receipt,'local_candidate_eligible')
        assert {k:asdict(v) for k,v in actual.responses.items()}=={k:asdict(v) for k,v in reference.responses.items()}
        with pytest.raises(ValueError,match='fresh qualified camera'):actual.freeze()
    t=base+.4;reference.update(full(t,physical));actual.update(full(t,physical))
    assert actual.freeze()==reference.freeze()
    assert actual.last.physical_lane==physical and actual.unavailable_reason is None


def test_same_body_camera_rejoin_checks_native_contradictions_and_station_interval(registered):
    route,_,_=registered;h=history(route.coordination_runtime.domain)
    t=10.04;h.continue_active(decode_active_continuation(native(t),scalar(t),actor_lanes=LANES,lane_count=3))
    h.update(replace(full(t),own_station_m=full(t).own_station_m+.01))
    assert h.freeze() and h.last.physical_lane==1
    h.continue_active(decode_active_continuation(native(10.08),scalar(10.08),actor_lanes=LANES,lane_count=3))
    bad=replace(full(10.08),own_speed_mps=8.)
    with pytest.raises(ValueError,match='Contradictory'):h.update(bad)
    with pytest.raises(ValueError):h.freeze()


@pytest.mark.parametrize('fault',['real_gap','rewind','frame_rewind','step_changed','actor_registry','actor_lane',
    'own_speed','actor_speed','not_latched','release_pending','new_event','new_target','new_session',
    'missing_branch','mixed_role','wrong_bounds'])
def test_unsupported_history_never_recovers_or_invents_an_activation(registered,fault):
    route,_,_=registered;h=history(route.coordination_runtime.domain)
    t=10.22 if fault=='real_gap' else 10.04
    r=decode_active_continuation(native(t),scalar(t),actor_lanes=LANES,lane_count=3)
    if fault=='rewind':r=replace(r,time_s=9.98)
    if fault=='frame_rewind':r=replace(r,unity_frame=1)
    if fault=='step_changed':r=replace(r,fixed_dt_s=.04)
    if fault=='actor_registry':r=replace(r,actors=r.actors[:-1])
    if fault=='actor_lane':r=replace(r,actors=(replace(r.actors[0],lane=0),)+r.actors[1:])
    if fault=='own_speed':r=replace(r,own_speed_mps=math.nextafter(h.domain.maximum_own_speed_mps,math.inf))
    if fault=='actor_speed':r=replace(r,actors=(replace(r.actors[0],speed_mps=100.),)+r.actors[1:])
    if fault=='not_latched':next(iter(h.responses.values())).episode=False
    if fault=='release_pending':next(iter(h.responses.values())).release_requested=True
    if fault=='new_event':r=replace(r,indication=replace(r.indication,last_event_seq=2))
    if fault=='new_target':r=replace(r,indication=replace(r.indication,target_lane=0))
    if fault=='new_session':r=replace(r,indication=replace(r.indication,trace_session='other'))
    if fault=='missing_branch':h.responses.pop(next(iter(h.responses)))
    if fault=='mixed_role':next(iter(h.responses.values())).role *= -1
    if fault=='wrong_bounds':next(iter(h.responses.values())).bounds=replace(h.domain.bounds,range_m=h.domain.bounds.range_m+1)
    with pytest.raises(ValueError):h.continue_active(r)
    assert h.unavailable_reason
    with pytest.raises(ValueError):h.update(full(10.24))


@pytest.mark.parametrize('fault',['untyped','future_scalar','wrong_frame','sigma','source','road','missing_actors',
    'private_only','wrong_clock','bad_indication','probe','speed_bool'])
def test_decoder_requires_actual_complete_body_and_declared_scalar_source(fault):
    p=native(10.04);s=scalar(10.04)
    if fault=='untyped':s=asdict(s)
    if fault=='future_scalar':s=replace(s,time_s=10.06)
    if fault=='wrong_frame':s=replace(s,unity_frame=s.unity_frame+1)
    if fault=='sigma':s=replace(s,sigma_m=.1)
    if fault=='source':s=replace(s,source='native_lane_truth')
    if fault=='road':s=replace(s,source_road_id='')
    if fault=='missing_actors':p.pop('trafficActorSpeedMps')
    if fault=='private_only':p.pop('trafficActorSpeedMps');p['trafficActorDesiredSpeedMps']=[9.]*3
    if fault=='wrong_clock':p['physicsClockJson']='{}'
    if fault=='bad_indication':p['egoAppliedIndicationJson']='{}'
    if fault=='probe':
        q=json.loads(p['egoAppliedIndicationJson']);q['origin']='native_probe';p['egoAppliedIndicationJson']=json.dumps(q)
    if fault=='speed_bool':p['speed']=True
    with pytest.raises(ValueError):decode_active_continuation(p,s,actor_lanes=LANES,lane_count=3)


def test_native_private_preferences_phases_modes_and_future_schedules_are_ignored():
    p=native(10.04);s=scalar(10.04)
    before=decode_active_continuation(p,s,actor_lanes=LANES,lane_count=3)
    p.update(trafficActorDesiredSpeedMps=[999.]*3,trafficDriverResponseObservationJson='private phase',
        trafficDriverResponseAuditJson='private role',future_profile='favorable future')
    assert decode_active_continuation(p,s,actor_lanes=LANES,lane_count=3)==before


@pytest.mark.parametrize('bad_status',['future_image','wrong_body','bad_deadline'])
def test_causal_camera_status_still_required_even_for_explicit_scalar_source(registered,bad_status):
    route,_,_=registered;rt=seed(route);t=10.04;c=camera(t);c['local_candidate_eligible']=False
    if bad_status=='future_image':c['observation_time_s']=t+.01
    if bad_status=='wrong_body':c['input_physics_time_s']=t+.02
    if bad_status=='bad_deadline':c['feedback_deadline_physics_s']=float('nan')
    assert not rt.observe_source(native(t),c,lane_count=3,station_source=scalar(t,route))


def test_real_root_producer_supplies_scalar_without_initializing_or_advancing_a_camera_owner(registered):
    route,_,_=registered;rt=seed(route);est=route.estimator;t=10.04;p=native(t);s=scalar(t,route)
    station=StationObservation(t,p['unityFrameCount'],s.source_road_id,s.station_m,s.sigma_m,s.source,s.uncertainty_model)
    sample=sensor_from_bridge(p,s.station_m,s.source_road_id)
    est.inner.sensors=deque([(sample,station)],maxlen=512)
    original=object();est.inner.observer=original
    c=camera(t);c['local_candidate_eligible']=False
    assert observe(route,p,est,t,snapshot=c)
    assert est.inner.observer is original and rt.history_capture['active_continuations']==1
    assert rt.history_capture['last_active_continuation']['observed_lateral_state'] is False
    with pytest.raises(ValueError,match='fresh qualified camera'):rt.response_history.freeze()
    assert rt.observe_source(native(10.08),camera(10.08),lane_count=3)
    assert rt.response_history.freeze()
    assert route.yield_runtime.current_observation is None and rt.qualification is None
    assert route.yield_runtime.planner.last_time is None


def test_scalar_receipt_cannot_create_initial_history_or_infer_a_new_episode(registered):
    route,_,_=registered;rt=route.coordination_runtime;t=10.04
    c=camera(t);c['local_candidate_eligible']=False
    assert not rt.observe_source(native(t),c,lane_count=3,station_source=scalar(t,route))
    assert rt.response_history.last is None
    with pytest.raises(ValueError):rt.response_history.freeze()


def cancelled(t,end):
    p=native(t);v=json.loads(p['egoAppliedIndicationJson']);frame=1000+round(end*50)
    v.update(target_lane=-1,side=0,episode_start_physics_s=-1,state_change_physics_s=end,last_event_seq=2)
    event=dict(v['events'][0]);event.update(event_seq=2,physics_time_s=end,unity_frame_count=frame,
        target_lane=-1,side=0,trace_seq=frame,feedback_deadline_physics_s=end+.2)
    v['events'].append(event);p['egoAppliedIndicationJson']=json.dumps(v);return p


@pytest.mark.parametrize('age',[0.,2.,15.])
def test_fresh_camera_cancellation_after_continuation_keeps_exact_original_return_timing(registered,age):
    route,_,_=registered;ref=history(route.coordination_runtime.domain);actual=history(ref.domain)
    for i in range(1,round(age/.02)+1):
        o=full(10.+i*.02);ref.update(o);actual.update(o)
    base=actual.last.time_s
    for dt in (.04,.08):
        t=base+dt;ref.update(full(t))
        actual.continue_active(decode_active_continuation(native(t),scalar(t),actor_lanes=LANES,lane_count=3))
    t=base+.12;o=decode_observation(cancelled(t,base+.10),camera(t),actor_lanes=LANES,lane_count=3)
    ref.update(o);actual.update(o)
    assert actual.freeze()==ref.freeze()


def test_fresh_endpoint_cannot_resolve_an_unobserved_new_activation_inside_the_gap(registered):
    route,_,_=registered;h=history(route.coordination_runtime.domain)
    h.continue_active(decode_active_continuation(native(10.04),scalar(10.04),actor_lanes=LANES,lane_count=3))
    p=cancelled(10.12,10.06);v=json.loads(p['egoAppliedIndicationJson']);event=dict(v['events'][0])
    event.update(event_seq=3,physics_time_s=10.10,unity_frame_count=1505,trace_seq=1505,feedback_deadline_physics_s=10.3)
    v['events'].append(event);v.update(target_lane=2,side=1,episode_start_physics_s=10.10,state_change_physics_s=10.10,last_event_seq=3)
    p['egoAppliedIndicationJson']=json.dumps(v)
    with pytest.raises(ValueError,match='geometry required for activation'):
        h.update(decode_observation(p,camera(10.12),actor_lanes=LANES,lane_count=3))
    assert h.unavailable_reason


def test_retained_340ms_camera_stall_preserves_measured_active_history_but_not_camera_authority(registered):
    route,_,_=registered;rt=seed(route)
    old=history(rt.domain);reference=history(rt.domain)
    # Original observed pattern: old camera, six early receipts, then a real
    # 180ms own-source gap and a fresh image at the next camera cycle.
    times=[10.02,10.04,10.06,10.08,10.10,10.12,10.14,10.32,10.34]
    for t in times:
        c=camera(t,9.92);c['local_candidate_eligible']=t<=c['feedback_deadline_physics_s']
        if c['local_candidate_eligible']:old.update(decode_observation(native(t),c,actor_lanes=LANES,lane_count=3))
        assert rt.observe_source(native(t),c,lane_count=3,station_source=scalar(t,route))
        reference.update(full(t))
        if not c['local_candidate_eligible']:
            with pytest.raises(ValueError,match='fresh qualified camera'):rt.response_history.freeze()
    fresh=full(10.38)
    with pytest.raises(ValueError,match='source history gap exceeded'):old.update(fresh)
    assert rt.observe_source(native(10.38),camera(10.38,10.30),lane_count=3)
    reference.update(fresh)
    assert rt.response_history.freeze()==reference.freeze()
    assert rt.history_capture['active_continuations']==3
    assert route.yield_runtime.current_observation is None and rt.qualification is None
