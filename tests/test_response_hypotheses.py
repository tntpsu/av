from copy import deepcopy
from dataclasses import replace,asdict
import json
import pickle
import pytest

from behavior.driver_response_model import ResponseBounds,ResponseMode
from behavior.response_hypotheses import ResponseDomain,ResponseHistory,ConditionalDriver,forecast_all_modes,assess_all_modes
from behavior.response_observation import decode_observation
from tests.test_response_observation import scene as raw_scene
from tests.test_response_observation import transition
from tests.test_coordinated_prediction import scene as motion_scene


DOMAIN=ResponseDomain('traffic/1',(('traffic/0',9.),('traffic/1',9.)),ResponseBounds(1.5,.75,1.,2.,75.),1.1,.2)


def observed(t,*,target=-1,changed=0.,frame=None,gap=-50.,poison=False):
    raw,camera=raw_scene();frame=round(t*50) if frame is None else frame
    p=json.loads(raw['physicsClockJson']);p.update(unity_frame_count=frame,physics_time_s=t,simulation_time_s=t+.01)
    raw.update(unityFrameCount=frame,physicsClockJson=json.dumps(p),trafficActorStationM=[400+9*(t-10),300+9*(t-10)+gap])
    raw['trafficActorSpeedMps']=[9.,9.]
    camera.update(input_physics_time_s=t,mean=[300+9*(t-10),0.,0.,0.])
    p=json.loads(raw['egoAppliedIndicationJson']);p.update(physics_time_s=t,unity_frame_count=frame,
        target_lane=target,side=1 if target>=0 else 0,episode_start_physics_s=changed if target>=0 else None,
        state_change_physics_s=changed,feedback_deadline_physics_s=t+.2,trace_seq=frame)
    p.update(last_event_seq=1 if target>=0 else 0,dropped_before_seq=0,
        events=[transition(1,changed,target,command_seq=int(changed*50),deadline=changed+.2)] if target>=0 else [])
    raw['egoAppliedIndicationJson']=json.dumps(p)
    if poison:raw.update(trafficActorDesiredSpeedMps=[float('nan')],trafficDriverResponseObservationJson='invalid',trafficDriverResponseAuditJson='secret mode',speed_profile={'future':'secret'})
    return decode_observation(raw,camera,actor_lanes=(2,2),lane_count=3)


def history(*,poison=False):
    h=ResponseHistory(DOMAIN);h.update(observed(9.9,poison=poison));h.update(observed(10.,target=2,changed=9.95,poison=poison))
    return h


def motion():
    o,owners=motion_scene()
    actors=tuple(replace(a,id='traffic/'+str(i)) for i,a in enumerate(o.actors))
    return replace(o,actors=actors,cap_mps=None,cap_accel_mps2=0.,selected_lead_id=None),owners


def test_source_history_keeps_all_modes_without_consuming_native_intent_or_future_data():
    clean,poisoned=history(),history(poison=True)
    assert clean.freeze()==poisoned.freeze()
    assert [s.mode for s in clean.freeze()]==[ResponseMode.OPEN,ResponseMode.HOLD,ResponseMode.CLOSE]


def test_first_active_image_cannot_invent_a_missing_response_episode():
    h=ResponseHistory(DOMAIN)
    with pytest.raises(ValueError,match='precede'):h.update(observed(10.,target=2,changed=9.95))
    with pytest.raises(ValueError):h.freeze()


@pytest.mark.parametrize('gap',[0.,.9,-.9,74.5,-74.5])
def test_activation_role_or_range_ambiguity_is_unavailable(gap):
    h=ResponseHistory(DOMAIN);h.update(observed(9.9,gap=gap))
    with pytest.raises(ValueError):h.update(observed(10.,target=2,changed=9.95,gap=gap))
    with pytest.raises(ValueError):h.freeze()


def test_definitely_outside_range_stays_idle_and_uncertain_entry_is_rejected():
    h=ResponseHistory(DOMAIN);h.update(observed(9.9,gap=80.))
    h.update(observed(10.,target=2,changed=9.95,gap=80.))
    assert all(s.response.phase==0 for s in h.freeze())
    with pytest.raises(ValueError):h.update(observed(10.1,target=2,changed=9.95,gap=76.))


def test_every_cancellation_and_restart_between_body_samples_is_consumed():
    h=ResponseHistory(DOMAIN);h.update(observed(9.9))
    o=observed(10.,target=2,changed=9.98)
    events=tuple(type(o.indication.events[0])(i,t,int(t*50),lane,1 if lane>=0 else 0)
        for i,t,lane in [(1,9.92,2),(2,9.94,-1),(3,9.98,2)])
    o=replace(o,indication=replace(o.indication,last_event_seq=3,events=events))
    h.update(o)
    assert all(s.response.role==-1 and s.response.phase==1 and abs(s.response.age_s-.02)<1e-12 for s in h.freeze())


def test_dropped_transitions_cannot_silently_restart_response_history():
    h=ResponseHistory(DOMAIN);h.update(observed(9.9));o=observed(10.,target=2,changed=9.98)
    e=replace(o.indication.events[0],seq=3)
    o=replace(o,indication=replace(o.indication,last_event_seq=3,dropped_before_seq=2,events=(e,)))
    with pytest.raises(ValueError,match='transition history'):h.update(o)


def test_first_inactive_sample_after_an_old_episode_is_not_a_zero_offset_reset():
    h=ResponseHistory(DOMAIN);o=observed(10.)
    o=replace(o,indication=replace(o.indication,last_event_seq=2))
    with pytest.raises(ValueError,match='precede'):h.update(o)


def test_missing_or_reordered_history_cannot_reset_to_a_favorable_mode():
    for new in [observed(10.4,target=2,changed=9.95),observed(9.99,target=2,changed=9.95)]:
        h=history()
        with pytest.raises(ValueError):h.update(new)
        with pytest.raises(ValueError):h.freeze()


def test_duplicate_body_epoch_is_idempotent_but_contradiction_is_rejected():
    h=history();before=h.freeze();h.update(observed(10.,target=2,changed=9.95));assert h.freeze()==before
    with pytest.raises(ValueError):h.update(observed(10.,target=2,changed=9.95,gap=-49))


def test_passing_does_not_reverse_the_episode_role():
    h=history()
    for i in range(1,251):h.update(observed(10+i*.1,target=2,changed=9.95,gap=-50+i*.3))
    assert all(s.response.role==-1 for s in h.freeze())


def test_current_bound_branch_snapshots_are_private_and_do_not_step_live_owners():
    h=history();seeds=h.freeze();o,owners=motion();before=deepcopy(seeds)
    # In-memory serialization only; no archived controller file is loaded.
    owner_state=pickle.dumps(owners)
    result=forecast_all_modes(o,seeds,owners=owners,signal_policy='path_completion',horizon_s=10.)
    assert seeds==before and h.freeze()==before
    assert pickle.dumps(owners)==owner_state
    assert result['command_authority'] is False and result['qualified_for_admission'] is False and result['pruned_modes']==[]
    forecasts=result['forecasts'];assert set(forecasts)=={'open','hold','close'}
    final={name:forecast['trace'][-1]['actors'][1] for name,forecast in forecasts.items()}
    assert final['open'].station_m<final['hold'].station_m<final['close'].station_m
    first=[(f['trace'][0]['throttle'],f['trace'][0]['brake']) for f in forecasts.values()]
    assert first[0]==first[1]==first[2]


def test_poisoning_excluded_native_intent_leaves_complete_forecasts_identical():
    o,owners=motion()
    a=forecast_all_modes(o,history().freeze(),owners=owners,signal_policy='path_completion',horizon_s=3.)
    b=forecast_all_modes(o,history(poison=True).freeze(),owners=owners,signal_policy='path_completion',horizon_s=3.)
    assert a==b


@pytest.mark.parametrize('mutation',['missing','wrong_epoch','wrong_origin','mutated_state'])
def test_partial_or_mixed_branch_sources_cannot_authorize_an_aggregate(mutation):
    seeds=list(history().freeze());o,owners=motion()
    if mutation=='missing':seeds.pop()
    if mutation=='wrong_epoch':seeds[2]=replace(seeds[2],source_time_s=9.9)
    if mutation=='wrong_origin':seeds[2]=replace(seeds[2],signal_origin='native_probe')
    if mutation=='mutated_state':seeds[2].response.offset_mps=2.
    with pytest.raises(ValueError):forecast_all_modes(o,tuple(seeds),owners=owners,signal_policy='path_completion',horizon_s=1.)


def test_an_unfavorable_branch_blocks_the_aggregate_without_cherry_picking():
    r=assess_all_modes({'open':True,'hold':True,'close':False},lambda v:dict(result='conditional_pass' if v else 'blocked'))
    assert r['result']=='blocked' and r['command_authority'] is False
    assert set(r['branches'])=={'open','hold','close'}
    assert assess_all_modes(dict.fromkeys(('open','hold','close'),True),lambda _:dict(result='conditional_pass'))['result']=='conditional_pass'
    with pytest.raises(ValueError):assess_all_modes({'open':True},lambda _:dict(result='conditional_pass'))


def test_default_rollout_remains_identical_when_response_option_is_absent():
    from behavior.coordinated_prediction import rollout
    o,owners=motion_scene()
    assert rollout(o,**owners,horizon_s=2.)==rollout(o,**owners,horizon_s=2.,driver_response=None)
