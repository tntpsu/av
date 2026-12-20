"""A retained 240ms response-history gap cannot own fresh speed preparation."""
from contextlib import contextmanager
import json,math
from types import SimpleNamespace
import pytest
from tests.test_preparation_experiment import registered,prepared_scene,legacy_scene
from tests.test_physics_clock import snapshot
from tests.test_response_observation import transition

@contextmanager
def scene(registered,legacy_scene):
    from tests import test_exit_coordination_runtime as legacy
    old,o,raw,gov,obs,_,_=legacy.inputs(legacy_scene)
    r,_,_=registered;o._exit_route_runtime=r
    o._lane_model.lane_change_permitted=False;o._lane_model.target_lane_index=1
    o._lane_change_path=None;o._lane_change_decision=SimpleNamespace(state='keep')
    raw.update(speed=12.,trafficActorStationM=[1500.,394.,180.],trafficActorSpeedMps=[9.]*3,trafficActorReaction=[1.]*3)
    def step(t):
        frame=round(t*50);active=t>=9.95;target=2 if active else -1;changed=9.95 if active else 0.
        o._camera_lane_snapshot.update(input_physics_time_s=t,physical_lane_index=1,
            mean=[400.-12*(10.-t),0.,0.,0.],state=dict(time_s=t),feedback_deadline_physics_s=t+.2)
        raw.update(unityFrameCount=frame,physicsClockJson=snapshot('vehicle',-1,frame,t))
        raw['egoAppliedIndicationJson']=json.dumps(dict(schema='native_applied_indication_v1',physics_time_s=t,unity_frame_count=frame,
            target_lane=target,side=1 if active else 0,episode_start_physics_s=changed if active else -1,
            state_change_physics_s=changed,origin='accepted_command',accepted=True,source_fresh=True,trace_session='session',trace_seq=frame,
            feedback_deadline_physics_s=t+.2,last_event_seq=1 if active else 0,dropped_before_seq=0,
            events=[dict(transition(1,changed,2,deadline=10.15),unity_frame_count=498)] if active else []))
        return r.speed_constraint(o,raw,12.,12.)
    try:yield r,o,raw,step
    finally:
        old.close()
        if old.coordination_runtime in legacy.active_runtimes:legacy.active_runtimes.remove(old.coordination_runtime)

def test_fresh_kinematics_recover_speed_after_original_policy_gap_while_prediction_stays_unavailable(registered,legacy_scene):
    with scene(registered,legacy_scene) as (r,o,raw,step):
        step(9.9);assert step(10.)['cap_mps']==12.
        # Native C27 held-response source gap:96.07996595804988 to
        #96.31996587301587. The unchanged200ms limit must still reject it.
        gap=96.31996587301587-96.07996595804988
        first=step(10.+gap)
        assert first['cap_mps'] is None and first['reason']=='observation_gap'
        recovered=step(10.28);assert 6.<=recovered['cap_mps']<12.
        assert step(10.29)['cap_mps']<recovered['cap_mps']
        assert step(10.31)['cap_mps'] is None # The registered window still expires.
        rt=r.coordination_runtime
        assert rt.response_history.unavailable_reason=='Response source history gap exceeded'
        with pytest.raises(ValueError,match='Complete causal'):rt.response_history.freeze()
        assert rt.indication_request(o)['target_lane']==2
        assert rt.qualification is None and not r.track['lane_change_permitted'] and not r.last_intent['requested']
        assert recovered['response_history_available'] is False
        assert recovered['response_history_reason']=='Response source history gap exceeded'

@pytest.mark.parametrize('actor',[False,True])
def test_independent_current_speed_owner_preserves_original_source_speed_domain(registered,legacy_scene,actor):
    with scene(registered,legacy_scene) as (r,o,raw,step):
        step(9.9);step(10.);step(10.24)
        if actor:raw['trafficActorSpeedMps'][1]=math.nextafter(r.yield_runtime.domain.maximum_actor_speed_mps,math.inf)
        else:raw['speed']=math.nextafter(r.yield_runtime.domain.maximum_own_speed_mps,math.inf)
        result=step(10.28)
        assert result['cap_mps'] is None and result['reason']=='Response source exceeds its registered speed domain'
        assert r.coordination_runtime.response_history.unavailable_reason=='Response source history gap exceeded'
        assert r.yield_runtime.current_observation is None


@pytest.mark.parametrize('fault',['camera','actors'])
def test_history_independence_never_renews_missing_current_sources(registered,legacy_scene,fault):
    with scene(registered,legacy_scene) as (r,o,raw,step):
        step(9.9);step(10.);step(10.24)
        assert r.coordination_runtime.response_history.unavailable_reason is not None
        if fault=='camera':o._camera_lane_snapshot['local_candidate_eligible']=False
        else:raw['trafficActorSpeedMps']=[]
        assert step(10.28)['cap_mps'] is None
        assert r.yield_runtime.current_observation is None
