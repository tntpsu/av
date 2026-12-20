"""Exercise explicit permission and actual runtime-to-private-owner handoff."""
from copy import deepcopy
from dataclasses import asdict,replace
import hashlib,json,pickle
from types import SimpleNamespace
import pytest

from av_stack.exit_route import ExitRouteRuntime
from av_stack.signal_experiment import base_identity
from av_stack.preparation_experiment import load_experiment
from behavior.preparation_window import PreparationWindow,POLICY
from response_prediction_contract import config
from tests.test_signal_experiment import prepared_scene,program,owner_at
from tests.test_exit_coordination_runtime import scene as legacy_scene

@pytest.fixture
def registered(tmp_path,prepared_scene):
    cfg=deepcopy(prepared_scene[0]);track=prepared_scene[1]
    settings=cfg['behavior']['route_intent']['response_prediction']
    value=dict(schema='response_keep_preparation_experiment_v1',partition='development',
        scope='signal_and_lowering_only_speed_no_departure',case_id='preparation-test',
        track_sha256=hashlib.sha256(track.read_bytes()).hexdigest(),
        surface_sha256=cfg['behavior']['route_intent']['surface_sha256'],domain_sha256=settings['domain_sha256'],
        model_identity=base_identity(cfg),program=json.loads(json.dumps(asdict(program()))),
        speed_window=dict(start_time_s=9.95,end_time_s=10.3),speed_policy=POLICY)
    manifest=tmp_path/'preparation.json';manifest.write_text(json.dumps(value))
    settings.update(preparation_experiment_path=str(manifest),preparation_experiment_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    route=ExitRouteRuntime(cfg,track)
    yield route,manifest,value
    route.close()

def test_explicit_speed_owner_keeps_navigation_and_native_departure_shut(registered):
    r,_,_=registered;rt=r.coordination_runtime
    assert not r.cfg['requested'] and not r.cfg['yield_behind'] and r.cfg['coordination_mode']=='off'
    assert not r.track['lane_change_permitted'] and rt.qualification is None
    assert not r.yield_runtime.control_enabled and r.yield_runtime.speed_control_active
    assert rt.preparation_experiment is rt.signal_experiment is r.yield_runtime.preparation_experiment
    assert rt.model_configuration['response_preparation_experiment_sha256']==rt.preparation_experiment.sha256
    assert rt.model_identity!=base_identity(r.config)
    owner=owner_at(rt,10.)
    assert rt.indication_request(owner)['experiment_owner']=='signal_and_lowering_only_development'
    assert rt.indication_request(owner)['target_lane']==2

@pytest.mark.parametrize('fault',['mode','missing_path','missing_hash','hash','mixed'])
def test_incomplete_or_conflicting_command_permission_rejected(registered,fault):
    r,_,_=registered;s=deepcopy(r.cfg['response_prediction'])
    if fault=='mode':s['mode']='enabled'
    elif fault=='missing_path':del s['preparation_experiment_path']
    elif fault=='missing_hash':del s['preparation_experiment_sha256']
    elif fault=='hash':s['preparation_experiment_sha256']='X'*64
    else:s.update(signal_experiment_path='other',signal_experiment_sha256='b'*64)
    with pytest.raises(ValueError):config(s)

@pytest.mark.parametrize('fault',['bytes','source','world','surface','domain','policy','scope','partition','schema','unknown','lane','target','window','window_extra','speed_policy','requested','yield','coordination','native','probe'])
def test_changed_sources_or_expanded_authority_are_rejected(registered,fault):
    r,manifest,value=registered;s=deepcopy(r.cfg['response_prediction']);v=deepcopy(value)
    if fault=='bytes':manifest.write_text('{}')
    elif fault=='source':v['model_identity']['config_sha256']='b'*64
    elif fault=='world':v['track_sha256']='b'*64
    elif fault=='surface':v['surface_sha256']='b'*64
    elif fault=='domain':v['domain_sha256']='b'*64
    elif fault=='policy':v['program']['events'][0][1]=1
    elif fault=='scope':v['scope']='speed_and_departure'
    elif fault=='partition':v['partition']='independent_holdout'
    elif fault=='schema':v['schema']='other'
    elif fault=='unknown':v['speed_target_mps']=6.
    elif fault=='lane':v['program']['physical_lane']=0;v['program']['target_lane']=1
    elif fault=='target':v['program']['target_lane']=0;v['program']['events'][0][1]=v['program']['events'][2][1]=0
    elif fault=='window':v['speed_window']['end_time_s']=23.
    elif fault=='window_extra':v['speed_window']['speed_mps']=6.
    elif fault=='speed_policy':v['speed_policy']='constant_cap'
    elif fault=='requested':r.cfg['requested']=True
    elif fault=='yield':r.cfg['yield_behind']=True
    elif fault=='coordination':r.cfg['coordination_mode']='enabled'
    elif fault=='native':r.track['lane_change_permitted']=True
    elif fault=='probe':r.track['driver_signal_probe_lane']=2
    if fault!='bytes':
        manifest.write_text(json.dumps(v));s['preparation_experiment_sha256']=hashlib.sha256(manifest.read_bytes()).hexdigest()
    with pytest.raises(ValueError):load_experiment(r,s)

@pytest.mark.parametrize('stronger_acc,rear_hazard',[(False,False),(True,False),(False,True)])
def test_actual_runtime_speed_then_private_complete_forecast(registered,legacy_scene,stronger_acc,rear_hazard):
    from tests import test_exit_coordination_runtime as legacy
    from tests.test_physics_clock import snapshot
    from tests.test_response_observation import transition
    from behavior.coordinated_prediction import FirstControl
    from av_stack.response_prediction import calculate_response_snapshot
    old,owner,raw,gov,obs,_,_=legacy.inputs(legacy_scene)
    try:
        r,_,_=registered;rt=r.coordination_runtime;owner._exit_route_runtime=r
        owner._lane_model.lane_change_permitted=False;owner._lane_model.target_lane_index=1
        owner._lane_change_path=None;owner._lane_change_decision=SimpleNamespace(state='keep')
        owner.config=r.config;owner.safety_config=r.config['safety']
        for i in range(10):rt.note_command(9.5+.05*i,dict(throttle=.02,brake=0.))
        raw.update(speed=12.,trafficActorStationM=[1500.,394.,390. if rear_hazard else 180.],
            trafficActorSpeedMps=[9.,9.,15. if rear_hazard else 9.],trafficActorReaction=[1.]*3)
        import av_stack.orchestrator as module
        resolver=next(c for c in vars(module).values() if isinstance(c,type) and '_pf_resolve_longitudinal_target' in vars(c))
        applied=[];owner._set_planner_target_speed=applied.append
        for t,frame,target,changed in [(9.9,495,-1,0.),(10.,500,2,9.95),(10.1,505,2,9.95)]:
            owner._camera_lane_snapshot.update(input_physics_time_s=t,physical_lane_index=1,
                mean=[400.-12*(10.1-t),0.,0.,0.],state=dict(time_s=t),feedback_deadline_physics_s=t+.2)
            raw.update(unityFrameCount=frame,physicsClockJson=snapshot('vehicle',-1,frame,t))
            raw['egoAppliedIndicationJson']=json.dumps(dict(schema='native_applied_indication_v1',physics_time_s=t,unity_frame_count=frame,
                target_lane=target,side=1 if target>=0 else 0,episode_start_physics_s=changed if target>=0 else -1,
                state_change_physics_s=changed,origin='accepted_command',accepted=True,source_fresh=True,trace_session='session',trace_seq=frame,
                feedback_deadline_physics_s=t+.2,last_event_seq=1 if target>=0 else 0,dropped_before_seq=0,
                events=[dict(transition(1,changed,2,deadline=10.15),unity_frame_count=498)] if target>=0 else []))
            resolved=resolver._pf_resolve_longitudinal_target(owner,dict(governor_target_speed_mps=12.,free_flow_target_speed_mps=12.,
                acc_target_speed_mps=4. if stronger_acc else 12.,acc_state_code='ACC_ACTIVE' if stronger_acc else 'FREE_FLOW'),raw)
            result=r.yield_runtime.last
            assert applied[-1]==resolved['final_longitudinal_target_mps']<= (4. if stronger_acc else 12.)
        assert not r.last_intent['requested'] and not owner._lane_model.lane_change_permitted
        if stronger_acc:assert result['cap_mps'] is None and result['reason']=='normal_safety_constraint'
        elif rear_hazard:assert result['cap_mps'] is None
        else:assert 6. <= result['cap_mps'] < 12. and result['initial_blockage']['current_gap_safe'] is False
        if rear_hazard:return # Hazard exceeds declared forecast speed domain; refusal is the check.
        target=4. if stronger_acc else result['cap_mps']
        assert resolved['final_longitudinal_owner_code']==('acc' if stronger_acc else 'exit_yield')
        assert resolved['final_longitudinal_target_mps']==target
        first=FirstControl(target,result['cap_accel_mps2'] if not stronger_acc else -1.,'FOLLOWING' if stronger_acc else 'FREE_FLOW',-1. if stronger_acc else 0.,stronger_acc)
        obs=replace(obs,t=10.1,speed_mps=12.)
        job=rt.snapshot(owner,obs,SimpleNamespace(state='keep',reason='keep'),gov,raw,first)
        assert job is not None,rt.last
        assert job['owners']['yield_request_window']==rt.preparation_experiment.window
        assert job['owners']['yield_observation'] is r.yield_runtime.current_observation
        before=pickle.dumps((owner.controller,owner.acc_controller,owner.acc_sensor,r.yield_runtime.planner))
        forecast=calculate_response_snapshot(job)
        assert set(forecast['forecasts'])=={'open','hold','close'} and not forecast['qualified_for_admission']
        assert forecast['response_preparation_window']==asdict(rt.preparation_experiment.window)
        assert forecast['response_speed_policy']==POLICY
        assert all(f['trace'][0]['target_mps']==target for f in forecast['forecasts'].values())
        assert before==pickle.dumps((owner.controller,owner.acc_controller,owner.acc_sensor,r.yield_runtime.planner))
        assert rt.snapshot(owner,obs,SimpleNamespace(state='changing',reason='tracking'),gov,raw,first) is None
    finally:
        old.close()
        if old.coordination_runtime in legacy.active_runtimes:legacy.active_runtimes.remove(old.coordination_runtime)


def test_future_geometry_budget_uses_the_same_speed_dependent_route_owner(registered):
    from behavior.exit_yield import YieldObservation
    from behavior.route_intent import RouteObservation
    r,_,_=registered;rt=r.coordination_runtime;owner=owner_at(rt,10.)
    yo=YieldObservation(10.,400.,12.,12.,1,2,300.,0.,(),1.)
    context=rt.preparation_experiment.context(rt,owner,yo)
    lower=context.apply(yo);faster=context.apply(replace(yo,speed_mps=13.))
    expected=r.monitor._preparation(RouteObservation(10.,context.road_id,context.sequence[0],400.,13.,13.,
        'camera_lane_map_context','assisted_gnss_map_station'),context.section,context.sequence)
    assert faster.required_lane_distance_m==expected['lane_sequence_distance_m']>lower.required_lane_distance_m
    assert not context.apply(replace(yo,supported=False)).supported
