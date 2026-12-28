"""Sequential exit preparation through actual adapters/planner; no drive credit."""
from copy import deepcopy
from dataclasses import replace
import json
import time
from types import SimpleNamespace

import pytest

from av_stack.exit_coordination import StagedAdmission
from av_stack.lane_change_reference import LaneChangePath
from av_stack.lane_model import lane_center_offset
from behavior.coordinated_prediction import FirstControl
from behavior.coordination_evidence import QualifiedEnvelope, digest
from behavior.coordinated_assessment import ErrorEnvelope
from behavior.lane_change import LaneTraffic, LaneChangePlanner, CoordinatedTiming
from behavior.response_evidence import ORIGINAL_POLICY
from behavior.response_hypotheses import ResponseHistory
from behavior.response_native_qualification import NativeQualification
from behavior.route_intent import adjacent_preparation_lane, PassiveRouteIntent
from tests.test_response_runtime import scene, legacy_scene, setup
from tests.test_response_integration import actual_first
from tests.test_response_native_qualification import native_packet
from tests.test_response_observation import transition
from tests.test_physics_clock import snapshot
from tests import test_exit_coordination_runtime as legacy


@pytest.fixture(autouse=True)
def close_observers():
    yield
    for runtime in legacy.active_runtimes: runtime.close()
    legacy.active_runtimes.clear()


@pytest.mark.parametrize('current,goal,count,target',[(0,2,3,1),(1,2,3,2),(2,0,3,1),(1,0,3,0),(2,2,3,2),(0,4,5,1)])
def test_preparation_never_skips_a_lane(current,goal,count,target):
    assert adjacent_preparation_lane(current,goal,count)==target


@pytest.mark.parametrize('current,goal,count',[(True,2,3),(0,3,3),(-1,2,3),(0,2,0),(0,2,True),(0.,2,3)])
def test_unknown_or_malformed_lane_topology_cannot_create_a_step(current,goal,count):
    with pytest.raises(ValueError): adjacent_preparation_lane(current,goal,count)


def inputs(scene, legacy_scene, physical=0, signaled=1, *, speed=12., nearby=None):
    route,owner,raw,gov,observation=setup(scene,legacy_scene)
    route.request_station=100.
    route.monitor=PassiveRouteIntent(route.topology,route.connection.id,route.lane_cfg,max_input_age_s=route.settings.max_unobserved_s)
    route.missed=False;route._monitor_epoch=None;route._monitor_row=None
    owner._lane_model=SimpleNamespace(**(vars(owner._lane_model)|dict(physical_lane_index=physical,ego_lane_index=physical)))
    runtime=route.coordination_runtime
    runtime.response_history=ResponseHistory(runtime.domain)
    route.yield_runtime.planner.reset();route.yield_runtime.lane_step=None
    raw['speed']=speed
    raw['trafficActorStationM'][20]=50.
    for actor,(station,actor_speed) in (nearby or {}).items():
        raw['trafficActorStationM'][actor]=station;raw['trafficActorSpeedMps'][actor]=actor_speed
    positions=list(raw['trafficActorStationM'])
    for epoch,frame,target,changed in [(9.9,295,-1,0.),(10.,300,signaled,9.95)]:
        owner._camera_lane_snapshot.update(input_physics_time_s=epoch,physical_lane_index=physical,
            mean=[100.-speed*(10.-epoch),lane_center_offset(physical,3,3.6),0.,0.],state=dict(time_s=epoch))
        raw.update(unityFrameCount=frame,physicsClockJson=snapshot('vehicle',-1,frame,epoch))
        raw['trafficActorStationM']=[station-v*(10.-epoch) for station,v in zip(positions,raw['trafficActorSpeedMps'])]
        raw['egoAppliedIndicationJson']=json.dumps(dict(schema='native_applied_indication_v1',physics_time_s=epoch,unity_frame_count=frame,
            target_lane=target,side=1 if target>=0 else 0,episode_start_physics_s=changed if target>=0 else -1,
            state_change_physics_s=changed,origin='accepted_command',accepted=True,source_fresh=True,trace_session='session',trace_seq=frame,
            feedback_deadline_physics_s=epoch+.2,last_event_seq=1 if target>=0 else 0,dropped_before_seq=0,
            events=[dict(transition(1,changed,signaled,deadline=10.15),unity_frame_count=298)] if target>=0 else []))
        result=route.speed_constraint(owner,raw,12.,12.)
        assert result['reason']=='response_model_observation_only',result
    owner._camera_lane_snapshot['feedback_deadline_physics_s']=20.
    observation=replace(observation,t=10.,station_m=100.,speed_mps=speed,physical_lane=physical,current_target=physical,
                        mandatory_target_lane=route.required_lane,traffic=LaneTraffic())
    return route,owner,raw,gov,observation


def unit_qualification(route,raw):
    """Synthetic test-only qualification; production loaders are unchanged."""
    runtime=route.coordination_runtime
    runtime.qualification=QualifiedEnvelope(ErrorEnvelope(**ORIGINAL_POLICY),'a'*64,{},6.,13.,15.)
    runtime.native_qualification=NativeQualification('a'*64,dict(native_tree='b'*40,
        domain_sha256=runtime.settings['domain_sha256'],model_config_sha256=runtime.model_identity['config_sha256'],
        model_sources_sha256=digest(runtime.model_identity['source_sha256']),actor_speed_upper_mps=[15.1]*24))
    raw['responseQualificationJson']=json.dumps(native_packet(runtime.native_qualification))


@pytest.mark.parametrize('physical,signaled,expected',[(0,1,1),(1,2,2)])
def test_real_response_admission_forecasts_only_the_next_hop(scene,legacy_scene,physical,signaled,expected):
    route,owner,raw,gov,observation=inputs(scene,legacy_scene,physical,signaled)
    unit_qualification(route,raw)
    runtime=route.coordination_runtime;first=FirstControl(12.,0.,'FREE_FLOW',0.,False)
    job=runtime.snapshot(owner,observation,SimpleNamespace(state='keep',reason='candidate'),gov,raw,first)
    assert job is not None,runtime.last
    candidate=runtime.admission(owner,observation,gov,raw,None,None,True,first_control=first,
        actual_command=actual_first(job),current_source=lambda:True,deadline_wall_s=time.monotonic()+10)
    assert candidate.coordinated_timing is not None,(runtime.assessment,route.last_intent)
    assert candidate.mandatory_target_lane==expected
    assert candidate.coordinated_timing.origin_lane==physical
    assert candidate.coordinated_timing.target_lane==expected
    assert runtime.assessment['path']['to_lane']==expected
    assert runtime.assessment['exit_goal_lane']==route.required_lane==2
    assert set(runtime.assessment['branches'])=={'open','hold','close'}


def test_staging_checks_the_intermediate_gap_instead_of_the_empty_exit_lane(scene,legacy_scene):
    route,owner,raw,gov,observation=inputs(scene,legacy_scene)
    owner._admission_cycle_token=object()
    assert route.last_intent['state']=='approach'
    assert StagedAdmission.eligible(owner,route,observation,True)
    traffic=LaneTraffic();traffic.add(1,-4.,24.,ahead=False)
    assert not StagedAdmission.eligible(owner,route,replace(observation,traffic=traffic),True)
    assert not StagedAdmission.eligible(owner,route,observation,False)
    # The legacy producer keeps its existing unsupported multi-lane boundary.
    route.coordination_runtime=SimpleNamespace()
    assert not StagedAdmission.eligible(owner,route,observation,True)


@pytest.mark.parametrize('state,reason,eligible',[
    ('approach','outside_derived_preparation_distance',True),
    ('prepare_exit','within_derived_preparation_distance',True),
    ('prepare_exit','waiting_for_permitted_boundary_crossing',False),
    ('prepare_exit','lane_sequence_or_budget_unavailable',False),
    ('missed_exit','past_lane_change_deadline',False),
])
def test_next_hop_can_stage_in_the_derived_window_but_not_navigation_waits(scene,legacy_scene,state,reason,eligible):
    route,owner,raw,gov,observation=inputs(scene,legacy_scene)
    owner._admission_cycle_token=object();route.last_intent.update(state=state,reason=reason)
    assert StagedAdmission.eligible(owner,route,observation,True) is eligible


@pytest.mark.parametrize('condition',['no_cycle','road_blocked','active_path','not_lmpc'])
def test_ineligible_cycles_do_not_read_route_targets(condition):
    from tests.test_lane_change_behavior import _obs
    class UnreadyRoute:
        @property
        def required_lane(self): raise AssertionError('Startup/active owner must short-circuit')
    owner=SimpleNamespace(_admission_cycle_token=object())
    observation=_obs(0.,LaneTraffic())
    if condition=='no_cycle':owner._admission_cycle_token=None
    elif condition=='active_path':owner._lane_change_path=object()
    elif condition=='not_lmpc':observation=replace(observation,regime_is_lmpc=False)
    assert not StagedAdmission.eligible(owner,UnreadyRoute(),observation,condition!='road_blocked')


@pytest.mark.parametrize('fault',['missing_qualification','intermediate_follower','no_request','short_road','missing_budget','boundary_wait'])
def test_a_two_hop_goal_never_bypasses_existing_admission_requirements(scene,legacy_scene,fault):
    route,owner,raw,gov,observation=inputs(scene,legacy_scene)
    unit_qualification(route,raw);runtime=route.coordination_runtime
    if fault=='missing_qualification':runtime.qualification=None
    elif fault=='intermediate_follower':
        traffic=LaneTraffic();traffic.add(1,-4.,24.,ahead=False);observation=replace(observation,traffic=traffic)
    elif fault=='no_request':route.last_intent['requested']=False
    elif fault=='short_road':route.connection=replace(route.connection,decision_station_m=observation.station_m+1.)
    elif fault=='missing_budget':route.last_intent['preparation']=None
    else:route.last_intent.update(state='prepare_exit',reason='waiting_for_permitted_boundary_crossing')
    candidate=runtime.admission(owner,observation,gov,raw,None,None,True)
    assert candidate.coordinated_departure_required and candidate.coordinated_timing is None
    assert runtime.assessment['result']!='pass'


def test_yield_and_signal_share_the_next_lane_while_the_exit_goal_stays_fixed(scene,legacy_scene):
    route,owner,raw,gov,observation=inputs(scene,legacy_scene)
    assert route.required_lane==2
    assert route.yield_runtime.current_observation.target_lane==1
    assert route.yield_runtime.last['preparation_target_lane']==1
    assert route.coordination_runtime.indication_request(owner)['target_lane']==1


def test_a_completed_hop_releases_the_previous_lanes_yield_pair(scene,legacy_scene):
    route,owner,raw,gov,observation=inputs(scene,legacy_scene,physical=1,signaled=1)
    y=route.yield_runtime
    y.lane_step=(0,1);y.planner.pair=('old-lane-lead',None);y.planner.cap=7.
    owner._lane_change_decision=SimpleNamespace(state='changing',path=LaneChangePath.minimum_jerk(60.,-3.6,0.,65.,0,1,design_speed_mps=12.,t0=6.))
    route.speed_constraint(owner,raw,12.,12.)
    assert y.current_observation.target_lane==1 and y.planner.pair==('old-lane-lead',None)
    assert route.coordination_runtime.indication_request(owner)['target_lane']==1
    owner._lane_change_decision=SimpleNamespace(state='keep',path=None)
    route.speed_constraint(owner,raw,12.,12.)
    assert y.current_observation.target_lane==2 and y.planner.pair is None and y.planner.cap is None
    assert route.coordination_runtime.indication_request(owner)['target_lane']==2


def test_real_yield_policy_slows_for_the_blocker_in_the_intermediate_lane(scene,legacy_scene):
    route,owner,raw,gov,observation=inputs(scene,legacy_scene,speed=8.,
        nearby={11:(55.,8.),12:(99.,8.),13:(145.,8.)})
    y=route.yield_runtime
    y.control_enabled=True  # Component fixture only; no production receipt or drive.
    proposal=route.speed_constraint(owner,raw,8.2,12.)
    assert proposal['cap_mps'] is not None and proposal['cap_mps']<8.2,proposal
    assert proposal['pair'][0]=='traffic/12'
    assert proposal['preparation_target_lane']==1 and proposal['exit_goal_lane']==2
    assert proposal['lane_change_authority'] is False
    assert len(y.current_observation.actors)==24


def test_missing_active_path_cannot_be_reinterpreted_as_the_next_hop(scene,legacy_scene):
    route,owner,raw,gov,observation=inputs(scene,legacy_scene,physical=1,signaled=1)
    owner._lane_change_decision=SimpleNamespace(state='changing',path=None)
    proposal=route.speed_constraint(owner,raw,12.,12.)
    assert proposal['reason']=='active_preparation_path_unavailable'
    assert proposal['cap_mps'] is None and route.yield_runtime.current_observation is None
    assert owner._lane_change_decision.state=='changing'


def test_second_hop_retargets_the_real_causal_response_history_without_a_reset(scene,legacy_scene):
    route,owner,raw,gov,observation=inputs(scene,legacy_scene)
    runtime=route.coordination_runtime
    first_path=LaneChangePath.minimum_jerk(100.,-3.6,0.,72.,0,1,design_speed_mps=12.,t0=10.)
    original_positions=list(raw['trafficActorStationM'])
    first_event=dict(transition(1,9.95,1,deadline=10.15),unity_frame_count=298)
    for tick in range(1,123):
        epoch=10.+tick*.05;frame=300+tick*3
        station=100.+12.*(epoch-10.)
        physical=0 if tick<60 else 1
        target=1 if tick<120 else 2
        changed=9.95 if tick<120 else 16.
        events=[first_event]
        if tick>=120:events.append(dict(transition(2,16.,2,deadline=16.2),unity_frame_count=660))
        owner._lane_model.physical_lane_index=physical
        owner._camera_lane_snapshot.update(input_physics_time_s=epoch,physical_lane_index=physical,
            mean=[station,lane_center_offset(physical,3,3.6),0.,0.],state=dict(time_s=epoch))
        owner._lane_change_decision=SimpleNamespace(state='changing' if tick<120 else 'cooldown',
            path=first_path if tick<120 else None)
        raw.update(unityFrameCount=frame,physicsClockJson=snapshot('vehicle',-1,frame,epoch))
        raw['trafficActorStationM']=[s+v*(epoch-10.) for s,v in zip(original_positions,raw['trafficActorSpeedMps'])]
        raw['egoAppliedIndicationJson']=json.dumps(dict(schema='native_applied_indication_v1',physics_time_s=epoch,
            unity_frame_count=frame,target_lane=target,side=1,episode_start_physics_s=changed,state_change_physics_s=changed,
            origin='accepted_command',accepted=True,source_fresh=True,trace_session='session',trace_seq=frame,
            feedback_deadline_physics_s=epoch+.2,last_event_seq=1 if tick<120 else 2,dropped_before_seq=0,events=events))
        assert route.speed_constraint(owner,raw,12.,12.)['reason']=='response_model_observation_only'
        assert runtime.response_history.unavailable_reason is None
        assert runtime.indication_request(owner)['target_lane']==target
    seeds=runtime.response_history.freeze()
    assert {seed.mode.name.lower() for seed in seeds}=={'open','hold','close'}
    assert all(seed.target_lane==2 and seed.response.phase>0 for seed in seeds)
    assert len(runtime.response_history.last.actors)==24


def test_two_actual_planner_paths_keep_confirmation_dwell_and_fresh_timing_per_hop():
    from tests.test_lane_change_behavior import _cfg,_obs
    from behavior.lane_change import change_duration_s
    cfg=_cfg();planner=LaneChangePlanner(cfg);traffic=LaneTraffic()
    def candidate(t,station,physical):
        target=adjacent_preparation_lane(physical,2,3)
        obs=replace(_obs(t,traffic,station=station,physical=physical,target=physical),
                    mandatory_target_lane=target,coordinated_departure_required=True)
        design=max(obs.speed_mps,obs.free_flow_speed_mps,.5)
        duration,_=change_duration_s(cfg,obs.lane_width_m,design,obs.kappa_horizon)
        # Synthetic unit timing only. Actual driving still requires the full union.
        timing=CoordinatedTiming(t,station,obs.speed_mps,obs.free_flow_speed_mps,physical,target,
            obs.lane_count,obs.lane_width_m,duration*design,3.,'a'*64)
        return replace(obs,coordinated_timing=timing)
    assert planner.step(candidate(0.,0.,0)).reason=='confirming'
    first_obs=candidate(1.,12.,0)
    first=planner.step(first_obs)
    assert first.reason=='committed' and (first.path.from_lane,first.path.to_lane)==(0,1)
    station=first.path.u0+first.path.length_m
    completed=planner.step(candidate(8.,station,1))
    assert completed.reason=='cooldown'
    assert planner.step(candidate(8.1,station+1.2,1)).reason=='cooldown'
    ready=planner.cooldown_until
    next_obs=candidate(ready,station+12*(ready-8.),1)
    assert planner.step(next_obs).reason=='confirming'
    no_new_timing=replace(candidate(ready+cfg.confirm_s,station+12*(ready+cfg.confirm_s-8.),1),
                         coordinated_timing=None)
    stale=replace(no_new_timing,coordinated_timing=first_obs.coordinated_timing)
    assert planner.step(stale).reason=='awaiting_coordinated_candidate'
    assert planner.step(no_new_timing).reason=='awaiting_coordinated_candidate'
    second=planner.step(candidate(ready+cfg.confirm_s+.05,station+12*(ready+cfg.confirm_s+.05-8.),1))
    assert second.reason=='committed' and (second.path.from_lane,second.path.to_lane)==(1,2)
