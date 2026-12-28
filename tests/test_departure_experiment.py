"""Exercise real experiment loading, native-source admission and planner ownership."""
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
from types import SimpleNamespace
from pathlib import Path

import h5py
import pytest
import yaml

from av_stack.config import load_config
from av_stack.departure_experiment import (SCHEMA, SCOPE, digest, f32_up,
    idm_speed_ceiling, load_experiment)
from av_stack.exit_route import ExitRouteRuntime
from av_stack.signal_experiment import base_identity
from behavior.lane_change import LaneChangeObservation, LaneChangePlanner, LaneTraffic
from data.formats.data_format import ControlCommand, RecordingFrame
from data.recorder import DataRecorder
from response_prediction_contract import config
from tests.test_signal_experiment import prepared_scene, owner_at
from tests.test_response_observation import scene as observed_scene
from tests.test_recorder_lane_change_fields import _vs
from tools.export_connected_drive import export


@pytest.fixture(scope='module')
def departure_scene(tmp_path_factory, prepared_scene):
    tmp_path=tmp_path_factory.mktemp('departure-scene')
    cfg0, track0 = prepared_scene
    world = yaml.safe_load(track0.read_text())
    world.update(lane_change_permitted=True, speed_limit=9, start_distance=1000,
                 segments=[dict(type='straight', length=6000)])
    section = world['route_topology']['roads']['main']['sections'][0]
    section['end_m'] = 6000
    connection = world['route_topology']['connections'][0]
    connection.update(from_station_m=3900, decision_station_m=3800)
    world['route_topology']['no_cross_areas'][0].update(start_m=3800, end_m=3900)
    for actor, station in zip(world['traffic_actors'], (1800,1030,100)):
        actor.update(start_distance_m=station, gap_response_delta_speed_mps=1.5)
    track = tmp_path/'track.yml'; track.write_text(yaml.safe_dump(world, sort_keys=False))
    files = export(track, Path(__file__).parent/'fixtures/o4_junction_mounted_surface_spec.yml', tmp_path/'assets', requested=False)
    cfg = load_config(files['overlay'])
    route_cfg = cfg['behavior']['route_intent']
    route_cfg.update(yield_behind=False, coordination_mode='off', response_prediction=deepcopy(cfg0['behavior']['route_intent']['response_prediction']))
    return cfg,track


@pytest.fixture
def registered(tmp_path,departure_scene):
    cfg=deepcopy(departure_scene[0]);track=departure_scene[1]
    route_cfg=cfg['behavior']['route_intent'];settings=route_cfg['response_prediction']
    base = base_identity(cfg)
    value = dict(schema=SCHEMA, partition='development', scope=SCOPE, case_id='departure-test',
        track_sha256=hashlib.sha256(track.read_bytes()).hexdigest(), surface_sha256=route_cfg['surface_sha256'],
        domain_sha256=settings['domain_sha256'], model_config_sha256=base['config_sha256'],
        model_sources_sha256=digest(base['source_sha256']), native_tree='a'*40,
        origin_lane=1, target_lane=2, lane_count=3, start_time_s=155., end_time_s=175., horizon_s=12.,
        signal_start_time_s=60., signal_end_time_s=195., physics_step_s=f32_up(.02),
        maximum_own_speed_mps=13., actor_lanes=[1,2,1],
        own_body_length_m=5., actor_body_length_m=5., body_width_m=2.5,
        own_station_error_m=.1, actor_station_error_m=1.)
    value['actor_speed_upper_mps'] = [idm_speed_ceiling(9.,1.5,2.,value['physics_step_s'])]*3
    path = tmp_path/'experiment.json'; path.write_text(json.dumps(value))
    settings.update(departure_experiment_path=str(path),departure_experiment_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    route = ExitRouteRuntime(cfg,track)
    try: yield route, path, value
    finally: route.close()


def current(route, time_s=156.):
    runtime = route.coordination_runtime
    owner = owner_at(runtime,time_s)
    owner._lane_model.lane_change_permitted=True
    raw,camera = observed_scene()
    frame = int(time_s*50)
    clock = json.loads(raw['physicsClockJson'])
    clock.update(unity_frame_count=frame,simulation_time_s=time_s+.01,physics_time_s=time_s)
    applied = json.loads(raw['egoAppliedIndicationJson'])
    applied.update(physics_time_s=time_s,unity_frame_count=frame,feedback_deadline_physics_s=time_s+.2)
    raw.update(unityFrameCount=frame,physicsClockJson=json.dumps(clock),egoAppliedIndicationJson=json.dumps(applied),
        trafficActorStationM=[2100.,1500.,100.],trafficActorSpeedMps=[9.]*3,trafficActorReaction=[1.]*3)
    owner._camera_lane_snapshot.update(camera,input_physics_time_s=time_s,mean=[1000.,0.,0.,0.],feedback_deadline_physics_s=time_s+.2)
    pin = runtime.departure_experiment
    receipt = dict(schema='native_departure_permission_v1',manifest_sha256=pin.sha256,case_id=pin.value['case_id'],
        native_tree=pin.value['native_tree'],physics_time_s=time_s,unity_frame_count=frame,
        bounds_valid=True,native_samples=100,violations=0,new_departure_allowed=True,committed=False,completed=False,
        maximum_own_speed_mps=13.,actor_speed_upper_mps=pin.value['actor_speed_upper_mps'])
    raw['responseDepartureExperimentJson']=json.dumps(receipt)
    observation=LaneChangeObservation(time_s,1000.,9.,9.,3,3.6,1,1,LaneTraffic(),permitted=False)
    return runtime,owner,raw,observation,receipt


def test_real_route_remains_unqualified_and_experiment_is_model_bound(registered):
    route,_,_=registered; rt=route.coordination_runtime
    assert rt.departure_experiment is not None and rt.qualification is None
    assert rt.model_configuration['response_departure_experiment_sha256']==rt.departure_experiment.sha256
    assert not route.yield_runtime.control_enabled and not route.cfg['requested']
    assert base_identity(route.config)!=rt.model_identity


def test_independent_permission_still_requires_original_full_confirmation(registered):
    route,_,_=registered; rt,o,raw,obs,_=current(route)
    planner=LaneChangePlanner(route.lane_cfg)
    for dt in (0.,.5,1.):
        rt,o,raw,obs,_=current(route,156.+dt)
        admitted=rt.admission(o,obs,{},raw,None,{},True)
        assert admitted.permitted and admitted.mandatory_target_lane==2
        decision=planner.step(admitted)
        if dt<1.:assert decision.reason=='confirming' and decision.state!='changing'
        else:assert decision.reason=='committed' and decision.state=='changing' and decision.path.to_lane==2
    assert rt.qualification is None
    assert rt.departure_experiment.last['model_qualification'] is False
    assert rt.departure_experiment.last['separation']['command_authority'] is False
    rt.departure_experiment.note(decision)
    rt,o,raw,obs,_=current(route,158.)
    assert not rt.departure_experiment.admission(rt,o,obs,raw).permitted


@pytest.mark.parametrize('fault',['small_gap','rear_gap','missing_actor','stale_camera','deadline','native_missing',
    'native_hash','native_epoch','native_frame','native_bool_frame','native_bool_epoch','native_violation',
    'native_unpermitted','native_committed','own_speed','actor_speed','curve_chart'])
def test_current_source_or_independent_clearance_failure_refuses_departure(registered,fault):
    route,_,_=registered; rt,o,raw,obs,p=current(route)
    if fault=='small_gap':raw['trafficActorStationM'][1]=1045.
    elif fault=='rear_gap':raw['trafficActorStationM'][2]=995.
    elif fault=='missing_actor':raw['trafficActorStationM'].pop()
    elif fault=='stale_camera':o._camera_lane_snapshot['local_candidate_eligible']=False
    elif fault=='deadline':o._camera_lane_snapshot['feedback_deadline_physics_s']=155.
    elif fault=='native_missing':raw['responseDepartureExperimentJson']=''
    elif fault=='native_hash':p['manifest_sha256']='0'*64
    elif fault=='native_epoch':p['physics_time_s']-=.02
    elif fault=='native_frame':p['unity_frame_count']-=1
    elif fault=='native_bool_frame':p['unity_frame_count']=True;raw['unityFrameCount']=1
    elif fault=='native_bool_epoch':p['physics_time_s']=True;o._camera_lane_snapshot['input_physics_time_s']=1
    elif fault=='native_violation':p['violations']=1
    elif fault=='native_unpermitted':p['new_departure_allowed']=False
    elif fault=='native_committed':p['committed']=True
    elif fault=='own_speed':raw['speed']=13.01
    elif fault=='actor_speed':raw['trafficActorSpeedMps'][1]=11.
    else:route.estimator.inner.road_id='exit'
    if fault!='native_missing':raw['responseDepartureExperimentJson']=json.dumps(p)
    result=rt.departure_experiment.admission(rt,o,obs,raw)
    assert not result.permitted and result.coordinated_departure_required and result.mandatory_target_lane is None
    assert not rt.departure_experiment.last['experiment_permission']
    assert rt.qualification is None


@pytest.mark.parametrize('time_s,expected',[(59.,-1),(60.,2),(155.,2),(195.,-1)])
def test_camera_owned_signal_does_not_depend_on_prediction_worker_lag(registered,time_s,expected):
    route,_,_=registered; rt,o,_,_,_=current(route,time_s)
    rt.response_history.last=None
    route.yield_runtime.current_observation=None
    assert rt.indication_request(o)['target_lane']==expected
    rt.departure_experiment.committed=True
    o._lane_change_decision.state='changing'
    assert rt.indication_request(o)['target_lane']==expected
    o._lane_change_decision.state='cooldown'
    assert rt.indication_request(o)['target_lane']==-1


@pytest.mark.parametrize('fault',['mode','request','yield','coordination','road','probe','hash','unknown','schema',
    'source','world','surface','native','horizon','window','actor_cap','registry','loop','curve','boolean','actor_boolean'])
def test_manifest_cannot_extend_authority_or_change_source(registered,fault):
    route,path,value=registered;s=route.cfg['response_prediction'];v=deepcopy(value)
    if fault=='mode':s['mode']='enabled'
    elif fault=='request':route.cfg['requested']=True
    elif fault=='yield':route.cfg['yield_behind']=True
    elif fault=='coordination':route.cfg['coordination_mode']='enabled'
    elif fault=='road':route.track['lane_change_permitted']=False
    elif fault=='probe':route.track['driver_signal_probe_lane']=2
    elif fault=='hash':s['departure_experiment_sha256']='0'*64
    elif fault=='unknown':v['ordinary_exit_permission']=True
    elif fault=='schema':v['scope']='production'
    elif fault=='source':v['model_sources_sha256']='0'*64
    elif fault=='world':v['track_sha256']='0'*64
    elif fault=='surface':v['surface_sha256']='0'*64
    elif fault=='native':v['native_tree']='unregistered'
    elif fault=='horizon':v['horizon_s']=1.
    elif fault=='window':v['signal_end_time_s']=176.
    elif fault=='actor_cap':v['actor_speed_upper_mps'][1]=11.
    elif fault=='registry':v['actor_lanes']=[1,2]
    elif fault=='actor_boolean':v['actor_lanes'][0]=True
    elif fault=='loop':route.track['loop']=True
    elif fault=='curve':route.track['segments'][0]['type']='arc'
    else:v['origin_lane']=True
    if json.dumps(v)!=json.dumps(value):
        path.write_text(json.dumps(v));s['departure_experiment_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):load_experiment(route,s)


def test_without_manifest_experiment_grants_nothing(registered):
    route,_,_=registered;s=deepcopy(route.cfg['response_prediction'])
    s.pop('departure_experiment_path');s.pop('departure_experiment_sha256')
    assert load_experiment(route,s) is None
    with pytest.raises(ValueError):config(dict(s,mode='enabled',departure_experiment_path='x',departure_experiment_sha256='a'*64))
    with pytest.raises(ValueError):config(dict(s,departure_experiment_path='x',departure_experiment_sha256='a'*64,
        signal_experiment_path='y',signal_experiment_sha256='b'*64))


@pytest.mark.parametrize('bad',[True,-1.,float('inf'),float('nan'),1e300,10**1000])
def test_native_arithmetic_rejects_unrepresentable_bounds(bad):
    with pytest.raises(ValueError):f32_up(bad)


def test_native_permission_is_recorded_without_becoming_private_response_input(tmp_path):
    rec=DataRecorder(str(tmp_path),recording_name='departure-permission')
    packets=[json.dumps(dict(frame=i,manifest_sha256='a'*64,payload='x'*5000)) for i in range(3)]
    for i,p in enumerate(packets):
        rec.record_frame(RecordingFrame(timestamp=float(i),frame_id=i,
            vehicle_state=_vs(i,response_departure_experiment_json=p),
            control_command=ControlCommand(timestamp=float(i),steering=0.,throttle=0.,brake=0.)))
    rec.close()
    with h5py.File(rec.output_file) as f:
        assert [x.decode() for x in f['vehicle/response_departure_experiment_json'][:]]==packets


def test_committed_path_and_reachable_return_keep_existing_owner_when_sources_disappear(registered):
    route,_,_=registered;rt,o,raw,obs,_=current(route)
    for state in ('changing','abort'):
        o._lane_change_decision.state=state
        raw.clear()
        assert rt.admission(o,obs,{},raw,None,{},False) is obs


@pytest.mark.parametrize('selected',[False,True])
def test_grading_selection_is_causal_and_does_not_prune_any_response_branch(selected):
    from tests.test_response_validation import packet
    from tools.response_prediction_validation import project_truth_branch
    p=packet();p.update(response_departure_experiment_sha256='a'*64,
        response_departure_selected=selected,response_signal_policy='path_completion')
    from behavior.signal_program import DepartureSignalProgram
    expected=json.loads(json.dumps(asdict(DepartureSignalProgram(3,1,2,((9.95,2),(14.,-1)),22.))))
    if not selected:p.update(response_signal_policy='keep_signal_program',response_signal_program=expected)
    p['role']='executed_keep' if not selected else 'executed_commit'
    for branch in p['forecasts'].values():branch['role']=p['role']
    before=deepcopy(p)
    with pytest.raises(ValueError):project_truth_branch(p,'open','accepted_command')
    result=project_truth_branch(p,'open','accepted_command',expected_departure_sha256='a'*64,expected_program=expected)
    assert result['state']==('shadow' if selected else 'outside_registered_domain')
    assert p==before and set(p['forecasts'])=={'open','hold','close'}


from tests.test_exit_coordination_runtime import scene as legacy_scene

def test_actual_selected_path_produces_complete_readonly_three_mode_forecast(registered,legacy_scene):
    import pickle
    from av_stack.lane_change_reference import LaneChangePath
    from av_stack.response_prediction import calculate_response_snapshot
    from behavior.coordinated_prediction import FirstControl
    from tests import test_exit_coordination_runtime as legacy
    from tests.test_physics_clock import snapshot
    from tests.test_response_observation import transition
    old,o,raw,gov,obs,_,_=legacy.inputs(legacy_scene)
    try:
        route,_,_=registered;rt=route.coordination_runtime;o._exit_route_runtime=route
        o._lane_model.lane_change_permitted=True;o._lane_model.target_lane_index=1
        o.config=route.config;o.safety_config=route.config['safety']
        obs=replace(obs,t=156.,station_m=1000.,speed_mps=9.,free_flow_speed_mps=9.)
        for i in range(10):rt.note_command(155.5+.05*i,dict(throttle=.02,brake=0.))
        raw.update(speed=9.,trafficActorStationM=[2100.,1500.,100.],trafficActorSpeedMps=[9.]*3,trafficActorReaction=[1.]*3)
        for t,frame,target,changed in [(155.9,7795,-1,0.),(156.,7800,2,155.95)]:
            o._camera_lane_snapshot.update(input_physics_time_s=t,physical_lane_index=1,
                mean=[1000.-9*(156.-t),0.,0.,0.],state=dict(time_s=t),feedback_deadline_physics_s=t+.2)
            raw.update(unityFrameCount=frame,physicsClockJson=snapshot('vehicle',-1,frame,t))
            raw['egoAppliedIndicationJson']=json.dumps(dict(schema='native_applied_indication_v1',physics_time_s=t,unity_frame_count=frame,
                target_lane=target,side=1 if target>=0 else 0,episode_start_physics_s=changed if target>=0 else -1,
                state_change_physics_s=changed,origin='accepted_command',accepted=True,source_fresh=True,trace_session='session',trace_seq=frame,
                feedback_deadline_physics_s=t+.2,last_event_seq=1 if target>=0 else 0,dropped_before_seq=0,
                events=[dict(transition(1,changed,2,deadline=156.15),unity_frame_count=7798)] if target>=0 else []))
            assert route.speed_constraint(o,raw,9.,9.)['reason']=='response_model_observation_only'
        path=LaneChangePath.minimum_jerk(1000.,0.,3.6,60.,1,2,design_speed_mps=9.,t0=156.)
        decision=SimpleNamespace(state='changing',reason='committed',path=path)
        keep=rt.snapshot(o,obs,SimpleNamespace(state='keep',reason='keep'),gov,raw,FirstControl(9.,0.,'FREE_FLOW',0.,False))
        assert keep is not None and not keep['response_departure_selected']
        assert keep['response_signal_policy']=='keep_signal_program' and keep['response_signal_program']==rt.departure_experiment.keep_program()
        keep_result=calculate_response_snapshot(keep)
        assert keep_result['response_signal_program']==asdict(rt.departure_experiment.keep_program())
        rt.departure_experiment.note(decision)
        job=rt.snapshot(o,obs,decision,gov,raw,FirstControl(9.,0.,'FREE_FLOW',0.,False))
        assert job is not None and job['response_departure_selected']
        assert job['response_signal_policy']=='path_completion'
        before=pickle.dumps((o.controller,o.acc_controller,o.acc_sensor,route.yield_runtime.planner))
        result=calculate_response_snapshot(job)
        assert result['role']=='executed_commit' and result['response_departure_experiment_sha256']==rt.departure_experiment.sha256
        assert set(result['forecasts'])=={'open','hold','close'} and not result['qualified_for_admission']
        assert all(b['trace'][-1]['time_s']==pytest.approx(12.) for b in result['forecasts'].values())
        assert before==pickle.dumps((o.controller,o.acc_controller,o.acc_sensor,route.yield_runtime.planner))
        assert rt.qualification is None
        rt.departure_experiment.note(SimpleNamespace(state='cooldown'))
        settling=rt.snapshot(o,obs,SimpleNamespace(state='cooldown',reason='cooldown'),gov,raw,FirstControl(9.,0.,'FREE_FLOW',0.,False))
        assert settling is not None and settling['response_departure_completed']
        assert settling['response_signal_policy']=='cancel_at_source'
        cancelled=calculate_response_snapshot(settling)
        assert cancelled['role']=='executed_keep' and cancelled['response_departure_completed']
        assert all(branch['trace'][-1]['actors'][1]['desired_speed_mps']==9. for branch in cancelled['forecasts'].values())
    finally:
        old.close()
        if old.coordination_runtime in legacy.active_runtimes:legacy.active_runtimes.remove(old.coordination_runtime)


def test_current_road_prohibition_cannot_be_replaced_by_experiment(registered):
    route,_,_=registered;rt,o,raw,obs,_=current(route)
    blocked=rt.admission(o,replace(obs,permitted=True),{},raw,None,{},False)
    assert not blocked.permitted and blocked.mandatory_target_lane is None


@pytest.mark.parametrize('fault',[None,'attribution','hash','native_epoch','gap','road','target'])
def test_scoring_replays_the_independent_permission_and_rejects_forged_intent(registered,fault):
    from tools.departure_experiment_validation import replay_request
    route,_,_=registered;rt,o,raw,obs,p=current(route)
    camera=deepcopy(o._camera_lane_snapshot);camera['road_id']='main'
    admitted=rt.departure_experiment.admission(rt,o,obs,raw)
    assert admitted.permitted
    attribution=deepcopy(rt.departure_experiment.last)
    event=dict(permitted=1,**{'from':1,'to':2},free_flow_mps=9.,lane_width_m=3.6)
    if fault=='attribution':attribution['experiment_permission']=False
    elif fault=='hash':attribution['manifest_sha256']='0'*64
    elif fault=='native_epoch':p['physics_time_s']-=.02;raw['responseDepartureExperimentJson']=json.dumps(p)
    elif fault=='gap':raw['trafficActorStationM'][1]=1045.
    elif fault=='road':event['permitted']=0
    elif fault=='target':event['to']=0
    if fault:
        with pytest.raises(ValueError):replay_request(route.config,raw,camera,event,attribution)
    else:
        proof=replay_request(route.config,raw,camera,event,attribution)
        assert proof['experiment_only'] and not proof['model_qualified'] and not proof['exit_qualified']


def test_two_transition_experiment_schedule_does_not_weaken_original_four_transition_contract():
    from behavior.signal_program import DepartureSignalProgram,KeepSignalProgram
    args=(3,1,2,((60.,2),(195.,-1)),210.)
    with pytest.raises(ValueError):KeepSignalProgram(*args)
    schedule=DepartureSignalProgram(*args)
    assert schedule.intervals(194.9,195.1)==((2,pytest.approx(.1)),(-1,pytest.approx(.1)))


@pytest.mark.parametrize('fault',[None,'missing_source','changed_source','settings'])
def test_recorded_source_adapter_uses_the_actual_recorder_fields(registered,tmp_path,fault):
    from tools.departure_experiment_validation import replay_commit
    route,_,_=registered;rt,o,raw,obs,p=current(route)
    rt.departure_experiment.admission(rt,o,obs,raw)
    camera=deepcopy(o._camera_lane_snapshot);camera['road_id']='main'
    fields={'unityFrameCount':'unity_frame_count','physicsClockJson':'physics_clock_json','speed':'speed',
        'egoAppliedIndicationJson':'ego_applied_indication_json','responseDepartureExperimentJson':'response_departure_experiment_json',
        'trafficActorStationM':'traffic_actor_station_m','trafficActorSpeedMps':'traffic_actor_speed_mps','trafficActorReaction':'traffic_actor_reaction'}
    rec=DataRecorder(str(tmp_path),recording_name='departure-source')
    rec.write_runtime_config_snapshot(route.config)
    rec.close()
    with h5py.File(rec.output_file) as f:
        recorded={k:[f[k][0]] for k in ('meta/runtime_config_json','meta/source_config_json')}
    recorded.update({'control/lane_feedback_json':[json.dumps(camera)],'vehicle/traffic_actor_count':[3]})
    if fault=='missing_source':recorded.pop('meta/source_config_json')
    if fault in ('changed_source','settings'):
        source=json.loads(recorded['meta/source_config_json'][0])
        if fault=='changed_source':source['control']['lateral']['curve_feedforward_bins']=[]
        else:source['behavior']['route_intent']['response_prediction']['departure_experiment_sha256']='0'*64
        recorded['meta/source_config_json']=[json.dumps(source)]
    recorded.update({'vehicle/'+field:[raw[key]] for key,field in fields.items()})
    event=dict(frame=0,permitted=1,**{'from':1,'to':2},length_m=54.,duration_s=6.,lane_width_m=3.6)
    if fault:
        with pytest.raises(ValueError):replay_commit(recorded,event,[dict(departure_experiment=rt.departure_experiment.last)])
    else:
        result=replay_commit(recorded,event,[dict(departure_experiment=rt.departure_experiment.last)])
        assert result['experiment_only']


@pytest.mark.parametrize('fault',[None,'unselected','moving','wrong_policy'])
def test_completion_forecast_uses_the_known_own_cancellation_without_new_authority(fault):
    from tests.test_response_validation import packet
    from tools.response_prediction_validation import project_truth_branch
    p=packet();p.update(response_departure_experiment_sha256='a'*64,response_departure_selected=True,
        response_departure_completed=True,response_signal_policy='cancel_at_source',role='executed_keep')
    for branch in p['forecasts'].values():branch['role']='executed_keep'
    if fault=='unselected':p['response_departure_selected']=False
    elif fault=='moving':p['role']='executed_continuation'
    elif fault=='wrong_policy':p['response_signal_policy']='path_completion'
    if fault:
        with pytest.raises(ValueError):project_truth_branch(p,'open','accepted_command',expected_departure_sha256='a'*64)
    else:
        result=project_truth_branch(p,'open','accepted_command',expected_departure_sha256='a'*64)
        assert result['state']=='shadow' and result['command_authority'] is False
