from copy import deepcopy
from dataclasses import asdict,replace
import hashlib,json,pickle,queue
from pathlib import Path
from types import SimpleNamespace
import pytest,yaml

from av_stack.config import load_config
from av_stack.exit_route import ExitRouteRuntime
from av_stack.signal_experiment import SignalExperiment,base_identity,load_experiment
from behavior.signal_program import KeepSignalProgram
from behavior.response_hypotheses import ConditionalDriver,forecast_all_modes,ResponseDomain
from behavior.driver_response_model import ResponseBounds
from behavior.coordination_evidence import model_identity
from av_stack.lane_change_reference import LaneChangePath
from bridge.client import UnityBridgeClient
from response_prediction_contract import config
from tests.test_response_hypotheses import history,motion
from tests.test_response_integration import settings
from tests.test_response_validation import packet
from tools.export_connected_drive import export
from tools.response_prediction_validation import project_truth_branch

def program():return KeepSignalProgram(3,1,2,((9.95,2),(11.,-1),(12.5,2),(14.,-1)),22.)

@pytest.fixture(scope='module')
def prepared_scene(tmp_path_factory):
    tmp_path=tmp_path_factory.mktemp('keep-signal-scene')
    root=Path(__file__).resolve().parents[1]
    track=tmp_path/'track.yml';track.write_bytes((root/'tests/fixtures/response_signal_keep.yml').read_bytes())
    files=export(track,root/'tests/fixtures/o4_junction_mounted_surface_spec.yml',tmp_path/'assets',requested=False)
    cfg=load_config(files['overlay']);cfg['behavior']['route_intent'].update(yield_behind=False,coordination_mode='off')
    domain=ResponseDomain('traffic/1',(('traffic/0',9.),('traffic/1',9.),('traffic/2',9.)),ResponseBounds(1.5,.75,1.,2.,75.),1.1,.2)
    s=settings(tmp_path,domain,(1,2,1));cfg['behavior']['route_intent']['response_prediction']=s
    return cfg,track

@pytest.fixture
def registered(tmp_path,prepared_scene):
    cfg=deepcopy(prepared_scene[0]);track=prepared_scene[1]
    s=cfg['behavior']['route_intent']['response_prediction']
    value=dict(schema='response_keep_signal_experiment_v1',partition='development',scope='signal_only_no_departure_no_speed_authority',
        case_id='keep-signal-test',track_sha256=hashlib.sha256(track.read_bytes()).hexdigest(),
        surface_sha256=cfg['behavior']['route_intent']['surface_sha256'],domain_sha256=s['domain_sha256'],
        model_identity=base_identity(cfg),program=json.loads(json.dumps(asdict(program()))))
    manifest=tmp_path/'experiment.json';manifest.write_text(json.dumps(value))
    s.update(signal_experiment_path=str(manifest),signal_experiment_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    route=ExitRouteRuntime(cfg,track)
    yield route,manifest,value
    route.close()

def owner_at(runtime,time_s):
    runtime.response_history.last=SimpleNamespace(time_s=time_s,indication=SimpleNamespace(origin='accepted_command'))
    runtime.route.yield_runtime.current_observation=SimpleNamespace(time_s=time_s)
    runtime.route.last_intent=dict(source_available=True)
    return SimpleNamespace(_lane_model=SimpleNamespace(lane_count=3,physical_lane_index=1,target_lane_index=1,lane_change_permitted=False),
        _camera_lane_snapshot=dict(local_candidate_eligible=True,input_physics_time_s=time_s,feedback_deadline_physics_s=time_s+.2,physical_lane_index=1),
        _lane_change_path=None,_lane_change_decision=SimpleNamespace(state='keep'))

def test_real_route_constructs_only_shadow_signal_owner(registered):
    r,_,_=registered;rt=r.coordination_runtime
    assert rt.signal_experiment is not None and rt.qualification is None
    assert not r.yield_runtime.control_enabled and r.track['lane_change_permitted'] is False
    assert rt.model_identity!=base_identity(r.config)
    assert rt.model_configuration['response_signal_experiment_sha256']==rt.signal_experiment.sha256

@pytest.mark.parametrize('time_s,target',[(9.,-1),(9.95,2),(10.,2),(11.,-1),(12.5,2),(14.,-1),(22.,-1),(100.,-1)])
def test_actual_intention_uses_declared_native_clock_and_expiry(registered,time_s,target):
    r,_,_=registered;rt=r.coordination_runtime;o=owner_at(rt,time_s)
    before=pickle.dumps(o);request=rt.indication_request(o)
    assert request['target_lane']==target and request['side']==(1 if target==2 else 0)
    assert request['experiment_owner']=='signal_only_development'
    assert pickle.dumps(o)==before

@pytest.mark.parametrize('fault',['stale','source','epoch','deadline','physical','selected_lane','road','changing','path','history','committed','origin','missing_epoch'])
def test_missing_current_owner_or_camera_support_cancels_experimental_intent(registered,fault):
    r,_,_=registered;rt=r.coordination_runtime;o=owner_at(rt,10.)
    if fault=='stale':o._camera_lane_snapshot['local_candidate_eligible']=False
    elif fault=='source':r.last_intent['source_available']=False
    elif fault=='epoch':rt.route.yield_runtime.current_observation.time_s=9.99
    elif fault=='deadline':o._camera_lane_snapshot['feedback_deadline_physics_s']=9.9
    elif fault=='physical':o._camera_lane_snapshot['physical_lane_index']=2
    elif fault=='selected_lane':o._lane_model.target_lane_index=2
    elif fault=='road':o._lane_model.lane_change_permitted=True
    elif fault=='changing':o._lane_change_decision.state='changing'
    elif fault=='path':o._lane_change_path=object()
    elif fault=='history':rt.response_history.unavailable_reason='missing'
    elif fault=='origin':rt.response_history.last.indication.origin='native_probe'
    elif fault=='missing_epoch':
        o._camera_lane_snapshot['input_physics_time_s']=None
        rt.response_history.last.time_s=r.yield_runtime.current_observation.time_s=None
    else:r.committed=True
    assert rt.indication_request(o)['target_lane']==-1

def test_real_common_command_queue_keeps_deadline_identity_and_controls(registered):
    r,_,_=registered;rt=r.coordination_runtime;o=owner_at(rt,10.)
    feedback=dict(o._camera_lane_snapshot,indication_request=rt.indication_request(o))
    client=UnityBridgeClient.__new__(UnityBridgeClient);client._control_queue=queue.Queue(1);client._control_dropped=0
    client.set_control_command(.125,.2,.05,trace_context=dict(writer='camera',feedback=feedback),feedback_deadline_physics_s=10.2)
    sent=client._control_queue.get_nowait()
    assert sent['indication_target_lane']==2 and sent['indication_side']==1
    assert sent['feedback_deadline_physics_s']==10.2 and sent['trace_session'] and sent['trace_seq']>0
    assert (sent['steering'],sent['throttle'],sent['brake'])==(.125,.2,.05)
    assert 'experiment_owner' not in sent # attribution remains in the normal journal's feedback context

@pytest.mark.parametrize('fault',['bytes','source','world','surface','domain','policy','schema','partition','scope','unknown','lane'])
def test_changed_or_incomplete_experiment_is_rejected(registered,fault):
    r,path,v=registered;settings=r.cfg['response_prediction']
    if fault=='bytes':path.write_text(path.read_text()+' ')
    else:
        if fault=='source':v['model_identity']['python_version']='other'
        elif fault in ('world','surface','domain'):v[{'world':'track_sha256','surface':'surface_sha256','domain':'domain_sha256'}[fault]]='0'*64
        elif fault=='policy':r.config['control']['longitudinal']['max_jerk']+=1
        elif fault=='schema':v['schema']='ordinary_permission'
        elif fault=='partition':v['partition']='independent_holdout'
        elif fault=='scope':v['scope']='departure'
        elif fault=='unknown':v['departure_allowed']=True
        else:v['program']['physical_lane']=0
        path.write_text(json.dumps(v));settings['signal_experiment_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):load_experiment(r,settings)

@pytest.mark.parametrize('fault',['request','yield','coordination','road','probe','enabled'])
def test_experiment_cannot_escape_signal_only_scope(registered,fault):
    r,_,_=registered;s=r.cfg['response_prediction']
    if fault=='request':r.cfg['requested']=True
    elif fault=='yield':r.cfg['yield_behind']=True
    elif fault=='coordination':r.cfg['coordination_mode']='enabled'
    elif fault=='road':r.track['lane_change_permitted']=True
    elif fault=='probe':r.track['driver_signal_probe_lane']=2
    else:s['mode']='enabled'
    with pytest.raises(ValueError):load_experiment(r,s)

@pytest.mark.parametrize('mode',['off','enabled'])
def test_configuration_rejects_experiment_under_another_mode(mode):
    with pytest.raises(ValueError):config(dict(mode=mode,signal_experiment_path='case.json',signal_experiment_sha256='a'*64))

@pytest.mark.parametrize('fault',['unordered','boolean_time','boolean_lane','not_cancelled','nonadjacent','infinite','unknown'])
def test_program_rejects_ambiguous_or_unbounded_controls(fault):
    p=json.loads(json.dumps(asdict(program())))
    if fault=='unordered':p['events'][1][0]=9.
    elif fault=='boolean_time':p['events'][0][0]=True
    elif fault=='boolean_lane':p['target_lane']=True
    elif fault=='not_cancelled':p['events'][-1][1]=2
    elif fault=='nonadjacent':p['target_lane']=1
    elif fault=='infinite':p['end_time_s']=float('inf')
    else:p['throttle']=1.
    with pytest.raises(ValueError):KeepSignalProgram.parse(p)

def test_program_splits_cancellation_inside_a_forecast_step():
    assert program().intervals(10.99,11.01)==((2,pytest.approx(.01)),(-1,pytest.approx(.01)))

def test_private_forecasts_use_known_own_cancellation_and_preserve_all_modes():
    inp,owners=motion();inp=replace(inp,target_lane=1,origin_lane=1,path=LaneChangePath.minimum_jerk(inp.station_m,0.,0.,400.,1,1,design_speed_mps=12.,t0=inp.time_s))
    seeds=history().freeze();before=pickle.dumps((inp,owners,seeds))
    result=forecast_all_modes(inp,seeds,owners=owners,signal_policy='keep_signal_program',signal_program=program(),horizon_s=8.)
    constant=forecast_all_modes(inp,seeds,owners=owners,signal_policy='path_completion',horizon_s=8.)
    assert set(result['forecasts'])=={'open','hold','close'} and result['pruned_modes']==[]
    assert not result['command_authority'] and not result['qualified_for_admission']
    assert result['forecasts']['open']['trace']!=constant['forecasts']['open']['trace']
    assert all(abs(b['trace'][-1]['actors'][1].desired_speed_mps-9.)<1e-6 for b in result['forecasts'].values())
    assert before==pickle.dumps((inp,owners,seeds))

def test_signal_forecast_rejects_lane_change_and_probe_sources():
    inp,_=motion();seed=history().freeze()[0]
    with pytest.raises(ValueError):ConditionalDriver(seed,signal_policy='keep_signal_program',signal_program=program()).bind(inp)
    with pytest.raises(ValueError):ConditionalDriver(replace(seed,signal_origin='native_probe'),signal_policy='keep_signal_program',signal_program=program())
    with pytest.raises(ValueError):ConditionalDriver(seed,signal_policy='keep_signal_program')

@pytest.mark.parametrize('fault',[None,'hash','program','policy','origin','unregistered'])
def test_grader_requires_prebound_own_signal_policy(fault):
    p=packet();pr=json.loads(json.dumps(asdict(program())))
    p.update(response_signal_policy='keep_signal_program',response_signal_program=deepcopy(pr),response_signal_experiment_sha256='a'*64)
    if fault=='hash':p['response_signal_experiment_sha256']='b'*64
    elif fault=='program':p['response_signal_program']['events'][1][0]+=.1
    elif fault=='policy':p['response_signal_policy']='path_completion'
    elif fault=='origin':p['response_signal_origin']='native_probe'
    if fault:
        with pytest.raises(ValueError):project_truth_branch(p,'open','accepted_command',expected_experiment_sha256=None if fault=='unregistered' else 'a'*64,expected_program=pr)
    else:assert project_truth_branch(p,'open','accepted_command',expected_experiment_sha256='a'*64,expected_program=pr)['graded_truth_branch']=='open'


from tests.test_exit_coordination_runtime import scene as legacy_scene

def test_actual_route_snapshot_carries_program_to_complete_background_forecast(registered,legacy_scene):
    from tests import test_exit_coordination_runtime as legacy
    from tests.test_physics_clock import snapshot
    from tests.test_response_observation import transition
    from behavior.coordinated_prediction import FirstControl
    from av_stack.response_prediction import calculate_response_snapshot
    old,o,raw,gov,obs,_,_=legacy.inputs(legacy_scene)
    try:
        r,_,_=registered;rt=r.coordination_runtime;o._exit_route_runtime=r
        o._lane_model.lane_change_permitted=False;o._lane_model.target_lane_index=1
        o._lane_change_path=None;o._lane_change_decision=SimpleNamespace(state='keep')
        o.config=r.config;o.safety_config=r.config['safety']
        for i in range(10):rt.note_command(9.5+.05*i,dict(throttle=.02,brake=0.))
        raw.update(speed=12.,trafficActorStationM=[1500.,350.,180.],trafficActorSpeedMps=[9.]*3,trafficActorReaction=[1.]*3)
        for t,frame,target,changed in [(9.9,495,-1,0.),(10.,500,2,9.95)]:
            o._camera_lane_snapshot.update(input_physics_time_s=t,physical_lane_index=1,
                mean=[400.-12*(10.-t),0.,0.,0.],state=dict(time_s=t),feedback_deadline_physics_s=t+.2)
            raw.update(unityFrameCount=frame,physicsClockJson=snapshot('vehicle',-1,frame,t))
            raw['egoAppliedIndicationJson']=json.dumps(dict(schema='native_applied_indication_v1',physics_time_s=t,unity_frame_count=frame,
                target_lane=target,side=1 if target>=0 else 0,episode_start_physics_s=changed if target>=0 else -1,
                state_change_physics_s=changed,origin='accepted_command',accepted=True,source_fresh=True,trace_session='session',trace_seq=frame,
                feedback_deadline_physics_s=t+.2,last_event_seq=1 if target>=0 else 0,dropped_before_seq=0,
                events=[dict(transition(1,changed,2,deadline=10.15),unity_frame_count=498)] if target>=0 else []))
            assert r.speed_constraint(o,raw,12.,12.)['reason']=='response_model_observation_only'
        first=FirstControl(12.,0.,'FREE_FLOW',0.,False)
        obs=replace(obs,speed_mps=12.)
        job=rt.snapshot(o,obs,SimpleNamespace(state='keep',reason='keep'),gov,raw,first)
        assert job is not None and job['response_signal_policy']=='keep_signal_program'
        assert job['response_signal_program']==program()
        before=pickle.dumps((o.controller,o.acc_controller,o.acc_sensor,r.yield_runtime.planner))
        result=calculate_response_snapshot(job)
        assert result['response_signal_experiment_sha256']==rt.signal_experiment.sha256
        assert result['response_signal_program']==asdict(program())
        assert result['response_signal_origin']=='accepted_command' and result['role']=='executed_keep'
        assert set(result['forecasts'])=={'open','hold','close'} and not result['qualified_for_admission']
        assert before==pickle.dumps((o.controller,o.acc_controller,o.acc_sensor,r.yield_runtime.planner))
        assert rt.snapshot(o,obs,SimpleNamespace(state='changing',reason='tracking'),gov,raw,first) is None
        assert rt.qualification is None and not r.yield_runtime.control_enabled
    finally:
        old.close()
        if old.coordination_runtime in legacy.active_runtimes:legacy.active_runtimes.remove(old.coordination_runtime)
