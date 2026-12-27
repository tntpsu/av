"""Production route wiring and source-bound response candidates."""
from copy import deepcopy
from dataclasses import replace
import hashlib,json,pickle,time
from pathlib import Path
from types import SimpleNamespace

import pytest,yaml

from av_stack.config import load_config
from av_stack.exit_route import ExitRouteRuntime
from av_stack.response_prediction import calculate_response_snapshot
from behavior.coordinated_prediction import FirstControl
from behavior.coordinated_assessment import ErrorEnvelope
from behavior.coordination_evidence import QualifiedEnvelope
from behavior.response_evidence import ORIGINAL_POLICY
from behavior.response_hypotheses import ResponseDomain
from behavior.driver_response_model import ResponseBounds
from behavior.response_observation import decode_observation
from response_prediction_contract import load_domain
from tools.export_connected_drive import export
from tests import test_exit_coordination_runtime as legacy
from tests.test_physics_clock import snapshot
from tests.test_response_integration import settings,actual_first
from tests.test_response_observation import transition
legacy_scene=legacy.scene


@pytest.fixture(scope='module')
def scene(tmp_path_factory):
    temp=tmp_path_factory.mktemp('response-route');root=Path(__file__).resolve().parents[1]
    track=yaml.safe_load((root/'tracks/exits/o4_yield_behind_exit.yml').read_text())
    for a in track['traffic_actors']:a['speed_profile']=dict(type='constant',speed_mps=9.)
    track['traffic_actors'][20]['gap_response_mode']='close'
    path=temp/'track.yml';path.write_text(yaml.safe_dump(track,sort_keys=False))
    files=export(path,root/'tests/fixtures/o4_junction_mounted_surface_spec.yml',temp/'assets',request_station_m=400.)
    cfg=load_config(files['overlay']);cfg['behavior']['route_intent']['yield_behind']=False
    cfg['perception']['lane_feedback']['observer']['max_unobserved_s']=.2
    domain=ResponseDomain('traffic/20',tuple(('traffic/'+str(i),9.) for i in range(24)),ResponseBounds(1.5,.75,1.,2.,75.),1.1,.2)
    cfg['behavior']['route_intent']['response_prediction']=settings(temp,domain,tuple(a['lane'] for a in track['traffic_actors']))
    return cfg,path


def setup(scene,legacy_scene):
    _,owner,raw,gov,obs,planner,_=legacy.inputs(legacy_scene)
    r=ExitRouteRuntime(deepcopy(scene[0]),scene[1]);owner._exit_route_runtime=r
    for i in range(10):r.coordination_runtime.note_command(9.5+.05*i,dict(throttle=.02,brake=0.))
    owner.config=r.config;owner.safety_config=r.config['safety']
    owner.speed_governor.speed_planner.reset(12.,timestamp=10.)
    for _ in range(100):
        owner.controller.longitudinal_controller.compute_control(current_speed=12.,reference_velocity=12.,dt=.05,current_curvature=0.)
    raw.update(speed=12.,trafficActorStationM=[1500+50*i for i in range(24)],trafficActorSpeedMps=[9.]*24)
    raw['trafficActorStationM'][20]=350.
    obs=replace(obs,speed_mps=12.)
    owner._camera_lane_snapshot.update(input_physics_time_s=9.9,physical_lane_index=1)
    for t,frame,target,changed in [(9.9,295,-1,0.),(10.,300,2,9.95)]:
        owner._camera_lane_snapshot.update(input_physics_time_s=t,mean=[400-12*(10-t),0.,0.,0.],state=dict(time_s=t))
        raw.update(unityFrameCount=frame,physicsClockJson=snapshot('vehicle',-1,frame,t))
        raw['egoAppliedIndicationJson']=json.dumps(dict(schema='native_applied_indication_v1',physics_time_s=t,unity_frame_count=frame,
            target_lane=target,side=1 if target>=0 else 0,episode_start_physics_s=changed if target>=0 else -1,
            state_change_physics_s=changed,origin='accepted_command',accepted=True,source_fresh=True,trace_session='session',trace_seq=frame,
            feedback_deadline_physics_s=t+.2,last_event_seq=1 if target>=0 else 0,dropped_before_seq=0,
            events=[dict(transition(1,changed,2,deadline=10.15),unity_frame_count=298)] if target>=0 else []))
        assert r.speed_constraint(owner,raw,12.,12.)['reason']=='response_model_observation_only'
    owner._camera_lane_snapshot['feedback_deadline_physics_s']=20.
    gov.update(final_longitudinal_owner_code='speed_governor',final_longitudinal_target_mps=12.,planned_accel=0.)
    return r,owner,raw,gov,obs


@pytest.fixture(autouse=True)
def close_legacy_observers():
    yield
    for runtime in legacy.active_runtimes:runtime.close()
    legacy.active_runtimes.clear()


def test_real_route_factory_uses_kinematics_adapter_and_emits_applied_intent(scene,legacy_scene):
    r,o,raw,gov,obs=setup(scene,legacy_scene);runtime=r.coordination_runtime
    assert runtime.qualification is None and not r.yield_runtime.control_enabled
    assert runtime.indication_request(o)==dict(schema='lane_indication_request_v1',target_lane=2,side=1,lane_count=3)
    first=FirstControl(12.,0.,'FREE_FLOW',0.,False)
    job=runtime.snapshot(o,obs,SimpleNamespace(state='keep',reason='keep'),gov,raw,first)
    assert job is not None and job['role']=='executed_keep'
    before=pickle.dumps((o.controller,o.acc_controller,o.acc_sensor,r.yield_runtime.planner))
    result=calculate_response_snapshot(job)
    assert set(result['forecasts'])=={'open','hold','close'} and result['role']=='executed_keep'
    assert result['schema_version']=='coupled_motion_prediction_v1' and result['command_authority'] is False
    assert before==pickle.dumps((o.controller,o.acc_controller,o.acc_sensor,r.yield_runtime.planner))


@pytest.mark.parametrize('fault',[None,'private_poison','source_changed','wrong_command','camera_bound','expired','no_request','native_missing','native_stale','native_bounds','display_scoped_valid','display_support_lost','display_observation_stale','display_profile_foreign'])
def test_qualified_unit_candidate_uses_staging_and_fails_closed(scene,legacy_scene,fault):
    r,o,raw,gov,obs=setup(scene,legacy_scene);runtime=r.coordination_runtime
    # Synthetic receipt is unit-test-only. The constructor still requires the
    # complete independent receipt and native guard is not bypassed here.
    runtime.qualification=QualifiedEnvelope(ErrorEnvelope(**ORIGINAL_POLICY),'a'*64,{},6.,13.,15.)
    from behavior.response_native_qualification import NativeQualification
    from tests.test_response_native_qualification import native_packet
    from behavior.coordination_evidence import digest
    runtime.native_qualification=NativeQualification('a'*64,dict(native_tree='b'*40,
        domain_sha256=runtime.settings['domain_sha256'],model_config_sha256=runtime.model_identity['config_sha256'],
        model_sources_sha256=digest(runtime.model_identity['source_sha256']),actor_speed_upper_mps=[15.1]*24))
    raw['responseQualificationJson']=json.dumps(native_packet(runtime.native_qualification))
    if fault and fault.startswith('display_'):
        from dataclasses import replace
        from behavior.response_operating_profile import DISPLAY_ON_PROFILE
        runtime.native_qualification=replace(runtime.native_qualification,operating_profile=DISPLAY_ON_PROFILE)
        p=json.loads(raw['responseQualificationJson'])
        p.update(operating_profile_sha256=digest(DISPLAY_ON_PROFILE),operating_support_valid=True,
            operating_observation_seq=2,operating_observation_age_s=.02)
        if fault=='display_support_lost':p['operating_support_valid']=False
        elif fault=='display_observation_stale':p['operating_observation_age_s']=.200001
        elif fault=='display_profile_foreign':p['operating_profile_sha256']='0'*64
        raw['responseQualificationJson']=json.dumps(p)
    first=FirstControl(12.,0.,'FREE_FLOW',0.,False)
    keep=runtime.snapshot(o,obs,SimpleNamespace(state='keep',reason='keep'),gov,raw,first)
    command=actual_first(keep);source=lambda:True;deadline=time.monotonic()+10
    if fault=='private_poison':raw.update(trafficActorDesiredSpeedMps=[float('nan')],trafficDriverResponseAuditJson='invalid')
    elif fault=='source_changed':source=lambda:False
    elif fault=='wrong_command':command['brake']+=.1
    elif fault=='camera_bound':o._camera_lane_snapshot['covariance'][0][0]=1.
    elif fault=='expired':deadline=0
    elif fault=='no_request':r.last_intent['requested']=False
    elif fault=='native_missing':raw.pop('responseQualificationJson')
    elif fault=='native_stale':
        p=json.loads(raw['responseQualificationJson']);p['physics_time_s']=9.98;raw['responseQualificationJson']=json.dumps(p)
    elif fault=='native_bounds':
        p=json.loads(raw['responseQualificationJson']);p['bounds_valid']=False;raw['responseQualificationJson']=json.dumps(p)
    result=runtime.admission(o,obs,gov,raw,None,None,True,first_control=first,actual_command=command,current_source=source,deadline_wall_s=deadline)
    if fault in (None,'private_poison','display_scoped_valid'):
        assert runtime.assessment['result']=='pass',json.dumps(runtime.assessment,indent=2)
        assert result.coordinated_timing is not None and set(runtime.assessment['branches'])=={'open','hold','close'}
    else:
        assert runtime.assessment['result']!='pass' and result.coordinated_timing is None
        assert result.coordinated_departure_required


@pytest.mark.parametrize('state',['changing','abort'])
def test_display_loss_does_not_replace_the_existing_active_maneuver_owner(scene,legacy_scene,state):
    r,owner,raw,gov,observation=setup(scene,legacy_scene)
    owner._lane_change_decision=SimpleNamespace(state=state)
    raw['responseQualificationJson']=''
    result=r.coordination_runtime.admission(owner,observation,gov,raw,None,None,True)
    assert result is observation and owner._lane_change_decision.state==state


def test_advice_cannot_start_when_actual_signal_history_is_missing(scene,legacy_scene):
    r,o,raw,gov,obs=setup(scene,legacy_scene);raw['egoAppliedIndicationJson']=''
    assert r.speed_constraint(o,raw,12.,12.)['state']=='unavailable'
    guarded=r.coordination_runtime.admission(o,obs,gov,raw,None,None,True)
    assert guarded.coordinated_departure_required and guarded.coordinated_timing is None


def test_native_future_script_cannot_be_used_as_static_base_prior(scene,legacy_scene):
    from av_stack.response_prediction import ResponseYieldRuntime
    r,o,raw,gov,obs=setup(scene,legacy_scene)
    r.track['traffic_actors'][20]['speed_profile']=dict(type='accel_at_time',accel_at_time_s=100.,accel_to_speed_mps=3.)
    with pytest.raises(ValueError,match='constant-base'):ResponseYieldRuntime(r)


def test_actual_confirmation_and_staging_ignore_every_native_preference_proxy(scene,legacy_scene):
    from av_stack.exit_coordination import StagedAdmission
    r,o,raw,gov,obs=setup(scene,legacy_scene);runtime=r.coordination_runtime
    expected=runtime.planner_traffic(raw);fingerprint=StagedAdmission.fingerprint(o,raw)
    raw.update(trafficActorDesiredSpeedMps=[float('nan')],gtLaneDesiredSpeedSchema=True,
        gtLaneLeaderDesiredSpeedMps='invalid',gtLaneFollowerDesiredSpeedMps=[float('nan')],
        trafficDriverResponseObservationJson='malformed',trafficDriverResponseAuditJson='secret')
    assert runtime.planner_traffic(raw)==expected
    assert StagedAdmission.fingerprint(o,raw)==fingerprint
    assert expected.follower(2).desired_speed_mps==9.


def test_shadow_flag_cannot_enable_live_response_speed_preparation(scene):
    cfg=deepcopy(scene[0]);cfg['behavior']['route_intent']['yield_behind']=True
    r=ExitRouteRuntime(cfg,scene[1])
    assert r.coordination_runtime.qualification is None and not r.yield_runtime.control_enabled


@pytest.mark.parametrize('owner',[SimpleNamespace(),SimpleNamespace(_lane_model=None,_camera_lane_snapshot=None)])
def test_startup_without_a_lane_model_cannot_crash_common_command_metadata(owner):
    from av_stack.response_prediction import ResponseCoordinationRuntime
    runtime=ResponseCoordinationRuntime.__new__(ResponseCoordinationRuntime)
    assert runtime.indication_request(owner) is None


def test_an_old_response_epoch_cannot_start_fresh_intention(scene,legacy_scene):
    r,o,raw,gov,obs=setup(scene,legacy_scene)
    assert r.coordination_runtime.indication_request(o)['target_lane']==2
    r.yield_runtime.unavailable('lost_current_source')
    assert r.coordination_runtime.indication_request(o)['target_lane']==-1


def test_current_idle_source_is_not_scored_against_an_unannounced_future_signal(scene,legacy_scene):
    from behavior.response_hypotheses import ResponseHistory
    r,o,raw,gov,obs=setup(scene,legacy_scene);runtime=r.coordination_runtime
    old=runtime.response_history.last
    indication=replace(old.indication,target_lane=-1,side=0,episode_start_s=None,change_time_s=0.,
        last_event_seq=0,dropped_before_seq=0,events=())
    h=ResponseHistory(runtime.domain);h.update(replace(old,indication=indication));runtime.response_history=h
    job=runtime.snapshot(o,obs,SimpleNamespace(state='keep',reason='keep'),gov,raw,FirstControl(12.,0.,'FREE_FLOW',0.,False))
    assert job is None and runtime.last['reason']=='no_current_indication_or_response_episode'


def test_executed_recovery_forecast_cancels_intention_at_its_source(scene,legacy_scene):
    from behavior.lane_change import abort_reachable,change_duration_s
    from av_stack.lane_change_reference import LaneChangePath
    r,o,raw,gov,obs=setup(scene,legacy_scene)
    path=LaneChangePath.minimum_jerk(390.,0.,3.6,65.,1,2,design_speed_mps=12.,t0=9.)
    _,remaining=change_duration_s(r.lane_cfg,3.6,12.,None)
    reachable,_,_,back=abort_reachable(r.lane_cfg,path,obs.station_m,0.,1,3.6,12.,remaining,t=obs.t)
    assert reachable
    decision=SimpleNamespace(state='abort',reason='aborted_follower',path=back)
    job=r.coordination_runtime.snapshot(o,obs,decision,gov,raw,FirstControl(12.,0.,'FREE_FLOW',0.,False))
    assert job['role']=='executed_recovery' and job['response_signal_policy']=='cancel_at_source'


def test_executed_path_records_measured_return_source_only_in_private_worker(scene,legacy_scene,monkeypatch):
    from av_stack.lane_change_reference import LaneChangePath
    import av_stack.response_prediction as module
    from tests.test_return_support import source_and_motion
    r,o,raw,gov,obs=setup(scene,legacy_scene);runtime=r.coordination_runtime
    camera,_,_,_=source_and_motion()
    camera['mean']=[obs.station_m,0.,0.,0.]
    camera.update(own_horizontal_speed_mps=obs.speed_mps,input_physics_time_s=obs.t,
        feedback_deadline_physics_s=obs.t+.2,observation_time_s=obs.t-.02)
    camera.pop('privileged_lateral_feedback_used')
    camera['state'].update(time_s=obs.t,observation_time_s=obs.t-.02,
        measurement_age_s=obs.t-(obs.t-.02),road_offset_right_m=0.,
        body_heading_world_right_rad=0.,body_heading_reference_right_rad=0.,
        course_heading_reference_right_rad=0.,lateral_velocity_body_left_mps=0.)
    o._camera_lane_snapshot=camera;o._lane_reference_source_used='camera_lane_map_context_change_path'
    path=LaneChangePath.minimum_jerk(obs.station_m,0.,3.6,64.,1,2,design_speed_mps=12.,t0=obs.t)
    decision=SimpleNamespace(state='changing',reason='committed',path=path)
    original=module.assess_return_source
    def forbid_live_assessment(*args,**kwargs):raise AssertionError('Return geometry ran on live capture path')
    monkeypatch.setattr(module,'assess_return_source',forbid_live_assessment)
    job=runtime.snapshot(o,obs,decision,gov,raw,FirstControl(12.,0.,'FREE_FLOW',0.,False))
    assert 'return_source_input' in job
    before=pickle.dumps((o.controller,o.acc_controller,o.acc_sensor,r.yield_runtime.planner))
    saved=deepcopy(job['return_source_input'])
    camera['mean'][1]=99.
    assert job['return_source_input']==saved
    monkeypatch.setattr(module,'assess_return_source',original)
    observed=calculate_response_snapshot(job)
    support=observed.pop('return_source_support')
    assert support['state']=='current_source_observed',support
    assert not support['command_authority'] and support['source']['mean'][1]==0.
    assert set(observed['forecasts'])=={'open','hold','close'}
    corrupted=dict(job,return_source_input=deepcopy(job['return_source_input']))
    corrupted['return_source_input']['camera']['covariance'][0][0]=-1.
    invalid=calculate_response_snapshot(corrupted)
    assert invalid.pop('return_source_support')['state']=='unavailable'
    assert observed==invalid
    assert before==pickle.dumps((o.controller,o.acc_controller,o.acc_sensor,r.yield_runtime.planner))
    r.close()
