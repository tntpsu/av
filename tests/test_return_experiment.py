"""Real route/source/planner integration for explicit development withdrawal."""
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
import math
from types import SimpleNamespace

import pytest

from av_stack.exit_route import ExitRouteRuntime
from av_stack.lane_change_reference import LaneChangePath
from av_stack.return_experiment import SCHEMA, SCOPE, load_experiment
from av_stack.signal_experiment import base_identity
from av_stack.departure_experiment import digest
from behavior.lane_change import LaneChangeCancellation, LaneChangePlanner
from response_prediction_contract import config
from tests.test_departure_experiment import departure_scene, registered as parent_registered, current
from tests.test_signal_experiment import prepared_scene
from tests.test_return_support import source_and_motion


@pytest.fixture
def registered(tmp_path, parent_registered):
    parent_route, _, _ = parent_registered
    cfg = deepcopy(parent_route.config)
    settings = cfg['behavior']['route_intent']['response_prediction']
    base = base_identity(cfg)
    parent = parent_route.coordination_runtime.departure_experiment
    value = dict(schema=SCHEMA, partition='development', scope=SCOPE, case_id='return-test',
        departure_manifest_sha256=parent.sha256, track_sha256=parent_route.track_sha256,
        surface_sha256=parent_route.cfg['surface_sha256'], domain_sha256=settings['domain_sha256'],
        model_config_sha256=base['config_sha256'], model_sources_sha256=digest(base['source_sha256']),
        native_tree=parent.value['native_tree'], request_condition='resolved_reachable')
    path = tmp_path/'return.json'; path.write_text(json.dumps(value))
    settings.update(return_experiment_path=str(path), return_experiment_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    route = ExitRouteRuntime(cfg, parent_route.track_path)
    try:
        yield route, path, value
    finally:
        route.close()


def active(route, progress=6/46):
    rt, owner, raw, obs, receipt = current(route, 158.)
    camera, _, _, _ = source_and_motion()
    station=1000.+progress*46.
    camera.update(input_physics_time_s=obs.t, feedback_deadline_physics_s=obs.t+.2,
        observation_time_s=obs.t-.02, observation_frame_id=7898, physical_lane_index=1)
    camera['mean'][0]=station
    camera['state'].update(time_s=obs.t, observation_time_s=obs.t-.02,
        observation_frame_id=7898, measurement_age_s=obs.t-(obs.t-.02))
    owner._camera_lane_snapshot.update(camera)
    owner._lane_reference_source_used='camera_lane_map_context_change_path'
    planner=LaneChangePlanner(route.lane_cfg)
    planner.state='changing';planner.origin_lane=1;planner.target=2
    planner.path=LaneChangePath.minimum_jerk(1000.,0.,3.6,46.,1,2,design_speed_mps=9.,t0=157.)
    # The late negative control needs a correspondingly measured body state.
    if progress>.2:
        offset=planner.path.offset(station)
        body=.04;course=planner.path.heading_rad(station)
        vy=9.*math.sin(body-course)
        camera=owner._camera_lane_snapshot
        camera['mean'][1:]=[offset,body,vy]
        camera['state'].update(road_offset_right_m=offset,body_heading_world_right_rad=body,
            body_heading_reference_right_rad=body,course_heading_reference_right_rad=course,
            lateral_velocity_body_left_mps=vy)
    owner._lane_change_planner=planner;owner._lane_change_path=planner.path
    owner._lane_change_decision=SimpleNamespace(state='changing',path=planner.path)
    owner._lane_model.target_lane_index=2
    rt.departure_experiment.committed=True
    receipt.update(committed=True,new_departure_allowed=False)
    raw['responseDepartureExperimentJson']=json.dumps(receipt)
    obs=replace(obs, station_m=station, current_target=2)
    return rt,owner,raw,obs,receipt


def step(rt, owner, raw, obs):
    admitted=rt.admission(owner,obs,{},raw,None,{},True)
    decision=owner._lane_change_planner.step(admitted)
    rt.route.after_decision(decision)
    rt.route.note_decision(owner._lane_change_planner,admitted,decision,True,{})
    return admitted,decision


def test_loader_binds_child_to_parent_and_actual_model_identity(registered):
    route,_,_=registered;rt=route.coordination_runtime
    assert rt.return_experiment is not None and rt.qualification is None
    assert rt.model_configuration['response_return_experiment_sha256']==rt.return_experiment.sha256
    assert base_identity(route.config)!=rt.model_identity
    assert not route.yield_runtime.speed_control_active


def test_current_verified_intent_reaches_actual_planner_without_model_vote_or_fake_hazard(registered):
    route,_,_=registered;rt,owner,raw,obs,_=active(route)
    admitted,decision=step(rt,owner,raw,obs)
    assert type(admitted.cancellation) is LaneChangeCancellation,rt.return_experiment.last
    assert decision.reason=='cancelled_by_request' and decision.state=='abort'
    assert decision.safety_margin_mps2>0 and decision.target_lane==1
    evidence=route.last_intent['return_experiment']
    assert evidence['planner_result']['accepted'] is True
    assert evidence['source_sha256']==digest(evidence['source'])
    assert evidence['request']['path_sha256']==LaneChangeCancellation.path_digest(owner._lane_change_path)
    assert evidence['model_qualification'] is False and evidence['future_lateral_dynamics_qualified'] is False
    assert evidence['source']['separation']['state']=='kinematically_separated'
    assert evidence['source']['measured_support']['qualified_for_admission'] is False
    owner._lane_change_decision=decision
    assert rt.indication_request(owner)['target_lane']==-1
    # One-shot issuance never forces another cancellation or mutates recovery.
    later=rt.admission(owner,admitted,{},raw,None,{},True)
    assert later.cancellation is None and rt.return_experiment.last['result']=='already_issued'


def test_geometrically_late_intent_is_recorded_but_planner_keeps_original_continuation(registered):
    route,_,_=registered;rt,owner,raw,obs,_=active(route,.35)
    rt.return_experiment.value['request_condition']='resolved_unreachable'
    original=owner._lane_change_path
    admitted,decision=step(rt,owner,raw,obs)
    assert admitted.cancellation is not None,rt.return_experiment.last
    assert decision.state=='changing' and decision.reason=='committed_past_abort_point'
    assert decision.path==original and decision.target_lane==2
    assert not route.last_intent['return_experiment']['planner_result']['accepted']


@pytest.mark.parametrize('fault',['camera_stale','deadline','camera_epoch','native_hash','native_epoch',
    'native_frame','native_bounds','native_uncommitted','own_speed','actor_speed','missing_actor',
    'near_actor','path_owner','physical_lane','body_clock','covariance','course','no_native_signal',
    'road_permission','regime','curve_chart','wrong_station','wrong_speed','parent_uncommitted','lane_width','camera_chart'])
def test_corrupt_or_unsupported_current_source_has_identical_ordinary_continuation(registered,fault):
    route,_,_=registered;rt,owner,raw,obs,receipt=active(route)
    if fault=='camera_stale':owner._camera_lane_snapshot['local_candidate_eligible']=False
    elif fault=='deadline':owner._camera_lane_snapshot['feedback_deadline_physics_s']=157.
    elif fault=='camera_epoch':owner._camera_lane_snapshot['input_physics_time_s']-=.02
    elif fault=='native_hash':receipt['manifest_sha256']='0'*64
    elif fault=='native_epoch':receipt['physics_time_s']-=.02
    elif fault=='native_frame':receipt['unity_frame_count']-=1
    elif fault=='native_bounds':receipt['violations']=1
    elif fault=='native_uncommitted':receipt['committed']=False
    elif fault=='own_speed':raw['speed']=14.
    elif fault=='actor_speed':raw['trafficActorSpeedMps'][1]=11.
    elif fault=='missing_actor':raw['trafficActorStationM'].pop()
    elif fault=='near_actor':raw['trafficActorStationM'][1]=1010.
    elif fault=='path_owner':owner._lane_change_path=replace(owner._lane_change_path,y1=3.7)
    elif fault=='physical_lane':owner._camera_lane_snapshot['physical_lane_index']=2
    elif fault=='body_clock':raw['physicsClockJson']='invalid'
    elif fault=='covariance':owner._camera_lane_snapshot['covariance'][1][1]=-1.
    elif fault=='course':owner._camera_lane_snapshot['state']['course_observable']=False
    elif fault=='no_native_signal':raw['egoAppliedIndicationJson']='invalid'
    elif fault=='road_permission':owner._lane_model.lane_change_permitted=False
    elif fault=='regime':obs=replace(obs,regime_is_lmpc=False)
    elif fault=='curve_chart':route.estimator.inner.road_id='exit'
    elif fault=='wrong_station':obs=replace(obs,station_m=obs.station_m+.01)
    elif fault=='wrong_speed':obs=replace(obs,speed_mps=9.01)
    elif fault=='lane_width':obs=replace(obs,lane_width_m=3.7)
    elif fault=='camera_chart':owner._camera_lane_snapshot['road_id']='exit'
    else:rt.departure_experiment.committed=False
    raw['responseDepartureExperimentJson']=json.dumps(receipt)
    baseline=deepcopy(owner._lane_change_planner).step(obs)
    admitted,decision=step(rt,owner,raw,obs)
    assert admitted.cancellation is None,rt.return_experiment.last
    assert not rt.return_experiment.issued
    for key,value in vars(baseline).items():
        actual=getattr(decision,key)
        assert math.isnan(actual) if isinstance(value,float) and math.isnan(value) else actual==value


@pytest.mark.parametrize('fault',['outward_position','outward_speed','uncertainty','nominal_clearance','disabled'])
def test_no_fixed_trigger_when_measured_motion_or_return_support_is_absent(registered,fault):
    route,_,_=registered;rt,owner,raw,obs,_=active(route)
    camera=owner._camera_lane_snapshot
    if fault=='outward_position':camera['mean'][1]=camera['state']['road_offset_right_m']=.01
    elif fault=='outward_speed':
        camera['mean'][2:]=[0.,0.]
        camera['state'].update(body_heading_world_right_rad=0.,body_heading_reference_right_rad=0.,
            course_heading_reference_right_rad=0.,lateral_velocity_body_left_mps=0.)
    elif fault=='uncertainty':camera['state']['position_sigma_m']=.1
    elif fault=='disabled':rt.return_experiment.value['request_condition']='disabled'
    else:
        rt,owner,raw,obs,_=active(route,.35)
    admitted,_=step(rt,owner,raw,obs)
    assert admitted.cancellation is None and not rt.return_experiment.issued


@pytest.mark.parametrize('fault',['hash','parent','source','model','track','surface','native','scope',
    'partition','unknown','condition','case_id','duplicate'])
def test_manifest_rejects_foreign_identity_and_authority_extensions(registered,fault):
    route,path,value=registered;v=deepcopy(value);s=route.cfg['response_prediction']
    if fault=='hash':s['return_experiment_sha256']='0'*64
    elif fault=='parent':v['departure_manifest_sha256']='0'*64
    elif fault=='source':v['model_sources_sha256']='0'*64
    elif fault=='model':v['model_config_sha256']='0'*64
    elif fault=='track':v['track_sha256']='0'*64
    elif fault=='surface':v['surface_sha256']='0'*64
    elif fault=='native':v['native_tree']='0'*40
    elif fault=='scope':v['scope']='production'
    elif fault=='partition':v['partition']='qualification'
    elif fault=='unknown':v['return_authorized']=True
    elif fault=='condition':v['request_condition']='at_0.84_seconds'
    elif fault=='case_id':v['case_id']='x'*129
    if fault!='hash':
        text=json.dumps(v)
        if fault=='duplicate':text=text[:-1]+',"schema":"'+SCHEMA+'"}'
        path.write_text(text);s['return_experiment_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):load_experiment(route,s,route.coordination_runtime.departure_experiment)


@pytest.mark.parametrize('fault',['no_parent','enabled','half_pair','wrong_hash','other_owner'])
def test_settings_require_child_to_stay_with_sole_shadow_departure_owner(registered,fault):
    route,_,_=registered;s=deepcopy(route.cfg['response_prediction'])
    if fault=='no_parent':s.pop('departure_experiment_path');s.pop('departure_experiment_sha256')
    elif fault=='enabled':s['mode']='enabled';s['qualification_path']='x'
    elif fault=='half_pair':s.pop('return_experiment_path')
    elif fault=='wrong_hash':s['return_experiment_sha256']='future'
    else:s.update(signal_experiment_path='x',signal_experiment_sha256='a'*64)
    with pytest.raises(ValueError):config(s)


def test_exact_departure_and_return_paths_survive_both_real_writer_contexts(registered):
    from av_stack.orchestrator import AVStack
    from control_trace import ControlJournal
    route,_,_=registered;rt,owner,raw,obs,_=active(route)
    owner.config=route.config
    owner._exit_route_runtime=route
    owner.bridge=SimpleNamespace(require_new_camera_prefetch_frames=False)
    journal=ControlJournal('return-source-test')
    original=owner._lane_change_path.to_dict()
    before=AVStack._camera_lane_trace_context(owner,'camera',raw)
    assert before['feedback']['executed_lane_change_path']==original
    admitted,decision=step(rt,owner,raw,obs)
    owner._lane_change_decision=decision;owner._lane_change_path=decision.path
    for writer in ('camera','interframe'):
        context=AVStack._camera_lane_trace_context(owner,writer,raw)
        feedback=context['feedback']
        assert feedback['executed_lane_change_path']==decision.path.to_dict()
        assert feedback['purpose_cancellation_request_id']==admitted.cancellation.request_id
        assert feedback['return_experiment_sha256']==rt.return_experiment.sha256
        assert feedback['indication_request']['target_lane']==-1
        journal.enqueue(dict(steering=.01,throttle=.1,brake=0.),context)
    owner._lane_change_path=None
    events=json.loads(journal.drain_json())['events']
    assert all(e['source']['feedback']['executed_lane_change_path']['two_phase'] is True for e in events)
