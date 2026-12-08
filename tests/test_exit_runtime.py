"""Active exit inputs, authority, duplicate epochs and portable source contracts."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import hashlib,json
import h5py,numpy as np,pytest,yaml
from av_stack.exit_route import ExitRouteRuntime
from behavior.route_intent import TrafficCoverage
from route_execution_contract import resolved_exit_config,validate_exit_row
from tools.export_connected_drive import export
from tools.exit_execution import recorded_network,independent_chart_offsets
from tools.route_intent import analyze_route_intent
from tests.test_physics_clock import snapshot


@pytest.fixture(scope='module')
def assets(tmp_path_factory):
    root=Path(__file__).resolve().parents[1]
    temp=tmp_path_factory.mktemp('connected-exit')
    track=root/'tracks/exits/o4_curved_exit.yml'
    result=export(track,root/'tests/fixtures/o4_junction_mounted_surface_spec.yml',temp/'assets')
    cfg=yaml.safe_load((root/'config/av_stack_config.yaml').read_text())
    cfg['perception']['lane_feedback']['observer']['max_unobserved_s']=.2
    cfg['behavior']['route_intent']=yaml.safe_load(Path(result['overlay']).read_text())['behavior']['route_intent']
    return cfg,track


def runtime(assets):return ExitRouteRuntime(deepcopy(assets[0]),assets[1])


def owner(r,station=420.,time=10.,lane=0):
    return SimpleNamespace(_camera_lane_snapshot=dict(local_candidate_eligible=True,state=dict(time_s=time),mean=[station,0.,0.,0.]),
        _lane_model=SimpleNamespace(physical_lane_index=lane,lane_count=3,lane_change_permitted=True,ego_lane_index=lane),
        _lane_target_index=lane,original_target_speed=12.,_map_curvature_preview_horizon_distances=[0.,500.],_map_curvature_preview_horizon_signed=[0.,0.])


def raw(time=10.):
    return dict(speed=12.,unityFrameCount=300,physicsClockJson=snapshot('vehicle',-1,300,time),
        **{key:[-1.]*3 for key in ('gtLaneLeaderGapM','gtLaneLeaderSpeedMps','gtLaneFollowerGapM','gtLaneFollowerSpeedMps')})


def test_mandatory_route_requires_complete_fresh_coverage_and_existing_permission(assets):
    r=runtime(assets);o=owner(r);target,permission=r.prepare_lane(o,raw())
    assert target==2 and permission
    bad=raw();bad['gtLaneFollowerGapM']=[]
    target,permission=r.prepare_lane(o,bad)
    assert target==2 and not permission
    o._lane_model.lane_change_permitted=False
    assert not r.prepare_lane(o,raw())[1]
    r.cfg['requested']=False
    assert r.prepare_lane(o,raw())[0]==0


def test_multiple_camera_refinements_do_not_repeat_native_route_epoch(assets):
    r=runtime(assets);o=owner(r);r.prepare_lane(o,raw())
    previous=r.monitor._previous
    o._camera_lane_snapshot['mean'][0]+=.002
    r.prepare_lane(o,raw())
    assert r.monitor._previous is previous
    o._camera_lane_snapshot['state']['time_s']=10.02
    r.prepare_lane(o,raw(10.02))
    assert r.monitor._previous.time_s==10.02


def test_missing_rear_or_native_clock_is_unknown_not_an_empty_gap(assets):
    r=runtime(assets)
    for key in ('gtLaneFollowerGapM','gtLaneFollowerSpeedMps','physicsClockJson'):
        bad=raw();bad.pop(key)
        traffic=r.coverage(bad,10.,3).snapshot(10.,.2)
        assert not traffic['fresh'] and not traffic['decision_supported']


@pytest.mark.parametrize('key,value',[('physical_exit_qualified',True),('road_frame_verified',True),('command_authority',False),('state','completed'),('maneuver_authorized',1)])
def test_executor_cannot_self_certify_road_membership_or_completion(assets,key,value):
    row=runtime(assets).unavailable('test');row[key]=value
    with pytest.raises(ValueError):validate_exit_row(row)


def test_source_pins_are_required_and_loaded_track_cannot_be_substituted(assets):
    cfg=deepcopy(assets[0]);cfg['behavior']['route_intent']['track_sha256']='0'*64
    with pytest.raises(ValueError):ExitRouteRuntime(cfg,assets[1])
    cfg=deepcopy(assets[0]);cfg['behavior']['route_intent']['joint']['station_floor_sigma_m']=0.
    with pytest.raises(ValueError):resolved_exit_config(cfg['behavior']['route_intent'])


def recorded_case(assets,tmp_path):
    r=runtime(assets);o=owner(r);r.prepare_lane(o,raw());row=deepcopy(r.last_intent)
    cfg=deepcopy(assets[0]);cfg['track']=dict(route_topology=r.snapshot(),connected_source_yaml=r.track_yaml_source)
    feedback=dict(road_id='main',mean=[420.,0.,0.,0.],local_candidate_eligible=True,state=dict(time_s=10.))
    point=r.network.curves['main'].world_point(420.,.07)
    f=h5py.File(tmp_path/'active.h5','w')
    for key,value in {'meta/runtime_config_json':[json.dumps(cfg)],'control/timestamps':[10.],
        'control/route_intent_json':[json.dumps(row)],'control/lane_feedback_json':[json.dumps(feedback)],
        'vehicle/physics_clock_json':[raw()['physicsClockJson']],'vehicle/unity_frame_count':[300],
        'vehicle/position':[point],**{key:[[-1.]*4] for key in ('vehicle/lane_traffic_leader_gap_m','vehicle/lane_traffic_leader_speed_mps','vehicle/lane_traffic_follower_gap_m','vehicle/lane_traffic_follower_speed_mps')}}.items():f.create_dataset(key,data=value)
    return f,cfg,row


def test_active_recording_roundtrip_keeps_world_placement_and_independent_offset(assets,tmp_path):
    f,cfg,row=recorded_case(assets,tmp_path)
    with f:
        assert analyze_route_intent(f)['status']=='PASS'
        assert independent_chart_offsets(f)[0]==pytest.approx(.07,abs=1e-8)
        cfg['behavior']['route_intent']['track_path']='/does/not/exist'
        f['meta/runtime_config_json'][0]=json.dumps(cfg)
        assert recorded_network(f).source_sha256==runtime(assets).network.source_sha256


@pytest.mark.parametrize('defect',['clock','track','coverage','authority','chart','source_yaml'])
def test_active_reader_and_geometry_reject_forged_evidence(assets,tmp_path,defect):
    f,cfg,row=recorded_case(assets,tmp_path)
    with f:
        if defect=='clock':row['time_s']+=.02
        if defect=='track':row['track_sha256']='0'*64
        if defect=='coverage':f['vehicle/lane_traffic_follower_gap_m'][0]=[np.nan]*4
        if defect=='authority':row['physical_exit_qualified']=True
        if defect=='chart':row['road_id']='exit'
        if defect=='source_yaml':
            cfg['track']['connected_source_yaml']+='\n# changed\n';f['meta/runtime_config_json'][0]=json.dumps(cfg)
            with pytest.raises(ValueError):recorded_network(f)
            return
        f['control/route_intent_json'][0]=json.dumps(row)
        assert analyze_route_intent(f)['status']=='FAIL'


def test_in_progress_adjacent_preparation_is_not_counted_again_as_unstarted(assets):
    r=runtime(assets);o=owner(r)
    assert r.prepare_lane(o,raw())[0]==2
    r.after_decision(SimpleNamespace(reason='committed',state='changing',safety_margin_mps2=1.))
    o._camera_lane_snapshot['mean'][0]=440.
    o._camera_lane_snapshot['state']['time_s']=10.02
    assert r.prepare_lane(o,raw(10.02))[0]==2
    assert r.last_intent['state']=='prepare_exit' and not r.missed
    r.after_decision(SimpleNamespace(reason='cooldown',state='cooldown',safety_margin_mps2=1.))
    o._lane_model.physical_lane_index=1;o._lane_target_index=1
    o._camera_lane_snapshot['mean'][0]=490.;o._camera_lane_snapshot['state']['time_s']=10.04
    r.prepare_lane(o,raw(10.04))
    assert not r.missed


def test_unknown_traffic_blocks_control_even_when_camera_pose_is_eligible(assets):
    r=runtime(assets);o=owner(r)
    r._traffic_ready=False
    assert not r.ready(o)


def test_root_traffic_qualification_is_not_carried_into_branch_coordinates(assets):
    r=runtime(assets)
    assert r.coverage(raw(),10.,3).snapshot(10.,.2)['fresh']
    r.committed=True
    coverage=r.coverage(raw(),10.,1).snapshot(10.,.2)
    assert not coverage['fresh'] and not coverage['front'] and not coverage['side'] and not coverage['rear']


@pytest.mark.parametrize('case,reasons,speeds,expected',[
    ('blocked_exit',['unsafe_leader','unsafe_leader'],[[10.],[10.]],[]),
    ('blocked_exit',['committed','changing'],[[10.],[10.]],['blocked_case_committed','blocked_gap_not_exercised']),
    ('follower_abort',['unsafe_follower','unsafe_follower'],[[10.],[10.]],['post_commit_follower_abort_not_exercised','accelerating_follower_not_exercised']),
    ('follower_abort',['hold','committed','changing','aborted_follower'],[[10.],[10.],[11.],[12.]],[]),
])
def test_named_traffic_case_requires_its_actual_challenge(case,reasons,speeds,expected):
    from tools.exit_execution import scenario_evidence
    data={'control/lane_change_reason':np.asarray(reasons),'vehicle/traffic_actor_speed_mps':np.asarray(speeds)}
    facts,failures=scenario_evidence(data,case)
    assert failures==expected


@pytest.mark.parametrize('connected,enabled,has_context,expected_wait,expected_update',[
    (False,True,True,.077,False),(True,False,True,.077,False),
    (True,True,False,.025,False),(True,True,True,.025,True),
])
def test_missing_required_packet_retains_bounded_interframe_cadence_only_in_exit_mode(monkeypatch,connected,enabled,has_context,expected_wait,expected_update):
    from av_stack.orchestrator import AVStack
    from unittest.mock import Mock
    sleep=Mock();monkeypatch.setattr('av_stack.orchestrator.time.sleep',sleep)
    o=SimpleNamespace(frame_interval=.077,_exit_route_runtime=object() if connected else None,
        _interframe_enabled=enabled,_last_full_frame_context={} if has_context else None,
        _interframe_cfg=SimpleNamespace(min_interframe_dt_s=.025),_run_interframe_update=Mock())
    AVStack._wait_for_required_camera_packet(o)
    sleep.assert_called_once_with(expected_wait)
    assert o._run_interframe_update.called==expected_update
