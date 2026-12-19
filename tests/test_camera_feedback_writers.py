"""Functional source isolation through real orchestrator/controller consumers."""
from copy import deepcopy
import json,math
from types import SimpleNamespace
from unittest.mock import MagicMock,patch
import numpy as np
import pytest
from av_stack.orchestrator import AVStack
from av_stack.track_geometry import LaneLayout
from perception.lane_estimator import CameraLaneEstimator
from perception.lane_association import LaneMap
from perception.lane_inputs import LaneSensorSample
from perception.lane_state import ObserverSettings
from control.regime_selector import ControlRegime
from tests.test_lane_association import road,evidence,CAL
from tests.test_physics_clock import snapshot


def stack_fixture(mode='lmpc',offset=3.63):
    with patch('av_stack.orchestrator.UnityBridgeClient',return_value=MagicMock()),patch('av_stack.orchestrator.LaneDetectionInference',return_value=MagicMock()):
        owner=AVStack(record_data=False,config_path='config/exp_ab_camera_lane_map_context.yaml',track_yaml_path='tracks/highway_3lane.yml')
    settings=ObserverSettings(**owner.config['perception']['lane_feedback']['observer'])
    estimator=CameraLaneEstimator(LaneMap(road()),'unitroad',2,settings,retain_boundary_identity=True,
        enforce_physical_allocations=True,delivery_horizon_s=.2,delivery_lateral_accel_bound_mps2=1.765197)
    speed=1. if mode=='stanley_startup' else 5. if mode=='stanley_tight' else 10.
    for i,t in enumerate(np.arange(9.,9.951,.05)):
        t=float(t);station=20-(9.96-t)*speed
        estimator.add_sensor(LaneSensorSample(t,speed,0.,0.,(0.,1.,0.),station,'unitroad',100+i,t,.02))
        assert estimator.observe(evidence(offset,0.,(2,3),time=t,fid=i,station=station),CAL)
    owner._camera_lane_estimator_instance=estimator
    owner._camera_lane_layout=LaneLayout(3,3.6,2,True)
    owner._camera_accepted_camera=None
    owner._camera_rolling_start_done=True
    owner._track_odometer_m=20.4
    owner._track_odometer_raw_m=owner._track_odometer_unwrapped_m=20.4
    owner._pf_apply_safety=lambda cmd,*args:cmd # Independent raw-truth evaluator is tested separately.
    owner.frame_count=30
    estimator.last_image_id=19
    point=evidence(offset,0.,(2,3),time=9.96,fid=21,station=20.)
    points=[np.column_stack([point.left_x_px,point.rows_px]),np.column_stack([point.right_x_px,point.right_rows_px])]
    pr=dict(lane_coeffs=[np.polyfit(p[:,1],p[:,0],2) for p in points],confidence=.99,detection_method='segmentation',num_lanes_detected=2,
            fit_points_left=points[0],fit_points_right=points[1],perception_duration=.002,segmentation_mask_png=None)
    owner._pf_run_perception=lambda *args:deepcopy(pr)
    regime=(ControlRegime.STANLEY if mode.startswith('stanley') or mode=='blend_out' else ControlRegime.NONLINEAR_MPC if mode=='nmpc' else ControlRegime.LINEAR_MPC)
    blend=.4 if mode.startswith('blend') else 1.
    owner.controller._regime_selector.update=lambda **kwargs:(regime,blend)
    owner.controller._regime_selector._active_regime=regime
    owner.controller._regime_selector._blend_progress=blend
    if mode=='nmpc':
        from control.nmpc_controller import NMPCController
        owner.controller._nmpc_controller=NMPCController(owner.config)
    def capture(image,timestamp,raw,perc,traj,cmd,*args,**kwargs):
        owner._test_recorded_command=deepcopy(cmd)
        owner._test_recorded_vehicle=deepcopy(raw)
    owner._pf_record=capture
    if mode=='pp_fallback':
        owner.controller._mpc_controller.compute_steering=lambda **kw:dict(mpc_fallback_active=True,mpc_feasible=False,steering_normalized=0.)
    raw=dict(unityFrameCount=301,unityTime=10.013,physicsClockJson=snapshot('vehicle',-1,301,10.,simulation_time_s=10.013),
        position=dict(x=offset,y=.797,z=20.4),rotation=dict(x=0.,y=0.,z=0.,w=1.),angularVelocity=dict(x=0.,y=0.,z=0.),
        speed=speed,wheelSteerAngleActual=0.,steeringAngleActual=0.,maxSteerAtSpeedDeg=25.,
        cameraHorizontalFOV=CAL.horizontal_fov_deg,cameraFieldOfView=CAL.vertical_fov_deg,
        roadGrade=0.,gtStationM=20.4,speedLimit=30.,roadFrameLateralOffset=offset,
        groundTruthLaneCount=3,groundTruthLaneWidthM=3.6,groundTruthEgoLaneIndex=2,groundTruthSelectedLaneIndex=2,
        groundTruthSelectedLaneCrossTrackRoadFrameAtCar=offset-3.6,groundTruthLaneCenterXAtCar=-(offset-3.6),
        headingDeltaDeg=0.,courseDeltaDeg=0.,bodySlipDeg=0.,groundTruthLookaheadDistance=6.,groundTruthPathCurvature=0.)
    meta=dict(source_frame_id=21,unity_frame_count=300,capture_clock_json=snapshot('camera',21,300,9.96,simulation_time_s=9.973))
    return owner,raw,meta


def drive_camera(mode='lmpc',poison=False,offset=3.63):
    owner,raw,meta=stack_fixture(mode,offset)
    if poison:
        raw.update(roadFrameLateralOffset=-900.,headingDeltaDeg=170.,courseDeltaDeg=-160.,bodySlipDeg=90.,
            groundTruthSelectedLaneCrossTrackRoadFrameAtCar=500.,groundTruthLaneCenterXAtCar=-500.,
            groundTruthLaneCenterXLookahead=300.,groundTruthLookaheadDistance=1000.,groundTruthPathCurvature=99.,
            velocity=dict(x=100.,y=50.,z=-100.),groundTruthLaneWidthM=70.,
            groundTruthLaneCount=99,groundTruthEgoLaneIndex=0,groundTruthSelectedLaneIndex=0)
        # Global yaw changes preserve the admitted gravity direction.
        raw['rotation']=dict(x=0.,y=math.sin(.7),z=0.,w=math.cos(.7))
    owner._process_frame(np.zeros((480,640,3),dtype=np.uint8),10.013,raw,camera_frame_id=21,camera_frame_meta=meta)
    assert owner.bridge.set_control_command.call_count==1
    command=owner.bridge.set_control_command.call_args.kwargs
    return owner,command


@pytest.mark.parametrize('mode',['stanley_startup','stanley_tight','lmpc','pp_fallback','blend_in','blend_out','nmpc'])
def test_every_camera_controller_rejects_truth_poison(mode):
    owner,a=drive_camera(mode)
    poisoned,b=drive_camera(mode,True)
    assert a['steering']==pytest.approx(b['steering'],abs=1e-10)
    assert a['throttle']==pytest.approx(b['throttle'],abs=1e-10)
    assert a['brake']==pytest.approx(b['brake'],abs=1e-10)
    assert a['trace_context']['feedback_source']=='camera_lane_map_context'
    assert a['trace_context']['feedback']['privileged_lateral_feedback_used'] is False
    assert owner._lane_model.source=='camera_lane_map_context'
    assert owner._lane_model.target_lane_index==2
    assert a['feedback_deadline_physics_s']<=10.16+1e-9
    if mode in ['lmpc','nmpc','blend_in','pp_fallback']:
        assert owner._test_recorded_command['mpc_state_feedback_active']==1.
        assert owner._test_recorded_command['mpc_using_ground_truth']==0.
    if mode=='nmpc':
        assert owner.controller._nmpc_controller is not None
        assert owner._test_recorded_command['regime']==int(ControlRegime.NONLINEAR_MPC)


def test_estimated_offset_positive_control_changes_sent_steering():
    _,a=drive_camera(offset=3.63)
    _,b=drive_camera(offset=3.50)
    assert abs(a['steering']-b['steering'])>1e-4



def interframe(poison=False,gyro=0.,blend=False):
    owner,_=drive_camera('blend_in' if blend else 'lmpc')
    _,raw,_=stack_fixture()
    raw.update(unityFrameCount=304,unityTime=10.053,
        physicsClockJson=snapshot('vehicle',-1,304,10.04,simulation_time_s=10.053),
        position=dict(x=3.63,y=.797,z=20.8),gtStationM=20.8,angularVelocity=dict(x=0.,y=gyro,z=0.))
    if poison:
        raw.update(roadFrameLateralOffset=-900.,headingDeltaDeg=170.,courseDeltaDeg=-160.,bodySlipDeg=90.,
             groundTruthSelectedLaneCrossTrackRoadFrameAtCar=500.,groundTruthLaneCenterXAtCar=-500.,
             groundTruthEgoLaneIndex=0,groundTruthSelectedLaneIndex=0,groundTruthLaneCount=99,groundTruthLaneWidthM=70.,
             groundTruthPathCurvature=-99.,velocity=dict(x=-100.,y=99.,z=-100.))
    owner.bridge.get_latest_vehicle_state.return_value=raw
    owner._run_interframe_update()
    assert owner.bridge.set_control_command.call_count==2
    return owner,owner.bridge.set_control_command.call_args.kwargs


@pytest.mark.parametrize('blend',[False,True])
def test_interframe_and_its_live_partner_use_the_same_camera_state_under_poison(blend):
    owner,a=interframe(blend=blend);_,b=interframe(poison=True,blend=blend)
    assert a['steering']==pytest.approx(b['steering'],abs=1e-10)
    assert a['trace_context']['writer']=='interframe'
    assert a['trace_context']['feedback_source']=='camera_lane_map_context'
    assert a['trace_context']['camera']['selected_frame_id']==21
    assert owner._interframe_last_e_lat==pytest.approx(.03,abs=.005)
    assert a['feedback_deadline_physics_s']<=10.16+1e-9


def test_interframe_gyro_positive_control_advances_the_estimate_without_new_image():
    _,a=interframe();_,b=interframe(gyro=.05)
    assert a['trace_context']['camera']['selected_frame_id']==b['trace_context']['camera']['selected_frame_id']
    assert abs(a['steering']-b['steering'])>1e-4


@pytest.mark.parametrize('fault',['missing_gyro','missing_clock','missing_paint','uncertainty'])
@pytest.mark.parametrize('passing',[False,True])
def test_fault_in_acc_or_passing_lane_requests_stop_without_truth(fault,passing):
    owner,raw,meta=stack_fixture()
    owner._lane_target_index=1 if passing else 2
    owner._pf_run_acc_sensor=lambda state:{'acc_active':True}
    if fault=='missing_gyro':raw['angularVelocity']={}
    if fault=='missing_clock':raw['physicsClockJson']=''
    if fault=='missing_paint':
        owner._pf_run_perception=lambda *args:dict(lane_coeffs=[],confidence=0.,detection_method='none',num_lanes_detected=0,
            fit_points_left=[],fit_points_right=[],perception_duration=.001,segmentation_mask_png=None)
        raw.update(unityFrameCount=320,unityTime=10.213,
                   physicsClockJson=snapshot('vehicle',-1,320,10.2,simulation_time_s=10.213))
        meta.update(source_frame_id=22,unity_frame_count=319,capture_clock_json=snapshot('camera',22,319,10.16,simulation_time_s=10.173))
    if fault=='uncertainty':
        from dataclasses import replace
        observer=owner._camera_lane_estimator_instance.observer
        observer.settings=replace(observer.settings,position_uncertainty_floor_m=.2)
    owner._process_frame(np.zeros((480,640,3),dtype=np.uint8),raw['unityTime'],raw,
                         camera_frame_id=meta['source_frame_id'],camera_frame_meta=meta)
    cmd=owner.bridge.set_control_command.call_args.kwargs
    assert cmd['throttle']==0. and cmd['brake']>=.5
    assert cmd['trace_context']['feedback_source']=='camera_lane_unavailable'
    assert cmd['trace_context']['feedback']['privileged_lateral_feedback_used'] is False


def test_late_own_refresh_uses_new_native_epoch_once():
    owner,raw,meta=stack_fixture()
    late=deepcopy(raw);late.update(unityFrameCount=304,unityTime=10.053,
        physicsClockJson=snapshot('vehicle',-1,304,10.04,simulation_time_s=10.053),
        position=dict(x=3.63,y=.797,z=20.8))
    owner.bridge.get_latest_vehicle_state.return_value=late
    owner._process_frame(np.zeros((480,640,3),dtype=np.uint8),10.013,raw,camera_frame_id=21,camera_frame_meta=meta)
    feedback=owner.bridge.set_control_command.call_args.kwargs['trace_context']['feedback']
    assert feedback['late_own_refresh_available']
    assert feedback['state']['time_s']==10.04
    assert feedback['state']['observation_time_s']==9.96
    station=owner._track_odometer_m
    owner._update_track_odometer(late)
    assert owner._track_odometer_m==station


@pytest.mark.parametrize('phase',['pass','abort','return'])
def test_active_maneuver_path_identity_is_shared_by_both_writers(phase):
    from av_stack.lane_change_reference import LaneChangePath
    owner,raw,meta=stack_fixture()
    path=LaneChangePath.minimum_jerk(10.,3.6,0.,60.,2,1,design_speed_mps=10.)
    if phase=='abort':path=path.reversed_from(20.,3.6,50.,2,t=10.)
    if phase=='return':path=LaneChangePath.minimum_jerk(10.,0.,3.6,60.,1,2,design_speed_mps=10.)
    owner._lane_change_path=path;owner._lane_change_u=20.;owner._lane_target_index=path.to_lane
    # Keep the committed behavior intent fixed while exercising real planning/control.
    owner._pf_plan_lane_change=lambda *args:None
    owner._process_frame(np.zeros((480,640,3),dtype=np.uint8),10.013,raw,camera_frame_id=21,camera_frame_meta=meta)
    a=owner.bridge.set_control_command.call_args.kwargs
    late=deepcopy(raw);late.update(unityFrameCount=304,unityTime=10.053,
        physicsClockJson=snapshot('vehicle',-1,304,10.04,simulation_time_s=10.053),position=dict(x=3.63,y=.797,z=20.8))
    owner.bridge.get_latest_vehicle_state.return_value=late;owner._run_interframe_update()
    b=owner.bridge.set_control_command.call_args.kwargs
    for cmd in (a,b):
        f=cmd['trace_context']['feedback']
        assert cmd['target_lane_index']==path.to_lane
        assert f['origin_lane_index']==path.from_lane
        assert f['reference_source']=='camera_lane_map_context_change_path'
        assert f['state']['association_id']=='road-frame:unitroad'
    assert a['trace_context']['feedback']['observed_boundary_ids']==b['trace_context']['feedback']['observed_boundary_ids']



def test_priming_records_static_target_intent_without_inventing_pose():
    owner,_,_=stack_fixture()
    owner._lane_model=None;owner._lane_target_index=None
    assert owner._command_target_lane_index()==2
    owner._lane_target_index=1
    assert owner._command_target_lane_index('interframe')==1
    assert owner._lane_model is None



def test_abort_keeps_the_commit_origin_distinct_from_reverse_path_leg():
    from av_stack.lane_change_reference import LaneChangePath
    owner,_=drive_camera()
    outward=LaneChangePath.minimum_jerk(10.,3.6,0.,60.,2,1,design_speed_mps=10.)
    owner._lane_change_path=outward.reversed_from(20.,3.6,50.,2,t=10.)
    owner._lane_change_planner.origin_lane=2
    context=owner._camera_lane_trace_context('interframe',stack_fixture()[1])
    assert context['feedback']['origin_lane_index']==2
    assert context['feedback']['path_from_lane_index']==1
    assert context['feedback']['state']['association_id']=='road-frame:unitroad'



def test_new_frame_policy_activates_after_resolved_camera_config_is_installed():
    owner,_,_=stack_fixture()
    assert owner.config['trajectory']['lane_reference_source']=='camera_lane_map_context'
    assert owner.bridge.require_new_camera_prefetch_frames is True


def test_legacy_mode_keeps_legacy_prefetch_policy():
    with patch('av_stack.orchestrator.UnityBridgeClient',return_value=MagicMock()),patch('av_stack.orchestrator.LaneDetectionInference',return_value=MagicMock()):
        owner=AVStack(record_data=False,config_path='config/exp_ab_lane_reference_lane_model.yaml',track_yaml_path='tracks/highway_3lane.yml')
    assert owner.config['trajectory']['lane_reference_source']=='lane_model'
    assert owner.bridge.require_new_camera_prefetch_frames is False


def test_recorded_raw_truth_retains_actual_acc_outputs_from_control_view():
    owner,raw,meta=stack_fixture()
    independent=deepcopy(raw)
    actual=owner._pf_apply_acc_override
    def acc(gov,view):
        result=actual(gov,view)
        view.update(acc_active=1.,acc_target_speed_mps=8.25,acc_target_gap_m=37.)
        # A sanitized lateral state must never replace raw recorded grading.
        assert view['roadFrameLateralOffset'] != -123.
        return result
    owner._pf_apply_acc_override=acc
    raw['roadFrameLateralOffset']=-123.
    owner._process_frame(np.zeros((480,640,3),dtype=np.uint8),10.013,raw,camera_frame_id=21,camera_frame_meta=meta)
    recorded=owner._test_recorded_vehicle
    assert recorded['acc_active']==1.
    assert recorded['acc_target_speed_mps']==8.25
    assert recorded['acc_target_gap_m']==37.
    assert recorded['roadFrameLateralOffset']==-123.
    assert recorded['rotation']==independent['rotation']
    assert raw['acc_active']==0. # The raw sensor dictionary was not overwritten.
    assert owner._lane_reference_source_used=='camera_lane_map_context'


def test_normal_default_activates_qualified_camera_delivery_and_calibration():
    import yaml
    with patch('av_stack.orchestrator.UnityBridgeClient',return_value=MagicMock()),patch('av_stack.orchestrator.LaneDetectionInference',return_value=MagicMock()):
        owner=AVStack(record_data=False,track_yaml_path='tracks/highway_3lane.yml')
    assert owner.config['trajectory']['lane_reference_source']=='camera_lane_map_context'
    assert owner.bridge.require_new_camera_prefetch_frames is True
    with open('config/exp_ab_camera_lane_map_context.yaml') as f:overlay=yaml.safe_load(f)
    assert owner.config['perception']['lane_feedback']==overlay['perception']['lane_feedback']


@pytest.mark.parametrize('changing', [False, True])
def test_current_camera_source_is_finalized_before_planner_and_unchanged_at_publication(changing):
    from behavior.return_support import capture_source
    from av_stack.lane_change_reference import LaneChangePath
    owner, raw, meta = stack_fixture()
    if changing:
        owner._lane_change_path = LaneChangePath.minimum_jerk(10., 3.6, 0., 60., 2, 1, design_speed_mps=10.)
        owner._lane_change_u = 20.
        owner._lane_target_index = 1
    observed = []
    def planner(*args, **kwargs):
        # The actual dispatcher has built the current camera-only control
        # view, but has not yet built the published command trace.
        observed.append(capture_source(owner._camera_lane_snapshot, raw,
            feedback_source=getattr(owner, '_lane_reference_source_used', None)))
    owner._pf_plan_lane_change = planner
    raw.update(roadFrameLateralOffset=-900., headingDeltaDeg=170., bodySlipDeg=90.)
    owner._process_frame(np.zeros((480,640,3), dtype=np.uint8), 10.013, raw,
        camera_frame_id=21, camera_frame_meta=meta)
    published = owner.bridge.set_control_command.call_args.kwargs['trace_context']['feedback']
    assert len(observed) == 1
    assert observed[0]['camera']['privileged_lateral_feedback_used'] is False
    assert observed[0]['camera'] == capture_source(published, raw, feedback_source=published['reference_source'])['camera']
