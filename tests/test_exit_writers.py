"""Real controller consumers of joint exit feedback, including truth-poison controls."""
from copy import deepcopy
from dataclasses import replace
import json,math
import numpy as np,pytest
from scipy.spatial.transform import Rotation
from tests.test_exit_runtime import assets,runtime
from tests.test_camera_feedback_writers import stack_fixture
from tests.test_physics_clock import snapshot
from perception.lane_inputs import LaneSensorSample
from perception.junction_state import StationObservation
from perception.lane_geometry import Calibration,LaneEvidence
from perception.junction_paint import predict_unique_rows
from control_trace import camera_source


def evidence(r,s,t,fid,offset=3.63):
    cal=Calibration(640,480,float(np.degrees(2*np.arctan(4/3*np.tan(np.deg2rad(84.93/2))))),84.93)
    rows=np.arange(288.,361.,4.);sides=[];curve=r.network.curves['main']
    for bid in ('main/b2','exit/b1' if s>=792. else 'main/b3'):
        x=predict_unique_rows(r.paint.project_paths(bid,'main',s,cal,[0,1,0],offset_right_m=offset,body_heading_world_right_rad=curve.frame(s).heading_right_rad),rows)
        ok=np.isfinite(x);sides.append((rows[ok],x[ok]))
    return LaneEvidence(sides[0][0],sides[0][1],sides[1][1],t,fid,sides[1][0]),cal


def fixture(assets,mode,poison=False,branch=False,offset=3.63):
    owner,raw,meta=stack_fixture(mode,offset);r=runtime(assets)
    owner._exit_route_runtime=r;owner._route_intent_recorder=r
    speed=raw['speed'];end=805. if branch else 790.
    start=end
    # Prime real image uncertainty at rest; the requested speed selects the
    # consumer/regime under test. Native pilots qualify physical motion.
    for i in range(20):
        t=9.+i*.05;v=0.;s=start
        sample=LaneSensorSample(t,v,0.,0.,(0,1,0),s,'main',100+i,t,.02)
        loc=StationObservation(t,100+i,'main',s,.001,'assisted_gnss_map_station',r.estimator.inner.joint_settings.station_uncertainty_model)
        r.estimator.inner.add_sensor(sample,loc)
        e,c=evidence(r,s,t,i,offset)
        assert r.estimator.observe(e,c),(i,s,r.estimator.inner.last_reason,r.estimator.inner.last_result.get('reason'),r.estimator.inner.observer.mean.tolist())
    image_station=end;own_station=end
    e,cal=evidence(r,image_station,9.96,21,offset)
    point=r.network.curves['main'].world_point(own_station,offset)
    yaw=r.network.curves['main'].frame(own_station).heading_right_rad
    raw.update(position=dict(zip('xyz',map(float,point))),rotation=dict(zip('xyzw',Rotation.from_euler('y',yaw).as_quat())),
        cameraHorizontalFOV=cal.horizontal_fov_deg,cameraFieldOfView=cal.vertical_fov_deg,gtStationM=own_station,
        **{k:[-1.]*3 for k in ('gtLaneLeaderGapM','gtLaneLeaderSpeedMps','gtLaneFollowerGapM','gtLaneFollowerSpeedMps')})
    owner._camera_lane_estimator_instance=r.estimator;owner._camera_lane_layout=r.layout()
    owner._track_odometer_m=own_station;owner._track_odometer_raw_m=owner._track_odometer_unwrapped_m=own_station
    owner._track_odometer_last_pos=None;owner._camera_accepted_camera=None
    if branch:
        r.estimator.add_raw(raw)
        dest=r.estimator.prepare_destination(r.connection.id,e,cal)
        r._activate(owner,dest,raw)
        owner._camera_accepted_camera=camera_source(21,meta)
        raw.update(groundTruthLaneCount=1,groundTruthEgoLaneIndex=0,groundTruthSelectedLaneIndex=0,
            **{k:[-1.] for k in ('gtLaneLeaderGapM','gtLaneLeaderSpeedMps','gtLaneFollowerGapM','gtLaneFollowerSpeedMps')})
    points=[np.column_stack([e.left_x_px,e.rows_px]),np.column_stack([e.right_x_px,e.right_rows_px])]
    pr=dict(lane_coeffs=[np.polyfit(p[:,1],p[:,0],2) for p in points],confidence=.99,detection_method='segmentation',num_lanes_detected=2,
        fit_points_left=points[0],fit_points_right=points[1],perception_duration=.002,segmentation_mask_png=None)
    owner._pf_run_perception=lambda *args:deepcopy(pr)
    if poison:
        raw.update(roadFrameLateralOffset=-900.,headingDeltaDeg=170.,courseDeltaDeg=-160.,bodySlipDeg=90.,
            groundTruthSelectedLaneCrossTrackRoadFrameAtCar=500.,groundTruthLaneCenterXAtCar=-500.,
            groundTruthLookaheadDistance=1000.,groundTruthPathCurvature=99.,velocity=dict(x=100.,y=50.,z=-100.),
            groundTruthLaneWidthM=70.,groundTruthLaneCount=99,groundTruthEgoLaneIndex=0,groundTruthSelectedLaneIndex=0)
        raw['rotation']=dict(zip('xyzw',Rotation.from_euler('y',yaw+.7).as_quat()))
    return owner,raw,meta


@pytest.mark.parametrize('mode',['stanley_startup','stanley_tight','lmpc','pp_fallback','blend_in','blend_out','nmpc'])
@pytest.mark.parametrize('branch',[False,True])
def test_joint_exit_state_reaches_every_writer_without_raw_truth(assets,mode,branch):
    commands=[]
    for poison in (False,True):
        owner,raw,meta=fixture(assets,mode,poison,branch)
        owner._process_frame(np.zeros((480,640,3),np.uint8),10.013,raw,camera_frame_id=21,camera_frame_meta=meta)
        cmd=owner.bridge.set_control_command.call_args.kwargs;commands.append(cmd)
        assert cmd['trace_context']['feedback_source']=='camera_lane_map_context'
        assert cmd['trace_context']['feedback']['route']['road_id']==('exit' if branch else 'main')
        assert cmd['trace_context']['feedback']['privileged_lateral_feedback_used'] is False
        assert cmd['target_lane_index']==(0 if branch else 2)
        assert cmd['feedback_deadline_physics_s']<=10.16+1e-9
    for key in ('steering','throttle','brake'):assert commands[0][key]==pytest.approx(commands[1][key],abs=1e-10)


@pytest.mark.parametrize('branch',[False,True])
def test_joint_exit_interframe_writer_keeps_camera_epoch_under_truth_poison(assets,branch):
    commands=[]
    for poison in (False,True):
        owner,raw,meta=fixture(assets,'lmpc',poison,branch)
        owner._process_frame(np.zeros((480,640,3),np.uint8),10.013,raw,camera_frame_id=21,camera_frame_meta=meta)
        late=deepcopy(raw);late.update(unityFrameCount=304,unityTime=10.053,physicsClockJson=snapshot('vehicle',-1,304,10.04,simulation_time_s=10.053))
        base=805. if branch else 790.;point=owner._exit_route_runtime.network.curves['main'].world_point(base+raw['speed']*.04,3.63)
        late['position']=dict(zip('xyz',map(float,point)))
        owner.bridge.get_latest_vehicle_state.return_value=late;owner._run_interframe_update()
        assert owner.bridge.set_control_command.call_count==2
        cmd=owner.bridge.set_control_command.call_args.kwargs;commands.append(cmd)
        assert cmd['trace_context']['writer']=='interframe'
        assert cmd['trace_context']['camera']['selected_frame_id']==21
        assert cmd['feedback_deadline_physics_s']<=10.16+1e-9
    assert commands[0]['steering']==pytest.approx(commands[1]['steering'],abs=1e-10)


def test_observed_exit_pose_changes_actual_sent_steering(assets):
    values=[]
    for offset in (3.50,3.63):
        owner,raw,meta=fixture(assets,'lmpc',branch=True,offset=offset)
        owner._process_frame(np.zeros((480,640,3),np.uint8),10.013,raw,camera_frame_id=21,camera_frame_meta=meta)
        values.append(owner.bridge.set_control_command.call_args.kwargs['steering'])
    assert abs(values[0]-values[1])>1e-4


def test_missing_rear_table_stops_exit_control_without_inventing_a_clear_gap(assets):
    owner,raw,meta=fixture(assets,'lmpc')
    del raw['gtLaneFollowerGapM']
    owner._process_frame(np.zeros((480,640,3),np.uint8),10.013,raw,camera_frame_id=21,camera_frame_meta=meta)
    command=owner.bridge.set_control_command.call_args.kwargs
    assert command['throttle']==0. and command['brake']>=.5
    assert owner._camera_lane_snapshot['local_candidate_eligible']
    assert owner._camera_lane_snapshot['execution_blocked_reason']=='route_traffic_coverage_unavailable'
    assert owner._exit_route_runtime.last_intent['source_available'] is False


def test_active_maneuver_and_interframe_use_the_joint_plan_station(assets):
    from av_stack.lane_change_reference import LaneChangePath
    owner,raw,meta=fixture(assets,'lmpc')
    path=LaneChangePath.minimum_jerk(780.,3.6,0.,80.,2,1,design_speed_mps=10.)
    owner._lane_change_path=path;owner._lane_target_index=1;owner._lane_change_u=-999.
    owner._pf_plan_lane_change=lambda *args:None
    owner._process_frame(np.zeros((480,640,3),np.uint8),10.013,raw,camera_frame_id=21,camera_frame_meta=meta)
    a=owner.bridge.set_control_command.call_args.kwargs['trace_context']['feedback']
    assert a['reference_source']=='camera_lane_map_context_change_path'
    assert a['reference_offset_m']==pytest.approx(path.offset(a['mean'][0]),abs=1e-10)
    late=deepcopy(raw);late.update(unityFrameCount=304,unityTime=10.053,physicsClockJson=snapshot('vehicle',-1,304,10.04,simulation_time_s=10.053))
    point=owner._exit_route_runtime.network.curves['main'].world_point(790.4,3.63)
    late['position']=dict(zip('xyz',map(float,point)));owner.bridge.get_latest_vehicle_state.return_value=late
    owner._run_interframe_update()
    b=owner.bridge.set_control_command.call_args.kwargs['trace_context']['feedback']
    assert b['reference_offset_m']==pytest.approx(path.offset(b['mean'][0]),abs=1e-10)
    assert b['mean'][0]>a['mean'][0]


@pytest.mark.parametrize('delay,accepted',[(.04,True),(.30,False)])
def test_future_capture_waits_for_measured_own_epoch_without_restamping(assets,delay,accepted):
    owner,raw,meta=fixture(assets,'lmpc')
    r=owner._exit_route_runtime
    e,cal=evidence(r,790.2,10.02,22)
    points=[np.column_stack([e.left_x_px,e.rows_px]),np.column_stack([e.right_x_px,e.right_rows_px])]
    pr=dict(fit_points_left=points[0],fit_points_right=points[1])
    meta=dict(source_frame_id=22,unity_frame_count=303,capture_clock_json=snapshot('camera',22,303,10.02,simulation_time_s=10.033))
    before=r.estimator.inner.observer.motion.time_s
    pending=r.ingest(owner,raw,image=np.zeros((480,640,3),np.uint8),pr=pr,frame_id=22,metadata=meta)
    assert r.estimator.inner.observer.motion.time_s==before
    assert pending['state']['time_s']==10.
    assert pending['state']['observation_frame_id']==19
    assert pending['pending_selected_image_frame_ids']==[22]
    assert owner._camera_accepted_camera is None
    late=deepcopy(raw);t=10.+delay
    late.update(unityFrameCount=304,unityTime=t+.013,physicsClockJson=snapshot('vehicle',-1,304,t,simulation_time_s=t+.013))
    point=r.network.curves['main'].world_point(790.+10.*delay,3.63)
    late['position']=dict(zip('xyz',map(float,point)))
    result=r.ingest(owner,late)
    assert not result['pending_selected_image_frame_ids']
    if accepted:
        assert result['state']['time_s']==t
        assert result['state']['observation_frame_id']==22
        assert result['state']['observation_time_s']==10.02
        assert owner._camera_accepted_camera['selected_frame_id']==22
        assert result['feedback_deadline_physics_s']<=10.22+1e-10
    else:
        assert result['expired_pending_image_frame_ids']==[22]
        assert r.estimator.inner.observer.motion.time_s==before
        assert owner._camera_accepted_camera is None
