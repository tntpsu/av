#!/usr/bin/env python3
"""Independent native-clock moving junction shadow replay; no controller use."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import h5py
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from av_stack.road_network import RoadNetwork
from perception.junction_paint import VisiblePaintMap
from perception.junction_estimator import JunctionLaneEstimator
from perception.junction_state import JointSettings, StationObservation
from perception.junction_localization import assisted_station
from perception.lane_inputs import sensor_from_bridge, selected_image_clock
from perception.lane_geometry import Calibration, LaneEvidence
from perception.lane_state import ObserverSettings, wrap_angle
from tools.camera_clock import direct_physics_clock
from tools.cadence_pattern import recording_cadence
from tools.junction_motion_sources import verify_capture


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def encode(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if hasattr(value,'__dataclass_fields__'):return asdict(value)
    raise TypeError(type(value).__name__)


def analyze(recording,track,surface,settings_path,output,*,reframe_station=None,return_station=None,capture_receipt=None):
    if output.exists():raise ValueError('Motion report directory must be new')
    capture_binding = None if capture_receipt is None else verify_capture(capture_receipt,recording,track,surface)
    parameters=json.loads(settings_path.read_text());payload=json.loads(surface.read_text())
    n=RoadNetwork.from_track(yaml.safe_load(track.read_text()))
    paint=VisiblePaintMap.load_file(n,surface,expected_artifact_sha256=sha(surface),expected_track_sha256=sha(track),expected_specification_sha256=payload['specification_file_sha256'])
    estimator=JunctionLaneEstimator(paint,'main',2,JointSettings(**parameters['joint']),ObserverSettings(**parameters['observer']))
    rows=[];transfer=None;return_transfer=None;elapsed=[]
    root=Path(__file__).resolve().parents[2]
    sources={name:sha(root/name) for name in ['perception/junction_state.py','perception/junction_estimator.py',
        'perception/junction_association.py','perception/junction_paint.py','perception/junction_localization.py',
        'perception/lane_state.py','perception/lane_geometry.py','perception/lane_inputs.py','tools/analyze/analyze_junction_motion.py','tools/junction_motion_sources.py']}
    with h5py.File(recording) as f:
        metadata=json.loads(f.attrs['metadata']);config=json.loads(f['meta/runtime_config_json'][0])
        if metadata.get('segmentation_checkpoint_sha256')!=parameters['checkpoint_sha256'] or metadata.get('segmentation_checkpoint_loaded') is not True:
            raise ValueError('Frozen loaded model fingerprint mismatch')
        if config['trajectory']['lane_reference_source']!='lane_model':raise ValueError('Expected declared shadow-acquisition pilot')
        if not np.all(f['vehicle/gt_station_projection_ego'][:]==1):raise ValueError('Continuous assisted map-station source required')
        vc,cc=direct_physics_clock(f,'vehicle'),direct_physics_clock(f)
        if not vc['supported'] or not cc['supported'] or not vc['observed_valid'].all() or not cc['observed_valid'].all():
            raise ValueError('Exact native own/image physics clock coverage required')
        if capture_binding is not None and cc['timestamps'][0] < capture_binding['verified_installation_time_s']:
            raise ValueError('Image acquired before source-bound junction installation')
        fields=['vehicle/rotation','vehicle/angular_velocity','vehicle/speed','vehicle/wheel_steer_angle_actual',
                'vehicle/unity_frame_count','vehicle/physics_clock_json','vehicle/gt_station_m',
                'camera/frame_ids','camera/capture_source_frame_id','camera/capture_unity_frame_count','camera/physics_clock_json',
                'perception/fit_points_left','perception/fit_points_right']
        data={k:(f[k].asstr()[:] if 'clock_json' in k else f[k][:]) for k in fields}
        # Explicit existing simulator-GNSS assistance: expose only its scalar
        # analytic station to the estimator. Raw lateral/body/course truth is
        # reserved for the independent grader below.
        gnss_planar = f['vehicle/position'][:, [0, 2]]
        height,width=f['camera/images'].shape[1:3]
        calibration=Calibration(width,height,float(f['vehicle/camera_horizontal_fov'][0]),float(f['vehicle/camera_field_of_view'][0]))
        for i in range(len(data['camera/frame_ids'])):
            row=dict(row=i,state=None,pose_available=False,local_candidate_eligible=False,reason='unavailable');rows.append(row)
            start=time.perf_counter()
            try:
                # Whitelist exactly the current own sensors and a declared scalar
                # localization reading. No body yaw/lateral/course/position input.
                sensor=sensor_from_bridge(dict(rotation=dict(zip('xyzw',data['vehicle/rotation'][i])),
                    angularVelocity=dict(zip('xyz',data['vehicle/angular_velocity'][i])),speed=float(data['vehicle/speed'][i]),
                    wheelSteerAngleActual=float(data['vehicle/wheel_steer_angle_actual'][i]),
                    unityFrameCount=int(data['vehicle/unity_frame_count'][i]),physicsClockJson=data['vehicle/physics_clock_json'][i]),
                    float(data['vehicle/gt_station_m'][i]),'main')
                loc=assisted_station(n.curves['main'],gnss_planar[i],sensor.time_s,sensor.unity_frame_count,
                    sigma_m=parameters['localization_sigma_m'],uncertainty_model=parameters['joint']['station_uncertainty_model'])
                estimator.add_sensor(sensor,loc)
                fid=int(data['camera/frame_ids'][i]);clock=selected_image_clock(fid,dict(source_frame_id=int(data['camera/capture_source_frame_id'][i]),
                    unity_frame_count=int(data['camera/capture_unity_frame_count'][i]),capture_clock_json=data['camera/physics_clock_json'][i]))
                points=[]
                for side in ('left','right'):
                    p=np.asarray(json.loads(data['perception/fit_points_'+side][i]),float).reshape(-1,2)
                    points.append(p[(p[:,1]>=.60*height)&(p[:,1]<=.75*height)])
                evidence=LaneEvidence(points[0][:,1],points[0][:,0],points[1][:,0],clock.physics_time_s,fid,right_rows_px=points[1][:,1])
                row['observation_accepted']=estimator.observe(evidence,calibration)
                if reframe_station is not None and transfer is None and estimator.observer is not None and estimator.observer.mean[0]>=reframe_station:
                    before=estimator.snapshot(clock.physics_time_s)
                    j=estimator.reframe('exit_1',clock.physics_time_s,source_window=(780.,1000.),destination_window=(0.,250.))
                    after=estimator.snapshot(clock.physics_time_s)
                    transfer=dict(row=i,before=before,after=after,jacobian=j)
                if return_station is not None and transfer is not None and return_transfer is None and estimator.road_id=='exit' and estimator.observer.mean[0]>=return_station:
                    before=estimator.snapshot(clock.physics_time_s)
                    j=estimator.reframe('exit_1',clock.physics_time_s,source_window=(0.,250.),destination_window=(780.,1261.),reverse=True)
                    after=estimator.snapshot(clock.physics_time_s)
                    return_transfer=dict(row=i,before=before,after=after,jacobian=j)
                row.update(estimator.snapshot(sensor.time_s))
                row['image_reason']=estimator.last_reason
                if row.get('state') is not None and abs(row['time_s']-vc['timestamps'][i])>1e-9:
                    raise ValueError('Snapshot does not match exact independent native grader epoch')
            except (ValueError,KeyError,TypeError) as error:
                row.update(state=None,pose_available=False,local_candidate_eligible=False,reason=str(error))
            elapsed.append(1000*(time.perf_counter()-start))
        # First body/world/course grader access: estimates above are now fixed.
        positions=f['vehicle/position'][:];forward=Rotation.from_quat(data['vehicle/rotation']).apply([0,0,1])
        yaw=np.arctan2(forward[:,0],forward[:,2]);slip=np.deg2rad(f['vehicle/body_slip_deg'][:])
        localization_errors=[]
        for row in rows:
            i=row['row'];body=positions[i].copy();body[1]=n.curves['main'].frame(0).point[1]
            gs,gd=n.curves['main'].project(body,(0.,n.curves['main'].road.length_m))
            localization_errors.append(assisted_station(n.curves['main'],gnss_planar[i],0.,0,
                sigma_m=parameters['localization_sigma_m'],uncertainty_model=parameters['joint']['station_uncertainty_model']).station_m-gs)
            row['moving']=bool(data['vehicle/speed'][i]>2)
            if row['state'] is None:continue
            curve=n.curves[row['road_id']];s,d=curve.project(body,(0.,curve.road.length_m));x=np.array(row['mean']);p=np.array(row['covariance'])
            body_error=wrap_angle(x[2]-yaw[i]);course_error=wrap_angle(row['state'].course_heading_world_right_rad-yaw[i]+slip[i])
            delta=np.array([x[0]-s,x[1]-d,body_error]);cov=p[:3,:3]
            row['grade']=dict(station_error_m=float(delta[0]),lateral_error_m=float(delta[1]),body_heading_error_rad=body_error,course_heading_error_rad=course_error,
                world_position_error_m=float(np.linalg.norm(curve.world_point(*x[:2])-body)),
                station_3sigma=bool(abs(delta[0])<=3*np.sqrt(p[0,0])),lateral_3sigma=bool(abs(delta[1])<=3*np.sqrt(p[1,1])),
                body_3sigma=bool(abs(body_error)<=3*row['state'].body_heading_sigma_rad),course_3sigma=bool(abs(course_error)<=3*row['state'].course_heading_sigma_rad),
                joint_mahalanobis_squared=float(delta@np.linalg.solve(cov,delta)),grader_epoch='exact_recorded_native_physics')
        moving=[r for r in rows if r['moving']];graded=[r for r in moving if 'grade' in r]
        summary=dict(frames=len(rows),moving_frames=len(moving),moving_estimates=len(graded),moving_availability_pct=100*len(graded)/len(moving) if moving else 0,
            moving_eligible_pct=100*sum(r['local_candidate_eligible'] for r in moving)/len(moving) if moving else 0,
            accepted_images=sum(r.get('observation_accepted',False) for r in rows),
            unresolved_pose_frames=sum(r.get('pose_available',False) and not r.get('paint_identity_unique',False) for r in rows),
            localization_absolute_error_max_m=float(np.max(np.abs(localization_errors))),
            elapsed_ms=dict(zip(['p50','p95','max'],map(float,np.percentile(elapsed,[50,95,100])))),reasons={})
        for row in rows:summary['reasons'][row.get('image_reason',row['reason'])]=summary['reasons'].get(row.get('image_reason',row['reason']),0)+1
        failures=[]
        if not moving:failures.append('no_moving_evidence')
        if summary['moving_availability_pct']<99:failures.append('moving_estimate_availability')
        if summary['moving_eligible_pct']<99:failures.append('moving_uncertainty_eligibility')
        if summary['localization_absolute_error_max_m']>.001:failures.append('declared_native_station_bound')
        if capture_binding is not None:
            cadence=recording_cadence(recording)
            expected='vsync-locked' if capture_binding['regime']=='awake' else 'free-running'
            if cadence['render_state']!=expected:failures.append('measured_display_regime')
            if float(vc['timestamps'][-1]-vc['timestamps'][0])<.95*capture_binding['duration_s']:failures.append('registered_duration')
        for key in ['station_3sigma','lateral_3sigma','body_3sigma','course_3sigma']:
            summary[key+'_coverage_pct']=100*float(np.mean([r['grade'][key] for r in graded])) if graded else 0
            if summary[key+'_coverage_pct']<99.7:failures.append(key+'_coverage')
        for key in ['station_error_m','lateral_error_m','body_heading_error_rad','course_heading_error_rad','world_position_error_m']:
            summary[key+'_abs_max']=max([abs(r['grade'][key]) for r in graded] or [0])
        if summary['lateral_error_m_abs_max']>.10:failures.append('physical_lateral_error')
        if reframe_station is not None and transfer is None:failures.append('registered_chart_transfer_not_exercised')
        if return_station is not None and return_transfer is None:failures.append('registered_return_chart_not_exercised')
        report=dict(schema_version='junction_native_motion_shadow_v1',status='PASS' if not failures else 'FAIL',failures=failures,
            recording=str(recording),recording_sha256=sha(recording),track_sha256=sha(track),surface_sha256=sha(surface),settings_sha256=sha(settings_path),
            model_sha256=metadata['segmentation_checkpoint_sha256'],source='Recorded raw neural paint points; native scalar own sensors and explicit GT-assisted continuous map station',
            raw_lateral_or_body_yaw_feedback=False,localization_assistance='Simulator world X/Z used only by the explicit scalar analytic-station GNSS adapter; ideal assisted localization, not real-world GNSS.',independent_lateral_body_course_grading_after_estimation=True,controller_feedback_enabled=False,road_membership_verified=False,
            physical_exit_qualified=False,source_binding_verified=capture_binding is not None,capture_receipt_sha256=None if capture_receipt is None else sha(capture_receipt),source_sha256=sources,cadence=recording_cadence(recording),summary=summary,chart_transfer=transfer,return_chart_transfer=return_transfer,rows=rows)
    output.mkdir(parents=True)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False,default=encode)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('recording',type=Path)
    for key in ['track','surface','settings','output']:parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--capture-receipt',type=Path,required=True)
    parser.add_argument('--reframe-station',type=float);parser.add_argument('--return-station',type=float);args=parser.parse_args()
    report=analyze(args.recording,args.track,args.surface,args.settings,args.output,reframe_station=args.reframe_station,return_station=args.return_station,capture_receipt=args.capture_receipt)
    print(json.dumps(dict(status=report['status'],failures=report['failures'],summary=report['summary']),indent=2))
    return 0 if report['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
