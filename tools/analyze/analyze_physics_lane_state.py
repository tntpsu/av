#!/usr/bin/env python3
"""Offline camera/motion shadow at directly recorded physics epochs.

Held own sensors, assisted map localization and sparse interpolated graders
remain development approximations. This cannot qualify a controller source.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from perception.capture_context import StationMap, SensorAnchor
from perception.lane_geometry import fit_lane
from perception.lane_state import LaneStateObserver, LaneObservation, MotionSample, wrap_angle
from tools.camera_clock import direct_physics_clock
_spec = importlib.util.spec_from_file_location('physics_capture_geometry', Path(__file__).with_name('analyze_capture_lane_geometry.py'))
_capture_geometry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_capture_geometry)
prepare_capture_inputs = _capture_geometry.prepare_capture_inputs
from training.utils.geometry_labels import RoadMarkings


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def physics_sensor_anchor(recording, row, capture_time_s, clock):
    if not clock['supported']:
        raise ValueError('Direct vehicle physics clock unavailable')
    times = clock['timestamps'][:row+1]
    eligible = clock['observed_valid'][:row+1] & (times <= capture_time_s)
    indices = np.flatnonzero(eligible)
    if not len(indices):
        raise ValueError('No causal available sensor anchor at or before image physics epoch')
    index = int(indices[-1])
    gravity = Rotation.from_quat(recording['vehicle/rotation'][index]).inv().apply([0.,1.,0.])
    return SensorAnchor(float(times[index]), float(recording['control/velocity_profile_station_m'][index]),
                        float(recording['vehicle/speed'][index]), tuple(gravity),
                        int(recording['control/target_lane_index'][index]), index)


def map_motion(recording, context, station_map, road_id):
    _, right, grade = station_map.frame(context.station_plan_m)
    heading = float(np.arctan2(-right[2], right[0]))
    stations = np.clip([context.station_plan_m-.5, context.station_plan_m+.5],0,station_map.plan[-1])
    normals = [station_map.frame(s)[1] for s in stations]
    headings = [float(np.arctan2(-n[2],n[0])) for n in normals]
    curvature = -wrap_angle(headings[1]-headings[0])/max(float(stations[1]-stations[0]),1e-9)
    i = context.sensor_row
    return MotionSample(context.capture_time_s, float(recording['vehicle/speed'][i])/np.sqrt(1+grade**2),
                        float(recording['vehicle/angular_velocity'][i,1]),
                        float(np.deg2rad(recording['vehicle/wheel_steer_angle_actual'][i])),
                        heading, curvature, road_id,
                        assistance=('direct image and vehicle physics epochs; no render-time flooring',
                                    'causal held simulator scalar speed/world-up gyro/own-wheel encoder',
                                    'GT-assisted plan-view map station; static map geometry',
                                    'held yaw-free gravity; sensor hold and map-aligned propagation remain approximate'))


def grade_states(rows, recording, clock, station_map):
    """Read grader truth only after estimates; retain exact vs interpolated status."""
    indices = np.flatnonzero(clock['observed_valid'])
    times = clock['timestamps'][indices]
    if len(times):
        indices = indices[np.r_[np.diff(times)>0,True]]
        times = clock['timestamps'][indices]
    positions = np.asarray(recording['vehicle/position'][:])[indices]
    forwards = Rotation.from_quat(recording['vehicle/rotation'][:]).apply([0.,0.,1.])[indices]
    bodies = np.unwrap(np.arctan2(forwards[:,0], forwards[:,2]))
    slips = np.deg2rad(np.asarray(recording['vehicle/body_slip_deg'][:])[indices])
    courses = bodies-slips
    states = np.array([v.decode() if isinstance(v,bytes) else str(v) for v in recording['control/lane_change_state'][:]])
    keep = (states[indices]=='keep') & (np.asarray(recording['vehicle/speed'][:])[indices]>2)
    for row in rows:
        row['grade_status']='no_estimated_state'
        state=row.get('state')
        if state is None: continue
        target=state['time_s']; j=int(np.searchsorted(times,target))
        if j<len(times) and times[j]==target:
            lo=hi=j;alpha=0.;status='exact_recorded_physics_pose_development'
        elif 0<j<len(times) and 0<times[j]-times[j-1]<=.2:
            lo,hi=j-1,j;alpha=(target-times[lo])/(times[hi]-times[lo]);status='interpolated_direct_physics_pose_development'
        else:
            row['grade_status']='outside_supported_truth_bracket';continue
        if not keep[lo:hi+1].all():
            row['grade_status']='truth_bracket_not_stable_lane_keeping';continue
        position=(1-alpha)*positions[lo]+alpha*positions[hi]
        body=float((1-alpha)*bodies[lo]+alpha*bodies[hi]);course=float((1-alpha)*courses[lo]+alpha*courses[hi])
        if not np.isfinite(np.r_[position,body,course]).all():
            row['grade_status']='missing_grader_truth';continue
        try: center,right,_=station_map.frame(row['grader_map_station_plan_m'])
        except ValueError:
            row['grade_status']='outside_static_map';continue
        row.update(grade_status=status, grader_bracket_s=[float(times[lo]),float(times[hi])],
                   grader_position_bracket_span_m=float(np.linalg.norm(positions[hi]-positions[lo])),
                   position_error_m=float(state['road_offset_right_m']-np.dot(position-center,right)),
                   body_error_deg=float(np.rad2deg(wrap_angle(state['body_heading_world_right_rad']-body))),
                   course_error_deg=float(np.rad2deg(wrap_angle(state['course_heading_world_right_rad']-course))))


def summarize(rows):
    graded=[r for r in rows if 'position_error_m' in r]
    result={'attempted':len(rows),'states':sum(r.get('state') is not None for r in rows),'graded':len(graded),
            'grade_status_counts':{},'accepted_observations':sum(r.get('observation_accepted',False) for r in rows),
            'research_budget_met_states':sum(r.get('state') is not None and r['state']['clearance_budget_met'] for r in rows)}
    for row in rows:
        status=row['grade_status']; result['grade_status_counts'][status]=result['grade_status_counts'].get(status,0)+1
    for field,sigma in [('position_error_m','position_sigma_m'),('body_error_deg','body_heading_sigma_rad'),('course_error_deg','course_heading_sigma_rad')]:
        values=np.abs([r[field] for r in graded]); sigmas=np.array([r['state'][sigma] for r in graded])
        result[field]=dict(zip(['abs_p50','abs_p95','abs_max'],map(float,np.percentile(values,[50,95,100])))) if len(values) else None
        result[field+'_development_3sigma_coverage_pct']=float(100*np.mean((values if field=='position_error_m' else np.deg2rad(values))<=3*sigmas)) if len(values) else None
    return result


def analyze(path, track, horizons=(.02,.05,.1)):
    path,track=Path(path),Path(track)
    road=RoadMarkings(track); station_map=StationMap(road.points,road.distances)
    observer=LaneStateObserver(); rows=[]; predictions=[]; geometry=[]; failures=[];previous_pose=None
    with h5py.File(path) as f:
        camera=direct_physics_clock(f); vehicle=direct_physics_clock(f,'vehicle')
        if not camera['supported'] or not vehicle['supported']:
            raise ValueError('Direct image and vehicle physics clocks are required; no historical fallback')
        metadata=json.loads(f.attrs.get('metadata','{}'))
        states=np.array([v.decode() if isinstance(v,bytes) else str(v) for v in f['control/lane_change_state'][:]])
        eligible=np.flatnonzero((f['vehicle/speed'][:]>2)&(states=='keep'))
        for i in eligible:
            i=int(i); out={'row':i,'state':None,'reason':'unavailable'};rows.append(out)
            try:
                start=time.perf_counter();capture=float(camera['timestamps'][i])
                if not camera['observed_valid'][i]: raise ValueError('Selected image physics clock unavailable')
                anchor=physics_sensor_anchor(f,i,capture,vehicle)
                inputs,context=prepare_capture_inputs(f,i,road,station_map,camera,sensor_anchor=anchor,pose_phase_uncertainty_s=0.)
                fit=fit_lane(*inputs); fit.update(row=i,context=asdict(context),elapsed_ms=(time.perf_counter()-start)*1000)
                geometry.append(fit)
                if not fit['optimizer_success'] or fit['at_bound']: raise ValueError('Image geometry unsuccessful or at bound')
                motion=map_motion(f,context,station_map,str(track.resolve()))
                out['sensor_hold_age_s']=context.sensor_hold_age_s
                out['grader_map_station_plan_m']=context.station_plan_m
                if previous_pose is not None and capture==previous_pose:
                    out['reason']='duplicate_physics_pose_image_not_fused';continue
                obs=LaneObservation(capture,int(f['camera/frame_ids'][i]),fit['offset_right_m'],
                                    motion.map_heading_right_rad+fit['body_heading_right_rad'],.05,.01,motion.road_id,
                                    'planned-lane:'+str(context.planned_lane),False,assistance=tuple(fit['assistance']))
                result=observer.update(motion,obs);previous_pose=capture
                out.update(reason=result.reason,observation_accepted=result.observation_accepted,
                           innovation_squared=result.innovation_squared,state=asdict(result.state) if result.state else None)
                for horizon in horizons:
                    predicted=observer.predict(capture+horizon)
                    predictions.append({'row':i,'horizon_s':horizon,'reason':predicted.reason,
                                        'grader_map_station_plan_m':context.station_plan_m+motion.speed_horizontal_mps*horizon,
                                        'state':asdict(predicted.state) if predicted.state else None})
            except (ValueError,KeyError) as error:
                out['reason']=str(error);failures.append({'row':i,'error':str(error)})
        # This is the first use of vehicle position/body heading/course as grader data.
        grade_states(rows,f,vehicle,station_map);grade_states(predictions,f,vehicle,station_map)
    files=['perception/capture_context.py','perception/lane_geometry.py','perception/lane_state.py','physics_clock_contract.py',
           'tools/camera_clock.py','tools/analyze/analyze_capture_lane_geometry.py','tools/analyze/analyze_physics_lane_state.py',
           'tools/analyze/analyze_lane_geometry.py','training/utils/geometry_labels.py','tools/gt_path_curvature_replay.py','control/sideslip_plant.py']
    return dict(schema_version='direct_physics_lane_state_shadow_development_v1',recording=str(path.resolve()),recording_sha256=sha(path),
                track=str(track.resolve()),track_sha256=sha(track),recorded_model_sha256=metadata.get('segmentation_checkpoint_sha256'),
                source_sha256={name:sha(ROOT/name) for name in files},summary=summarize(rows),
                prediction_summary={str(h):summarize([r for r in predictions if r['horizon_s']==h]) for h in horizons},
                rows=rows,predictions=predictions,geometry=geometry,failures=failures,qualified_for_control=False,
                limitations=['Stable moving lane keeping only; no maneuver/boundary identity or runtime command application clock',
                             'Direct timestamps do not qualify causal held gravity, scalar speed, world-up gyro projection or assisted map station',
                             'Image/motion covariance priors unchanged and uncalibrated; coverage is development evidence, not a calibration pass',
                             'Sparse grader pose/course interpolated only inside explicit <=200ms brackets; no physics-time flooring',
                             'No closed-loop camera feedback, all-writer source proof or safety promotion'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording',type=Path);parser.add_argument('--track-yaml',type=Path,required=True);parser.add_argument('--json',type=Path,required=True)
    args=parser.parse_args();report=analyze(args.recording,args.track_yaml)
    args.json.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report['summary'],indent=2));return int(not report['summary']['states'])

if __name__=='__main__':sys.exit(main())
