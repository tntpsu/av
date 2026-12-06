#!/usr/bin/env python3
"""Replay a research lane-state observer from a pinned geometry report.

Historical image-to-state alignment is unverified. This is development
evidence, never a control qualification or a measured command-age report.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from perception.lane_state import LaneStateObserver, LaneObservation, MotionSample, wrap_angle  # noqa: E402
from training.utils.geometry_labels import RoadMarkings  # noqa: E402


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def map_anchor(recording, row, road):
    station = float(recording['control/velocity_profile_station_m'][row])
    center, right = road.sample(np.array([station]))
    phi = float(np.arctan2(-right[0, 2], right[0, 0]))
    nearby, normals = road.sample(np.array([max(0., station - .5), min(road.length, station + .5)]))
    tangent = nearby[1] - nearby[0]
    distance = float(np.hypot(tangent[0], tangent[2]))
    grade = float(tangent[1] / max(distance, 1e-9))
    headings = np.arctan2(-normals[:, 2], normals[:, 0])
    curvature = -wrap_angle(headings[1] - headings[0]) / max(distance, 1e-9)
    return phi, grade, curvature


def motion_input(recording, row, road, road_id):
    phi, grade, curvature = map_anchor(recording, row, road)
    return MotionSample(float(recording['vehicle/unity_time'][row]),
                        float(recording['vehicle/speed'][row]) / float(np.sqrt(1 + grade ** 2)),
                        float(recording['vehicle/angular_velocity'][row, 1]),
                        float(np.deg2rad(recording['vehicle/wheel_steer_angle_actual'][row])),
                        phi, curvature, road_id,
                        assistance=('simulator speed/gyro/own-wheel encoder', 'GT-assisted map station',
                                    'unverified image-to-state epoch; phase0 geometry cache',
                                    'legacy geometry station domain retained; not localization qualification'))


def image_observation(recording, row, geometry, motion):
    if not geometry['optimizer_success'] or geometry['at_bound']:
        raise ValueError('Geometry fit is unsuccessful or at its declared lane-keeping bound')
    if geometry['source'] != 'offline_camera_fit_with_map_localization_and_simulated_gravity':
        raise ValueError('Unsupported geometry source')
    return LaneObservation(motion.time_s, int(recording['camera/frame_ids'][row]), geometry['offset_right_m'],
                           motion.map_heading_right_rad + geometry['body_heading_right_rad'], .05, .01,
                           motion.road_id, 'planned-lane:' + str(int(recording['control/target_lane_index'][row])), False,
                           assistance=tuple(geometry['assistance']))


def grader_heading(recording, row):
    forward = Rotation.from_quat(recording['vehicle/rotation'][row]).apply([0., 0., 1.])
    body = float(np.arctan2(forward[0], forward[2]))
    slip = float(recording['vehicle/body_slip_deg'][row])
    if not np.isfinite(slip):
        raise ValueError('Explicit body-slip truth missing; synthetic vehicle/velocity is not a course grader')
    return body, wrap_angle(body - np.deg2rad(slip))


def grade_predictions(predictions, recording):
    times = np.asarray(recording['vehicle/unity_time'][:], dtype=float)
    rotations = Rotation.from_quat(recording['vehicle/rotation'][:])
    forwards = rotations.apply(np.array([0., 0., 1.]))
    bodies = np.unwrap(np.arctan2(forwards[:, 0], forwards[:, 2]))
    courses = np.unwrap(bodies - np.deg2rad(recording['vehicle/body_slip_deg'][:]))
    offsets = np.asarray(recording['vehicle/road_frame_lateral_offset'][:], dtype=float)
    keep = np.asarray([v.decode() if isinstance(v, bytes) else str(v) for v in recording['control/lane_change_state'][:]]) == 'keep'
    keep &= recording['vehicle/speed'][:] > 2
    for prediction in predictions:
        state = prediction['state']
        prediction['grade_status'] = 'no_predicted_state'
        if state is None:
            continue
        t = state['time_s']
        end = int(np.searchsorted(times, t))
        if end == 0 or end >= len(times) or not keep[end - 1:end + 1].all() or not 0 < times[end] - times[end - 1] <= .2:
            prediction['grade_status'] = 'outside_supported_truth_interval'
            continue
        truth = [np.interp(t, times[end - 1:end + 1], values[end - 1:end + 1]) for values in [offsets, bodies, courses]]
        if not np.isfinite(truth).all():
            prediction['grade_status'] = 'missing_grader_truth'
            continue
        prediction['grade_status'] = 'measured_on_unverified_time_proxy'
        prediction['position_error_m'] = state['road_offset_right_m'] - truth[0]
        prediction['body_error_deg'] = float(np.rad2deg(wrap_angle(state['body_heading_world_right_rad'] - truth[1])))
        prediction['course_error_deg'] = float(np.rad2deg(wrap_angle(state['course_heading_world_right_rad'] - truth[2])))


def analyze(geometry_path, *, predict_horizons=(.02, .05, .10)):
    geometry_path = Path(geometry_path)
    geometry = json.loads(geometry_path.read_text())
    if geometry.get('schema_version') != 'lane_geometry_feasibility_v1' or geometry.get('stride') != 1:
        raise ValueError('A full-frame Phase0 geometry report is required')
    for key in ['recording', 'track']:
        if sha(geometry[key]) != geometry[key + '_sha256']:
            raise ValueError(f'{key} bytes differ from the pinned geometry inputs')
    for name, digest in geometry['source_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError('Cached geometry producer changed; regenerate explicitly before reuse: ' + name)
    road_id = str(Path(geometry['track']).resolve())
    road = RoadMarkings(Path(road_id))
    observer = LaneStateObserver()
    by_row = {row['row']: row for row in geometry['rows']}
    selected = sorted(set(by_row) | {row['row'] for row in geometry['failures']})
    rows, unavailable, predictions = [], [], []
    with h5py.File(geometry['recording'], 'r') as f:
        for i in selected:
            try:
                motion = motion_input(f, i, road, road_id)
                obs = image_observation(f, i, by_row[i], motion) if i in by_row else None
                result = observer.update(motion, obs)
                if result.state is None:
                    unavailable.append({'row': i, 'reason': result.reason})
                    continue
                state = result.state
                # Truth is grader-only and is read after the observer has returned.
                body, course = grader_heading(f, i)
                rows.append({'row': i, 'accepted': result.observation_accepted, 'reason': result.reason,
                             'innovation_squared': result.innovation_squared,
                             'position_error_m': state.road_offset_right_m - float(f['vehicle/road_frame_lateral_offset'][i]),
                             'body_error_deg': np.rad2deg(wrap_angle(state.body_heading_world_right_rad - body)),
                             'course_error_deg': np.rad2deg(wrap_angle(state.course_heading_world_right_rad - course)),
                             'state': asdict(state)})
                for horizon in predict_horizons:
                    predicted = observer.predict(motion.time_s + horizon)
                    predictions.append({'row': i, 'horizon_s': horizon, 'reason': predicted.reason,
                                        'state': asdict(predicted.state) if predicted.state is not None else None})
            except ValueError as error:
                unavailable.append({'row': i, 'error': str(error)})
        grade_predictions(predictions, f)
    summary = {'attempted': len(selected), 'states': len(rows), 'unavailable': len(unavailable),
               'camera_observations': len(by_row), 'accepted_observations': sum(row['accepted'] for row in rows),
               'image_rejections': sum(row['reason'] == 'image_innovation_rejected' for row in rows),
               'propagated_states': sum(row['state']['observation_freshness'] == 'propagated' for row in rows),
               'research_budget_met_frames': sum(row['state']['clearance_budget_met'] for row in rows)}
    for key, sigma in [('position_error_m', 'position_sigma_m'), ('body_error_deg', 'body_heading_sigma_rad'),
                       ('course_error_deg', 'course_heading_sigma_rad')]:
        values = np.abs([row[key] for row in rows])
        summary[key] = dict(zip(['abs_p50', 'abs_p95', 'abs_max'], map(float, np.percentile(values, [50, 95, 100])))) if len(values) else None
        errors = values if key == 'position_error_m' else np.deg2rad(values)
        sigmas = np.asarray([row['state'][sigma] for row in rows])
        summary[key + '_3sigma_coverage_pct'] = float(100 * np.mean(errors <= 3 * sigmas)) if len(rows) else None
    prediction_summary = {}
    for horizon in predict_horizons:
        selected_predictions = [p for p in predictions if p['horizon_s'] == horizon]
        graded = [p for p in selected_predictions if p['grade_status'] == 'measured_on_unverified_time_proxy']
        group = {'attempted': len(selected_predictions), 'graded': len(graded), 'censored_or_unavailable': len(selected_predictions) - len(graded)}
        for key in ['position_error_m', 'body_error_deg', 'course_error_deg']:
            values = np.abs([p[key] for p in graded])
            group[key] = dict(zip(['abs_p50', 'abs_p95', 'abs_max'], map(float, np.percentile(values, [50, 95, 100])))) if len(values) else None
        prediction_summary[str(horizon)] = group
    return {'schema_version': 'lane_motion_shadow_development_v1', 'geometry_report': str(geometry_path.resolve()),
            'geometry_report_sha256': sha(geometry_path), 'recording': geometry['recording'], 'track': road_id,
            'recording_sha256': geometry['recording_sha256'], 'summary': summary,
            'source_sha256': {name: sha(ROOT / name) for name in ['perception/lane_state.py', 'control/sideslip_plant.py',
                                                                'tools/analyze/analyze_lane_state.py']},
            'settings': asdict(observer.settings), 'rows': rows, 'unavailable': unavailable, 'predictions': predictions,
            'prediction_summary': prediction_summary,
            'qualified_for_control': False, 'capture_alignment_verified': False,
            'course_grader': 'recorded world body yaw minus explicit body_slip_deg; never synthetic vehicle/velocity',
            'limitations': ['research process/measurement covariance is uncalibrated',
                            'observation timestamp is vehicle-state proxy; camera alignment and command age unverified',
                            'legacy cached geometry station domain retained; plan-view/3D station conversion still requires audit',
                            'keep phases only; maneuver boundary association is not qualified',
                            'prediction horizons exercise the observer; no future image/pose enters prediction and no live timing claim follows']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('geometry_report', type=Path)
    parser.add_argument('--json', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.geometry_report)
    args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result['summary'], indent=2, allow_nan=False))
    return int(not result['summary']['states'])


if __name__ == '__main__':
    sys.exit(main())
