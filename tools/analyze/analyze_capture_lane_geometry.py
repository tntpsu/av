#!/usr/bin/env python3
"""Offline image geometry at direct capture epochs with causal map context.

Keeps historical proxy-time reports unchanged. No runtime steering is wired.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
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
from perception.capture_context import StationMap, SensorAnchor, align_capture  # noqa: E402
from perception.lane_geometry import Calibration, LaneEvidence, MapContext, fit_lane  # noqa: E402
from tools.camera_clock import selected_camera_clock  # noqa: E402
from tools.pose_clock import pose_clock, PHYSICS_STEP_S, EDGE_AMBIGUOUS_S  # noqa: E402
from training.utils.geometry_labels import RoadMarkings  # noqa: E402

_spec = importlib.util.spec_from_file_location('capture_geometry_helpers', Path(__file__).with_name('analyze_lane_geometry.py'))
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
SETTINGS, _sha = _helpers.SETTINGS, _helpers._sha


def causal_anchor(recording, row, capture_time_s):
    times = np.asarray(recording['vehicle/unity_time'][:row + 1], dtype=float)
    if (not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) < 0)):
        raise ValueError('Unavailable or nonmonotonic causal sensor history')
    index = int(np.searchsorted(times, capture_time_s, side='right')) - 1
    if index < 0:
        raise ValueError('No sensor anchor at or before capture')
    gravity = Rotation.from_quat(recording['vehicle/rotation'][index]).inv().apply([0., 1., 0.])
    return SensorAnchor(float(times[index]), float(recording['control/velocity_profile_station_m'][index]),
                        float(recording['vehicle/speed'][index]), tuple(gravity),
                        int(recording['control/target_lane_index'][index]), index)


def prepare_capture_inputs(recording, row, road, station_map, clock, *, sensor_anchor=None, pose_phase_uncertainty_s=.02):
    if not clock['supported'] or not clock['observed_valid'][row]:
        raise ValueError('Direct selected-image capture clock unavailable or invalid')
    capture = float(clock['timestamps'][row])
    anchor = sensor_anchor if sensor_anchor is not None else causal_anchor(recording, row, capture)
    aligned = align_capture(anchor, capture, station_map)
    if not np.isfinite(pose_phase_uncertainty_s) or not 0 <= pose_phase_uncertainty_s <= .02:
        raise ValueError('Invalid declared pose phase uncertainty')
    if pose_phase_uncertainty_s == 0 and (clock.get('clock') != 'direct_unity_physics' or sensor_anchor is None):
        raise ValueError('Zero pose-phase uncertainty requires direct physics epochs and an explicit sensor anchor')
    aligned = replace(aligned, pose_phase_uncertainty_s=pose_phase_uncertainty_s)
    lane = aligned.planned_lane
    if not 0 <= lane < road.lanes:
        raise ValueError('Planned lane outside static map')
    height, width = recording['camera/images'].shape[1:3]
    points = []
    for side in ['left', 'right']:
        observed = np.asarray(json.loads(recording['perception/fit_points_' + side][row]), dtype=float)
        if observed.ndim != 2 or observed.shape[1] != 2:
            raise ValueError('Missing raw observed boundary points')
        points.append(observed[(observed[:, 1] >= SETTINGS['row_band_fraction'][0] * height) &
                               (observed[:, 1] <= SETTINGS['row_band_fraction'][1] * height)])
    evidence = LaneEvidence(points[0][:, 1], points[0][:, 0], points[1][:, 0], capture,
                            int(recording['camera/frame_ids'][row]), points[1][:, 1])
    calibration = Calibration(width, height,
                              float(recording['vehicle/camera_horizontal_fov'][aligned.sensor_row]),
                              float(recording['vehicle/camera_field_of_view'][aligned.sensor_row]),
                              SETTINGS['mount_height_m'], SETTINGS['ride_height_m'])
    station = aligned.station_surface_m
    center, right, _ = station_map.frame(aligned.station_plan_m)
    basis = np.column_stack([right, [0., 1., 0.], [-right[2], 0., right[0]]])
    boundaries = []
    for boundary in [lane, lane + 1]:
        _, _, stations, edges = road.boundaries[boundary]
        samples = np.arange(max(0., station - 2), min(road.length, station + SETTINGS['map_horizon_m']),
                            SETTINGS['map_sampling_m'])
        paint = edges.mean(axis=1)
        xyz = np.column_stack([np.interp(samples, stations, paint[:, axis]) for axis in range(3)])
        boundaries.append((xyz - center) @ basis)
    context = MapContext(*boundaries, (lane - (road.lanes - 1) / 2) * road.lane_width, road.lane_width,
                         ('GT-assisted planner map station, causal sensor anchor',
                          'explicit plan-view to 3D surface station conversion',
                          'map-aligned scalar-speed propagation; no measured course/offset correction',
                          'planned lane at causal anchor; lane-keeping association only',
                          ('simulated yaw-free gravity, zero-order held; direct physics epochs' if pose_phase_uncertainty_s == 0 else
                           'simulated yaw-free gravity, zero-order held; physics phase up to 20ms'),
                          'fixed ride height; no suspension estimate'))
    return (evidence, calibration, context, np.asarray(aligned.gravity_up_body)), aligned


def grade_capture_rows(rows, recording, station_map):
    clock = pose_clock(recording)
    evidence = {k: v for k, v in clock.items() if k != 't'}
    if clock['clock'] != 'physics_step':
        for row in rows:
            row['grade_status'] = 'unsupported_pose_clock'
        return evidence
    times = np.asarray(clock['t'])
    unique = np.r_[True, np.diff(times) > 0]
    times = times[unique]
    positions = np.asarray(recording['vehicle/position'][:], dtype=float)[unique]
    forward = Rotation.from_quat(recording['vehicle/rotation'][:]).apply([0., 0., 1.])[unique]
    body = np.unwrap(np.arctan2(forward[:, 0], forward[:, 2]))
    for row in rows:
        capture = row['capture_time_s']
        phase = capture % PHYSICS_STEP_S
        if min(phase, PHYSICS_STEP_S - phase) <= EDGE_AMBIGUOUS_S:
            row['grade_status'] = 'capture_physics_edge_ambiguous'
            continue
        target = PHYSICS_STEP_S * np.floor(capture / PHYSICS_STEP_S)
        j = int(np.searchsorted(times, target, side='left'))
        if j == 0 or j >= len(times) or not 0 < times[j] - times[j - 1] <= .2:
            row['grade_status'] = 'outside_supported_pose_bracket'
            continue
        values = np.r_[positions[j - 1:j + 1].flatten(), body[j - 1:j + 1]]
        if not np.isfinite(values).all():
            row['grade_status'] = 'missing_grader_truth'
            continue
        alpha = (target - times[j - 1]) / (times[j] - times[j - 1])
        position = (1 - alpha) * positions[j - 1] + alpha * positions[j]
        truth_body = float((1 - alpha) * body[j - 1] + alpha * body[j])
        center, right, _ = station_map.frame(row['context']['station_plan_m'])
        estimated_body = float(np.arctan2(-right[2], right[0])) + row['body_heading_right_rad']
        row.update(grade_status='interpolated_physics_pose_development', grader_pose_time_s=float(target),
                   grader_bracket_s=[float(times[j - 1]), float(times[j])],
                   map_frame_offset_error_m=float(row['offset_right_m'] - np.dot(position - center, right)),
                   body_world_error_deg=float(np.rad2deg((estimated_body - truth_body + np.pi) % (2 * np.pi) - np.pi)),
                   grader_position_bracket_span_m=float(np.linalg.norm(positions[j] - positions[j - 1])),
                   grader_body_bracket_span_deg=float(np.rad2deg(abs(body[j] - body[j - 1]))))
    return evidence


def analyze(path, track):
    road = RoadMarkings(Path(track))
    station_map = StationMap(road.points, road.distances)
    rows, failures = [], []
    with h5py.File(path, 'r') as f:
        metadata = json.loads(f.attrs.get('metadata', '{}'))
        clock = selected_camera_clock(f)
        if not clock['supported']:
            raise ValueError('Historical/malformed recording has no supported direct capture clock: ' + clock['reason'])
        states = np.asarray([s.decode() if isinstance(s, bytes) else str(s) for s in f['control/lane_change_state'][:]])
        eligible = np.flatnonzero((f['vehicle/speed'][:] > 2) & (states == 'keep'))
        for i in eligible:
            start = time.perf_counter()
            try:
                inputs, aligned = prepare_capture_inputs(f, int(i), road, station_map, clock)
                result = fit_lane(*inputs)
                result.update(row=int(i), context=asdict(aligned), elapsed_ms=(time.perf_counter() - start) * 1000,
                              selected_capture_clock_verified=True, motion_alignment='causal_held_sensor_approximation')
                rows.append(result)
            except (ValueError, KeyError) as error:
                failures.append({'row': int(i), 'error': str(error)})
        # Grader-only pose/heading truth is first read after every estimate.
        grader_clock = grade_capture_rows(rows, f, station_map)
    graded = [r for r in rows if r['grade_status'] == 'interpolated_physics_pose_development']
    summary = {'attempted': len(eligible), 'estimates': len(rows), 'unavailable': len(failures),
               'optimizer_failures': sum(not r['optimizer_success'] for r in rows),
               'at_bound': sum(r['at_bound'] for r in rows), 'graded': len(graded),
               'grader_censored': len(rows) - len(graded), 'grader_status_counts': {}}
    for row in rows:
        status = row['grade_status']
        summary['grader_status_counts'][status] = summary['grader_status_counts'].get(status, 0) + 1
    for key in ['map_frame_offset_error_m', 'body_world_error_deg', 'image_residual_p95_px', 'elapsed_ms']:
        values = np.abs([r[key] for r in (graded if 'error' in key else rows)])
        summary[key] = dict(zip(['abs_p50', 'abs_p95', 'abs_max'], map(float, np.percentile(values, [50, 95, 100])))) if len(values) else None
    summary['sensor_hold_age_s'] = dict(zip(['min', 'p50', 'p95', 'max'], map(float, np.percentile(
        [r['context']['sensor_hold_age_s'] for r in rows], [0, 50, 95, 100])))) if rows else None
    return {'schema_version': 'direct_capture_geometry_development_v1', 'recording': str(Path(path).resolve()),
            'recording_sha256': _sha(path), 'track': str(Path(track).resolve()), 'track_sha256': _sha(track),
            'recorded_model_sha256': metadata.get('segmentation_checkpoint_sha256'),
            'settings': SETTINGS, 'maximum_sensor_hold_s': .2, 'summary': summary, 'grader_clock': grader_clock,
            'qualified_for_control': False, 'rows': rows, 'failures': failures,
            'source_sha256': {name: _sha(ROOT / name) for name in [
                'perception/capture_context.py', 'perception/lane_geometry.py', 'tools/camera_clock.py',
                'tools/analyze/analyze_capture_lane_geometry.py', 'tools/analyze/analyze_lane_geometry.py',
                'training/utils/geometry_labels.py', 'tools/gt_path_curvature_replay.py', 'tools/pose_clock.py']},
            'limitations': ['map localization remains privileged assistance; station propagation assumes map-aligned motion',
                            'gravity is causal but held; suspension, sensor noise and command epoch are unresolved',
                            'physics-clock grader interpolates sparse truth; edge ambiguities and unsupported brackets are censored',
                            'only stable moving lane keeping; no maneuver association, uncertainty calibration or closed-loop qualification']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--track-yaml', type=Path, required=True)
    parser.add_argument('--json', type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.recording, args.track_yaml)
    args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report['summary'], indent=2, allow_nan=False))
    return int(not report['summary']['estimates'])


if __name__ == '__main__':
    sys.exit(main())
