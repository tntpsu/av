#!/usr/bin/env python3
"""Offline camera/map lane-state feasibility. This tool never controls a car.

Only the image observations and declared calibration/gravity/map assistance
enter the fit. Grader lane/heading truth is read after the estimate is final.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from perception.lane_geometry import Calibration, LaneEvidence, MapContext, fit_lane  # noqa: E402
from training.utils.geometry_labels import RoadMarkings  # noqa: E402

SETTINGS = {'row_band_fraction': [.60, .75], 'map_horizon_m': 40., 'map_sampling_m': .25,
            'mount_height_m': 1.2, 'ride_height_m': .797,
            'minimum_points_per_boundary': 6, 'minimum_row_span_px': 20,
            'qualification': False}


def prepare_inputs(recording, row, road, source='recorded_points'):
    height, width = recording['camera/images'].shape[1:3]
    if source == 'recorded_points':
        points = []
        for side in ['left', 'right']:
            observed = np.asarray(json.loads(recording['perception/fit_points_' + side][row]), dtype=float)
            if observed.ndim != 2 or observed.shape[1] != 2:
                raise ValueError('Missing raw observed boundary points')
            points.append(observed[(observed[:, 1] >= SETTINGS['row_band_fraction'][0] * height) &
                                   (observed[:, 1] <= SETTINGS['row_band_fraction'][1] * height)])
        rows, left, right_rows, right = points[0][:, 1], points[0][:, 0], points[1][:, 1], points[1][:, 0]
    elif source == 'polynomial':
        coeff = np.asarray(recording['perception/lane_line_coefficients'][row], dtype=float)
        if coeff.shape != (6,):
            raise ValueError('Need two raw pixel polynomials')
        coeff = coeff.reshape(2, 3)
        rows = np.linspace(.60 * height, .75 * height, 24)
        left, right, right_rows = np.polyval(coeff[0], rows), np.polyval(coeff[1], rows), None
    else:
        raise ValueError('Unknown evidence source')
    evidence = LaneEvidence(rows, left, right, float(recording['vehicle/unity_time'][row]),
                            int(recording['camera/frame_ids'][row]), right_rows)
    calibration = Calibration(width, height, float(recording['vehicle/camera_horizontal_fov'][row]),
                              float(recording['vehicle/camera_field_of_view'][row]),
                              SETTINGS['mount_height_m'], SETTINGS['ride_height_m'])
    station = float(recording['control/velocity_profile_station_m'][row])
    lane = int(recording['control/target_lane_index'][row])
    if not np.isfinite(station) or not 0 <= station <= road.length or not 0 <= lane < road.lanes:
        raise ValueError('Declared map station/planned lane unavailable')
    center, right = road.sample(np.array([station]))
    center, right = center[0], right[0]
    forward = np.array([-right[2], 0., right[0]])
    basis = np.column_stack([right, [0., 1., 0.], forward])
    boundaries = []
    for boundary in [lane, lane + 1]:
        _, _, stations, edges = road.boundaries[boundary]
        points = edges.mean(axis=1)
        samples = np.arange(max(0, station - 2), min(road.length, station + SETTINGS['map_horizon_m']), SETTINGS['map_sampling_m'])
        points = np.column_stack([np.interp(samples, stations, points[:, axis]) for axis in range(3)])
        boundaries.append((points - center) @ basis)
    context = MapContext(*boundaries, (lane - (road.lanes - 1) / 2) * road.lane_width, road.lane_width,
                         ('GT-assisted map station from recorded planner', 'recorded baseline planned target lane',
                          'simulator gravity direction only', 'fixed ride height; no suspension estimate'))
    gravity = Rotation.from_quat(recording['vehicle/rotation'][row]).inv().apply([0., 1., 0.])
    return evidence, calibration, context, gravity


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def analyze(path, track, *, source='recorded_points', stride=10, selected_rows=None):
    if stride < 1:
        raise ValueError('Stride must be positive')
    road = RoadMarkings(Path(track))
    rows, failures = [], []
    with h5py.File(path, 'r') as f:
        metadata = json.loads(f.attrs.get('metadata', '{}'))
        states = np.asarray([s.decode() if isinstance(s, bytes) else str(s) for s in f['control/lane_change_state'][:]])
        eligible = np.flatnonzero((f['vehicle/speed'][:] > 2) & (states == 'keep'))
        selected = eligible[::stride] if selected_rows is None else np.asarray(selected_rows, dtype=int)
        if not len(selected) or not np.isin(selected, eligible).all():
            raise ValueError('No eligible rows, or requested rows outside moving/keep eligibility')
        for row in selected:
            start = time.perf_counter()
            try:
                value = fit_lane(*prepare_inputs(f, int(row), road, source))
                value['elapsed_ms'] = (time.perf_counter() - start) * 1000
                # These values grade a completed estimate; they cannot enter its inputs.
                value['offset_error_m'] = value['offset_right_m'] - float(f['vehicle/road_frame_lateral_offset'][row])
                value['heading_error_deg'] = np.rad2deg(value['body_heading_right_rad']) - float(f['vehicle/heading_delta_deg'][row])
                station = float(f['control/velocity_profile_station_m'][row])
                map_center, map_right = road.sample(np.array([station]))
                map_heading = np.arctan2(-map_right[0, 2], map_right[0, 0])
                body_forward = Rotation.from_quat(f['vehicle/rotation'][row]).apply([0., 0., 1.])
                body_heading = np.arctan2(body_forward[0], body_forward[2])
                map_relative_heading = (body_heading - map_heading + np.pi) % (2 * np.pi) - np.pi
                value['map_frame_heading_error_deg'] = np.rad2deg(value['body_heading_right_rad'] - map_relative_heading)
                value['map_vs_unity_tangent_deg'] = np.rad2deg(map_relative_heading) - float(f['vehicle/heading_delta_deg'][row])
                map_offset = np.dot(np.asarray(f['vehicle/position'][row]) - map_center[0], map_right[0])
                value['map_frame_offset_error_m'] = value['offset_right_m'] - float(map_offset)
                if not np.isfinite([value['offset_error_m'], value['heading_error_deg']]).all():
                    raise ValueError('Grader truth unavailable')
                value['row'] = int(row)
                rows.append(value)
            except (ValueError, KeyError) as error:
                failures.append({'row': int(row), 'error': str(error)})
    summary = {'eligible_frames': len(eligible), 'attempted': len(selected), 'estimates': len(rows), 'failures': len(failures),
               'at_bound': sum(row['at_bound'] for row in rows),
               'optimizer_failures': sum(not row['optimizer_success'] for row in rows)}
    for key in ['offset_error_m', 'heading_error_deg', 'map_frame_heading_error_deg', 'map_vs_unity_tangent_deg',
                'map_frame_offset_error_m', 'image_residual_p95_px', 'elapsed_ms']:
        values = np.abs([row[key] for row in rows])
        summary[key] = dict(zip(['abs_p50', 'abs_p95', 'abs_max'], map(float, np.percentile(values, [50, 95, 100])))) if len(values) else None
    return {'schema_version': 'lane_geometry_feasibility_v1', 'settings': SETTINGS, 'evidence_source': source,
            'recording': str(Path(path).resolve()), 'recording_sha256': _sha(path), 'track': str(Path(track).resolve()),
            'track_sha256': _sha(track), 'recorded_model_sha256': metadata.get('segmentation_checkpoint_sha256'),
            'stride': stride, 'summary': summary, 'rows': rows, 'failures': failures,
            'qualified_for_control': False, 'source_sha256': {
                str(p.relative_to(ROOT)): _sha(p) for p in [Path(__file__).resolve(), ROOT / 'perception/lane_geometry.py',
                                                          ROOT / 'training/utils/geometry_labels.py', ROOT / 'tools/gt_path_curvature_replay.py']}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--track-yaml', type=Path, required=True)
    parser.add_argument('--source', choices=['recorded_points', 'polynomial'], default='recorded_points')
    parser.add_argument('--stride', type=int, default=10)
    parser.add_argument('--json', type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.recording, args.track_yaml, source=args.source, stride=args.stride)
    args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report['summary'], indent=2, allow_nan=False))
    return int(not report['summary']['estimates'])


if __name__ == '__main__':
    sys.exit(main())
