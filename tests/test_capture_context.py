import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
from perception.capture_context import StationMap, SensorAnchor, align_capture
from perception.lane_geometry import fit_lane
from test_lane_geometry_analysis import fixture
from test_lane_geometry import CASES

spec = importlib.util.spec_from_file_location('capture_geometry_analysis', ROOT / 'tools/analyze/analyze_capture_lane_geometry.py')
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def test_surface_plan_conversion_on_grade_and_changing_heading():
    points = np.array([[0., 0., 0.], [0., 3., 4.], [4., 3., 4.]])
    profile = StationMap(points, [0., 5., 9.])
    assert profile.to_surface([0., 2., 4., 6., 8.]) == pytest.approx([0., 2.5, 5., 7., 9.])
    assert profile.to_plan(profile.to_surface(np.linspace(0., 8., 19))) == pytest.approx(np.linspace(0., 8., 19))
    center, right, grade = profile.frame(2.)
    assert center == pytest.approx([0., 1.5, 2.])
    assert right == pytest.approx([1., 0., 0.])
    assert grade == pytest.approx(.75)
    anchor = SensorAnchor(10., 2., 5., (0., 1., 0.), 0, 4)
    aligned = align_capture(anchor, 10.1, profile)
    assert aligned.station_plan_m == pytest.approx(2.4)
    assert aligned.station_surface_m == pytest.approx(3.)
    assert aligned.sensor_hold_age_s == pytest.approx(.1)
    assert not aligned.qualified_for_control


@pytest.mark.parametrize('time', [9.99, 10.21, float('nan')])
def test_future_or_stale_sensor_anchor_rejected(time):
    profile = StationMap([[0., 0., 0.], [0., 0., 100.]], [0., 100.])
    with pytest.raises(ValueError, match='causal sensor'):
        align_capture(SensorAnchor(10., 0., 5., (0., 1., 0.), 0, 0), time, profile)


@pytest.mark.parametrize('points,surface', [([[0., 0., 0.], [0., 1., 0.]], [0., 1.]),
                                          ([[0., 0., 0.], [0., 3., 4.]], [0., 4.]),
                                          ([[0., 0., 0.], [0., 0., float('nan')]], [0., 1.])])
def test_invalid_static_station_domain_rejected(points, surface):
    with pytest.raises(ValueError):
        StationMap(points, surface)


def native_fixture(case):
    recording, road = fixture(case)
    for key, value in list(recording.items()):
        if isinstance(value, list):
            recording[key] = value * 3
    recording['vehicle/unity_time'] = np.array([9., 10., 11.])
    recording['vehicle/speed'] = np.zeros(3)
    recording['control/velocity_profile_station_m'] = np.zeros(3)
    recording['camera/frame_ids'] = np.array([122, 123, 124])
    profile = StationMap([[0., 0., 0.], [0., 0., 40.]], [0., 40.])
    clock = {'supported': True, 'observed_valid': [True] * 3, 'timestamps': [8.99, 9.05, 10.05]}
    return recording, road, profile, clock


@pytest.mark.parametrize('case', CASES)
def test_native_adapter_forbidden_truth_poison_and_image_positive_control(case):
    recording, road, profile, clock = native_fixture(case)
    inputs, aligned = analysis.prepare_capture_inputs(recording, 1, road, profile, clock)
    baseline = fit_lane(*inputs)
    assert aligned.sensor_row == 0
    assert baseline['capture_time_s'] == 9.05
    forbidden = ['vehicle/heading_delta_deg', 'vehicle/course_delta_deg', 'vehicle/position',
                 'vehicle/road_frame_lateral_offset', 'vehicle/ground_truth_lookahead_distance',
                 'vehicle/body_slip_deg', 'vehicle/velocity',
                 'ground_truth/selected_lane_cross_track_road_frame_at_car']
    for field in forbidden:
        recording[field] = np.full((3, 3), 1e6)
    poisoned, _ = analysis.prepare_capture_inputs(recording, 1, road, profile, clock)
    assert fit_lane(*poisoned) == baseline
    assert not set(recording.reads).intersection(forbidden)
    shifted, _, _, _ = native_fixture((*case[:-1], case[-1] + .2))
    for side in ['left', 'right']:
        recording['perception/fit_points_' + side] = shifted['perception/fit_points_' + side]
    changed, _ = analysis.prepare_capture_inputs(recording, 1, road, profile, clock)
    assert fit_lane(*changed)['offset_right_m'] - baseline['offset_right_m'] == pytest.approx(.2, abs=.003)


def test_no_future_sensor_sample_and_no_hidden_yaw_input():
    recording, road, profile, clock = native_fixture(CASES[0])
    original = analysis.causal_anchor(recording, 1, 9.05)
    recording['vehicle/speed'][1:] = 1e6
    recording['control/velocity_profile_station_m'][1:] = 1e6
    recording['vehicle/rotation'][1:] = [[float('nan')] * 4] * 2
    assert analysis.causal_anchor(recording, 1, 9.05) == original
    rotation = Rotation.from_quat(recording['vehicle/rotation'][0])
    recording['vehicle/rotation'][0] = (Rotation.from_euler('y', 1.7) * rotation).as_quat()
    assert analysis.causal_anchor(recording, 1, 9.05).gravity_up_body == pytest.approx(original.gravity_up_body)
    # A future sensor row is unavailable even when its timestamp precedes a capture.
    recording['vehicle/unity_time'] = np.array([9., 9.01, 9.02])
    assert analysis.causal_anchor(recording, 0, 9.05).row == 0


def test_missing_or_invalid_capture_clock_and_startup_anchor_fail_explicitly():
    recording, road, profile, clock = native_fixture(CASES[0])
    for invalid in [dict(clock, supported=False), dict(clock, observed_valid=[True, False, True])]:
        with pytest.raises(ValueError, match='capture clock'):
            analysis.prepare_capture_inputs(recording, 1, road, profile, invalid)
    with pytest.raises(ValueError, match='No sensor anchor'):
        analysis.prepare_capture_inputs(recording, 0, road, profile, clock)


def test_physics_grader_censors_edges_and_reports_sparse_brackets(monkeypatch):
    recording, _, profile, _ = native_fixture(CASES[0])
    recording['vehicle/position'] = np.array([[.1, 0., 0.], [.2, 0., 1.], [.3, 0., 2.]])
    recording['vehicle/rotation'] = Rotation.from_euler('y', [[0.], [.02], [.04]]).as_quat()
    monkeypatch.setattr(analysis, 'pose_clock', lambda _: {'clock': 'physics_step', 't': np.array([9., 9.04, 9.1]), 'evidence': {}})
    rows = [{'capture_time_s': t, 'offset_right_m': .15, 'body_heading_right_rad': .01,
             'context': {'station_plan_m': 0.}} for t in [9.025, 9.04001, 8.99, 9.2]]
    analysis.grade_capture_rows(rows, recording, profile)
    assert rows[0]['grade_status'] == 'interpolated_physics_pose_development'
    assert rows[0]['map_frame_offset_error_m'] == pytest.approx(0.)
    assert rows[0]['body_world_error_deg'] == pytest.approx(0.)
    assert rows[0]['grader_bracket_s'] == [9., 9.04]
    assert rows[1]['grade_status'] == 'capture_physics_edge_ambiguous'
    assert rows[2]['grade_status'] == 'outside_supported_pose_bracket'
    assert rows[3]['grade_status'] == 'capture_physics_edge_ambiguous'
