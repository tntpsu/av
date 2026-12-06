import copy
from dataclasses import asdict
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('motion_analysis', ROOT / 'tools/analyze/analyze_lane_state.py')
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class Recording(dict):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.reads = []

    def __getitem__(self, key):
        self.reads.append(key)
        return super().__getitem__(key)


class Road:
    length = 100.

    def sample(self, stations):
        s = np.asarray(stations)
        return np.column_stack([s * 0, .1 * s, s]), np.tile([1., 0., 0.], (len(s), 1))


def recording():
    return Recording({'control/velocity_profile_station_m': np.array([20.]),
                      'vehicle/unity_time': np.array([1.]), 'vehicle/speed': np.array([10 * np.sqrt(1.01)]),
                      'vehicle/angular_velocity': np.array([[0., .1, 0.]]),
                      'vehicle/wheel_steer_angle_actual': np.array([3.]),
                      'camera/frame_ids': np.array([123]), 'control/target_lane_index': np.array([1])})


@pytest.mark.parametrize('offset,heading', [(-.2, -.03), (-.1, .02), (0., 0.), (.1, -.02), (.2, .03)])
def test_motion_and_image_adapter_ignore_forbidden_truth(offset, heading):
    f = recording()
    geometry = {'optimizer_success': True, 'at_bound': False,
                'source': 'offline_camera_fit_with_map_localization_and_simulated_gravity',
                'offset_right_m': offset, 'body_heading_right_rad': heading, 'assistance': ['declared map context']}
    m = analysis.motion_input(f, 0, Road(), 'road')
    o = analysis.image_observation(f, 0, geometry, m)
    forbidden = ['vehicle/position', 'vehicle/velocity', 'vehicle/rotation', 'vehicle/heading_delta_deg',
                 'vehicle/course_delta_deg', 'vehicle/body_slip_deg', 'vehicle/road_frame_lateral_offset']
    for key in forbidden:
        f[key] = np.array([1e6])
    geometry.update({'body_error_deg': 1e6, 'offset_error_m': 1e6, 'truth_heading': 1e6})
    assert analysis.motion_input(f, 0, Road(), 'road') == m
    assert analysis.image_observation(f, 0, geometry, m) == o
    assert not set(forbidden).intersection(f.reads)
    assert m.speed_horizontal_mps == pytest.approx(10.)
    assert m.wheel_angle_left_rad == pytest.approx(np.deg2rad(3.))
    assert m.yaw_rate_right_radps == pytest.approx(.1)
    assert not o.capture_alignment_verified


def test_course_grader_uses_explicit_slip_and_never_placeholder_velocity():
    f = Recording({'vehicle/rotation': np.array([Rotation.from_euler('Y', .5).as_quat()]),
                   'vehicle/body_slip_deg': np.array([np.rad2deg(.1)]),
                   'vehicle/velocity': np.array([[999., 0., -999.]])})
    body, course = analysis.grader_heading(f, 0)
    assert body == pytest.approx(.5)
    assert course == pytest.approx(.4)
    assert 'vehicle/velocity' not in f.reads
    f['vehicle/body_slip_deg'] = np.array([np.nan])
    with pytest.raises(ValueError, match='synthetic vehicle/velocity'):
        analysis.grader_heading(f, 0)


@pytest.mark.parametrize('change', [{'optimizer_success': False}, {'at_bound': True}, {'source': 'truth'}])
def test_invalid_cached_geometry_does_not_become_an_observation(change):
    f = recording()
    geometry = {'optimizer_success': True, 'at_bound': False,
                'source': 'offline_camera_fit_with_map_localization_and_simulated_gravity'} | change
    with pytest.raises(ValueError):
        analysis.image_observation(f, 0, geometry, analysis.motion_input(f, 0, Road(), 'road'))


def test_future_truth_only_changes_grades_not_predictions():
    f = Recording({'vehicle/unity_time': np.array([0., .05, .1]),
                   'vehicle/rotation': Rotation.from_euler('Y', np.array([[0.], [.1], [.2]])).as_quat(),
                   'vehicle/body_slip_deg': np.zeros(3), 'vehicle/road_frame_lateral_offset': np.array([0., .2, .4]),
                   'control/lane_change_state': np.array([b'keep'] * 3), 'vehicle/speed': np.full(3, 10.)})
    predictions = [{'state': {'time_s': .05, 'road_offset_right_m': 0., 'body_heading_world_right_rad': 0.,
                               'course_heading_world_right_rad': 0.}}]
    states_before = copy.deepcopy([p['state'] for p in predictions])
    analysis.grade_predictions(predictions, f)
    assert [p['state'] for p in predictions] == states_before
    assert predictions[0]['position_error_m'] == pytest.approx(-.2)
    assert predictions[0]['body_error_deg'] == pytest.approx(-np.rad2deg(.1))
    f['control/lane_change_state'] = np.array([b'keep', b'change', b'keep'])
    analysis.grade_predictions(predictions, f)
    assert predictions[0]['grade_status'] == 'outside_supported_truth_interval'
