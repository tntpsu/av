import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
from test_lane_geometry import CASES, scene
from perception.lane_geometry import fit_lane

lane_spec = importlib.util.spec_from_file_location('audit_legacy_lane_model', ROOT / 'av_stack/lane_model.py')
legacy = importlib.util.module_from_spec(lane_spec)
sys.modules[lane_spec.name] = legacy
lane_spec.loader.exec_module(legacy)
LaneModel = legacy.LaneModel

spec = importlib.util.spec_from_file_location('lane_geometry_analysis', ROOT / 'tools/analyze/analyze_lane_geometry.py')
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class Recording(dict):
    def __getitem__(self, key):
        self.reads.append(key)
        return super().__getitem__(key)


def fixture(case):
    evidence, calibration, context, gravity, rotation = scene(*case)
    fields = {'camera/images': SimpleNamespace(shape=(1, 480, 640, 3)),
              'perception/fit_points_left': [json.dumps(np.column_stack([evidence.left_x_px, evidence.rows_px]).tolist())],
              'perception/fit_points_right': [json.dumps(np.column_stack([evidence.right_x_px, evidence.rows_px]).tolist())],
              'vehicle/unity_time': [10.], 'camera/frame_ids': [123],
              'vehicle/camera_horizontal_fov': [calibration.horizontal_fov_deg],
              'vehicle/camera_field_of_view': [calibration.vertical_fov_deg],
              'control/velocity_profile_station_m': [0.], 'control/target_lane_index': [0],
              'vehicle/rotation': [Rotation.from_matrix(rotation).as_quat()]}
    boundaries = []
    for index, points in enumerate([context.left_boundary_xyz, context.right_boundary_xyz]):
        boundaries.append((index, 2, points[:, 2], np.stack([points, points], axis=1)))
    road = SimpleNamespace(lanes=1, lane_width=3.6, length=40., boundaries=boundaries,
                           sample=lambda stations: (np.zeros((len(stations), 3)), np.tile([1., 0., 0.], (len(stations), 1))))
    recording = Recording(fields)
    recording.reads = []
    return recording, road


@pytest.mark.parametrize('case', CASES)
def test_adapter_truth_poison_and_legacy_positive_control(case):
    recording, road = fixture(case)
    baseline = fit_lane(*analysis.prepare_inputs(recording, 0, road))
    forbidden = ['vehicle/heading_delta_deg', 'vehicle/course_delta_deg', 'vehicle/position',
                 'vehicle/road_frame_lateral_offset', 'vehicle/ground_truth_lookahead_distance',
                 'ground_truth/selected_lane_cross_track_road_frame_at_car',
                 'vehicle/camera_pos_x', 'vehicle/camera_pos_y', 'vehicle/camera_pos_z']
    for field in forbidden:
        recording[field] = np.array([1e6])
    poisoned = fit_lane(*analysis.prepare_inputs(recording, 0, road))
    assert not set(recording.reads).intersection(forbidden)
    assert poisoned == baseline
    state = {'roadFrameLateralOffset': case[4] + 1.8, 'groundTruthLaneCount': 2,
             'groundTruthLaneWidthM': 3.6, 'groundTruthEgoLaneIndex': 1}
    old = LaneModel.from_vehicle_state(state, target_lane_index=1).target_cross_track_m
    state['roadFrameLateralOffset'] += .4
    changed = LaneModel.from_vehicle_state(state, target_lane_index=1).target_cross_track_m
    assert changed - old == pytest.approx(.4)


def test_missing_points_and_unknown_source_fail_closed():
    recording, road = fixture(CASES[0])
    recording['perception/fit_points_left'] = ['[]']
    with pytest.raises(ValueError, match='Missing raw observed'):
        analysis.prepare_inputs(recording, 0, road)
    with pytest.raises(ValueError, match='Unknown evidence source'):
        analysis.prepare_inputs(recording, 0, road, 'truth')
