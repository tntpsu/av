"""T-PERC-LANE-WIDTH-ON-GRADE (2026-11-17 diagnosed, 2026-11-21 armed): the lane lines are measured at the row of the road point D ahead, from
the camera's own geometry (perception/lookahead_row.py), not Unity's cameraLookaheadScreenY — which assumes a world-horizontal ground at
carY − 0.5, picks a road 5.15–6.92 m away on a grade, and returns −1 on 39 % of I-79 km 37's frames."""
from __future__ import annotations

import json
import math

import h5py
import numpy as np
import pytest
import yaml

from av_stack.config import load_config
from perception.lookahead_row import camera_pitch_up_rad, lookahead_row_px

FOV, H, CAM_H = 84.93, 480.0, 1.997          # Unity's vertical FOV, the image, 0.797 m ride height + 1.2 m mount


class TestTheCameraModel:
    def test_flat_road_six_metres_ahead_is_the_measured_true_row(self):
        assert lookahead_row_px(6.0, H, FOV, CAM_H) == pytest.approx(327.27, abs=0.05)      # 11-17: true row 327.27, Unity reported 328.45

    def test_a_farther_point_is_higher_in_the_image(self):
        rows = [lookahead_row_px(d, H, FOV, CAM_H) for d in (4.0, 6.0, 8.0, 15.0)]
        assert all(a > b for a, b in zip(rows, rows[1:])) and all(r > H / 2 for r in rows)

    def test_nose_down_moves_the_road_up_the_image(self):
        level = lookahead_row_px(6.0, H, FOV, CAM_H)
        assert lookahead_row_px(6.0, H, FOV, CAM_H, math.radians(-1.0)) < level < lookahead_row_px(6.0, H, FOV, CAM_H, math.radians(1.0))

    def test_a_steady_grade_does_not_move_the_row(self):
        """The car sits on the road: on a constant 5 % grade its pitch relative to the road is 0, so the row is the flat row."""
        nose_up = math.atan(0.05)
        assert lookahead_row_px(6.0, H, FOV, CAM_H, nose_up - math.atan(0.05)) == pytest.approx(lookahead_row_px(6.0, H, FOV, CAM_H))

    @pytest.mark.parametrize("args", [(0.0, H, FOV, CAM_H), (6.0, H, 0.0, CAM_H), (6.0, H, FOV, 0.0), (0.3, H, FOV, CAM_H),
                                      (float("nan"), H, FOV, CAM_H), ("x", H, FOV, CAM_H)])
    def test_unusable_geometry_gives_none(self, args):
        assert lookahead_row_px(*args) is None

    def test_pitch_sign_matches_unity(self):
        a = math.radians(2.86)                                            # Unity: a NEGATIVE x rotation lifts the nose
        assert camera_pitch_up_rad({"x": -math.sin(a / 2), "y": 0.0, "z": 0.0, "w": math.cos(a / 2)}) == pytest.approx(a, abs=1e-6)
        assert camera_pitch_up_rad({"x": 0, "y": 0, "z": 0, "w": 1}) == 0.0 and camera_pitch_up_rad(None) is None


class TestTheSwitch:
    def test_the_base_uses_the_camera_model_since_its_promotion(self):
        pc = load_config(None)["perception"]                                              # PROMOTED 2026-11-21 (round 2)
        assert pc["lookahead_row_source"] == "camera_model" and pc["vehicle_ride_height_m"] == pytest.approx(0.797)
        assert yaml.safe_load(open("config/exp_ab_lookahead_row_unity_reported.yaml")) == {"perception": {"lookahead_row_source": "unity_reported"}}

    def test_the_arm_and_its_scenario_variants(self):
        assert yaml.safe_load(open("config/exp_ab_lookahead_row_camera_model.yaml")) == {"perception": {"lookahead_row_source": "camera_model"}}
        for base in ("acc_highway", "acc_hill_highway"):
            a = yaml.safe_load(open(f"config/{base}.yaml")); b = yaml.safe_load(open(f"config/exp_ab_lookahead_row_camera_model_{base}.yaml"))
            assert b.pop("perception") == {"lookahead_row_source": "camera_model"} and a == b, base

    def test_the_orchestrator_uses_the_model_only_when_armed(self):
        from av_stack.orchestrator import AVStack
        st = AVStack.__new__(AVStack)
        geo = {"camera_vertical_fov_deg": FOV, "camera_mount_height_m": 1.2, "camera_pitch_rel_road_rad": 0.0}
        st.config = {"perception": {"lookahead_row_source": "unity_reported"}}
        assert st._camera_model_lookahead_row(geo, 6.0, H) is None
        st.config = {"perception": {"lookahead_row_source": "camera_model", "vehicle_ride_height_m": 0.797}}
        assert st._camera_model_lookahead_row(geo, 6.0, H) == pytest.approx(327.27, abs=0.05)
        assert st._camera_model_lookahead_row({**geo, "camera_vertical_fov_deg": 0.0}, 6.0, H) is None   # before Unity reports its FOV


class TestTheLint:
    @staticmethod
    def _file(tmp_path, unity_row, source="unity_reported", n=600):
        p = tmp_path / f"r_{source}.h5"
        with h5py.File(p, "w") as f:
            f["vehicle/camera_lookahead_screen_y"] = np.asarray(unity_row, dtype=float) * np.ones(n)
            f["vehicle/camera_field_of_view"] = np.full(n, FOV); f["vehicle/camera_pos_y"] = np.full(n, 1.2)
            f["vehicle/rotation"] = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)); f["vehicle/speed"] = np.full(n, 12.0)
            f["vehicle/road_grade"] = np.zeros(n); f["vehicle/ground_truth_lookahead_distance"] = np.full(n, 6.0)
            f["vehicle/unity_time"] = np.arange(n) * 0.05
            f.create_dataset("meta/runtime_config_json", data=[json.dumps({"perception": {"lookahead_row_source": source}})])
        return p

    def _check(self, p):
        from tools.debug_visualizer.backend.invariant_lint import check_lookahead_row_vs_camera_model
        with h5py.File(p, "r") as f:
            return check_lookahead_row_vs_camera_model(f)

    def test_flat_unity_row_passes(self, tmp_path):
        assert self._check(self._file(tmp_path, 328.45))["severity"] == "PASS"               # the 1.2 px the two Unity defects leave on flat

    def test_an_invalid_unity_row_warns_only_when_it_was_consumed(self, tmp_path):
        row = np.where(np.arange(600) % 3 == 0, -1.0, 328.45)
        assert self._check(self._file(tmp_path, row))["severity"] == "WARN"
        assert self._check(self._file(tmp_path, row, source="camera_model"))["severity"] == "PASS"

    def test_a_grade_shifted_unity_row_warns(self, tmp_path):
        assert self._check(self._file(tmp_path, 341.66))["severity"] == "WARN"               # +5 %: 14 px below the model row


class TestTheArmIsInTheRecording:
    """2026-11-21: the first A/B pair recorded `perception` with the two width limits only, so no recording could say which row it used."""

    def test_the_snapshot_carries_the_source_and_the_lint_requires_it(self, tmp_path):
        from data.recorder import DataRecorder
        from tools.debug_visualizer.backend import invariant_lint as il
        rec = DataRecorder(str(tmp_path), recording_name="row_snapshot")
        rec.write_runtime_config_snapshot({"perception": {"lookahead_row_source": "camera_model", "vehicle_ride_height_m": 0.797},
                                           "trajectory": {"mpc": {}}, "control": {}, "acc": {}}, None)
        rec.close()
        with h5py.File(rec.output_file, "r") as f:
            snap = json.loads(f["meta/runtime_config_json"][0])
        assert snap["perception"]["lookahead_row_source"] == "camera_model" and snap["perception"]["vehicle_ride_height_m"] == 0.797
        assert "perception.lookahead_row_source" in il.ARM_KEYS
