"""T-PERC-LANE-ASSIGNMENT (2026-12-03): the segmentation decoder's lane assignment — `perception.lane_assignment`.

`class_median` (legacy): one line per class, the per-row median of all its pixels. `nearest_pair`: line candidates clustered regardless of class and
tracked down the fit band; the nearest candidate left and right of the image centre are the ego lane. The mask read of 2026-12-02 on `highway_3lane`
(fixtures/segmentation_masks_highway_3lane; the 12-03 correction) shows both ego-lane dividers as class 2 — the right one continuous, the left one only
in its dash rows — and class 1 only as a hood-edge artefact outside the fit band: the legacy class-2 median follows the right line, one line reaches
the orchestrator, and its single-line path completes a 7.0 m lane (Perception 77 on the L set). A SYNTHETIC two-class-1-lines case is kept below as
the decoder-level collapse the median rule has by construction."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from perception.inference import LaneDetectionInference

H, W = 480, 640
FIXTURES = Path(__file__).parent / "fixtures" / "segmentation_masks_highway_3lane"


def _decoder(mode: str, ransac: bool = False) -> LaneDetectionInference:
    """The decoder without its models (the production constructor loads torch checkpoints); only the attributes _mask_to_lane_data reads."""
    d = LaneDetectionInference.__new__(LaneDetectionInference)
    d.segmentation_fit_min_row_ratio = 0.20; d.segmentation_fit_max_row_ratio = 0.75          # the production band (config/av_stack_config.yaml)
    d.segmentation_ransac_enabled = ransac; d.segmentation_ransac_residual_px = 6.0; d.segmentation_ransac_min_inliers = 10; d.segmentation_ransac_max_trials = 40
    d.lane_assignment = mode; d.last_num_lines_detected = None; d.last_lane_candidates_x_near = []
    return d


def _line(mask: np.ndarray, x_bottom: float, x_top: float, cls: int, dashed: bool = False, y0: int = 96, y1: int = 360) -> None:
    """A lane line as the camera sees it: straight from (x_bottom, y1) at the near rows to (x_top, y0) far away; dashed = 20-row dashes, 30-row gaps."""
    for y in range(y0, y1):
        if dashed and ((y - y0) // 25) % 2 == 1:
            continue
        x = x_bottom + (x_top - x_bottom) * (y1 - y) / (y1 - y0)
        mask[y, int(round(x)) - 3: int(round(x)) + 4] = cls


def _x_near(coeffs, y: int = int(H * 0.75) - 1) -> float:
    return float(np.polyval(coeffs, y))


class TestSyntheticMasks:
    def test_one_line_per_class_gives_the_same_pair_under_both_rules(self):
        """A two-line road: class 1 left, class 2 right — the nearest pair IS the class pair; the fits agree within a pixel."""
        m = np.zeros((H, W), np.uint8); _line(m, 230, 300, 1); _line(m, 410, 340, 2)
        legacy, _, _, _ = _decoder("class_median")._mask_to_lane_data(m, (H, W))
        new, fl, fr, _ = _decoder("nearest_pair")._mask_to_lane_data(m, (H, W))
        assert legacy[0] is not None and legacy[1] is not None and new[0] is not None and new[1] is not None
        assert abs(_x_near(legacy[0]) - _x_near(new[0])) < 1.5 and abs(_x_near(legacy[1]) - _x_near(new[1])) < 1.5
        assert len(fl) >= 6 and len(fr) >= 6

    def test_two_lines_of_one_class_collapse_under_the_legacy_rule_and_separate_under_the_new_one(self):
        """Synthetic: two class-1 lines (not what the real masks show — see the module docstring) — the median rule fits one line between them."""
        m = np.zeros((H, W), np.uint8)
        _line(m, 237, 300, 1, dashed=True); _line(m, 403, 340, 1, dashed=True)          # the ego lane's dividers (0.37 / 0.63 of the width)
        _line(m, 70, 262, 2, dashed=True); _line(m, 570, 378, 2, dashed=True)           # the outer lines
        d_old = _decoder("class_median"); legacy, _, _, _ = d_old._mask_to_lane_data(m, (H, W))
        assert legacy[0] is not None and 0.42 * W < _x_near(legacy[0]) < 0.58 * W     # the median of two lines: a phantom near the image centre
        assert d_old.last_num_lines_detected is None
        d_new = _decoder("nearest_pair"); new, _, _, _ = d_new._mask_to_lane_data(m, (H, W))
        assert new[0] is not None and new[1] is not None
        assert abs(_x_near(new[0]) - 237) < 6 and abs(_x_near(new[1]) - 403) < 6        # the two dividers nearest the car
        assert d_new.last_num_lines_detected == 4 and len(d_new.last_lane_candidates_x_near) == 4

    def test_the_car_in_the_right_lane_takes_its_own_dividers(self):
        """Centre column 320: the nearest candidate left of it and the nearest right of it, whatever the classes say."""
        m = np.zeros((H, W), np.uint8)
        _line(m, 150, 270, 2); _line(m, 300, 320, 1); _line(m, 480, 380, 1)
        new, _, _, _ = _decoder("nearest_pair")._mask_to_lane_data(m, (H, W))
        assert abs(_x_near(new[0]) - 300) < 6 and abs(_x_near(new[1]) - 480) < 6

    def test_a_single_line_leaves_the_other_side_none(self):
        m = np.zeros((H, W), np.uint8); _line(m, 410, 340, 2)
        d = _decoder("nearest_pair"); new, fl, fr, _ = d._mask_to_lane_data(m, (H, W))
        assert new[0] is None and new[1] is not None and fl == [] and len(fr) >= 6 and d.last_num_lines_detected == 1

    def test_an_empty_mask_gives_no_lines(self):
        d = _decoder("nearest_pair"); new, fl, fr, _ = d._mask_to_lane_data(np.zeros((H, W), np.uint8), (H, W))
        assert new == [None, None] and fl == [] and fr == [] and d.last_num_lines_detected == 0

    def test_the_legacy_rule_is_untouched_code(self):
        """The kill-switch arm runs the 2026-04 decoder body: a class-median line fitted through every class-1 pixel, so two class-1 lines
        collapse into one — the defect, kept on record."""
        m = np.zeros((H, W), np.uint8); _line(m, 237, 300, 1); _line(m, 403, 340, 1)
        legacy, fl, fr, _ = _decoder("class_median")._mask_to_lane_data(m, (H, W))
        assert legacy[1] is None and fr == [] and legacy[0] is not None and abs(_x_near(legacy[0]) - 320) < 15


class TestRecordedThreeLaneMasks:
    """The six masks of the 2026-12-02 mask read (the car in the middle lane of `highway_3lane`)."""

    @pytest.fixture(scope="class")
    def masks(self):
        files = sorted(FIXTURES.glob("frame_*.png")); assert len(files) == 6
        return [cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in files]

    def test_the_legacy_decoder_finds_only_the_right_divider(self, masks):
        """Class 1 never enters the fit band (its blobs sit in rows 377–382); the class-2 median follows the continuous right line: [None, right]."""
        for m in masks:
            legacy, fl, fr, _ = _decoder("class_median")._mask_to_lane_data(m, (H, W))
            assert legacy[0] is None and fl == [] and legacy[1] is not None and 0.62 * W < _x_near(legacy[1]) < 0.72 * W, (legacy[0], _x_near(legacy[1]))

    def test_the_nearest_pair_keeps_the_right_divider_and_recovers_the_left_dashes_when_they_are_in_the_band(self, masks):
        lefts = 0
        for m in masks:
            d = _decoder("nearest_pair"); new, _, _, _ = d._mask_to_lane_data(m, (H, W))
            assert new[1] is not None and 0.62 * W < _x_near(new[1]) < 0.72 * W                    # the right divider on every mask (≈ 0.67 of the width)
            assert d.last_num_lines_detected <= 2                                                     # the hood-edge class-1 blobs never become candidates
            if new[0] is not None:
                assert 0.30 * W < _x_near(new[0]) < 0.36 * W; lefts += 1                               # the left divider's dashes (≈ 0.33)
        assert lefts >= 4                                                                              # 4 of the 6 recorded masks carry the left dashes in the band


def test_the_recorder_round_trips_num_lines_detected(tmp_path):
    import h5py
    from data.formats.data_format import PerceptionOutput, RecordingFrame
    from data.recorder import DataRecorder
    rec = DataRecorder(str(tmp_path), recording_name="num_lines_detected")
    for i, n in enumerate((None, 4, 2, None)):
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, perception_output=PerceptionOutput(timestamp=float(i), num_lanes_detected=2, num_lines_detected=n)))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        assert f["perception/num_lines_detected"][:].tolist() == [-1, 4, 2, -1] and f["perception/num_lanes_detected"][:].tolist() == [2, 2, 2, 2]


@pytest.mark.parametrize("cfg, expected", [
    ({}, {"lane_assignment": "class_median", "single_line_completion": "legacy"}),
    ({"perception": {"lane_assignment": "nearest_pair", "single_line_completion": "lane_model"}},
     {"lane_assignment": "nearest_pair", "single_line_completion": "lane_model"}),
])
def test_the_recording_proves_the_decoder_and_completion_arm(tmp_path, cfg, expected):
    import json
    import h5py
    from data.recorder import DataRecorder
    from tools.debug_visualizer.backend import invariant_lint as il
    rec = DataRecorder(str(tmp_path), recording_name="perception_arm")
    rec.write_runtime_config_snapshot(cfg)
    rec.close()
    with h5py.File(rec.output_file, "r+") as f:
        snap = json.loads(f["meta/runtime_config_json"][0])
        assert {k: snap["perception"][k] for k in expected} == expected
        report = il.check_snapshot_arm_keys(f)
        for key, value in expected.items():
            assert report["value"]["present"][f"perception.{key}"] == value
        del snap["perception"]["lane_assignment"]
        f["meta/runtime_config_json"][0] = json.dumps(snap)
        assert "perception.lane_assignment" in il.check_snapshot_arm_keys(f)["value"]["missing"]


@pytest.mark.parametrize('stripe', [[0, 3], [0, 2, 5], [0, 1, 4, 5], [0, 1, 2, 6, 7, 9]])
def test_nearest_pair_uses_true_rank_median_across_holes(stripe):
    mask = np.zeros((H, W), np.uint8)
    for base in (210, 430):
        mask[180:360, base + np.array(stripe)] = 2
    _, left, right, _ = _decoder('nearest_pair')._mask_to_lane_data(mask, (H, W))
    for base, points in ((210, left), (430, right)):
        assert len(points) >= 6
        assert all(x == base + np.median(stripe) for x, y in points)
