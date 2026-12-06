"""Accuracy must catch the wrong lane, even when it is stable or brief."""
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

import drive_summary_core as core
from tools.perception_quality import lane_accuracy_metrics as accuracy, lane_detection_metrics as detection


def lines(centre, width=3.6):
    return np.asarray(centre) - width / 2, np.asarray(centre) + width / 2


def test_a_correct_completed_lane_counts_as_detected():
    left, right = lines(np.zeros(100))
    assert detection(100, np.ones(100), left, right, basis="lane_pair")["rate_pct"] == 100
    assert detection(100, np.ones(100), left, right, basis="line_count")["rate_pct"] == 0


def test_missing_reversed_zero_nonfinite_and_truncated_pairs_are_not_detected():
    left = [-1.8, 0, 1.8, np.nan, -1.8, -8]
    right = [1.8, 0, -1.8, 1.8, np.inf, 8]
    assert detection(10, np.full(10, 2), left, right, basis="lane_pair")["rate_pct"] == 10
    assert detection(10, np.full(10, 2), None, None, basis="lane_pair")["rate_pct"] == 0
    assert detection(0, [], [], [], basis="lane_pair")["rate_pct"] == 0
    with pytest.raises(ValueError):
        detection(10, None, None, None, basis="typo")


def test_perfect_detector_on_a_curve_is_free_but_a_stable_wrong_lane_is_not():
    gt = 1.2 * np.sin(np.arange(400) / 30)
    gl, gr = lines(gt)
    assert accuracy(gl, gr, gl, gr)["penalty"] == 0
    pl, pr = lines(gt + 3.6)
    a = accuracy(pl, pr, gl, gr)
    assert a["status"] == "measured" and a["penalty"] == 100
    assert a["centre_median_abs_m"] == pytest.approx(3.6)


def test_absolute_errors_do_not_cancel_and_width_error_counts():
    gl, gr = lines(np.zeros(400))
    pl, pr = lines(np.tile([-0.5, 0.5], 200))
    a = accuracy(pl, pr, gl, gr)
    assert a["centre_median_abs_m"] == pytest.approx(0.5) and a["penalty"] > 0
    pl, pr = lines(np.zeros(400), width=7.2)
    assert accuracy(pl, pr, gl, gr)["penalty"] == 100


def test_a_shorter_wrong_lane_stretch_cannot_hide_in_the_drive_median():
    gl, gr = lines(np.zeros(1000))
    centre = np.zeros(1000)
    centre[800:950] = 3.6
    pl, pr = lines(centre)
    window = np.zeros(1000, dtype=bool)
    window[780:800] = True
    window[950:] = True
    a = accuracy(pl, pr, gl, gr, window)
    assert len(a["stretches"]) == 2 and a["penalty"] == 100
    # Only the manoeuvre is wrong: no deduction outside it.
    centre[:] = 0
    centre[window] = 3.6
    assert accuracy(*lines(centre), gl, gr, window)["penalty"] == 0


def test_insufficient_or_missing_truth_is_explicitly_unmeasured():
    gl, gr = lines(np.zeros(100))
    assert accuracy(gl, gr, None, None)["status"] == "missing_lane_lines"
    assert accuracy(gl[:49], gr[:49], gl, gr)["status"] == "too_few_valid_frames"
    a = accuracy(gl, gr, np.full(100, np.nan), gr)
    assert a["status"] == "too_few_valid_frames" and a["coverage_pct"] is None
    a = accuracy(gl, gr, gl, gr, np.ones(100, dtype=bool))
    assert a["status"] == "too_few_valid_frames"


def test_free_bands_and_missing_pair_coverage():
    gl, gr = lines(np.zeros(200))
    pl, pr = lines(np.full(200, 0.14), width=3.84)
    pl[::2] = np.nan
    a = accuracy(pl, pr, gl, gr)
    assert a["penalty"] == 0 and a["coverage_pct"] == 50
    a = accuracy(gl[:100], gr[:100], gl, gr)
    assert a["coverage_pct"] == 50 and a["valid_frames"] == 100


def test_summary_scores_the_new_term_and_kill_switches_restore_old_scores(tmp_path, monkeypatch):
    path = tmp_path / "wrong_lane.h5"
    n = 400
    with h5py.File(path, "w") as f:
        for field, value in {
            "vehicle/timestamps": np.arange(n) * .05,
            "vehicle/speed": np.full(n, 10.),
            "control/steering": np.zeros(n), "control/lateral_error": np.zeros(n),
            "control/heading_error": np.zeros(n), "control/emergency_stop": np.zeros(n),
            "perception/num_lanes_detected": np.full(n, 2),
            "perception/left_lane_line_x": np.full(n, 1.8),
            "perception/right_lane_line_x": np.full(n, 5.4),
            "ground_truth/left_lane_line_x": np.full(n, -1.8),
            "ground_truth/right_lane_line_x": np.full(n, 1.8),
        }.items():
            f.create_dataset(field, data=value)
    monkeypatch.setattr(core, "PERCEPTION_DETECTION_BASIS", "line_count")
    monkeypatch.setattr(core, "PERCEPTION_ACCURACY_SCORING", False)
    old = core.analyze_recording_summary(path)
    monkeypatch.setattr(core, "PERCEPTION_DETECTION_BASIS", "lane_pair")
    monkeypatch.setattr(core, "PERCEPTION_ACCURACY_SCORING", True)
    new = core.analyze_recording_summary(path)
    assert old["layer_scores"]["Perception"] == 100
    assert new["layer_scores"]["Perception"] == 0
    assert new["perception_quality"]["lane_accuracy"]["status"] == "measured"
    for layer in old["layer_scores"]:
        if layer != "Perception":
            assert new["layer_scores"][layer] == old["layer_scores"][layer]
    monkeypatch.setattr(core, "PERCEPTION_DETECTION_BASIS", "line_count")
    monkeypatch.setattr(core, "PERCEPTION_ACCURACY_SCORING", False)
    assert core.analyze_recording_summary(path) == old


@pytest.mark.parametrize("track", ["s_loop", "highway_65", "hairpin_15", "sweeping_highway", "mixed_radius", "hill_highway"])
def test_registered_goldens_have_measured_accuracy_with_no_new_deduction(track, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "tests/fixtures/golden_recordings.json").read_text())
    path = root / manifest["tracks"][track]
    if not path.exists():
        pytest.skip("golden recording not on disk")
    monkeypatch.setattr(core, "PERCEPTION_DETECTION_BASIS", "line_count")
    monkeypatch.setattr(core, "PERCEPTION_ACCURACY_SCORING", False)
    old = core.analyze_recording_summary(path)
    monkeypatch.setattr(core, "PERCEPTION_DETECTION_BASIS", "lane_pair")
    monkeypatch.setattr(core, "PERCEPTION_ACCURACY_SCORING", True)
    new = core.analyze_recording_summary(path)
    a = new["perception_quality"]["lane_accuracy"]
    assert a["status"] == "measured" and a["penalty"] == 0
    assert new["layer_scores"] == old["layer_scores"]
    assert new["executive_summary"]["overall_score"] == old["executive_summary"]["overall_score"]
