"""
Perception stability is scored against the ground-truth lane (T-METRIC-PERCEPTION-STABILITY-FRAME, 2026-11-17).

The legacy term took the whole-run variance of the perceived lane centre in the VEHICLE frame at the 6 m lookahead. That
coordinate moves about ½·Ld²·κ on every curve and with the car's own lateral motion, so a perfect detector on hairpin_15
scored the same −6.0 as the real one (GT lines through the legacy formula: 0.545 m² against a 0.1 m² threshold).
`scoring_registry.PERCEPTION_STABILITY_REFERENCE = "gt_residual"` scores (perception − GT lane lines) about the mean of
each stretch between lane-change manoeuvres; `"vehicle_frame"` is the kill-switch. These tests pin what the detector
must keep seeing (noise, an unexplained jump) and what it must stop charging (road geometry, a constant offset, a lane
identity change inside a manoeuvre window).

Run: pytest tests/test_perception_stability_reference.py -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import drive_summary_core as core  # noqa: E402
from drive_summary_core import perception_stability_variances as psv  # noqa: E402

CENTRE_THRESHOLD_M2 = 0.1    # the scorer's lane_position_variance threshold (unchanged by the switch)
HALF_LANE_M = 1.8


def _hairpin_gt_centre(n: int = 1200) -> np.ndarray:
    """The GT lane centre in the vehicle frame at Ld = 6 m on straights joined by R15 arcs: ½·Ld²·κ = 1.2 m on the arc."""
    t = np.arange(n)
    arc = np.where((t // 150) % 2 == 1, 1.2, 0.0) * np.where((t // 300) % 2 == 1, -1.0, 1.0)
    return arc + 0.2 * np.sin(2 * np.pi * t / 240.0)       # plus the car's own slow lateral motion


def _lines(centre: np.ndarray, half: float = HALF_LANE_M):
    return centre - half, centre + half


def test_a_perfect_detector_is_not_charged_for_the_road():
    gl, gr = _lines(_hairpin_gt_centre())
    var_c, var_w, info = psv("gt_residual", gl, gr, gl, gr, None)
    assert info["frame"] == "gt_residual" and info["stretches"] == 1
    assert var_c == pytest.approx(0.0, abs=1e-12) and var_w == pytest.approx(0.0, abs=1e-12)
    legacy_c, _w, legacy_info = psv("vehicle_frame", gl, gr, gl, gr, None)
    assert legacy_info["frame"] == "vehicle_frame"
    assert legacy_c > CENTRE_THRESHOLD_M2          # the kill-switch reproduces the defect: geometry alone crosses the threshold


def test_detector_noise_is_charged_in_both_frames():
    rng = np.random.default_rng(7)
    gt = np.zeros(1000)
    gl, gr = _lines(gt)
    pl, pr = _lines(gt + rng.normal(0.0, 0.5, gt.size))
    var_c, _w, info = psv("gt_residual", pl, pr, gl, gr, None)
    legacy_c, _lw, _i = psv("vehicle_frame", pl, pr, gl, gr, None)
    assert info["frame"] == "gt_residual"
    assert var_c > CENTRE_THRESHOLD_M2 and legacy_c > CENTRE_THRESHOLD_M2
    assert var_c == pytest.approx(legacy_c, rel=1e-9)      # on a straight the two frames are the same measurement


def test_a_constant_offset_is_reported_not_scored():
    gt = _hairpin_gt_centre()
    gl, gr = _lines(gt)
    pl, pr = _lines(gt + 0.30, half=2.0)                   # 0.30 m to the right and 0.4 m wide, every frame
    var_c, var_w, info = psv("gt_residual", pl, pr, gl, gr, None)
    assert var_c == pytest.approx(0.0, abs=1e-12) and var_w == pytest.approx(0.0, abs=1e-12)
    assert info["centre_bias_m"] == pytest.approx(0.30) and info["centre_rms_error_m"] == pytest.approx(0.30)


def test_a_lane_identity_change_is_charged_only_outside_a_manoeuvre_window():
    n = 1000
    gl, gr = _lines(np.zeros(n))
    perceived = np.where(np.arange(n) >= 500, 3.1, 0.0)    # the perceived pair jumps one lane while GT has not moved yet
    pl, pr = _lines(perceived)
    window = np.zeros(n, dtype=bool); window[480:561] = True
    var_c, _w, info = psv("gt_residual", pl, pr, gl, gr, window)
    assert info["stretches"] == 2 and info["valid_frames"] == n - 81
    assert var_c == pytest.approx(0.0, abs=1e-12)          # each stretch about its own mean, the window itself excluded
    var_c_unexplained, _w2, info2 = psv("gt_residual", pl, pr, gl, gr, None)
    assert info2["stretches"] == 1 and var_c_unexplained > 2.0        # the same jump with no manoeuvre is a detector fault
    short = window[:700]                                   # a mask shorter than the lines covers what it covers
    assert psv("gt_residual", pl, pr, gl, gr, short)[0] == pytest.approx(0.0, abs=1e-12)


def test_short_stretches_between_manoeuvres_are_dropped():
    n = 600
    gl, gr = _lines(np.zeros(n))
    rng = np.random.default_rng(3)
    centre = np.zeros(n); centre[300:308] = rng.normal(0.0, 2.0, 8)    # eight wild frames between two windows
    pl, pr = _lines(centre)
    window = np.zeros(n, dtype=bool); window[250:300] = True; window[308:360] = True
    var_c, _w, info = psv("gt_residual", pl, pr, gl, gr, window)
    assert info["stretches"] == 2 and var_c == pytest.approx(0.0, abs=1e-12)


def test_falls_back_to_the_vehicle_frame_and_says_so():
    gt = _hairpin_gt_centre()
    pl, pr = _lines(gt)
    legacy = psv("vehicle_frame", pl, pr)
    no_gt = psv("gt_residual", pl, pr, None, None, None)
    assert no_gt[:2] == legacy[:2] and no_gt[2]["frame"] == "vehicle_frame_fallback_no_gt"
    nan = np.full(gt.size, np.nan)
    bad_gt = psv("gt_residual", pl, pr, nan, nan, None)
    assert bad_gt[:2] == legacy[:2] and bad_gt[2]["frame"] == "vehicle_frame_fallback_gt_invalid"
    assert bad_gt[2]["centre_bias_m"] is None
    few = psv("gt_residual", pl[:8], pr[:8], pl[:8], pr[:8], None)
    assert few[:2] == (0.0, 0.0) and few[2]["frame"] == "none_too_few_frames"


def _golden(track: str, tier: str = "golden"):
    """`golden` = the current stack (tracks at the car); `witness` = the 2026-10-05 PP-era set (manifest `legacy_tracks`)."""
    try:
        manifest = json.loads((REPO_ROOT / "tests" / "fixtures" / "golden_recordings.json").read_text())
        rel = (manifest["tracks"] if tier == "golden" else manifest["legacy_tracks"]["tracks"]).get(track)
    except (OSError, ValueError, KeyError):
        return None
    p = REPO_ROOT / rel if rel else None
    return p if p and p.exists() else None


@pytest.mark.parametrize("tier", ["golden", "witness"])
@pytest.mark.parametrize("track", ["hairpin_15", "s_loop"])
def test_kill_switch_reproduces_the_legacy_variance_on_a_golden(track, tier):
    p = _golden(track, tier)
    if p is None:
        pytest.skip(f"{tier} recording for {track} not on disk")
    with h5py.File(p, "r") as f:
        pl, pr = f["perception/left_lane_line_x"][:], f["perception/right_lane_line_x"][:]
        gl, gr = f["ground_truth/left_lane_line_x"][:], f["ground_truth/right_lane_line_x"][:]
    c, w = (pl + pr) / 2.0, pr - pl
    ok = np.isfinite(c) & np.isfinite(w) & (w > 2.0) & (w < 10.0) & (np.abs(c) < 5.0)
    legacy_c, legacy_w, info = psv("vehicle_frame", pl, pr, gl, gr, None)
    assert info["frame"] == "vehicle_frame"
    assert legacy_c == float(np.var(c[ok])) and legacy_w == float(np.var(w[ok]))       # the pre-2026-11-17 expression, bit for bit
    var_c, var_w, info = psv("gt_residual", pl, pr, gl, gr, None)
    assert info["frame"] == "gt_residual"
    assert var_c < CENTRE_THRESHOLD_M2                                                 # the detector itself is steady on both tiers
    if tier == "golden":
        # A stack that tracks at the car sweeps the 6 m lookahead across the lane on every arc: the legacy frame charges that geometry.
        assert legacy_c > CENTRE_THRESHOLD_M2 and legacy_c > 4.0 * var_c
    else:
        assert legacy_c < CENTRE_THRESHOLD_M2                                          # PP steered at the lookahead point: neither frame deducts
    assert var_w == pytest.approx(legacy_w, abs=0.02)                                  # GT width is constant: the width term is unmoved


@pytest.mark.parametrize("tier", ["golden", "witness"])
def test_the_scorer_reads_the_switch_at_call_time(monkeypatch, tier):
    p = _golden("hairpin_15", tier)
    if p is None:
        pytest.skip(f"{tier} recording for hairpin_15 not on disk")
    assert core.PERCEPTION_STABILITY_REFERENCE == "gt_residual"
    new = core.analyze_recording_summary(p)["perception_quality"]
    monkeypatch.setattr(core, "PERCEPTION_STABILITY_REFERENCE", "vehicle_frame")
    old = core.analyze_recording_summary(p)["perception_quality"]
    assert new["perception_stability_reference"] == "gt_residual" and old["perception_stability_reference"] == "vehicle_frame"
    assert old["perception_centre_bias_m"] is None and new["perception_centre_bias_m"] is not None
    assert new["lane_position_variance"] < old["lane_position_variance"]
    assert new["perception_stability_score"] == 100.0
    if tier == "golden":
        assert old["perception_stability_score"] < 100.0       # the kill-switch brings the road-geometry deduction back
    else:
        assert old["perception_stability_score"] == 100.0
