"""
PhilViz ↔ scorer frame/clock parity (T-PHILVIZ-FRAME-PARITY, 2026-11-03).

The scorer centralised four measurement decisions in tools/scoring_registry.py (lateral-error frame, time base,
out-of-lane frame, heading source) and resolves them per recording in tools/drive_summary_core.py. PhilViz used to
read the raw fields: control/lateral_error (ref_x at the lookahead, 2–5× the true error on gentle curves) and the
recorded clock (synthetic +1/13 s before 2026-10-05). Before this test existed, PhilViz's triage reported a lateral
RMSE of 0.195 m on the hill_highway golden while the scorer reported 0.035 m.

Two tiers:
  * golden tier — for each registered golden recording on disk, PhilViz's triage / layer-health / resolver numbers
    must equal the scorer's (same arrays, so the tolerance is numerical);
  * synthetic tier — small HDF5 files that make the frame and the clock disagree on purpose, so the test fails if
    any PhilViz consumer drifts back to a raw field. Runs without recordings.

Run: pytest tests/test_philviz_scoring_frames_parity.py -v
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "debug_visualizer"))

from backend import scoring_frames as sf  # noqa: E402
from backend.issue_detector import detect_issues  # noqa: E402
from backend.layer_health import LayerHealthAnalyzer  # noqa: E402
from backend.triage_engine import TriageEngine, _compute_commanded_jerk_p95, _load_longitudinal_limits  # noqa: E402
from backend.diagnostics import analyze_trajectory_vs_steering  # noqa: E402
from tools.drive_summary_core import (  # noqa: E402
    analyze_recording_summary,
    select_lateral_error_frame,
    select_time_base,
)
import json  # noqa: E402

GOLDEN_MANIFEST_PATH = REPO_ROOT / "tests" / "fixtures" / "golden_recordings.json"


def load_golden_manifest() -> dict:
    try:
        return json.loads(GOLDEN_MANIFEST_PATH.read_text())
    except (OSError, ValueError):
        return {}


def golden_recording_path(track_id: str):
    rel = load_golden_manifest().get("tracks", {}).get(track_id)
    if rel is None:
        return None
    p = REPO_ROOT / rel
    return p if p.exists() else None


TRACKS = sorted(load_golden_manifest().get("tracks", {}).keys()) or ["s_loop"]


def _golden(track: str) -> Path:
    p = golden_recording_path(track)
    if p is None:
        pytest.skip(f"{track} golden recording not registered or not on disk")
    return p


@lru_cache(maxsize=None)
def _scorer_summary(path: str) -> dict:
    return analyze_recording_summary(Path(path))


@lru_cache(maxsize=None)
def _triage_metrics(path: str) -> dict:
    return TriageEngine(Path(path))._extract_aggregate_metrics()


# ── golden tier ──────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("track", TRACKS)
def test_triage_lateral_rmse_equals_scorer(track: str) -> None:
    p = _golden(track)
    pt = _scorer_summary(str(p))["path_tracking"]
    m = _triage_metrics(str(p))
    assert m["lateral_error_frame"] == pt["lateral_error_frame"]
    assert m["lateral_rmse_m"] == pytest.approx(pt["lateral_error_rmse"], abs=1e-6), (
        f"{track}: PhilViz triage lateral RMSE {m['lateral_rmse_m']:.4f} != scorer {pt['lateral_error_rmse']:.4f} "
        f"(lookahead field would read {pt.get('lateral_error_lookahead_rmse')})"
    )


@pytest.mark.parametrize("track", TRACKS)
def test_triage_time_base_and_commanded_jerk_equal_scorer(track: str) -> None:
    p = _golden(track)
    s = _scorer_summary(str(p))
    m = _triage_metrics(str(p))
    assert m["time_base"] == s["time_base"]
    assert m["commanded_jerk_p95"] == pytest.approx(s["comfort"]["commanded_jerk_p95"], rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("track", TRACKS)
def test_triage_osc_slope_equals_scorer(track: str) -> None:
    """The Control 'Oscillation Growth' quantity (T-METRIC-OSC-GROWTH-END-WINDOW): PhilViz's osc_slope IS the scorer's
    slope — not a polyfit of |e| against the frame index — and the two see the same growing stretches."""
    p = _golden(track)
    cs = _scorer_summary(str(p))["control_smoothness"]
    m = _triage_metrics(str(p))
    assert m["osc_growth_windows"] == cs["oscillation_growth_windows"] == sf.registry_switches()["oscillation_growth_windows"]
    assert m["osc_slope"] == pytest.approx(cs["oscillation_rms_growth_slope_mps"], abs=1e-9)
    assert m["osc_growth_measurable"] == cs["oscillation_growth_measurable"]
    assert [(s["t0_s"], s["t1_s"]) for s in m["osc_stretches"]] == [
        (s["t0_s"], s["t1_s"]) for s in cs["oscillation_stretches"] if s["growing"]]


@pytest.mark.parametrize("track", TRACKS)
def test_layer_health_reports_the_scorer_frames(track: str) -> None:
    p = _golden(track)
    s = _scorer_summary(str(p))
    lh = LayerHealthAnalyzer(p).compute()
    labels = lh["scoring_frames"]
    assert labels["lateral_error"]["frame"] == s["path_tracking"]["lateral_error_frame"]
    assert labels["time_base"]["mode"] == s["time_base"]
    assert labels["lateral_error"]["scored"]["rmse_m"] == pytest.approx(s["path_tracking"]["lateral_error_rmse"], abs=1e-6)
    assert labels["heading"]["source"] == s["path_tracking"]["heading_error_scored_source"]
    assert np.radians(labels["heading"]["rmse_deg"]) == pytest.approx(s["path_tracking"]["heading_error_rmse_scored"], abs=1e-6)


@pytest.mark.parametrize("track", TRACKS)
def test_resolver_matches_the_scorer_selectors(track: str) -> None:
    """The adapter must pick the same arrays the scorer's own selectors pick (guards precedence drift)."""
    p = _golden(track)
    res = sf.resolve_path(p)
    with h5py.File(p, "r") as f:
        lookahead = np.asarray(f["control/lateral_error"][:], dtype=float)
        sel = select_lateral_error_frame(f, lookahead)
        tb = select_time_base(f, np.asarray(f["vehicle/timestamps"][:], dtype=float))
    np.testing.assert_allclose(res["lateral_error"], sel["lateral_error"])
    assert res["lateral_error_frame"] == sel["frame"]
    np.testing.assert_allclose(res["timestamps"], np.asarray(tb["timestamps"], dtype=float)[: res["n"]])
    assert res["time_base"] == tb["time_base"]
    # the raw field is still available for controller-input detectors
    np.testing.assert_allclose(res["lateral_error_lookahead"], lookahead)


# ── synthetic tier ───────────────────────────────────────────────────────────────────────────────────────────────

def _write_frame_disagreement_recording(path: Path, n: int = 120) -> None:
    """ref_x says the car is 0.9 m off (would trip high_lateral_error); the at-car truth says 0.05 m."""
    t = np.linspace(0.0, (n - 1) * 0.05, n)
    with h5py.File(path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=t)
        f.create_dataset("control/timestamps", data=t)
        f.create_dataset("vehicle/unity_time", data=t + 100.0)
        f.create_dataset("vehicle/speed", data=np.full(n, 8.0, dtype=np.float32))
        f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/throttle", data=np.full(n, 0.3, dtype=np.float32))
        f.create_dataset("control/brake", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=np.full(n, 0.9, dtype=np.float32))
        f.create_dataset("control/heading_error", data=np.full(n, 0.30, dtype=np.float32))  # 17° "pursuit angle"
        f.create_dataset("vehicle/heading_delta_deg", data=np.full(n, 1.0, dtype=np.float32))
        f.create_dataset("ground_truth/selected_lane_cross_track_road_frame_at_car", data=np.full(n, 0.05, dtype=np.float32))
        f.create_dataset("ground_truth/lane_center_x", data=np.full(n, -0.9, dtype=np.float32))
        # GT lane lines as Unity writes them at the LOOKAHEAD: a centred car on a tight curve sees them shifted inside
        f.create_dataset("ground_truth/left_lane_line_x", data=np.full(n, 0.4, dtype=np.float32))
        f.create_dataset("ground_truth/right_lane_line_x", data=np.full(n, 4.0, dtype=np.float32))
        f.create_dataset("perception/left_lane_line_x", data=np.full(n, -1.8, dtype=np.float32))
        f.create_dataset("perception/right_lane_line_x", data=np.full(n, 1.8, dtype=np.float32))
        f.create_dataset("perception/num_lanes_detected", data=np.full(n, 2, dtype=np.int8))
        f.create_dataset("perception/confidence", data=np.full(n, 0.9, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_x", data=np.full(n, 0.9, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_y", data=np.full(n, 6.0, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_heading", data=np.zeros(n, dtype=np.float32))


def test_synthetic_philviz_consumers_read_the_at_car_frame(tmp_path: Path) -> None:
    p = tmp_path / "frame_disagreement.h5"
    _write_frame_disagreement_recording(p)

    res = sf.resolve_path(p)
    assert res["lateral_error_frame"] == "at_car"
    np.testing.assert_allclose(res["lateral_error"], -0.05, atol=1e-6)      # ref_x sign convention
    np.testing.assert_allclose(res["lateral_error_lookahead"], 0.9, atol=1e-6)
    assert res["out_of_lane_frame"] == "at_car"
    assert not res["out_of_lane_mask"].any(), "a centred car must not be out of lane in the at-car frame"
    assert res["heading_source"] == "gt_path_tangent"

    m = TriageEngine(p)._extract_aggregate_metrics()
    assert m["lateral_rmse_m"] == pytest.approx(0.05, abs=1e-6)
    assert m["lateral_error_frame"] == "at_car"

    issues = detect_issues(p)["issues"]
    kinds = {i["type"] for i in issues}
    assert "high_lateral_error" not in kinds, [i for i in issues if i["type"] == "high_lateral_error"][:2]
    assert "out_of_lane" not in kinds
    assert "centerline_cross" not in kinds, "legacy lookahead test (left line x > 0) must not fire in the at-car frame"

    lh = LayerHealthAnalyzer(p).compute()
    assert lh["scoring_frames"]["lateral_error"]["frame"] == "at_car"
    assert not any("lateral_error_high" in fr["control_flags"] for fr in lh["frames"])
    assert lh["scoring_frames"]["switches"]["oscillation_growth_windows"] == sf.registry_switches()["oscillation_growth_windows"]

    diag = analyze_trajectory_vs_steering(p)
    ctrl = diag["control_analysis"]
    assert ctrl["lateral_error_frame"] == "at_car"
    assert ctrl["lateral_error"]["rmse"] == pytest.approx(0.05, abs=1e-6)


def _write_synthetic_clock_recording(path: Path, n: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recorded clock runs 2× faster than Unity time (the pre-2026-10-05 defect); throttle toggles every frame."""
    unity = 500.0 + np.arange(n) * 0.05            # real: 20 Hz, 10 s
    recorded = 3.0 + np.arange(n) * 0.10           # synthetic: +0.1 s per frame, 20 s
    throttle = np.zeros(n, dtype=np.float32)
    throttle[1::2] = 1.0
    with h5py.File(path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=recorded)
        f.create_dataset("control/timestamps", data=recorded)
        f.create_dataset("vehicle/unity_time", data=unity)
        f.create_dataset("vehicle/speed", data=np.full(n, 10.0, dtype=np.float32))
        f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/throttle", data=throttle)
        f.create_dataset("control/brake", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/heading_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("perception/left_lane_line_x", data=np.full(n, -1.8, dtype=np.float32))
    return unity, recorded, throttle


def test_synthetic_clock_is_replaced_by_unity_time_everywhere(tmp_path: Path, monkeypatch) -> None:
    p = tmp_path / "synthetic_clock.h5"
    unity, recorded, throttle = _write_synthetic_clock_recording(p)

    res = sf.resolve_path(p)
    assert res["time_base"] == "unity_time"
    assert res["time_base_field"] == "vehicle/unity_time"
    assert res["recorded_over_base_ratio"] == pytest.approx(2.0, rel=1e-3)
    assert res["time_s"][-1] == pytest.approx(unity[-1] - unity[0])

    max_accel, max_decel = _load_longitudinal_limits()
    expected_unity = _compute_commanded_jerk_p95(throttle, np.zeros_like(throttle), unity, max_accel, max_decel)
    expected_recorded = _compute_commanded_jerk_p95(throttle, np.zeros_like(throttle), recorded, max_accel, max_decel)
    assert expected_unity == pytest.approx(2.0 * expected_recorded, rel=1e-6)
    m = TriageEngine(p)._extract_aggregate_metrics()
    assert m["time_base"] == "unity_time"
    assert m["commanded_jerk_p95"] == pytest.approx(expected_unity, rel=1e-6)

    # layer_health's per-frame jerk uses the same dt
    lh = LayerHealthAnalyzer(p)
    with h5py.File(p, "r") as f:
        lh._frames = sf.resolve(f, lh._frame_count(f))
        jerk = lh._commanded_jerk_at(f, 5)
    assert jerk == pytest.approx(max_accel / 0.05, rel=1e-6)

    # the chart x axis and the integrated distance follow the scored clock
    import server as srv
    monkeypatch.setattr(srv, "RECORDINGS_DIR", tmp_path)
    client = srv.app.test_client()
    r = client.get(f"/api/recording/{p.name}/timeseries?signals=derived/distance_m,derived/scoring_time_s")
    assert r.status_code == 200, r.get_data(as_text=True)
    d = r.get_json()
    assert d["time_key"] == "derived/scoring_time_s"
    assert d["time"][-1] == pytest.approx(unity[-1] - unity[0], abs=1e-6)
    assert d["signals"]["derived/distance_m"][-1] == pytest.approx(10.0 * (unity[-1] - unity[0]), rel=1e-6)
    r = client.get(f"/api/recording/{p.name}/scoring-frames")
    assert r.status_code == 200
    labels = r.get_json()
    assert labels["time_base"]["mode"] == "unity_time"
    assert labels["switches"] == sf.registry_switches()
    # the cadence pattern is read on the scored clock: the recorded one would read a 100 ms loop ("slow")
    cad = labels["time_base"]["cadence"]
    assert cad["clock_field"] == "vehicle/unity_time" and cad["pattern"] == "awake-regular"
    assert cad["dt_median_ms"] == pytest.approx(50.0, abs=1e-6) and cad["regular_fraction"] == 1.0
    assert res["cadence"]["pattern"] == "awake-regular" and res["cadence"]["render_hz"] is None       # no frame counter in this file
    r = client.get(f"/api/recording/{p.name}/meta")
    assert r.get_json()["scoring_frames"]["time_base"]["mode"] == "unity_time"


def test_recording_without_at_car_field_falls_back_to_lookahead(tmp_path: Path) -> None:
    """Pre-ground-truth files and synthetic fixtures: the adapter must degrade to the raw field, labelled as such."""
    p = tmp_path / "lookahead_only.h5"
    n = 50
    t = np.arange(n) * 0.05
    with h5py.File(p, "w") as f:
        f.create_dataset("control/timestamps", data=t)
        f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=np.full(n, 0.25, dtype=np.float32))
    res = sf.resolve_path(p)
    assert res["lateral_error_frame"] == "lookahead"
    assert res["lateral_error_field"] == "control/lateral_error"
    np.testing.assert_allclose(res["lateral_error"], 0.25, atol=1e-6)
    assert res["time_base"] == "recorded" and res["recorded_field"] == "control/timestamps"
    assert res["out_of_lane_source"] is None and res["heading_source"] == "none"
    labels = sf.labels(res)
    assert labels["lateral_error"]["at_car"]["rmse_m"] is None


def _write_growing_arc_recording(path: Path, n: int = 1500) -> None:
    """A constant R100 arc at 8.9 m/s whose at-car oscillation grows (the hill_highway 164254 signature) while the
    lookahead field is flat: every PhilViz consumer must see the growth on the SCORED series."""
    t = np.arange(n) * 0.035
    e_car = 0.15 + (0.01 + 0.003 * t) * np.sin(2 * np.pi * 0.5 * t)
    with h5py.File(path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=t)
        f.create_dataset("vehicle/unity_time", data=t + 100.0)
        f.create_dataset("vehicle/speed", data=np.full(n, 8.9, dtype=np.float32))
        f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/throttle", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/brake", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=np.full(n, 0.9, dtype=np.float32))   # lookahead: flat
        f.create_dataset("control/heading_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/curvature_map_abs", data=np.full(n, 0.01, dtype=np.float32))
        f.create_dataset("ground_truth/selected_lane_cross_track_road_frame_at_car", data=(-e_car).astype(np.float32))
        f.create_dataset("ground_truth/left_lane_line_x", data=np.full(n, -1.8, dtype=np.float32))
        f.create_dataset("ground_truth/right_lane_line_x", data=np.full(n, 1.8, dtype=np.float32))
        f.create_dataset("perception/left_lane_line_x", data=np.full(n, -1.8, dtype=np.float32))


def test_synthetic_growing_arc_is_seen_by_every_philviz_consumer(tmp_path: Path) -> None:
    p = tmp_path / "growing_arc.h5"
    _write_growing_arc_recording(p)
    with h5py.File(p, "r") as f:
        frames = sf.resolve(f)
        osc = sf.oscillation_growth(f, frames)
    assert frames["lateral_error_frame"] == "at_car"
    assert osc["oscillation_growth_windows"] == "stationary"
    growing = [s for s in osc["oscillation_stretches"] if s["growing"]]
    assert len(growing) == 1 and growing[0]["kappa"] == pytest.approx(0.01)
    assert osc["oscillation_rms_growth_slope_mps"] == pytest.approx(0.003 / np.sqrt(2), rel=0.15)

    m = TriageEngine(p)._extract_aggregate_metrics()
    assert m["osc_slope"] == pytest.approx(osc["oscillation_rms_growth_slope_mps"], abs=1e-9)
    assert len(m["osc_stretches"]) == 1

    issues = [i for i in detect_issues(p)["issues"] if i["type"] == "lateral_oscillation_growth"]
    assert len(issues) == 1 and issues[0]["frame"] == growing[0]["frame_start"]
    assert "R100" in issues[0]["message"]

    lh = LayerHealthAnalyzer(p).compute()
    flagged = [fr["frame_idx"] for fr in lh["frames"] if "oscillation_growth_stretch" in fr["control_flags"]]
    assert flagged and flagged[0] == growing[0]["frame_start"] and flagged[-1] == growing[0]["frame_end"]


@pytest.mark.parametrize("track", TRACKS)
def test_signal_integrity_rate_limit_source_is_a_resolved_switch_on_the_goldens(track):
    """PP-owned frames retain the legacy limiter flag on each available golden."""
    assert sf.registry_switches()["signal_integrity_rate_limit_source"] == "active_writer"
    p = _golden(track)
    with h5py.File(p, "r") as f:
        res = sf.resolve(f)
        flag = res["rate_limit_flag"]
        legacy = np.asarray(f["trajectory/diag_ref_x_rate_limit_active"][:], dtype=float) if "trajectory/diag_ref_x_rate_limit_active" in f else None
        if flag is None or legacy is None:
            pytest.skip("golden predates the rate-limiter fields")
        n = min(len(flag), len(legacy))
        assert res["rate_limit_flag_source"] == "active_writer"
        byp = np.asarray(f["control/pp_pipeline_bypass_active"][:n], dtype=float) if "control/pp_pipeline_bypass_active" in f else np.zeros(n)
        assert np.array_equal((flag[:n] > 0.5)[byp < 0.5], (legacy[:n] > 0.5)[byp < 0.5])


def test_signal_integrity_rate_limit_source_resolves_without_local_goldens(tmp_path):
    p = tmp_path / "active_writer.h5"
    _write_frame_disagreement_recording(p, n=6)
    with h5py.File(p, "a") as f:
        f.create_dataset("trajectory/diag_ref_x_rate_limit_active", data=[1, 1, 0, 1, 1, 0])
        f.create_dataset("control/pp_pipeline_bypass_active", data=[0, 1, 1, 1, 0, 1])
        f.create_dataset("control/regime", data=[0, 1, 1, 0, 0, 1])
        f.create_dataset("control/mpc_rate_limiter_active", data=[0, 0, 1, 0, 0, 1])
        res = sf.resolve(f)
    assert sf.registry_switches()["signal_integrity_rate_limit_source"] == "active_writer"
    assert res["rate_limit_flag_source"] == "active_writer"
    # PP / LMPC / Stanley each use their own writer's signal.
    np.testing.assert_array_equal(res["rate_limit_flag"], [1, 0, 1, 0, 1, 1])


def test_oscillation_stationary_kappa_sign_is_a_resolved_switch():
    """2026-11-17: PhilViz's oscillation_growth() calls the scorer's function with the same GT curvature, so its stretches split at a
    same-radius reversal exactly where the scorer's do; the switch is on /scoring-frames."""
    import scoring_registry as reg
    assert sf.registry_switches()["oscillation_stationary_kappa_sign"] == reg.OSCILLATION_STATIONARY_KAPPA_SIGN == "signed"


def test_oscillation_growth_size_rule_is_a_resolved_switch():
    """2026-11-21: PhilViz's oscillation_growth() calls the scorer's function without the size kwargs, so it follows the registry's floor (and
    the end-peak ratio, off) exactly as the scorer does; both are on /scoring-frames."""
    import scoring_registry as reg
    sw = sf.registry_switches()
    assert sw["oscillation_growth_amplitude_floor_m"] == reg.OSCILLATION_GROWTH_AMPLITUDE_FLOOR_M == 0.010
    assert sw["oscillation_growth_end_ratio_min"] == reg.OSCILLATION_GROWTH_END_RATIO_MIN == 0.0


def test_perception_stability_reference_is_a_resolved_switch():
    """2026-11-17: the Perception stability reference is routed through scoring_frames like every other scorer frame switch — PhilViz shows
    the scorer's `perception_stability_score`, so the label on /scoring-frames is what says which frame that number is in."""
    import scoring_registry as reg
    assert sf.registry_switches()["perception_stability_reference"] == reg.PERCEPTION_STABILITY_REFERENCE == "gt_residual"


def test_perception_accuracy_and_detection_switches_are_visible_to_philviz():
    import scoring_registry as reg
    assert sf.registry_switches()["perception_detection_basis"] == reg.PERCEPTION_DETECTION_BASIS
    assert sf.registry_switches()["perception_accuracy_scoring"] == reg.PERCEPTION_ACCURACY_SCORING


def test_lane_change_run_end_censoring_is_a_resolved_switch():
    """2026-11-17 (T-LANE-CHANGE-RUN-END-CENSORED): PhilViz shows the scorer's LaneCompliance layer, so /scoring-frames names how a change cut by the
    run end was counted."""
    import scoring_registry as reg
    assert sf.registry_switches()["lane_change_run_end_censoring"] == reg.LANE_CHANGE_RUN_END_CENSORING == "incomplete"


def test_pose_rate_time_base_is_a_resolved_switch(tmp_path: Path):
    """2026-12-01 (T-LC-OVERHEAD-RULER-POSE-CLOCK): PhilViz shows the scorer's lane-change lateral accel and the measured tracking overhead; both are
    formed from a POSE on the physics clock the pose was computed on. /scoring-frames names the switch AND the clock this recording resolved to — a
    recording whose pose follows its stamp (a harness, a file without `vehicle/position`) stays on the stamp whatever the switch says."""
    import scoring_registry as reg
    from tools import pose_clock as pc
    assert sf.registry_switches()["pose_rate_time_base"] == reg.POSE_RATE_TIME_BASE == "physics_step"
    n = 1200; t = 0.013 + np.concatenate([[0.0], np.cumsum(np.tile([0.036, 0.070], n // 2)[:n - 1])]); k = np.floor(t / 0.02 + 1e-9)
    unity_like = tmp_path / "unity_like.h5"; on_stamp = tmp_path / "on_stamp.h5"
    for path, z in ((unity_like, 10.0 * 0.02 * k), (on_stamp, 10.0 * t)):
        with h5py.File(path, "w") as f:
            f["vehicle/unity_time"] = t; f["vehicle/timestamps"] = t; f["vehicle/speed"] = np.full(n, 10.0, dtype=np.float32)
            f["vehicle/position"] = np.column_stack([np.zeros(n), np.zeros(n), z]); f["control/steering"] = np.zeros(n)
    with h5py.File(unity_like, "r") as f:
        lab = sf.labels(sf.resolve(f))
        assert lab["pose_rate"]["clock"] == pc.pose_clock(f)["clock"] == "physics_step" and lab["pose_rate"]["evidence"]["agreement"] == 1.0
    with h5py.File(on_stamp, "r") as f:
        lab = sf.labels(sf.resolve(f))
        assert lab["pose_rate"]["clock"] == "render_stamp" and "whole physics steps" in lab["pose_rate"]["reason"]
