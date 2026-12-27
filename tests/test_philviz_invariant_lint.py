"""
Recording invariant lint (T-PHILVIZ-INVARIANT-LINT, 2026-11-03).

Ten of the 22 fixes logged between 2026-09-23 and 2026-10-18 were convention errors (sign ×4, frame ×3, units ×2,
clock ×1). None fired a PhilViz detector: those are thresholds on single signals and a convention error looks normal
frame by frame. Each was found by a cross-field agreement check done by hand. backend/invariant_lint.py declares those
agreements and this test pins them three ways:

  * golden tier   — the six goldens (re-registered 2026-11-22) carry no FAIL at all and pass the clock / at-car /
                    steer-gain / layer-arithmetic contracts. The 2026-10-05 set they replaced (manifest `legacy_tracks`)
                    was recorded BEFORE the Unity curvature-sign fix (9d482b1, 2026-10-17) and stays as the WITNESS tier:
                    on it the lint must keep flagging `ground_truth/path_curvature` as UNSIGNED on the two-direction
                    tracks. The expectation follows each tier's `recorded_at`.
  * fresh tier    — the newest recording per track newer than 2026-10-18 must have no FAIL (skipped when none exist);
                    the only tolerated WARN is the known snapshot gap (`control.regime.stanley_tight_curve_routing`).
  * synthetic tier — a clean recording passes every contract; one planted violation per contract FAILs exactly that
                    contract (negative controls for each check), plus the CLI exit codes and the Flask routes.

Run: pytest tests/test_philviz_invariant_lint.py -v
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "debug_visualizer"))

from backend import invariant_lint as il  # noqa: E402
from backend.triage_engine import PATTERNS, TriageEngine  # noqa: E402

GOLDEN_MANIFEST_PATH = REPO_ROOT / "tests" / "fixtures" / "golden_recordings.json"
STANLEY_ARM_KEY = "control.regime.stanley_tight_curve_routing"
LOOKAHEAD_ROW_ARM_KEY = "perception.lookahead_row_source"               # 2026-11-21: which row the lane lines were measured at; older recordings lack it
SPEED_LOOP_ARM_KEY = "control.longitudinal.speed_loop_mode"     # T-LONG-ARC-SPEED-SHORTFALL, exists since 2026-11-07 evening
POSTED_LIMIT_ARM_KEY = "trajectory.velocity_profiler.posted_limit_ceiling"   # T-LONG-POSTED-LIMIT-NOT-IN-TARGET, exists since 2026-11-08
EXPERIMENT_ARM_KEY = il.EXPERIMENT_ARM_KEY                                   # T-LINT-INJECTION-ARM, exists since 2026-11-09
# Keys whose SNAPSHOT entry arrived after their switch (value = the first recording that carried the key, UTC). A recording
# made in between ran an arm nobody can assert, so it keeps its WARN; any other missing key on a dated recording is a real gap.
SNAPSHOT_LAGGED_ARM_KEYS = {"control.interframe_extrapolation.enabled": "2026-11-11T01:42:33Z", EXPERIMENT_ARM_KEY: "2026-11-10T03:39:41Z",
                            "trajectory.lane_reference_source": "2026-11-11T22:46:21Z", LOOKAHEAD_ROW_ARM_KEY: "2026-11-21T18:33:44Z",
                            "trajectory.lateral_accel_budget_g": "2026-11-03T09:09:34Z", STANLEY_ARM_KEY: "2026-11-05T01:40:44Z",
                            "perception.lane_assignment": "2026-12-05T05:21:58Z", "perception.single_line_completion": "2026-12-05T05:21:58Z"}
INJECTION_RECORDINGS_2026_11_08 = ("recording_20261108_215325.h5", "recording_20261108_215518.h5",
                                   "recording_20261108_233841.h5", "recording_20261108_234030.h5")
TWO_DIRECTION_TRACKS = ("hairpin_15", "mixed_radius", "s_loop")
CURVATURE_SIGN_FIX_DATE = "2026-10-17"


def _manifest() -> dict:
    try:
        return json.loads(GOLDEN_MANIFEST_PATH.read_text())
    except (OSError, ValueError):
        return {}


def _tier(tier: str) -> dict:
    return _manifest() if tier == "golden" else _manifest().get("legacy_tracks", {})


def _golden(track: str, tier: str = "golden"):
    rel = _tier(tier).get("tracks", {}).get(track)
    p = REPO_ROOT / rel if rel else None
    return p if p and p.exists() else None


TRACKS = sorted(_manifest().get("tracks", {}).keys()) or ["s_loop"]


def _by_id(report: dict, fid: str) -> dict:
    return next(x for x in report["findings"] if x["id"] == fid)


# ── golden tier ────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("tier", ["golden", "witness"])
@pytest.mark.parametrize("track", TRACKS)
def test_goldens_pass_the_clock_and_at_car_contracts(track: str, tier: str) -> None:
    p = _golden(track, tier)
    if p is None:
        pytest.skip(f"{tier} recording for {track} not on disk")
    rep = il.lint_path(p)
    assert rep["schema_version"] == il.SCHEMA_VERSION
    assert rep["track_id"] == track
    assert _by_id(rep, "clock_recorded_vs_unity")["severity"] == "PASS"       # real capture clock since 2026-10-05, ratio 1.00
    assert _by_id(rep, "at_car_pair_convention")["severity"] == "PASS"
    assert _by_id(rep, "field_health")["severity"] != "FAIL"
    sg = _by_id(rep, "steer_gain_by_speed")
    assert sg["severity"] in ("PASS", "SKIP"), sg["detail"]
    # The witnesses (10-05) predate most arm keys: those read `predates`. What stays WARN is a switch that already existed then.
    arms = _by_id(rep, "snapshot_arm_keys")
    assert arms["severity"] in ("WARN", "PASS")
    assert set(arms["value"]["missing"]) <= set(SNAPSHOT_LAGGED_ARM_KEYS), arms["detail"]
    if tier == "golden":
        assert [x["id"] for x in rep["findings"] if x["severity"] == "FAIL"] == []      # a number is quoted from a golden: no contract may FAIL


@pytest.mark.parametrize("tier", ["golden", "witness"])
@pytest.mark.parametrize("track", TWO_DIRECTION_TRACKS)
def test_pre_fix_goldens_name_the_unsigned_gt_curvature(track: str, tier: str) -> None:
    """The lint fires on the recordings where the 2026-10-17 defect lived: steering changes sign on left and right
    arcs while ground_truth/path_curvature never does. On post-fix goldens the same contract must PASS."""
    p = _golden(track, tier)
    if p is None:
        pytest.skip(f"{tier} recording for {track} not on disk")
    recorded_at = str(_tier(tier).get("recorded_at", "2026-10-05"))
    f = _by_id(il.lint_path(p), "curvature_sign_vs_steering")
    if recorded_at < CURVATURE_SIGN_FIX_DATE:
        assert f["severity"] == "FAIL", f["detail"]
        assert "UNSIGNED" in f["detail"] and il.GT_CURVATURE in f["detail"]
    else:
        assert f["severity"] == "PASS", f["detail"]


def test_layer_arithmetic_passes_with_the_scorer_summary() -> None:
    p = _golden("hill_highway")
    if p is None:
        pytest.skip("hill_highway golden not on disk")
    from tools.drive_summary_core import analyze_recording_summary
    rep = il.lint_path(p, summary=analyze_recording_summary(str(p)))
    f = _by_id(rep, "layer_score_equals_deductions")
    assert f["severity"] == "PASS", f["detail"]
    assert f["value"]["layers_checked"] >= 6


def test_layer_arithmetic_fails_on_an_unlisted_deduction() -> None:
    summary = {
        "layer_score_breakdown": {"Trajectory": {"deductions": [{"name": "lateral", "value": 4.6}], "final_score": 75.4}},
        "layer_scores": {"Trajectory": 75.4},
        "layer_weights": {"Trajectory": 1.0},
        "layer_weighted_contributions": {"Trajectory": 75.4},
        "overall_base_score": 75.4,
    }
    f = il.check_layer_arithmetic(summary)
    assert f["severity"] == "FAIL" and "Trajectory" in f["detail"]      # the 2026-10-16 heading-penalty signature


# ── fresh tier ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _fresh_per_track(recordings_dir: Path | None = None) -> dict:
    """Newest recording per track newer than 2026-10-18. An experiment recording (`il.experiment_arm`) is not a track's sample:
    the 2026-11-09 nightly REAL_BREAK was this picker taking the 8 m/s steer-injection run as highway_65 (T-LINT-INJECTION-ARM)."""
    out: dict = {}
    for p in sorted(glob.glob(str((recordings_dir or REPO_ROOT / "data" / "recordings") / "recording_2026*.h5")), key=os.path.getmtime):
        if os.path.basename(p) < "recording_20261018":
            continue
        try:
            with h5py.File(p, "r") as f:
                meta = json.loads(f.attrs["metadata"]) if "metadata" in f.attrs else {}
                tid = (meta.get("recording_provenance") or {}).get("track_id")
                if tid and len(f["vehicle/unity_time"]) >= 200 and not il.experiment_arm(f):
                    out[tid] = p                     # mtime-sorted → newest per track wins
        except Exception:
            continue
    return out


def test_fresh_recordings_have_no_contract_failures() -> None:
    fresh = _fresh_per_track()
    if not fresh:
        pytest.skip("no recordings newer than 2026-10-18 on disk")
    for track, p in fresh.items():
        rep = il.lint_path(p)
        assert rep["summary"]["FAIL"] == 0, f"{track} {os.path.basename(p)}: {rep['summary']['fail_ids']}"
        missing = set(_by_id(rep, "snapshot_arm_keys")["value"]["missing"])
        # A key introduced after the recording reads `predates` (T-LINT-SNAPSHOT-ARM-KEY-EPOCH); the allow-list that grew by one name
        # per new key is gone. Still missing = made after the switch existed: only the six snapshot-lag keys may be.
        assert missing <= set(SNAPSHOT_LAGGED_ARM_KEYS), f"{track} {os.path.basename(p)}: arm keys missing after their switch existed {missing}"


# ── synthetic tier ─────────────────────────────────────────────────────────────────────────────────────────────────
def _lerp_max_steer(v: np.ndarray) -> np.ndarray:
    return 30.0 + (16.0 - 30.0) * np.clip(v / 12.0, 0.0, 1.0)


def _write_synthetic(path: Path, *, clock_ratio: float = 1.0, unsigned_gt: bool = False, invert_ref: bool = False,
                     same_sign_at_car: bool = False, fixed_max_steer: bool = False, drop_arm_key: bool = False,
                     freeze_speed: bool = False, n: int = 900, injection: str | None = None,
                     recorded_at_utc: str | None = None) -> None:
    rng = np.random.default_rng(0)
    unity = 10.0 + np.arange(n) / 20.0                               # 20 Hz, 45 s
    recorded = 3.0 + (unity - unity[0]) * clock_ratio
    v = np.linspace(3.0, 12.0, n)                                    # ramp so several 2 m/s bins exist
    if freeze_speed:
        v = np.zeros(n)
    seg = np.zeros(n)
    for k in range(9):                                               # alternate left / right arcs with straights between
        a, b = k * 100, k * 100 + 70
        seg[a:b] = 0.012 if k % 2 == 0 else -0.012
    k_gt = seg + rng.normal(0, 2e-4, n)
    k_ref = (-k_gt if invert_ref else k_gt)
    if unsigned_gt:
        k_gt = np.abs(k_gt)
    steering = -20.0 * seg + rng.normal(0, 0.005, n)                 # Unity: negative = left, so +left κ → negative command
    max_deg = _lerp_max_steer(v)
    cmd_deg = steering * (30.0 if fixed_max_steer else max_deg)      # a fixed 30° normalisation is the 898606a defect
    actual_deg = -0.8 * cmd_deg + rng.normal(0, 0.05, n)             # Unity wheel angle: opposite sign, gain 0.8
    lane_center_x = 0.1 * np.sin(unity / 3.0)
    cross_track = lane_center_x if same_sign_at_car else -lane_center_x
    cfg = {"trajectory": {"speed_owner_mode": "unified_profile", "lateral_accel_budget_g": 0.08,
                          "velocity_profiler": {"posted_limit_ceiling": True},
                          "mpc": {"mpc_curvature_sign": -1.0, "mpc_interframe_curvature_source": "map_signed",
                                  "mpc_plant_gain_model": "kinematic", "mpc_actuator_speed_gate_mps": 0.0,
                                  "mpc_e_lat_reference_mode": "at_car_gt_legacy", "mpc_lookahead_cost_enabled": True,
                                  "mpc_lookahead_cost_distance_source": "gt_lookahead", "mpc_output_units": "speed_map",
                                  "mpc_plant_leff_m": 3.6, "mpc_actuator_gain_ratio": 1.0, "mpc_ff_decomposition_actuator_consistent": True,
                                  "mpc_actuator_state_source": "command", "mpc_heading_error_source": "body_minus_slow_slip", "mpc_heading_slip_filter_tau_s": 3.0, "mpc_heading_slip_steady_model": "kappa_scheduled", "mpc_heading_slip_steady_a_m": 1.714, "mpc_heading_slip_steady_b_s2": 0.02239, "mpc_heading_lead_filter_tau_s": 0.10, "mpc_heading_lead_source": "plant_model", "mpc_heading_lead_reference": "path_extrapolated", "mpc_solver_accept_inaccurate": False, "mpc_heading_slip_curvature_source": "road_gt"},
                          "lane_reference_source": "unity_selected", "map_odometer_lane_offset_correction": True, "map_odometer_teleport_bound": "fixed_5m", "map_odometer_seed_source": "track_yaml", "perception_confidence_speed_scaling": "reference_aware", "speed_governor": {"stale_speed_hold_mode": "always"}},
           "control": {"regime": {"stanley_tight_curve_routing": True, "transition_blend_partner": "stanley_law", "regime_preview_mode": "handoff_horizon"}, "interframe_extrapolation": {"enabled": True},
                       "longitudinal": {"accel_tracking_measured_accel_source": "same_filter", "measured_jerk_cap_enabled": False,
                                        "speed_loop_mode": "closed_pi"}}}
    cfg["experiment"] = {"steering_injection": {"enabled": False, "amplitude": 0.10}}   # the 2026-11-09+ recorder records the arm OFF
    cfg["perception"] = {"lookahead_row_source": "unity_reported", "vehicle_ride_height_m": 0.797,
                         "lane_assignment": "class_median", "single_line_completion": "legacy"}
    cfg["acc"] = {"standstill_launch_mode": "legacy", "standstill_launch_speed_mps": 0.6}      # T-ACC-STANDSTILL-GAP-CREEP arm, exists since 2026-11-30 UTC
    cfg["behavior"] = {"lane_change": {"enabled": False, "politeness": 0.3, "traffic_source": "gt_lane_table", "keep_right_bias_mps2": 0.5, "target_lane_command_writers": "all", "abort_path_sizing": "two_phase", "abort_lateral_accel_budget_mps2": 1.5, "abort_decision": "reachable_set", "abort_tracking_margin_m": 0.15, "free_flow_speed_source": "free_flow_profile", "in_lane_fraction_source": "lane_geometry"}}   # the 2026-11-12+ recorder records the behaviour arm (+ the Phase-4 keys)
    if drop_arm_key:
        del cfg["control"]["regime"]["stanley_tight_curve_routing"]
    if injection == "arm":                                           # a 2026-11-09+ injection recording: the arm is in the snapshot
        cfg["experiment"] = {"steering_injection": {"enabled": True, "amplitude": 0.25}}
        cfg["config_overlay_path"] = "/x/config/exp_sysid2_v12.yaml"
    elif injection == "overlay":                                     # a 2026-10-11 / 11-08 injection recording: overlay path only
        cfg["config_overlay_path"] = "/x/config/exp_sysid2_v08.yaml"
    elif injection == "production":                                  # a production overlay with the arm recorded OFF
        cfg["experiment"] = {"steering_injection": {"enabled": False, "amplitude": 0.10}}
        cfg["config_overlay_path"] = "/x/config/mpc_hill_highway.yaml"
    elif injection == "start_override":                              # 2026-11-25: the launch option changed the scenario's start speed
        cfg["track"] = {"ego_initial_speed_mps": 12.0, "ego_initial_speed_source": "launch_option"}
    elif injection == "declared_rolling":                            # the scenario file itself declares the rolling start: production
        cfg["track"] = {"ego_initial_speed_mps": 12.0}
    elif injection == "start_moved":                                 # 2026-11-25: the launch option moved the scenario's start point
        cfg["track"] = {"start_position_source": "launch_option"}
    with h5py.File(path, "w") as f:
        prov = {"track_id": "synthetic_two_direction", **({"recorded_at_utc": recorded_at_utc} if recorded_at_utc else {})}
        f.attrs["metadata"] = json.dumps({"recording_provenance": prov})
        f.create_dataset("vehicle/timestamps", data=recorded)
        f.create_dataset("control/timestamps", data=recorded)
        f.create_dataset("vehicle/unity_time", data=unity)
        f.create_dataset("vehicle/speed", data=v.astype(np.float32))
        f.create_dataset("ground_truth/path_curvature", data=k_gt)
        f.create_dataset("trajectory/reference_point_curvature", data=k_ref)
        f.create_dataset("control/steering", data=steering.astype(np.float32))
        f.create_dataset("vehicle/steering_input", data=steering.astype(np.float32))
        f.create_dataset("vehicle/max_steer_angle_deg_at_speed", data=max_deg.astype(np.float32))
        f.create_dataset("vehicle/steering_angle_actual", data=actual_deg.astype(np.float32))
        f.create_dataset("ground_truth/lane_center_x_at_car", data=lane_center_x)
        f.create_dataset("ground_truth/selected_lane_cross_track_road_frame_at_car", data=cross_track)
        f.create_dataset("control/lateral_error", data=(0.3 * np.cos(unity / 3.0)).astype(np.float32))
        f.create_dataset("control/heading_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("vehicle/heading_delta_deg", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/throttle", data=np.full(n, 0.3, dtype=np.float32))
        f.create_dataset("control/brake", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("vehicle/acc_state_code", data=np.array([b"IDLE"] * n, dtype="S16"))
        f.create_dataset("meta/runtime_config_json", (1,), dtype=h5py.string_dtype(), data=[json.dumps(cfg)])


def test_clean_synthetic_passes_every_contract(tmp_path: Path) -> None:
    p = tmp_path / "clean.h5"
    _write_synthetic(p)
    rep = il.lint_path(p)
    assert rep["summary"]["FAIL"] == 0 and rep["summary"]["WARN"] == 0, rep["summary"]
    for fid in ("clock_recorded_vs_unity", "curvature_sign_gt_vs_reference", "curvature_sign_vs_steering",
                "at_car_pair_convention", "steer_gain_by_speed", "snapshot_arm_keys", "field_health"):
        assert _by_id(rep, fid)["severity"] == "PASS", (fid, _by_id(rep, fid)["detail"])
    sg = _by_id(rep, "steer_gain_by_speed")
    assert sg["value"]["map_source"] == "recorded_map" and len(sg["value"]["bins"]) >= 3
    assert all(abs(b["gain"] + 0.8) < 0.05 for b in sg["value"]["bins"])
    assert _by_id(rep, "layer_score_equals_deductions")["severity"] == "SKIP"   # no summary supplied
    labels = _by_id(rep, "field_health")["value"]["constant_labels"]
    assert any(x.startswith("vehicle/acc_state_code=") for x in labels)          # idle label reported, not an event


@pytest.mark.parametrize(
    "kwargs, fid, needle",
    [
        ({"clock_ratio": 2.0}, "clock_recorded_vs_unity", "synthetic recorded clock"),
        ({"unsigned_gt": True}, "curvature_sign_vs_steering", "UNSIGNED"),
        ({"unsigned_gt": True}, "curvature_sign_gt_vs_reference", il.GT_CURVATURE),
        ({"invert_ref": True}, "curvature_sign_gt_vs_reference", "INVERTED"),
        ({"same_sign_at_car": True}, "at_car_pair_convention", "SAME sign"),
        ({"fixed_max_steer": True}, "steer_gain_by_speed", "speed-INdependent"),
        ({"freeze_speed": True}, "field_health", "must-vary"),
    ],
)
def test_each_planted_violation_fails_exactly_its_contract(tmp_path: Path, kwargs: dict, fid: str, needle: str) -> None:
    p = tmp_path / "bad.h5"
    _write_synthetic(p, **kwargs)
    rep = il.lint_path(p)
    f = _by_id(rep, fid)
    assert f["severity"] == "FAIL", (fid, f["detail"])
    assert needle in f["detail"], f["detail"]
    others = [x["id"] for x in rep["findings"] if x["severity"] == "FAIL" and x["id"] != fid]
    allowed = {"curvature_sign_gt_vs_reference", "curvature_sign_vs_steering"} if "unsigned_gt" in kwargs else set()
    assert set(others) <= allowed, f"collateral FAILs: {others}"


def test_missing_arm_key_is_a_warning_that_names_the_key(tmp_path: Path) -> None:
    p = tmp_path / "noarm.h5"
    _write_synthetic(p, drop_arm_key=True)
    f = _by_id(il.lint_path(p), "snapshot_arm_keys")
    assert f["severity"] == "WARN" and STANLEY_ARM_KEY in f["detail"]
    assert f["value"]["missing"] == [STANLEY_ARM_KEY]


def _shifted(utc: str, seconds: int) -> str:
    return (datetime.strptime(utc, il.UTC_FMT) + timedelta(seconds=seconds)).strftime(il.UTC_FMT)


def test_arm_key_introduced_after_the_recording_is_not_missing(tmp_path: Path) -> None:
    p = tmp_path / "older.h5"
    _write_synthetic(p, drop_arm_key=True, recorded_at_utc=_shifted(il.ARM_KEY_SINCE_UTC[STANLEY_ARM_KEY], -1))
    f = _by_id(il.lint_path(p), "snapshot_arm_keys")
    assert f["severity"] == "PASS", f["detail"]
    assert f["value"]["missing"] == [] and f["value"]["predates"] == [STANLEY_ARM_KEY]
    assert STANLEY_ARM_KEY in f["detail"]


@pytest.mark.parametrize("seconds", [0, 86400])
def test_arm_key_missing_after_its_switch_existed_stays_a_warning(tmp_path: Path, seconds: int) -> None:
    p = tmp_path / "newer.h5"
    _write_synthetic(p, drop_arm_key=True, recorded_at_utc=_shifted(il.ARM_KEY_SINCE_UTC[STANLEY_ARM_KEY], seconds))
    f = _by_id(il.lint_path(p), "snapshot_arm_keys")
    assert f["severity"] == "WARN" and STANLEY_ARM_KEY in f["detail"]
    assert f["value"]["missing"] == [STANLEY_ARM_KEY] and f["value"]["predates"] == []


@pytest.mark.parametrize("stamp", ["2026-10-01 04:30:09", "20261001_043009", "2026-10-01T04:30:09-04:00"])
def test_missing_arm_key_without_a_readable_instant_stays_a_warning(tmp_path: Path, stamp: str) -> None:
    """Each stamp is BEFORE the key's switch if read loosely: an instant the lint cannot read as UTC is not evidence of age."""
    p = tmp_path / "undated.h5"
    _write_synthetic(p, drop_arm_key=True, recorded_at_utc=stamp)
    f = _by_id(il.lint_path(p), "snapshot_arm_keys")
    assert f["severity"] == "WARN" and f["value"]["missing"] == [STANLEY_ARM_KEY] and f["value"]["predates"] == []


def test_every_arm_key_carries_the_instant_its_switch_came_to_exist() -> None:
    assert il.ARM_KEYS == tuple(il.ARM_KEY_SINCE_UTC)
    now = datetime.now(timezone.utc).strftime(il.UTC_FMT)
    for key, since in il.ARM_KEY_SINCE_UTC.items():
        assert datetime.strptime(since, il.UTC_FMT).strftime(il.UTC_FMT) == since, key      # fixed width: the check compares strings
        assert since <= now, key                                                            # a future instant excuses every recording


def test_a_snapshot_lagged_key_is_dated_by_its_switch_not_by_its_snapshot_entry() -> None:
    """The epoch is when the SWITCH existed. Dating a key by the first snapshot that carried it would call the 95 recordings
    that ran the inter-frame writer before 2026-11-10 older than a switch they all had."""
    for key, first_carried in SNAPSHOT_LAGGED_ARM_KEYS.items():
        assert il.ARM_KEY_SINCE_UTC[key] < first_carried, key


def test_the_base_config_snapshot_carries_every_arm_key(tmp_path: Path) -> None:
    """A recording made today can predate nothing: a key the recorder does not write into the snapshot is missing from the first
    run. The six lagged keys each went unnoticed for hours to months."""
    import yaml
    from data.recorder import DataRecorder
    base = REPO_ROOT / "config" / "av_stack_config.yaml"
    rec = DataRecorder(str(tmp_path), recording_name="arm_keys")
    rec.write_runtime_config_snapshot(yaml.safe_load(open(base)), str(base))
    rec.close()                                 # the metadata, and with it recorded_at_utc, is written on close
    with h5py.File(rec.output_file, "r") as f:
        arms = il.check_snapshot_arm_keys(f)
    assert arms["severity"] == "PASS" and arms["value"]["missing"] == [] and arms["value"]["predates"] == [], arms["detail"]
    # The recorder's stamp must stay in the one format the lint reads: an unreadable one turns every later key into a WARN on this file.
    assert arms["value"]["recorded_at_utc"] is not None


def test_triage_reads_the_lint_first(tmp_path: Path) -> None:
    bad = tmp_path / "bad_clock.h5"
    _write_synthetic(bad, clock_ratio=2.0)
    rep = TriageEngine(bad).generate_triage()
    assert rep["invariants"]["FAIL"] >= 1 and "clock_recorded_vs_unity" in rep["invariants"]["fail_ids"]
    ids = [m["pattern_id"] for m in rep["matched_patterns"]]
    assert ids and ids[0] == "measurement_contract_violation"              # sorted first: measurement outranks safety
    clean = tmp_path / "clean.h5"
    _write_synthetic(clean)
    rep2 = TriageEngine(clean).generate_triage()
    assert rep2["invariants"]["FAIL"] == 0
    assert "measurement_contract_violation" not in [m["pattern_id"] for m in rep2["matched_patterns"]]


def test_flask_meta_and_invariants_routes(tmp_path: Path, monkeypatch) -> None:
    p = tmp_path / "bad_clock.h5"
    _write_synthetic(p, clock_ratio=2.0)
    import server as srv
    monkeypatch.setattr(srv, "RECORDINGS_DIR", tmp_path)
    client = srv.app.test_client()
    meta = client.get(f"/api/recording/{p.name}/meta").get_json()
    assert meta["invariants"]["FAIL"] >= 1 and "clock_recorded_vs_unity" in meta["invariants"]["fail_ids"]
    inv = client.get(f"/api/recording/{p.name}/invariants").get_json()
    assert inv["schema_version"] == il.SCHEMA_VERSION
    assert _by_id(inv, "clock_recorded_vs_unity")["severity"] == "FAIL"
    assert _by_id(inv, "layer_score_equals_deductions")["severity"] == "SKIP"   # no ?score=1
    assert client.get("/api/recording/does_not_exist.h5/invariants").status_code == 404


def test_cli_exit_codes(tmp_path: Path) -> None:
    cli = REPO_ROOT / "tools" / "analyze" / "lint_recording_invariants.py"
    clean, bad, warn = tmp_path / "clean.h5", tmp_path / "bad.h5", tmp_path / "warn.h5"
    _write_synthetic(clean)
    _write_synthetic(bad, clock_ratio=2.0)
    _write_synthetic(warn, drop_arm_key=True)
    r = subprocess.run([sys.executable, str(cli), str(clean), "--no-score"], capture_output=True, text=True, cwd=REPO_ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "RECORDING INVARIANTS" in r.stdout and "0 FAIL" in r.stdout
    r = subprocess.run([sys.executable, str(cli), str(bad), "--no-score", "--json"], capture_output=True, text=True, cwd=REPO_ROOT)
    assert r.returncode == 2
    assert json.loads(r.stdout)["summary"]["fail_ids"] == ["clock_recorded_vs_unity"]
    r = subprocess.run([sys.executable, str(cli), str(warn), "--no-score"], capture_output=True, text=True, cwd=REPO_ROOT)
    assert r.returncode == 1 and STANLEY_ARM_KEY in r.stdout


# ── triage-engine liveness (found while smoking /triage-report on the hill golden, 2026-11-03) ─────────────────────
def test_every_triage_pattern_carries_the_keys_the_matcher_reads() -> None:
    """_match_patterns builds a PatternMatch from each fired pattern. A pattern without one of these keys used to raise
    KeyError and take the whole report down on any recording where it fired (8 grade/regime patterns)."""
    for pat in PATTERNS:
        for key in ("id", "name", "severity", "check"):
            assert key in pat, (pat.get("id"), key)
    ids = [p["id"] for p in PATTERNS]
    assert len(ids) == len(set(ids)), "duplicate pattern ids"
    assert ids[0] == "measurement_contract_violation"


@pytest.mark.parametrize("track", TRACKS)
def test_triage_report_renders_on_every_golden(track: str) -> None:
    p = _golden(track)
    if p is None:
        pytest.skip(f"golden recording for {track} not on disk")
    rep = TriageEngine(p).generate_triage()
    assert "matched_patterns" in rep and "invariants" in rep
    assert rep["invariants"]["FAIL"] == len(rep["invariants"]["fail_ids"])
    fired = [m["pattern_id"] for m in rep["matched_patterns"]]
    if rep["invariants"]["FAIL"]:
        assert fired[0] == "measurement_contract_violation", fired


# ── brake actuator contract (T-ACC-BRAKE-ACTUATOR-SATURATION, 2026-11-04) ──────────────────────────────────────────
def _write_brake_recording(path: Path, *, step_plant: bool, n: int = 600, dt: float = 0.05) -> None:
    """Ego ~5 m/s with brake pulses of 0.03; the step plant delivers −4.5 for any input, the proportional one −5·b."""
    t = 10.0 + np.arange(n) * dt
    brake = np.zeros(n, dtype=np.float32); throttle = np.full(n, 0.10, dtype=np.float32)
    for k in range(0, n, 60):
        brake[k + 20:k + 30] = 0.03
        throttle[k + 20:k + 30] = 0.0
    v = np.empty(n); v[0] = 5.0
    for i in range(1, n):
        b = brake[i - 1]
        a = 7.0 * throttle[i - 1] + ((-4.5 if b > 0 else 0.0) if step_plant else -5.0 * b)
        v[i] = max(0.0, v[i - 1] + a * dt)
    with h5py.File(path, "w") as f:
        f.attrs["metadata"] = json.dumps({"recording_provenance": {"track_id": "synthetic_brake"}})
        f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("vehicle/speed", data=v.astype(np.float32))
        f.create_dataset("vehicle/brake_torque", data=(brake * 5000.0).astype(np.float32))
        f.create_dataset("control/brake", data=brake)
        f.create_dataset("control/throttle", data=throttle)


def _write_inner_loop_recording(path: Path, *, ratio, n: int = 300, dt: float = 0.05) -> None:
    """Ego decelerating at 2 m/s² for 6 s; the inner loop's recorded acceleration is `ratio` × the truth (None = field absent)."""
    t = 10.0 + np.arange(n) * dt
    a = np.zeros(n); a[60:180] = -2.0
    v = (12.0 + np.cumsum(a) * dt).astype(np.float32)
    with h5py.File(path, "w") as f:
        f.attrs["metadata"] = json.dumps({"recording_provenance": {"track_id": "synthetic_inner_loop"}})
        f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("vehicle/speed", data=v)
        if ratio is not None:
            f.create_dataset("control/longitudinal_accel_tracking_measured_mps2", data=(np.gradient(v.astype(float), t) * ratio).astype(np.float32))


def test_inner_loop_mismatch_is_a_warning_that_names_the_controller(tmp_path: Path) -> None:
    p = tmp_path / "inner46.h5"
    _write_inner_loop_recording(p, ratio=4.6)
    rep = il.lint_path(p)
    f = _by_id(rep, "accel_tracking_measurement")
    assert f["severity"] == "WARN", f["detail"]
    assert "accel_tracking_measured_accel_source" in f["detail"] and 4.0 <= f["value"]["ratio_p50"] <= 5.2
    assert rep["summary"]["FAIL"] == 0                      # the controller's estimate is wrong, not the recording's conventions


def test_inner_loop_measurement_passes_at_unity_ratio(tmp_path: Path) -> None:
    p = tmp_path / "inner1.h5"
    _write_inner_loop_recording(p, ratio=1.0)
    f = _by_id(il.lint_path(p), "accel_tracking_measurement")
    assert f["severity"] == "PASS", f["detail"]
    assert abs(f["value"]["ratio_p50"] - 1.0) < 0.1


def test_inner_loop_measurement_skips_when_the_field_is_absent(tmp_path: Path) -> None:
    p = tmp_path / "inner_none.h5"
    _write_inner_loop_recording(p, ratio=None)
    assert _by_id(il.lint_path(p), "accel_tracking_measurement")["severity"] == "SKIP"


def test_brake_step_response_is_a_warning_that_names_the_plant(tmp_path: Path) -> None:
    p = tmp_path / "step.h5"
    _write_brake_recording(p, step_plant=True)
    rep = il.lint_path(p)
    f = _by_id(rep, "brake_gain_by_speed")
    assert f["severity"] == "WARN", f["detail"]
    assert "STEP RESPONSE" in f["detail"] and "brakeAsDecelRequest" in f["detail"]
    assert f["value"]["brake_source"] == "vehicle/brake_torque/5000"
    assert rep["summary"]["FAIL"] == 0                      # a plant defect, not a recording-convention defect


def test_proportional_brake_passes_the_contract(tmp_path: Path) -> None:
    p = tmp_path / "prop.h5"
    _write_brake_recording(p, step_plant=False)
    f = _by_id(il.lint_path(p), "brake_gain_by_speed")
    assert f["severity"] == "PASS", f["detail"]
    assert abs(f["value"]["small_request"]["p50"] + 0.15) < 0.05


def test_brake_contract_skips_when_not_exercised(tmp_path: Path) -> None:
    p = tmp_path / "clean.h5"
    _write_synthetic(p)                                      # brake is all zeros there
    assert _by_id(il.lint_path(p), "brake_gain_by_speed")["severity"] == "SKIP"


def test_h6_recordings_before_the_fix_warn_and_after_it_pass() -> None:
    """Pins the finding on the real h6 close-gap recordings: WARN on every player before the deceleration-request brake
    (2026-11-04), PASS on recordings whose applied-brake field is non-zero (the new arm)."""
    recs = sorted(glob.glob(str(REPO_ROOT / "data" / "recordings" / "recording_2026*.h5")))
    seen = 0
    for p in recs:
        try:
            with h5py.File(p, "r") as f:
                meta = json.loads(f.attrs["metadata"]) if "metadata" in f.attrs else {}
                if (meta.get("recording_provenance") or {}).get("track_id") != "highway_h6_close_gap":
                    continue
                if "vehicle/unity_time" not in f or len(f["vehicle/unity_time"]) < 500:
                    continue
                new_arm = "vehicle/brake_accel_applied_mps2" in f and np.nanmax(np.abs(f["vehicle/brake_accel_applied_mps2"][:])) > 1e-6
        except Exception:
            continue
        fnd = _by_id(il.lint_path(p), "brake_gain_by_speed")
        if fnd["severity"] == "SKIP":
            continue
        seen += 1
        assert fnd["severity"] == ("PASS" if new_arm else "WARN"), (os.path.basename(p), new_arm, fnd["detail"])
    if seen == 0:
        pytest.skip("no h6 close-gap recording on disk")


def _write_two_law_recording(path: Path, *, with_label: bool, n: int = 600, dt: float = 0.05) -> None:
    """Slow frames steered by Stanley (gain 0.97), fast frames by LMPC (gain 0.57) — mixed_radius's shape (2026-11-05)."""
    rng = np.random.default_rng(5)
    t = 10.0 + np.arange(n) * dt
    v = np.where(np.arange(n) < n // 2, 7.0, 11.0).astype(np.float32)
    stanley = (np.arange(n) < n // 2).astype(np.float32)
    inp = (0.4 * np.sin(np.arange(n) / 9.0)).astype(np.float32)
    max_deg = np.interp(v, [0.0, 12.0], [30.0, 16.0]).astype(np.float32)
    gain = np.where(stanley > 0.5, 0.97, 0.57)
    actual = (-gain * inp * max_deg + rng.normal(0, 0.05, n)).astype(np.float32)
    with h5py.File(path, "w") as f:
        f.attrs["metadata"] = json.dumps({"recording_provenance": {"track_id": "synthetic_two_law"}})
        f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("vehicle/speed", data=v)
        f.create_dataset("vehicle/steering_input", data=inp)
        f.create_dataset("vehicle/steering_angle_actual", data=actual)
        f.create_dataset("vehicle/max_steer_angle_deg_at_speed", data=max_deg)
        if with_label:
            f.create_dataset("control/stanley_active", data=stanley)


def test_steer_gain_is_judged_per_steering_law(tmp_path: Path) -> None:
    """T-LINT-STEER-GAIN-BY-CONTROLLER (2026-11-05): Stanley 0.97 at 6–8 m/s vs LMPC 0.57 at 10–12 is the design, not a
    normalisation defect — with the `control/stanley_active` label the bins are grouped per law and the check passes;
    without the label the same recording is (rightly) a FAIL, which is what mixed_radius looked like before the grouping."""
    p = tmp_path / "two_law.h5"
    _write_two_law_recording(p, with_label=True)
    f = _by_id(il.lint_path(p), "steer_gain_by_speed")
    assert f["severity"] == "PASS", f["detail"]
    assert {b["law"] for b in f["value"]["bins"]} == {"stanley", "lmpc_pp"}
    q = tmp_path / "two_law_nolabel.h5"
    _write_two_law_recording(q, with_label=False)
    g = _by_id(il.lint_path(q), "steer_gain_by_speed")
    assert g["severity"] == "FAIL" and "spread" in g["detail"]


def _write_speed_hold_recording(path: Path, *, err_mps: float, dead: bool, n: int = 400, dt: float = 0.05,
                                owner: str = "profile", acc_active: bool = False, target: float = 5.60,
                                posted_limit: float | None = None, arm_key: bool | None = None,
                                throttle_cmd: float | None = None, throttle_delivery: float | None = None,
                                clamp_frac: float = 0.0, tyre_slip: float | None = None, tyre_substeps: int | None = None) -> None:
    """Planner-owned steady cruise on an arc at a 5.60 m/s target; the car sits `err_mps` off it. With `dead` the accel command
    stays inside the 0.05 m/s² deadband (the legacy stack); otherwise the outer loop is pushing (|cmd| 0.1)."""
    t = 10.0 + np.arange(n) * dt
    v = (target + err_mps + 0.01 * np.sin(t)).astype(np.float32)    # varies a little: field_health must not read it as a zero-fill
    with h5py.File(path, "w") as f:
        f.attrs["metadata"] = json.dumps({"recording_provenance": {"track_id": "synthetic_speed_hold"}})
        f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("vehicle/speed", data=v)
        f.create_dataset("control/target_speed_final", data=np.full(n, target, dtype=np.float32))
        f.create_dataset("control/speed_owner_binding", data=np.array([owner.encode()] * n))
        f.create_dataset("control/longitudinal_accel_cmd_raw", data=np.full(n, 0.0 if dead else -np.sign(err_mps) * 0.1, dtype=np.float32))
        f.create_dataset("control/curvature_map_abs", data=np.full(n, 0.025, dtype=np.float32))
        f.create_dataset("vehicle/acc_active", data=np.full(n, 1.0 if acc_active else 0.0, dtype=np.float32))
        if posted_limit is not None:
            f.create_dataset("vehicle/speed_limit", data=np.full(n, posted_limit, dtype=np.float32))
        if throttle_cmd is not None:
            f.create_dataset("control/throttle", data=np.full(n, throttle_cmd, dtype=np.float32))
        if throttle_delivery is not None:
            f.create_dataset("vehicle/throttle_effective", data=np.full(n, (throttle_cmd or 0.0) * throttle_delivery, dtype=np.float32))
            clamp = np.zeros(n, dtype=np.int8); clamp[: int(clamp_frac * n)] = 1
            f.create_dataset("vehicle/speed_clamp_active", data=clamp)
            f.create_dataset("vehicle/speed_clamp_cut_mps", data=np.where(clamp > 0, 0.3, 0.0).astype(np.float32))
        if tyre_slip is not None:
            sl = (tyre_slip * np.where(np.arange(n) % 2 == 0, 1.0, -1.0))[:, None] * np.ones((n, 4), dtype=np.float32)
            f.create_dataset("vehicle/wheel_forward_slip", data=sl.astype(np.float32))
            if "control/throttle" not in f:
                f.create_dataset("control/throttle", data=np.full(n, 0.04, dtype=np.float32))
            f.create_dataset("control/brake", data=np.zeros(n, dtype=np.float32))
        if tyre_substeps is not None:
            f.create_dataset("vehicle/tyre_substeps", data=np.full(n, tyre_substeps, dtype=np.int8))
        if arm_key is not None:
            snap = {"trajectory": {"velocity_profiler": {"posted_limit_ceiling": arm_key}}}
            ds = f.require_group("meta").create_dataset("runtime_config_json", (1,), dtype=h5py.special_dtype(vlen=str))
            ds[0] = json.dumps(snap)


def test_speed_hold_shortfall_is_a_warning_that_names_the_outer_loop(tmp_path: Path) -> None:
    """T-LONG-ARC-SPEED-SHORTFALL (2026-11-07): −0.13 m/s off the profile with the command inside the deadband (s_loop R40)."""
    p = tmp_path / "hold_short.h5"
    _write_speed_hold_recording(p, err_mps=-0.13, dead=True)
    rep = il.lint_path(p)
    f = _by_id(rep, "speed_hold_authority")
    assert f["severity"] == "WARN", f["detail"]
    assert "speed_loop_mode" in f["detail"] and abs(f["value"]["err_median_mps"] + 0.13) < 0.01
    assert f["value"]["dead_zone_frac"] > 0.9
    assert rep["summary"]["FAIL"] == 0                      # the controller's authority is the defect, not the recording


def test_speed_hold_passes_when_the_car_holds_the_target(tmp_path: Path) -> None:
    p = tmp_path / "hold_ok.h5"
    _write_speed_hold_recording(p, err_mps=0.02, dead=True)
    assert _by_id(il.lint_path(p), "speed_hold_authority")["severity"] == "PASS"


def test_speed_hold_skips_acc_owned_runs_and_missing_fields(tmp_path: Path) -> None:
    p = tmp_path / "hold_acc.h5"
    _write_speed_hold_recording(p, err_mps=-0.3, dead=True, acc_active=True)
    assert _by_id(il.lint_path(p), "speed_hold_authority")["severity"] == "SKIP"
    q = tmp_path / "hold_nofields.h5"
    _write_inner_loop_recording(q, ratio=1.0)
    assert _by_id(il.lint_path(q), "speed_hold_authority")["severity"] == "SKIP"


def test_speed_loop_mode_is_an_arm_key() -> None:
    assert SPEED_LOOP_ARM_KEY in il.ARM_KEYS


# ── posted limit in the owner chain (T-LONG-POSTED-LIMIT-NOT-IN-TARGET, 2026-11-08) ──────────────────────────────────

def test_speed_hold_measures_against_the_posted_limit_when_it_is_lower(tmp_path: Path) -> None:
    """Legacy hairpin straight: target 12.0, posted 6.706, car at 6.63 (err_mps is relative to `target` in the writer, so
    5.60 + err puts the car at 6.63 only when target = 12.0 → err = −5.37)."""
    p = tmp_path / "hold_posted.h5"
    _write_speed_hold_recording(p, err_mps=-5.37, dead=False, target=12.0, posted_limit=6.706, owner="target_limit")
    f = _by_id(il.lint_path(p), "speed_hold_authority")
    assert f["severity"] == "WARN" and abs(f["value"]["err_median_mps"] + 0.08) < 0.02, f["detail"]   # a real −0.08, not −5.37
    assert f["value"]["limit_bound_frac"] > 0.99


def test_posted_limit_unbound_is_a_warning_on_the_new_arm_and_a_skip_on_a_legacy_recording(tmp_path: Path) -> None:
    p = tmp_path / "posted_unbound.h5"
    _write_speed_hold_recording(p, err_mps=-5.37, dead=False, target=12.0, posted_limit=6.706, owner="target_limit", arm_key=True)
    f = _by_id(il.lint_path(p), "posted_limit_in_target")
    assert f["severity"] == "WARN" and f["value"]["frac"] > 0.99 and "Unity" in f["detail"], f["detail"]
    q = tmp_path / "posted_legacy.h5"
    _write_speed_hold_recording(q, err_mps=-5.37, dead=False, target=12.0, posted_limit=6.706, owner="target_limit")
    assert _by_id(il.lint_path(q), "posted_limit_in_target")["severity"] == "SKIP"


def test_posted_limit_in_target_passes_when_bound_and_warns_on_the_backstop(tmp_path: Path) -> None:
    p = tmp_path / "posted_ok.h5"
    _write_speed_hold_recording(p, err_mps=-0.08, dead=False, target=6.706, posted_limit=6.706, owner="posted_limit", arm_key=True)
    assert _by_id(il.lint_path(p), "posted_limit_in_target")["severity"] == "PASS"
    h = _by_id(il.lint_path(p), "speed_hold_authority")
    assert h["severity"] == "SKIP" and h["value"]["limit_frames"] >= 40 and "v/limit median 0.98" in h["detail"]   # plant-held frames: reported, not judged
    q = tmp_path / "posted_backstop.h5"
    _write_speed_hold_recording(q, err_mps=-0.08, dead=False, target=6.706, posted_limit=6.706, owner="posted_limit_backstop", arm_key=True)
    f = _by_id(il.lint_path(q), "posted_limit_in_target")
    assert f["severity"] == "WARN" and "disagree" in f["detail"]


def test_posted_limit_ceiling_is_an_arm_key() -> None:
    assert POSTED_LIMIT_ARM_KEY in il.ARM_KEYS


# ── plant near the posted limit (T-UNITY-SPEED-PREVENTION-BAND, 2026-11-08) ─────────────────────────────────────────

def test_throttle_band_warns_on_the_legacy_band_and_passes_on_the_clamp_only_player(tmp_path: Path) -> None:
    p = tmp_path / "band_legacy.h5"
    _write_speed_hold_recording(p, err_mps=-0.17, dead=False, target=6.706, posted_limit=6.706, owner="posted_limit", arm_key=True,
                                throttle_cmd=0.04, throttle_delivery=0.15)
    f = _by_id(il.lint_path(p), "throttle_band")
    assert f["severity"] == "WARN" and "speedPreventionBandEnabled" in f["detail"], f["detail"]
    assert _by_id(il.lint_path(p), "speed_hold_authority")["severity"] == "SKIP"           # legacy plant: reported, not judged
    q = tmp_path / "band_new.h5"
    _write_speed_hold_recording(q, err_mps=-0.01, dead=False, target=6.706, posted_limit=6.706, owner="posted_limit", arm_key=True,
                                throttle_cmd=0.04, throttle_delivery=1.0)
    assert _by_id(il.lint_path(q), "throttle_band")["severity"] == "PASS"
    h = _by_id(il.lint_path(q), "speed_hold_authority")
    assert h["severity"] == "PASS" and h["frames"] if "frames" in h else True
    assert "judged" in h["detail"]                                                          # the new plant lets the hold be judged


def test_throttle_band_skips_a_pre_rebuild_player_and_warns_on_a_busy_clamp(tmp_path: Path) -> None:
    p = tmp_path / "band_absent.h5"
    _write_speed_hold_recording(p, err_mps=-0.17, dead=False, target=6.706, posted_limit=6.706, owner="posted_limit", arm_key=True,
                                throttle_cmd=0.04)
    assert _by_id(il.lint_path(p), "throttle_band")["severity"] == "SKIP"
    q = tmp_path / "band_clamp.h5"
    _write_speed_hold_recording(q, err_mps=-0.01, dead=False, target=6.706, posted_limit=6.706, owner="posted_limit", arm_key=True,
                                throttle_cmd=0.04, throttle_delivery=1.0, clamp_frac=0.05)
    f = _by_id(il.lint_path(q), "throttle_band")
    assert f["severity"] == "WARN" and "clamp" in f["detail"], f["detail"]


def _write_limit_step_recording(path: Path, *, arrival_over_mps: float, cut_frame_offset: int | None, n: int = 600, dt: float = 0.05,
                                limit_from: float = 5.364, limit_to: float = 3.576) -> None:
    """A posted-limit step-down at frame n/2: the car arrives `arrival_over_mps` above the new limit, is at it one frame later (the
    plant's hard clamp) and then rides it by 0.06 m/s. `cut_frame_offset` puts the one-FixedUpdate cut in the recorded field on that
    frame relative to the step; None = no sample landed on it (11 of hairpin_15's 12 step-downs on 2026-11-22/23)."""
    i0 = n // 2; idx = np.arange(n); t = 10.0 + idx * dt
    clamp = (idx >= i0).astype(np.int8)
    cut = np.where(clamp > 0, 0.06, 0.0)
    if cut_frame_offset is not None:
        cut[i0 + cut_frame_offset] = max(arrival_over_mps, 0.06)
    with h5py.File(path, "w") as f:
        f.attrs["metadata"] = json.dumps({"recording_provenance": {"track_id": "synthetic_limit_step"}})
        f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("vehicle/speed", data=np.where(idx < i0, limit_to + arrival_over_mps, limit_to - 0.02).astype(np.float32))
        f.create_dataset("vehicle/speed_limit", data=np.where(idx < i0, limit_from, limit_to).astype(np.float32))
        f.create_dataset("control/throttle", data=np.full(n, 0.04, dtype=np.float32))
        f.create_dataset("vehicle/throttle_effective", data=np.full(n, 0.04, dtype=np.float32))
        f.create_dataset("vehicle/speed_clamp_active", data=clamp)
        f.create_dataset("vehicle/speed_clamp_cut_mps", data=cut.astype(np.float32))


def test_throttle_band_reads_a_limit_step_down_from_the_states_not_from_the_cut_sample(tmp_path: Path) -> None:
    """T-LINT-CLAMP-CUT-SAMPLED (2026-11-23), the spawn-arm promotion's A2 miss: the same one-frame 1.1 m/s clamp cut was on all four
    hairpin runs and the per-FixedUpdate field recorded it on one, so one arm read WARN and its control PASS. The verdict is a function
    of the car's state at the step — the same whether no sample, the step's sample or the next one caught the cut. Arriving within what
    the brake removes between two frames (0.35 m/s) is not judged: a per-frame record cannot tell that cut from the brake's own work."""
    for arrival, want in ((1.10, "WARN"), (0.20, "PASS")):
        got = {}
        for name, off in (("missed", None), ("on_step", 0), ("one_late", 1)):
            p = tmp_path / f"step_{arrival}_{name}.h5"
            _write_limit_step_recording(p, arrival_over_mps=arrival, cut_frame_offset=off)
            f = _by_id(il.lint_path(p), "throttle_band"); got[name] = f["severity"]
            c = f["value"]["clamp"]
            assert c["step_downs"] == 1 and c["max_arrival_excess_mps"] == pytest.approx(arrival, abs=1e-3), c
            assert c["max_cut_steady_mps"] == pytest.approx(0.06, abs=1e-3), c
            if want == "WARN":
                assert "T-LONG-PROFILE-DECEL-ONSET" in f["detail"] and "5.36 → 3.58" in f["detail"], f["detail"]
        assert got == {"missed": want, "on_step": want, "one_late": want}, (arrival, got)


# ── tyre limit cycle (T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS, 2026-11-08) ────────────────────────────────────────────────────

def test_wheel_slip_band_warns_on_the_legacy_tyre_and_passes_on_a_sub_stepped_one(tmp_path: Path) -> None:
    p = tmp_path / "tyre_legacy.h5"
    _write_speed_hold_recording(p, err_mps=-0.08, dead=False, target=6.40, posted_limit=6.706, owner="profile", tyre_slip=0.45)
    f = _by_id(il.lint_path(p), "wheel_slip_band")
    assert f["severity"] == "WARN" and "wheelSubsteps" in f["detail"] and "absent" in f["detail"], f["detail"]
    h = _by_id(il.lint_path(p), "speed_hold_authority")
    assert h["severity"] == "WARN" and "tyre limit cycle" in h["detail"]           # the hold shortfall is attributed to the plant
    q = tmp_path / "tyre_new.h5"
    _write_speed_hold_recording(q, err_mps=-0.01, dead=False, target=6.40, posted_limit=6.706, owner="profile", tyre_slip=0.004, tyre_substeps=8)
    g = _by_id(il.lint_path(q), "wheel_slip_band")
    assert g["severity"] == "PASS" and "tyre_substeps 8" in g["detail"], g["detail"]


def test_wheel_slip_band_skips_without_the_slip_field(tmp_path: Path) -> None:
    p = tmp_path / "tyre_absent.h5"
    _write_speed_hold_recording(p, err_mps=-0.01, dead=False)
    assert _by_id(il.lint_path(p), "wheel_slip_band")["severity"] == "SKIP"


def test_wheel_slip_band_warns_on_every_s_loop_and_hairpin_recording_before_the_tyre_rebuild() -> None:
    """Pins the 2026-11-08 tyre rebuild: every single-step player recording with time in the 5–9 m/s band limit-cycles."""
    recs = sorted(glob.glob(os.path.join(REPO_ROOT, "data", "recordings", "recording_202611*.h5")))
    seen = 0
    for p in recs[::-1]:
        if os.path.basename(p) >= "recording_20261108_180000":
            continue
        try:
            with h5py.File(p, "r") as f:
                meta = json.loads(f.attrs["metadata"]) if "metadata" in f.attrs else {}
                tid = (meta.get("recording_provenance") or {}).get("track_id")
                if tid not in ("s_loop", "hairpin_15") or "vehicle/wheel_forward_slip" not in f or "vehicle/tyre_substeps" in f:
                    continue
        except Exception:
            continue
        assert _by_id(il.lint_path(p), "wheel_slip_band")["severity"] == "WARN", os.path.basename(p)
        seen += 1
        if seen >= 4:
            break
    if seen == 0:
        pytest.skip("no pre-rebuild s_loop / hairpin recording on disk")


# ── lane-index contract (T-CAP-MULTILANE-HIGHWAY Phase 0, 2026-11-08) ────────────────────────────────────────────────

def _write_lane_recording(path: Path, *, n: int = 400, sel: int = 1, ego: int = 1, sel_off: float = 1.8, ego_off: float = 1.8,
                          target=None) -> None:
    t = np.arange(n) * 0.05
    with h5py.File(path, "w") as f:
        f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("vehicle/speed", data=(10.0 + 0.01 * np.sin(t)).astype(np.float32))
        f.create_dataset("ground_truth/selected_lane_index", data=np.full(n, sel, dtype=np.int32))
        f.create_dataset("ground_truth/ego_lane_index", data=np.full(n, ego, dtype=np.int32))
        f.create_dataset("ground_truth/selected_lane_center_offset_road_frame", data=np.full(n, sel_off, dtype=np.float32))
        f.create_dataset("ground_truth/ego_lane_center_offset_road_frame", data=np.full(n, ego_off, dtype=np.float32))
        f.create_dataset("ground_truth/selected_lane_cross_track_road_frame_at_car", data=(0.05 * np.sin(t)).astype(np.float32))
        f.create_dataset("ground_truth/left_lane_line_x", data=np.full(n, -1.8, dtype=np.float32))
        f.create_dataset("ground_truth/right_lane_line_x", data=np.full(n, 1.8, dtype=np.float32))
        if target is not None:
            f.create_dataset("control/target_lane_index", data=np.asarray(target, dtype=np.int32))


def test_lane_index_contract_passes_on_consistent_lanes_and_fails_on_an_offset_mismatch(tmp_path: Path) -> None:
    p = tmp_path / "lanes_ok.h5"
    _write_lane_recording(p)
    f = _by_id(il.lint_path(p), "lane_index_contract")
    assert f["severity"] == "PASS" and "not recorded yet" in f["detail"], f["detail"]
    q = tmp_path / "lanes_bad.h5"
    _write_lane_recording(q, sel=1, ego=0, sel_off=1.8, ego_off=1.8)           # indices differ, offsets equal → a writer bug
    g = _by_id(il.lint_path(q), "lane_index_contract")
    assert g["severity"] == "FAIL" and "WRITER" in g["detail"], g["detail"]
    r = tmp_path / "lanes_two.h5"
    _write_lane_recording(r, sel=1, ego=0, sel_off=1.8, ego_off=-1.8)         # one lane width apart → fine
    assert _by_id(il.lint_path(r), "lane_index_contract")["severity"] == "PASS"


def test_lane_index_contract_checks_the_target_lane_range_and_skips_without_fields(tmp_path: Path) -> None:
    p = tmp_path / "lanes_target.h5"
    _write_lane_recording(p, target=np.r_[np.ones(200), np.zeros(200)])
    f = _by_id(il.lint_path(p), "lane_index_contract")
    assert f["severity"] == "PASS" and "target lane present" in f["detail"]
    q = tmp_path / "lanes_target_bad.h5"
    _write_lane_recording(q, target=np.full(400, 2))
    assert _by_id(il.lint_path(q), "lane_index_contract")["severity"] == "FAIL"
    r = tmp_path / "lanes_absent.h5"
    _write_speed_hold_recording(r, err_mps=-0.01, dead=False)
    assert _by_id(il.lint_path(r), "lane_index_contract")["severity"] == "SKIP"


def test_throttle_band_is_skip_on_every_recording_before_the_rebuild() -> None:
    """Pins the rebuild date: no recording on disk before 2026-11-08 14:00 carries vehicle/throttle_effective."""
    recs = sorted(glob.glob(os.path.join(REPO_ROOT, "data", "recordings", "recording_202611*.h5")))
    old = [p for p in recs if os.path.basename(p) < "recording_20261108_140000"]
    if not old:
        pytest.skip("no pre-rebuild recordings on disk")
    for p in old[-3:]:
        with h5py.File(p, "r") as f:
            assert "vehicle/throttle_effective" not in f, os.path.basename(p)


# ── experiment arm (T-LINT-INJECTION-ARM, 2026-11-09) ──────────────────────────────────────────────────────────────
def test_experiment_arm_reads_the_snapshot_key_then_the_overlay_path(tmp_path: Path) -> None:
    """The arm in the snapshot wins; recordings from before the key was recorded are recognised by their exp_* overlay; a
    production overlay with the arm recorded OFF is a production drive."""
    cases = {None: None, "arm": "steering_injection", "overlay": "overlay:exp_sysid2_v08.yaml", "production": None,
             "start_override": "start_override:ego_initial_speed", "declared_rolling": None, "start_moved": "start_override:start_position"}
    for mode, expected in cases.items():
        p = tmp_path / f"{mode}.h5"
        _write_synthetic(p, injection=mode)
        with h5py.File(p, "r") as f:
            assert il.experiment_arm(f) == expected, mode
    assert il.experiment_arm({}) is None and il.experiment_arm(None) is None
    assert il.experiment_arm({"track": {"start_position_source": "track_yaml"}}) is None
    both = {"track": {"ego_initial_speed_source": "launch_option", "start_position_source": "launch_option"}}
    assert il.experiment_arm(both) == "start_override:ego_initial_speed", "one name per recording: the speed override is reported first"
    assert il.EXPERIMENT_ARM_KEY in il.ARM_KEYS


def test_steer_gain_skips_on_an_injection_recording_and_the_report_names_the_arm(tmp_path: Path) -> None:
    """The 2026-11-09 test-nightly REAL_BREAK: recording_20261108_234030 (8 m/s, amplitude 0.25) read lmpc_pp −0.48 at 8–10 m/s
    because the excitation is added after the recorded command. Same signals → FAIL on a production snapshot, SKIP on the arm."""
    prod, inj = tmp_path / "prod.h5", tmp_path / "inj.h5"
    _write_synthetic(prod, fixed_max_steer=True)                       # the 898606a defect must still FAIL on a production drive
    _write_synthetic(inj, fixed_max_steer=True, injection="arm")
    assert _by_id(il.lint_path(prod), "steer_gain_by_speed")["severity"] == "FAIL"
    rep = il.lint_path(inj)
    f = _by_id(rep, "steer_gain_by_speed")
    assert f["severity"] == "SKIP" and "steering_injection" in f["detail"] and "by construction" in f["detail"]
    assert rep["experiment_arm"] == "steering_injection" and rep["summary"]["FAIL"] == 0
    assert "EXPERIMENT=steering_injection" in il.format_text(rep).splitlines()[0]
    _write_synthetic(tmp_path / "clean.h5")
    assert _by_id(il.lint_path(tmp_path / "clean.h5"), "steer_gain_by_speed")["severity"] == "PASS"   # the SKIP is the arm's, not a weaker check


def test_a_start_override_is_an_experiment_recording_whose_steering_is_still_judged(tmp_path: Path) -> None:
    """T-CAP-ROLLING-START (2026-11-25): `--ego-initial-speed` changing the scenario's start is an A/B arm — the pickers must not take it as
    the track's sample — but it adds no steering excitation, so the steer-gain contract is judged, not skipped with the injection's reason."""
    bad, ok, prod = tmp_path / "bad.h5", tmp_path / "recording_20261199_000002.h5", tmp_path / "recording_20261199_000001.h5"
    _write_synthetic(bad, fixed_max_steer=True, injection="start_override")
    rep = il.lint_path(bad)
    assert rep["experiment_arm"] == il.EXPERIMENT_START_OVERRIDE and _by_id(rep, "steer_gain_by_speed")["severity"] == "FAIL"
    assert "EXPERIMENT=start_override:ego_initial_speed" in il.format_text(rep).splitlines()[0]
    _write_synthetic(ok, injection="start_override")
    assert _by_id(il.lint_path(ok), "steer_gain_by_speed")["severity"] == "PASS"
    _write_synthetic(prod)
    os.utime(prod, (1_700_000_000, 1_700_000_000)); os.utime(ok, (1_700_000_100, 1_700_000_100))
    assert _fresh_per_track(tmp_path) == {"synthetic_two_direction": str(prod)}          # the newer override run is not the track's sample
    twin = (REPO_ROOT / "tools" / "analyze" / "brake_actuator_map.py").read_text()        # the sweep picker's repo twin carries the rule itself
    assert "if (snap.get('track') or {}).get('ego_initial_speed_source') == 'launch_option': continue" in twin
    moved = tmp_path / "recording_20261199_000003.h5"                                     # 2026-11-25 evening: so is a run the launch MOVED
    _write_synthetic(moved, injection="start_moved")
    os.utime(moved, (1_700_000_200, 1_700_000_200))
    rep = il.lint_path(moved)
    assert rep["experiment_arm"] == il.EXPERIMENT_START_POSITION and "EXPERIMENT=start_override:start_position" in il.format_text(rep).splitlines()[0]
    assert _by_id(rep, "steer_gain_by_speed")["severity"] == "PASS"
    assert _fresh_per_track(tmp_path) == {"synthetic_two_direction": str(prod)}
    assert "if (snap.get('track') or {}).get('start_position_source') == 'launch_option': continue" in twin


def test_the_text_header_carries_the_cadence_pattern_on_the_scored_clock(tmp_path: Path) -> None:
    """T-CADENCE-PATTERN-NOT-RECORDED: a 50.0 ms median was read as "awake, regular" on loops that are regular on 40 % of their frames.
    The line is read on the scorer's clock: a 2× recorded clock must still print the 50 ms loop, not a 100 ms one."""
    for name, ratio in (("clean.h5", 1.0), ("fast_clock.h5", 2.0)):
        _write_synthetic(tmp_path / name, clock_ratio=ratio)
        rep = il.lint_path(tmp_path / name)
        cad = [ln for ln in il.format_text(rep).splitlines() if ln.startswith("  cadence: ")]
        assert len(cad) == 1, cad
        assert cad[0].startswith("  cadence: awake-regular — regular-50 ms fraction 1.00 (47–53 ms), median dt 50.0 ms (mean 50.0) on "), cad[0]
        assert rep["scoring_frames"]["time_base"]["cadence"]["pattern"] == "awake-regular"
    assert cad[0].endswith("on vehicle/unity_time")


def test_fresh_per_track_rejects_an_experiment_recording_in_favour_of_the_older_production_drive(tmp_path: Path) -> None:
    """Two recordings of one track, the injection run NEWER: the picker must return the production drive (the sweep's
    latest_per_track, suite_history.latest_per_track and brake_actuator_map.latest_per_track apply the same rule)."""
    prod, inj = tmp_path / "recording_20261108_192742.h5", tmp_path / "recording_20261108_234030.h5"
    _write_synthetic(prod)
    _write_synthetic(inj, injection="overlay")
    os.utime(prod, (1_700_000_000, 1_700_000_000)); os.utime(inj, (1_700_000_100, 1_700_000_100))
    picked = _fresh_per_track(tmp_path)
    assert picked == {"synthetic_two_direction": str(prod)}, picked
    sys.path.insert(0, str(REPO_ROOT / "tools" / "analyze"))
    import suite_history as sh
    assert sh.ARM_KEYS["steering_injection"] == ("experiment", "steering_injection", "enabled")
    orig = sh._all_recordings
    try:
        sh._all_recordings = lambda: [prod, inj]                     # type: ignore[assignment]
        assert sh.latest_per_track() == {"synthetic_two_direction": prod}
    finally:
        sh._all_recordings = orig


def test_the_2026_11_08_injection_recordings_lint_clean_with_the_steer_gain_check_skipped() -> None:
    """The four real injection files, when on disk: no FAIL, steer_gain_by_speed SKIP naming the exp_sysid overlay, and none of
    them is a freshest-per-track pick."""
    on_disk = [REPO_ROOT / "data" / "recordings" / n for n in INJECTION_RECORDINGS_2026_11_08 if (REPO_ROOT / "data" / "recordings" / n).exists()]
    if not on_disk:
        pytest.skip("2026-11-08 injection recordings not on disk")
    fresh = set(_fresh_per_track().values())
    for p in on_disk:
        rep = il.lint_path(p)
        assert rep["summary"]["FAIL"] == 0, (p.name, rep["summary"]["fail_ids"])
        f = _by_id(rep, "steer_gain_by_speed")
        assert f["severity"] == "SKIP" and "exp_sysid" in f["detail"], (p.name, f["detail"])
        assert str(p) not in fresh, p.name



class TestGtCurvatureVsMap:
    """T-GT-PATH-CURVATURE-GRADE-ARTEFACT (2026-11-13): on hill_highway the legacy 3-D GetPathCurvature reads −0.004…−0.018 on the 5 m grade-transition straights
    while the map reads 0 (GRADE windows → WARN on the legacy player, FAIL on the plan-view player); hairpin / s_loop / mixed only have ARC-BOUNDARY windows
    (the map's at-car κ one sample behind the GT) → PASS with information; sweeping / highway_65 are clean."""
    HILL = REPO_ROOT / "data" / "recordings" / "recording_20261113_093706.h5"
    SWEEP = REPO_ROOT / "data" / "recordings" / "recording_20261113_141309.h5"
    HAIRPIN = REPO_ROOT / "data" / "recordings" / "recording_20261113_141838.h5"
    HILL_FIXED = REPO_ROOT / "data" / "recordings" / "recording_20261113_152735.h5"     # the rebuilt (plan-view) player, gate run 1
    G1_FIXED = REPO_ROOT / "data" / "recordings" / "recording_20261113_154049.h5"       # hill_g1 on the rebuilt player

    def test_hill_grade_transitions_fire_and_the_flat_tracks_pass(self):
        if not (self.HILL.exists() and self.SWEEP.exists() and self.HAIRPIN.exists()):
            pytest.skip("the 2026-11-13 recordings are not on this machine")
        with h5py.File(self.HILL, "r") as f:
            r = il.check_gt_curvature_vs_map(f)
            w = il.gt_curvature_windows(f)
        assert r["severity"] == "WARN" and r["value"]["generation"] == "legacy_3d" and r["value"]["n_grade_windows"] >= 6
        assert r["value"]["max_abs_kappa_gt_grade"] > 0.015 and "@ " in r["detail"] and "GRADE" in r["detail"]
        assert all(w_["frames"][0] <= w_["frames"][1] for w_ in w["grade"])
        with h5py.File(self.SWEEP, "r") as f:
            assert il.check_gt_curvature_vs_map(f)["severity"] == "PASS"
        with h5py.File(self.HAIRPIN, "r") as f:
            r2 = il.check_gt_curvature_vs_map(f)
        assert r2["severity"] == "PASS" and r2["value"]["n_grade_windows"] == 0 and r2["value"]["n_arc_boundary_windows"] >= 1   # arc boundaries are information

    def test_rebuilt_player_passes_on_hill_and_g1_with_only_arc_boundary_windows(self):
        """Gate 2026-11-13 15:27–15:44: the plan-view player reads 0 on every grade ramp; the arc EXITS at odo 319 / 555 m (κ_GT still the arc's +0.005…+0.0099 while
        the map has stepped, a grade transition starting at the same station) are arc-boundary windows, bounded by the adjacent arc's κ — never GRADE windows."""
        if not (self.HILL_FIXED.exists() and self.G1_FIXED.exists()):
            pytest.skip("the 2026-11-13 rebuilt-player recordings are not on this machine")
        for p in (self.HILL_FIXED, self.G1_FIXED):
            with h5py.File(p, "r") as f:
                assert int(f["vehicle/path_curvature_horizontal_projection"][:].max()) == 1
                r = il.check_gt_curvature_vs_map(f)
            assert r["severity"] == "PASS" and r["value"]["generation"] == "horizontal" and r["value"]["n_grade_windows"] == 0
            assert r["value"]["n_arc_boundary_windows"] >= 2

    @staticmethod
    def _synthetic(p, horizontal: int, grade_window: bool):
        n = 600
        with h5py.File(p, "w") as f:
            t = np.arange(n) * 0.05
            kmap = np.where(np.arange(n) > 400, 0.01, 0.0); kgt = kmap.copy()
            grade = np.zeros(n)
            if grade_window:
                kgt[200:220] = -0.017; grade[180:200] = np.linspace(0.0, 0.05, 20); grade[200:] = 0.05
            f["ground_truth/path_curvature"] = kgt; f["control/curvature_map_abs"] = kmap; f["vehicle/unity_time"] = t
            f["vehicle/speed"] = np.full(n, 12.0); f["vehicle/road_grade"] = grade
            f["vehicle/path_curvature_horizontal_projection"] = np.full(n, horizontal, dtype=np.int8)

    def test_synthetic_generations(self, tmp_path):
        p = tmp_path / "a.h5"
        self._synthetic(p, 1, False)
        with h5py.File(p, "r") as f:
            assert il.check_gt_curvature_vs_map(f)["severity"] == "PASS"
        self._synthetic(p, 1, True)
        with h5py.File(p, "r") as f:
            r = il.check_gt_curvature_vs_map(f)
        assert r["severity"] == "FAIL" and "REGRESSED" in r["detail"].upper() or r["severity"] == "FAIL"
        self._synthetic(p, 0, True)
        with h5py.File(p, "r") as f:
            assert il.check_gt_curvature_vs_map(f)["severity"] == "WARN"

    def test_philviz_consumers_fire_on_hill_and_not_on_sweeping(self):
        if not (self.HILL.exists() and self.SWEEP.exists()):
            pytest.skip("the 2026-11-13 recordings are not on this machine")
        from backend.issue_detector import detect_issues
        from backend.triage_engine import TriageEngine
        from backend.layer_health import LayerHealthAnalyzer
        issues = [i for i in detect_issues(self.HILL)["issues"] if i["type"] == "gt_curvature_grade_artefact"]
        assert len(issues) >= 6 and issues[0]["root_cause"] == "gt_path_curvature_3d_formula"
        eng = TriageEngine(self.HILL); m = eng._extract_aggregate_metrics()
        assert m["gt_curvature_artefact_windows"] >= 6 and m["gt_curvature_generation"] == "legacy_3d"
        assert "gt_curvature_grade_artefact" in {p_["pattern_id"] for p_ in eng.generate_triage()["matched_patterns"]}
        lh = LayerHealthAnalyzer(self.HILL).compute()
        assert sum(1 for fr in lh["frames"] if "gt_curvature_artefact" in fr.get("control_flags", [])) >= 40
        assert not [i for i in detect_issues(self.SWEEP)["issues"] if i["type"] == "gt_curvature_grade_artefact"]


def test_every_triage_pattern_severity_is_orderable():
    """2026-11-13: two patterns declared severity "control" while SEVERITY_ORDER had no such key, so generate_triage() crashed with KeyError the first time
    one matched (hill_highway, on the GT-curvature consumer test). Every declared severity must be sortable."""
    from backend import triage_engine as te
    pats = getattr(te, "TRIAGE_PATTERNS", None) or getattr(te, "PATTERNS", None)
    assert pats, "pattern table not found"
    bad = [p_["id"] for p_ in pats if p_.get("severity") not in te.SEVERITY_ORDER]
    assert bad == [], bad


class TestLmpcHeadingLead:
    """Stage 1c (2026-11-13 evening): lint `lmpc_heading_lead` judges (i) the lead's mean on settled arcs, (ii) the pre-steer CONFLICT before a κ step
    (the at-car reference's signature: 24 + 27 frames at −1.5…−2.9° before hill's R100 entries on the 11-13 14:08 run) and (iii) on the extrapolated arm
    the κ̄ writer contract (recorded κ̄ = the recording's own κ averaged over the next v·T)."""
    HILL_1B = REPO_ROOT / "data" / "recordings" / "recording_20261113_140815.h5"

    def test_at_car_hill_run_warns_on_the_presteer_conflict(self):
        if not self.HILL_1B.exists():
            pytest.skip("the 2026-11-13 stage-1b hill recording is not on this machine")
        with h5py.File(self.HILL_1B, "r") as f:
            r = il.check_lmpc_heading_lead(f)
        assert r["severity"] == "WARN" and "opposes the upcoming turn" in r["detail"] and r["value"]["reference"] == "at_car"
        assert r["value"]["conflict_frames"] >= 40 and max(e["conflict_frames"] for e in r["value"]["entries"]) >= 20

    @staticmethod
    def _synthetic(p, kbar_mode: str, reference: str = "path_extrapolated", opposing=None, change_at=None):
        import json
        n = 600; v = 12.0; T = 0.40; dt = 0.05
        with h5py.File(p, "w") as f:
            t = np.arange(n) * dt
            kgt = np.where((np.arange(n) >= 300) & (np.arange(n) < 450), 0.01, 0.0); kmap = np.abs(kgt)      # one arc: an entry and an exit step
            s = np.cumsum(np.full(n, v * dt)) - v * dt; ds = v * T
            kbar_true = np.array([np.mean(kgt[i:np.searchsorted(s, s[i] + ds, side="right")]) for i in range(n)])
            kbar = {"true": kbar_true, "at_car": kgt, "none": np.full(n, np.nan)}[kbar_mode]
            f["ground_truth/path_curvature"] = kgt; f["control/curvature_map_abs"] = kmap; f["vehicle/unity_time"] = t; f["control/mpc_kappa_ref"] = -kgt   # the QP's κ_ref is recorded +right
            f["vehicle/speed"] = np.full(n, v); f["control/regime"] = np.ones(n, dtype=np.int8)
            term = np.zeros(n)
            if opposing is not None:                                          # the entry is a LEFT step at frame 300: a negative lead opposes it
                term[opposing[0]:opposing[1]] = np.radians(-0.5)
            f["control/mpc_heading_lead_term_rad"] = term; f["control/mpc_heading_lead_T_s"] = np.full(n, T)
            if change_at is not None:                                         # a lane change: the scorer's manoeuvre window opens at this frame
                f["control/target_lane_index"] = np.where(np.arange(n) >= change_at, 1.0, 0.0)
            if kbar_mode != "none":
                f["control/mpc_heading_lead_kappa_bar"] = kbar
            cfg = {"trajectory": {"mpc": {"mpc_heading_error_source": "course_yaw_lead", "mpc_heading_lead_reference": reference}}}
            f.create_dataset("meta/runtime_config_json", data=np.array([json.dumps(cfg).encode()], dtype="S"))

    def test_kbar_contract_passes_when_the_writer_averages_the_horizon_and_fails_when_it_reads_the_car(self, tmp_path):
        p = tmp_path / "lead.h5"
        self._synthetic(p, "true")
        with h5py.File(p, "r") as f:
            r = il.check_lmpc_heading_lead(f); a = il.heading_lead_analysis(f)
        assert a["kbar"]["status"] == "pass" and r["severity"] == "PASS" and a["reference"] == "path_extrapolated", (r["detail"], a["kbar"])
        self._synthetic(p, "at_car")
        with h5py.File(p, "r") as f:
            r = il.check_lmpc_heading_lead(f)
        assert r["severity"] == "FAIL" and "stopped reading the horizon" in r["detail"]
        self._synthetic(p, "none", reference="at_car")                      # a pre-1c recording: no κ̄ field, no contract, the entry test still runs (0 conflicts)
        with h5py.File(p, "r") as f:
            r = il.check_lmpc_heading_lead(f); a = il.heading_lead_analysis(f)
        assert a["kbar"]["status"] == "n/a" and a["reference"] == "at_car" and r["severity"] == "PASS"

    def test_opposing_frames_inside_a_lane_change_window_are_reported_not_judged(self, tmp_path):
        """2026-11-22 (L3d awake, 17:43): the first change ended 2.2 s before the R500 entry; the heading decaying from the change's residual read as 6
        pre-steer conflict frames on a path_extrapolated run with a clean κ̄ contract. Inside the scorer's manoeuvre window the yaw is the change's."""
        from tools import lane_change_analysis as lca
        p = tmp_path / "lead.h5"; opp = (285, 293)                              # 8 frames 0.4–0.75 s before the step at frame 300
        self._synthetic(p, "true", opposing=opp)
        with h5py.File(p, "r") as f:
            r = il.check_lmpc_heading_lead(f)
        assert r["severity"] == "WARN" and r["value"]["conflict_frames"] == 8 and r["value"]["manoeuvre_frames"] == 0
        assert "already path_extrapolated" in r["detail"] and "set mpc_heading_lead_reference" not in r["detail"]
        self._synthetic(p, "true", opposing=opp, change_at=200)
        with h5py.File(p, "r") as f:
            (a0, b0), = lca.manoeuvre_windows(f)
            r = il.check_lmpc_heading_lead(f); a = il.heading_lead_analysis(f)
        assert a0 == 200 and b0 >= opp[1], (a0, b0)
        assert r["severity"] == "PASS" and a["conflict_frames"] == 0 and a["manoeuvre_frames"] == 8 and not a["conflict_mask"].any(), r["detail"]
        assert "8 opposing frame(s) inside a lane-change window not judged" in r["detail"] and a["entries"][0]["manoeuvre_frames"] == 8
        self._synthetic(p, "true", opposing=opp, change_at=20)                 # the window closed long before the entry: the frames are judged
        with h5py.File(p, "r") as f:
            (a0, b0), = lca.manoeuvre_windows(f)
            r = il.check_lmpc_heading_lead(f)
        assert b0 < opp[0] and r["severity"] == "WARN" and r["value"]["conflict_frames"] == 8 and r["value"]["manoeuvre_frames"] == 0
        self._synthetic(p, "none", reference="at_car", opposing=opp)           # the at-car arm keeps its advice
        with h5py.File(p, "r") as f:
            r = il.check_lmpc_heading_lead(f)
        assert r["severity"] == "WARN" and "set mpc_heading_lead_reference path_extrapolated" in r["detail"]

    L3D_AWAKE = REPO_ROOT / "data" / "recordings" / "recording_20261122_174309.h5"

    def test_l3d_settle_before_the_arc_entry_is_not_a_presteer_conflict(self):
        if not self.L3D_AWAKE.exists():
            pytest.skip("the 2026-11-22 awake L3d recording is not on this machine")
        with h5py.File(self.L3D_AWAKE, "r") as f:
            r = il.check_lmpc_heading_lead(f)
        assert r["severity"] == "PASS" and r["value"]["conflict_frames"] == 0 and r["value"]["manoeuvre_frames"] == 6, r["detail"]
        assert r["value"]["kbar"]["status"] == "pass" and r["value"]["reference"] == "path_extrapolated"


class TestMapOdometerVsGt:
    """T-MAP-ODOMETER-LEADS-GT (2026-11-13): lint `map_odometer_vs_gt` + its PhilViz consumers. The 15:27 hill control carries the legacy ladder
    (+0.2 / +2.5 / +2.9 / +5.6 m: the odometer ahead of the truth on two left R100 arcs at e = +1.8 m), sweeping has no locatable step."""
    HILL = REPO_ROOT / "data" / "recordings" / "recording_20261113_152735.h5"
    SWEEP = REPO_ROOT / "data" / "recordings" / "recording_20261113_153314.h5"

    def test_legacy_hill_warns_with_the_ladder(self):
        if not self.HILL.exists():
            pytest.skip("the 2026-11-13 hill control is not on this machine")
        with h5py.File(self.HILL, "r") as f:
            r = il.check_map_odometer_vs_gt(f); a = il.map_odometer_offsets(f)
        assert r["severity"] == "WARN" and "legacy" in r["detail"] and a["corrected"] is None
        offs = [s["offset_m"] for s in a["steps"]]
        assert len(offs) == 4 and offs[0] < 1.0 and 2.0 < offs[1] < 3.5 and 2.0 < offs[2] < 3.5 and 4.5 < offs[3] < 6.5, offs
        if self.SWEEP.exists():
            with h5py.File(self.SWEEP, "r") as f:
                assert il.check_map_odometer_vs_gt(f)["severity"] in ("PASS", "SKIP")

    @staticmethod
    def _synthetic(p, corrected, offset_m):
        import json
        n = 800; v = 12.0; dt = 0.05
        with h5py.File(p, "w") as f:
            t = np.arange(n) * dt; st = 3.0 + np.cumsum(np.full(n, v * dt))
            kgt = np.where((st >= 200.0) & (st < 350.0), 0.01, 0.0)                     # the truth: an R100 arc from 200 to 350 m
            kmap = np.where((st + offset_m >= 200.0) & (st + offset_m < 350.0), 0.01, 0.0)   # the map read on an odometer `offset_m` AHEAD
            f["ground_truth/path_curvature"] = kgt; f["control/curvature_map_abs"] = kmap; f["vehicle/unity_time"] = t
            f["control/velocity_profile_station_m"] = st; f["vehicle/speed"] = np.full(n, v)
            cfg = {"trajectory": {"map_odometer_lane_offset_correction": corrected}}
            f.create_dataset("meta/runtime_config_json", data=np.array([json.dumps(cfg).encode()], dtype="S"))

    def test_synthetic_arms(self, tmp_path):
        p = tmp_path / "odo.h5"
        self._synthetic(p, True, 0.0)
        with h5py.File(p, "r") as f:
            r = il.check_map_odometer_vs_gt(f)
        assert r["severity"] == "PASS" and r["value"]["max_abs_offset_m"] < 0.7
        self._synthetic(p, True, 4.0)
        with h5py.File(p, "r") as f:
            r = il.check_map_odometer_vs_gt(f); a = il.map_odometer_offsets(f)
        assert r["severity"] == "FAIL" and "regressed" in r["detail"] and 3.3 < a["max_abs_offset_m"] < 4.7
        assert all(s["offset_m"] > 0 for s in a["steps"])                                  # + = the odometer ahead
        self._synthetic(p, False, 4.0)
        with h5py.File(p, "r") as f:
            assert il.check_map_odometer_vs_gt(f)["severity"] == "WARN"

    def test_philviz_consumers_fire_on_hill_and_not_on_sweeping(self):
        if not (self.HILL.exists() and self.SWEEP.exists()):
            pytest.skip("the 2026-11-13 recordings are not on this machine")
        from backend.issue_detector import detect_issues
        from backend.triage_engine import TriageEngine
        from backend.layer_health import LayerHealthAnalyzer
        issues = [i for i in detect_issues(self.HILL)["issues"] if i["type"] == "map_odometer_misaligned"]
        assert len(issues) == 3 and all(i["root_cause"] == "map_odometer_car_path_length" for i in issues)
        eng = TriageEngine(self.HILL); m = eng._extract_aggregate_metrics()
        assert m["map_odometer_max_abs_offset_m"] > 4.5 and m["map_odometer_n_steps"] == 4
        assert "map_odometer_leads_gt" in {p_["pattern_id"] for p_ in eng.generate_triage()["matched_patterns"]}
        lh = LayerHealthAnalyzer(self.HILL).compute()
        assert sum(1 for fr in lh["frames"] if "map_odometer_misaligned" in fr.get("control_flags", [])) >= 3
        assert not [i for i in detect_issues(self.SWEEP)["issues"] if i["type"] == "map_odometer_misaligned"]


class TestLaneTrafficVsRadar:
    """Phase 4 (2026-11-14): lint `lane_traffic_vs_radar` — the GT lane table's own-lane leader vs the radar's accepted lead (same object)."""
    @staticmethod
    def _synthetic(p, gap_err_m: float, speed_err: float = 0.0, table: bool = True):
        import json
        n = 300
        with h5py.File(p, "w") as f:
            t = np.arange(n) * 0.05
            f["vehicle/unity_time"] = t; f["vehicle/speed"] = np.full(n, 15.0)
            lead_gap = 30.0 + np.zeros(n)                                        # radar bumper gap
            lg = np.full((n, 4), -1.0); ls = np.full((n, 4), -1.0); fg = np.full((n, 4), -1.0); fs = np.full((n, 4), -1.0)
            if table:
                lg[:, 2] = lead_gap + 4.43 + gap_err_m; ls[:, 2] = 10.0 + speed_err; fg[:, 1] = 20.0; fs[:, 1] = 12.0
            f["vehicle/lane_traffic_leader_gap_m"] = lg; f["vehicle/lane_traffic_leader_speed_mps"] = ls
            f["vehicle/lane_traffic_follower_gap_m"] = fg; f["vehicle/lane_traffic_follower_speed_mps"] = fs
            f["vehicle/radar_fwd_detected"] = np.ones(n); f["vehicle/radar_fwd_distance_m"] = lead_gap
            f["vehicle/radar_fwd_target_lane_index"] = np.full(n, 2); f["vehicle/radar_fwd_target_speed_mps"] = np.full(n, 10.0)
            f.create_dataset("meta/runtime_config_json", data=np.array([json.dumps({"acc": {"radar_range_offset_m": 4.43}}).encode()], dtype="S"))

    def test_agree_pass_disagree_warn_absent_skip(self, tmp_path):
        p = tmp_path / "lt.h5"
        self._synthetic(p, 0.3)
        with h5py.File(p, "r") as f:
            r = il.check_lane_traffic_vs_radar(f); a = il.lane_traffic_vs_radar(f)
        assert r["severity"] == "PASS" and a["bad_frac"] == 0.0 and a["n_frames"] == 300
        self._synthetic(p, 3.5)
        with h5py.File(p, "r") as f:
            r = il.check_lane_traffic_vs_radar(f)
        assert r["severity"] == "WARN" and "disagree" in r["detail"]
        self._synthetic(p, 0.0, speed_err=2.0)
        with h5py.File(p, "r") as f:
            assert il.check_lane_traffic_vs_radar(f)["severity"] == "WARN"
        self._synthetic(p, 0.0, table=False)
        with h5py.File(p, "r") as f:
            assert il.check_lane_traffic_vs_radar(f)["severity"] == "SKIP"


# ── T-TRAFFIC-STATION-QUANTISED-1M (2026-11-16): the GT station arm agrees with the data ─────────────────────────────────────────────────────────────
def _write_station_recording(path: Path, *, traffic_quantised: bool, ego_quantised: bool, traffic_arm=None, ego_arm=None, traffic: bool = True,
                             arc: bool = True, odometer_bias_m=None, corrected: bool = False, n: int = 900) -> None:
    """Ego at 12 m/s on an R100 left arc (asleep cadence, 36 / 70 ms) closing on a 10 m/s leader in lane 0. `*_quantised` snaps that end's station to the
    1 m vertices the way the legacy nearest-vertex lookup does; `*_arm` writes the arm field (None = a pre-rebuild player: field absent)."""
    t = 10.0 + np.concatenate([[0.0], np.cumsum(np.resize([0.036, 0.070], n - 1))])
    ego_true, lead_true = 20.3 + 12.0 * (t - t[0]), 141.71 + 10.0 * (t - t[0])
    snap = lambda s: np.round(s)  # noqa: E731
    gap = (snap(lead_true) - snap(ego_true)) if traffic_quantised else (lead_true - ego_true)
    ego_station = snap(ego_true) if ego_quantised else ego_true
    kappa = np.full(n, 0.01 if arc else 0.0)
    none = np.full(n, -1.0)
    with h5py.File(path, "w") as f:
        f.attrs["metadata"] = json.dumps({"recording_provenance": {"track_id": "synthetic_station"}})
        f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("vehicle/speed", data=np.full(n, 12.0, dtype=np.float32))
        f.create_dataset("ground_truth/path_curvature", data=kappa)
        f.create_dataset("vehicle/road_heading_deg", data=np.mod(-np.degrees(ego_station * kappa), 360.0))
        f.create_dataset("vehicle/gt_station_m", data=ego_station.astype(np.float32))
        if traffic:
            f.create_dataset("vehicle/lane_traffic_leader_gap_m", data=np.stack([gap, none], axis=1).astype(np.float32))
            f.create_dataset("vehicle/lane_traffic_leader_speed_mps", data=np.stack([np.full(n, 10.0), none], axis=1).astype(np.float32))
            f.create_dataset("vehicle/lane_traffic_follower_gap_m", data=np.stack([none, none], axis=1).astype(np.float32))
            f.create_dataset("vehicle/lane_traffic_follower_speed_mps", data=np.stack([none, none], axis=1).astype(np.float32))
        for key, arm in (("vehicle/gt_station_projection_traffic", traffic_arm), ("vehicle/gt_station_projection_ego", ego_arm)):
            if arm is not None:
                f.create_dataset(key, data=np.full(n, arm, dtype=np.int8))
        if odometer_bias_m is not None:
            f.create_dataset("control/velocity_profile_station_m", data=ego_true + odometer_bias_m)
            f.create_dataset("control/curvature_map_abs", data=np.abs(kappa))
            if corrected:
                f.create_dataset("control/map_odometer_correction_m", data=np.full(n, -0.3))


class TestGtStationQuantisation:
    FID = "gt_station_quantisation"

    def _check(self, tmp_path: Path, **kw) -> dict:
        p = tmp_path / "station.h5"
        _write_station_recording(p, **kw)
        with h5py.File(p, "r") as f:
            return il.check_gt_station_quantisation(f)

    def test_registered(self):
        assert il.check_gt_station_quantisation in il.CHECKS

    def test_legacy_player_passes_and_is_labelled(self, tmp_path: Path):
        f = self._check(tmp_path, traffic_quantised=True, ego_quantised=True)
        assert f["severity"] == "PASS", f["detail"]
        assert "absent (legacy player)" in f["detail"] and "never tune IDM / MOBIL" in f["detail"]
        assert f["value"]["traffic"]["state"] == "quantised" and f["value"]["ego"]["state"] == "quantised"
        assert f["value"]["traffic"]["residual_over_spacing"] == pytest.approx(1.0 / np.sqrt(6.0), rel=0.15)

    def test_stage_1_recording_passes(self, tmp_path: Path):
        f = self._check(tmp_path, traffic_quantised=False, ego_quantised=True, traffic_arm=1, ego_arm=0)
        assert f["severity"] == "PASS", f["detail"]
        assert f["value"]["traffic"]["state"] == "continuous" and f["value"]["ego"]["state"] == "quantised"

    def test_both_arms_on_and_continuous_passes(self, tmp_path: Path):
        f = self._check(tmp_path, traffic_quantised=False, ego_quantised=False, traffic_arm=1, ego_arm=1)
        assert f["severity"] == "PASS", f["detail"]
        assert f["value"]["ego"]["heading_hold_frac"] < 0.01 and f["value"]["ego"]["station_hold_frac"] < 0.01

    def test_traffic_arm_on_with_a_staircase_fails_and_names_the_writer(self, tmp_path: Path):
        f = self._check(tmp_path, traffic_quantised=True, ego_quantised=True, traffic_arm=1, ego_arm=0)
        assert f["severity"] == "FAIL", f["detail"]
        assert "TryGetRoadFrameMetricsAtWorldPosition" in f["detail"]

    def test_ego_arm_on_with_a_staircase_fails_and_names_the_writer(self, tmp_path: Path):
        f = self._check(tmp_path, traffic_quantised=False, ego_quantised=True, traffic_arm=1, ego_arm=1)
        assert f["severity"] == "FAIL", f["detail"]
        assert "GetRoadFrameMetrics" in f["detail"]

    def test_continuous_data_under_a_legacy_label_warns(self, tmp_path: Path):
        f = self._check(tmp_path, traffic_quantised=False, ego_quantised=True, traffic_arm=0, ego_arm=0)
        assert f["severity"] == "WARN", f["detail"]
        assert "not reaching the recording" in f["detail"]

    def test_ego_station_alone_decides_on_a_straight(self, tmp_path: Path):
        f = self._check(tmp_path, traffic_quantised=True, ego_quantised=True, traffic=False, arc=False, ego_arm=1)
        assert f["severity"] == "FAIL", f["detail"]
        assert "heading_hold_frac" not in f["value"]["ego"] and f["value"]["ego"]["station_hold_frac"] > 0.15

    def test_skips_without_traffic_arc_or_station(self, tmp_path: Path):
        p = tmp_path / "bare.h5"
        _write_station_recording(p, traffic_quantised=True, ego_quantised=True, traffic=False, arc=False)
        with h5py.File(p, "a") as f:
            del f["vehicle/gt_station_m"]
        with h5py.File(p, "r") as f:
            assert il.check_gt_station_quantisation(f)["severity"] == "SKIP"

    def test_real_stage_1_smoke_recording(self):
        p = REPO_ROOT / "data" / "recordings" / "recording_20261116_165736.h5"
        if not p.exists():
            pytest.skip("stage 1 smoke recording pruned")
        with h5py.File(p, "r") as f:
            r = il.check_gt_station_quantisation(f)
        assert r["severity"] == "PASS" and r["value"]["traffic"]["arm"] == 1 and r["value"]["traffic"]["state"] == "continuous", r["detail"]


class TestMapOdometerDirectReading:
    """Where the map has no κ step to locate (sweeping / highway), the recorded GT station gives the odometer contract a reading instead of a SKIP."""

    def _check(self, tmp_path: Path, **kw) -> dict:
        p = tmp_path / "odo.h5"
        _write_station_recording(p, traffic_quantised=True, traffic=False, **kw)
        with h5py.File(p, "r") as f:
            return il.check_map_odometer_vs_gt(f)

    def test_aligned_odometer_passes_on_a_nearest_vertex_station(self, tmp_path: Path):
        f = self._check(tmp_path, ego_quantised=True, odometer_bias_m=0.2)
        assert f["severity"] == "PASS", f["detail"]
        assert f["value"]["direct"]["reference_quantisation_m"] == 0.5 and "no κ step to locate" in f["detail"]

    def test_the_vertex_allowance_goes_with_the_ego_arm(self, tmp_path: Path):
        # 1.2 m is inside 1.0 + 0.5 against a nearest-vertex station and outside 1.0 against a projected one
        assert self._check(tmp_path, ego_quantised=True, odometer_bias_m=0.9)["severity"] == "PASS"
        f = self._check(tmp_path, ego_quantised=False, ego_arm=1, odometer_bias_m=1.2)
        assert f["severity"] == "WARN" and f["value"]["direct"]["reference_quantisation_m"] == 0.0, f["detail"]

    def test_a_leading_odometer_fails_only_on_the_corrected_arm(self, tmp_path: Path):
        assert self._check(tmp_path, ego_quantised=True, odometer_bias_m=4.0)["severity"] == "WARN"
        assert self._check(tmp_path, ego_quantised=True, odometer_bias_m=4.0, corrected=True)["severity"] == "FAIL"

    def test_skips_without_the_station_field(self, tmp_path: Path):
        p = tmp_path / "old.h5"
        _write_station_recording(p, traffic_quantised=True, ego_quantised=True, traffic=False, odometer_bias_m=0.2)
        with h5py.File(p, "a") as f:
            del f["vehicle/gt_station_m"]
        with h5py.File(p, "r") as f:
            assert il.check_map_odometer_vs_gt(f)["severity"] == "SKIP"


def _write_perception_recording(path: Path, *, centre_offset: float = 0.0, half_width: float = 1.8, lanes: int = 2, grade_scale: float = 0.0,
                                n: int = 600, straight: bool = True) -> None:
    grade = np.where(np.arange(n) > n // 3, 0.05, 0.0)
    half = half_width * (1.0 + grade_scale * grade)
    with h5py.File(path, "w") as f:
        f["perception/left_lane_line_x"] = centre_offset - half
        f["perception/right_lane_line_x"] = centre_offset + half
        f["ground_truth/left_lane_line_x"] = np.full(n, -1.8)
        f["ground_truth/right_lane_line_x"] = np.full(n, 1.8)
        f["ground_truth/path_curvature"] = np.full(n, 0.0 if straight else 0.05)
        f["ground_truth/lane_count"] = np.full(n, float(lanes))
        f["vehicle/road_grade"] = grade


class TestPerceptionLinesVsGtLane:
    """T-METRIC-PERCEPTION-STABILITY-FRAME (2026-11-17): the stability score no longer charges a constant perception − GT offset, so the
    offset is read here."""

    def _check(self, tmp_path: Path, **kw) -> dict:
        p = tmp_path / "perc.h5"
        _write_perception_recording(p, **kw)
        with h5py.File(p, "r") as f:
            return il.check_perception_lines_vs_gt_lane(f)

    def test_the_gt_lane_passes(self, tmp_path: Path):
        f = self._check(tmp_path, centre_offset=0.02, half_width=1.84)
        assert f["severity"] == "PASS" and "labelled" not in f["detail"], f["detail"]
        assert f["value"]["centre_offset_m"] == pytest.approx(0.02) and f["value"]["width_offset_m"] == pytest.approx(0.08)

    def test_a_centre_offset_on_a_two_lane_road_warns(self, tmp_path: Path):
        f = self._check(tmp_path, centre_offset=0.5)
        assert f["severity"] == "WARN" and "not the GT lane" in f["detail"], f["detail"]

    def test_legacy_multi_lane_pair_is_labelled_not_warned(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(il._sf, "PERCEPTION_ACCURACY_SCORING", False)
        f = self._check(tmp_path, centre_offset=3.13, half_width=3.5, lanes=3)      # highway_3lane: a 7.0 m pair, 3.1 m right of the GT lane
        assert f["severity"] == "PASS" and "labelled not-the-GT-lane" in f["detail"], f["detail"]

    def test_legacy_width_error_is_labelled_width_scale(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(il._sf, "PERCEPTION_ACCURACY_SCORING", False)
        f = self._check(tmp_path, grade_scale=3.6)                                   # g2: 4.25 m against 3.60 on the 5 % grade
        assert f["severity"] == "PASS" and "labelled width-scale" in f["detail"], f["detail"]
        assert f["value"]["width_vs_grade_r"] > 0.9 and f["value"]["perceived_width_m"] == pytest.approx(4.248, abs=0.01)

    def test_accuracy_aware_ruler_warns_instead_of_excusing_wrong_lane_or_scale(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(il._sf, "PERCEPTION_ACCURACY_SCORING", True)
        for kw in ({"centre_offset": 3.13, "half_width": 3.5, "lanes": 3}, {"grade_scale": 3.6}):
            f = self._check(tmp_path, **kw)
            assert f["severity"] == "WARN" and "no report-only exemption" in f["detail"]

    def test_skips_without_straight_frames_or_a_pair(self, tmp_path: Path):
        assert self._check(tmp_path, straight=False)["severity"] == "SKIP"
        p = tmp_path / "perc.h5"
        with h5py.File(p, "a") as f:
            del f["perception/left_lane_line_x"]
        with h5py.File(p, "r") as f:
            assert il.check_perception_lines_vs_gt_lane(f)["severity"] == "SKIP"

    def test_registered(self):
        assert il.check_perception_lines_vs_gt_lane in il.CHECKS


class TestMapOdometerPlanViewStation:
    """2026-11-21: Unity's GT station is the 3-D path length, the stack's odometer and map are plan-view; the direct comparison converts the GT
    increments by 1/√(1 + grade²) first. On I-79's 3.5 % climb the raw difference reached −1.4 m and WARNed every corridor run."""

    @staticmethod
    def _file(tmp_path, with_grade: bool):
        n = 4001; g = 0.04
        plan = np.arange(n) * 1.0                                         # odometer: 1 m of plan distance per frame
        gt3d = plan * np.sqrt(1.0 + g * g)                                # Unity: the same road measured along the slope
        p = tmp_path / ("g.h5" if with_grade else "nog.h5")
        with h5py.File(p, "w") as f:
            f["vehicle/unity_time"] = np.arange(n) * 0.083
            f["vehicle/speed"] = np.full(n, 12.0)
            f["control/velocity_profile_station_m"] = plan
            f["control/curvature_map_abs"] = np.zeros(n)
            f[il.GT_CURVATURE] = np.zeros(n)
            f[il.GT_STATION] = gt3d
            if with_grade:
                f["vehicle/road_grade"] = np.full(n, g)
        return p

    def test_a_sloped_station_is_compared_in_plan_view(self, tmp_path):
        with h5py.File(self._file(tmp_path, True), "r") as f:
            assert abs(il.map_odometer_offsets(f)["direct"]["median_m"]) < 0.05
        with h5py.File(self._file(tmp_path, False), "r") as f:          # no grade recorded: the raw 3-D difference (≈ −g²/2 · s)
            assert il.map_odometer_offsets(f)["direct"]["median_m"] < -1.0

    @staticmethod
    def _moved_start_file(tmp_path, track_id: str, first_sample: int, n: int = 700):
        """A car that starts `first_sample` metres into a real graded corridor: the GT station is the rebuilt path's 3-D distance, the odometer its
        plan-view length (what `plan_view_station_m` seeds and `ds/(1 + κ·e)` integrates), the grade the path's own."""
        from tools import gt_station_replay as gsr
        r = gsr.replay_for_track(gsr.track_yaml_for(track_id))
        step = np.diff(r.P, axis=0); flat = np.linalg.norm(step[:, [0, 2]], axis=1)
        plan = np.concatenate([[0.0], np.cumsum(flat)]); grade = np.concatenate([[0.0], step[:, 1] / np.maximum(flat, 1e-9)])
        i = np.arange(first_sample, first_sample + n)
        p = tmp_path / f"{track_id}_{first_sample}.h5"
        with h5py.File(p, "w") as f:
            f.attrs["metadata"] = json.dumps({"recording_provenance": {"track_id": track_id}})
            f["vehicle/unity_time"] = np.arange(n) * 0.083
            f["vehicle/speed"] = np.full(n, 12.0)
            f["control/velocity_profile_station_m"] = plan[i]
            f["control/curvature_map_abs"] = np.zeros(n)
            f[il.GT_CURVATURE] = np.zeros(n)
            f[il.GT_STATION] = r.D[i]
            f["vehicle/road_grade"] = grade[i]
        return p, float(r.D[first_sample] - plan[first_sample])

    def test_a_moved_start_on_a_grade_is_anchored_in_plan_view(self, tmp_path):
        """2026-11-25: the increments were plan-view and the first station was not, so a start 2971 m into I-79 km 37 read the odometer 0.95 m behind
        on every frame — PASS when the run's own spread stayed under the bar (rolling starts), WARN when it did not (standing starts at 2970 / 3515 m)."""
        p, excess = self._moved_start_file(tmp_path, "i79_nb_km37_rolling", 2970)
        assert excess == pytest.approx(0.95, abs=0.02)
        with h5py.File(p, "r") as f:
            d = il.map_odometer_offsets(f)["direct"]; r = il.check_map_odometer_vs_gt(f)
        assert abs(d["first_m"]) < 0.02 and abs(d["median_m"]) < 0.05 and d["start_plan_view_excess_m"] == pytest.approx(0.95, abs=0.02), d
        assert r["severity"] == "PASS" and f"the start station in plan view: −{excess:.2f} m" in r["detail"], r["detail"]

    def test_a_file_start_is_unchanged_and_an_unknown_track_keeps_the_raw_anchor(self, tmp_path):
        p, excess = self._moved_start_file(tmp_path, "i79_nb_km37_rolling", 10)
        assert excess < 0.02
        with h5py.File(p, "r") as f:
            d = il.map_odometer_offsets(f)["direct"]; r = il.check_map_odometer_vs_gt(f)
        assert abs(d["median_m"]) < 0.05 and "in plan view" not in r["detail"]
        with h5py.File(self._file(tmp_path, True), "r") as f:             # no track id: nothing to rebuild, the 3-D anchor as before
            assert il.map_odometer_offsets(f)["direct"]["start_plan_view_excess_m"] == 0.0


class TestRateLimitSourceByTargetLane:
    """2026-11-22 (L3c, WARN in both cadence regimes): the legacy perception-reference limiter saturates in the MIDDLE lane of the three-lane road
    (asleep L set: 63 % of the lane-1 arc frames, 2 % in lane 0, 0 % in lane 2), so the whole-run share is the time spent in lane 1. The split is in
    the finding; the 30 % bar is unchanged."""

    @staticmethod
    def _file(tmp_path: Path, lane1=(600, 1400), with_target=True) -> Path:
        n = 2000; i = np.arange(n); a, b = lane1
        lane = np.where(i < a, 2.0, np.where(i < b, 1.0, 0.0))
        p = tmp_path / f"si_{a}_{b}_{int(with_target)}.h5"
        with h5py.File(p, "w") as f:
            f["vehicle/unity_time"] = i * 0.05
            f["control/lateral_error"] = np.zeros(n)
            f["trajectory/reference_point_curvature"] = np.full(n, 0.002)                       # the R500 arc: every frame is an approach frame
            f["trajectory/diag_ref_x_rate_limit_active"] = ((lane == 1.0) & (i % 10 < 7)).astype(float)
            f["control/pp_pipeline_bypass_active"] = np.ones(n)
            f["control/regime"] = np.ones(n)
            f["control/mpc_rate_limiter_active"] = np.zeros(n)
            if with_target:
                f[il.TARGET_LANE_IDX] = lane
        return p

    def test_the_share_is_split_by_target_lane_outside_the_change_windows(self, tmp_path: Path):
        from tools import lane_change_analysis as lca
        with h5py.File(self._file(tmp_path), "r") as f:
            (a0, b0), (a1, b1) = lca.manoeuvre_windows(f)
            r = il.check_signal_integrity_rate_limit_source(f)
        assert (a0, a1) == (600, 1400) and b0 < 1400
        by = r["value"]["legacy_ref_x_by_target_lane"]
        assert r["severity"] == "PASS" and r["value"]["legacy_ref_x_on_bypassed_frames_pct"] == pytest.approx(28.0), r["detail"]
        assert by["2"] == {"frames": 600, "legacy_ref_x_saturation_pct": 0.0}
        assert by["1"]["frames"] == 1400 - (b0 + 1) and by["1"]["legacy_ref_x_saturation_pct"] == pytest.approx(70.0, abs=1.0)
        assert by["0"] == {"frames": 2000 - (b1 + 1), "legacy_ref_x_saturation_pct": 0.0}
        assert f"by target lane outside a change: lane 0 0 % of {2000 - (b1 + 1)}, lane 1 70 % of {by['1']['frames']}, lane 2 0 % of 600" in r["detail"]

    def test_more_time_in_the_middle_lane_crosses_the_bar_and_the_warn_names_the_lane(self, tmp_path: Path):
        with h5py.File(self._file(tmp_path, lane1=(400, 1600)), "r") as f:
            r = il.check_signal_integrity_rate_limit_source(f)
        assert r["severity"] == "WARN" and r["value"]["legacy_ref_x_on_bypassed_frames_pct"] == pytest.approx(42.0), r["detail"]
        assert "lane 1 70 % of" in r["detail"] and "lane 2 0 % of 400" in r["detail"]
        assert r["value"]["legacy_ref_x_by_target_lane"]["1"]["legacy_ref_x_saturation_pct"] == pytest.approx(70.0, abs=1.0)

    def test_without_a_target_lane_the_finding_is_the_old_one(self, tmp_path: Path):
        with h5py.File(self._file(tmp_path, with_target=False), "r") as f:
            r = il.check_signal_integrity_rate_limit_source(f)
        assert r["severity"] == "PASS" and r["value"]["legacy_ref_x_by_target_lane"] == {} and "by target lane" not in r["detail"]
        assert r["detail"].endswith("(legacy ref_x 28.0 %)")


class TestAtCarPairAmplitude:
    """The at-car pair on a run that HOLDS the lane: a weak negative correlation is the amplitude, not a divergence (2026-11-22 — 57 of 58 WARNs in the
    pool were hill ACC runs whose cross-track was 0.1-4 mm std against a 0.1-6 mm disagreement between the two fields)."""

    def _finding(self, tmp_path: Path, a: np.ndarray, b: np.ndarray) -> dict:
        p = tmp_path / "pair.h5"
        with h5py.File(p, "w") as f:
            f[il.AT_CAR_LANE_CENTER_X], f[il.AT_CAR_CROSS_TRACK] = a, b
        with h5py.File(p, "r") as f:
            return il.check_at_car_pair(f)

    def _held_lane(self, n: int = 1800):
        rng = np.random.default_rng(3)
        return rng.normal(0, 0.0025, n), rng.normal(0, 0.0025, n)           # cross-track and the pair's own disagreement, both 2.5 mm std

    def test_a_held_lane_is_not_measurable(self, tmp_path: Path) -> None:
        b, r = self._held_lane()
        x = self._finding(tmp_path, -b + r, b)
        assert -il.PAIR_CORR_MAG < x["value"] < 0 and x["severity"] == "SKIP" and "NOT MEASURABLE" in x["detail"], x["detail"]

    def test_a_weak_same_sign_pair_is_never_excused(self, tmp_path: Path) -> None:
        b, r = self._held_lane()
        x = self._finding(tmp_path, b + r, b)
        assert 0 < x["value"] < il.PAIR_CORR_MAG and x["severity"] == "WARN", x["detail"]

    def test_fields_that_diverge_in_value_still_warn(self, tmp_path: Path) -> None:
        b, r = self._held_lane()
        a = -b + r
        a[: len(a) // 3] += 0.45                                             # another lane's centre for a third of the run
        x = self._finding(tmp_path, a, b)
        assert x["severity"] == "WARN" and "no longer measure one quantity" in x["detail"], x["detail"]

    def test_a_tight_pair_passes_at_any_amplitude(self, tmp_path: Path) -> None:
        b, r = self._held_lane()
        assert self._finding(tmp_path, -b + 0.1 * r, b)["severity"] == "PASS"   # 2.5 mm of signal, 0.25 mm of disagreement

    def _standing(self, n_moving: int = 480, n_standing: int = 1440):
        """Hill G2 held at a stop (2026-11-29): 25 % of the run moving on the centreline, 75 % parked at one sub-mm offset."""
        rng = np.random.default_rng(5)
        a = np.concatenate([rng.normal(0, 2e-5, n_moving), 2.3e-4 + rng.normal(0, 3e-5, n_standing)])
        b = np.concatenate([rng.normal(0, 1e-5, n_moving), 7e-5 + rng.normal(0, 3e-6, n_standing)])
        return a, b

    def test_a_parked_car_is_one_sample_not_a_flipped_writer(self, tmp_path: Path) -> None:
        a, b = self._standing()
        x = self._finding(tmp_path, a, b)
        assert x["value"] >= il.PAIR_CORR_MAG and x["severity"] == "SKIP" and "neither convention explains" in x["detail"], x["detail"]

    def test_a_flipped_writer_fails_at_the_same_amplitude(self, tmp_path: Path) -> None:
        _, b = self._standing()
        rng = np.random.default_rng(6)
        x = self._finding(tmp_path, b + rng.normal(0, 3e-6, len(b)), b)         # a = +b to the pair's noise
        assert x["severity"] == "FAIL" and "SAME sign" in x["detail"], x["detail"]

    def test_a_flipped_writer_fails_on_a_held_lane(self, tmp_path: Path) -> None:
        b, r = self._held_lane()
        x = self._finding(tmp_path, b + 0.1 * r, b)
        assert x["severity"] == "FAIL" and "SAME sign" in x["detail"], x["detail"]


class TestSpawnPose:
    """T-UNITY-SPAWN-ON-ARC (2026-11-22): the start pose's chassis collision, read from the player's own running maximum of the collision impulse."""
    FID = "spawn_chassis_impulse"

    def _file(self, tmp_path: Path, impulse, *, arm=0, n: int = 200, later=None) -> Path:
        p = tmp_path / "spawn.h5"
        with h5py.File(p, "w") as f:
            f[il.UNITY_TIME] = 0.3 + np.arange(n) * 0.05
            if impulse is not None:
                j = np.full(n, float(impulse))
                if later is not None:
                    j[n // 2:] = later
                f[il.SPAWN_IMPULSE] = j
            if arm is not None:
                f[il.SPAWN_ARM] = np.full(n, arm, dtype=np.int8)
            f["vehicle/heading_delta_deg"] = np.full(n, 1.31)
            f["vehicle/chassis_ground_clearance_m"] = np.full(n, 0.29)
            f["vehicle/wheel_grounded_count"] = np.full(n, 4.0)
        return p

    def _check(self, path: Path):
        with h5py.File(path, "r") as f:
            return il.check_spawn_pose(f)

    def test_registered(self):
        assert il.check_spawn_pose in il.CHECKS

    @pytest.mark.parametrize("impulse,severity", [(0.0, "PASS"), (5.93, "PASS"), (50.76, "PASS"), (400.0, "WARN"), (15507.37, "FAIL"), (168076.3, "FAIL")])
    def test_the_measured_clean_and_kicked_starts_sit_either_side_of_the_bars(self, tmp_path: Path, impulse, severity):
        # the legacy start pose on 2026-11-22: clean 0.0–50.8 N·s on four starts, 15,507–168,076 on the four that were kicked
        r = self._check(self._file(tmp_path, impulse))
        assert r["id"] == self.FID and r["severity"] == severity, r["detail"]
        assert r["value"]["spawn_impulse_ns"] == pytest.approx(impulse) and r["value"]["heading_delta_deg"] == pytest.approx(1.31)

    def test_the_fail_names_the_arm_that_produced_it(self, tmp_path: Path):
        legacy = self._check(self._file(tmp_path, 16322.87, arm=0))
        assert "legacy: origin on the road surface" in legacy["detail"] and "--spawn-at-ride-height true" in legacy["detail"]
        placed = self._check(self._file(tmp_path, 16322.87, arm=1))
        assert placed["severity"] == "FAIL" and "PlaceAtRideHeight" in placed["detail"] and "--spawn-at-ride-height" not in placed["detail"]

    def test_a_collision_later_in_the_run_is_reported_and_not_judged(self, tmp_path: Path):
        r = self._check(self._file(tmp_path, 5.93, later=20000.0))
        assert r["severity"] == "PASS" and r["value"]["spawn_impulse_ns"] == pytest.approx(5.93), r["detail"]
        assert r["value"]["run_impulse_ns"] == pytest.approx(20000.0) and "a later chassis collision reached 20,000.0 N·s at t 5.0 s" in r["detail"]

    def test_a_recording_without_the_arm_field_is_read_as_legacy(self, tmp_path: Path):
        r = self._check(self._file(tmp_path, 16322.87, arm=None))
        assert r["severity"] == "FAIL" and r["value"]["arm"] is None and "--spawn-at-ride-height true" in r["detail"]

    def test_a_pre_rebuild_recording_is_skipped(self, tmp_path: Path):
        assert self._check(self._file(tmp_path, None))["severity"] == "SKIP"
        assert self._check(self._file(tmp_path, float("nan")))["severity"] == "SKIP"


class TestRollingStart:
    """T-CAP-ROLLING-START (2026-11-25): a declared rolling start was applied by the player, from frame 0, and the car is at that speed."""
    FID = "rolling_start_speed"

    def _file(self, tmp_path: Path, *, declared=None, applied=None, first_speed=12.0, source=None, n: int = 200, late: int = 0) -> Path:
        p = tmp_path / "rolling.h5"
        with h5py.File(p, "w") as f:
            f[il.UNITY_TIME] = 0.3 + np.arange(n) * 0.05
            f[il.SPEED] = np.linspace(first_speed, 12.0, n).astype(np.float32)
            if applied is not None:
                arm = np.full(n, float(applied), dtype=np.float32)
                arm[:late] = 0.0
                f[il.ROLLING_ARM] = arm
            track = {"yaml": "t.yml", **({"ego_initial_speed_mps": declared} if declared else {}), **({"ego_initial_speed_source": source} if source else {})}
            f.create_dataset(il.SNAPSHOT, (1,), dtype=h5py.string_dtype(), data=[json.dumps({"track": track})])
        return p

    def _check(self, path: Path):
        with h5py.File(path, "r") as f:
            return il.check_rolling_start_speed(f)

    def test_registered(self):
        assert il.check_rolling_start_speed in il.CHECKS

    def test_a_standing_start_passes_and_a_pre_rebuild_one_is_skipped(self, tmp_path: Path):
        r = self._check(self._file(tmp_path, applied=0.0, first_speed=0.0))
        assert r["id"] == self.FID and r["severity"] == "PASS" and "standing start" in r["detail"]
        assert self._check(self._file(tmp_path, first_speed=0.0))["severity"] == "SKIP"

    @pytest.mark.parametrize("first_speed,severity", [(12.0, "PASS"), (11.8, "PASS"), (12.2, "PASS"), (11.6, "WARN"), (12.4, "WARN"), (11.2, "WARN"),
                                                      (10.9, "FAIL"), (13.1, "FAIL"), (0.0, "FAIL")])
    def test_the_first_frame_is_at_the_declared_speed(self, tmp_path: Path, first_speed, severity):
        r = self._check(self._file(tmp_path, declared=12.0, applied=12.0, first_speed=first_speed))
        assert r["severity"] == severity, r["detail"]
        assert r["value"]["first_speed_mps"] == pytest.approx(first_speed) and r["value"]["applied_from_frame"] == 0

    def test_a_declared_start_the_player_never_applied_fails_and_says_which(self, tmp_path: Path):
        old = self._check(self._file(tmp_path, declared=12.0, first_speed=0.0))
        assert old["severity"] == "FAIL" and "no rolling-start field" in old["detail"] and "rebuild" in old["detail"]
        timed_out = self._check(self._file(tmp_path, declared=12.0, applied=0.0, first_speed=0.0))
        assert timed_out["severity"] == "FAIL" and "handshake" in timed_out["detail"] and "started from rest" in timed_out["detail"]

    def test_an_applied_start_the_snapshot_does_not_declare_fails_on_the_writer(self, tmp_path: Path):
        r = self._check(self._file(tmp_path, applied=12.0))
        assert r["severity"] == "FAIL" and "_track_snapshot_dict" in r["detail"]

    def test_two_values_of_the_one_speed_fail(self, tmp_path: Path):
        r = self._check(self._file(tmp_path, declared=12.0, applied=15.0, first_speed=15.0))
        assert r["severity"] == "FAIL" and "applied 15.00 m/s" in r["detail"]

    def test_a_kick_that_landed_after_the_recording_began_fails(self, tmp_path: Path):
        r = self._check(self._file(tmp_path, declared=12.0, applied=12.0, first_speed=0.0, late=7))
        assert r["severity"] == "FAIL" and r["value"]["applied_from_frame"] == 7 and "before the kick" in r["detail"]

    def test_the_detail_names_where_the_declared_speed_came_from(self, tmp_path: Path):
        r = self._check(self._file(tmp_path, declared=12.0, applied=12.0, source="launch_option"))
        assert r["severity"] == "PASS" and "(launch_option)" in r["detail"]
        assert "(track_yaml)" in self._check(self._file(tmp_path, declared=12.0, applied=12.0))["detail"]


class TestStandstillCreep:
    """T-ACC-STANDSTILL-GAP-CREEP (2026-11-29): a car that stopped behind a stopped lead stays where it stopped — on position, one anchor per stand."""
    FID = "standstill_creep"
    DT = 0.05

    @classmethod
    def _seg(cls, seconds: float, speed: float) -> np.ndarray:
        return np.full(int(round(seconds / cls.DT)), float(speed))

    @classmethod
    def _hop(cls, peak: float = 0.6, seconds: float = 0.6) -> np.ndarray:
        return peak * np.sin(np.linspace(0.0, np.pi, int(round(seconds / cls.DT))))

    def _file(self, tmp_path: Path, ego, lead, *, reported: bool = True, detected=None, radar: bool = True) -> Path:
        v = np.asarray(ego, dtype=float); vl = np.asarray(lead, dtype=float); n = len(v)
        assert len(vl) == n
        z = np.concatenate([[0.0], np.cumsum(v[:-1] * self.DT)]); zl = 30.0 + np.concatenate([[0.0], np.cumsum(vl[:-1] * self.DT)])
        det = np.ones(n) if detected is None else np.asarray(detected, dtype=float)
        p = tmp_path / "creep.h5"
        with h5py.File(p, "w") as f:
            f[il.UNITY_TIME] = 0.3 + np.arange(n) * self.DT
            f[il.SPEED] = v.astype(np.float32)
            f["vehicle/position"] = np.column_stack([np.zeros(n), np.zeros(n), z])
            f["vehicle/rotation"] = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
            if radar:
                f["vehicle/radar_fwd_detected"] = det
                f["vehicle/radar_fwd_distance_m"] = zl - z - 4.43
                f["vehicle/radar_fwd_range_rate_mps"] = (v - vl) * det                 # + = closing
                if reported:
                    f["vehicle/radar_fwd_target_speed_mps"] = vl * det                 # Unity writes 0 with no candidate
        return p

    def _check(self, path: Path):
        with h5py.File(path, "r") as f:
            return il.check_standstill_creep(f)

    def _approach(self):
        return [self._seg(8.0, 5.0), np.linspace(5.0, 0.0, 40)]

    def test_registered(self):
        assert il.check_standstill_creep in il.CHECKS

    @pytest.mark.parametrize("reported", [True, False])
    def test_one_stop_behind_a_parked_lead_passes(self, tmp_path: Path, reported):
        ego = np.concatenate(self._approach() + [self._seg(20.0, 0.0)])
        r = self._check(self._file(tmp_path, ego, np.zeros(len(ego)), reported=reported))
        assert r["id"] == self.FID and r["severity"] == "PASS", r["detail"]
        v = r["value"]
        assert v["stands"] == 1 and v["hops"] == 0 and v["displacement_max_m"] < 1e-6 and v["stand_s"] == pytest.approx(19.95, abs=0.1)
        assert v["lead_speed_source"] == ("radar_fwd_target_speed_mps" if reported else "speed_minus_range_rate")

    @pytest.mark.parametrize("reported", [True, False])
    def test_hops_toward_a_lead_that_has_not_moved_warn(self, tmp_path: Path, reported):
        ego = np.concatenate(self._approach() + [self._seg(2.0, 0.0), self._hop(), self._seg(2.0, 0.0), self._hop(), self._seg(2.0, 0.0), self._hop(),
                                                 self._seg(10.0, 0.0)])
        r = self._check(self._file(tmp_path, ego, np.zeros(len(ego)), reported=reported))
        assert r["severity"] == "WARN" and "standstill_launch_mode" in r["detail"] and " forward " in r["detail"], r["detail"]
        v = r["value"]
        assert v["stands"] == 1 and v["hops"] == 3 and v["worst"]["first_rest_s"] == pytest.approx(10.0, abs=0.2)
        assert v["displacement_max_m"] == pytest.approx(3 * 0.6 * (2.0 / np.pi) * 0.6, rel=0.1)         # three half-sine hops: 0.69 m

    def test_the_bar_is_the_preregistered_five_centimetres(self, tmp_path: Path):
        assert il.STANDSTILL_CREEP_WARN_M == 0.05
        for nudge, severity in ((0.03, "PASS"), (0.08, "WARN")):
            step = np.zeros(20); step[:10] = nudge / (10 * self.DT)                        # one slow movement, under the rest speed for the small one
            ego = np.concatenate(self._approach() + [self._seg(3.0, 0.0), step, self._seg(10.0, 0.0)])
            r = self._check(self._file(tmp_path, ego, np.zeros(len(ego))))
            assert r["severity"] == severity and r["value"]["displacement_max_m"] == pytest.approx(nudge, abs=0.005), (nudge, r["detail"])

    def test_a_lead_at_walking_pace_is_standing_only_on_the_noisy_estimate(self, tmp_path: Path):
        ego = np.concatenate(self._approach() + [self._seg(20.0, 0.0)])
        crawl = np.full(len(ego), 0.2)
        assert self._check(self._file(tmp_path, ego, crawl))["severity"] == "SKIP"                       # reported 0.2 m/s: the lead is moving
        r = self._check(self._file(tmp_path, ego, crawl, reported=False))
        assert r["severity"] == "PASS" and r["value"]["lead_stopped_below_mps"] == il.STANDSTILL_LEAD_STOPPED_BY_RATE_MPS

    @pytest.mark.parametrize("reported", [True, False])
    def test_a_lead_that_stops_twice_is_judged_per_stand_and_the_travel_between_is_not_movement(self, tmp_path: Path, reported):
        go = np.concatenate([np.linspace(0.0, 5.0, 40), self._seg(6.0, 5.0), np.linspace(5.0, 0.0, 40)])
        ego = np.concatenate(self._approach() + [self._seg(10.0, 0.0), self._seg(1.0, 0.0), go, self._seg(10.0, 0.0)])
        lead = np.concatenate([np.zeros(200), self._seg(10.0, 0.0), go, self._seg(1.0, 0.0), self._seg(10.0, 0.0)])
        r = self._check(self._file(tmp_path, ego, lead, reported=reported))
        assert r["severity"] == "PASS" and r["value"]["stands"] == 2 and r["value"]["displacement_max_m"] < 1e-6, r["detail"]
        assert [round(e["first_rest_s"]) for e in r["value"]["per_stand"]] == [10, 31]

    def test_a_stop_and_go_zero_crossing_is_not_a_stand(self, tmp_path: Path):
        t = np.arange(int(60.0 / self.DT)) * self.DT
        lead = 4.0 * (1.0 - np.cos(2.0 * np.pi * t / 20.0))                                 # H5 / C2: under 0.3 m/s for 2.5 s per cycle
        ego = np.where(lead < 0.2, 0.0, lead)                                               # the car rests through the crossing and sets off with the lead
        for reported in (True, False):
            r = self._check(self._file(tmp_path, ego, lead, reported=reported))
            assert r["severity"] == "SKIP" and r["value"]["stands"] == 0, (reported, r["detail"])

    def test_the_launch_and_a_run_that_never_stops_are_skips(self, tmp_path: Path):
        launch = np.concatenate([self._seg(3.0, 0.0), np.linspace(0.0, 8.0, 100), self._seg(20.0, 8.0)])
        assert self._check(self._file(tmp_path, launch, launch))["severity"] == "SKIP"
        cruise = self._seg(30.0, 8.0)
        assert self._check(self._file(tmp_path, cruise, cruise))["severity"] == "SKIP"

    def test_a_short_dropout_does_not_end_a_stand_and_a_lost_lead_does(self, tmp_path: Path):
        ego = np.concatenate(self._approach() + [self._seg(4.0, 0.0), self._hop(), self._seg(0.5, 0.0), self._hop(), self._seg(10.0, 0.0)])
        n = len(ego); first_hop_end = 200 + 80 + 12
        flicker = np.ones(n); flicker[first_hop_end + 2:first_hop_end + 6] = 0.0            # 0.2 s without the target between the two hops
        r = self._check(self._file(tmp_path, ego, np.zeros(n), detected=flicker))
        assert r["severity"] == "WARN" and r["value"]["stands"] == 1 and r["value"]["hops"] == 2, r["detail"]
        gone = np.ones(n); gone[200 + 80:] = 0.0                                            # the lead leaves the lane after 4 s; the car drives on
        r = self._check(self._file(tmp_path, ego, np.zeros(n), detected=gone))
        assert r["severity"] == "PASS" and r["value"]["displacement_max_m"] < 1e-6 and r["value"]["stand_s"] == pytest.approx(4.0, abs=0.1), r["detail"]

    def test_missing_fields_skip(self, tmp_path: Path):
        ego = np.concatenate(self._approach() + [self._seg(20.0, 0.0)])
        r = self._check(self._file(tmp_path, ego, np.zeros(len(ego)), radar=False))
        assert r["severity"] == "SKIP" and "vehicle/radar_fwd_detected" in r["detail"]

    def test_the_stop_scenarios_on_disk_warn_before_the_launch_admission_and_pass_with_it(self):
        """The rule replayed over the pool, keyed on the RECORDED arm (never a file name): every production G2 / C5 run that stood behind its lead
        moved 0.12 m or more before `acc.standstill_launch_mode: idm_admission` and stays put with it."""
        seen = {"idm_admission": 0, "legacy": 0}
        for p in sorted(glob.glob(str(REPO_ROOT / "data" / "recordings" / "recording_2026*.h5")), reverse=True):
            if min(seen.values()) >= 6:
                break
            try:
                with h5py.File(p, "r") as f:
                    meta = json.loads(f.attrs["metadata"]) if "metadata" in f.attrs else {}
                    if (meta.get("recording_provenance") or {}).get("track_id") not in ("hill_g2_stop_on_grade", "i79_nb_km3_c5_brake_to_stop"):
                        continue
                    if "vehicle/radar_fwd_target_speed_mps" not in f or "vehicle/brake_accel_applied_mps2" not in f or il.experiment_arm(f):
                        continue
                    arm = "idm_admission" if ((il.read_snapshot(f) or {}).get("acc") or {}).get("standstill_launch_mode") == "idm_admission" else "legacy"
                    if seen[arm] >= 6:
                        continue
                    r = il.check_standstill_creep(f)
            except OSError:
                continue
            if r["severity"] == "SKIP":
                continue
            seen[arm] += 1
            assert r["severity"] == ("PASS" if arm == "idm_admission" else "WARN"), (os.path.basename(p), arm, r["detail"])
        if not any(seen.values()):
            pytest.skip("no G2 / C5 recording with a stand on disk")


class TestPoseClockPhysicsStep:
    """T-LC-OVERHEAD-RULER-POSE-CLOCK (2026-12-01): the stamp is the render frame's, the pose is the last 20 ms physics step's — the check says which
    clock the recording's pose is on, and WARNs only when it is on neither."""
    FID = "pose_clock_physics_step"
    STEP = 0.02

    @staticmethod
    def _stamps(n: int = 1200) -> np.ndarray:
        return 0.013 + np.concatenate([[0.0], np.cumsum(np.tile([0.036, 0.070], n // 2)[:n - 1])])        # the display-asleep loop

    def _file(self, tmp_path: Path, pose_time, *, v: float = 10.0, position: bool = True, stamps=None) -> Path:
        t = self._stamps() if stamps is None else stamps
        z = v * np.asarray(pose_time(t), dtype=float); n = len(t)
        p = tmp_path / "pose.h5"
        with h5py.File(p, "w") as f:
            f[il.UNITY_TIME] = t
            f[il.SPEED] = np.full(n, v, dtype=np.float32)
            if position:
                f["vehicle/position"] = np.column_stack([np.zeros(n), np.zeros(n), z])
        return p

    def _check(self, path: Path):
        with h5py.File(path, "r") as f:
            return il.check_pose_clock_physics_step(f)

    def _on_grid(self, t):
        return self.STEP * np.floor(t / self.STEP + 1e-9)

    def test_registered(self):
        assert il.check_pose_clock_physics_step in il.CHECKS

    def test_a_pose_on_the_physics_grid_passes_and_names_both_clocks(self, tmp_path: Path):
        r = self._check(self._file(tmp_path, self._on_grid))
        assert r["id"] == self.FID and r["severity"] == "PASS", r["detail"]
        v = r["value"]
        assert v["on_physics_grid"] and not v["follows_stamp"] and v["agreement"] == 1.0 and v["whole_step_residual_p95"] < 0.01
        assert v["stamp_residual_p95"] > 0.5                                  # the beat a rate on the stamp would differentiate
        assert "the car on the physics clock, the path on the stamp" in r["detail"]

    def test_the_kill_switch_is_named_in_the_detail(self, tmp_path: Path, monkeypatch):
        from tools import pose_clock as pc
        monkeypatch.setattr(pc._reg(), "POSE_RATE_TIME_BASE", "render_stamp")
        r = self._check(self._file(tmp_path, self._on_grid))
        assert r["severity"] == "PASS" and "kill-switch" in r["detail"] and "carry the beat" in r["detail"]

    def test_a_pose_that_follows_its_stamp_passes_as_the_stamps_own(self, tmp_path: Path):
        r = self._check(self._file(tmp_path, lambda t: t))
        assert r["severity"] == "PASS" and "follows its stamp" in r["detail"], r["detail"]
        assert r["value"]["follows_stamp"] and not r["value"]["on_physics_grid"] and r["value"]["stamp_residual_p95"] < 0.01

    def test_a_pose_on_a_grid_half_a_step_off_warns_and_names_the_writer(self, tmp_path: Path):
        r = self._check(self._file(tmp_path, lambda t: self.STEP * (np.floor(t / self.STEP + 0.5) - 0.5)))
        assert r["severity"] == "WARN", r["detail"]
        v = r["value"]
        assert v["whole_step_residual_p95"] < 0.01 and v["agreement"] < 0.9 and not v["follows_stamp"]       # whole steps, but not the stamp's
        assert "NEITHER" in r["detail"] and "Fixed Timestep" in r["detail"] and "m_Interpolate" in r["detail"]

    def test_a_pose_on_a_ten_millisecond_grid_is_not_waved_through_as_a_harness(self, tmp_path: Path):
        r = self._check(self._file(tmp_path, lambda t: 0.01 * np.floor(t / 0.01 + 1e-9)))
        assert r["severity"] == "WARN" and not r["value"]["on_physics_grid"] and not r["value"]["follows_stamp"], r["detail"]

    def test_missing_position_and_a_parked_car_skip(self, tmp_path: Path):
        r = self._check(self._file(tmp_path, self._on_grid, position=False))
        assert r["severity"] == "SKIP" and "vehicle/position" in r["detail"]
        r = self._check(self._file(tmp_path, self._on_grid, v=0.5))
        assert r["severity"] == "SKIP" and "physics step cannot be read" in r["detail"]

    def test_the_newest_recordings_on_disk_are_on_the_physics_grid(self):
        """The rule replayed over the pool on the day it landed (548 recordings with the twelve O2 gate runs): 545 PASS on the physics grid (agreement
        1.0000 on every one, stamp residual p95 0.65–0.81 steps), 2 SKIP (too few moving frames), 1 file unreadable; none follows its stamp, none
        WARNs. Here: the newest twelve, picked by what they record (never a file name)."""
        seen = 0
        for p in sorted(glob.glob(str(REPO_ROOT / "data" / "recordings" / "recording_2026*.h5")), reverse=True):
            if seen >= 12:
                break
            try:
                with h5py.File(p, "r") as f:
                    if "vehicle/position" not in f or il.UNITY_TIME not in f:
                        continue
                    r = il.check_pose_clock_physics_step(f)
            except OSError:
                continue
            if r["severity"] == "SKIP":
                continue
            seen += 1
            assert r["severity"] == "PASS" and r["value"]["on_physics_grid"] and r["value"]["agreement"] >= 0.999, (os.path.basename(p), r["detail"])
        if not seen:
            pytest.skip("no recording with a pose on disk")


class TestSelectedCameraCaptureClock:
    @staticmethod
    def fields():
        return {'camera/frame_ids': np.array([10, 11, 12]),
                'camera/capture_source_frame_id': np.array([10, 11, 12]),
                'camera/capture_unity_time': np.array([1., 1.05, 1.1]),
                'camera/capture_unity_frame_count': np.array([100, 103, 106]),
                'camera/capture_clock_valid': np.ones(3, dtype=np.uint8)}

    def test_clean_direct_clock_and_historical_gap(self):
        assert il.check_selected_camera_capture_clock(self.fields())['severity'] == 'PASS'
        assert il.check_selected_camera_capture_clock({'camera/frame_ids': np.arange(3)})['severity'] == 'SKIP'

    @pytest.mark.parametrize('field,values', [
        ('camera/capture_source_frame_id', [10, 999, 12]),
        ('camera/capture_unity_time', [1., .9, 1.1]),
        ('camera/capture_unity_frame_count', [100, 99, 106]),
        ('camera/capture_unity_time', [1., float('nan'), 1.1])])
    def test_identity_or_epoch_violation_fails(self, field, values):
        fields = self.fields()
        fields[field] = np.asarray(values)
        assert il.check_selected_camera_capture_clock(fields)['severity'] == 'FAIL'

    def test_partial_contract_fails_and_explicit_unknown_is_visible(self):
        fields = self.fields()
        del fields['camera/capture_source_frame_id']
        assert il.check_selected_camera_capture_clock(fields)['severity'] == 'FAIL'
        fields = self.fields()
        fields['camera/capture_clock_valid'][1] = 0
        assert il.check_selected_camera_capture_clock(fields)['severity'] == 'WARN'


def test_initial_response_role_lint_is_registered_and_skips_legacy_recordings(tmp_path):
    from tools.debug_visualizer.backend.invariant_lint import CHECKS,check_response_activation_source
    assert check_response_activation_source in CHECKS
    path=tmp_path/'no-initial-role-child.h5'
    with h5py.File(path,'w') as f:
        f['meta/runtime_config_json']=[json.dumps(dict(behavior=dict(route_intent=dict(response_prediction=dict(mode='off')))))]
        assert check_response_activation_source(f)['severity']=='SKIP'
