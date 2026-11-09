from pathlib import Path
import sys

import json

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "debug_visualizer"))

from backend.diagnostics import analyze_trajectory_vs_steering
from backend.triage_engine import TriageEngine
from backend.layer_health import LayerHealthAnalyzer, CTRL_JERK_ALERT


def _write_command_jerk_recording(path: Path) -> None:
    n = 40
    t = np.arange(n, dtype=np.float64) * 0.1

    # Alternate throttle to create large command-domain jerk spikes.
    throttle = np.zeros(n, dtype=np.float32)
    throttle[1::2] = 1.0
    brake = np.zeros(n, dtype=np.float32)

    with h5py.File(path, "w") as f:
        f.create_dataset("vehicle/timestamp", data=t)
        f.create_dataset("vehicle/speed", data=np.linspace(0.0, 5.0, n, dtype=np.float32))

        # Minimal trajectory/control signals needed by diagnostics path.
        f.create_dataset("trajectory/reference_point_x", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_y", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_heading", data=np.zeros(n, dtype=np.float32))

        f.create_dataset("control/timestamps", data=t)
        f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/heading_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/emergency_stop", data=np.zeros(n, dtype=np.int8))
        f.create_dataset("control/throttle", data=throttle)
        f.create_dataset("control/brake", data=brake)

        # Cap flags stay zero to ensure commanded jerk is not derived from these.
        f.create_dataset("control/longitudinal_jerk_capped", data=np.zeros(n, dtype=np.int8))
        f.create_dataset("control/longitudinal_accel_capped", data=np.zeros(n, dtype=np.int8))


def test_diagnostics_and_triage_use_command_domain_jerk(tmp_path: Path) -> None:
    recording = tmp_path / "commanded_jerk_semantics.h5"
    _write_command_jerk_recording(recording)

    diagnostics = analyze_trajectory_vs_steering(recording)
    comfort = diagnostics.get("comfort", {})

    assert float(comfort.get("commanded_jerk_p95", 0.0)) > CTRL_JERK_ALERT
    assert float(comfort.get("jerk_cap_rate_pct", 0.0)) == 0.0

    triage_metrics = TriageEngine(recording)._extract_aggregate_metrics()
    assert float(triage_metrics.get("commanded_jerk_p95", 0.0)) > CTRL_JERK_ALERT
    assert float(triage_metrics.get("longitudinal_jerk_cap_rate", 0.0)) == 0.0


def test_layer_health_flags_commanded_jerk_spike_without_cap_flags(tmp_path: Path) -> None:
    recording = tmp_path / "layer_health_jerk_signal.h5"
    _write_command_jerk_recording(recording)

    out = LayerHealthAnalyzer(recording).compute()
    frames = out.get("frames", [])

    assert frames
    assert any("jerk_spike" in (fr.get("control_flags") or []) for fr in frames)


def test_layer_health_flags_brake_step_response_without_deducting(tmp_path: Path) -> None:
    """T-ACC-BRAKE-ACTUATOR-SATURATION (2026-11-04): 0.03 brake, throttle off, −4.5 m/s² → `brake_step_response` flag
    (the plant's doing — a flag, not a Control deduction)."""
    recording = tmp_path / "brake_step.h5"
    n = 40
    t = np.arange(n, dtype=np.float64) * 0.05
    throttle = np.zeros(n, dtype=np.float32)
    brake = np.zeros(n, dtype=np.float32); brake[10:20] = 0.03
    speed = np.full(n, 6.0, dtype=np.float32)
    speed[11:21] -= np.cumsum(np.full(10, 0.225, dtype=np.float32))      # −4.5 m/s² while braking
    speed[21:] = speed[20]
    with h5py.File(recording, "w") as f:
        f.create_dataset("vehicle/timestamp", data=t)
        f.create_dataset("vehicle/timestamps", data=t)
        f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("vehicle/speed", data=speed)
        f.create_dataset("trajectory/reference_point_x", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_y", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_heading", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/timestamps", data=t)
        f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/heading_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/emergency_stop", data=np.zeros(n, dtype=np.int8))
        f.create_dataset("control/throttle", data=throttle)
        f.create_dataset("control/brake", data=brake)
        f.create_dataset("control/longitudinal_jerk_capped", data=np.zeros(n, dtype=np.int8))
        f.create_dataset("control/longitudinal_accel_capped", data=np.zeros(n, dtype=np.int8))
    frames = LayerHealthAnalyzer(recording).compute()["frames"]
    flagged = [i for i, fr in enumerate(frames) if "brake_step_response" in (fr.get("control_flags") or [])]
    assert flagged and set(flagged) <= set(range(6, 20)), flagged     # 5-frame windows that overlap the pulse


def test_layer_health_flags_throttle_into_lead_and_triage_reads_the_inner_loop_mismatch(tmp_path: Path) -> None:
    """T-ACC-G2-APPROACH-AUTHORITY-UNMASKED (2026-11-04): throttle while IDM asks ≥ 1 m/s² of braking → `throttle_into_lead`
    flag (no deduction); a recorded inner-loop acceleration at 4.6× the truth → triage metric `accel_tracking_mismatch`."""
    recording = tmp_path / "inner_loop.h5"
    n = 300
    t = np.arange(n, dtype=np.float64) * 0.05
    a = np.zeros(n); a[100:200] = -2.0
    speed = (10.0 + np.cumsum(a) * 0.05).astype(np.float32)
    throttle = np.zeros(n, dtype=np.float32); throttle[10:20] = 0.1
    idm = np.full(n, 0.3, dtype=np.float32); idm[10:20] = -1.5; idm[100:200] = -3.0
    with h5py.File(recording, "w") as f:
        f.create_dataset("vehicle/timestamp", data=t)
        f.create_dataset("vehicle/timestamps", data=t)
        f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("vehicle/speed", data=speed)
        f.create_dataset("vehicle/acc_active", data=np.ones(n, dtype=np.float32))
        f.create_dataset("vehicle/acc_idm_accel_mps2", data=idm)
        f.create_dataset("control/longitudinal_accel_tracking_measured_mps2", data=(np.gradient(speed.astype(float), t) * 4.6).astype(np.float32))
        f.create_dataset("trajectory/reference_point_x", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_y", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_heading", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/timestamps", data=t)
        f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/heading_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/emergency_stop", data=np.zeros(n, dtype=np.int8))
        f.create_dataset("control/throttle", data=throttle)
        f.create_dataset("control/brake", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/longitudinal_jerk_capped", data=np.zeros(n, dtype=np.int8))
        f.create_dataset("control/longitudinal_accel_capped", data=np.zeros(n, dtype=np.int8))
    frames = LayerHealthAnalyzer(recording).compute()["frames"]
    flagged = [i for i, fr in enumerate(frames) if "throttle_into_lead" in (fr.get("control_flags") or [])]
    assert flagged and set(flagged) <= set(range(10, 20)), flagged
    m = TriageEngine(recording)._extract_aggregate_metrics()
    assert m.get("accel_tracking_mismatch") is True, m.get("invariants")
    from backend.triage_engine import PATTERNS
    pat = next(p for p in PATTERNS if p["id"] == "accel_tracking_measurement_mismatch")
    assert pat["check"](m) and pat["severity"] == "measurement"


def test_layer_health_flags_speed_hold_dead_zone_and_triage_reads_the_lint(tmp_path: Path) -> None:
    """T-LONG-ARC-SPEED-SHORTFALL (2026-11-07): planner-owned frame > 0.1 m/s off target with the accel command inside the
    0.05 m/s² deadband → `speed_hold_dead_zone` flag (no deduction); the lint WARN → triage metric `speed_hold_shortfall`."""
    recording = tmp_path / "speed_hold.h5"
    n = 400
    t = np.arange(n, dtype=np.float64) * 0.05
    speed = (5.47 + 0.01 * np.sin(t)).astype(np.float32)
    target = np.full(n, 5.60, dtype=np.float32)
    cmd = np.zeros(n, dtype=np.float32); cmd[300:] = 0.12          # the loop pushes from frame 300 on
    with h5py.File(recording, "w") as f:
        f.create_dataset("vehicle/timestamp", data=t)
        f.create_dataset("vehicle/timestamps", data=t)
        f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("vehicle/speed", data=speed)
        f.create_dataset("vehicle/acc_active", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/target_speed_final", data=target)
        f.create_dataset("control/speed_owner_binding", data=np.array([b"profile"] * n))
        f.create_dataset("control/longitudinal_accel_cmd_raw", data=cmd)
        f.create_dataset("control/curvature_map_abs", data=np.full(n, 0.025, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_x", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_y", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_heading", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/timestamps", data=t)
        f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/heading_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/emergency_stop", data=np.zeros(n, dtype=np.int8))
        f.create_dataset("control/throttle", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/brake", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/longitudinal_jerk_capped", data=np.zeros(n, dtype=np.int8))
        f.create_dataset("control/longitudinal_accel_capped", data=np.zeros(n, dtype=np.int8))
    frames = LayerHealthAnalyzer(recording).compute()["frames"]
    flagged = [i for i, fr in enumerate(frames) if "speed_hold_dead_zone" in (fr.get("control_flags") or [])]
    assert flagged and max(flagged) < 300 and len(flagged) >= 250, (len(flagged), flagged[:3], flagged[-3:])
    m = TriageEngine(recording)._extract_aggregate_metrics()
    assert m.get("speed_hold_shortfall") is True, m.get("invariants")
    from backend.triage_engine import PATTERNS
    pat = next(p for p in PATTERNS if p["id"] == "outer_speed_loop_inactive")
    assert pat["check"](m) and pat["severity"] == "control"


def test_layer_health_flags_posted_limit_unbound_and_triage_reads_the_lint(tmp_path: Path) -> None:
    """T-LONG-POSTED-LIMIT-NOT-IN-TARGET (2026-11-08): target_speed_final 12.0 above the posted 6.706 on a moving planner frame →
    `posted_limit_unbound` flag (no deduction) and NO `speed_hold_dead_zone` (the hold target is min(target, limit) = 6.706 and the
    car is 0.08 under it with the command outside the deadband); the lint WARN → triage metric `posted_limit_unbound`."""
    recording = tmp_path / "posted_limit.h5"
    n = 400
    t = np.arange(n, dtype=np.float64) * 0.05
    speed = (6.63 + 0.01 * np.sin(t)).astype(np.float32)
    with h5py.File(recording, "w") as f:
        f.create_dataset("vehicle/timestamp", data=t)
        f.create_dataset("vehicle/timestamps", data=t)
        f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("vehicle/speed", data=speed)
        f.create_dataset("vehicle/speed_limit", data=np.full(n, 6.706, dtype=np.float32))
        f.create_dataset("vehicle/acc_active", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/target_speed_final", data=np.full(n, 12.0, dtype=np.float32))
        f.create_dataset("control/speed_owner_binding", data=np.array([b"target_limit"] * n))
        f.create_dataset("control/longitudinal_accel_cmd_raw", data=np.full(n, 0.54, dtype=np.float32))
        f.create_dataset("control/curvature_map_abs", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_x", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_y", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_heading", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/timestamps", data=t)
        f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/heading_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/emergency_stop", data=np.zeros(n, dtype=np.int8))
        f.create_dataset("control/throttle", data=np.full(n, 0.45, dtype=np.float32))
        f.create_dataset("control/brake", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/longitudinal_jerk_capped", data=np.zeros(n, dtype=np.int8))
        f.create_dataset("control/longitudinal_accel_capped", data=np.zeros(n, dtype=np.int8))
        snap = {"trajectory": {"velocity_profiler": {"posted_limit_ceiling": True}}}
        ds = f.require_group("meta").create_dataset("runtime_config_json", (1,), dtype=h5py.special_dtype(vlen=str))
        ds[0] = json.dumps(snap)
    frames = LayerHealthAnalyzer(recording).compute()["frames"]
    flagged = [i for i, fr in enumerate(frames) if "posted_limit_unbound" in (fr.get("control_flags") or [])]
    assert len(flagged) >= 390, len(flagged)
    assert not [i for i, fr in enumerate(frames) if "speed_hold_dead_zone" in (fr.get("control_flags") or [])]
    m = TriageEngine(recording)._extract_aggregate_metrics()
    assert m.get("posted_limit_unbound") is True, m.get("invariants")
    from backend.triage_engine import PATTERNS
    pat = next(p for p in PATTERNS if p["id"] == "posted_limit_not_in_owner_chain")
    assert pat["check"](m) and pat["severity"] == "control"


def test_layer_health_flags_the_throttle_band_and_the_clamp_and_triage_reads_the_lint(tmp_path: Path) -> None:
    """T-UNITY-SPEED-PREVENTION-BAND (2026-11-08): throttle_effective 0.15 × command above 0.90 of the posted limit →
    `throttle_attenuated_near_limit` flag; `speed_clamp_active` → its own flag; the lint WARN → triage metric `throttle_band_legacy`."""
    recording = tmp_path / "band.h5"
    n = 400; t = np.arange(n, dtype=np.float64) * 0.05; limit = 6.706
    speed = (0.975 * limit + 0.005 * np.sin(t)).astype(np.float32)
    clamp = np.zeros(n, dtype=np.int8); clamp[380:] = 1
    with h5py.File(recording, "w") as f:
        f.create_dataset("vehicle/timestamp", data=t); f.create_dataset("vehicle/timestamps", data=t); f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("vehicle/speed", data=speed)
        f.create_dataset("vehicle/speed_limit", data=np.full(n, limit, dtype=np.float32))
        f.create_dataset("vehicle/acc_active", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("vehicle/throttle_effective", data=np.full(n, 0.04 * 0.15, dtype=np.float32))
        f.create_dataset("vehicle/speed_clamp_active", data=clamp)
        f.create_dataset("vehicle/speed_clamp_cut_mps", data=np.where(clamp > 0, 0.3, 0.0).astype(np.float32))
        f.create_dataset("control/target_speed_final", data=np.full(n, limit, dtype=np.float32))
        f.create_dataset("control/speed_owner_binding", data=np.array([b"posted_limit"] * n))
        f.create_dataset("control/longitudinal_accel_cmd_raw", data=np.full(n, 0.05, dtype=np.float32))
        f.create_dataset("control/curvature_map_abs", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_x", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_y", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_heading", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/timestamps", data=t)
        f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/heading_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/emergency_stop", data=np.zeros(n, dtype=np.int8))
        f.create_dataset("control/throttle", data=np.full(n, 0.04, dtype=np.float32))
        f.create_dataset("control/brake", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/longitudinal_jerk_capped", data=np.zeros(n, dtype=np.int8))
        f.create_dataset("control/longitudinal_accel_capped", data=np.zeros(n, dtype=np.int8))
        snap = {"trajectory": {"velocity_profiler": {"posted_limit_ceiling": True}}}
        ds = f.require_group("meta").create_dataset("runtime_config_json", (1,), dtype=h5py.special_dtype(vlen=str)); ds[0] = json.dumps(snap)
    frames = LayerHealthAnalyzer(recording).compute()["frames"]
    att = [i for i, fr in enumerate(frames) if "throttle_attenuated_near_limit" in (fr.get("control_flags") or [])]
    cl = [i for i, fr in enumerate(frames) if "speed_clamp_active" in (fr.get("control_flags") or [])]
    assert len(att) >= 390 and cl and min(cl) >= 380, (len(att), cl[:3])
    m = TriageEngine(recording)._extract_aggregate_metrics()
    assert m.get("throttle_band_legacy") is True, m.get("invariants")
    from backend.triage_engine import PATTERNS
    pat = next(p for p in PATTERNS if p["id"] == "unity_speed_prevention_band")
    assert pat["check"](m) and pat["severity"] == "comfort"


def test_layer_health_flags_the_tyre_limit_cycle_and_triage_reads_the_lint(tmp_path: Path) -> None:
    """T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS (2026-11-08): forward slip ±0.45 at steady pedals → `tyre_limit_cycle` flag; the lint WARN →
    triage metric `tyre_limit_cycle` → pattern `wheelcollider_substep_instability` (comfort, the plant)."""
    recording = tmp_path / "tyre.h5"
    n = 400; t = np.arange(n, dtype=np.float64) * 0.035
    with h5py.File(recording, "w") as f:
        f.create_dataset("vehicle/timestamp", data=t); f.create_dataset("vehicle/timestamps", data=t); f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("vehicle/speed", data=(6.4 + 0.1 * np.where(np.arange(n) % 2 == 0, 1.0, -1.0)).astype(np.float32))
        sl = (0.45 * np.where(np.arange(n) % 2 == 0, 1.0, -1.0))[:, None] * np.ones((n, 4))
        f.create_dataset("vehicle/wheel_forward_slip", data=sl.astype(np.float32))
        f.create_dataset("vehicle/acc_active", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/target_speed_final", data=np.full(n, 6.4, dtype=np.float32))
        f.create_dataset("control/speed_owner_binding", data=np.array([b"profile"] * n))
        f.create_dataset("control/longitudinal_accel_cmd_raw", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/curvature_map_abs", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_x", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_y", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_heading", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/timestamps", data=t)
        f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/heading_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/emergency_stop", data=np.zeros(n, dtype=np.int8))
        f.create_dataset("control/throttle", data=np.full(n, 0.04, dtype=np.float32))
        f.create_dataset("control/brake", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/longitudinal_jerk_capped", data=np.zeros(n, dtype=np.int8))
        f.create_dataset("control/longitudinal_accel_capped", data=np.zeros(n, dtype=np.int8))
    frames = LayerHealthAnalyzer(recording).compute()["frames"]
    flagged = [i for i, fr in enumerate(frames) if "tyre_limit_cycle" in (fr.get("control_flags") or [])]
    assert len(flagged) >= 390, len(flagged)
    m = TriageEngine(recording)._extract_aggregate_metrics()
    assert m.get("tyre_limit_cycle") is True, m.get("invariants")
    from backend.triage_engine import PATTERNS
    pat = next(p for p in PATTERNS if p["id"] == "wheelcollider_substep_instability")
    assert pat["check"](m) and pat["severity"] == "comfort"


def test_layer_health_flags_outside_target_lane_and_triage_reads_the_lane_summary(tmp_path: Path) -> None:
    """LaneCompliance (T-CAP-MULTILANE-HIGHWAY Phase 0, 2026-11-08): `outside_target_lane` on the excursion frames; the triage metric
    `lane_compliance_breach` from the lane summary → pattern `lane_compliance_breach` (safety)."""
    recording = tmp_path / "lane_health.h5"
    n = 1000; t = np.arange(n, dtype=np.float64) * 0.035
    ct = np.zeros(n); ct[600:620] = 1.3
    with h5py.File(recording, "w") as f:
        f.create_dataset("vehicle/timestamp", data=t); f.create_dataset("vehicle/timestamps", data=t); f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("vehicle/speed", data=np.full(n, 10.0, dtype=np.float32))
        f.create_dataset("vehicle/acc_active", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("ground_truth/selected_lane_index", data=np.ones(n, dtype=np.int32))
        f.create_dataset("ground_truth/ego_lane_index", data=np.ones(n, dtype=np.int32))
        f.create_dataset("ground_truth/selected_lane_center_offset_road_frame", data=np.full(n, 1.8, dtype=np.float32))
        f.create_dataset("ground_truth/ego_lane_center_offset_road_frame", data=np.full(n, 1.8, dtype=np.float32))
        f.create_dataset("ground_truth/selected_lane_cross_track_road_frame_at_car", data=ct.astype(np.float32))
        f.create_dataset("ground_truth/left_lane_line_x", data=np.full(n, -1.8, dtype=np.float32))
        f.create_dataset("ground_truth/right_lane_line_x", data=np.full(n, 1.8, dtype=np.float32))
        f.create_dataset("control/target_lane_index", data=np.ones(n, dtype=np.int32))
        f.create_dataset("control/target_speed_final", data=np.full(n, 10.0, dtype=np.float32))
        f.create_dataset("control/speed_owner_binding", data=np.array([b"profile"] * n))
        f.create_dataset("control/longitudinal_accel_cmd_raw", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/curvature_map_abs", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_x", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_y", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("trajectory/reference_point_heading", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/timestamps", data=t)
        f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/heading_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/emergency_stop", data=np.zeros(n, dtype=np.int8))
        f.create_dataset("control/throttle", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/brake", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/longitudinal_jerk_capped", data=np.zeros(n, dtype=np.int8))
        f.create_dataset("control/longitudinal_accel_capped", data=np.zeros(n, dtype=np.int8))
    frames = LayerHealthAnalyzer(recording).compute()["frames"]
    flagged = [i for i, fr in enumerate(frames) if "outside_target_lane" in (fr.get("control_flags") or [])]
    assert flagged and min(flagged) >= 600 and max(flagged) <= 619 and len(flagged) >= 18, (len(flagged), flagged[:3])
    m = TriageEngine(recording)._extract_aggregate_metrics()
    assert m.get("lane_compliance_breach") is True, m.get("lane_compliance")
    from backend.triage_engine import PATTERNS
    pat = next(p for p in PATTERNS if p["id"] == "lane_compliance_breach")
    assert pat["check"](m) and pat["severity"] == "safety"
