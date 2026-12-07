"""
Triage engine for PhilViz Phase 5.

Matches failure patterns against a library of known issue signatures,
computes per-layer attribution, and generates an ordered action checklist.

Pattern library: maps (signal conditions) → (code pointer, config lever, fix hint).
"""

from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import h5py
import yaml

from backend.layer_health import (
    CTRL_JERK_GATE, CTRL_JERK_ALERT,
    OSCILLATION_AMPLITUDE_GROWTH_THRESHOLD_MPS,
    LOOKAHEAD_CONCERN_M, BENIGN_STALE_REASONS,
    TIRE_EKF_INNOVATION_DIVERGENCE,
    TIRE_SLIP_ANGLE_SATURATION_RAD,
)

# PhilViz follows the scorer's frame/clock switches (T-PHILVIZ-FRAME-PARITY, 2026-11-03). The module is imported
# three ways across the tree (package-relative, `backend.*`, bare module from server.py's sys.path), hence the fallbacks.
try:
    from .scoring_frames import resolve as resolve_scoring_frames, labels as scoring_frame_labels, left_boundary_cross_mask, oscillation_growth as scored_oscillation_growth, oscillation_growth_frame_mask  # noqa: E402
except ImportError:
    try:
        from backend.scoring_frames import resolve as resolve_scoring_frames, labels as scoring_frame_labels, left_boundary_cross_mask, oscillation_growth as scored_oscillation_growth, oscillation_growth_frame_mask  # noqa: E402
    except ImportError:
        from scoring_frames import resolve as resolve_scoring_frames, labels as scoring_frame_labels, left_boundary_cross_mask, oscillation_growth as scored_oscillation_growth, oscillation_growth_frame_mask  # noqa: E402
try:
    from .invariant_lint import lint as lint_invariants, summary_counts as invariant_summary_counts  # noqa: E402
except ImportError:
    try:
        from backend.invariant_lint import lint as lint_invariants, summary_counts as invariant_summary_counts  # noqa: E402
    except ImportError:
        from invariant_lint import lint as lint_invariants, summary_counts as invariant_summary_counts  # noqa: E402


def _load_longitudinal_limits() -> tuple[float, float]:
    """Load longitudinal limits from config for command-domain jerk computation."""
    config_path = Path(__file__).resolve().parents[3] / "config" / "av_stack_config.yaml"
    max_accel = 2.5
    max_decel = 3.0
    if not config_path.exists():
        return max_accel, max_decel
    try:
        with config_path.open("r") as f:
            cfg = yaml.safe_load(f) or {}
        long_cfg = ((cfg.get("control") or {}).get("longitudinal") or {})
        max_accel = float(long_cfg.get("max_accel", max_accel))
        max_decel = float(long_cfg.get("max_decel", max_decel))
    except Exception:
        pass
    return max_accel, max_decel


def _compute_commanded_jerk_p95(
    throttle: np.ndarray | None,
    brake: np.ndarray | None,
    timestamps: np.ndarray | None,
    max_accel: float,
    max_decel: float,
) -> float:
    if throttle is None or brake is None:
        return 0.0
    t_arr = np.asarray(throttle, dtype=float).reshape(-1)
    b_arr = np.asarray(brake, dtype=float).reshape(-1)
    n = min(t_arr.size, b_arr.size)
    if timestamps is not None:
        ts_arr = np.asarray(timestamps, dtype=float).reshape(-1)
        n = min(n, ts_arr.size)
    if n <= 1:
        return 0.0
    t_arr = t_arr[:n]
    b_arr = b_arr[:n]
    if timestamps is not None:
        ts_arr = np.asarray(timestamps, dtype=float).reshape(-1)[:n]
    else:
        ts_arr = np.arange(n, dtype=float) * (1.0 / 30.0)
    dt = np.diff(ts_arr)
    finite_positive = dt[np.isfinite(dt) & (dt > 1e-6)]
    fallback_dt = float(np.median(finite_positive)) if finite_positive.size > 0 else (1.0 / 30.0)
    dt = np.where(dt > 1e-6, dt, fallback_dt)
    net_accel = (t_arr * float(max_accel)) - (b_arr * float(max_decel))
    cmd_jerk = np.divide(
        np.diff(net_accel),
        dt,
        out=np.zeros_like(dt, dtype=float),
        where=dt > 1e-6,
    )
    if cmd_jerk.size == 0:
        return 0.0
    return float(np.percentile(np.abs(cmd_jerk), 95))


# ── Pattern Library ───────────────────────────────────────────────────────────
# severity: "safety" > "instability" > "comfort"
PATTERNS = [
    # Measurement contracts — read FIRST. A broken recording convention (sign / frame / clock / gain / zero-fill) makes
    # every pattern below it suspect; ten of the 22 fixes logged 2026-09-23..10-18 were this class and none fired a detector.
    {
        "id": "measurement_contract_violation",
        "name": "Recording violates a measurement contract (sign / frame / clock / steer gain / field health)",
        "severity": "measurement",
        "code_pointer": "tools/debug_visualizer/backend/invariant_lint.py (CLI: tools/analyze/lint_recording_invariants.py)",
        "config_lever": "none - fix the writer named in the finding (recorder / Unity / orchestrator), never the consumer",
        "fix_hint": "Open /api/recording/<f>/invariants: each FAIL names the two fields that disagree and the improvement-log precedent. Do not quote a lateral RMSE, jerk or sign-dependent metric from this recording until the named field is trusted (feedback_verify_metric_frame_before_tuning).",
        "check": lambda m: m.get("invariant_fail_count", 0) > 0,
    },
    {
        "id": "safety_ool_event",
        "name": "Out-of-lane event",
        "severity": "safety",
        "code_pointer": "av_stack.py:check_safety_limits() (~line 4100)",
        "config_lever": "safety.emergency_stop_error",
        "fix_hint": "Review lateral tracking quality. If consistent OOL on curves: reduce target speed or increase lookahead.",
        "check": lambda m: m.get("out_of_lane_events", 0) >= 1,
    },
    {
        "id": "perc_stale_cascade",
        "name": "Perception stale cascade",
        "severity": "instability",
        "code_pointer": "av_stack.py:apply_lane_ema_gating() (~line 2341)",
        "config_lever": "perception.low_visibility_fallback_max_consecutive_frames",
        "fix_hint": "Reduce stale TTL from 8 → 5 frames. Or raise model_fallback_confidence_hard_threshold.",
        "check": lambda m: m.get("stale_rate", 0) > 0.15 and m.get("lateral_p95", 0) > 0.3,
    },
    {
        "id": "perc_low_confidence",
        "name": "Persistent low detection confidence",
        "severity": "instability",
        "code_pointer": "perception/inference.py:detect() — confidence scoring",
        "config_lever": "perception.model_fallback_confidence_hard_threshold",
        "fix_hint": "Check camera exposure / track lighting. If systematic: retrain segmentation model.",
        "check": lambda m: m.get("mean_perception_confidence", 1.0) < 0.4,
    },
    {
        "id": "perc_single_lane_only",
        "name": "Single-lane detection only (>30% frames)",
        "severity": "instability",
        "code_pointer": "av_stack.py:blend_lane_pair_with_previous() (~line 2500)",
        "config_lever": "perception.lane_center_gate_m",
        "fix_hint": "Reduce lane_center_gate_m (0.3 → 0.2) to allow wider lane center updates.",
        "check": lambda m: m.get("single_lane_rate", 0) > 0.30,
    },
    {
        "id": "perc_blind_no_detection",
        "name": "Perception blind (no lane detection >5% frames)",
        "severity": "safety",
        "code_pointer": "av_stack/orchestrator.py:_pf_score_perception_health()",
        "config_lever": "N/A — seg model or CV fallback must detect lanes",
        "fix_hint": "Segmentation model returned zero masks. Check model checkpoint, camera exposure, or retrain on scenario imagery.",
        "check": lambda m: m.get("blind_perception_rate", 0) > 0.05,
    },
    {
        "id": "traj_ref_rate_clamped",
        "name": "Trajectory jitter (ref rate clamp active >20% frames)",
        "severity": "instability",
        "code_pointer": "trajectory/inference.py:compute_reference_point() (~line 445)",
        "config_lever": "trajectory.ref_x_rate_limit",
        "fix_hint": "Increase ref_x_rate_limit (0.22 → 0.30) to reduce clamp frequency.",
        "check": lambda m: m.get("ref_rate_clamp_rate", 0) > 0.20,
    },
    {
        "id": "traj_overcorrection",
        "name": "Trajectory overcorrection (clamp + high lateral error)",
        "severity": "instability",
        "code_pointer": "trajectory/inference.py:compute_curve_feedforward() (~line 510)",
        "config_lever": "trajectory.curve_feedforward_gain",
        "fix_hint": "Reduce curve_feedforward_gain. Clamping + high error together suggest feedforward is overcorrecting.",
        "check": lambda m: m.get("ref_rate_clamp_rate", 0) > 0.15 and m.get("lateral_p95", 0) > 0.3,
    },
    {
        "id": "traj_short_lookahead",
        "name": "Lookahead too short for current speed",
        "severity": "comfort",
        "code_pointer": "trajectory/inference.py:get_lookahead_distance() (~line 380)",
        "config_lever": "trajectory.reference_lookahead_speed_table",
        "fix_hint": "Add/raise speed table entry for current target speed. Short lookahead at speed causes oscillation.",
        "check": lambda m: m.get("short_lookahead_rate", 0) > 0.05,
    },
    {
        "id": "ctrl_jerk_spike",
        "name": f"Longitudinal jerk spikes (P95 > {CTRL_JERK_ALERT} m/s³)",
        "severity": "comfort",
        "code_pointer": "control/pid_controller.py:apply_jerk_limit() (~line 1800)",
        "config_lever": "control.longitudinal.jerk_cooldown_frames",
        "fix_hint": f"Jerk P95 exceeds {CTRL_JERK_ALERT} m/s³ (75% of {CTRL_JERK_GATE} m/s³ comfort gate). Increase jerk_cooldown_frames (8 → 12) or reduce max_jerk_max (4.0 → 3.0).",
        "check": lambda m: m.get("commanded_jerk_p95", 0) > CTRL_JERK_ALERT,
    },
    {
        "id": "brake_actuator_saturation",
        "name": "Brake actuator step response — small brake inputs deliver the friction limit (plant, not controller)",
        "severity": "comfort",
        "code_pointer": "unity/AVSimulation/Assets/Scripts/CarController.cs ApplyPhysicsControls() — brakeAsDecelRequest (2026-11-04); lint: invariant_lint.check_brake_gain_by_speed",
        "config_lever": "none in Python — the plant contract is decel = 5·brake (CarController.brakeDecelMax); brakeAsDecelRequest=false is the legacy wheel-torque path",
        "fix_hint": "Brake inputs ≤ 0.05 below 9 m/s delivered ≤ −2 m/s² (WheelCollider lock). Do NOT tune overspeed_brake_*/deadband/jerk limits around it; "
                    "run tools/analyze/brake_actuator_map.py on this recording, then confirm the player carries the deceleration-request brake "
                    "(vehicle/brake_accel_applied_mps2 non-zero while braking). T-ACC-BRAKE-ACTUATOR-SATURATION.",
        "check": lambda m: bool(m.get("brake_actuator_step", False)),
    },
    {
        "id": "accel_tracking_measurement_mismatch",
        "name": "Accel-tracking inner loop reads a mis-scaled acceleration (≈ 4.6× — the 2026-02-10 cross-filter formula)",
        "severity": "measurement",
        "code_pointer": "control/pid_controller.py LongitudinalController.compute_control — measured_accel_for_pid; lint: invariant_lint.check_accel_tracking_measurement",
        "config_lever": "control.longitudinal.accel_tracking_measured_accel_source: same_filter (cross_filter_legacy = the defect); control.longitudinal.measured_jerk_cap_enabled",
        "fix_hint": "The PID compares reference_accel against (0.3-EMA speed now − 0.8-EMA speed last frame)/dt = a·(lag_slow + 1 − lag_fast) ≈ 4.6·a, "
                    "so it pushes back against its own braking and throttles toward a decelerating lead (delivered ≈ 45 % of any reference; "
                    "G2 TTC 1.57). Do NOT retune accel_pid_*, max_decel or idm_comfortable_decel; set the measurement source and re-run "
                    "acc_pipeline_analysis card 7. T-ACC-G2-APPROACH-AUTHORITY-UNMASKED.",
        "check": lambda m: bool(m.get("accel_tracking_mismatch", False)),
    },
    {
        "id": "outer_speed_loop_inactive",
        "name": "Outer speed loop has no authority — the car parks off the planner's target on steady frames",
        "severity": "control",
        "code_pointer": "control/pid_controller.py LongitudinalController.compute_control — speed_loop_mode (closed_pi); trajectory/speed_planner.py never re-closes on the car; lint: invariant_lint.check_speed_hold_authority",
        "config_lever": "control.longitudinal.speed_loop_mode: closed_pi (legacy_bias = the 0.12 × 0.35 bias under the 0.05 deadband); tau/ki/limits speed_loop_*",
        "fix_hint": "Planner-owned steady frames sit > 0.1 m/s off target_speed_final with |accel_cmd_raw| < 0.05: the planner's virtual speed reached "
                    "the target (reference_accel 0) and the speed-error bias cannot clear the deadband until the error is 1.2 m/s. Do NOT retune "
                    "speed_error_gain_*, the deadband or the profile; set speed_loop_mode closed_pi and re-read analyze_drive_overall §28b 'Speed hold'. "
                    "On s_loop the profile's 5.60 m/s equals 0.70 × the limit, so SpeedCompliance flips on this error. T-LONG-ARC-SPEED-SHORTFALL.",
        "check": lambda m: bool(m.get("speed_hold_shortfall", False)),
    },
    {
        "id": "posted_limit_not_in_owner_chain",
        "name": "Posted speed limit is not in the owner chain — Unity's clamp holds the car while the stack commands the config target",
        "severity": "control",
        "code_pointer": "trajectory/velocity_profiler.py build_profile Pass 1b (v_lim(s) from posted_limits_from_track_config); av_stack/orchestrator.py _pf_run_speed_governor posted-limit backstop; lint: invariant_lint.check_posted_limit_in_target",
        "config_lever": "trajectory.velocity_profiler.posted_limit_ceiling: true (false = legacy: the governor's track_speed_limit argument is the config target)",
        "fix_hint": "target_speed_final sits above vehicle/speed_limit on moving planner-owned frames: the profile's only ceiling was the config "
                    "target, so the car reaches the posted limit on Unity's CarController velocity clamp with the outer speed loop saturated and the "
                    "throttle pinned at straight_throttle_cap. Do NOT touch the throttle cap, the outer-loop limits or Unity's clamp; enable the "
                    "posted-limit ceiling and re-read analyze_drive_overall §28b 'Posted limit'. If the owner is posted_limit_backstop instead, the "
                    "track YAML and Unity disagree on a segment's speed_limit_mph. T-LONG-POSTED-LIMIT-NOT-IN-TARGET.",
        "check": lambda m: bool(m.get("posted_limit_unbound", False)),
    },
    {
        "id": "unity_speed_prevention_band",
        "name": "Unity speed-prevention band attenuates the throttle near the posted limit (plant, not controller)",
        "severity": "comfort",
        "code_pointer": "unity/AVSimulation/Assets/Scripts/CarController.cs FixedUpdate — speedPreventionBandEnabled (false since 2026-11-08); lint: invariant_lint.check_throttle_band",
        "config_lever": "none in Python — the plant contract is: the wheels get the commanded throttle (slew only) up to the hard velocity clamp; speedPreventionBandEnabled=true is the legacy ×0.15 / cut band",
        "fix_hint": "vehicle/throttle_effective is < 0.5 × control/throttle above 0.90 of the posted limit: the player carries the legacy band and holds a "
                    "limit-bound car at ≈ 0.975 of the limit whatever the stack commands (the outer loop's integral winds to its clip). Do NOT touch "
                    "straight_throttle_cap or the outer-loop limits; rebuild the player with the band off and re-read analyze_drive_overall §28b "
                    "'Plant near limit'. A hard clamp firing on > 1 % of frames is the odometer/station offset or an unbound limit. T-UNITY-SPEED-PREVENTION-BAND.",
        "check": lambda m: bool(m.get("throttle_band_legacy", False)),
    },
    {
        "id": "wheelcollider_substep_instability",
        "name": "Tyre limit cycle — WheelCollider forward slip hunts in a speed band (plant, not controller)",
        "severity": "comfort",
        "code_pointer": "unity/AVSimulation/Assets/Scripts/CarController.cs wheelSubsteps* → WheelCollider.ConfigureVehicleSubsteps (2026-11-08); lint: invariant_lint.check_wheel_slip_band",
        "config_lever": "none in Python — the plant contract is a steadily rolling tyre (|forward slip| < 0.1 at steady pedals); vehicle/tyre_substeps 0 = legacy single-step player",
        "fix_hint": "|forward slip| median 0.4–0.5 in a 1 m/s speed bin with the sign flipping every frame: the wheel spins up and locks down "
                    "against the body once per 33 ms physics step. The stack reads it as ±2 m/s² of acceleration and the inner loop brakes on "
                    "30 % of frames. Do NOT touch accel_pid_*, the deadband, the EMAs or the outer loop; rebuild the player with wheel "
                    "sub-steps and re-read analyze_drive_overall §28b 'Tyre'. s_loop's SpeedCompliance ceiling and hairpin's 0.975 hold were this. "
                    "T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS.",
        "check": lambda m: bool(m.get("tyre_limit_cycle", False)),
    },
    {
        "id": "lane_compliance_breach",
        "name": "LaneCompliance — the car left its target lane without intent, or a lane change did not complete",
        "severity": "safety",
        "code_pointer": "tools/lane_compliance.py compute_lane_compliance (target = control/target_lane_index, else the ego lane); the behaviour layer (T-CAP-MULTILANE-HIGHWAY Phase 3) will own the target",
        "config_lever": "none yet — Phase 0 defines the layer; the lane-change behaviour (behavior.lane_change.*) arrives in Phase 3",
        "fix_hint": "An unintended crossing on a recording without a target-lane field is a lateral tracking excursion (see the Trajectory / Safety layers); "
                    "once control/target_lane_index exists it is a lane-keeping breach, and a failed / aborted change is the behaviour layer's. "
                    "Read analyze_drive_overall §29 'LANE COMPLIANCE'. T-CAP-MULTILANE-HIGHWAY.",
        "check": lambda m: bool(m.get("lane_compliance_breach", False)),
    },
    {
        "id": "lane_reference_identity_broken",
        "name": "LaneModel reference ≠ Unity selected-lane cross-track (target == selected)",
        "severity": "safety",
        "code_pointer": "av_stack/lane_model.py LaneModel.cross_track_to · av_stack/orchestrator.py _lane_reference_cross_track (both writers)",
        "config_lever": "trajectory.lane_reference_source unity_selected (kill-switch) while the WRITER is fixed — never a controller gain",
        "fix_hint": "The controller was steered to a reference that is not the selected lane's centre although the target lane IS the selected lane "
                    "(lane_reference_max_abs_diff_m). The same Unity state produces both numbers; a difference is a lane-index / sign / lane-width "
                    "defect in the LaneModel or the GT lane fields (lint lane_reference_identity). T-CAP-MULTILANE-HIGHWAY Phase 2.",
        "check": lambda m: str(m.get("lane_reference_identity", "")) == "mismatch",
    },
    {
        "id": "lane_change_incentive_without_safety",
        "name": "Lane change committed against MOBIL's own rules (incentive / safety / permission / budget / regime)",
        "severity": "safety",
        "code_pointer": "behavior/lane_change.py LaneChangePlanner.step · mobil_terms · change_duration_s",
        "config_lever": "behavior.lane_change.enabled false (kill-switch) while the behaviour is fixed — never a controller gain, never the scorer",
        "fix_hint": "A `committed` frame whose recorded incentive ≤ Δa_th, whose safety margin < 0, on a road with lane_change_permitted 0, with a path "
                    "duration above max_duration_s, or from a non-LMPC regime (lint lane_change_decision_contract). Read analyze §29 'Lane change'. "
                    "T-CAP-MULTILANE-HIGHWAY Phase 3.",
        "check": lambda m: int(m.get("lane_change_n_violations", 0) or 0) > 0,
    },
    {
        "id": "lane_change_prediction_bias",
        "name": "Lane change the in-time guard predicted to fit was not in lane in time",
        "severity": "control",
        "code_pointer": "behavior/lane_change.py predict_in_lane_time_s · LaneChangePlanner._in_lane_time_s · LeadAccelerationEstimator",
        "config_lever": "behavior.lane_change.in_time_margin_s — an IDENTIFIED model margin: re-identify as max(actual − predicted) over runs in both cadence "
                        "regimes; behavior.lane_change.in_time_prediction commit_speed = the legacy rule (kill-switch). Never the scorer's bar.",
        "fix_hint": "The guard's forward prediction (the car driven by the IDM behind the lead it is leaving, that lead extrapolated at its filtered deceleration) "
                    "under-read the in-lane time by more than the margin. Read analyze §29 'in-time prediction MISSED' for predicted vs actual; a lead that braked "
                    "harder than its extrapolation, a stale leader table or a car slower than the harness are the candidates. T-LC-IN-TIME-BRAKING-LEAD.",
        "check": lambda m: int(m.get("lane_change_prediction_misses", 0) or 0) > 0,
    },
    {
        "id": "map_odometer_leads_gt",
        "name": "Map odometer station off the ground truth at a κ step — the integrator summed the car's path length, not the centreline's",
        "severity": "measurement",
        "code_pointer": "av_stack/orchestrator.py _update_track_odometer (map_odometer_lane_offset_correction) · lint map_odometer_vs_gt",
        "config_lever": "trajectory.map_odometer_lane_offset_correction: true (ds/(1 + κ·e)); false = the legacy car-path-length odometer",
        "fix_hint": "A car e metres right of the centreline travels (1 + κ·e) per centreline metre: at e = +1.8 m hill's left R100 arcs put the station +2.6 / +2.8 / +5.2 m "
                    "ahead of the GT, right arcs behind. Every map lookup (LMPC FF and κ(s) horizon, brake / posted-limit / hand-off stations, the course lead's κ̄) "
                    "then reads the map that far off. T-MAP-ODOMETER-LEADS-GT (2026-11-13).",
        "check": lambda m: (m.get("map_odometer_max_abs_offset_m") or 0.0) > 1.0 if m.get("map_odometer_max_abs_offset_m") == m.get("map_odometer_max_abs_offset_m") else False,
    },
    {
        "id": "lmpc_heading_lead_fights_preview",
        "name": "course_yaw_lead opposes the QP's pre-steer before an arc — the lead's reference curvature is read at the car, not T ahead",
        "severity": "control",
        "code_pointer": "av_stack/orchestrator.py _lmpc_heading_error_rad (course_yaw_lead branch, mpc_heading_lead_reference) · lint lmpc_heading_lead",
        "config_lever": "trajectory.mpc.mpc_heading_lead_reference: path_extrapolated (κ̄ over the next v·T; at_car = the 11-13 14:00 gate's form)",
        "fix_hint": "The lead T(v)·LP(ψ̇) extrapolates the heading error T ahead, so its reference must be the path T ahead: ψ̇ = r − v·κ̄. With κ_at_car the QP's "
                    "preview-driven pre-steer (r rising 0.7 s before the κ step) reads as a heading-error rate of −1.5…−2.9° and the QP fights it: hill C1 0.065 → "
                    "0.25–0.30 m, lane-change path error 2×. T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING stage 1c (2026-11-13).",
        "check": lambda m: int(m.get("lmpc_heading_lead_worst_entry_conflict_frames", 0) or 0) > 5,
    },
    {
        "id": "gt_curvature_grade_artefact",
        "name": "GT path curvature reads a grade ramp as curvature (3-D formula) — every κ-scheduled term inherits it",
        "severity": "measurement",
        "code_pointer": "unity/AVSimulation/Assets/Scripts/GroundTruthReporter.cs GetPathCurvature (pathCurvatureHorizontalProjection) · lint gt_curvature_vs_map",
        "config_lever": "none in YAML — rebuild the Unity player (the plan-view formula, 2026-11-13); the arm is vehicle/path_curvature_horizontal_projection",
        "fix_hint": "On hill_highway's 5 m grade transitions the legacy formula read −0.0177 (an R56 right-hander, negative on the climb and the descent) while the map "
                    "reads 0; the steady-sideslip model scheduled +1.5–1.7° of false heading state on it (a +0.03 right steer, 0.12 m pre-arc drift before every R100). "
                    "A plan-view player that still shows a grade window has regressed. T-GT-PATH-CURVATURE-GRADE-ARTEFACT.",
        "check": lambda m: int(m.get("gt_curvature_artefact_windows", 0) or 0) > 0,
    },
    {
        "id": "lane_traffic_table_vs_radar",
        "name": "The planner's ground-truth lane-traffic table and the ACC's forward radar disagree about the accepted lead",
        "severity": "measurement",
        "code_pointer": "unity/AVSimulation/Assets/Scripts/AVBridge.cs PopulateLaneTrafficTable / SelectForwardRadarCandidate · behavior/lane_change.py LaneTraffic.from_gt_lane_table · lint lane_traffic_vs_radar",
        "config_lever": "behavior.lane_change.traffic_source (gt_lane_table | radar_candidate) — a writer defect, not a planner knob",
        "fix_hint": "Both read the same actors; a gap diff > 2 m or speed diff > 1 m/s on > 5 % of accepted-lead frames is a lane-index, range-offset or arc-wrap defect in one writer. T-CAP-MULTILANE-HIGHWAY Phase 4 (2026-11-14).",
        "check": lambda m: (m.get("lane_traffic_radar_bad_frac") or 0.0) > 0.05 if m.get("lane_traffic_radar_bad_frac") == m.get("lane_traffic_radar_bad_frac") else False,
    },
    {
        "id": "lane_change_reserve_under_identified",
        "name": "Lane change: the car's lateral accel exceeded the budget the path was sized for, or the tracking overhead exceeds the planner's reserve",
        "severity": "comfort",
        "code_pointer": "behavior/lane_change.py design_accel (tracking_overhead_ratio) · tools/lane_change_analysis.py tracking_overhead · lint lane_change_decision_contract",
        "config_lever": "behavior.lane_change.tracking_overhead_ratio — an IDENTIFIED constant: re-identify on ≥ 5 L2 runs per cadence regime after any lateral-loop change (max of the worse regime, rounded up to 0.05)",
        "fix_hint": "The path is designed for a_rem / (1 + ρ) so the CAR meets a_rem; ρ was 0.47 on the body-heading loop (its slip transient through K_ψ) and ≈ 0.3 on the course lead "
                    "(2026-11-13). car p95 > a_rem = the reserve failed; ρ_measured > ρ_planner + 0.10 = under-reserved. Never tune ρ to a score. T-LANE-CHANGE-OVERHEAD-REIDENTIFY.",
        "check": lambda m: str(m.get("lane_change_overhead_status", "")) in ("over_budget", "under_reserved"),
    },
    {
        "id": "lane_change_abort_decision_contract",
        "name": "Lane change: an abort decision contradicts the reachable set (aborted when the body could not stay in lane, or committed past when it could)",
        "severity": "comfort",
        "code_pointer": "behavior/lane_change.py abort_reachable · LaneChangePlanner.step (unsafe changing frame) · av_stack/lane_change_reference.arrest_then_return",
        "config_lever": "behavior.lane_change.abort_decision (reachable_set | progress) · abort_lateral_accel_budget_mps2 (the evasive arrest allowance = the scored comfort limit) — never abort_progress_max as a tuning knob",
        "fix_hint": "The abort is a reachability decision: the two-phase return (arrest at the evasive budget, return at the planned budget) must keep the body on the origin "
                    "side of the divider (control/lane_change_abort_clearance_m ≥ 0). At 1.5 m/s² that holds up to progress ≈ 0.27 on the 12.6 m/s L3 path. A violation is a "
                    "behaviour-layer defect (the recorded clearance and the decision disagree), not a scorer or controller item. T-LANE-CHANGE-ABORT-REACHABLE-SET.",
        "check": lambda m: int(m.get("lane_change_abort_reachable_violations", 0) or 0) > 0,
    },
    {
        "id": "lmpc_slip_unsubtracted_on_planner_path",
        "name": "Lane-change offset proportional to the path's curvature: the steady-sideslip model read the road's κ, not the path's",
        "severity": "comfort",
        "code_pointer": "av_stack/orchestrator.py _lmpc_heading_error_rad (mpc_heading_slip_curvature_source) · behaviour path κ via _lane_change_path_curvature",
        "config_lever": "trajectory.mpc.mpc_heading_slip_curvature_source reference (road_gt = the road alone, legacy) — never q_heading, never τ, never a controller gain",
        "fix_hint": "Inside a manoeuvre the car's error vs the commanded path tracks κ_path (e/κ > 20 m per 1/m, corr > 0.8, lag ≈ 0): a heading-state bias the QP "
                    "corrects through K_ψ (−(K_ψ/K_e)·β, 10.8 m/rad at 14.5 m/s). On a straight road the road's κ is 0, so β_ss(κ_path, v) is never subtracted "
                    "(the 11-12 gate: 0.19–0.35 m, lateral accel p95 1.46–1.68 vs the path's 1.03). Read analyze §29 'tracking vs path' / lint lmpc_heading_source. "
                    "T-LMPC-SLIP-MODEL-ON-REFERENCE-CURVATURE.",
        "check": lambda m: str(m.get("lane_change_curvature_bias", "")) == "bias" and int(m.get("lane_change_slip_unsubtracted_windows", 0) or 0) > 0,
    },
    {
        "id": "camera_lane_feedback_contract",
        "name": "Camera steering reference is unavailable or its source proof failed",
        "severity": "measurement",
        "code_pointer": "perception/lane_estimator.py · av_stack/lane_feedback.py · tools/camera_lane_feedback.py",
        "config_lever": "trajectory.lane_reference_source: explicit lane_model rollback; never a silent camera-labelled truth fallback",
        "fix_hint": "Inspect selected-image/own-physics identities, observation age, boundary association, input deadlines and physical uncertainty. A healthy detector alone does not establish a usable steering reference.",
        "check": lambda m: str(m.get("camera_feedback_status", "not_requested")) == "FAIL" or int(m.get("camera_feedback_unavailable_moving", 0) or 0) > 0,
    },
    {
        "id": "lane_change_profile_replay_broken",
        "name": "Controller reference left the commanded lane-change path",
        "severity": "measurement",
        "code_pointer": "av_stack/orchestrator.py _lane_reference_cross_track / _lmpc_heading_error_rad / _pf_compute_steering · av_stack/lane_change_reference.py",
        "config_lever": "none — a WRITER defect; the scorer's LATERAL_ERROR_LANE_CHANGE_MODE substitution trusts this path (kill-switch lane_centre)",
        "fix_hint": "lane_reference_cross_track_m ≠ road-frame offset − lane_reference_offset_m, or the recorded offset does not follow the minimum-jerk "
                    "path rebuilt from the commit frame (lint lane_change_reference_replay). Every lateral number inside the manoeuvre windows inherits it. "
                    "T-CAP-MULTILANE-HIGHWAY Phase 3.",
        "check": lambda m: str(m.get("lane_change_replay", "")) == "mismatch",
    },
    {
        "id": "regime_blend_partner_mismatch",
        "name": "Regime crossfade blended from a third controller (partner ≠ outgoing command)",
        "severity": "safety",
        "code_pointer": "control/pid_controller.py VehicleController._regime_blend_partner (LMPC / Stanley / NMPC / PP-return blend sites, inter-frame writer)",
        "config_lever": "control.regime.transition_blend_partner stanley_law (pp_pipeline = legacy kill-switch) — never a controller gain",
        "fix_hint": "Inside a blend window the command was (1 − w)·partner + w·incoming with a partner that is not the outgoing controller's last "
                    "command (regime_transition_max_injection). Legacy: the Pure Pursuit pipeline's live command on the perception reference point — "
                    "on highway_3lane the CV fallback put it 3.1 m right and both launch transitions injected 0.70 (1.06 m at 4 s). "
                    "T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE.",
        "check": lambda m: str(m.get("regime_transition_status", "")) == "injection",
    },
    {
        "id": "regime_handoff_too_early",
        "name": "Stanley hand-off armed beyond the hand-off horizon (Stanley holds a straight at speed)",
        "severity": "instability",
        "code_pointer": "control/pid_controller.py VehicleController._regime_preview_curvature (the tight-curve guard's preview term)",
        "config_lever": "control.regime.regime_preview_mode handoff_horizon + stanley_handoff_preview_s (derived: hold + blend + FF preview) — never a Stanley gain",
        "fix_hint": "Stanley took over more than 3 s before the arc (regime_handoff_max_lead_s) and oscillated on the straight (regime_stanley_straight_rms_m). "
                    "Legacy: the guard read the reference entry preview's curvature — the NEXT curve however far away (mixed: 79 m, 7 s at 12 m/s). "
                    "Stanley's straight-line error grows with speed (hairpin 6.4 m/s 0.01, s_loop 9.3 0.04, mixed 11.6 0.10 m rms) — T-STANLEY-ERROR-VS-SPEED.",
        "check": lambda m: str(m.get("regime_handoff_status", "")) == "early",
    },
    {
        "id": "lmpc_heading_slip_memory",
        "name": "LMPC heading state remembers a tight arc's sideslip after the exit",
        "severity": "instability",
        "code_pointer": "av_stack/orchestrator.py _lmpc_heading_error_rad (β_ss(κ, v) + LP of the deviation)",
        "config_lever": "trajectory.mpc.mpc_heading_slip_steady_model kappa_scheduled (none = legacy LP of the whole slip) — never q_heading or τ",
        "fix_hint": "For ~3 s after a tight-arc exit the heading state the LMPC is driven on sits > 1° off the body heading "
                    "(lmpc_heading_arc_exit_error_deg) although the real slip vanished within 1 s: the slow-sideslip low-pass (τ 3 s) has no model "
                    "of the steady slip changing with κ. The κ-scheduled bicycle form (identified 2026-11-11, re-identified in β/κ space 2026-11-13: a 1.714 m, b 0.02239 s²) moves the "
                    "state at once; only the deviation is filtered. T-LMPC-HEADING-SLIP-MEMORY-AT-ARC-EXIT.",
        "check": lambda m: str(m.get("lmpc_heading_arc_exit_verdict", "")) == "memory",
    },
    {
        "id": "ctrl_throttle_surge",
        "name": "Throttle surge (rate > limit >5% frames)",
        "severity": "comfort",
        "code_pointer": "control/pid_controller.py:apply_throttle_rate_limit() (~line 2100)",
        "config_lever": "control.longitudinal.throttle_rate_limit",
        "fix_hint": "Reduce throttle_rate_limit (0.04 → 0.03) for smoother acceleration.",
        "check": lambda m: m.get("throttle_surge_rate", 0) > 0.05,
    },
    {
        "id": "ctrl_steering_jerk",
        "name": "Steering jerk near or above cap",
        "severity": "comfort",
        "code_pointer": "control/pid_controller.py:apply_steering_jerk_limit() (~line 1650)",
        "config_lever": "control.lateral.pp_max_steering_jerk",
        "fix_hint": "If near cap (>17): system is healthy, cap working. If above 20: reduce pp_feedback_gain.",
        "check": lambda m: m.get("steering_jerk_max", 0) > 17.0,
    },
    {
        "id": "ctrl_lateral_oscillation",
        "name": "Lateral oscillation growing on a stationary operating point",
        "severity": "instability",
        "code_pointer": "tools/drive_summary_core.py:oscillation_envelope_growth() — the Control 'Oscillation Growth' deduction",
        "config_lever": "trajectory.mpc.* (LMPC speed margin on the arc / cadence regime) — NOT pp_feedback_gain",
        "fix_hint": (
            "The demeaned at-car error envelope rises monotonically within a stretch of constant curvature and speed "
            "(see osc_stretches: t0–t1, kappa, speed, rms_start→rms_end, rho). A growing 0.5 Hz LMPC limit cycle on a "
            "constant-radius arc (hill_highway R100 at 8.9 m/s, sweeping_highway kappa 0.0033 at 11 m/s, mixed R200 under "
            "the regular 50 ms cadence) is the known signature — read project_lmpc_speed_margin_r200 / "
            "T-LAT-FOLLOWING-WEAVE-12MPS before tuning any gain. Launch ramps, arc exits and bursts that recover never "
            "fire this pattern (T-METRIC-OSC-GROWTH-END-WINDOW, 2026-11-09)."
        ),
        "check": lambda m: m.get("osc_slope", -1) > OSCILLATION_AMPLITUDE_GROWTH_THRESHOLD_MPS,
    },
    {
        "id": "lmpc_gate_at_operating_speed",
        "name": "LMPC two-solver speed gate sits on the operating point",
        "severity": "instability",
        "code_pointer": "control/mpc_controller.py:MPCController.compute_steering — actuator_speed_gate dispatch (hysteresis)",
        "config_lever": "trajectory.mpc.mpc_actuator_speed_gate_mps (0 = one actuator-augmented solver) — never mpc_q_lat / kappa_gain",
        "fix_hint": (
            "LMPC frames dwell inside the gate's hysteresis band (lmpc_gate_dwell_frac) or the QP structure switched on an arc "
            "(lmpc_switches_on_arc): the kinematic or the actuator-augmented solver drives the arc depending on the entry "
            "braking, not on design. 2026-11-08 hill R100 at 8.86 m/s inside 8.5–9.5: kinematic grew a 0.5 Hz oscillation on "
            "5 of 8 arcs, actuator flat on 6 of 6 (−0.08 m inside). Ungated 2026-11-09 (T-LMPC-ARC-OSCILLATION-GROWTH-R100); "
            "the inside offset is T-LMPC-LOOP-DESIGN-CORRECT-MODEL's two-writer / reference item."
        ),
        "check": lambda m: m.get("lmpc_gate_mps", 0.0) > 0.0 and (m.get("lmpc_gate_dwell_frac", 0.0) > 0.20 or m.get("lmpc_switches_on_arc", 0) > 0),
    },
    {
        "id": "lmpc_two_reference_offset",
        "name": "LMPC writers steer to two references — steady offset follows the cadence regime",
        "severity": "instability",
        "code_pointer": "control/pid_controller.py:_select_mpc_e_lat_reference (camera writer) vs av_stack/orchestrator.py:_run_interframe_update (inter-frame writer, at-car)",
        "config_lever": "trajectory.mpc.mpc_e_lat_reference_mode at_car_gt_legacy for ONE reference (cost OFF; overlay config/exp_ab_at_car_no_preview.yaml) — never mpc_actuator_gain_ratio / q_lat",
        "fix_hint": (
            "The camera-frame LMPC writer's e_lat and the inter-frame writer's at-car e_lat differ on arc frames "
            "(lmpc_writer_gap_m); the two commands feed one actuator time-multiplexed and the car settles at −w_cam·gap where w_cam "
            "is the camera command's hold fraction (lmpc_cam_hold_frac) — asleep 34/70 ms ≈ 0.5, awake regular 50 ms 0 … 0.3 by "
            "phase lock. 2026-11-09 hill R100: gap 0.157 m (= ½Ld²κ − Ld·sin ψ with Ld 6.0), −0.08 m inside asleep, 0 … −0.05 awake. "
            "Measured 2026-11-10 (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3): one at-car reference for both writers makes the gap 0 and "
            "leaves the model's load (hill +0.02 asleep / +0.03–0.075 awake, mixed R200 −0.10, sweeping +0.06) — not promoted on its own "
            "gate; the lookahead COST variant collapsed the QP's gain on e_car (rejected). Production is still the legacy two-reference loop."
        ),
        "check": lambda m: (m.get("lmpc_writer_gap_m", 0.0) == m.get("lmpc_writer_gap_m", 0.0)
                            and abs(m.get("lmpc_writer_gap_m", 0.0)) > 0.03 and m.get("lmpc_writer_arc_offset_m", 0.0) > 0.03),
    },
    {
        "id": "lmpc_model_dc_gain_mismatch",
        "name": "LMPC command interface / plant gain not one unit system",
        "severity": "instability",
        "code_pointer": "control/pid_controller.py:_mpc_norm_to_command (both writers) · control/mpc_controller.py:MPCSolver._plant_L_eff / actuator-row feedforward",
        "config_lever": "trajectory.mpc.mpc_output_units speed_map + mpc_plant_gain_model measured_leff (mpc_plant_leff_m 3.6) + mpc_actuator_gain_ratio 1.0 + mpc_ff_decomposition_actuator_consistent — never q_lat / kappa_gain",
        "fix_hint": (
            "The sent command is not the QP output (lmpc_interface_ratio ≠ 1: control.lateral.max_steering 0.7 applied to the LMPC), "
            "or the plant holds the arc with a steer-to-yaw wheelbase the model does not have (lmpc_implied_leff_m 3.5–3.7 vs lmpc_model_leff_m), "
            "or the two writers command differently at the same state (lmpc_writer_cmd_ratio 0.77). Each is a plant constant or an interface "
            "unit, measured 2026-11-10 (T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2); the 0.78 'actuator gain ratio' was 0.7 × the plant's DC gain."
        ),
        "check": lambda m: str(m.get("lmpc_plant_gain_verdict", "")).startswith("mismatch"),
    },
    {
        "id": "lmpc_heading_source_body",
        "name": "LMPC heading state is the body heading (carries the sideslip), not the course",
        "severity": "instability",
        "code_pointer": "av_stack/orchestrator.py:_lmpc_heading_error_rad (both writers) · GroundTruthReporter.cs:GetRoadFrameMetrics (courseDeltaDeg)",
        "config_lever": "trajectory.mpc.mpc_heading_error_source course (body = legacy kill-switch) — never q_heading",
        "fix_hint": (
            "The ψ fed to the QP differs from the course − road tangent by lmpc_qp_heading_minus_course_deg on steady LMPC arcs: the kinematic "
            "model's ψ is the velocity direction, but the body heading carries a sideslip β (lmpc_body_slip_deg: mixed R200 +0.39°, sweeping R300 "
            "−0.27°, hill R100 +0.06° on 2026-11-10) that the QP corrects through K_ψ as a constant error — −(K_ψ/K_e)·β ≈ 0.05 m outside the arc. "
            "Switch the heading SOURCE to the course (T-GT-HEADING-IS-BODY-NOT-COURSE); a weight change moves margin, not this bias."
        ),
        "check": lambda m: str(m.get("lmpc_heading_verdict", "")) == "qp_heading_carries_body_slip",
    },
    {
        "id": "recovery_signal_disagreement",
        "name": "Recovery term driven by at-car despite low lateral RMSE",
        "severity": "instability",
        "code_pointer": "control/pid_controller.py:LateralController — recovery term block (~line 2640)",
        "config_lever": "pp_recovery_signal_use_at_car / lookahead projection in trajectory/inference.py",
        "fix_hint": (
            "Recovery term is firing off GT at-car on >20% of active frames while "
            "analyzer lateral RMSE is <0.5m — a classic R15-hairpin signal-disagreement "
            "regime. Investigate the lookahead-vs-at-car projection (not controller tuning): "
            "on tight curves, PP lookahead (≤0.35m) and GT at-car (1.0–1.3m) diverge "
            "geometrically and the controller sees them differently than the analyzer."
        ),
        "check": lambda m: (
            m.get("recovery_at_car_source_rate", 0.0) > 0.20
            and m.get("lateral_rmse_m", 1.0) < 0.5
        ),
    },
    {
        "id": "traj_curvature_error",
        "name": "Curvature measurement outliers (>2% frames)",
        "severity": "comfort",
        "code_pointer": "trajectory/utils.py:estimate_curvature() (~line 120)",
        "config_lever": "trajectory.curve_context_curvature_gain",
        "fix_hint": "High curvature outlier rate suggests noisy perception input. Check lane polynomial quality.",
        "check": lambda m: m.get("curvature_outlier_rate", 0) > 0.02,
    },
    # MPC patterns
    {
        "id": "mpc_infeasible_burst",
        "name": "MPC infeasible QP bursts (>0.5% frames)",
        "severity": "instability",
        "code_pointer": "control/mpc_controller.py:MPCSolver.solve()",
        "config_lever": "mpc_q_lat / mpc_r_steer_rate (note: r_steer_rate may be speed-scheduled — check mpc_r_steer_rate_effective in HDF5)",
        "fix_hint": "MPC QP solver returning infeasible. Check constraint bounds or reduce q_lat to widen feasible region. If r_steer_rate scheduling is active, high effective rate may over-constrain the QP.",
        "check": lambda m: m.get("mpc_available", False) and m.get("mpc_infeasible_rate", 0) > 0.005,
    },
    {
        "id": "mpc_solve_time_budget",
        "name": "MPC solve time exceeds budget (P95 > 5ms)",
        "severity": "instability",
        "code_pointer": "control/mpc_controller.py:MPCSolver.solve()",
        "config_lever": "mpc_horizon / mpc_max_iter",
        "fix_hint": "MPC P95 solve time > 5ms. Reduce horizon or max_iter to stay within real-time budget.",
        "check": lambda m: m.get("mpc_available", False) and m.get("mpc_solve_p95_ms", 0) > 5.0,
    },
    {
        "id": "mpc_fallback_cascade",
        "name": "MPC fallback to PP active (>0.5% frames)",
        "severity": "safety",
        "code_pointer": "control/mpc_controller.py:MPCController.compute()",
        "config_lever": "mpc_max_consecutive_failures",
        "fix_hint": "MPC falling back to PP. Check infeasibility source — may need constraint relaxation.",
        "check": lambda m: m.get("mpc_available", False) and m.get("mpc_fallback_rate", 0) > 0.005,
    },
    {
        "id": "regime_budget_exceeded",
        "name": "MPC active beyond lateral accel budget (>1% MPC frames)",
        "severity": "instability",
        "code_pointer": "control/regime_selector.py:RegimeSelector._compute_desired()",
        "config_lever": "regime.mpc_max_lateral_accel_mps2 / regime.mpc_lateral_accel_hysteresis_mps2",
        "fix_hint": "MPC active while κ×v² exceeds budget. Lateral demand exceeds linear tire region. Check hold timer or lower budget threshold.",
        "check": lambda m: m.get("mpc_available", False) and m.get("regime_budget_exceeded_rate", 0) > 0.01,
    },
    {
        "id": "velocity_profile_overspeed",
        "name": "Vehicle exceeds velocity profile speed (>1% frames)",
        "severity": "instability",
        "code_pointer": "trajectory/velocity_profiler.py:VelocityProfiler.lookup_speed()",
        "config_lever": "trajectory.velocity_profiler.a_lon_brake_mps2",
        "fix_hint": "Speed planner can't track the profile braking ramp. Increase a_lon_brake or check speed planner jerk limits.",
        "check": lambda m: m.get("velocity_profile_overspeed_rate", 0) > 0.01,
    },
    {
        "id": "velocity_profile_underspeed",
        "name": "Premature deceleration below profile target (>3% frames)",
        "severity": "comfort",
        "code_pointer": "control/speed_governor.py:SpeedGovernor.compute_target_speed()",
        "config_lever": "trajectory.velocity_profiler.shadow_mode",
        "fix_hint": "Vehicle braking too early or too hard relative to profile. If shadow_mode=true, legacy chain may conflict with profile.",
        "check": lambda m: m.get("velocity_profile_underspeed_rate", 0) > 0.03,
    },
    {
        "id": "non_owner_limiter_binding",
        "name": "Speed owner drift: a retired limiter binds in unified_profile mode (>0.5% moving frames)",
        "severity": "instability",
        "code_pointer": "control/speed_governor.py:SpeedGovernor.compute_target_speed() [unified_profile short-circuits]",
        "config_lever": "trajectory.speed_owner_mode (kill-switch: legacy_chain)",
        "fix_hint": "In unified_profile the profile/limit/planner-ramp/ACC/backstop are the only owners. A comfort/preview/horizon/curve_cap/guardrail binding means a bypass is incomplete - fix the short-circuit, never re-tune the retired limiter.",
        "check": lambda m: m.get("non_owner_limiter_binding_rate", 0) > 0.005,
    },
    # Frenet-frame MPC reference (greedy-swimming-naur.md Phase E)
    {
        "id": "frenet_shadow_suggests_regression",
        "name": "Frenet shadow delta + lateral RMSE both high (reference is the suspect)",
        "severity": "instability",
        "code_pointer": "control/pid_controller.py:_select_mpc_e_lat_reference",
        "config_lever": "trajectory.mpc.mpc_e_lat_reference_mode",
        "fix_hint": "Shadow delta RMS >0.2 m AND lateral RMSE >0.3 m — the legacy lookahead reference is injecting heading-leak that the cost function penalizes. Activate frenet_linearized (shadow_mode=false).",
        "check": lambda m: (m.get("frenet_shadow_delta_rms_m", 0) > 0.2
                            and m.get("lateral_rmse_m", 0) > 0.3),
    },
    {
        "id": "heading_leakage_footprint",
        "name": "Reference divergence tracks heading error (legacy reference re-enabled?)",
        "severity": "instability",
        "code_pointer": "control/pid_controller.py:_select_mpc_e_lat_reference",
        "config_lever": "trajectory.mpc.mpc_e_lat_reference_mode",
        "fix_hint": "|corr(mpc_e_lat_reference_divergence_m, gt_heading_error)| > 0.8 while ref source is not frenet_*. This is the H2 regression signature. Switch mode back to frenet_linearized.",
        "check": lambda m: (m.get("frenet_divergence_heading_corr", 0) > 0.8
                            and not m.get("frenet_reference_active", False)),
    },
    {
        "id": "mpc_regime_chatter",
        "name": "Regime chatter (>6 switches/min)",
        "severity": "comfort",
        "code_pointer": "control/regime_selector.py:RegimeSelector.update()",
        "config_lever": "regime.mpc_lateral_accel_hysteresis_mps2",
        "fix_hint": "Frequent PP↔MPC switches. Widen hysteresis band or increase blend ramp duration.",
        "check": lambda m: m.get("mpc_available", False) and m.get("mpc_regime_changes_per_min", 0) > 6.0,
    },
    {
        "id": "mpc_heading_error_exceeds_model",
        "name": "MPC heading error P95 > 0.25 rad",
        "severity": "instability",
        "code_pointer": "control/mpc_controller.py:MPCSolver._build_dynamics()",
        "config_lever": "mpc_q_heading",
        "fix_hint": "MPC heading error exceeds kinematic model validity. Check ground-truth sign convention or increase q_heading.",
        "check": lambda m: m.get("mpc_available", False) and m.get("mpc_heading_error_p95", 0) > 0.25,
    },
    {
        "id": "mpc_kappa_ref_mismatch",
        "name": "MPC kappa vs trajectory curvature mismatch (P95 > 0.01)",
        "severity": "instability",
        "code_pointer": "control/mpc_controller.py:MPCController._get_kappa_ref()",
        "config_lever": "mpc_kappa_source",
        "fix_hint": "MPC curvature reference diverges from trajectory path curvature. Check kappa feedforward pipeline.",
        "check": lambda m: m.get("mpc_available", False) and m.get("mpc_kappa_divergence_p95", 0) > 0.01,
    },
    # NMPC-specific patterns (regime == 2, Step 5)
    {
        "id": "nmpc_infeasible_burst",
        "name": "NMPC SLSQP infeasible (>0.5% of NMPC frames)",
        "severity": "instability",
        "code_pointer": "control/nmpc_controller.py:NMPCSolver.solve()",
        "config_lever": "nmpc_max_iter / nmpc_horizon",
        "fix_hint": "NMPC SLSQP infeasible. Try reducing nmpc_horizon or loosening constraint bounds (delta_max, rate).",
        "check": lambda m: m.get("nmpc_available", False) and m.get("nmpc_infeasible_rate", 0) > 0.005,
    },
    {
        "id": "nmpc_solve_time_budget",
        "name": "NMPC solve time exceeds budget (P95 > 20ms)",
        "severity": "instability",
        "code_pointer": "control/nmpc_controller.py:NMPCSolver.solve()",
        "config_lever": "nmpc_horizon / nmpc_max_iter",
        "fix_hint": "NMPC P95 solve time > 20ms. Reduce nmpc_horizon or nmpc_max_iter to stay within real-time budget.",
        "check": lambda m: m.get("nmpc_available", False) and m.get("nmpc_solve_p95_ms", 0) > 20.0,
    },
    {
        "id": "nmpc_fallback_cascade",
        "name": "NMPC fallback to LMPC active (>0.5% NMPC frames)",
        "severity": "instability",
        "code_pointer": "control/nmpc_controller.py:NMPCController.compute_steering()",
        "config_lever": "nmpc_max_consecutive_failures / nmpc_fallback_lmpc",
        "fix_hint": "NMPC falling back to LMPC. Check infeasibility source or increase nmpc_max_consecutive_failures.",
        "check": lambda m: m.get("nmpc_available", False) and m.get("nmpc_fallback_rate", 0) > 0.005,
    },
    # Heading gate / SignalIntegrity (Step 5)
    {
        "id": "heading_gate_stuck_on_curve",
        "name": "Heading-zero gate stuck on curve approach (SignalIntegrity penalty)",
        "severity": "instability",
        "code_pointer": "trajectory/inference.py:_update_heading_zero_gate()",
        "config_lever": "trajectory.traj_heading_zero_gate_curvature_preview_off_threshold",
        "fix_hint": (
            "Gate suppressing heading on >20% of curve-approach frames (κ>0.0005). "
            "ON thresholds: center_a<0.004 AND heading<2°. "
            "OFF conditions: center_a>0.008, heading>3.5°, map_preview_κ>0.001, or time_to_curve<1.35s. "
            "For gentle curves (autobahn R600, κ=0.00167): all OFF conditions fail until well inside the curve. "
            "Fix: lower traj_heading_zero_gate_curvature_preview_off_threshold (0.001→0.0005) "
            "so the map preview fires earlier."
        ),
        "check": lambda m: m.get("heading_suppression_rate_on_curves", 0.0) > 0.20,
    },
    # Grade compensation patterns
    {
        "id": "grade_overspeed_downhill",
        "name": "Downhill overspeed (>5% of downhill frames)",
        "severity": "safety",
        "code_pointer": "av_stack/orchestrator.py:_pf_run_speed_governor()",
        "config_lever": "control.grade_ema_alpha / trajectory.mpc.mpc_grade_clamp_rad",
        "fix_hint": "Increase brake authority on downhill. Check grade_ema_alpha smoothing or grade_clamp_rad limit.",
        "check": lambda m: m.get("grade_available", False) and m.get("downhill_overspeed_rate", 0) > 0.05,
    },
    {
        "id": "grade_compensation_missing",
        "name": "Grade compensation inactive on graded terrain",
        "severity": "instability",
        "code_pointer": "av_stack/orchestrator.py:_pf_validate_frame()",
        "config_lever": "control.grade_ema_alpha",
        "fix_hint": "Grade > 2% but compensation active < 50%. Verify grade_rad is passed to controller.",
        "check": lambda m: m.get("grade_available", False) and m.get("grade_max_pct", 0) > 2.0 and m.get("grade_comp_active_rate", 1.0) < 0.50,
    },
    {
        "id": "grade_mpc_infeasible",
        "name": "MPC infeasible on graded terrain",
        "severity": "instability",
        "code_pointer": "control/mpc_controller.py:MPCSolver.solve()",
        "config_lever": "trajectory.mpc.mpc_grade_clamp_rad",
        "fix_hint": "Grade > 2% and MPC infeasibility > 5%. Increase grade_clamp_rad or MPC accel budget.",
        "check": lambda m: (m.get("grade_available", False) and m.get("grade_max_pct", 0) > 2.0
                            and m.get("mpc_available", False) and m.get("mpc_infeasible_rate", 0) > 0.05),
    },
    # Grade E2E diagnostic patterns (Step 3B)
    {
        "id": "grade_pitch_signal_dead",
        "name": "Pitch telemetry dead while road grade has signal",
        "severity": "instability",
        "code_pointer": "unity/AVSimulation/Assets/Scripts/AVBridge.cs:pitchRad",
        "config_lever": "N/A — Unity WheelCollider suspension keeps chassis level",
        "fix_hint": "pitch_rad variance ~0 while road_grade has signal. Using roadGrade as authoritative source.",
        "check": lambda m: m.get("grade_available", False) and m.get("pitch_signal_dead", False),
    },
    {
        "id": "grade_speed_below_target",
        "name": "Speed >2 m/s below target for >30% of frames",
        "severity": "comfort",
        "code_pointer": "control/pid_controller.py:LongitudinalController",
        "config_lever": "control.longitudinal.grade_ff_gain",
        "fix_hint": "Speed consistently below target. Check grade compensation or throttle authority. Increase grade_ff_gain.",
        "check": lambda m: m.get("speed_below_target_rate", 0) > 0.30,
    },
    {
        "id": "grade_throttle_budget_starved",
        "name": "Throttle budget starved on grade",
        "severity": "instability",
        "category": "Control",
        "config_lever": "control.longitudinal.max_accel / control.longitudinal.grade_ff_gain",
        "fix_hint": "Grade gravity consuming >50% of max_accel budget. Check effective_max_accel computation.",
        "check": lambda m: m.get("grade_available", False) and m.get("grade_throttle_budget_min", 1.0) < 0.5,
    },
    {
        "id": "grade_planner_false_cap",
        "name": "Speed planner false cap on straight",
        "severity": "instability",
        "category": "Trajectory",
        "config_lever": "trajectory.curve_speed_preview_min_curvature",
        "fix_hint": "Speed planner capping on straight segments. Check curve preview distance-to-curve threading.",
        "check": lambda m: m.get("planner_false_cap_rate", 0) > 0.10,
    },
    {
        "id": "grade_lateral_osc_growth",
        "name": "Lateral oscillation growth on grade",
        "severity": "instability",
        "category": "Control",
        "config_lever": "control.lateral.grade_steering_damping_gain",
        "fix_hint": "Lateral error variance growing 2x+ on graded segments. Check grade-proportional steering damping.",
        "check": lambda m: m.get("grade_available", False) and m.get("grade_osc_growth", 0) > 2.0,
    },
    {
        "id": "flat_oscillation_not_grade",
        "name": "Oscillation in flat/straight segments — grade damping is wrong lever",
        "severity": "instability",
        "category": "Control",
        "config_lever": "control.lateral.pp_feedback_gain / MPC regime stability",
        "fix_hint": (
            "Flat-section lateral P95 is 50%+ higher than grade sections — oscillation is "
            "NOT grade-driven. Grade damping changes will regress flat performance. "
            "Investigate: (1) high-speed PP instability on straights, "
            "(2) forced MPC→PP regime resets (see forced_pp_transition_count), "
            "(3) PP feedback gain / lookahead at target speed."
        ),
        "check": lambda m: (
            m.get("grade_available", False)
            and m.get("flat_worse_than_grade_ratio", 0.0) > 1.5
            and m.get("grade_lat_p95_m", 1.0) < 0.30  # grade is actually OK
        ),
    },
    {
        "id": "forced_pp_regime_reset",
        "name": "Forced MPC→PP reset at high speed (false teleport guard)",
        "severity": "instability",
        "category": "Control",
        "config_lever": "transport continuity / teleport discontinuity guard",
        "fix_hint": (
            "Regime selector was reset to PP at high speed by the teleport guard firing on "
            "a frame-drop position jump. PP at >10 m/s is unstable. "
            "Fix: (1) verify coherent packet continuity and skipped-frame timing, "
            "(2) ensure the teleport guard only fires on motion inconsistent with expected transport continuity, "
            "(3) do NOT tune PP gains until forced resets disappear."
        ),
        "check": lambda m: m.get("forced_pp_transition_count", 0) > 0,
    },
    {
        "id": "grade_perception_dropout",
        "name": "Perception confidence drop on grade",
        "severity": "instability",
        "category": "Perception",
        "config_lever": "perception (training data)",
        "fix_hint": "Perception confidence 50%+ lower on graded vs flat. Segmentation model may need grade-diverse training data.",
        "check": lambda m: m.get("grade_available", False) and m.get("grade_perception_conf_ratio", 1.0) < 0.5,
    },
    {
        "id": "grade_throttle_saturated",
        "name": "Throttle saturated on grade",
        "severity": "comfort",
        "category": "Control",
        "config_lever": "control.longitudinal.max_accel",
        "fix_hint": "Throttle at >95% for >10% of graded frames. Motor authority insufficient for grade + acceleration.",
        "check": lambda m: m.get("grade_available", False) and m.get("grade_throttle_sat_rate", 0) > 0.10,
    },
    # MPC hunting / oscillation (Step 3D)
    {
        "id": "mpc_steering_oscillation",
        "name": "MPC steering oscillation (hunting)",
        "severity": "instability",
        "category": "Control",
        "code_pointer": "control/mpc_controller.py:MPCSolver.solve()",
        "config_lever": (
            "trajectory.mpc.mpc_r_steer_rate_scheduling_enabled (rate penalty) / "
            "trajectory.mpc.mpc_q_lat / trajectory.mpc.mpc_r_steer_rate"
        ),
        "fix_hint": (
            "MPC sign-changes >30%. Fix: enable r_steer_rate scheduling "
            "(penalizes steering rate at speed, curvature-gated). If already enabled, "
            "increase mpc_r_steer_rate_speed_gain. Also verify mpc_elat_ramp_rate_m_per_frame is 0.0."
        ),
        "check": lambda m: m.get("mpc_available", False) and m.get("mpc_steering_osc_rate", 0) > 0.30,
    },
    # GT boundary corruption (Step 3D)
    {
        "id": "gt_boundary_corrupt",
        "name": "GT boundary values corrupt (>50m)",
        "severity": "safety",
        "category": "Perception",
        "code_pointer": "unity/AVSimulation/Assets/Scripts/GroundTruthReporter.cs",
        "config_lever": "N/A — Unity GT reporter bug at track boundary",
        "fix_hint": "GT boundary values >50m detected. Add sanity clamp in GroundTruthReporter or filter in Python e-stop logic.",
        "check": lambda m: m.get("gt_boundary_corrupt_frames", 0) > 0,
    },
    # Curve late turn-in / lookahead floor rescue (Step 4)
    {
        "id": "traj_curve_late_turn_in",
        "name": "Curve late turn-in (lookahead floor rescue)",
        "severity": "comfort",
        "category": "Trajectory",
        "code_pointer": "trajectory/inference.py:_compute_lookahead()",
        "config_lever": "trajectory.curve_local_commit_distance_ready_m (auto-derived from speed)",
        "fix_hint": (
            "Lookahead drops abruptly at curve onset — COMMIT phase firing late. "
            "Auto-derive raises curve_local_commit_distance_ready_m with target speed. "
            "If still present: check curve_auto_derive=true and target_speed in config."
        ),
        "check": lambda m: m.get("floor_rescue_rate", 0.0) > 0.05,
    },
    # PP floor formula curvature lag (physics floor diagnostic)
    {
        "id": "pp_floor_formula_curvature_lag",
        "name": "PP floor formula curvature lag",
        "severity": "comfort",
        "category": "Control",
        "code_pointer": "control/pid_controller.py:_compute_pp_curve_local_floor_formula()",
        "fix_hint": (
            "Physics floor using stale curvature — floor is binding on straight-like "
            "curvature. Check curvature preview source and preview horizon distance."
        ),
        "check": lambda m: m.get("floor_curvature_mismatch_rate", 0.0) > 0.03,
    },
    {
        "id": "highway_mild_curve_underactivation",
        "name": "Highway mild-curve under-activation",
        "severity": "instability",
        "category": "Trajectory",
        "code_pointer": "trajectory/utils.py: curve activation and lookahead regime",
        "config_lever": "dynamic mild-curve activation / dynamic lookahead shaping",
        "fix_hint": (
            "Mild map-backed curve is present while curve recognizer stays STRAIGHT, "
            "lookahead remains long, and actual lane offset stays small. "
            "This is a reference-geometry problem, not a transport/perception issue. "
            "Lift the fix into dynamic speed+curvature+distance-to-curve activation and lookahead shaping."
        ),
        "check": lambda m: (
            m.get("highway_mild_curve_underactivation_rate", 0.0) > 0.02
            and m.get("highway_mild_curve_reference_geometry_mismatch_on_high_error_rate", 0.0) > 0.50
            and m.get("highway_mild_curve_transport_fallback_overlap_on_high_error_rate", 1.0) < 0.10
            and m.get("highway_mild_curve_poor_perception_overlap_on_high_error_rate", 1.0) < 0.10
        ),
    },
    {
        "id": "highway_preactivation_curve_authority_missing",
        "name": "Highway pre-activation authority missing",
        "severity": "instability",
        "category": "Trajectory",
        "code_pointer": "trajectory/utils.py + av_stack/orchestrator.py: early mild-curve authority before local ENTRY",
        "config_lever": "shared highway pre-activation speed/curvature/distance weighting",
        "fix_hint": (
            "The curve is materially relevant at highway speed before local curve state is authoritative, "
            "but no bounded early authority is active. Add pre-activation lookahead/speed/curvature authority "
            "before re-tuning steering or stretching the active-curve preserve path."
        ),
        "check": lambda m: (
            m.get("highway_preactivation_curve_authority_missing_rate", 0.0) > 0.05
            and m.get("highway_mild_curve_reference_geometry_mismatch_on_high_error_rate", 0.0) > 0.50
            and m.get("highway_mild_curve_transport_fallback_overlap_on_high_error_rate", 1.0) < 0.10
            and m.get("highway_mild_curve_poor_perception_overlap_on_high_error_rate", 1.0) < 0.10
        ),
    },
    {
        "id": "local_curve_reference_shadow_insufficient",
        "name": "Local curve reference shadow-only when authority is needed",
        "severity": "instability",
        "category": "Trajectory",
        "code_pointer": "trajectory/utils.py + av_stack/orchestrator.py",
        "config_lever": "highway local-arc shadow promotion / bounded authority",
        "fix_hint": (
            "The local map-backed arc is being computed, but it remains shadow-only while the planner/local-arc delta is materially large. "
            "Promote the local arc to bounded authority in the highway failure regime before more speed-cap or generic steering tuning."
        ),
        "check": lambda m: (
            m.get("local_curve_reference_shadow_insufficient_rate", 0.0) > 0.05
            and m.get("highway_mild_curve_transport_fallback_overlap_on_high_error_rate", 1.0) < 0.10
            and m.get("highway_mild_curve_poor_perception_overlap_on_high_error_rate", 1.0) < 0.10
        ),
    },
    {
        "id": "wrong_target_distractor_reference_divergence",
        "name": "Rejected distractor still pulls reference ownership",
        "severity": "instability",
        "category": "Trajectory",
        "code_pointer": "av_stack/orchestrator.py + trajectory/utils.py",
        "config_lever": "distractor-guarded bounded local-reference takeover",
        "fix_hint": (
            "A wrong-lane or opposite-direction actor is correctly rejected for ACC, but the planner/local-arc "
            "divergence still grows in the same window. Add a sustained guarded-bounded local-reference backstop "
            "instead of widening target capture or increasing generic steering authority."
        ),
        "check": lambda m: (
            m.get("wrong_target_distractor_reference_divergence_rate", 0.0) > 0.05
            and m.get("highway_mild_curve_transport_fallback_overlap_on_high_error_rate", 1.0) < 0.10
            and m.get("highway_mild_curve_poor_perception_overlap_on_high_error_rate", 1.0) < 0.10
        ),
    },
    {
        "id": "wrong_target_straight_reference_drift",
        "name": "Rejected distractor still bends straight-road reference",
        "severity": "instability",
        "category": "Trajectory",
        "code_pointer": "av_stack/orchestrator.py",
        "config_lever": "straight wrong-target reference guard",
        "fix_hint": (
            "A wrong-lane or opposite-direction actor is correctly rejected, but the straight-road "
            "lane_positions reference still drifts away from the ego lane. Anchor the straight reject "
            "guard to at-car selected-lane GT before increasing generic lateral authority."
        ),
        "check": lambda m: m.get("wrong_target_straight_reference_drift_rate", 0.0) > 0.05,
    },
    {
        "id": "ego_lane_contract_invalid",
        "name": "Selected lane anchor diverges from ego-lane contract",
        "severity": "instability",
        "category": "Trajectory",
        "code_pointer": "unity/AVSimulation/Assets/Scripts/GroundTruthReporter.cs + AVBridge.cs",
        "config_lever": "explicit ego-lane selection contract",
        "fix_hint": (
            "The reject-only guards are anchored to selected-lane GT, but selected-lane semantics diverge from the explicit ego-lane contract. "
            "Export ego-lane selection explicitly and anchor reject-only guards to ego-lane GT before raising authority."
        ),
        "check": lambda m: m.get("ego_lane_contract_invalid_rate", 0.0) > 0.05,
    },
    {
        "id": "high_speed_mild_curve_active_authority_insufficient",
        "name": "High-speed mild-curve active authority insufficient",
        "severity": "instability",
        "category": "Trajectory",
        "code_pointer": "control/speed_governor.py + control/mpc_controller.py",
        "config_lever": "active mild-curve speed feasibility + active-state curve authority",
        "fix_hint": (
            "The mild curve is already locally active, but the active-state speed cap and curvature authority are still too weak. "
            "Tighten active mild-curve feasibility and bound same-sign curvature amplification before changing generic steering gains."
        ),
        "check": lambda m: (
            m.get("high_speed_mild_curve_active_authority_insufficient_rate", 0.0) > 0.05
            and m.get("highway_mild_curve_transport_fallback_overlap_on_high_error_rate", 1.0) < 0.10
            and m.get("highway_mild_curve_poor_perception_overlap_on_high_error_rate", 1.0) < 0.10
        ),
    },
    {
        "id": "active_mild_curve_preserve_speed_gated",
        "name": "Active mild-curve authority still speed-gated",
        "severity": "instability",
        "category": "Trajectory",
        "code_pointer": "control/mpc_controller.py",
        "config_lever": "active mild-curve authority dynamic speed gate",
        "fix_hint": (
            "The curve is already locally active, but the dedicated mild-curve authority path never turns on because "
            "its speed gate starts above the ACC-follow operating band. Lower the dynamic authority on-threshold or "
            "make it state-aware before changing generic steering gains."
        ),
        "check": lambda m: (
            m.get("active_mild_curve_preserve_speed_gated_rate", 0.0) > 0.05
            and m.get("highway_mild_curve_transport_fallback_overlap_on_high_error_rate", 1.0) < 0.10
            and m.get("highway_mild_curve_poor_perception_overlap_on_high_error_rate", 1.0) < 0.10
        ),
    },
    {
        "id": "curve_sustain_collapse_rearm_cycle",
        "name": "Curve sustain collapse / REARM cycling",
        "severity": "instability",
        "category": "Trajectory",
        "code_pointer": "trajectory/utils.py:1116-1196",
        "config_lever": "dynamic sustain effect / ENTRY-to-REARM sustain hysteresis",
        "fix_hint": (
            "Curve arming is active, but sustain remains too weak and the scheduler alternates "
            "ENTRY for ~2 frames then REARM for ~1 frame. Strengthen dynamic sustain for active mild curves "
            "instead of re-tuning track-specific thresholds."
        ),
        "check": lambda m: (
            m.get("curve_sustain_collapse_rearm_cycle_rate", 0.0) > 0.05
            and m.get("highway_mild_curve_transport_fallback_overlap_on_high_error_rate", 1.0) < 0.10
            and m.get("highway_mild_curve_poor_perception_overlap_on_high_error_rate", 1.0) < 0.10
        ),
    },
    {
        "id": "mpc_curvature_bias_cancellation",
        "name": "MPC curvature bias cancellation",
        "severity": "instability",
        "category": "Control",
        "code_pointer": "control/mpc_controller.py:742-764",
        "config_lever": "trajectory.mpc.mpc_bias_* / dynamic bias guard",
        "fix_hint": (
            "MPC receives the correct map/reference curvature, then cancels too much of it with bias correction. "
            "Clamp bias as a fraction of |kappa_ref| for active curves, or disable the highway bias override."
        ),
        "check": lambda m: (
            m.get("mpc_curvature_bias_cancellation_rate", 0.0) > 0.05
            and m.get("highway_mild_curve_transport_fallback_overlap_on_high_error_rate", 1.0) < 0.10
            and m.get("highway_mild_curve_poor_perception_overlap_on_high_error_rate", 1.0) < 0.10
        ),
    },
    {
        "id": "mpc_gt_cross_track_semantic_mismatch",
        "name": "MPC GT cross-track semantic mismatch",
        "severity": "instability",
        "category": "Control",
        "code_pointer": "unity/AVSimulation/Assets/Scripts/AVBridge.cs + av_stack/orchestrator.py",
        "config_lever": "split lookahead GT from at-car GT; keep lookahead debug-only",
        "fix_hint": (
            "MPC high-error windows are dominated by large lookahead GT cross-track while at-car GT stays small. "
            "Do not use preview lane-center geometry as current e_lat. Export and consume a true at-car selected-lane-center signal."
        ),
        "check": lambda m: (
            m.get("mpc_gt_cross_track_semantic_mismatch_rate", 0.0) > 0.05
            and m.get("highway_mild_curve_transport_fallback_overlap_on_high_error_rate", 1.0) < 0.10
            and m.get("highway_mild_curve_poor_perception_overlap_on_high_error_rate", 1.0) < 0.10
        ),
    },
    {
        "id": "mpc_gt_cross_track_vehicle_frame_semantic_mismatch",
        "name": "MPC GT uses vehicle-frame lane-center geometry",
        "severity": "instability",
        "category": "Control",
        "code_pointer": "unity/AVSimulation/Assets/Scripts/GroundTruthReporter.cs + control/pid_controller.py",
        "config_lever": "control must consume road-frame selected-lane cross-track, not vehicle-frame lane-center X",
        "fix_hint": (
            "LMPC is consuming vehicle-frame selected-lane-center geometry as e_lat while also consuming heading error separately. "
            "Export a true road-frame selected-lane cross-track at the car and make that the authoritative control GT."
        ),
        "check": lambda m: (
            m.get("mpc_gt_cross_track_vehicle_frame_semantic_mismatch_rate", 0.0) > 0.05
            and m.get("highway_mild_curve_transport_fallback_overlap_on_high_error_rate", 1.0) < 0.10
            and m.get("highway_mild_curve_poor_perception_overlap_on_high_error_rate", 1.0) < 0.10
        ),
    },
    {
        "id": "mpc_gt_cross_track_absolute_coordinate_mismatch",
        "name": "MPC GT cross-track absolute-coordinate misuse",
        "severity": "instability",
        "category": "Control",
        "code_pointer": "unity/AVSimulation/Assets/Scripts/GroundTruthReporter.cs + av_stack/orchestrator.py",
        "config_lever": "export true at-car lane-center offset; keep reference-path geometry debug-only",
        "fix_hint": (
            "The at-car GT signal is too large to be a current cross-track offset while actual lane-center offset stays small. "
            "Compute at-car GT from the vehicle's current pose on the road, not from the time-based reference path."
        ),
        "check": lambda m: (
            m.get("mpc_gt_cross_track_absolute_coordinate_mismatch_rate", 0.0) > 0.05
            and m.get("highway_mild_curve_transport_fallback_overlap_on_high_error_rate", 1.0) < 0.10
            and m.get("highway_mild_curve_poor_perception_overlap_on_high_error_rate", 1.0) < 0.10
        ),
    },
    # ── Tire estimation patterns (dynamic bicycle MPC) ──────────────────────
    {
        "id": "tire_saturation",
        "name": "Tire saturation (slip angle exceeds linear range)",
        "severity": "instability",
        "category": "Control",
        "code_pointer": "control/mpc_controller.py:_update_tire_ekf()",
        "config_lever": "mpc_tire_ekf_slip_saturation_rad / target speed",
        "fix_hint": "Tire operating beyond linear range. Reduce target speed or widen tire saturation bounds.",
        "check": lambda m: m.get("tire_saturation_rate", 0) > 0.02,
    },
    {
        "id": "tire_ekf_divergence",
        "name": "EKF tire estimation diverging (innovation exceeds threshold)",
        "severity": "instability",
        "category": "Control",
        "code_pointer": "control/mpc_controller.py:_update_tire_ekf()",
        "config_lever": "mpc_tire_ekf_measurement_noise / mpc_tire_ekf_process_noise",
        "fix_hint": "Increase measurement noise R (trust model more) or decrease process noise Q.",
        "check": lambda m: m.get("tire_ekf_divergence_rate", 0) > 0.05,
    },
    {
        "id": "tire_understeer_anomaly",
        "name": "Anomalous understeer gradient (K_us > 0.010)",
        "severity": "comfort",
        "category": "Control",
        "code_pointer": "control/mpc_controller.py:_compute_understeer_gradient()",
        "config_lever": "mpc_tire_cf_nominal / mpc_tire_cr_nominal",
        "fix_hint": "C_f/C_r estimates may have drifted. Consider resetting EKF or adjusting nominal values.",
        "check": lambda m: m.get("tire_understeer_gradient_max", 0) > 0.010,
    },
    # ── ACC patterns (Step 5 — priority-0 when following_too_close) ──────────
    {
        "id": "acc_following_too_close",
        "name": "ACC following too close (TTC warning or near-miss)",
        "severity": "safety",
        "category": "Safety",
        "code_pointer": "control/acc_controller.py:ACCController._idm()",
        "config_lever": "acc.time_headway_s (1.5→2.0); verify radar Doppler σ",
        "fix_hint": (
            "acc_ttc_warning_pct > 5% or near-miss events > 0. "
            "time_headway_s too small for track speed, or radar range-rate noise "
            "causing IDM to underestimate closing speed. "
            "Increase time_headway_s (1.5→2.0) and verify radar SNR threshold."
        ),
        "check": lambda m: m.get("acc_active", False) and (
            m.get("acc_ttc_warning_pct", 0.0) > 5.0
            or m.get("acc_near_miss_events", 0) > 0
        ),
    },
    {
        "id": "acc_gap_tracking_poor",
        "name": "ACC gap tracking poor (RMSE above gate)",
        "severity": "comfort",
        "category": "Control",
        "code_pointer": "control/acc_controller.py:ACCController._idm()",
        "config_lever": "acc.time_headway_s ↑; acc.max_accel_mps2 ↓",
        "fix_hint": (
            "acc_gap_rmse_m > 0.50m. IDM oscillating around desired gap. "
            "Increase time_headway_s for a more conservative desired gap, "
            "or reduce max_accel_mps2 to damp oscillation."
        ),
        "check": lambda m: m.get("acc_active", False) and m.get("acc_gap_rmse_m", 0.0) > 0.50,
    },
    {
        "id": "acc_detection_dropout",
        "name": "ACC radar detection rate below gate",
        "severity": "instability",
        "category": "Perception",
        "code_pointer": "control/radar_sensor.py:ForwardRadarSensor.read_frame()",
        "config_lever": "acc.detection_range_m ↑; check RADAR_HALF_ANGLE_DEG",
        "fix_hint": (
            "acc_detection_rate < 95%. SphereCast FOV too narrow or lead vehicle "
            "occlusion at curve. Increase detection_range_m or widen the half-angle "
            "in the Unity RadarSensor component."
        ),
        "check": lambda m: m.get("acc_active", False) and m.get("acc_detection_rate", 1.0) < 0.95,
    },
    {
        "id": "acc_idm_hunting",
        "name": "ACC IDM hunting (gap error sign oscillation)",
        "severity": "comfort",
        "category": "Control",
        "code_pointer": "control/acc_controller.py:ACCController._idm()",
        "config_lever": "acc.time_headway_s ↑; acc.comfortable_decel_mps2 ↑",
        "fix_hint": (
            "Gap error sign reverses > 20 times/min in ACC-active frames. "
            "IDM is underdamped — asymmetry between comfortable_decel_mps2 and "
            "max_accel_mps2 is driving oscillation. "
            "Increase time_headway_s and comfortable_decel_mps2."
        ),
        "check": lambda m: m.get("acc_active", False) and m.get("acc_gap_sign_changes_per_min", 0.0) > 20.0,
    },
    # ── Inter-frame control extrapolation ────────────────────────────────────
    {
        "id": "interframe_e_lat_divergence",
        "name": "Inter-frame GT diverges from camera GT (e_lat drift between frames)",
        "severity": "instability",
        "category": "Control",
        "code_pointer": "av_stack/orchestrator.py:_run_interframe_update()",
        "config_lever": "control.interframe_extrapolation.max_e_lat_jump_m ↓; check GT freshness",
        "fix_hint": (
            "Inter-frame e_lat diverges > 0.2m from the next camera frame's GT. "
            "The lightweight MPC is using stale curvature or the GT signal is noisy. "
            "Check interframe_last_e_lat vs next camera mpc_e_lat. "
            "Reduce max_interframe_updates or tighten stale_vehicle_state_ms."
        ),
        "check": lambda m: (
            m.get("interframe_active_pct", 0.0) > 5.0
            and m.get("interframe_e_lat_divergence_mean", 0.0) > 0.2
        ),
    },
    {
        "id": "camera_pipeline_bottleneck",
        "name": "Camera pipeline bottleneck (inter-frame at max every cycle)",
        "severity": "instability",
        "category": "Control",
        "code_pointer": "av_stack/orchestrator.py:run() loop",
        "config_lever": "Investigate camera delivery rate; increase max_interframe_updates",
        "fix_hint": (
            "Inter-frame updates are hitting max_interframe_updates on > 80% of "
            "camera cycles, meaning the camera pipeline is consistently slow. "
            "This is expected at 7.5 Hz camera rate with max_updates=3. "
            "If rate improves, this pattern should disappear. "
            "Consider increasing max_interframe_updates if control quality is still poor."
        ),
        "check": lambda m: (
            m.get("interframe_active_pct", 0.0) > 5.0
            and m.get("interframe_at_max_pct", 0.0) > 80.0
        ),
    },
    {
        "id": "interframe_rate_throttled",
        "name": "Inter-frame rate throttled (effective rate << target)",
        "severity": "instability",
        "category": "Control",
        "code_pointer": "av_stack/orchestrator.py:_run_interframe_update()",
        "config_lever": "Check for time.sleep() inside _run_interframe_update(); verify min_interframe_dt_s",
        "fix_hint": (
            "Inter-frame is active but effective rate is below 60% of target "
            "(camera_hz × 4). Common cause: a time.sleep() inside the inter-frame "
            "function using camera frame_interval instead of min_interframe_dt_s. "
            "The main loop rate limiter should own all timing — inter-frame functions "
            "should return immediately."
        ),
        "check": lambda m: (
            m.get("interframe_active_pct", 0.0) > 5.0
            and m.get("interframe_at_max_pct", 0.0) < 10.0
            and m.get("interframe_rate_ratio", 1.0) < 0.6
        ),
    },
    {
        "id": "ekf_measurement_degraded",
        "name": "EKF yaw rate measurement degraded (IMU signal missing or derived fallback)",
        "severity": "instability",
        "category": "Control",
        "code_pointer": "control/mpc_controller.py:_update_tire_ekf()",
        "config_lever": "mpc_tire_ekf_use_imu_yaw_rate / mpc_tire_ekf_imu_yaw_rate_r",
        "fix_hint": (
            "IMU yaw rate signal missing or using derived fallback for >5% of MPC frames. "
            "Check angular_velocity pipeline from Unity. Verify angularVelocity.y is non-zero "
            "in vehicle state packets."
        ),
        "check": lambda m: (
            m.get("imu_yaw_rate_missing_pct", 0.0) > 5.0
        ),
    },
    {
        "id": "mpc_reference_divergence",
        "name": "MPC reference divergence high — lookahead vs at-car reference mismatch",
        "severity": "instability",
        "category": "Control",
        "code_pointer": "control/pid_controller.py:compute_control() (~line 5710)",
        "config_lever": "trajectory.mpc.mpc_e_lat_use_lookahead_reference",
        "fix_hint": (
            "MPC e_lat reference divergence P95 > 0.20m. "
            "Check mpc_e_lat_use_lookahead_reference is true. "
            "If already true, the lookahead GT signal may be stale or unavailable."
        ),
        "check": lambda m: m.get("mpc_ref_divergence_p95", 0.0) > 0.20,
    },
    {
        "id": "geometry_override_missing",
        "name": "Dynamic model running without Unity geometry override (symmetric fallback)",
        "severity": "instability",
        "category": "Control",
        "code_pointer": "av_stack/orchestrator.py:_apply_unity_geometry()",
        "config_lever": "mpc_vehicle_lf_m / mpc_vehicle_lr_m (fallback defaults)",
        "fix_hint": (
            "Unity did not send dynamicModelParamsReady=true. "
            "MPC using l_f=l_r=1.125m → K_us=0 → EKF drives C_f/C_r to bounds. "
            "Check CarController.ComputeDynamicModelParams() is called in FixedUpdate."
        ),
        "check": lambda m: (
            m.get("dynamic_model_active_pct", 0.0) > 50.0
            and not m.get("geometry_override_active", True)
        ),
    },
    {
        "id": "steering_profile_reversal_tracking",
        "name": "Steering profile slow on direction reversal",
        "severity": "comfort",
        "code_pointer": "pid_controller.py:_compute_steering_profile_step(~839)",
        "config_lever": "control.pp_steering_reversal_taper_factor",
        "fix_hint": "Increase reversal_taper_factor to reduce taper earlier; check time_to_curve_s accuracy",
        "check": lambda m: m.get("steering_profile_reversal_slow_count", 0) >= 3,
    },
    {
        "id": "false_curve_anticipation",
        "name": "Curve anticipation active while far from curve (distance weight ≈ 0)",
        "severity": "instability",
        "code_pointer": "trajectory/utils.py:compute_curve_anticipation_score(~line 200)",
        "config_lever": "trajectory.reference_lookahead_entry_distance_start_m",
        "fix_hint": "Preview curvature saturates anticipation score far from curve. "
                    "Check curve_anticipation_distance_weight — should be near 0 when >20m from curve.",
        "check": lambda m: m.get("false_curve_anticipation_rate", 0) > 0.10,
    },
    {
        "id": "nmpc_low_speed_fallback",
        "name": "NMPC fallback concentrated at low speed (<5 m/s)",
        "severity": "instability",
        "code_pointer": "control/nmpc_controller.py:NMPCSolver.solve(~line 471)",
        "config_lever": "trajectory.nmpc.nmpc_dt_max / SLSQP ftol",
        "fix_hint": "NMPC solver can't converge at low speed (flat cost landscape). "
                    "Check speed-band fallback breakdown in mpc_pipeline_analysis.",
        "check": lambda m: m.get("nmpc_low_speed_fallback_rate", 0) > 0.30,
    },
]

SEVERITY_ORDER = {"measurement": -1, "safety": 0, "instability": 1, "control": 2, "comfort": 3}   # 2026-11-13: "control" was used by two patterns but missing here — generate_triage() raised KeyError whenever one matched


@dataclass
class PatternMatch:
    pattern_id:        str
    name:              str
    severity:          str
    occurrences:       int
    pct_of_recording:  float
    code_pointer:      str
    config_lever:      str
    fix_hint:          str
    example_frames:    list


class TriageEngine:
    def __init__(self, recording_path: Path) -> None:
        self.path = recording_path

    def generate_triage(self) -> dict:
        """Compute full triage report. Returns JSON-ready dict."""
        metrics = self._extract_aggregate_metrics()
        health_summary = self._get_layer_health_summary()
        stale_data = self._get_stale_events()

        matched = self._match_patterns(metrics)
        attribution = self._compute_attribution(health_summary)
        checklist = self._build_checklist(matched)
        overall = self._overall_health(health_summary)

        return {
            "recording_id":     self.path.stem,
            "total_frames":     metrics.get("total_frames", 0),
            "scoring_frames":   metrics.get("scoring_frames"),
            "invariants":       metrics.get("invariants"),
            "attribution":      attribution,
            "overall_health":   round(overall, 3),
            "stale_event_count": stale_data.get("event_count", 0),
            "matched_patterns": [
                {
                    "pattern_id":       m.pattern_id,
                    "name":             m.name,
                    "severity":         m.severity,
                    "occurrences":      m.occurrences,
                    "pct_of_recording": round(m.pct_of_recording, 4),
                    "code_pointer":     m.code_pointer,
                    "config_lever":     m.config_lever,
                    "fix_hint":         m.fix_hint,
                    "example_frames":   m.example_frames,
                }
                for m in matched
            ],
            "action_checklist": checklist,
        }

    # ── Private ───────────────────────────────────────────────────────────────

    def _extract_aggregate_metrics(self) -> dict:
        """Read HDF5 and compute aggregate metrics needed by pattern checks."""
        m: dict = {}
        # T-TRIAGE-SUMMARY-SCOPE (2026-10-18): the wrong_target / ego_lane contract rates below read a drive-summary
        # dict that was never wired into this method (NameError on every recording with local_curve_reference fields
        # since 73e3b91, 2026-04-19 — the whole triage was unavailable for them). Empty until the summary is passed in.
        summary: dict = {}
        with h5py.File(self.path, 'r') as f:
            def arr(key):
                if key not in f:
                    return None
                return np.array(f[key][:])

            n = self._frame_count(f)
            m["total_frames"] = n
            # Scorer frame/clock resolution: at-car lateral error, unity_time over a synthetic recorded clock.
            frames = resolve_scoring_frames(f, n)
            m["lateral_error_frame"] = frames["lateral_error_frame"]
            m["time_base"] = frames["time_base"]
            m["scoring_frames"] = scoring_frame_labels(frames)
            try:
                # Cross-field contract lint (sign / frame / clock / gain / snapshot / field health) — invariant_lint_v1.
                _inv = lint_invariants(f)
                m["invariants"] = {**invariant_summary_counts(_inv), "findings": [
                    {k: x[k] for k in ("id", "severity", "detail", "motivated_by")} for x in _inv["findings"] if x["severity"] in ("FAIL", "WARN")]}
                m["invariant_fail_count"] = int(m["invariants"]["FAIL"])
                # Plant contract (WARN, not FAIL): brake_gain_by_speed — T-ACC-BRAKE-ACTUATOR-SATURATION (2026-11-04).
                m["brake_actuator_step"] = any(x["id"] == "brake_gain_by_speed" and x["severity"] == "WARN"
                                               for x in _inv["findings"])
                # Inner-loop measurement (WARN): accel_tracking_measurement — T-ACC-G2-APPROACH-AUTHORITY-UNMASKED (2026-11-04).
                m["accel_tracking_mismatch"] = any(x["id"] == "accel_tracking_measurement" and x["severity"] == "WARN"
                                                   for x in _inv["findings"])
                # Outer speed loop (WARN): speed_hold_authority — T-LONG-ARC-SPEED-SHORTFALL (2026-11-07).
                m["speed_hold_shortfall"] = any(x["id"] == "speed_hold_authority" and x["severity"] == "WARN"
                                                for x in _inv["findings"])
                # Posted limit in the owner chain (WARN): posted_limit_in_target — T-LONG-POSTED-LIMIT-NOT-IN-TARGET (2026-11-08).
                m["posted_limit_unbound"] = any(x["id"] == "posted_limit_in_target" and x["severity"] == "WARN"
                                                for x in _inv["findings"])
                # Plant near the posted limit (WARN): throttle_band — T-UNITY-SPEED-PREVENTION-BAND (2026-11-08).
                m["throttle_band_legacy"] = any(x["id"] == "throttle_band" and x["severity"] == "WARN"
                                                for x in _inv["findings"])
                # Tyre limit cycle (WARN): wheel_slip_band — T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS (2026-11-08).
                m["tyre_limit_cycle"] = any(x["id"] == "wheel_slip_band" and x["severity"] == "WARN"
                                            for x in _inv["findings"])
            except Exception as _inv_err:
                m["invariants"] = {"error": str(_inv_err)}
                m["invariant_fail_count"] = 0
                m["brake_actuator_step"] = False
                m["accel_tracking_mismatch"] = False
                m["speed_hold_shortfall"] = False
                m["posted_limit_unbound"] = False
                m["throttle_band_legacy"] = False
                m["tyre_limit_cycle"] = False

            # LaneCompliance (T-CAP-MULTILANE-HIGHWAY Phase 0, 2026-11-08): crossings / failed changes from the lane summary.
            try:
                try:
                    from tools.lane_compliance import compute_lane_compliance as _clc
                except ImportError:  # pragma: no cover
                    from lane_compliance import compute_lane_compliance as _clc  # type: ignore
                _lane = _clc(self.path)
                m["lane_compliance"] = _lane
                m["lane_compliance_breach"] = bool(isinstance(_lane, dict) and _lane.get("status") == "ok"
                                                   and (_lane.get("n_unintended_crossings", 0) > 0 or _lane.get("n_failed", 0) + _lane.get("n_aborted", 0) > 0))
            except Exception as _lane_err:
                m["lane_compliance"] = {"status": f"error: {_lane_err!r}"[:120]}
                m["lane_compliance_breach"] = False
            try:
                from tools.lane_compliance import lane_reference_identity as _lri
                _ri = _lri(f)
                m["lane_reference_identity"] = str(_ri.get("status", "absent"))
                m["lane_reference_max_abs_diff_m"] = float(_ri.get("max_abs_diff_m", float("nan")))
                m["lane_reference_sources"] = dict(_ri.get("source_counts", {}))
            except Exception as _lriexc:
                logger.debug("lane reference identity unavailable: %r", _lriexc)
            # Phase 3 (2026-11-12): the behaviour layer's decision contract and the reference-path replay.
            try:
                try:
                    from tools.lane_change_analysis import decision_contract as _lcdc, reference_replay as _lcrr, curvature_bias as _lccb
                except ImportError:  # pragma: no cover
                    from lane_change_analysis import decision_contract as _lcdc, reference_replay as _lcrr, curvature_bias as _lccb  # type: ignore
                _dc = _lcdc(f); _rr = _lcrr(f)
                _cb = _lccb(f)   # 2026-11-13: κ-proportional offset inside a manoeuvre + whether the slip model read the path
                m["lane_change_curvature_bias"] = str(_cb.get("status", "absent")); m["lane_change_curvature_bias_slope_m"] = float(_cb.get("max_slope_m_per_inv_m", 0.0) or 0.0)
                m["lane_change_slip_unsubtracted_windows"] = int(_cb.get("n_slip_unsubtracted", 0) or 0)
                if _cb.get("slip_transient_coef_m_per_rad") is not None:   # 2026-11-13: the slip TRANSIENT's share of a change's path error (report-only)
                    m["lane_change_slip_transient_coef_m_per_rad"] = float(_cb["slip_transient_coef_m_per_rad"]); m["lane_change_slip_transient_share"] = float(_cb.get("slip_transient_share_max") or 0.0)
                m["lane_change_contract"] = str(_dc.get("status", "absent"))
                try:   # 2026-11-14 (Phase 4): the GT lane-traffic table vs the radar
                    from backend.invariant_lint import lane_traffic_vs_radar as _ltvr
                except ImportError:  # pragma: no cover
                    from tools.debug_visualizer.backend.invariant_lint import lane_traffic_vs_radar as _ltvr  # type: ignore
                _lt = _ltvr(f)
                m["lane_traffic_table_present"] = bool(_lt.get("table_present")); m["lane_traffic_radar_bad_frac"] = float(_lt.get("bad_frac", float("nan")))
                try:   # 2026-11-13 (T-LANE-CHANGE-OVERHEAD-REIDENTIFY): the measured tracking overhead vs the planner's reserve
                    from tools.lane_change_analysis import tracking_overhead as _lcto
                except ImportError:  # pragma: no cover
                    from lane_change_analysis import tracking_overhead as _lcto  # type: ignore
                _to = _lcto(f)
                m["lane_change_overhead_status"] = str(_to.get("status", "absent")); m["lane_change_rho_measured"] = float(_to.get("max_rho_measured", float("nan")))
                m["lane_change_rho_planner"] = _to.get("rho_planner"); m["lane_change_car_accel_p95"] = float(_to.get("max_car_p95", float("nan")))
                try:   # 2026-11-14 (T-LANE-CHANGE-ABORT-REACHABLE-SET): abort / commit-past decisions that contradict the recorded reachable set
                    from tools.lane_change_analysis import decision_contract as _lcdc
                except ImportError:  # pragma: no cover
                    from lane_change_analysis import decision_contract as _lcdc  # type: ignore
                _dc = _lcdc(f)
                m["lane_change_abort_reachable_violations"] = sum(1 for v in _dc.get("violations", []) if "reachable" in v["what"] or "abort point" in v["what"])
                try:   # 2026-11-13 (T-GT-PATH-CURVATURE-GRADE-ARTEFACT): grade windows where the GT κ disagrees with the map
                    from backend.invariant_lint import gt_curvature_windows as _gtcw
                except ImportError:  # pragma: no cover
                    from tools.debug_visualizer.backend.invariant_lint import gt_curvature_windows as _gtcw  # type: ignore
                _gw = _gtcw(f)
                m["gt_curvature_artefact_windows"] = int(len(_gw.get("grade", []))); m["gt_curvature_generation"] = "horizontal" if _gw.get("horizontal") else "legacy_3d"
                try:   # 2026-11-13 (T-MAP-ODOMETER-LEADS-GT): the map odometer vs the GT at κ steps
                    from backend.invariant_lint import map_odometer_offsets as _moo
                except ImportError:  # pragma: no cover
                    from tools.debug_visualizer.backend.invariant_lint import map_odometer_offsets as _moo  # type: ignore
                _mo = _moo(f)
                m["map_odometer_max_abs_offset_m"] = float(_mo.get("max_abs_offset_m", float("nan"))); m["map_odometer_n_steps"] = int(len(_mo.get("steps") or []))
                m["map_odometer_corrected"] = _mo.get("corrected")
                try:   # 2026-11-13 evening (stage 1c): the course lead vs the QP's pre-steer
                    from backend.invariant_lint import heading_lead_analysis as _hla
                except ImportError:  # pragma: no cover
                    from tools.debug_visualizer.backend.invariant_lint import heading_lead_analysis as _hla  # type: ignore
                _ha = _hla(f)
                m["lmpc_heading_lead_reference"] = str(_ha.get("reference", "n/a")); m["lmpc_heading_lead_presteer_conflict_frames"] = int(_ha.get("conflict_frames", 0) or 0)
                m["lmpc_heading_lead_worst_entry_conflict_frames"] = int(max((e.get("conflict_frames", 0) for e in (_ha.get("entries") or [])), default=0))
                m["lmpc_heading_lead_kbar_contract"] = str((_ha.get("kbar") or {}).get("status", "n/a"))
                m["lane_change_n_violations"] = int(len(_dc.get("violations", [])))
                try:   # 2026-12-02 (T-LC-IN-TIME-BRAKING-LEAD): failed changes the in-time guard had predicted to fit
                    from tools.lane_change_analysis import in_time_prediction_misses as _ipm
                except ImportError:  # pragma: no cover
                    from lane_change_analysis import in_time_prediction_misses as _ipm  # type: ignore
                m["lane_change_prediction_misses"] = int(len(_ipm(f).get("misses", [])))
                m["lane_change_n_commits"] = int(_dc.get("n_commits", 0)); m["lane_change_n_aborts"] = int(_dc.get("n_aborts", 0))
                m["lane_change_enabled"] = bool(_dc.get("enabled", False))
                m["lane_change_replay"] = str(_rr.get("status", "absent"))
                m["lane_change_replay_max_abs_diff_m"] = float(max(_rr.get("max_abs_diff_m", float("nan")) or 0.0, _rr.get("path_max_abs_diff_m", float("nan")) or 0.0))
            except Exception as _lcexc:
                logger.debug("lane change analysis unavailable: %r", _lcexc)

            try:
                from tools.camera_lane_feedback import analyze_camera_lane_feedback
                _camera = analyze_camera_lane_feedback(f)
                m['camera_feedback_status'] = _camera['status']
                if _camera.get('requested') and 'vehicle/speed' in f:
                    _speed = np.asarray(f['vehicle/speed'][:], dtype=float)
                    m['camera_feedback_unavailable_moving'] = sum(i<len(_speed) and _speed[i]>2 for i in set(_camera.get('unavailable_frames', [])) | set(_camera.get('physics_unavailable_frames', [])))
            except Exception:
                m['camera_feedback_status'] = 'FAIL'

            # Regime crossfade partner (T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE, 2026-11-11)
            try:
                from tools.regime_transitions import transition_windows as _rtw
                _rt = _rtw(f)
                m["regime_transition_status"] = str(_rt.get("status", "absent"))
                m["regime_transition_count"] = int(_rt.get("n_windows", 0))
                m["regime_transition_max_injection"] = float(_rt.get("max_injection", float("nan")))
                m["regime_handoff_status"] = str(_rt.get("handoff_status", "no_stanley_handoff"))
                m["regime_handoff_max_lead_s"] = float(_rt.get("max_lead_s", float("nan")))
                m["regime_stanley_straight_rms_m"] = float(_rt.get("max_straight_hold_rms_m", 0.0))
            except Exception as _rtexc:
                logger.debug("regime transitions unavailable: %r", _rtexc)

            # Speed owner drift (T-SPEED-OWNER-CONSOLIDATION P2): only meaningful in unified_profile mode
            try:
                _owner_mode = None
                if "meta/runtime_config_json" in f:
                    _owner_mode = (json.loads(f["meta/runtime_config_json"][0]).get("trajectory", {}) or {}).get("speed_owner_mode")
                m["speed_owner_mode"] = _owner_mode or "unknown"
                if _owner_mode == "unified_profile" and "control/speed_owner_binding" in f:
                    _ob = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["control/speed_owner_binding"][:n]])
                    _v = arr("vehicle/speed")
                    if _v is not None and len(_ob) == len(_v[:n]):
                        _mv = _v[:n] > 1.0
                        if np.any(_mv):
                            m["non_owner_limiter_binding_rate"] = float(np.mean(np.isin(_ob[_mv], ("comfort", "preview", "horizon", "curve_cap", "guardrail"))))
            except Exception:
                pass


            # Perception
            conf = arr("perception/confidence")
            stale = arr("perception/using_stale_data")   # actual field name
            n_lanes = arr("perception/num_lanes_detected")
            if conf is not None:
                m["mean_perception_confidence"] = float(np.nanmean(conf))
            if stale is not None:
                m["stale_rate"] = float(np.mean(stale.astype(bool)))
            if n_lanes is not None:
                m["single_lane_rate"] = float(np.mean(n_lanes == 1))
            blind = arr("perception/blind_active")
            if blind is not None:
                m["blind_perception_rate"] = float(np.mean(blind.astype(bool)))

            # Trajectory
            clamped = arr("trajectory/diag_ref_x_rate_limit_active")  # actual field name
            lookahead = arr("control/pp_lookahead_distance")           # lives in control group
            if clamped is not None:
                m["ref_rate_clamp_rate"] = float(np.mean(clamped.astype(bool)))   # the TRAJECTORY layer's perception-reference limiter (its own health)
            # 2026-11-13: the steering-rate-limiter saturation the scorer's SignalIntegrity reads — the ACTIVE writer's flag.
            _rlf = frames.get("rate_limit_flag") if isinstance(frames, dict) else None
            if _rlf is not None:
                m["rate_limit_saturation_active_writer_rate"] = float(np.mean(np.asarray(_rlf) > 0.5))
                m["rate_limit_saturation_source"] = str(frames.get("rate_limit_flag_source"))
            if lookahead is not None:
                m["short_lookahead_rate"] = float(np.mean(lookahead < LOOKAHEAD_CONCERN_M))

            # Control
            # Scored lateral error (at_car when recorded) — the raw lookahead field is frames["lateral_error_lookahead"].
            lat_err = frames["lateral_error"]
            throttle = arr("control/throttle")
            brake = arr("control/brake")
            # Scored clock: unity_time replaces a synthetic recorded clock (pre-2026-10-05 files ran 1.9–2.0× fast).
            control_ts = frames["timestamps"]
            if control_ts is None:
                control_ts = arr("control/timestamps")
            if control_ts is None:
                control_ts = arr("control/timestamp")
            jerk_cap = arr("control/longitudinal_jerk_capped")
            accel_cap = arr("control/longitudinal_accel_capped")
            steer_jerk_delta = arr("control/steering_jerk_limited_delta")
            estop = arr("control/emergency_stop")
            if lat_err is not None:
                abs_err = np.abs(lat_err)
                m["lateral_p95"] = float(np.percentile(abs_err, 95))
                m["lateral_rmse_m"] = float(np.sqrt(np.mean(lat_err ** 2)))
                # Oscillation growth = the scorer's quantity (T-METRIC-OSC-GROWTH-END-WINDOW, 2026-11-09): the demeaned
                # at-car envelope's slope within stationary stretches — not a polyfit of |e| against the frame index.
                _osc = scored_oscillation_growth(f, frames)
                m["osc_slope"] = float(_osc["oscillation_rms_growth_slope_mps"])
                m["osc_growth_windows"] = _osc["oscillation_growth_windows"]
                m["osc_growth_measurable"] = bool(_osc["oscillation_growth_measurable"])
                m["osc_stretches"] = [st for st in _osc["oscillation_stretches"] if st.get("growing")]
                # LMPC solver dispatch (T-LMPC-ARC-OSCILLATION-GROWTH-R100): gate band dwell and switches on arcs.
                try:
                    from tools.lmpc_dispatch import solver_dispatch as _solver_dispatch
                    _disp = _solver_dispatch(f)
                    m["lmpc_gate_mps"] = float(_disp["gate_mps"]) if _disp["enabled"] else 0.0
                    m["lmpc_gate_dwell_frac"] = float(_disp["dwell_in_band_frac"])
                    m["lmpc_switches_on_arc"] = int(len(_disp["switches_on_arc"]))
                    m["lmpc_dispatch_source"] = _disp["source"]
                    m["lmpc_arc_speed_median_mps"] = float(_disp["arc_speed_median_mps"])
                except Exception as _dexc:
                    logger.debug("lmpc dispatch metrics unavailable: %r", _dexc)
                # LMPC writer references (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3, 2026-11-10): camera vs inter-frame e_lat gap on arcs.
                try:
                    from tools.lmpc_writers import writer_gap_report as _writer_gap_report
                    _wr = _writer_gap_report(f)
                    m["lmpc_writer_gap_m"] = float(_wr["arc_gap_mean"]) if _wr.get("present") else float("nan")
                    m["lmpc_writer_verdict"] = str(_wr.get("verdict", "absent"))
                    m["lmpc_camera_source"] = str(_wr.get("camera_source_main", ""))
                    m["lmpc_preview_ld_m"] = float(_wr.get("preview_ld_m", float("nan")))
                    _ws = [s for s in _wr.get("stretches", []) if s["gap_mean"] == s["gap_mean"]]
                    m["lmpc_writer_arc_offset_m"] = float(max((abs(s["at_car_mean"]) for s in _ws), default=float("nan")))
                    m["lmpc_cam_hold_frac"] = float(np.nanmean([s["implied_w_cam"] for s in _ws])) if _ws else float("nan")
                except Exception as _wexc:
                    logger.debug("lmpc writer metrics unavailable: %r", _wexc)
                # LMPC command interface + plant gain (T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2, 2026-11-10).
                try:
                    from tools.lmpc_plant_gain import arc_plant_gain as _arc_plant_gain
                    _pgr = _arc_plant_gain(f)
                    m["lmpc_interface_ratio"] = float(_pgr.get("interface_ratio", float("nan")))
                    m["lmpc_implied_leff_m"] = float(_pgr.get("implied_leff_m", float("nan")))
                    m["lmpc_model_leff_m"] = float(_pgr["arms"]["model_dc_leff_m"]) if _pgr.get("arms") else float("nan")
                    m["lmpc_leff_ratio"] = float(_pgr.get("leff_ratio", float("nan")))
                    m["lmpc_writer_cmd_ratio"] = float(_pgr.get("writer_cmd_ratio", float("nan")))
                    m["lmpc_plant_gain_verdict"] = str(_pgr.get("verdict", "absent"))
                    m["lmpc_heading_verdict"] = str(_pgr.get("heading_verdict", "absent"))
                    m["lmpc_heading_source"] = str(_pgr.get("heading_source", "body"))
                    m["lmpc_body_slip_deg"] = float(_pgr.get("body_slip_deg", float("nan")))
                    m["lmpc_qp_heading_minus_course_deg"] = float(_pgr.get("qp_heading_minus_course_deg", float("nan")))
                    m["lmpc_heading_arc_exit_verdict"] = str(_pgr.get("arc_exit_verdict", "absent"))
                    m["lmpc_heading_arc_exit_error_deg"] = float(_pgr.get("arc_exit_max_deg", float("nan")))
                    m["lmpc_heading_slip_model"] = str(((_pgr.get("arms") or {}).get("heading_slip_steady_model", "none")))
                    m["lmpc_heading_lead_p95_deg"] = float(_pgr.get("heading_lead_p95_deg", float("nan")))   # 2026-11-13 PM: course_yaw_lead's explicit lead (report-only)
                except Exception as _pgexc:
                    logger.debug("lmpc plant gain metrics unavailable: %r", _pgexc)
                m["osc_zero_crossing_rate_hz"] = float(_osc["oscillation_zero_crossing_rate_hz"])
            max_accel, max_decel = _load_longitudinal_limits()
            m["commanded_jerk_p95"] = _compute_commanded_jerk_p95(
                throttle=throttle,
                brake=brake,
                timestamps=control_ts,
                max_accel=max_accel,
                max_decel=max_decel,
            )
            if jerk_cap is not None:
                m["longitudinal_jerk_cap_rate"] = float(np.mean(np.abs(jerk_cap) > 0.5))
            if accel_cap is not None:
                m["longitudinal_accel_cap_rate"] = float(np.mean(np.abs(accel_cap) > 0.5))
            if steer_jerk_delta is not None:
                # steering jerk max = largest single-frame steering change applied by limiter
                m["steering_jerk_max"] = float(np.max(np.abs(steer_jerk_delta)))
            # out_of_lane: count rising edges on emergency_stop as proxy
            if estop is not None:
                diff = np.diff(estop.astype(int))
                m["out_of_lane_events"] = int(np.sum(diff > 0))

            # MPC metrics
            regime = arr("control/regime")
            if regime is not None:
                mpc_mask = regime >= 0.5
                m["mpc_available"] = True
                m["mpc_active_rate"] = float(np.mean(mpc_mask)) if len(mpc_mask) > 0 else 0.0

                mpc_feasible = arr("control/mpc_feasible")
                m["mpc_infeasible_rate"] = (
                    float(1.0 - np.mean(mpc_feasible[mpc_mask]))
                    if mpc_feasible is not None and np.any(mpc_mask) else 0.0
                )

                mpc_solve = arr("control/mpc_solve_time_ms")
                m["mpc_solve_p95_ms"] = (
                    float(np.percentile(mpc_solve[mpc_mask], 95))
                    if mpc_solve is not None and np.any(mpc_mask) else 0.0
                )

                mpc_fallback = arr("control/mpc_fallback_active")
                m["mpc_fallback_rate"] = (
                    float(np.mean(mpc_fallback[mpc_mask]))
                    if mpc_fallback is not None and np.any(mpc_mask) else 0.0
                )

                mpc_failures = arr("control/mpc_consecutive_failures")
                m["mpc_max_consecutive_failures"] = (
                    int(np.max(mpc_failures)) if mpc_failures is not None else 0
                )

                # Lateral accel budget exceeded rate
                a_lat_arr = arr("control/regime_lateral_accel_mps2")
                a_thr_arr = arr("control/regime_lateral_accel_threshold_mps2")
                if a_lat_arr is not None and a_thr_arr is not None and np.any(mpc_mask):
                    exceeded = a_lat_arr[mpc_mask] > a_thr_arr[mpc_mask]
                    m["regime_budget_exceeded_rate"] = float(np.mean(exceeded))
                else:
                    m["regime_budget_exceeded_rate"] = 0.0

                # Regime chatter
                regime_changes = int(np.sum(np.diff(regime) != 0)) if len(regime) > 1 else 0
                duration_s = len(regime) * 0.033
                m["mpc_regime_changes_per_min"] = float(
                    regime_changes / max(duration_s / 60.0, 0.001)
                )

                # Heading error P95
                mpc_e_heading = arr("control/mpc_e_heading")
                m["mpc_heading_error_p95"] = (
                    float(np.percentile(np.abs(mpc_e_heading[mpc_mask]), 95))
                    if mpc_e_heading is not None and np.any(mpc_mask) else 0.0
                )

                # Kappa divergence
                mpc_kappa = arr("control/mpc_kappa_ref")
                path_kappa = arr("trajectory/path_curvature")
                if mpc_kappa is not None and path_kappa is not None and np.any(mpc_mask):
                    ml = min(len(mpc_kappa), len(path_kappa))
                    m["mpc_kappa_divergence_p95"] = float(
                        np.percentile(
                            np.abs(mpc_kappa[:ml] - path_kappa[:ml])[mpc_mask[:ml]], 95
                        )
                    )
                else:
                    m["mpc_kappa_divergence_p95"] = 0.0

                # MPC reference alignment divergence
                ref_div = arr("control/mpc_e_lat_reference_divergence_m")
                if ref_div is not None and np.any(mpc_mask):
                    m["mpc_ref_divergence_p95"] = float(
                        np.percentile(np.abs(ref_div[mpc_mask]), 95)
                    )
                else:
                    m["mpc_ref_divergence_p95"] = 0.0

                # Frenet-frame reference diagnostics (greedy-swimming-naur.md Phase E).
                # frenet_shadow_delta_rms_m: RMS of d_frenet - lookahead_offset (=
                #   +Ld·sin(e_h)). High value means heading-leak is large on this
                #   recording, i.e., switching reference would change behavior.
                # frenet_reference_active: True when mpc_e_lat_reference_source ==
                #   'frenet_linearized' on the majority of MPC frames (indicates the
                #   new reference is actually in use, not merely configured).
                # frenet_divergence_heading_corr: |corr| between the legacy
                #   divergence signal and heading error — H2 regression signature.
                sd = arr("control/mpc_e_lat_shadow_delta_m")
                if sd is not None and np.any(mpc_mask):
                    sdm = sd[mpc_mask]
                    finite = np.isfinite(sdm)
                    if np.any(finite):
                        m["frenet_shadow_delta_rms_m"] = float(
                            np.sqrt(np.mean(sdm[finite] ** 2))
                        )
                        m["frenet_shadow_delta_p95_m"] = float(
                            np.percentile(np.abs(sdm[finite]), 95)
                        )
                    else:
                        m["frenet_shadow_delta_rms_m"] = 0.0
                        m["frenet_shadow_delta_p95_m"] = 0.0
                else:
                    m["frenet_shadow_delta_rms_m"] = 0.0
                    m["frenet_shadow_delta_p95_m"] = 0.0

                ref_src = None
                try:
                    if "control/mpc_e_lat_reference_source" in f:
                        ref_src = f["control/mpc_e_lat_reference_source"][:]
                except Exception:
                    ref_src = None
                if ref_src is not None and np.any(mpc_mask):
                    src_str = np.array([
                        (s.decode("utf-8", errors="ignore") if isinstance(s, (bytes, bytearray)) else str(s))
                        for s in ref_src[mpc_mask]
                    ])
                    m["frenet_reference_active"] = bool(
                        np.mean([s == "frenet_linearized" for s in src_str]) > 0.5
                    )
                else:
                    m["frenet_reference_active"] = False

                heading_err = arr("control/mpc_gt_heading_error_rad")
                if (ref_div is not None and heading_err is not None
                        and np.any(mpc_mask)):
                    rd = ref_div[mpc_mask]
                    he = heading_err[mpc_mask]
                    ok = np.isfinite(rd) & np.isfinite(he)
                    if np.sum(ok) > 20 and np.std(rd[ok]) > 1e-6 and np.std(he[ok]) > 1e-6:
                        m["frenet_divergence_heading_corr"] = float(
                            abs(np.corrcoef(rd[ok], he[ok])[0, 1])
                        )
                    else:
                        m["frenet_divergence_heading_corr"] = 0.0
                else:
                    m["frenet_divergence_heading_corr"] = 0.0
            else:
                m["mpc_available"] = False

            # NMPC metrics (regime == 2)
            nmpc_mask = regime >= 1.5 if regime is not None else None
            if nmpc_mask is not None and np.any(nmpc_mask):
                m["nmpc_available"] = True

                nmpc_feasible = arr("control/nmpc_feasible")
                m["nmpc_infeasible_rate"] = (
                    float(1.0 - np.mean(nmpc_feasible[nmpc_mask]))
                    if nmpc_feasible is not None else 0.0
                )

                nmpc_solve = arr("control/nmpc_solve_time_ms")
                m["nmpc_solve_p95_ms"] = (
                    float(np.percentile(nmpc_solve[nmpc_mask], 95))
                    if nmpc_solve is not None else 0.0
                )

                nmpc_fallback = arr("control/nmpc_fallback_active")
                m["nmpc_fallback_rate"] = (
                    float(np.mean(nmpc_fallback[nmpc_mask]))
                    if nmpc_fallback is not None else 0.0
                )

                # NMPC low-speed fallback: fallback rate at <5 m/s
                speed_arr = arr("vehicle/speed")
                if nmpc_fallback is not None and speed_arr is not None:
                    _low_speed_nmpc = nmpc_mask & (speed_arr < 5.0)
                    if np.sum(_low_speed_nmpc) > 0:
                        m["nmpc_low_speed_fallback_rate"] = float(
                            np.mean(nmpc_fallback[_low_speed_nmpc])
                        )
            else:
                m["nmpc_available"] = False

            # Curve anticipation false positive: active while distance weight ≈ 0
            antic_active = arr("control/curve_anticipation_active")
            antic_dist_w = arr("control/curve_anticipation_distance_weight")
            if antic_active is not None and antic_dist_w is not None:
                _far_and_active = (antic_active.astype(bool)) & (antic_dist_w < 0.05)
                m["false_curve_anticipation_rate"] = float(np.mean(_far_and_active))

            # Tire estimation metrics (dynamic bicycle MPC)
            tire_slip_f = arr("control/mpc_tire_slip_angle_front")
            tire_slip_r = arr("control/mpc_tire_slip_angle_rear")
            tire_innov = arr("control/mpc_tire_ekf_innovation")
            tire_us = arr("control/mpc_tire_understeer_gradient")
            dyn_active = arr("control/mpc_dynamic_model_active")

            if dyn_active is not None and np.any(dyn_active > 0.5):
                dyn_mask = dyn_active > 0.5
                # Saturation rate
                if tire_slip_f is not None and tire_slip_r is not None:
                    sat = (np.abs(tire_slip_f[dyn_mask]) > TIRE_SLIP_ANGLE_SATURATION_RAD) | (
                        np.abs(tire_slip_r[dyn_mask]) > TIRE_SLIP_ANGLE_SATURATION_RAD
                    )
                    m["tire_saturation_rate"] = float(np.mean(sat)) if len(sat) > 0 else 0.0
                # EKF divergence rate
                if tire_innov is not None:
                    div = np.abs(tire_innov[dyn_mask]) > TIRE_EKF_INNOVATION_DIVERGENCE
                    m["tire_ekf_divergence_rate"] = float(np.mean(div)) if len(div) > 0 else 0.0
                # Understeer gradient max
                if tire_us is not None:
                    m["tire_understeer_gradient_max"] = float(np.max(tire_us[dyn_mask]))

            # Heading gate suppression on curves (SignalIntegrity, Step 5)
            # Uses approach_threshold=0.0005 to match drive_summary_core.py scoring.
            hzg = arr("trajectory/diag_heading_zero_gate_active")
            traj_curv = arr("trajectory/reference_point_curvature")
            if hzg is not None and traj_curv is not None:
                _n = min(len(hzg), len(traj_curv))
                _gate = (hzg[:_n] > 0.5)
                _on_curve = np.abs(traj_curv[:_n]) > 0.0005
                _curve_frames = int(np.sum(_on_curve))
                m["heading_suppression_rate_on_curves"] = float(
                    np.sum(_gate & _on_curve) / max(_curve_frames, 1)
                )
            else:
                m["heading_suppression_rate_on_curves"] = 0.0

            # Grade metrics
            road_grade = arr("vehicle/road_grade")
            if road_grade is not None:
                m["grade_available"] = True
                m["grade_max_pct"] = float(np.max(np.abs(road_grade))) * 100.0
                downhill_mask = road_grade < -0.02
                speed = arr("vehicle/speed")
                speed_limit = arr("vehicle/speed_limit")
                if np.any(downhill_mask) and speed is not None and speed_limit is not None:
                    dh_speed = speed[downhill_mask]
                    dh_limit = speed_limit[downhill_mask]
                    m["downhill_overspeed_rate"] = float(np.mean(dh_speed > dh_limit + 1.0))
                else:
                    m["downhill_overspeed_rate"] = 0.0
                grade_comp = arr("control/grade_compensation_active")
                graded_mask = np.abs(road_grade) > 0.001
                graded_count = int(np.sum(graded_mask))
                if graded_count > 0 and grade_comp is not None:
                    m["grade_comp_active_rate"] = float(np.mean(grade_comp[graded_mask] > 0.5))
                else:
                    m["grade_comp_active_rate"] = 1.0
                # Throttle budget on grade (Step 3C)
                eff_max_accel = arr("control/effective_max_accel")
                grade_throttle = arr("control/throttle")
                graded = np.abs(road_grade) > 0.02
                if np.any(graded):
                    if eff_max_accel is not None and grade_throttle is not None:
                        gravity_load = 9.81 * np.abs(np.sin(road_grade[graded]))
                        budget = (eff_max_accel[graded] - gravity_load) / max(float(m.get("max_accel", 1.2)), 0.1)
                        m["grade_throttle_budget_min"] = float(np.min(budget))
                        m["grade_throttle_sat_rate"] = float(np.mean(grade_throttle[graded] > 0.95))

                # Speed planner false cap on straight
                limiter = arr("control/speed_governor_active_limiter_code")
                curv_preview = arr("control/curvature_preview_abs")
                grade_speed = arr("vehicle/speed")
                if limiter is not None and curv_preview is not None and grade_speed is not None:
                    planner_on_straight = (limiter == 5) & (curv_preview < 0.003) & (grade_speed < 10.0)
                    m["planner_false_cap_rate"] = float(np.mean(planner_on_straight))

                # Windowed lateral oscillation on grade vs flat
                grade_lat_err = frames["lateral_error"]
                flat_mask = np.abs(road_grade) <= 0.02
                if grade_lat_err is not None and np.any(graded) and np.sum(graded) > 60:
                    graded_err = np.abs(grade_lat_err[graded])
                    win = 20
                    if len(graded_err) > 2 * win:
                        vars_early = float(np.var(graded_err[:win]))
                        vars_late = float(np.var(graded_err[-win:]))
                        m["grade_osc_growth"] = float(vars_late / max(vars_early, 1e-6))
                    # Compare grade vs flat P95 error — if flat >> grade, damping is wrong lever
                    if np.any(flat_mask) and np.sum(flat_mask) > 30:
                        flat_err = np.abs(grade_lat_err[flat_mask])
                        grade_p95 = float(np.percentile(graded_err, 95))
                        flat_p95 = float(np.percentile(flat_err, 95))
                        m["flat_lat_p95_m"] = flat_p95
                        m["grade_lat_p95_m"] = grade_p95
                        # ratio > 1.5 means flat is 50%+ worse than grade → grade damping is not the fix
                        m["flat_worse_than_grade_ratio"] = float(flat_p95 / max(grade_p95, 0.01))

                # Per-wheel diagnostics (Step 3D)
                wheel_force = arr("vehicle/wheel_contact_force")
                sideways_slip = arr("vehicle/wheel_sideways_slip")
                contact_normal_y = arr("vehicle/wheel_contact_normal_y")
                if wheel_force is not None and wheel_force.ndim == 2 and wheel_force.shape[1] == 4:
                    front_force = (wheel_force[:, 0] + wheel_force[:, 1]) / 2
                    rear_force = (wheel_force[:, 2] + wheel_force[:, 3]) / 2
                    m["wheel_force_front_rear_ratio"] = float(
                        np.mean(front_force / np.maximum(rear_force, 1.0)))
                if contact_normal_y is not None and contact_normal_y.ndim == 2 and np.any(graded):
                    graded_normals = contact_normal_y[graded]
                    m["grade_contact_normal_y_mean"] = float(np.mean(graded_normals))
                if sideways_slip is not None and sideways_slip.ndim == 2:
                    left_slip = (sideways_slip[:, 0] + sideways_slip[:, 2]) / 2
                    right_slip = (sideways_slip[:, 1] + sideways_slip[:, 3]) / 2
                    m["lateral_slip_asymmetry_p95"] = float(
                        np.percentile(np.abs(left_slip - right_slip), 95))

                # MPC steering oscillation on grade (Step 3D)
                regime = arr("control/regime")
                ctrl_steer = arr("control/steering")
                if regime is not None and ctrl_steer is not None:
                    mpc_mask = regime >= 0.5
                    if np.sum(mpc_mask) > 10:
                        mpc_steer = ctrl_steer[mpc_mask]
                        sign_changes = np.sum(np.diff(np.sign(mpc_steer)) != 0)
                        m["mpc_steering_osc_rate"] = float(sign_changes / len(mpc_steer))

                # Perception on grade vs flat
                grade_conf = arr("perception/confidence")
                flat = np.abs(road_grade) <= 0.02
                if grade_conf is not None and np.any(graded) and np.any(flat):
                    m["grade_perception_conf_ratio"] = float(
                        np.mean(grade_conf[graded]) / max(float(np.mean(grade_conf[flat])), 0.01))

            else:
                m["grade_available"] = False

            # GT boundary sanity check (Step 3D)
            for gt_key in ("vehicle/gt_left_boundary", "vehicle/gt_right_boundary",
                           "vehicle/groundTruthLeftBoundary", "vehicle/groundTruthRightBoundary"):
                gt_vals = arr(gt_key)
                if gt_vals is not None:
                    corrupt_count = int(np.sum(np.abs(gt_vals) > 50.0))
                    m["gt_boundary_corrupt_frames"] = m.get("gt_boundary_corrupt_frames", 0) + corrupt_count

            # MPC steering oscillation (non-grade context — Step 3D)
            if "mpc_steering_osc_rate" not in m:
                regime = arr("control/regime")
                ctrl_steer = arr("control/steering")
                if regime is not None and ctrl_steer is not None:
                    mpc_mask = regime >= 0.5
                    if np.sum(mpc_mask) > 10:
                        mpc_steer = ctrl_steer[mpc_mask]
                        sign_changes = np.sum(np.diff(np.sign(mpc_steer)) != 0)
                        m["mpc_steering_osc_rate"] = float(sign_changes / len(mpc_steer))

            # Forced MPC→PP transition detection: regime resets at high speed due to
            # teleport guard false-firing on frame drops. PP at >10 m/s is unstable.
            if regime is None:
                regime = arr("control/regime")
            _tp_detected = arr("control/teleport_detected")
            _spd = arr("vehicle/speed")
            if regime is not None and len(regime) > 1:
                forced_pp = 0
                for _i in range(1, len(regime)):
                    was_mpc = float(regime[_i - 1]) >= 0.5
                    now_pp = float(regime[_i]) < 0.5
                    if was_mpc and now_pp:
                        _s = float(_spd[_i]) if _spd is not None and _i < len(_spd) else 0.0
                        if _tp_detected is not None:
                            if _i < len(_tp_detected) and float(_tp_detected[_i]) > 0.5:
                                forced_pp += 1
                        elif _s > 6.0:
                            forced_pp += 1
                m["forced_pp_transition_count"] = forced_pp

            # Pitch signal health
            pitch = arr("vehicle/pitch_rad")
            if pitch is not None and road_grade is not None:
                m["pitch_signal_dead"] = bool(
                    np.var(pitch) < 1e-6 and np.var(road_grade) > 1e-4
                )

            # Curve late turn-in / lookahead floor rescue (Step 4)
            _lookahead = arr("control/pp_lookahead_distance")
            _curvature = arr("control/curvature_primary_abs")
            if _lookahead is not None and _curvature is not None:
                min_len = min(len(_lookahead), len(_curvature))
                la = _lookahead[:min_len]
                kappa = _curvature[:min_len]
                in_curve_mask = kappa > 0.005  # any meaningful curvature
                if np.any(in_curve_mask):
                    # Floor rescue: abrupt lookahead drops (>2m in one frame) while in curve
                    la_diff = np.diff(la)
                    diff_in_curve = la_diff[in_curve_mask[1:]]
                    floor_rescue_mask = diff_in_curve < -2.0
                    m["floor_rescue_rate"] = float(np.mean(floor_rescue_mask)) if len(diff_in_curve) > 0 else 0.0
                    m["floor_rescue_count"] = int(np.sum(floor_rescue_mask))
                else:
                    m["floor_rescue_rate"] = 0.0
                    m["floor_rescue_count"] = 0

            # Floor-curvature mismatch (physics floor diagnostic)
            _floor_active = arr("control/pp_curve_local_floor_active")
            _kappa_ff = arr("control/path_curvature_for_map_ff")
            if _kappa_ff is None:
                _kappa_ff = arr("control/curvature_primary_abs")
            if _floor_active is not None and _kappa_ff is not None:
                fa = np.asarray(_floor_active, dtype=np.float64) > 0.5
                kf = np.abs(np.asarray(_kappa_ff, dtype=np.float64))
                mismatch = fa & (kf < 0.002)
                m["floor_curvature_mismatch_rate"] = float(np.mean(mismatch)) if len(mismatch) > 0 else 0.0
            else:
                m["floor_curvature_mismatch_rate"] = 0.0

            # Mild-curve under-activation: high control error on a mild map-backed arc,
            # recognizer stayed STRAIGHT, lookahead stayed long, actual lane offset stayed small.
            road_center_offset = arr("vehicle/road_frame_lane_center_offset")
            ref_curvature = arr("trajectory/reference_point_curvature")
            ref_lookahead = arr("control/reference_lookahead_target")
            if (
                lat_err is not None
                and road_center_offset is not None
                and ref_curvature is not None
                and lookahead is not None
                and "control/curve_intent_state" in f
                and "control/curve_local_state" in f
            ):
                curve_intent_state = np.array([
                    v.decode("utf-8", errors="ignore").strip().upper()
                    if isinstance(v, (bytes, bytearray, np.bytes_))
                    else str(v).strip().upper()
                    for v in f["control/curve_intent_state"][:]
                ], dtype=object)
                curve_local_state = np.array([
                    v.decode("utf-8", errors="ignore").strip().upper()
                    if isinstance(v, (bytes, bytearray, np.bytes_))
                    else str(v).strip().upper()
                    for v in f["control/curve_local_state"][:]
                ], dtype=object)
                sync_fallback = arr("control/sync_packet_fallback_active")
                perception_conf = arr("perception/confidence")
                num_lanes = arr("perception/num_lanes_detected")
                curve_blocker = arr("control/curve_activation_blocker_mode")
                arm_phase_deficit = arr("control/curve_local_arm_phase_deficit")
                sustain_phase_raw = arr("control/curve_local_sustain_phase_raw")
                mpc_kappa_ref = arr("control/mpc_kappa_ref")
                mpc_bias = arr("control/mpc_kappa_bias_correction")
                mpc_feasible_arr = arr("control/mpc_feasible")
                mpc_fallback_arr = arr("control/mpc_fallback_active")

                min_len = min(
                    len(lat_err),
                    len(road_center_offset),
                    len(ref_curvature),
                    len(lookahead),
                    len(curve_intent_state),
                    len(curve_local_state),
                )
                if ref_lookahead is not None:
                    min_len = min(min_len, len(ref_lookahead))
                if sync_fallback is not None:
                    min_len = min(min_len, len(sync_fallback))
                if perception_conf is not None:
                    min_len = min(min_len, len(perception_conf))
                if num_lanes is not None:
                    min_len = min(min_len, len(num_lanes))
                if curve_blocker is not None:
                    min_len = min(min_len, len(curve_blocker))
                if arm_phase_deficit is not None:
                    min_len = min(min_len, len(arm_phase_deficit))
                if sustain_phase_raw is not None:
                    min_len = min(min_len, len(sustain_phase_raw))
                if mpc_kappa_ref is not None:
                    min_len = min(min_len, len(mpc_kappa_ref))
                if mpc_bias is not None:
                    min_len = min(min_len, len(mpc_bias))
                if mpc_feasible_arr is not None:
                    min_len = min(min_len, len(mpc_feasible_arr))
                if mpc_fallback_arr is not None:
                    min_len = min(min_len, len(mpc_fallback_arr))

                if min_len > 0:
                    lat_abs = np.abs(np.asarray(lat_err[:min_len], dtype=float))
                    road_abs = np.abs(np.asarray(road_center_offset[:min_len], dtype=float))
                    ref_curv_abs = np.abs(np.asarray(ref_curvature[:min_len], dtype=float))
                    pp_look = np.asarray(lookahead[:min_len], dtype=float)
                    ref_look = (
                        np.asarray(ref_lookahead[:min_len], dtype=float)
                        if ref_lookahead is not None
                        else np.full(min_len, np.nan, dtype=float)
                    )
                    fallback_arr = (
                        np.asarray(sync_fallback[:min_len], dtype=float)
                        if sync_fallback is not None
                        else np.zeros(min_len, dtype=float)
                    )
                    conf_arr = (
                        np.asarray(perception_conf[:min_len], dtype=float)
                        if perception_conf is not None
                        else np.full(min_len, 1.0, dtype=float)
                    )
                    lanes_arr = (
                        np.asarray(num_lanes[:min_len], dtype=float)
                        if num_lanes is not None
                        else np.full(min_len, 2.0, dtype=float)
                    )
                    blocker_arr = (
                        np.asarray(curve_blocker[:min_len])
                        if curve_blocker is not None
                        else np.array([""] * min_len, dtype=object)
                    )
                    blocker_arr = np.array([
                        v.decode("utf-8", errors="ignore").strip().lower()
                        if isinstance(v, (bytes, bytearray, np.bytes_))
                        else str(v).strip().lower()
                        for v in blocker_arr
                    ], dtype=object)
                    arm_deficit_arr = (
                        np.asarray(arm_phase_deficit[:min_len], dtype=float)
                        if arm_phase_deficit is not None
                        else np.full(min_len, np.nan, dtype=float)
                    )
                    sustain_arr = (
                        np.asarray(sustain_phase_raw[:min_len], dtype=float)
                        if sustain_phase_raw is not None
                        else np.full(min_len, np.nan, dtype=float)
                    )
                    mpc_kappa_arr = (
                        np.asarray(mpc_kappa_ref[:min_len], dtype=float)
                        if mpc_kappa_ref is not None
                        else np.full(min_len, np.nan, dtype=float)
                    )
                    ref_signed = np.asarray(ref_curvature[:min_len], dtype=float)
                    mpc_bias_arr = (
                        np.asarray(mpc_bias[:min_len], dtype=float)
                        if mpc_bias is not None
                        else (mpc_kappa_arr - ref_signed)
                    )
                    mpc_feasible_mask = (
                        np.asarray(mpc_feasible_arr[:min_len], dtype=float) > 0.5
                        if mpc_feasible_arr is not None
                        else np.ones(min_len, dtype=bool)
                    )
                    mpc_fallback_mask = (
                        np.asarray(mpc_fallback_arr[:min_len], dtype=float) > 0.5
                        if mpc_fallback_arr is not None
                        else np.zeros(min_len, dtype=bool)
                    )
                    high_err = lat_abs >= 0.5
                    mild_curve = (ref_curv_abs >= 0.0015) & (ref_curv_abs <= 0.0035)
                    small_offset = road_abs <= 0.12
                    recognizer_inactive = np.array([
                        (curve_intent_state[i] not in {"ENTRY", "COMMIT"})
                        and (curve_local_state[i] not in {"ENTRY", "COMMIT"})
                        for i in range(min_len)
                    ], dtype=bool)
                    local_entry = np.array(
                        [curve_local_state[i] == "ENTRY" for i in range(min_len)],
                        dtype=bool,
                    )
                    local_rearm = np.array(
                        [curve_local_state[i] == "REARM" for i in range(min_len)],
                        dtype=bool,
                    )
                    long_look = (pp_look >= 8.0) | (ref_look >= 12.0)
                    poor_perception = (conf_arr < 0.5) | (lanes_arr < 2.0)
                    fallback_mask = fallback_arr > 0.5
                    underactivated = high_err & mild_curve & recognizer_inactive & long_look & small_offset
                    arm_ready = np.isfinite(arm_deficit_arr) & (arm_deficit_arr <= 0.01)
                    sustain_collapse = (
                        high_err
                        & mild_curve
                        & (local_entry | local_rearm)
                        & arm_ready
                        & np.isfinite(sustain_arr)
                        & (sustain_arr <= 0.12)
                    )
                    state_change = np.zeros(min_len, dtype=np.int8)
                    state_change[1:] = np.array(
                        [curve_local_state[i] != curve_local_state[i - 1] for i in range(1, min_len)],
                        dtype=np.int8,
                    )
                    transition_density = np.convolve(
                        state_change, np.ones(5, dtype=np.int8), mode="same"
                    )
                    rearm_presence = np.convolve(
                        local_rearm.astype(np.int8), np.ones(5, dtype=np.int8), mode="same"
                    )
                    rearm_cycle = (
                        sustain_collapse
                        & (transition_density >= 2)
                        & (rearm_presence >= 1)
                        & np.array([v == "state_hold" for v in blocker_arr], dtype=bool)
                    )
                    ref_safe = np.maximum(np.abs(ref_signed), 1e-6)
                    kappa_ratio = np.divide(
                        np.abs(mpc_kappa_arr),
                        ref_safe,
                        out=np.zeros_like(ref_safe),
                        where=np.isfinite(np.abs(mpc_kappa_arr)),
                    )
                    bias_cancel = (
                        high_err
                        & mild_curve
                        & mpc_feasible_mask
                        & ~mpc_fallback_mask
                        & (kappa_ratio <= 0.50)
                        & np.isfinite(mpc_bias_arr)
                        & (np.abs(mpc_bias_arr) >= 0.5 * np.abs(ref_signed))
                    )

                    high_err_count = int(np.sum(high_err))
                    m["highway_mild_curve_underactivation_rate"] = float(np.mean(underactivated))
                    preactivation_weight_arr = arr("control/curve_preactivation_authority_weight")
                    preactivation_active_arr = arr("control/curve_preactivation_authority_active")
                    if (
                        preactivation_weight_arr is not None
                        and preactivation_active_arr is not None
                    ):
                        pre_len = min(
                            len(preactivation_weight_arr),
                            len(preactivation_active_arr),
                            len(high_err),
                            len(mild_curve),
                            len(small_offset),
                            len(poor_perception),
                            len(fallback_mask),
                        )
                        pre_weight = np.asarray(preactivation_weight_arr[:pre_len], dtype=np.float64)
                        pre_active = np.asarray(preactivation_active_arr[:pre_len], dtype=np.float64) > 0.5
                        pre_high_err = high_err[:pre_len]
                        pre_mild_curve = mild_curve[:pre_len]
                        pre_small_offset = small_offset[:pre_len]
                        pre_poor_perception = poor_perception[:pre_len]
                        pre_fallback = fallback_mask[:pre_len]
                        pre_candidate = (
                            pre_high_err
                            & pre_mild_curve
                            & pre_small_offset
                            & ~pre_poor_perception
                            & ~pre_fallback
                            & np.isfinite(pre_weight)
                            & (pre_weight >= 0.35)
                        )
                        pre_missing = pre_candidate & ~pre_active
                        m["highway_preactivation_curve_authority_missing_rate"] = (
                            float(np.sum(pre_missing) / max(int(np.sum(pre_high_err)), 1))
                        )
                    local_ref_active_arr = arr("control/local_curve_reference_active")
                    active_preserve_weight_arr = arr("control/mpc_kappa_active_curve_preserve_weight")
                    curve_cap_speed_arr = arr("control/speed_governor_curve_cap_speed")
                    speed_series_arr = arr("vehicle/speed")
                    if (
                        local_ref_active_arr is not None
                        and active_preserve_weight_arr is not None
                        and curve_cap_speed_arr is not None
                        and speed_series_arr is not None
                    ):
                        active_len = min(
                            len(local_ref_active_arr),
                            len(active_preserve_weight_arr),
                            len(curve_cap_speed_arr),
                            len(speed_series_arr),
                            len(high_err),
                            len(mild_curve),
                            len(small_offset),
                            len(poor_perception),
                            len(fallback_mask),
                            len(curve_local_state),
                        )
                        local_ref_active = np.asarray(local_ref_active_arr[:active_len], dtype=np.float64) > 0.5
                        preserve_weight = np.asarray(
                            active_preserve_weight_arr[:active_len], dtype=np.float64
                        )
                        cap_speed = np.asarray(curve_cap_speed_arr[:active_len], dtype=np.float64)
                        speed_now = np.asarray(speed_series_arr[:active_len], dtype=np.float64)
                        active_high_err = high_err[:active_len]
                        active_mild_curve = mild_curve[:active_len]
                        active_small_offset = small_offset[:active_len]
                        active_poor_perception = poor_perception[:active_len]
                        active_fallback = fallback_mask[:active_len]
                        local_active = np.array(
                            [
                                curve_local_state[i] in {"ENTRY", "COMMIT"}
                                for i in range(active_len)
                            ],
                            dtype=bool,
                        )
                        active_failure = (
                            active_high_err
                            & active_mild_curve
                            & local_active
                            & local_ref_active
                            & active_small_offset
                            & ~active_poor_perception
                            & ~active_fallback
                        )
                        local_ref_shadow_only_arr = arr("control/local_curve_reference_shadow_only")
                        local_ref_raw_delta_arr = arr("control/local_curve_reference_raw_delta_m")
                        local_ref_capped_delta_arr = arr("control/local_curve_reference_capped_delta_m")
                        active_shadow_issue = np.zeros(active_len, dtype=bool)
                        if (
                            local_ref_shadow_only_arr is not None
                            and local_ref_raw_delta_arr is not None
                            and local_ref_capped_delta_arr is not None
                        ):
                            local_ref_shadow_only = (
                                np.asarray(local_ref_shadow_only_arr[:active_len], dtype=np.float64) > 0.5
                            )
                            local_ref_raw_delta = np.asarray(
                                local_ref_raw_delta_arr[:active_len], dtype=np.float64
                            )
                            local_ref_capped_delta = np.asarray(
                                local_ref_capped_delta_arr[:active_len], dtype=np.float64
                            )
                            local_ref_cap_ratio = np.divide(
                                local_ref_capped_delta,
                                local_ref_raw_delta,
                                out=np.full(active_len, np.nan, dtype=np.float64),
                                where=np.abs(local_ref_raw_delta) > 1e-6,
                            )
                            active_shadow_issue = (
                                active_failure
                                & local_ref_shadow_only
                                & np.isfinite(local_ref_raw_delta)
                                & (local_ref_raw_delta >= 0.25)
                                & np.isfinite(local_ref_cap_ratio)
                                & (local_ref_cap_ratio <= 0.10)
                            )
                        radar_candidate_present_arr = arr("vehicle/radar_fwd_candidate_present")
                        radar_reject_reason_arr = arr("vehicle/radar_fwd_reject_reason")
                        wrong_target_divergence = np.zeros(active_len, dtype=bool)
                        if (
                            radar_candidate_present_arr is not None
                            and radar_reject_reason_arr is not None
                            and local_ref_raw_delta_arr is not None
                        ):
                            radar_candidate_present = (
                                np.asarray(radar_candidate_present_arr[:active_len], dtype=np.float64)
                                > 0.5
                            )
                            radar_reject_reason = np.asarray(
                                [
                                    s.decode("utf-8", errors="ignore") if isinstance(s, (bytes, np.bytes_)) else str(s)
                                    for s in radar_reject_reason_arr[:active_len]
                                ],
                                dtype=object,
                            )
                            local_ref_raw_delta = np.asarray(
                                local_ref_raw_delta_arr[:active_len], dtype=np.float64
                            )
                            wrong_target_divergence = (
                                active_failure
                                & radar_candidate_present
                                & np.array(
                                    [
                                        radar_reject_reason[i] in {"wrong_lane", "opposite_direction"}
                                        for i in range(active_len)
                                    ],
                                    dtype=bool,
                                )
                                & np.isfinite(local_ref_raw_delta)
                                & (local_ref_raw_delta >= 0.75)
                            )
                        active_preserve_low = (
                            active_failure
                            & ~active_shadow_issue
                            & np.isfinite(preserve_weight)
                            & (preserve_weight <= 0.25)
                        )
                        active_cap_ineffective = (
                            active_failure
                            & ~active_shadow_issue
                            & (
                                (~np.isfinite(cap_speed))
                                | (~np.isfinite(speed_now))
                                | (cap_speed <= 0.0)
                                | (cap_speed >= (speed_now - 0.20))
                            )
                        )
                        active_issue = active_failure & ~active_shadow_issue & (
                            active_preserve_low | active_cap_ineffective
                        )
                        m["local_curve_reference_shadow_insufficient_rate"] = (
                            float(np.sum(active_shadow_issue) / max(int(np.sum(active_high_err)), 1))
                        )
                        m["wrong_target_distractor_reference_divergence_rate"] = (
                            float(np.sum(wrong_target_divergence) / max(int(np.sum(active_high_err)), 1))
                        )
                        m["wrong_target_straight_reference_drift_rate"] = float(
                            summary.get("wrong_target_contract", {}).get(
                                "straight_reference_drift_rate_pct",
                                0.0,
                            )
                            or 0.0
                        ) / 100.0
                        m["ego_lane_contract_invalid_rate"] = float(
                            summary.get("ego_lane_contract", {}).get(
                                "selected_vs_ego_cross_track_mismatch_rate_pct",
                                0.0,
                            )
                            or 0.0
                        ) / 100.0
                        m["high_speed_mild_curve_active_authority_insufficient_rate"] = (
                            float(np.sum(active_issue) / max(int(np.sum(active_high_err)), 1))
                        )
                        m["active_mild_curve_preserve_speed_gated_rate"] = float(
                            summary.get("highway_mild_curve_contract", {}).get(
                                "active_mild_curve_authority_speed_gated_on_high_error_rate",
                                0.0,
                            ) or 0.0
                        ) / 100.0
                    m["highway_mild_curve_reference_geometry_mismatch_on_high_error_rate"] = (
                        float(np.sum(high_err & small_offset) / max(high_err_count, 1))
                    )
                    m["highway_mild_curve_transport_fallback_overlap_on_high_error_rate"] = (
                        float(np.sum(high_err & fallback_mask) / max(high_err_count, 1))
                    )
                    m["highway_mild_curve_poor_perception_overlap_on_high_error_rate"] = (
                        float(np.sum(high_err & poor_perception) / max(high_err_count, 1))
                    )
                    m["highway_mild_curve_recognizer_inactive_on_high_error_rate"] = (
                        float(np.sum(high_err & recognizer_inactive) / max(high_err_count, 1))
                    )
                    m["highway_mild_curve_long_lookahead_on_high_error_rate"] = (
                        float(np.sum(high_err & long_look) / max(high_err_count, 1))
                    )
                    m["curve_sustain_collapse_rearm_cycle_rate"] = (
                        float(np.sum(rearm_cycle) / max(high_err_count, 1))
                    )
                    m["mpc_curvature_bias_cancellation_rate"] = (
                        float(np.sum(bias_cancel) / max(high_err_count, 1))
                    )
                    mpc_gt_at_car = arr("control/mpc_gt_cross_track_at_car_m")
                    mpc_gt_vehicle = arr("control/mpc_gt_cross_track_vehicle_frame_at_car_m")
                    if mpc_gt_vehicle is None:
                        mpc_gt_vehicle = mpc_gt_at_car
                    mpc_gt_road = arr("control/mpc_gt_cross_track_road_frame_at_car_m")
                    mpc_gt_lookahead = arr("control/mpc_gt_cross_track_lookahead_m")
                    if mpc_gt_at_car is not None and mpc_gt_lookahead is not None:
                        n_gt = min(len(mpc_gt_at_car), len(mpc_gt_lookahead), len(high_err))
                        if mpc_gt_vehicle is not None:
                            n_gt = min(n_gt, len(mpc_gt_vehicle))
                        if mpc_gt_road is not None:
                            n_gt = min(n_gt, len(mpc_gt_road))
                        gt_at_car = np.abs(np.asarray(mpc_gt_at_car[:n_gt], dtype=np.float64))
                        gt_vehicle = (
                            np.abs(np.asarray(mpc_gt_vehicle[:n_gt], dtype=np.float64))
                            if mpc_gt_vehicle is not None
                            else gt_at_car.copy()
                        )
                        gt_road = (
                            np.abs(np.asarray(mpc_gt_road[:n_gt], dtype=np.float64))
                            if mpc_gt_road is not None
                            else None
                        )
                        gt_lookahead = np.abs(np.asarray(mpc_gt_lookahead[:n_gt], dtype=np.float64))
                        high_err_gt = high_err[:n_gt]
                        semantic_mismatch = (
                            high_err_gt
                            & (gt_at_car <= 0.12)
                            & (gt_lookahead >= 0.50)
                        )
                        m["mpc_gt_cross_track_semantic_mismatch_rate"] = (
                            float(np.sum(semantic_mismatch) / max(int(np.sum(high_err_gt)), 1))
                        )
                        if gt_road is not None:
                            vehicle_frame_semantic = (
                                high_err_gt
                                & (gt_vehicle >= 0.50)
                                & (gt_road <= 0.12)
                                & (np.abs(gt_vehicle - gt_road) >= 0.35)
                            )
                            m["mpc_gt_cross_track_vehicle_frame_semantic_mismatch_rate"] = (
                                float(np.sum(vehicle_frame_semantic) / max(int(np.sum(high_err_gt)), 1))
                            )
                        road_offset = arr("vehicle/road_frame_lane_center_offset")
                        if road_offset is not None:
                            n_abs = min(n_gt, len(road_offset))
                            road_abs = np.abs(np.asarray(road_offset[:n_abs], dtype=np.float64))
                            high_err_abs = high_err[:n_abs]
                            absolute_mismatch = (
                                high_err_abs
                                & (gt_at_car[:n_abs] >= 1.0)
                                & (road_abs <= 0.12)
                            )
                            m["mpc_gt_cross_track_absolute_coordinate_mismatch_rate"] = (
                                float(np.sum(absolute_mismatch) / max(int(np.sum(high_err_abs)), 1))
                            )

            # Speed below target rate
            _speed = arr("vehicle/speed")
            if _speed is not None:
                m["speed_below_target_rate"] = float(
                    np.mean(_speed < 10.0)
                )

            # ACC metrics (Step 5)
            acc_active_raw = arr("vehicle/acc_active")
            if acc_active_raw is not None:
                acc_active_arr = acc_active_raw[:n].astype(float)
                acc_active_pct = float(np.mean(acc_active_arr > 0.5))
                m["acc_active"] = acc_active_pct >= 0.10
                if m["acc_active"]:
                    acc_mask = acc_active_arr > 0.5
                    m["acc_active_pct"] = acc_active_pct * 100.0

                    ttc_raw = arr("vehicle/acc_ttc_s")
                    if ttc_raw is not None:
                        ttc_arr = ttc_raw[:n].astype(float)
                        ttc_acc = ttc_arr[acc_mask & np.isfinite(ttc_arr)]
                        if ttc_acc.size > 0:
                            m["acc_ttc_warning_pct"] = float(np.mean(ttc_acc < 2.5) * 100.0)

                    dist_raw = arr("vehicle/radar_fwd_distance_m")
                    if dist_raw is not None:
                        dist_arr = dist_raw[:n].astype(float)
                        nm_frames = acc_mask & (dist_arr > 0.0) & (dist_arr < 2.0)
                        run_nm, nm_count = 0, 0
                        for f_flag in nm_frames:
                            if f_flag:
                                run_nm += 1
                                if run_nm == 3:
                                    nm_count += 1
                            else:
                                run_nm = 0
                        m["acc_near_miss_events"] = nm_count

                    gap_err_raw = arr("vehicle/acc_gap_error_m")
                    if gap_err_raw is not None:
                        ge_arr = gap_err_raw[:n].astype(float)
                        ge_acc = ge_arr[acc_mask & np.isfinite(ge_arr)]
                        if ge_acc.size > 0:
                            m["acc_gap_rmse_m"] = float(np.sqrt(np.mean(ge_acc ** 2)))
                            # Sign changes per minute (hunting indicator)
                            sign_changes = int(np.sum(np.diff(np.sign(ge_acc)) != 0))
                            duration_min = max(1.0, len(ge_acc) / 30.0 / 60.0)
                            m["acc_gap_sign_changes_per_min"] = sign_changes / duration_min

                    detected_raw = arr("vehicle/radar_fwd_detected")
                    if detected_raw is not None:
                        det_arr = detected_raw[:n].astype(float)
                        lead_frames = acc_mask
                        if np.any(lead_frames):
                            m["acc_detection_rate"] = float(np.mean(det_arr[lead_frames] > 0.5))
            else:
                m["acc_active"] = False

            # Inter-frame control extrapolation metrics
            if_active_raw = arr("control/interframe_active")
            if if_active_raw is not None:
                if_arr = if_active_raw[:n].astype(float)
                if_mask = if_arr > 0.5
                m["interframe_active_pct"] = float(np.mean(if_mask) * 100.0)

                if np.any(if_mask):
                    # Check if inter-frame at max updates consistently
                    if_updates = arr("control/interframe_updates_this_cycle")
                    if if_updates is not None:
                        up_arr = if_updates[:n].astype(float)
                        # Frames where inter-frame was active and at max (3)
                        at_max = if_mask & (up_arr >= 3.0)
                        if_active_count = max(1, int(np.sum(if_mask)))
                        m["interframe_at_max_pct"] = float(np.sum(at_max) / if_active_count * 100.0)

                    # Rate ratio: effective rate vs target (camera × 4)
                    if_total_arr = arr("control/interframe_total_count")
                    _ts = control_ts if control_ts is not None else arr("control/timestamps")
                    if if_total_arr is not None and len(if_total_arr) > 0:
                        total_if = int(if_total_arr[n - 1]) if n > 0 else 0
                        # Span, not the last stamp: the recorded clock starts at ~3 s and unity_time at Unity boot.
                        duration_s = float(_ts[n - 1] - _ts[0]) if _ts is not None and n > 1 and len(_ts) >= n else 1.0
                        if duration_s > 0:
                            eff_hz = (n + total_if) / duration_s
                            cam_hz = n / duration_s
                            target_hz = cam_hz * 4.0 if cam_hz > 0 else 30.0
                            m["interframe_rate_ratio"] = eff_hz / target_hz if target_hz > 0 else 1.0

                    # e_lat divergence: compare interframe_last_e_lat to next-frame mpc_e_lat
                    if_e_lat = arr("control/interframe_last_e_lat")
                    mpc_e_lat = arr("control/mpc_e_lat")
                    if if_e_lat is not None and mpc_e_lat is not None:
                        if_el = if_e_lat[:n].astype(float)
                        mpc_el = mpc_e_lat[:n].astype(float)
                        # Compare inter-frame e_lat to NEXT camera frame's mpc_e_lat
                        divergence = np.abs(if_el[:-1] - mpc_el[1:])[if_mask[:-1]]
                        if len(divergence) > 0:
                            m["interframe_e_lat_divergence_mean"] = float(np.mean(divergence))

            # === Recovery term diagnostics (project_recovery_mode_post_limiter.md) ===
            # Two aggregate metrics used by the recovery_signal_disagreement pattern:
            #   recovery_term_active_rate  — fraction of frames with weight > 0.01
            #   recovery_at_car_source_rate — of frames where the term is active,
            #     fraction where at_car dominated lookahead as the driving signal.
            # A high at_car dominance + low analyzer lateral RMSE is the R15-hairpin
            # "signals disagree" regime — it tells the next investigator to check
            # the lookahead-vs-at-car projection, not the controller tuning.
            weight = arr("control/lateral_error_recovery_smoothstep_weight")
            source = arr("control/lateral_error_recovery_e_lat_source")
            if weight is not None:
                active_mask = weight > 0.01
                active_count = int(np.sum(active_mask))
                m["recovery_term_active_rate"] = float(active_count / max(1, len(weight)))
                if source is not None and active_count > 0:
                    # S16 fixed-string HDF5 dataset — compare as bytes.
                    src_active = source[active_mask]
                    at_car_flag = np.array(
                        [bytes(s).rstrip(b"\x00").rstrip() == b"at_car" for s in src_active]
                    )
                    m["recovery_at_car_source_rate"] = float(np.mean(at_car_flag))
                else:
                    m["recovery_at_car_source_rate"] = 0.0

        return m

    def _match_patterns(self, metrics: dict) -> list:
        """Check all patterns against extracted metrics. Return sorted matches."""
        matches = []
        n = metrics.get("total_frames", 1) or 1
        rate_key_map = {
            "perc_stale_cascade":    "stale_rate",
            "perc_low_confidence":   "stale_rate",
            "perc_single_lane_only": "single_lane_rate",
            "traj_ref_rate_clamped": "ref_rate_clamp_rate",
            "traj_short_lookahead":  "short_lookahead_rate",
            "mpc_infeasible_burst":  "mpc_infeasible_rate",
            "mpc_solve_time_budget": "mpc_solve_p95_ms",
            "mpc_fallback_cascade":  "mpc_fallback_rate",
            "mpc_regime_chatter":    "mpc_regime_changes_per_min",
            "mpc_heading_error_exceeds_model": "mpc_heading_error_p95",
            "mpc_kappa_ref_mismatch": "mpc_kappa_divergence_p95",
            "nmpc_infeasible_burst":  "nmpc_infeasible_rate",
            "nmpc_solve_time_budget": "nmpc_solve_p95_ms",
            "nmpc_fallback_cascade":  "nmpc_fallback_rate",
            "heading_gate_stuck_on_curve": "heading_suppression_rate_on_curves",
            "grade_overspeed_downhill": "downhill_overspeed_rate",
            "grade_compensation_missing": "grade_comp_active_rate",
            "grade_mpc_infeasible": "mpc_infeasible_rate",
            "grade_throttle_budget_starved": "grade_throttle_budget_min",
            "grade_planner_false_cap": "planner_false_cap_rate",
            "grade_lateral_osc_growth": "grade_osc_growth",
            "grade_perception_dropout": "grade_perception_conf_ratio",
            "grade_throttle_saturated": "grade_throttle_sat_rate",
            "mpc_steering_oscillation": "mpc_steering_osc_rate",
            "gt_boundary_corrupt": "gt_boundary_corrupt_frames",
            "highway_mild_curve_underactivation": "highway_mild_curve_underactivation_rate",
            "highway_preactivation_curve_authority_missing": "highway_preactivation_curve_authority_missing_rate",
            "ego_lane_contract_invalid": "ego_lane_contract_invalid_rate",
            "local_curve_reference_shadow_insufficient": "local_curve_reference_shadow_insufficient_rate",
            "wrong_target_distractor_reference_divergence": "wrong_target_distractor_reference_divergence_rate",
            "wrong_target_straight_reference_drift": "wrong_target_straight_reference_drift_rate",
            "high_speed_mild_curve_active_authority_insufficient": "high_speed_mild_curve_active_authority_insufficient_rate",
            "active_mild_curve_preserve_speed_gated": "active_mild_curve_preserve_speed_gated_rate",
            "mpc_gt_cross_track_semantic_mismatch": "mpc_gt_cross_track_semantic_mismatch_rate",
            "mpc_gt_cross_track_vehicle_frame_semantic_mismatch": "mpc_gt_cross_track_vehicle_frame_semantic_mismatch_rate",
            "mpc_gt_cross_track_absolute_coordinate_mismatch": "mpc_gt_cross_track_absolute_coordinate_mismatch_rate",
            "tire_saturation": "tire_saturation_rate",
            "tire_ekf_divergence": "tire_ekf_divergence_rate",
            "tire_understeer_anomaly": "tire_understeer_gradient_max",
            "perc_blind_no_detection": "blind_perception_rate",
            "false_curve_anticipation": "false_curve_anticipation_rate",
            "nmpc_low_speed_fallback": "nmpc_low_speed_fallback_rate",
            "velocity_profile_overspeed": "velocity_profile_overspeed_rate",
            "velocity_profile_underspeed": "velocity_profile_underspeed_rate",
            "non_owner_limiter_binding": "non_owner_limiter_binding_rate",
        }
        for pat in PATTERNS:
            try:
                fired = pat["check"](metrics)
            except Exception:
                fired = False
            if not fired:
                continue
            rate = metrics.get(rate_key_map.get(pat["id"], ""), 0.0) or (1 / n)
            matches.append(PatternMatch(
                pattern_id=pat["id"],
                name=pat["name"],
                severity=pat["severity"],
                occurrences=max(1, int(n * rate)),
                pct_of_recording=rate,
                # .get: eight grade/regime patterns ship without code_pointer / config_lever; indexing them killed the whole
                # triage report on any recording where one fired (hill goldens, 2026-11-03 — second swallowed-backend instance).
                code_pointer=pat.get("code_pointer", ""),
                config_lever=pat.get("config_lever", ""),
                fix_hint=pat.get("fix_hint", ""),
                example_frames=[],
            ))
        matches.sort(key=lambda m: (SEVERITY_ORDER[m.severity], -m.occurrences))
        return matches

    def _build_checklist(self, matches: list) -> list:
        return [f"{i}. [{m.config_lever}] {m.fix_hint}"
                for i, m in enumerate(matches, 1)]

    def _compute_attribution(self, health_summary: dict) -> dict:
        """Attribution = per-layer fraction of unhealthy frames, normalized to 1.0."""
        raw = {
            layer: health_summary.get(layer, {}).get("pct_unhealthy", 0.0)
            for layer in ("perception", "trajectory", "control")
        }
        total = sum(raw.values())
        if total < 1e-9:
            return {"perception": 0.33, "trajectory": 0.33, "control": 0.34}
        return {k: round(v / total, 3) for k, v in raw.items()}

    def _overall_health(self, health_summary: dict) -> float:
        scores = [health_summary.get(layer, {}).get("mean_score", 0.8)
                  for layer in ("perception", "trajectory", "control")]
        return float(np.mean(scores))

    def _get_layer_health_summary(self) -> dict:
        from backend.layer_health import LayerHealthAnalyzer
        return LayerHealthAnalyzer(self.path).compute()["summary"]

    def _get_stale_events(self) -> dict:
        from backend.blame_tracer import BlameTracer
        data = BlameTracer(self.path).find_stale_propagation()
        # Exclude benign stale reasons that reflect designed backup-hold behaviour.
        filtered = [ev for ev in data.get('events', [])
                    if ev.get('stale_reason', '') not in BENIGN_STALE_REASONS]
        return {'event_count': len(filtered), 'events': filtered}

    def _frame_count(self, f: h5py.File) -> int:
        for key in ("vehicle/timestamp", "control/steering", "perception/confidence"):
            if key in f:
                return len(f[key])
        return 0
