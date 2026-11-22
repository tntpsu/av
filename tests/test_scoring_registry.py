"""
Guard tests for tools/scoring_registry.py — T-073.

Hard-asserts every constant value to catch accidental edits.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from scoring_registry import (
    ACCEL_P95_GATE_MPS2,
    JERK_P95_GATE_MPS3,
    LATERAL_P95_GATE_M,
    CENTERED_PCT_MIN,
    CENTERED_BAND_M,
    STEERING_JERK_GATE,
    OUT_OF_LANE_THRESHOLD_M,
    CATASTROPHIC_ERROR_M,
    MIN_CONSECUTIVE_OOL,
    CURVATURE_FLOOR_COEFF,
    STEERING_JERK_PENALTY_CAP,
    HEADING_PENALTY_FLOOR_DEG,
    PERCEPTION_CONF_FLOOR,
    TRAJ_REF_ERROR_MAX_M,
    CTRL_LATERAL_ERROR_MAX,
    CTRL_JERK_GATE,
    LOOKAHEAD_MIN_M,
    LOOKAHEAD_MAX_M,
    JERK_ALERT_MPS3,
    CTRL_JERK_ALERT,
    LOOKAHEAD_CONCERN_M,
    MPC_SOLVE_TIME_BUDGET_MS,
    MPC_SOLVE_TIME_ALERT_MS,
    MPC_SOLVE_TIME_P95_MS_GATE,
    MPC_SOLVE_TIME_MARGINAL_MS,
    MPC_INFEASIBILITY_RATE_GATE,
    MPC_FALLBACK_RATE_GATE,
    MPC_REGIME_CHATTER_PER_MIN,
    MPC_STEERING_OSC_RATE_GATE,
    MPC_HEADING_ERROR_P95_RAD,
    MPC_MIN_SPEED_DEFAULT_MPS,
    MPC_MAX_CURVATURE_DEFAULT,
    BENIGN_STALE_REASONS,
    COMFORT_GATES,
    GRADE_MAX_SAFE_PCT,
    GRADE_EMA_ALPHA,
    GRADE_CLAMP_RAD,
    DOWNHILL_SPEED_MARGIN_MPS,
    GRADE_FF_GAIN_DEFAULT,
    GRADE_FF_GAIN_UNITY,
    GRADE_THROTTLE_BUDGET_MIN_RATIO,
    GRADE_THROTTLE_SATURATION_RATE,
    GRADE_JERK_RELAXATION_GAIN,
    GRADE_STEERING_DAMPING_GAIN,
    GRADE_TRANSITION_BLEND_M,
)


# ── Value guard tests ────────────────────────────────────────────────────────

class TestComfortGateConstants:
    def test_accel_p95_gate(self):
        assert ACCEL_P95_GATE_MPS2 == 3.0

    def test_jerk_p95_gate(self):
        assert JERK_P95_GATE_MPS3 == 6.0

    def test_lateral_p95_gate(self):
        assert LATERAL_P95_GATE_M == 0.40

    def test_centered_pct_min(self):
        assert CENTERED_PCT_MIN == 70.0

    def test_centered_band(self):
        assert CENTERED_BAND_M == 0.5

    def test_steering_jerk_gate(self):
        assert STEERING_JERK_GATE == 20.0


class TestSafetyConstants:
    def test_out_of_lane_threshold(self):
        assert OUT_OF_LANE_THRESHOLD_M == 0.5

    def test_catastrophic_error(self):
        assert CATASTROPHIC_ERROR_M == 2.0

    def test_min_consecutive_ool(self):
        assert MIN_CONSECUTIVE_OOL == 10


class TestScoringPenaltyConstants:
    def test_curvature_floor_coeff(self):
        assert CURVATURE_FLOOR_COEFF == 3.0

    def test_steering_jerk_penalty_cap(self):
        assert STEERING_JERK_PENALTY_CAP == 18.0

    def test_heading_penalty_floor(self):
        assert HEADING_PENALTY_FLOOR_DEG == 10.0


class TestLayerHealthConstants:
    def test_perception_conf_floor(self):
        assert PERCEPTION_CONF_FLOOR == 0.1

    def test_traj_ref_error_max(self):
        assert TRAJ_REF_ERROR_MAX_M == 2.0

    def test_ctrl_lateral_error_max(self):
        assert CTRL_LATERAL_ERROR_MAX == 2.0

    def test_ctrl_jerk_gate(self):
        assert CTRL_JERK_GATE == 6.0

    def test_lookahead_min(self):
        assert LOOKAHEAD_MIN_M == 5.0

    def test_lookahead_max(self):
        assert LOOKAHEAD_MAX_M == 25.0


class TestDerivedConstants:
    def test_jerk_alert_is_75pct_of_gate(self):
        assert JERK_ALERT_MPS3 == JERK_P95_GATE_MPS3 * 0.75

    def test_ctrl_jerk_alert_alias(self):
        assert CTRL_JERK_ALERT == JERK_ALERT_MPS3

    def test_lookahead_concern(self):
        assert LOOKAHEAD_CONCERN_M == 8.0


class TestMPCConstants:
    def test_solve_time_budget(self):
        assert MPC_SOLVE_TIME_BUDGET_MS == 5.0

    def test_solve_time_alert(self):
        assert MPC_SOLVE_TIME_ALERT_MS == 8.0

    def test_solve_time_p95_gate(self):
        assert MPC_SOLVE_TIME_P95_MS_GATE == 5.0

    def test_solve_time_marginal(self):
        assert MPC_SOLVE_TIME_MARGINAL_MS == 3.0

    def test_infeasibility_rate_gate(self):
        assert MPC_INFEASIBILITY_RATE_GATE == 0.005

    def test_fallback_rate_gate(self):
        assert MPC_FALLBACK_RATE_GATE == 0.005

    def test_regime_chatter_per_min(self):
        assert MPC_REGIME_CHATTER_PER_MIN == 6.0

    def test_steering_osc_rate_gate(self):
        assert MPC_STEERING_OSC_RATE_GATE == 0.30

    def test_heading_error_p95_rad(self):
        assert MPC_HEADING_ERROR_P95_RAD == 0.25

    def test_min_speed_default(self):
        assert MPC_MIN_SPEED_DEFAULT_MPS == 3.0

    def test_max_curvature_default(self):
        assert MPC_MAX_CURVATURE_DEFAULT == 0.020


class TestBenignStaleReasons:
    def test_is_frozenset(self):
        assert isinstance(BENIGN_STALE_REASONS, frozenset)

    def test_contains_left_lane_low_vis(self):
        assert "left_lane_low_visibility" in BENIGN_STALE_REASONS


class TestComfortGatesDict:
    def test_keys(self):
        expected_keys = {
            "accel_p95_filtered_max",
            "commanded_jerk_p95_max",
            "lateral_p95_max",
            "centered_pct_min",
            "out_of_lane_events_max",
            "emergency_stops_max",
            "steering_jerk_max_max",
        }
        assert set(COMFORT_GATES.keys()) == expected_keys

    def test_values_match_constants(self):
        assert COMFORT_GATES["accel_p95_filtered_max"] == ACCEL_P95_GATE_MPS2
        assert COMFORT_GATES["commanded_jerk_p95_max"] == JERK_P95_GATE_MPS3
        assert COMFORT_GATES["lateral_p95_max"] == LATERAL_P95_GATE_M
        assert COMFORT_GATES["centered_pct_min"] == CENTERED_PCT_MIN
        assert COMFORT_GATES["out_of_lane_events_max"] == 0
        assert COMFORT_GATES["emergency_stops_max"] == 0
        assert COMFORT_GATES["steering_jerk_max_max"] == STEERING_JERK_GATE


class TestGradeConstants:
    def test_grade_max_safe_pct(self):
        assert GRADE_MAX_SAFE_PCT == 10.0

    def test_grade_ema_alpha(self):
        assert GRADE_EMA_ALPHA == 0.3

    def test_grade_clamp_rad(self):
        assert GRADE_CLAMP_RAD == 0.15

    def test_downhill_speed_margin(self):
        assert DOWNHILL_SPEED_MARGIN_MPS == 1.0

    def test_grade_ff_gain_default(self):
        assert GRADE_FF_GAIN_DEFAULT == 1.8

    def test_grade_ff_gain_unity(self):
        assert GRADE_FF_GAIN_UNITY == 1.8

    def test_grade_throttle_budget_min_ratio(self):
        from scoring_registry import GRADE_THROTTLE_BUDGET_MIN_RATIO
        assert GRADE_THROTTLE_BUDGET_MIN_RATIO == 0.5

    def test_grade_throttle_saturation_rate(self):
        from scoring_registry import GRADE_THROTTLE_SATURATION_RATE
        assert GRADE_THROTTLE_SATURATION_RATE == 0.10

    def test_grade_jerk_relaxation_gain(self):
        from scoring_registry import GRADE_JERK_RELAXATION_GAIN
        assert GRADE_JERK_RELAXATION_GAIN == 2.0

    def test_grade_steering_damping_gain(self):
        from scoring_registry import GRADE_STEERING_DAMPING_GAIN
        assert GRADE_STEERING_DAMPING_GAIN == 5.0

    def test_grade_transition_blend_m(self):
        from scoring_registry import GRADE_TRANSITION_BLEND_M
        assert GRADE_TRANSITION_BLEND_M == 3.0


class TestInterframeConstants:
    def test_interframe_stale_gt_threshold_ms(self):
        from scoring_registry import INTERFRAME_STALE_GT_THRESHOLD_MS
        assert INTERFRAME_STALE_GT_THRESHOLD_MS == 50.0

    def test_interframe_e_lat_divergence_threshold_m(self):
        from scoring_registry import INTERFRAME_E_LAT_DIVERGENCE_THRESHOLD_M
        assert INTERFRAME_E_LAT_DIVERGENCE_THRESHOLD_M == 0.2

    def test_interframe_max_updates_per_cycle(self):
        from scoring_registry import INTERFRAME_MAX_UPDATES_PER_CYCLE
        assert INTERFRAME_MAX_UPDATES_PER_CYCLE == 3


class TestLeffConstants:
    def test_leff_nominal(self):
        from scoring_registry import LEFF_NOMINAL_M
        assert LEFF_NOMINAL_M == 2.5

    def test_leff_bounds_min(self):
        from scoring_registry import LEFF_BOUNDS_MIN_M
        assert LEFF_BOUNDS_MIN_M == 1.5

    def test_leff_bounds_max(self):
        from scoring_registry import LEFF_BOUNDS_MAX_M
        assert LEFF_BOUNDS_MAX_M == 8.0

    def test_leff_excitation_threshold(self):
        from scoring_registry import LEFF_EXCITATION_THRESHOLD
        assert LEFF_EXCITATION_THRESHOLD == 0.01


class TestTireConstants:
    def test_tire_cf_nominal(self):
        from scoring_registry import TIRE_CF_NOMINAL
        assert TIRE_CF_NOMINAL == 40000.0

    def test_tire_cr_nominal(self):
        from scoring_registry import TIRE_CR_NOMINAL
        assert TIRE_CR_NOMINAL == 40000.0

    def test_tire_cf_bounds_min(self):
        from scoring_registry import TIRE_CF_BOUNDS_MIN
        assert TIRE_CF_BOUNDS_MIN == 15000.0

    def test_tire_cf_bounds_max(self):
        from scoring_registry import TIRE_CF_BOUNDS_MAX
        assert TIRE_CF_BOUNDS_MAX == 80000.0

    def test_tire_cr_bounds_min(self):
        from scoring_registry import TIRE_CR_BOUNDS_MIN
        assert TIRE_CR_BOUNDS_MIN == 15000.0

    def test_tire_cr_bounds_max(self):
        from scoring_registry import TIRE_CR_BOUNDS_MAX
        assert TIRE_CR_BOUNDS_MAX == 80000.0

    def test_tire_slip_angle_linear_max(self):
        from scoring_registry import TIRE_SLIP_ANGLE_LINEAR_MAX_RAD
        assert TIRE_SLIP_ANGLE_LINEAR_MAX_RAD == 0.087

    def test_tire_slip_angle_saturation(self):
        from scoring_registry import TIRE_SLIP_ANGLE_SATURATION_RAD
        assert TIRE_SLIP_ANGLE_SATURATION_RAD == 0.15

    def test_tire_ekf_innovation_p95_gate(self):
        from scoring_registry import TIRE_EKF_INNOVATION_P95_GATE
        assert TIRE_EKF_INNOVATION_P95_GATE == 0.05

    def test_tire_ekf_innovation_divergence(self):
        from scoring_registry import TIRE_EKF_INNOVATION_DIVERGENCE
        assert TIRE_EKF_INNOVATION_DIVERGENCE == 0.15

    def test_tire_ekf_imu_yaw_rate_p95_gate(self):
        from scoring_registry import TIRE_EKF_IMU_YAW_RATE_P95_GATE
        assert TIRE_EKF_IMU_YAW_RATE_P95_GATE == 0.30

    def test_tire_ekf_imu_signal_presence_gate(self):
        from scoring_registry import TIRE_EKF_IMU_SIGNAL_PRESENCE_GATE
        assert TIRE_EKF_IMU_SIGNAL_PRESENCE_GATE == 0.95

    def test_tire_understeer_gradient_nominal(self):
        from scoring_registry import TIRE_UNDERSTEER_GRADIENT_NOMINAL
        assert TIRE_UNDERSTEER_GRADIENT_NOMINAL == 0.002

    def test_tire_understeer_gradient_max(self):
        from scoring_registry import TIRE_UNDERSTEER_GRADIENT_MAX
        assert TIRE_UNDERSTEER_GRADIENT_MAX == 0.01


class TestVehicleGeometryConstants:
    def test_vehicle_lf_min(self):
        from scoring_registry import VEHICLE_LF_MIN_M
        assert VEHICLE_LF_MIN_M == 0.5

    def test_vehicle_lf_max(self):
        from scoring_registry import VEHICLE_LF_MAX_M
        assert VEHICLE_LF_MAX_M == 3.0

    def test_vehicle_lr_min(self):
        from scoring_registry import VEHICLE_LR_MIN_M
        assert VEHICLE_LR_MIN_M == 0.5

    def test_vehicle_lr_max(self):
        from scoring_registry import VEHICLE_LR_MAX_M
        assert VEHICLE_LR_MAX_M == 3.0

    def test_vehicle_mass_min(self):
        from scoring_registry import VEHICLE_MASS_MIN_KG
        assert VEHICLE_MASS_MIN_KG == 500.0

    def test_vehicle_mass_max(self):
        from scoring_registry import VEHICLE_MASS_MAX_KG
        assert VEHICLE_MASS_MAX_KG == 5000.0

    def test_vehicle_iz_min(self):
        from scoring_registry import VEHICLE_IZ_MIN_KGMM
        assert VEHICLE_IZ_MIN_KGMM == 200.0

    def test_vehicle_iz_max(self):
        from scoring_registry import VEHICLE_IZ_MAX_KGMM
        assert VEHICLE_IZ_MAX_KGMM == 10000.0

    def test_geometry_override_frame_deadline(self):
        from scoring_registry import GEOMETRY_OVERRIDE_FRAME_DEADLINE
        assert GEOMETRY_OVERRIDE_FRAME_DEADLINE == 30


class TestOscillationAmplitudeGrowthConstants:
    def test_threshold(self):
        from scoring_registry import OSCILLATION_AMPLITUDE_GROWTH_THRESHOLD_MPS
        assert OSCILLATION_AMPLITUDE_GROWTH_THRESHOLD_MPS == 0.001

    def test_scale(self):
        from scoring_registry import OSCILLATION_AMPLITUDE_GROWTH_SCALE
        assert OSCILLATION_AMPLITUDE_GROWTH_SCALE == 5000.0

    def test_max_penalty(self):
        from scoring_registry import OSCILLATION_AMPLITUDE_GROWTH_MAX_PENALTY
        assert OSCILLATION_AMPLITUDE_GROWTH_MAX_PENALTY == 15.0


class TestACCEmergencyExemption:
    """Guard the emergency-state comfort exemption introduced for ACC IDM plumbing."""

    def test_emergency_states_is_frozenset(self):
        from scoring_registry import EMERGENCY_ACC_STATES
        assert isinstance(EMERGENCY_ACC_STATES, frozenset)

    def test_emergency_states_membership(self):
        from scoring_registry import EMERGENCY_ACC_STATES
        assert EMERGENCY_ACC_STATES == frozenset({
            "EMERGENCY_BRAKE", "TTC_ESTOP", "COLLAPSED_GAP_STOP",
        })

    def test_accel_emergency_gate_matches_idm_floor(self):
        from scoring_registry import ACCEL_P95_EMERGENCY_GATE_MPS2
        assert ACCEL_P95_EMERGENCY_GATE_MPS2 == 12.0

    def test_jerk_emergency_gate_is_twice_nominal(self):
        from scoring_registry import (
            JERK_P95_EMERGENCY_GATE_MPS3,
            JERK_P95_GATE_MPS3,
        )
        assert JERK_P95_EMERGENCY_GATE_MPS3 == 12.0
        # Emergency gate strictly looser than nominal — otherwise exemption is meaningless.
        assert JERK_P95_EMERGENCY_GATE_MPS3 > JERK_P95_GATE_MPS3

    def test_acc_jerk_emergency_gate_strictly_looser_than_follow_gate(self):
        from scoring_registry import (
            ACC_JERK_P95_EMERGENCY_GATE_MPS3,
            ACC_JERK_P95_GATE_MPS3,
        )
        # 2026-11-03: uniform differentiation grid (T-METRIC-ACC-JERK-CADENCE-JITTER); was 37.5/15.0 on the recorded grid, 10.0/4.0 synthetic clock
        assert ACC_JERK_P95_EMERGENCY_GATE_MPS3 == 15.0
        assert ACC_JERK_P95_EMERGENCY_GATE_MPS3 == 2.5 * ACC_JERK_P95_GATE_MPS3
        assert ACC_JERK_P95_EMERGENCY_GATE_MPS3 > ACC_JERK_P95_GATE_MPS3

    def test_accel_emergency_gate_strictly_looser_than_nominal(self):
        from scoring_registry import (
            ACCEL_P95_EMERGENCY_GATE_MPS2,
            ACCEL_P95_GATE_MPS2,
        )
        assert ACCEL_P95_EMERGENCY_GATE_MPS2 > ACCEL_P95_GATE_MPS2

    def test_is_emergency_acc_state_accepts_exempt_states(self):
        from scoring_registry import is_emergency_acc_state
        assert is_emergency_acc_state("EMERGENCY_BRAKE") is True
        assert is_emergency_acc_state("TTC_ESTOP") is True
        assert is_emergency_acc_state("COLLAPSED_GAP_STOP") is True

    def test_is_emergency_acc_state_rejects_nominal_states(self):
        from scoring_registry import is_emergency_acc_state
        assert is_emergency_acc_state("ACC_ACTIVE") is False
        assert is_emergency_acc_state("CUTOUT") is False
        assert is_emergency_acc_state("DISABLED") is False

    def test_is_emergency_acc_state_tolerates_none_and_blank(self):
        from scoring_registry import is_emergency_acc_state
        assert is_emergency_acc_state(None) is False
        assert is_emergency_acc_state("") is False
        assert is_emergency_acc_state("   ") is False

    def test_is_emergency_acc_state_strips_whitespace(self):
        from scoring_registry import is_emergency_acc_state
        assert is_emergency_acc_state("  EMERGENCY_BRAKE  ") is True

    def test_is_emergency_acc_state_is_case_sensitive(self):
        # Controller emits uppercase state codes; guard against silent casing drift.
        from scoring_registry import is_emergency_acc_state
        assert is_emergency_acc_state("emergency_brake") is False
        assert is_emergency_acc_state("Emergency_Brake") is False


def test_lane_compliance_constants_t_cap_multilane_phase0():
    """LaneCompliance layer (T-CAP-MULTILANE-HIGHWAY Phase 0, 2026-11-08) — hard-asserted like every other constant."""
    import scoring_registry as reg
    assert reg.LANE_COMPLIANCE_LAYER_ENABLED is True
    assert reg.LANE_COMPLIANCE_WEIGHT == 0.08
    assert reg.LANE_TARGET_FIELD == "control/target_lane_index"
    assert reg.EGO_HALF_WIDTH_M == 0.9
    assert reg.LANE_TIME_IN_TARGET_FREE_FRAC == 0.95 and reg.LANE_TIME_IN_TARGET_PENALTY_PER_PCT == 2.0 and reg.LANE_TIME_IN_TARGET_PENALTY_CAP == 60.0
    assert reg.LANE_CHANGE_T_MAX_S == 6.0 and reg.LANE_CHANGE_HOLD_S == 2.0
    assert reg.LANE_CHANGE_FAIL_PENALTY == 15.0 and reg.LANE_CHANGE_FAIL_PENALTY_CAP == 45.0
    assert reg.LANE_CHANGE_RUN_END_CENSORING == "incomplete"     # 2026-11-17 (T-LANE-CHANGE-RUN-END-CENSORED); kill-switch: "failed"
    assert reg.LANE_CHANGE_LATERAL_ACCEL_P95_MAX == 1.5 and reg.LANE_LATERAL_ACCEL_PENALTY_PER_MPS2 == 10.0 and reg.LANE_LATERAL_ACCEL_PENALTY_CAP == 30.0
    assert reg.LANE_CHANGE_LATERAL_JERK_P95_MAX == 6.0   # report-only until Phase 1
    assert reg.LANE_UNINTENDED_CROSSING_PENALTY == 10.0 and reg.LANE_UNINTENDED_CROSSING_PENALTY_CAP == 40.0
    assert reg.LANE_CHANGE_MIN_GAP_M == 8.0


def test_signal_integrity_rate_limit_source_reads_the_active_writer():
    """T-METRIC-SI-RATE-LIMIT-BYPASSED-PIPELINE (2026-11-13): the rate-limiter saturation deduction reads the writer that owned the command,
    not the trajectory layer's perception-reference limiter (−20 on every 11-12 lane-change run while the LMPC's limiter read 0 %)."""
    import scoring_registry as reg
    assert reg.SIGNAL_INTEGRITY_RATE_LIMIT_SOURCE == "active_writer"



def test_oscillation_growth_constants_t_metric_osc_growth_end_window():
    """Oscillation growth on a stationary operating point (T-METRIC-OSC-GROWTH-END-WINDOW, 2026-11-09) — measured on
    23 recordings; hard-asserted like every other constant."""
    import scoring_registry as reg
    assert reg.OSCILLATION_AMPLITUDE_GROWTH_THRESHOLD_MPS == 0.001
    assert reg.OSCILLATION_AMPLITUDE_GROWTH_SCALE == 5000.0
    assert reg.OSCILLATION_AMPLITUDE_GROWTH_MAX_PENALTY == 15.0
    assert reg.OSCILLATION_GROWTH_WINDOWS == "stationary"          # kill-switch: "legacy_straight"
    assert reg.OSCILLATION_STATIONARY_SETTLE_S == 3.0
    assert reg.OSCILLATION_STATIONARY_ACCEL_MPS2 == 0.25
    assert reg.OSCILLATION_STATIONARY_DKAPPA == 0.001
    assert reg.OSCILLATION_GROWTH_MIN_WINDOWS == 5
    assert reg.OSCILLATION_GROWTH_MONOTONE_RHO_MIN == 0.7


def test_oscillation_growth_size_rule_t_metric_osc_growth_amplitude():
    """The growth verdict reads the envelope's SIZE (T-METRIC-OSC-GROWTH-AMPLITUDE, 2026-11-21): three I-79 corridor runs were GROWING on
    envelopes ending at 2.6–3.6 mm; pool-wide the floor clears 41 labels ending at <= 7.4 mm and keeps 31 ending at >= 10.8 mm. The end-peak rule is in the code and NOT promoted:
    it reads the window grid's last window, which can end up to 1 s before the stretch does (T-METRIC-OSC-GROWTH-END-ANCHOR)."""
    import scoring_registry as reg
    assert reg.OSCILLATION_GROWTH_AMPLITUDE_FLOOR_M == 0.010       # kill-switch: 0.0
    assert reg.OSCILLATION_GROWTH_END_RATIO_MIN == 0.0             # off; the candidate is 10.0


def test_oscillation_stationary_kappa_sign_t_metric_osc_growth_kappa_sign():
    """The oscillation-growth stationarity test reads the SIGNED curvature (T-METRIC-OSC-GROWTH-KAPPA-SIGN, 2026-11-17) — on |κ| s_loop's
    +R40 → −R40 reversal was one operating point and its transient a rising envelope (ρ 0.66–0.70 on four runs, −15 on one)."""
    import scoring_registry as reg
    assert reg.OSCILLATION_STATIONARY_KAPPA_SIGN == "signed"     # kill-switch: "abs"


def test_perception_stability_reference_t_metric_perception_stability_frame():
    """Perception stability is the variance of (perception − GT lane lines), not of the vehicle-frame lookahead coordinate
    (T-METRIC-PERCEPTION-STABILITY-FRAME, 2026-11-17) — the GT lines themselves scored −6.0 on hairpin_15 under the legacy term."""
    import scoring_registry as reg
    assert reg.PERCEPTION_STABILITY_REFERENCE == "gt_residual"     # kill-switch: "vehicle_frame"
    assert reg.PERCEPTION_STABILITY_MIN_FRAMES == 10
