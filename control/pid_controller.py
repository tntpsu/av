"""
PID controller for vehicle control.
Handles both lateral (steering) and longitudinal (throttle/brake) control.
"""

import numpy as np

try:
    # NumPy's same numeric clipping kernel, without generic array dispatch
    # on every scalar controller update. Keep the public implementation when
    # this optional internal layout is unavailable.
    from numpy._core.umath import clip as _numeric_clip
except ImportError:
    _numeric_clip = np.clip


def _clip_scalar(value, minimum, maximum):
    if minimum is None or maximum is None:
        return np.clip(value, minimum, maximum)
    result = _numeric_clip(value, minimum, maximum)
    # Keep double precision while using ordinary float arithmetic in the
    # scalar controller. Other NumPy dtypes retain their original values.
    return float(result) if type(result) is np.float64 else result

# Stanley normalizes its radian command by the same 30° Pure Pursuit uses (stanley_output_units: radians).
STANLEY_MAX_STEER_RAD = float(np.radians(30.0))
from control.steer_interface import resolve_max_steer_rad, steer_rad_to_normalized  # noqa: E402
from typing import Optional, Tuple, Dict, Union, Any
from pathlib import Path
import math
import yaml

from control.curve_capability import compute_turn_feasibility
from control.mpc_controller import MPCController
from control.nmpc_controller import NMPCController
from control.regime_selector import ControlRegime, RegimeConfig, RegimeSelector


def _compute_frenet_d_linearized(
    gt_cross_track_lookahead: Optional[float],
    gt_heading_error_rad: Optional[float],
    lookahead_distance: float,
) -> Optional[float]:
    """Linearized Frenet cross-track (first-order Taylor of lookahead projection).

    Phase 0 offline verification on recording_20260418_195233.h5 (2152 H2
    frames) confirmed the sign convention of this codebase:

        d_frenet_linearized = gt_cross_track_lookahead + Ld · sin(gt_heading_error)

    This matches `gt_cross_track_at_car_m` (which IS Frenet d at the car) with
    +0.9872 correlation and 0.051 m RMS. The PLUS follows because
    `lookahead_offset` and `Ld·sin(e_h)` carry opposite signs relative to
    at-car d during oscillation in this vehicle-frame convention — adding
    cancels the heading-projection leakage; subtracting would amplify it.

    Returns None if any input is missing or Ld <= 0.
    """
    if (gt_cross_track_lookahead is None
            or gt_heading_error_rad is None
            or lookahead_distance is None
            or lookahead_distance <= 0.0):
        return None
    return (
        float(gt_cross_track_lookahead)
        + float(lookahead_distance) * float(np.sin(float(gt_heading_error_rad)))
    )


def _select_mpc_e_lat_reference(
    mpc_cfg: dict,
    gt_cross_track: Optional[float],
    gt_cross_track_lookahead: Optional[float],
    gt_cross_track_source_code: str,
    gt_heading_error_rad: Optional[float],
    lookahead_distance: float,
    fallback_lateral_error: float,
    fallback_heading_error: float,
    force_lookahead_off: bool = False,
) -> Dict[str, Any]:
    """Select MPC e_lat reference with Frenet-frame support.

    See `.claude/plans/greedy-swimming-naur.md` Phase B. Replaces the
    lookahead-projection reference that added hidden Ld×q_lat gain to the
    heading penalty (H2 regression).

    mpc_cfg keys:
      - mpc_e_lat_reference_mode: 'frenet_linearized' (default),
        'frenet_map_exact' (Phase 2, falls through to legacy), or legacy
        values 'lookahead_gt_legacy' / 'at_car_gt_legacy'.
      - mpc_e_lat_frenet_shadow_mode: if True, compute Frenet candidate for
        telemetry but feed legacy signal to MPC (rollout-safety precedent
        from project_velocity_profile.md / project_proportional_curve_anticipation.md).
      - mpc_e_lat_use_lookahead_reference: DEPRECATED; still consulted in
        legacy paths and as the tie-breaker inside shadow mode.

    force_lookahead_off: NMPC path sets this when `mpc_lookahead_cost_enabled`
    is True (the cross-term cost makes the reference-lookahead redundant).

    Returns dict with keys:
      raw_e_lat, raw_e_heading, mpc_e_lat_reference_source,
      mpc_e_lat_frenet_linearized_m, mpc_e_lat_shadow_delta_m,
      mpc_e_lat_frenet_shadow_mode.
    """
    ref_mode = str(mpc_cfg.get('mpc_e_lat_reference_mode', 'frenet_linearized'))
    shadow = bool(mpc_cfg.get('mpc_e_lat_frenet_shadow_mode', False))
    use_lookahead_ref = bool(mpc_cfg.get('mpc_e_lat_use_lookahead_reference', True))
    if force_lookahead_off:
        use_lookahead_ref = False

    # Always compute Frenet linearized candidate when inputs exist — populates
    # telemetry in both shadow and active modes, and in legacy mode too.
    d_frenet = _compute_frenet_d_linearized(
        gt_cross_track_lookahead, gt_heading_error_rad, lookahead_distance
    )
    shadow_delta = (
        float(d_frenet) - float(gt_cross_track_lookahead)
        if (d_frenet is not None and gt_cross_track_lookahead is not None)
        else None
    )

    frenet_requested = ref_mode == 'frenet_linearized'
    frenet_available = d_frenet is not None
    frenet_active = (
        frenet_requested and frenet_available and not shadow
        and gt_cross_track is not None and gt_heading_error_rad is not None
    )
    frenet_shadowed = frenet_requested and frenet_available and shadow

    if frenet_active:
        # Active Frenet: MPC consumes -d_frenet (MPC e_lat>0 = car RIGHT;
        # at-car/lookahead convention > 0 = lane center RIGHT of car = car LEFT;
        # so negate to flip sign — same rule as legacy lookahead_gt path).
        raw_e_lat = -float(d_frenet)
        ref_source = 'frenet_linearized'
        raw_e_heading = float(gt_heading_error_rad)
    elif gt_cross_track is not None and gt_heading_error_rad is not None:
        # Legacy path (explicit *_legacy mode OR shadowed frenet OR
        # unimplemented frenet_map_exact falling through).
        wants_lookahead = (
            ref_mode != 'at_car_gt_legacy'
            and (use_lookahead_ref or ref_mode == 'lookahead_gt_legacy')
            and gt_cross_track_lookahead is not None
        )
        if wants_lookahead:
            raw_e_lat = -float(gt_cross_track_lookahead)
            ref_source = 'lookahead_gt'
        elif gt_cross_track_source_code == 'road_frame_at_car':
            raw_e_lat = float(gt_cross_track)
            ref_source = 'at_car_gt'
        else:
            raw_e_lat = -float(gt_cross_track)
            ref_source = 'at_car_gt'
        raw_e_heading = float(gt_heading_error_rad)
        if frenet_shadowed:
            ref_source = ref_source + '_shadow_frenet'
    else:
        raw_e_lat = -float(fallback_lateral_error)
        raw_e_heading = float(fallback_heading_error)
        ref_source = 'fallback_pp_shadow_frenet' if frenet_shadowed else 'fallback_pp'

    return {
        'raw_e_lat': raw_e_lat,
        'raw_e_heading': raw_e_heading,
        'mpc_e_lat_reference_source': ref_source,
        'mpc_e_lat_frenet_linearized_m': (
            float(d_frenet) if d_frenet is not None else float('nan')
        ),
        'mpc_e_lat_shadow_delta_m': (
            float(shadow_delta) if shadow_delta is not None else float('nan')
        ),
        'mpc_e_lat_frenet_shadow_mode': 1 if shadow else 0,
    }


class PIDController:
    """
    PID controller with integral windup protection.
    """
    
    def __init__(self, kp: float, ki: float, kd: float, 
                 integral_limit: Optional[float] = None, output_limit: Optional[Tuple[float, float]] = None):
        """
        Initialize PID controller.
        
        Args:
            kp: Proportional gain
            ki: Integral gain
            kd: Derivative gain
            integral_limit: Limit for integral term (anti-windup)
            output_limit: (min, max) output limits
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit
        self.output_limit = output_limit
        
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_time = None
    
    def update(self, error: float, dt: float) -> float:
        """
        Update PID controller.
        
        Args:
            error: Current error
            dt: Time step
        
        Returns:
            Control output
        """
        # Proportional term
        p_term = self.kp * error
        
        # Integral term
        self.integral += error * dt
        if self.integral_limit is not None:
            self.integral = _clip_scalar(self.integral, -self.integral_limit, self.integral_limit)
        i_term = self.ki * self.integral
        
        # Derivative term
        if self.prev_time is not None and dt > 0:
            d_error = (error - self.prev_error) / dt
            d_term = self.kd * d_error
        else:
            d_term = 0.0
        
        # Compute output
        output = p_term + i_term + d_term
        
        # Apply output limits
        if self.output_limit is not None:
            output = _clip_scalar(output, self.output_limit[0], self.output_limit[1])
        
        # Update state
        self.prev_error = error
        self.prev_time = (self.prev_time or 0.0) + dt
        
        return output
    
    def reset(self):
        """Reset controller state."""
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_time = None


class LateralController:
    """
    Lateral control (steering) using PID controller.
    """
    
    def __init__(self, kp: float = 0.3, ki: float = 0.0, kd: float = 0.1,
                 lookahead_distance: float = 10.0, max_steering: float = 0.5,
                 deadband: float = 0.02, heading_weight: float = 0.5,
                 lateral_weight: float = 0.5, error_clip: float = np.pi / 4,
                 integral_limit: float = 0.3, steering_smoothing_alpha: float = 0.7,
                 curve_feedforward_gain: float = 1.0, curve_feedforward_threshold: float = 0.02,
                 curve_feedforward_gain_min: float = 1.0, curve_feedforward_gain_max: float = 1.0,
                 curve_feedforward_curvature_min: float = 0.005, curve_feedforward_curvature_max: float = 0.03,
                 curve_feedforward_curvature_clamp: float = 0.03,
                 curve_feedforward_bins: Optional[list] = None,
                 curvature_scale_factor: float = 1.0,  # Scale curvature for feedforward (to match GT)
                 curvature_scale_threshold: float = 0.0005,  # Only scale when curvature > this (avoid noise on straights)
                 curvature_smoothing_alpha: float = 0.7,
                 curvature_transition_threshold: float = 0.01,
                 curvature_transition_alpha: float = 0.3,
                 straight_curvature_threshold: float = 0.01,
                 curve_upcoming_enter_threshold: float = 0.012,
                 curve_upcoming_exit_threshold: float = 0.009,
                 curve_upcoming_on_frames: int = 2,
                 curve_upcoming_off_frames: int = 2,
                 curve_phase_use_distance_track: bool = False,
                 curve_phase_track_name: Optional[str] = None,
                 curve_phase_use_preview_curvature: bool = True,
                 curve_phase_preview_enter_threshold: Optional[float] = None,
                 curve_phase_preview_exit_threshold: Optional[float] = None,
                 curve_phase_preview_on_frames: int = 1,
                 curve_phase_preview_off_frames: int = 2,
                 curve_at_car_distance_min_m: float = 0.0,
                 curve_intent_single_owner_mode: bool = True,
                 curve_intent_commit_watchdog_frames: int = 45,
                 curve_intent_commit_watchdog_exit_curvature: Optional[float] = None,
                 curve_intent_startup_ignore_frames: int = 0,
                 curve_intent_arm_preview_min: float = 0.0,
                 curve_intent_arm_rise_min: float = 0.0,
                 curve_intent_arm_distance_time_headway_s: float = 999.0,
                 curve_intent_arm_distance_min_m: float = 0.0,
                 curve_intent_arm_distance_max_m: float = 1000000.0,
                 curve_intent_rearm_exit_hysteresis: float = 0.0,
                 curve_intent_rearm_min_frames: int = 0,
                 curve_intent_max_commit_frames: int = 0,
                 curve_intent_force_straight_hold_frames: int = 0,
                 road_curve_enter_threshold: Optional[float] = None,
                 road_curve_exit_threshold: Optional[float] = None,
                 road_straight_hold_invalid_frames: int = 6,
                 steering_rate_curvature_min: float = 0.005,
                 steering_rate_curvature_max: float = 0.03,
                 steering_rate_scale_min: float = 0.5,
                 steering_rate_limit_transition_enabled: bool = False,
                 steering_rate_limit_transition_alpha: float = 0.25,
                 steering_rate_limit_transition_hysteresis: float = 0.005,
                 curve_rate_floor_moderate_error: float = 0.20,
                 curve_rate_floor_large_error: float = 0.24,
                 straight_sign_flip_error_threshold: float = 0.02,
                 straight_sign_flip_rate: float = 0.2,
                 straight_sign_flip_frames: int = 6,
                 steering_jerk_limit: float = 0.0,
                 steering_jerk_curve_scale_max: float = 1.0,
                 steering_jerk_curve_min: float = 0.003,
                 steering_jerk_curve_max: float = 0.015,
                 curve_entry_assist_enabled: bool = False,
                 curve_entry_assist_error_min: float = 0.30,
                 curve_entry_assist_heading_error_min: float = 0.10,
                 curve_entry_assist_curvature_min: float = 0.010,
                 curve_entry_assist_rate_boost: float = 1.15,
                 curve_entry_assist_jerk_boost: float = 1.10,
                 curve_entry_assist_max_frames: int = 18,
                 curve_entry_assist_watchdog_rate_delta_max: float = 0.22,
                 curve_entry_assist_rearm_frames: int = 20,
                 curve_entry_schedule_enabled: bool = False,
                 curve_entry_schedule_frames: int = 18,
                 curve_entry_schedule_min_rate: float = 0.22,
                 curve_entry_schedule_min_jerk: float = 0.14,
                 curve_entry_schedule_min_hold_frames: int = 12,
                 curve_entry_schedule_min_curve_progress_ratio: float = 0.20,
                 curve_entry_schedule_fallback_only_when_dynamic: bool = False,
                 curve_entry_schedule_fallback_deficit_frames: int = 6,
                 curve_entry_schedule_fallback_rate_deficit_min: float = 0.03,
                 curve_entry_schedule_fallback_rearm_cooldown_frames: int = 18,
                 curve_entry_schedule_handoff_transfer_ratio: float = 0.65,
                 curve_entry_schedule_handoff_error_fall: float = 0.03,
                 dynamic_curve_authority_enabled: bool = True,
                 dynamic_curve_rate_deficit_deadband: float = 0.01,
                 dynamic_curve_rate_boost_gain: float = 1.0,
                 dynamic_curve_rate_boost_max: float = 0.30,
                 dynamic_curve_jerk_boost_gain: float = 4.0,
                 dynamic_curve_jerk_boost_max_factor: float = 3.5,
                 dynamic_curve_hard_clip_boost_gain: float = 1.0,
                 dynamic_curve_hard_clip_boost_max: float = 0.12,
                 dynamic_curve_entry_governor_enabled: bool = True,
                 dynamic_curve_entry_governor_gain: float = 1.2,
                 dynamic_curve_entry_governor_max_scale: float = 1.8,
                 dynamic_curve_entry_governor_stale_floor_scale: float = 1.15,
                 dynamic_curve_entry_governor_exclusive_mode: bool = True,
                 dynamic_curve_entry_governor_anticipatory_enabled: bool = True,
                 dynamic_curve_entry_governor_upcoming_phase_weight: float = 0.55,
                 dynamic_curve_authority_precurve_enabled: bool = True,
                 dynamic_curve_authority_precurve_scale: float = 0.8,
                 dynamic_curve_single_owner_mode: bool = False,
                 dynamic_curve_single_owner_min_rate: float = 0.22,
                 dynamic_curve_single_owner_min_jerk: float = 0.6,
                 dynamic_curve_comfort_lat_accel_comfort_max_g: float = 0.18,
                 dynamic_curve_comfort_lat_accel_peak_max_g: float = 0.25,
                 dynamic_curve_comfort_lat_jerk_comfort_max_gps: float = 0.30,
                 dynamic_curve_lat_jerk_smoothing_alpha: float = 0.25,
                 dynamic_curve_lat_jerk_soft_start_ratio: float = 0.60,
                 dynamic_curve_lat_jerk_soft_floor_scale: float = 0.35,
                 dynamic_curve_speed_low_mps: float = 4.0,
                 dynamic_curve_speed_high_mps: float = 10.0,
                 dynamic_curve_speed_boost_max_scale: float = 1.4,
                 turn_feasibility_governor_enabled: bool = True,
                 turn_feasibility_curvature_min: float = 0.002,
                 turn_feasibility_guardband_g: float = 0.015,
                 turn_feasibility_use_peak_bound: bool = True,
                 curve_unwind_policy_enabled: bool = False,
                 curve_unwind_frames: int = 12,
                 curve_unwind_rate_scale_start: float = 1.0,
                 curve_unwind_rate_scale_end: float = 0.8,
                 curve_unwind_jerk_scale_start: float = 1.0,
                 curve_unwind_jerk_scale_end: float = 0.7,
                 curve_unwind_integral_decay: float = 0.85,
                 curve_commit_mode_enabled: bool = False,
                 curve_commit_mode_max_frames: int = 20,
                 curve_commit_mode_min_rate: float = 0.22,
                 curve_commit_mode_min_jerk: float = 0.14,
                 curve_commit_mode_transfer_ratio_target: float = 0.72,
                 curve_commit_mode_error_fall: float = 0.03,
                 curve_commit_mode_exit_consecutive_frames: int = 4,
                 curve_commit_mode_retrigger_on_dynamic_deficit: bool = True,
                 curve_commit_mode_dynamic_deficit_frames: int = 8,
                 curve_commit_mode_dynamic_deficit_min: float = 0.03,
                 curve_commit_mode_retrigger_cooldown_frames: int = 12,
                 speed_gain_min_speed: float = 4.0,
                 speed_gain_max_speed: float = 10.0,
                 speed_gain_min: float = 1.0,
                 speed_gain_max: float = 1.2,
                 speed_gain_curvature_min: float = 0.002,
                 speed_gain_curvature_max: float = 0.015,
                 control_mode: str = "pid",
                 stanley_k: float = 1.0,
                 stanley_soft_speed: float = 2.0,
                 stanley_heading_weight: float = 1.0,
                 stanley_curvature_ff_enabled: bool = False,
                 stanley_wheelbase_m: float = 2.7,
                 stanley_ff_slew_rate_rad: float = 0.05,
                 stanley_cross_track_source_aware: bool = False,
                 stanley_output_units: str = "normalized_legacy",
                 stanley_heading_source: str = "pp_heading_to_ref",
                 stanley_ff_plant_gain: float = 1.0,
                 stanley_ff_preview_tau_s: float = 0.0,
                 stanley_ff_curvature_source: str = "reference_point",
                 stanley_max_steer_source: str = "unity_state",
                 pp_feedback_gain: float = 0.15,
                 pp_min_lookahead: float = 0.5,
                 pp_speed_norm_enabled: bool = False,
                 pp_speed_norm_reference_mps: float = 12.0,
                 pp_speed_norm_min_scale: float = 0.70,
                 pp_map_ff_enabled: bool = False,
                 pp_map_ff_gain: float = 1.0,
                 pp_map_ff_wheelbase_m: float = 2.5,
                 pp_map_ff_curvature_min: float = 0.005,
                 pp_map_ff_curvature_max_clip: float = 0.08,
                 pp_map_ff_phase_gate_enabled: bool = False,
                 pp_map_ff_plant_model_enabled: bool = False,
                 pp_map_ff_understeer_gradient_s2_per_m: float = 0.012,
                 pp_map_ff_max_steer_low_speed_rad: float = 0.5236,
                 pp_map_ff_max_steer_high_speed_rad: float = 0.2793,
                 pp_map_ff_max_steer_full_speed_mps: float = 12.0,
                 pp_map_ff_entry_boost: float = 1.0,
                 pp_map_ff_entry_boost_kappa_ref: float = 0.025,
                 pp_map_ff_entry_boost_kappa_max: float = 0.045,
                 # Lateral-error recovery term (replaces orchestrator post-limiter multiplier)
                 pp_recovery_term_enabled: bool = False,
                 pp_recovery_term_shadow_mode: bool = True,
                 pp_recovery_e_lat_lo_m: float = 1.0,
                 pp_recovery_e_lat_hi_m: float = 2.0,
                 pp_recovery_term_beta: float = 0.5,
                 pp_recovery_term_lpf_tau_s: float = 0.20,
                 pp_recovery_signal_use_at_car: bool = True,
                 pp_ref_jump_clamp: float = 0.5,
                 pp_stale_decay: float = 0.98,
                 pp_max_steering_rate: float = 0.4,
                 pp_max_steering_jerk: float = 30.0,
                 pp_steering_profile_enabled: bool = False,
                 pp_steering_max_rate_per_s: float = 5.2,
                 pp_steering_max_jerk_per_s2: float = 40.0,
                 pp_steering_taper_gain: float = 3.0,
                 pp_steering_reversal_taper_factor: float = 0.7,
                 pp_steering_reversal_curvature_min: float = 0.003,
                 pp_steering_jerk_lateral_budget: float = 6.0,
                 pp_curve_local_lookahead_floor_enabled: bool = False,
                 pp_curve_local_lookahead_floor_speed_table: Optional[list] = None,
                 pp_curve_local_shorten_slew_m_per_frame: float = 0.0,
                 pp_curve_local_floor_state_min: str = "ENTRY",
                 pp_curve_local_floor_formula_enabled: bool = False,
                 pp_curve_local_floor_target_error_m: float = 0.04,
                 pp_curve_local_floor_speed_time_constant_s: float = 0.4,
                 pp_curve_local_floor_absolute_min_m: float = 2.0,
                 pp_curve_local_floor_curvature_clamp: float = 0.001,
                 pp_curve_local_floor_k_reduction_factor: float = 0.0,
                 pp_curve_local_floor_k_severity_kappa_min: float = 0.003,
                 pp_curve_local_floor_k_severity_kappa_max: float = 0.015,
                 feedback_gain_min: float = 1.0,
                 feedback_gain_max: float = 1.2,
                 feedback_gain_curvature_min: float = 0.002,
                 feedback_gain_curvature_max: float = 0.015,
                 curvature_stale_hold_seconds: float = 0.30,
                 curvature_stale_hold_min_abs: float = 0.0005,
                 base_error_smoothing_alpha: float = 0.7,
                 heading_error_smoothing_alpha: float = 0.45,
                 grade_steering_damping_gain: float = 5.0,
                 straight_window_frames: int = 60,
                 straight_oscillation_high: float = 0.20,
                 straight_oscillation_low: float = 0.05):
        """
        Initialize lateral controller.
        
        Args:
            kp: Proportional gain (reduced for smoother control)
            ki: Integral gain
            kd: Derivative gain (reduced for less oscillation)
            lookahead_distance: Lookahead distance for reference point (meters)
            max_steering: Maximum steering angle (-1.0 to 1.0, reduced for stability)
        """
        self.lookahead_distance = lookahead_distance
        self.max_steering = max_steering
        self.base_deadband = deadband
        self.deadband = deadband
        self.heading_weight = heading_weight
        self.lateral_weight = lateral_weight
        self.error_clip = error_clip
        self.steering_smoothing_alpha = steering_smoothing_alpha
        self.curve_feedforward_gain = curve_feedforward_gain
        self.curve_feedforward_threshold = curve_feedforward_threshold
        self.curve_feedforward_gain_min = curve_feedforward_gain_min
        self.curve_feedforward_gain_max = curve_feedforward_gain_max
        self.curve_feedforward_curvature_min = curve_feedforward_curvature_min
        self.curve_feedforward_curvature_max = curve_feedforward_curvature_max
        self.curve_feedforward_curvature_clamp = curve_feedforward_curvature_clamp
        self.curve_feedforward_bins = curve_feedforward_bins or []
        self.curvature_scale_factor = curvature_scale_factor
        self.curvature_scale_threshold = curvature_scale_threshold
        self.curvature_smoothing_alpha = curvature_smoothing_alpha
        self.curvature_transition_threshold = curvature_transition_threshold
        self.curvature_transition_alpha = curvature_transition_alpha
        self.steering_rate_curvature_min = steering_rate_curvature_min
        self.steering_rate_curvature_max = steering_rate_curvature_max
        self.steering_rate_scale_min = steering_rate_scale_min
        self.steering_rate_limit_transition_enabled = bool(
            steering_rate_limit_transition_enabled
        )
        self.steering_rate_limit_transition_alpha = float(
            np.clip(steering_rate_limit_transition_alpha, 0.0, 1.0)
        )
        self.steering_rate_limit_transition_hysteresis = max(
            0.0, float(steering_rate_limit_transition_hysteresis)
        )
        self.curve_rate_floor_moderate_error = max(0.0, float(curve_rate_floor_moderate_error))
        self.curve_rate_floor_large_error = max(0.0, float(curve_rate_floor_large_error))
        self.straight_sign_flip_error_threshold = straight_sign_flip_error_threshold
        self.straight_sign_flip_rate = straight_sign_flip_rate
        self.straight_sign_flip_frames = straight_sign_flip_frames
        self.steering_jerk_limit = steering_jerk_limit
        self.steering_jerk_curve_scale_max = max(1.0, float(steering_jerk_curve_scale_max))
        self.steering_jerk_curve_min = max(1e-6, float(steering_jerk_curve_min))
        self.steering_jerk_curve_max = max(self.steering_jerk_curve_min, float(steering_jerk_curve_max))
        self.curve_entry_assist_enabled = bool(curve_entry_assist_enabled)
        self.curve_entry_assist_error_min = max(0.0, float(curve_entry_assist_error_min))
        self.curve_entry_assist_heading_error_min = max(0.0, float(curve_entry_assist_heading_error_min))
        self.curve_entry_assist_curvature_min = max(0.0, float(curve_entry_assist_curvature_min))
        self.curve_entry_assist_rate_boost = max(1.0, float(curve_entry_assist_rate_boost))
        self.curve_entry_assist_jerk_boost = max(1.0, float(curve_entry_assist_jerk_boost))
        self.curve_entry_assist_max_frames = max(0, int(curve_entry_assist_max_frames))
        self.curve_entry_assist_watchdog_rate_delta_max = max(
            0.05, float(curve_entry_assist_watchdog_rate_delta_max)
        )
        self.curve_entry_assist_rearm_frames = max(0, int(curve_entry_assist_rearm_frames))
        self.curve_entry_schedule_enabled = bool(curve_entry_schedule_enabled)
        self.curve_entry_schedule_frames = max(0, int(curve_entry_schedule_frames))
        self.curve_entry_schedule_min_rate = max(0.0, float(curve_entry_schedule_min_rate))
        self.curve_entry_schedule_min_jerk = max(0.0, float(curve_entry_schedule_min_jerk))
        self.curve_entry_schedule_min_hold_frames = max(0, int(curve_entry_schedule_min_hold_frames))
        self.curve_entry_schedule_min_curve_progress_ratio = float(
            np.clip(curve_entry_schedule_min_curve_progress_ratio, 0.0, 1.0)
        )
        self.curve_entry_schedule_fallback_only_when_dynamic = bool(
            curve_entry_schedule_fallback_only_when_dynamic
        )
        self.curve_entry_schedule_fallback_deficit_frames = max(
            1, int(curve_entry_schedule_fallback_deficit_frames)
        )
        self.curve_entry_schedule_fallback_rate_deficit_min = max(
            0.0, float(curve_entry_schedule_fallback_rate_deficit_min)
        )
        self.curve_entry_schedule_fallback_rearm_cooldown_frames = max(
            0, int(curve_entry_schedule_fallback_rearm_cooldown_frames)
        )
        self.curve_entry_schedule_handoff_transfer_ratio = float(
            np.clip(curve_entry_schedule_handoff_transfer_ratio, 0.0, 1.0)
        )
        self.curve_entry_schedule_handoff_error_fall = max(
            0.0, float(curve_entry_schedule_handoff_error_fall)
        )
        self.dynamic_curve_authority_enabled = bool(dynamic_curve_authority_enabled)
        self.dynamic_curve_rate_deficit_deadband = max(
            0.0, float(dynamic_curve_rate_deficit_deadband)
        )
        self.dynamic_curve_rate_boost_gain = max(0.0, float(dynamic_curve_rate_boost_gain))
        self.dynamic_curve_rate_boost_max = max(0.0, float(dynamic_curve_rate_boost_max))
        self.dynamic_curve_jerk_boost_gain = max(0.0, float(dynamic_curve_jerk_boost_gain))
        self.dynamic_curve_jerk_boost_max_factor = max(
            1.0, float(dynamic_curve_jerk_boost_max_factor)
        )
        self.dynamic_curve_hard_clip_boost_gain = max(
            0.0, float(dynamic_curve_hard_clip_boost_gain)
        )
        self.dynamic_curve_hard_clip_boost_max = max(
            0.0, float(dynamic_curve_hard_clip_boost_max)
        )
        self.dynamic_curve_entry_governor_enabled = bool(dynamic_curve_entry_governor_enabled)
        self.dynamic_curve_entry_governor_gain = max(
            0.0, float(dynamic_curve_entry_governor_gain)
        )
        self.dynamic_curve_entry_governor_max_scale = max(
            1.0, float(dynamic_curve_entry_governor_max_scale)
        )
        self.dynamic_curve_entry_governor_stale_floor_scale = float(
            np.clip(dynamic_curve_entry_governor_stale_floor_scale, 1.0, 2.0)
        )
        self.dynamic_curve_entry_governor_exclusive_mode = bool(
            dynamic_curve_entry_governor_exclusive_mode
        )
        self.dynamic_curve_entry_governor_anticipatory_enabled = bool(
            dynamic_curve_entry_governor_anticipatory_enabled
        )
        self.dynamic_curve_entry_governor_upcoming_phase_weight = float(
            np.clip(dynamic_curve_entry_governor_upcoming_phase_weight, 0.0, 1.0)
        )
        self.dynamic_curve_authority_precurve_enabled = bool(
            dynamic_curve_authority_precurve_enabled
        )
        self.dynamic_curve_authority_precurve_scale = float(
            np.clip(dynamic_curve_authority_precurve_scale, 0.0, 1.0)
        )
        self.dynamic_curve_single_owner_mode = bool(dynamic_curve_single_owner_mode)
        self.dynamic_curve_single_owner_min_rate = max(
            0.0, float(dynamic_curve_single_owner_min_rate)
        )
        self.dynamic_curve_single_owner_min_jerk = max(
            0.0, float(dynamic_curve_single_owner_min_jerk)
        )
        self.dynamic_curve_comfort_lat_accel_comfort_max_g = max(
            1e-3, float(dynamic_curve_comfort_lat_accel_comfort_max_g)
        )
        self.dynamic_curve_comfort_lat_accel_peak_max_g = max(
            self.dynamic_curve_comfort_lat_accel_comfort_max_g,
            float(dynamic_curve_comfort_lat_accel_peak_max_g),
        )
        self.dynamic_curve_comfort_lat_jerk_comfort_max_gps = max(
            1e-3, float(dynamic_curve_comfort_lat_jerk_comfort_max_gps)
        )
        self.dynamic_curve_lat_jerk_smoothing_alpha = float(
            np.clip(dynamic_curve_lat_jerk_smoothing_alpha, 0.0, 1.0)
        )
        self.dynamic_curve_lat_jerk_soft_start_ratio = float(
            np.clip(dynamic_curve_lat_jerk_soft_start_ratio, 0.0, 1.0)
        )
        self.dynamic_curve_lat_jerk_soft_floor_scale = float(
            np.clip(dynamic_curve_lat_jerk_soft_floor_scale, 0.0, 1.0)
        )
        self.dynamic_curve_speed_low_mps = max(0.0, float(dynamic_curve_speed_low_mps))
        self.dynamic_curve_speed_high_mps = max(
            self.dynamic_curve_speed_low_mps + 1e-3,
            float(dynamic_curve_speed_high_mps),
        )
        self.dynamic_curve_speed_boost_max_scale = max(
            1.0, float(dynamic_curve_speed_boost_max_scale)
        )
        self.turn_feasibility_governor_enabled = bool(turn_feasibility_governor_enabled)
        self.turn_feasibility_curvature_min = max(1e-6, float(turn_feasibility_curvature_min))
        self.turn_feasibility_guardband_g = max(0.0, float(turn_feasibility_guardband_g))
        self.turn_feasibility_use_peak_bound = bool(turn_feasibility_use_peak_bound)
        self.curve_unwind_policy_enabled = bool(curve_unwind_policy_enabled)
        self.curve_unwind_frames = max(0, int(curve_unwind_frames))
        self.curve_unwind_rate_scale_start = float(
            np.clip(curve_unwind_rate_scale_start, 0.0, 1.5)
        )
        self.curve_unwind_rate_scale_end = float(
            np.clip(curve_unwind_rate_scale_end, 0.0, 1.5)
        )
        self.curve_unwind_jerk_scale_start = float(
            np.clip(curve_unwind_jerk_scale_start, 0.0, 1.5)
        )
        self.curve_unwind_jerk_scale_end = float(
            np.clip(curve_unwind_jerk_scale_end, 0.0, 1.5)
        )
        self.curve_unwind_integral_decay = float(
            np.clip(curve_unwind_integral_decay, 0.0, 1.0)
        )
        self.curve_commit_mode_enabled = bool(curve_commit_mode_enabled)
        self.curve_commit_mode_max_frames = max(0, int(curve_commit_mode_max_frames))
        self.curve_commit_mode_min_rate = max(0.0, float(curve_commit_mode_min_rate))
        self.curve_commit_mode_min_jerk = max(0.0, float(curve_commit_mode_min_jerk))
        self.curve_commit_mode_transfer_ratio_target = float(
            np.clip(curve_commit_mode_transfer_ratio_target, 0.0, 1.0)
        )
        self.curve_commit_mode_error_fall = max(0.0, float(curve_commit_mode_error_fall))
        self.curve_commit_mode_exit_consecutive_frames = max(
            1, int(curve_commit_mode_exit_consecutive_frames)
        )
        self.curve_commit_mode_retrigger_on_dynamic_deficit = bool(
            curve_commit_mode_retrigger_on_dynamic_deficit
        )
        self.curve_commit_mode_dynamic_deficit_frames = max(
            1, int(curve_commit_mode_dynamic_deficit_frames)
        )
        self.curve_commit_mode_dynamic_deficit_min = max(
            0.0, float(curve_commit_mode_dynamic_deficit_min)
        )
        self.curve_commit_mode_retrigger_cooldown_frames = max(
            0, int(curve_commit_mode_retrigger_cooldown_frames)
        )
        self.speed_gain_min_speed = speed_gain_min_speed
        self.speed_gain_max_speed = speed_gain_max_speed
        self.speed_gain_min = speed_gain_min
        self.speed_gain_max = speed_gain_max
        self.speed_gain_curvature_min = speed_gain_curvature_min
        self.speed_gain_curvature_max = speed_gain_curvature_max
        self.control_mode = control_mode
        self.stanley_k = stanley_k
        self.stanley_soft_speed = stanley_soft_speed
        self.stanley_heading_weight = stanley_heading_weight
        self.stanley_curvature_ff_enabled = bool(stanley_curvature_ff_enabled)
        self.stanley_wheelbase_m = float(stanley_wheelbase_m)
        self.stanley_ff_slew_rate_rad = max(0.001, float(stanley_ff_slew_rate_rad))
        # Kill-switches (2026-10-15, tight-curve research Phase 1); legacy defaults keep production bit-exact.
        self.stanley_cross_track_source_aware = bool(stanley_cross_track_source_aware)
        self.stanley_output_units = str(stanley_output_units)
        self.stanley_heading_source = str(stanley_heading_source)
        self.stanley_ff_plant_gain = max(0.1, float(stanley_ff_plant_gain))
        self.stanley_ff_preview_tau_s = max(0.0, float(stanley_ff_preview_tau_s))
        self.stanley_ff_curvature_source = str(stanley_ff_curvature_source)
        self.stanley_max_steer_source = str(stanley_max_steer_source)
        self._stanley_gain_ignored_logged = False
        self._prev_stanley_ff_term: float = 0.0
        self.pp_feedback_gain = max(0.0, float(pp_feedback_gain))
        self.pp_min_lookahead = max(0.1, float(pp_min_lookahead))
        self.pp_speed_norm_enabled = bool(pp_speed_norm_enabled)
        self.pp_speed_norm_reference_mps = max(1.0, float(pp_speed_norm_reference_mps))
        self.pp_speed_norm_min_scale = float(np.clip(pp_speed_norm_min_scale, 0.3, 1.0))
        self.pp_map_ff_enabled = bool(pp_map_ff_enabled)
        self.pp_map_ff_gain = float(np.clip(pp_map_ff_gain, 0.0, 5.0))
        self.pp_map_ff_wheelbase_m = max(0.5, float(pp_map_ff_wheelbase_m))
        self.pp_map_ff_curvature_min = max(0.0, float(pp_map_ff_curvature_min))
        self.pp_map_ff_curvature_max_clip = max(0.001, float(pp_map_ff_curvature_max_clip))
        self.pp_map_ff_phase_gate_enabled = bool(pp_map_ff_phase_gate_enabled)
        # T-PP-PLANT-MODEL (2026-09-28): feedforward on the identified plant instead of the
        # nominal kinematic bicycle. δ_ff = κ·(L + K_us·v²) is the steady-state wheel angle a
        # plant with understeer gradient K_us needs (sysid 2026-04: L_eff 3.65 m at 10 m/s =
        # 2.5 + 0.012·10²). Unity applies the normalised command against a speed-dependent
        # max angle (Lerp 30°→16° over 0–12 m/s, CarController.maxSteerAngle*Speed), so the
        # command is normalised by THAT, and max_steering is the clip it always was — not a
        # gain. Legacy path (flag False): δ_ff = L·κ, /30°, ×max_steering → ≈30 % of the
        # needed steering at 10 m/s.
        self.pp_map_ff_plant_model_enabled = bool(pp_map_ff_plant_model_enabled)
        self.pp_map_ff_understeer_gradient_s2_per_m = float(np.clip(pp_map_ff_understeer_gradient_s2_per_m, 0.0, 0.1))
        self.pp_map_ff_max_steer_low_speed_rad = float(np.clip(pp_map_ff_max_steer_low_speed_rad, 0.05, 1.0))
        self.pp_map_ff_max_steer_high_speed_rad = float(np.clip(pp_map_ff_max_steer_high_speed_rad, 0.05, self.pp_map_ff_max_steer_low_speed_rad))
        self.pp_map_ff_max_steer_full_speed_mps = max(0.1, float(pp_map_ff_max_steer_full_speed_mps))
        self.pp_map_ff_entry_boost = max(1.0, float(pp_map_ff_entry_boost))
        self.pp_map_ff_entry_boost_kappa_ref = max(0.001, float(pp_map_ff_entry_boost_kappa_ref))
        self.pp_map_ff_entry_boost_kappa_max = max(
            self.pp_map_ff_entry_boost_kappa_ref + 0.001,
            float(pp_map_ff_entry_boost_kappa_max),
        )
        # Lateral-error recovery term (replaces orchestrator post-limiter multiplier)
        self.pp_recovery_term_enabled = bool(pp_recovery_term_enabled)
        self.pp_recovery_term_shadow_mode = bool(pp_recovery_term_shadow_mode)
        self.pp_recovery_e_lat_lo_m = max(0.0, float(pp_recovery_e_lat_lo_m))
        self.pp_recovery_e_lat_hi_m = max(
            self.pp_recovery_e_lat_lo_m + 1e-3,
            float(pp_recovery_e_lat_hi_m),
        )
        self.pp_recovery_term_beta = max(0.0, float(pp_recovery_term_beta))
        self.pp_recovery_term_lpf_tau_s = max(0.0, float(pp_recovery_term_lpf_tau_s))
        self.pp_recovery_signal_use_at_car = bool(pp_recovery_signal_use_at_car)
        self._recovery_term_last: float = 0.0  # LPF state for recovery term
        self.pp_ref_jump_clamp = max(0.1, float(pp_ref_jump_clamp))
        self.pp_stale_decay = float(np.clip(pp_stale_decay, 0.5, 1.0))
        self.pp_max_steering_rate = max(0.05, float(pp_max_steering_rate))
        self.pp_max_steering_jerk = max(0.0, float(pp_max_steering_jerk))
        self.pp_steering_profile_enabled = bool(pp_steering_profile_enabled)
        self.pp_steering_max_rate_per_s = max(0.1, float(pp_steering_max_rate_per_s))
        self.pp_steering_max_jerk_per_s2 = max(0.1, float(pp_steering_max_jerk_per_s2))
        self.pp_steering_taper_gain = max(0.1, float(pp_steering_taper_gain))
        self.pp_steering_reversal_taper_factor = max(0.0, min(1.0, float(pp_steering_reversal_taper_factor)))
        self.pp_steering_reversal_curvature_min = max(0.0, float(pp_steering_reversal_curvature_min))
        self.pp_steering_jerk_lateral_budget = max(0.1, float(pp_steering_jerk_lateral_budget))
        self.pp_curve_local_lookahead_floor_enabled = bool(
            pp_curve_local_lookahead_floor_enabled
        )
        self.pp_curve_local_shorten_slew_m_per_frame = max(
            0.0, float(pp_curve_local_shorten_slew_m_per_frame)
        )
        self.pp_curve_local_floor_state_min = str(
            pp_curve_local_floor_state_min or "ENTRY"
        ).strip().upper()
        if self.pp_curve_local_floor_state_min not in {"ENTRY", "COMMIT"}:
            self.pp_curve_local_floor_state_min = "ENTRY"
        self.pp_curve_local_floor_formula_enabled = bool(pp_curve_local_floor_formula_enabled)
        self.pp_curve_local_floor_target_error_m = max(0.001, float(pp_curve_local_floor_target_error_m))
        self.pp_curve_local_floor_speed_time_constant_s = max(0.0, float(pp_curve_local_floor_speed_time_constant_s))
        self.pp_curve_local_floor_absolute_min_m = max(0.5, float(pp_curve_local_floor_absolute_min_m))
        self.pp_curve_local_floor_curvature_clamp = max(1e-6, float(pp_curve_local_floor_curvature_clamp))
        self.pp_curve_local_floor_k_reduction_factor = max(0.0, min(0.95, float(pp_curve_local_floor_k_reduction_factor)))
        self.pp_curve_local_floor_k_severity_kappa_min = max(0.0, float(pp_curve_local_floor_k_severity_kappa_min))
        self.pp_curve_local_floor_k_severity_kappa_max = max(0.001, float(pp_curve_local_floor_k_severity_kappa_max))
        self.pp_curve_local_lookahead_floor_speed_table = []
        for row in pp_curve_local_lookahead_floor_speed_table or []:
            if not isinstance(row, dict):
                continue
            speed_raw = row.get("speed_mps")
            if speed_raw is None and "speed_mph" in row:
                speed_raw = float(row.get("speed_mph")) * 0.44704
            lookahead_raw = row.get("lookahead_m")
            if speed_raw is None or lookahead_raw is None:
                continue
            try:
                speed = float(speed_raw)
                lookahead = float(lookahead_raw)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(speed) or not np.isfinite(lookahead):
                continue
            self.pp_curve_local_lookahead_floor_speed_table.append(
                (max(0.0, speed), max(self.pp_min_lookahead, lookahead))
            )
        self.pp_curve_local_lookahead_floor_speed_table.sort(key=lambda item: item[0])
        self._pp_last_ref_x = 0.0
        self._pp_last_valid_steering = 0.0
        self._pp_stale_frames = 0
        self._pp_last_steering_rate = 0.0
        self._profile_rate_per_s = 0.0
        self._pp_last_local_lookahead = None
        self.smoothed_path_curvature = 0.0
        self.feedback_gain_min = feedback_gain_min
        self.feedback_gain_max = feedback_gain_max
        self.feedback_gain_curvature_min = feedback_gain_curvature_min
        self.feedback_gain_curvature_max = feedback_gain_curvature_max
        self.curvature_stale_hold_seconds = max(0.0, float(curvature_stale_hold_seconds))
        self.curvature_stale_hold_min_abs = max(0.0, float(curvature_stale_hold_min_abs))
        self._last_valid_path_curvature = 0.0
        self._curvature_hold_frames_remaining = 0
        self._was_using_stale_perception = False
        self.smoothed_steering = None
        self.pid = PIDController(
            kp=kp,
            ki=ki,
            kd=kd,
            integral_limit=integral_limit,  # Use from parameter (can be set from config)
            output_limit=(-max_steering, max_steering)  # Reduced steering range for stability
        )
        # Integral reset tracking
        self.small_error_count = 0
        self.last_error_sign = None
        self.recent_large_error = False  # Track if we recently had large error (on curve)
        self.large_error_frames = 0  # Count consecutive frames with large error
        
        # NEW: Error smoothing to reduce sensitivity to perception noise
        # Smooth lateral + heading errors before feeding to PID to prevent control oscillations from perception instability
        self.smoothed_lateral_error = None
        self.base_error_smoothing_alpha = float(
            np.clip(base_error_smoothing_alpha, 0.0, 1.0)
        )
        self.error_smoothing_alpha = self.base_error_smoothing_alpha
        self.smoothed_heading_error = None
        self.heading_error_smoothing_alpha = float(
            np.clip(heading_error_smoothing_alpha, 0.0, 1.0)
        )
        self.grade_steering_damping_gain = grade_steering_damping_gain
        self._current_grade_rad = 0.0
        # Telemetry: grade effect on lateral error exponential smoothing (see compute_steering)
        self._last_lateral_grade_damping = 0.0
        self._last_lateral_error_smoothing_alpha_effective = float(
            self.base_error_smoothing_alpha
        )

        # Straight-away adaptive tuning (deadband + smoothing)
        self.straight_curvature_threshold = straight_curvature_threshold
        self.curve_upcoming_enter_threshold = max(0.0, float(curve_upcoming_enter_threshold))
        self.curve_upcoming_exit_threshold = max(0.0, float(curve_upcoming_exit_threshold))
        if self.curve_upcoming_exit_threshold > self.curve_upcoming_enter_threshold:
            self.curve_upcoming_exit_threshold = self.curve_upcoming_enter_threshold
        self.curve_upcoming_on_frames = max(1, int(curve_upcoming_on_frames))
        self.curve_upcoming_off_frames = max(1, int(curve_upcoming_off_frames))
        self.curve_phase_use_distance_track = bool(curve_phase_use_distance_track)
        self.curve_phase_track_name = str(curve_phase_track_name or "").strip()
        self.curve_phase_use_preview_curvature = bool(curve_phase_use_preview_curvature)
        preview_enter_threshold = (
            self.curve_upcoming_enter_threshold
            if curve_phase_preview_enter_threshold is None
            else float(curve_phase_preview_enter_threshold)
        )
        preview_exit_threshold = (
            self.curve_upcoming_exit_threshold
            if curve_phase_preview_exit_threshold is None
            else float(curve_phase_preview_exit_threshold)
        )
        preview_enter_threshold = max(0.0, float(preview_enter_threshold))
        preview_exit_threshold = max(0.0, float(preview_exit_threshold))
        if preview_exit_threshold > preview_enter_threshold:
            preview_exit_threshold = preview_enter_threshold
        self.curve_phase_preview_enter_threshold = float(preview_enter_threshold)
        self.curve_phase_preview_exit_threshold = float(preview_exit_threshold)
        self.curve_phase_preview_on_frames = max(1, int(curve_phase_preview_on_frames))
        self.curve_phase_preview_off_frames = max(1, int(curve_phase_preview_off_frames))
        self.curve_at_car_distance_min_m = max(0.0, float(curve_at_car_distance_min_m))
        self.curve_intent_single_owner_mode = bool(curve_intent_single_owner_mode)
        self.curve_intent_commit_watchdog_frames = max(
            1, int(curve_intent_commit_watchdog_frames)
        )
        self.curve_intent_startup_ignore_frames = max(
            0, int(curve_intent_startup_ignore_frames)
        )
        self.curve_intent_arm_preview_min = max(0.0, float(curve_intent_arm_preview_min))
        self.curve_intent_arm_rise_min = max(0.0, float(curve_intent_arm_rise_min))
        self.curve_intent_arm_distance_time_headway_s = max(
            0.0, float(curve_intent_arm_distance_time_headway_s)
        )
        self.curve_intent_arm_distance_min_m = max(0.0, float(curve_intent_arm_distance_min_m))
        self.curve_intent_arm_distance_max_m = max(
            self.curve_intent_arm_distance_min_m,
            float(curve_intent_arm_distance_max_m),
        )
        self.curve_intent_rearm_exit_hysteresis = max(
            0.0, float(curve_intent_rearm_exit_hysteresis)
        )
        self.curve_intent_rearm_min_frames = max(0, int(curve_intent_rearm_min_frames))
        self.curve_intent_max_commit_frames = max(0, int(curve_intent_max_commit_frames))
        self.curve_intent_force_straight_hold_frames = max(
            0, int(curve_intent_force_straight_hold_frames)
        )
        self._track_curve_windows: list[tuple[float, float]] = []
        self._track_total_length_m: Optional[float] = None
        if self.curve_phase_use_distance_track and self.curve_phase_track_name:
            self._load_track_curve_windows(self.curve_phase_track_name)
        self._curve_preview_upcoming_state = False
        self._curve_preview_on_counter = 0
        self._curve_preview_off_counter = 0
        self._curve_upcoming_state = False
        self._curve_upcoming_on_counter = 0
        self._curve_upcoming_off_counter = 0
        self._curve_at_car_state = False
        self._curve_at_car_distance_remaining = None
        road_enter_threshold = (
            float(straight_curvature_threshold)
            if road_curve_enter_threshold is None
            else float(road_curve_enter_threshold)
        )
        road_exit_threshold = (
            float(straight_curvature_threshold)
            if road_curve_exit_threshold is None
            else float(road_curve_exit_threshold)
        )
        road_enter_threshold = max(0.0, road_enter_threshold)
        road_exit_threshold = max(0.0, road_exit_threshold)
        if road_exit_threshold > road_enter_threshold:
            road_exit_threshold = road_enter_threshold
        self.road_curve_enter_threshold = road_enter_threshold
        self.road_curve_exit_threshold = road_exit_threshold
        self.curve_intent_commit_watchdog_exit_curvature = (
            float(road_exit_threshold)
            if curve_intent_commit_watchdog_exit_curvature is None
            else max(0.0, float(curve_intent_commit_watchdog_exit_curvature))
        )
        self.road_straight_hold_invalid_frames = max(0, int(road_straight_hold_invalid_frames))
        self._road_straight_state = True
        self._road_straight_invalid_frames_remaining = 0
        self.straight_window = max(10, int(straight_window_frames))
        self.straight_oscillation_high = max(0.0, float(straight_oscillation_high))
        self.straight_oscillation_low = max(0.0, float(straight_oscillation_low))
        if self.straight_oscillation_low > self.straight_oscillation_high:
            self.straight_oscillation_low = self.straight_oscillation_high
        self.deadband_min = 0.01
        self.deadband_max = 0.08
        self.smoothing_min = 0.60
        self.smoothing_max = 0.90
        self.base_straight_steering_deadband = 0.022
        self.straight_steering_deadband = self.base_straight_steering_deadband
        self.straight_steering_deadband_max = 0.06
        self._straight_frames = 0
        self._straight_sign_changes = 0
        self._last_straight_sign = 0
        self.straight_oscillation_rate = 0.0
        self._curve_entry_assist_frames_remaining = 0
        self._curve_entry_assist_rearm_remaining = 0
        self._curve_entry_schedule_frames_remaining = 0
        self._curve_entry_schedule_elapsed_frames = 0
        self._curve_entry_schedule_fallback_fired_for_curve = False
        self._curve_entry_schedule_fallback_last_curve_index = None
        self._curve_entry_schedule_fallback_cooldown_remaining = 0
        self._dynamic_authority_deficit_streak = 0
        self._dynamic_commit_deficit_streak = 0
        self._last_lateral_accel_est_g = 0.0
        self._last_lateral_accel_est_initialized = False
        self._smoothed_lateral_jerk_est_gps = 0.0
        self._curve_commit_mode_frames_remaining = 0
        self._curve_commit_retrigger_cooldown_remaining = 0
        self._curve_commit_handoff_streak = 0
        self._curve_unwind_frames_remaining = 0
        self._curve_intent_commit_watchdog_counter = 0
        self._curve_intent_frames_since_reset = 0
        self._curve_intent_rearm_frames_remaining = 0
        self._curve_intent_force_straight_frames_remaining = 0
        self._curve_intent_commit_streak_frames = 0
        self._prev_is_straight = True
        self._prev_entry_phase_active = False
        self._prev_curve_upcoming = False
        self._prev_curve_at_car = False
        self._last_error_magnitude = 0.0
        self._steering_rate_limit_effective_smoothed: Optional[float] = None
    
    def _apply_steering_rate_limit_transition(
        self,
        rate_limit: float,
    ) -> tuple[float, float, bool]:
        """Optionally smooth effective steering-rate limit near regime transitions."""
        raw = max(0.0, float(rate_limit))
        if not self.steering_rate_limit_transition_enabled:
            self._steering_rate_limit_effective_smoothed = raw
            return raw, raw, False

        prev = self._steering_rate_limit_effective_smoothed
        if prev is None or not np.isfinite(float(prev)):
            smoothed = raw
        else:
            alpha = self.steering_rate_limit_transition_alpha
            smoothed = (alpha * float(prev)) + ((1.0 - alpha) * raw)
        if abs(smoothed - raw) <= self.steering_rate_limit_transition_hysteresis:
            smoothed = raw
        self._steering_rate_limit_effective_smoothed = float(smoothed)
        transition_active = bool(abs(smoothed - raw) > 1e-6)
        return raw, float(smoothed), transition_active

    @staticmethod
    def _curve_state_rank(state: str) -> int:
        state_norm = str(state or "STRAIGHT").strip().upper()
        return {
            "STRAIGHT": 0,
            "ENTRY": 1,
            "COMMIT": 2,
            "REARM": 0,
        }.get(state_norm, 0)

    def _lookup_pp_curve_local_floor(self, speed_mps: float) -> float:
        table = self.pp_curve_local_lookahead_floor_speed_table
        if not table:
            return float(self.pp_min_lookahead)
        speed = max(0.0, float(speed_mps))
        if speed <= table[0][0]:
            return float(table[0][1])
        if speed >= table[-1][0]:
            return float(table[-1][1])
        for idx in range(1, len(table)):
            left_speed, left_floor = table[idx - 1]
            right_speed, right_floor = table[idx]
            if speed <= right_speed:
                ratio = (speed - left_speed) / max(1e-6, right_speed - left_speed)
                return float(left_floor + ratio * (right_floor - left_floor))
        return float(table[-1][1])

    def _compute_pp_curve_local_floor_formula(self, speed_mps: float, curvature: float) -> float:
        """Physics-based PP floor: Ld = max(min(sqrt(8R*e_target), k*speed), Ld_min).

        The curvature term is the Ld that gives tracking error = e_target (upper
        bound on useful Ld).  The speed term is the stability floor (prevents
        oscillation at short Ld).  min() takes the lesser — physics caps the
        speed floor on tight curves, speed caps the physics on gentle curves.
        No speed table needed.
        """
        import math as _math
        abs_kappa = max(abs(float(curvature)), self.pp_curve_local_floor_curvature_clamp)
        R = 1.0 / abs_kappa
        ld_curvature = _math.sqrt(8.0 * R * self.pp_curve_local_floor_target_error_m)
        # Curvature-adaptive k: tight curves reduce the stability margin
        _lo = self.pp_curve_local_floor_k_severity_kappa_min
        _hi = self.pp_curve_local_floor_k_severity_kappa_max
        if _hi <= _lo:
            severity = 1.0 if abs_kappa >= _lo else 0.0
        else:
            _t = max(0.0, min(1.0, (abs_kappa - _lo) / (_hi - _lo)))
            severity = _t * _t * (3.0 - 2.0 * _t)  # smoothstep
        k_eff = self.pp_curve_local_floor_speed_time_constant_s * (
            1.0 - severity * self.pp_curve_local_floor_k_reduction_factor
        )
        ld_speed = k_eff * max(0.0, float(speed_mps))
        ld_min = self.pp_curve_local_floor_absolute_min_m
        return float(max(min(ld_curvature, ld_speed), ld_min))

    def _compute_steering_profile_step(
        self,
        demand: float,
        current: float,
        current_rate_per_s: float,
        dt: float,
        curvature_preview_signed: float = 0.0,
        time_to_reversal_s: float = None,
        speed_mps: float = 5.0,
    ) -> tuple:
        """Trapezoidal motion profile: one step toward demand.

        Returns (new_steering, new_rate_per_s, profile_limited, reversal_urgency).

        Uses demand-aware tapering (rate ∝ error) to prevent overshoot
        and ceiling-induced jerk spikes.  Replaces rate clamp + jerk clamp
        + ceiling clip with one unified profile.

        Preview-aware: when an upcoming curvature reversal is detected
        (preview sign ≠ demand sign), taper gain is reduced proportionally
        to the urgency of the reversal (traversal_distance / time_available).

        Jerk limit is speed-adaptive: derived from lateral jerk comfort
        budget (m/s³) via vehicle dynamics.  Tighter at high speed (where
        the same steering change produces more lateral force), looser at
        low speed (where fast response is safe).
        """
        max_rate = self.pp_steering_max_rate_per_s
        taper = self.pp_steering_taper_gain
        ceiling = self.max_steering

        # Speed-adaptive jerk limit from lateral jerk budget:
        #   j_lat = v² × steer_jerk × max_steer_rad / (steer_norm × wheelbase)
        #   → max_steer_jerk = j_lat_budget × wheelbase × steer_norm / (v² × max_steer_rad)
        import math as _math
        _v = max(float(speed_mps), 1.0)
        _wheelbase = self.pp_map_ff_wheelbase_m  # 2.5m
        _max_steer_rad = _math.radians(30.0)  # 0.524 rad
        max_jerk = (
            self.pp_steering_jerk_lateral_budget
            * _wheelbase * ceiling
            / (_v * _v * _max_steer_rad)
        )

        # Effective demand: clip to ceiling
        eff_demand = max(-ceiling, min(ceiling, float(demand)))

        # Error to demand
        error = eff_demand - float(current)

        # Distance to ceiling (whichever bound is closer in the direction of travel)
        if error >= 0:
            ceil_margin = ceiling - float(current)
        else:
            ceil_margin = float(current) + ceiling  # distance to -ceiling
        # Use the smaller of demand-error and ceiling-margin
        eff_error = min(abs(error), abs(ceil_margin))
        if error < 0:
            eff_error = -eff_error

        # Preview-aware taper modulation
        urgency = 0.0
        effective_taper = taper
        reversal_detected = (
            abs(curvature_preview_signed) > self.pp_steering_reversal_curvature_min
            and time_to_reversal_s is not None
            and time_to_reversal_s > 0
            and curvature_preview_signed * float(demand) < 0  # opposite signs
            and abs(float(demand)) > 0.01
        )
        if reversal_detected:
            # Physics: steering implied by preview curvature
            # steering_normalized ≈ wheelbase × curvature (same mapping as PP)
            preview_steer_est = self.pp_map_ff_wheelbase_m * curvature_preview_signed
            preview_steer_est = max(-ceiling, min(ceiling, preview_steer_est))
            traversal = abs(float(current) - preview_steer_est)
            urgency = min(1.0, traversal / (time_to_reversal_s * max_rate))
            effective_taper = taper * (1.0 - self.pp_steering_reversal_taper_factor * urgency)

        # Desired rate: proportional to error (tapers near target/ceiling).
        # The speed-adaptive jerk limit constrains rate-of-change, preventing
        # swerving. The taper gain handles deceleration near the target.
        desired_rate = effective_taper * eff_error
        desired_rate = max(-max_rate, min(max_rate, desired_rate))

        # Jerk limit: bound rate change per second
        if dt > 1e-6:
            rate_delta = desired_rate - float(current_rate_per_s)
            max_rate_delta = max_jerk * dt
            limited = abs(rate_delta) > max_rate_delta + 1e-9
            if limited:
                rate_delta = max(-max_rate_delta, min(max_rate_delta, rate_delta))
            new_rate = float(current_rate_per_s) + rate_delta
        else:
            new_rate = desired_rate
            limited = False

        new_rate = max(-max_rate, min(max_rate, new_rate))

        # Step
        new_steering = float(current) + new_rate * dt
        new_steering = max(-ceiling, min(ceiling, new_steering))

        return float(new_steering), float(new_rate), bool(limited), float(urgency)

    def compute_steering(self, current_heading: float, reference_point: dict,
                        vehicle_position: Optional[np.ndarray] = None,
                        current_speed: Optional[float] = None,
                        road_center_reference_t: Optional[float] = None,
                        dt: Optional[float] = None,
                        return_metadata: bool = False,
                        using_stale_perception: bool = False) -> Union[float, Dict[str, Any]]:
        """
        Compute steering command.
        
        Args:
            current_heading: Current vehicle heading (radians)
            reference_point: Reference point from trajectory (x, y, heading)
            vehicle_position: Current vehicle position [x, y] (optional)
            return_metadata: If True, return dict with steering and internal state
        
        Returns:
            Steering command (-1.0 to 1.0) if return_metadata=False
            Dict with steering, errors, and PID state if return_metadata=True
        """
        if vehicle_position is None:
            vehicle_position = np.array([0.0, 0.0])
        
        # Get reference point data
        ref_x = reference_point['x']  # Already in vehicle frame (meters, lateral offset)
        ref_y = reference_point['y']  # Already in vehicle frame (meters, forward distance)
        desired_heading = reference_point['heading']  # Path heading (used for sign + fallback)
        # desired_heading is the path heading in vehicle frame (used for sign + fallback)
        
        # Compute heading error
        # CRITICAL FIX: On curves, ref_heading represents path curvature, not correction needed
        # This causes conflicts: path curves right (ref_heading > 0) but car heading more right
        # → heading_error < 0 (suggests steer left) conflicts with lateral_error > 0 (steer right)
        #
        # Solution: Calculate heading_error as the heading needed to point TOWARD the reference point
        # This represents the correction needed, not the path curvature
        # Heading needed to point toward reference point
        # This is the correction needed, not the path curvature
        heading_to_ref = np.arctan2(ref_x, ref_y) if ref_y > 0.1 else 0.0
        
        # Use path curvature only for feedforward, not for error calculation
        # For error calculation, use heading_to_ref (correction needed)
        # But blend with ref_heading for smooth curves
        raw_ref_curvature_value = reference_point.get('curvature')
        raw_ref_curvature_source = str(reference_point.get('curvature_source', '') or '')
        primary_curvature_abs_value = reference_point.get('curvature_primary_abs')
        lane_curvature_abs_value = reference_point.get('curvature_lane_context_abs')
        primary_curvature_abs = (
            float(primary_curvature_abs_value)
            if isinstance(primary_curvature_abs_value, (int, float))
            and np.isfinite(float(primary_curvature_abs_value))
            else None
        )
        lane_curvature_abs = (
            float(lane_curvature_abs_value)
            if isinstance(lane_curvature_abs_value, (int, float))
            and np.isfinite(float(lane_curvature_abs_value))
            else None
        )
        road_curvature_valid = bool(
            raw_ref_curvature_value is not None
            and np.isfinite(float(raw_ref_curvature_value))
            and raw_ref_curvature_source.lower() not in {"missing", "placeholder"}
        )
        raw_ref_curvature = float(raw_ref_curvature_value) if road_curvature_valid else 0.0
        path_curvature = raw_ref_curvature
        path_curvature_source_used = "reference_point_curvature"
        if primary_curvature_abs is not None:
            curvature_sign = np.sign(raw_ref_curvature) if raw_ref_curvature != 0.0 else 0.0
            if curvature_sign == 0.0:
                curvature_sign = np.sign(desired_heading)
            if curvature_sign == 0.0:
                curvature_sign = 1.0
            path_curvature = float(primary_curvature_abs) * float(curvature_sign)
            path_curvature_source_used = "curvature_primary_abs"
            if not road_curvature_valid:
                road_curvature_valid = True
                raw_ref_curvature_source = str(
                    reference_point.get("curvature_primary_source", "primary_contract")
                    or "primary_contract"
                )
        if path_curvature != 0.0:
            heading_sign = np.sign(desired_heading)
            if heading_sign == 0.0:
                heading_sign = 1.0
            path_curvature = abs(path_curvature) * heading_sign
            path_curvature_for_map_ff = float(path_curvature)
            if self.curve_feedforward_curvature_clamp and self.curve_feedforward_curvature_clamp > 0.0:
                path_curvature = np.clip(
                    path_curvature,
                    -self.curve_feedforward_curvature_clamp,
                    self.curve_feedforward_curvature_clamp
                )
        else:
            path_curvature_for_map_ff = 0.0
        # Preview-based FF fallback: when primary curvature is zero (car hasn't
        # reached the curve yet), use curvature_preview_abs from the 30m lookahead
        # horizon. This gives ~71 frames of advance steering on curve approach.
        _preview_curv_abs = float(reference_point.get('curvature_preview_abs', 0.0) or 0.0)
        if (
            abs(path_curvature_for_map_ff) < self.pp_map_ff_curvature_min
            and _preview_curv_abs >= self.pp_map_ff_curvature_min
        ):
            _preview_sign = np.sign(desired_heading) if desired_heading != 0.0 else 1.0
            path_curvature_for_map_ff = float(_preview_curv_abs) * float(_preview_sign)
            path_curvature_source_used = "curvature_preview_abs"
        dt = float(dt) if dt is not None and np.isfinite(float(dt)) else 0.033
        dt = float(np.clip(dt, 1e-3, 0.25))
        hold_frames = int(round(self.curvature_stale_hold_seconds / dt)) if dt > 0.0 else 0
        if using_stale_perception and not self._was_using_stale_perception:
            self._curvature_hold_frames_remaining = hold_frames
        elif not using_stale_perception:
            self._curvature_hold_frames_remaining = hold_frames

        if abs(path_curvature) >= self.curvature_stale_hold_min_abs and not using_stale_perception:
            self._last_valid_path_curvature = path_curvature

        curvature_hold_active = False
        if (
            using_stale_perception
            and self._curvature_hold_frames_remaining > 0
            and abs(path_curvature) < self.curvature_stale_hold_min_abs
            and abs(self._last_valid_path_curvature) >= self.curvature_stale_hold_min_abs
        ):
            path_curvature = self._last_valid_path_curvature
            curvature_hold_active = True
            self._curvature_hold_frames_remaining -= 1
        elif using_stale_perception:
            if abs(path_curvature) >= self.curvature_stale_hold_min_abs:
                self._last_valid_path_curvature = path_curvature
            self._curvature_hold_frames_remaining = max(0, self._curvature_hold_frames_remaining - 1)
        self._was_using_stale_perception = using_stale_perception

        curve_metric = path_curvature if path_curvature != 0.0 else desired_heading
        curve_metric_source = "path_curvature" if path_curvature != 0.0 else "desired_heading_fallback"
        curve_metric_abs = abs(curve_metric)
        
        # On curves, we need both:
        # 1. Heading to point toward reference (correction)
        # 2. Path curvature (for feedforward)
        # CRITICAL FIX: On curves, use heading_to_ref directly (don't subtract current_heading)
        # Subtracting current_heading causes conflicts: car heading more right → negative heading_error
        # But lateral_error is positive → conflict!
        # Solution: heading_error = heading_to_ref (correction needed to point toward reference)
        # NOTE: heading_to_ref is already computed in vehicle frame.
        # Subtracting current_heading (world frame) causes large sign flips on straights.
        # Use heading_to_ref directly for both straights and curves.
        heading_error = heading_to_ref
        
        # Normalize error to [-pi, pi]
        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))

        # NEW: Smooth heading error to reduce jitter-driven steering oscillations
        if self.smoothed_heading_error is None:
            self.smoothed_heading_error = heading_error
        else:
            heading_alpha = self.heading_error_smoothing_alpha
            # Grade-proportional damping: reduce alpha (more smoothing) on steeper grades
            if abs(self._current_grade_rad) > 0.01:
                grade_damping = min(0.3, abs(self._current_grade_rad) * self.grade_steering_damping_gain)
                heading_alpha = max(0.15, heading_alpha - grade_damping)
            if abs(curve_metric) < self.straight_curvature_threshold:
                heading_alpha = min(0.9, heading_alpha + 0.2)
            self.smoothed_heading_error = (
                heading_alpha * heading_error +
                (1.0 - heading_alpha) * self.smoothed_heading_error
            )
        heading_error_for_control = self.smoothed_heading_error
        
        # Compute lateral error (cross-track error)
        # CRITICAL FIX: ref_x is already in VEHICLE frame (lateral offset from vehicle center)
        # vehicle_position is in WORLD frame (Unity world coordinates)
        # We CANNOT subtract them directly - they're in different coordinate systems!
        #
        # Solution: Use ref_x directly as lateral error (it's already the lateral offset)
        # For small headings, this is correct. For large headings, we need heading correction.
        
        # FIXED: ref_x is already the lateral offset in vehicle frame
        # We don't need to subtract vehicle_position[0] because:
        #   - ref_x is relative to vehicle center (vehicle frame)
        #   - vehicle_position[0] is absolute world position (world frame)
        #   - They're in different coordinate systems!
        #
        # For zero heading: lateral_error = ref_x (directly)
        # For non-zero heading: need to account for heading effect on lateral offset
        #
        # The heading effect: if vehicle is rotated, the lateral offset needs adjustment
        # But ref_x is already in vehicle frame, so for small headings it's correct
        # For large headings, we might need to account for how heading affects perception
        
        # FIXED: Use ref_x directly as lateral error (for recording/analysis)
        # But we need to think about the sign convention for control:
        # - ref_x > 0 means target is to the RIGHT of vehicle center
        # - If target is RIGHT, car is LEFT of target
        # - To move RIGHT (toward target), need to steer RIGHT (positive steering)
        # - PID: negative error → negative output, but we need positive output
        # - So we need to negate the error OR negate the output
        # - We'll negate total_error before PID to keep lateral_error correct for recording
        base_lateral_error = ref_x  # Keep original sign for recording/analysis
        
        # For large headings, the perception might be affected by vehicle rotation
        # But since ref_x is already in vehicle frame, we use it directly
        # The heading error is handled separately in total_error calculation
        heading_abs = abs(current_heading)
        heading_deg = np.degrees(heading_abs)
        
        # For very large headings, perception might be unreliable
        # But ref_x is still the best estimate we have
        lateral_error = base_lateral_error
        
        # NEW: Smooth lateral error to reduce sensitivity to perception noise
        # Perception instability can cause small changes in lane position that propagate to control
        # Smoothing the error prevents control oscillations from perception noise
        if self.smoothed_lateral_error is None:
            self.smoothed_lateral_error = lateral_error
            self._last_lateral_grade_damping = 0.0
            self._last_lateral_error_smoothing_alpha_effective = float(
                self.error_smoothing_alpha
            )
        else:
            # Exponential smoothing: blend new error with previous smoothed error
            _lat_alpha = self.error_smoothing_alpha
            grade_damping_lat = 0.0
            # Grade-proportional damping: reduce alpha (more smoothing) on steeper grades
            if abs(self._current_grade_rad) > 0.01:
                grade_damping_lat = min(
                    0.3,
                    abs(self._current_grade_rad) * self.grade_steering_damping_gain,
                )
                _lat_alpha = max(0.15, _lat_alpha - grade_damping_lat)
            self._last_lateral_grade_damping = float(grade_damping_lat)
            self._last_lateral_error_smoothing_alpha_effective = float(_lat_alpha)
            self.smoothed_lateral_error = (_lat_alpha * lateral_error +
                                         (1.0 - _lat_alpha) * self.smoothed_lateral_error)
        
        # Use smoothed error for control (but store original for recording/analysis)
        # Steering sign convention: positive ref_x means target is to the RIGHT, so steering should be positive.
        lateral_error_for_control = self.smoothed_lateral_error
        lateral_error_for_recording = lateral_error  # Store original for analysis
        
        # FIXED: Prioritize lateral_error when heading_error conflicts
        # Analysis showed 67% of frames have heading/lateral conflicts causing 24% sign errors
        # Solution: When conflicts occur, prioritize lateral_error (more reliable for steering)
        # Only use heading_error for large headings (>10°) or when errors agree
        heading_abs_deg = abs(np.degrees(heading_error_for_control))
        
        # Check if heading_error and lateral_error have opposite signs (conflict)
        has_conflict = (
            (heading_error_for_control > 0 and lateral_error < 0) or
            (heading_error_for_control < 0 and lateral_error > 0)
        )
        
        if heading_abs_deg >= 10.0:
            # Large headings: use heading error primarily (80% heading, 20% lateral)
            # This prevents heading effect from dominating
            total_error = 0.8 * heading_error_for_control + 0.2 * lateral_error
        elif has_conflict:
            # CRITICAL FIX: When conflicts occur, use ONLY lateral_error (smoothed)
            # On curves, heading_error can conflict with lateral_error
            # Lateral error is more reliable for steering direction
            # Use 100% lateral_error to prevent wrong steering sign
            # This is especially important on curves where heading_error might be noisy
            total_error = lateral_error_for_control
        else:
            # Normal operation: use configurable weights (errors agree)
            # Use smoothed lateral error for control to reduce perception noise sensitivity
            total_error = (
                self.heading_weight * heading_error_for_control +
                self.lateral_weight * lateral_error_for_control
            )
        
        # Curvature-aware feedback gain (boost on gentle curves, neutral on sharp)
        feedback_gain = 1.0
        if self.feedback_gain_curvature_max > self.feedback_gain_curvature_min:
            if curve_metric_abs <= self.feedback_gain_curvature_min:
                feedback_gain = self.feedback_gain_max
            elif curve_metric_abs >= self.feedback_gain_curvature_max:
                feedback_gain = self.feedback_gain_min
            else:
                ratio = (curve_metric_abs - self.feedback_gain_curvature_min) / (
                    self.feedback_gain_curvature_max - self.feedback_gain_curvature_min
                )
                feedback_gain = self.feedback_gain_max + ratio * (
                    self.feedback_gain_min - self.feedback_gain_max
                )
        total_error_raw = total_error
        total_error = total_error_raw * feedback_gain

        # Scale error to prevent overreaction
        total_error = np.clip(total_error, -self.error_clip, self.error_clip)
        stored_total_error = total_error_raw
        
        # Add deadband to prevent constant small corrections
        # CRITICAL FIX: Don't apply deadband when on curves - we need continuous steering
        # On curves, even small errors need correction to maintain path following
        is_on_curve = curve_metric_abs > 0.05  # On a curve (curvature > ~3°)
        if abs(total_error) < self.deadband and not is_on_curve:
            # Only apply deadband on straight roads, not on curves
            total_error = 0.0

        
        # Store errors for metadata (use original, not smoothed, for analysis)
        stored_lateral_error = lateral_error_for_recording  # Store original for analysis
        stored_heading_error = heading_error
        
        # FIXED: More aggressive integral reset to prevent accumulation (was 11.63x increase after 6s)
        # Strategy: Multiple reset mechanisms with stricter thresholds
        
        # Mechanism 1: Reset if error is small for extended period (0.3 seconds = 9 frames)
        # CRITICAL FIX: Don't reset if we recently had large error (transition period)
        # When steering maxes out and error becomes small, we need the integral to maintain steering
        # FIXED: Increased threshold and delay to prevent jerky steering after curves
        if abs(total_error) < 0.1:  # Small error threshold
            # Only count small errors if we're not in transition from large error
            # AND we're not in the middle of a curve-to-straight transition
            in_transition = hasattr(self, 'straight_transition_counter') and self.straight_transition_counter < 15
            if not self.recent_large_error and not in_transition:
                self.small_error_count += 1
                if self.small_error_count > 9:  # Slower reset (0.3s instead of 0.2s) for smoother behavior
                    self.pid.reset()
                    self.small_error_count = 0
            else:
                # In transition period - don't count small errors (protect integral)
                self.small_error_count = 0
        else:
            self.small_error_count = 0
        
        # Mechanism 2: Reset if error is large (immediate reset)
        # CRITICAL FIX: Don't reset if steering would be maxed out OR if we're on a curve
        # When steering maxes out or we're on a curve, error is large, but we need to keep integral
        # to maintain steering through the curve
        # FIXED: Disable resets entirely when on curves to prevent jerky steering
        if abs(total_error) > 0.3:  # Large error (likely on curve)
            # Check if we're on a curve (path curvature > threshold)
            is_on_curve = curve_metric_abs > 0.05  # On a curve (curvature > ~3°)
            
            # Estimate if steering would be maxed out
            estimated_steering = abs(self.pid.kp * total_error + self.pid.integral)
            steering_would_be_maxed = estimated_steering > 0.9 * self.max_steering
            
            # CRITICAL FIX: Don't reset if:
            # 1. Steering is maxed out (we need the integral)
            # 2. We're on a curve (error oscillation is normal, don't reset)
            # Only reset if steering is NOT maxed AND we're NOT on a curve
            if not steering_would_be_maxed and not is_on_curve:
                # Reset immediately on large errors (but only if not maxed and not on curve)
                if abs(self.pid.integral) > 0.03:  # Stricter threshold (was 0.05)
                    self.pid.reset()
                    self.small_error_count = 0
            # If steering IS maxed out OR we're on a curve, keep the integral (don't reset)
        
        # Mechanism 3: Reset on sign change (oscillation detection)
        # CRITICAL FIX: Don't reset on sign change if we need constant steering (curves)
        # On curved roads, error naturally oscillates around zero, but we need constant steering
        # FIXED: Disable resets entirely when on curves to prevent jerky steering
        if self.last_error_sign is not None and np.sign(total_error) != self.last_error_sign:
            # Check if we're on a curve (path curvature > threshold)
            is_on_curve = curve_metric_abs > 0.05  # On a curve (curvature > ~3°)
            
            # CRITICAL FIX: Never reset on sign change when on a curve
            # Error oscillation is normal on curves - we need constant steering, not resets
            if is_on_curve:
                # On curve - don't reset, keep integral to maintain steering
                pass  # Keep integral
            else:
                # Not on curve - check if this is true oscillation (small errors) or overshooting
                error_magnitude = abs(total_error)
                last_error_magnitude = abs(self.last_error) if hasattr(self, 'last_error') else 0.0
                
                # CRITICAL FIX: Don't reset if we just had a large error and are now correcting
                # This prevents reset when steering maxes out and then error becomes small
                was_large_error = last_error_magnitude > 0.3  # Had large error (steering was maxed)
                is_small_error = error_magnitude < 0.15  # Now small error (correcting)
                is_overshooting = (last_error_magnitude > 0.2 and error_magnitude > 0.2)  # Large → large opposite
                
                # Only reset if:
                # 1. Both errors are small (< 0.15) - true oscillation around zero
                # 2. OR we're overshooting (large → large opposite, not correcting)
                # DO NOT reset if: large error → small error (we're successfully correcting!)
                should_reset = False
                if last_error_magnitude < 0.15 and error_magnitude < 0.15:
                    # Both small - true oscillation, safe to reset
                    should_reset = True
                elif is_overshooting:
                    # Large → large opposite - overshooting, reset
                    should_reset = True
                # Otherwise: large → small means we're correcting, KEEP integral!
                
                if should_reset:
                    # Error changed sign and it's true oscillation or overshooting - reset integral
                    self.pid.reset()
                    self.small_error_count = 0
                # Otherwise, keep integral to maintain constant steering
        self.last_error_sign = np.sign(total_error) if abs(total_error) > 0.01 else None
        if not hasattr(self, 'last_error'):
            self.last_error = 0.0
        self.last_error = total_error  # Store for next frame comparison
        
        # Mechanism 4: Periodic reset with integral decay (every 0.67 seconds = 20 frames)
        # CRITICAL FIX: Don't decay if steering is maxed or we recently had large error
        # When steering maxes out or error is large, we need the integral to maintain steering
        if not hasattr(self, 'reset_counter'):
            self.reset_counter = 0
        self.reset_counter += 1
        if self.reset_counter > 20:  # Every 0.67 seconds (was 1 second = 30 frames)
            # Estimate if steering would be maxed out
            estimated_steering = abs(self.pid.kp * total_error + self.pid.integral)
            steering_would_be_maxed = estimated_steering > 0.9 * self.max_steering
            error_is_large = abs(total_error) > 0.3  # On a curve (large error)
            
            # Only apply decay if:
            # 1. Steering is NOT maxed out
            # 2. Error is NOT large (not on a curve)
            # 3. We did NOT recently have large error (not in transition period)
            if not steering_would_be_maxed and not error_is_large and not self.recent_large_error:
                if abs(self.pid.integral) > 0.03:  # Stricter threshold (was 0.05)
                    # NEW: Apply exponential decay instead of full reset (smoother)
                    decay_factor = 0.5  # Reduce integral by 50%
                    self.pid.integral *= decay_factor
            # If steering is maxed, error is large, or we recently had large error, don't decay
            self.reset_counter = 0
        
        # Track if we recently had large error (on a curve)
        # This helps protect integral during transition from large error to small error
        if abs(total_error) > 0.3:
            self.large_error_frames = min(30, self.large_error_frames + 2)  # Build up quickly, max 30 frames
            self.recent_large_error = True
        else:
            # Decay the "recent large error" flag slowly
            # Keep it for ~1 second (30 frames) after error becomes small (transition period)
            # This protects integral when steering maxes out and then error becomes small
            if self.large_error_frames > 0:
                self.large_error_frames = max(0, self.large_error_frames - 1)  # Decay slowly (1 frame per update)
            if self.large_error_frames == 0:
                self.recent_large_error = False
        
        # Mechanism 5: FIXED - More aggressive integral decay to prevent accumulation
        # CRITICAL FIX: Don't decay integral when on a curve (large error) or when steering is maxed
        # When steering maxes out or error is large, we need the integral to maintain steering
        # Also protect during transition from large error to small error (recent_large_error)
        # Estimate if steering would be maxed out
        estimated_steering = abs(self.pid.kp * total_error + self.pid.integral)
        steering_would_be_maxed = estimated_steering > 0.9 * self.max_steering
        error_is_large = abs(total_error) > 0.3  # On a curve (large error)
        
        # Only apply decay if:
        # 1. Steering is NOT maxed out
        # 2. Error is NOT large (not on a curve)
        # 3. We did NOT recently have large error (not in transition period)
        # If steering is maxed, error is large, or we recently had large error, we need the integral
        if not steering_would_be_maxed and not error_is_large and not self.recent_large_error:
            # REVERTED: Back to 0.90 decay (was working better than 0.95)
            # Analysis showed 0.95 decay made things WORSE (13.19x vs 5.54x)
            # 0.90 decay (10% per frame) is stronger and was working better
            if abs(self.pid.integral) > 0.01:  # Restored threshold (was 0.005)
                # Apply decay factor (0.90 = 10% decay per frame, was 0.95 = 5%)
                # Stronger decay prevents accumulation more effectively
                decay_factor = 0.90
                self.pid.integral *= decay_factor
            elif abs(self.pid.integral) > 0.005:  # Light decay threshold
                # Light decay (0.99 = 1% decay per frame) for smaller integrals
                decay_factor = 0.99
                self.pid.integral *= decay_factor
        # If steering IS maxed out OR error is large (on curve), don't decay the integral
        
        # PP telemetry defaults
        pp_alpha = 0.0
        pp_lookahead_distance = 0.0
        pp_geometric_steering = 0.0
        pp_feedback_steering_val = 0.0
        pp_ref_jump_clamped = False
        pp_stale_hold_active = False
        pp_steering_jerk_limited = False
        _profile_urgency = 0.0
        pp_curve_local_floor_active = False
        pp_curve_local_floor_m = 0.0
        pp_curve_local_lookahead_pre_floor = 0.0
        pp_curve_local_lookahead_post_floor = 0.0
        pp_curve_local_shorten_slew_active = False
        pp_curve_local_shorten_delta_m = 0.0
        stanley_heading_term = 0.0
        stanley_crosstrack_term = 0.0
        stanley_speed = current_speed if current_speed is not None else 0.0
        total_error_scaled = total_error
        pp_curve_local_state = str(
            reference_point.get(
                "curve_local_state",
                reference_point.get(
                    "curve_intent_state",
                    reference_point.get("curve_phase_state", "STRAIGHT"),
                ),
            )
            or "STRAIGHT"
        ).strip().upper()
        if pp_curve_local_state not in {"STRAIGHT", "ENTRY", "COMMIT", "REARM"}:
            pp_curve_local_state = "STRAIGHT"

        if self.control_mode == "pure_pursuit":
            # Pure Pursuit: compute steering from geometry, not error correction
            pp_ref_x = float(reference_point['x'])
            pp_ref_y = float(reference_point['y'])

            # Ref jump clamping (second safety net after trajectory's jump clamp)
            ref_x_delta = pp_ref_x - self._pp_last_ref_x
            if abs(ref_x_delta) > self.pp_ref_jump_clamp:
                pp_ref_x = self._pp_last_ref_x + np.sign(ref_x_delta) * self.pp_ref_jump_clamp
                pp_ref_jump_clamped = True
            self._pp_last_ref_x = pp_ref_x

            # Reset the slew anchor on every STRAIGHT frame — stale or not.
            # The floor block (below) only runs in ENTRY/COMMIT state, so
            # _pp_last_local_lookahead is never decremented during STRAIGHT frames.
            # If a brief early-ENTRY anticipation window set it to a high value
            # (e.g. 7.2m from the straight reference distance), that stale value
            # carries forward — even through stale-perception frames — and inflates
            # pp_post on the next real ENTRY, creating a >2m rescue step → jerk.
            # Resetting here (before both stale and non-stale branches) ensures
            # each curve entry always starts from scratch.
            if pp_curve_local_state == "STRAIGHT":
                self._pp_last_local_lookahead = None

            if using_stale_perception:
                self._pp_stale_frames += 1
                pp_stale_hold_active = True
                pp_geometric_steering = self._pp_last_valid_steering * (
                    self.pp_stale_decay ** self._pp_stale_frames
                )
                self._pp_last_steering_rate *= self.pp_stale_decay
            else:
                self._pp_stale_frames = 0
                ld = np.sqrt(pp_ref_x**2 + pp_ref_y**2)
                ld = max(ld, self.pp_min_lookahead)
                pp_curve_local_lookahead_pre_floor = float(ld)
                if (
                    self.pp_curve_local_lookahead_floor_enabled
                    and self._curve_state_rank(pp_curve_local_state)
                    >= self._curve_state_rank(self.pp_curve_local_floor_state_min)
                ):
                    speed_for_floor = (
                        float(current_speed)
                        if current_speed is not None and np.isfinite(float(current_speed))
                        else float(reference_point.get("velocity", 0.0) or 0.0)
                    )
                    if self.pp_curve_local_floor_formula_enabled:
                        pp_curve_local_floor_m = float(
                            self._compute_pp_curve_local_floor_formula(
                                speed_for_floor, path_curvature_for_map_ff
                            )
                        )
                    else:
                        pp_curve_local_floor_m = float(
                            self._lookup_pp_curve_local_floor(speed_for_floor)
                        )
                    if ld < pp_curve_local_floor_m - 1e-6:
                        pp_curve_local_floor_active = True
                    ld = max(ld, pp_curve_local_floor_m)
                    if (
                        self.pp_curve_local_shorten_slew_m_per_frame > 0.0
                        and self._pp_last_local_lookahead is not None
                        and np.isfinite(float(self._pp_last_local_lookahead))
                    ):
                        min_allowed = float(self._pp_last_local_lookahead) - float(
                            self.pp_curve_local_shorten_slew_m_per_frame
                        )
                        if ld < min_allowed:
                            pp_curve_local_shorten_slew_active = True
                            pp_curve_local_shorten_delta_m = float(min_allowed - ld)
                            ld = min_allowed
                pp_curve_local_lookahead_post_floor = float(ld)
                # Only anchor the slew to values where the floor is actually
                # binding (pp_pre < floor).  When pp_pre naturally exceeds the
                # floor (e.g. during the straight approach before curve entry),
                # the anchor stays at None so the slew does not carry over the
                # inflated straight reference into the first real ENTRY frame.
                if pp_curve_local_floor_active:
                    self._pp_last_local_lookahead = float(ld)
                alpha = np.arctan2(pp_ref_x, pp_ref_y)

                wheelbase = 2.5
                steering_rad = np.arctan(2.0 * wheelbase * np.sin(alpha) / ld)
                max_steering_rad = np.radians(30.0)
                pp_geometric_steering = float(
                    np.clip(steering_rad / max_steering_rad, -1.0, 1.0)
                )
                pp_geometric_steering *= self.max_steering
                self._pp_last_valid_steering = pp_geometric_steering
                pp_alpha = float(alpha)
                pp_lookahead_distance = float(ld)

            pp_feedback_steering_val = float(
                self.pid.update(lateral_error_for_control, dt) * self.pp_feedback_gain
            )

            feedforward_steering = pp_geometric_steering
            feedback_steering = pp_feedback_steering_val
            steering_before_limits = pp_geometric_steering + pp_feedback_steering_val
            speed_gain_final = 1.0
            speed_gain_scale = 0.0
            speed_gain_applied = False
            curve_gain_scheduled = 1.0
            curve_feedforward_scale = 1.0
            abs_curvature = curve_metric_abs

        else:
            # PID / Stanley: feedforward from curvature + feedback from error
            wheelbase = 2.5
            if not hasattr(self, 'smoothed_path_curvature'):
                self.smoothed_path_curvature = 0.0
            smoothing_alpha = self.curvature_smoothing_alpha
            if abs(path_curvature - self.smoothed_path_curvature) > self.curvature_transition_threshold:
                smoothing_alpha = min(smoothing_alpha, self.curvature_transition_alpha)
            self.smoothed_path_curvature = (
                smoothing_alpha * path_curvature +
                (1.0 - smoothing_alpha) * self.smoothed_path_curvature
            )

            curvature_preview = float(reference_point.get('curvature_preview', 0.0) or 0.0)
            preview_blend = 0.3
            if (
                abs(curvature_preview) > abs(self.smoothed_path_curvature) + 0.001
                and abs(curvature_preview) > 0.003
            ):
                self.smoothed_path_curvature = (
                    (1.0 - preview_blend) * self.smoothed_path_curvature
                    + preview_blend * curvature_preview
                )

            feedforward_steering = 0.0
            curve_gain_scheduled = 1.0
            abs_curvature = abs(self.smoothed_path_curvature)
            speed_gain_final = 1.0
            speed_gain_scale = 0.0
            speed_gain_applied = False
            if self.curve_feedforward_curvature_min is not None and self.curve_feedforward_curvature_max is not None:
                min_curv = max(1e-6, self.curve_feedforward_curvature_min)
                max_curv = max(min_curv, self.curve_feedforward_curvature_max)
                if abs_curvature <= min_curv:
                    curve_gain_scheduled = self.curve_feedforward_gain_min
                elif abs_curvature >= max_curv:
                    curve_gain_scheduled = self.curve_feedforward_gain_max
                else:
                    ratio = (abs_curvature - min_curv) / (max_curv - min_curv)
                    curve_gain_scheduled = self.curve_feedforward_gain_min + ratio * (
                        self.curve_feedforward_gain_max - self.curve_feedforward_gain_min
                    )

            curve_feedforward_scale = 1.0
            for bin_cfg in self.curve_feedforward_bins:
                if not isinstance(bin_cfg, dict):
                    continue
                min_curv = float(bin_cfg.get('min_curvature', 0.0))
                max_curv = float(bin_cfg.get('max_curvature', float('inf')))
                if abs_curvature < min_curv or abs_curvature >= max_curv:
                    continue
                curve_feedforward_scale = float(bin_cfg.get('gain_scale', 1.0))
                break

            if current_speed is not None and self.speed_gain_max_speed > self.speed_gain_min_speed:
                if current_speed <= self.speed_gain_min_speed:
                    speed_gain = self.speed_gain_min
                elif current_speed >= self.speed_gain_max_speed:
                    speed_gain = self.speed_gain_max
                else:
                    ratio = (current_speed - self.speed_gain_min_speed) / (
                        self.speed_gain_max_speed - self.speed_gain_min_speed
                    )
                    speed_gain = self.speed_gain_min + ratio * (self.speed_gain_max - self.speed_gain_min)
                if self.speed_gain_curvature_max > self.speed_gain_curvature_min:
                    if curve_metric_abs <= self.speed_gain_curvature_min:
                        speed_gain_scale = 1.0
                    elif curve_metric_abs >= self.speed_gain_curvature_max:
                        speed_gain_scale = 0.0
                    else:
                        ratio = (curve_metric_abs - self.speed_gain_curvature_min) / (
                            self.speed_gain_curvature_max - self.speed_gain_curvature_min
                        )
                        speed_gain_scale = 1.0 - ratio
                else:
                    speed_gain_scale = 1.0
                speed_gain_final = 1.0 + (speed_gain - 1.0) * speed_gain_scale
                speed_gain_applied = abs(speed_gain_final - 1.0) > 1e-3

            min_curv_ff = max(1e-6, self.curve_feedforward_curvature_min or 0.0)
            if abs_curvature >= min_curv_ff:
                scaled_curvature = self.smoothed_path_curvature
                if abs(self.smoothed_path_curvature) > self.curvature_scale_threshold:
                    scaled_curvature = self.smoothed_path_curvature * self.curvature_scale_factor
                raw_steering = wheelbase * scaled_curvature
                max_steering_rad = np.radians(30.0)
                feedforward_steering = np.clip(raw_steering / max_steering_rad, -1.0, 1.0)
                feedforward_steering *= self.max_steering
                if abs_curvature >= self.curve_feedforward_threshold:
                    feedforward_steering *= self.curve_feedforward_gain * curve_gain_scheduled
                feedforward_steering *= curve_feedforward_scale
                feedforward_steering = np.clip(feedforward_steering, -self.max_steering, self.max_steering)

            # Track curve-to-straight transition for smooth integral decay
            is_on_curve = curve_metric_abs > 0.05
            if not hasattr(self, 'was_on_curve'):
                self.was_on_curve = False
            if not hasattr(self, 'straight_transition_counter'):
                self.straight_transition_counter = 0

            transition_to_straight = self.was_on_curve and not is_on_curve
            transition_to_curve = not self.was_on_curve and is_on_curve

            if not hasattr(self, '_curve_entry_decay_remaining'):
                self._curve_entry_decay_remaining = 0
            if transition_to_curve:
                self._curve_entry_decay_remaining = 5
            if self._curve_entry_decay_remaining > 0:
                self.pid.integral *= 0.35
                self._curve_entry_decay_remaining -= 1

            if transition_to_straight:
                self.straight_transition_counter = 0

            if not is_on_curve and self.straight_transition_counter < 15:
                if abs(total_error) < 0.15:
                    decay_factor = 0.70
                    self.pid.integral *= decay_factor
                    self.straight_transition_counter += 1
                else:
                    self.straight_transition_counter = 0
            elif is_on_curve:
                self.straight_transition_counter = 0

            self.was_on_curve = is_on_curve

            if self.control_mode == "stanley":
                stanley_heading_term = self.stanley_heading_weight * heading_error
                denom = max(self.stanley_soft_speed, float(stanley_speed))
                stanley_crosstrack_term = np.arctan2(
                    self.stanley_k * lateral_error_for_control,
                    denom,
                )
                feedback_steering = stanley_heading_term + stanley_crosstrack_term
            else:
                feedback_steering = self.pid.update(total_error, dt)

            steering_before_limits = feedforward_steering + feedback_steering
            if speed_gain_final != 1.0:
                steering_before_limits *= speed_gain_final
        steering_pre_rate_limit = steering_before_limits
        steering_post_rate_limit = steering_before_limits
        steering_post_jerk_limit = steering_before_limits
        steering_post_sign_flip = steering_before_limits
        steering_post_hard_clip = steering_before_limits
        steering_post_smoothing = steering_before_limits
        steering_rate_limited_active = False
        steering_jerk_limited_active = False
        steering_hard_clip_active = False
        steering_smoothing_active = False
        steering_rate_limited_delta = 0.0
        steering_jerk_limited_delta = 0.0
        steering_hard_clip_delta = 0.0
        steering_smoothing_delta = 0.0
        steering_rate_limit_base_from_error = 0.0
        steering_rate_limit_curve_scale = 1.0
        steering_rate_limit_curve_metric_abs = float(curve_metric_abs)
        steering_rate_limit_curve_metric_source = curve_metric_source
        steering_rate_limit_curve_min = 0.0
        steering_rate_limit_curve_max = 0.0
        steering_rate_limit_scale_min = 0.0
        steering_rate_limit_curve_regime_code = 0.0
        steering_rate_limit_after_curve = 0.0
        steering_rate_limit_after_floor = 0.0
        steering_rate_limit_effective = 0.0
        steering_rate_limit_effective_raw = 0.0
        steering_rate_limit_effective_smoothed = 0.0
        steering_rate_limit_transition_active = False
        steering_rate_limit_requested_delta = 0.0
        steering_rate_limit_margin = 0.0
        steering_rate_limit_unlock_delta_needed = 0.0
        curve_entry_assist_active = False
        curve_entry_assist_triggered = False
        curve_entry_assist_rearm_remaining = int(self._curve_entry_assist_rearm_remaining)
        steering_jerk_limit_requested_rate_delta = 0.0
        steering_jerk_limit_allowed_rate_delta = 0.0
        steering_jerk_limit_margin = 0.0
        steering_jerk_limit_unlock_rate_delta_needed = 0.0
        curve_entry_schedule_active = False
        curve_entry_schedule_triggered = False
        curve_entry_schedule_handoff_triggered = False
        curve_entry_schedule_frames_remaining = int(self._curve_entry_schedule_frames_remaining)
        curve_commit_mode_active = False
        curve_commit_mode_triggered = False
        curve_commit_mode_handoff_triggered = False
        curve_commit_mode_frames_remaining = int(self._curve_commit_mode_frames_remaining)
        dynamic_curve_rate_request_delta = 0.0
        dynamic_curve_rate_deficit = 0.0
        dynamic_curve_rate_boost = 0.0
        dynamic_curve_jerk_boost_factor = 1.0
        dynamic_curve_authority_active = False
        dynamic_curve_lateral_accel_est_g = 0.0
        dynamic_curve_lateral_jerk_est_gps = 0.0
        dynamic_curve_lateral_jerk_est_smoothed_gps = 0.0
        dynamic_curve_speed_scale = 1.0
        dynamic_curve_comfort_scale = 1.0
        dynamic_curve_comfort_accel_gate = 1.0
        dynamic_curve_comfort_jerk_penalty = 1.0
        dynamic_curve_rate_boost_cap_effective = self.dynamic_curve_rate_boost_max
        dynamic_curve_jerk_boost_cap_effective = self.dynamic_curve_jerk_boost_max_factor
        dynamic_curve_hard_clip_boost = 0.0
        dynamic_curve_hard_clip_boost_cap_effective = self.dynamic_curve_hard_clip_boost_max
        dynamic_curve_hard_clip_limit_effective = self.max_steering
        dynamic_curve_entry_governor_active = False
        dynamic_curve_entry_governor_scale = 1.0
        dynamic_curve_entry_governor_rate_scale = 1.0
        dynamic_curve_entry_governor_jerk_scale = 1.0
        steering_authority_gap = 0.0
        steering_transfer_ratio = 1.0
        steering_first_limiter_stage_code = 0.0
        curve_unwind_active = False
        curve_unwind_frames_remaining = int(self._curve_unwind_frames_remaining)
        curve_unwind_progress = 0.0
        curve_unwind_rate_scale = 1.0
        curve_unwind_jerk_scale = 1.0
        curve_unwind_integral_decay_applied = 1.0
        turn_feasibility_active = False
        turn_feasibility_infeasible = False
        turn_feasibility_curvature_abs = 0.0
        turn_feasibility_speed_mps = 0.0
        turn_feasibility_required_lat_accel_g = 0.0
        turn_feasibility_comfort_limit_g = 0.0
        turn_feasibility_peak_limit_g = 0.0
        turn_feasibility_selected_limit_g = 0.0
        turn_feasibility_margin_g = 0.0
        turn_feasibility_speed_limit_mps = 0.0
        turn_feasibility_speed_delta_mps = 0.0
        
        # Get PID internal state
        pid_integral = self.pid.integral
        pid_derivative = 0.0
        if self.pid.prev_time is not None and dt > 0:
            pid_derivative = self.pid.kd * ((total_error - self.pid.prev_error) / dt)
        
        # FIXED: Add steering rate limiting to prevent sudden changes and oscillation
        # CRITICAL FIX: Adaptive rate limiting - allow faster changes when error is large
        # Analysis showed rate limiting prevents recovery from large errors
        # Solution: Increase rate limit when error is large (need quick recovery)
        if not hasattr(self, 'last_steering'):
            self.last_steering = 0.0
        
        # Adaptive rate limiting based on error magnitude
        # Small errors: Slow rate limit (smoothness)
        # Large errors: Fast rate limit (recovery)
        error_magnitude = abs(total_error)
        is_straight = curve_metric_abs < self.straight_curvature_threshold
        is_control_straight_proxy = is_straight
        curve_phase_source = "metric_proxy"
        preview_curvature_raw = reference_point.get("curvature_preview")
        preview_curvature_valid = False
        preview_curvature_abs = 0.0
        try:
            if preview_curvature_raw is not None:
                preview_curvature_abs = float(abs(float(preview_curvature_raw)))
                preview_curvature_valid = bool(np.isfinite(preview_curvature_abs))
                if not preview_curvature_valid:
                    preview_curvature_abs = 0.0
        except (TypeError, ValueError):
            preview_curvature_valid = False
            preview_curvature_abs = 0.0
        curve_anticipation_score = 0.0
        curve_anticipation_score_raw = 0.0
        curve_anticipation_active = False
        curve_anticipation_source = ""
        curve_anticipation_term_curvature = 0.0
        curve_anticipation_term_heading = 0.0
        curve_anticipation_term_far_rise = 0.0
        curve_anticipation_distance_weight = 1.0
        curve_scheduler_mode = str(reference_point.get("curve_scheduler_mode", "") or "")
        curve_phase = 0.0
        curve_phase_raw = 0.0
        curve_phase_state = "STRAIGHT"
        curve_phase_rearm_event = False
        curve_phase_entry_frames = 0
        curve_phase_rearm_hold_frames = 0
        curve_phase_term_preview = 0.0
        curve_phase_term_path = 0.0
        curve_phase_term_rise = 0.0
        curve_phase_curvature_rise_abs = 0.0
        curve_intent = 0.0
        curve_intent_raw = 0.0
        curve_intent_state = "STRAIGHT"
        curve_intent_term_preview = 0.0
        curve_intent_term_path = 0.0
        curve_intent_term_rise = 0.0
        curve_intent_confidence = 0.0
        curve_intent_speed_guardrail_active = False
        curve_intent_speed_guardrail_cap_mps = 0.0
        curve_intent_speed_guardrail_confidence = 0.0
        reference_lookahead_target = 0.0
        reference_lookahead_target_pre_entry_guard = 0.0
        reference_lookahead_after_slew = 0.0
        reference_lookahead_active = 0.0
        reference_lookahead_owner_mode = "unknown"
        reference_lookahead_entry_weight_source = "unknown"
        reference_lookahead_fallback_active = False
        reference_lookahead_entry_shorten_guard_active = False
        reference_lookahead_entry_shorten_guard_delta_m = 0.0
        curve_local_entry_severity = 0.0
        curve_local_entry_on_effective = 0.0
        curve_local_phase_distance_start_effective_m = 0.0
        curve_local_phase_time_start_effective_s = 0.0
        curve_local_entry_driver = "none"
        curve_local_arm_ready = False
        curve_local_time_ready = False
        curve_local_in_curve_now = False
        curve_local_commit_ready = False
        curve_local_commit_driver = "none"
        curve_local_arm_phase_raw = 0.0
        curve_local_sustain_phase_raw = 0.0
        curve_local_path_sustain_active = False
        try:
            curve_anticipation_score = float(
                reference_point.get("curve_anticipation_score", 0.0) or 0.0
            )
            if not np.isfinite(curve_anticipation_score):
                curve_anticipation_score = 0.0
        except (TypeError, ValueError):
            curve_anticipation_score = 0.0
        try:
            curve_anticipation_score_raw = float(
                reference_point.get("curve_anticipation_score_raw", 0.0) or 0.0
            )
            if not np.isfinite(curve_anticipation_score_raw):
                curve_anticipation_score_raw = 0.0
        except (TypeError, ValueError):
            curve_anticipation_score_raw = 0.0
        curve_anticipation_active = bool(reference_point.get("curve_anticipation_active", False))
        curve_anticipation_source = str(reference_point.get("curve_anticipation_source", "") or "")
        try:
            curve_anticipation_term_curvature = float(
                reference_point.get("curve_anticipation_term_curvature", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            curve_anticipation_term_curvature = 0.0
        try:
            curve_anticipation_term_heading = float(
                reference_point.get("curve_anticipation_term_heading", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            curve_anticipation_term_heading = 0.0
        try:
            curve_anticipation_term_far_rise = float(
                reference_point.get("curve_anticipation_term_far_rise", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            curve_anticipation_term_far_rise = 0.0
        try:
            curve_anticipation_distance_weight = float(
                reference_point.get("curve_anticipation_distance_weight", 1.0) or 1.0
            )
        except (TypeError, ValueError):
            curve_anticipation_distance_weight = 1.0
        try:
            curve_phase = float(reference_point.get("curve_phase", 0.0) or 0.0)
            if not np.isfinite(curve_phase):
                curve_phase = 0.0
        except (TypeError, ValueError):
            curve_phase = 0.0
        try:
            curve_phase_raw = float(reference_point.get("curve_phase_raw", curve_phase) or curve_phase)
            if not np.isfinite(curve_phase_raw):
                curve_phase_raw = curve_phase
        except (TypeError, ValueError):
            curve_phase_raw = curve_phase
        curve_phase_state = str(reference_point.get("curve_phase_state", "STRAIGHT") or "STRAIGHT")
        curve_phase_rearm_event = bool(reference_point.get("curve_phase_rearm_event", False))
        try:
            curve_phase_entry_frames = int(reference_point.get("curve_phase_entry_frames", 0) or 0)
        except (TypeError, ValueError):
            curve_phase_entry_frames = 0
        try:
            curve_phase_rearm_hold_frames = int(
                reference_point.get("curve_phase_rearm_hold_frames", 0) or 0
            )
        except (TypeError, ValueError):
            curve_phase_rearm_hold_frames = 0
        try:
            curve_phase_term_preview = float(
                reference_point.get("curve_phase_term_preview", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            curve_phase_term_preview = 0.0
        try:
            curve_phase_term_path = float(
                reference_point.get("curve_phase_term_path", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            curve_phase_term_path = 0.0
        try:
            curve_phase_term_rise = float(
                reference_point.get("curve_phase_term_rise", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            curve_phase_term_rise = 0.0
        try:
            curve_phase_term_time = float(
                reference_point.get("curve_phase_term_time", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            curve_phase_term_time = 0.0
        try:
            curve_phase_curvature_rise_abs = float(
                reference_point.get("curve_phase_curvature_rise_abs", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            curve_phase_curvature_rise_abs = 0.0
        curve_preview_far_upcoming = bool(
            reference_point.get(
                "curve_preview_far_upcoming",
                reference_point.get("curve_phase_preview_upcoming", False),
            )
        )
        try:
            curve_preview_far_phase = float(
                reference_point.get("curve_preview_far_phase", 0.0) or 0.0
            )
            if not np.isfinite(curve_preview_far_phase):
                curve_preview_far_phase = 0.0
        except (TypeError, ValueError):
            curve_preview_far_phase = 0.0
        try:
            curve_local_phase = float(
                reference_point.get("curve_local_phase", curve_phase) or curve_phase
            )
            if not np.isfinite(curve_local_phase):
                curve_local_phase = curve_phase
        except (TypeError, ValueError):
            curve_local_phase = curve_phase
        try:
            curve_local_phase_raw = float(
                reference_point.get("curve_local_phase_raw", curve_phase_raw) or curve_phase_raw
            )
            if not np.isfinite(curve_local_phase_raw):
                curve_local_phase_raw = curve_local_phase
        except (TypeError, ValueError):
            curve_local_phase_raw = curve_local_phase
        curve_local_state = str(
            reference_point.get("curve_local_state", curve_phase_state) or curve_phase_state
        )
        curve_local_phase_source = str(
            reference_point.get("curve_local_phase_source", curve_phase_source) or curve_phase_source
        )
        curve_local_reentry_ready = bool(
            reference_point.get("curve_local_reentry_ready", False)
        )
        scheduler_curve_local_phase = float(curve_local_phase)
        scheduler_curve_local_phase_raw = float(curve_local_phase_raw)
        scheduler_curve_local_state = str(curve_local_state or "STRAIGHT")
        scheduler_curve_local_phase_source = str(curve_local_phase_source or "")
        scheduler_curve_local_reentry_ready = bool(curve_local_reentry_ready)
        try:
            reference_lookahead_local_gate_weight = float(
                reference_point.get("reference_lookahead_local_gate_weight", 0.0) or 0.0
            )
            if not np.isfinite(reference_lookahead_local_gate_weight):
                reference_lookahead_local_gate_weight = 0.0
        except (TypeError, ValueError):
            reference_lookahead_local_gate_weight = 0.0
        try:
            time_to_next_curve_start_s = float(
                reference_point.get("time_to_next_curve_start_s", np.nan)
            )
            if not np.isfinite(time_to_next_curve_start_s):
                time_to_next_curve_start_s = None
        except (TypeError, ValueError):
            time_to_next_curve_start_s = None
        curve_local_available = (
            "curve_local_phase" in reference_point
            or "curve_local_state" in reference_point
            or "curve_preview_far_upcoming" in reference_point
        )
        curve_intent_available = (
            "curve_intent" in reference_point
            or "curve_phase" in reference_point
        )
        try:
            curve_intent = float(reference_point.get("curve_intent", curve_phase) or curve_phase)
            if not np.isfinite(curve_intent):
                curve_intent = curve_phase
        except (TypeError, ValueError):
            curve_intent = curve_phase
        try:
            curve_intent_raw = float(
                reference_point.get("curve_intent_raw", curve_phase_raw) or curve_phase_raw
            )
            if not np.isfinite(curve_intent_raw):
                curve_intent_raw = curve_intent
        except (TypeError, ValueError):
            curve_intent_raw = curve_intent
        curve_intent_state = str(
            reference_point.get("curve_intent_state", curve_phase_state) or curve_phase_state
        )
        try:
            curve_intent_term_preview = float(
                reference_point.get("curve_intent_term_preview", curve_phase_term_preview) or curve_phase_term_preview
            )
        except (TypeError, ValueError):
            curve_intent_term_preview = curve_phase_term_preview
        try:
            curve_intent_term_path = float(
                reference_point.get("curve_intent_term_path", curve_phase_term_path) or curve_phase_term_path
            )
        except (TypeError, ValueError):
            curve_intent_term_path = curve_phase_term_path
        try:
            curve_intent_term_rise = float(
                reference_point.get("curve_intent_term_rise", curve_phase_term_rise) or curve_phase_term_rise
            )
        except (TypeError, ValueError):
            curve_intent_term_rise = curve_phase_term_rise
        try:
            curve_intent_confidence = float(reference_point.get("curve_intent_confidence", 0.0) or 0.0)
            if not np.isfinite(curve_intent_confidence):
                curve_intent_confidence = 0.0
        except (TypeError, ValueError):
            curve_intent_confidence = 0.0
        curve_intent_speed_guardrail_active = bool(
            reference_point.get("curve_intent_speed_guardrail_active", False)
        )
        try:
            curve_intent_speed_guardrail_cap_mps = float(
                reference_point.get("curve_intent_speed_guardrail_cap_mps", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            curve_intent_speed_guardrail_cap_mps = 0.0
        try:
            curve_intent_speed_guardrail_confidence = float(
                reference_point.get("curve_intent_speed_guardrail_confidence", curve_intent_confidence)
                or curve_intent_confidence
            )
            if not np.isfinite(curve_intent_speed_guardrail_confidence):
                curve_intent_speed_guardrail_confidence = curve_intent_confidence
        except (TypeError, ValueError):
            curve_intent_speed_guardrail_confidence = curve_intent_confidence
        try:
            reference_lookahead_target = float(
                reference_point.get("reference_lookahead_target", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            reference_lookahead_target = 0.0
        try:
            reference_lookahead_target_pre_entry_guard = float(
                reference_point.get(
                    "reference_lookahead_target_pre_entry_guard",
                    reference_lookahead_target,
                )
                or reference_lookahead_target
            )
        except (TypeError, ValueError):
            reference_lookahead_target_pre_entry_guard = reference_lookahead_target
        try:
            reference_lookahead_after_slew = float(
                reference_point.get("reference_lookahead_after_slew", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            reference_lookahead_after_slew = 0.0
        try:
            reference_lookahead_active = float(
                reference_point.get("reference_lookahead_active", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            reference_lookahead_active = 0.0
        reference_lookahead_owner_mode = str(
            reference_point.get("reference_lookahead_owner_mode", "unknown") or "unknown"
        )
        reference_lookahead_entry_weight_source = str(
            reference_point.get("reference_lookahead_entry_weight_source", "unknown") or "unknown"
        )
        reference_lookahead_fallback_active = bool(
            reference_point.get("reference_lookahead_fallback_active", False)
        )
        reference_lookahead_entry_shorten_guard_active = bool(
            reference_point.get("reference_lookahead_entry_shorten_guard_active", False)
        )
        try:
            reference_lookahead_entry_shorten_guard_delta_m = float(
                reference_point.get("reference_lookahead_entry_shorten_guard_delta_m", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            reference_lookahead_entry_shorten_guard_delta_m = 0.0
        try:
            curve_local_entry_severity = float(
                reference_point.get("curve_local_entry_severity", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            curve_local_entry_severity = 0.0
        try:
            curve_local_entry_on_effective = float(
                reference_point.get("curve_local_entry_on_effective", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            curve_local_entry_on_effective = 0.0
        try:
            curve_local_phase_distance_start_effective_m = float(
                reference_point.get("curve_local_phase_distance_start_effective_m", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            curve_local_phase_distance_start_effective_m = 0.0
        try:
            curve_local_phase_time_start_effective_s = float(
                reference_point.get("curve_local_phase_time_start_effective_s", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            curve_local_phase_time_start_effective_s = 0.0
        curve_local_entry_driver = str(
            reference_point.get("curve_local_entry_driver", "none") or "none"
        )
        curve_local_arm_ready = bool(reference_point.get("curve_local_arm_ready", False))
        curve_local_time_ready = bool(reference_point.get("curve_local_time_ready", False))
        curve_local_in_curve_now = bool(reference_point.get("curve_local_in_curve_now", False))
        curve_local_commit_ready = bool(reference_point.get("curve_local_commit_ready", False))
        curve_local_commit_driver = str(
            reference_point.get("curve_local_commit_driver", "none") or "none"
        )
        try:
            curve_local_arm_phase_raw = float(
                reference_point.get("curve_local_arm_phase_raw", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            curve_local_arm_phase_raw = 0.0
        try:
            curve_local_sustain_phase_raw = float(
                reference_point.get("curve_local_sustain_phase_raw", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            curve_local_sustain_phase_raw = 0.0
        curve_local_path_sustain_active = bool(
            reference_point.get("curve_local_path_sustain_active", False)
        )
        preview_curve_upcoming = self._update_preview_curve_upcoming_state(
            preview_curvature_abs if preview_curvature_valid else None
        )
        distance_to_next_curve_start_m = None
        current_curve_progress_ratio = None
        current_curve_index = None
        curve_intent_watchdog_triggered = False
        curve_intent_startup_lockout_active = False
        curve_intent_arm_signal_active = False
        curve_intent_distance_ready = True
        curve_intent_distance_horizon_m = None
        curve_intent_rearm_cooldown_active = False
        curve_intent_force_straight_active = False
        curve_intent_max_commit_triggered = False
        self._curve_intent_frames_since_reset += 1
        if self.curve_intent_single_owner_mode and curve_intent_available:
            state_norm = str(
                curve_local_state if curve_local_available else curve_intent_state or "STRAIGHT"
            ).strip().upper()
            if state_norm not in {"STRAIGHT", "ENTRY", "COMMIT", "REARM"}:
                state_norm = "STRAIGHT"
            curve_phase_source = (
                "curve_local_single_owner"
                if curve_local_available
                else "curve_intent_single_owner"
            )
            try:
                distance_to_next_curve_start_m = reference_point.get("distance_to_curve_start_m")
                if distance_to_next_curve_start_m is not None:
                    distance_to_next_curve_start_m = float(distance_to_next_curve_start_m)
            except (TypeError, ValueError):
                distance_to_next_curve_start_m = None
            speed_for_curve_intent = (
                float(current_speed)
                if current_speed is not None and np.isfinite(float(current_speed))
                else float(reference_point.get("velocity", 0.0) or 0.0)
            )
            speed_for_curve_intent = max(0.0, float(speed_for_curve_intent))
            curve_intent_distance_horizon_m = float(
                np.clip(
                    speed_for_curve_intent * float(self.curve_intent_arm_distance_time_headway_s),
                    float(self.curve_intent_arm_distance_min_m),
                    float(self.curve_intent_arm_distance_max_m),
                )
            )
            if curve_local_available:
                curve_intent_distance_horizon_m = reference_point.get(
                    "curve_local_distance_horizon_m",
                    curve_intent_distance_horizon_m,
                )
                explicit_local_distance_ready = reference_point.get(
                    "curve_local_arm_ready",
                    reference_point.get("curve_local_distance_ready"),
                )
                if explicit_local_distance_ready is not None:
                    curve_intent_distance_ready = bool(explicit_local_distance_ready)
                else:
                    curve_intent_distance_ready = bool(
                        state_norm in {"ENTRY", "COMMIT"}
                        or reference_lookahead_local_gate_weight > 1e-3
                    )
                curve_intent_arm_signal_active = bool(
                    state_norm in {"ENTRY", "COMMIT"}
                    or (
                        curve_preview_far_upcoming
                        and curve_intent_distance_ready
                        and reference_lookahead_local_gate_weight > 1e-3
                    )
                )
            else:
                curve_intent_distance_ready = bool(
                    distance_to_next_curve_start_m is None
                    or float(distance_to_next_curve_start_m)
                    <= (curve_intent_distance_horizon_m + float(self.curve_intent_rearm_exit_hysteresis))
                )
                legacy_state_counts_as_arm = (
                    int(self.curve_intent_force_straight_hold_frames) <= 0
                )
                curve_intent_arm_signal_active = bool(
                    (
                        legacy_state_counts_as_arm
                        and state_norm in {"ENTRY", "COMMIT"}
                    )
                    or float(curve_intent_term_preview) > float(self.curve_intent_arm_preview_min)
                    or float(abs(path_curvature)) > float(self.curve_intent_arm_preview_min)
                    or float(curve_intent_term_rise) > float(self.curve_intent_arm_rise_min)
                )
            curve_intent_startup_lockout_active = bool(
                self._curve_intent_frames_since_reset
                <= int(self.curve_intent_startup_ignore_frames)
            )
            if curve_intent_startup_lockout_active:
                state_norm = "STRAIGHT"
                self._curve_intent_rearm_frames_remaining = 0
                self._curve_intent_commit_streak_frames = 0
                self._curve_intent_commit_watchdog_counter = 0
                if self.curve_intent_force_straight_hold_frames > 0:
                    self._curve_intent_force_straight_frames_remaining = max(
                        self._curve_intent_force_straight_frames_remaining,
                        int(self.curve_intent_force_straight_hold_frames),
                    )
            arm_allowed = bool(
                (not curve_intent_startup_lockout_active)
                and curve_intent_distance_ready
                and curve_intent_arm_signal_active
            )
            if (
                state_norm in {"ENTRY", "COMMIT"}
                and not arm_allowed
            ):
                state_norm = "REARM"
                self._curve_intent_rearm_frames_remaining = max(
                    self._curve_intent_rearm_frames_remaining,
                    int(self.curve_intent_rearm_min_frames),
                )
            if self._curve_intent_rearm_frames_remaining > 0:
                curve_intent_rearm_cooldown_active = True
                state_norm = "REARM"
                self._curve_intent_rearm_frames_remaining -= 1
            if (
                int(self.curve_intent_force_straight_hold_frames) > 0
                and state_norm in {"ENTRY", "COMMIT", "REARM"}
                and not curve_intent_arm_signal_active
                and (
                    distance_to_next_curve_start_m is None
                    or float(distance_to_next_curve_start_m) > float(self.curve_at_car_distance_min_m)
                )
            ):
                self._curve_intent_force_straight_frames_remaining = max(
                    self._curve_intent_force_straight_frames_remaining,
                    int(self.curve_intent_force_straight_hold_frames),
                )
            if self._curve_intent_force_straight_frames_remaining > 0:
                curve_intent_force_straight_active = True
                state_norm = "STRAIGHT"
                self._curve_intent_force_straight_frames_remaining -= 1
            curve_upcoming = bool(state_norm in {"ENTRY", "COMMIT"})
            if not curve_upcoming and not curve_local_available and curve_intent >= 0.45 and arm_allowed:
                curve_upcoming = True
            in_at_car_window = bool(
                distance_to_next_curve_start_m is not None
                and float(distance_to_next_curve_start_m) <= float(self.curve_at_car_distance_min_m)
            )
            curve_at_car = bool(
                state_norm == "COMMIT"
                and (
                    in_at_car_window
                    or float(abs(path_curvature)) > float(self.road_curve_enter_threshold)
                )
            )
            if (
                state_norm == "COMMIT"
                and not curve_at_car
                and distance_to_next_curve_start_m is None
                and not curve_local_available
                and curve_intent >= 0.85
            ):
                # Legacy compatibility fallback when distance telemetry is absent.
                curve_at_car = True
            if (
                curve_upcoming
                and not curve_at_car
                and not curve_local_available
                and curve_intent >= 0.70
                and arm_allowed
            ):
                curve_at_car = True
            if curve_at_car and in_at_car_window:
                distance_to_next_curve_start_m = 0.0

            if state_norm == "COMMIT":
                self._curve_intent_commit_streak_frames += 1
                if (
                    int(self.curve_intent_max_commit_frames) > 0
                    and self._curve_intent_commit_streak_frames >= int(self.curve_intent_max_commit_frames)
                    and not in_at_car_window
                ):
                    curve_intent_max_commit_triggered = True
                    state_norm = "REARM"
                    curve_upcoming = False
                    curve_at_car = False
                    self._curve_intent_commit_streak_frames = 0
                    self._curve_intent_rearm_frames_remaining = max(
                        self._curve_intent_rearm_frames_remaining,
                        int(self.curve_intent_rearm_min_frames),
                    )
            else:
                self._curve_intent_commit_streak_frames = 0

            if (
                state_norm == "COMMIT"
                and float(abs(path_curvature)) <= float(self.curve_intent_commit_watchdog_exit_curvature)
            ):
                self._curve_intent_commit_watchdog_counter += 1
            elif state_norm != "COMMIT":
                self._curve_intent_commit_watchdog_counter = 0

            if self._curve_intent_commit_watchdog_counter >= self.curve_intent_commit_watchdog_frames:
                curve_intent_watchdog_triggered = True
                curve_phase_source = "curve_intent_watchdog_rearm"
                curve_upcoming = False
                curve_at_car = False
                state_norm = "REARM"
                curve_intent_state = "REARM"
                self._curve_intent_commit_watchdog_counter = 0
                self._curve_intent_rearm_frames_remaining = max(
                    self._curve_intent_rearm_frames_remaining,
                    int(self.curve_intent_rearm_min_frames),
                )

            curve_intent_state = state_norm

            self._curve_upcoming_state = bool(curve_upcoming)
            self._curve_at_car_state = bool(curve_at_car)
            self._curve_at_car_distance_remaining = (
                None if distance_to_next_curve_start_m is None else float(distance_to_next_curve_start_m)
            )
        else:
            self._curve_intent_commit_watchdog_counter = 0
            self._curve_intent_commit_streak_frames = 0
            self._curve_intent_rearm_frames_remaining = 0
            self._curve_intent_force_straight_frames_remaining = 0
            distance_curve_state = self._compute_distance_curve_state(
                road_center_reference_t=road_center_reference_t,
                lookahead_m=max(0.0, float(ref_y)),
            )
            if distance_curve_state is not None:
                curve_phase_source = "distance_track"
                curve_upcoming = bool(distance_curve_state["curve_upcoming"])
                curve_at_car = bool(distance_curve_state["curve_at_car"])
                distance_to_next_curve_start_m = float(distance_curve_state["distance_to_next_curve_start_m"])
                if distance_curve_state.get("current_curve_progress_ratio") is not None:
                    current_curve_progress_ratio = float(
                        distance_curve_state["current_curve_progress_ratio"]
                    )
                if distance_curve_state.get("current_curve_index") is not None:
                    current_curve_index = int(distance_curve_state["current_curve_index"])
                self._curve_upcoming_state = curve_upcoming
                self._curve_at_car_state = curve_at_car
                self._curve_at_car_distance_remaining = distance_to_next_curve_start_m
            else:
                phase_metric_abs = float(curve_metric_abs)
                if self.curve_phase_use_preview_curvature:
                    phase_metric_abs = max(
                        phase_metric_abs,
                        preview_curvature_abs if preview_curve_upcoming else 0.0,
                    )
                    if preview_curve_upcoming and preview_curvature_abs > curve_metric_abs + 1e-6:
                        curve_phase_source = "preview_metric"
                if self._curve_upcoming_state:
                    if phase_metric_abs <= self.curve_upcoming_exit_threshold:
                        self._curve_upcoming_off_counter += 1
                    else:
                        self._curve_upcoming_off_counter = 0
                    if self._curve_upcoming_off_counter >= self.curve_upcoming_off_frames:
                        self._curve_upcoming_state = False
                        self._curve_upcoming_off_counter = 0
                        self._curve_upcoming_on_counter = 0
                else:
                    if phase_metric_abs >= self.curve_upcoming_enter_threshold:
                        self._curve_upcoming_on_counter += 1
                    else:
                        self._curve_upcoming_on_counter = 0
                    if self._curve_upcoming_on_counter >= self.curve_upcoming_on_frames:
                        self._curve_upcoming_state = True
                        self._curve_upcoming_on_counter = 0
                        self._curve_upcoming_off_counter = 0
                curve_upcoming = bool(self._curve_upcoming_state)
                if curve_upcoming and not self._prev_curve_upcoming:
                    ref_distance_ahead = max(0.0, float(ref_y))
                    self._curve_at_car_distance_remaining = max(
                        self.curve_at_car_distance_min_m,
                        ref_distance_ahead,
                    )
                if not curve_upcoming:
                    self._curve_at_car_state = False
                    self._curve_at_car_distance_remaining = None
                elif self._curve_at_car_distance_remaining is not None:
                    speed_for_distance = (
                        float(current_speed)
                        if current_speed is not None and np.isfinite(float(current_speed))
                        else float(reference_point.get('velocity', 0.0) or 0.0)
                    )
                    distance_step = max(0.0, speed_for_distance) * dt
                    self._curve_at_car_distance_remaining = max(
                        0.0,
                        float(self._curve_at_car_distance_remaining) - float(distance_step),
                    )
                    if self._curve_at_car_distance_remaining <= 1e-3:
                        self._curve_at_car_state = True
                curve_at_car = bool(self._curve_at_car_state)
                distance_to_next_curve_start_m = (
                    float(self._curve_at_car_distance_remaining)
                    if self._curve_at_car_distance_remaining is not None
                    else None
                )
        curve_local_phase = float(scheduler_curve_local_phase)
        curve_local_phase_raw = float(scheduler_curve_local_phase_raw)
        curve_local_state = str(scheduler_curve_local_state or "STRAIGHT")
        curve_local_phase_source = str(scheduler_curve_local_phase_source or "none")
        curve_local_reentry_ready = bool(scheduler_curve_local_reentry_ready)
        curve_local_distance_ready = bool(
            reference_point.get("curve_local_distance_ready", curve_intent_distance_ready)
        )
        curve_local_distance_horizon_m = curve_intent_distance_horizon_m
        curve_local_rearm_cooldown_active = bool(curve_intent_rearm_cooldown_active)
        curve_local_force_straight_active = bool(curve_intent_force_straight_active)
        curve_local_commit_streak_frames = int(self._curve_intent_commit_streak_frames)
        road_curvature_abs = float(abs(path_curvature)) if road_curvature_valid else None
        if road_curvature_abs is not None:
            if road_curvature_abs >= self.road_curve_enter_threshold:
                self._road_straight_state = False
            elif road_curvature_abs <= self.road_curve_exit_threshold:
                self._road_straight_state = True
            self._road_straight_invalid_frames_remaining = self.road_straight_hold_invalid_frames
            is_road_straight = self._road_straight_state
        elif self._road_straight_invalid_frames_remaining > 0:
            is_road_straight = self._road_straight_state
            self._road_straight_invalid_frames_remaining -= 1
        else:
            is_road_straight = None

        # --- PP pipeline bypass: skip PID-era adaptive rate computation ---
        # PP output is geometrically smooth; the adaptive rate scaling, curve
        # entry scheduling, dynamic authority, and comfort scaling are PID
        # compensating mechanisms that introduce phase lag on PP output.
        pp_pipeline_bypass_active = (self.control_mode == "pure_pursuit")
        _pp_speed_norm_scale = 1.0
        _pp_map_ff_applied = 0.0

        if pp_pipeline_bypass_active:
            max_steering_rate = self.pp_max_steering_rate
            entry_phase_active = False
            single_owner_entry_phase = False

            # Turn feasibility and lateral accel diagnostics (needed by speed
            # governor and telemetry regardless of control mode)
            speed_for_comfort = (
                float(current_speed)
                if current_speed is not None and np.isfinite(float(current_speed))
                else float(reference_point.get('velocity', 0.0) or 0.0)
            )
            speed_for_comfort = max(0.0, speed_for_comfort)
            # Use actual path curvature (from the primary contract — map-backed when
            # available), NOT curve_metric_abs which falls back to abs(desired_heading)
            # when path_curvature=0. Heading error is a control artefact, not road
            # geometry, and must not trigger feasibility limits on a straight road.
            turn_feasibility_curvature_abs = abs(float(path_curvature))
            turn_feasibility_speed_mps = float(speed_for_comfort)
            feasibility = compute_turn_feasibility(
                speed_mps=speed_for_comfort,
                curvature_abs=turn_feasibility_curvature_abs,
                comfort_limit_g=self.dynamic_curve_comfort_lat_accel_comfort_max_g,
                peak_limit_g=self.dynamic_curve_comfort_lat_accel_peak_max_g,
                use_peak_bound=self.turn_feasibility_use_peak_bound,
                guardband_g=self.turn_feasibility_guardband_g,
                curvature_min=self.turn_feasibility_curvature_min,
                active_when=bool(self.turn_feasibility_governor_enabled and not is_straight),
            )
            dynamic_curve_lateral_accel_est_g = float(feasibility.required_lat_accel_g)
            turn_feasibility_required_lat_accel_g = float(feasibility.required_lat_accel_g)
            turn_feasibility_comfort_limit_g = float(feasibility.comfort_limit_g)
            turn_feasibility_peak_limit_g = float(feasibility.peak_limit_g)
            turn_feasibility_selected_limit_g = float(feasibility.selected_limit_g)
            turn_feasibility_active = bool(feasibility.active)
            turn_feasibility_margin_g = float(feasibility.margin_g)
            turn_feasibility_speed_limit_mps = float(feasibility.speed_limit_mps)
            turn_feasibility_speed_delta_mps = float(feasibility.speed_delta_mps)
            turn_feasibility_infeasible = bool(feasibility.infeasible)

            if dt > 0.0 and self._last_lateral_accel_est_initialized:
                dynamic_curve_lateral_jerk_est_gps = float(
                    abs(dynamic_curve_lateral_accel_est_g - self._last_lateral_accel_est_g) / dt
                )
            else:
                dynamic_curve_lateral_jerk_est_gps = 0.0
            self._last_lateral_accel_est_g = dynamic_curve_lateral_accel_est_g
            self._last_lateral_accel_est_initialized = True
            jerk_alpha = self.dynamic_curve_lat_jerk_smoothing_alpha
            dynamic_curve_lateral_jerk_est_smoothed_gps = float(
                jerk_alpha * dynamic_curve_lateral_jerk_est_gps
                + (1.0 - jerk_alpha) * self._smoothed_lateral_jerk_est_gps
            )
            self._smoothed_lateral_jerk_est_gps = dynamic_curve_lateral_jerk_est_smoothed_gps

            (
                steering_rate_limit_effective_raw,
                steering_rate_limit_effective,
                steering_rate_limit_transition_active,
            ) = self._apply_steering_rate_limit_transition(max_steering_rate)
            steering_rate_limit_effective_smoothed = steering_rate_limit_effective
            pp_steering_jerk_limited = False
            _profile_urgency = 0.0

            if (
                self.pp_speed_norm_enabled
                and current_speed is not None
                and np.isfinite(float(current_speed))
                and float(current_speed) > self.pp_speed_norm_reference_mps
            ):
                _pp_speed_norm_scale = float(
                    np.clip(
                        (self.pp_speed_norm_reference_mps / float(current_speed)) ** 2,
                        self.pp_speed_norm_min_scale,
                        1.0,
                    )
                )
                steering_before_limits = float(steering_before_limits) * _pp_speed_norm_scale

            if (
                self.pp_map_ff_enabled
                and str(path_curvature_source_used) in ("curvature_primary_abs", "curvature_preview_abs")
                and abs(float(path_curvature_for_map_ff)) >= self.pp_map_ff_curvature_min
            ):
                _raw_curv = float(
                    np.clip(
                        path_curvature_for_map_ff,
                        -self.pp_map_ff_curvature_max_clip,
                        self.pp_map_ff_curvature_max_clip,
                    )
                )
                if self.pp_map_ff_plant_model_enabled:
                    _v = max(0.0, float(current_speed))
                    _l_eff = self.pp_map_ff_wheelbase_m + self.pp_map_ff_understeer_gradient_s2_per_m * _v * _v
                    _ff_rad = _l_eff * _raw_curv * self.pp_map_ff_gain
                    _speed_frac = min(1.0, _v / self.pp_map_ff_max_steer_full_speed_mps)
                    _max_steer_rad = (
                        self.pp_map_ff_max_steer_low_speed_rad
                        + (self.pp_map_ff_max_steer_high_speed_rad - self.pp_map_ff_max_steer_low_speed_rad) * _speed_frac
                    )
                    _pp_map_ff_applied = float(
                        np.clip(_ff_rad / _max_steer_rad, -self.max_steering, self.max_steering)
                    )
                else:
                    _ff_rad = self.pp_map_ff_wheelbase_m * _raw_curv * self.pp_map_ff_gain
                    _max_steer_rad = float(np.radians(30.0))
                    _pp_map_ff_applied = float(
                        np.clip(
                            _ff_rad / _max_steer_rad * self.max_steering,
                            -self.max_steering,
                            self.max_steering,
                        )
                    )
                # Proportional FF: scale by local_gate_weight (0→1 smoothstep
                # from curve phase scheduler) instead of binary state gate.
                # Provides continuous ramp into curves, eliminating step-response
                # lateral error at ENTRY transitions.
                if self.pp_map_ff_phase_gate_enabled:
                    _pp_map_ff_applied *= float(
                        max(0.0, min(1.0, reference_lookahead_local_gate_weight))
                    )
                steering_before_limits = float(steering_before_limits) + _pp_map_ff_applied

            # ───────────────────────────────────────────────────────────────────
            # Lateral-error recovery term (replaces orchestrator post-limiter 1.2×/1.5× multiplier).
            # Continuous in |e_lat| (no binary gate), proportional to |steering_before_limits|,
            # injected UPSTREAM of the rate/jerk limiters so actuator safety is preserved
            # and any smoothstep transient is absorbed by the limiter chain.
            # Design ref: project_recovery_mode_post_limiter.md, /plan-feature 2026-04-18.
            # ───────────────────────────────────────────────────────────────────
            recovery_term_applied_rad = 0.0
            recovery_smoothstep_weight = 0.0
            recovery_e_lat_source = 'none'
            if self.pp_recovery_term_enabled:
                e_lat_lookahead_abs = abs(float(lateral_error_for_control))
                e_lat_at_car_abs = 0.0
                if self.pp_recovery_signal_use_at_car:
                    _at_car = reference_point.get('gt_cross_track_road_frame_at_car_m')
                    if _at_car is not None:
                        try:
                            e_lat_at_car_abs = abs(float(_at_car))
                        except (TypeError, ValueError):
                            e_lat_at_car_abs = 0.0
                e_lat_effective = max(e_lat_lookahead_abs, e_lat_at_car_abs)
                recovery_e_lat_source = (
                    'at_car' if e_lat_at_car_abs > e_lat_lookahead_abs else 'lookahead'
                )
                # Smoothstep from lo (term=0) to hi (term=full). Linear ramp here —
                # cubic smoothstep is unnecessary; the LPF below owns smoothness.
                _denom = max(1e-6, self.pp_recovery_e_lat_hi_m - self.pp_recovery_e_lat_lo_m)
                recovery_smoothstep_weight = float(np.clip(
                    (e_lat_effective - self.pp_recovery_e_lat_lo_m) / _denom,
                    0.0, 1.0,
                ))
                # Proportional to current steering magnitude — matches current multiplier
                # semantics (1.5× = +0.5 × |steering|). Signed by the error so the push
                # is always toward lane center.
                _sign = 1.0 if float(lateral_error_for_control) >= 0.0 else -1.0
                recovery_term_raw = (
                    self.pp_recovery_term_beta
                    * recovery_smoothstep_weight
                    * abs(float(steering_before_limits))
                    * _sign
                )
                # 1st-order LPF on the term output itself (not on e_lat) so abrupt
                # smoothstep transitions on geometry discontinuities don't inject a
                # step the downstream limiters must absorb. The term owns smoothness;
                # the limiters own actuator safety.
                if dt and dt > 0.0 and self.pp_recovery_term_lpf_tau_s > 0.0:
                    _alpha = dt / (self.pp_recovery_term_lpf_tau_s + dt)
                    self._recovery_term_last = (
                        (1.0 - _alpha) * float(self._recovery_term_last)
                        + _alpha * recovery_term_raw
                    )
                else:
                    self._recovery_term_last = float(recovery_term_raw)
                recovery_term_applied_rad = float(self._recovery_term_last)
                if not self.pp_recovery_term_shadow_mode:
                    steering_before_limits = float(steering_before_limits) + recovery_term_applied_rad

            rate_in = steering_before_limits
            steering_rate_limit_requested_delta = abs(steering_before_limits - self.last_steering)

            if self.pp_steering_profile_enabled:
                # Unified motion profile: rate + jerk + ceiling in one step
                _preview_signed = float(
                    reference_point.get('curvature_preview_signed', 0.0) or 0.0
                )
                steering, self._profile_rate_per_s, pp_steering_jerk_limited, _profile_urgency = (
                    self._compute_steering_profile_step(
                        demand=rate_in,
                        current=self.last_steering,
                        current_rate_per_s=self._profile_rate_per_s,
                        dt=dt,
                        curvature_preview_signed=_preview_signed,
                        time_to_reversal_s=time_to_next_curve_start_s,
                        speed_mps=float(current_speed) if current_speed is not None else 5.0,
                    )
                )
                steering_before_limits = steering
                effective_rate = steering - self.last_steering
                steering_rate_limited_active = abs(steering_before_limits - rate_in) > 1e-6
                steering_rate_limited_delta = abs(steering_before_limits - rate_in)
                self._pp_last_steering_rate = float(effective_rate)
                self._steering_rate_limit_active = True
            else:
                # Legacy pipeline (rate clamp + jerk clamp + ceiling clip)
                desired_rate = steering_before_limits - self.last_steering

                if not hasattr(self, '_steering_rate_limit_active'):
                    max_initial_rate = 0.25
                    desired_rate = np.clip(desired_rate, -max_initial_rate, max_initial_rate)
                    self._steering_rate_limit_active = True
                    self._pp_last_steering_rate = desired_rate

                if self.pp_max_steering_jerk > 0.0 and dt > 0.0:
                    max_rate_delta = self.pp_max_steering_jerk * dt * dt
                    rate_delta = desired_rate - self._pp_last_steering_rate
                    if abs(rate_delta) > max_rate_delta:
                        rate_delta = np.clip(rate_delta, -max_rate_delta, max_rate_delta)
                        pp_steering_jerk_limited = True
                    effective_rate = self._pp_last_steering_rate + rate_delta
                else:
                    effective_rate = desired_rate

                effective_rate = np.clip(
                    effective_rate,
                    -steering_rate_limit_effective,
                    steering_rate_limit_effective,
                )
                # Anti-saturation ramp: taper rate so steering decelerates
                # smoothly to zero before hitting the ±ceiling.
                # Constraint: after this step, remaining margin must allow
                # the rate to decelerate to zero.  Solve v² ≤ 2a(d-v):
                #   v ≤ -a + sqrt(a² + 2ad)  where a=decel/frame, d=margin
                max_rate_to_ceil = self.max_steering - self.last_steering
                min_rate_to_floor = -self.max_steering - self.last_steering
                if self.pp_max_steering_jerk > 0.0 and dt > 0.0:
                    a = self.pp_max_steering_jerk * dt * dt
                    if max_rate_to_ceil > 0:
                        ramp_pos = -a + np.sqrt(a * a + 2.0 * a * max_rate_to_ceil)
                    else:
                        ramp_pos = 0.0
                    if -min_rate_to_floor > 0:
                        ramp_neg = -a + np.sqrt(a * a + 2.0 * a * (-min_rate_to_floor))
                    else:
                        ramp_neg = 0.0
                    effective_rate = np.clip(effective_rate, -ramp_neg, ramp_pos)
                else:
                    effective_rate = np.clip(effective_rate, min_rate_to_floor, max_rate_to_ceil)

                steering_before_limits = self.last_steering + effective_rate
                steering_rate_limited_delta = abs(steering_before_limits - rate_in)
                steering_rate_limited_active = steering_rate_limited_delta > 1e-6

            steering_post_rate_limit = steering_before_limits
            steering_rate_limit_margin = steering_rate_limit_effective - steering_rate_limit_requested_delta
            steering_rate_limit_unlock_delta_needed = max(
                0.0, steering_rate_limit_requested_delta - steering_rate_limit_effective
            )

            steering_change_for_rate = steering_before_limits - self.last_steering
            self.last_steering_rate = steering_change_for_rate / dt if dt > 0 else 0.0
            steering_post_jerk_limit = steering_before_limits

            # Skip sign flip override -- PP doesn't have sign lag
            steering_post_sign_flip = steering_before_limits

            if not self.pp_steering_profile_enabled:
                # Hard clip (safety, always active) — legacy only
                # Profile mode handles ceiling internally
                steering = np.clip(
                    steering_before_limits,
                    -self.max_steering,
                    self.max_steering,
                )
            else:
                steering = steering_before_limits
            steering_hard_clip_delta = abs(steering - steering_post_sign_flip)
            steering_hard_clip_active = steering_hard_clip_delta > 1e-6
            steering_post_hard_clip = steering
            self._pp_last_steering_rate = float(steering - self.last_steering)
            self.last_steering = steering

            # PP grade smoothing: no EMA (adds phase lag), just track smoothed_steering
            self.smoothed_steering = steering
            steering_post_smoothing = steering

            # Attribution signals
            pre_abs = abs(steering_pre_rate_limit)
            final_abs = abs(steering_post_smoothing)
            steering_authority_gap = max(pre_abs - final_abs, 0.0)
            steering_transfer_ratio = np.clip(
                final_abs / max(pre_abs, 1e-6), 0.0, 1.0,
            )
            if steering_rate_limited_delta > 1e-6:
                steering_first_limiter_stage_code = 1.0
            elif steering_hard_clip_delta > 1e-6:
                steering_first_limiter_stage_code = 3.0
            else:
                steering_first_limiter_stage_code = 0.0

            # Update state for next frame (PP path)
            self._last_error_magnitude = error_magnitude
            self._prev_is_straight = is_straight
            self._prev_entry_phase_active = entry_phase_active
            self._prev_curve_upcoming = curve_upcoming
            self._prev_curve_at_car = curve_at_car

        # --- PID/Stanley path: adaptive rate computation, jerk limit, smoothing ---
        # When PP bypass is active, all of these are skipped (handled in the PP
        # block above). The guards below prevent the PID pipeline from
        # overwriting PP's already-computed steering outputs.

        if not pp_pipeline_bypass_active:
            single_owner_entry_phase = bool(
                self.dynamic_curve_single_owner_mode
                and self.dynamic_curve_entry_governor_enabled
                and (curve_upcoming or curve_at_car)
            )
        if not pp_pipeline_bypass_active and single_owner_entry_phase:
            self._curve_entry_schedule_frames_remaining = 0
            self._curve_entry_schedule_elapsed_frames = 0
            self._curve_commit_mode_frames_remaining = 0
            self._curve_commit_handoff_streak = 0
        if not curve_at_car:
            self._curve_entry_schedule_fallback_fired_for_curve = False
        if self._curve_entry_schedule_fallback_cooldown_remaining > 0:
            self._curve_entry_schedule_fallback_cooldown_remaining -= 1
        if self._curve_commit_retrigger_cooldown_remaining > 0:
            self._curve_commit_retrigger_cooldown_remaining -= 1
        if self.curve_unwind_policy_enabled:
            if curve_at_car:
                self._curve_unwind_frames_remaining = 0
            elif self._prev_curve_at_car and self.curve_unwind_frames > 0:
                self._curve_unwind_frames_remaining = self.curve_unwind_frames
            if self._curve_unwind_frames_remaining > 0:
                curve_unwind_active = True
                curve_unwind_frames_remaining = int(self._curve_unwind_frames_remaining)
                unwind_total = max(1, self.curve_unwind_frames)
                curve_unwind_progress = float(
                    np.clip(
                        (unwind_total - self._curve_unwind_frames_remaining) / unwind_total,
                        0.0,
                        1.0,
                    )
                )
                curve_unwind_rate_scale = float(
                    self.curve_unwind_rate_scale_start
                    + (self.curve_unwind_rate_scale_end - self.curve_unwind_rate_scale_start)
                    * curve_unwind_progress
                )
                curve_unwind_jerk_scale = float(
                    self.curve_unwind_jerk_scale_start
                    + (self.curve_unwind_jerk_scale_end - self.curve_unwind_jerk_scale_start)
                    * curve_unwind_progress
                )
                if abs(self.pid.integral) > 1e-6:
                    self.pid.integral *= self.curve_unwind_integral_decay
                    curve_unwind_integral_decay_applied = self.curve_unwind_integral_decay
                self._curve_unwind_frames_remaining = max(
                    0, self._curve_unwind_frames_remaining - 1
                )
                curve_unwind_frames_remaining = int(self._curve_unwind_frames_remaining)
        using_dynamic_schedule_fallback = (
            self.dynamic_curve_authority_enabled
            and self.curve_entry_schedule_fallback_only_when_dynamic
        )
        schedule_trigger_condition = (not self._prev_curve_at_car) and curve_at_car
        if using_dynamic_schedule_fallback:
            schedule_trigger_condition = (
                curve_at_car
                and self._curve_entry_schedule_frames_remaining <= 0
                and not self._curve_entry_schedule_fallback_fired_for_curve
                and self._curve_entry_schedule_fallback_cooldown_remaining <= 0
                and (
                    self._dynamic_authority_deficit_streak
                    >= self.curve_entry_schedule_fallback_deficit_frames
                )
            )
        if (
            not single_owner_entry_phase
            and
            self.curve_entry_schedule_enabled
            and self.curve_entry_schedule_frames > 0
            and schedule_trigger_condition
        ):
            self._curve_entry_schedule_frames_remaining = self.curve_entry_schedule_frames
            self._curve_entry_schedule_elapsed_frames = 0
            curve_entry_schedule_triggered = True
            if using_dynamic_schedule_fallback:
                self._curve_entry_schedule_fallback_fired_for_curve = True
                self._curve_entry_schedule_fallback_cooldown_remaining = (
                    self.curve_entry_schedule_fallback_rearm_cooldown_frames
                )
                self._dynamic_authority_deficit_streak = 0
                if current_curve_index is not None:
                    self._curve_entry_schedule_fallback_last_curve_index = int(current_curve_index)
        if (
            not single_owner_entry_phase
            and
            self.curve_commit_mode_enabled
            and not self.curve_entry_schedule_enabled
            and not self._prev_curve_at_car
            and curve_at_car
            and self._curve_commit_mode_frames_remaining <= 0
        ):
            self._curve_commit_mode_frames_remaining = self.curve_commit_mode_max_frames
            curve_commit_mode_triggered = self._curve_commit_mode_frames_remaining > 0
        if (
            not single_owner_entry_phase
            and
            self.curve_commit_mode_enabled
            and not self.curve_entry_schedule_enabled
            and curve_at_car
            and self._curve_commit_mode_frames_remaining <= 0
            and error_magnitude >= 0.25
            and error_magnitude > (self._last_error_magnitude + 0.01)
        ):
            self._curve_commit_mode_frames_remaining = self.curve_commit_mode_max_frames
            curve_commit_mode_triggered = self._curve_commit_mode_frames_remaining > 0
        if self._curve_entry_schedule_frames_remaining > 0:
            curve_entry_schedule_active = True
            self._curve_entry_schedule_elapsed_frames += 1
        curve_entry_schedule_frames_remaining = int(self._curve_entry_schedule_frames_remaining)
        dynamic_curve_rate_request_delta = float(abs(steering_before_limits - self.last_steering))
        if error_magnitude > 0.6:
            # Very large error (> 0.6) - allow fast steering changes for recovery
            max_steering_rate = 0.24
        elif error_magnitude > 0.3:
            # Moderate error (0.3-0.6) - moderate rate limit
            max_steering_rate = 0.16
        else:
            # Small error (< 0.3) - slow rate limit for smoothness
            max_steering_rate = 0.08
        steering_rate_limit_base_from_error = float(max_steering_rate)
        
        # Curvature-aware scaling: reduce steering rate on sharper curves to limit jerk
        rate_scale = 1.0
        min_curv = max(1e-6, self.steering_rate_curvature_min)
        max_curv = max(min_curv, self.steering_rate_curvature_max)
        steering_rate_limit_curve_min = float(min_curv)
        steering_rate_limit_curve_max = float(max_curv)
        steering_rate_limit_scale_min = float(max(0.0, self.steering_rate_scale_min))
        if curve_metric_abs <= min_curv:
            rate_scale = 1.0
            steering_rate_limit_curve_regime_code = 0.0
        elif curve_metric_abs >= max_curv:
            rate_scale = max(0.0, self.steering_rate_scale_min)
            steering_rate_limit_curve_regime_code = 2.0
        else:
            ratio = (curve_metric_abs - min_curv) / (max_curv - min_curv)
            min_scale = max(0.0, self.steering_rate_scale_min)
            rate_scale = 1.0 - ratio * (1.0 - min_scale)
            steering_rate_limit_curve_regime_code = 1.0
        steering_rate_limit_curve_scale = float(rate_scale)
        max_steering_rate *= rate_scale
        steering_rate_limit_after_curve = float(max_steering_rate)
        dynamic_curve_entry_governor_anticipatory_active = bool(
            self.dynamic_curve_entry_governor_anticipatory_enabled
            and curve_upcoming
            and not curve_at_car
        )
        entry_phase_active_pre = bool(
            curve_at_car
            or curve_entry_schedule_active
            or self._curve_commit_mode_frames_remaining > 0
            or dynamic_curve_entry_governor_anticipatory_active
        )
        if self.curve_unwind_policy_enabled:
            if entry_phase_active_pre:
                self._curve_unwind_frames_remaining = 0
            elif (
                (self._prev_entry_phase_active or ((not self._prev_is_straight) and is_straight))
                and self.curve_unwind_frames > 0
            ):
                self._curve_unwind_frames_remaining = max(
                    self._curve_unwind_frames_remaining,
                    self.curve_unwind_frames,
                )
        entry_governor_exclusive_active_pre = (
            self.dynamic_curve_entry_governor_enabled
            and self.dynamic_curve_entry_governor_exclusive_mode
            and entry_phase_active_pre
        )
        dynamic_curve_precurve_active = bool(
            self.dynamic_curve_authority_precurve_enabled
            and dynamic_curve_entry_governor_anticipatory_active
        )
        dynamic_curve_context_scale = (
            self.dynamic_curve_authority_precurve_scale if dynamic_curve_precurve_active else 1.0
        )

        # Industry-style mode scheduling:
        # keep straightaway behavior unchanged, but guarantee curve-entry authority
        # when error is already moderate/large so turn-in does not lag.
        if not is_straight:
            if error_magnitude > 0.6:
                max_steering_rate = max(max_steering_rate, self.curve_rate_floor_large_error)
            elif error_magnitude > 0.3:
                max_steering_rate = max(max_steering_rate, self.curve_rate_floor_moderate_error)
        if self._curve_entry_schedule_frames_remaining > 0 and not entry_governor_exclusive_active_pre:
            max_steering_rate = max(max_steering_rate, self.curve_entry_schedule_min_rate)
        if self._curve_commit_mode_frames_remaining > 0:
            curve_commit_mode_active = True
            if not entry_governor_exclusive_active_pre:
                max_steering_rate = max(max_steering_rate, self.curve_commit_mode_min_rate)
        if single_owner_entry_phase:
            max_steering_rate = max(
                max_steering_rate,
                steering_rate_limit_base_from_error,
                self.dynamic_curve_single_owner_min_rate,
            )
        speed_for_comfort = (
            float(current_speed)
            if current_speed is not None and np.isfinite(float(current_speed))
            else float(reference_point.get('velocity', 0.0) or 0.0)
        )
        speed_for_comfort = max(0.0, speed_for_comfort)
        # Use actual path curvature (from the primary contract — map-backed when
        # available), NOT curve_metric_abs which falls back to abs(desired_heading)
        # when path_curvature=0. Heading error is a control artefact, not road
        # geometry, and must not trigger feasibility limits on a straight road.
        turn_feasibility_curvature_abs = abs(float(path_curvature))
        turn_feasibility_speed_mps = float(speed_for_comfort)
        feasibility = compute_turn_feasibility(
            speed_mps=speed_for_comfort,
            curvature_abs=turn_feasibility_curvature_abs,
            comfort_limit_g=self.dynamic_curve_comfort_lat_accel_comfort_max_g,
            peak_limit_g=self.dynamic_curve_comfort_lat_accel_peak_max_g,
            use_peak_bound=self.turn_feasibility_use_peak_bound,
            guardband_g=self.turn_feasibility_guardband_g,
            curvature_min=self.turn_feasibility_curvature_min,
            active_when=bool(
                self.turn_feasibility_governor_enabled
                and (curve_upcoming or curve_at_car or not is_straight)
            ),
        )
        dynamic_curve_lateral_accel_est_g = float(feasibility.required_lat_accel_g)
        turn_feasibility_required_lat_accel_g = float(feasibility.required_lat_accel_g)
        turn_feasibility_comfort_limit_g = float(feasibility.comfort_limit_g)
        turn_feasibility_peak_limit_g = float(feasibility.peak_limit_g)
        turn_feasibility_selected_limit_g = float(feasibility.selected_limit_g)
        turn_feasibility_active = bool(feasibility.active)
        turn_feasibility_margin_g = float(feasibility.margin_g)
        turn_feasibility_speed_limit_mps = float(feasibility.speed_limit_mps)
        turn_feasibility_speed_delta_mps = float(feasibility.speed_delta_mps)
        turn_feasibility_infeasible = bool(feasibility.infeasible)
        if dt > 0.0 and self._last_lateral_accel_est_initialized:
            dynamic_curve_lateral_jerk_est_gps = float(
                abs(dynamic_curve_lateral_accel_est_g - self._last_lateral_accel_est_g) / dt
            )
        else:
            dynamic_curve_lateral_jerk_est_gps = 0.0
        self._last_lateral_accel_est_g = dynamic_curve_lateral_accel_est_g
        self._last_lateral_accel_est_initialized = True
        jerk_alpha = self.dynamic_curve_lat_jerk_smoothing_alpha
        dynamic_curve_lateral_jerk_est_smoothed_gps = float(
            jerk_alpha * dynamic_curve_lateral_jerk_est_gps
            + (1.0 - jerk_alpha) * self._smoothed_lateral_jerk_est_gps
        )
        self._smoothed_lateral_jerk_est_gps = dynamic_curve_lateral_jerk_est_smoothed_gps
        speed_ratio = (
            (self.dynamic_curve_speed_high_mps - speed_for_comfort)
            / max(1e-3, self.dynamic_curve_speed_high_mps - self.dynamic_curve_speed_low_mps)
        )
        speed_ratio = float(np.clip(speed_ratio, 0.0, 1.0))
        dynamic_curve_speed_scale = float(
            1.0 + speed_ratio * (self.dynamic_curve_speed_boost_max_scale - 1.0)
        )
        accel_headroom = (
            self.dynamic_curve_comfort_lat_accel_peak_max_g - dynamic_curve_lateral_accel_est_g
        ) / max(
            1e-3,
            self.dynamic_curve_comfort_lat_accel_peak_max_g
            - self.dynamic_curve_comfort_lat_accel_comfort_max_g,
        )
        dynamic_curve_comfort_accel_gate = float(np.clip(accel_headroom, 0.0, 1.0))
        jerk_ratio = (
            dynamic_curve_lateral_jerk_est_smoothed_gps
            / max(1e-3, self.dynamic_curve_comfort_lat_jerk_comfort_max_gps)
        )
        if jerk_ratio <= self.dynamic_curve_lat_jerk_soft_start_ratio:
            dynamic_curve_comfort_jerk_penalty = 1.0
        else:
            jerk_penalty_ratio = (jerk_ratio - self.dynamic_curve_lat_jerk_soft_start_ratio) / max(
                1e-3, 1.0 - self.dynamic_curve_lat_jerk_soft_start_ratio
            )
            dynamic_curve_comfort_jerk_penalty = float(
                np.clip(
                    1.0
                    - jerk_penalty_ratio * (1.0 - self.dynamic_curve_lat_jerk_soft_floor_scale),
                    self.dynamic_curve_lat_jerk_soft_floor_scale,
                    1.0,
                )
            )
        # g_lat is the hard comfort guardrail; jerk only soft-damps authority.
        dynamic_curve_comfort_scale = float(
            np.clip(
                dynamic_curve_comfort_accel_gate * dynamic_curve_comfort_jerk_penalty,
                0.0,
                1.0,
            )
        )
        dynamic_curve_rate_boost_cap_effective = float(
            self.dynamic_curve_rate_boost_max
            * dynamic_curve_speed_scale
            * dynamic_curve_comfort_scale
            * dynamic_curve_context_scale
        )
        dynamic_curve_jerk_boost_cap_effective = float(
            1.0
            + (self.dynamic_curve_jerk_boost_max_factor - 1.0)
            * dynamic_curve_speed_scale
            * dynamic_curve_comfort_scale
            * dynamic_curve_context_scale
        )
        dynamic_curve_hard_clip_boost_cap_effective = float(
            self.dynamic_curve_hard_clip_boost_max
            * dynamic_curve_speed_scale
            * dynamic_curve_comfort_scale
            * dynamic_curve_context_scale
        )
        if self.dynamic_curve_authority_enabled and (curve_at_car or dynamic_curve_precurve_active):
            dynamic_curve_authority_active = True
            raw_deficit = dynamic_curve_rate_request_delta - max_steering_rate
            deficit = max(0.0, raw_deficit - self.dynamic_curve_rate_deficit_deadband)
            dynamic_curve_rate_deficit = float(deficit)
            if dynamic_curve_rate_deficit >= self.curve_entry_schedule_fallback_rate_deficit_min:
                self._dynamic_authority_deficit_streak += 1
            else:
                self._dynamic_authority_deficit_streak = 0
            if dynamic_curve_rate_deficit >= self.curve_commit_mode_dynamic_deficit_min:
                self._dynamic_commit_deficit_streak += 1
            else:
                self._dynamic_commit_deficit_streak = 0
            dynamic_curve_rate_boost = float(
                np.clip(
                    dynamic_curve_rate_deficit * self.dynamic_curve_rate_boost_gain,
                    0.0,
                    dynamic_curve_rate_boost_cap_effective,
                )
            )
            max_steering_rate += dynamic_curve_rate_boost
        else:
            self._dynamic_authority_deficit_streak = 0
            self._dynamic_commit_deficit_streak = 0
        entry_phase_active = bool(entry_phase_active_pre)
        if (
            self.dynamic_curve_entry_governor_enabled
            and dynamic_curve_authority_active
            and entry_phase_active
        ):
            if curve_entry_schedule_active:
                phase_weight = 1.0
            elif self._curve_commit_mode_frames_remaining > 0:
                phase_weight = 0.75
            elif dynamic_curve_entry_governor_anticipatory_active:
                phase_weight = self.dynamic_curve_entry_governor_upcoming_phase_weight
            else:
                phase_weight = 0.6
            demand_ratio = float(
                np.clip(
                    (dynamic_curve_rate_request_delta / max(max_steering_rate, 1e-3)) - 1.0,
                    0.0,
                    1.0,
                )
            )
            base_scale = 1.0 + (
                self.dynamic_curve_entry_governor_gain
                * phase_weight
                * demand_ratio
                * dynamic_curve_comfort_scale
            )
            dynamic_curve_entry_governor_scale = float(
                np.clip(
                    base_scale,
                    1.0,
                    self.dynamic_curve_entry_governor_max_scale,
                )
            )
            if using_stale_perception:
                dynamic_curve_entry_governor_scale = max(
                    dynamic_curve_entry_governor_scale,
                    self.dynamic_curve_entry_governor_stale_floor_scale,
                )
            dynamic_curve_entry_governor_active = dynamic_curve_entry_governor_scale > 1.0 + 1e-6
            dynamic_curve_entry_governor_rate_scale = dynamic_curve_entry_governor_scale
            dynamic_curve_entry_governor_jerk_scale = dynamic_curve_entry_governor_scale
            max_steering_rate *= dynamic_curve_entry_governor_rate_scale
        if (
            not single_owner_entry_phase
            and
            self.curve_commit_mode_enabled
            and self.curve_commit_mode_retrigger_on_dynamic_deficit
            and curve_at_car
            and self._curve_commit_mode_frames_remaining <= 0
            and self._curve_entry_schedule_frames_remaining <= 0
            and self._curve_commit_retrigger_cooldown_remaining <= 0
            and self._dynamic_commit_deficit_streak >= self.curve_commit_mode_dynamic_deficit_frames
        ):
            self._curve_commit_mode_frames_remaining = self.curve_commit_mode_max_frames
            curve_commit_mode_triggered = self._curve_commit_mode_frames_remaining > 0
            self._curve_commit_retrigger_cooldown_remaining = (
                self.curve_commit_mode_retrigger_cooldown_frames
            )
            self._dynamic_commit_deficit_streak = 0
            if self._curve_commit_mode_frames_remaining > 0:
                curve_commit_mode_active = True
                if not entry_governor_exclusive_active_pre:
                    max_steering_rate = max(max_steering_rate, self.curve_commit_mode_min_rate)
        if curve_unwind_active:
            max_steering_rate *= curve_unwind_rate_scale
        steering_rate_limit_after_floor = float(max_steering_rate)

        # Bounded curve-entry authority assist:
        # temporarily boost limits during curve turn-in when error is worsening and limiter pressure exists.
        if self._curve_entry_assist_rearm_remaining > 0:
            self._curve_entry_assist_rearm_remaining -= 1
        if self._curve_entry_assist_frames_remaining > 0:
            self._curve_entry_assist_frames_remaining -= 1
        if (
            self.curve_entry_assist_enabled
            and not entry_governor_exclusive_active_pre
            and not single_owner_entry_phase
        ):
            raw_rate_request = abs(steering_before_limits - self.last_steering)
            error_rising = error_magnitude > (self._last_error_magnitude + 0.02)
            curve_entry_candidate = (
                curve_at_car
                and curve_metric_abs >= self.curve_entry_assist_curvature_min
                and abs(heading_error) >= self.curve_entry_assist_heading_error_min
                and error_magnitude >= self.curve_entry_assist_error_min
                and error_rising
            )
            limiter_pressure = raw_rate_request > max_steering_rate
            watchdog_trip = raw_rate_request > self.curve_entry_assist_watchdog_rate_delta_max
            if watchdog_trip:
                self._curve_entry_assist_frames_remaining = 0
                self._curve_entry_assist_rearm_remaining = self.curve_entry_assist_rearm_frames
            elif (
                self._curve_entry_assist_rearm_remaining <= 0
                and self._curve_entry_assist_frames_remaining <= 0
                and curve_entry_candidate
                and limiter_pressure
            ):
                self._curve_entry_assist_frames_remaining = self.curve_entry_assist_max_frames
                curve_entry_assist_triggered = True
            if self._curve_entry_assist_frames_remaining > 0:
                curve_entry_assist_active = True
                if not dynamic_curve_entry_governor_active:
                    max_steering_rate *= self.curve_entry_assist_rate_boost
            curve_entry_assist_rearm_remaining = int(self._curve_entry_assist_rearm_remaining)

        # Sign-flip override: allow corrections to reverse quickly when error flips sign.
        # PP bypass: sign flip override not needed (PP doesn't have sign lag)
        if not hasattr(self, '_sign_flip_override_frames'):
            self._sign_flip_override_frames = 0
        sign_flip_override_active = False
        sign_flip_triggered = False
        sign_flip_trigger_error = abs(total_error_scaled)
        if not pp_pipeline_bypass_active and (
            abs(total_error_scaled) >= self.straight_sign_flip_error_threshold
            and abs(self.last_steering) > 0.02
            and np.sign(total_error_scaled) != np.sign(self.last_steering)
        ):
            sign_flip_triggered = True
            self._sign_flip_override_frames = max(
                self._sign_flip_override_frames,
                int(self.straight_sign_flip_frames),
            )
        if not pp_pipeline_bypass_active and self._sign_flip_override_frames > 0:
            sign_flip_override_active = True
            max_steering_rate = max(max_steering_rate, self.straight_sign_flip_rate)
            self._sign_flip_override_frames -= 1
        sign_flip_frames_remaining = int(self._sign_flip_override_frames)
        (
            steering_rate_limit_effective_raw,
            steering_rate_limit_effective,
            steering_rate_limit_transition_active,
        ) = self._apply_steering_rate_limit_transition(max_steering_rate)
        steering_rate_limit_effective_smoothed = steering_rate_limit_effective

        # PID/Stanley rate clip, jerk limit, smoothing -- skipped when PP bypass is active
        if pp_pipeline_bypass_active:
            pass  # PP bypass handled rate clip, jerk, sign flip, hard clip, smoothing above
        elif hasattr(self, '_steering_rate_limit_active'):
            rate_in = steering_before_limits
            steering_change = steering_before_limits - self.last_steering
            steering_rate_limit_requested_delta = abs(steering_change)
            steering_change = np.clip(
                steering_change,
                -steering_rate_limit_effective,
                steering_rate_limit_effective,
            )
            steering_before_limits = self.last_steering + steering_change
            steering_rate_limited_delta = abs(steering_before_limits - rate_in)
            steering_rate_limited_active = steering_rate_limited_delta > 1e-6
        else:
            # First frame - allow larger initial steering (up to 0.5) to respond to initial state
            # This is critical when starting on a curve where we need immediate steering
            max_initial_steering_rate = 0.25
            max_initial_steering_rate = min(
                max_initial_steering_rate,
                steering_rate_limit_effective,
            )
            rate_in = steering_before_limits
            steering_change = steering_before_limits - self.last_steering
            steering_rate_limit_requested_delta = abs(steering_change)
            if abs(steering_change) > max_initial_steering_rate:
                steering_change = np.clip(steering_change, -max_initial_steering_rate, max_initial_steering_rate)
                steering_before_limits = self.last_steering + steering_change
            steering_rate_limited_delta = abs(steering_before_limits - rate_in)
            steering_rate_limited_active = steering_rate_limited_delta > 1e-6
            # Activate normal rate limiting for next frame
            self._steering_rate_limit_active = True
        steering_post_rate_limit = steering_before_limits
        steering_rate_limit_margin = steering_rate_limit_effective - steering_rate_limit_requested_delta
        steering_rate_limit_unlock_delta_needed = max(
            0.0, steering_rate_limit_requested_delta - steering_rate_limit_effective
        )
        pre_rate_transfer = abs(steering_post_rate_limit) / max(abs(steering_pre_rate_limit), 1e-6)
        error_recovering_schedule = (
            error_magnitude + self.curve_entry_schedule_handoff_error_fall
        ) <= self._last_error_magnitude
        error_recovering_commit = (
            error_magnitude + self.curve_commit_mode_error_fall
        ) <= self._last_error_magnitude
        if self._curve_entry_schedule_frames_remaining > 0 and not single_owner_entry_phase:
            hold_complete = self._curve_entry_schedule_elapsed_frames >= self.curve_entry_schedule_min_hold_frames
            progress_complete = (
                current_curve_progress_ratio is None
                or current_curve_progress_ratio >= self.curve_entry_schedule_min_curve_progress_ratio
            )
            if hold_complete and progress_complete and (
                pre_rate_transfer >= self.curve_entry_schedule_handoff_transfer_ratio
                or error_recovering_schedule
            ):
                self._curve_entry_schedule_frames_remaining = 0
                self._curve_entry_schedule_elapsed_frames = 0
                curve_entry_schedule_handoff_triggered = True
                self._curve_commit_handoff_streak = 0
                if self.curve_commit_mode_enabled and not is_straight:
                    self._curve_commit_mode_frames_remaining = self.curve_commit_mode_max_frames
                    curve_commit_mode_triggered = self._curve_commit_mode_frames_remaining > 0
            else:
                self._curve_entry_schedule_frames_remaining -= 1
            curve_entry_schedule_frames_remaining = int(
                max(0, self._curve_entry_schedule_frames_remaining)
            )
        if self._curve_commit_mode_frames_remaining > 0 and not single_owner_entry_phase:
            commit_handoff_candidate = (
                pre_rate_transfer >= self.curve_commit_mode_transfer_ratio_target
                and error_recovering_commit
            )
            if commit_handoff_candidate:
                self._curve_commit_handoff_streak += 1
            else:
                self._curve_commit_handoff_streak = 0
            if self._curve_commit_handoff_streak >= self.curve_commit_mode_exit_consecutive_frames:
                self._curve_commit_mode_frames_remaining = 0
                curve_commit_mode_handoff_triggered = True
                self._curve_commit_handoff_streak = 0
            else:
                self._curve_commit_mode_frames_remaining -= 1
            curve_commit_mode_frames_remaining = int(
                max(0, self._curve_commit_mode_frames_remaining)
            )

        # Curvature-aware jerk relaxation: keep straight stability, allow faster turn-in on curves.
        jerk_curve_scale = 1.0
        if curve_metric_abs <= self.steering_jerk_curve_min:
            jerk_curve_scale = 1.0
        elif curve_metric_abs >= self.steering_jerk_curve_max:
            jerk_curve_scale = self.steering_jerk_curve_scale_max
        else:
            jerk_ratio = (
                (curve_metric_abs - self.steering_jerk_curve_min)
                / (self.steering_jerk_curve_max - self.steering_jerk_curve_min)
            )
            jerk_curve_scale = 1.0 + jerk_ratio * (self.steering_jerk_curve_scale_max - 1.0)
        effective_steering_jerk_limit = self.steering_jerk_limit * jerk_curve_scale
        if curve_entry_assist_active:
            if not dynamic_curve_entry_governor_active:
                effective_steering_jerk_limit *= self.curve_entry_assist_jerk_boost
        if dynamic_curve_entry_governor_active:
            effective_steering_jerk_limit *= dynamic_curve_entry_governor_jerk_scale
        if self._curve_entry_schedule_frames_remaining > 0:
            if not entry_governor_exclusive_active_pre:
                effective_steering_jerk_limit = max(
                    effective_steering_jerk_limit,
                    self.curve_entry_schedule_min_jerk,
                )
        if self._curve_commit_mode_frames_remaining > 0:
            if not entry_governor_exclusive_active_pre:
                effective_steering_jerk_limit = max(
                    effective_steering_jerk_limit,
                    self.curve_commit_mode_min_jerk,
                )
        if single_owner_entry_phase:
            effective_steering_jerk_limit = max(
                effective_steering_jerk_limit,
                self.dynamic_curve_single_owner_min_jerk,
            )
        if dynamic_curve_authority_active:
            dynamic_curve_jerk_boost_factor = float(
                np.clip(
                    1.0 + dynamic_curve_rate_deficit * self.dynamic_curve_jerk_boost_gain,
                    1.0,
                    dynamic_curve_jerk_boost_cap_effective,
                )
            )
            effective_steering_jerk_limit *= dynamic_curve_jerk_boost_factor
        if curve_unwind_active:
            effective_steering_jerk_limit *= curve_unwind_jerk_scale

        # Optional jerk limit: constrain change in steering rate per frame.
        # PP bypass: jerk limiting skipped (PP output is geometrically smooth)
        if pp_pipeline_bypass_active:
            pass
        elif effective_steering_jerk_limit > 0.0 and dt > 0.0 and not sign_flip_override_active:
            jerk_in = steering_before_limits
            if not hasattr(self, 'last_steering_rate'):
                self.last_steering_rate = 0.0
            steering_change = steering_before_limits - self.last_steering
            current_rate = steering_change / dt
            steering_jerk_limit_requested_rate_delta = abs(current_rate - self.last_steering_rate)
            max_rate_delta = effective_steering_jerk_limit * dt
            steering_jerk_limit_allowed_rate_delta = max_rate_delta
            rate_delta = np.clip(
                current_rate - self.last_steering_rate,
                -max_rate_delta,
                max_rate_delta,
            )
            limited_rate = self.last_steering_rate + rate_delta
            steering_before_limits = self.last_steering + limited_rate * dt
            self.last_steering_rate = limited_rate
            steering_jerk_limited_delta = abs(steering_before_limits - jerk_in)
            steering_jerk_limited_active = steering_jerk_limited_delta > 1e-6
        elif dt > 0.0:
            steering_change = steering_before_limits - self.last_steering
            current_rate = steering_change / dt
            prev_rate = getattr(self, 'last_steering_rate', 0.0)
            steering_jerk_limit_requested_rate_delta = abs(current_rate - prev_rate)
            steering_jerk_limit_allowed_rate_delta = (
                effective_steering_jerk_limit * dt if effective_steering_jerk_limit > 0.0 else float('inf')
            )
            self.last_steering_rate = (steering_before_limits - self.last_steering) / dt
        steering_post_jerk_limit = steering_before_limits
        if np.isfinite(steering_jerk_limit_allowed_rate_delta):
            steering_jerk_limit_margin = (
                steering_jerk_limit_allowed_rate_delta - steering_jerk_limit_requested_rate_delta
            )
            steering_jerk_limit_unlock_rate_delta_needed = max(
                0.0,
                steering_jerk_limit_requested_rate_delta - steering_jerk_limit_allowed_rate_delta,
            )
        else:
            steering_jerk_limit_margin = 0.0
            steering_jerk_limit_unlock_rate_delta_needed = 0.0

        if sign_flip_override_active:
            # Ensure we are actually moving toward reversing sign when error flips.
            if np.sign(steering_before_limits) == np.sign(self.last_steering):
                if np.sign(total_error_scaled) != np.sign(self.last_steering):
                    min_step = min(abs(self.last_steering), self.straight_sign_flip_rate)
                    steering_before_limits = (
                        self.last_steering - np.sign(self.last_steering) * min_step
                    )
        steering_post_sign_flip = steering_before_limits

        # Hard clip, EMA smoothing, and attribution -- skipped when PP bypass active
        # (PP bypass already computed hard clip, set self.last_steering, skipped EMA,
        # and computed attribution signals in its own block above)
        if not pp_pipeline_bypass_active:
            clip_in = steering_before_limits
            if dynamic_curve_authority_active:
                clip_overflow = max(0.0, abs(clip_in) - self.max_steering)
                dynamic_curve_hard_clip_boost = float(
                    np.clip(
                        max(
                            dynamic_curve_rate_deficit * self.dynamic_curve_hard_clip_boost_gain,
                            clip_overflow,
                        ),
                        0.0,
                        dynamic_curve_hard_clip_boost_cap_effective,
                    )
                )
            dynamic_curve_hard_clip_limit_effective = float(
                np.clip(self.max_steering + dynamic_curve_hard_clip_boost, 0.0, 1.0)
            )
            steering = np.clip(
                steering_before_limits,
                -dynamic_curve_hard_clip_limit_effective,
                dynamic_curve_hard_clip_limit_effective,
            )
            steering_hard_clip_delta = abs(steering - clip_in)
            steering_hard_clip_active = steering_hard_clip_delta > 1e-6
            steering_post_hard_clip = steering
            self.last_steering = steering
            if self.steering_smoothing_alpha is not None:
                smoothing_in = steering
                if sign_flip_override_active:
                    self.smoothed_steering = steering
                else:
                    if self.smoothed_steering is None:
                        self.smoothed_steering = steering
                    else:
                        alpha = np.clip(self.steering_smoothing_alpha, 0.0, 1.0)
                        # Grade-proportional damping: reduce alpha (more smoothing) on steeper grades
                        if abs(self._current_grade_rad) > 0.01:
                            grade_damping = min(0.3, abs(self._current_grade_rad) * self.grade_steering_damping_gain)
                            alpha = max(0.15, alpha - grade_damping)
                        self.smoothed_steering = (alpha * steering) + ((1.0 - alpha) * self.smoothed_steering)
                steering = self.smoothed_steering
                steering_smoothing_delta = abs(steering - smoothing_in)
                steering_smoothing_active = steering_smoothing_delta > 1e-6
            steering_post_smoothing = steering
            pre_abs = abs(steering_pre_rate_limit)
            final_abs = abs(steering_post_smoothing)
            steering_authority_gap = max(pre_abs - final_abs, 0.0)
            steering_transfer_ratio = np.clip(
                final_abs / max(pre_abs, 1e-6),
                0.0,
                1.0,
            )
        if not pp_pipeline_bypass_active:
            if steering_rate_limited_delta > 1e-6:
                steering_first_limiter_stage_code = 1.0
            elif steering_jerk_limited_delta > 1e-6:
                steering_first_limiter_stage_code = 2.0
            elif steering_hard_clip_delta > 1e-6:
                steering_first_limiter_stage_code = 3.0
            elif steering_smoothing_delta > 1e-6:
                steering_first_limiter_stage_code = 4.0
            else:
                steering_first_limiter_stage_code = 0.0

        # Straight-away adaptive tuning -- PID only (PP doesn't use deadband/smoothing)
        if not pp_pipeline_bypass_active and is_straight:
            steering_sign = np.sign(steering) if abs(steering) > 0.02 else 0
            if self._last_straight_sign != 0 and steering_sign != 0 and steering_sign != self._last_straight_sign:
                self._straight_sign_changes += 1
            if steering_sign != 0:
                self._last_straight_sign = steering_sign
            self._straight_frames += 1

            if self._straight_frames >= self.straight_window:
                self.straight_oscillation_rate = self._straight_sign_changes / max(1, self._straight_frames - 1)
                if self.straight_oscillation_rate > self.straight_oscillation_high:
                    # Too much weave on straight: increase deadband and smoothing
                    self.deadband = min(self.deadband_max, self.deadband + 0.005)
                    self.error_smoothing_alpha = min(self.smoothing_max, self.error_smoothing_alpha + 0.02)
                    self.straight_steering_deadband = min(
                        self.straight_steering_deadband_max,
                        self.straight_steering_deadband + 0.005
                    )
                elif self.straight_oscillation_rate < self.straight_oscillation_low:
                    # Stable: relax toward baseline
                    if self.deadband > self.base_deadband:
                        self.deadband = max(self.base_deadband, self.deadband - 0.003)
                    if self.error_smoothing_alpha > self.base_error_smoothing_alpha:
                        self.error_smoothing_alpha = max(self.base_error_smoothing_alpha, self.error_smoothing_alpha - 0.01)
                    if self.straight_steering_deadband > self.base_straight_steering_deadband:
                        self.straight_steering_deadband = max(
                            self.base_straight_steering_deadband,
                            self.straight_steering_deadband - 0.003
                        )
                # Reset window counters
                self._straight_frames = 0
                self._straight_sign_changes = 0
        else:
            # Off straight: decay toward baseline
            if self.deadband > self.base_deadband:
                self.deadband = max(self.base_deadband, self.deadband - 0.002)
            elif self.deadband < self.base_deadband:
                self.deadband = min(self.base_deadband, self.deadband + 0.001)
            if self.error_smoothing_alpha > self.base_error_smoothing_alpha:
                self.error_smoothing_alpha = max(self.base_error_smoothing_alpha, self.error_smoothing_alpha - 0.005)
            elif self.error_smoothing_alpha < self.base_error_smoothing_alpha:
                self.error_smoothing_alpha = min(self.base_error_smoothing_alpha, self.error_smoothing_alpha + 0.003)
            if self.straight_steering_deadband > self.base_straight_steering_deadband:
                self.straight_steering_deadband = max(
                    self.base_straight_steering_deadband,
                    self.straight_steering_deadband - 0.004
                )
            elif self.straight_steering_deadband < self.base_straight_steering_deadband:
                self.straight_steering_deadband = min(
                    self.base_straight_steering_deadband,
                    self.straight_steering_deadband + 0.002
                )
            self._straight_frames = 0
            self._straight_sign_changes = 0
            self._last_straight_sign = 0
        
        self._last_error_magnitude = error_magnitude
        self._prev_is_straight = is_straight
        self._prev_entry_phase_active = entry_phase_active
        self._prev_curve_upcoming = curve_upcoming
        self._prev_curve_at_car = curve_at_car
        if return_metadata:
            return {
                'steering': steering,
                'steering_before_limits': steering_before_limits,
                'feedforward_steering': feedforward_steering,
                'feedback_steering': feedback_steering,
                'lateral_error': stored_lateral_error,
                'heading_error': stored_heading_error,
                'total_error': stored_total_error,
                'total_error_scaled': total_error_scaled,
                'pid_integral': pid_integral,
                'pid_derivative': pid_derivative,
                'path_curvature_input': path_curvature,
                'path_curvature_raw': raw_ref_curvature,
                'path_curvature_source_used': path_curvature_source_used,
                'path_curvature_primary_abs': primary_curvature_abs,
                'curvature_map_abs': abs(float(reference_point.get('curvature_map_abs', 0.0) or 0.0)),
                'path_curvature_lane_abs': lane_curvature_abs,
                'curve_feedforward_gain_scheduled': curve_gain_scheduled,
                'curve_feedforward_scale': curve_feedforward_scale,
                'curve_feedforward_curvature_used': self.smoothed_path_curvature,
                'curve_curvature_hold_active': curvature_hold_active,
                'curve_curvature_hold_frames_remaining': self._curvature_hold_frames_remaining,
                'steering_pre_rate_limit': steering_pre_rate_limit,
                'steering_post_rate_limit': steering_post_rate_limit,
                'steering_post_jerk_limit': steering_post_jerk_limit,
                'steering_post_sign_flip': steering_post_sign_flip,
                'steering_post_hard_clip': steering_post_hard_clip,
                'steering_post_smoothing': steering_post_smoothing,
                'steering_rate_limited_active': steering_rate_limited_active,
                'steering_jerk_limited_active': steering_jerk_limited_active,
                'steering_hard_clip_active': steering_hard_clip_active,
                'steering_smoothing_active': steering_smoothing_active,
                'steering_rate_limited_delta': steering_rate_limited_delta,
                'steering_jerk_limited_delta': steering_jerk_limited_delta,
                'steering_hard_clip_delta': steering_hard_clip_delta,
                'steering_smoothing_delta': steering_smoothing_delta,
                'steering_rate_limit_base_from_error': steering_rate_limit_base_from_error,
                'steering_rate_limit_curve_scale': steering_rate_limit_curve_scale,
                'steering_rate_limit_curve_metric_abs': steering_rate_limit_curve_metric_abs,
                'steering_rate_limit_curve_metric_source': steering_rate_limit_curve_metric_source,
                'steering_rate_limit_curve_min': steering_rate_limit_curve_min,
                'steering_rate_limit_curve_max': steering_rate_limit_curve_max,
                'steering_rate_limit_scale_min': steering_rate_limit_scale_min,
                'steering_rate_limit_curve_regime_code': steering_rate_limit_curve_regime_code,
                'steering_rate_limit_after_curve': steering_rate_limit_after_curve,
                'steering_rate_limit_after_floor': steering_rate_limit_after_floor,
                'steering_rate_limit_effective': steering_rate_limit_effective,
                'steering_rate_limit_effective_raw': steering_rate_limit_effective_raw,
                'steering_rate_limit_effective_smoothed': steering_rate_limit_effective_smoothed,
                'steering_rate_limit_transition_active': steering_rate_limit_transition_active,
                'steering_rate_limit_requested_delta': steering_rate_limit_requested_delta,
                'steering_rate_limit_margin': steering_rate_limit_margin,
                'steering_rate_limit_unlock_delta_needed': steering_rate_limit_unlock_delta_needed,
                'curve_entry_assist_active': curve_entry_assist_active,
                'curve_entry_assist_triggered': curve_entry_assist_triggered,
                'curve_entry_assist_rearm_frames_remaining': curve_entry_assist_rearm_remaining,
                'dynamic_curve_authority_active': dynamic_curve_authority_active,
                'dynamic_curve_rate_request_delta': dynamic_curve_rate_request_delta,
                'dynamic_curve_rate_deficit': dynamic_curve_rate_deficit,
                'dynamic_curve_rate_boost': dynamic_curve_rate_boost,
                'dynamic_curve_jerk_boost_factor': dynamic_curve_jerk_boost_factor,
                'dynamic_curve_lateral_accel_est_g': dynamic_curve_lateral_accel_est_g,
                'dynamic_curve_lateral_jerk_est_gps': dynamic_curve_lateral_jerk_est_gps,
                'dynamic_curve_lateral_jerk_est_smoothed_gps': (
                    dynamic_curve_lateral_jerk_est_smoothed_gps
                ),
                'dynamic_curve_speed_scale': dynamic_curve_speed_scale,
                'dynamic_curve_comfort_scale': dynamic_curve_comfort_scale,
                'dynamic_curve_comfort_accel_gate': dynamic_curve_comfort_accel_gate,
                'dynamic_curve_comfort_jerk_penalty': dynamic_curve_comfort_jerk_penalty,
                'dynamic_curve_rate_boost_cap_effective': dynamic_curve_rate_boost_cap_effective,
                'dynamic_curve_jerk_boost_cap_effective': dynamic_curve_jerk_boost_cap_effective,
                'dynamic_curve_hard_clip_boost': dynamic_curve_hard_clip_boost,
                'dynamic_curve_hard_clip_boost_cap_effective': (
                    dynamic_curve_hard_clip_boost_cap_effective
                ),
                'dynamic_curve_hard_clip_limit_effective': (
                    dynamic_curve_hard_clip_limit_effective
                ),
                'dynamic_curve_entry_governor_active': dynamic_curve_entry_governor_active,
                'dynamic_curve_entry_governor_scale': dynamic_curve_entry_governor_scale,
                'dynamic_curve_entry_governor_rate_scale': dynamic_curve_entry_governor_rate_scale,
                'dynamic_curve_entry_governor_jerk_scale': dynamic_curve_entry_governor_jerk_scale,
                'dynamic_curve_authority_deficit_streak': int(self._dynamic_authority_deficit_streak),
                'dynamic_curve_commit_deficit_streak': int(self._dynamic_commit_deficit_streak),
                'dynamic_curve_comfort_lat_accel_comfort_max_g': (
                    self.dynamic_curve_comfort_lat_accel_comfort_max_g
                ),
                'dynamic_curve_comfort_lat_accel_peak_max_g': (
                    self.dynamic_curve_comfort_lat_accel_peak_max_g
                ),
                'dynamic_curve_comfort_lat_jerk_comfort_max_gps': (
                    self.dynamic_curve_comfort_lat_jerk_comfort_max_gps
                ),
                'dynamic_curve_lat_jerk_smoothing_alpha': (
                    self.dynamic_curve_lat_jerk_smoothing_alpha
                ),
                'dynamic_curve_lat_jerk_soft_start_ratio': (
                    self.dynamic_curve_lat_jerk_soft_start_ratio
                ),
                'dynamic_curve_lat_jerk_soft_floor_scale': (
                    self.dynamic_curve_lat_jerk_soft_floor_scale
                ),
                'dynamic_curve_hard_clip_boost_gain': self.dynamic_curve_hard_clip_boost_gain,
                'dynamic_curve_hard_clip_boost_max': self.dynamic_curve_hard_clip_boost_max,
                'dynamic_curve_entry_governor_enabled': self.dynamic_curve_entry_governor_enabled,
                'dynamic_curve_entry_governor_gain': self.dynamic_curve_entry_governor_gain,
                'dynamic_curve_entry_governor_max_scale': self.dynamic_curve_entry_governor_max_scale,
                'dynamic_curve_entry_governor_stale_floor_scale': (
                    self.dynamic_curve_entry_governor_stale_floor_scale
                ),
                'dynamic_curve_entry_governor_exclusive_mode': (
                    self.dynamic_curve_entry_governor_exclusive_mode
                ),
                'dynamic_curve_entry_governor_anticipatory_enabled': (
                    self.dynamic_curve_entry_governor_anticipatory_enabled
                ),
                'dynamic_curve_entry_governor_upcoming_phase_weight': (
                    self.dynamic_curve_entry_governor_upcoming_phase_weight
                ),
                'dynamic_curve_entry_governor_anticipatory_active': (
                    dynamic_curve_entry_governor_anticipatory_active
                ),
                'dynamic_curve_authority_precurve_enabled': (
                    self.dynamic_curve_authority_precurve_enabled
                ),
                'dynamic_curve_authority_precurve_scale': (
                    self.dynamic_curve_authority_precurve_scale
                ),
                'dynamic_curve_single_owner_mode': self.dynamic_curve_single_owner_mode,
                'dynamic_curve_single_owner_min_rate': self.dynamic_curve_single_owner_min_rate,
                'dynamic_curve_single_owner_min_jerk': self.dynamic_curve_single_owner_min_jerk,
                'dynamic_curve_single_owner_active': single_owner_entry_phase,
                'dynamic_curve_precurve_active': dynamic_curve_precurve_active,
                'dynamic_curve_context_scale': dynamic_curve_context_scale,
                'curve_entry_schedule_active': curve_entry_schedule_active,
                'curve_entry_schedule_triggered': curve_entry_schedule_triggered,
                'curve_entry_schedule_handoff_triggered': curve_entry_schedule_handoff_triggered,
                'curve_entry_schedule_frames_remaining': curve_entry_schedule_frames_remaining,
                'curve_entry_schedule_min_hold_frames': self.curve_entry_schedule_min_hold_frames,
                'curve_entry_schedule_min_curve_progress_ratio': (
                    self.curve_entry_schedule_min_curve_progress_ratio
                ),
                'curve_entry_schedule_fallback_only_when_dynamic': (
                    self.curve_entry_schedule_fallback_only_when_dynamic
                ),
                'curve_entry_schedule_fallback_deficit_frames': (
                    self.curve_entry_schedule_fallback_deficit_frames
                ),
                'curve_entry_schedule_fallback_rate_deficit_min': (
                    self.curve_entry_schedule_fallback_rate_deficit_min
                ),
                'curve_entry_schedule_fallback_rearm_cooldown_frames': (
                    self.curve_entry_schedule_fallback_rearm_cooldown_frames
                ),
                'curve_entry_schedule_fallback_cooldown_remaining': (
                    self._curve_entry_schedule_fallback_cooldown_remaining
                ),
                'curve_commit_mode_active': curve_commit_mode_active,
                'curve_commit_mode_triggered': curve_commit_mode_triggered,
                'curve_commit_mode_handoff_triggered': curve_commit_mode_handoff_triggered,
                'curve_commit_mode_frames_remaining': curve_commit_mode_frames_remaining,
                'curve_commit_mode_exit_handoff_streak': int(self._curve_commit_handoff_streak),
                'curve_commit_mode_exit_consecutive_frames': (
                    self.curve_commit_mode_exit_consecutive_frames
                ),
                'curve_commit_mode_retrigger_on_dynamic_deficit': (
                    self.curve_commit_mode_retrigger_on_dynamic_deficit
                ),
                'curve_commit_mode_dynamic_deficit_frames': (
                    self.curve_commit_mode_dynamic_deficit_frames
                ),
                'curve_commit_mode_dynamic_deficit_min': (
                    self.curve_commit_mode_dynamic_deficit_min
                ),
                'curve_commit_mode_retrigger_cooldown_frames': (
                    self.curve_commit_mode_retrigger_cooldown_frames
                ),
                'curve_commit_mode_retrigger_cooldown_remaining': (
                    self._curve_commit_retrigger_cooldown_remaining
                ),
                'steering_jerk_limit_effective': effective_steering_jerk_limit,
                'steering_jerk_curve_scale': jerk_curve_scale,
                'steering_jerk_limit_requested_rate_delta': steering_jerk_limit_requested_rate_delta,
                'steering_jerk_limit_allowed_rate_delta': steering_jerk_limit_allowed_rate_delta,
                'steering_jerk_limit_margin': steering_jerk_limit_margin,
                'steering_jerk_limit_unlock_rate_delta_needed': steering_jerk_limit_unlock_rate_delta_needed,
                'steering_authority_gap': steering_authority_gap,
                'steering_transfer_ratio': steering_transfer_ratio,
                'steering_first_limiter_stage_code': steering_first_limiter_stage_code,
                'curve_unwind_active': curve_unwind_active,
                'curve_unwind_frames_remaining': curve_unwind_frames_remaining,
                'curve_unwind_progress': curve_unwind_progress,
                'curve_unwind_rate_scale': curve_unwind_rate_scale,
                'curve_unwind_jerk_scale': curve_unwind_jerk_scale,
                'curve_unwind_integral_decay_applied': curve_unwind_integral_decay_applied,
                'turn_feasibility_active': turn_feasibility_active,
                'turn_feasibility_infeasible': turn_feasibility_infeasible,
                'turn_feasibility_curvature_abs': turn_feasibility_curvature_abs,
                'turn_feasibility_speed_mps': turn_feasibility_speed_mps,
                'turn_feasibility_required_lat_accel_g': turn_feasibility_required_lat_accel_g,
                'turn_feasibility_comfort_limit_g': turn_feasibility_comfort_limit_g,
                'turn_feasibility_peak_limit_g': turn_feasibility_peak_limit_g,
                'turn_feasibility_selected_limit_g': turn_feasibility_selected_limit_g,
                'turn_feasibility_guardband_g': self.turn_feasibility_guardband_g,
                'turn_feasibility_margin_g': turn_feasibility_margin_g,
                'turn_feasibility_speed_limit_mps': turn_feasibility_speed_limit_mps,
                'turn_feasibility_speed_delta_mps': turn_feasibility_speed_delta_mps,
                'turn_feasibility_use_peak_bound': self.turn_feasibility_use_peak_bound,
                'curve_unwind_policy_enabled': self.curve_unwind_policy_enabled,
                'curve_unwind_frames': self.curve_unwind_frames,
                'curve_unwind_rate_scale_start': self.curve_unwind_rate_scale_start,
                'curve_unwind_rate_scale_end': self.curve_unwind_rate_scale_end,
                'curve_unwind_jerk_scale_start': self.curve_unwind_jerk_scale_start,
                'curve_unwind_jerk_scale_end': self.curve_unwind_jerk_scale_end,
                'curve_unwind_integral_decay': self.curve_unwind_integral_decay,
                'speed_gain_final': speed_gain_final,
                'speed_gain_scale': speed_gain_scale,
                'speed_gain_applied': speed_gain_applied,
                'control_mode': self.control_mode,
                'stanley_heading_term': stanley_heading_term,
                'stanley_crosstrack_term': stanley_crosstrack_term,
                'stanley_speed': stanley_speed,
                'pp_alpha': pp_alpha,
                'pp_lookahead_distance': pp_lookahead_distance,
                'pp_geometric_steering': pp_geometric_steering,
                'pp_feedback_steering': pp_feedback_steering_val,
                'pp_curve_local_floor_active': float(pp_curve_local_floor_active),
                'pp_curve_local_floor_m': float(pp_curve_local_floor_m),
                'pp_curve_local_lookahead_pre_floor': float(pp_curve_local_lookahead_pre_floor),
                'pp_curve_local_lookahead_post_floor': float(pp_curve_local_lookahead_post_floor),
                'pp_curve_local_shorten_slew_active': float(pp_curve_local_shorten_slew_active),
                'pp_curve_local_shorten_delta_m': float(pp_curve_local_shorten_delta_m),
                'pp_ref_jump_clamped': float(pp_ref_jump_clamped),
                'pp_stale_hold_active': float(pp_stale_hold_active),
                'pp_speed_norm_scale': float(_pp_speed_norm_scale),
                'pp_map_ff_applied': float(_pp_map_ff_applied),
                # Lateral-error recovery term telemetry (see project_recovery_mode_post_limiter.md)
                'lateral_error_recovery_term_applied_rad': float(recovery_term_applied_rad) if pp_pipeline_bypass_active else 0.0,
                'lateral_error_recovery_smoothstep_weight': float(recovery_smoothstep_weight) if pp_pipeline_bypass_active else 0.0,
                'lateral_error_recovery_e_lat_source': str(recovery_e_lat_source) if pp_pipeline_bypass_active else 'none',
                'lateral_error_recovery_shadow_mode': int(bool(self.pp_recovery_term_shadow_mode)) if pp_pipeline_bypass_active else 0,
                'pp_steering_jerk_limited': float(pp_steering_jerk_limited) if pp_pipeline_bypass_active else 0.0,
                'pp_effective_steering_rate': float(self._pp_last_steering_rate) if pp_pipeline_bypass_active else 0.0,
                'pp_profile_reversal_urgency': float(_profile_urgency) if pp_pipeline_bypass_active else 0.0,
                'pp_profile_reversal_detected': bool(_profile_urgency > 0.0) if pp_pipeline_bypass_active else False,
                'pp_profile_effective_taper': float(
                    self.pp_steering_taper_gain * (1.0 - self.pp_steering_reversal_taper_factor * _profile_urgency)
                ) if pp_pipeline_bypass_active and self.pp_steering_profile_enabled else float(self.pp_steering_taper_gain),
                'pp_pipeline_bypass_active': float(pp_pipeline_bypass_active),
                'feedback_gain_scheduled': feedback_gain,
                'total_error_scaled': total_error,
                'is_straight': is_straight,
                'is_control_straight_proxy': is_control_straight_proxy,
                'curve_upcoming': curve_upcoming,
                'curve_at_car': curve_at_car,
                'curve_at_car_distance_remaining_m': distance_to_next_curve_start_m,
                'curve_at_car_distance_min_m': self.curve_at_car_distance_min_m,
                'curve_phase_source': curve_phase_source,
                'curve_phase_use_preview_curvature': self.curve_phase_use_preview_curvature,
                'curve_phase_preview_curvature_abs': preview_curvature_abs,
                'curve_phase_preview_curvature_valid': preview_curvature_valid,
                'curve_phase_preview_upcoming': preview_curve_upcoming,
                'curve_phase_preview_enter_threshold': self.curve_phase_preview_enter_threshold,
                'curve_phase_preview_exit_threshold': self.curve_phase_preview_exit_threshold,
                'curve_anticipation_score': curve_anticipation_score,
                'curve_anticipation_score_raw': curve_anticipation_score_raw,
                'curve_anticipation_active': curve_anticipation_active,
                'curve_anticipation_source': curve_anticipation_source,
                'curve_anticipation_term_curvature': curve_anticipation_term_curvature,
                'curve_anticipation_term_heading': curve_anticipation_term_heading,
                'curve_anticipation_term_far_rise': curve_anticipation_term_far_rise,
                'curve_anticipation_distance_weight': curve_anticipation_distance_weight,
                'curve_scheduler_mode': curve_scheduler_mode,
                'curve_phase': curve_phase,
                'curve_phase_raw': curve_phase_raw,
                'curve_phase_state': curve_phase_state,
                'curve_phase_rearm_event': curve_phase_rearm_event,
                'curve_phase_entry_frames': curve_phase_entry_frames,
                'curve_phase_rearm_hold_frames': curve_phase_rearm_hold_frames,
                'curve_phase_term_preview': curve_phase_term_preview,
                'curve_phase_term_path': curve_phase_term_path,
                'curve_phase_term_rise': curve_phase_term_rise,
                'curve_phase_term_time': curve_phase_term_time,
                'curve_phase_curvature_rise_abs': curve_phase_curvature_rise_abs,
                'curve_preview_far_upcoming': curve_preview_far_upcoming,
                'curve_preview_far_phase': curve_preview_far_phase,
                'curve_local_phase': curve_local_phase,
                'curve_local_phase_raw': curve_local_phase_raw,
                'curve_local_state': curve_local_state,
                'curve_local_phase_source': curve_local_phase_source,
                'curve_local_entry_driver': curve_local_entry_driver,
                'curve_local_entry_severity': curve_local_entry_severity,
                'curve_local_entry_on_effective': curve_local_entry_on_effective,
                'curve_local_phase_distance_start_effective_m': (
                    curve_local_phase_distance_start_effective_m
                ),
                'curve_local_phase_time_start_effective_s': (
                    curve_local_phase_time_start_effective_s
                ),
                'curve_local_arm_ready': curve_local_arm_ready,
                'curve_local_time_ready': curve_local_time_ready,
                'curve_local_in_curve_now': curve_local_in_curve_now,
                'curve_local_commit_ready': curve_local_commit_ready,
                'curve_local_commit_driver': curve_local_commit_driver,
                'curve_local_arm_phase_raw': curve_local_arm_phase_raw,
                'curve_local_sustain_phase_raw': curve_local_sustain_phase_raw,
                'curve_local_path_sustain_active': curve_local_path_sustain_active,
                'curve_local_distance_ready': curve_local_distance_ready,
                'curve_local_distance_horizon_m': (
                    float(curve_local_distance_horizon_m)
                    if curve_local_distance_horizon_m is not None
                    else -1.0
                ),
                'curve_local_time_horizon_s': (
                    float(curve_local_phase_time_start_effective_s)
                    if np.isfinite(float(curve_local_phase_time_start_effective_s))
                    else -1.0
                ),
                'curve_local_reentry_ready': curve_local_reentry_ready,
                'curve_local_rearm_cooldown_active': curve_local_rearm_cooldown_active,
                'curve_local_force_straight_active': curve_local_force_straight_active,
                'curve_local_commit_streak_frames': int(curve_local_commit_streak_frames),
                'curve_intent': curve_intent,
                'curve_intent_raw': curve_intent_raw,
                'curve_intent_state': curve_intent_state,
                'curve_intent_term_preview': curve_intent_term_preview,
                'curve_intent_term_path': curve_intent_term_path,
                'curve_intent_term_rise': curve_intent_term_rise,
                'curve_intent_confidence': curve_intent_confidence,
                'curve_intent_watchdog_triggered': curve_intent_watchdog_triggered,
                'curve_intent_startup_lockout_active': curve_intent_startup_lockout_active,
                'curve_intent_arm_signal_active': curve_intent_arm_signal_active,
                'curve_intent_distance_ready': curve_intent_distance_ready,
                'curve_intent_distance_horizon_m': (
                    float(curve_intent_distance_horizon_m)
                    if curve_intent_distance_horizon_m is not None
                    else -1.0
                ),
                'curve_intent_rearm_cooldown_active': curve_intent_rearm_cooldown_active,
                'curve_intent_force_straight_active': curve_intent_force_straight_active,
                'curve_intent_max_commit_triggered': curve_intent_max_commit_triggered,
                'curve_intent_commit_streak_frames': int(self._curve_intent_commit_streak_frames),
                'curve_intent_startup_ignore_frames': int(self.curve_intent_startup_ignore_frames),
                'curve_intent_arm_preview_min': float(self.curve_intent_arm_preview_min),
                'curve_intent_arm_rise_min': float(self.curve_intent_arm_rise_min),
                'curve_intent_arm_distance_time_headway_s': (
                    float(self.curve_intent_arm_distance_time_headway_s)
                ),
                'curve_intent_arm_distance_min_m': float(self.curve_intent_arm_distance_min_m),
                'curve_intent_arm_distance_max_m': float(self.curve_intent_arm_distance_max_m),
                'curve_intent_rearm_exit_hysteresis': float(self.curve_intent_rearm_exit_hysteresis),
                'curve_intent_rearm_min_frames': int(self.curve_intent_rearm_min_frames),
                'curve_intent_max_commit_frames': int(self.curve_intent_max_commit_frames),
                'curve_intent_force_straight_hold_frames': (
                    int(self.curve_intent_force_straight_hold_frames)
                ),
                'curve_intent_speed_guardrail_active': curve_intent_speed_guardrail_active,
                'curve_intent_speed_guardrail_cap_mps': curve_intent_speed_guardrail_cap_mps,
                'curve_intent_speed_guardrail_confidence': curve_intent_speed_guardrail_confidence,
                'curve_intent_single_owner_mode': self.curve_intent_single_owner_mode,
                'reference_lookahead_target': reference_lookahead_target,
                'reference_lookahead_target_pre_entry_guard': reference_lookahead_target_pre_entry_guard,
                'reference_lookahead_after_slew': reference_lookahead_after_slew,
                'reference_lookahead_active': reference_lookahead_active,
                'reference_lookahead_owner_nominal_target': float(
                    reference_point.get(
                        'reference_lookahead_owner_nominal_target',
                        reference_lookahead_target,
                    )
                    or 0.0
                ),
                'reference_lookahead_owner_commit_band_target': float(
                    reference_point.get(
                        'reference_lookahead_owner_commit_band_target',
                        0.0,
                    )
                    or 0.0
                ),
                'reference_lookahead_owner_entry_progress': float(
                    reference_point.get(
                        'reference_lookahead_owner_entry_progress',
                        0.0,
                    )
                    or 0.0
                ),
                'reference_lookahead_owner_commit_distance_progress': float(
                    reference_point.get(
                        'reference_lookahead_owner_commit_distance_progress',
                        0.0,
                    )
                    or 0.0
                ),
                'reference_lookahead_owner_commit_phase_progress': float(
                    reference_point.get(
                        'reference_lookahead_owner_commit_phase_progress',
                        0.0,
                    )
                    or 0.0
                ),
                'reference_lookahead_owner_commit_progress': float(
                    reference_point.get(
                        'reference_lookahead_owner_commit_progress',
                        0.0,
                    )
                    or 0.0
                ),
                'reference_lookahead_owner_commit_distance_start_effective_m': float(
                    reference_point.get(
                        'reference_lookahead_owner_commit_distance_start_effective_m',
                        0.0,
                    )
                    or 0.0
                ),
                'reference_lookahead_owner_commit_band_clamp_active': bool(
                    reference_point.get(
                        'reference_lookahead_owner_commit_band_clamp_active',
                        False,
                    )
                ),
                'reference_lookahead_owner_commit_band_clamp_delta_m': float(
                    reference_point.get(
                        'reference_lookahead_owner_commit_band_clamp_delta_m',
                        0.0,
                    )
                    or 0.0
                ),
                'reference_lookahead_local_gate_weight': reference_lookahead_local_gate_weight,
                'reference_lookahead_owner_mode': reference_lookahead_owner_mode,
                'reference_lookahead_entry_weight_source': reference_lookahead_entry_weight_source,
                'reference_lookahead_fallback_active': reference_lookahead_fallback_active,
                'reference_lookahead_entry_shorten_guard_active': reference_lookahead_entry_shorten_guard_active,
                'reference_lookahead_entry_shorten_guard_delta_m': reference_lookahead_entry_shorten_guard_delta_m,
                'local_curve_reference_mode': str(
                    reference_point.get('local_curve_reference_mode', 'off') or 'off'
                ),
                'local_curve_reference_requested_mode': str(
                    reference_point.get('local_curve_reference_requested_mode', 'off') or 'off'
                ),
                'local_curve_reference_active': bool(
                    reference_point.get('local_curve_reference_active', False)
                ),
                'local_curve_reference_shadow_only': bool(
                    reference_point.get('local_curve_reference_shadow_only', False)
                ),
                'local_curve_reference_shadow_promotion_active': bool(
                    reference_point.get('local_curve_reference_shadow_promotion_active', False)
                ),
                'local_curve_reference_shadow_promotion_weight': float(
                    reference_point.get('local_curve_reference_shadow_promotion_weight', 0.0) or 0.0
                ),
                'local_curve_reference_shadow_promotion_blend_floor': float(
                    reference_point.get(
                        'local_curve_reference_shadow_promotion_blend_floor',
                        0.0,
                    )
                    or 0.0
                ),
                'local_curve_reference_shadow_promotion_reason': str(
                    reference_point.get('local_curve_reference_shadow_promotion_reason', '') or ''
                ),
                'local_curve_reference_guarded_bounded_active': bool(
                    reference_point.get('local_curve_reference_guarded_bounded_active', False)
                ),
                'local_curve_reference_guarded_bounded_reason': str(
                    reference_point.get('local_curve_reference_guarded_bounded_reason', 'inactive')
                    or 'inactive'
                ),
                'local_curve_reference_guarded_bounded_dwell_frames': int(
                    reference_point.get('local_curve_reference_guarded_bounded_dwell_frames', 0)
                    or 0
                ),
                'local_curve_reference_guarded_bounded_trigger_raw_delta_m': float(
                    reference_point.get(
                        'local_curve_reference_guarded_bounded_trigger_raw_delta_m',
                        float('nan'),
                    )
                ),
                'local_curve_reference_guarded_bounded_exit_raw_delta_m': float(
                    reference_point.get(
                        'local_curve_reference_guarded_bounded_exit_raw_delta_m',
                        float('nan'),
                    )
                ),
                'local_curve_reference_guarded_bounded_trigger_weight': float(
                    reference_point.get(
                        'local_curve_reference_guarded_bounded_trigger_weight',
                        0.0,
                    )
                    or 0.0
                ),
                'local_curve_reference_guarded_bounded_blend_floor': float(
                    reference_point.get(
                        'local_curve_reference_guarded_bounded_blend_floor',
                        0.0,
                    )
                    or 0.0
                ),
                'reference_distractor_guard_active': bool(
                    reference_point.get('reference_distractor_guard_active', False)
                ),
                'reference_distractor_guard_reason': str(
                    reference_point.get('reference_distractor_guard_reason', 'inactive')
                    or 'inactive'
                ),
                'reference_distractor_guard_dwell_frames': int(
                    reference_point.get('reference_distractor_guard_dwell_frames', 0) or 0
                ),
                'reference_distractor_guard_trigger_center_error_m': float(
                    reference_point.get(
                        'reference_distractor_guard_trigger_center_error_m',
                        float('nan'),
                    )
                ),
                'reference_distractor_guard_exit_center_error_m': float(
                    reference_point.get(
                        'reference_distractor_guard_exit_center_error_m',
                        float('nan'),
                    )
                ),
                'reference_distractor_guard_center_error_m': float(
                    reference_point.get('reference_distractor_guard_center_error_m', 0.0) or 0.0
                ),
                'reference_distractor_guard_width_error_m': float(
                    reference_point.get('reference_distractor_guard_width_error_m', 0.0) or 0.0
                ),
                'reference_distractor_guard_trigger_weight': float(
                    reference_point.get('reference_distractor_guard_trigger_weight', 0.0) or 0.0
                ),
                'reference_distractor_guard_blend_weight': float(
                    reference_point.get('reference_distractor_guard_blend_weight', 0.0) or 0.0
                ),
                'reference_distractor_guard_expected_center_x_m': float(
                    reference_point.get(
                        'reference_distractor_guard_expected_center_x_m',
                        float('nan'),
                    )
                ),
                'reference_distractor_guard_expected_heading_rad': float(
                    reference_point.get('reference_distractor_guard_expected_heading_rad', 0.0) or 0.0
                ),
                'reference_distractor_input_guard_active': bool(
                    reference_point.get('reference_distractor_input_guard_active', False)
                ),
                'reference_distractor_input_guard_reason': str(
                    reference_point.get('reference_distractor_input_guard_reason', 'inactive')
                    or 'inactive'
                ),
                'reference_distractor_input_guard_dwell_frames': int(
                    reference_point.get('reference_distractor_input_guard_dwell_frames', 0) or 0
                ),
                'reference_distractor_input_guard_trigger_center_error_m': float(
                    reference_point.get(
                        'reference_distractor_input_guard_trigger_center_error_m',
                        float('nan'),
                    )
                ),
                'reference_distractor_input_guard_exit_center_error_m': float(
                    reference_point.get(
                        'reference_distractor_input_guard_exit_center_error_m',
                        float('nan'),
                    )
                ),
                'reference_distractor_input_guard_center_error_m': float(
                    reference_point.get('reference_distractor_input_guard_center_error_m', 0.0) or 0.0
                ),
                'reference_distractor_input_guard_width_error_m': float(
                    reference_point.get('reference_distractor_input_guard_width_error_m', 0.0) or 0.0
                ),
                'reference_distractor_input_guard_trigger_weight': float(
                    reference_point.get('reference_distractor_input_guard_trigger_weight', 0.0) or 0.0
                ),
                'reference_distractor_input_guard_expected_center_x_m': float(
                    reference_point.get(
                        'reference_distractor_input_guard_expected_center_x_m',
                        float('nan'),
                    )
                ),
                'reference_distractor_input_guard_synthetic_left_lane_x_m': float(
                    reference_point.get(
                        'reference_distractor_input_guard_synthetic_left_lane_x_m',
                        float('nan'),
                    )
                ),
                'reference_distractor_input_guard_synthetic_right_lane_x_m': float(
                    reference_point.get(
                        'reference_distractor_input_guard_synthetic_right_lane_x_m',
                        float('nan'),
                    )
                ),
                'reference_distractor_input_guard_synthetic_lane_width_m': float(
                    reference_point.get(
                        'reference_distractor_input_guard_synthetic_lane_width_m',
                        float('nan'),
                    )
                ),
                'reference_distractor_input_guard_suppressed_lane_coeffs': bool(
                    reference_point.get(
                        'reference_distractor_input_guard_suppressed_lane_coeffs',
                        False,
                    )
                ),
                'reference_distractor_input_guard_center_history_seeded': bool(
                    reference_point.get(
                        'reference_distractor_input_guard_center_history_seeded',
                        False,
                    )
                ),
                'local_curve_reference_valid': bool(
                    reference_point.get('local_curve_reference_valid', False)
                ),
                'local_curve_reference_source': str(
                    reference_point.get('local_curve_reference_source', 'inactive') or 'inactive'
                ),
                'local_curve_reference_fallback_active': bool(
                    reference_point.get('local_curve_reference_fallback_active', False)
                ),
                'local_curve_reference_fallback_reason': str(
                    reference_point.get('local_curve_reference_fallback_reason', '') or ''
                ),
                'local_curve_reference_blend_weight': float(
                    reference_point.get('local_curve_reference_blend_weight', 0.0) or 0.0
                ),
                'local_curve_reference_progress_weight': float(
                    reference_point.get('local_curve_reference_progress_weight', 0.0) or 0.0
                ),
                'local_curve_reference_arc_curvature_abs': float(
                    reference_point.get('local_curve_reference_arc_curvature_abs', 0.0) or 0.0
                ),
                'local_curve_reference_target_x': float(
                    reference_point.get('local_curve_reference_target_x', reference_point.get('x', 0.0)) or 0.0
                ),
                'local_curve_reference_target_y': float(
                    reference_point.get('local_curve_reference_target_y', reference_point.get('y', 0.0)) or 0.0
                ),
                'local_curve_reference_target_heading': float(
                    reference_point.get(
                        'local_curve_reference_target_heading',
                        reference_point.get('heading', 0.0),
                    )
                    or 0.0
                ),
                'local_curve_reference_target_distance_m': float(
                    reference_point.get('local_curve_reference_target_distance_m', 0.0) or 0.0
                ),
                'local_curve_reference_vs_planner_delta_m': float(
                    reference_point.get('local_curve_reference_vs_planner_delta_m', 0.0) or 0.0
                ),
                'local_curve_reference_raw_delta_m': float(
                    reference_point.get('local_curve_reference_raw_delta_m', 0.0) or 0.0
                ),
                'local_curve_reference_capped_delta_m': float(
                    reference_point.get('local_curve_reference_capped_delta_m', 0.0) or 0.0
                ),
                'local_curve_reference_cap_active': bool(
                    reference_point.get('local_curve_reference_cap_active', False)
                ),
                'local_curve_reference_curve_direction_sign': float(
                    reference_point.get('local_curve_reference_curve_direction_sign', 0.0) or 0.0
                ),
                'local_curve_reference_curve_progress_ratio': (
                    float(reference_point.get('local_curve_reference_curve_progress_ratio'))
                    if reference_point.get('local_curve_reference_curve_progress_ratio') is not None
                    else -1.0
                ),
                'local_curve_reference_distance_to_curve_start_m': (
                    float(reference_point.get('local_curve_reference_distance_to_curve_start_m'))
                    if reference_point.get('local_curve_reference_distance_to_curve_start_m') is not None
                    else -1.0
                ),
                'distance_to_next_curve_start_m': distance_to_next_curve_start_m,
                'time_to_next_curve_start_s': time_to_next_curve_start_s,
                'current_curve_progress_ratio': current_curve_progress_ratio,
                'curve_upcoming_enter_threshold': self.curve_upcoming_enter_threshold,
                'curve_upcoming_exit_threshold': self.curve_upcoming_exit_threshold,
                'is_road_straight': is_road_straight,
                'road_curvature_valid': road_curvature_valid,
                'road_curvature_abs': road_curvature_abs,
                'road_curvature_source': (
                    raw_ref_curvature_source if raw_ref_curvature_source else 'planner_default'
                ),
                'road_curve_enter_threshold': self.road_curve_enter_threshold,
                'road_curve_exit_threshold': self.road_curve_exit_threshold,
                'road_straight_invalid_hold_frames_remaining': (
                    self._road_straight_invalid_frames_remaining
                ),
                'straight_sign_flip_override_active': sign_flip_override_active,
                'straight_sign_flip_triggered': sign_flip_triggered,
                'straight_sign_flip_trigger_error': sign_flip_trigger_error,
                'straight_sign_flip_frames_remaining': sign_flip_frames_remaining,
                'straight_oscillation_rate': self.straight_oscillation_rate,
                'tuned_deadband': self.deadband,
                'tuned_error_smoothing_alpha': self.error_smoothing_alpha,
                'lateral_grade_damping': float(self._last_lateral_grade_damping),
                'lateral_error_smoothing_alpha_effective': float(
                    self._last_lateral_error_smoothing_alpha_effective
                ),
            }
        return steering
    
    def reset(self):
        """Reset controller."""
        self.pid.reset()
        self.small_error_count = 0
        self.last_error_sign = None
        self._curve_entry_assist_frames_remaining = 0
        self._curve_entry_assist_rearm_remaining = 0
        self._curve_entry_schedule_frames_remaining = 0
        self._curve_entry_schedule_elapsed_frames = 0
        self._curve_entry_schedule_fallback_fired_for_curve = False
        self._curve_entry_schedule_fallback_last_curve_index = None
        self._curve_entry_schedule_fallback_cooldown_remaining = 0
        self._dynamic_authority_deficit_streak = 0
        self._dynamic_commit_deficit_streak = 0
        self._last_lateral_accel_est_g = 0.0
        self._last_lateral_accel_est_initialized = False
        self._smoothed_lateral_jerk_est_gps = 0.0
        self._curve_commit_mode_frames_remaining = 0
        self._curve_commit_retrigger_cooldown_remaining = 0
        self._curve_commit_handoff_streak = 0
        self._curve_unwind_frames_remaining = 0
        self._curve_intent_commit_watchdog_counter = 0
        self._curve_intent_frames_since_reset = 0
        self._curve_intent_rearm_frames_remaining = 0
        self._curve_intent_force_straight_frames_remaining = 0
        self._curve_intent_commit_streak_frames = 0
        self._prev_is_straight = True
        self._prev_entry_phase_active = False
        self._prev_curve_upcoming = False
        self._prev_curve_at_car = False
        self._last_error_magnitude = 0.0
        self._curve_upcoming_state = False
        self._curve_upcoming_on_counter = 0
        self._curve_upcoming_off_counter = 0
        self._curve_preview_upcoming_state = False
        self._curve_preview_on_counter = 0
        self._curve_preview_off_counter = 0
        self._curve_at_car_state = False
        self._curve_at_car_distance_remaining = None
        self._road_straight_state = True
        self._pp_last_local_lookahead = None
        self._road_straight_invalid_frames_remaining = 0
        if hasattr(self, 'last_steering'):
            self.last_steering = 0.0
        if hasattr(self, 'last_steering_rate'):
            self.last_steering_rate = 0.0
        self.smoothed_steering = None
        self._last_lateral_grade_damping = 0.0
        self._last_lateral_error_smoothing_alpha_effective = float(
            self.base_error_smoothing_alpha
        )
        # Zero the recovery-term LPF state so the e-stop latch release starts
        # from zero (avoids injecting a stale term into the post-reset frame).
        self._recovery_term_last = 0.0

    def compute_stanley_from_errors(
        self,
        lateral_error: float,
        heading_error: float,
        speed: float,
        curvature: Optional[float] = None,
        max_steer_rad_at_speed: Optional[float] = None,
    ) -> dict:
        """
        Compute Stanley controller steering from pre-computed errors.

        Called from VehicleController.compute_control() when the regime selector
        activates STANLEY, in the same pattern as MPC: PP always runs first,
        then Stanley overrides and blends.

        Sign convention: lateral_error > 0 → target is RIGHT of vehicle → steer right.
        This matches the sign of ref_x used internally by compute_steering().

        curvature: signed path curvature at nearest path point (rad/m).
            Positive = left turn, negative = right turn (from curvature_sign convention).
            Used for geometric feedforward: ff = -arctan(wheelbase * kappa).
            For left turn (kappa>0): ff<0 → steer left → pre-steers into arc.
            For right turn (kappa<0): ff>0 → steer right → pre-steers into arc.

        Returns dict with:
          steering_normalized: [-1, 1] normalized steering command
          stanley_heading_term: heading error component (rad)
          stanley_crosstrack_term: cross-track arctan component (rad)
          stanley_curvature_ff_term: curvature feedforward component (rad)
        """
        heading_term = self.stanley_heading_weight * heading_error
        denom = max(self.stanley_soft_speed, float(speed))
        crosstrack_term = np.arctan2(self.stanley_k * lateral_error, denom)
        ff_term = 0.0
        if self.stanley_curvature_ff_enabled and curvature is not None and np.isfinite(float(curvature)):
            # Geometric feedforward: delta = -arctan(L * kappa).
            # Negative sign: left curve (kappa>0) needs left steer (negative delta).
            # Divide by the MEASURED steering delivery ratio (closed-loop sysid 2026-10-11: Unity delivers ≈0.78 of a
            # commanded steer) so the arc is held by feedforward alone and the error terms only correct disturbances.
            # 1.0 = legacy (uncompensated → a persistent cross-track error makes up the shortfall: R40 ≈0.12 m, R15 ≈0.2 m).
            ff_raw = float(-np.arctan(self.stanley_wheelbase_m * float(curvature)))
            if getattr(self, 'stanley_output_units', 'normalized_legacy') != 'radians_speed_map':
                ff_raw = ff_raw / getattr(self, 'stanley_ff_plant_gain', 1.0)
            # Slew-rate limit: cap change per frame to prevent C1→C2 sign-flip spike.
            delta = float(np.clip(ff_raw - self._prev_stanley_ff_term,
                                  -self.stanley_ff_slew_rate_rad,
                                  self.stanley_ff_slew_rate_rad))
            ff_term = self._prev_stanley_ff_term + delta
        self._prev_stanley_ff_term = ff_term
        total_rad = heading_term + crosstrack_term + ff_term
        _units = getattr(self, 'stanley_output_units', 'normalized_legacy')
        max_steer_rad_used = float('nan')
        if _units == 'radians_speed_map':
            # Steer-command interface (T-STANLEY-FF-SPEED-MAP): normalize by the plant's max steer AT THIS SPEED
            # (Unity Lerp 30°→16° over 0→12 m/s, read per frame or mirrored) so the delivered wheel angle equals the
            # law's radians at every speed. The fixed-30° modes under-deliver by r(v) and needed a constant (0.78) that
            # could only be right at one speed — the constant is ignored here.
            max_steer_rad_used = float(max_steer_rad_at_speed) if (max_steer_rad_at_speed is not None and np.isfinite(float(max_steer_rad_at_speed)) and float(max_steer_rad_at_speed) > 0.0) else resolve_max_steer_rad(speed, None)
            steering_norm = steer_rad_to_normalized(total_rad, max_steer_rad_used)
        elif _units == 'radians':
            # Physical: the law's radian sum normalized by the same 30° PP uses, so −atan(L·κ) is a true feedforward.
            steering_norm = np.clip(total_rad / STANLEY_MAX_STEER_RAD, -1.0, 1.0)
        else:
            # Legacy defect: the radian sum passed through as a NORMALIZED command (≈0.37× once scaled by max_steering).
            steering_norm = np.clip(total_rad, -1.0, 1.0)
        return {
            'steering_normalized': float(steering_norm),
            'stanley_heading_term': float(heading_term),
            'stanley_crosstrack_term': float(crosstrack_term),
            'stanley_curvature_ff_term': float(ff_term),
            'stanley_max_steer_rad_used': float(max_steer_rad_used),
        }

    def _update_preview_curve_upcoming_state(
        self,
        preview_curvature_abs: Optional[float],
    ) -> bool:
        """Update upcoming-curve state from map-free preview curvature."""
        if not self.curve_phase_use_preview_curvature:
            self._curve_preview_upcoming_state = False
            self._curve_preview_on_counter = 0
            self._curve_preview_off_counter = 0
            return False

        valid_preview = (
            preview_curvature_abs is not None
            and np.isfinite(float(preview_curvature_abs))
        )
        if valid_preview:
            preview_abs = abs(float(preview_curvature_abs))
        else:
            preview_abs = 0.0

        if self._curve_preview_upcoming_state:
            if preview_abs <= self.curve_phase_preview_exit_threshold:
                self._curve_preview_off_counter += 1
            else:
                self._curve_preview_off_counter = 0
            if self._curve_preview_off_counter >= self.curve_phase_preview_off_frames:
                self._curve_preview_upcoming_state = False
                self._curve_preview_off_counter = 0
                self._curve_preview_on_counter = 0
        else:
            if preview_abs >= self.curve_phase_preview_enter_threshold:
                self._curve_preview_on_counter += 1
            else:
                self._curve_preview_on_counter = 0
            if self._curve_preview_on_counter >= self.curve_phase_preview_on_frames:
                self._curve_preview_upcoming_state = True
                self._curve_preview_on_counter = 0
                self._curve_preview_off_counter = 0

        return bool(self._curve_preview_upcoming_state)

    def _load_track_curve_windows(self, track_name: str) -> None:
        """Load curve windows from tracks/<track_name>.yml."""
        self._track_curve_windows = []
        self._track_total_length_m = None
        track_path = Path(__file__).resolve().parents[1] / "tracks" / f"{track_name}.yml"
        if not track_path.exists():
            return
        try:
            with open(track_path, "r") as f:
                cfg = yaml.safe_load(f) or {}
            s = 0.0
            windows: list[tuple[float, float]] = []
            for segment in cfg.get("segments", []) or []:
                seg = segment or {}
                seg_type = str(seg.get("type", "straight")).strip().lower()
                if seg_type == "arc":
                    radius = float(seg.get("radius", 0.0) or 0.0)
                    angle_deg = float(seg.get("angle_deg", seg.get("angle", 0.0)) or 0.0)
                    seg_len = max(0.0, radius * math.radians(abs(angle_deg)))
                    windows.append((s, s + seg_len))
                else:
                    seg_len = max(0.0, float(seg.get("length", 0.0) or 0.0))
                s += seg_len
            if s > 1e-3 and windows:
                self._track_total_length_m = float(s)
                self._track_curve_windows = windows
        except Exception:
            self._track_curve_windows = []
            self._track_total_length_m = None

    def _compute_distance_curve_state(
        self, road_center_reference_t: Optional[float], lookahead_m: float
    ) -> Optional[Dict[str, float]]:
        """Compute curve state from track distance when track windows are available."""
        if (
            not self.curve_phase_use_distance_track
            or self._track_total_length_m is None
            or not self._track_curve_windows
            or road_center_reference_t is None
            or not np.isfinite(float(road_center_reference_t))
        ):
            return None

        total = float(self._track_total_length_m)
        t = float(road_center_reference_t)
        if t > 1.5:
            distance_m = t % total
        else:
            distance_m = (t % 1.0) * total

        in_curve = False
        next_curve_delta = None
        curve_start_m = None
        curve_end_m = None
        current_curve_index = None
        for curve_idx, (start_m, end_m) in enumerate(self._track_curve_windows, start=1):
            if start_m <= distance_m < end_m:
                in_curve = True
                next_curve_delta = 0.0
                curve_start_m = float(start_m)
                curve_end_m = float(end_m)
                current_curve_index = int(curve_idx)
                break
        if not in_curve:
            for start_m, _ in self._track_curve_windows:
                delta = start_m - distance_m
                if delta < 0.0:
                    delta += total
                if next_curve_delta is None or delta < next_curve_delta:
                    next_curve_delta = delta

        if next_curve_delta is None:
            next_curve_delta = 0.0
        upcoming_horizon = max(self.curve_at_car_distance_min_m, float(max(0.0, lookahead_m)))
        curve_upcoming = bool(in_curve or next_curve_delta <= upcoming_horizon)
        curve_at_car = bool(in_curve)
        current_curve_progress_ratio = None
        if in_curve and curve_start_m is not None and curve_end_m is not None:
            curve_len_m = max(1e-6, curve_end_m - curve_start_m)
            current_curve_progress_ratio = float(
                np.clip((distance_m - curve_start_m) / curve_len_m, 0.0, 1.0)
            )
        return {
            "curve_upcoming": float(curve_upcoming),
            "curve_at_car": float(curve_at_car),
            "distance_to_next_curve_start_m": float(next_curve_delta),
            "current_curve_progress_ratio": current_curve_progress_ratio,
            "current_curve_index": current_curve_index if in_curve else None,
        }


class LongitudinalController:
    """
    Longitudinal control (throttle/brake) using PID controller.
    """
    
    def __init__(self, kp: float = 0.3, ki: float = 0.05, kd: float = 0.02,
                 target_speed: float = 8.0, max_speed: float = 10.0,
                 throttle_rate_limit: float = 0.08, brake_rate_limit: float = 0.15,
                 throttle_smoothing_alpha: float = 0.6, speed_smoothing_alpha: float = 0.7,
                 min_throttle_when_accel: float = 0.0, default_dt: float = 1.0 / 30.0,
                 min_throttle_hold: float = 0.12,
                 min_throttle_hold_speed: float = 4.0,
                 max_accel: float = 2.5, max_decel: float = 3.0, max_jerk: float = 2.0,
                 accel_feedforward_gain: float = 1.0, decel_feedforward_gain: float = 1.0,
                 speed_for_jerk_alpha: float = 0.7,
                 jerk_error_min: float = 0.5, jerk_error_max: float = 3.0,
                 max_jerk_min: float = 1.5, max_jerk_max: float = 6.0,
                 jerk_cooldown_frames: int = 0, jerk_cooldown_scale: float = 0.6,
                 grade_ff_gain: float = 1.0,
                 standstill_hold_enabled: bool = False,
                 standstill_hold_speed_mps: float = 0.3,
                 standstill_hold_brake: float = 0.2,
                 grade_jerk_relaxation_gain: float = 2.0,
                 speed_error_to_accel_gain: float = 0.5,
                 speed_error_deadband: float = 0.0,
                 speed_error_gain_under: Optional[float] = None,
                 speed_error_gain_over: Optional[float] = None,
                 overspeed_accel_zero_threshold: float = 0.0,
                 overspeed_brake_threshold: float = 0.3,
                 overspeed_brake_min: float = 0.02,
                 overspeed_brake_max: float = 0.2,
                 overspeed_brake_gain: float = 0.2,
                 accel_mode_threshold: float = 0.2,
                 decel_mode_threshold: float = 0.2,
                 speed_error_accel_threshold: float = 0.2,
                 speed_error_brake_threshold: float = -0.2,
                 mode_switch_min_time: float = 0.4,
                 coast_hold_seconds: float = 0.5,
                 coast_throttle_kp: float = 0.1,
                 coast_throttle_max: float = 0.12,
                 straight_throttle_cap: float = 0.45,
                 straight_curvature_threshold: float = 0.003,
                 accel_tracking_enabled: bool = True,
                 accel_tracking_error_scale: float = 1.0,
                 accel_pid_kp: float = 0.4,
                 accel_pid_ki: float = 0.05,
                 accel_pid_kd: float = 0.02,
                 throttle_curve_gamma: float = 1.0,
                 throttle_curve_min: float = 0.0,
                 speed_drag_gain: float = 0.0,
                 accel_target_smoothing_alpha: float = 0.6,
                 continuous_accel_control: bool = False,
                 continuous_accel_deadband: float = 0.05,
                 startup_ramp_seconds: float = 2.5,
                 startup_accel_limit: float = 1.2,
                 startup_speed_threshold: float = 2.0,
                 startup_throttle_cap: float = 0.0,
                 startup_disable_accel_feedforward: bool = True,
                 low_speed_accel_limit: float = 0.0,
                 low_speed_speed_threshold: float = 0.0,
                 limiter_transition_enabled: bool = False,
                 limiter_transition_hold_frames: int = 3,
                 limiter_transition_smoothing_alpha: float = 0.25,
                 limiter_transition_hysteresis: float = 0.05,
                 acc_jerk_cooldown_bypass_states: Tuple[str, ...] = (),
                 accel_tracking_measured_accel_source: str = "cross_filter_legacy",
                 measured_jerk_cap_enabled: bool = True,
                 speed_loop_mode: str = "legacy_bias",
                 speed_loop_tau_s: float = 1.5,
                 speed_loop_ki: float = 0.05,
                 speed_loop_integral_limit_mps2: float = 0.3,
                 speed_loop_max_mps2: float = 0.6):
        """
        Initialize longitudinal controller.
        
        Args:
            kp: Proportional gain (reduced for smoother control)
            ki: Integral gain
            kd: Derivative gain
            target_speed: Target speed (m/s)
            max_speed: Maximum allowed speed (m/s) - hard limit
        """
        self.target_speed = target_speed
        self.max_speed = max_speed
        self.last_speed = 0.0  # For speed smoothing
        self.seed_speed_filter_on_first_frame = False   # T-CAP-ROLLING-START: set by the orchestrator when the scenario spawns the ego at speed
        self.throttle_rate_limit = throttle_rate_limit
        self.brake_rate_limit = brake_rate_limit
        self.throttle_smoothing_alpha = throttle_smoothing_alpha
        self.speed_smoothing_alpha = speed_smoothing_alpha
        self.min_throttle_when_accel = min_throttle_when_accel
        self.min_throttle_hold = min_throttle_hold
        self.min_throttle_hold_speed = min_throttle_hold_speed
        self.default_dt = default_dt
        self.max_accel = max_accel
        self.max_decel = max_decel
        self.max_jerk = max_jerk
        self.jerk_error_min = jerk_error_min
        self.jerk_error_max = jerk_error_max
        self.max_jerk_min = max_jerk_min
        self.max_jerk_max = max_jerk_max
        self.accel_feedforward_gain = accel_feedforward_gain
        self.decel_feedforward_gain = decel_feedforward_gain
        self.speed_for_jerk_alpha = speed_for_jerk_alpha
        self.jerk_cooldown_frames = jerk_cooldown_frames
        self.jerk_cooldown_scale = jerk_cooldown_scale
        self.grade_ff_gain = grade_ff_gain
        # T-G2-ROLLBACK-UNSIGNED-SPEED (2026-11-20): a standstill hold. Unity holds a stopped car with wheel brake torque only while brakeInput > 0 at
        # |v| ≤ brakeHoldSpeed (0.3 m/s — `standstill_hold_speed_mps` is that number); the loop's standstill output hunts throttle ↔ brake around zero, and a
        # frame with both at 0 on a grade lets the car roll back, which |v| cannot see (G2: 9.7–10.0 m, 3 of 50 runs; harness 10.6–10.9 m).
        self.standstill_hold_enabled = bool(standstill_hold_enabled)
        self.standstill_hold_speed_mps = float(standstill_hold_speed_mps)
        self.standstill_hold_brake = float(standstill_hold_brake)
        self.rolling_back = False              # set each frame by the orchestrator from the SIGNED longitudinal speed (velocity · forward < 0)
        self.standstill_hold_active = False
        self.grade_jerk_relaxation_gain = grade_jerk_relaxation_gain
        self._effective_max_accel = max_accel
        self._effective_max_decel = max_decel
        self.speed_error_to_accel_gain = speed_error_to_accel_gain
        self.speed_error_deadband = speed_error_deadband
        self.speed_error_gain_under = (
            speed_error_gain_under
            if speed_error_gain_under is not None
            else speed_error_to_accel_gain
        )
        self.speed_error_gain_over = (
            speed_error_gain_over
            if speed_error_gain_over is not None
            else speed_error_to_accel_gain
        )
        self.overspeed_accel_zero_threshold = overspeed_accel_zero_threshold
        self.overspeed_brake_threshold = overspeed_brake_threshold
        self.overspeed_brake_min = overspeed_brake_min
        self.overspeed_brake_max = overspeed_brake_max
        self.overspeed_brake_gain = overspeed_brake_gain
        self.accel_mode_threshold = accel_mode_threshold
        self.decel_mode_threshold = decel_mode_threshold
        self.speed_error_accel_threshold = speed_error_accel_threshold
        self.speed_error_brake_threshold = speed_error_brake_threshold
        self.mode_switch_min_time = mode_switch_min_time
        self.coast_hold_seconds = coast_hold_seconds
        self.coast_throttle_kp = coast_throttle_kp
        self.coast_throttle_max = coast_throttle_max
        self.straight_throttle_cap = straight_throttle_cap
        self.straight_curvature_threshold = straight_curvature_threshold
        self.accel_tracking_enabled = accel_tracking_enabled
        self.accel_tracking_error_scale = accel_tracking_error_scale
        self.accel_pid_kp = accel_pid_kp
        self.accel_pid_ki = accel_pid_ki
        self.accel_pid_kd = accel_pid_kd
        self.throttle_curve_gamma = throttle_curve_gamma
        self.throttle_curve_min = throttle_curve_min
        self.speed_drag_gain = speed_drag_gain
        accel_pid_output_limit = None
        if self.max_accel > 0.0 and self.max_decel > 0.0:
            accel_pid_output_limit = (-self.max_decel, self.max_accel)
        accel_pid_integral_limit = None
        if self.max_accel > 0.0 and self.max_decel > 0.0:
            accel_pid_integral_limit = max(self.max_accel, self.max_decel)
        self.accel_pid = PIDController(
            kp=self.accel_pid_kp,
            ki=self.accel_pid_ki,
            kd=self.accel_pid_kd,
            integral_limit=accel_pid_integral_limit,
            output_limit=accel_pid_output_limit,
        )
        self.accel_target_smoothing_alpha = accel_target_smoothing_alpha
        self.continuous_accel_control = continuous_accel_control
        self.continuous_accel_deadband = continuous_accel_deadband
        self.startup_ramp_seconds = startup_ramp_seconds
        self.startup_accel_limit = startup_accel_limit
        self.startup_speed_threshold = startup_speed_threshold
        self.startup_throttle_cap = startup_throttle_cap
        self.startup_disable_accel_feedforward = startup_disable_accel_feedforward
        self.low_speed_accel_limit = low_speed_accel_limit
        self.low_speed_speed_threshold = low_speed_speed_threshold
        self.limiter_transition_enabled = bool(limiter_transition_enabled)
        self.limiter_transition_hold_frames = max(0, int(limiter_transition_hold_frames))
        self.limiter_transition_smoothing_alpha = float(
            np.clip(limiter_transition_smoothing_alpha, 0.0, 1.0)
        )
        self.limiter_transition_hysteresis = max(0.0, float(limiter_transition_hysteresis))
        # T-ACC-G2-TTC: ACC states in which the jerk cooldown must not scale the
        # command. Empty tuple = legacy behaviour (config kill-switch).
        self.acc_jerk_cooldown_bypass_states = tuple(
            str(x).strip() for x in (acc_jerk_cooldown_bypass_states or ())
        )
        # T-ACC-G2-APPROACH-AUTHORITY-UNMASKED (2026-11-04): which acceleration estimate the accel-tracking PID
        # compares `reference_accel` against. 'same_filter' = consecutive values of the speed_smoothing_alpha EMA
        # (a real difference quotient). 'cross_filter_legacy' = the 2026-02-10 formula, this frame's 0.3-EMA speed
        # minus LAST frame's 0.8-EMA (jerk-filter) speed: the difference of two differently lagged copies of the
        # same signal, equal to a·(lag_slow + 1 − lag_fast) ≈ 4.6·a. With kp 0.5 the loop pushed back +1.9 m/s²
        # against its own braking on the G2 approach and throttled toward a decelerating lead (delivered ≈ 45 %
        # of any reference). Code default = legacy (kill-switch); production YAML sets same_filter.
        self.accel_tracking_measured_accel_source = str(accel_tracking_measured_accel_source or "cross_filter_legacy").strip()
        self.last_accel_tracking_measured_mps2 = float('nan')
        # T-LONG-ARC-SPEED-SHORTFALL (2026-11-07): the OUTER speed loop. The planner (trajectory/speed_planner.py) integrates its
        # own virtual speed and never re-closes on the car (sync_speed_threshold 50 m/s, speed_error_gain 0.0), and the legacy
        # speed-error bias below — speed_error_gain_under 0.12 × accel_tracking_error_scale 0.35 = 0.042 m/s² per m/s — cannot
        # clear continuous_accel_deadband 0.05 until the error exceeds 1.2 m/s. With the accel-tracking PID holding a = 0 the
        # car parks wherever the entry braking ended (s_loop R40 arcs −0.1 m/s under the 5.60 profile, hairpin R13 −0.7).
        # closed_pi: a_speed = e_v / tau + ki·∫e_v (clamped), applied on planner-owned frames only — the cascade's outer loop.
        # Code default = legacy_bias (kill-switch, bit-exact today's path); production YAML sets closed_pi.
        self.speed_loop_mode = str(speed_loop_mode or "legacy_bias").strip()
        self.speed_loop_tau_s = max(1e-3, float(speed_loop_tau_s))
        self.speed_loop_ki = max(0.0, float(speed_loop_ki))
        self.speed_loop_integral_limit_mps2 = max(0.0, float(speed_loop_integral_limit_mps2))
        self.speed_loop_max_mps2 = max(0.0, float(speed_loop_max_mps2))
        self._speed_loop_integral = 0.0          # ∫ e_v dt, seconds·m/s
        self._speed_loop_clipped_last = False
        self.last_speed_loop_accel_mps2 = float('nan')
        # T-ACC-G2-APPROACH-AUTHORITY-UNMASKED (2026-11-04), second limiter: the measured-jerk cap scales the brake /
        # throttle by max_jerk / |measured jerk| where the measured jerk is a second difference of speed on the loop
        # clock (|jerk| p50 9 m/s³, p95 50+ in recordings vs max_jerk 0.7) — it fired on 42–45 % of frames and, with the
        # 0.05/frame brake rate limit, turned a 0.96 ↔ 0.18 chattering command into a 0.2–0.4 delivered brake on the G2
        # approach. Comfort is owned by the COMMAND-side jerk limiter (max_jerk_min/max, per-second). False retires the
        # measured cap (and the cooldown it armed); True = legacy (kill-switch). Production YAML sets false.
        self.measured_jerk_cap_enabled = bool(measured_jerk_cap_enabled)
        self.startup_elapsed = 0.0
        self.last_throttle = 0.0
        self.last_brake = 0.0
        self.last_throttle_before_limits = 0.0
        self.last_brake_before_limits = 0.0
        self.last_accel_feedforward = 0.0
        self.last_brake_feedforward = 0.0
        self.last_raw_speed = None
        self.last_filtered_speed = None
        self.last_accel = None
        self.last_jerk = None
        self.last_accel_capped = False
        self.last_jerk_capped = False
        self.last_accel_cmd = 0.0
        self.last_accel_cmd_raw = 0.0
        self.last_accel_cmd_smoothed = 0.0
        self.last_limiter_transition_active = False
        self.last_limiter_state_code = 0.0
        self.last_acc_idm_floor_active = 0
        self.last_acc_idm_floor_candidate_mps2 = float('nan')
        self._limiter_state_active = False
        self._limiter_state_hold_remaining = 0
        self.jerk_cooldown_remaining = 0
        self.longitudinal_mode = "coast"
        self.mode_time = self.mode_switch_min_time
        self.coast_hold_remaining = 0.0
        self.smoothed_desired_accel = 0.0
        self.pid_throttle = PIDController(
            kp=kp,
            ki=ki,
            kd=kd,
            integral_limit=0.8,  # Reduced to prevent windup
            output_limit=(0.0, 1.0)  # Throttle range
        )
        self.pid_brake = PIDController(
            kp=kp * 3.0,  # More aggressive braking
            ki=ki * 0.3,
            kd=kd * 3.0,
            integral_limit=1.0,
            output_limit=(0.0, 1.0)  # Brake range
        )
    
    def compute_control(
        self,
        current_speed: float,
        reference_velocity: Optional[float] = None,
        dt: Optional[float] = None,
        reference_accel: Optional[float] = None,
        current_curvature: Optional[float] = None,
        min_speed_floor: Optional[float] = None,
        grade_rad: float = 0.0,
        acc_state_code: str = "",
        emergency_relax_enabled: bool = False,
        emergency_decel_floor: float = -3.0,
        emergency_jerk_max: float = 4.0,
        idm_accel_mps2: Optional[float] = None,
        acc_idm_accel_floor_mode: str = 'off',
        acc_idm_accel_floor_states: Tuple[str, ...] = (),
        acc_idm_accel_floor_min_negative: float = 0.0,
        reference_accel_is_idm: bool = False,
    ) -> Tuple[float, float]:
        """
        Compute throttle and brake commands with speed smoothing and limiting.
        
        Args:
            current_speed: Current vehicle speed (m/s)
            reference_velocity: Desired velocity from trajectory (m/s)
        
        Returns:
            Tuple of (throttle, brake) commands (0.0 to 1.0)
        """
        if dt is None or dt <= 0.0:
            dt = self.default_dt

        if reference_velocity is None:
            reference_velocity = self.target_speed

        accel_feedforward = 0.0
        brake_feedforward = 0.0
        if reference_accel is not None:
            if reference_accel > 0.0 and self.max_accel > 0.0:
                accel_feedforward = min(reference_accel / self.max_accel, 1.0)
                accel_feedforward *= self.accel_feedforward_gain
            elif reference_accel < 0.0 and self.max_decel > 0.0:
                brake_feedforward = min(-reference_accel / self.max_decel, 1.0)
                brake_feedforward *= self.decel_feedforward_gain
        if self.continuous_accel_control:
            # Accel command already encodes reference_accel; avoid double-adding feedforward.
            accel_feedforward = 0.0
            brake_feedforward = 0.0
        
        # Enforce hard speed limit - check FIRST before any other logic
        if current_speed > self.max_speed:
            # Over speed limit - EMERGENCY BRAKING
            speed_excess = current_speed - self.max_speed
            # Very aggressive: minimum 0.8 brake, up to 1.0 for extreme speeds
            brake = min(1.0, 0.8 + (speed_excess / 5.0))
            throttle = 0.0
            self.pid_throttle.reset()
            # Update brake controller for smooth braking
            self.pid_brake.update(speed_excess, dt)
            self.last_speed = current_speed
            self.last_throttle = throttle
            self.last_brake = brake
            self.last_throttle_before_limits = throttle
            self.last_brake_before_limits = brake
            return throttle, brake
        
        # Also limit reference velocity to prevent requesting high speeds
        if reference_velocity > self.max_speed:
            reference_velocity = self.max_speed * 0.9  # Cap at 90% of max
        
        # Speed smoothing - filter rapid changes
        if getattr(self, 'seed_speed_filter_on_first_frame', False):
            self.last_speed = float(current_speed)          # a rolling start: the filter starts from the measurement, not from rest
            self.seed_speed_filter_on_first_frame = False
        alpha = self.speed_smoothing_alpha
        prev_smoothed_speed = self.last_speed
        smoothed_speed = alpha * self.last_speed + (1 - alpha) * current_speed
        self.last_speed = smoothed_speed
        
        # Compute speed error using smoothed speed
        speed_error = reference_velocity - smoothed_speed
        # Guard: never brake when actual speed is still below target.
        # Smoothing can temporarily report a negative error while we're still under-speed.
        raw_speed_error = reference_velocity - current_speed
        if raw_speed_error > 0.0 and speed_error < 0.0:
            speed_error = raw_speed_error

        measured_accel_for_pid = 0.0
        if self.accel_tracking_measured_accel_source == "same_filter":
            # One filter, its own previous value: a true difference quotient (lag 0.43 frame at alpha 0.3).
            if self.last_raw_speed is not None and dt > 0.0:
                measured_accel_for_pid = (smoothed_speed - prev_smoothed_speed) / dt
        elif self.last_filtered_speed is not None and dt > 0.0:
            # cross_filter_legacy — kept bit-exact for rollback; ≈ 4.6× the true acceleration (see __init__).
            measured_accel_for_pid = (smoothed_speed - self.last_filtered_speed) / dt
        self.last_accel_tracking_measured_mps2 = float(measured_accel_for_pid)
        
        # Determine desired acceleration: planner accel + OUTER speed loop → INNER accel-tracking PID (+ legacy speed bias).
        speed_error_effective = speed_error
        if abs(speed_error_effective) < self.speed_error_deadband:
            speed_error_effective = 0.0
        self.last_speed_loop_accel_mps2 = float('nan')
        a_speed = 0.0
        _closed_pi_active = (
            self.speed_loop_mode == "closed_pi"
            and reference_velocity is not None
            and not reference_accel_is_idm
        )
        if _closed_pi_active:
            # Outer speed loop (T-LONG-ARC-SPEED-SHORTFALL, 2026-11-07): PI on the RAW speed error on planner-owned frames.
            # Cascade: its output is added to the inner loop's REFERENCE (below), so the accel-tracking PID delivers the
            # correction instead of cancelling the acceleration it causes. The planner's jerk-limited ramp owns large
            # errors (its reference_accel is non-zero there): the integral is HELD at |e_v| > 1.0 and while the command sits
            # on the accel/decel clamp (anti-windup), and reset only at standstill and on IDM ownership (never inherited).
            e_v = float(speed_error)
            if current_speed < 0.3:
                self._speed_loop_integral = 0.0                 # standstill: nothing to hold
            elif abs(e_v) > 1.0:
                pass                                            # the planner's ramp owns it: HOLD the integral (s_loop re-enters
                                                                # an arc every ~10 s — a reset there never lets the drag term build)
            elif self.speed_loop_ki > 0.0 and not getattr(self, '_speed_loop_clipped_last', False):
                i_lim = self.speed_loop_integral_limit_mps2 / self.speed_loop_ki
                self._speed_loop_integral = float(_clip_scalar(self._speed_loop_integral + e_v * dt, -i_lim, i_lim))
            a_speed = e_v / self.speed_loop_tau_s + self.speed_loop_ki * self._speed_loop_integral
            a_speed = float(_clip_scalar(a_speed, -self.speed_loop_max_mps2, self.speed_loop_max_mps2))
            self.last_speed_loop_accel_mps2 = a_speed
        else:
            self._speed_loop_integral = 0.0
        reference_accel_eff = (reference_accel if reference_accel is not None else 0.0) + a_speed
        desired_accel = reference_accel_eff
        if self.speed_drag_gain > 0.0:
            desired_accel -= self.speed_drag_gain * float(current_speed)
        if (
            self.continuous_accel_control
            and self.accel_tracking_enabled
            and (reference_accel is not None or _closed_pi_active)
        ):
            accel_error = reference_accel_eff - measured_accel_for_pid
            desired_accel += self.accel_pid.update(accel_error, dt)
        else:
            self.accel_pid.reset()
        if not _closed_pi_active:
            # legacy_bias — the pre-2026-11-07 speed-error bias, bit-exact (0.12/0.08 × 0.35, below the 0.05 deadband).
            if self.accel_tracking_enabled and reference_accel is not None:
                speed_error_effective *= self.accel_tracking_error_scale
            if speed_error_effective > 0.0:
                desired_accel += self.speed_error_gain_under * speed_error_effective
            else:
                desired_accel += self.speed_error_gain_over * speed_error_effective
        if reference_velocity is not None and current_speed < reference_velocity - 0.5:
            # Prevent decel commands when we're clearly under target speed.
            desired_accel = max(desired_accel, 0.0)
        # Grade compensation feedforward (Step 3): add gravity offset.
        # Uphill (grade_rad>0) → gravity_accel>0 → more throttle needed.
        # Downhill (grade_rad<0) → gravity_accel<0 → more braking needed.
        gravity_accel = 9.81 * math.sin(grade_rad) * self.grade_ff_gain
        desired_accel += gravity_accel
        # Post-grade clamp with effective limits: expand authority by gravity load.
        # Grade-zero proof: gravity_accel=0 → effective limits = base limits.
        effective_max_accel = self.max_accel + abs(gravity_accel)
        effective_max_decel = self.max_decel + abs(gravity_accel)
        # ACC emergency-state relaxation (acc-idm-accel-plumbing.md Commit C).
        # Mirror scoring_registry.EMERGENCY_ACC_STATES — kept in sync by the
        # scoring-registry comfort-exemption path. When the ACC state machine is
        # in one of these states AND relaxation is enabled AND IDM is commanding
        # decel, widen the decel clamp and jerk ceiling so the controller can
        # actually deliver the IDM-requested -12 m/s² instead of capping at -3.
        _in_emergency_state = emergency_relax_enabled and str(acc_state_code).strip() in (
            "EMERGENCY_BRAKE", "TTC_ESTOP", "COLLAPSED_GAP_STOP"
        )
        # T-ACC-G2-TTC (2026-09-22): while IDM drives the command (ACC_ACTIVE /
        # CUTOUT) the measured-jerk cap re-arms the cooldown every frame of a
        # real stop and the ×jerk_cooldown_scale pin delivered ~6 % of IDM
        # demand on flat ground (the −0.43 floor in the 2026-04-20 H5 probe).
        # Same fix shape as the grade / emergency bypass below.
        _in_cooldown_bypass_state = (
            str(acc_state_code).strip() in self.acc_jerk_cooldown_bypass_states
        )
        if _in_emergency_state:
            effective_max_decel = max(effective_max_decel, abs(emergency_decel_floor))
        _pre_clip_desired_accel = desired_accel
        desired_accel = _clip_scalar(desired_accel, -effective_max_decel, effective_max_accel)
        # Anti-windup for the outer speed loop: do not integrate while the command sits on the accel/decel clamp.
        self._speed_loop_clipped_last = bool(
            _pre_clip_desired_accel is not None
            and abs(float(_pre_clip_desired_accel) - float(desired_accel)) > 1e-9
        )
        self._effective_max_accel = effective_max_accel
        self._effective_max_decel = effective_max_decel
        if self.accel_target_smoothing_alpha is not None:
            accel_alpha = _clip_scalar(self.accel_target_smoothing_alpha, 0.0, 1.0)
            self.smoothed_desired_accel = (
                accel_alpha * self.smoothed_desired_accel
                + (1.0 - accel_alpha) * desired_accel
            )
        else:
            self.smoothed_desired_accel = desired_accel

        if self.continuous_accel_control:
            accel_cmd = float(self.smoothed_desired_accel)
            if abs(accel_cmd) < self.continuous_accel_deadband:
                accel_cmd = 0.0

            if (
                self.low_speed_accel_limit > 0.0
                and current_speed < self.low_speed_speed_threshold
            ):
                accel_cmd = min(accel_cmd, self.low_speed_accel_limit)

            # Startup ramp: cap accel early to prevent initial spikes.
            startup_ramp_ratio = 1.0
            startup_cap_active = False
            if current_speed < self.startup_speed_threshold:
                self.startup_elapsed += dt
                startup_ramp_ratio = min(
                    1.0,
                    self.startup_elapsed / max(self.startup_ramp_seconds, 1e-3)
                )
                accel_cmd = min(accel_cmd, self.startup_accel_limit * startup_ramp_ratio)
                startup_cap_active = True
            else:
                self.startup_elapsed = 0.0

            if reference_velocity is not None:
                if raw_speed_error > 0.5:
                    accel_cmd = max(accel_cmd, 0.0)
                elif raw_speed_error < -0.5:
                    accel_cmd = min(accel_cmd, 0.0)

            if self.overspeed_accel_zero_threshold > 0.0:
                if raw_speed_error < -self.overspeed_accel_zero_threshold:
                    accel_cmd = min(accel_cmd, 0.0)

            if self.max_jerk > 0.0 and dt > 0.0:
                speed_error_mag = (
                    abs(float(reference_velocity) - float(current_speed))
                    if reference_velocity is not None
                    else 0.0
                )
                if self.jerk_error_max > self.jerk_error_min:
                    jerk_ratio = _clip_scalar(
                        (speed_error_mag - self.jerk_error_min)
                        / (self.jerk_error_max - self.jerk_error_min),
                        0.0,
                        1.0,
                    )
                else:
                    jerk_ratio = 1.0 if speed_error_mag > 0.0 else 0.0
                dynamic_max_jerk = self.max_jerk_min + jerk_ratio * (
                    self.max_jerk_max - self.max_jerk_min
                )
                # Grade-proportional jerk relaxation: allow faster accel response on grade.
                # Grade-zero proof: gravity_accel=0 → grade_jerk_bonus=0. No change.
                grade_jerk_bonus = abs(gravity_accel) * self.grade_jerk_relaxation_gain
                dynamic_max_jerk += grade_jerk_bonus
                # ACC emergency-state jerk ceiling widening.
                if _in_emergency_state:
                    dynamic_max_jerk = max(dynamic_max_jerk, emergency_jerk_max)
                accel_cmd = _clip_scalar(
                    accel_cmd,
                    self.last_accel_cmd - (dynamic_max_jerk * dt),
                    self.last_accel_cmd + (dynamic_max_jerk * dt),
                )
                # Bypass jerk cooldown when grade compensation is active OR we
                # are in an ACC emergency state. In both cases the jerk limiter
                # fires continuously due to legitimate sustained demand, which
                # permanently resets cooldown and starves authority (throttle
                # on grades; brake on emergency). Without this bypass the
                # per-frame *= jerk_cooldown_scale (0.4) pins accel_cmd near
                # the nominal floor and defeats Commit C's emergency widening.
                # Grade-zero + non-emergency proof: both guards false →
                # cooldown behaves exactly as before.
                if (
                    self.jerk_cooldown_remaining > 0
                    and abs(gravity_accel) < 0.1
                    and not _in_emergency_state
                    and not _in_cooldown_bypass_state
                ):
                    accel_cmd *= float(self.jerk_cooldown_scale)
                    self.jerk_cooldown_remaining -= 1
                self.last_accel_cmd = accel_cmd
            else:
                self.last_accel_cmd = accel_cmd

            if accel_cmd >= 0.0:
                throttle = (accel_cmd / self._effective_max_accel) if self._effective_max_accel > 0.0 else 0.0
                if self.throttle_curve_gamma != 1.0:
                    throttle = _clip_scalar(throttle, 0.0, 1.0)
                    throttle = throttle ** float(self.throttle_curve_gamma)
                if self.throttle_curve_min > 0.0:
                    throttle = max(throttle, self.throttle_curve_min)
                if (
                    accel_feedforward > 0.0
                    and not (startup_cap_active and self.startup_disable_accel_feedforward)
                ):
                    throttle = _clip_scalar(throttle + accel_feedforward, 0.0, 1.0)
                if not startup_cap_active:
                    if raw_speed_error > 0.2 and current_speed < reference_velocity:
                        throttle = max(throttle, self.min_throttle_when_accel)
                    if (
                        raw_speed_error > 0.2
                        and current_speed < self.min_throttle_hold_speed
                    ):
                        throttle = max(throttle, self.min_throttle_hold)
                if (
                    current_curvature is not None
                    and abs(current_curvature) <= self.straight_curvature_threshold
                ):
                    throttle = min(throttle, self.straight_throttle_cap)
                if startup_cap_active and self.max_accel > 0.0:
                    throttle_cap = (self.startup_accel_limit * startup_ramp_ratio) / self.max_accel
                    throttle = min(throttle, throttle_cap)
                if startup_cap_active and self.startup_throttle_cap > 0.0:
                    throttle = min(throttle, self.startup_throttle_cap)
                brake = 0.0
                self.longitudinal_mode = "accel" if throttle > 0.0 else "coast"
            else:
                throttle = 0.0
                brake = (abs(accel_cmd) / self._effective_max_decel) if self._effective_max_decel > 0.0 else 0.0
                if brake_feedforward > 0.0:
                    brake = _clip_scalar(brake + brake_feedforward, 0.0, 1.0)
                self.longitudinal_mode = "brake" if brake > 0.0 else "coast"

            self.pid_throttle.reset()
            self.pid_brake.reset()

            measured_accel = measured_accel_for_pid
        else:
            # Mode selection with hysteresis + dwell to prevent oscillation.
            if reference_accel is not None and self.accel_tracking_enabled:
                # Overspeed must be able to force brake mode even when accel tracking is enabled.
                if raw_speed_error < self.speed_error_brake_threshold:
                    desired_mode = "brake"
                elif self.smoothed_desired_accel > self.accel_mode_threshold:
                    desired_mode = "accel"
                elif self.smoothed_desired_accel < -self.decel_mode_threshold:
                    desired_mode = "brake"
                else:
                    desired_mode = "coast"
            else:
                if raw_speed_error > self.speed_error_accel_threshold and self.smoothed_desired_accel > self.accel_mode_threshold:
                    desired_mode = "accel"
                elif raw_speed_error < self.speed_error_brake_threshold and self.smoothed_desired_accel < -self.decel_mode_threshold:
                    desired_mode = "brake"
                else:
                    desired_mode = "coast"

            if self.coast_hold_remaining > 0.0 and desired_mode == "accel":
                desired_mode = "coast"
            if self.coast_hold_remaining > 0.0:
                desired_mode = "coast"

            if desired_mode != self.longitudinal_mode and self.mode_time < self.mode_switch_min_time:
                desired_mode = self.longitudinal_mode

            if desired_mode != self.longitudinal_mode:
                self.longitudinal_mode = desired_mode
                self.mode_time = 0.0
                if desired_mode == "coast":
                    self.coast_hold_remaining = self.coast_hold_seconds
                if desired_mode == "accel":
                    self.pid_brake.reset()
                elif desired_mode == "brake":
                    self.pid_throttle.reset()
                else:
                    self.pid_throttle.reset()
                    self.pid_brake.reset()
            else:
                self.mode_time += dt
            if self.coast_hold_remaining > 0.0:
                self.coast_hold_remaining = max(0.0, self.coast_hold_remaining - dt)

            measured_accel = 0.0
            if self.last_filtered_speed is not None and dt > 0.0:
                measured_accel = (smoothed_speed - self.last_filtered_speed) / dt

            if self.longitudinal_mode == "accel":
                if self.accel_tracking_enabled:
                    accel_error = self.smoothed_desired_accel - measured_accel
                    base_throttle = self.pid_throttle.update(accel_error, dt)
                else:
                    base_throttle = self.pid_throttle.update(speed_error, dt)
                if raw_speed_error > 0.2 and current_speed < reference_velocity:
                    base_throttle = max(base_throttle, self.min_throttle_when_accel)
                if (
                    raw_speed_error > 0.2
                    and current_speed < self.min_throttle_hold_speed
                ):
                    base_throttle = max(base_throttle, self.min_throttle_hold)
                
                # FIXED: Add initial throttle limiting when starting from rest
                # CRITICAL FIX: Limit throttle to prevent unrealistic acceleration
                # Real cars accelerate at 2-4 m/s², not 500+ m/s²!
                # Prevents aggressive acceleration from 0 m/s (throttle would be 1.0 instantly)
                if smoothed_speed < 2.0:  # Very slow or at rest (increased from 1.0 to 2.0)
                    # Limit initial throttle to prevent aggressive acceleration
                    # Ramp up from 0.2 to full throttle as speed increases (reduced from 0.3)
                    initial_throttle_limit = 0.2 + (smoothed_speed / 2.0) * 0.8  # 0.2 to 1.0 over 0-2 m/s
                    base_throttle = min(base_throttle, initial_throttle_limit)
                
                # ADDITIONAL FIX: Cap maximum throttle to prevent extreme acceleration
                # Even at higher speeds, limit throttle to prevent overspeed
                # This helps prevent the car from accelerating too quickly
                max_throttle_limit = 0.8  # Never exceed 80% throttle (prevents extreme acceleration)
                base_throttle = min(base_throttle, max_throttle_limit)
                
                # Progressive throttle limiting as we approach max speed
                # This prevents overshoot and reduces need for emergency braking
                if smoothed_speed > self.max_speed * 0.80:
                    # Very close to max - aggressive reduction
                    throttle = base_throttle * 0.2
                elif smoothed_speed > self.max_speed * 0.75:
                    # Close to max - moderate reduction
                    throttle = base_throttle * 0.4
                elif smoothed_speed > self.max_speed * 0.65:
                    # Approaching max - light reduction
                    throttle = base_throttle * 0.6
                else:
                    # Normal operation - full throttle
                    throttle = base_throttle
                if accel_feedforward > 0.0:
                    throttle = _clip_scalar(throttle + accel_feedforward, 0.0, 1.0)
                if (
                    current_curvature is not None
                    and abs(current_curvature) <= self.straight_curvature_threshold
                ):
                    throttle = min(throttle, self.straight_throttle_cap)
                brake = 0.0
            elif self.longitudinal_mode == "brake":
                throttle = 0.0
                if self.accel_tracking_enabled:
                    accel_error = self.smoothed_desired_accel - measured_accel
                    brake = self.pid_brake.update(-accel_error, dt)
                else:
                    brake = self.pid_brake.update(-speed_error, dt)
                if brake_feedforward > 0.0:
                    brake = _clip_scalar(brake + brake_feedforward, 0.0, 1.0)
            else:  # Coast/hold: avoid braking and only allow light throttle correction
                throttle = 0.0
                if speed_error > 0.0:
                    throttle = min(self.coast_throttle_max, speed_error * self.coast_throttle_kp)
                brake = 0.0

        accel_capped = False
        jerk_capped = False
        if self.last_raw_speed is not None and dt > 0.0:
            if self.last_filtered_speed is None:
                filtered_speed = current_speed
            else:
                alpha = _clip_scalar(self.speed_for_jerk_alpha, 0.0, 1.0)
                filtered_speed = (alpha * self.last_filtered_speed) + ((1.0 - alpha) * current_speed)
            measured_accel = (filtered_speed - self.last_filtered_speed) / dt if self.last_filtered_speed is not None else 0.0
            if measured_accel > 0.0 and self.max_accel > 0.0 and measured_accel > self.max_accel:
                if throttle > 0.0:
                    scale = min(1.0, self.max_accel / measured_accel)
                    throttle *= scale
                    accel_capped = True
            elif measured_accel < 0.0 and self.max_decel > 0.0 and abs(measured_accel) > self.max_decel:
                if brake > 0.0:
                    scale = min(1.0, self.max_decel / abs(measured_accel))
                    brake *= scale
                    accel_capped = True

            if self.last_accel is not None and self.max_jerk > 0.0:
                measured_jerk = (measured_accel - self.last_accel) / dt
                if self.measured_jerk_cap_enabled and measured_jerk > 0.0 and measured_jerk > self.max_jerk:
                    if throttle > 0.0:
                        scale = min(1.0, self.max_jerk / measured_jerk)
                        throttle *= scale
                        jerk_capped = True
                elif self.measured_jerk_cap_enabled and measured_jerk < 0.0 and abs(measured_jerk) > self.max_jerk:
                    if brake > 0.0:
                        scale = min(1.0, self.max_jerk / abs(measured_jerk))
                        brake *= scale
                        jerk_capped = True
                self.last_jerk = measured_jerk
            self.last_accel = measured_accel
            self.last_filtered_speed = filtered_speed
        elif self.last_filtered_speed is None:
            # Initialize filtered speed for next step.
            self.last_filtered_speed = current_speed

        self.last_raw_speed = current_speed
        self.last_accel_feedforward = accel_feedforward
        self.last_brake_feedforward = brake_feedforward
        self.last_accel_capped = accel_capped
        self.last_jerk_capped = jerk_capped

        if self.last_jerk_capped and self.jerk_cooldown_frames > 0:
            self.jerk_cooldown_remaining = self.jerk_cooldown_frames

        if self.max_jerk > 0.0 and dt > 0.0 and not self.continuous_accel_control:
            speed_error = abs(float(reference_velocity) - float(current_speed)) if reference_velocity is not None else 0.0
            if self.jerk_error_max > self.jerk_error_min:
                jerk_ratio = _clip_scalar(
                    (speed_error - self.jerk_error_min) / (self.jerk_error_max - self.jerk_error_min),
                    0.0,
                    1.0,
                )
            else:
                jerk_ratio = 1.0 if speed_error > 0.0 else 0.0
            dynamic_max_jerk = self.max_jerk_min + jerk_ratio * (self.max_jerk_max - self.max_jerk_min)
            accel_cmd = (throttle * self.max_accel) - (brake * self.max_decel)
            accel_cmd_limited = _clip_scalar(
                accel_cmd,
                self.last_accel_cmd - (dynamic_max_jerk * dt),
                self.last_accel_cmd + (dynamic_max_jerk * dt),
            )
            if (
                self.jerk_cooldown_remaining > 0
                and abs(gravity_accel) < 0.1
                and not _in_cooldown_bypass_state
            ):
                accel_cmd_limited *= float(self.jerk_cooldown_scale)
                self.jerk_cooldown_remaining -= 1
            if accel_cmd_limited >= 0.0:
                throttle = min(1.0, accel_cmd_limited / self.max_accel) if self.max_accel > 0.0 else 0.0
                brake = 0.0
            else:
                throttle = 0.0
                brake = min(1.0, abs(accel_cmd_limited) / self.max_decel) if self.max_decel > 0.0 else 0.0
            self.last_accel_cmd = accel_cmd_limited
        elif not self.continuous_accel_control:
            self.last_accel_cmd = (throttle * self.max_accel) - (brake * self.max_decel)
        
        if (
            reference_velocity is not None
            and self.overspeed_brake_max > 0.0
            and raw_speed_error < -self.overspeed_brake_threshold
        ):
            overspeed = abs(raw_speed_error) - self.overspeed_brake_threshold
            brake_target = self.overspeed_brake_min + (self.overspeed_brake_gain * overspeed)
            brake_target = _clip_scalar(
                brake_target,
                self.overspeed_brake_min,
                self.overspeed_brake_max
            )
            brake = max(brake, float(brake_target))
            throttle = 0.0

        accel_cmd_raw = (throttle * self.max_accel) - (brake * self.max_decel)

        # --- IDM-as-accel-floor (greedy-swimming-naur.md, Phase 0.5 verified 2026-04-22)
        # Min-gate: during ACC_ACTIVE/CUTOUT (pre-emergency), if IDM demands harder
        # brake than the speed-P-loop is producing, clip accel_cmd_raw down to IDM.
        # Only reduces authority (smell-7 safe — no term removed). Complements B1
        # post-limiter bypass which handles EMERGENCY_BRAKE/TTC_ESTOP.
        _floor_mode = str(acc_idm_accel_floor_mode or 'off').lower()
        _floor_active = False
        _floor_candidate = float('nan')
        if _floor_mode != 'off' and idm_accel_mps2 is not None:
            _gate_states = tuple(acc_idm_accel_floor_states or ())
            _in_gate = str(acc_state_code).strip() in _gate_states
            _idm_active = float(idm_accel_mps2) < float(acc_idm_accel_floor_min_negative)
            if _in_gate and _idm_active:
                _floor_candidate = float(idm_accel_mps2)
                if _floor_candidate < accel_cmd_raw:
                    _floor_active = True
                    if _floor_mode == 'active':
                        accel_cmd_raw = _floor_candidate
                        # Back-propagate to throttle/brake using the same formula
                        # as line above: accel = throttle*max_accel - brake*max_decel.
                        # _floor_candidate < 0 here, so throttle→0, brake solves for it.
                        throttle = 0.0
                        brake = min(1.0, max(0.0, -_floor_candidate / self.max_decel)) if self.max_decel > 0.0 else 0.0

        accel_cmd_smoothed = accel_cmd_raw
        limiter_transition_active = False
        limiter_state_code = 1.0 if (accel_capped or jerk_capped) else 0.0
        if self.limiter_transition_enabled:
            prev_state_active = bool(self._limiter_state_active)
            limiter_signal = bool(accel_capped or jerk_capped)
            if limiter_signal:
                self._limiter_state_active = True
                self._limiter_state_hold_remaining = self.limiter_transition_hold_frames
            elif self._limiter_state_hold_remaining > 0:
                self._limiter_state_hold_remaining -= 1
                self._limiter_state_active = True
            else:
                self._limiter_state_active = False

            if self._limiter_state_active:
                alpha = self.limiter_transition_smoothing_alpha
                accel_cmd_smoothed = (
                    alpha * self.last_accel_cmd_smoothed
                    + (1.0 - alpha) * accel_cmd_raw
                )
                if abs(accel_cmd_smoothed - accel_cmd_raw) <= self.limiter_transition_hysteresis:
                    accel_cmd_smoothed = accel_cmd_raw
            limiter_transition_active = bool(self._limiter_state_active != prev_state_active)
            if self._limiter_state_active and limiter_transition_active:
                limiter_state_code = 2.0
            elif self._limiter_state_active:
                limiter_state_code = 1.0
            else:
                limiter_state_code = 0.0

            if accel_cmd_smoothed >= 0.0:
                throttle = min(1.0, accel_cmd_smoothed / self.max_accel) if self.max_accel > 0.0 else 0.0
                brake = 0.0
            else:
                throttle = 0.0
                brake = min(1.0, abs(accel_cmd_smoothed) / self.max_decel) if self.max_decel > 0.0 else 0.0

        self.last_accel_cmd_raw = float(accel_cmd_raw)
        self.last_accel_cmd_smoothed = float(accel_cmd_smoothed)
        self.last_limiter_transition_active = bool(limiter_transition_active)
        self.last_limiter_state_code = float(limiter_state_code)
        self.last_acc_idm_floor_active = 1 if _floor_active else 0
        self.last_acc_idm_floor_candidate_mps2 = float(_floor_candidate)

        self.last_throttle_before_limits = throttle
        self.last_brake_before_limits = brake

        if self.throttle_smoothing_alpha is not None:
            alpha = _clip_scalar(self.throttle_smoothing_alpha, 0.0, 1.0)
            throttle = (alpha * throttle) + ((1.0 - alpha) * self.last_throttle)
        if self.throttle_rate_limit > 0.0:
            throttle = _clip_scalar(
                throttle,
                self.last_throttle - self.throttle_rate_limit,
                self.last_throttle + self.throttle_rate_limit
            )
        if self.brake_rate_limit > 0.0:
            brake = _clip_scalar(
                brake,
                self.last_brake - self.brake_rate_limit,
                self.last_brake + self.brake_rate_limit
            )
        if (
            self.longitudinal_mode == "accel"
            and raw_speed_error > 0.2
            and current_speed < self.min_throttle_hold_speed
        ):
            throttle = max(throttle, self.min_throttle_hold)
        if (
            self.longitudinal_mode == "accel"
            and min_speed_floor is not None
            and current_speed < float(min_speed_floor)
            and raw_speed_error > 0.0
        ):
            throttle = max(throttle, self.min_throttle_hold)
            if (
                current_curvature is not None
                and abs(current_curvature) <= self.straight_curvature_threshold
            ):
                throttle = min(throttle, self.straight_throttle_cap)

        if (
            self.low_speed_speed_threshold > 0.0
            and current_speed < self.low_speed_speed_threshold
            and throttle > 0.0
        ):
            # Avoid brake+throttle overlap at low speed.
            # If controller intentionally computed brake (before limits), the throttle
            # is a smoothing/rate-limit artifact — zero throttle, keep brake.
            # Otherwise zero brake for launch smoothness (original behavior).
            if self.last_brake_before_limits > 0.0:
                throttle = 0.0
            else:
                brake = 0.0
        if throttle > 0.0 and brake > 0.0:
            # Enforce mutual exclusivity to prevent oscillation spikes.
            if raw_speed_error >= 0.0:
                brake = 0.0
            else:
                throttle = 0.0

        self.standstill_hold_active = False
        if getattr(self, 'standstill_hold_enabled', False):
            _hold_v = float(getattr(self, 'standstill_hold_speed_mps', 0.3))
            _stopped = (reference_velocity is not None and float(reference_velocity) <= _hold_v and current_speed <= _hold_v)
            if _stopped or bool(getattr(self, 'rolling_back', False)):
                throttle = 0.0                                   # the plan wants to stay stopped, or the car is rolling backwards: brake, never coast
                brake = max(brake, float(getattr(self, 'standstill_hold_brake', 0.2)))
                self.standstill_hold_active = True

        self.last_throttle = throttle
        self.last_brake = brake

        return throttle, brake
    
    def reset(self):
        """Reset controllers."""
        self.pid_throttle.reset()
        self.pid_brake.reset()
        self.last_throttle = 0.0
        self.last_brake = 0.0
        self.last_throttle_before_limits = 0.0
        self.last_brake_before_limits = 0.0
        self.last_accel_cmd_raw = 0.0
        self.last_accel_cmd_smoothed = 0.0
        self.last_limiter_transition_active = False
        self.last_limiter_state_code = 0.0
        self.last_acc_idm_floor_active = 0
        self.last_acc_idm_floor_candidate_mps2 = float('nan')
        self.last_accel_tracking_measured_mps2 = float('nan')
        self._speed_loop_integral = 0.0
        self._speed_loop_clipped_last = False
        self.last_speed_loop_accel_mps2 = float('nan')
        self._limiter_state_active = False
        self._limiter_state_hold_remaining = 0
        self.longitudinal_mode = "coast"
        self.mode_time = self.mode_switch_min_time
        self.coast_hold_remaining = 0.0
        self.smoothed_desired_accel = 0.0


class VehicleController:
    """
    Combined vehicle controller (lateral + longitudinal).
    """
    
    def __init__(self, lateral_kp: float = 0.3, lateral_ki: float = 0.0, lateral_kd: float = 0.1,
                 longitudinal_kp: float = 0.3, longitudinal_ki: float = 0.05, longitudinal_kd: float = 0.02,
                 lookahead_distance: float = 10.0, target_speed: float = 8.0, max_speed: float = 10.0, max_steering: float = 0.5,
                 lateral_deadband: float = 0.02, lateral_heading_weight: float = 0.5, lateral_lateral_weight: float = 0.5,
                 lateral_error_clip: Optional[float] = None, lateral_integral_limit: float = 0.3,
                 throttle_rate_limit: float = 0.08, brake_rate_limit: float = 0.15,
                 throttle_smoothing_alpha: float = 0.6, speed_smoothing_alpha: float = 0.7,
                 min_throttle_when_accel: float = 0.0,
                 longitudinal_default_dt: float = 1.0 / 30.0,
                 longitudinal_max_accel: float = 2.5,
                 longitudinal_max_decel: float = 3.0,
                 longitudinal_max_jerk: float = 2.0,
                 longitudinal_accel_feedforward_gain: float = 1.0,
                 longitudinal_decel_feedforward_gain: float = 1.0,
                 longitudinal_speed_for_jerk_alpha: float = 0.7,
                 longitudinal_jerk_error_min: float = 0.5,
                 longitudinal_jerk_error_max: float = 3.0,
                 longitudinal_max_jerk_min: float = 1.5,
                 longitudinal_max_jerk_max: float = 6.0,
                 longitudinal_jerk_cooldown_frames: int = 0,
                 longitudinal_jerk_cooldown_scale: float = 0.6,
                 longitudinal_grade_ff_gain: float = 1.0,
                 longitudinal_standstill_hold_enabled: bool = False,
                 longitudinal_standstill_hold_speed_mps: float = 0.3,
                 longitudinal_standstill_hold_brake: float = 0.2,
                 longitudinal_grade_jerk_relaxation_gain: float = 2.0,
                 longitudinal_min_throttle_hold: float = 0.12,
                 longitudinal_min_throttle_hold_speed: float = 4.0,
                 longitudinal_speed_error_to_accel_gain: float = 0.5,
                 longitudinal_speed_error_deadband: float = 0.0,
                 longitudinal_speed_error_gain_under: Optional[float] = None,
                 longitudinal_speed_error_gain_over: Optional[float] = None,
                 longitudinal_overspeed_accel_zero_threshold: float = 0.0,
                 longitudinal_overspeed_brake_threshold: float = 0.3,
                 longitudinal_overspeed_brake_min: float = 0.02,
                 longitudinal_overspeed_brake_max: float = 0.2,
                 longitudinal_overspeed_brake_gain: float = 0.2,
                 longitudinal_accel_mode_threshold: float = 0.2,
                 longitudinal_decel_mode_threshold: float = 0.2,
                 longitudinal_speed_error_accel_threshold: float = 0.2,
                 longitudinal_speed_error_brake_threshold: float = -0.2,
                 longitudinal_mode_switch_min_time: float = 0.4,
                 longitudinal_coast_hold_seconds: float = 0.5,
                 longitudinal_coast_throttle_kp: float = 0.1,
                 longitudinal_coast_throttle_max: float = 0.12,
                 longitudinal_straight_throttle_cap: float = 0.45,
                 longitudinal_straight_curvature_threshold: float = 0.003,
                 longitudinal_accel_tracking_enabled: bool = True,
                 longitudinal_accel_tracking_error_scale: float = 1.0,
                 longitudinal_accel_pid_kp: float = 0.4,
                 longitudinal_accel_pid_ki: float = 0.05,
                 longitudinal_accel_pid_kd: float = 0.02,
                 longitudinal_throttle_curve_gamma: float = 1.0,
                 longitudinal_throttle_curve_min: float = 0.0,
                 longitudinal_speed_drag_gain: float = 0.0,
                 longitudinal_accel_target_smoothing_alpha: float = 0.6,
                 longitudinal_continuous_accel_control: bool = False,
                 longitudinal_continuous_accel_deadband: float = 0.05,
                 longitudinal_startup_ramp_seconds: float = 2.5,
                 longitudinal_startup_accel_limit: float = 1.2,
                 longitudinal_startup_speed_threshold: float = 2.0,
                 longitudinal_startup_throttle_cap: float = 0.0,
                 longitudinal_startup_disable_accel_feedforward: bool = True,
                 longitudinal_low_speed_accel_limit: float = 0.0,
                 longitudinal_low_speed_speed_threshold: float = 0.0,
                 longitudinal_limiter_transition_enabled: bool = False,
                 longitudinal_limiter_transition_hold_frames: int = 3,
                 longitudinal_limiter_transition_smoothing_alpha: float = 0.25,
                 longitudinal_limiter_transition_hysteresis: float = 0.05,
                 longitudinal_acc_jerk_cooldown_bypass_states: Tuple[str, ...] = (),
                 longitudinal_accel_tracking_measured_accel_source: str = "cross_filter_legacy",
                 longitudinal_measured_jerk_cap_enabled: bool = True,
                 longitudinal_speed_loop_mode: str = "legacy_bias",
                 longitudinal_speed_loop_tau_s: float = 1.5,
                 longitudinal_speed_loop_ki: float = 0.05,
                 longitudinal_speed_loop_integral_limit_mps2: float = 0.3,
                 longitudinal_speed_loop_max_mps2: float = 0.6,
                 steering_smoothing_alpha: float = 0.7,
                 base_error_smoothing_alpha: float = 0.7,
                 heading_error_smoothing_alpha: float = 0.45,
                 grade_steering_damping_gain: float = 5.0,
                 straight_window_frames: int = 60,
                 straight_oscillation_high: float = 0.20,
                 straight_oscillation_low: float = 0.05,
                 curve_feedforward_gain: float = 1.0, curve_feedforward_threshold: float = 0.02,
                 curve_feedforward_gain_min: float = 1.0, curve_feedforward_gain_max: float = 1.0,
                 curve_feedforward_curvature_min: float = 0.005, curve_feedforward_curvature_max: float = 0.03,
                 curve_feedforward_curvature_clamp: float = 0.03,
                 curve_feedforward_bins: Optional[list] = None,
                 curvature_scale_factor: float = 1.0,  # Scale curvature for feedforward (to match GT)
                 curvature_scale_threshold: float = 0.0005,  # Only scale when curvature > this (avoid noise on straights)
                 curvature_smoothing_alpha: float = 0.7,
                 curvature_transition_threshold: float = 0.01,
                 curvature_transition_alpha: float = 0.3,
                 straight_curvature_threshold: float = 0.01,
                 curve_upcoming_enter_threshold: float = 0.012,
                 curve_upcoming_exit_threshold: float = 0.009,
                 curve_upcoming_on_frames: int = 2,
                 curve_upcoming_off_frames: int = 2,
                 curve_phase_use_distance_track: bool = False,
                 curve_phase_track_name: Optional[str] = None,
                 curve_phase_use_preview_curvature: bool = True,
                 curve_phase_preview_enter_threshold: Optional[float] = None,
                 curve_phase_preview_exit_threshold: Optional[float] = None,
                 curve_phase_preview_on_frames: int = 1,
                 curve_phase_preview_off_frames: int = 2,
                 curve_at_car_distance_min_m: float = 0.0,
                 curve_intent_single_owner_mode: bool = True,
                 curve_intent_commit_watchdog_frames: int = 45,
                 curve_intent_commit_watchdog_exit_curvature: Optional[float] = None,
                 curve_intent_startup_ignore_frames: int = 0,
                 curve_intent_arm_preview_min: float = 0.0,
                 curve_intent_arm_rise_min: float = 0.0,
                 curve_intent_arm_distance_time_headway_s: float = 999.0,
                 curve_intent_arm_distance_min_m: float = 0.0,
                 curve_intent_arm_distance_max_m: float = 1000000.0,
                 curve_intent_rearm_exit_hysteresis: float = 0.0,
                 curve_intent_rearm_min_frames: int = 0,
                 curve_intent_max_commit_frames: int = 0,
                 curve_intent_force_straight_hold_frames: int = 0,
                 road_curve_enter_threshold: Optional[float] = None,
                 road_curve_exit_threshold: Optional[float] = None,
                 road_straight_hold_invalid_frames: int = 6,
                 steering_rate_curvature_min: float = 0.005,
                 steering_rate_curvature_max: float = 0.03,
                 steering_rate_scale_min: float = 0.5,
                 steering_rate_limit_transition_enabled: bool = False,
                 steering_rate_limit_transition_alpha: float = 0.25,
                 steering_rate_limit_transition_hysteresis: float = 0.005,
                 curve_rate_floor_moderate_error: float = 0.20,
                 curve_rate_floor_large_error: float = 0.24,
                 straight_sign_flip_error_threshold: float = 0.02,
                 straight_sign_flip_rate: float = 0.2,
                 straight_sign_flip_frames: int = 6,
                 steering_jerk_limit: float = 0.0,
                 steering_jerk_curve_scale_max: float = 1.0,
                 steering_jerk_curve_min: float = 0.003,
                 steering_jerk_curve_max: float = 0.015,
                 curve_entry_assist_enabled: bool = False,
                 curve_entry_assist_error_min: float = 0.30,
                 curve_entry_assist_heading_error_min: float = 0.10,
                 curve_entry_assist_curvature_min: float = 0.010,
                 curve_entry_assist_rate_boost: float = 1.15,
                 curve_entry_assist_jerk_boost: float = 1.10,
                 curve_entry_assist_max_frames: int = 18,
                 curve_entry_assist_watchdog_rate_delta_max: float = 0.22,
                 curve_entry_assist_rearm_frames: int = 20,
                 curve_entry_schedule_enabled: bool = False,
                 curve_entry_schedule_frames: int = 18,
                 curve_entry_schedule_min_rate: float = 0.22,
                 curve_entry_schedule_min_jerk: float = 0.14,
                 curve_entry_schedule_min_hold_frames: int = 12,
                 curve_entry_schedule_min_curve_progress_ratio: float = 0.20,
                 curve_entry_schedule_fallback_only_when_dynamic: bool = False,
                 curve_entry_schedule_fallback_deficit_frames: int = 6,
                 curve_entry_schedule_fallback_rate_deficit_min: float = 0.03,
                 curve_entry_schedule_fallback_rearm_cooldown_frames: int = 18,
                 curve_entry_schedule_handoff_transfer_ratio: float = 0.65,
                 curve_entry_schedule_handoff_error_fall: float = 0.03,
                 dynamic_curve_authority_enabled: bool = True,
                 dynamic_curve_rate_deficit_deadband: float = 0.01,
                 dynamic_curve_rate_boost_gain: float = 1.0,
                 dynamic_curve_rate_boost_max: float = 0.30,
                 dynamic_curve_jerk_boost_gain: float = 4.0,
                 dynamic_curve_jerk_boost_max_factor: float = 3.5,
                 dynamic_curve_hard_clip_boost_gain: float = 1.0,
                 dynamic_curve_hard_clip_boost_max: float = 0.12,
                 dynamic_curve_entry_governor_enabled: bool = True,
                 dynamic_curve_entry_governor_gain: float = 1.2,
                 dynamic_curve_entry_governor_max_scale: float = 1.8,
                 dynamic_curve_entry_governor_stale_floor_scale: float = 1.15,
                 dynamic_curve_entry_governor_exclusive_mode: bool = True,
                 dynamic_curve_entry_governor_anticipatory_enabled: bool = True,
                 dynamic_curve_entry_governor_upcoming_phase_weight: float = 0.55,
                 dynamic_curve_authority_precurve_enabled: bool = True,
                 dynamic_curve_authority_precurve_scale: float = 0.8,
                 dynamic_curve_single_owner_mode: bool = False,
                 dynamic_curve_single_owner_min_rate: float = 0.22,
                 dynamic_curve_single_owner_min_jerk: float = 0.6,
                 dynamic_curve_comfort_lat_accel_comfort_max_g: float = 0.18,
                 dynamic_curve_comfort_lat_accel_peak_max_g: float = 0.25,
                 dynamic_curve_comfort_lat_jerk_comfort_max_gps: float = 0.30,
                 dynamic_curve_lat_jerk_smoothing_alpha: float = 0.25,
                 dynamic_curve_lat_jerk_soft_start_ratio: float = 0.60,
                 dynamic_curve_lat_jerk_soft_floor_scale: float = 0.35,
                 dynamic_curve_speed_low_mps: float = 4.0,
                 dynamic_curve_speed_high_mps: float = 10.0,
                 dynamic_curve_speed_boost_max_scale: float = 1.4,
                 turn_feasibility_governor_enabled: bool = True,
                 turn_feasibility_curvature_min: float = 0.002,
                 turn_feasibility_guardband_g: float = 0.015,
                 turn_feasibility_use_peak_bound: bool = True,
                 curve_unwind_policy_enabled: bool = False,
                 curve_unwind_frames: int = 12,
                 curve_unwind_rate_scale_start: float = 1.0,
                 curve_unwind_rate_scale_end: float = 0.8,
                 curve_unwind_jerk_scale_start: float = 1.0,
                 curve_unwind_jerk_scale_end: float = 0.7,
                 curve_unwind_integral_decay: float = 0.85,
                 curve_commit_mode_enabled: bool = False,
                 curve_commit_mode_max_frames: int = 20,
                 curve_commit_mode_min_rate: float = 0.22,
                 curve_commit_mode_min_jerk: float = 0.14,
                 curve_commit_mode_transfer_ratio_target: float = 0.72,
                 curve_commit_mode_error_fall: float = 0.03,
                 curve_commit_mode_exit_consecutive_frames: int = 4,
                 curve_commit_mode_retrigger_on_dynamic_deficit: bool = True,
                 curve_commit_mode_dynamic_deficit_frames: int = 8,
                 curve_commit_mode_dynamic_deficit_min: float = 0.03,
                 curve_commit_mode_retrigger_cooldown_frames: int = 12,
                 speed_gain_min_speed: float = 4.0,
                 speed_gain_max_speed: float = 10.0,
                 speed_gain_min: float = 1.0,
                 speed_gain_max: float = 1.2,
                 speed_gain_curvature_min: float = 0.002,
                 speed_gain_curvature_max: float = 0.015,
                 control_mode: str = "pid",
                 stanley_k=None,   # None → resolved from full_config['control']['lateral'] (2026-10-15)
                 stanley_soft_speed=None,   # None → resolved from full_config['control']['lateral'] (2026-10-15)
                 stanley_heading_weight=None,   # None → resolved from full_config['control']['lateral'] (2026-10-15)
                 stanley_curvature_ff_enabled=None,   # None → resolved from full_config['control']['lateral'] (2026-10-15)
                 stanley_wheelbase_m=None,   # None → resolved from full_config['control']['lateral'] (2026-10-15)
                 stanley_ff_slew_rate_rad=None,   # None → resolved from full_config['control']['lateral'] (2026-10-15)
                 stanley_cross_track_source_aware=None,   # None → resolved from full_config['control']['lateral'] (2026-10-15)
                 stanley_output_units=None,   # None → resolved from full_config['control']['lateral'] (2026-10-15)
                 stanley_heading_source=None,   # None → resolved from full_config['control']['lateral'] (2026-10-15)
                 stanley_ff_plant_gain=None,   # None → resolved from full_config['control']['lateral'] (2026-10-15)
                 stanley_ff_preview_tau_s=None,   # None → resolved from full_config['control']['lateral'] (2026-10-15)
                 stanley_ff_curvature_source=None,   # None → resolved from full_config['control']['lateral'] (2026-10-15)
                 stanley_max_steer_source=None,   # None → resolved from full_config['control']['lateral'] (2026-10-17)
                 pp_feedback_gain: float = 0.15,
                 pp_min_lookahead: float = 0.5,
                 pp_speed_norm_enabled: bool = False,
                 pp_speed_norm_reference_mps: float = 12.0,
                 pp_speed_norm_min_scale: float = 0.70,
                 pp_map_ff_enabled: bool = False,
                 pp_map_ff_gain: float = 1.0,
                 pp_map_ff_wheelbase_m: float = 2.5,
                 pp_map_ff_curvature_min: float = 0.005,
                 pp_map_ff_curvature_max_clip: float = 0.08,
                 pp_map_ff_phase_gate_enabled: bool = False,
                 pp_map_ff_plant_model_enabled: bool = False,
                 pp_map_ff_understeer_gradient_s2_per_m: float = 0.012,
                 pp_map_ff_max_steer_low_speed_rad: float = 0.5236,
                 pp_map_ff_max_steer_high_speed_rad: float = 0.2793,
                 pp_map_ff_max_steer_full_speed_mps: float = 12.0,
                 pp_map_ff_entry_boost: float = 1.0,
                 pp_map_ff_entry_boost_kappa_ref: float = 0.025,
                 pp_map_ff_entry_boost_kappa_max: float = 0.045,
                 pp_recovery_term_enabled: bool = False,
                 pp_recovery_term_shadow_mode: bool = True,
                 pp_recovery_e_lat_lo_m: float = 1.0,
                 pp_recovery_e_lat_hi_m: float = 2.0,
                 pp_recovery_term_beta: float = 0.5,
                 pp_recovery_term_lpf_tau_s: float = 0.20,
                 pp_recovery_signal_use_at_car: bool = True,
                 pp_ref_jump_clamp: float = 0.5,
                 pp_stale_decay: float = 0.98,
                 pp_max_steering_rate: float = 0.4,
                 pp_max_steering_jerk: float = 30.0,
                 pp_steering_profile_enabled: bool = False,
                 pp_steering_max_rate_per_s: float = 5.2,
                 pp_steering_max_jerk_per_s2: float = 40.0,
                 pp_steering_taper_gain: float = 3.0,
                 pp_steering_reversal_taper_factor: float = 0.7,
                 pp_steering_reversal_curvature_min: float = 0.003,
                 pp_steering_jerk_lateral_budget: float = 6.0,
                 pp_curve_local_lookahead_floor_enabled: bool = False,
                 pp_curve_local_lookahead_floor_speed_table: Optional[list] = None,
                 pp_curve_local_shorten_slew_m_per_frame: float = 0.0,
                 pp_curve_local_floor_state_min: str = "ENTRY",
                 pp_curve_local_floor_formula_enabled: bool = False,
                 pp_curve_local_floor_target_error_m: float = 0.04,
                 pp_curve_local_floor_speed_time_constant_s: float = 0.4,
                 pp_curve_local_floor_absolute_min_m: float = 2.0,
                 pp_curve_local_floor_curvature_clamp: float = 0.001,
                 pp_curve_local_floor_k_reduction_factor: float = 0.0,
                 pp_curve_local_floor_k_severity_kappa_min: float = 0.003,
                 pp_curve_local_floor_k_severity_kappa_max: float = 0.015,
                 feedback_gain_min: float = 1.0,
                 feedback_gain_max: float = 1.2,
                 feedback_gain_curvature_min: float = 0.002,
                 feedback_gain_curvature_max: float = 0.015,
                 curvature_stale_hold_seconds: float = 0.30,
                 curvature_stale_hold_min_abs: float = 0.0005,
                 full_config: dict = None,
                 **lateral_extra_kwargs):
        """
        Initialize vehicle controller.

        lateral_extra_kwargs: Any additional kwargs are forwarded to
        LateralController, preventing wrapper forwarding gaps when new
        params are added to LateralController but not explicitly listed
        in VehicleController's constructor.
        """
        # Set error_clip default if not provided
        if lateral_error_clip is None:
            import numpy as np
            lateral_error_clip = np.pi / 4
        
        # Stanley law keys: explicit kwargs win (the orchestrator passes them); otherwise read the lateral config so a
        # VehicleController(full_config=...) built by tests/harness/replay runs the SAME law as production. Before
        # 2026-10-15 these silently fell back to constructor defaults on that path (wrapper forwarding gap, Smell 6).
        _lat_cfg_init = ((full_config or {}).get('control', {}) or {}).get('lateral', {}) or {}
        _stanley_defaults = {'stanley_k': 1.0, 'stanley_soft_speed': 2.0, 'stanley_heading_weight': 1.0,
                             'stanley_curvature_ff_enabled': False, 'stanley_wheelbase_m': 2.7,
                             'stanley_ff_slew_rate_rad': 0.05, 'stanley_cross_track_source_aware': False,
                             'stanley_output_units': 'normalized_legacy', 'stanley_heading_source': 'pp_heading_to_ref', 'stanley_ff_plant_gain': 1.0, 'stanley_ff_preview_tau_s': 0.0, 'stanley_ff_curvature_source': 'reference_point', 'stanley_max_steer_source': 'unity_state'}
        if stanley_k is None: stanley_k = _lat_cfg_init.get('stanley_k', _stanley_defaults['stanley_k'])
        if stanley_soft_speed is None: stanley_soft_speed = _lat_cfg_init.get('stanley_soft_speed', _stanley_defaults['stanley_soft_speed'])
        if stanley_heading_weight is None: stanley_heading_weight = _lat_cfg_init.get('stanley_heading_weight', _stanley_defaults['stanley_heading_weight'])
        if stanley_curvature_ff_enabled is None: stanley_curvature_ff_enabled = _lat_cfg_init.get('stanley_curvature_ff_enabled', _stanley_defaults['stanley_curvature_ff_enabled'])
        if stanley_wheelbase_m is None: stanley_wheelbase_m = _lat_cfg_init.get('stanley_wheelbase_m', _stanley_defaults['stanley_wheelbase_m'])
        if stanley_ff_slew_rate_rad is None: stanley_ff_slew_rate_rad = _lat_cfg_init.get('stanley_ff_slew_rate_rad', _stanley_defaults['stanley_ff_slew_rate_rad'])
        if stanley_cross_track_source_aware is None: stanley_cross_track_source_aware = _lat_cfg_init.get('stanley_cross_track_source_aware', _stanley_defaults['stanley_cross_track_source_aware'])
        if stanley_output_units is None: stanley_output_units = _lat_cfg_init.get('stanley_output_units', _stanley_defaults['stanley_output_units'])
        if stanley_heading_source is None: stanley_heading_source = _lat_cfg_init.get('stanley_heading_source', _stanley_defaults['stanley_heading_source'])
        if stanley_ff_plant_gain is None: stanley_ff_plant_gain = _lat_cfg_init.get('stanley_ff_plant_gain', _stanley_defaults['stanley_ff_plant_gain'])
        if stanley_ff_preview_tau_s is None: stanley_ff_preview_tau_s = _lat_cfg_init.get('stanley_ff_preview_tau_s', _stanley_defaults['stanley_ff_preview_tau_s'])
        if stanley_ff_curvature_source is None: stanley_ff_curvature_source = _lat_cfg_init.get('stanley_ff_curvature_source', _stanley_defaults['stanley_ff_curvature_source'])
        if stanley_max_steer_source is None: stanley_max_steer_source = _lat_cfg_init.get('stanley_max_steer_source', _stanley_defaults['stanley_max_steer_source'])
        self.lateral_controller = LateralController(
            kp=lateral_kp,
            ki=lateral_ki,
            kd=lateral_kd,
            lookahead_distance=lookahead_distance,
            max_steering=max_steering,
            deadband=lateral_deadband,
            heading_weight=lateral_heading_weight,
            lateral_weight=lateral_lateral_weight,
            error_clip=lateral_error_clip,
            integral_limit=lateral_integral_limit,
            steering_smoothing_alpha=steering_smoothing_alpha,
            base_error_smoothing_alpha=base_error_smoothing_alpha,
            heading_error_smoothing_alpha=heading_error_smoothing_alpha,
            straight_window_frames=straight_window_frames,
            straight_oscillation_high=straight_oscillation_high,
            straight_oscillation_low=straight_oscillation_low,
            curve_feedforward_gain=curve_feedforward_gain,
            curve_feedforward_threshold=curve_feedforward_threshold,
            curve_feedforward_gain_min=curve_feedforward_gain_min,
            curve_feedforward_gain_max=curve_feedforward_gain_max,
            curve_feedforward_curvature_min=curve_feedforward_curvature_min,
            curve_feedforward_curvature_max=curve_feedforward_curvature_max,
            curve_feedforward_curvature_clamp=curve_feedforward_curvature_clamp,
            curve_feedforward_bins=curve_feedforward_bins,
            curvature_scale_factor=curvature_scale_factor,
            curvature_scale_threshold=curvature_scale_threshold,
            curvature_smoothing_alpha=curvature_smoothing_alpha,
            curvature_transition_threshold=curvature_transition_threshold,
            curvature_transition_alpha=curvature_transition_alpha,
            straight_curvature_threshold=straight_curvature_threshold,
            curve_upcoming_enter_threshold=curve_upcoming_enter_threshold,
            curve_upcoming_exit_threshold=curve_upcoming_exit_threshold,
            curve_upcoming_on_frames=curve_upcoming_on_frames,
            curve_upcoming_off_frames=curve_upcoming_off_frames,
            curve_phase_use_distance_track=curve_phase_use_distance_track,
            curve_phase_track_name=curve_phase_track_name,
            curve_phase_use_preview_curvature=curve_phase_use_preview_curvature,
            curve_phase_preview_enter_threshold=curve_phase_preview_enter_threshold,
            curve_phase_preview_exit_threshold=curve_phase_preview_exit_threshold,
            curve_phase_preview_on_frames=curve_phase_preview_on_frames,
            curve_phase_preview_off_frames=curve_phase_preview_off_frames,
            curve_at_car_distance_min_m=curve_at_car_distance_min_m,
            curve_intent_single_owner_mode=curve_intent_single_owner_mode,
            curve_intent_commit_watchdog_frames=curve_intent_commit_watchdog_frames,
            curve_intent_commit_watchdog_exit_curvature=(
                curve_intent_commit_watchdog_exit_curvature
            ),
            curve_intent_startup_ignore_frames=curve_intent_startup_ignore_frames,
            curve_intent_arm_preview_min=curve_intent_arm_preview_min,
            curve_intent_arm_rise_min=curve_intent_arm_rise_min,
            curve_intent_arm_distance_time_headway_s=(
                curve_intent_arm_distance_time_headway_s
            ),
            curve_intent_arm_distance_min_m=curve_intent_arm_distance_min_m,
            curve_intent_arm_distance_max_m=curve_intent_arm_distance_max_m,
            curve_intent_rearm_exit_hysteresis=curve_intent_rearm_exit_hysteresis,
            curve_intent_rearm_min_frames=curve_intent_rearm_min_frames,
            curve_intent_max_commit_frames=curve_intent_max_commit_frames,
            curve_intent_force_straight_hold_frames=(
                curve_intent_force_straight_hold_frames
            ),
            road_curve_enter_threshold=road_curve_enter_threshold,
            road_curve_exit_threshold=road_curve_exit_threshold,
            road_straight_hold_invalid_frames=road_straight_hold_invalid_frames,
            steering_rate_curvature_min=steering_rate_curvature_min,
            steering_rate_curvature_max=steering_rate_curvature_max,
            steering_rate_scale_min=steering_rate_scale_min,
            steering_rate_limit_transition_enabled=steering_rate_limit_transition_enabled,
            steering_rate_limit_transition_alpha=steering_rate_limit_transition_alpha,
            steering_rate_limit_transition_hysteresis=steering_rate_limit_transition_hysteresis,
            curve_rate_floor_moderate_error=curve_rate_floor_moderate_error,
            curve_rate_floor_large_error=curve_rate_floor_large_error,
            straight_sign_flip_error_threshold=straight_sign_flip_error_threshold,
            straight_sign_flip_rate=straight_sign_flip_rate,
            straight_sign_flip_frames=straight_sign_flip_frames,
            steering_jerk_limit=steering_jerk_limit,
            steering_jerk_curve_scale_max=steering_jerk_curve_scale_max,
            steering_jerk_curve_min=steering_jerk_curve_min,
            steering_jerk_curve_max=steering_jerk_curve_max,
            curve_entry_assist_enabled=curve_entry_assist_enabled,
            curve_entry_assist_error_min=curve_entry_assist_error_min,
            curve_entry_assist_heading_error_min=curve_entry_assist_heading_error_min,
            curve_entry_assist_curvature_min=curve_entry_assist_curvature_min,
            curve_entry_assist_rate_boost=curve_entry_assist_rate_boost,
            curve_entry_assist_jerk_boost=curve_entry_assist_jerk_boost,
            curve_entry_assist_max_frames=curve_entry_assist_max_frames,
            curve_entry_assist_watchdog_rate_delta_max=curve_entry_assist_watchdog_rate_delta_max,
            curve_entry_assist_rearm_frames=curve_entry_assist_rearm_frames,
            curve_entry_schedule_enabled=curve_entry_schedule_enabled,
            curve_entry_schedule_frames=curve_entry_schedule_frames,
            curve_entry_schedule_min_rate=curve_entry_schedule_min_rate,
            curve_entry_schedule_min_jerk=curve_entry_schedule_min_jerk,
            curve_entry_schedule_min_hold_frames=curve_entry_schedule_min_hold_frames,
            curve_entry_schedule_min_curve_progress_ratio=(
                curve_entry_schedule_min_curve_progress_ratio
            ),
            curve_entry_schedule_fallback_only_when_dynamic=(
                curve_entry_schedule_fallback_only_when_dynamic
            ),
            curve_entry_schedule_fallback_deficit_frames=(
                curve_entry_schedule_fallback_deficit_frames
            ),
            curve_entry_schedule_fallback_rate_deficit_min=(
                curve_entry_schedule_fallback_rate_deficit_min
            ),
            curve_entry_schedule_fallback_rearm_cooldown_frames=(
                curve_entry_schedule_fallback_rearm_cooldown_frames
            ),
            curve_entry_schedule_handoff_transfer_ratio=curve_entry_schedule_handoff_transfer_ratio,
            curve_entry_schedule_handoff_error_fall=curve_entry_schedule_handoff_error_fall,
            dynamic_curve_authority_enabled=dynamic_curve_authority_enabled,
            dynamic_curve_rate_deficit_deadband=dynamic_curve_rate_deficit_deadband,
            dynamic_curve_rate_boost_gain=dynamic_curve_rate_boost_gain,
            dynamic_curve_rate_boost_max=dynamic_curve_rate_boost_max,
            dynamic_curve_jerk_boost_gain=dynamic_curve_jerk_boost_gain,
            dynamic_curve_jerk_boost_max_factor=dynamic_curve_jerk_boost_max_factor,
            dynamic_curve_hard_clip_boost_gain=dynamic_curve_hard_clip_boost_gain,
            dynamic_curve_hard_clip_boost_max=dynamic_curve_hard_clip_boost_max,
            dynamic_curve_entry_governor_enabled=dynamic_curve_entry_governor_enabled,
            dynamic_curve_entry_governor_gain=dynamic_curve_entry_governor_gain,
            dynamic_curve_entry_governor_max_scale=dynamic_curve_entry_governor_max_scale,
            dynamic_curve_entry_governor_stale_floor_scale=(
                dynamic_curve_entry_governor_stale_floor_scale
            ),
            dynamic_curve_entry_governor_exclusive_mode=(
                dynamic_curve_entry_governor_exclusive_mode
            ),
            dynamic_curve_entry_governor_upcoming_phase_weight=(
                dynamic_curve_entry_governor_upcoming_phase_weight
            ),
            dynamic_curve_entry_governor_anticipatory_enabled=(
                dynamic_curve_entry_governor_anticipatory_enabled
            ),
            dynamic_curve_authority_precurve_enabled=(
                dynamic_curve_authority_precurve_enabled
            ),
            dynamic_curve_authority_precurve_scale=dynamic_curve_authority_precurve_scale,
            dynamic_curve_single_owner_mode=dynamic_curve_single_owner_mode,
            dynamic_curve_single_owner_min_rate=dynamic_curve_single_owner_min_rate,
            dynamic_curve_single_owner_min_jerk=dynamic_curve_single_owner_min_jerk,
            dynamic_curve_comfort_lat_accel_comfort_max_g=(
                dynamic_curve_comfort_lat_accel_comfort_max_g
            ),
            dynamic_curve_comfort_lat_accel_peak_max_g=(
                dynamic_curve_comfort_lat_accel_peak_max_g
            ),
            dynamic_curve_comfort_lat_jerk_comfort_max_gps=(
                dynamic_curve_comfort_lat_jerk_comfort_max_gps
            ),
            dynamic_curve_lat_jerk_smoothing_alpha=dynamic_curve_lat_jerk_smoothing_alpha,
            dynamic_curve_lat_jerk_soft_start_ratio=dynamic_curve_lat_jerk_soft_start_ratio,
            dynamic_curve_lat_jerk_soft_floor_scale=dynamic_curve_lat_jerk_soft_floor_scale,
            dynamic_curve_speed_low_mps=dynamic_curve_speed_low_mps,
            dynamic_curve_speed_high_mps=dynamic_curve_speed_high_mps,
            dynamic_curve_speed_boost_max_scale=dynamic_curve_speed_boost_max_scale,
            turn_feasibility_governor_enabled=turn_feasibility_governor_enabled,
            turn_feasibility_curvature_min=turn_feasibility_curvature_min,
            turn_feasibility_guardband_g=turn_feasibility_guardband_g,
            turn_feasibility_use_peak_bound=turn_feasibility_use_peak_bound,
            curve_unwind_policy_enabled=curve_unwind_policy_enabled,
            curve_unwind_frames=curve_unwind_frames,
            curve_unwind_rate_scale_start=curve_unwind_rate_scale_start,
            curve_unwind_rate_scale_end=curve_unwind_rate_scale_end,
            curve_unwind_jerk_scale_start=curve_unwind_jerk_scale_start,
            curve_unwind_jerk_scale_end=curve_unwind_jerk_scale_end,
            curve_unwind_integral_decay=curve_unwind_integral_decay,
            curve_commit_mode_enabled=curve_commit_mode_enabled,
            curve_commit_mode_max_frames=curve_commit_mode_max_frames,
            curve_commit_mode_min_rate=curve_commit_mode_min_rate,
            curve_commit_mode_min_jerk=curve_commit_mode_min_jerk,
            curve_commit_mode_transfer_ratio_target=curve_commit_mode_transfer_ratio_target,
            curve_commit_mode_error_fall=curve_commit_mode_error_fall,
            curve_commit_mode_exit_consecutive_frames=curve_commit_mode_exit_consecutive_frames,
            curve_commit_mode_retrigger_on_dynamic_deficit=(
                curve_commit_mode_retrigger_on_dynamic_deficit
            ),
            curve_commit_mode_dynamic_deficit_frames=(
                curve_commit_mode_dynamic_deficit_frames
            ),
            curve_commit_mode_dynamic_deficit_min=(
                curve_commit_mode_dynamic_deficit_min
            ),
            curve_commit_mode_retrigger_cooldown_frames=(
                curve_commit_mode_retrigger_cooldown_frames
            ),
            speed_gain_min_speed=speed_gain_min_speed,
            speed_gain_max_speed=speed_gain_max_speed,
            speed_gain_min=speed_gain_min,
            speed_gain_max=speed_gain_max,
            speed_gain_curvature_min=speed_gain_curvature_min,
            speed_gain_curvature_max=speed_gain_curvature_max,
            control_mode=control_mode,
            stanley_k=stanley_k,
            stanley_soft_speed=stanley_soft_speed,
            stanley_heading_weight=stanley_heading_weight,
            stanley_curvature_ff_enabled=stanley_curvature_ff_enabled,
            stanley_wheelbase_m=stanley_wheelbase_m,
            stanley_ff_slew_rate_rad=stanley_ff_slew_rate_rad,
            stanley_cross_track_source_aware=stanley_cross_track_source_aware,
            stanley_output_units=stanley_output_units,
            stanley_heading_source=stanley_heading_source,
            stanley_ff_plant_gain=stanley_ff_plant_gain,
            stanley_ff_preview_tau_s=stanley_ff_preview_tau_s,
            stanley_ff_curvature_source=stanley_ff_curvature_source,
            stanley_max_steer_source=stanley_max_steer_source,
            pp_feedback_gain=pp_feedback_gain,
            pp_min_lookahead=pp_min_lookahead,
            pp_speed_norm_enabled=pp_speed_norm_enabled,
            pp_speed_norm_reference_mps=pp_speed_norm_reference_mps,
            pp_speed_norm_min_scale=pp_speed_norm_min_scale,
            pp_map_ff_enabled=pp_map_ff_enabled,
            pp_map_ff_gain=pp_map_ff_gain,
            pp_map_ff_wheelbase_m=pp_map_ff_wheelbase_m,
            pp_map_ff_curvature_min=pp_map_ff_curvature_min,
            pp_map_ff_curvature_max_clip=pp_map_ff_curvature_max_clip,
            pp_map_ff_phase_gate_enabled=pp_map_ff_phase_gate_enabled,
            pp_map_ff_plant_model_enabled=pp_map_ff_plant_model_enabled,
            pp_map_ff_understeer_gradient_s2_per_m=pp_map_ff_understeer_gradient_s2_per_m,
            pp_map_ff_max_steer_low_speed_rad=pp_map_ff_max_steer_low_speed_rad,
            pp_map_ff_max_steer_high_speed_rad=pp_map_ff_max_steer_high_speed_rad,
            pp_map_ff_max_steer_full_speed_mps=pp_map_ff_max_steer_full_speed_mps,
            pp_map_ff_entry_boost=pp_map_ff_entry_boost,
            pp_map_ff_entry_boost_kappa_ref=pp_map_ff_entry_boost_kappa_ref,
            pp_map_ff_entry_boost_kappa_max=pp_map_ff_entry_boost_kappa_max,
            pp_recovery_term_enabled=pp_recovery_term_enabled,
            pp_recovery_term_shadow_mode=pp_recovery_term_shadow_mode,
            pp_recovery_e_lat_lo_m=pp_recovery_e_lat_lo_m,
            pp_recovery_e_lat_hi_m=pp_recovery_e_lat_hi_m,
            pp_recovery_term_beta=pp_recovery_term_beta,
            pp_recovery_term_lpf_tau_s=pp_recovery_term_lpf_tau_s,
            pp_recovery_signal_use_at_car=pp_recovery_signal_use_at_car,
            pp_ref_jump_clamp=pp_ref_jump_clamp,
            pp_stale_decay=pp_stale_decay,
            pp_max_steering_rate=pp_max_steering_rate,
            pp_max_steering_jerk=pp_max_steering_jerk,
            pp_curve_local_lookahead_floor_enabled=pp_curve_local_lookahead_floor_enabled,
            pp_curve_local_lookahead_floor_speed_table=pp_curve_local_lookahead_floor_speed_table,
            pp_curve_local_shorten_slew_m_per_frame=pp_curve_local_shorten_slew_m_per_frame,
            pp_curve_local_floor_state_min=pp_curve_local_floor_state_min,
            pp_curve_local_floor_formula_enabled=pp_curve_local_floor_formula_enabled,
            pp_curve_local_floor_target_error_m=pp_curve_local_floor_target_error_m,
            pp_curve_local_floor_speed_time_constant_s=pp_curve_local_floor_speed_time_constant_s,
            pp_curve_local_floor_absolute_min_m=pp_curve_local_floor_absolute_min_m,
            pp_curve_local_floor_curvature_clamp=pp_curve_local_floor_curvature_clamp,
            pp_curve_local_floor_k_reduction_factor=pp_curve_local_floor_k_reduction_factor,
            pp_curve_local_floor_k_severity_kappa_min=pp_curve_local_floor_k_severity_kappa_min,
            pp_curve_local_floor_k_severity_kappa_max=pp_curve_local_floor_k_severity_kappa_max,
            pp_steering_profile_enabled=pp_steering_profile_enabled,
            pp_steering_max_rate_per_s=pp_steering_max_rate_per_s,
            pp_steering_max_jerk_per_s2=pp_steering_max_jerk_per_s2,
            pp_steering_taper_gain=pp_steering_taper_gain,
            pp_steering_reversal_taper_factor=pp_steering_reversal_taper_factor,
            pp_steering_reversal_curvature_min=pp_steering_reversal_curvature_min,
            pp_steering_jerk_lateral_budget=pp_steering_jerk_lateral_budget,
            feedback_gain_min=feedback_gain_min,
            feedback_gain_max=feedback_gain_max,
            feedback_gain_curvature_min=feedback_gain_curvature_min,
            feedback_gain_curvature_max=feedback_gain_curvature_max,
            curvature_stale_hold_seconds=curvature_stale_hold_seconds,
            curvature_stale_hold_min_abs=curvature_stale_hold_min_abs,
            grade_steering_damping_gain=grade_steering_damping_gain,
            **lateral_extra_kwargs,
        )
        self.longitudinal_controller = LongitudinalController(
            kp=longitudinal_kp,
            ki=longitudinal_ki,
            kd=longitudinal_kd,
            target_speed=target_speed,
            max_speed=max_speed,
            throttle_rate_limit=throttle_rate_limit,
            brake_rate_limit=brake_rate_limit,
            throttle_smoothing_alpha=throttle_smoothing_alpha,
            speed_smoothing_alpha=speed_smoothing_alpha,
            min_throttle_when_accel=min_throttle_when_accel,
            default_dt=longitudinal_default_dt,
            max_accel=longitudinal_max_accel,
            max_decel=longitudinal_max_decel,
            max_jerk=longitudinal_max_jerk,
            accel_feedforward_gain=longitudinal_accel_feedforward_gain,
            decel_feedforward_gain=longitudinal_decel_feedforward_gain,
            speed_for_jerk_alpha=longitudinal_speed_for_jerk_alpha,
            jerk_error_min=longitudinal_jerk_error_min,
            jerk_error_max=longitudinal_jerk_error_max,
            max_jerk_min=longitudinal_max_jerk_min,
            max_jerk_max=longitudinal_max_jerk_max,
            jerk_cooldown_frames=longitudinal_jerk_cooldown_frames,
            jerk_cooldown_scale=longitudinal_jerk_cooldown_scale,
            grade_ff_gain=longitudinal_grade_ff_gain,
            standstill_hold_enabled=longitudinal_standstill_hold_enabled,
            standstill_hold_speed_mps=longitudinal_standstill_hold_speed_mps,
            standstill_hold_brake=longitudinal_standstill_hold_brake,
            grade_jerk_relaxation_gain=longitudinal_grade_jerk_relaxation_gain,
            min_throttle_hold=longitudinal_min_throttle_hold,
            min_throttle_hold_speed=longitudinal_min_throttle_hold_speed,
            speed_error_to_accel_gain=longitudinal_speed_error_to_accel_gain,
            speed_error_deadband=longitudinal_speed_error_deadband,
            speed_error_gain_under=longitudinal_speed_error_gain_under,
            speed_error_gain_over=longitudinal_speed_error_gain_over,
            overspeed_accel_zero_threshold=longitudinal_overspeed_accel_zero_threshold,
            overspeed_brake_threshold=longitudinal_overspeed_brake_threshold,
            overspeed_brake_min=longitudinal_overspeed_brake_min,
            overspeed_brake_max=longitudinal_overspeed_brake_max,
            overspeed_brake_gain=longitudinal_overspeed_brake_gain,
            accel_mode_threshold=longitudinal_accel_mode_threshold,
            decel_mode_threshold=longitudinal_decel_mode_threshold,
            speed_error_accel_threshold=longitudinal_speed_error_accel_threshold,
            speed_error_brake_threshold=longitudinal_speed_error_brake_threshold,
            mode_switch_min_time=longitudinal_mode_switch_min_time,
            coast_hold_seconds=longitudinal_coast_hold_seconds,
            coast_throttle_kp=longitudinal_coast_throttle_kp,
            coast_throttle_max=longitudinal_coast_throttle_max,
            straight_throttle_cap=longitudinal_straight_throttle_cap,
            straight_curvature_threshold=longitudinal_straight_curvature_threshold,
            accel_tracking_enabled=longitudinal_accel_tracking_enabled,
            accel_tracking_error_scale=longitudinal_accel_tracking_error_scale,
            accel_pid_kp=longitudinal_accel_pid_kp,
            accel_pid_ki=longitudinal_accel_pid_ki,
            accel_pid_kd=longitudinal_accel_pid_kd,
            throttle_curve_gamma=longitudinal_throttle_curve_gamma,
            throttle_curve_min=longitudinal_throttle_curve_min,
            speed_drag_gain=longitudinal_speed_drag_gain,
            accel_target_smoothing_alpha=longitudinal_accel_target_smoothing_alpha,
            continuous_accel_control=longitudinal_continuous_accel_control,
            continuous_accel_deadband=longitudinal_continuous_accel_deadband,
            startup_ramp_seconds=longitudinal_startup_ramp_seconds,
            startup_accel_limit=longitudinal_startup_accel_limit,
            startup_speed_threshold=longitudinal_startup_speed_threshold,
            startup_throttle_cap=longitudinal_startup_throttle_cap,
            startup_disable_accel_feedforward=longitudinal_startup_disable_accel_feedforward,
            low_speed_accel_limit=longitudinal_low_speed_accel_limit,
            low_speed_speed_threshold=longitudinal_low_speed_speed_threshold,
            limiter_transition_enabled=longitudinal_limiter_transition_enabled,
            limiter_transition_hold_frames=longitudinal_limiter_transition_hold_frames,
            limiter_transition_smoothing_alpha=longitudinal_limiter_transition_smoothing_alpha,
            limiter_transition_hysteresis=longitudinal_limiter_transition_hysteresis,
            acc_jerk_cooldown_bypass_states=longitudinal_acc_jerk_cooldown_bypass_states,
            accel_tracking_measured_accel_source=longitudinal_accel_tracking_measured_accel_source,
            measured_jerk_cap_enabled=longitudinal_measured_jerk_cap_enabled,
            speed_loop_mode=longitudinal_speed_loop_mode,
            speed_loop_tau_s=longitudinal_speed_loop_tau_s,
            speed_loop_ki=longitudinal_speed_loop_ki,
            speed_loop_integral_limit_mps2=longitudinal_speed_loop_integral_limit_mps2,
            speed_loop_max_mps2=longitudinal_speed_loop_max_mps2,
        )

        # --- Regime selector + MPC (wired here, OFF by default via enabled=False) ---
        import logging as _logging
        self._full_config = full_config or {}
        self._regime_config = RegimeConfig.from_config(self._full_config)
        self._regime_selector = RegimeSelector(self._regime_config)

        self._mpc_controller = None
        if self._regime_config.enabled:
            try:
                self._mpc_controller = MPCController(self._full_config)
            except Exception as _e:
                _logging.getLogger(__name__).error(
                    "MPC init failed: %s — falling back to PP only", _e
                )

        # NMPC controller (Step 5): activated when nmpc_enabled=true in config.
        # Only instantiated when LMPC is also available — NMPC requires LMPC as fallback.
        self._nmpc_controller = None
        _nmpc_cfg = self._full_config.get('trajectory', {}).get('nmpc', {})
        if _nmpc_cfg.get('nmpc_enabled', False) and self._mpc_controller is not None:
            try:
                self._nmpc_controller = NMPCController(self._full_config)
            except Exception as _e:
                _logging.getLogger(__name__).error(
                    "NMPC init failed: %s — NONLINEAR_MPC regime will fall back to LMPC", _e
                )

        self._last_steering_norm = 0.0
        self._last_mpc_steering = 0.0  # for MPC-aware rate limiter (2.8.3)
        self._last_regime_steering = 0.0  # for regime transition blend (2.9.1)
        # 2026-11-11 (T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE): which partner the regime crossfade blended from this frame.
        self._blend_partner_source = 'none'  # 'stanley_law' | 'previous_cmd' | 'pp_pipeline' | 'none' — recorded per frame
        # Universal output jerk limiter — applied after ALL controllers (PP, MPC, NMPC)
        self._output_jerk_last_rate = 0.0
        _lat_cfg = self._full_config.get('control', {}).get('lateral', {})
        self._output_max_steering_jerk = float(_lat_cfg.get('output_max_steering_jerk', 0.0))
        _mpc_cfg = self._full_config.get('trajectory', {}).get('mpc', {})
        _delay_frames = int(_mpc_cfg.get('mpc_delay_frames', 2))
        self._steering_ring_buffer = [0.0] * _delay_frames  # delay buffer for 2.8.4

    def compute_control(
        self,
        current_state: dict,
        reference_point: dict,
        return_metadata: bool = False,
        dt: Optional[float] = None,
        reference_accel: Optional[float] = None,
        using_stale_perception: bool = False,
        grade_rad: float = 0.0,
        acc_state_code: str = "",
        reference_accel_is_idm: bool = False,
    ) -> dict:
        """
        Compute control commands.
        
        Args:
            current_state: Current vehicle state (heading, speed, position)
            reference_point: Reference point from trajectory
            return_metadata: If True, include PID internal state and errors
        
        Returns:
            Control commands (steering, throttle, brake)
            If return_metadata=True, also includes: steering_before_limits, 
            lateral_error, heading_error, total_error, pid_integral, pid_derivative
        """
        # Store grade for lateral damping (Phase 5 — grade-proportional steering damping).
        self.lateral_controller._current_grade_rad = grade_rad
        # Lateral control — always get full metadata so MPC can read lateral/heading error
        _need_metadata = return_metadata or (self._mpc_controller is not None)
        steering_result = self.lateral_controller.compute_steering(
            current_state.get('heading', 0.0),
            reference_point,
            current_state.get('position'),
            current_state.get('speed', 0.0),
            road_center_reference_t=current_state.get('road_center_reference_t'),
            dt=dt,
            return_metadata=_need_metadata,
            using_stale_perception=using_stale_perception
        )

        if _need_metadata:
            assert isinstance(steering_result, dict)
            steering = steering_result['steering']
            lateral_metadata = steering_result
        else:
            steering = steering_result
            lateral_metadata = {}

        # --- Regime dispatch ---
        # Report fallback to regime selector: True when the active MPC/NMPC controller
        # has failed and is holding last-good steering (signals regime to stay put).
        mpc_fallback = (
            self._mpc_controller._fallback_active
            if self._mpc_controller is not None else False
        )
        if self._nmpc_controller is not None and self._nmpc_controller._fallback_active:
            mpc_fallback = True
        # Fallback recovery: after spending N frames in PP due to fallback,
        # reset both MPC controllers so they get another chance. The warmup
        # system relaxes constraints for the first few frames.
        if mpc_fallback and self._mpc_controller is not None:
            self._mpc_controller._fallback_frames += 1
            _recovery_frames = self._mpc_controller.params.fallback_recovery_frames
            if self._mpc_controller._fallback_frames >= _recovery_frames:
                self._mpc_controller.reset()
                if self._nmpc_controller is not None:
                    self._nmpc_controller.reset()
                mpc_fallback = False
        _regime_curvature = abs(float(
            lateral_metadata.get('path_curvature_primary_abs', 0.0) or 0.0
        ))
        # The tight-curve guard reads the map curvature at the car AND a preview — the max map κ within the HAND-OFF horizon
        # v·stanley_handoff_preview_s (2026-11-11, T-REGIME-PREVIEW-HANDOFF-TOO-EARLY); the legacy preview was the reference entry
        # preview's curvature, i.e. the NEXT curve's κ however far away.
        _regime_preview_abs, _regime_preview_d = self._regime_preview_curvature(
            reference_point, lateral_metadata, float(current_state.get('speed', 0.0)))
        _regime_map_curvature = max(
            abs(float(lateral_metadata.get('curvature_map_abs', 0.0) or 0.0)),
            _regime_preview_abs,
        )
        lateral_metadata['regime_preview_curvature_abs'] = float(_regime_preview_abs)
        lateral_metadata['regime_preview_distance_m'] = float(_regime_preview_d)
        regime, blend_weight = self._regime_selector.update(
            speed=float(current_state.get('speed', 0.0)),
            curvature_abs=_regime_curvature,
            map_curvature_abs=_regime_map_curvature,
            mpc_fallback_active=mpc_fallback,
        )

        # The crossfade partner for this frame (one rule for every transition; see _regime_blend_partner). `steering` here is the
        # Pure Pursuit pipeline's command on the trajectory's reference point — the legacy partner.
        _blend_partner = self._regime_blend_partner(regime, blend_weight, steering, current_state, reference_point, lateral_metadata)
        _blend_incoming = float(steering)   # the incoming controller's own command; each branch overwrites it

        if regime == ControlRegime.LINEAR_MPC and self._mpc_controller is not None:
            # Use at-car ground-truth cross-track and heading when available,
            # falling back to PP-derived if not.
            gt_cross_track = reference_point.get('gt_cross_track_m')
            # The LMPC's heading state is the COURSE when the orchestrator provides it (mpc_heading_error_source, 2026-11-10); the body
            # heading (`gt_heading_error_rad`) stays for Stanley and the scorer.
            gt_heading = reference_point.get('lmpc_heading_error_rad', reference_point.get('gt_heading_error_rad'))
            gt_cross_track_at_car = reference_point.get('gt_cross_track_at_car_m')
            gt_cross_track_road_frame_at_car = reference_point.get(
                'gt_cross_track_road_frame_at_car_m'
            )
            gt_cross_track_vehicle_frame_at_car = reference_point.get(
                'gt_cross_track_vehicle_frame_at_car_m',
                gt_cross_track_at_car,
            )
            gt_cross_track_lookahead = reference_point.get('gt_cross_track_lookahead_m')
            gt_cross_track_source_code = str(
                reference_point.get(
                    'gt_cross_track_control_source_code',
                    reference_point.get('gt_cross_track_source_code', ''),
                )
                or ''
            )

            # MPC reference source selection — Frenet-frame (Phase B of
            # .claude/plans/greedy-swimming-naur.md).
            # Default mode: 'frenet_linearized' → raw_e_lat = -d_frenet where
            #   d_frenet = gt_cross_track_lookahead + Ld·sin(e_heading) (Phase 0
            #   verified on H2 and hairpin; PLUS sign matches this codebase's
            #   vehicle-frame convention, corr +0.987 vs at-car d).
            # Shadow mode (default true at rollout): candidate computed for
            #   telemetry but MPC still fed legacy lookahead_gt signal until
            #   Phase G2 activation.
            # Legacy modes preserved for one release cycle.
            _mpc_cfg_ref = self._full_config.get('trajectory', {}).get('mpc', {})
            # Lookahead-cost augmentation flag — unrelated to Frenet reference
            # selection, but needed below (~line 6323) to decide whether to
            # set _mpc_Ld for the augmented MPC cost term. Kept distinct from
            # force_lookahead_off (LMPC passes False; NMPC branch uses this
            # flag because the NMPC QP cross-term makes the lookahead-ref
            # redundant — LMPC's augmented cost is additive not a cross-term).
            _la_cost_enabled = bool(_mpc_cfg_ref.get('mpc_lookahead_cost_enabled', False))
            _Ld_frenet = float(lateral_metadata.get('pp_lookahead_distance', 0.0) or 0.0)
            _frenet_ref = _select_mpc_e_lat_reference(
                mpc_cfg=_mpc_cfg_ref,
                gt_cross_track=gt_cross_track,
                gt_cross_track_lookahead=gt_cross_track_lookahead,
                gt_cross_track_source_code=gt_cross_track_source_code,
                gt_heading_error_rad=gt_heading,
                lookahead_distance=_Ld_frenet,
                fallback_lateral_error=float(lateral_metadata.get('lateral_error', 0.0)),
                fallback_heading_error=float(lateral_metadata.get('heading_error', 0.0)),
                force_lookahead_off=False,
            )
            raw_e_lat = _frenet_ref['raw_e_lat']
            raw_e_heading = _frenet_ref['raw_e_heading']
            _mpc_e_lat_ref_source = _frenet_ref['mpc_e_lat_reference_source']
            lateral_metadata['mpc_e_lat_frenet_linearized_m'] = _frenet_ref['mpc_e_lat_frenet_linearized_m']
            lateral_metadata['mpc_e_lat_shadow_delta_m'] = _frenet_ref['mpc_e_lat_shadow_delta_m']
            lateral_metadata['mpc_e_lat_frenet_shadow_mode'] = _frenet_ref['mpc_e_lat_frenet_shadow_mode']

            # 2.8.4: Configurable multi-frame delay compensation.
            # Two modes:
            #   A) Smith predictor (legacy): linear kinematic forward prediction
            #   B) QP delay compensation: forward-simulate committed steps inside
            #      the QP solver using the full dynamics model — subsumes Smith.
            #
            _mpc_cfg_sp = self._full_config.get('trajectory', {}).get('mpc', {})
            _delay_comp_enabled = bool(_mpc_cfg_sp.get('mpc_delay_compensation_enabled', False))
            frame_dt = dt or 0.033
            v_now = float(current_state.get('speed', 0.0))
            delay_frames = len(self._steering_ring_buffer)

            if _delay_comp_enabled:
                # QP delay compensation active — pass raw state; the solver
                # forward-simulates committed steps with the full model.
                predicted_e_lat = raw_e_lat
                predicted_e_heading = raw_e_heading
            else:
                # Smith predictor (legacy path).
                # Predict where the vehicle will be when the current command
                # takes effect. Uses linear kinematic model.
                _max_delay_s = float(_mpc_cfg_sp.get('smith_predictor_max_delay_s', 0.080))
                _raw_delay = delay_frames * frame_dt
                total_delay_dt = min(_raw_delay, _max_delay_s) if _max_delay_s > 0 else _raw_delay
                predicted_e_heading = raw_e_heading  # heading changes slowly
                # Smith predictor oscillation guard: attenuate heading correction
                # when sign(e_lat) != sign(e_heading) — this is the oscillation
                # inflection point where the predictor overshoots.
                _sp_disagree_gain = float(_mpc_cfg_sp.get('smith_predictor_disagreement_gain', 0.3))
                _sign_agree = (raw_e_lat * raw_e_heading) >= 0
                _sp_gain = 1.0 if _sign_agree else _sp_disagree_gain
                predicted_e_lat = raw_e_lat + _sp_gain * v_now * raw_e_heading * total_delay_dt

            # Normalize ring buffer for QP delay compensation
            _committed_norm = None
            if _delay_comp_enabled and self._steering_ring_buffer:
                _committed_norm = [self._command_to_mpc_norm(s) for s in self._steering_ring_buffer]

            # Build MPC curvature preview horizon: interpolate distance-sampled
            # curvature from the trajectory planner to MPC time steps.
            kappa_horizon_for_mpc = None
            _ch_signed = reference_point.get('curvature_horizon_signed')
            _ch_distances = reference_point.get('curvature_horizon_distances')
            if _ch_signed is not None and _ch_distances is not None and len(_ch_signed) > 0:
                horizon_d = np.array(_ch_distances)
                horizon_k = np.array(_ch_signed)
                v_interp = max(v_now, 0.5)  # floor to avoid zero-distance horizon
                mpc_dt = self._mpc_controller.params.dt
                mpc_N = self._mpc_controller.solver._N
                mpc_distances = np.arange(1, mpc_N + 1) * v_interp * mpc_dt
                kappa_horizon_for_mpc = np.interp(mpc_distances, horizon_d, horizon_k)

            # IMU yaw rate: negate Unity convention (negative Y = left turn)
            _imu_yaw_rate = -float(current_state.get('angular_velocity_y', 0.0))

            # Orchestrator convention: +left/−right. Any sign adaptation for the LMPC lives in
            # MPCController.compute_steering (MPCParams.curvature_sign) so that this camera-frame call and
            # compute_interframe_steering() hand the solver the SAME curvature — on 2026-10-11 a flip applied
            # here alone left the inter-frame writer on the opposite sign (tests/test_lateral_sign_contract.py).
            _kappa_for_mpc = float(reference_point.get('curvature', 0.0) or 0.0)

            # Convert Unity steering_angle_actual (degrees) to normalized [-1, 1]
            # for actuator-augmented MPC. Sign convention: Unity uses opposite sign.
            _steer_actual_deg = float(current_state.get('steering_angle_actual_deg', 0.0))
            _max_steer_deg = math.degrees(
                self._mpc_controller.solver._max_steer_at_speed(
                    float(current_state.get('speed', 0.0))
                )
            )
            _delta_actual_norm = (
                -_steer_actual_deg / max(_max_steer_deg, 1.0)
                if _max_steer_deg > 0.1 else None
            )
            # 2026-11-10 (T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2): with `mpc_actuator_state_source: command` the actuator model runs on
            # the controller's own last command (None → the solver uses last_delta_norm), as the inter-frame writer always has; the measured
            # wheel angle is ~100 ms stale plus the actuator lag and, read as the current state, made the camera writer over-correct.
            if str(getattr(self._mpc_controller.params, 'actuator_state_source', 'measured')) == 'command':
                _delta_actual_norm = None

            # Lookahead distance for augmented cost (0 when disabled or at
            # crawl speed — no anticipation needed, and Ld*heading augmentation
            # can cause infeasibility before the car reaches cruising speed).
            # One preview distance for both writers (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3, 2026-11-10): the controller
            # ramps it in with speed and stashes it for the inter-frame writer.
            _mpc_Ld = self._lookahead_cost_distance(reference_point, _mpc_cfg_ref) if _la_cost_enabled else 0.0

            mpc_result = self._mpc_controller.compute_steering(
                e_lat=predicted_e_lat,
                e_heading=raw_e_heading,
                current_speed=float(current_state.get('speed', 0.0)),
                last_delta_norm=self._last_steering_norm,
                kappa_ref=_kappa_for_mpc,
                v_target=float(reference_point.get('velocity') or self.longitudinal_controller.target_speed),
                v_max=float(self.longitudinal_controller.max_speed),
                dt=dt or 0.033,
                kappa_horizon=kappa_horizon_for_mpc,
                grade_rad=grade_rad,
                curve_local_state=str(reference_point.get('curve_local_state', 'STRAIGHT') or 'STRAIGHT'),
                curve_gate_weight=float(reference_point.get('reference_lookahead_local_gate_weight', 0.0) or 0.0),
                local_curve_reference_active=bool(
                    reference_point.get('local_curve_reference_active', False)
                ),
                imu_yaw_rate=_imu_yaw_rate,
                delta_actual_norm=_delta_actual_norm,
                committed_steering_norm=_committed_norm,
                lookahead_distance=_mpc_Ld,
                wheel_sideways_slip=current_state.get('wheel_sideways_slip'),
            )

            if mpc_result.get('mpc_fallback_active'):
                # Solver failed — keep PP steering unchanged
                pass
            elif blend_weight < 1.0:
                # Smooth blend: (1-w)*partner + w*MPC (partner = the live Stanley law, or PP live under the kill-switch)
                mpc_steer = self._mpc_norm_to_command(mpc_result['steering_normalized'])
                _blend_incoming = float(mpc_steer)
                steering = (1.0 - blend_weight) * _blend_partner + blend_weight * mpc_steer
            else:
                # Full MPC
                steering = self._mpc_norm_to_command(mpc_result['steering_normalized'])
                _blend_incoming = float(steering)

            # 2.8.3: MPC-aware frame-to-frame rate limiter.
            # Much looser than PP's limiter — MPC's QP already penalizes rate via
            # r_steer_rate.  This is a safety net for physically-impossible jumps.
            _mpc_cfg_rt = self._full_config.get('trajectory', {}).get('mpc', {})
            mpc_max_rate = float(_mpc_cfg_rt.get('mpc_max_steering_rate_per_frame', 0.15))
            mpc_rate_limiter_active = False
            if not mpc_result.get('mpc_fallback_active', False):
                delta = steering - self._last_mpc_steering
                if abs(delta) > mpc_max_rate:
                    steering = self._last_mpc_steering + float(np.sign(delta)) * mpc_max_rate
                    mpc_rate_limiter_active = True
            self._last_mpc_steering = steering
            lateral_metadata['mpc_rate_limiter_active'] = mpc_rate_limiter_active

            lateral_metadata['mpc_feasible'] = mpc_result.get('mpc_feasible', False)
            lateral_metadata['mpc_solver_status'] = str(mpc_result.get('mpc_osqp_status', '') or '')
            lateral_metadata['mpc_solve_time_ms'] = mpc_result.get('solve_time_ms', 0.0)
            lateral_metadata['mpc_r_steer_rate_effective'] = mpc_result.get('r_steer_rate_effective', 0.0)
            lateral_metadata['mpc_actuator_model_active'] = bool(mpc_result.get('actuator_model_active', False))
            lateral_metadata['mpc_q_lat_effective'] = float(mpc_result.get('q_lat_effective', 0.0))
            lateral_metadata['mpc_preview_ld_m'] = float(mpc_result.get('preview_ld_m', 0.0))
            # The chain QP output → sent command → Unity input in one unit system (T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2).
            lateral_metadata['mpc_steering_normalized'] = float(mpc_result.get('steering_normalized', 0.0))
            lateral_metadata['mpc_command_scale'] = self._mpc_command_scale()
            lateral_metadata['mpc_e_lat'] = mpc_result.get('e_lat_input', 0.0)
            # True when MPC e_lat ramp limiter clamped a frame-to-frame step (HDF5 diagnostic).
            lateral_metadata['mpc_elat_ramp_active'] = bool(
                mpc_result.get('elat_ramp_active', False)
            )
            lateral_metadata['mpc_e_heading'] = mpc_result.get('e_heading_input', 0.0)
            lateral_metadata['mpc_kappa_ref'] = mpc_result.get('kappa_ref_used', 0.0)
            lateral_metadata['mpc_kappa_bias_correction'] = mpc_result.get(
                'kappa_bias_correction', 0.0
            )
            lateral_metadata['mpc_kappa_bias_ema'] = mpc_result.get('kappa_bias_ema', 0.0)
            lateral_metadata['mpc_kappa_bias_guard_active'] = bool(
                mpc_result.get('kappa_bias_guard_active', False)
            )
            lateral_metadata['mpc_kappa_bias_guard_limit'] = mpc_result.get(
                'kappa_bias_guard_limit', 0.0
            )
            lateral_metadata['mpc_kappa_active_curve_preserve_ratio'] = mpc_result.get(
                'kappa_active_curve_preserve_ratio', 0.0
            )
            lateral_metadata['mpc_kappa_active_curve_preserve_active'] = bool(
                mpc_result.get('kappa_active_curve_preserve_active', False)
            )
            lateral_metadata['mpc_kappa_active_curve_preserve_weight'] = mpc_result.get(
                'kappa_active_curve_preserve_weight', 0.0
            )
            lateral_metadata['mpc_kappa_active_mild_curve_authority_active'] = bool(
                mpc_result.get('kappa_active_mild_curve_authority_active', False)
            )
            lateral_metadata['mpc_kappa_active_mild_curve_authority_weight'] = mpc_result.get(
                'kappa_active_mild_curve_authority_weight', 0.0
            )
            lateral_metadata['mpc_kappa_active_mild_curve_authority_ratio'] = mpc_result.get(
                'kappa_active_mild_curve_authority_ratio', 0.0
            )
            lateral_metadata['mpc_kappa_active_mild_curve_authority_reason'] = str(
                mpc_result.get('kappa_active_mild_curve_authority_reason', 'inactive') or 'inactive'
            )
            lateral_metadata['mpc_kappa_active_mild_curve_authority_speed_weight'] = mpc_result.get(
                'kappa_active_mild_curve_authority_speed_weight', 0.0
            )
            lateral_metadata['mpc_kappa_active_mild_curve_authority_curvature_weight'] = mpc_result.get(
                'kappa_active_mild_curve_authority_curvature_weight', 0.0
            )
            lateral_metadata['mpc_kappa_active_mild_curve_authority_gate_weight'] = mpc_result.get(
                'kappa_active_mild_curve_authority_gate_weight', 0.0
            )
            lateral_metadata['mpc_fallback_active'] = mpc_result.get('mpc_fallback_active', False)
            lateral_metadata['mpc_consecutive_failures'] = mpc_result.get('mpc_consecutive_failures', 0)
            lateral_metadata['mpc_gt_cross_track_m'] = float(gt_cross_track) if gt_cross_track is not None else float('nan')
            lateral_metadata['mpc_gt_cross_track_at_car_m'] = (
                float(gt_cross_track_at_car) if gt_cross_track_at_car is not None else float('nan')
            )
            lateral_metadata['mpc_gt_cross_track_road_frame_at_car_m'] = (
                float(gt_cross_track_road_frame_at_car)
                if gt_cross_track_road_frame_at_car is not None else float('nan')
            )
            lateral_metadata['mpc_gt_cross_track_vehicle_frame_at_car_m'] = (
                float(gt_cross_track_vehicle_frame_at_car)
                if gt_cross_track_vehicle_frame_at_car is not None else float('nan')
            )
            lateral_metadata['mpc_gt_cross_track_lookahead_m'] = (
                float(gt_cross_track_lookahead) if gt_cross_track_lookahead is not None else float('nan')
            )
            lateral_metadata['mpc_gt_cross_track_source_code'] = gt_cross_track_source_code
            lateral_metadata['mpc_gt_cross_track_control_source_code'] = gt_cross_track_source_code
            lateral_metadata['mpc_gt_heading_error_rad'] = float(gt_heading) if gt_heading is not None else float('nan')
            lateral_metadata['mpc_state_feedback_active'] = 1.0 if (gt_cross_track is not None and gt_heading is not None) else 0.0
            lateral_metadata['mpc_using_ground_truth'] = (0.0 if reference_point.get('lane_feedback_source') == 'camera_lane_map_context'
                else lateral_metadata['mpc_state_feedback_active'])
            # Phase 3.0: reference alignment telemetry
            lateral_metadata['mpc_e_lat_reference_source'] = _mpc_e_lat_ref_source
            if gt_cross_track_lookahead is not None and gt_cross_track is not None:
                lateral_metadata['mpc_e_lat_reference_divergence_m'] = (
                    float(gt_cross_track_lookahead) - float(gt_cross_track)
                )
            else:
                lateral_metadata['mpc_e_lat_reference_divergence_m'] = 0.0
            lateral_metadata['mpc_kappa_preview_used'] = mpc_result.get('kappa_preview_used', False)
            lateral_metadata['mpc_kappa_preview_range'] = mpc_result.get('kappa_preview_range', 0.0)
            lateral_metadata['mpc_last_steering_pre_modify'] = steering  # value before orchestrator post-hoc mods
            lateral_metadata['mpc_smith_raw_e_lat'] = raw_e_lat
            lateral_metadata['mpc_smith_e_lat_predicted'] = predicted_e_lat
            lateral_metadata['mpc_smith_e_heading_predicted'] = predicted_e_heading
            lateral_metadata['mpc_delay_frames_used'] = delay_frames
            lateral_metadata['mpc_leff_value'] = mpc_result.get('leff_value', 0.0)
            lateral_metadata['mpc_leff_theta'] = mpc_result.get('leff_theta', 0.0)
            lateral_metadata['mpc_leff_P'] = mpc_result.get('leff_P', 0.0)
            lateral_metadata['mpc_leff_innovation'] = mpc_result.get('leff_innovation', 0.0)
            lateral_metadata['mpc_leff_update_count'] = mpc_result.get('leff_update_count', 0)
            lateral_metadata['mpc_tire_cf'] = mpc_result.get('tire_cf', 0.0)
            lateral_metadata['mpc_tire_cr'] = mpc_result.get('tire_cr', 0.0)
            lateral_metadata['mpc_tire_ekf_innovation'] = mpc_result.get('tire_ekf_innovation', 0.0)
            lateral_metadata['mpc_tire_ekf_P_trace'] = mpc_result.get('tire_ekf_P_trace', 0.0)
            lateral_metadata['mpc_tire_slip_angle_front'] = mpc_result.get('tire_slip_angle_front', 0.0)
            lateral_metadata['mpc_tire_slip_angle_rear'] = mpc_result.get('tire_slip_angle_rear', 0.0)
            lateral_metadata['mpc_tire_understeer_gradient'] = mpc_result.get('tire_understeer_gradient', 0.0)
            lateral_metadata['mpc_dynamic_model_active'] = int(bool(mpc_result.get('dynamic_model_active', 0)))
            lateral_metadata['mpc_tire_ekf_update_count'] = mpc_result.get('tire_ekf_update_count', 0)
            lateral_metadata['mpc_v_y_estimate'] = mpc_result.get('v_y_estimate', 0.0)
            lateral_metadata['mpc_yaw_rate_estimate'] = mpc_result.get('yaw_rate_estimate', 0.0)
            lateral_metadata['mpc_yaw_rate_measurement'] = mpc_result.get('yaw_rate_measurement', 0.0)
            lateral_metadata['mpc_imu_yaw_rate_raw'] = _imu_yaw_rate if _imu_yaw_rate is not None else 0.0
            # 2026-11-13: the QP's warm start / first-step rate anchor in the QP's own units — identity in speed_map, ÷ max_steering in the legacy
            # interface (the hard-coded legacy division anchored the harness's QP on 2× its command every frame: a steady 6–9 m per 1/m arc offset;
            # Unity was unaffected because the orchestrator's update_last_steering_norm overwrites this each frame).
            self._last_steering_norm = VehicleController._command_to_mpc_norm(self, steering)
            lateral_metadata['stanley_active'] = 0.0

        elif regime == ControlRegime.NONLINEAR_MPC and self._mpc_controller is not None:
            # --- NMPC high-speed regime (Step 5) ---
            # Activated when speed > lmpc_max_speed_mps (20 m/s) or
            # |heading_error| > lmpc_max_heading_error_rad (0.25 rad).
            # Falls back to LMPC when NMPC solver fails or _nmpc_controller is None.
            #
            # e_lat / e_heading sign conventions: identical to LINEAR_MPC block above.
            gt_cross_track = reference_point.get('gt_cross_track_m')
            # The LMPC's heading state is the COURSE when the orchestrator provides it (mpc_heading_error_source, 2026-11-10); the body
            # heading (`gt_heading_error_rad`) stays for Stanley and the scorer.
            gt_heading = reference_point.get('lmpc_heading_error_rad', reference_point.get('gt_heading_error_rad'))
            gt_cross_track_at_car = reference_point.get('gt_cross_track_at_car_m')
            gt_cross_track_road_frame_at_car = reference_point.get(
                'gt_cross_track_road_frame_at_car_m'
            )
            gt_cross_track_vehicle_frame_at_car = reference_point.get(
                'gt_cross_track_vehicle_frame_at_car_m',
                gt_cross_track_at_car,
            )
            gt_cross_track_lookahead = reference_point.get('gt_cross_track_lookahead_m')
            gt_cross_track_source_code = str(
                reference_point.get(
                    'gt_cross_track_control_source_code',
                    reference_point.get('gt_cross_track_source_code', ''),
                )
                or ''
            )

            # MPC reference source — Frenet-frame (see LMPC block above for
            # detailed rationale). NMPC-specific: when mpc_lookahead_cost_enabled
            # is True, the QP cross-term makes the lookahead reference
            # redundant — we pass force_lookahead_off=True so the legacy
            # fallback chain drops to at_car_gt (preserves prior behavior).
            _mpc_cfg_ref2 = self._full_config.get('trajectory', {}).get('mpc', {})
            _la_cost_enabled = bool(_mpc_cfg_ref2.get('mpc_lookahead_cost_enabled', False))
            _Ld_frenet = float(lateral_metadata.get('pp_lookahead_distance', 0.0) or 0.0)
            _frenet_ref = _select_mpc_e_lat_reference(
                mpc_cfg=_mpc_cfg_ref2,
                gt_cross_track=gt_cross_track,
                gt_cross_track_lookahead=gt_cross_track_lookahead,
                gt_cross_track_source_code=gt_cross_track_source_code,
                gt_heading_error_rad=gt_heading,
                lookahead_distance=_Ld_frenet,
                fallback_lateral_error=float(lateral_metadata.get('lateral_error', 0.0)),
                fallback_heading_error=float(lateral_metadata.get('heading_error', 0.0)),
                force_lookahead_off=_la_cost_enabled,
            )
            raw_e_lat = _frenet_ref['raw_e_lat']
            raw_e_heading = _frenet_ref['raw_e_heading']
            _mpc_e_lat_ref_source = _frenet_ref['mpc_e_lat_reference_source']
            lateral_metadata['mpc_e_lat_frenet_linearized_m'] = _frenet_ref['mpc_e_lat_frenet_linearized_m']
            lateral_metadata['mpc_e_lat_shadow_delta_m'] = _frenet_ref['mpc_e_lat_shadow_delta_m']
            lateral_metadata['mpc_e_lat_frenet_shadow_mode'] = _frenet_ref['mpc_e_lat_frenet_shadow_mode']

            # IMU yaw rate (same extraction as LMPC block)
            _imu_yaw_rate = -float(current_state.get('angular_velocity_y', 0.0))

            # Delay compensation (same linear model as LMPC, same wall-clock cap)
            _nmpc_mpc_cfg = self._full_config.get('trajectory', {}).get('mpc', {})
            frame_dt = dt or 0.033
            v_now = float(current_state.get('speed', 0.0))
            delay_frames = len(self._steering_ring_buffer)
            _max_delay_s = float(_nmpc_mpc_cfg.get('smith_predictor_max_delay_s', 0.080))
            _raw_delay = delay_frames * frame_dt
            total_delay_dt = min(_raw_delay, _max_delay_s) if _max_delay_s > 0 else _raw_delay
            predicted_e_lat = raw_e_lat + v_now * raw_e_heading * total_delay_dt

            # Kappa horizon: interpolate to NMPC time steps.
            # Speed-adaptive dt: scale prediction step so the horizon covers
            # a fixed distance (~30m) regardless of speed.
            _active_ctrl = self._nmpc_controller if self._nmpc_controller is not None else self._mpc_controller
            _nmpc_p = _active_ctrl.params
            v_interp = max(v_now, 0.5)
            # At low speed, cap dt_max tighter to keep the prediction horizon
            # manageable.  At v=3: effective_dt_max=0.32 (horizon ~6m).
            # At v>=10: effective_dt_max=0.6+ (unchanged from base dt_max).
            _speed_ratio = min(v_interp / 10.0, 1.0)
            _effective_dt_max = min(_nmpc_p.dt_max, 0.2 + 0.4 * _speed_ratio)
            nmpc_dt_eff = float(np.clip(
                _nmpc_p.horizon_distance_m / (_nmpc_p.horizon * v_interp),
                _nmpc_p.dt_min, _effective_dt_max,
            ))

            nmpc_horizon_for_controller = None
            _ch_signed = reference_point.get('curvature_horizon_signed')
            _ch_distances = reference_point.get('curvature_horizon_distances')
            if _ch_signed is not None and _ch_distances is not None and len(_ch_signed) > 0:
                horizon_d = np.array(_ch_distances)
                horizon_k = np.array(_ch_signed)
                ctrl_N = (_active_ctrl.solver._N if hasattr(_active_ctrl.solver, '_N')
                          else _nmpc_p.horizon)
                ctrl_distances = np.arange(1, ctrl_N + 1) * v_interp * nmpc_dt_eff
                nmpc_horizon_for_controller = np.interp(ctrl_distances, horizon_d, horizon_k)

            kappa_ref = float(reference_point.get('curvature', 0.0) or 0.0)
            v_target = float(reference_point.get('velocity') or self.longitudinal_controller.target_speed)
            v_max = float(self.longitudinal_controller.max_speed)

            # Negate curvature for NMPC: orchestrator convention is negative=left turn,
            # but the NMPC kinematic model (e_heading -= κ*v*dt) expects positive=left.
            # Same sign mismatch as IMU yaw rate (line 6075-6076).
            nmpc_kappa_ref = -kappa_ref
            nmpc_kappa_horizon = (
                -nmpc_horizon_for_controller if nmpc_horizon_for_controller is not None
                else None
            )

            # Try NMPC first; fall back to LMPC if unavailable or in fallback state
            nmpc_used = False
            nmpc_result = None
            if self._nmpc_controller is not None:
                nmpc_result = self._nmpc_controller.compute_steering(
                    e_lat=predicted_e_lat,
                    e_heading=raw_e_heading,
                    current_speed=v_now,
                    last_delta_norm=self._last_steering_norm,
                    kappa_ref=nmpc_kappa_ref,
                    v_target=v_target,
                    v_max=v_max,
                    dt=frame_dt,
                    kappa_horizon=nmpc_kappa_horizon,
                    grade_rad=grade_rad,
                    prediction_dt=nmpc_dt_eff,
                )
                if not self._nmpc_controller.should_fallback_to_lmpc:
                    nmpc_used = True

            # LMPC fallback (or LMPC-primary when NMPC unavailable)
            if not nmpc_used:
                _mpc_Ld2 = self._lookahead_cost_distance(reference_point, _mpc_cfg_ref2) if _la_cost_enabled else 0.0
                mpc_result = self._mpc_controller.compute_steering(
                    e_lat=predicted_e_lat,
                    e_heading=raw_e_heading,
                    current_speed=v_now,
                    last_delta_norm=self._last_steering_norm,
                    kappa_ref=kappa_ref,
                    v_target=v_target,
                    v_max=v_max,
                    dt=frame_dt,
                    kappa_horizon=nmpc_horizon_for_controller,
                    grade_rad=grade_rad,
                    curve_local_state=str(reference_point.get('curve_local_state', 'STRAIGHT') or 'STRAIGHT'),
                    curve_gate_weight=float(reference_point.get('reference_lookahead_local_gate_weight', 0.0) or 0.0),
                    imu_yaw_rate=_imu_yaw_rate,
                    lookahead_distance=_mpc_Ld2,
                    wheel_sideways_slip=current_state.get('wheel_sideways_slip'),
                )
                active_result = mpc_result
                active_feasible_key = 'mpc_feasible'
                active_fallback_key = 'mpc_fallback_active'
            else:
                active_result = nmpc_result
                active_feasible_key = 'nmpc_feasible'
                active_fallback_key = 'nmpc_fallback_active'

            # Blend / apply steering (same logic as LINEAR_MPC)
            if active_result.get(active_fallback_key):
                pass  # keep PP steering
            elif blend_weight < 1.0:
                ctrl_steer = float(active_result['steering_normalized']) * self.lateral_controller.max_steering
                _blend_incoming = float(ctrl_steer)
                steering = (1.0 - blend_weight) * _blend_partner + blend_weight * ctrl_steer
            else:
                steering = float(active_result['steering_normalized']) * self.lateral_controller.max_steering
                _blend_incoming = float(steering)

            # Safety rate limiter (same as LMPC)
            _mpc_cfg_rt = self._full_config.get('trajectory', {}).get('mpc', {})
            mpc_max_rate = float(_mpc_cfg_rt.get('mpc_max_steering_rate_per_frame', 0.15))
            mpc_rate_limiter_active = False
            if not active_result.get(active_fallback_key, False):
                delta_s = steering - self._last_mpc_steering
                if abs(delta_s) > mpc_max_rate:
                    steering = self._last_mpc_steering + float(np.sign(delta_s)) * mpc_max_rate
                    mpc_rate_limiter_active = True
            self._last_mpc_steering = steering
            lateral_metadata['mpc_rate_limiter_active'] = mpc_rate_limiter_active

            # Metadata: LMPC fields (keep consistent with analysis tools expecting mpc_* keys)
            lateral_metadata['mpc_feasible'] = active_result.get('mpc_feasible', active_result.get('nmpc_feasible', False))
            lateral_metadata['mpc_solve_time_ms'] = active_result.get('solve_time_ms', 0.0)
            lateral_metadata['mpc_e_lat'] = active_result.get('e_lat_input', 0.0)
            lateral_metadata['mpc_elat_ramp_active'] = False
            lateral_metadata['mpc_e_heading'] = active_result.get('e_heading_input', 0.0)
            lateral_metadata['mpc_kappa_ref'] = active_result.get('kappa_ref_used', 0.0)
            lateral_metadata['mpc_kappa_bias_correction'] = active_result.get(
                'kappa_bias_correction', 0.0
            )
            lateral_metadata['mpc_kappa_bias_ema'] = active_result.get('kappa_bias_ema', 0.0)
            lateral_metadata['mpc_kappa_bias_guard_active'] = bool(
                active_result.get('kappa_bias_guard_active', False)
            )
            lateral_metadata['mpc_kappa_bias_guard_limit'] = active_result.get(
                'kappa_bias_guard_limit', 0.0
            )
            lateral_metadata['mpc_fallback_active'] = active_result.get(active_fallback_key, False)
            lateral_metadata['mpc_consecutive_failures'] = active_result.get(
                'mpc_consecutive_failures', active_result.get('nmpc_consecutive_failures', 0)
            )
            lateral_metadata['mpc_gt_cross_track_m'] = float(gt_cross_track) if gt_cross_track is not None else float('nan')
            lateral_metadata['mpc_gt_cross_track_at_car_m'] = (
                float(gt_cross_track_at_car) if gt_cross_track_at_car is not None else float('nan')
            )
            lateral_metadata['mpc_gt_cross_track_road_frame_at_car_m'] = (
                float(gt_cross_track_road_frame_at_car)
                if gt_cross_track_road_frame_at_car is not None else float('nan')
            )
            lateral_metadata['mpc_gt_cross_track_vehicle_frame_at_car_m'] = (
                float(gt_cross_track_vehicle_frame_at_car)
                if gt_cross_track_vehicle_frame_at_car is not None else float('nan')
            )
            lateral_metadata['mpc_gt_cross_track_lookahead_m'] = (
                float(gt_cross_track_lookahead) if gt_cross_track_lookahead is not None else float('nan')
            )
            lateral_metadata['mpc_gt_cross_track_source_code'] = gt_cross_track_source_code
            lateral_metadata['mpc_gt_cross_track_control_source_code'] = gt_cross_track_source_code
            lateral_metadata['mpc_gt_heading_error_rad'] = float(gt_heading) if gt_heading is not None else float('nan')
            lateral_metadata['mpc_state_feedback_active'] = 1.0 if (gt_cross_track is not None and gt_heading is not None) else 0.0
            lateral_metadata['mpc_using_ground_truth'] = (0.0 if reference_point.get('lane_feedback_source') == 'camera_lane_map_context'
                else lateral_metadata['mpc_state_feedback_active'])
            lateral_metadata['mpc_e_lat_reference_source'] = _mpc_e_lat_ref_source
            if gt_cross_track_lookahead is not None and gt_cross_track is not None:
                lateral_metadata['mpc_e_lat_reference_divergence_m'] = (
                    float(gt_cross_track_lookahead) - float(gt_cross_track)
                )
            else:
                lateral_metadata['mpc_e_lat_reference_divergence_m'] = 0.0
            lateral_metadata['mpc_kappa_preview_used'] = False
            lateral_metadata['mpc_kappa_preview_range'] = 0.0
            lateral_metadata['mpc_last_steering_pre_modify'] = steering
            lateral_metadata['mpc_smith_raw_e_lat'] = raw_e_lat
            lateral_metadata['mpc_smith_e_lat_predicted'] = predicted_e_lat
            lateral_metadata['mpc_smith_e_heading_predicted'] = raw_e_heading
            lateral_metadata['mpc_delay_frames_used'] = delay_frames
            # NMPC-specific metadata
            lateral_metadata['nmpc_used'] = float(nmpc_used)
            lateral_metadata['nmpc_feasible'] = bool(nmpc_result.get('nmpc_feasible', False)) if nmpc_result else False
            lateral_metadata['nmpc_solve_time_ms'] = float(nmpc_result.get('solve_time_ms', 0.0)) if nmpc_result else 0.0
            lateral_metadata['nmpc_cost'] = float(nmpc_result.get('nmpc_cost', float('nan'))) if nmpc_result else float('nan')
            lateral_metadata['nmpc_iterations'] = int(nmpc_result.get('nmpc_iterations', 0)) if nmpc_result else 0
            lateral_metadata['nmpc_fallback_active'] = bool(nmpc_result.get('nmpc_fallback_active', False)) if nmpc_result else False
            lateral_metadata['nmpc_consecutive_failures'] = int(nmpc_result.get('nmpc_consecutive_failures', 0)) if nmpc_result else 0

            # 2026-11-13: the QP's warm start / first-step rate anchor in the QP's own units — identity in speed_map, ÷ max_steering in the legacy
            # interface (the hard-coded legacy division anchored the harness's QP on 2× its command every frame: a steady 6–9 m per 1/m arc offset;
            # Unity was unaffected because the orchestrator's update_last_steering_norm overwrites this each frame).
            self._last_steering_norm = VehicleController._command_to_mpc_norm(self, steering)
            lateral_metadata['stanley_active'] = 0.0

        elif regime == ControlRegime.STANLEY:
            # --- Stanley low-speed regime (Phase 2.9) ---
            # PP always ran above and set `steering`. Stanley overrides it.
            #
            # CRITICAL: Stanley needs the cross-track error to the NEAREST PATH POINT,
            # NOT the lateral offset to the PP lookahead reference point (ref_x).
            # ref_x is at the lookahead-distance point (floored to ≥4m at low speed) —
            # using it defeats the purpose of Stanley (solving the chord-error problem).
            #
            # Prefer at-car selected lane center (same source as MPC gt_cross_track):
            #   gt_cross_track > 0 → lane center RIGHT of car → car LEFT → steer right.
            #   MPC negates it because its e_lat>0 = car RIGHT. Stanley uses same sign as ref_x:
            #   lat_error>0 → steer right. So we negate MPC's convention.
            # Fall back to ref_x if GT not available.
            stanley_steer, stanley_result = self._stanley_command(current_state, reference_point, lateral_metadata)
            _blend_incoming = float(stanley_steer)
            if blend_weight < 1.0:
                # Smooth blend: (1-w)*partner + w*Stanley (partner = the live Stanley law = Stanley itself, or PP live under the kill-switch)
                steering = (1.0 - blend_weight) * _blend_partner + blend_weight * stanley_steer
            else:
                steering = stanley_steer
            lateral_metadata['stanley_active'] = 1.0
            lateral_metadata['stanley_heading_term'] = stanley_result['stanley_heading_term']
            lateral_metadata['stanley_crosstrack_term'] = stanley_result['stanley_crosstrack_term']
            lateral_metadata['stanley_curvature_ff_term'] = stanley_result.get('stanley_curvature_ff_term', 0.0)
            lateral_metadata['stanley_max_steer_rad_used'] = stanley_result.get('stanley_max_steer_rad_used', float('nan'))
            # Zero-fill MPC fields (Stanley never activates MPC)
            lateral_metadata['mpc_feasible'] = False
            lateral_metadata['mpc_solve_time_ms'] = 0.0
            lateral_metadata['mpc_e_lat'] = 0.0
            lateral_metadata['mpc_elat_ramp_active'] = False
            lateral_metadata['mpc_e_heading'] = 0.0
            lateral_metadata['mpc_kappa_ref'] = 0.0
            lateral_metadata['mpc_fallback_active'] = False
            lateral_metadata['mpc_consecutive_failures'] = 0
            lateral_metadata['mpc_gt_cross_track_m'] = 0.0
            lateral_metadata['mpc_gt_cross_track_at_car_m'] = 0.0
            lateral_metadata['mpc_gt_cross_track_road_frame_at_car_m'] = 0.0
            lateral_metadata['mpc_gt_cross_track_vehicle_frame_at_car_m'] = 0.0
            lateral_metadata['mpc_gt_cross_track_lookahead_m'] = 0.0
            lateral_metadata['mpc_gt_cross_track_source_code'] = ''
            lateral_metadata['mpc_gt_cross_track_control_source_code'] = ''
            lateral_metadata['mpc_gt_heading_error_rad'] = 0.0
            lateral_metadata['mpc_using_ground_truth'] = 0.0
            lateral_metadata['mpc_e_lat_reference_source'] = 'inactive'
            lateral_metadata['mpc_e_lat_reference_divergence_m'] = 0.0
            lateral_metadata['mpc_e_lat_frenet_linearized_m'] = float('nan')
            lateral_metadata['mpc_e_lat_shadow_delta_m'] = float('nan')
            lateral_metadata['mpc_e_lat_frenet_shadow_mode'] = 0
            lateral_metadata['mpc_kappa_preview_used'] = False
            lateral_metadata['mpc_kappa_preview_range'] = 0.0
            lateral_metadata['mpc_last_steering_pre_modify'] = 0.0
            lateral_metadata['mpc_rate_limiter_active'] = False
            lateral_metadata['mpc_smith_raw_e_lat'] = 0.0
            lateral_metadata['mpc_smith_e_lat_predicted'] = 0.0
            lateral_metadata['mpc_smith_e_heading_predicted'] = 0.0
            lateral_metadata['mpc_delay_frames_used'] = 0
            self._last_mpc_steering = 0.0
        else:
            # PP mode — zero-fill MPC fields
            lateral_metadata['stanley_active'] = 0.0
            lateral_metadata['mpc_feasible'] = False
            lateral_metadata['mpc_solve_time_ms'] = 0.0
            lateral_metadata['mpc_e_lat'] = 0.0
            lateral_metadata['mpc_elat_ramp_active'] = False
            lateral_metadata['mpc_e_heading'] = 0.0
            lateral_metadata['mpc_kappa_ref'] = 0.0
            lateral_metadata['mpc_fallback_active'] = False
            lateral_metadata['mpc_consecutive_failures'] = 0
            lateral_metadata['mpc_gt_cross_track_m'] = 0.0
            lateral_metadata['mpc_gt_cross_track_at_car_m'] = 0.0
            lateral_metadata['mpc_gt_cross_track_road_frame_at_car_m'] = 0.0
            lateral_metadata['mpc_gt_cross_track_vehicle_frame_at_car_m'] = 0.0
            lateral_metadata['mpc_gt_cross_track_lookahead_m'] = 0.0
            lateral_metadata['mpc_gt_cross_track_source_code'] = ''
            lateral_metadata['mpc_gt_cross_track_control_source_code'] = ''
            lateral_metadata['mpc_gt_heading_error_rad'] = 0.0
            lateral_metadata['mpc_using_ground_truth'] = 0.0
            lateral_metadata['mpc_e_lat_reference_source'] = 'inactive'
            lateral_metadata['mpc_e_lat_reference_divergence_m'] = 0.0
            lateral_metadata['mpc_e_lat_frenet_linearized_m'] = float('nan')
            lateral_metadata['mpc_e_lat_shadow_delta_m'] = float('nan')
            lateral_metadata['mpc_e_lat_frenet_shadow_mode'] = 0
            lateral_metadata['mpc_kappa_preview_used'] = False
            lateral_metadata['mpc_kappa_preview_range'] = 0.0
            lateral_metadata['mpc_last_steering_pre_modify'] = 0.0
            lateral_metadata['mpc_rate_limiter_active'] = False
            lateral_metadata['mpc_smith_raw_e_lat'] = 0.0
            lateral_metadata['mpc_smith_e_lat_predicted'] = 0.0
            lateral_metadata['mpc_smith_e_heading_predicted'] = 0.0
            lateral_metadata['mpc_delay_frames_used'] = 0
            self._last_mpc_steering = 0.0  # reset when PP is active

        # --- Regime transition blend for PP return (2.9.1) ---
        # When transitioning FROM Stanley/MPC back TO PP, blend_weight < 1.0 but
        # no regime-specific block applies blending (those only blend when their
        # controller IS the active regime).  Without this, the output jumps from
        # the previous controller's value to PP's value in one frame → jerk spike.
        if regime == ControlRegime.PURE_PURSUIT and blend_weight < 1.0:
            if self._blend_partner_source in ('stanley_law', 'previous_cmd'):
                # One rule for every transition: blend from the partner to PP's live command.
                _blend_incoming = float(steering)
                steering = (1.0 - blend_weight) * _blend_partner + blend_weight * steering
            else:
                # Legacy (2.9.1): recursive ramp from the previous frame's blended command.
                steering = self._last_regime_steering + blend_weight * (
                    steering - self._last_regime_steering
                )
        self._last_regime_steering = steering

        lateral_metadata['regime'] = int(regime)
        lateral_metadata['regime_blend_weight'] = float(blend_weight)
        lateral_metadata['regime_blend_partner_cmd'] = float(_blend_partner)
        self._blend_partner_last = float(_blend_partner)
        lateral_metadata['regime_blend_partner_source'] = str(self._blend_partner_source)
        lateral_metadata['regime_blend_incoming_cmd'] = float(_blend_incoming)
        lateral_metadata['regime_lateral_accel_mps2'] = float(self._regime_selector.last_lateral_accel)
        _budget_thr = self._regime_selector.config.mpc_max_lateral_accel_mps2
        _budget_hyst = self._regime_selector.config.mpc_lateral_accel_hysteresis_mps2
        if regime in (1, 2):  # MPC active — downshift threshold
            lateral_metadata['regime_lateral_accel_threshold_mps2'] = float(_budget_thr + _budget_hyst)
        else:  # PP active — upshift threshold
            lateral_metadata['regime_lateral_accel_threshold_mps2'] = float(_budget_thr - _budget_hyst)
        # Universal output jerk limiter — hard safety net after all controllers
        # Uses own last_steering to avoid inconsistency with per-controller tracking
        output_jerk_limited = False
        if self._output_max_steering_jerk > 0.0 and dt and dt > 0.0:
            output_last = getattr(self, '_output_jerk_last_steering', steering)
            steer_change = steering - output_last
            current_rate = steer_change / dt
            rate_delta = current_rate - self._output_jerk_last_rate
            max_rate_delta = self._output_max_steering_jerk * dt
            if abs(rate_delta) > max_rate_delta:
                rate_delta = float(np.clip(rate_delta, -max_rate_delta, max_rate_delta))
                limited_rate = self._output_jerk_last_rate + rate_delta
                steering = output_last + limited_rate * dt
                output_jerk_limited = True
            self._output_jerk_last_rate = (steering - output_last) / dt
            self._output_jerk_last_steering = steering
        lateral_metadata['output_jerk_limited'] = output_jerk_limited

        # Keep steering in lateral_metadata for consistency
        lateral_metadata['steering'] = steering
        
        # Longitudinal control — forward acc_state_code + emergency-relax config
        # for the IDM-accel routing path (acc-idm-accel-plumbing.md Commit C).
        _long_cfg = self._full_config.get('control', {}).get('longitudinal', {}) if self._full_config else {}
        _emergency_relax_enabled = bool(_long_cfg.get('acc_idm_accel_routing_emergency_relax_in_estate', False))
        _emergency_decel_floor = float(_long_cfg.get('acc_idm_accel_routing_emergency_decel_floor', -3.0))
        _emergency_jerk_max = float(_long_cfg.get('acc_idm_accel_routing_emergency_jerk_max', 4.0))
        # IDM-as-accel-floor plumbing (greedy-swimming-naur.md). Default: shadow mode.
        _floor_mode = str(_long_cfg.get('acc_idm_accel_floor_mode', 'off'))
        _floor_states = tuple(_long_cfg.get('acc_idm_accel_floor_states', ()) or ())
        _floor_min_neg = float(_long_cfg.get('acc_idm_accel_floor_min_negative', 0.0))
        _idm_accel_for_floor = current_state.get('acc_idm_accel_mps2')
        throttle, brake = self.longitudinal_controller.compute_control(
            current_state.get('speed', 0.0),
            reference_point.get('velocity'),
            dt=dt,
            reference_accel=reference_accel,
            current_curvature=reference_point.get('curvature'),
            min_speed_floor=reference_point.get('min_speed_floor'),
            grade_rad=grade_rad,
            acc_state_code=acc_state_code,
            emergency_relax_enabled=_emergency_relax_enabled,
            emergency_decel_floor=_emergency_decel_floor,
            emergency_jerk_max=_emergency_jerk_max,
            idm_accel_mps2=_idm_accel_for_floor,
            acc_idm_accel_floor_mode=_floor_mode,
            acc_idm_accel_floor_states=_floor_states,
            acc_idm_accel_floor_min_negative=_floor_min_neg,
            reference_accel_is_idm=reference_accel_is_idm,
        )
        
        result = {
            'steering': steering,
            'throttle': throttle,
            'brake': brake
        }
        
        # FIXED: Always include lateral_error in control_command for safety mechanisms
        # Safety mechanisms in av_stack.py need lateral_error to trigger
        lateral_error = lateral_metadata.get('lateral_error', 0.0)
        result['lateral_error'] = lateral_error
        
        if return_metadata:
            result.update(lateral_metadata)
            # For throttle/brake, we don't track before_limits separately yet
            result['throttle_before_limits'] = self.longitudinal_controller.last_throttle_before_limits
            result['brake_before_limits'] = self.longitudinal_controller.last_brake_before_limits
            result['accel_feedforward'] = self.longitudinal_controller.last_accel_feedforward
            result['brake_feedforward'] = self.longitudinal_controller.last_brake_feedforward
            result['longitudinal_accel_capped'] = self.longitudinal_controller.last_accel_capped
            result['longitudinal_jerk_capped'] = self.longitudinal_controller.last_jerk_capped
            result['longitudinal_limiter_transition_active'] = (
                self.longitudinal_controller.last_limiter_transition_active
            )
            result['longitudinal_limiter_state_code'] = (
                self.longitudinal_controller.last_limiter_state_code
            )
            result['longitudinal_accel_cmd_raw'] = self.longitudinal_controller.last_accel_cmd_raw
            result['longitudinal_accel_tracking_measured_mps2'] = float(
                getattr(self.longitudinal_controller, 'last_accel_tracking_measured_mps2', float('nan'))
            )
            result['longitudinal_speed_loop_accel_mps2'] = float(
                getattr(self.longitudinal_controller, 'last_speed_loop_accel_mps2', float('nan'))
            )
            result['longitudinal_accel_cmd_smoothed'] = (
                self.longitudinal_controller.last_accel_cmd_smoothed
            )
            result['longitudinal_acc_idm_floor_active'] = (
                self.longitudinal_controller.last_acc_idm_floor_active
            )
            result['longitudinal_acc_idm_floor_candidate_mps2'] = (
                self.longitudinal_controller.last_acc_idm_floor_candidate_mps2
            )

        return result
    
    def _mpc_output_units(self) -> str:
        """`trajectory.mpc.mpc_output_units`: 'speed_map' (2026-11-10) sends the QP's normalised command — units of the model's
        max-steer-at-speed, the same Unity Lerp 30°→16° Unity's input uses — as-is, clipped to ±control.lateral.max_steering;
        'normalized_legacy' multiplied it by max_steering (0.7): a pure gain error between two equal maxima that
        mpc_actuator_gain_ratio 0.78 had been modelling by accident (T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2)."""
        p = getattr(getattr(self, '_mpc_controller', None), 'params', None)
        units = getattr(p, 'output_units', None)
        if not isinstance(units, str):   # no controller yet, or a test double
            units = self._full_config.get('trajectory', {}).get('mpc', {}).get('mpc_output_units', 'normalized_legacy')
        return str(units or 'normalized_legacy')

    def _mpc_norm_to_command(self, steering_normalized: float) -> float:
        """QP normalised command → the command Unity receives. ONE place for both LMPC writers (camera frame and inter-frame)."""
        m = float(self.lateral_controller.max_steering)
        if VehicleController._mpc_output_units(self) == 'speed_map':
            return float(np.clip(float(steering_normalized), -m, m))
        return float(steering_normalized) * m

    def _command_to_mpc_norm(self, command: float) -> float:
        """Inverse of _mpc_norm_to_command (warm start, delay compensation): identity in speed_map, ÷ max_steering legacy."""
        if VehicleController._mpc_output_units(self) == 'speed_map':
            return float(command)
        return float(command) / max(1e-6, float(self.lateral_controller.max_steering))

    def _mpc_command_scale(self) -> float:
        """The interface factor applied this frame (recorded as control/mpc_command_scale): 1.0 speed_map, max_steering legacy."""
        return 1.0 if VehicleController._mpc_output_units(self) == 'speed_map' else float(self.lateral_controller.max_steering)

    @staticmethod
    def _lookahead_cost_distance(reference_point: dict, mpc_cfg: dict) -> float:
        """The ONE preview distance Ld for the lookahead-augmented cost (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3, 2026-11-10).

        `mpc_lookahead_cost_distance_source: gt_lookahead` → Unity's groundTruthLookaheadDistance (reference_point
        'gt_lookahead_distance_m', 6.0 m — the value the loop was validated with through the lookahead reference);
        `planner` → the legacy `reference_lookahead_active` (3–4.4 m). The speed ramp lives in MPCController.compute_steering.
        """
        src = str(mpc_cfg.get('mpc_lookahead_cost_distance_source', 'planner') or 'planner')
        if src == 'gt_lookahead':
            ld = reference_point.get('gt_lookahead_distance_m')
            if ld is None:
                ld = reference_point.get('reference_lookahead_active', 0.0)
            return float(ld or 0.0)
        return float(reference_point.get('reference_lookahead_active', 0.0) or 0.0)

    def _regime_preview_curvature(self, reference_point: dict, lateral_metadata: dict, speed: float):
        """The preview term of the tight-curve regime guard (T-REGIME-PREVIEW-HANDOFF-TOO-EARLY, 2026-11-11). Returns (κ_abs, distance_m).

        `control.regime.regime_preview_mode`:
          handoff_horizon     — max |map κ| within d = max(v, 1)·stanley_handoff_preview_s ahead, read from the orchestrator's map horizon
                                (`curvature_horizon_signed` / `curvature_horizon_distances`, 50 m at 1 m — the arrays Stanley's FF already
                                interpolates). d is the distance the hand-off needs (hold + blend + FF preview at this speed), so Stanley
                                takes over as the arc begins and the LMPC keeps the straight. Without a horizon: the legacy preview.
          curve_entry_preview — legacy: the reference entry preview's curvature (the NEXT curve's κ however far away: on mixed the R60
                                from 79 m, Stanley on the 12 m/s straight for 7 s, ±0.15–0.2 m). Bit-exact with the pre-11-11 guard.
        """
        legacy = abs(float(lateral_metadata.get('curve_phase_preview_curvature_abs', 0.0) or 0.0))
        cfg = getattr(getattr(self, '_regime_selector', None), 'config', None)
        mode = str(getattr(cfg, 'regime_preview_mode', 'curve_entry_preview') or 'curve_entry_preview')
        if mode != 'handoff_horizon':
            return legacy, float('nan')
        t_handoff = float(getattr(cfg, 'stanley_handoff_preview_s', 1.6) or 1.6)
        d = max(float(speed), 1.0) * t_handoff
        ks = reference_point.get('curvature_horizon_signed') if reference_point is not None else None
        ds = reference_point.get('curvature_horizon_distances') if reference_point is not None else None
        # Lane-change feedforward adds its curvature to the same horizon.
        # Tight ROAD routing must use the preserved pre-maneuver geometry;
        # otherwise a supported lane change on a straight road changes its
        # controller mid-path and loses the verified recovery owner.
        if reference_point is not None and 'road_curvature_horizon_signed' in reference_point:
            try:
                road_ks = np.asarray(reference_point.get('road_curvature_horizon_signed'), dtype=float)
                road_ds = np.asarray(reference_point.get('road_curvature_horizon_distances'), dtype=float)
                if (road_ks.ndim == road_ds.ndim == 1 and len(road_ks) > 0
                        and len(road_ks) == len(road_ds)
                        and np.isfinite(road_ks).all() and np.isfinite(road_ds).all()):
                    ks, ds = road_ks, road_ds
            except (TypeError, ValueError):
                pass  # Retain the existing conservative preview/fallback.
        if ks is None or ds is None or len(ks) == 0 or len(ks) != len(ds):
            return legacy, d
        ks = np.abs(np.asarray(ks, dtype=float)); ds = np.asarray(ds, dtype=float)
        m = np.isfinite(ks) & (ds <= d)
        return (float(np.max(ks[m])) if m.any() else 0.0), d

    def _stanley_command(self, current_state: dict, reference_point: dict, lateral_metadata: dict):
        """The Stanley law's command from the GT fields (cross-track at the car, path-tangent heading, map-horizon FF, Unity's
        max-steer-at-speed): the Stanley regime's own command, and — since 2026-11-11 — the LIVE partner of every regime crossfade
        (T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE). Returns (stanley_steer in command units, stanley_result)."""
        gt_cross_track = reference_point.get('gt_cross_track_m')
        if gt_cross_track is not None:
            # gt_cross_track > 0 → lane center RIGHT of car → car is LEFT → steer right.
            # Stanley: lat_error > 0 → arctan2(k*lat_error, v) > 0 → steer right.
            # Sign: use +gt_cross_track directly (NO negation — opposite of MPC convention).
            # MPC negates because its e_lat>0 means car-is-RIGHT; Stanley's lat_error>0 means steer-right.
            lat_err = float(gt_cross_track)
            # 2026-10-15: the first-priority source 'road_frame_at_car' is the CAR's offset (+right) — the exact
            # negative of the lane-centre convention assumed above (corr −1.000 vs lane_center_x_at_car over
            # 993 frames). Without this flip Stanley's cross-track feedback is inverted on that source.
            if (getattr(self.lateral_controller, 'stanley_cross_track_source_aware', False)
                    and reference_point.get('gt_cross_track_source_code') == 'road_frame_at_car'):
                lat_err = -lat_err
        else:
            lat_err = float(lateral_metadata.get('lateral_error', 0.0))
        # Always use PP-derived heading_error for heading term (same as internal Stanley formula).
        hdg_err = float(lateral_metadata.get('heading_error', 0.0))
        # 2026-10-15: PP's heading_error is the pursuit angle to the lookahead point — it CONTAINS cross-track
        # (corr +0.59 with the car offset, −0.68 with the true heading error on s_loop). Classical Stanley needs
        # the path-tangent heading error; the orchestrator's gt_heading_error_rad (headingDeltaDeg, + = car
        # pointing right) is that. Stanley's term is steer-right-positive, so pointing right → negative.
        if (getattr(self.lateral_controller, 'stanley_heading_source', 'pp_heading_to_ref') == 'gt_path_tangent'
                and reference_point.get('gt_heading_error_rad') is not None):
            hdg_err = -float(reference_point['gt_heading_error_rad'])
        speed_for_stanley = float(current_state.get('speed', 0.0))
        # Curvature feedforward: signed path curvature at nearest map point.
        # reference_point['curvature'] = curvature_primary_abs * curvature_sign (+1=left, -1=right).
        stanley_curvature = reference_point.get('curvature')
        # 2026-10-15: lag-preview FF. The at-car κ cannot anticipate an S-reversal; the plant answers ≈0.35 s late
        # (actuator τ 0.25 s + 2 frames), ≈1.9 m at 5.3 m/s — the Phase 1b excursion (−0.85 m) sat exactly there.
        # Evaluate κ at v·τ along the map horizon (same sign convention as 'curvature'; LMPC applies one sign to both).
        # 2026-10-15 SIGN: reference_point['curvature'] is +RIGHT (sign from the reference heading; agrees 1.00 with
        # groundTruthPathCurvature), while the map horizon is +LEFT (track profile direction_sign = -1 for 'right').
        # The FF formula -atan(L·κ) is written for +left → the legacy 'reference_point' source steers OUT of the
        # curve (Phase 1c arms A/B: more FF gain → more under-steer). 'map_horizon' reads the +left field.
        _tau_prev = getattr(self.lateral_controller, 'stanley_ff_preview_tau_s', 0.0)
        if getattr(self.lateral_controller, 'stanley_ff_curvature_source', 'reference_point') == 'map_horizon':
            _hs = reference_point.get('curvature_horizon_signed'); _hd = reference_point.get('curvature_horizon_distances')
            if _hs is not None and _hd is not None and len(_hs) > 0 and len(_hs) == len(_hd):
                stanley_curvature = float(np.interp(speed_for_stanley * _tau_prev,
                                                    np.asarray(_hd, dtype=float), np.asarray(_hs, dtype=float)))
        _ms_src = getattr(self.lateral_controller, 'stanley_max_steer_source', 'unity_state')
        _ms_deg = current_state.get('max_steer_angle_deg_at_speed') if _ms_src == 'unity_state' else None
        _ms_rad = resolve_max_steer_rad(speed_for_stanley, _ms_deg)
        stanley_result = self.lateral_controller.compute_stanley_from_errors(
            lateral_error=lat_err,
            heading_error=hdg_err,
            speed=speed_for_stanley,
            curvature=stanley_curvature,
            max_steer_rad_at_speed=_ms_rad,
        )
        if getattr(self.lateral_controller, 'stanley_output_units', 'normalized_legacy') in ('radians', 'radians_speed_map'):
            # Same finalization as Pure Pursuit: a normalized command CLIPPED to ±max_steering.
            stanley_steer = float(np.clip(float(stanley_result['steering_normalized']),
                                         -self.lateral_controller.max_steering,
                                         self.lateral_controller.max_steering))
        else:
            stanley_steer = (
                float(stanley_result['steering_normalized'])
                * self.lateral_controller.max_steering
            )
        return stanley_steer, stanley_result

    def _regime_blend_partner(self, regime, blend_weight: float, pp_steering: float, current_state: dict = None,
                              reference_point: dict = None, lateral_metadata: dict = None) -> float:
        """What a regime crossfade blends FROM (T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE, 2026-11-11).

        `control.regime.transition_blend_partner`:
          stanley_law — the LIVE GT-based Stanley law on this frame's state (`_stanley_command`): the outgoing controller itself in a
                        Stanley→X window; in an X→Stanley window the incoming one, so the window collapses to Stanley at once — which is
                        what the legacy PP partner amounted to whenever perception agreed with the ground truth. No third controller's
                        reference ever enters. Harness LMPC→Stanley hand-off mid-correction: legacy 0.50 m, stanley_law 0.50; a frozen
                        hold of the outgoing command 0.79 and the previous command replayed 0.64 — a replayed command cannot see the
                        state turning, the partner must be live (both rejected 2026-11-11 evening).
          pp_pipeline — legacy: the Pure Pursuit pipeline's LIVE command on the trajectory's reference point (perception). On the
                        first three-lane drive it sat at the +0.70 clip while the lane-model controllers read 0 and both launch
                        transitions crossfaded from it (1.06 m at 4 s). Bit-exact with the pre-11-11 arithmetic.
        Without the GT cross-track (no ground truth) the Stanley law cannot be formed and the partner falls back to the previous
        frame's command. Returns the partner; `_blend_partner_source` says which. A window is `blend_weight < 1`.
        """
        sel = getattr(self, '_regime_selector', None)
        mode = str(getattr(getattr(sel, 'config', None), 'transition_blend_partner', 'pp_pipeline') or 'pp_pipeline')
        if blend_weight >= 1.0:
            self._blend_partner_source = 'none'
            return float(pp_steering)
        if mode != 'stanley_law':
            self._blend_partner_source = 'pp_pipeline'
            return float(pp_steering)
        if reference_point is not None and reference_point.get('gt_cross_track_m') is not None:
            self._blend_partner_source = 'stanley_law'
            return float(self._stanley_command(current_state or {}, reference_point, dict(lateral_metadata or {}))[0])
        self._blend_partner_source = 'previous_cmd'
        return float(getattr(self, '_last_regime_steering', 0.0))

    def compute_interframe_steering(
        self,
        e_lat: float,
        e_heading: float,
        speed: float,
        curvature: float,
        dt: float,
        grade_rad: float = 0.0,
        imu_yaw_rate: float = None,
    ) -> Optional[dict]:
        """Lightweight MPC update for inter-frame control extrapolation.

        Called between camera frames with fresh GT vehicle state.  Bypasses
        perception, trajectory planning, and Smith predictor delay compensation
        (the GT state IS current — no prediction needed).

        Returns a dict with 'steering' (radians) and diagnostics, or None if
        the current regime is not MPC or the solver fails.
        """
        from control.regime_selector import ControlRegime

        # Read-only regime check (no hysteresis advance)
        regime, blend = self._regime_selector.peek()
        if regime not in (ControlRegime.LINEAR_MPC, ControlRegime.NONLINEAR_MPC):
            return None
        if self._mpc_controller is None:
            return None

        # Run MPC with fresh GT state — no Smith predictor, no delay compensation
        mpc_result = self._mpc_controller.compute_steering(
            e_lat=e_lat,
            e_heading=e_heading,
            current_speed=speed,
            last_delta_norm=self._last_steering_norm,
            kappa_ref=curvature,
            v_target=self.longitudinal_controller.target_speed,
            v_max=float(self.longitudinal_controller.max_speed),
            dt=dt or 0.033,
            grade_rad=grade_rad,
            imu_yaw_rate=imu_yaw_rate,
            # Inherit the camera frame's preview distance (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3): both writers run ONE cost.
            lookahead_distance=None,
        )

        if mpc_result is None or mpc_result.get('mpc_fallback_active'):
            return None

        # Called through the class: the inter-frame unit tests invoke this method unbound on a test double, and a double's own
        # attribute would otherwise shadow the real interface helper.
        steering = VehicleController._mpc_norm_to_command(self, mpc_result['steering_normalized'])
        # 2026-11-11: inside a crossfade window both writers send the same blend — (1 − w)·previous command + w·LMPC — instead of the
        # inter-frame writer sending pure LMPC while the camera writer crossfades (legacy `pp_pipeline` keeps the pure LMPC).
        if blend < 1.0 and getattr(self, '_blend_partner_source', 'none') in ('stanley_law', 'previous_cmd'):
            # the camera writer's partner value this cycle (Stanley law or the previous command) — recorded in regime_blend_partner_cmd
            steering = (1.0 - blend) * float(getattr(self, '_blend_partner_last', getattr(self, '_last_regime_steering', 0.0))) + blend * steering

        # Rate limit (same as full-frame path, scaled to inter-frame dt)
        _mpc_cfg_rt = self._full_config.get('trajectory', {}).get('mpc', {})
        mpc_max_rate = float(_mpc_cfg_rt.get('mpc_max_steering_rate_per_frame', 0.15))
        # Scale rate limit by dt ratio (inter-frame dt / typical frame dt)
        dt_scale = max(0.5, min(2.0, (dt or 0.033) / 0.033))
        scaled_max_rate = mpc_max_rate * dt_scale
        delta = steering - self._last_mpc_steering
        rate_limited = False
        if abs(delta) > scaled_max_rate:
            steering = self._last_mpc_steering + float(np.sign(delta)) * scaled_max_rate
            rate_limited = True

        return {
            'steering': steering,
            'mpc_feasible': mpc_result.get('mpc_feasible', True),
            'interframe': True,
            'rate_limited': rate_limited,
            'e_lat': e_lat,
            'e_heading': e_heading,
        }

    def update_last_steering_norm(self, actual_steering: float) -> None:
        """Update _last_steering_norm and Smith predictor ring buffer with actual sent steering.

        Called by the orchestrator after all post-hoc modifications (safety clips,
        recovery mode) so that MPC's warm-start and delay compensation use the
        true sent value, not the pre-modification value.
        Only updates MPC state when MPC is the active regime.
        Ring buffer is always updated so it accurately tracks what was sent.
        """
        from control.regime_selector import ControlRegime
        regime = self._regime_selector.active_regime
        if regime in (ControlRegime.LINEAR_MPC, ControlRegime.NONLINEAR_MPC):
            self._last_steering_norm = VehicleController._command_to_mpc_norm(self, actual_steering)
        # Always push actual steering into ring buffer for Smith predictor (pop oldest, append newest)
        if self._steering_ring_buffer:
            self._steering_ring_buffer.pop(0)
            self._steering_ring_buffer.append(actual_steering)

    def reset(self):
        """Reset all controllers."""
        self.lateral_controller.reset()
        self.longitudinal_controller.reset()
        self._regime_selector.reset()
        if self._mpc_controller is not None:
            self._mpc_controller.reset()
        if self._nmpc_controller is not None:
            self._nmpc_controller.reset()
        self._last_steering_norm = 0.0
        self._last_mpc_steering = 0.0
        self._last_regime_steering = 0.0
        self._blend_partner_source = 'none'
        _mpc_cfg = self._full_config.get('trajectory', {}).get('mpc', {})
        _delay_frames = int(_mpc_cfg.get('mpc_delay_frames', 2))
        self._steering_ring_buffer = [0.0] * _delay_frames
