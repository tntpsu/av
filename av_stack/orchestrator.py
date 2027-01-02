"""
Main AV stack integration script.
Connects all components: perception, trajectory planning, and control.
"""
import time, math, sys, os, json, hashlib, subprocess
import numpy as np
from typing import Optional, Tuple
from pathlib import Path
import logging, yaml, cv2
from dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).parent.parent))

from control_trace import camera_source, source_context

from bridge.client import UnityBridgeClient
from perception.inference import LaneDetectionInference
from perception.lookahead_row import camera_pitch_up_rad, lookahead_row_px
from trajectory.inference import (
    TrajectoryPlanningInference, confidence_speed_scaling_enabled, stale_speed_hold_enabled, stale_speed_hold_limit,
)
from trajectory.speed_planner import SpeedPlanner, SpeedPlannerConfig
from trajectory.utils import (
    compute_curve_phase_scheduler, compute_reference_lookahead,
    compute_curve_anticipation_score, compute_dynamic_effective_horizon,
    apply_speed_horizon_guardrail, curvature_smoothing_alpha,
    resolve_curve_scheduler_mode, select_curvature_bin_limits,
    build_local_curve_reference, LOCAL_CURVE_REFERENCE_MODE_ACTIVE,
    LOCAL_CURVE_REFERENCE_MODE_BOUNDED,
)
from control.pid_controller import VehicleController
from control.acc_controller import ACCController, ACCParams
from control.radar_sensor import ForwardRadarSensor
from control.speed_governor import build_speed_governor, free_flow_target_speed, SpeedGovernorOutput
from trajectory.velocity_profiler import VelocityProfiler, VelocityProfilerConfig, VelocityProfile, posted_limits_from_track_config
from trajectory.lookahead_profiler import LookaheadProfiler, LookaheadProfilerConfig, LookaheadProfile
from control.regime_selector import ControlRegime
from data.recorder import DataRecorder
from data.traffic_actors import actor_array
from data.formats.data_format import (
    CameraFrame, VehicleState, ControlCommand,
    PerceptionOutput, TrajectoryOutput, RecordingFrame,
)
from sync_contract import (
    PACKET_COHERENCE_REASON_COMPONENT_AGE_BUDGET_EXCEEDED,
    PACKET_COHERENCE_REASON_FRONT_VEHICLE_FRAME_DELTA_BUDGET_EXCEEDED,
    PACKET_COHERENCE_REASON_FRONT_VEHICLE_TIME_DELTA_BUDGET_EXCEEDED,
    PACKET_COHERENCE_REASON_JOIN_WAIT_BUDGET_EXCEEDED,
    PACKET_COHERENCE_REASON_MISSING_COMPONENT_TIMESTAMP,
    PACKET_CONSUME_POLICY_FIFO_STRICT,
    PACKET_CONSUME_POLICY_FRESHEST_WITHIN_BUDGET,
    PACKET_CONSUME_POLICY_LATEST_DEBUG,
    PACKET_FALLBACK_MISSING_FRONT_CAMERA,
    PACKET_FALLBACK_MISSING_VEHICLE_STATE,
    PACKET_FALLBACK_NONE,
    PACKET_FALLBACK_PAYLOAD_AGE_BUDGET_EXCEEDED,
    PACKET_FALLBACK_PAYLOAD_STALE_TIMEOUT,
    PACKET_FALLBACK_PACKET_LEGACY_PATH,
    PACKET_FALLBACK_PACKET_QUEUE_OVERFLOW,
    PACKET_FALLBACK_PACKET_TIMEOUT,
    PACKET_MODE_LATEST_PARALLEL,
    PACKET_MODE_PACKET_FIFO_ACTIVE,
    PACKET_MODE_PACKET_SHADOW,
    POST_JUMP_REASON_NONE,
    POST_JUMP_REASON_TELEPORT_GUARD,
    TELEPORT_GUARD_REASON_NONE,
)

from av_stack.lane_gating import (
    clamp_lane_center_and_width, clamp_lane_line_deltas,
    apply_lane_ema_gating, apply_lane_alpha_beta_gating,
    finalize_reject_reason, is_lane_low_visibility,
    is_lane_low_visibility_at_lookahead, estimate_single_lane_pair,
    blend_lane_pair_with_previous, compute_lane_midpoint_clamp,
)
from av_stack.config import ControlConfig, TrajectoryConfig, SafetyConfig, load_config
from av_stack.speed_helpers import (
    _slew_limit_value, _apply_speed_limit_preview, _apply_curve_speed_preview,
    _preview_min_distance_allows_release, _apply_target_speed_slew,
    _apply_restart_ramp, _apply_steering_speed_guard,
    _classify_teleport_discontinuity,
)

log_dir = Path(__file__).parent.parent / 'tmp' / 'logs'
log_dir.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.ERROR,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(), logging.FileHandler(str(log_dir / 'av_stack.log'))]
)
logger = logging.getLogger(__name__)


def _segmentation_input_size_from_cfg(perception_cfg: dict) -> Tuple[int, int]:
    """Parse ``perception.segmentation_input_size`` as [height, width] for the seg net."""
    default: Tuple[int, int] = (320, 640)
    if not isinstance(perception_cfg, dict):
        return default
    raw = perception_cfg.get("segmentation_input_size")
    if raw is None:
        return default
    try:
        if isinstance(raw, (list, tuple)) and len(raw) == 2:
            h = int(raw[0])
            w = int(raw[1])
        else:
            logger.warning(
                "perception.segmentation_input_size must be [height, width]; got %r — using %s",
                raw,
                default,
            )
            return default
    except (TypeError, ValueError):
        logger.warning(
            "Invalid perception.segmentation_input_size %r — using %s", raw, default
        )
        return default
    if not (32 <= h <= 2048 and 32 <= w <= 2048):
        logger.warning(
            "perception.segmentation_input_size [%s, %s] out of range [32..2048]; using %s",
            h,
            w,
            default,
        )
        return default
    return (h, w)


@dataclass
class CurvatureContract:
    """Single-owner curvature selection contract for one frame."""

    primary_abs: float
    primary_source: str
    map_abs: Optional[float]
    gt_abs: Optional[float]
    lane_context_abs: Optional[float]
    preview_abs: Optional[float]
    map_health_ok: bool
    track_match_ok: bool
    diverged: bool
    map_authority_lost: bool
    divergence_abs: float
    selection_reason: str



def select_reference_curvature_sign(planner_curvature, heading, current_path_curvature, source='planner'):
    """Sign for reference_point['curvature'] (= curvature_primary_abs × sign). Returns ±1.0.

    'planner' (legacy): the planner's own reference curvature first, then the reference heading, then the GT/map path
    curvature. The planner's value is UNSIGNED (trajectory/inference.py takes abs), so this resolved to +1 on every
    recording before 2026-10-17 and every consumer of reference_point['curvature'] saw |κ|.
    'gt_map': the signed GT/map path curvature at the car first (Unity's GetPathCurvature, +left since the 2026-10-17
    axis fix, or the signed map profile), then the heading, then the planner. One convention (+left) for every consumer.
    """
    def _sgn(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return 0.0
        return float(np.sign(v)) if math.isfinite(v) and abs(v) > 1e-9 else 0.0
    order = ((current_path_curvature, heading, planner_curvature) if source == 'gt_map'
             else (planner_curvature, heading, current_path_curvature))
    for v in order:
        s = _sgn(v)
        if s != 0.0:
            return s
    return 1.0


def gt_lane_boundary_offroad(
    frame: str,
    at_car_cross_track_m,
    left_line_x_m,
    right_line_x_m,
    margin_m: float,
    fallback_half_width_m: float,
) -> Tuple[bool, bool, dict]:
    """Decide whether the car is off the GT lane boundary. Pure function so the frame choice is testable.

    T-SAFETY-ESTOP-FRAME (2026-10-15). `groundTruthLeft/RightLaneLineX` are computed by Unity AT THE LOOKAHEAD
    (6–8 m ahead, for visualizer/perception alignment — AVBridge.cs `GetLanePositionsAtLookahead`). On a tight
    curve the lane that far ahead is displaced by ~½·Ld²·κ plus heading (1.2–1.9 m at R15/R40), so a car that
    is centred AT THE CAR reads a lane line past the 0.05 m margin and the legacy check fired a false e-stop —
    once per run, same spot, in every LMPC-on-tight-curve run of 2026-10-15 (at-car −0.2 m, left line +0.1 m).
    Pure Pursuit escaped it only by running wide. Third instance of the metric-frame defect class (lateral
    scoring frame 09-28, ACC radar range 09-23).

    frame == 'at_car' (default): compare the at-car cross-track (+right; the scorer's truth,
      `groundTruthSelectedLaneCrossTrackRoadFrameAtCar`) against the lane half-width minus the margin. The
      half-width comes from the lookahead line SPACING (right − left), which stays correct when the offsets are
      displaced; falls back to `fallback_half_width_m` when the lines are unusable.
    frame == 'lookahead' (legacy kill-switch): the original line-position test.

    Returns (offroad_left, offroad_right, details).
    """
    details = {'frame': frame, 'half_width_m': None, 'at_car_cross_track_m': None}
    if frame == 'lookahead':
        if left_line_x_m is None or right_line_x_m is None:
            return False, False, details
        left = float(left_line_x_m); right = float(right_line_x_m)
        return (left > margin_m), (right < -margin_m), details
    # at_car
    if at_car_cross_track_m is None:
        return False, False, details
    d = float(at_car_cross_track_m)
    half = None
    if left_line_x_m is not None and right_line_x_m is not None:
        try:
            width = float(right_line_x_m) - float(left_line_x_m)
            if 1.0 <= width <= 10.0:        # sane lane width (m)
                half = 0.5 * width
        except (TypeError, ValueError):
            half = None
    if half is None:
        half = float(fallback_half_width_m)
    details['half_width_m'] = half
    details['at_car_cross_track_m'] = d
    limit = max(0.0, half - margin_m)
    return (d < -limit), (d > limit), details


def _curvature_map_authority_lost(
    map_curvature_abs: Optional[float], curvature_primary_source: str
) -> bool:
    """Map authority is lost only when map curvature exists but map is not primary."""
    return bool(map_curvature_abs is not None and str(curvature_primary_source) != "map_track")


class AVStack:
    """Main AV stack integrating all components."""
    
    def __init__(self, bridge_url: str = "http://localhost:8000",
                 model_path: Optional[str] = None,
                 record_data: bool = True,  # Enable by default for comprehensive logging
                 recording_dir: str = "data/recordings",
                 config_path: Optional[str] = None,
                 use_segmentation: bool = False,
                 segmentation_model_path: Optional[str] = None,
                 track_yaml_path: Optional[str] = None,
                 ego_initial_speed_mps: Optional[float] = None,
                 start_position_option: Optional[dict] = None):
        """
        Initialize AV stack.
        
        Args:
            bridge_url: URL of Unity bridge server
            model_path: Path to trained perception model
            record_data: Whether to record data (default: True for comprehensive logging)
            recording_dir: Directory for recordings
        """
        # Load configuration
        config = load_config(config_path)
        self._config_path = config_path
        control_cfg = config.get('control', {})
        trajectory_cfg = config.get('trajectory', {})
        safety_cfg = config.get('safety', {})
        perception_cfg = config.get("perception", {}) if isinstance(config, dict) else {}
        stack_cfg = config.get("stack", {}) if isinstance(config, dict) else {}

        _trust_proxy_env = bool(stack_cfg.get("bridge_trust_proxy_env", False))
        if os.environ.get("AV_BRIDGE_TRUST_PROXY_ENV", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            _trust_proxy_env = True

        # Bridge client
        self.bridge = UnityBridgeClient(
            bridge_url,
            use_raw_camera=bool(stack_cfg.get("use_raw_camera_transport", True)),
            async_trajectory_transport=bool(
                stack_cfg.get("async_trajectory_transport", True)
            ),
            trust_proxy_env=_trust_proxy_env,
        )
        self._parallel_vehicle_state_fetch = bool(
            stack_cfg.get("parallel_vehicle_state_fetch", True)
        )
        self.sync_packet_mode = str(
            stack_cfg.get("sync_packet_mode", PACKET_MODE_PACKET_SHADOW)
        )
        if self.sync_packet_mode == PACKET_MODE_PACKET_FIFO_ACTIVE:
            self._parallel_vehicle_state_fetch = False
        self.bridge.sync_packet_mode = self.sync_packet_mode
        self.last_processed_unity_frame_count = None
        self.last_consumed_sync_packet_id = None
        self.last_consumed_sync_packet_unity_frame = None
        self.post_jump_reason_code = POST_JUMP_REASON_NONE
        self._sync_packet_active_allow_legacy_fallback = bool(
            stack_cfg.get("sync_packet_active_allow_legacy_fallback", True)
        )
        self._sync_packet_active_resync_max_discards = int(
            stack_cfg.get("sync_packet_active_resync_max_discards", 8)
        )
        self._sync_packet_consume_policy = str(
            stack_cfg.get(
                "sync_packet_consume_policy",
                PACKET_CONSUME_POLICY_FRESHEST_WITHIN_BUDGET,
            )
        )
        self._sync_packet_payload_max_age_ms = float(
            stack_cfg.get("sync_packet_payload_max_age_ms", 250.0)
        )
        self._sync_packet_payload_warn_age_ms = float(
            stack_cfg.get("sync_packet_payload_warn_age_ms", 125.0)
        )
        self._sync_packet_payload_max_drain_count = int(
            stack_cfg.get("sync_packet_payload_max_drain_count", 128)
        )
        self._sync_packet_payload_allow_stale_debug = bool(
            stack_cfg.get("sync_packet_payload_allow_stale_debug", False)
        )

        # Consumer-side ingest: drain stale FIFO once, then overlap camera HTTP with the stack loop.
        if bool(stack_cfg.get("clear_bridge_camera_queue_on_start", True)):
            try:
                drained = self.bridge.drain_camera_queue("front_center")
                if drained is not None and drained > 0:
                    logger.info(
                        "[BRIDGE] Drained %d queued front camera frame(s) on stack start",
                        drained,
                    )
            except Exception as exc:
                logger.debug("drain_camera_queue skipped: %s", exc)
        if bool(stack_cfg.get("camera_prefetch", True)) and self.sync_packet_mode != PACKET_MODE_PACKET_FIFO_ACTIVE:
            self.bridge.start_camera_prefetch("front_center")
        
        # Perception
        seg_input_hw = _segmentation_input_size_from_cfg(perception_cfg)
        self.perception = LaneDetectionInference(
            model_path=model_path,
            use_gpu=bool(perception_cfg.get("use_gpu", True)),
            prefer_mps=bool(perception_cfg.get("prefer_mps", True)),
            segmentation_model_path=segmentation_model_path,
            segmentation_mode=use_segmentation,
            segmentation_input_size=seg_input_hw,
            segmentation_fit_min_row_ratio=float(
                perception_cfg.get("segmentation_fit_min_row_ratio", 0.45)
            ),
            segmentation_fit_max_row_ratio=float(
                perception_cfg.get("segmentation_fit_max_row_ratio", 0.75)
            ),
            lane_assignment=str(perception_cfg.get("lane_assignment", "class_median") or "class_median"),   # T-PERC-LANE-ASSIGNMENT 2026-12-03
            segmentation_ransac_enabled=bool(
                perception_cfg.get("segmentation_ransac_enabled", False)
            ),
            segmentation_ransac_residual_px=float(
                perception_cfg.get("segmentation_ransac_residual_px", 6.0)
            ),
            segmentation_ransac_min_inliers=int(
                perception_cfg.get("segmentation_ransac_min_inliers", 10)
            ),
            segmentation_ransac_max_trials=int(
                perception_cfg.get("segmentation_ransac_max_trials", 40)
            ),
            model_fallback_confidence_hard_threshold=float(
                perception_cfg.get("model_fallback_confidence_hard_threshold", 0.1)
            ),
            model_fallback_zero_lane_confidence_threshold=float(
                perception_cfg.get("model_fallback_zero_lane_confidence_threshold", 0.6)
            ),
        )
        
        # Trajectory planning - Load from config
        lateral_cfg = control_cfg.get('lateral', {})
        longitudinal_cfg = control_cfg.get('longitudinal', {})
        
        self.trajectory_planner = TrajectoryPlanningInference(
            planner_type="rule_based",
            confidence_speed_scaling_enabled=confidence_speed_scaling_enabled(trajectory_cfg),
            lookahead_distance=trajectory_cfg.get('lookahead_distance', 20.0),
            target_speed=trajectory_cfg.get('target_speed', 8.0),
            image_width=trajectory_cfg.get('image_width', 640.0),
            image_height=trajectory_cfg.get('image_height', 480.0),
            reference_smoothing=trajectory_cfg.get('reference_smoothing', 0.95),  # Increased to 0.95
            lane_smoothing_alpha=trajectory_cfg.get('lane_smoothing_alpha', 0.7),  # NEW: Lane coefficient smoothing
            lane_position_smoothing_alpha=trajectory_cfg.get('lane_position_smoothing_alpha', 0.1),
            ref_point_jump_clamp_x=trajectory_cfg.get('ref_point_jump_clamp_x', 0.0),
            ref_point_jump_clamp_heading=trajectory_cfg.get('ref_point_jump_clamp_heading', 0.0),
            reference_x_max_abs=trajectory_cfg.get('reference_x_max_abs', 0.0),
            camera_fov=trajectory_cfg.get('camera_fov', 75.0),
            camera_height=trajectory_cfg.get('camera_height', 1.2),
            bias_correction_threshold=trajectory_cfg.get('bias_correction_threshold', 10.0),
            camera_offset_x=trajectory_cfg.get('camera_offset_x', 0.0),  # NEW: Camera offset correction
            distance_scaling_factor=trajectory_cfg.get('distance_scaling_factor', 0.875),  # NEW: Distance scaling (7/8 = 0.875)
            target_lane=trajectory_cfg.get('target_lane', 'center'),
            target_lane_width_m=trajectory_cfg.get('target_lane_width_m', 0.0),
            ref_sign_flip_threshold=trajectory_cfg.get('ref_sign_flip_threshold', 0.0),
            ref_x_rate_limit=trajectory_cfg.get('ref_x_rate_limit', 0.0),
            ref_x_rate_limit_turn_heading_min_abs_rad=trajectory_cfg.get(
                'ref_x_rate_limit_turn_heading_min_abs_rad', 0.08
            ),
            ref_x_rate_limit_turn_scale_max=trajectory_cfg.get(
                'ref_x_rate_limit_turn_scale_max', 2.5
            ),
            ref_sign_flip_disable_on_turn=bool(
                trajectory_cfg.get('ref_sign_flip_disable_on_turn', True)
            ),
            ref_sign_flip_disable_heading_min_abs_rad=float(
                trajectory_cfg.get('ref_sign_flip_disable_heading_min_abs_rad', 0.03)
            ),
            ref_x_rate_limit_precurve_enabled=bool(
                trajectory_cfg.get('ref_x_rate_limit_precurve_enabled', True)
            ),
            ref_x_rate_limit_precurve_heading_min_abs_rad=float(
                trajectory_cfg.get('ref_x_rate_limit_precurve_heading_min_abs_rad', 0.03)
            ),
            ref_x_rate_limit_precurve_scale_max=float(
                trajectory_cfg.get('ref_x_rate_limit_precurve_scale_max', 4.0)
            ),
            multi_lookahead_enabled=trajectory_cfg.get('multi_lookahead_enabled', False),
            multi_lookahead_far_scale=trajectory_cfg.get('multi_lookahead_far_scale', 1.5),
            multi_lookahead_blend_alpha=trajectory_cfg.get('multi_lookahead_blend_alpha', 0.35),
            multi_lookahead_curvature_threshold=trajectory_cfg.get(
                'multi_lookahead_curvature_threshold', 0.01
            ),
            multi_lookahead_curve_heading_smoothing_alpha=trajectory_cfg.get(
                'multi_lookahead_curve_heading_smoothing_alpha',
                trajectory_cfg.get('reference_smoothing', 0.95),
            ),
            multi_lookahead_curve_heading_min_abs_rad=trajectory_cfg.get(
                'multi_lookahead_curve_heading_min_abs_rad', 0.05
            ),
            traj_heading_zero_gate_center_a_on_abs_max=trajectory_cfg.get(
                'traj_heading_zero_gate_center_a_on_abs_max', 0.004
            ),
            traj_heading_zero_gate_center_a_off_abs_max=trajectory_cfg.get(
                'traj_heading_zero_gate_center_a_off_abs_max', 0.008
            ),
            traj_heading_zero_gate_heading_on_abs_rad=trajectory_cfg.get(
                'traj_heading_zero_gate_heading_on_abs_rad', 0.035
            ),
            traj_heading_zero_gate_heading_off_abs_rad=trajectory_cfg.get(
                'traj_heading_zero_gate_heading_off_abs_rad', 0.061
            ),
            traj_heading_zero_gate_curvature_preview_off_threshold=trajectory_cfg.get(
                'traj_heading_zero_gate_curvature_preview_off_threshold', 0.002
            ),
            traj_heading_zero_gate_release_far_preview_enabled=bool(
                trajectory_cfg.get('traj_heading_zero_gate_release_far_preview_enabled', True)
            ),
            traj_heading_zero_gate_far_preview_phase_min=float(
                trajectory_cfg.get('traj_heading_zero_gate_far_preview_phase_min', 0.06)
            ),
            traj_heading_zero_gate_release_on_scheduler_entry_commit=bool(
                trajectory_cfg.get('traj_heading_zero_gate_release_on_scheduler_entry_commit', True)
            ),
            traj_heading_zero_gate_time_to_curve_release_s=float(
                trajectory_cfg.get('traj_heading_zero_gate_time_to_curve_release_s', 1.35)
            ),
            traj_heading_zero_gate_proportional_enabled=bool(
                trajectory_cfg.get('traj_heading_zero_gate_proportional_enabled', False)
            ),
            center_spline_enabled=trajectory_cfg.get('center_spline_enabled', False),
            center_spline_degree=trajectory_cfg.get('center_spline_degree', 2),
            center_spline_samples=trajectory_cfg.get('center_spline_samples', 20),
            center_spline_alpha=trajectory_cfg.get('center_spline_alpha', 0.7),
            x_clip_enabled=trajectory_cfg.get('x_clip_enabled', True),
            x_clip_limit_m=trajectory_cfg.get('x_clip_limit_m', 10.0),
            trajectory_eval_y_min_ratio=trajectory_cfg.get('trajectory_eval_y_min_ratio', 0.0),
            centerline_midpoint_mode=trajectory_cfg.get('centerline_midpoint_mode', 'pointwise'),
            projection_model=trajectory_cfg.get('projection_model', 'legacy'),
            calibrated_fx_px=trajectory_cfg.get('calibrated_fx_px', 0.0),
            calibrated_fy_px=trajectory_cfg.get('calibrated_fy_px', 0.0),
            calibrated_cx_px=trajectory_cfg.get('calibrated_cx_px', 0.0),
            calibrated_cy_px=trajectory_cfg.get('calibrated_cy_px', 0.0),
            dynamic_effective_horizon_farfield_scale_min=trajectory_cfg.get(
                'dynamic_effective_horizon_farfield_scale_min', 0.85
            ),
            far_band_contribution_cap_enabled=trajectory_cfg.get(
                'far_band_contribution_cap_enabled', True
            ),
            far_band_contribution_cap_start_m=trajectory_cfg.get(
                'far_band_contribution_cap_start_m', 12.0
            ),
            far_band_contribution_cap_gain=trajectory_cfg.get(
                'far_band_contribution_cap_gain', 0.35
            ),
            heading_zero_quad_threshold=trajectory_cfg.get(
                'heading_zero_quad_threshold', 0.005
            ),
            heading_zero_curvature_guard=trajectory_cfg.get(
                'heading_zero_curvature_guard', 0.002
            ),
            direct_reference_curvature_gain=trajectory_cfg.get(
                'direct_reference_curvature_gain', 1.2
            ),
            smoothing_alpha_curve_reduction=trajectory_cfg.get(
                'smoothing_alpha_curve_reduction', 0.15
            ),
            ref_x_rate_limit_curvature_min=trajectory_cfg.get(
                'ref_x_rate_limit_curvature_min', 0.003
            ),
            ref_x_rate_limit_curvature_scale_max=trajectory_cfg.get(
                'ref_x_rate_limit_curvature_scale_max', 3.0
            ),
        )
        
        # Control - Load from config
        lateral_kp = lateral_cfg.get('kp', 0.3)
        lateral_ki = lateral_cfg.get('ki', 0.0)
        lateral_kd = lateral_cfg.get('kd', 0.1)
        speed_planner_cfg = trajectory_cfg.get('speed_planner', {})
        longitudinal_max_accel = float(
            longitudinal_cfg.get('max_accel', speed_planner_cfg.get('max_accel', 2.5))
        )
        longitudinal_max_decel = float(
            longitudinal_cfg.get('max_decel', speed_planner_cfg.get('max_decel', 3.0))
        )
        longitudinal_max_jerk = float(
            longitudinal_cfg.get('max_jerk', speed_planner_cfg.get('max_jerk', 2.0))
        )
        
        # Log controller parameters for debugging
        logger.info(f"[CONTROLLER] Lateral control parameters: kp={lateral_kp}, ki={lateral_ki}, kd={lateral_kd}")
        
        self.controller = VehicleController(
            lateral_kp=lateral_kp,
            lateral_ki=lateral_ki,
            lateral_kd=lateral_kd,
            longitudinal_kp=longitudinal_cfg.get('kp', 0.3),
            longitudinal_ki=longitudinal_cfg.get('ki', 0.05),
            longitudinal_kd=longitudinal_cfg.get('kd', 0.02),
            lookahead_distance=trajectory_cfg.get('reference_lookahead', 8.0),
            target_speed=longitudinal_cfg.get('target_speed', 8.0),
            max_speed=safety_cfg.get('max_speed', 10.0),
            throttle_rate_limit=longitudinal_cfg.get('throttle_rate_limit', 0.08),
            brake_rate_limit=longitudinal_cfg.get('brake_rate_limit', 0.15),
            throttle_smoothing_alpha=longitudinal_cfg.get('throttle_smoothing_alpha', 0.6),
            speed_smoothing_alpha=longitudinal_cfg.get('speed_smoothing', 0.6),
            min_throttle_when_accel=longitudinal_cfg.get('min_throttle_when_accel', 0.0),
            longitudinal_max_accel=longitudinal_max_accel,
            longitudinal_max_decel=longitudinal_max_decel,
            longitudinal_max_jerk=longitudinal_max_jerk,
            longitudinal_accel_feedforward_gain=longitudinal_cfg.get('accel_feedforward_gain', 1.0),
            longitudinal_decel_feedforward_gain=longitudinal_cfg.get('decel_feedforward_gain', 1.0),
            longitudinal_speed_for_jerk_alpha=longitudinal_cfg.get('speed_for_jerk_alpha', 0.7),
            longitudinal_jerk_error_min=longitudinal_cfg.get('jerk_error_min', 0.5),
            longitudinal_jerk_error_max=longitudinal_cfg.get('jerk_error_max', 3.0),
            longitudinal_max_jerk_min=longitudinal_cfg.get('max_jerk_min', longitudinal_max_jerk),
            longitudinal_max_jerk_max=longitudinal_cfg.get('max_jerk_max', max(longitudinal_max_jerk, 6.0)),
            longitudinal_jerk_cooldown_frames=int(longitudinal_cfg.get('jerk_cooldown_frames', 0)),
            longitudinal_jerk_cooldown_scale=float(longitudinal_cfg.get('jerk_cooldown_scale', 0.6)),
            longitudinal_grade_ff_gain=float(longitudinal_cfg.get('grade_ff_gain', 1.0)),
            longitudinal_standstill_hold_enabled=bool(longitudinal_cfg.get('standstill_hold_enabled', False)),
            longitudinal_standstill_hold_speed_mps=float(longitudinal_cfg.get('standstill_hold_speed_mps', 0.3)),
            longitudinal_standstill_hold_brake=float(longitudinal_cfg.get('standstill_hold_brake', 0.2)),
            longitudinal_min_throttle_hold=float(longitudinal_cfg.get('min_throttle_hold', 0.12)),
            longitudinal_min_throttle_hold_speed=float(
                longitudinal_cfg.get('min_throttle_hold_speed', 4.0)
            ),
            longitudinal_speed_error_to_accel_gain=float(longitudinal_cfg.get('speed_error_to_accel_gain', 0.5)),
            longitudinal_speed_error_deadband=float(longitudinal_cfg.get('speed_error_deadband', 0.0)),
            longitudinal_speed_error_gain_under=longitudinal_cfg.get('speed_error_gain_under'),
            longitudinal_speed_error_gain_over=longitudinal_cfg.get('speed_error_gain_over'),
            longitudinal_overspeed_accel_zero_threshold=float(
                longitudinal_cfg.get('overspeed_accel_zero_threshold', 0.0)
            ),
            longitudinal_overspeed_brake_threshold=float(
                longitudinal_cfg.get('overspeed_brake_threshold', 0.3)
            ),
            longitudinal_overspeed_brake_min=float(
                longitudinal_cfg.get('overspeed_brake_min', 0.02)
            ),
            longitudinal_overspeed_brake_max=float(
                longitudinal_cfg.get('overspeed_brake_max', 0.2)
            ),
            longitudinal_overspeed_brake_gain=float(
                longitudinal_cfg.get('overspeed_brake_gain', 0.2)
            ),
            longitudinal_accel_mode_threshold=float(longitudinal_cfg.get('accel_mode_threshold', 0.2)),
            longitudinal_decel_mode_threshold=float(longitudinal_cfg.get('decel_mode_threshold', 0.2)),
            longitudinal_speed_error_accel_threshold=float(longitudinal_cfg.get('speed_error_accel_threshold', 0.2)),
            longitudinal_speed_error_brake_threshold=float(longitudinal_cfg.get('speed_error_brake_threshold', -0.2)),
            longitudinal_mode_switch_min_time=float(longitudinal_cfg.get('mode_switch_min_time', 0.4)),
            longitudinal_coast_hold_seconds=float(longitudinal_cfg.get('coast_hold_seconds', 0.5)),
            longitudinal_coast_throttle_kp=float(longitudinal_cfg.get('coast_throttle_kp', 0.1)),
            longitudinal_coast_throttle_max=float(longitudinal_cfg.get('coast_throttle_max', 0.12)),
            longitudinal_straight_throttle_cap=float(longitudinal_cfg.get('straight_throttle_cap', 0.45)),
            longitudinal_straight_curvature_threshold=float(
                longitudinal_cfg.get('straight_curvature_threshold', 0.003)
            ),
            longitudinal_accel_tracking_enabled=bool(longitudinal_cfg.get('accel_tracking_enabled', True)),
            longitudinal_accel_tracking_error_scale=float(
                longitudinal_cfg.get('accel_tracking_error_scale', 1.0)
            ),
            longitudinal_accel_pid_kp=float(longitudinal_cfg.get('accel_pid_kp', 0.4)),
            longitudinal_accel_pid_ki=float(longitudinal_cfg.get('accel_pid_ki', 0.05)),
            longitudinal_accel_pid_kd=float(longitudinal_cfg.get('accel_pid_kd', 0.02)),
            longitudinal_throttle_curve_gamma=float(
                longitudinal_cfg.get('throttle_curve_gamma', 1.0)
            ),
            longitudinal_throttle_curve_min=float(
                longitudinal_cfg.get('throttle_curve_min', 0.0)
            ),
            longitudinal_speed_drag_gain=float(
                longitudinal_cfg.get('speed_drag_gain', 0.0)
            ),
            longitudinal_accel_target_smoothing_alpha=float(
                longitudinal_cfg.get('accel_target_smoothing_alpha', 0.6)
            ),
            longitudinal_continuous_accel_control=bool(
                longitudinal_cfg.get('continuous_accel_control', False)
            ),
            longitudinal_continuous_accel_deadband=float(
                longitudinal_cfg.get('continuous_accel_deadband', 0.05)
            ),
            longitudinal_startup_ramp_seconds=float(
                longitudinal_cfg.get('startup_ramp_seconds', 2.5)
            ),
            longitudinal_startup_accel_limit=float(
                longitudinal_cfg.get('startup_accel_limit', 1.2)
            ),
            longitudinal_startup_speed_threshold=float(
                longitudinal_cfg.get('startup_speed_threshold', 2.0)
            ),
            longitudinal_startup_throttle_cap=float(
                longitudinal_cfg.get('startup_throttle_cap', 0.0)
            ),
            longitudinal_startup_disable_accel_feedforward=bool(
                longitudinal_cfg.get('startup_disable_accel_feedforward', True)
            ),
            longitudinal_low_speed_accel_limit=float(
                longitudinal_cfg.get('low_speed_accel_limit', 0.0)
            ),
            longitudinal_low_speed_speed_threshold=float(
                longitudinal_cfg.get('low_speed_speed_threshold', 0.0)
            ),
            longitudinal_limiter_transition_enabled=bool(
                longitudinal_cfg.get('limiter_transition_enabled', False)
            ),
            longitudinal_limiter_transition_hold_frames=int(
                longitudinal_cfg.get('limiter_transition_hold_frames', 3)
            ),
            longitudinal_limiter_transition_smoothing_alpha=float(
                longitudinal_cfg.get('limiter_transition_smoothing_alpha', 0.25)
            ),
            longitudinal_acc_jerk_cooldown_bypass_states=tuple(
                longitudinal_cfg.get('acc_jerk_cooldown_bypass_states', ()) or ()
            ),
            longitudinal_accel_tracking_measured_accel_source=str(
                longitudinal_cfg.get('accel_tracking_measured_accel_source', 'cross_filter_legacy')
            ),
            longitudinal_speed_loop_mode=str(longitudinal_cfg.get('speed_loop_mode', 'legacy_bias')),
            longitudinal_speed_loop_tau_s=float(longitudinal_cfg.get('speed_loop_tau_s', 1.5)),
            longitudinal_speed_loop_ki=float(longitudinal_cfg.get('speed_loop_ki', 0.05)),
            longitudinal_speed_loop_integral_limit_mps2=float(longitudinal_cfg.get('speed_loop_integral_limit_mps2', 0.3)),
            longitudinal_speed_loop_max_mps2=float(longitudinal_cfg.get('speed_loop_max_mps2', 0.6)),
            longitudinal_measured_jerk_cap_enabled=bool(
                longitudinal_cfg.get('measured_jerk_cap_enabled', True)
            ),
            longitudinal_limiter_transition_hysteresis=float(
                longitudinal_cfg.get('limiter_transition_hysteresis', 0.05)
            ),
            max_steering=lateral_cfg.get('max_steering', 0.5),
            lateral_deadband=lateral_cfg.get('deadband', 0.02),
            lateral_heading_weight=lateral_cfg.get('heading_weight', 0.5),
            lateral_lateral_weight=lateral_cfg.get('lateral_weight', 0.5),
            lateral_error_clip=lateral_cfg.get('error_clip', np.pi / 4),
            lateral_integral_limit=lateral_cfg.get('integral_limit', 0.10),  # FIXED: Read from config (default 0.10)
            steering_smoothing_alpha=lateral_cfg.get('steering_smoothing_alpha', 0.7),
            curve_feedforward_gain=lateral_cfg.get('curve_feedforward_gain', 1.0),
            curve_feedforward_threshold=lateral_cfg.get('curve_feedforward_threshold', 0.02),
            curve_feedforward_gain_min=lateral_cfg.get('curve_feedforward_gain_min', 1.0),
            curve_feedforward_gain_max=lateral_cfg.get('curve_feedforward_gain_max', 1.0),
            curve_feedforward_curvature_min=lateral_cfg.get('curve_feedforward_curvature_min', 0.005),
            curve_feedforward_curvature_max=lateral_cfg.get('curve_feedforward_curvature_max', 0.03),
            curve_feedforward_curvature_clamp=lateral_cfg.get('curve_feedforward_curvature_clamp', 0.03),
            curve_feedforward_bins=lateral_cfg.get('curve_feedforward_bins', []),
            curvature_scale_factor=lateral_cfg.get('curvature_scale_factor', 1.0),
            curvature_scale_threshold=lateral_cfg.get('curvature_scale_threshold', 0.0005),
            curvature_smoothing_alpha=lateral_cfg.get('curvature_smoothing_alpha', 0.7),
            curvature_transition_threshold=lateral_cfg.get('curvature_transition_threshold', 0.01),
            curvature_transition_alpha=lateral_cfg.get('curvature_transition_alpha', 0.3),
            straight_curvature_threshold=lateral_cfg.get('straight_curvature_threshold', 0.01),
            curve_upcoming_enter_threshold=float(
                lateral_cfg.get('curve_upcoming_enter_threshold', 0.012)
            ),
            curve_upcoming_exit_threshold=float(
                lateral_cfg.get('curve_upcoming_exit_threshold', 0.009)
            ),
            curve_upcoming_on_frames=int(lateral_cfg.get('curve_upcoming_on_frames', 2)),
            curve_upcoming_off_frames=int(lateral_cfg.get('curve_upcoming_off_frames', 2)),
            curve_phase_use_distance_track=bool(
                lateral_cfg.get('curve_phase_use_distance_track', False)
            ),
            curve_phase_track_name=lateral_cfg.get('curve_phase_track_name'),
            curve_phase_use_preview_curvature=bool(
                lateral_cfg.get('curve_phase_use_preview_curvature', True)
            ),
            curve_phase_preview_enter_threshold=lateral_cfg.get(
                'curve_phase_preview_enter_threshold'
            ),
            curve_phase_preview_exit_threshold=lateral_cfg.get(
                'curve_phase_preview_exit_threshold'
            ),
            curve_phase_preview_on_frames=int(
                lateral_cfg.get('curve_phase_preview_on_frames', 1)
            ),
            curve_phase_preview_off_frames=int(
                lateral_cfg.get('curve_phase_preview_off_frames', 2)
            ),
            curve_at_car_distance_min_m=float(
                lateral_cfg.get('curve_at_car_distance_min_m', 0.0)
            ),
            curve_intent_single_owner_mode=bool(
                lateral_cfg.get('curve_intent_single_owner_mode', True)
            ),
            curve_intent_commit_watchdog_frames=int(
                lateral_cfg.get('curve_intent_commit_watchdog_frames', 45)
            ),
            curve_intent_commit_watchdog_exit_curvature=lateral_cfg.get(
                'curve_intent_commit_watchdog_exit_curvature'
            ),
            curve_intent_startup_ignore_frames=int(
                lateral_cfg.get('curve_intent_startup_ignore_frames', 0)
            ),
            curve_intent_arm_preview_min=float(
                lateral_cfg.get('curve_intent_arm_preview_min', 0.0)
            ),
            curve_intent_arm_rise_min=float(
                lateral_cfg.get('curve_intent_arm_rise_min', 0.0)
            ),
            curve_intent_arm_distance_time_headway_s=float(
                lateral_cfg.get('curve_intent_arm_distance_time_headway_s', 999.0)
            ),
            curve_intent_arm_distance_min_m=float(
                lateral_cfg.get('curve_intent_arm_distance_min_m', 0.0)
            ),
            curve_intent_arm_distance_max_m=float(
                lateral_cfg.get('curve_intent_arm_distance_max_m', 1000000.0)
            ),
            curve_intent_rearm_exit_hysteresis=float(
                lateral_cfg.get('curve_intent_rearm_exit_hysteresis', 0.0)
            ),
            curve_intent_rearm_min_frames=int(
                lateral_cfg.get('curve_intent_rearm_min_frames', 0)
            ),
            curve_intent_max_commit_frames=int(
                lateral_cfg.get('curve_intent_max_commit_frames', 0)
            ),
            curve_intent_force_straight_hold_frames=int(
                lateral_cfg.get('curve_intent_force_straight_hold_frames', 0)
            ),
            road_curve_enter_threshold=lateral_cfg.get('road_curve_enter_threshold'),
            road_curve_exit_threshold=lateral_cfg.get('road_curve_exit_threshold'),
            road_straight_hold_invalid_frames=int(
                lateral_cfg.get('road_straight_hold_invalid_frames', 6)
            ),
            steering_rate_curvature_min=lateral_cfg.get('steering_rate_curvature_min', 0.005),
            steering_rate_curvature_max=lateral_cfg.get('steering_rate_curvature_max', 0.03),
            steering_rate_scale_min=lateral_cfg.get('steering_rate_scale_min', 0.5),
            steering_rate_limit_transition_enabled=bool(
                lateral_cfg.get('steering_rate_limit_transition_enabled', False)
            ),
            steering_rate_limit_transition_alpha=float(
                lateral_cfg.get('steering_rate_limit_transition_alpha', 0.25)
            ),
            steering_rate_limit_transition_hysteresis=float(
                lateral_cfg.get('steering_rate_limit_transition_hysteresis', 0.005)
            ),
            curve_rate_floor_moderate_error=lateral_cfg.get('curve_rate_floor_moderate_error', 0.20),
            curve_rate_floor_large_error=lateral_cfg.get('curve_rate_floor_large_error', 0.24),
            straight_sign_flip_error_threshold=lateral_cfg.get('straight_sign_flip_error_threshold', 0.02),
            straight_sign_flip_rate=lateral_cfg.get('straight_sign_flip_rate', 0.2),
            straight_sign_flip_frames=lateral_cfg.get('straight_sign_flip_frames', 6),
            steering_jerk_limit=lateral_cfg.get('steering_jerk_limit', 0.0),
            steering_jerk_curve_scale_max=lateral_cfg.get('steering_jerk_curve_scale_max', 1.0),
            steering_jerk_curve_min=lateral_cfg.get('steering_jerk_curve_min', 0.003),
            steering_jerk_curve_max=lateral_cfg.get('steering_jerk_curve_max', 0.015),
            curve_entry_assist_enabled=bool(lateral_cfg.get('curve_entry_assist_enabled', False)),
            curve_entry_assist_error_min=float(lateral_cfg.get('curve_entry_assist_error_min', 0.30)),
            curve_entry_assist_heading_error_min=float(
                lateral_cfg.get('curve_entry_assist_heading_error_min', 0.10)
            ),
            curve_entry_assist_curvature_min=float(
                lateral_cfg.get('curve_entry_assist_curvature_min', 0.010)
            ),
            curve_entry_assist_rate_boost=float(lateral_cfg.get('curve_entry_assist_rate_boost', 1.15)),
            curve_entry_assist_jerk_boost=float(lateral_cfg.get('curve_entry_assist_jerk_boost', 1.10)),
            curve_entry_assist_max_frames=int(lateral_cfg.get('curve_entry_assist_max_frames', 18)),
            curve_entry_assist_watchdog_rate_delta_max=float(
                lateral_cfg.get('curve_entry_assist_watchdog_rate_delta_max', 0.22)
            ),
            curve_entry_assist_rearm_frames=int(lateral_cfg.get('curve_entry_assist_rearm_frames', 20)),
            curve_entry_schedule_enabled=bool(
                lateral_cfg.get('curve_entry_schedule_enabled', False)
            ),
            curve_entry_schedule_frames=int(
                lateral_cfg.get('curve_entry_schedule_frames', 18)
            ),
            curve_entry_schedule_min_rate=float(
                lateral_cfg.get('curve_entry_schedule_min_rate', 0.22)
            ),
            curve_entry_schedule_min_jerk=float(
                lateral_cfg.get('curve_entry_schedule_min_jerk', 0.14)
            ),
            curve_entry_schedule_min_hold_frames=int(
                lateral_cfg.get('curve_entry_schedule_min_hold_frames', 12)
            ),
            curve_entry_schedule_min_curve_progress_ratio=float(
                lateral_cfg.get('curve_entry_schedule_min_curve_progress_ratio', 0.20)
            ),
            curve_entry_schedule_fallback_only_when_dynamic=bool(
                lateral_cfg.get('curve_entry_schedule_fallback_only_when_dynamic', False)
            ),
            curve_entry_schedule_fallback_deficit_frames=int(
                lateral_cfg.get('curve_entry_schedule_fallback_deficit_frames', 6)
            ),
            curve_entry_schedule_fallback_rate_deficit_min=float(
                lateral_cfg.get('curve_entry_schedule_fallback_rate_deficit_min', 0.03)
            ),
            curve_entry_schedule_fallback_rearm_cooldown_frames=int(
                lateral_cfg.get('curve_entry_schedule_fallback_rearm_cooldown_frames', 18)
            ),
            curve_entry_schedule_handoff_transfer_ratio=float(
                lateral_cfg.get('curve_entry_schedule_handoff_transfer_ratio', 0.65)
            ),
            curve_entry_schedule_handoff_error_fall=float(
                lateral_cfg.get('curve_entry_schedule_handoff_error_fall', 0.03)
            ),
            dynamic_curve_authority_enabled=bool(
                lateral_cfg.get('dynamic_curve_authority_enabled', True)
            ),
            dynamic_curve_rate_deficit_deadband=float(
                lateral_cfg.get('dynamic_curve_rate_deficit_deadband', 0.01)
            ),
            dynamic_curve_rate_boost_gain=float(
                lateral_cfg.get('dynamic_curve_rate_boost_gain', 1.0)
            ),
            dynamic_curve_rate_boost_max=float(
                lateral_cfg.get('dynamic_curve_rate_boost_max', 0.30)
            ),
            dynamic_curve_jerk_boost_gain=float(
                lateral_cfg.get('dynamic_curve_jerk_boost_gain', 4.0)
            ),
            dynamic_curve_jerk_boost_max_factor=float(
                lateral_cfg.get('dynamic_curve_jerk_boost_max_factor', 3.5)
            ),
            dynamic_curve_hard_clip_boost_gain=float(
                lateral_cfg.get('dynamic_curve_hard_clip_boost_gain', 1.0)
            ),
            dynamic_curve_hard_clip_boost_max=float(
                lateral_cfg.get('dynamic_curve_hard_clip_boost_max', 0.12)
            ),
            dynamic_curve_entry_governor_enabled=bool(
                lateral_cfg.get('dynamic_curve_entry_governor_enabled', True)
            ),
            dynamic_curve_entry_governor_gain=float(
                lateral_cfg.get('dynamic_curve_entry_governor_gain', 1.2)
            ),
            dynamic_curve_entry_governor_max_scale=float(
                lateral_cfg.get('dynamic_curve_entry_governor_max_scale', 1.8)
            ),
            dynamic_curve_entry_governor_stale_floor_scale=float(
                lateral_cfg.get('dynamic_curve_entry_governor_stale_floor_scale', 1.15)
            ),
            dynamic_curve_entry_governor_exclusive_mode=bool(
                lateral_cfg.get('dynamic_curve_entry_governor_exclusive_mode', True)
            ),
            dynamic_curve_entry_governor_anticipatory_enabled=bool(
                lateral_cfg.get('dynamic_curve_entry_governor_anticipatory_enabled', True)
            ),
            dynamic_curve_entry_governor_upcoming_phase_weight=float(
                lateral_cfg.get('dynamic_curve_entry_governor_upcoming_phase_weight', 0.55)
            ),
            dynamic_curve_authority_precurve_enabled=bool(
                lateral_cfg.get('dynamic_curve_authority_precurve_enabled', True)
            ),
            dynamic_curve_authority_precurve_scale=float(
                lateral_cfg.get('dynamic_curve_authority_precurve_scale', 0.8)
            ),
            dynamic_curve_single_owner_mode=bool(
                lateral_cfg.get('dynamic_curve_single_owner_mode', True)
            ),
            dynamic_curve_single_owner_min_rate=float(
                lateral_cfg.get('dynamic_curve_single_owner_min_rate', 0.22)
            ),
            dynamic_curve_single_owner_min_jerk=float(
                lateral_cfg.get('dynamic_curve_single_owner_min_jerk', 0.6)
            ),
            dynamic_curve_comfort_lat_accel_comfort_max_g=float(
                lateral_cfg.get('dynamic_curve_comfort_lat_accel_comfort_max_g', 0.18)
            ),
            dynamic_curve_comfort_lat_accel_peak_max_g=float(
                lateral_cfg.get('dynamic_curve_comfort_lat_accel_peak_max_g', 0.25)
            ),
            dynamic_curve_comfort_lat_jerk_comfort_max_gps=float(
                lateral_cfg.get('dynamic_curve_comfort_lat_jerk_comfort_max_gps', 0.30)
            ),
            dynamic_curve_lat_jerk_smoothing_alpha=float(
                lateral_cfg.get('dynamic_curve_lat_jerk_smoothing_alpha', 0.25)
            ),
            dynamic_curve_lat_jerk_soft_start_ratio=float(
                lateral_cfg.get('dynamic_curve_lat_jerk_soft_start_ratio', 0.60)
            ),
            dynamic_curve_lat_jerk_soft_floor_scale=float(
                lateral_cfg.get('dynamic_curve_lat_jerk_soft_floor_scale', 0.35)
            ),
            dynamic_curve_speed_low_mps=float(
                lateral_cfg.get('dynamic_curve_speed_low_mps', 4.0)
            ),
            dynamic_curve_speed_high_mps=float(
                lateral_cfg.get('dynamic_curve_speed_high_mps', 10.0)
            ),
            dynamic_curve_speed_boost_max_scale=float(
                lateral_cfg.get('dynamic_curve_speed_boost_max_scale', 1.4)
            ),
            turn_feasibility_governor_enabled=bool(
                lateral_cfg.get('turn_feasibility_governor_enabled', True)
            ),
            turn_feasibility_curvature_min=float(
                lateral_cfg.get('turn_feasibility_curvature_min', 0.002)
            ),
            turn_feasibility_guardband_g=float(
                lateral_cfg.get('turn_feasibility_guardband_g', 0.015)
            ),
            turn_feasibility_use_peak_bound=bool(
                lateral_cfg.get('turn_feasibility_use_peak_bound', True)
            ),
            curve_unwind_policy_enabled=bool(
                lateral_cfg.get('curve_unwind_policy_enabled', False)
            ),
            curve_unwind_frames=int(
                lateral_cfg.get('curve_unwind_frames', 12)
            ),
            curve_unwind_rate_scale_start=float(
                lateral_cfg.get('curve_unwind_rate_scale_start', 1.0)
            ),
            curve_unwind_rate_scale_end=float(
                lateral_cfg.get('curve_unwind_rate_scale_end', 0.8)
            ),
            curve_unwind_jerk_scale_start=float(
                lateral_cfg.get('curve_unwind_jerk_scale_start', 1.0)
            ),
            curve_unwind_jerk_scale_end=float(
                lateral_cfg.get('curve_unwind_jerk_scale_end', 0.7)
            ),
            curve_unwind_integral_decay=float(
                lateral_cfg.get('curve_unwind_integral_decay', 0.85)
            ),
            curve_commit_mode_enabled=bool(
                lateral_cfg.get('curve_commit_mode_enabled', False)
            ),
            curve_commit_mode_max_frames=int(
                lateral_cfg.get('curve_commit_mode_max_frames', 20)
            ),
            curve_commit_mode_min_rate=float(
                lateral_cfg.get('curve_commit_mode_min_rate', 0.22)
            ),
            curve_commit_mode_min_jerk=float(
                lateral_cfg.get('curve_commit_mode_min_jerk', 0.14)
            ),
            curve_commit_mode_transfer_ratio_target=float(
                lateral_cfg.get('curve_commit_mode_transfer_ratio_target', 0.72)
            ),
            curve_commit_mode_error_fall=float(
                lateral_cfg.get('curve_commit_mode_error_fall', 0.03)
            ),
            curve_commit_mode_exit_consecutive_frames=int(
                lateral_cfg.get('curve_commit_mode_exit_consecutive_frames', 4)
            ),
            curve_commit_mode_retrigger_on_dynamic_deficit=bool(
                lateral_cfg.get('curve_commit_mode_retrigger_on_dynamic_deficit', True)
            ),
            curve_commit_mode_dynamic_deficit_frames=int(
                lateral_cfg.get('curve_commit_mode_dynamic_deficit_frames', 8)
            ),
            curve_commit_mode_dynamic_deficit_min=float(
                lateral_cfg.get('curve_commit_mode_dynamic_deficit_min', 0.03)
            ),
            curve_commit_mode_retrigger_cooldown_frames=int(
                lateral_cfg.get('curve_commit_mode_retrigger_cooldown_frames', 12)
            ),
            speed_gain_min_speed=lateral_cfg.get('speed_gain_min_speed', 4.0),
            speed_gain_max_speed=lateral_cfg.get('speed_gain_max_speed', 10.0),
            speed_gain_min=lateral_cfg.get('speed_gain_min', 1.0),
            speed_gain_max=lateral_cfg.get('speed_gain_max', 1.2),
            speed_gain_curvature_min=lateral_cfg.get('speed_gain_curvature_min', 0.002),
            speed_gain_curvature_max=lateral_cfg.get('speed_gain_curvature_max', 0.015),
            control_mode=lateral_cfg.get('control_mode', 'pid'),
            stanley_k=lateral_cfg.get('stanley_k', 1.0),
            stanley_soft_speed=lateral_cfg.get('stanley_soft_speed', 2.0),
            stanley_heading_weight=lateral_cfg.get('stanley_heading_weight', 1.0),
            stanley_curvature_ff_enabled=lateral_cfg.get('stanley_curvature_ff_enabled', False),
            stanley_wheelbase_m=lateral_cfg.get('stanley_wheelbase_m', 2.7),
            stanley_ff_slew_rate_rad=lateral_cfg.get('stanley_ff_slew_rate_rad', 0.05),
            stanley_cross_track_source_aware=lateral_cfg.get('stanley_cross_track_source_aware', False),
            stanley_output_units=lateral_cfg.get('stanley_output_units', 'normalized_legacy'),
            stanley_heading_source=lateral_cfg.get('stanley_heading_source', 'pp_heading_to_ref'),
            stanley_ff_plant_gain=lateral_cfg.get('stanley_ff_plant_gain', 1.0),
            stanley_ff_preview_tau_s=lateral_cfg.get('stanley_ff_preview_tau_s', 0.0),
            stanley_ff_curvature_source=lateral_cfg.get('stanley_ff_curvature_source', 'reference_point'),
            stanley_max_steer_source=lateral_cfg.get('stanley_max_steer_source', 'unity_state'),
            pp_feedback_gain=lateral_cfg.get('pp_feedback_gain', 0.15),
            pp_min_lookahead=lateral_cfg.get('pp_min_lookahead', 0.5),
            pp_speed_norm_enabled=bool(
                lateral_cfg.get('pp_speed_norm_enabled', False)
            ),
            pp_speed_norm_reference_mps=float(
                lateral_cfg.get('pp_speed_norm_reference_mps', 12.0)
            ),
            pp_speed_norm_min_scale=float(
                lateral_cfg.get('pp_speed_norm_min_scale', 0.70)
            ),
            pp_map_ff_enabled=bool(
                lateral_cfg.get('pp_map_ff_enabled', False)
            ),
            pp_map_ff_gain=float(
                lateral_cfg.get('pp_map_ff_gain', 1.0)
            ),
            pp_map_ff_wheelbase_m=float(
                lateral_cfg.get('pp_map_ff_wheelbase_m', 2.5)
            ),
            pp_map_ff_curvature_min=float(
                lateral_cfg.get('pp_map_ff_curvature_min', 0.005)
            ),
            pp_map_ff_curvature_max_clip=float(
                lateral_cfg.get('pp_map_ff_curvature_max_clip', 0.08)
            ),
            pp_map_ff_phase_gate_enabled=bool(
                lateral_cfg.get('pp_map_ff_phase_gate_enabled', False)
            ),
            pp_map_ff_plant_model_enabled=bool(
                lateral_cfg.get('pp_map_ff_plant_model_enabled', False)
            ),
            pp_map_ff_understeer_gradient_s2_per_m=float(
                lateral_cfg.get('pp_map_ff_understeer_gradient_s2_per_m', 0.012)
            ),
            pp_map_ff_max_steer_low_speed_rad=float(
                lateral_cfg.get('pp_map_ff_max_steer_low_speed_rad', 0.5236)
            ),
            pp_map_ff_max_steer_high_speed_rad=float(
                lateral_cfg.get('pp_map_ff_max_steer_high_speed_rad', 0.2793)
            ),
            pp_map_ff_max_steer_full_speed_mps=float(
                lateral_cfg.get('pp_map_ff_max_steer_full_speed_mps', 12.0)
            ),
            pp_map_ff_entry_boost=float(
                lateral_cfg.get('pp_map_ff_entry_boost', 1.0)
            ),
            pp_map_ff_entry_boost_kappa_ref=float(
                lateral_cfg.get('pp_map_ff_entry_boost_kappa_ref', 0.025)
            ),
            pp_map_ff_entry_boost_kappa_max=float(
                lateral_cfg.get('pp_map_ff_entry_boost_kappa_max', 0.045)
            ),
            pp_recovery_term_enabled=bool(
                lateral_cfg.get('pp_recovery_term_enabled', False)
            ),
            pp_recovery_term_shadow_mode=bool(
                lateral_cfg.get('pp_recovery_term_shadow_mode', True)
            ),
            pp_recovery_e_lat_lo_m=float(
                lateral_cfg.get('pp_recovery_e_lat_lo_m', 1.0)
            ),
            pp_recovery_e_lat_hi_m=float(
                lateral_cfg.get('pp_recovery_e_lat_hi_m', 2.0)
            ),
            pp_recovery_term_beta=float(
                lateral_cfg.get('pp_recovery_term_beta', 0.5)
            ),
            pp_recovery_term_lpf_tau_s=float(
                lateral_cfg.get('pp_recovery_term_lpf_tau_s', 0.20)
            ),
            pp_recovery_signal_use_at_car=bool(
                lateral_cfg.get('pp_recovery_signal_use_at_car', True)
            ),
            pp_ref_jump_clamp=lateral_cfg.get('pp_ref_jump_clamp', 0.5),
            pp_stale_decay=lateral_cfg.get('pp_stale_decay', 0.98),
            pp_max_steering_rate=lateral_cfg.get('pp_max_steering_rate', 0.4),
            pp_max_steering_jerk=lateral_cfg.get('pp_max_steering_jerk', 30.0),
            pp_steering_profile_enabled=bool(
                lateral_cfg.get('pp_steering_profile_enabled', False)
            ),
            pp_steering_max_rate_per_s=float(
                lateral_cfg.get('pp_steering_max_rate_per_s', 5.2)
            ),
            pp_steering_max_jerk_per_s2=float(
                lateral_cfg.get('pp_steering_max_jerk_per_s2', 40.0)
            ),
            pp_steering_taper_gain=float(
                lateral_cfg.get('pp_steering_taper_gain', 3.0)
            ),
            pp_steering_reversal_taper_factor=float(
                lateral_cfg.get('pp_steering_reversal_taper_factor', 0.7)
            ),
            pp_steering_reversal_curvature_min=float(
                lateral_cfg.get('pp_steering_reversal_curvature_min', 0.003)
            ),
            pp_steering_jerk_lateral_budget=float(
                lateral_cfg.get('pp_steering_jerk_lateral_budget', 6.0)
            ),
            pp_curve_local_lookahead_floor_enabled=bool(
                lateral_cfg.get('pp_curve_local_lookahead_floor_enabled', False)
            ),
            pp_curve_local_lookahead_floor_speed_table=lateral_cfg.get(
                'pp_curve_local_lookahead_floor_speed_table', []
            ),
            pp_curve_local_shorten_slew_m_per_frame=float(
                lateral_cfg.get('pp_curve_local_shorten_slew_m_per_frame', 0.0)
            ),
            pp_curve_local_floor_state_min=lateral_cfg.get(
                'pp_curve_local_floor_state_min', 'ENTRY'
            ),
            pp_curve_local_floor_formula_enabled=bool(
                lateral_cfg.get('pp_curve_local_floor_formula_enabled', False)
            ),
            pp_curve_local_floor_target_error_m=float(
                lateral_cfg.get('pp_curve_local_floor_target_error_m', 0.04)
            ),
            pp_curve_local_floor_speed_time_constant_s=float(
                lateral_cfg.get('pp_curve_local_floor_speed_time_constant_s', 0.4)
            ),
            pp_curve_local_floor_absolute_min_m=float(
                lateral_cfg.get('pp_curve_local_floor_absolute_min_m', 2.0)
            ),
            pp_curve_local_floor_curvature_clamp=float(
                lateral_cfg.get('pp_curve_local_floor_curvature_clamp', 0.001)
            ),
            pp_curve_local_floor_k_reduction_factor=float(
                lateral_cfg.get('pp_curve_local_floor_k_reduction_factor', 0.0)
            ),
            pp_curve_local_floor_k_severity_kappa_min=float(
                lateral_cfg.get('pp_curve_local_floor_k_severity_kappa_min', 0.003)
            ),
            pp_curve_local_floor_k_severity_kappa_max=float(
                lateral_cfg.get('pp_curve_local_floor_k_severity_kappa_max', 0.015)
            ),
            feedback_gain_min=lateral_cfg.get('feedback_gain_min', 1.0),
            feedback_gain_max=lateral_cfg.get('feedback_gain_max', 1.2),
            feedback_gain_curvature_min=lateral_cfg.get('feedback_gain_curvature_min', 0.002),
            feedback_gain_curvature_max=lateral_cfg.get('feedback_gain_curvature_max', 0.015),
            curvature_stale_hold_seconds=lateral_cfg.get('curvature_stale_hold_seconds', 0.30),
            curvature_stale_hold_min_abs=lateral_cfg.get('curvature_stale_hold_min_abs', 0.0005),
            base_error_smoothing_alpha=lateral_cfg.get('base_error_smoothing_alpha', 0.7),
            heading_error_smoothing_alpha=lateral_cfg.get('heading_error_smoothing_alpha', 0.45),
            straight_window_frames=int(lateral_cfg.get('straight_window_frames', 60)),
            straight_oscillation_high=lateral_cfg.get('straight_oscillation_high', 0.20),
            straight_oscillation_low=lateral_cfg.get('straight_oscillation_low', 0.05),
            full_config=config,
        )
        # T-CAP-ROLLING-START (2026-11-19): a scenario that spawns the ego at speed starts the speed filter from its first measurement. From 0.0
        # the filter reads (1 − speed_smoothing)·v on frame 0 (10.5 at 15 m/s) and the loop adds throttle for ~1 s. Standing starts (key absent) untouched.
        # 2026-11-25: the launch option (`--ego-initial-speed`) replaces the scenario's value for one run — an A/B arm, marked in the snapshot.
        self._ego_initial_speed_option = ego_initial_speed_mps
        self._start_position_option = start_position_option
        self._track_ego_initial_speed_mps, _ = resolve_ego_initial_speed(track_yaml_path, ego_initial_speed_mps)
        self.controller.longitudinal_controller.seed_speed_filter_on_first_frame = self._track_ego_initial_speed_mps > 0.0

        # Store config for use in _process_frame
        self.config = config
        # O4 slice1: passive, opt-in telemetry. No route object enters a controller.
        self._route_intent_recorder = None
        self._exit_route_runtime = None
        if ((config.get('behavior') or {}).get('route_intent') or {}).get('enabled', False):
            if config['behavior']['route_intent'].get('mode') == 'exit':
                if not _camera_lane_mode(self):raise ValueError('Exit execution requires camera-led feedback')
                from av_stack.exit_route import ExitRouteRuntime
                self._exit_route_runtime = ExitRouteRuntime(config, track_yaml_path)
                self._route_intent_recorder = self._exit_route_runtime
            else:
                from av_stack.route_intent import RouteIntentRecorder
                self._route_intent_recorder = RouteIntentRecorder(config, track_yaml_path)
        self.bridge.require_new_camera_prefetch_frames = _camera_lane_mode(self)
        # Sync target_speed to speed_planner BEFORE SpeedPlanner construction
        # reads accel_speed_max / decel_speed_max from the config dict.
        self._sync_target_speed()
        self.control_config = control_cfg
        self.trajectory_config = trajectory_cfg
        self.trajectory_source = str(trajectory_cfg.get('trajectory_source', 'planner')).lower()
        self.safety_config = safety_cfg
        
        self.record_segmentation_mask = bool(
            perception_cfg.get("record_segmentation_mask", False)
        )

        # Speed planner (jerk-limited) configuration
        self.speed_planner_enabled = bool(speed_planner_cfg.get('enabled', False))
        self.speed_planner = None
        self.speed_planner_speed_limit_bias = float(speed_planner_cfg.get('speed_limit_bias', 0.0))
        if self.speed_planner_enabled:
            default_dt = float(speed_planner_cfg.get('default_dt', 1.0 / 30.0))
            planner_config = SpeedPlannerConfig(
                max_accel=float(speed_planner_cfg.get('max_accel', 2.0)),
                max_decel=float(speed_planner_cfg.get('max_decel', 2.5)),
                max_jerk=float(speed_planner_cfg.get('max_jerk', 1.2)),
                max_jerk_min=float(speed_planner_cfg.get('max_jerk_min', 0.0)),
                max_jerk_max=float(speed_planner_cfg.get('max_jerk_max', 0.0)),
                jerk_error_min=float(speed_planner_cfg.get('jerk_error_min', 0.0)),
                jerk_error_max=float(speed_planner_cfg.get('jerk_error_max', 0.0)),
                min_speed=float(speed_planner_cfg.get('min_speed', 0.0)),
                launch_speed_floor=float(speed_planner_cfg.get('launch_speed_floor', 0.0)),
                launch_speed_floor_threshold=float(speed_planner_cfg.get('launch_speed_floor_threshold', 0.0)),
                reset_gap_seconds=float(speed_planner_cfg.get('reset_gap_seconds', 0.5)),
                sync_speed_threshold=float(speed_planner_cfg.get('sync_speed_threshold', 3.0)),
                default_dt=default_dt,
                speed_error_gain=float(speed_planner_cfg.get('speed_error_gain', 0.0)),
                speed_error_max_delta=float(speed_planner_cfg.get('speed_error_max_delta', 0.0)),
                speed_error_deadband=float(speed_planner_cfg.get('speed_error_deadband', 0.0)),
                sync_under_target=bool(speed_planner_cfg.get('sync_under_target', True)),
                sync_under_target_error=float(speed_planner_cfg.get('sync_under_target_error', 0.2)),
                use_speed_dependent_limits=bool(
                    speed_planner_cfg.get('use_speed_dependent_limits', False)
                ),
                accel_speed_min=float(speed_planner_cfg.get('accel_speed_min', 0.0)),
                accel_speed_max=float(speed_planner_cfg.get('accel_speed_max', 0.0)),
                max_accel_at_speed_min=float(
                    speed_planner_cfg.get('max_accel_at_speed_min', 0.0)
                ),
                max_accel_at_speed_max=float(
                    speed_planner_cfg.get('max_accel_at_speed_max', 0.0)
                ),
                decel_speed_min=float(speed_planner_cfg.get('decel_speed_min', 0.0)),
                decel_speed_max=float(speed_planner_cfg.get('decel_speed_max', 0.0)),
                max_decel_at_speed_min=float(
                    speed_planner_cfg.get('max_decel_at_speed_min', 0.0)
                ),
                max_decel_at_speed_max=float(
                    speed_planner_cfg.get('max_decel_at_speed_max', 0.0)
                ),
                enforce_desired_speed_slew=bool(
                    speed_planner_cfg.get('enforce_desired_speed_slew', False)
                ),
            )
            self.speed_planner = SpeedPlanner(planner_config)

        # Speed governor: clean replacement for 12-layer speed suppression cascade
        self.speed_governor = build_speed_governor(trajectory_cfg, speed_planner_cfg)
        self.use_speed_governor = bool(trajectory_cfg.get('speed_governor', {}).get('enabled', True))
        self.consecutive_stale_frames = 0
        self.stale_speed_hold_threshold = int(
            trajectory_cfg.get('speed_governor', {}).get('stale_speed_hold_frames', 3)
        )
        self.stale_speed_hold_enabled = stale_speed_hold_enabled(trajectory_cfg)

        # ACC sensor + controller (Step 5 — Phase A+B)
        acc_cfg = config.get('acc', {})
        self._acc_enabled = bool(acc_cfg.get('enabled', False))
        self.acc_sensor = ForwardRadarSensor(
            gap_alpha=float(acc_cfg.get('gap_alpha', 0.30)),
            rate_alpha=float(acc_cfg.get('rate_alpha', 0.20)),
            range_offset_m=float(acc_cfg.get('radar_range_offset_m', 0.0)),
        )
        self.acc_controller = ACCController(ACCParams.from_stack_config(config))
        self._acc_cfg_use_measured_dt = bool(acc_cfg.get('use_measured_dt', False))
        self._acc_frame_state: dict = {}
        self._acc_radar_reading = None  # set each frame by _pf_run_acc_sensor

        # Data recording (enabled by default for comprehensive logging)
        self.recorder = None
        if record_data:
            self.recorder = DataRecorder(recording_dir)
            logger.info(f"Data recording enabled: {self.recorder.output_file}")
            self.recorder.write_runtime_config_snapshot(config, self._config_path, track=self._track_snapshot_dict(track_yaml_path))
            self.recorder.metadata["segmentation_enabled"] = bool(use_segmentation)
            if segmentation_model_path:
                self.recorder.metadata["segmentation_checkpoint"] = str(
                    segmentation_model_path
                )
            from perception.models.segmentation_model import segmentation_checkpoint_metadata
            self.recorder.metadata.update(segmentation_checkpoint_metadata(getattr(self.perception, 'segmentation_model', None)))
            self.recorder.metadata["record_segmentation_mask"] = bool(
                self.record_segmentation_mask
            )
            # Attach provenance metadata so recording selection/compare can be release-aware.
            git_sha_full = "unknown"
            git_sha_short = "unknown"
            try:
                repo_root = Path(__file__).resolve().parent
                git_sha_full = subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    cwd=str(repo_root),
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip() or "unknown"
                git_sha_short = git_sha_full[:8] if git_sha_full != "unknown" else "unknown"
            except Exception:
                pass

            try:
                cfg_fingerprint = hashlib.sha256(
                    json.dumps(self.config or {}, sort_keys=True, default=str).encode("utf-8")
                ).hexdigest()
            except Exception:
                cfg_fingerprint = "unknown"

            replay_type = os.getenv("AV_REPLAY_TYPE", "live")
            candidate_label = os.getenv("AV_CANDIDATE_LABEL", "candidate")
            policy_profile = os.getenv("AV_POLICY_PROFILE", "unknown")
            software_version = os.getenv("AV_SOFTWARE_VERSION", "unknown")
            build_label = os.getenv("AV_BUILD_LABEL", "unknown")
            track_id = os.getenv("AV_TRACK_ID", "unknown")
            duration_target_s = float(os.getenv("AV_DURATION_TARGET_S", "0") or 0.0)
            start_t = float(os.getenv("AV_START_T", "0") or 0.0)
            run_command = os.getenv("AV_RUN_COMMAND", "")

            self.recorder.metadata["recording_provenance"] = {
                "software_version": software_version,
                "build_label": build_label,
                "git_sha_full": git_sha_full,
                "git_sha_short": git_sha_short,
                "config_fingerprint_sha256": cfg_fingerprint,
                # T-ACC-RADAR-FRAME: the recorded radar_fwd_distance_m is the sensor's
                # filtered gap AFTER this offset. Scorers use it to recover the frame.
                "radar_range_offset_m": float((self.config or {}).get("acc", {}).get("radar_range_offset_m", 0.0)),
                "replay_type": replay_type,
                "policy_profile": policy_profile,
                "track_id": track_id,
                "duration_target_s": duration_target_s,
                "start_t": start_t,
                "run_command": run_command,
                "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "analyze_to_failure_default": True,
                "notes": "",
                "candidate_label": candidate_label,
                "camera_stride": int(getattr(self.recorder, "camera_stride", 1)),
            }
            # Cadence / bridge — verify after run via tools/analyze/verify_recording_run.py
            self.recorder.metadata["stack_transport"] = {
                "target_loop_hz": float(stack_cfg.get("target_loop_hz", 30.0)),
                "topdown_recording_interval_frames": int(
                    stack_cfg.get("topdown_recording_interval_frames", 1)
                ),
                "use_raw_camera_transport": bool(
                    stack_cfg.get("use_raw_camera_transport", True)
                ),
                "camera_prefetch": bool(stack_cfg.get("camera_prefetch", True)),
                "sync_packet_mode": self.sync_packet_mode,
                "sync_packet_consume_policy": self._sync_packet_consume_policy,
                "sync_packet_payload_max_age_ms": self._sync_packet_payload_max_age_ms,
                "sync_packet_payload_warn_age_ms": self._sync_packet_payload_warn_age_ms,
                "sync_packet_payload_max_drain_count": self._sync_packet_payload_max_drain_count,
                "sync_packet_payload_allow_stale_debug": self._sync_packet_payload_allow_stale_debug,
                "clear_bridge_camera_queue_on_start": bool(
                    stack_cfg.get("clear_bridge_camera_queue_on_start", True)
                ),
                "bridge_max_camera_queue_yaml": stack_cfg.get("bridge_max_camera_queue"),
                "AV_BRIDGE_MAX_CAMERA_QUEUE": os.environ.get("AV_BRIDGE_MAX_CAMERA_QUEUE"),
                "async_trajectory_transport": bool(
                    stack_cfg.get("async_trajectory_transport", True)
                ),
                "parallel_vehicle_state_fetch": bool(
                    stack_cfg.get("parallel_vehicle_state_fetch", True)
                ),
                "bridge_trust_proxy_env": bool(_trust_proxy_env),
                "AV_BRIDGE_TRUST_PROXY_ENV": os.environ.get("AV_BRIDGE_TRUST_PROXY_ENV"),
            }
        else:
            logger.info("Data recording disabled")
        
        # State
        self.running = False
        self.frame_count = 0
        self._unity_geometry_applied = False
        self._unity_lf = 0.0
        self._unity_lr = 0.0
        self._unity_mass = 0.0
        self._unity_iz = 0.0
        self.target_fps = float(stack_cfg.get("target_loop_hz", 30.0))
        self.frame_interval = 1.0 / max(self.target_fps, 1e-3)
        self.topdown_recording_interval_frames = int(
            stack_cfg.get("topdown_recording_interval_frames", 1)
        )
        self._topdown_record_tick = 0

        # ── Vehicle-fell-off-the-world detection ────────────────────────────
        # Config-gated (feedback_config_kill_switch_pattern): set
        # stack.fall_detection.enabled: false to disable without a code revert.
        _fall_cfg = dict(stack_cfg.get("fall_detection") or {})
        self._fall_detector = None
        self._fall_detected_at = None
        self._fall_grace_s = float(_fall_cfg.get("post_fall_grace_s", 2.0))
        if bool(_fall_cfg.get("enabled", True)):
            from av_stack.fall_detector import FallDetector
            self._fall_detector = FallDetector(
                descent_rate_mps=float(_fall_cfg.get("descent_rate_mps", 4.0)),
                airborne_frames=int(_fall_cfg.get("airborne_frames", 5)),
            )

        # perf_wait_input_ms: gap from previous control_sent_mono_s to this inputs_ready_mono_s
        self._prev_frame_control_sent_mono_s: Optional[float] = None

        # Inter-frame control extrapolation (Tier 1)
        from av_stack.config import InterframeConfig
        self._interframe_cfg = InterframeConfig.from_config(config)
        self._interframe_enabled = self._interframe_cfg.enabled
        # 2026-10-17: which curvature the inter-frame LMPC writer receives. 'gt_current' (legacy) is Unity's
        # groundTruthPathCurvature, which is UNSIGNED — so for ~57 % of LMPC commands the solver saw one fixed sign and
        # its feedforward pointed the wrong way on every right-hand curve, while the camera-frame writer ran on the
        # signed map horizon. 'map_signed' hands it the signed map curvature at the car (same convention as the horizon).
        self._interframe_curvature_source = str(
            (config.get('trajectory', {}) or {}).get('mpc', {}).get('mpc_interframe_curvature_source', 'gt_current'))
        self._last_full_frame_context: Optional[dict] = None
        # T-CAP-MULTILANE-HIGHWAY Phase 3 (2026-11-12): the behaviour layer (MOBIL on the production IDM, behavior/lane_change.py) and the
        # reference PATH it hands every lateral writer (av_stack/lane_change_reference.py). Kill-switched by behavior.lane_change.enabled;
        # with it off nothing below is touched (`_lane_target_index` None = the ego lane, no path, bit-identical reference).
        from behavior.lane_change import LaneChangePlanner
        self._lane_change_planner = LaneChangePlanner.from_config(config)
        self._lane_change_path = None
        self._lane_change_decision = None
        self._lane_target_index = None
        self._lane_change_u: Optional[float] = None       # distance travelled (m) — the path's parameter, advanced per camera frame
        self._lane_change_u_time: float = float('nan')
        self._lane_change_kappa_ref: float = 0.0
        self._lmpc_slip_kappa_ref: float = float('nan')
        self._lmpc_lead_term_rad: float = float('nan')     # 2026-11-13: course_yaw_lead's explicit lead term T(v)·LP(ψ̇)
        self._lmpc_lead_T_s: float = float('nan')          # the sideslip lead T(v) used this frame (s)
        self._lmpc_lead_kappa_bar: float = float('nan')    # stage 1c: the mean path κ over the next v·T the lead's reference rate v·κ̄ used (at-car κ under `at_car`)
        self._lane_reference_offset_used: float = float('nan')
        self._last_regime: int = 0
        self._interframe_count_since_camera: int = 0
        self._interframe_updates_last_cycle: int = 0
        self._interframe_total_count: int = 0
        self._last_interframe_vehicle_state: Optional[dict] = None
        self._last_interframe_wall_time: float = 0.0
        self._last_sent_throttle: float = 0.0
        self._last_sent_brake: float = 0.0
        self._interframe_last_e_lat: float = 0.0
        self._interframe_last_e_heading: float = 0.0
        self._interframe_dt_actual: float = 0.0
        # The inter-frame writer's LAST command this cycle (NaN when it did not fire) — recorded as control/interframe_steering_sent so
        # both writers' commands are in the file (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3, 2026-11-10).
        self._interframe_last_steering_sent: float = float('nan')
        self._interframe_steering_sent_last_cycle: float = float('nan')

        # Grade EMA smoothing (Step 3)
        grade_ema_alpha = float(control_cfg.get('grade_ema_alpha', 0.3))
        self._grade_ema_alpha = grade_ema_alpha
        self._smoothed_grade = 0.0
        self._grade_ff_gain = float(longitudinal_cfg.get('grade_ff_gain', 1.0))
        self._grade_reference_offset_enabled = bool(longitudinal_cfg.get('grade_reference_offset_enabled', True))    # T-LONG-GRADE-HUNT: legacy default

        # Initialize previous lane history for stale-data fallback paths
        self.previous_left_lane_x = None
        self.previous_right_lane_x = None
        self.low_visibility_fallback_streak = 0
        self.lane_center_ema = None
        self.lane_width_ema = None
        self.last_gt_lane_width = None
        self.lane_center_ab = None
        self.lane_center_ab_vel = None
        self.lane_width_ab = None
        self.lane_width_ab_vel = None
        self.last_lane_filter_time = None
        
        # Track if emergency stop has been logged (to prevent repeated messages)
        self.emergency_stop_logged = False
        self.emergency_stop_type = None  # Track which type of emergency stop (for logging)
        self.emergency_stop_latched = False
        self.emergency_stop_latched_since_wall_time: Optional[float] = None

        # Teleport/jump guard state
        self.last_vehicle_position = None
        self.last_vehicle_timestamp = None
        self.last_vehicle_unity_time = None
        self.teleport_guard_frames_remaining = 0
        self.last_teleport_distance = None
        self.last_teleport_dt = None
        self.post_jump_cooldown_frames = 0
        # Silent e_lat dropout tracker: counts consecutive frames where |e_lat|≈0
        # but the stale flag is NOT set.  Used to emit diag_silent_elat_dropout_active.
        self._silent_elat_dropout_frames: int = 0
        # Threshold below which e_lat is considered "silent" (perception returns ≈ zero)
        self._silent_elat_threshold_m: float = float(
            self.config.get('diag_silent_elat_threshold_m', 0.02)
            if isinstance(self.config, dict) else 0.02
        )

        # Blind perception detection
        self.consecutive_no_detection_frames = 0
        self.perception_blind = False

        # NEW: Perception health monitoring
        self.consecutive_bad_detection_frames = 0  # Track consecutive frames with <2 lanes
        self.perception_health_history = []  # Recent detection quality (True/False for good/bad)
        self.perception_health_history_size = 60  # Track last 60 frames (~2 seconds at 30 FPS)
        self.perception_health_score = 1.0  # Current health score (1.0 = perfect, 0.0 = failed)
        self.perception_health_status = "healthy"  # "healthy", "degraded", "poor", "critical"
        self.cv_instability_breach_frames = 0
        self.original_target_speed = trajectory_cfg.get('target_speed', 8.0)  # Store original target speed for recovery
        # Speed limit smoothing state
        self.last_speed_limit: Optional[float] = None
        self.last_speed_limit_time: Optional[float] = None
        # Speed limit preview hold state (prevents surge/slow oscillations before curves)
        self.preview_hold_target: Optional[float] = None
        self.preview_hold_active = False
        self.preview_hold_curvature_threshold = float(
            trajectory_cfg.get('speed_limit_preview_hold_curvature_threshold', 0.01)
        )
        self.preview_hold_release_delta = float(
            trajectory_cfg.get('speed_limit_preview_hold_release_delta', 0.5)
        )
        self.preview_hold_min_distance_margin = float(
            trajectory_cfg.get('speed_limit_preview_hold_min_distance_margin', 0.5)
        )
        self.preview_hold_release_frames = int(
            trajectory_cfg.get('speed_limit_preview_hold_release_frames', 0)
        )
        self.preview_hold_release_count = 0
        self.preview_clamp_active = False
        self.preview_clamp_target: Optional[float] = None
        # Target speed blending based on distance traveled (reduces surge/slow on short straights)
        self.target_speed_blend_window_m = float(
            trajectory_cfg.get('target_speed_blend_window_m', 0.0)
        )
        self.target_speed_blend_reset_seconds = float(
            trajectory_cfg.get('target_speed_blend_reset_seconds', 0.5)
        )
        self.target_speed_blend_prev: Optional[float] = None
        self.target_speed_blend_last_time: Optional[float] = None
        # Straight-segment target speed smoothing state (reduce oscillations on straights)
        self.straight_target_speed_smoothed: Optional[float] = None
        self.straight_speed_smoothing_alpha = float(
            trajectory_cfg.get('straight_speed_smoothing_alpha', 0.0)
        )
        self.straight_speed_smoothing_curvature_threshold = float(
            trajectory_cfg.get('straight_speed_smoothing_curvature_threshold', 0.01)
        )
        self.straight_speed_slew_rate_up = float(
            trajectory_cfg.get('straight_speed_slew_rate_up', 0.0)
        )
        self.straight_speed_last_time: Optional[float] = None
        self.straight_target_hold_seconds = float(
            trajectory_cfg.get('straight_target_hold_seconds', 0.0)
        )
        self.straight_target_hold_limit_delta = float(
            trajectory_cfg.get('straight_target_hold_limit_delta', 0.2)
        )
        self.straight_target_hold_target: Optional[float] = None
        self.straight_target_hold_start_time: Optional[float] = None
        self.straight_target_hold_last_limit: Optional[float] = None
        self.straight_target_hold_last_preview: Optional[float] = None
        # Steering saturation speed guard (prevents overshoot on straights leading into curves)
        self.steering_speed_guard_enabled = bool(
            trajectory_cfg.get('steering_speed_guard_enabled', False)
        )
        self.steering_speed_guard_threshold = float(
            trajectory_cfg.get('steering_speed_guard_threshold', 0.0)
        )
        self.steering_speed_guard_scale = float(
            trajectory_cfg.get('steering_speed_guard_scale', 1.0)
        )
        self.steering_speed_guard_min_speed = float(
            trajectory_cfg.get('steering_speed_guard_min_speed', 0.0)
        )
        self.last_steering_command: Optional[float] = None
        # Target speed smoothing state
        self.last_target_speed: Optional[float] = None
        self.last_target_speed_time: Optional[float] = None
        self.restart_ramp_start_time: Optional[float] = None
        # Launch throttle ramp state
        self.launch_throttle_ramp_start_time: Optional[float] = None
        self.launch_throttle_ramp_armed: bool = True
        self.launch_stop_candidate_start_time: Optional[float] = None

        # Curvature smoothing state (distance-based window)
        self.curvature_smoothing_enabled = bool(
            trajectory_cfg.get('curvature_smoothing_enabled', False)
        )
        self.curvature_smoothing_window_m = float(
            trajectory_cfg.get('curvature_smoothing_window_m', 12.0)
        )
        # Preview stability filter (avoid oscillations from transient preview limits)
        self.preview_limit_stability_frames = int(
            trajectory_cfg.get('speed_limit_preview_stability_frames', 0)
        )
        self.preview_limit_change_delta = float(
            trajectory_cfg.get('speed_limit_preview_change_delta', 0.2)
        )
        self.preview_limit_last: Optional[float] = None
        self.preview_limit_streak = 0
        self.curvature_smoothing_min_speed = float(
            trajectory_cfg.get('curvature_smoothing_min_speed', 2.0)
        )
        # Curve speed preview (lookahead ramp before curve entry)
        self.curve_speed_preview_enabled = bool(
            trajectory_cfg.get('curve_speed_preview_enabled', False)
        )
        self.curve_speed_preview_lookahead_scale = float(
            trajectory_cfg.get('curve_speed_preview_lookahead_scale', 1.5)
        )
        self.curve_speed_preview_distance = float(
            trajectory_cfg.get('curve_speed_preview_distance', 12.0)
        )
        self.curve_speed_preview_decel = float(
            trajectory_cfg.get('curve_speed_preview_decel', 2.5)
        )
        self.curve_speed_preview_min_curvature = float(
            trajectory_cfg.get('curve_speed_preview_min_curvature', 0.002)
        )
        self.smoothed_path_curvature: Optional[float] = None
        self.last_curvature_time: Optional[float] = None
        self._last_reference_lookahead: Optional[float] = None
        self._last_reference_lookahead_diag: dict = {}
        self._curve_scheduler_mode = resolve_curve_scheduler_mode(
            config=trajectory_cfg,
        )
        self._curve_phase_scheduler_state: dict[str, object] = {
            "curve_phase": 0.0,
            "curve_phase_state": "STRAIGHT",
            "curve_phase_entry_frames": 0,
            "curve_phase_rearm_hold_frames": 0,
        }
        self._last_curve_phase_preview_curvature_abs = 0.0

        # Entry preview source for dynamic reference lookahead.
        self._reference_entry_source = str(
            trajectory_cfg.get('reference_lookahead_entry_source', 'map_free')
        ).strip().lower()
        if self._reference_entry_source not in {'map_free', 'track', 'auto'}:
            self._reference_entry_source = 'map_free'
        self._reference_entry_preview_scale = float(
            trajectory_cfg.get('reference_lookahead_entry_preview_scale', 1.5)
        )
        # Optional track profile remains available for explicit/auto modes.
        self._reference_entry_track_name = str(
            trajectory_cfg.get(
                'reference_lookahead_entry_track_name',
                lateral_cfg.get('curve_phase_track_name', ''),
            )
        ).strip()
        self._reference_entry_track_total_length_m: Optional[float] = None
        self._reference_entry_track_curves: list[dict] = []
        self._track_loop: bool = True  # assume looping unless YAML says otherwise
        self._track_loop_verified: bool = False  # True once car passes total_length with clean GT
        self._gt_boundary_corrupt_streak: int = 0  # consecutive frames with corrupt GT boundaries
        # T-SLOOP-OPEN-TRACK-END (2026-11-18): whether the PATH closes (Unity's TrackPath.IsClosed on the same points) — the YAML `loop` flag does not
        # close it. None = not decidable → the legacy end-of-track rule.
        self._track_path_closed: Optional[bool] = None
        self._track_sample_spacing_m: float = 1.0
        self._track_odometer_last_deltas_m: Tuple[float, float] = (0.0, 0.0)
        self._gt_lookahead_distance_m: float = 8.0
        self._run_end_reason: str = ""
        # Odometry-based track position: accumulate driven distance each frame
        # so the YAML segment lookup works without Unity sending roadCenterReferenceT.
        self._track_odometer_m: float = 0.0
        self._track_odometer_unwrapped_m: float = 0.0  # never wraps — for end-of-track detection
        self._track_odometer_raw_m: float = 0.0        # T-MAP-ODOMETER-LEADS-GT (2026-11-13): the legacy car-path-length odometer, recorded for the lint
        self._track_odometer_last_pos: Optional[np.ndarray] = None
        self._track_map_curvature: float = 0.0  # curvature at current odometer position
        self._map_curvature_preview_horizon_signed: Optional[list] = None
        self._map_curvature_preview_horizon_distances: Optional[list] = None
        self._track_profile_loaded: bool = False
        self._runtime_track_id: str = ""
        self._map_segment_lookup_count: int = 0
        # Velocity profile (pre-computed speed vs station)
        self._velocity_profiler: Optional[VelocityProfiler] = None
        self._velocity_profile: Optional[VelocityProfile] = None
        self._velocity_profile_base: Optional[VelocityProfile] = None  # base copy for ACC reset
        vp_cfg = trajectory_cfg.get('velocity_profiler', {})
        self._velocity_profiler_enabled: bool = bool(vp_cfg.get('enabled', False))
        self._velocity_profiler_shadow_mode: bool = bool(vp_cfg.get('shadow_mode', True))
        # T-LONG-POSTED-LIMIT-NOT-IN-TARGET (2026-11-08): the posted per-segment limit is a per-station ceiling in the profile
        # (False = legacy: Unity's CarController clamp supplied compliance while the stack commanded the config target).
        self._posted_limit_ceiling: bool = bool(vp_cfg.get('posted_limit_ceiling', False))
        # Lookahead profile (pre-computed Ld vs station)
        self._lookahead_profiler = None  # Optional[LookaheadProfiler]
        self._lookahead_profile = None   # Optional[LookaheadProfile]
        lp_cfg = trajectory_cfg.get('lookahead_profiler', {})
        self._lookahead_profiler_enabled: bool = bool(lp_cfg.get('enabled', False))
        self._map_segment_lookup_success_count: int = 0
        self._map_odometer_update_count: int = 0
        self._map_odometer_teleport_skip_count: int = 0
        # First-frame seeding (T-LAUNCH-CURVATURE-SEED, 2026-10-09): legacy started on
        # lane_context and held it for switch_on_frames even when the map was already
        # healthy, so the stationary-car perception curvature (R≈11 m on a straight)
        # seeded the 12 m curvature EMA and the governor held 3 m/s for ~12 s.
        # With the flag on, the first selection adopts the desired source outright —
        # there is no previous source for the hysteresis to protect.
        self._curvature_source_seed_without_hysteresis: bool = bool(
            trajectory_cfg.get("curvature_source_seed_without_hysteresis", False)
        )
        self._curvature_source_active: Optional[str] = (
            None if self._curvature_source_seed_without_hysteresis else "lane_context"
        )
        self._curvature_source_candidate: Optional[str] = None
        self._curvature_source_candidate_frames: int = 0
        # Plant-identification steering excitation (experiment.steering_injection; default disabled)
        try:
            from tools.sysid_injection import InjectionConfig as _InjCfg
            self._steering_injection = _InjCfg.from_config(config)
        except Exception:  # tooling import must never break the stack
            self._steering_injection = None
        self._steering_injection_t0: Optional[float] = None
        self.last_speed_for_injection: float = 0.0
        self._steering_injection_log: list = []
        self._curvature_source_switch_on_frames = max(
            1, int(trajectory_cfg.get("curvature_source_switch_on_frames", 3))
        )
        self._curvature_divergence_threshold = max(
            0.0, float(trajectory_cfg.get("curvature_source_divergence_threshold", 0.01))
        )
        self._map_odometer_jump_rate_max = max(
            0.0, float(trajectory_cfg.get("map_odometer_jump_rate_max", 0.10))
        )
        self._last_turn_feasibility_speed_limit_mps: Optional[float] = None
        self._last_turn_feasibility_infeasible: bool = False
        self._last_turn_feasibility_active: bool = False
        # Runtime --track-yaml overrides the config track name so every run
        # automatically picks up the correct geometry without config edits.
        if track_yaml_path:
            self._reference_entry_track_name = Path(track_yaml_path).stem
        self._runtime_track_id = str(
            os.getenv("AV_TRACK_ID", self._reference_entry_track_name or "")
        ).strip()
        self._lane_feedback_track_yaml_path = track_yaml_path
        self._load_reference_entry_track_profile(self._reference_entry_track_name, track_yaml_path)
        self._derive_curvature_thresholds()
        self._derive_mpc_weights()
        self._derive_speed_params()
        self._sync_target_speed()

        # Canonical map-free curve anticipation (trajectory-owned signal).
        self.curve_anticipation_enabled = bool(
            trajectory_cfg.get('curve_anticipation_enabled', False)
        )
        self.curve_anticipation_shadow_only = bool(
            trajectory_cfg.get('curve_anticipation_shadow_only', True)
        )
        self.curve_anticipation_single_owner_mode = bool(
            trajectory_cfg.get('curve_anticipation_single_owner_mode', False)
        )
        self._curve_anticipation_score_filtered = 0.0
        self._curve_anticipation_active = False
        self._curve_anticipation_on_counter = 0
        self._curve_anticipation_off_counter = 0
        self._local_curve_reference_distractor_guard_active = False
        self._local_curve_reference_distractor_guard_on_counter = 0
        self._local_curve_reference_distractor_guard_off_counter = 0
        self._local_curve_reference_distractor_guard_dwell_frames = 0
        self._local_curve_reference_distractor_guard_trigger_raw_delta_m = float("nan")
        self._local_curve_reference_distractor_guard_last_exit_raw_delta_m = float("nan")
        self._reference_distractor_guard_active = False
        self._reference_distractor_guard_on_counter = 0
        self._reference_distractor_guard_off_counter = 0
        self._reference_distractor_guard_dwell_frames = 0
        self._reference_distractor_guard_trigger_center_error_m = float("nan")
        self._reference_distractor_guard_last_exit_center_error_m = float("nan")
        self._reference_distractor_input_guard_active = False
        self._reference_distractor_input_guard_on_counter = 0
        self._reference_distractor_input_guard_off_counter = 0
        self._reference_distractor_input_guard_dwell_frames = 0
        self._reference_distractor_input_guard_trigger_center_error_m = float("nan")
        self._reference_distractor_input_guard_last_exit_center_error_m = float("nan")
        self._curve_anticipation_prev_far_metric = None

    def _load_reference_entry_track_profile(self, track_name: str, track_yaml_path: Optional[str] = None, *, geometry_override=None) -> None:
        """Load curve windows (with curvature) for lookahead entry preview — the map every station lookup indexes.

        The file the run was launched with (`--track-yaml`) is the map (2026-11-20, T-CAP-REAL-CORRIDOR-I79): the name lookup below found only
        tracks/<name>.yml and tracks/scenarios/<name>.yml, so a track anywhere else (tracks/corridors/) ran with no map — odometer 0.0 for the whole
        drive, lint map_odometer_vs_gt FAIL. No stem is shared between tracks/ and tracks/scenarios/, so every existing launch resolves the same file."""
        self._reference_entry_track_total_length_m = None
        self._reference_entry_track_curves = []
        self._track_profile_loaded = False
        if not track_name:
            return

        track_path = resolve_track_map_path(track_name, track_yaml_path)
        if track_path is None:
            logger.warning(
                "[LOOKAHEAD_ENTRY] Track YAML not found for '%s'",
                track_name,
            )
            return

        try:
            if geometry_override is None:
                with open(track_path, "r") as f:
                    cfg = yaml.safe_load(f) or {}
            else:
                from copy import deepcopy
                cfg = deepcopy(geometry_override)

            # ── Geometry validation: detect self-intersecting tracks ──────────
            from av_stack.track_geometry import validate_track_geometry
            geo_errors = validate_track_geometry(cfg)
            for err in geo_errors:
                logger.warning("[TRACK GEOMETRY] %s", err)
            if geo_errors:
                logger.warning(
                    "[TRACK GEOMETRY] Track '%s' has %d geometry error(s) — "
                    "the road may cross itself in Unity causing false out-of-lane events.",
                    track_name,
                    len(geo_errors),
                )

            distance_cursor = 0.0
            curves: list[dict] = []
            grade_table: list[tuple[float, float]] = []
            for segment in cfg.get("segments", []) or []:
                seg = segment or {}
                seg_type = str(seg.get("type", "straight")).strip().lower()
                if seg_type == "arc":
                    radius_m = float(seg.get("radius", 0.0) or 0.0)
                    angle_deg = float(seg.get("angle_deg", seg.get("angle", 0.0)) or 0.0)
                    seg_len = max(0.0, abs(radius_m) * math.radians(abs(angle_deg)))
                    curvature_abs = (1.0 / abs(radius_m)) if abs(radius_m) > 1e-6 else 0.0
                    direction = str(seg.get("direction", "left")).strip().lower()
                    direction_sign = -1.0 if direction == "right" else 1.0
                    curves.append(
                        {
                            "start_m": float(distance_cursor),
                            "end_m": float(distance_cursor + seg_len),
                            "curvature_abs": float(curvature_abs),
                            "direction_sign": direction_sign,
                        }
                    )
                else:
                    seg_len = max(0.0, float(seg.get("length", 0.0) or 0.0))
                grade_table.append((float(seg_len), float(seg.get("grade", 0.0) or 0.0)))
                distance_cursor += seg_len

            # Straights still have station, grade and posted-speed context.
            # Both production profilers support an empty curve list.
            if distance_cursor > 1e-3:
                self._reference_entry_track_total_length_m = float(distance_cursor)
                self._reference_entry_track_curves = curves
                self._track_grade_table = grade_table
                self._track_loop = bool(cfg.get('loop', True))
                from av_stack.track_geometry import track_path_closure
                _closure = track_path_closure(cfg)
                self._track_path_closed = None if _closure is None else _closure.closed
                self._track_sample_spacing_m = 1.0 if _closure is None else _closure.sample_spacing_m
                if self._track_loop and self._track_path_closed is False:
                    logger.warning(
                        "[TRACK GEOMETRY] '%s' declares loop: true but its path does not close (end %.1f m from the start): Unity clamps the "
                        "station at %.1f m, so the run ends before the ground truth runs off the end (safety.track_end_stop_mode).",
                        track_name, _closure.end_gap_m, float(distance_cursor),
                    )
                self._track_profile_loaded = True
                # Seed odometer at the track's spawn offset so segment lookups
                # are correct from frame 0 without needing Unity to send
                # roadCenterReferenceT.
                start_dist = float(cfg.get('start_distance', 0.0) or 0.0)
                self._track_odometer_m = start_dist
                self._track_odometer_unwrapped_m = start_dist
                self._track_odometer_raw_m = start_dist
                self._track_odometer_last_pos = None
                logger.info(
                    "[LOOKAHEAD_ENTRY] Loaded track profile '%s' curves=%d total=%.2fm start_dist=%.1fm loop=%s",
                    track_name,
                    len(curves),
                    self._reference_entry_track_total_length_m,
                    start_dist,
                    self._track_loop,
                )

                # --- Build velocity profile if enabled ---
                if self._velocity_profiler_enabled:
                    try:
                        gov_cfg_section = self.trajectory_config.get('speed_governor', {})
                        vp_section = self.trajectory_config.get('velocity_profiler', {})
                        # T-SPEED-OWNER-CONSOLIDATION P1 (2026-10-11): one lateral budget shared with the
                        # comfort governor and curve preview when enabled. Legacy: the 0.05 g "controller
                        # tracking budget" — a PP-capability proxy that held s_loop at 4.1 and hill at
                        # 6.2 m/s (SpeedCompliance 31 / 40).
                        from control.speed_governor import unified_lateral_accel_budget_g
                        _budget_g = unified_lateral_accel_budget_g(self.trajectory_config)
                        a_lat_max_g = _budget_g if _budget_g is not None else float(vp_section.get(
                            'a_lat_tracking_budget_g',
                            gov_cfg_section.get('comfort_governor_max_lat_accel_g', 0.20),
                        ))
                        vp_config = VelocityProfilerConfig(
                            a_lat_max_mps2=a_lat_max_g * 9.81,
                            a_lon_accel_mps2=float(vp_section.get('a_lon_accel_mps2', 2.0)),
                            a_lon_brake_mps2=float(vp_section.get('a_lon_brake_mps2', 1.8)),
                            v_max_mps=float(self.original_target_speed),
                            min_speed_mps=float(gov_cfg_section.get('comfort_governor_min_speed', 3.0)),
                            sample_spacing_m=float(cfg.get('sample_spacing', 1.0)),
                            posted_limit_ceiling=self._posted_limit_ceiling,
                            j_lon_brake_mps3=(self.speed_governor.speed_planner.minimum_jerk_limit_mps3
                                             if self.speed_governor.speed_planner is not None else 0.0),
                        )
                        # Posted per-segment limits (T-LONG-POSTED-LIMIT-NOT-IN-TARGET): same segment walk as `curves`.
                        posted_limits = posted_limits_from_track_config(cfg)
                        self._velocity_profiler = VelocityProfiler(vp_config)
                        self._velocity_profile = self._velocity_profiler.build_profile(
                            curves=curves,
                            total_length_m=float(distance_cursor),
                            is_loop=self._track_loop,
                            limits=posted_limits,
                        )
                        self._velocity_profile_base = self._velocity_profile
                        _vl = self._velocity_profile.v_limit
                        logger.info(
                            "[VELOCITY_PROFILE] Built profile: %d stations, v_min=%.2f v_max=%.2f a_lat=%.2fg posted_limit_ceiling=%s v_lim=[%s]",
                            len(self._velocity_profile.stations_m),
                            float(self._velocity_profile.speeds_mps.min()),
                            float(self._velocity_profile.speeds_mps.max()),
                            a_lat_max_g,
                            self._posted_limit_ceiling,
                            (f"{float(_vl.min()):.2f}..{float(_vl.max()):.2f}" if _vl is not None else "off"),
                        )
                    except Exception as exc:
                        logger.warning("[VELOCITY_PROFILE] Failed to build: %s", exc)
                        self._velocity_profiler = None
                        self._velocity_profile = None

                # --- Build lookahead profile ---
                if self._lookahead_profiler_enabled:
                    try:
                        lp_section = self.trajectory_config.get('lookahead_profiler', {})
                        _ld_max = float(self.trajectory_config.get('reference_lookahead', 9.0))
                        _ld_min = float(self.trajectory_config.get('reference_lookahead_min', 2.5))
                        lp_config = LookaheadProfilerConfig(
                            preview_horizon_m=float(lp_section.get('preview_horizon_m', 40.0)),
                            e_target_m=float(lp_section.get('e_target_m', 0.04)),
                            k_speed_min=float(lp_section.get('k_speed_min', 0.35)),
                            ld_max_m=_ld_max,
                            ld_min_m=_ld_min,
                            contraction_rate=float(lp_section.get('contraction_rate', 0.30)),
                            extension_rate=float(lp_section.get('extension_rate', 0.10)),
                            sample_spacing_m=float(cfg.get('sample_spacing', 1.0)),
                            curvature_min=float(lp_section.get('curvature_min', 0.001)),
                        )
                        self._lookahead_profiler = LookaheadProfiler(lp_config)
                        v_stations = self._velocity_profile.stations_m if self._velocity_profile else None
                        v_speeds = self._velocity_profile.speeds_mps if self._velocity_profile else None
                        self._lookahead_profile = self._lookahead_profiler.build_profile(
                            curves=curves,
                            total_length_m=float(distance_cursor),
                            is_loop=self._track_loop,
                            v_profile_speeds=v_speeds,
                            v_profile_stations=v_stations,
                        )
                        logger.info(
                            "[LOOKAHEAD_PROFILE] Built profile: %d stations, Ld_min=%.2f Ld_max=%.2f",
                            len(self._lookahead_profile.stations_m),
                            float(self._lookahead_profile.lookaheads_m.min()),
                            float(self._lookahead_profile.lookaheads_m.max()),
                        )
                    except Exception as exc:
                        logger.warning("[LOOKAHEAD_PROFILE] Failed to build: %s", exc)
                        self._lookahead_profiler = None
                        self._lookahead_profile = None

        except Exception as exc:
            logger.warning("[LOOKAHEAD_ENTRY] Failed to load track profile '%s': %s", track_name, exc)
            self._reference_entry_track_total_length_m = None
            self._reference_entry_track_curves = []
            self._track_profile_loaded = False

    # ── Phase 3: auto-derive curvature thresholds from track geometry ────────

    # Base values for 4th-root scaling (calibrated for s_loop, κ_max=0.025).
    # Each entry: (config_section, key) → base_value.
    _DERIVABLE_CURVATURE_PARAMS: dict[tuple[str, str], float] = {
        # trajectory section — phase scheduler curvature thresholds
        ("trajectory", "curve_phase_preview_curvature_min"): 0.0025,
        ("trajectory", "curve_phase_preview_curvature_max"): 0.015,
        ("trajectory", "curve_phase_path_curvature_min"): 0.003,
        ("trajectory", "curve_phase_path_curvature_max"): 0.015,
        ("trajectory", "curve_phase_rise_min"): 0.0005,
        ("trajectory", "curve_phase_rise_max"): 0.006,
        ("trajectory", "curve_local_entry_severity_curvature_min"): 0.003,
        ("trajectory", "curve_local_entry_severity_curvature_max"): 0.012,
        ("trajectory", "curve_context_curve_start_curvature"): 0.006,
        ("trajectory", "reference_lookahead_entry_preview_curvature_min"): 0.003,
        ("trajectory", "reference_lookahead_entry_preview_curvature_max"): 0.015,
        ("trajectory", "reference_lookahead_entry_hysteresis_on"): 0.01,
        ("trajectory", "reference_lookahead_entry_hysteresis_off"): 0.008,
        # trajectory section — curve anticipation & local curve reference
        ("trajectory", "curve_anticipation_curvature_min"): 0.0025,
        ("trajectory", "curve_anticipation_curvature_max"): 0.015,
        ("trajectory", "local_curve_reference_curvature_min"): 0.003,
        ("trajectory", "local_curve_reference_curvature_max"): 0.015,
        ("trajectory", "curve_local_phase_path_curvature_min"): 0.003,
        ("trajectory", "curve_local_phase_path_curvature_max"): 0.015,
        # control.lateral section — feedforward & map FF curvature gates
        ("control.lateral", "curve_feedforward_curvature_min"): 0.001,
        ("control.lateral", "curve_feedforward_curvature_max"): 0.015,
        # pp_map_ff_curvature_min removed — floor is 0.0 (atan(L×κ) is self-limiting)
    }

    # ── MPC cost weight auto-derive parameters ────────────────────────────────
    # Each entry: (section_path, key) → (base_value, ref_kappa, exponent, max_value)
    # Formula: derived = clamp(base × (v²×κ_mpc_active / v_ref²×ref_kappa)^exponent, base, max)
    # Ratio is centripetal acceleration demand vs. reference operating point.
    # κ_mpc_active = min(track_κ_max, mpc_max_curvature) — tightest curve MPC faces.
    # v_target = trajectory.target_speed (configured cruise speed for this track).
    # Calibration: q_lat=0.5 at highway (v=15, κ=0.002 → a_lat=0.45 m/s²);
    #   hill_highway (v=12, κ=0.010 → a_lat=1.44 m/s²) → ratio=3.2 → q_lat=1.60.
    # NMPC nmpc_q_lat: base=10.0 at same reference (15 m/s, κ=0.002).
    #   NMPC base is high (10.0) for tight curve tracking where MPC is primary.
    #   At 21 m/s autobahn: ratio=1.96 → nmpc_q_lat=19.6.
    #   At 12 m/s hill_highway κ=0.010: ratio=3.2 → nmpc_q_lat=32.0.
    # Tuple: (base, v_ref, ref_kappa, exponent, max_val)
    _MPC_WEIGHT_AUTO_DERIVE_PARAMS: dict[
        tuple[str, str], tuple[float, float, float, float, float]
    ] = {
        ("trajectory.mpc",  "mpc_q_lat"):  (1.0, 15.0, 0.002, 1.0, 4.0),  # base=1.0 validated E2E on highway_65 (99.5); base=2.0 caused oscillation runaway (59.0)
        ("trajectory.nmpc", "nmpc_q_lat"): (10.0, 15.0, 0.002, 1.0, 50.0),
    }

    # ── Speed-dependent parameter auto-derive ────────────────────────────────
    # Each entry: (section_path, key) → (base, tc_gentle, tc_tight, max_value)
    # Formula: derived = clamp(max(base, target_speed × time_const), base, max)
    # tc_gentle: used when κ_max ≤ mpc_max_curvature (R50+, MPC governs curves)
    # tc_tight:  used when κ_max > mpc_max_curvature (R<50, PP/Stanley governs)
    #   → conservative to prevent straight-latch on short straights between arcs
    # Explicit overlay always wins.
    _SPEED_DEPENDENT_PARAMS: dict[
        tuple[str, str], tuple[float, float, float, float]
    ] = {
        # commit_distance_ready: how far before curve start COMMIT mode activates.
        # Short (3m) works for slow/tight tracks; faster tracks need more headway
        # to begin lookahead contraction smoothly and avoid floor rescue events.
        ("trajectory", "curve_local_commit_distance_ready_m"): (3.0, 0.75, 0.40, 10.0),
    }

    # ── Speed-control scaling params ──────────────────────────────────────────
    # Each entry: (section_path, key) → (base, onset, slope_per_mps, floor, ceiling)
    # Formula: derived = clamp(base + slope × max(0, v - onset), floor, ceiling)
    # Negative slope → param decreases with speed (e.g., smoothing, drag).
    # Positive slope → param increases with speed (e.g., map FF gain).
    # Fitted so highway (15 m/s) and autobahn (25 m/s) get exact overlay values.
    # Explicit overlay always wins.
    _SPEED_CONTROL_SCALING_PARAMS: dict[
        tuple[str, str], tuple[float, float, float, float, float]
    ] = {
        # steering_smoothing_alpha: 0.92 at ≤12 → 0.30 at 15+ m/s
        # Phase lag from high alpha is fine at low speed but causes oscillation at 15+ m/s.
        ("control.lateral", "steering_smoothing_alpha"):
            (0.92, 12.0, -0.207, 0.30, 0.92),
        ("lateral_control", "steering_smoothing_alpha"):
            (0.70, 12.0, -0.133, 0.30, 0.70),
        # pp_feedback_gain: integral term amplifies oscillation at high speed
        ("control.lateral", "pp_feedback_gain"):
            (0.075, 12.0, -0.025, 0.0, 0.075),
        # curve_feedforward: perception noise curvature creates positive feedback at speed
        # Slope -1/3 ensures gain reaches exactly 0.0 at 15 m/s (3 m/s above onset)
        ("control.lateral", "curve_feedforward_gain"):
            (1.0, 12.0, -1.0 / 3.0, 0.0, 1.0),
        ("control.lateral", "curve_feedforward_threshold"):
            (0.012, 12.0, -0.004, 0.0, 0.012),
        # pp_map_ff_gain: map feedforward gain (raised 0.8→1.0 when proportional ramp replaced step)
        ("control.lateral", "pp_map_ff_gain"):
            (1.0, 12.0, 0.0, 1.0, 1.0),
        # pp_speed_norm_min_scale: quadratic floor for PP gain normalization
        # At 15 m/s: 0.70 - 0.033×3 = 0.60; at 25 m/s: clamped to 0.50
        ("control.lateral", "pp_speed_norm_min_scale"):
            (0.70, 12.0, -0.033, 0.50, 0.70),
        # speed_drag_gain: removed 2026-09-26 (T-ACC-DRAG) — it was an artificial brake
        # (plant rb.drag=0) that bought curve-track passes with under-speed. Table entry
        # kept at 0 across speeds so the derive path and the base config agree.
        ("control.longitudinal", "speed_drag_gain"):
            (0.0, 12.0, 0.0, 0.0, 0.0),
        # accel_target_smoothing_alpha: more responsive accel tracking at high speed
        ("control.longitudinal", "accel_target_smoothing_alpha"):
            (0.86, 12.0, -0.087, 0.50, 0.86),
    }

    # ── Speed boolean gate params ─────────────────────────────────────────────
    # Each entry: (section_path, key) → (base_value, speed_threshold)
    # When target_speed > threshold, value flips to NOT base_value.
    # Explicit overlay always wins.
    _SPEED_BOOL_GATE_PARAMS: dict[
        tuple[str, str], tuple[bool, float]
    ] = {
        # pp_speed_norm_enabled: normalize PP gain by speed at high speed
        # Without this, PP gain v/L grows linearly → oscillation.
        ("control.lateral", "pp_speed_norm_enabled"): (False, 13.0),
    }

    def _derive_curvature_thresholds(self) -> None:
        """Auto-derive curvature thresholds from track geometry using 4th-root scaling.

        Formula: derived = base_value × (track_κ_max / reference_κ_max) ^ 0.25

        Only sets keys not explicitly present in the overlay config, so manual
        overrides always win.  Disabled when ``curve_auto_derive`` is false or
        no track geometry is loaded.
        """
        trajectory_cfg = self.config.get("trajectory", {})
        if not trajectory_cfg.get("curve_auto_derive", False):
            return
        if not self._reference_entry_track_curves:
            return

        kappa_max = max(c["curvature_abs"] for c in self._reference_entry_track_curves)
        if kappa_max < 1e-6:
            return  # degenerate track (all straights)

        ref_kappa = float(trajectory_cfg.get(
            "curve_auto_derive_reference_kappa_max", 0.025
        ))
        scale = (kappa_max / ref_kappa) ** 0.25

        raw_overlay = self.config.get("_raw_overlay", {})

        derived_count = 0
        for (section_path, key), base_value in self._DERIVABLE_CURVATURE_PARAMS.items():
            # Resolve config section (supports dotted paths like "control.lateral")
            parts = section_path.split(".")
            cfg_section = self.config
            overlay_section = raw_overlay
            for part in parts:
                cfg_section = cfg_section.setdefault(part, {})
                overlay_section = overlay_section.get(part, {}) if isinstance(overlay_section, dict) else {}

            # Only set if NOT explicitly overridden in the overlay
            if isinstance(overlay_section, dict) and key in overlay_section:
                continue

            derived_value = round(base_value * scale, 6)
            cfg_section[key] = derived_value
            derived_count += 1

        if derived_count > 0:
            logger.info(
                "[CURVE_AUTO_DERIVE] track κ_max=%.4f, scale=%.3f, "
                "derived %d/%d curvature thresholds",
                kappa_max, scale, derived_count,
                len(self._DERIVABLE_CURVATURE_PARAMS),
            )

    def _derive_mpc_weights(self) -> None:
        """Auto-derive MPC cost function weights from track geometry and speed.

        Formula: derived = clamp(base × (a_lat_active / a_lat_ref)^exponent, base, max)
        where:
          a_lat_active = v_target² × κ_mpc_active  (centripetal demand on this track)
          a_lat_ref    = v_ref²   × ref_kappa       (demand at the calibration point)
          κ_mpc_active = min(track_κ_max, mpc_max_curvature)

        Using centripetal acceleration (v²×κ) as the scaling signal means the derived
        weight correctly accounts for vehicle speed — a low-speed tight curve has lower
        lateral demand than a high-speed gentle curve with the same κ.

        Only applies when curve_auto_derive is enabled and a track profile is loaded.
        Explicit overlay keys always win.
        """
        trajectory_cfg = self.config.get("trajectory", {})
        if not trajectory_cfg.get("curve_auto_derive", False):
            return
        if not self._reference_entry_track_curves:
            return

        kappa_max = max(c["curvature_abs"] for c in self._reference_entry_track_curves)
        if kappa_max < 1e-6:
            return

        # Clamp to MPC operating range — curvature guard blocks MPC above this threshold
        mpc_max_kappa = float(
            self.config.get("control", {})
            .get("regime", {})
            .get("mpc_max_curvature", 0.020)
        )
        kappa_mpc_active = min(kappa_max, mpc_max_kappa)

        target_speed = float(trajectory_cfg.get("target_speed", 12.0))
        a_lat_active = (target_speed ** 2) * kappa_mpc_active

        raw_overlay = self.config.get("_raw_overlay", {})

        derived_count = 0
        for (section_path, key), (base_val, v_ref, ref_kappa, exponent, max_val) in \
                self._MPC_WEIGHT_AUTO_DERIVE_PARAMS.items():
            parts = section_path.split(".")
            cfg_section = self.config
            overlay_section = raw_overlay
            for part in parts:
                cfg_section = cfg_section.setdefault(part, {})
                overlay_section = (
                    overlay_section.get(part, {})
                    if isinstance(overlay_section, dict) else {}
                )

            # Explicit overlay wins
            if isinstance(overlay_section, dict) and key in overlay_section:
                continue

            a_lat_ref = (v_ref ** 2) * ref_kappa
            ratio = a_lat_active / a_lat_ref
            derived = round(
                min(max_val, max(base_val, base_val * (ratio ** exponent))), 6
            )
            cfg_section[key] = derived
            derived_count += 1

        if derived_count > 0:
            logger.info(
                "[MPC_WEIGHT_DERIVE] track κ_max=%.4f, κ_mpc_active=%.4f, "
                "v_target=%.1f m/s, a_lat_active=%.3f m/s², derived %d MPC weight(s)",
                kappa_max, kappa_mpc_active, target_speed, a_lat_active, derived_count,
            )

    def _derive_speed_params(self) -> None:
        """Auto-derive speed-dependent parameters from target_speed.

        Three derivation tables:
        1. _SPEED_DEPENDENT_PARAMS: distance/time params using time-constant formula
           derived = clamp(max(base, v × tc), base, max)
        2. _SPEED_CONTROL_SCALING_PARAMS: control gains using linear ramp formula
           derived = clamp(base + slope × max(0, v - onset), floor, ceiling)
        3. _SPEED_BOOL_GATE_PARAMS: boolean gates that flip above a speed threshold

        Only applies when curve_auto_derive is enabled. Explicit overlay keys win.
        """
        trajectory_cfg = self.config.get("trajectory", {})
        if not trajectory_cfg.get("curve_auto_derive", False):
            return
        if not self._reference_entry_track_curves:
            return

        kappa_max = max(c["curvature_abs"] for c in self._reference_entry_track_curves)
        if kappa_max < 1e-6:
            return

        mpc_max_kappa = float(
            self.config.get("control", {})
            .get("regime", {})
            .get("mpc_max_curvature", 0.020)
        )
        is_tight_track = kappa_max > mpc_max_kappa
        target_speed = float(trajectory_cfg.get("target_speed", 12.0))

        raw_overlay = self.config.get("_raw_overlay", {})

        derived_count = 0

        # ── Table 1: time-constant params (commit distance, etc.) ──
        for (section_path, key), (base_val, tc_gentle, tc_tight, max_val) in \
                self._SPEED_DEPENDENT_PARAMS.items():
            cfg_section, overlay_section = self._resolve_config_section(
                section_path, raw_overlay
            )
            if isinstance(overlay_section, dict) and key in overlay_section:
                continue
            time_const = tc_tight if is_tight_track else tc_gentle
            derived = round(min(max_val, max(base_val, target_speed * time_const)), 6)
            cfg_section[key] = derived
            derived_count += 1

        # ── Table 2: linear-ramp control scaling params ──
        for (section_path, key), (base_val, onset, slope, floor_val, ceil_val) in \
                self._SPEED_CONTROL_SCALING_PARAMS.items():
            cfg_section, overlay_section = self._resolve_config_section(
                section_path, raw_overlay
            )
            if isinstance(overlay_section, dict) and key in overlay_section:
                continue
            excess = max(0.0, target_speed - onset)
            derived = round(min(ceil_val, max(floor_val, base_val + slope * excess)), 6)
            cfg_section[key] = derived
            derived_count += 1

        # ── Table 3: boolean speed gates ──
        for (section_path, key), (base_val, threshold) in \
                self._SPEED_BOOL_GATE_PARAMS.items():
            cfg_section, overlay_section = self._resolve_config_section(
                section_path, raw_overlay
            )
            if isinstance(overlay_section, dict) and key in overlay_section:
                continue
            derived = (not base_val) if target_speed > threshold else base_val
            cfg_section[key] = derived
            derived_count += 1

        if derived_count > 0:
            logger.info(
                "[SPEED_PARAM_DERIVE] target_speed=%.1f m/s, κ_max=%.4f, "
                "tight_track=%s, derived %d speed-dependent param(s)",
                target_speed, kappa_max, is_tight_track, derived_count,
            )

    def _sync_target_speed(self) -> None:
        """Auto-propagate trajectory.target_speed → control + speed_planner.

        Eliminates the need to set target_speed in multiple locations.
        trajectory.target_speed is the single source of truth; this syncs it to
        control.longitudinal.target_speed and (unless explicitly overridden)
        to speed_planner.accel_speed_max / decel_speed_max.
        """
        traj_speed = self.config.get("trajectory", {}).get("target_speed")
        if traj_speed is None:
            return
        self.config.setdefault("control", {}).setdefault(
            "longitudinal", {}
        )["target_speed"] = traj_speed
        raw = self.config.get("_raw_overlay", {})
        sp = self.config.setdefault("trajectory", {}).setdefault(
            "speed_planner", {}
        )
        raw_sp = raw.get("trajectory", {}).get("speed_planner", {}) if isinstance(raw, dict) else {}
        if "accel_speed_max" not in raw_sp:
            sp["accel_speed_max"] = traj_speed
        if "decel_speed_max" not in raw_sp:
            sp["decel_speed_max"] = traj_speed
        logger.info(
            "[TARGET_SPEED_SYNC] trajectory.target_speed=%.1f → synced to control + speed_planner",
            traj_speed,
        )

    def _resolve_config_section(
        self, section_path: str, raw_overlay: dict
    ) -> tuple[dict, dict]:
        """Resolve a dotted section path into config and overlay sub-dicts."""
        parts = section_path.split(".")
        cfg_section = self.config
        overlay_section = raw_overlay
        for part in parts:
            cfg_section = cfg_section.setdefault(part, {})
            overlay_section = (
                overlay_section.get(part, {})
                if isinstance(overlay_section, dict) else {}
            )
        return cfg_section, overlay_section

    def _update_track_odometer(self, vehicle_state_dict: dict) -> float:
        """Accumulate driven distance from vehicle position for map-based lookups.

        Replaces the unused roadCenterReferenceT Unity signal with dead-reckoning
        odometry.  Position deltas > 5 m in a single frame are treated as teleports
        and skipped so the odometer isn't corrupted by resets or editor jumps.
        """
        if self._reference_entry_track_total_length_m is None:
            return self._track_odometer_m
        pos = self._extract_position(vehicle_state_dict)
        if _camera_lane_mode(self):
            from physics_clock_contract import parse_physics_clock
            clock = parse_physics_clock(vehicle_state_dict.get('physicsClockJson'), expected_kind='vehicle',
                expected_unity_frame_count=vehicle_state_dict.get('unityFrameCount'))
            if (clock.clock is None or not clock.clock.pose_clock_supported or
                    clock.clock.simulation_time_s-clock.clock.physics_time_s>clock.clock.fixed_delta_time_s+1e-6):
                return self._track_odometer_m
            previous_epoch = getattr(self, '_camera_odometer_epoch', None)
            previous_position = getattr(self, '_track_odometer_last_pos', None)
            if previous_epoch == clock.clock.physics_time_s and previous_position is not None and np.array_equal(pos, previous_position):
                return self._track_odometer_m
            self._camera_odometer_epoch = clock.clock.physics_time_s
        try:
            _odo_t = float(vehicle_state_dict.get('unityTime', vehicle_state_dict.get('unity_time')))
        except (TypeError, ValueError):
            _odo_t = None
        if self._track_odometer_last_pos is None:
            # T-START-DISTANCE-ODOMETER-SEED (2026-11-23): the seed below was the track YAML's start_distance whatever the launcher told the PLAYER, so a
            # run started elsewhere (--start-distance 62 on an I-79 section: YAML 10) indexed the map 52 m behind on every frame. The first frame's GT
            # station is where the car is; it replaces the declared start only when the two differ by more than the station resolves.
            _cfg_seed = ((self.config or {}).get('trajectory', {}) or {}) if isinstance(getattr(self, 'config', None), dict) else {}
            _declared = float(self._track_odometer_m)
            _gt_station = vehicle_state_dict.get('gtStationM', vehicle_state_dict.get('gt_station_m'))
            _gt_plan = plan_view_station_m(_gt_station, getattr(self, '_track_grade_table', None))
            _seed, _seed_source = map_odometer_seed_m(_declared, _gt_plan, self._reference_entry_track_total_length_m,
                                                      getattr(self, '_track_sample_spacing_m', 1.0), bool(getattr(self, '_track_loop', True)),
                                                      _cfg_seed.get('map_odometer_seed_source', 'track_yaml'))
            self._map_odometer_seed_record = {"mode": str(_cfg_seed.get('map_odometer_seed_source', 'track_yaml')), "source": _seed_source,
                                              "seed_m": float(_seed), "declared_start_m": _declared,
                                              "gt_station_first_frame_m": float(_gt_station) if isinstance(_gt_station, (int, float)) and math.isfinite(_gt_station) else None,
                                              "gt_station_plan_view_m": _gt_plan}
            if _seed_source == "gt_station":
                logger.info(f"Map odometer seeded from Unity's station {_seed:.2f} m (track YAML start_distance {_declared:.2f} m)")
                _total_seed = float(self._reference_entry_track_total_length_m)
                self._track_odometer_m = _seed % _total_seed if bool(getattr(self, '_track_loop', True)) and _total_seed > 0.0 else _seed
                self._track_odometer_unwrapped_m = _seed
                self._track_odometer_raw_m = _seed
        if self._track_odometer_last_pos is not None:
            self._map_odometer_update_count += 1
            delta_car = float(np.linalg.norm(pos - self._track_odometer_last_pos))
            delta = delta_car
            _last_t = getattr(self, '_track_odometer_last_time', None)
            _cfg_t = ((self.config or {}).get('trajectory', {}) or {}) if isinstance(getattr(self, 'config', None), dict) else {}
            _bound = map_odometer_teleport_bound_m(vehicle_state_dict.get('speed', 0.0),
                                                   (_odo_t - _last_t) if (_odo_t is not None and _last_t is not None) else None,
                                                   _cfg_t.get('map_odometer_teleport_bound', 'fixed_5m'))
            if 0.0 < delta_car < _bound:  # guard against teleports
                # T-MAP-ODOMETER-LEADS-GT (2026-11-13): |Δposition| is the CAR's path length, but every map station (horizon, FF, profile, hand-off, lead κ̄) is
                # the CENTRELINE's arc length. A car e metres right of the centreline on an arc of curvature κ (+left) travels (R + e)/R = (1 + κ·e) per
                # centreline metre — the Frenet denominator the LMPC's own model carries. At e = +1.8 m (the right lane) hill's two left R100 arcs put the
                # station 2.6–5.2 m AHEAD of the ground truth (right arcs: behind): every preview-based term pre-steered / braked / handed off 3–6 m early,
                # and the stage-1c course lead turned the 3.6 m at C2 into +1.3° of heading state. Replayed from the recorded position and corrected, the
                # residual at every κ fiducial is ≤ 0.5 m on hill / s_loop / hairpin / mixed. `map_odometer_lane_offset_correction: false` = the legacy integrator.
                _traj_cfg = ((self.config or {}).get('trajectory', {}) or {}) if isinstance(self.config, dict) else {}
                if bool(_traj_cfg.get('map_odometer_lane_offset_correction', True)):
                    try:
                        if _camera_lane_mode(self):
                            estimator = self._camera_lane_estimator()
                            e_right = (float(estimator.observer._x[0]) if estimator.observer._x is not None
                                       else estimator.map.lane_center(estimator.spawn_lane))
                        else:
                            e_right = float(vehicle_state_dict.get('roadFrameLateralOffset', vehicle_state_dict.get('road_frame_lateral_offset', 0.0)) or 0.0)
                    except (TypeError, ValueError):
                        e_right = 0.0
                    if not np.isfinite(e_right):
                        e_right = 0.0
                    kappa_here = float(self._map_curvature_at_distance(self._track_odometer_m))
                    delta = delta_car / max(0.2, 1.0 + kappa_here * e_right)
                self._track_odometer_m += delta
                self._track_odometer_unwrapped_m += delta
                self._track_odometer_raw_m += delta_car
                self._track_odometer_last_deltas_m = (getattr(self, '_track_odometer_last_deltas_m', (0.0, 0.0))[1], delta)
                try:
                    _gt_ld = float(vehicle_state_dict.get('groundTruthLookaheadDistance', vehicle_state_dict.get('ground_truth_lookahead_distance')))
                    if math.isfinite(_gt_ld) and _gt_ld > 0.0:
                        self._gt_lookahead_distance_m = _gt_ld
                except (TypeError, ValueError):
                    pass
                total = float(self._reference_entry_track_total_length_m)
                if total > 0.0 and self._track_loop:
                    self._track_odometer_m = self._track_odometer_m % total
            elif delta >= _bound:
                self._map_odometer_teleport_skip_count += 1
        self._track_odometer_last_pos = pos
        self._track_odometer_last_time = _odo_t
        return self._track_odometer_m

    def _map_curvature_at_distance(self, distance_m: float) -> float:
        """Return the signed map curvature (1/m) at a given arc-length position.

        Sign convention: positive = left turn, negative = right turn.
        Returns 0.0 when the position falls on a straight segment or no map is loaded.
        """
        total = self._reference_entry_track_total_length_m
        curves = self._reference_entry_track_curves
        if total is None:
            return 0.0
        self._map_segment_lookup_count += 1
        d = float(distance_m) % float(total)
        self._map_segment_lookup_success_count += 1
        for curve in curves:
            if float(curve["start_m"]) <= d < float(curve["end_m"]):
                sign = float(curve.get("direction_sign", 1.0))
                return float(curve["curvature_abs"]) * sign
        return 0.0

    def _map_curvature_horizon_signed(self, distances: list) -> list:
        """Return signed map curvature at each arc-length distance in *distances*.

        Uses the same track profile as _map_curvature_at_distance but avoids
        per-call overhead by iterating segments once.  Returned list has the
        same length as *distances*.
        """
        total = self._reference_entry_track_total_length_m
        curves = self._reference_entry_track_curves
        if total is None or not curves:
            return [0.0] * len(distances)
        result = []
        total_f = float(total)
        for d_raw in distances:
            d = float(d_raw) % total_f
            kappa = 0.0
            for curve in curves:
                if float(curve["start_m"]) <= d < float(curve["end_m"]):
                    sign = float(curve.get("direction_sign", 1.0))
                    kappa = float(curve["curvature_abs"]) * sign
                    break
            result.append(kappa)
        return result

    @staticmethod
    def _abs_curvature_or_none(value: object) -> Optional[float]:
        """Return finite absolute curvature or None."""
        if not isinstance(value, (int, float)):
            return None
        curv = float(value)
        if not math.isfinite(curv):
            return None
        return abs(curv)

    def _map_health_snapshot(self) -> tuple[bool, bool, float, int, float]:
        """Return map-health tuple for telemetry and source selection."""
        configured_track = str(self._runtime_track_id or "").strip().lower()
        loaded_track = str(self._reference_entry_track_name or "").strip().lower()
        track_match_ok = (
            not configured_track
            or configured_track == "unknown"
            or not loaded_track
            or configured_track == loaded_track
        )
        lookup_rate = 0.0
        if self._map_segment_lookup_count > 0:
            lookup_rate = float(
                self._map_segment_lookup_success_count / self._map_segment_lookup_count
            )
        odometer_jump_rate = 0.0
        if self._map_odometer_update_count > 0:
            odometer_jump_rate = float(
                self._map_odometer_teleport_skip_count / self._map_odometer_update_count
            )
        map_health_ok = bool(
            self._track_profile_loaded
            and track_match_ok
            and lookup_rate >= 0.99
            and odometer_jump_rate <= self._map_odometer_jump_rate_max
        )
        return (
            map_health_ok,
            track_match_ok,
            lookup_rate,
            int(self._map_odometer_teleport_skip_count),
            odometer_jump_rate,
        )

    def _select_primary_curvature(
        self,
        *,
        map_abs: Optional[float],
        gt_abs: Optional[float],
        lane_context_abs: Optional[float],
        map_health_ok: bool,
    ) -> tuple[float, str, str]:
        """Select single-owner primary curvature with source-switch hysteresis."""

        valid = {
            "map_track": map_abs if map_health_ok and map_abs is not None else None,
            "ground_truth": gt_abs,
            "lane_context": lane_context_abs,
        }
        desired_source = "lane_context"
        selection_reason = "gt_unavailable_switch_to_lane"
        if valid["map_track"] is not None:
            desired_source = "map_track"
            selection_reason = "map_ok"
        elif valid["ground_truth"] is not None:
            desired_source = "ground_truth"
            selection_reason = (
                "map_untrusted_switch_to_gt" if map_abs is not None else "map_unavailable"
            )

        if self._curvature_source_active is None:
            # First selection of the run: adopt the desired source without hysteresis.
            self._curvature_source_active = desired_source

        if desired_source != self._curvature_source_active:
            if self._curvature_source_candidate == desired_source:
                self._curvature_source_candidate_frames += 1
            else:
                self._curvature_source_candidate = desired_source
                self._curvature_source_candidate_frames = 1
            if self._curvature_source_candidate_frames >= self._curvature_source_switch_on_frames:
                self._curvature_source_active = desired_source
                self._curvature_source_candidate = None
                self._curvature_source_candidate_frames = 0
            else:
                selection_reason = "hysteresis_hold"
        else:
            self._curvature_source_candidate = None
            self._curvature_source_candidate_frames = 0

        active_source = self._curvature_source_active
        active_value = valid.get(active_source)
        if active_value is None:
            for source in ("map_track", "ground_truth", "lane_context"):
                candidate = valid.get(source)
                if candidate is not None:
                    active_source = source
                    active_value = candidate
                    break
        if active_value is None:
            active_value = 0.0
            active_source = "lane_context"
        return float(active_value), str(active_source), str(selection_reason)

    def _compute_reference_entry_preview(
        self,
        vehicle_state_dict: dict,
        lane_coeffs: object,
        base_lookahead_m: float,
        path_curvature: float,
        current_speed_mps: float,
    ) -> dict:
        """
        Compute upcoming-curve preview for reference-lookahead scheduling.

        Default mode is map-free (lane preview + current curvature). Optional
        track mode can supply distance-to-curve when explicitly configured.
        """
        preview_curvature_abs = abs(float(path_curvature))
        preview_curvature_signed = float(path_curvature)
        path_curvature_abs = abs(float(path_curvature))
        preview_source = "path_curvature"
        distance_to_curve_start_m = None
        time_to_curve_s = None
        current_curve_progress_ratio = None
        preview_confidence = np.nan
        curvature_horizon_signed = None
        curvature_horizon_distances = None

        try:
            # Map-priority curve detection: pass the pre-computed map curvature
            # horizon (built earlier in the per-frame logic) so get_curve_context
            # can use clean ground-truth κ instead of noise-amplified vision.
            # The fields are populated whether or not map data is valid; the
            # callee falls back to vision when the array is empty/None.
            _map_horizon_signed = getattr(
                self, "_map_curvature_preview_horizon_signed", None
            )
            _map_horizon_distances = getattr(
                self, "_map_curvature_preview_horizon_distances", None
            )
            if lane_coeffs is not None:
                curve_context = self.trajectory_planner.get_curve_context(
                    lane_coeffs,
                    base_lookahead=float(base_lookahead_m),
                    horizon_m=float(
                        self.trajectory_config.get(
                            "curve_context_preview_horizon_m",
                            max(25.0, float(base_lookahead_m) * 2.5),
                        )
                    ),
                    step_m=float(
                        self.trajectory_config.get("curve_context_preview_step_m", 1.0)
                    ),
                    curve_start_curvature=float(
                        self.trajectory_config.get(
                            "curve_context_curve_start_curvature",
                            self.trajectory_config.get(
                                "reference_lookahead_entry_preview_curvature_min",
                                0.006,
                            ),
                        )
                    ),
                    curvature_gain=float(
                        self.trajectory_config.get("curve_context_curvature_gain", 6.0)
                    ),
                    current_speed_mps=float(current_speed_mps),
                    map_curvature_horizon_signed=_map_horizon_signed,
                    map_curvature_distances=_map_horizon_distances,
                    physical_curve_threshold=float(
                        self.trajectory_config.get(
                            "curve_context_physical_curve_threshold", 0.010
                        )
                    ),
                    use_map_priority=bool(
                        self.trajectory_config.get(
                            "curve_context_use_map_priority", True
                        )
                    ),
                    vision_near_field_skip_m=float(
                        self.trajectory_config.get(
                            "curve_context_vision_near_field_skip_m", 10.0
                        )
                    ),
                    vision_window_size_m=float(
                        self.trajectory_config.get(
                            "curve_context_vision_window_size_m", 5.0
                        )
                    ),
                    vision_min_consecutive=int(
                        self.trajectory_config.get(
                            "curve_context_vision_min_consecutive", 3
                        )
                    ),
                )
                if isinstance(curve_context, dict) and bool(curve_context.get("valid", False)):
                    preview_curvature_abs = float(
                        curve_context.get("preview_curvature_abs", preview_curvature_abs)
                    )
                    _ctx_source = str(curve_context.get("source", "horizon_profile"))
                    # The vision path applies `curvature_gain` (≈6×) to amplify
                    # near-field κ for intent sensitivity, so we divide it back
                    # out here for the lane_context contract value (physical
                    # units). The map-priority path returns physical κ already
                    # (no gain), so we pass it through unchanged.
                    if _ctx_source.startswith("map"):
                        path_curvature_abs = float(
                            curve_context.get("path_curvature_abs", path_curvature_abs)
                        )
                    else:
                        _curve_context_gain = max(
                            1.0,
                            float(
                                self.trajectory_config.get(
                                    "curve_context_curvature_gain", 1.0
                                )
                            ),
                        )
                        path_curvature_abs = (
                            float(curve_context.get("path_curvature_abs", path_curvature_abs))
                            / _curve_context_gain
                        )
                    distance_to_curve_start_m = curve_context.get("distance_to_curve_start_m")
                    time_to_curve_s = curve_context.get("time_to_curve_s")
                    preview_confidence = float(curve_context.get("confidence", np.nan))
                    preview_source = _ctx_source
                    # MPC curvature preview: signed horizon + distance arrays
                    curvature_horizon_signed = curve_context.get("curvature_horizon_signed")
                    curvature_horizon_distances = curve_context.get("distance_horizon_m")
        except Exception:
            pass

        try:
            if lane_coeffs is not None:
                preview_lookahead = max(
                    0.5,
                    float(base_lookahead_m) * max(1.0, float(self._reference_entry_preview_scale)),
                )
                lane_preview = self.trajectory_planner.get_curvature_at_lookahead(
                    lane_coeffs,
                    preview_lookahead,
                )
                if lane_preview is not None and math.isfinite(float(lane_preview)):
                    lane_preview_abs = abs(float(lane_preview))
                    if lane_preview_abs > preview_curvature_abs:
                        preview_curvature_abs = lane_preview_abs
                        preview_curvature_signed = float(lane_preview)
                        preview_source = "lane_preview"
        except Exception:
            pass

        in_curve_threshold = float(
            self.trajectory_config.get(
                "reference_lookahead_entry_hysteresis_on",
                self.trajectory_config.get("reference_lookahead_entry_preview_curvature_min", 0.0),
            )
        )
        result = {
            "distance_to_curve_start_m": (
                float(distance_to_curve_start_m)
                if isinstance(distance_to_curve_start_m, (int, float))
                and math.isfinite(float(distance_to_curve_start_m))
                else None
            ),
            "preview_curvature_abs": float(preview_curvature_abs),
            "preview_curvature_signed": float(preview_curvature_signed),
            "path_curvature_abs": float(path_curvature_abs),
            "time_to_curve_s": (
                float(time_to_curve_s)
                if isinstance(time_to_curve_s, (int, float)) and math.isfinite(float(time_to_curve_s))
                else None
            ),
            "confidence": (
                float(preview_confidence)
                if isinstance(preview_confidence, (int, float))
                and math.isfinite(float(preview_confidence))
                else np.nan
            ),
            "in_curve": bool(
                in_curve_threshold > 0.0 and abs(float(path_curvature)) >= in_curve_threshold
            ),
            "current_curve_progress_ratio": None,
            "source": preview_source,
            "curvature_horizon_signed": curvature_horizon_signed,
            "curvature_horizon_distances": curvature_horizon_distances,
        }
        if self._reference_entry_source == "map_free":
            return result

        total = self._reference_entry_track_total_length_m
        curves = self._reference_entry_track_curves
        if total is None or not curves:
            return result

        road_t_raw = vehicle_state_dict.get("roadCenterReferenceT")
        if road_t_raw is None:
            road_t_raw = vehicle_state_dict.get("road_center_reference_t")
        if isinstance(road_t_raw, (int, float)) and math.isfinite(float(road_t_raw)):
            road_t = float(road_t_raw)
            if road_t > 1.5:
                distance_m = road_t % float(total)
            else:
                distance_m = (road_t % 1.0) * float(total)
        else:
            # Unity is not sending roadCenterReferenceT — fall back to the
            # dead-reckoning odometer updated each frame in _update_track_odometer.
            distance_m = self._track_odometer_m % float(total)

        current_curve = None
        for curve in curves:
            if float(curve["start_m"]) <= distance_m < float(curve["end_m"]):
                current_curve = curve
                break

        if current_curve is not None:
            track_curvature_abs = float(current_curve["curvature_abs"])
            track_curvature_signed = track_curvature_abs * float(
                current_curve.get("direction_sign", 1.0) or 1.0
            )
            if self._reference_entry_source == "track":
                result["preview_curvature_abs"] = track_curvature_abs
                result["preview_curvature_signed"] = track_curvature_signed
                result["source"] = "track"
            else:
                result["preview_curvature_abs"] = max(
                    float(result["preview_curvature_abs"]),
                    track_curvature_abs,
                )
                result["preview_curvature_signed"] = track_curvature_signed
                result["source"] = f"{preview_source}+track"
            result["distance_to_curve_start_m"] = 0.0
            result["in_curve"] = True
            result["track_distance_m"] = float(distance_m)
            curve_len_m = max(1e-6, float(current_curve["end_m"]) - float(current_curve["start_m"]))
            current_curve_progress_ratio = float(
                np.clip(
                    (float(distance_m) - float(current_curve["start_m"])) / curve_len_m,
                    0.0,
                    1.0,
                )
            )
            result["current_curve_progress_ratio"] = current_curve_progress_ratio
            return result

        next_curve = None
        next_delta = None
        for curve in curves:
            delta = float(curve["start_m"]) - float(distance_m)
            if delta < 0.0:
                delta += float(total)
            if next_delta is None or delta < next_delta:
                next_delta = delta
                next_curve = curve

        if next_curve is None or next_delta is None:
            return result

        track_curvature_abs = float(next_curve["curvature_abs"])
        track_curvature_signed = track_curvature_abs * float(
            next_curve.get("direction_sign", 1.0) or 1.0
        )
        if self._reference_entry_source == "track":
            result["preview_curvature_abs"] = track_curvature_abs
            result["preview_curvature_signed"] = track_curvature_signed
            result["source"] = "track"
        else:
            result["preview_curvature_abs"] = max(
                float(result["preview_curvature_abs"]),
                track_curvature_abs,
            )
            result["preview_curvature_signed"] = track_curvature_signed
            result["source"] = f"{preview_source}+track"
        result["distance_to_curve_start_m"] = float(next_delta)
        result["in_curve"] = False
        result["track_distance_m"] = float(distance_m)
        result["current_curve_progress_ratio"] = None
        return result

    def _update_curve_anticipation_state(self, score_raw: float) -> tuple[float, bool]:
        """Apply EMA + hysteresis persistence to the anticipation score."""
        if not self.curve_anticipation_enabled:
            self._curve_anticipation_score_filtered = 0.0
            self._curve_anticipation_active = False
            self._curve_anticipation_on_counter = 0
            self._curve_anticipation_off_counter = 0
            return 0.0, False

        alpha = float(
            self.trajectory_config.get('curve_anticipation_score_ema_alpha', 0.35)
        )
        alpha = max(0.0, min(1.0, alpha))
        score_filtered = (
            alpha * float(score_raw)
            + (1.0 - alpha) * float(self._curve_anticipation_score_filtered)
        )
        score_filtered = max(0.0, min(1.0, score_filtered))
        self._curve_anticipation_score_filtered = score_filtered

        score_on = float(
            self.trajectory_config.get('curve_anticipation_score_on', 0.55)
        )
        score_off = float(
            self.trajectory_config.get('curve_anticipation_score_off', 0.40)
        )
        if score_off > score_on:
            score_off = score_on
        on_frames = max(
            1,
            int(self.trajectory_config.get('curve_anticipation_on_frames', 2)),
        )
        off_frames = max(
            1,
            int(self.trajectory_config.get('curve_anticipation_off_frames', 2)),
        )

        if self._curve_anticipation_active:
            if score_filtered <= score_off:
                self._curve_anticipation_off_counter += 1
            else:
                self._curve_anticipation_off_counter = 0
            if self._curve_anticipation_off_counter >= off_frames:
                self._curve_anticipation_active = False
                self._curve_anticipation_off_counter = 0
                self._curve_anticipation_on_counter = 0
        else:
            if score_filtered >= score_on:
                self._curve_anticipation_on_counter += 1
            else:
                self._curve_anticipation_on_counter = 0
            if self._curve_anticipation_on_counter >= on_frames:
                self._curve_anticipation_active = True
                self._curve_anticipation_on_counter = 0
                self._curve_anticipation_off_counter = 0
        return float(score_filtered), bool(self._curve_anticipation_active)

    @staticmethod
    def _normalize_distractor_guard_term(value: float, value_min: float, value_max: float) -> float:
        try:
            value_f = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(value_f):
            return 0.0
        if value_max <= value_min:
            return 1.0 if value_f >= value_min else 0.0
        if value_f <= value_min:
            return 0.0
        if value_f >= value_max:
            return 1.0
        alpha = (value_f - value_min) / max(1e-6, value_max - value_min)
        return float(alpha * alpha * (3.0 - 2.0 * alpha))

    @staticmethod
    def _reverse_distractor_guard_progress(value: float | None, start: float, end: float) -> float:
        if value is None:
            return 1.0
        try:
            progress = float(value)
        except (TypeError, ValueError):
            return 1.0
        if not math.isfinite(progress):
            return 1.0
        progress = max(0.0, min(1.0, progress))
        if end <= start:
            return 0.0 if progress >= start else 1.0
        if progress <= start:
            return 1.0
        if progress >= end:
            return 0.0
        alpha = (progress - start) / max(1e-6, end - start)
        smooth = alpha * alpha * (3.0 - 2.0 * alpha)
        return float(1.0 - smooth)

    def _update_local_curve_reference_distractor_guard(
        self,
        *,
        vehicle_state_dict: dict,
        local_curve_reference: dict,
        current_speed_mps: float,
        curve_local_state: str,
        current_curve_progress_ratio: float | None,
        road_curvature_abs: float | None,
        preview_curvature_abs: float | None,
    ) -> dict:
        trajectory_cfg = self.trajectory_config if isinstance(self.trajectory_config, dict) else {}
        result = {
            "active": False,
            "reason": "inactive",
            "dwell_frames": int(self._local_curve_reference_distractor_guard_dwell_frames),
            "trigger_raw_delta_m": float(self._local_curve_reference_distractor_guard_trigger_raw_delta_m),
            "exit_raw_delta_m": float(self._local_curve_reference_distractor_guard_last_exit_raw_delta_m),
            "trigger_weight": 0.0,
            "guard_blend_floor": 0.0,
            "guard_max_blend": 0.0,
            "rebuild": False,
            "config_override": None,
        }
        if not bool(trajectory_cfg.get("local_curve_reference_distractor_guard_enabled", True)):
            self._local_curve_reference_distractor_guard_active = False
            self._local_curve_reference_distractor_guard_on_counter = 0
            self._local_curve_reference_distractor_guard_off_counter = 0
            self._local_curve_reference_distractor_guard_dwell_frames = 0
            self._local_curve_reference_distractor_guard_trigger_raw_delta_m = float("nan")
            return result

        candidate_present = float(vehicle_state_dict.get("radar_fwd_candidate_present", 0.0) or 0.0) > 0.5
        reject_reason = str(vehicle_state_dict.get("radar_fwd_reject_reason", "none") or "none")
        wrong_target_rejected = candidate_present and reject_reason in {"wrong_lane", "opposite_direction"}
        local_valid = bool(local_curve_reference.get("local_curve_reference_valid", False))
        local_fallback = bool(local_curve_reference.get("local_curve_reference_fallback_active", False))
        raw_delta_m = float(local_curve_reference.get("local_curve_reference_raw_delta_m", 0.0) or 0.0)
        curve_state = str(curve_local_state or "").strip().upper()
        active_state = curve_state in {"ENTRY", "COMMIT"}
        state_ok = curve_state in {"STRAIGHT", "REARM", "ENTRY", "COMMIT"}
        curvature_metric = 0.0
        for candidate in (
            road_curvature_abs,
            preview_curvature_abs,
            local_curve_reference.get("local_curve_reference_arc_curvature_abs"),
        ):
            try:
                curvature_metric = abs(float(candidate or 0.0))
            except (TypeError, ValueError):
                curvature_metric = 0.0
            if math.isfinite(curvature_metric) and curvature_metric > 1e-6:
                break

        speed_on = float(
            trajectory_cfg.get(
                "local_curve_reference_distractor_guard_active_speed_on",
                trajectory_cfg.get("local_curve_reference_distractor_guard_speed_on", 12.5),
            )
            if active_state
            else trajectory_cfg.get("local_curve_reference_distractor_guard_speed_on", 12.5)
            or 12.5
        )
        speed_full = float(
            trajectory_cfg.get(
                "local_curve_reference_distractor_guard_active_speed_full",
                trajectory_cfg.get("local_curve_reference_distractor_guard_speed_full", 14.5),
            )
            if active_state
            else trajectory_cfg.get("local_curve_reference_distractor_guard_speed_full", 14.5)
            or 14.5
        )
        speed_weight = self._normalize_distractor_guard_term(
            current_speed_mps,
            speed_on,
            speed_full,
        )
        curvature_on = float(
            trajectory_cfg.get(
                "local_curve_reference_distractor_guard_active_curvature_on",
                trajectory_cfg.get("local_curve_reference_distractor_guard_curvature_on", 0.0015),
            )
            if active_state
            else trajectory_cfg.get("local_curve_reference_distractor_guard_curvature_on", 0.0015)
            or 0.0015
        )
        curvature_full = float(
            trajectory_cfg.get(
                "local_curve_reference_distractor_guard_active_curvature_full",
                trajectory_cfg.get("local_curve_reference_distractor_guard_curvature_full", 0.0020),
            )
            if active_state
            else trajectory_cfg.get("local_curve_reference_distractor_guard_curvature_full", 0.0020)
            or 0.0020
        )
        curvature_weight = self._normalize_distractor_guard_term(
            curvature_metric,
            curvature_on,
            curvature_full,
        )
        raw_delta_on = float(
            trajectory_cfg.get(
                "local_curve_reference_distractor_guard_active_raw_delta_on_m",
                trajectory_cfg.get("local_curve_reference_distractor_guard_raw_delta_on_m", 0.90),
            )
            if active_state
            else trajectory_cfg.get("local_curve_reference_distractor_guard_raw_delta_on_m", 0.90)
            or 0.90
        )
        raw_delta_full = float(
            trajectory_cfg.get(
                "local_curve_reference_distractor_guard_active_raw_delta_full_m",
                trajectory_cfg.get("local_curve_reference_distractor_guard_raw_delta_full_m", 2.20),
            )
            if active_state
            else trajectory_cfg.get("local_curve_reference_distractor_guard_raw_delta_full_m", 2.20)
            or 2.20
        )
        raw_delta_weight = self._normalize_distractor_guard_term(
            raw_delta_m,
            raw_delta_on,
            raw_delta_full,
        )
        early_progress_weight = self._reverse_distractor_guard_progress(
            current_curve_progress_ratio,
            float(
                trajectory_cfg.get("local_curve_reference_distractor_guard_progress_start", 0.18)
                or 0.18
            ),
            float(
                trajectory_cfg.get("local_curve_reference_distractor_guard_progress_end", 0.45)
                or 0.45
            ),
        )
        progress_gate_weight = (
            1.0
            if active_state
            and bool(
                trajectory_cfg.get(
                    "local_curve_reference_distractor_guard_active_ignore_progress_gate",
                    True,
                )
            )
            else early_progress_weight
        )
        trigger_weight = 0.0
        if (
            wrong_target_rejected
            and local_valid
            and not local_fallback
            and state_ok
            and raw_delta_m > 1e-6
        ):
            trigger_weight = min(
                speed_weight,
                curvature_weight,
                raw_delta_weight,
                progress_gate_weight,
            )
        result["trigger_weight"] = float(trigger_weight)

        active_min = float(
            trajectory_cfg.get(
                "local_curve_reference_distractor_guard_active_weight_min",
                trajectory_cfg.get("local_curve_reference_distractor_guard_weight_min", 0.35),
            )
            if active_state
            else trajectory_cfg.get("local_curve_reference_distractor_guard_weight_min", 0.35)
            or 0.35
        )
        qualifies = trigger_weight >= active_min
        on_frames = max(
            1,
            int(trajectory_cfg.get("local_curve_reference_distractor_guard_on_frames", 2)),
        )
        off_frames = max(
            1,
            int(trajectory_cfg.get("local_curve_reference_distractor_guard_off_frames", 3)),
        )
        min_dwell_frames = max(
            1,
            int(trajectory_cfg.get("local_curve_reference_distractor_guard_min_dwell_frames", 8)),
        )

        if self._local_curve_reference_distractor_guard_active:
            self._local_curve_reference_distractor_guard_dwell_frames += 1
            if qualifies:
                self._local_curve_reference_distractor_guard_off_counter = 0
            else:
                self._local_curve_reference_distractor_guard_off_counter += 1
                self._local_curve_reference_distractor_guard_last_exit_raw_delta_m = float(raw_delta_m)
            if (
                self._local_curve_reference_distractor_guard_dwell_frames >= min_dwell_frames
                and self._local_curve_reference_distractor_guard_off_counter >= off_frames
            ):
                self._local_curve_reference_distractor_guard_active = False
                self._local_curve_reference_distractor_guard_off_counter = 0
                self._local_curve_reference_distractor_guard_dwell_frames = 0
                self._local_curve_reference_distractor_guard_trigger_raw_delta_m = float("nan")
        else:
            self._local_curve_reference_distractor_guard_dwell_frames = 0
            if qualifies:
                self._local_curve_reference_distractor_guard_on_counter += 1
            else:
                self._local_curve_reference_distractor_guard_on_counter = 0
            if self._local_curve_reference_distractor_guard_on_counter >= on_frames:
                self._local_curve_reference_distractor_guard_active = True
                self._local_curve_reference_distractor_guard_on_counter = 0
                self._local_curve_reference_distractor_guard_off_counter = 0
                self._local_curve_reference_distractor_guard_dwell_frames = 1
                self._local_curve_reference_distractor_guard_trigger_raw_delta_m = float(raw_delta_m)
                self._local_curve_reference_distractor_guard_last_exit_raw_delta_m = float("nan")

        if not self._local_curve_reference_distractor_guard_active:
            result["reason"] = (
                "wrong_target_not_present"
                if not wrong_target_rejected
                else (
                    "local_reference_invalid"
                    if not local_valid or local_fallback
                    else (
                        "state_not_eligible"
                        if not state_ok
                        else "trigger_below_min"
                    )
                )
            )
            return result

        blend_floor_on = float(
            trajectory_cfg.get(
                "local_curve_reference_distractor_guard_active_blend_floor_on",
                trajectory_cfg.get("local_curve_reference_distractor_guard_blend_floor_on", 0.24),
            )
            if active_state
            else trajectory_cfg.get("local_curve_reference_distractor_guard_blend_floor_on", 0.24)
            or 0.24
        )
        blend_floor_full = float(
            trajectory_cfg.get(
                "local_curve_reference_distractor_guard_active_blend_floor_full",
                trajectory_cfg.get("local_curve_reference_distractor_guard_blend_floor_full", 0.46),
            )
            if active_state
            else trajectory_cfg.get("local_curve_reference_distractor_guard_blend_floor_full", 0.46)
            or 0.46
        )
        max_blend_on = float(
            trajectory_cfg.get(
                "local_curve_reference_distractor_guard_active_max_blend_on",
                trajectory_cfg.get("local_curve_reference_distractor_guard_max_blend_on", 0.24),
            )
            if active_state
            else trajectory_cfg.get("local_curve_reference_distractor_guard_max_blend_on", 0.24)
            or 0.24
        )
        max_blend_full = float(
            trajectory_cfg.get(
                "local_curve_reference_distractor_guard_active_max_blend_full",
                trajectory_cfg.get("local_curve_reference_distractor_guard_max_blend_full", 0.46),
            )
            if active_state
            else trajectory_cfg.get("local_curve_reference_distractor_guard_max_blend_full", 0.46)
            or 0.46
        )
        guard_blend_floor = (
            blend_floor_on
            if trigger_weight <= 1e-6
            else (
                blend_floor_on + (blend_floor_full - blend_floor_on) * trigger_weight
            )
        )
        guard_max_blend = (
            max_blend_on
            if trigger_weight <= 1e-6
            else (
                max_blend_on + (max_blend_full - max_blend_on) * trigger_weight
            )
        )
        guard_blend_floor = max(0.0, min(1.0, guard_blend_floor))
        guard_max_blend = max(guard_blend_floor, min(1.0, guard_max_blend))
        guarded_cfg = dict(trajectory_cfg)
        guarded_cfg["local_curve_reference_shadow_promote_blend_floor_on"] = guard_blend_floor
        guarded_cfg["local_curve_reference_shadow_promote_blend_floor_full"] = guard_blend_floor
        guarded_cfg["local_curve_reference_preactive_blend_floor_on"] = min(guard_blend_floor, 0.30)
        guarded_cfg["local_curve_reference_preactive_blend_floor_full"] = min(guard_blend_floor, 0.34)
        guarded_cfg["local_curve_reference_max_blend"] = guard_max_blend
        guarded_cfg["local_curve_reference_bounded_progress_unwind_enabled"] = True
        guarded_cfg["local_curve_reference_bounded_progress_unwind_start"] = float(
            trajectory_cfg.get(
                "local_curve_reference_distractor_guard_active_unwind_start",
                trajectory_cfg.get("local_curve_reference_distractor_guard_unwind_start", 0.18),
            )
            if active_state
            else trajectory_cfg.get("local_curve_reference_distractor_guard_unwind_start", 0.18)
            or 0.18
        )
        guarded_cfg["local_curve_reference_bounded_progress_unwind_end"] = float(
            trajectory_cfg.get(
                "local_curve_reference_distractor_guard_active_unwind_end",
                trajectory_cfg.get("local_curve_reference_distractor_guard_unwind_end", 0.45),
            )
            if active_state
            else trajectory_cfg.get("local_curve_reference_distractor_guard_unwind_end", 0.45)
            or 0.45
        )

        result.update(
            {
                "active": True,
                "reason": f"distractor_{reject_reason}",
                "dwell_frames": int(self._local_curve_reference_distractor_guard_dwell_frames),
                "trigger_raw_delta_m": float(
                    self._local_curve_reference_distractor_guard_trigger_raw_delta_m
                ),
                "exit_raw_delta_m": float(self._local_curve_reference_distractor_guard_last_exit_raw_delta_m),
                "guard_blend_floor": float(guard_blend_floor),
                "guard_max_blend": float(guard_max_blend),
                "rebuild": True,
                "config_override": guarded_cfg,
            }
        )
        return result

    def _update_reference_distractor_guard(
        self,
        *,
        vehicle_state_dict: dict,
        reference_point: dict | None,
        left_lane_line_x: float | None,
        right_lane_line_x: float | None,
        current_speed_mps: float,
        current_path_curvature: float | None,
        curve_local_state: str,
    ) -> dict:
        trajectory_cfg = self.trajectory_config if isinstance(self.trajectory_config, dict) else {}
        result = {
            "active": False,
            "reason": "inactive",
            "dwell_frames": int(self._reference_distractor_guard_dwell_frames),
            "trigger_center_error_m": float(self._reference_distractor_guard_trigger_center_error_m),
            "exit_center_error_m": float(self._reference_distractor_guard_last_exit_center_error_m),
            "trigger_weight": 0.0,
            "guard_blend_weight": 0.0,
            "center_error_m": 0.0,
            "width_error_m": 0.0,
            "expected_center_x_m": float("nan"),
            "expected_heading_rad": 0.0,
            "reference_override": None,
        }
        if not bool(trajectory_cfg.get("reference_distractor_guard_enabled", True)):
            self._reference_distractor_guard_active = False
            self._reference_distractor_guard_on_counter = 0
            self._reference_distractor_guard_off_counter = 0
            self._reference_distractor_guard_dwell_frames = 0
            self._reference_distractor_guard_trigger_center_error_m = float("nan")
            self._reference_distractor_guard_last_exit_center_error_m = float("nan")
            return result

        candidate_present = float(vehicle_state_dict.get("radar_fwd_candidate_present", 0.0) or 0.0) > 0.5
        reject_reason = str(vehicle_state_dict.get("radar_fwd_reject_reason", "none") or "none")
        wrong_target_rejected = candidate_present and reject_reason in {"wrong_lane", "opposite_direction"}
        ref_method = str((reference_point or {}).get("method", "") or "")

        curve_state = str(curve_local_state or "").strip().upper()
        curvature_abs = 0.0
        try:
            curvature_abs = abs(float(current_path_curvature or 0.0))
        except (TypeError, ValueError):
            curvature_abs = 0.0
        straight_like = curve_state in {"STRAIGHT", "REARM"} and curvature_abs <= float(
            trajectory_cfg.get("reference_distractor_guard_straight_curvature_max", 0.0010) or 0.0010
        )

        gt_center_lookahead = vehicle_state_dict.get("groundTruthLaneCenterXLookahead")
        if gt_center_lookahead is None:
            gt_center_lookahead = vehicle_state_dict.get("groundTruthLaneCenterX")
        gt_center_at_car = vehicle_state_dict.get("groundTruthLaneCenterXAtCar")
        ego_center_at_car = vehicle_state_dict.get("groundTruthEgoLaneCenterXAtCar")
        try:
            gt_center_lookahead = (
                float(gt_center_lookahead)
                if gt_center_lookahead is not None and math.isfinite(float(gt_center_lookahead))
                else None
            )
        except (TypeError, ValueError):
            gt_center_lookahead = None
        try:
            gt_center_at_car = (
                float(gt_center_at_car)
                if gt_center_at_car is not None and math.isfinite(float(gt_center_at_car))
                else None
            )
        except (TypeError, ValueError):
            gt_center_at_car = None
        try:
            ego_center_at_car = (
                float(ego_center_at_car)
                if ego_center_at_car is not None and math.isfinite(float(ego_center_at_car))
                else None
            )
        except (TypeError, ValueError):
            ego_center_at_car = None

        use_at_car_anchor = bool(
            wrong_target_rejected
            and straight_like
            and ref_method == "lane_positions"
            and (ego_center_at_car is not None or gt_center_at_car is not None)
            and bool(
                trajectory_cfg.get(
                    "reference_distractor_guard_wrong_target_use_at_car_center",
                    True,
                )
            )
        )
        at_car_anchor = ego_center_at_car if ego_center_at_car is not None else gt_center_at_car
        expected_center_x = at_car_anchor if use_at_car_anchor else gt_center_lookahead
        if expected_center_x is None:
            expected_center_x = at_car_anchor
        result["expected_center_x_m"] = (
            float(expected_center_x) if expected_center_x is not None else float("nan")
        )

        if reference_point is not None:
            center_x = reference_point.get("perception_center_x", reference_point.get("x", 0.0))
            try:
                center_x = float(center_x or 0.0)
            except (TypeError, ValueError):
                center_x = 0.0
        else:
            center_x = 0.0

        lane_width = None
        try:
            if left_lane_line_x is not None and right_lane_line_x is not None:
                lane_width = float(right_lane_line_x) - float(left_lane_line_x)
        except (TypeError, ValueError):
            lane_width = None
        target_lane_width = float(trajectory_cfg.get("target_lane_width_m", 3.6) or 3.6)
        center_error_m = (
            abs(center_x - float(expected_center_x))
            if expected_center_x is not None
            else 0.0
        )
        width_error_m = (
            abs(float(lane_width) - target_lane_width)
            if lane_width is not None and math.isfinite(float(lane_width))
            else 0.0
        )
        result["center_error_m"] = float(center_error_m)
        result["width_error_m"] = float(width_error_m)

        speed_weight = self._normalize_distractor_guard_term(
            current_speed_mps,
            float(trajectory_cfg.get("reference_distractor_guard_speed_on", 8.5) or 8.5),
            float(trajectory_cfg.get("reference_distractor_guard_speed_full", 12.5) or 12.5),
        )
        center_error_on = float(
            trajectory_cfg.get(
                "reference_distractor_guard_wrong_target_center_error_on_m",
                trajectory_cfg.get("reference_distractor_guard_center_error_on_m", 0.45),
            )
            if use_at_car_anchor
            else trajectory_cfg.get("reference_distractor_guard_center_error_on_m", 0.45)
            or 0.45
        )
        center_error_full = float(
            trajectory_cfg.get(
                "reference_distractor_guard_wrong_target_center_error_full_m",
                trajectory_cfg.get("reference_distractor_guard_center_error_full_m", 0.90),
            )
            if use_at_car_anchor
            else trajectory_cfg.get("reference_distractor_guard_center_error_full_m", 0.90)
            or 0.90
        )
        center_weight = self._normalize_distractor_guard_term(
            center_error_m,
            center_error_on,
            center_error_full,
        )
        width_error_on = float(
            trajectory_cfg.get(
                "reference_distractor_guard_wrong_target_width_error_on_m",
                trajectory_cfg.get("reference_distractor_guard_width_error_on_m", 0.60),
            )
            if use_at_car_anchor
            else trajectory_cfg.get("reference_distractor_guard_width_error_on_m", 0.60)
            or 0.60
        )
        width_error_full = float(
            trajectory_cfg.get(
                "reference_distractor_guard_wrong_target_width_error_full_m",
                trajectory_cfg.get("reference_distractor_guard_width_error_full_m", 1.20),
            )
            if use_at_car_anchor
            else trajectory_cfg.get("reference_distractor_guard_width_error_full_m", 1.20)
            or 1.20
        )
        width_weight = self._normalize_distractor_guard_term(
            width_error_m,
            width_error_on,
            width_error_full,
        )
        trigger_weight = 0.0
        if (
            wrong_target_rejected
            and straight_like
            and reference_point is not None
            and ref_method == "lane_positions"
            and expected_center_x is not None
        ):
            trigger_weight = min(speed_weight, max(center_weight, width_weight))
        result["trigger_weight"] = float(trigger_weight)

        active_min = float(
            trajectory_cfg.get(
                "reference_distractor_guard_wrong_target_weight_min",
                trajectory_cfg.get("reference_distractor_guard_weight_min", 0.35),
            )
            if use_at_car_anchor
            else trajectory_cfg.get("reference_distractor_guard_weight_min", 0.35)
            or 0.35
        )
        qualifies = trigger_weight >= active_min
        on_frames = max(1, int(trajectory_cfg.get("reference_distractor_guard_on_frames", 2) or 2))
        off_frames = max(1, int(trajectory_cfg.get("reference_distractor_guard_off_frames", 3) or 3))
        min_dwell_frames = max(
            1,
            int(trajectory_cfg.get("reference_distractor_guard_min_dwell_frames", 8) or 8),
        )

        if self._reference_distractor_guard_active:
            self._reference_distractor_guard_dwell_frames += 1
            if qualifies:
                self._reference_distractor_guard_off_counter = 0
            else:
                self._reference_distractor_guard_off_counter += 1
                self._reference_distractor_guard_last_exit_center_error_m = float(center_error_m)
            if (
                self._reference_distractor_guard_dwell_frames >= min_dwell_frames
                and self._reference_distractor_guard_off_counter >= off_frames
            ):
                self._reference_distractor_guard_active = False
                self._reference_distractor_guard_off_counter = 0
                self._reference_distractor_guard_dwell_frames = 0
                self._reference_distractor_guard_trigger_center_error_m = float("nan")
        else:
            self._reference_distractor_guard_dwell_frames = 0
            if qualifies:
                self._reference_distractor_guard_on_counter += 1
            else:
                self._reference_distractor_guard_on_counter = 0
            if self._reference_distractor_guard_on_counter >= on_frames:
                self._reference_distractor_guard_active = True
                self._reference_distractor_guard_on_counter = 0
                self._reference_distractor_guard_off_counter = 0
                self._reference_distractor_guard_dwell_frames = 1
                self._reference_distractor_guard_trigger_center_error_m = float(center_error_m)
                self._reference_distractor_guard_last_exit_center_error_m = float("nan")

        if not self._reference_distractor_guard_active:
            result["reason"] = (
                "wrong_target_not_present"
                if not wrong_target_rejected
                else (
                    "state_not_straight"
                    if not straight_like
                    else (
                        "map_center_unavailable"
                        if expected_center_x is None
                        else (
                            "ref_method_not_lane_positions"
                            if ref_method != "lane_positions"
                            else "trigger_below_min"
                        )
                    )
                )
            )
            return result

        blend_on = float(
            trajectory_cfg.get(
                "reference_distractor_guard_wrong_target_blend_on",
                trajectory_cfg.get("reference_distractor_guard_blend_on", 0.75),
            )
            if use_at_car_anchor
            else trajectory_cfg.get("reference_distractor_guard_blend_on", 0.75)
            or 0.75
        )
        blend_full = float(
            trajectory_cfg.get(
                "reference_distractor_guard_wrong_target_blend_full",
                trajectory_cfg.get("reference_distractor_guard_blend_full", 1.0),
            )
            if use_at_car_anchor
            else trajectory_cfg.get("reference_distractor_guard_blend_full", 1.0)
            or 1.0
        )
        guard_blend_weight = (
            blend_on
            if trigger_weight <= 1e-6
            else (
                blend_on + (blend_full - blend_on) * trigger_weight
            )
        )
        guard_blend_weight = max(0.0, min(1.0, guard_blend_weight))

        guarded_ref = dict(reference_point or {})
        base_x = float(guarded_ref.get("x", 0.0) or 0.0)
        base_heading = float(guarded_ref.get("heading", 0.0) or 0.0)
        expected_heading = 0.0
        if (
            not use_at_car_anchor
            and gt_center_at_car is not None
            and gt_center_lookahead is not None
            and reference_point is not None
        ):
            lookahead_y = float(reference_point.get("y", 0.0) or 0.0)
            if lookahead_y > 1e-3:
                expected_heading = float(np.arctan2(gt_center_lookahead - gt_center_at_car, lookahead_y))
        result["expected_heading_rad"] = float(expected_heading)
        guarded_ref["reference_distractor_guard_base_x"] = float(base_x)
        guarded_ref["reference_distractor_guard_base_heading"] = float(base_heading)
        guarded_ref["x"] = float((1.0 - guard_blend_weight) * base_x + guard_blend_weight * float(expected_center_x))
        guarded_ref["heading"] = float(
            (1.0 - guard_blend_weight) * base_heading + guard_blend_weight * expected_heading
        )
        guarded_ref["method"] = "distractor_guarded_map_lane"
        guarded_ref["reference_distractor_guard_active"] = True
        guarded_ref["reference_distractor_guard_reason"] = f"distractor_{reject_reason}"
        guarded_ref["reference_distractor_guard_dwell_frames"] = int(
            self._reference_distractor_guard_dwell_frames
        )
        guarded_ref["reference_distractor_guard_trigger_center_error_m"] = float(
            self._reference_distractor_guard_trigger_center_error_m
        )
        guarded_ref["reference_distractor_guard_exit_center_error_m"] = float(
            self._reference_distractor_guard_last_exit_center_error_m
        )
        guarded_ref["reference_distractor_guard_center_error_m"] = float(center_error_m)
        guarded_ref["reference_distractor_guard_width_error_m"] = float(width_error_m)
        guarded_ref["reference_distractor_guard_trigger_weight"] = float(trigger_weight)
        guarded_ref["reference_distractor_guard_blend_weight"] = float(guard_blend_weight)
        guarded_ref["reference_distractor_guard_expected_center_x_m"] = float(expected_center_x)
        guarded_ref["reference_distractor_guard_expected_heading_rad"] = float(expected_heading)

        result.update(
            {
                "active": True,
                "reason": f"distractor_{reject_reason}",
                "dwell_frames": int(self._reference_distractor_guard_dwell_frames),
                "trigger_center_error_m": float(
                    self._reference_distractor_guard_trigger_center_error_m
                ),
                "exit_center_error_m": float(
                    self._reference_distractor_guard_last_exit_center_error_m
                ),
                "guard_blend_weight": float(guard_blend_weight),
                "reference_override": guarded_ref,
            }
        )
        return result

    def _update_reference_distractor_input_guard(
        self,
        *,
        vehicle_state_dict: dict,
        left_lane_line_x: float | None,
        right_lane_line_x: float | None,
        current_speed_mps: float,
        current_path_curvature: float | None,
        curve_local_state: str,
    ) -> dict:
        trajectory_cfg = self.trajectory_config if isinstance(self.trajectory_config, dict) else {}
        result = {
            "active": False,
            "reason": "inactive",
            "dwell_frames": int(self._reference_distractor_input_guard_dwell_frames),
            "trigger_center_error_m": float(
                self._reference_distractor_input_guard_trigger_center_error_m
            ),
            "exit_center_error_m": float(
                self._reference_distractor_input_guard_last_exit_center_error_m
            ),
            "trigger_weight": 0.0,
            "center_error_m": 0.0,
            "width_error_m": 0.0,
            "expected_center_x_m": float("nan"),
            "synthetic_left_lane_x_m": float("nan"),
            "synthetic_right_lane_x_m": float("nan"),
            "synthetic_lane_width_m": float("nan"),
            "suppress_lane_coeffs": False,
            "center_history_seeded": False,
            "lane_positions_override": None,
            "center_trajectory_x_m": float("nan"),
        }
        if not bool(trajectory_cfg.get("reference_distractor_input_guard_enabled", True)):
            self._reference_distractor_input_guard_active = False
            self._reference_distractor_input_guard_on_counter = 0
            self._reference_distractor_input_guard_off_counter = 0
            self._reference_distractor_input_guard_dwell_frames = 0
            self._reference_distractor_input_guard_trigger_center_error_m = float("nan")
            self._reference_distractor_input_guard_last_exit_center_error_m = float("nan")
            return result

        candidate_present = float(vehicle_state_dict.get("radar_fwd_candidate_present", 0.0) or 0.0) > 0.5
        reject_reason = str(vehicle_state_dict.get("radar_fwd_reject_reason", "none") or "none")
        wrong_target_rejected = candidate_present and reject_reason in {"wrong_lane", "opposite_direction"}

        curve_state = str(curve_local_state or "").strip().upper()
        curvature_abs = 0.0
        try:
            curvature_abs = abs(float(current_path_curvature or 0.0))
        except (TypeError, ValueError):
            curvature_abs = 0.0
        straight_like = curve_state in {"STRAIGHT", "REARM"} and curvature_abs <= float(
            trajectory_cfg.get("reference_distractor_input_guard_straight_curvature_max", 0.0010)
            or 0.0010
        )

        ego_center_at_car = vehicle_state_dict.get("groundTruthEgoLaneCenterXAtCar")
        if ego_center_at_car is None:
            ego_center_at_car = vehicle_state_dict.get("ground_truth_ego_lane_center_x_at_car")
        gt_center_at_car = vehicle_state_dict.get("groundTruthLaneCenterXAtCar")
        if gt_center_at_car is None:
            gt_center_at_car = vehicle_state_dict.get("ground_truth_lane_center_x_at_car")
        try:
            ego_center_at_car = (
                float(ego_center_at_car)
                if ego_center_at_car is not None and math.isfinite(float(ego_center_at_car))
                else None
            )
        except (TypeError, ValueError):
            ego_center_at_car = None
        try:
            gt_center_at_car = (
                float(gt_center_at_car)
                if gt_center_at_car is not None and math.isfinite(float(gt_center_at_car))
                else None
            )
        except (TypeError, ValueError):
            gt_center_at_car = None

        expected_center_x = ego_center_at_car if ego_center_at_car is not None else gt_center_at_car
        result["expected_center_x_m"] = (
            float(expected_center_x) if expected_center_x is not None else float("nan")
        )

        lane_width = None
        center_x = None
        try:
            if left_lane_line_x is not None and right_lane_line_x is not None:
                lane_width = float(right_lane_line_x) - float(left_lane_line_x)
                center_x = (float(left_lane_line_x) + float(right_lane_line_x)) * 0.5
        except (TypeError, ValueError):
            lane_width = None
            center_x = None
        target_lane_width = float(trajectory_cfg.get("target_lane_width_m", 3.6) or 3.6)
        center_error_m = (
            abs(float(center_x) - float(expected_center_x))
            if center_x is not None and expected_center_x is not None
            else 0.0
        )
        width_error_m = (
            abs(float(lane_width) - target_lane_width)
            if lane_width is not None and math.isfinite(float(lane_width))
            else 0.0
        )
        result["center_error_m"] = float(center_error_m)
        result["width_error_m"] = float(width_error_m)

        speed_weight = self._normalize_distractor_guard_term(
            current_speed_mps,
            float(trajectory_cfg.get("reference_distractor_input_guard_speed_on", 8.5) or 8.5),
            float(trajectory_cfg.get("reference_distractor_input_guard_speed_full", 12.5) or 12.5),
        )
        center_weight = self._normalize_distractor_guard_term(
            center_error_m,
            float(
                trajectory_cfg.get(
                    "reference_distractor_input_guard_center_error_on_m",
                    0.20,
                )
                or 0.20
            ),
            float(
                trajectory_cfg.get(
                    "reference_distractor_input_guard_center_error_full_m",
                    0.45,
                )
                or 0.45
            ),
        )
        width_weight = self._normalize_distractor_guard_term(
            width_error_m,
            float(
                trajectory_cfg.get(
                    "reference_distractor_input_guard_width_error_on_m",
                    0.25,
                )
                or 0.25
            ),
            float(
                trajectory_cfg.get(
                    "reference_distractor_input_guard_width_error_full_m",
                    0.50,
                )
                or 0.50
            ),
        )
        trigger_weight = 0.0
        if (
            wrong_target_rejected
            and straight_like
            and expected_center_x is not None
            and center_x is not None
        ):
            trigger_weight = min(speed_weight, max(center_weight, width_weight))
        result["trigger_weight"] = float(trigger_weight)

        active_min = float(
            trajectory_cfg.get("reference_distractor_input_guard_weight_min", 0.20) or 0.20
        )
        qualifies = trigger_weight >= active_min
        on_frames = max(
            1,
            int(trajectory_cfg.get("reference_distractor_input_guard_on_frames", 2) or 2),
        )
        off_frames = max(
            1,
            int(trajectory_cfg.get("reference_distractor_input_guard_off_frames", 3) or 3),
        )
        min_dwell_frames = max(
            1,
            int(
                trajectory_cfg.get("reference_distractor_input_guard_min_dwell_frames", 8)
                or 8
            ),
        )

        if self._reference_distractor_input_guard_active:
            self._reference_distractor_input_guard_dwell_frames += 1
            if qualifies:
                self._reference_distractor_input_guard_off_counter = 0
            else:
                self._reference_distractor_input_guard_off_counter += 1
                self._reference_distractor_input_guard_last_exit_center_error_m = float(
                    center_error_m
                )
            if (
                self._reference_distractor_input_guard_dwell_frames >= min_dwell_frames
                and self._reference_distractor_input_guard_off_counter >= off_frames
            ):
                self._reference_distractor_input_guard_active = False
                self._reference_distractor_input_guard_off_counter = 0
                self._reference_distractor_input_guard_dwell_frames = 0
                self._reference_distractor_input_guard_trigger_center_error_m = float("nan")
        else:
            self._reference_distractor_input_guard_dwell_frames = 0
            if qualifies:
                self._reference_distractor_input_guard_on_counter += 1
            else:
                self._reference_distractor_input_guard_on_counter = 0
            if self._reference_distractor_input_guard_on_counter >= on_frames:
                self._reference_distractor_input_guard_active = True
                self._reference_distractor_input_guard_on_counter = 0
                self._reference_distractor_input_guard_off_counter = 0
                self._reference_distractor_input_guard_dwell_frames = 1
                self._reference_distractor_input_guard_trigger_center_error_m = float(
                    center_error_m
                )
                self._reference_distractor_input_guard_last_exit_center_error_m = float("nan")

        if not self._reference_distractor_input_guard_active:
            result["reason"] = (
                "wrong_target_not_present"
                if not wrong_target_rejected
                else (
                    "state_not_straight"
                    if not straight_like
                    else (
                        "ego_lane_center_unavailable"
                        if expected_center_x is None
                        else ("lane_positions_unavailable" if center_x is None else "trigger_below_min")
                    )
                )
            )
            return result

        synthetic_left = float(expected_center_x) - 0.5 * target_lane_width
        synthetic_right = float(expected_center_x) + 0.5 * target_lane_width
        result.update(
            {
                "active": True,
                "reason": f"distractor_{reject_reason}",
                "dwell_frames": int(self._reference_distractor_input_guard_dwell_frames),
                "trigger_center_error_m": float(
                    self._reference_distractor_input_guard_trigger_center_error_m
                ),
                "exit_center_error_m": float(
                    self._reference_distractor_input_guard_last_exit_center_error_m
                ),
                "expected_center_x_m": float(expected_center_x),
                "synthetic_left_lane_x_m": float(synthetic_left),
                "synthetic_right_lane_x_m": float(synthetic_right),
                "synthetic_lane_width_m": float(target_lane_width),
                "suppress_lane_coeffs": bool(
                    trajectory_cfg.get(
                        "reference_distractor_input_guard_suppress_lane_coeffs",
                        True,
                    )
                ),
                "center_history_seeded": bool(
                    trajectory_cfg.get(
                        "reference_distractor_input_guard_seed_center_history",
                        True,
                    )
                ),
                "lane_positions_override": {
                    "left_lane_line_x": float(synthetic_left),
                    "right_lane_line_x": float(synthetic_right),
                },
                "center_trajectory_x_m": float(expected_center_x),
            }
        )
        return result

    def _compute_curve_anticipation_signal(
        self,
        reference_point: dict,
        *,
        path_curvature: float,
        preview_curvature_abs: float,
        distance_to_curve_start_m: float | None = None,
    ) -> dict:
        """Compute trajectory-owned curve anticipation signal (shadow-safe)."""
        if not self.curve_anticipation_enabled:
            return {
                "score": 0.0,
                "score_raw": 0.0,
                "active": False,
                "term_curvature": 0.0,
                "term_heading": 0.0,
                "term_far_rise": 0.0,
                "heading_delta_abs": 0.0,
                "far_metric_abs": 0.0,
                "far_metric_rise_abs": 0.0,
                "source": "disabled",
            }

        heading_base = reference_point.get('diag_multi_lookahead_heading_base')
        heading_far = reference_point.get('diag_multi_lookahead_heading_far')
        heading_delta_abs = 0.0
        try:
            if heading_base is not None and heading_far is not None:
                heading_delta_abs = abs(float(heading_far) - float(heading_base))
        except (TypeError, ValueError):
            heading_delta_abs = 0.0
        if not math.isfinite(heading_delta_abs):
            heading_delta_abs = 0.0

        far_metric_abs = 0.0
        for key in (
            'diag_postclip_abs_mean_12_20m',
            'diag_preclip_abs_mean_12_20m',
            'diag_far_band_contribution_scale_mean_12_20m',
        ):
            raw_value = reference_point.get(key)
            if raw_value is None:
                continue
            try:
                candidate = abs(float(raw_value))
            except (TypeError, ValueError):
                continue
            if math.isfinite(candidate):
                far_metric_abs = candidate
                break

        far_metric_rise_abs = 0.0
        if self._curve_anticipation_prev_far_metric is not None:
            far_metric_rise_abs = max(
                0.0,
                float(far_metric_abs) - float(self._curve_anticipation_prev_far_metric),
            )
        self._curve_anticipation_prev_far_metric = float(far_metric_abs)

        score_terms = compute_curve_anticipation_score(
            path_curvature_abs=abs(float(path_curvature)),
            preview_curvature_abs=abs(float(preview_curvature_abs)),
            heading_delta_abs=float(heading_delta_abs),
            far_geometry_rise_abs=float(far_metric_rise_abs),
            config=self.trajectory_config,
            distance_to_curve_start_m=distance_to_curve_start_m,
        )
        score_raw = float(score_terms.get('score_raw', 0.0))
        score, active = self._update_curve_anticipation_state(score_raw)
        source = "trajectory_shadow" if self.curve_anticipation_shadow_only else "trajectory"
        return {
            "score": float(score),
            "score_raw": float(score_raw),
            "active": bool(active),
            "term_curvature": float(score_terms.get('term_curvature', 0.0)),
            "term_heading": float(score_terms.get('term_heading', 0.0)),
            "term_far_rise": float(score_terms.get('term_far_rise', 0.0)),
            "heading_delta_abs": float(heading_delta_abs),
            "far_metric_abs": float(far_metric_abs),
            "far_metric_rise_abs": float(far_metric_rise_abs),
            "distance_weight": float(score_terms.get('distance_weight', 1.0)),
            "source": source,
        }
    
    def _track_end_reached(self) -> Optional[str]:
        """Why the run must end here because the track does, or None. Uses the unwrapped odometer.

        `safety.track_end_stop_mode: geometry` (T-SLOOP-OPEN-TRACK-END, 2026-11-18): on a path that does not close the stack stops on its own odometer
        while every ground-truth field still measures the road (`open_track_stop_station_m`). `legacy_gt_corrupt` = the rule that trusted the YAML
        `loop` flag: 5 m before the end, wait for three lookahead lane lines beyond 20 m — a race the car lost once in ten at 0.12 g on s_loop (the at-car
        ground truth wrapped at 452.2 m before any lookahead line passed 20 m, and the wrapped cross-track latched an emergency stop).
        """
        total = self._reference_entry_track_total_length_m
        if self._track_loop_verified or total is None:
            return None
        odo = self._track_odometer_unwrapped_m
        mode = str(self.safety_config.get('track_end_stop_mode', 'geometry'))
        if mode == 'geometry' and getattr(self, '_track_path_closed', None) is False:
            from av_stack.track_geometry import open_track_stop_station_m
            # the next check comes one odometer step later; the display-asleep loop alternates 36 / 70 ms, so that step is up to twice the last
            stop_at = open_track_stop_station_m(
                total, getattr(self, '_gt_lookahead_distance_m', 8.0), getattr(self, '_track_sample_spacing_m', 1.0),
                2.0 * max(getattr(self, '_track_odometer_last_deltas_m', (0.0, 0.0))),
            )
            if odo >= stop_at:
                logger.info(
                    "End of open track: odometer=%.1fm, stop station=%.1fm, path end=%.1fm. Stopping gracefully.", odo, stop_at, total,
                )
                return "track_end_open_path"
            return None
        if odo < total - 5.0:
            return None
        if not self._track_loop:
            # Explicitly non-looping: stop immediately.
            logger.info("End of non-looping track reached (odometer=%.1fm, total=%.1fm). Stopping gracefully.", odo, total)
            return "track_end_non_looping"
        if self._gt_boundary_corrupt_streak >= 3:
            # YAML says loop but GT boundaries are gone — Unity didn't loop.
            logger.info(
                "Track claims loop=true but GT boundaries corrupt for %d frames at odometer=%.1fm/%.1fm — stopping gracefully.",
                self._gt_boundary_corrupt_streak, odo, total,
            )
            return "track_end_gt_corrupt"
        if odo >= total + 10.0:
            # Drove 10m past total_length with clean GT — track truly loops.
            self._track_loop_verified = True
            logger.info("Track loop verified at odometer=%.1fm (total=%.1fm).", odo, total)
        return None

    def run(self, max_frames: Optional[int] = None, duration: Optional[float] = None, duration_clock: str = "wall", record_native_observations: bool = False):
        """
        Run AV stack main loop.
        
        Args:
            max_frames: Maximum number of frames to process (None for infinite)
            duration: Maximum duration in seconds (None for infinite)
        """
        logger.info("Starting AV Stack...")
        if duration_clock not in ('wall','recorded_physics'):
            raise ValueError('Unsupported acquisition duration clock')
        duration_meter=None
        duration_wall_start=None
        if duration_clock=='recorded_physics':
            recorder=getattr(self, 'recorder', None)
            if recorder is None:raise ValueError('Recorded physics duration requires a live recorder')
            duration_meter=recorder.enable_recorded_physics_duration(duration)
            duration_wall_start=time.monotonic()
        
        if type(record_native_observations) is not bool:
            raise ValueError('Native observation capture flag must be boolean')
        if record_native_observations:
            recorder = getattr(self, 'recorder', None)
            attach = getattr(getattr(self, 'bridge', None), 'set_native_observation_sink', None)
            if recorder is None or not callable(attach):
                raise ValueError('Native observation capture requires a live recorder and bridge')
            recorder.enable_native_observations()
            attach(recorder.record_native_observation)

        # Check bridge connection with retry
        if not self._wait_for_bridge(max_retries=10, initial_delay=1.0):
            logger.error("Bridge server is not available after retries!")
            logger.error("Please start the bridge server: python -m bridge.server")
            return
        
        logger.info("Bridge server connected")

        # The first accepted indication can require a shadow forecast inside
        # steering computation. Start its process before the first image. Only
        # note() may select, freeze and submit the live inputs at that epoch.
        route = getattr(self, '_exit_route_runtime', None)
        coordination = getattr(route, 'coordination_runtime', None)
        if getattr(coordination, 'activation_experiment', None) is not None:
            coordination.prepare_recording_worker(getattr(getattr(self, 'recorder', None), 'output_file', None))
        
        # Wait for first frame from Unity (with exponential backoff)
        logger.info("Waiting for Unity to send first frame...")
        if not self._wait_for_first_frame(max_retries=30, initial_delay=0.5):
            logger.warning("No frames received from Unity. Starting anyway...")
        else:
            logger.info("First frame received! Starting main loop...")

        if not _camera_lane_mode(self):
            self._request_rolling_start()

        self.running = True
        self.frame_count = 0
        camera_wait_start: Optional[float] = None
        waiting_for_image = False
        last_camera_wall_time: Optional[float] = None
        last_camera_timestamp: Optional[float] = None
        last_loop_time: Optional[float] = None
        last_frame_time = time.time()
        start_time = time.time()
        steady_gc = None
        mask_prefetch = None
        if getattr(self,'_exit_route_runtime',None) is not None:
            from av_stack.runtime_gc import RuntimeGcEpoch
            steady_gc = RuntimeGcEpoch(enabled=True)
        try:
            if (getattr(coordination, 'activation_experiment', None) is not None
                    and getattr(self.perception, 'segmentation_model_loaded', False)
                    and self.bridge.require_new_camera_prefetch_frames
                    and self.sync_packet_mode != PACKET_MODE_PACKET_FIFO_ACTIVE
                    and (self.config.get('stack') or {}).get('camera_prefetch', True)):
                from perception.inference import SegmentationPrefetch
                mask_prefetch = SegmentationPrefetch(self.perception._predict_mask)
                self.perception.mask_prefetch = mask_prefetch
                self.bridge.prepare_front_image = mask_prefetch.offer
            if steady_gc is not None:
                steady_gc.start()
                # Parked preparation precedes the unchanged drive-duration
                # window; traffic still starts with the first real throttle.
                last_frame_time = start_time = time.time()
            while self.running:
                loop_start = time.time()
                # Check frame limit
                if max_frames and self.frame_count >= max_frames:
                    logger.info(f"Reached frame limit: {max_frames}")
                    self._run_end_reason = "frame_limit"
                    break

                # Optional early-stop: end run a short time after emergency stop latches.
                end_after_emergency_s = float(
                    self.safety_config.get('emergency_stop_end_run_after_seconds', 0.0)
                )
                if (
                    end_after_emergency_s > 0.0
                    and self.emergency_stop_latched
                    and self.emergency_stop_latched_since_wall_time is not None
                ):
                    elapsed_since_latch = time.time() - self.emergency_stop_latched_since_wall_time
                    if elapsed_since_latch >= end_after_emergency_s:
                        logger.info(
                            f"Ending run {end_after_emergency_s:.1f}s after emergency stop latch "
                            f"(elapsed={elapsed_since_latch:.2f}s)"
                        )
                        self._run_end_reason = "emergency_stop"
                        break
                
                # Acquisition uses the exact clock of the original queued vehicle
                # rows when explicitly requested. Ordinary wall-time runs are unchanged.
                if duration_meter is not None:
                    if duration_meter.error is not None:
                        self._run_end_reason = "duration_clock_invalid"
                        break
                    if duration_meter.complete:
                        logger.info("Reached recorded physics duration: %ss", duration)
                        self._run_end_reason = "duration"
                        break
                    if time.monotonic()-duration_wall_start>duration+300:
                        self._run_end_reason = "duration_clock_timeout"
                        break
                elif duration is not None:
                    elapsed = time.time() - start_time
                    if elapsed >= duration:
                        logger.info(f"Reached duration limit: {duration}s")
                        self._run_end_reason = "duration"
                        break

                _track_end = self._track_end_reached()
                if _track_end:
                    self._run_end_reason = _track_end
                    break

                # Rate limiting: maintain target FPS.
                # When inter-frame extrapolation is enabled, poll at a faster rate
                # (min_interframe_dt_s) so we can run lightweight MPC updates between
                # camera deliveries. The camera fetch returns None when no new frame
                # is available, triggering the inter-frame path.
                current_time = time.time()
                elapsed = current_time - last_frame_time
                if self._interframe_enabled:
                    # Poll at inter-frame rate (25ms default) instead of camera rate
                    _if_dt = self._interframe_cfg.min_interframe_dt_s
                    if elapsed < _if_dt:
                        if (waiting_for_image and getattr(self, '_exit_route_runtime', None) is not None
                                and self.sync_packet_mode != PACKET_MODE_PACKET_FIFO_ACTIVE):
                            self.bridge.wait_for_camera_or_timeout(_if_dt - elapsed)
                        else:
                            time.sleep(_if_dt - elapsed)
                else:
                    if elapsed < self.frame_interval:
                        time.sleep(self.frame_interval - elapsed)

                last_frame_time = time.time()
                waiting_for_image = False
                
                # Get camera/state inputs either from active FIFO packets or the legacy latest path.
                camera_fetch_start = time.time()
                sync_packet_shadow = None
                if self.sync_packet_mode == PACKET_MODE_PACKET_FIFO_ACTIVE:
                    active_inputs = self._capture_active_sync_packet_inputs()
                    if active_inputs is None:
                        if not self._sync_packet_active_allow_legacy_fallback:
                            self._wait_for_required_camera_packet()
                            continue
                        (
                            frame_data,
                            vehicle_state_dict,
                            front_ready_mono_s,
                            vehicle_ready_mono_s,
                        ) = self._fetch_legacy_ingest_inputs(include_vehicle=True)
                        sync_packet_shadow = {
                            "fallback_active": True,
                            "fallback_reason_code": PACKET_FALLBACK_PACKET_TIMEOUT,
                            "continuity_skipped_unity_frames": 0,
                        }
                    else:
                        frame_data = active_inputs.get("frame_data")
                        vehicle_state_dict = active_inputs.get("vehicle_state_dict")
                        front_ready_mono_s = float(active_inputs.get("front_ready_mono_s", 0.0))
                        vehicle_ready_mono_s = float(active_inputs.get("vehicle_ready_mono_s", 0.0))
                        sync_packet_shadow = active_inputs.get("packet")
                        if frame_data is None or vehicle_state_dict is None:
                            fallback_reason = str(
                                (sync_packet_shadow or {}).get("fallback_reason_code")
                                or (
                                    PACKET_FALLBACK_MISSING_FRONT_CAMERA
                                    if frame_data is None
                                    else PACKET_FALLBACK_MISSING_VEHICLE_STATE
                                )
                            )
                            if fallback_reason not in {
                                PACKET_FALLBACK_MISSING_FRONT_CAMERA,
                                PACKET_FALLBACK_MISSING_VEHICLE_STATE,
                                PACKET_FALLBACK_PACKET_QUEUE_OVERFLOW,
                                PACKET_FALLBACK_PACKET_TIMEOUT,
                                PACKET_FALLBACK_PAYLOAD_STALE_TIMEOUT,
                                PACKET_FALLBACK_PAYLOAD_AGE_BUDGET_EXCEEDED,
                                PACKET_COHERENCE_REASON_FRONT_VEHICLE_TIME_DELTA_BUDGET_EXCEEDED,
                                PACKET_COHERENCE_REASON_FRONT_VEHICLE_FRAME_DELTA_BUDGET_EXCEEDED,
                                PACKET_COHERENCE_REASON_JOIN_WAIT_BUDGET_EXCEEDED,
                                PACKET_COHERENCE_REASON_COMPONENT_AGE_BUDGET_EXCEEDED,
                                PACKET_COHERENCE_REASON_MISSING_COMPONENT_TIMESTAMP,
                            }:
                                fallback_reason = PACKET_FALLBACK_PACKET_TIMEOUT
                            if not self._sync_packet_active_allow_legacy_fallback:
                                self._wait_for_required_camera_packet()
                                continue
                            (
                                frame_data,
                                vehicle_state_dict,
                                front_ready_mono_s,
                                vehicle_ready_mono_s,
                            ) = self._fetch_legacy_ingest_inputs(include_vehicle=True)
                            sync_packet_shadow = dict(sync_packet_shadow or {})
                            sync_packet_shadow["fallback_active"] = True
                            sync_packet_shadow["fallback_reason_code"] = fallback_reason
                else:
                    (
                        frame_data,
                        vehicle_state_dict,
                        front_ready_mono_s,
                        vehicle_ready_mono_s,
                    ) = self._fetch_legacy_ingest_inputs()
                camera_fetch_duration = time.time() - camera_fetch_start
                if camera_fetch_duration > 0.1:
                    logger.warning(
                        "[CAMERA_FETCH_SLOW] duration=%.3fs frame=%s",
                        camera_fetch_duration,
                        self.frame_count,
                    )
                if frame_data is None:
                    waiting_for_image = True
                    if camera_wait_start is None:
                        camera_wait_start = time.time()
                    # A parallel latest-frame poll also fetched current sensors.
                    # Give only this cycle's response to the interframe writer.
                    if self._interframe_enabled and self._last_full_frame_context is not None:
                        if (vehicle_state_dict is not None
                                and self.sync_packet_mode != PACKET_MODE_PACKET_FIFO_ACTIVE
                                and getattr(self, '_parallel_vehicle_state_fetch', False)
                                and getattr(self, '_exit_route_runtime', None) is not None):
                            self._run_interframe_update(early_state=vehicle_state_dict)
                        else:
                            self._run_interframe_update()
                    elif not self._interframe_enabled:
                        time.sleep(self.frame_interval)
                    continue
                if camera_wait_start is not None:
                    wait_duration = time.time() - camera_wait_start
                    if wait_duration > 0.2:
                        logger.warning(
                            "[CAMERA_WAIT_GAP] duration=%.3fs frame=%s",
                            wait_duration,
                            self.frame_count,
                        )
                    camera_wait_start = None
                
                image, timestamp, camera_frame_id, camera_frame_meta = frame_data
                now = time.time()
                if last_camera_wall_time is not None and last_camera_timestamp is not None:
                    wall_gap = now - last_camera_wall_time
                    ts_gap = timestamp - last_camera_timestamp
                    if ts_gap > 0.2:
                        logger.warning(
                            "[CAMERA_TIMESTAMP_GAP] ts_gap=%.3fs wall_gap=%.3fs frame=%s",
                            ts_gap,
                            wall_gap,
                            self.frame_count,
                        )
                    drift = ts_gap - wall_gap
                    if abs(drift) > 0.2:
                        logger.warning(
                            "[CAMERA_TIME_DRIFT] ts_gap=%.3fs wall_gap=%.3fs drift=%.3fs frame=%s",
                            ts_gap,
                            wall_gap,
                            drift,
                            self.frame_count,
                        )
                last_camera_wall_time = now
                last_camera_timestamp = timestamp

                if camera_frame_id is not None:
                    if getattr(self, "last_camera_frame_id", None) == camera_frame_id:
                        if self.frame_count % 30 == 0:
                            logger.debug(
                                f"[Frame {self.frame_count}] Skipping duplicate camera frame "
                                f"(camera_frame_id={camera_frame_id})."
                            )
                        # Inter-frame: duplicate camera = no new perception data.
                        # Run lightweight MPC with fresh GT state instead.
                        if self._interframe_enabled and self._last_full_frame_context is not None:
                            self._run_interframe_update()
                        continue
                    self.last_camera_frame_id = camera_frame_id
                if self.sync_packet_mode == PACKET_MODE_PACKET_FIFO_ACTIVE:
                    if vehicle_state_dict is None:
                        time.sleep(self.frame_interval)
                        continue
                elif not self._parallel_vehicle_state_fetch:
                    front_ready_mono_s = time.monotonic()
                    vehicle_state_dict = self._fetch_camera_vehicle_state()
                    if vehicle_state_dict is None:
                        time.sleep(self.frame_interval)
                        continue
                    vehicle_ready_mono_s = time.monotonic()
                else:
                    if vehicle_state_dict is None:
                        time.sleep(self.frame_interval)
                        continue
                if sync_packet_shadow is None:
                    sync_packet_shadow = self._capture_sync_packet_shadow()
                input_timing = {
                    "front_ready_mono_s": float(front_ready_mono_s),
                    "vehicle_ready_mono_s": float(vehicle_ready_mono_s),
                    "inputs_ready_mono_s": float(max(front_ready_mono_s, vehicle_ready_mono_s)),
                    "e2e_latency_mode": "input_ready_to_command_sent",
                }
                
                # Process frame
                self._process_frame(
                    image,
                    timestamp,
                    vehicle_state_dict,
                    camera_frame_id=camera_frame_id,
                    camera_frame_meta=camera_frame_meta,
                    sync_packet_shadow=sync_packet_shadow,
                    input_timing=input_timing,
                )
                
                self.frame_count += 1

                # ── Vehicle-fell-off-the-world check ────────────────────────
                # Tracks are a bare 7.2m mesh collider with no terrain beside
                # them, so leaving the road means falling into void. Recording a
                # vehicle falling for the rest of the run wastes Unity time and
                # pollutes the recording with post-fall frames. Keep a short
                # grace window so the fall itself is captured, then end the run.
                if self._fall_detector is not None:
                    _pos = vehicle_state_dict.get('position') or {}
                    _fall = self._fall_detector.update(
                        _pos.get('y') if isinstance(_pos, dict) else None,
                        vehicle_state_dict.get('wheelContactNormalY'),
                        frame=self.frame_count,
                        time_s=float(timestamp),
                    )
                    if _fall.fallen:
                        if self._fall_detected_at is None:
                            self._fall_detected_at = time.time()
                            logger.error(
                                "[VEHICLE_FELL] frame=%s t=%.1fs %s — ending run in %.1fs",
                                _fall.frame, _fall.time_s or 0.0, _fall.reason,
                                self._fall_grace_s,
                            )
                        elif (time.time() - self._fall_detected_at) >= self._fall_grace_s:
                            logger.error(
                                "[VEHICLE_FELL] grace elapsed — stopping run at frame %s",
                                self.frame_count,
                            )
                            break

                if last_loop_time is not None:
                    loop_duration = time.time() - loop_start
                    if loop_duration > 0.2:
                        logger.warning(
                            "[LOOP_SLOW] duration=%.3fs frame=%s",
                            loop_duration,
                            self.frame_count,
                        )
                last_loop_time = loop_start
        
        except KeyboardInterrupt:
            logger.info("\nStopping AV Stack...")
        finally:
            try:
                self.stop()
            finally:
                if mask_prefetch is not None:
                    self.bridge.prepare_front_image = None
                    self.perception.mask_prefetch = None
                    mask_prefetch.close()
                if steady_gc is not None:steady_gc.close()
    
    def _wait_for_bridge(self, max_retries: int = 10, initial_delay: float = 1.0) -> bool:
        """Wait for bridge server to be available with exponential backoff."""
        delay = initial_delay
        for attempt in range(max_retries):
            if self.bridge.health_check():
                return True
            logger.info(f"Waiting for bridge server... (attempt {attempt + 1}/{max_retries})")
            time.sleep(delay)
            delay = min(delay * 1.5, 5.0)  # Exponential backoff, max 5s
        return False
    
    def _wait_for_first_frame(self, max_retries: int = 30, initial_delay: float = 0.5) -> bool:
        """Wait for first frame from Unity with exponential backoff."""
        delay = initial_delay
        for attempt in range(max_retries):
            frame_data = self.bridge.get_latest_camera_frame()
            if frame_data is not None:
                logger.info(f"First frame received after {attempt + 1} attempts")
                return True
            if attempt % 5 == 0:  # Log every 5 attempts
                logger.info(f"Waiting for Unity frames... (attempt {attempt + 1}/{max_retries})")
            time.sleep(delay)
            delay = min(delay * 1.2, 2.0)  # Exponential backoff, max 2s
        return False

    def _request_rolling_start(self, timeout_s: float = 5.0, poll_s: float = 0.02) -> Optional[float]:
        """T-CAP-ROLLING-START (2026-11-25): start the drive at speed, once the stack is ready to steer. Unity is parked through the model
        load (~29 s); velocity at spawn would be a coast with nobody steering. Every command carries the request (the client holds it), Unity
        applies it once and reports the applied speed per frame. Returns that speed, 0.0 on a standing start, None when it was never applied."""
        v0 = float(getattr(self, '_track_ego_initial_speed_mps', 0.0) or 0.0)
        if v0 <= 0.0:
            return 0.0
        self.bridge.rolling_start_speed_mps = v0
        self.bridge.set_control_command(steering=0.0, throttle=0.0, brake=0.0, target_lane_index=self._command_target_lane_index(), trace_context={"schema": "control_source_v1", "writer": "rolling_start"})
        for _ in range(max(1, int(round(timeout_s / max(poll_s, 1e-3))))):
            applied = float((self.bridge.get_latest_vehicle_state() or {}).get('egoInitialSpeedMps') or 0.0)
            if applied > 0.0:
                logger.info("Rolling start: Unity started the drive at %.2f m/s", applied)
                return applied
            time.sleep(poll_s)
        # a late kick would land on a car already launched from rest: withdraw the request, the run is a standing start and the lint says so
        self.bridge.rolling_start_speed_mps = 0.0
        self.bridge.set_control_command(steering=0.0, throttle=0.0, brake=0.0, target_lane_index=self._command_target_lane_index(), trace_context={"schema": "control_source_v1", "writer": "rolling_start"})
        logger.error("Rolling start at %.2f m/s was NOT applied within %.1f s (a player built before T-CAP-ROLLING-START?) — the run starts "
                     "from rest and lint rolling_start_speed will FAIL the recording", v0, timeout_s)
        return None

    def _capture_sync_packet_shadow(self) -> Optional[dict]:
        if self.sync_packet_mode != PACKET_MODE_PACKET_SHADOW:
            return None
        try:
            return self.bridge.get_latest_sync_packet()
        except Exception as exc:
            logger.debug("sync packet shadow fetch failed: %s", exc)
            return None

    def _compute_sync_packet_continuity(self, packet: Optional[dict]) -> int:
        if not isinstance(packet, dict):
            return 0
        current_frame = packet.get("unity_frame_count")
        try:
            current_frame = int(current_frame) if current_frame is not None else None
        except (TypeError, ValueError):
            current_frame = None
        skipped = 0
        if (
            current_frame is not None
            and self.last_consumed_sync_packet_unity_frame is not None
            and current_frame > self.last_consumed_sync_packet_unity_frame
        ):
            skipped = max(0, current_frame - self.last_consumed_sync_packet_unity_frame - 1)
        packet_id = packet.get("packet_id")
        try:
            packet_id = int(packet_id) if packet_id is not None else None
        except (TypeError, ValueError):
            packet_id = None
        if packet_id is not None:
            self.last_consumed_sync_packet_id = packet_id
        if current_frame is not None:
            self.last_consumed_sync_packet_unity_frame = current_frame
        return int(skipped)

    def _camera_early_history_options(self):
        # Read an existing observer only. The first stationary datum still has
        # its original owner; fetching inputs must never initialize/reset it.
        if not _camera_lane_mode(self):
            return {}
        # Exit routes own their observer from startup. The ordinary instance
        # may be unset until a reset or point to the road before a handoff.
        route = getattr(self, '_exit_route_runtime', None)
        estimator = getattr(route, 'estimator', getattr(self, '_camera_lane_estimator_instance', None))
        sensors = estimator.sensors if estimator is not None else None
        if not sensors:
            return {}
        from av_stack.response_capture import request_options
        return request_options(self, sensors[-1].time_s)

    def _bind_camera_early_history(self, raw, options):
        # One actual HTTP response, one camera cycle. Identity and source-clock
        # pins prevent a later/replaced body from borrowing an older receipt.
        self._camera_early_history_receipt = None
        if options and isinstance(raw, dict) and isinstance(raw.get('_camera_own_sensor_history'), list):
            self._camera_early_history_receipt = (raw, options['own_history_after_physics_s'],
                raw.get('physicsClockJson'), raw.get('unityFrameCount'))

    def _fetch_camera_vehicle_state(self):
        options = self._camera_early_history_options()
        raw = self.bridge.get_latest_vehicle_state(**options)
        self._bind_camera_early_history(raw, options)
        return raw

    def _fetch_legacy_ingest_inputs(self, *, include_vehicle: bool = False):
        if self._parallel_vehicle_state_fetch:
            options = self._camera_early_history_options()
            result = self.bridge.get_latest_camera_and_vehicle_parallel(**options)
            if options and getattr(self, '_exit_route_runtime', None) is not None and not include_vehicle:
                result = self._refresh_repeated_camera_pair(result, options)
            self._bind_camera_early_history(result[1], options)
            return result
        frame_data = self.bridge.get_latest_camera_frame_with_metadata()
        vehicle_state_dict = self._fetch_camera_vehicle_state() if include_vehicle else None
        if not include_vehicle:
            self._camera_early_history_receipt = None
        front_ready_mono_s = time.monotonic() if frame_data is not None else 0.0
        vehicle_ready_mono_s = time.monotonic() if vehicle_state_dict is not None else 0.0
        return frame_data, vehicle_state_dict, front_ready_mono_s, vehicle_ready_mono_s

    def _refresh_repeated_camera_pair(self, result, options):
        """Keep a new image when the parallel GET raced a vehicle publication."""
        frame, early, front_time, _ = result
        previous = getattr(self, 'last_processed_unity_frame_count', None)
        last_image = getattr(self, 'last_camera_frame_id', None)
        if (type(previous) is not int or not isinstance(early, dict)
                or early.get("unityFrameCount") != previous or not frame
                or type(frame[2]) is not int or type(last_image) is not int or frame[2] <= last_image):
            return result
        from physics_clock_contract import parse_physics_clock
        def epoch(packet):
            clock = parse_physics_clock(packet.get("physicsClockJson"), expected_kind="vehicle",
                                        expected_unity_frame_count=packet["unityFrameCount"]).clock
            return clock.physics_time_s if clock is not None and clock.pose_clock_supported else None
        old = epoch(early)
        if old is None:
            return result
        # Otherwise a camera just ahead of the vehicle POST is discarded by
        # the duplicate guard. Wait at most one interframe period for real
        # history, waking on publication. Never retime the selected image.
        retry = dict(options)
        if getattr(self, '_interframe_enabled', False):
            from perception.lane_inputs import selected_image_clock
            from sync_contract import CAMERA_PAIR_MAX_WAIT_MS
            try:
                selected_image_clock(frame[2], frame[3])
            except ValueError:
                pass  # No extended wait on unverified camera metadata.
            else:
                period_ms = int(self._interframe_cfg.min_interframe_dt_s * 1000)
                retry['camera_pair_wait_ms'] = min(CAMERA_PAIR_MAX_WAIT_MS, max(0, period_ms))
        fresh = self.bridge.refresh_repeated_vehicle_frame(previous, **retry)
        ready = time.monotonic()
        if (not isinstance(fresh, dict) or type(fresh.get("unityFrameCount")) is not int
                or fresh["unityFrameCount"] <= previous
                or not isinstance(fresh.get("_camera_own_sensor_history"), list)):
            return result
        new = epoch(fresh)
        if new is None or new <= old or new < options["own_history_after_physics_s"]:
            return result
        # Keep the original independent image, clock and availability time.
        # No change to frame validation, own history, or absolute expiry.
        return frame, fresh, front_time, ready

    def _wait_for_required_camera_packet(self) -> None:
        delay=self.frame_interval
        if getattr(self,'_exit_route_runtime',None) is not None and self._interframe_enabled:
            # A missing coherent image packet cannot manufacture a new capture.
            # Keep the existing bounded inter-frame writer alive on measured own
            # sensors, retaining its original image and absolute native expiry.
            if self._last_full_frame_context is not None:
                self._run_interframe_update()
            delay=min(delay,self._interframe_cfg.min_interframe_dt_s)
        time.sleep(delay)

    def _capture_active_sync_packet_inputs(self) -> Optional[dict]:
        if self.sync_packet_mode != PACKET_MODE_PACKET_FIFO_ACTIVE:
            return None
        try:
            payload_result = self.bridge.get_fresh_sync_packet_payload_raw(
                consume_policy=self._sync_packet_consume_policy,
                max_age_ms=self._sync_packet_payload_max_age_ms,
                warn_age_ms=self._sync_packet_payload_warn_age_ms,
                max_drain_count=self._sync_packet_payload_max_drain_count,
                allow_stale_debug=self._sync_packet_payload_allow_stale_debug,
            )
        except Exception as exc:
            logger.debug("active sync packet fetch failed: %s", exc)
            payload_result = None
        if payload_result is None:
            return None
        payload = payload_result.get("payload")
        packet = dict((payload or {}).get("packet_meta") or {})
        packet["consume_policy"] = str(
            payload_result.get("consume_policy") or self._sync_packet_consume_policy
        )
        packet["payload_selected_age_ms"] = float(
            payload_result.get("selected_age_ms", float("nan"))
        )
        packet["payload_selected_fresh"] = bool(
            payload_result.get("selected_fresh", False)
        )
        packet["payload_warn_age_exceeded"] = bool(
            payload_result.get("warn_age_exceeded", False)
        )
        packet["payload_stale_drop_count"] = int(
            payload_result.get("stale_drop_count", 0) or 0
        )
        packet["payload_drained_count"] = int(
            payload_result.get("drained_count", 0) or 0
        )
        packet["payload_max_drained_age_ms"] = float(
            payload_result.get("max_drained_age_ms", float("nan"))
        )
        packet["payload_selection_source"] = str(
            payload_result.get("selection_source") or ""
        )
        packet["selection_result"] = str(
            payload_result.get("selection_result") or packet.get("selection_result") or ""
        )
        packet["selection_fallback_active"] = bool(
            payload_result.get("fallback_active", False)
        )
        packet["selection_fallback_reason_code"] = str(
            payload_result.get("fallback_reason_code") or PACKET_FALLBACK_NONE
        )
        packet["payload_server_queue_depth_after_select"] = int(
            payload_result.get("server_queue_depth_after_select", 0) or 0
        )
        packet["payload_server_oldest_age_ms_after_select"] = float(
            payload_result.get("server_oldest_age_ms_after_select", float("nan"))
        )
        packet["join_failure_reason_code"] = str(
            payload_result.get("join_failure_reason_code")
            or packet.get("join_failure_reason_code")
            or ""
        )
        packet["join_failure_side_code"] = str(
            payload_result.get("join_failure_side_code")
            or packet.get("join_failure_side_code")
            or ""
        )
        packet["selected_failure_contract_reason_code"] = str(
            payload_result.get("selected_failure_contract_reason_code")
            or packet.get("selected_failure_contract_reason_code")
            or ""
        )
        packet["selected_failure_source_stage_code"] = str(
            payload_result.get("selected_failure_source_stage_code")
            or packet.get("selected_failure_source_stage_code")
            or ""
        )
        packet["source_bundle_close_reason"] = str(
            payload_result.get("source_bundle_close_reason")
            or packet.get("source_bundle_close_reason")
            or ""
        )
        packet["source_bundle_deadline_ms"] = float(
            payload_result.get(
                "source_bundle_deadline_ms",
                packet.get("source_bundle_deadline_ms", float("nan")),
            )
        )
        packet["source_bundle_age_ms"] = float(
            payload_result.get(
                "source_bundle_age_ms",
                packet.get("source_bundle_age_ms", float("nan")),
            )
        )
        packet["source_bundle_inflight_count"] = int(
            payload_result.get(
                "source_bundle_inflight_count",
                packet.get("source_bundle_inflight_count", 0),
            )
            or 0
        )
        for field in (
            "source_bundle_vehicle_state_built",
            "source_bundle_vehicle_state_enqueued",
            "source_bundle_vehicle_state_sent",
            "source_bundle_camera_requested",
            "source_bundle_camera_request_attempted",
            "source_bundle_camera_request_accepted",
            "source_bundle_camera_sent",
            "source_bundle_aborted_before_vehicle_send",
            "source_bundle_vehicle_send_blocked_by_camera_request",
            "source_bundle_superseded_before_send",
        ):
            if field in payload_result:
                packet[field] = payload_result.get(field)
        packet["source_bundle_camera_request_rejected_reason"] = str(
            payload_result.get("source_bundle_camera_request_rejected_reason")
            or packet.get("source_bundle_camera_request_rejected_reason")
            or ""
        )
        packet["source_bundle_camera_request_skipped_reason"] = str(
            payload_result.get("source_bundle_camera_request_skipped_reason")
            or packet.get("source_bundle_camera_request_skipped_reason")
            or ""
        )
        packet["source_bundle_camera_request_disposition_code"] = str(
            payload_result.get("source_bundle_camera_request_disposition_code")
            or packet.get("source_bundle_camera_request_disposition_code")
            or ""
        )
        packet["source_bundle_camera_request_attempt_age_ms"] = float(
            payload_result.get(
                "source_bundle_camera_request_attempt_age_ms",
                packet.get("source_bundle_camera_request_attempt_age_ms", float("nan")),
            )
        )
        packet["source_bundle_camera_request_accept_age_ms"] = float(
            payload_result.get(
                "source_bundle_camera_request_accept_age_ms",
                packet.get("source_bundle_camera_request_accept_age_ms", float("nan")),
            )
        )
        packet["source_bundle_camera_request_queue_depth"] = int(
            payload_result.get(
                "source_bundle_camera_request_queue_depth",
                packet.get("source_bundle_camera_request_queue_depth", 0),
            )
            or 0
        )
        packet["source_bundle_active_transport_eligible"] = (
            payload_result.get(
                "source_bundle_active_transport_eligible",
                packet.get("source_bundle_active_transport_eligible"),
            )
        )
        packet["source_bundle_debug_unbundled_capture"] = (
            payload_result.get(
                "source_bundle_debug_unbundled_capture",
                packet.get("source_bundle_debug_unbundled_capture"),
            )
        )
        packet["camera_capture_contract_reason"] = str(
            payload_result.get("camera_capture_contract_reason")
            or packet.get("camera_capture_contract_reason")
            or ""
        )
        packet["source_bundle_abort_reason"] = str(
            payload_result.get("source_bundle_abort_reason")
            or packet.get("source_bundle_abort_reason")
            or ""
        )
        packet["source_key_present_camera"] = bool(
            payload_result.get("source_key_present_camera", packet.get("source_key_present_camera", False))
        )
        packet["source_key_present_vehicle"] = bool(
            payload_result.get("source_key_present_vehicle", packet.get("source_key_present_vehicle", False))
        )
        packet["timeout_event_delta"] = int(
            payload_result.get("timeout_event_delta", packet.get("timeout_event_delta", 0)) or 0
        )
        packet["join_failure_event_count"] = int(
            payload_result.get("join_failure_event_count", packet.get("join_failure_event_count", 0))
            or 0
        )
        packet["active_camera_excluded_event_delta"] = int(
            payload_result.get(
                "active_camera_excluded_event_delta",
                packet.get("active_camera_excluded_event_delta", 0),
            )
            or 0
        )
        packet["active_camera_excluded_reason_code"] = str(
            payload_result.get("active_camera_excluded_reason_code")
            or packet.get("active_camera_excluded_reason_code")
            or ""
        )
        packet["unbundled_camera_entered_active_path_event_delta"] = int(
            payload_result.get(
                "unbundled_camera_entered_active_path_event_delta",
                packet.get("unbundled_camera_entered_active_path_event_delta", 0),
            )
            or 0
        )
        packet["continuity_skipped_unity_frames"] = self._compute_sync_packet_continuity(packet)
        if payload_result.get("fallback_active"):
            packet["fallback_active"] = True
            packet["fallback_reason_code"] = str(
                payload_result.get("fallback_reason_code") or PACKET_FALLBACK_PACKET_TIMEOUT
            )
            packet["payload_fallback_reason_code"] = str(
                payload_result.get("fallback_reason_code") or PACKET_FALLBACK_PACKET_TIMEOUT
            )
        else:
            packet["payload_fallback_reason_code"] = str(
                packet.get("payload_fallback_reason_code") or PACKET_FALLBACK_NONE
            )
        if payload is None:
            return {
                "packet": packet,
                "frame_data": None,
                "vehicle_state_dict": None,
                "front_ready_mono_s": float(time.monotonic()),
                "vehicle_ready_mono_s": float(time.monotonic()),
            }
        frame_data = (
            payload.get("image"),
            float(payload.get("timestamp") or time.time()),
            payload.get("frame_id"),
            dict(payload.get("camera_meta") or {}),
        )
        return {
            "packet": packet,
            "frame_data": frame_data,
            "vehicle_state_dict": dict(payload.get("vehicle_state_dict") or {}),
            "front_ready_mono_s": float(payload.get("front_ready_mono_s") or time.monotonic()),
            "vehicle_ready_mono_s": float(payload.get("vehicle_ready_mono_s") or time.monotonic()),
        }

    def _apply_sync_packet_shadow(self, vehicle_state_dict: dict, packet_shadow: Optional[dict]) -> None:
        def _to_int(value, default=-1) -> int:
            try:
                return int(value)
            except (TypeError, ValueError):
                return int(default)

        def _to_float(value, default=np.nan) -> float:
            try:
                return float(value)
            except (TypeError, ValueError):
                return float(default)

        active_unity_frame = _to_int(
            vehicle_state_dict.get("unityFrameCount", vehicle_state_dict.get("unity_frame_count")),
            default=-1,
        )
        packet_mode = self.sync_packet_mode
        fallback_active = False
        fallback_reason = PACKET_FALLBACK_NONE
        shadow = packet_shadow or {}
        if packet_mode == PACKET_MODE_LATEST_PARALLEL:
            fallback_active = True
            fallback_reason = PACKET_FALLBACK_PACKET_LEGACY_PATH
        elif not shadow:
            fallback_active = True
            fallback_reason = PACKET_FALLBACK_PACKET_TIMEOUT

        packet_unity_frame = _to_int(shadow.get("unity_frame_count"), default=-1)
        continuity_skipped = shadow.get("continuity_skipped_unity_frames")
        skipped_unity_frames = _to_int(continuity_skipped, default=-1)
        payload_selected_fresh = shadow.get("payload_selected_fresh")
        if payload_selected_fresh is not None:
            payload_selected_fresh = bool(payload_selected_fresh)
        payload_warn_age_exceeded = shadow.get("payload_warn_age_exceeded")
        if payload_warn_age_exceeded is not None:
            payload_warn_age_exceeded = bool(payload_warn_age_exceeded)
        if skipped_unity_frames < 0:
            skipped_unity_frames = 0
            if active_unity_frame >= 0 and packet_unity_frame >= 0:
                skipped_unity_frames = max(0, active_unity_frame - packet_unity_frame)

        vehicle_state_dict.update(
            {
                "sync_packet_mode": packet_mode,
                "sync_packet_schema_version": _to_int(shadow.get("schema_version"), default=0),
                "sync_packet_id": _to_int(shadow.get("packet_id"), default=-1),
                "sync_packet_unity_frame_count": packet_unity_frame,
                "sync_packet_consume_policy": str(shadow.get("consume_policy") or ""),
                "sync_packet_complete": bool(shadow.get("complete", False)),
                "sync_packet_fallback_active": bool(fallback_active or shadow.get("fallback_active", False)),
                "sync_packet_fallback_reason_code": str(
                    shadow.get("fallback_reason_code") or fallback_reason
                ),
                "sync_packet_queue_depth": _to_int(shadow.get("queue_depth"), default=0),
                "sync_packet_drop_count": _to_int(shadow.get("drop_count"), default=0),
                "sync_packet_payload_queue_depth": _to_int(
                    shadow.get("payload_queue_depth"), default=0
                ),
                "sync_packet_payload_drop_count": _to_int(
                    shadow.get("payload_drop_count"), default=0
                ),
                "sync_packet_orphan_camera_count": _to_int(
                    shadow.get("orphan_camera_count"), default=0
                ),
                "sync_packet_orphan_vehicle_count": _to_int(
                    shadow.get("orphan_vehicle_count"), default=0
                ),
                "sync_packet_timeout_count": _to_int(shadow.get("timeout_count"), default=0),
                "sync_packet_skipped_unity_frames": skipped_unity_frames,
                "sync_packet_age_ms": _to_float(shadow.get("packet_age_ms")),
                "sync_packet_payload_oldest_age_ms": _to_float(
                    shadow.get("payload_oldest_age_ms")
                ),
                "sync_packet_payload_bytes": _to_int(shadow.get("payload_bytes"), default=0),
                "sync_packet_payload_fallback_reason_code": str(
                    shadow.get("payload_fallback_reason_code") or ""
                ),
                "sync_packet_payload_selected_age_ms": _to_float(
                    shadow.get("payload_selected_age_ms")
                ),
                "sync_packet_payload_selected_fresh": payload_selected_fresh,
                "sync_packet_payload_warn_age_exceeded": payload_warn_age_exceeded,
                "sync_packet_payload_stale_drop_count": _to_int(
                    shadow.get("payload_stale_drop_count"), default=0
                ),
                "sync_packet_payload_drained_count": _to_int(
                    shadow.get("payload_drained_count"), default=0
                ),
                "sync_packet_payload_max_drained_age_ms": _to_float(
                    shadow.get("payload_max_drained_age_ms")
                ),
                "sync_packet_payload_selection_source": str(
                    shadow.get("payload_selection_source") or ""
                ),
                "sync_packet_payload_selection_fallback_active": bool(
                    shadow.get("selection_fallback_active", False)
                ),
                "sync_packet_payload_selection_fallback_reason_code": str(
                    shadow.get("selection_fallback_reason_code") or ""
                ),
                "sync_packet_payload_server_queue_depth_after_select": _to_int(
                    shadow.get("payload_server_queue_depth_after_select"), default=0
                ),
                "sync_packet_payload_server_oldest_age_ms_after_select": _to_float(
                    shadow.get("payload_server_oldest_age_ms_after_select")
                ),
                "sync_packet_selection_result": str(shadow.get("selection_result") or ""),
                "sync_packet_join_source": str(shadow.get("join_source") or ""),
                "sync_packet_join_key_present": bool(shadow.get("join_key_present", False)),
                "sync_packet_join_failure_reason_code": str(
                    shadow.get("join_failure_reason_code") or ""
                ),
                "sync_packet_join_failure_side_code": str(
                    shadow.get("join_failure_side_code") or ""
                ),
                "sync_packet_selected_failure_contract_reason_code": str(
                    shadow.get("selected_failure_contract_reason_code") or ""
                ),
                "sync_packet_selected_failure_source_stage_code": str(
                    shadow.get("selected_failure_source_stage_code") or ""
                ),
                "sync_packet_source_key_present_camera": bool(
                    shadow.get("source_key_present_camera", False)
                ),
                "sync_packet_source_key_present_vehicle": bool(
                    shadow.get("source_key_present_vehicle", False)
                ),
                "sync_packet_selected_packet_key": str(shadow.get("packet_key") or ""),
                "sync_packet_timeout_event_delta": _to_int(
                    shadow.get("timeout_event_delta"), default=0
                ),
                "sync_packet_coherence_pass": bool(shadow.get("coherence_pass", False)),
                "sync_packet_coherence_reason_code": str(
                    shadow.get("coherence_reason_code") or ""
                ),
                "sync_packet_complete_but_incoherent": bool(
                    shadow.get("complete_but_incoherent", False)
                ),
                "sync_packet_front_vehicle_time_delta_budget_exceeded": bool(
                    shadow.get("front_vehicle_time_delta_budget_exceeded", False)
                ),
                "sync_packet_front_vehicle_frame_delta_budget_exceeded": bool(
                    shadow.get("front_vehicle_frame_delta_budget_exceeded", False)
                ),
                "sync_packet_join_wait_budget_exceeded": bool(
                    shadow.get("join_wait_budget_exceeded", False)
                ),
                "sync_packet_component_age_budget_exceeded": bool(
                    shadow.get("component_age_budget_exceeded", False)
                ),
                "sync_packet_source_context_queue_depth": _to_int(
                    shadow.get("source_packet_context_queue_depth"), default=0
                ),
                "sync_packet_source_context_dropped_stale_count": _to_int(
                    shadow.get("source_packet_context_dropped_stale_count"), default=0
                ),
                "sync_packet_source_context_missing_count": _to_int(
                    shadow.get("source_packet_context_missing_count"), default=0
                ),
                "sync_packet_source_context_frame_delta": _to_float(
                    shadow.get("source_packet_context_frame_delta")
                ),
                "sync_packet_source_context_time_delta_ms": _to_float(
                    shadow.get("source_packet_context_time_delta_ms")
                ),
                "sync_packet_source_bundle_close_reason": str(
                    shadow.get("source_bundle_close_reason") or ""
                ),
                "sync_packet_source_bundle_deadline_ms": _to_float(
                    shadow.get("source_bundle_deadline_ms")
                ),
                "sync_packet_source_bundle_age_ms": _to_float(
                    shadow.get("source_bundle_age_ms")
                ),
                "sync_packet_source_bundle_inflight_count": _to_int(
                    shadow.get("source_bundle_inflight_count"), default=0
                ),
                "sync_packet_source_bundle_vehicle_state_built": (
                    None
                    if shadow.get("source_bundle_vehicle_state_built") is None
                    else bool(shadow.get("source_bundle_vehicle_state_built"))
                ),
                "sync_packet_source_bundle_vehicle_state_enqueued": (
                    None
                    if shadow.get("source_bundle_vehicle_state_enqueued") is None
                    else bool(shadow.get("source_bundle_vehicle_state_enqueued"))
                ),
                "sync_packet_source_bundle_vehicle_state_sent": (
                    None
                    if shadow.get("source_bundle_vehicle_state_sent") is None
                    else bool(shadow.get("source_bundle_vehicle_state_sent"))
                ),
                "sync_packet_source_bundle_camera_requested": (
                    None
                    if shadow.get("source_bundle_camera_requested") is None
                    else bool(shadow.get("source_bundle_camera_requested"))
                ),
                "sync_packet_source_camera_request_attempted": (
                    None
                    if shadow.get("source_bundle_camera_request_attempted") is None
                    else bool(shadow.get("source_bundle_camera_request_attempted"))
                ),
                "sync_packet_source_camera_request_accepted": (
                    None
                    if shadow.get("source_bundle_camera_request_accepted") is None
                    else bool(shadow.get("source_bundle_camera_request_accepted"))
                ),
                "sync_packet_source_camera_request_rejected_reason": str(
                    shadow.get("source_bundle_camera_request_rejected_reason") or ""
                ),
                "sync_packet_source_camera_request_skipped_reason": str(
                    shadow.get("source_bundle_camera_request_skipped_reason") or ""
                ),
                "sync_packet_source_camera_request_disposition_code": str(
                    shadow.get("source_bundle_camera_request_disposition_code") or ""
                ),
                "sync_packet_source_camera_request_attempt_age_ms": _to_float(
                    shadow.get("source_bundle_camera_request_attempt_age_ms")
                ),
                "sync_packet_source_camera_request_accept_age_ms": _to_float(
                    shadow.get("source_bundle_camera_request_accept_age_ms")
                ),
                "sync_packet_source_camera_request_queue_depth": _to_int(
                    shadow.get("source_bundle_camera_request_queue_depth"), default=0
                ),
                "sync_packet_source_bundle_active_transport_eligible": (
                    None
                    if shadow.get("source_bundle_active_transport_eligible") is None
                    else bool(shadow.get("source_bundle_active_transport_eligible"))
                ),
                "sync_packet_source_bundle_debug_unbundled_capture": (
                    None
                    if shadow.get("source_bundle_debug_unbundled_capture") is None
                    else bool(shadow.get("source_bundle_debug_unbundled_capture"))
                ),
                "sync_packet_camera_capture_contract_reason": str(
                    shadow.get("camera_capture_contract_reason") or ""
                ),
                "sync_packet_source_bundle_camera_sent": (
                    None
                    if shadow.get("source_bundle_camera_sent") is None
                    else bool(shadow.get("source_bundle_camera_sent"))
                ),
                "sync_packet_source_bundle_aborted_before_vehicle_send": (
                    None
                    if shadow.get("source_bundle_aborted_before_vehicle_send") is None
                    else bool(shadow.get("source_bundle_aborted_before_vehicle_send"))
                ),
                "sync_packet_source_bundle_abort_reason": str(
                    shadow.get("source_bundle_abort_reason") or ""
                ),
                "sync_packet_source_vehicle_send_blocked_by_camera_request": (
                    None
                    if shadow.get("source_bundle_vehicle_send_blocked_by_camera_request") is None
                    else bool(shadow.get("source_bundle_vehicle_send_blocked_by_camera_request"))
                ),
                "sync_packet_source_bundle_superseded_before_send": (
                    None
                    if shadow.get("source_bundle_superseded_before_send") is None
                    else bool(shadow.get("source_bundle_superseded_before_send"))
                ),
                "sync_packet_active_camera_excluded_event_delta": _to_int(
                    shadow.get("active_camera_excluded_event_delta"), default=0
                ),
                "sync_packet_active_camera_excluded_reason_code": str(
                    shadow.get("active_camera_excluded_reason_code") or ""
                ),
                "sync_packet_unbundled_camera_entered_active_path_event_delta": _to_int(
                    shadow.get("unbundled_camera_entered_active_path_event_delta"),
                    default=0,
                ),
                "sync_packet_join_wait_ms": _to_float(shadow.get("join_wait_ms")),
                "sync_packet_key_match_count": _to_int(
                    shadow.get("key_match_count"), default=0
                ),
                "sync_packet_unity_fallback_count": _to_int(
                    shadow.get("unity_fallback_count"), default=0
                ),
                "sync_packet_superseded_camera_count": _to_int(
                    shadow.get("superseded_camera_count"), default=0
                ),
                "sync_packet_superseded_vehicle_count": _to_int(
                    shadow.get("superseded_vehicle_count"), default=0
                ),
                "sync_packet_packet_superseded_camera_count": _to_int(
                    shadow.get("packet_superseded_camera_count"), default=0
                ),
                "sync_packet_packet_superseded_vehicle_count": _to_int(
                    shadow.get("packet_superseded_vehicle_count"), default=0
                ),
                "sync_front_age_ms": _to_float(shadow.get("front_age_ms")),
                "sync_vehicle_age_ms": _to_float(shadow.get("vehicle_age_ms")),
                "sync_front_vehicle_frame_delta": _to_float(
                    shadow.get("front_vehicle_frame_delta")
                ),
                "sync_front_vehicle_time_delta_ms": _to_float(
                    shadow.get("front_vehicle_time_delta_ms")
                ),
                "sync_packet_missing_front": bool(
                    shadow.get("missing_front", packet_mode != PACKET_MODE_LATEST_PARALLEL)
                ),
                "sync_packet_missing_vehicle": bool(
                    shadow.get("missing_vehicle", packet_mode != PACKET_MODE_LATEST_PARALLEL)
                ),
            }
        )

    def _process_frame(
        self,
        image: np.ndarray,
        timestamp: float,
        vehicle_state_dict: dict,
        camera_frame_id=None,
        camera_frame_meta=None,
        topdown_frame_data=None,
        sync_packet_shadow: Optional[dict] = None,
        input_timing: Optional[dict] = None,
    ) -> None:
        """Scope any deferred admission to exactly this camera cycle."""
        token = object()
        self._admission_cycle_token = token
        self._pending_exit_admission = None
        try:
            return self._process_frame_cycle(image, timestamp, vehicle_state_dict,
                camera_frame_id, camera_frame_meta, topdown_frame_data,
                sync_packet_shadow, input_timing)
        finally:
            if self._admission_cycle_token is token:
                self._pending_exit_admission = None
                self._admission_cycle_token = None

    def _process_frame_cycle(self, image, timestamp, vehicle_state_dict,
            camera_frame_id=None, camera_frame_meta=None, topdown_frame_data=None,
            sync_packet_shadow=None, input_timing=None):
        """Process a single frame through the AV stack (slim dispatcher)."""
        fv = self._pf_validate_frame(timestamp, vehicle_state_dict)
        if fv is None:
            return  # duplicate frame

        self._apply_sync_packet_shadow(vehicle_state_dict, sync_packet_shadow)

        perf_wait_input_ms = float("nan")
        if isinstance(input_timing, dict):
            ir = input_timing.get("inputs_ready_mono_s")
            prev_sent = self._prev_frame_control_sent_mono_s
            if (
                prev_sent is not None
                and ir is not None
                and isinstance(ir, (int, float))
                and np.isfinite(float(ir))
                and np.isfinite(float(prev_sent))
            ):
                perf_wait_input_ms = max(
                    0.0, (float(ir) - float(prev_sent)) * 1000.0
                )

        # ACC sensor pipeline (Step 5 Phase A — inject results into vehicle_state_dict
        # so VehicleState construction and HDF5 recording pick them up automatically)
        if not _camera_lane_mode(self):
            self._acc_frame_state = self._pf_run_acc_sensor(vehicle_state_dict)
            vehicle_state_dict.update(self._acc_frame_state)
        else:
            # Keep the early causal own sample for image alignment. Refresh the
            # control input after CNN work; every sample uses its native epoch.
            self._camera_lane_estimator()
            pre_frame_history_samples = 0
            if not fv.get('teleport_detected'):
                try:
                    pre_frame_history_samples = self._camera_lane_recover_pre_frame_history(vehicle_state_dict)
                except Exception as error:
                    logger.debug('Pre-frame camera own history unavailable: %s', error)
            self._update_track_odometer(vehicle_state_dict)
            self._camera_lane_ingest(vehicle_state_dict, reset=bool(fv.get('teleport_detected')), sensor_only=True)

        t_perc0 = time.perf_counter()
        pr = self._pf_run_perception(image, vehicle_state_dict, fv)
        perf_perception_ms = (time.perf_counter() - t_perc0) * 1000.0
        # Account for network compute that ran before the controller waited.
        # The input and command clocks above/below remain actual observations.
        perf_perception_ms += getattr(getattr(self, 'perception', None), 'last_mask_overlap_ms', 0.)

        raw_vehicle_state = vehicle_state_dict
        camera_feedback = _camera_lane_mode(self)
        if camera_feedback:
            # A late own-sensor refresh reduces control-input age without
            # advancing feedback into a future application epoch or changing
            # the identified actuator/course lead.
            late_own_available = False
            late_own_history_samples = 0
            try:
                estimator = self._camera_lane_estimator()
                since = estimator.sensors[-1].time_s if estimator.sensors else 0.
                from av_stack.response_capture import request_options
                latest = self.bridge.get_latest_vehicle_state(**request_options(self,since))
                if isinstance(latest, dict):
                    from physics_clock_contract import parse_physics_clock
                    current = parse_physics_clock(raw_vehicle_state.get('physicsClockJson'), expected_kind='vehicle')
                    fresh = parse_physics_clock(latest.get('physicsClockJson'), expected_kind='vehicle')
                    if fresh.clock is not None and fresh.clock.pose_clock_supported and (current.clock is None or fresh.clock.physics_time_s >= current.clock.physics_time_s):
                        # Keep the native samples received during CNN work. A
                        # latest-only refresh loses them and can permanently
                        # break the strict association-continuity gate.
                        late_own_history_samples = self._camera_lane_admit_own_history(
                            latest, after_physics_s=since, through_physics_s=fresh.clock.physics_time_s)
                        late_own_available = True
                        raw_vehicle_state = {key:value for key,value in latest.items() if key != '_camera_own_sensor_history'}
                        self._apply_sync_packet_shadow(raw_vehicle_state, sync_packet_shadow)
                        fv['current_position'] = self._extract_position(raw_vehicle_state)
            except Exception as error:
                logger.debug('Late camera-feedback own sample unavailable: %s', error)
            self._acc_frame_state = self._pf_run_acc_sensor(raw_vehicle_state)
            raw_vehicle_state.update(self._acc_frame_state)
            self._update_track_odometer(raw_vehicle_state)
            snapshot = self._camera_lane_ingest(raw_vehicle_state, image=image, pr=pr,
                frame_id=camera_frame_id, metadata=camera_frame_meta)
            snapshot['sensor_input_stage'] = 'causal early history; command view at the selected verified own physics epoch'
            snapshot['late_own_refresh_available'] = late_own_available
            snapshot['late_own_history_samples_admitted'] = late_own_history_samples
            snapshot['pre_frame_own_history_samples_admitted'] = pre_frame_history_samples
            vehicle_state_dict = raw_vehicle_state
            if snapshot.get('local_candidate_eligible'):
                vehicle_state_dict = self._camera_lane_control_view(raw_vehicle_state)
            # While unavailable, raw geometry below is diagnostic only. The early
            # hold path never invokes a steering controller on those values.
        geo = self._pf_compute_lane_geometry(pr, vehicle_state_dict, fv,
                                             odometer_already_updated=camera_feedback)
        gated = self._pf_apply_lane_gating(pr, geo, vehicle_state_dict, fv, timestamp)
        health = self._pf_score_perception_health(pr, gated, fv)
        perc_out = self._pf_build_perception_output(pr, gated, health, timestamp)

        if camera_feedback:
            if not self._camera_lane_ready():
                self._camera_lane_hold(image, timestamp, raw_vehicle_state, pr, gated, perc_out, fv,
                    camera_frame_id, camera_frame_meta, topdown_frame_data, input_timing)
                return
            if not getattr(self, '_camera_rolling_start_done', False):
                self._camera_lane_hold(image, timestamp, raw_vehicle_state, pr, gated, perc_out, fv,
                    camera_frame_id, camera_frame_meta, topdown_frame_data, input_timing)
                self._request_rolling_start()
                self._camera_rolling_start_done = True
                return
            if getattr(self, '_camera_was_holding', False):
                self.controller.reset()
                self._camera_was_holding = False
                self.trajectory_planner.last_smoothed_ref_point = None
                if hasattr(self.trajectory_planner, '_center_x_history'):
                    self.trajectory_planner._center_x_history = []
            self._camera_lane_snapshot['controller_ready'] = True
            pr, gated = self._camera_lane_gating(pr, gated)

        t_plan0 = time.perf_counter()
        gov = self._pf_run_speed_governor(pr, gated, vehicle_state_dict, timestamp)
        gov = self._pf_apply_acc_override(gov, vehicle_state_dict)
        gov = self._pf_resolve_longitudinal_target(gov, vehicle_state_dict)
        traj = self._pf_plan_trajectory(pr, gated, gov, vehicle_state_dict, timestamp)
        self._pf_plan_lane_change(traj, gov, gated, vehicle_state_dict, fv)   # T-CAP-MULTILANE-HIGHWAY Phase 3: the behaviour layer
        if camera_feedback:
            self._camera_lane_reference(vehicle_state_dict)
            self._camera_lane_apply_reference(traj, vehicle_state_dict)
        perf_planning_ms = (time.perf_counter() - t_plan0) * 1000.0

        t_ctrl0 = time.perf_counter()
        cmd = self._pf_compute_steering(traj, gov, gated, vehicle_state_dict, fv, timestamp)
        # Raw GT boundary protection remains an explicitly separate evaluator.
        # Any intervention disqualifies camera-feedback qualification.
        cmd = self._pf_apply_safety(cmd, traj, gated, gov, raw_vehicle_state, fv, timestamp)
        self._last_regime = int(cmd.get('regime', 0) or 0)   # the behaviour layer commits a lane change only from the LMPC regime (1)
        # 2.8.2: feed actual sent steering back to MPC warm-start
        actual_steering = float(cmd.get('steering', 0.0))
        self.controller.update_last_steering_norm(actual_steering)
        cmd['mpc_last_steering_actual'] = actual_steering
        # Stash last sent throttle/brake for inter-frame hold
        self._last_sent_throttle = float(cmd.get('throttle', 0.0))
        self._last_sent_brake = float(cmd.get('brake', 0.0))
        # Stash inter-frame context: curvature, regime, grade, GT source
        if self._interframe_enabled:
            # Snapshot the count BEFORE resetting (used in ControlCommand construction)
            self._interframe_updates_last_cycle = self._interframe_count_since_camera
            self._interframe_steering_sent_last_cycle = self._interframe_last_steering_sent
            self._interframe_last_steering_sent = float('nan')
            self._last_full_frame_context = {
                'curvature_signed': (float(gated.get('current_path_curvature_map_signed', 0.0))
                                     if self._interframe_curvature_source == 'map_signed'
                                     else float(gated.get('current_path_curvature', 0.0))),
                'grade_rad': float(fv.get('smoothed_grade', 0.0)),
                'regime': int(cmd.get('regime', 0)),
                'gt_cross_track_source_code': str(cmd.get('mpc_gt_cross_track_source_code', '') or ''),
            }
            if camera_feedback:
                self._last_full_frame_context['camera_vehicle_frame'] = raw_vehicle_state.get('unityFrameCount')
                self._last_full_frame_context['camera_vehicle_clock'] = raw_vehicle_state.get('physicsClockJson')
            self._interframe_count_since_camera = 0
        self._last_control_trace_camera = camera_source(camera_frame_id, camera_frame_meta)
        cmd['_command_trace_context'] = source_context('camera', vehicle_state_dict, self._last_control_trace_camera,
            feedback_source=getattr(self, '_lane_reference_source_used', '') or 'unknown')
        if camera_feedback:
            cmd['_command_trace_context'] = self._camera_lane_trace_context('camera', raw_vehicle_state,
                self._last_control_trace_camera)
            cmd['_feedback_deadline_physics_s'] = self._camera_lane_snapshot['feedback_deadline_physics_s']
        if getattr(self, '_pending_exit_admission', None) is not None:
            # Later logical decisions cannot change the command already sent.
            from copy import deepcopy
            cmd['_command_trace_context'] = deepcopy(cmd['_command_trace_context'])
        latency_ctx = self._pf_send_control(
            cmd,
            traj,
            gated,
            input_timing=input_timing,
        )
        perf_control_ms = (time.perf_counter() - t_ctrl0) * 1000.0

        if isinstance(latency_ctx, dict):
            latency_ctx["perf_perception_ms"] = float(perf_perception_ms)
            latency_ctx["perf_planning_ms"] = float(perf_planning_ms)
            latency_ctx["perf_control_ms"] = float(perf_control_ms)
            latency_ctx["perf_wait_input_ms"] = float(perf_wait_input_ms)

        sent_mono = latency_ctx.get("control_sent_mono_s") if isinstance(latency_ctx, dict) else None
        if (
            isinstance(sent_mono, (int, float))
            and np.isfinite(float(sent_mono))
        ):
            self._prev_frame_control_sent_mono_s = float(sent_mono)

        pending = getattr(self, '_pending_exit_admission', None)
        if pending is not None:
            # The current-lane camera command is already published. This wait
            # neither reenters control nor advances the live estimator/owners.
            self._pending_exit_admission = None
            pending.finish(self, cmd, sent_mono)

        # Keep independent recorded pose/sensors, with the ACC outputs actually
        # computed on the sanitized control view (the sensor stage has zeros).
        recorded_vehicle_state = raw_vehicle_state
        if camera_feedback:
            from av_stack.lane_feedback import recording_view
            recorded_vehicle_state = recording_view(raw_vehicle_state, vehicle_state_dict)
        self._pf_record(image, timestamp, recorded_vehicle_state,
                        perc_out, traj, cmd, gated, gov, fv,
                        camera_frame_id, camera_frame_meta, topdown_frame_data,
                        latency_ctx=latency_ctx)
        self._pf_update_frame_state(fv, gated, pr, cmd, timestamp,
                                    vehicle_state_dict=raw_vehicle_state, traj=traj)

    # ------------------------------------------------------------------
    # Inter-frame control extrapolation
    # ------------------------------------------------------------------

    def _lmpc_heading_error_rad(self, vehicle_state_dict: dict, speed: float) -> float:
        """The heading state BOTH LMPC writers are driven on (T-GT-HEADING-IS-BODY-NOT-COURSE, 2026-11-10).

        The kinematic model row is ė = v·sin ψ, so ψ is the COURSE (velocity direction). `mpc_heading_error_source: course` uses Unity's
        `courseDeltaDeg` (course − road tangent, + right) blended into the body heading below 3 m/s (smoothstep over 1–3 m/s, where the
        course is noise); `body` (legacy) is `headingDeltaDeg`, which carries the WheelCollider car's steady sideslip on arcs (mixed R200
        +0.39°, sweeping R300 −0.27°) that the QP then corrects as a constant error through K_ψ. Stanley and the scorer keep the body
        heading (`gt_heading_error_rad`, `vehicle/heading_delta_deg`). A player before the rebuild sends no course → body.
        """
        if _camera_lane_mode(self) and vehicle_state_dict.get('_lane_feedback_source') != 'camera_lane_map_context':
            raise ValueError('Camera heading requires the shared estimated input view')
        body_rad = float(vehicle_state_dict.get('headingDeltaDeg', 0.0) or 0.0) * (np.pi / 180.0)
        # Phase 3 (2026-11-12): heading error relative to the lane-change reference PATH while one is active (0 when idle).
        _path_hdg = _lane_change_path_heading_rad(getattr(self, '_lane_change_path', None), vehicle_state_dict, _lane_change_station(self, vehicle_state_dict))
        mpc_cfg = ((self.config or {}).get('trajectory', {}) or {}).get('mpc', {}) if isinstance(self.config, dict) else {}
        mode = str(mpc_cfg.get('mpc_heading_error_source', 'body'))
        if mode not in ('course', 'body_minus_slow_slip', 'course_yaw_lead'):
            return body_rad - _path_hdg
        course = vehicle_state_dict.get('courseDeltaDeg')
        try:
            course_rad = float(course) * (np.pi / 180.0)
        except (TypeError, ValueError):
            return body_rad - _path_hdg
        if not np.isfinite(course_rad):
            return body_rad - _path_hdg
        x = (float(speed) - 1.0) / 2.0
        w = 0.0 if x <= 0.0 else 1.0 if x >= 1.0 else x * x * (3.0 - 2.0 * x)
        if mode == 'course':
            return w * course_rad + (1.0 - w) * body_rad - _path_hdg
        if mode == 'course_yaw_lead':
            # T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING (2026-11-13): the kinematic model's ψ is the COURSE, and the damping the body heading's
            # sideslip TRANSIENT used to provide by accident (journal #74: the pure course was unstable) is written explicitly — the heading error
            # advanced by the plant's identified sideslip lead T(v): ψ_in = ψ_course + T(v)·LP(ψ̇), ψ̇ = r_IMU − v·κ_ref the measured heading-error rate
            # (exactly 0 on a settled arc → the DC gains and every arc are untouched), LP τ_f = the gyro filter (2 frames). T(v) comes from the
            # fitted neutral bicycle (control/sideslip_plant.py) — one source with the harness plant and the identification tool; no free constant.
            lead = getattr(self, '_lmpc_sideslip_lead', None)
            if lead is None:
                from control.sideslip_plant import SideslipLead
                lead = SideslipLead(); self._lmpc_sideslip_lead = lead
            T = float(lead.T(float(speed)))
            kappa_at_car = vehicle_state_dict.get('groundTruthPathCurvature', vehicle_state_dict.get('ground_truth_path_curvature'))
            try:
                kappa_at_car = float(kappa_at_car)
            except (TypeError, ValueError):
                kappa_at_car = float('nan')
            if not np.isfinite(kappa_at_car):
                kappa_at_car = 0.0
            _lc_path = getattr(self, '_lane_change_path', None); _lc_u = _lane_change_station(self, vehicle_state_dict)
            lead_ref = str(mpc_cfg.get('mpc_heading_lead_reference', 'path_extrapolated') or 'path_extrapolated')
            if lead_ref == 'path_extrapolated':
                # Stage 1c (2026-11-13 evening): the lead EXTRAPOLATES the heading error T ahead — so its reference must be the path T ahead too:
                # ψ_err(t+T) ≈ ψ(t) + T·r − [path_hdg(s) + ∫κ ds over the next v·T] → ψ̇ = r − v·κ̄, κ̄ the mean path curvature over the next v·T metres
                # (the map horizon built per camera frame + the lane-change path's κ(u)). The 1b form compared r with the AT-CAR κ: during the QP's
                # preview-driven pre-steer (r rising 0.7 s before a κ step while κ_at_car is still 0) it read a heading-error rate and fought the
                # pre-steer (hill entries 4×, lane-change path error 2× on the 11-13 gate). Dynamic plant: step ζ identical (0.44 / 0.36 / 0.29), settled
                # arcs 0, every LMPC arc entry below both the 1b lead AND body_minus_slow_slip (R100 at 12 m/s 0.245 / 0.203 → 0.128), lane-change
                # controller overhead 0.31 → −0.02 with the path error held. The filed "yaw-rate innovation" lead (r − v·tan δ/L_eff) was REFUTED on the same
                # plant (ζ < 0 at 12 / 14.5 m/s with either sign: no derivative content). `at_car` = the 1b form (kill-switch).
                ds = max(float(speed) * T, 0.05)
                kbar_road = kappa_at_car
                _hk = getattr(self, '_map_curvature_preview_horizon_signed', None); _hd = getattr(self, '_map_curvature_preview_horizon_distances', None)
                if _hk is not None and _hd is not None and len(_hk) > 0 and len(_hk) == len(_hd):
                    try:
                        _hk = np.asarray(_hk, dtype=float); _hd = np.asarray(_hd, dtype=float)
                        _grid = np.linspace(0.0, ds, 9)[:-1] + ds / 16.0            # 8 mid-point samples over [0, ds]
                        _kg = np.interp(_grid, _hd, _hk, left=float(_hk[0]), right=float(_hk[-1]))   # step-and-hold below the first sample
                        if np.all(np.isfinite(_kg)):
                            kbar_road = float(np.mean(_kg))
                    except (TypeError, ValueError):
                        kbar_road = kappa_at_car
                kbar_path = 0.0
                if _lc_path is not None and _lc_u is not None:
                    kbar_path = float(np.mean([_lane_change_path_curvature(_lc_path, vehicle_state_dict, _lc_u + ds * (i + 0.5) / 8.0) for i in range(8)]))
                kappa_ref = kbar_road + kbar_path
            else:
                kappa_ref = kappa_at_car + _lane_change_path_curvature(_lc_path, vehicle_state_dict, _lc_u)
            self._lmpc_lead_kappa_bar = float(kappa_ref)
            av = vehicle_state_dict.get('angularVelocity')
            try:
                r_ccw = -float(av.get('y') if isinstance(av, dict) else av[1])          # Unity: negative y = left turn → r + left
            except (TypeError, ValueError, IndexError, AttributeError):
                r_ccw = float('nan')
            psi_dot_right = -(r_ccw - float(speed) * kappa_ref) if np.isfinite(r_ccw) else 0.0   # d/dt of the +right heading error
            tau_f = float(mpc_cfg.get('mpc_heading_lead_filter_tau_s', 0.10) or 0.0)
            ts = vehicle_state_dict.get('_lane_feedback_physics_time_s', vehicle_state_dict.get('unityTime', vehicle_state_dict.get('unity_time')))
            try:
                ts = float(ts)
            except (TypeError, ValueError):
                ts = float('nan')
            lp = getattr(self, '_lmpc_lead_lp_rad_s', None); lp_t = getattr(self, '_lmpc_lead_lp_time', None)
            if lp is None or lp_t is None or not np.isfinite(ts) or ts - lp_t > 2.0 or tau_f <= 0.0:
                lp = psi_dot_right
            else:
                dt_lp = ts - lp_t
                if dt_lp > 0.0:
                    lp = lp + (dt_lp / (tau_f + dt_lp)) * (psi_dot_right - lp)
            self._lmpc_lead_lp_rad_s = float(lp)
            if np.isfinite(ts) and (lp_t is None or ts >= lp_t):
                self._lmpc_lead_lp_time = ts
            term = T * float(lp)
            self._lmpc_lead_T_s = T; self._lmpc_lead_term_rad = float(term)
            self._lmpc_slip_steady_rad = 0.0; self._lmpc_slip_kappa_ref = float(kappa_ref); self._lmpc_slip_lp_rad = 0.0
            state = w * course_rad + (1.0 - w) * body_rad - _path_hdg + term
            self._lmpc_heading_state_rad = float(state)
            return state
        # body_minus_slow_slip (2026-11-10 22:55): the course alone is UNSTABLE — the slip's fast part is the yaw lead that damps the loop
        # (β = body − course leads steering by 7–10 frames). Remove only the steady sideslip bias: ψ = body − LP(β, τ), τ ≫ the lead.
        # One filter state for both writers, advanced on Unity time (the two paths may present the same or an older state: dt ≤ 0 → no update;
        # a gap > 2 s = a new run → re-seed).
        beta_rad = body_rad - course_rad
        tau = float(mpc_cfg.get('mpc_heading_slip_filter_tau_s', 3.0) or 3.0)
        # Steady-sideslip model (T-LMPC-HEADING-SLIP-MEMORY-AT-ARC-EXIT, 2026-11-11): the slip's steady part follows the road curvature at
        # once — the bicycle form β_ss = κ·(a − b·v²), constants identified on this player (ten settled arcs, rms 0.22°; sign change at 9 m/s).
        # Only the DEVIATION β − β_ss is low-passed, so a κ step (an arc exit) moves the heading state immediately while the fast part — the
        # loop's yaw lead — keeps today's τ. `none` = legacy: the low-pass of the whole slip (a 3 s memory of a hairpin's +5°).
        steady_rad = 0.0
        if str(mpc_cfg.get('mpc_heading_slip_steady_model', 'none') or 'none') == 'kappa_scheduled':
            kappa_gt = vehicle_state_dict.get('groundTruthPathCurvature', vehicle_state_dict.get('ground_truth_path_curvature'))
            try:
                kappa_gt = float(kappa_gt)
            except (TypeError, ValueError):
                kappa_gt = float('nan')
            if not np.isfinite(kappa_gt):
                kappa_gt = 0.0
            # T-LMPC-SLIP-MODEL-ON-REFERENCE-CURVATURE (2026-11-13): the steady sideslip follows the curvature the car is DRIVING — the road's
            # κ PLUS the planner's path (a lane change is an S of ±0.005 on a straight road). Reading the road alone subtracted 0.000° on every
            # change frame of the 11-12 gate while the body slipped 1.0° ∝ κ_path; through K_ψ/K_e (10.8 m/rad at 14.5 m/s) that was a
            # 0.19 m κ-proportional offset (e/κ 41–54 m per 1/m) and lateral accel p95 1.46–1.68 vs the path's 1.03. `road_gt` = legacy,
            # bit-exact when no path is active (the added term is exactly 0.0).
            if str(mpc_cfg.get('mpc_heading_slip_curvature_source', 'road_gt') or 'road_gt') == 'reference':
                kappa_gt = kappa_gt + _lane_change_path_curvature(getattr(self, '_lane_change_path', None), vehicle_state_dict,
                                                                  _lane_change_station(self, vehicle_state_dict))
            self._lmpc_slip_kappa_ref = float(kappa_gt)
            a_m = float(mpc_cfg.get('mpc_heading_slip_steady_a_m', 1.647) or 0.0)
            b_s2 = float(mpc_cfg.get('mpc_heading_slip_steady_b_s2', 0.02034) or 0.0)
            steady_rad = kappa_gt * (a_m - b_s2 * float(speed) ** 2)
        self._lmpc_slip_steady_rad = float(steady_rad)
        beta_rad = beta_rad - steady_rad
        ts = vehicle_state_dict.get('_lane_feedback_physics_time_s', vehicle_state_dict.get('unityTime', vehicle_state_dict.get('unity_time')))
        try:
            ts = float(ts)
        except (TypeError, ValueError):
            ts = float('nan')
        lp = getattr(self, '_lmpc_slip_lp_rad', None)
        lp_t = getattr(self, '_lmpc_slip_lp_time', None)
        if lp is None or lp_t is None or not np.isfinite(ts) or ts - lp_t > 2.0:
            lp = beta_rad
        else:
            dt = ts - lp_t
            if dt > 0.0:
                a = dt / (tau + dt)
                lp = lp + a * (beta_rad - lp)
        self._lmpc_slip_lp_rad = float(lp)
        if np.isfinite(ts) and (lp_t is None or ts >= lp_t):
            self._lmpc_slip_lp_time = ts
        state = body_rad - w * (float(lp) + float(steady_rad)) - _path_hdg
        self._lmpc_heading_state_rad = float(state)
        return state

    def _camera_lane_estimator(self):
        """Construct the opt-in provider from explicit static map and calibration."""
        route = getattr(self, '_exit_route_runtime', None)
        if route is not None:
            self._camera_lane_layout = route.layout()
            return route.estimator
        estimator = getattr(self, '_camera_lane_estimator_instance', None)
        if estimator is not None:
            return estimator
        from perception.lane_association import LaneMap
        from perception.lane_estimator import CameraLaneEstimator, ImageNoise
        from perception.lane_state import ObserverSettings
        from training.utils.geometry_labels import RoadMarkings
        from av_stack.track_geometry import lane_layout
        path = resolve_track_map_path(self._reference_entry_track_name,
                                      getattr(self, '_lane_feedback_track_yaml_path', None))
        if path is None:
            raise ValueError('Camera lane feedback requires a declared static map')
        cfg = ((self.config.get('perception') or {}).get('lane_feedback') or {})
        if not cfg.get('observer', {}).get('uncertainty_model'):
            raise ValueError('Camera lane feedback requires explicit uncertainty calibration')
        lane_map = LaneMap(RoadMarkings(path))
        layout = lane_layout(lane_map.road.track)
        estimator = CameraLaneEstimator(lane_map, str(path.resolve()), layout.ego_lane,
            ObserverSettings(**cfg['observer']), ImageNoise(**cfg.get('image_noise', {})),
            retain_boundary_identity=bool(cfg.get('retain_boundary_identity', False)),
            enforce_physical_allocations=True, delivery_horizon_s=float(cfg.get('delivery_horizon_s', .2)),
            delivery_lateral_accel_bound_mps2=float(self.trajectory_config.get('lateral_accel_budget_g', .12)) * 9.80665 *
                (1 + float((self.config.get('behavior', {}).get('lane_change') or {}).get('tracking_overhead_ratio', .50))))
        self._camera_lane_layout = layout
        self._camera_lane_estimator_instance = estimator
        self._camera_accepted_camera = None
        return estimator

    def _camera_lane_admit_own_history(self, response, *, after_physics_s, through_physics_s,
                                     include_endpoint=True):
        """Admit only measured native samples in one bounded response interval.

        Current-frame ingestion stays with its existing owner. Catch-up before
        that frame therefore excludes its endpoint; a later refresh may include
        its own endpoint. Neither path can introduce future or duplicate epochs.
        """
        from physics_clock_contract import parse_physics_clock
        from perception.lane_inputs import sensor_from_bridge
        end = parse_physics_clock(response.get('physicsClockJson'), expected_kind='vehicle',
            expected_unity_frame_count=response.get('unityFrameCount'))
        if end.clock is None or not end.clock.pose_clock_supported:
            return 0
        upper = min(through_physics_s, end.clock.physics_time_s)
        estimator = self._camera_lane_estimator()
        cursor = max(after_physics_s, estimator.sensors[-1].time_s if estimator.sensors else after_physics_s)
        rows = []
        for own in response.get('_camera_own_sensor_history', ()):
            if not isinstance(own, dict):
                continue
            clock = parse_physics_clock(own.get('physicsClockJson'), expected_kind='vehicle',
                expected_unity_frame_count=own.get('unityFrameCount'))
            if clock.clock is None or not clock.clock.pose_clock_supported:
                continue
            epoch = clock.clock.physics_time_s
            if (cursor < epoch <= upper and (include_endpoint or epoch < through_physics_s)):
                rows.append((epoch, own))
        from av_stack.response_capture import observe as observe_response
        route=getattr(self,'_exit_route_runtime',None)
        count = 0
        for epoch, own in sorted(rows, key=lambda row:(row[0],row[1]['unityFrameCount'])):
            if epoch <= cursor:
                if epoch==cursor:observe_response(route,own,estimator,epoch,sensor_only=True)
                continue
            # Validate independent inputs before changing the odometer. The
            # actual station is still supplied by the existing localization owner.
            sensor_from_bridge(own, float(self._track_odometer_m), estimator.road_id)
            position = own.get('position')
            if (not isinstance(position, dict) or any(
                    isinstance(position.get(k), bool) or not isinstance(position.get(k), (int, float))
                    or not np.isfinite(position[k]) for k in ('x', 'y', 'z'))):
                raise ValueError('Measured native own position unavailable')
            self._update_track_odometer(own)
            if getattr(self, '_exit_route_runtime', None) is not None:
                added, admitted = estimator.add_raw(own)
            else:
                admitted = sensor_from_bridge(own, float(self._track_odometer_m), estimator.road_id)
                added = estimator.add_sensor(admitted)
            count += int(added)
            observe_response(route,own,estimator,admitted.time_s,sensor_only=True)
            cursor = admitted.time_s
        return count

    def _camera_lane_recover_pre_frame_history(self, raw):
        """Close the previous-frame gap before ingesting the early frame itself."""
        from physics_clock_contract import parse_physics_clock
        receipt = getattr(self, '_camera_early_history_receipt', None)
        self._camera_early_history_receipt = None
        estimator = self._camera_lane_estimator()
        if not estimator.sensors:
            return 0  # preserve the registered initial datum/spawn owner
        current = parse_physics_clock(raw.get('physicsClockJson'), expected_kind='vehicle',
            expected_unity_frame_count=raw.get('unityFrameCount'))
        if current.clock is None or not current.clock.pose_clock_supported:
            return 0
        since = estimator.sensors[-1].time_s
        if current.clock.physics_time_s <= since:
            return 0
        response = None
        if (isinstance(receipt, tuple) and len(receipt) == 4 and receipt[0] is raw and
                type(receipt[1]) in (int, float) and np.isfinite(receipt[1]) and
                0 <= receipt[1] <= since and receipt[2] == raw.get('physicsClockJson') and
                receipt[3] == raw.get('unityFrameCount') and
                isinstance(raw.get('_camera_own_sensor_history'), list)):
            response = raw
        if response is None:
            from av_stack.response_capture import request_options
            response = self.bridge.get_latest_vehicle_state(**request_options(self,since))
        if not isinstance(response, dict):
            return 0
        return self._camera_lane_admit_own_history(response, after_physics_s=since,
            through_physics_s=current.clock.physics_time_s, include_endpoint=False)

    def _camera_lane_ingest(self, raw, *, image=None, pr=None, frame_id=None, metadata=None, reset=False, sensor_only=False):
        """Ingest only independent clocks, own sensors and actual observed pixels."""
        route = getattr(self, '_exit_route_runtime', None)
        if route is not None:
            try:
                return route.ingest(self, raw, image=image, pr=pr, frame_id=frame_id, metadata=metadata, reset=reset, sensor_only=sensor_only)
            except (ValueError, TypeError, KeyError) as error:
                snapshot = dict(schema_version='camera_lane_estimate_v1',requested_source='camera_lane_map_context',effective_source='camera_lane_unavailable',local_candidate_eligible=False,state=None,reason=str(error),image_reason=str(error),qualified_for_control=False,assistance=[],input_physics_time_s=None)
                self._camera_lane_snapshot = snapshot
                return snapshot
        from perception.lane_inputs import sensor_from_bridge, selected_image_clock
        from perception.lane_geometry import LaneEvidence, Calibration
        estimator = self._camera_lane_estimator()
        if reset:
            estimator.reset('explicit_teleport_reset')
            self._camera_accepted_camera = None
            self._camera_last_localization_position = None
        try:
            sample = sensor_from_bridge(raw, float(self._track_odometer_m), estimator.road_id)
            position=raw.get('position')
            if not isinstance(position,dict) or any(not isinstance(position.get(k),(int,float)) or not np.isfinite(position[k]) for k in ('x','z')):
                raise ValueError('Declared map localization sample unavailable')
            planar=np.array([position['x'],position['z']],dtype=float)
            previous=getattr(self,'_camera_last_localization_position',None)
            if previous is not None:
                body=float(estimator.observer._x[1]) if estimator.observer._x is not None else estimator.map.heading_curvature(sample.station_plan_m)[0]
                delta_forward=float(np.dot(planar-previous,[np.sin(body),np.cos(body)]))
                if abs(delta_forward)>1e-5:
                    self._camera_own_forward_sign=1. if delta_forward>0 else -1.
            self._camera_last_localization_position=planar
            estimator.add_sensor(sample)
            self._camera_latest_sensor = sample
            if image is not None:
                clock = selected_image_clock(frame_id, metadata)
                points = []
                for side in ('left', 'right'):
                    value = (pr or {}).get('fit_points_' + side)
                    array = np.asarray(value if value is not None else [], dtype=float)
                    if not array.size:
                        array = np.empty((0, 2))
                    if array.ndim != 2 or array.shape[1] != 2:
                        raise ValueError('Malformed raw observed paint points')
                    points.append(array[(array[:, 1] >= .60 * image.shape[0]) &
                                        (array[:, 1] <= .75 * image.shape[0])])
                evidence = LaneEvidence(points[0][:, 1], points[0][:, 0], points[1][:, 0],
                    clock.physics_time_s, int(frame_id), points[1][:, 1])
                calibration = Calibration(image.shape[1], image.shape[0],
                    float(raw.get('cameraHorizontalFOV', raw.get('camera_horizontal_fov'))),
                    float(raw.get('cameraFieldOfView', raw.get('camera_field_of_view'))))
                if estimator.observe(evidence, calibration):
                    self._camera_accepted_camera = camera_source(frame_id, metadata)
            snapshot = estimator.snapshot(sample.time_s)
        except (ValueError, TypeError, KeyError) as error:
            snapshot = dict(schema_version='camera_lane_estimate_v1', requested_source='camera_lane_map_context',
                effective_source='camera_lane_unavailable', local_candidate_eligible=False, state=None,
                reason=str(error), image_reason=str(error), qualified_for_control=False,
                assistance=[], input_physics_time_s=None)
        self._camera_lane_snapshot = snapshot
        return snapshot

    def _camera_lane_station(self):
        if getattr(self, '_exit_route_runtime', None) is not None:
            return float(self._camera_lane_snapshot['mean'][0])
        return float(self._track_odometer_m)

    def _camera_lane_control_view(self, raw):
        from av_stack.lane_feedback import control_view
        estimator = self._camera_lane_estimator()
        view, model = control_view(raw, self._camera_lane_snapshot, estimator.map,
            self._camera_lane_station(), self._camera_latest_sensor.gravity_up_body,
            estimator.spawn_lane, getattr(self, '_lane_target_index', None),
            self._camera_lane_layout.lane_change_permitted,
            forward_sign=float(getattr(self,'_camera_own_forward_sign',1.)))
        self._lane_model = model
        # This camera-only view is already the planner's current input.
        # Finalize its source marker before any purpose/source fingerprint;
        # command tracing must describe the same source later in the cycle.
        self._camera_lane_snapshot['privileged_lateral_feedback_used'] = False
        return view

    def _camera_lane_reference(self, vehicle_state_dict):
        from av_stack.lane_feedback import model_from_snapshot
        estimator = self._camera_lane_estimator()
        model = model_from_snapshot(self._camera_lane_snapshot, estimator.map, estimator.spawn_lane,
            getattr(self, '_lane_target_index', None), self._camera_lane_layout.lane_change_permitted)
        self._lane_model = model
        path_offset = _lane_change_path_offset(getattr(self, '_lane_change_path', None), vehicle_state_dict,
                                               _lane_change_station(self, vehicle_state_dict))
        target_offset = model.center_offset(model.target_lane_index) if path_offset is None else path_offset
        self._lane_reference_source_used = ('camera_lane_map_context' if path_offset is None
                                             else 'camera_lane_map_context_change_path')
        self._lane_reference_offset_used = float(target_offset)
        self._lane_reference_cross_track_used = float(model.road_frame_lateral_offset_m - target_offset)
        return self._lane_reference_cross_track_used

    def _camera_lane_apply_reference(self, traj, vehicle_state_dict):
        """PP/NMPC, the QP and live Stanley partners share the same path frame."""
        from av_stack.lane_feedback import path_point
        estimator = self._camera_lane_estimator()
        state = self._camera_lane_snapshot['state']
        model = self._lane_model
        reference = traj.get('reference_point')
        if reference is None:
            raise ValueError('Camera feedback requires a planned reference')
        point = path_point(estimator.map, self._camera_lane_station(), float(traj['reference_lookahead']),
            model.center_offset(model.target_lane_index), state['body_heading_world_right_rad'],
            state['road_offset_right_m'], getattr(self, '_lane_change_path', None),
            _lane_change_station(self, vehicle_state_dict))
        # Preserve all controller gains/curvature ownership; replace only pose/path
        # coordinates that the PP fallback and heading consumers actually use.
        reference.update({k: point[k] for k in ('x', 'y', 'heading')})
        reference.update(method='camera_lane_map_context', lane_feedback_source='camera_lane_map_context',
                         lane_feedback_frame_id=state['observation_frame_id'],
                         lane_feedback_input_physics_time_s=state['time_s'])

    def _camera_lane_gating(self, pr, gated):
        """Metric estimate quality owns feedback confidence and stale behavior."""
        state = self._camera_lane_snapshot['state']
        confidence = float(np.clip((.30 - state['clearance_uncertainty_3sigma_m']) / .05, 0., 1.))
        stale = self._camera_lane_snapshot.get('image_reason') not in ('image_updated', 'image_initialized_course_uncertain', 'pose_updated_paint_identity_unresolved')
        return (dict(pr, confidence=confidence), dict(gated, using_stale_data=stale,
                stale_data_reason='camera_observation_not_refreshed' if stale else None))

    def _camera_lane_trace_context(self, writer, raw, processed_camera=None):
        snapshot = dict(getattr(self, '_camera_lane_snapshot', {}) or {})
        model = getattr(self, '_lane_model', None)
        snapshot['target_lane_index'] = int(model.target_lane_index) if model is not None else None
        route = getattr(self, '_exit_route_runtime', None)
        if route is not None:
            snapshot['route'] = route.command_context()
            from av_stack.response_prediction import ResponseCoordinationRuntime
            if isinstance(route.coordination_runtime,ResponseCoordinationRuntime):
                activation=getattr(route.coordination_runtime,'activation_experiment',None)
                if activation is not None:
                    now=snapshot.get('input_physics_time_s')
                    if type(now) in (int,float) and activation.value['start_time_s']<=now<=activation.value['end_time_s']:
                        from av_stack.activation_experiment import RAW_FIELDS
                        from copy import deepcopy
                        # Independent original native inputs, outside the model's
                        # role proof. Keep the complete registered window: a
                        # second writer can see an already-applied same epoch.
                        snapshot['activation_native_input']={k:deepcopy(raw.get(k)) for k in RAW_FIELDS}
                snapshot['indication_request']=route.coordination_runtime.indication_request(self,raw)
        path = getattr(self, '_lane_change_path', None)
        response=getattr(route,'coordination_runtime',None) if route is not None else None
        native=getattr(response,'native_qualification',None)
        if native is not None:snapshot.update(native.command_context(path))
        return_experiment=getattr(response,'return_experiment',None)
        if return_experiment is not None:
            # Public source evidence only. Preserve the exact distance path
            # seen by both writers, including both phases of an actual return.
            snapshot['executed_lane_change_path']=path.to_dict() if path is not None else None
            snapshot['return_experiment_sha256']=return_experiment.sha256
            snapshot['purpose_cancellation_request_id']=getattr(
                getattr(self,'_lane_change_decision',None),'cancellation_request_id','')
        planner_origin = getattr(getattr(self, '_lane_change_planner', None), 'origin_lane', -1)
        snapshot['origin_lane_index'] = (int(planner_origin) if planner_origin >= 0 else int(path.from_lane)) if path is not None else None
        snapshot['path_from_lane_index'] = int(path.from_lane) if path is not None else None
        snapshot['reference_source'] = getattr(self, '_lane_reference_source_used', 'camera_lane_unavailable')
        snapshot['reference_cross_track_m'] = getattr(self, '_lane_reference_cross_track_used', None)
        snapshot['reference_offset_m'] = getattr(self, '_lane_reference_offset_used', None)
        snapshot['lmpc_heading_state_rad'] = getattr(self, '_lmpc_heading_state_rad', None)
        snapshot['lmpc_heading_lead_rad'] = getattr(self, '_lmpc_lead_term_rad', None)
        context = source_context(writer, raw,
            getattr(self, '_camera_accepted_camera', None) or processed_camera,
            feedback_source=snapshot['reference_source'])
        for key in ('reference_cross_track_m', 'reference_offset_m', 'lmpc_heading_state_rad', 'lmpc_heading_lead_rad'):
            value = snapshot.get(key)
            snapshot[key] = float(value) if isinstance(value, (int, float)) and np.isfinite(value) else None
        snapshot['privileged_lateral_feedback_used'] = False
        snapshot['map_localization_assistance'] = True
        snapshot['forward_reverse_sign'] = float(getattr(self, '_camera_own_forward_sign', 1.))
        snapshot['raw_world_velocity_ignored'] = True
        snapshot['camera_delivery_policy'] = 'conditional_new_frame_prefetch' if bool(self.bridge.require_new_camera_prefetch_frames) and bool((self.config.get('stack') or {}).get('camera_prefetch',False)) else 'synchronous_latest'
        snapshot['forward_reverse_sign_source'] = 'localized position delta projected on estimated body; raw world velocity excluded'
        snapshot['simulated_own_sensor_assistance'] = True
        snapshot['traffic_assistance'] = ('gt_lane_table' if raw.get('gtLaneLeaderGapM') else 'forward_radar_or_unavailable')
        snapshot['slot_contract'] = 'legacy signal names carry camera/map projections; raw truth retained only for grader/localization/protection'
        context['feedback'] = snapshot
        if processed_camera is not None:
            context['processed_camera'] = processed_camera
        return context

    def _camera_lane_ready(self):
        route = getattr(self, '_exit_route_runtime', None)
        if route is not None:return route.ready(self)
        snapshot = self._camera_lane_snapshot
        if not snapshot.get('local_candidate_eligible'):
            return False
        if getattr(self, '_camera_rolling_start_done', False):
            return True
        estimator = self._camera_lane_estimator()
        speed = max(float(self._camera_latest_sensor.speed_3d_mps),
                    float(getattr(self, '_track_ego_initial_speed_mps', 0.) or 0.))
        state = snapshot['state']
        history = estimator._history(estimator.observer._motion.time_s, state['time_s'])
        motion = estimator._at(state['time_s'])[0]
        if state['time_s'] > estimator.observer._motion.time_s:
            history += (motion,)
        _, covariance, _ = estimator.observer.association_moments(state['time_s'], motion_history=history)
        gradient = np.array([0., 1., -1 / max(speed, .5)])
        sigma = max(float(np.sqrt(max(0., gradient @ covariance @ gradient))),
                    estimator.observer.settings.course_uncertainty_floor_rad,
                    estimator.observer.settings.course_lateral_velocity_uncertainty_floor_mps / max(speed, .5))
        heading = 3 * speed * (max(.25, estimator.observer._lead.T(speed)) + state['measurement_age_s']) * sigma
        snapshot['rolling_start_heading_bound_3sigma_m'] = heading
        return bool(heading <= .10)

    def _camera_lane_stop_deadline(self, raw):
        from physics_clock_contract import parse_physics_clock
        clock = parse_physics_clock(raw.get('physicsClockJson'), expected_kind='vehicle',
                                    expected_unity_frame_count=raw.get('unityFrameCount'))
        deadline = clock.clock.physics_time_s if clock.clock is not None and clock.clock.pose_clock_supported else 0.
        self._camera_lane_snapshot['feedback_deadline_physics_s'] = deadline
        return deadline

    def _camera_lane_hold(self, image, timestamp, raw, pr, gated, perc_out, fv,
                          frame_id, metadata, topdown, input_timing):
        """Explicit unavailable/priming stop; no truth-steering invocation."""
        speed = float(raw.get('speed', 0.) or 0.)
        self._lane_reference_source_used = 'camera_lane_unavailable'
        self._lane_reference_cross_track_used = self._lane_reference_offset_used = float('nan')
        self._camera_lane_snapshot['controller_ready'] = False
        self._camera_lane_snapshot['effective_source'] = 'camera_lane_unavailable'
        self._last_sent_throttle = 0.
        self._last_sent_brake = 1. if speed <= .05 else .5
        self._last_full_frame_context = {'regime': 0}
        self._interframe_count_since_camera = 0
        cmd = dict(steering=float(getattr(self, 'last_steering_command', 0.) or 0.) if speed > .05 else 0.,
                   throttle=0., brake=self._last_sent_brake, regime=0,
                   lateral_error=0., heading_error=0., total_error=0.)
        processed = camera_source(frame_id, metadata)
        cmd['_feedback_deadline_physics_s'] = self._camera_lane_stop_deadline(raw)
        cmd['_command_trace_context'] = self._camera_lane_trace_context('camera', raw, processed)
        traj = dict(trajectory=None, reference_point=None, reference_lookahead=float(gated['reference_lookahead']),
                    trajectory_source_active='camera_lane_unavailable')
        latency = self._pf_send_control(cmd, traj, gated, input_timing=input_timing)
        self._pf_record(image, timestamp, raw, perc_out, traj, cmd, gated, {}, fv,
                        frame_id, metadata, topdown, latency_ctx=latency)
        self._pf_update_frame_state(fv, gated, pr, cmd, timestamp, vehicle_state_dict=raw, traj=traj)
        self._camera_was_holding = True


    def _lane_reference_source(self) -> str:
        cfg = (self.config or {}).get('trajectory', {}) if isinstance(self.config, dict) else {}
        return str((cfg or {}).get('lane_reference_source', 'unity_selected') or 'unity_selected')

    def _command_target_lane_index(self, writer: str = 'camera') -> int:
        """The target lane a command to Unity carries (−1 = not set: Unity keeps the lane it last applied).

        T-LANE-CHANGE-COMMIT-TRANSPORT (2026-11-18): the bridge holds ONE latest command and BOTH steering writers overwrite it. The
        inter-frame writer sent no target lane, so a commit reached Unity only when its poll sampled the camera writer's command first:
        0.07–0.22 s late with the display asleep, 0.15–0.82 s awake (20 L3 runs). `behavior.lane_change.target_lane_command_writers:
        camera_only` = that legacy transport (kill-switch, config/exp_ab_target_lane_command_camera_only.yaml).
        """
        if writer != 'camera':
            cfg_b = (self.config or {}).get('behavior', {}) if isinstance(self.config, dict) else {}
            if str(((cfg_b or {}).get('lane_change', {}) or {}).get('target_lane_command_writers', 'all') or 'all') == 'camera_only':
                return -1
        model = getattr(self, '_lane_model', None)
        if model is not None:
            return int(model.target_lane_index)
        if _camera_lane_mode(self):
            # Intent exists before perception is ready; this is static spawn or
            # previously committed planner intent, never a fabricated pose.
            target = getattr(self, '_lane_target_index', None)
            return int(self._camera_lane_estimator().spawn_lane if target is None else target)
        return -1

    def _lane_reference_cross_track(self, vehicle_state_dict: dict):
        """The at-car lateral reference BOTH LMPC writers steer to, +right (T-CAP-MULTILANE-HIGHWAY Phase 2, 2026-11-11).

        `lane_reference_source: lane_model` — the orchestrator's `LaneModel` (av_stack/lane_model.py) built from this frame's GT state:
        road-frame offset − centre offset of the TARGET lane (= the ego lane until the behaviour layer, Phase 3, writes it). Equals Unity's
        `groundTruthSelectedLaneCrossTrackRoadFrameAtCar` to the float while target == selected (lint `lane_reference_identity`), and is the
        one place a lane change will move the reference. `unity_selected` — Unity's field (legacy kill-switch). Returns None when neither is
        available; records what was used for the frame (`control/lane_reference_source`, `control/lane_reference_cross_track_m`).
        """
        if _camera_lane_mode(self):
            return self._camera_lane_reference(vehicle_state_dict)
        from av_stack.lane_model import LaneModel
        unity_val = vehicle_state_dict.get('groundTruthSelectedLaneCrossTrackRoadFrameAtCar')
        if unity_val is None:
            unity_val = vehicle_state_dict.get('ground_truth_selected_lane_cross_track_road_frame_at_car')
        cfg_t = (self.config or {}).get('trajectory', {}) if isinstance(self.config, dict) else {}
        mode = str((cfg_t or {}).get('lane_reference_source', 'unity_selected') or 'unity_selected')
        target = getattr(self, '_lane_target_index', None)          # Phase 3 writes this; None = ego lane
        # The model is built in BOTH modes (it records control/target_lane_index = the ego lane and activates the LaneCompliance layer);
        # only `lane_model` STEERS to it. `unity_selected` keeps Unity's field as the reference (legacy, bit-exact).
        model = LaneModel.from_vehicle_state(vehicle_state_dict, target_lane_index=target)
        self._lane_model = model
        if model is not None and mode == 'lane_model':
            # Phase 3: while a lane-change path is ACTIVE the reference is the path's offset y(t), not the target lane's centre
            # (`lane_change_profile`); once the path has finished y(t) == the target centre and the plain lane model takes over.
            _y_path = _lane_change_path_offset(getattr(self, '_lane_change_path', None), vehicle_state_dict, _lane_change_station(self, vehicle_state_dict))
            if _y_path is not None:
                val = float(model.road_frame_lateral_offset_m) - _y_path
                self._lane_reference_source_used = 'lane_change_profile'
                self._lane_reference_offset_used = _y_path
            else:
                val = float(model.target_cross_track_m)
                self._lane_reference_source_used = 'lane_model'
                self._lane_reference_offset_used = float(model.center_offset(model.target_lane_index))
        elif unity_val is not None:
            val = float(unity_val)
            self._lane_reference_source_used = 'unity_selected'
            self._lane_reference_offset_used = float('nan')
        else:
            self._lane_reference_source_used = ''
            self._lane_reference_cross_track_used = float('nan')
            self._lane_reference_offset_used = float('nan')
            return None
        self._lane_reference_cross_track_used = val
        return val

    def _interframe_camera_state(self, early_state, since):
        """Consume the current poll's exact advancing history or fetch normally."""
        receipt = getattr(self, '_camera_early_history_receipt', None)
        self._camera_early_history_receipt = None
        if (isinstance(early_state, dict) and isinstance(receipt, tuple) and len(receipt) == 4
                and receipt[0] is early_state and type(receipt[1]) in (float, int)
                and np.isfinite(receipt[1]) and 0 <= receipt[1] == since
                and receipt[2] == early_state.get('physicsClockJson')
                and type(receipt[3]) is int and receipt[3] == early_state.get('unityFrameCount')
                and isinstance(early_state.get('_camera_own_sensor_history'), list)):
            from physics_clock_contract import parse_physics_clock
            clock = parse_physics_clock(receipt[2], expected_kind='vehicle',
                                        expected_unity_frame_count=receipt[3]).clock
            if clock and clock.pose_clock_supported and clock.physics_time_s > since:
                return early_state
        from av_stack.response_capture import request_options
        return self.bridge.get_latest_vehicle_state(**request_options(self, since))

    def _run_interframe_update(self, *, early_state=None) -> None:
        """Run lightweight MPC with fresh sensors and the last camera's longitudinal controls."""
        import math as _math

        t0 = time.time()
        cfg = self._interframe_cfg
        ctx = self._last_full_frame_context

        # Guard: max inter-frame updates per camera cycle
        if self._interframe_count_since_camera >= cfg.max_interframe_updates:
            return

        # Guard: regime gate (MPC only)
        _ctx_regime = ctx.get('regime', 0)
        if cfg.regime_gate == "mpc_only" and _ctx_regime == 0:
            return

        # Fetch fresh vehicle state (no camera needed)
        try:
            if _camera_lane_mode(self):
                estimator = self._camera_lane_estimator()
                since = estimator.sensors[-1].time_s if estimator.sensors else 0.
                vehicle_state_dict = self._interframe_camera_state(early_state, since)
            else:
                vehicle_state_dict = self.bridge.get_latest_vehicle_state()
        except Exception as _exc:
            logger.debug("Interframe: vehicle state fetch failed: %s", _exc)
            return
        if vehicle_state_dict is None:
            logger.debug("Interframe: vehicle state is None")
            return

        # A camera command already used this exact body. A second command
        # before the next physics step can replace the original lane-change
        # request without a single new observation. Leave its deadline intact.
        camera_frame = ctx.get('camera_vehicle_frame')
        camera_clock = ctx.get('camera_vehicle_clock')
        if (type(camera_frame) is int and type(camera_clock) is str and camera_clock
                and vehicle_state_dict.get('unityFrameCount') == camera_frame
                and vehicle_state_dict.get('physicsClockJson') == camera_clock):
            return

        # Stale guard: same Unity frame → skip
        vs_time = float(vehicle_state_dict.get('unityTime', 0.0))
        if self._last_interframe_vehicle_state is not None:
            prev_time = float(self._last_interframe_vehicle_state.get('unityTime', 0.0))
            if abs(vs_time - prev_time) < 1e-6:
                return

        raw_vehicle_state = vehicle_state_dict
        if _camera_lane_mode(self):
            history_count = 0
            try:
                from physics_clock_contract import parse_physics_clock
                current = parse_physics_clock(raw_vehicle_state.get('physicsClockJson'), expected_kind='vehicle',
                    expected_unity_frame_count=raw_vehicle_state.get('unityFrameCount'))
                if current.clock is not None and current.clock.pose_clock_supported:
                    history_count = self._camera_lane_admit_own_history(raw_vehicle_state,
                        after_physics_s=since, through_physics_s=current.clock.physics_time_s, include_endpoint=False)
            except Exception as error:
                logger.debug('Interframe camera own history unavailable: %s', error)
            self._update_track_odometer(raw_vehicle_state)
            snapshot = self._camera_lane_ingest(raw_vehicle_state)
            snapshot['pre_frame_own_history_samples_admitted'] = history_count
            if not snapshot.get('local_candidate_eligible'):
                self._lane_reference_source_used = 'camera_lane_unavailable'
                self._lane_reference_cross_track_used = self._lane_reference_offset_used = float('nan')
                self._last_sent_throttle = 0.
                self._last_sent_brake = .5
                self.bridge.set_control_command(
                    steering=float(getattr(self, 'last_steering_command', 0.) or 0.), throttle=0., brake=.5,
                    target_lane_index=self._command_target_lane_index(writer='interframe'),
                    feedback_deadline_physics_s=self._camera_lane_stop_deadline(raw_vehicle_state),
                    trace_context=self._camera_lane_trace_context('interframe', raw_vehicle_state))
                return
            self._camera_lane_snapshot['controller_ready'] = True
            vehicle_state_dict = self._camera_lane_control_view(raw_vehicle_state)

        # Extract the selected shared reference (legacy GT only outside camera mode).
        source_code = ctx.get('gt_cross_track_source_code', '')
        gt_raw = self._lane_reference_cross_track(vehicle_state_dict)   # same reference as the camera writer (Phase 2)
        if gt_raw is None and not _camera_lane_mode(self):
            gt_raw = vehicle_state_dict.get('groundTruthLaneCenterXAtCar')
        heading_deg = float(vehicle_state_dict.get('headingDeltaDeg', 0.0))
        speed = float(vehicle_state_dict.get('speed', 0.0))

        if gt_raw is None:
            return

        # Convert to MPC convention
        if source_code == 'road_frame_at_car' or 'RoadFrame' in str(
            vehicle_state_dict.get('groundTruthSelectedLaneCrossTrackRoadFrameAtCar', '')
        ):
            e_lat = float(gt_raw)
        else:
            e_lat = -float(gt_raw)
        e_heading = self._lmpc_heading_error_rad(vehicle_state_dict, speed)   # course when configured; heading_deg (body) is the legacy value

        # Discontinuity guards
        if self._last_interframe_vehicle_state is not None:
            prev_e_lat = self._last_interframe_vehicle_state.get('_e_lat', 0.0)
            prev_speed = float(self._last_interframe_vehicle_state.get('speed', 0.0))
            if abs(e_lat - prev_e_lat) > cfg.max_e_lat_jump_m:
                self._last_interframe_vehicle_state = None
                return
            if abs(speed - prev_speed) > cfg.max_speed_change_mps:
                return

        # Compute dt from wall clock
        now = time.time()
        dt = now - self._last_interframe_wall_time if self._last_interframe_wall_time > 0 else self.frame_interval
        dt = max(cfg.min_interframe_dt_s, min(dt, cfg.max_interframe_dt_s))

        # IMU yaw rate: negate Unity convention (negative Y = left turn)
        _imu_yaw_rate = -float(vehicle_state_dict.get('angularVelocity', {}).get('y', 0.0))

        if _camera_lane_mode(self):
            # Refresh the live partner on this input epoch; never blend a fresh
            # camera estimate with the previous camera cycle's Stanley command.
            body = math.radians(float(vehicle_state_dict['headingDeltaDeg']))
            body -= _lane_change_path_heading_rad(getattr(self, '_lane_change_path', None), vehicle_state_dict,
                                                  _lane_change_station(self, vehicle_state_dict))
            reference = dict(gt_cross_track_m=e_lat, gt_cross_track_source_code='road_frame_at_car',
                gt_heading_error_rad=body, curvature=float(ctx.get('curvature_signed', 0.) or 0.),
                curvature_horizon_signed=self._map_curvature_preview_horizon_signed,
                curvature_horizon_distances=self._map_curvature_preview_horizon_distances)
            state = dict(speed=speed, max_steer_angle_deg_at_speed=vehicle_state_dict.get('maxSteerAtSpeedDeg'))
            partner, _ = self.controller._stanley_command(state, reference, {})
            self.controller._blend_partner_source = 'stanley_law'
            self.controller._blend_partner_last = float(partner)

        # Call lightweight MPC (no Smith predictor, no perception)
        result = self.controller.compute_interframe_steering(
            e_lat=e_lat,
            e_heading=e_heading,
            speed=speed,
            curvature=float(ctx.get('curvature_signed', 0.0) or 0.0) + _lane_change_path_curvature(getattr(self, '_lane_change_path', None), vehicle_state_dict, _lane_change_station(self, vehicle_state_dict)),
            dt=dt,
            grade_rad=ctx.get('grade_rad', 0.0),
            imu_yaw_rate=_imu_yaw_rate,
        )

        if result is not None and result.get('steering') is not None:
            steering = float(result['steering'])
            # Send to Unity (fire-and-forget)
            context = source_context('interframe', raw_vehicle_state,
                getattr(self, '_last_control_trace_camera', None),
                feedback_source=getattr(self, '_lane_reference_source_used', '') or 'unknown')
            deadline_args = {}
            if _camera_lane_mode(self):
                context = self._camera_lane_trace_context('interframe', raw_vehicle_state)
                deadline_args['feedback_deadline_physics_s'] = self._camera_lane_snapshot['feedback_deadline_physics_s']
            self.bridge.set_control_command(
                steering=steering,
                throttle=self._last_sent_throttle,
                brake=self._last_sent_brake,
                target_lane_index=self._command_target_lane_index(writer='interframe'),
                trace_context=context, **deadline_args,
            )
            # Commit steering state so next MPC call uses this as warm-start
            self.controller.update_last_steering_norm(steering)
            self._interframe_count_since_camera += 1
            self._interframe_total_count += 1
            self._interframe_last_e_lat = e_lat
            self._interframe_last_e_heading = e_heading
            self._interframe_dt_actual = dt
            self._interframe_last_steering_sent = steering

        # Stash vehicle state for next inter-frame call
        self._last_interframe_vehicle_state = dict(vehicle_state_dict)
        self._last_interframe_vehicle_state['_e_lat'] = e_lat
        self._last_interframe_wall_time = now

    # ------------------------------------------------------------------
    # _pf_* sub-methods — extracted from _process_frame
    # ------------------------------------------------------------------

    def _pf_validate_frame(self, timestamp: float, vehicle_state_dict: dict) -> Optional[dict]:
        """Validate incoming frame, detect duplicates and teleports. Returns fv dict or None."""
        process_start = time.time()
        unity_frame_count = vehicle_state_dict.get(
            "unityFrameCount", vehicle_state_dict.get("unity_frame_count")
        )
        if unity_frame_count is not None:
            if self.last_processed_unity_frame_count == unity_frame_count:
                if self.frame_count % 30 == 0:
                    logger.debug(
                        f"[Frame {self.frame_count}] Skipping duplicate Unity frame "
                        f"(unity_frame_count={unity_frame_count})."
                    )
                return
            self.last_processed_unity_frame_count = unity_frame_count
        # Track timestamp for perception frozen detection
        # CRITICAL: Save previous timestamp BEFORE updating (we need it for comparisons)
        prev_timestamp = self.last_timestamp if hasattr(self, 'last_timestamp') else None
        # Update last_timestamp at the END of processing (after all timestamp comparisons)

        # Compute control dt from timestamps (fallback to target FPS)
        raw_dt = None
        if prev_timestamp is not None:
            raw_dt = float(timestamp) - float(prev_timestamp)
        default_control_dt = 1.0 / float(getattr(self, "target_fps", 30.0))
        if raw_dt is not None and 0.0 < raw_dt < 0.5:
            control_dt = raw_dt
        else:
            control_dt = default_control_dt
        if self.frame_count % 120 == 0:
            logger.debug(
                f"[Frame {self.frame_count}] Longitudinal dt={control_dt:.4f}s "
                f"(raw_dt={raw_dt if raw_dt is not None else 'N/A'})"
            )

        # Teleport/jump guard: detect sudden vehicle position discontinuities
        current_position = self._extract_position(vehicle_state_dict)
        current_speed = float(vehicle_state_dict.get("speed", 0.0) or 0.0)
        current_unity_time = vehicle_state_dict.get(
            "unityTime",
            vehicle_state_dict.get("unity_time", float("nan")),
        )
        try:
            current_unity_time = float(current_unity_time)
        except (TypeError, ValueError):
            current_unity_time = float("nan")
        unity_dt = float("nan")
        if (
            self.last_vehicle_unity_time is not None
            and isinstance(current_unity_time, (int, float))
            and math.isfinite(float(current_unity_time))
        ):
            candidate_unity_dt = float(current_unity_time) - float(self.last_vehicle_unity_time)
            if 0.0 < candidate_unity_dt < 1.0:
                unity_dt = candidate_unity_dt
        teleport_distance_threshold = self.safety_config.get('teleport_distance_threshold', 2.0)
        teleport_eval = _classify_teleport_discontinuity(
            self.last_vehicle_position,
            current_position,
            base_distance_threshold_m=float(teleport_distance_threshold),
            speed_mps=current_speed,
            control_dt_s=float(control_dt),
            unity_dt_s=float(unity_dt) if math.isfinite(unity_dt) else 0.0,
            skipped_unity_frames=int(vehicle_state_dict.get('sync_packet_skipped_unity_frames', 0) or 0),
            fallback_active=bool(vehicle_state_dict.get('sync_packet_fallback_active', False)),
            payload_selected_fresh=vehicle_state_dict.get('sync_packet_payload_selected_fresh'),
            payload_selected_age_ms=vehicle_state_dict.get('sync_packet_payload_selected_age_ms'),
            expected_motion_ratio_threshold=float(
                self.safety_config.get('teleport_expected_motion_ratio_threshold', 1.8)
            ),
            expected_motion_margin_m=float(
                self.safety_config.get('teleport_expected_motion_margin_m', 0.75)
            ),
            hard_override_distance_m=float(
                self.safety_config.get('teleport_hard_override_distance_m', 8.0)
            ),
            hard_override_ratio_threshold=float(
                self.safety_config.get('teleport_hard_override_ratio_threshold', 4.0)
            ),
            continuity_skip_frames_threshold=int(
                self.safety_config.get('teleport_continuity_skip_frames_threshold', 3)
            ),
            continuity_warn_age_ms=float(
                self.safety_config.get(
                    'teleport_continuity_warn_age_ms',
                    getattr(self, '_sync_packet_payload_warn_age_ms', 125.0),
                )
            ),
        )
        teleport_detected = bool(teleport_eval["teleport_detected"])
        teleport_distance = float(teleport_eval["observed_distance_m"])
        teleport_expected_motion_m = float(teleport_eval["expected_motion_m"])
        teleport_motion_ratio = float(teleport_eval["motion_ratio"])
        teleport_guard_suppressed = bool(teleport_eval["guard_suppressed"])
        teleport_continuity_suspect = bool(teleport_eval["continuity_suspect"])
        teleport_guard_reason_code = str(
            teleport_eval.get("reason_code") or TELEPORT_GUARD_REASON_NONE
        )
        teleport_dynamic_threshold_m = float(teleport_eval["dynamic_threshold_m"])
        teleport_hard_override_threshold_m = float(
            teleport_eval["hard_override_threshold_m"]
        )
        teleport_effective_dt_s = float(teleport_eval["effective_dt_s"])
        teleport_unity_dt_s = float(teleport_eval["unity_dt_s"])
        if teleport_detected:
            dt = None
            if self.last_vehicle_timestamp is not None:
                dt = timestamp - self.last_vehicle_timestamp
            self.teleport_guard_frames_remaining = int(
                self.safety_config.get('teleport_guard_frames', 1)
            )
            self.last_teleport_distance = teleport_distance
            self.last_teleport_dt = dt
            self.controller.reset()
            if hasattr(self.trajectory_planner, 'last_smoothed_ref_point'):
                self.trajectory_planner.last_smoothed_ref_point = None
            if hasattr(self.trajectory_planner, 'smoothed_bias_history'):
                self.trajectory_planner.smoothed_bias_history = []
            if hasattr(self.trajectory_planner, 'last_timestamp'):
                self.trajectory_planner.last_timestamp = None
            self.post_jump_cooldown_frames = int(
                self.safety_config.get('post_jump_cooldown_frames', 30)
            )
            self.post_jump_reason_code = POST_JUMP_REASON_TELEPORT_GUARD
            logger.warning(
                f"[Frame {self.frame_count}] [TELEPORT GUARD] Position jump detected "
                f"({teleport_distance:.2f}m, dt={dt if dt is not None else 'N/A'}s). "
                "Resetting controllers and skipping emergency stop for this frame."
            )
        elif teleport_guard_suppressed and self.frame_count % 30 == 0:
            logger.info(
                f"[Frame {self.frame_count}] [TELEPORT GUARD] Suppressed continuity-backed jump "
                f"({teleport_distance:.2f}m, expected={teleport_expected_motion_m:.2f}m, "
                f"ratio={teleport_motion_ratio if math.isfinite(teleport_motion_ratio) else float('nan'):.2f}, "
                f"skipped={int(vehicle_state_dict.get('sync_packet_skipped_unity_frames', 0) or 0)})."
            )
        teleport_guard_active = self.teleport_guard_frames_remaining > 0
        if self.post_jump_cooldown_frames <= 0 and not teleport_detected:
            self.post_jump_reason_code = POST_JUMP_REASON_NONE

        # Grade EMA smoothing (Step 3)
        raw_grade = float(vehicle_state_dict.get('roadGrade',
                          vehicle_state_dict.get('road_grade', 0.0)))
        alpha = self._grade_ema_alpha
        self._smoothed_grade = alpha * raw_grade + (1.0 - alpha) * self._smoothed_grade

        # T-ACC-DT-HARDCODE: expose the measured frame period to the ACC stage,
        # which runs later in the frame without access to this dict.
        self._last_control_dt = float(control_dt)
        return {
            'process_start': process_start,
            'unity_frame_count': unity_frame_count,
            'prev_timestamp': prev_timestamp,
            'control_dt': control_dt,
            'current_position': current_position,
            'teleport_detected': teleport_detected,
            'teleport_jump_m': float(teleport_distance),
            'teleport_expected_motion_m': float(teleport_expected_motion_m),
            'teleport_motion_ratio': float(teleport_motion_ratio),
            'teleport_guard_suppressed': teleport_guard_suppressed,
            'teleport_continuity_suspect': teleport_continuity_suspect,
            'teleport_guard_reason_code': teleport_guard_reason_code,
            'teleport_dynamic_threshold_m': float(teleport_dynamic_threshold_m),
            'teleport_hard_override_threshold_m': float(
                teleport_hard_override_threshold_m
            ),
            'teleport_effective_dt_s': float(teleport_effective_dt_s),
            'teleport_unity_dt_s': float(teleport_unity_dt_s),
            'teleport_guard_active': teleport_guard_active,
            'smoothed_grade': self._smoothed_grade,
        }

    def _pf_run_perception(self, image: np.ndarray, vehicle_state_dict: dict, fv: dict) -> dict:
        """Run lane detection and debug visualization. Returns pr dict."""
        # 1. Perception: Detect lanes
        # detect() now returns: (lane_coeffs, confidence, detection_method, num_lanes_detected)
        perception_start = time.time()
        perception_result = self.perception.detect(image)
        perception_duration = time.time() - perception_start
        if len(perception_result) == 4:
            lane_coeffs, confidence, detection_method, num_lanes_detected = perception_result
        else:
            # Fallback for old format (2 values)
            lane_coeffs, confidence = perception_result
            num_lanes_detected = sum(1 for c in lane_coeffs if c is not None)
            # Determine detection method (check if CV fallback was used)
            detection_method = "ml"  # Default
            if hasattr(self.perception, 'last_detection_method'):
                detection_method = self.perception.last_detection_method
            elif not hasattr(self.perception, 'model_trained') or not self.perception.model_trained:
                detection_method = "cv"  # Likely using CV fallback
        
        # DEBUG: Save visualization frames periodically to diagnose road edge detection
        frame_count = getattr(self, '_frame_count', 0)
        self._frame_count = frame_count + 1
        enable_debug_vis = (frame_count % 30 == 0)  # Every 30 frames (1 second at 30fps)
        
        # Check if we should create debug visualization
        # Try both direct cv_detector access and through inference
        should_debug = enable_debug_vis and detection_method == "cv"
        cv_detector = None
        if hasattr(self.perception, 'cv_detector'):
            cv_detector = self.perception.cv_detector
        elif hasattr(self.perception, 'detector') and hasattr(self.perception.detector, 'cv_detector'):
            cv_detector = self.perception.detector.cv_detector
        
        # DEBUG: Log why debug visualization might not run
        if enable_debug_vis:
            logger.info(f"[DEBUG VIS] Frame {frame_count}: enable_debug_vis={enable_debug_vis}, "
                       f"detection_method={detection_method}, has_cv_detector={cv_detector is not None}, "
                       f"should_debug={should_debug}")
        
        # Store fit_points from debug_info (if available)
        fit_points_left = None
        fit_points_right = None
        
        if should_debug and cv_detector is not None:
            try:
                logger.info(f"[DEBUG VIS] Creating debug visualization for frame {frame_count}")
                # Re-detect with debug info
                # detect() returns (lane_coeffs, debug_info) when return_debug=True
                result = cv_detector.detect(image, return_debug=True)
                logger.info(f"[DEBUG VIS] detect() returned type: {type(result)}, length: {len(result) if hasattr(result, '__len__') else 'N/A'}")
                if isinstance(result, tuple) and len(result) == 2:
                    cv_lanes, debug_info = result
                    logger.info(f"[DEBUG VIS] Unpacked: cv_lanes type={type(cv_lanes)}, debug_info type={type(debug_info)}")
                    # Extract fit_points from debug_info
                    if isinstance(debug_info, dict) and 'fit_points' in debug_info:
                        fit_points = debug_info['fit_points']
                        if isinstance(fit_points, dict):
                            fit_points_left = fit_points.get('left')
                            fit_points_right = fit_points.get('right')
                else:
                    # Fallback if return format is different
                    logger.warning(f"[DEBUG VIS] Unexpected return format: {type(result)}")
                    cv_lanes = result if isinstance(result, list) else [None, None]
                    debug_info = {}
            except Exception as e:
                logger.error(f"[DEBUG VIS] Error getting debug info: {e}")
                debug_info = {}
                fit_points_left = None
                fit_points_right = None
        else:
            # Even if not creating debug vis, try to get fit_points for recording
            # Only do this if CV detector is available and we're using CV method
            if detection_method == "cv" and cv_detector is not None:
                try:
                    result = cv_detector.detect(image, return_debug=True)
                    if isinstance(result, tuple) and len(result) == 2:
                        _, debug_info = result
                        if isinstance(debug_info, dict) and 'fit_points' in debug_info:
                            fit_points = debug_info['fit_points']
                            if isinstance(fit_points, dict):
                                fit_points_left = fit_points.get('left')
                                fit_points_right = fit_points.get('right')
                except Exception as e:
                    logger.debug(f"Failed to get fit_points: {e}")
                
                # Create visualization
                try:
                    vis_image = cv_detector.visualize_detection(
                        image, cv_lanes, debug_info=debug_info
                    )
                    
                    # Save to debug directory
                    debug_dir = Path('tmp/debug_visualizations')
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    save_path = debug_dir / f'frame_{frame_count:06d}.png'
                    
                    # DEBUG: Also save intermediate images to diagnose detection
                    logger.info(f"[DEBUG VIS] debug_info keys: {list(debug_info.keys()) if debug_info else 'empty'}")
                    if debug_info:
                        # Save masked edges (what HoughLinesP sees)
                        logger.info(f"[DEBUG VIS] Checking masked_edges: {'masked_edges' in debug_info}, "
                                   f"value is None: {debug_info.get('masked_edges') is None if 'masked_edges' in debug_info else 'key missing'}")
                        if 'masked_edges' in debug_info and debug_info['masked_edges'] is not None:
                            edges_path = debug_dir / f'frame_{frame_count:06d}_edges.png'
                            cv2.imwrite(str(edges_path), debug_info['masked_edges'])
                        
                        # Save yellow mask (yellow lane detection - primary for yellow lanes)
                        if 'yellow_mask' in debug_info and debug_info['yellow_mask'] is not None:
                            yellow_path = debug_dir / f'frame_{frame_count:06d}_yellow_mask.png'
                            cv2.imwrite(str(yellow_path), debug_info['yellow_mask'])
                        
                        # Save combined (edges + color)
                        if 'combined' in debug_info and debug_info['combined'] is not None:
                            combined_path = debug_dir / f'frame_{frame_count:06d}_combined.png'
                            cv2.imwrite(str(combined_path), debug_info['combined'])
                        
                        # Log detection stats
                        num_lines = debug_info.get('num_lines_detected', 0)
                        left_count = debug_info.get('left_lines_count', 0)
                        right_count = debug_info.get('right_lines_count', 0)
                        skipped_short = debug_info.get('skipped_short', 0)
                        skipped_center = debug_info.get('skipped_center', 0)
                        validation_failures = debug_info.get('validation_failures', {})
                        
                        logger.info(f"[DEBUG VIS] Frame {frame_count}: {num_lines} lines detected by HoughLinesP")
                        logger.info(f"[DEBUG VIS] Frame {frame_count}: Left={left_count}, Right={right_count}, "
                                   f"Skipped: short={skipped_short}, center={skipped_center}")
                        if validation_failures:
                            logger.info(f"[DEBUG VIS] Frame {frame_count}: Validation failures: {validation_failures}")
                    
                    cv2.imwrite(str(save_path), cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
                    
                    # Also create histogram of line x-positions to check for bimodal peaks
                    if debug_info and 'all_lines' in debug_info and debug_info['all_lines'] is not None:
                        line_centers = []
                        for line in debug_info['all_lines']:
                            x1, y1, x2, y2 = line[0]
                            line_center_x = (x1 + x2) / 2
                            line_centers.append(line_center_x)
                        
                        if line_centers:
                            import matplotlib
                            matplotlib.use('Agg')  # Non-interactive backend
                            import matplotlib.pyplot as plt
                            
                            plt.figure(figsize=(10, 6))
                            plt.hist(line_centers, bins=50, edgecolor='black')
                            plt.axvline(image.shape[1] // 2, color='r', linestyle='--', label='Image Center')
                            plt.xlabel('Line Center X Position (pixels)')
                            plt.ylabel('Frequency')
                            plt.title(f'Detected Line Positions (Frame {frame_count})')
                            plt.legend()
                            plt.grid(True, alpha=0.3)
                            
                            hist_path = debug_dir / f'line_histogram_{frame_count:06d}.png'
                            plt.savefig(hist_path, dpi=100, bbox_inches='tight')
                            plt.close()
                            
                            logger.info(f"Saved debug visualization: {save_path}, histogram: {hist_path}")
                except Exception as e:
                    logger.warning(f"Failed to create debug visualization: {e}")

        segmentation_mask_png = None
        if detection_method == "segmentation":
            seg_debug = getattr(self.perception, "last_segmentation_debug", None)
            if isinstance(seg_debug, dict):
                if fit_points_left is None:
                    fit_points_left = seg_debug.get("fit_points_left")
                if fit_points_right is None:
                    fit_points_right = seg_debug.get("fit_points_right")
                if self.record_segmentation_mask:
                    mask = seg_debug.get("mask")
                    if mask is not None:
                        try:
                            mask_uint8 = np.asarray(mask, dtype=np.uint8)
                            success, encoded = cv2.imencode(".png", mask_uint8)
                            if success:
                                segmentation_mask_png = encoded.tobytes()
                                if not getattr(self, "_segmentation_mask_logged", False):
                                    logger.info(
                                        "[SEGMENTATION MASK] Encoded mask bytes=%d shape=%s dtype=%s",
                                        len(segmentation_mask_png),
                                        getattr(mask_uint8, "shape", None),
                                        getattr(mask_uint8, "dtype", None),
                                    )
                                    self._segmentation_mask_logged = True
                        except Exception as e:
                            logger.debug(f"Failed to encode segmentation mask: {e}")
                    if not getattr(self, "_segmentation_mask_logged", False):
                        logger.info(
                            "[SEGMENTATION MASK] record=%s has_mask=%s shape=%s dtype=%s",
                            self.record_segmentation_mask,
                            mask is not None,
                            getattr(mask, "shape", None),
                            getattr(mask, "dtype", None),
                        )
                        self._segmentation_mask_logged = True
        
        return {
            'lane_coeffs': lane_coeffs,
            'confidence': confidence,
            'detection_method': detection_method,
            'num_lanes_detected': num_lanes_detected,
            'fit_points_left': fit_points_left,
            'fit_points_right': fit_points_right,
            'perception_duration': perception_duration,
            'segmentation_mask_png': segmentation_mask_png,
        }

    def _pf_compute_lane_geometry(self, pr: dict, vehicle_state_dict: dict, fv: dict, *, odometer_already_updated=False) -> dict:
        """Compute lane geometry: lookahead, curvature, speed limits. Returns geo dict."""
        lane_coeffs = pr['lane_coeffs']
        confidence = pr['confidence']
        current_speed = vehicle_state_dict.get('speed', 0.0)
        # Update dead-reckoning odometer before any curvature lookups this frame.
        if not odometer_already_updated:
            self._update_track_odometer(vehicle_state_dict)

        # Build map-based curvature preview horizon for MPC feedforward.
        # Sample signed curvature at 1m intervals ahead from the current position.
        _horizon_max_m = 50.0  # enough for NMPC speed-adaptive horizon at low speed
        _horizon_step_m = 1.0
        _n_horizon = int(_horizon_max_m / _horizon_step_m)
        _horizon_distances = [
            self._track_odometer_m + (i + 1) * _horizon_step_m
            for i in range(_n_horizon)
        ]
        self._map_curvature_preview_horizon_signed = (
            self._map_curvature_horizon_signed(_horizon_distances)
        )
        self._map_curvature_preview_horizon_distances = [
            (i + 1) * _horizon_step_m for i in range(_n_horizon)
        ]

        gt_curv_raw = vehicle_state_dict.get('groundTruthPathCurvature')
        if gt_curv_raw is None:
            gt_curv_raw = vehicle_state_dict.get('ground_truth_path_curvature')
        map_curvature_signed = self._map_curvature_at_distance(self._track_odometer_m)
        gt_curvature_signed = (
            float(gt_curv_raw)
            if isinstance(gt_curv_raw, (int, float)) and math.isfinite(float(gt_curv_raw))
            else None
        )
        if gt_curvature_signed is not None and abs(gt_curvature_signed) > 1e-9:
            # Unity is sending real ground-truth curvature — use it directly.
            current_path_curvature = float(gt_curvature_signed)
        else:
            # Unity is not sending ground-truth curvature. Fall back to map-based
            # curvature at current odometer.
            current_path_curvature = float(map_curvature_signed)
        self._track_map_curvature = float(map_curvature_signed)

        base_reference_lookahead = float(
            self.trajectory_config.get('reference_lookahead', 8.0)
        )
        entry_preview = self._compute_reference_entry_preview(
            vehicle_state_dict=vehicle_state_dict,
            lane_coeffs=lane_coeffs,
            base_lookahead_m=base_reference_lookahead,
            path_curvature=float(current_path_curvature),
            current_speed_mps=float(current_speed),
        )
        preview_curvature_abs = float(
            entry_preview.get('preview_curvature_abs', abs(current_path_curvature))
        )
        lane_context_curvature_abs = float(
            entry_preview.get('path_curvature_abs', abs(current_path_curvature))
        )
        map_curvature_abs = self._abs_curvature_or_none(map_curvature_signed)
        gt_curvature_abs = self._abs_curvature_or_none(gt_curvature_signed)
        map_health_ok, track_match_ok, map_lookup_success_rate, map_teleport_skip_count, map_odometer_jump_rate = (
            self._map_health_snapshot()
        )
        curvature_primary_abs, curvature_primary_source, curvature_selection_reason = (
            self._select_primary_curvature(
                map_abs=map_curvature_abs,
                gt_abs=gt_curvature_abs,
                lane_context_abs=lane_context_curvature_abs,
                map_health_ok=map_health_ok,
            )
        )
        curvature_source_divergence_abs = abs(
            float(curvature_primary_abs) - float(lane_context_curvature_abs)
        )
        # Operational divergence means map authority is lost while map curvature is available.
        curvature_source_diverged = _curvature_map_authority_lost(
            map_curvature_abs, str(curvature_primary_source)
        )
        curvature_contract = CurvatureContract(
            primary_abs=float(curvature_primary_abs),
            primary_source=str(curvature_primary_source),
            map_abs=map_curvature_abs,
            gt_abs=gt_curvature_abs,
            lane_context_abs=float(lane_context_curvature_abs),
            preview_abs=float(preview_curvature_abs),
            map_health_ok=bool(map_health_ok),
            track_match_ok=bool(track_match_ok),
            diverged=bool(curvature_source_diverged),
            map_authority_lost=bool(curvature_source_diverged),
            divergence_abs=float(curvature_source_divergence_abs),
            selection_reason=str(curvature_selection_reason),
        )
        path_curvature_for_phase = float(curvature_contract.primary_abs)
        preview_entry_source = str(entry_preview.get('source', 'map_free'))
        distance_to_curve_start_m = entry_preview.get('distance_to_curve_start_m')
        time_to_curve_s = entry_preview.get('time_to_curve_s')
        preview_confidence = entry_preview.get('confidence')
        preview_curvature_prev = float(self._last_curve_phase_preview_curvature_abs)
        curvature_rise_abs = max(0.0, float(preview_curvature_abs) - preview_curvature_prev)
        self._last_curve_phase_preview_curvature_abs = float(preview_curvature_abs)

        curve_phase_diag = compute_curve_phase_scheduler(
            preview_curvature_abs=float(preview_curvature_abs),
            path_curvature_abs=abs(float(path_curvature_for_phase)),
            curvature_rise_abs=float(curvature_rise_abs),
            distance_to_curve_start_m=(
                float(distance_to_curve_start_m)
                if isinstance(distance_to_curve_start_m, (int, float))
                and math.isfinite(float(distance_to_curve_start_m))
                else None
            ),
            time_to_curve_s=(
                float(time_to_curve_s)
                if isinstance(time_to_curve_s, (int, float))
                and math.isfinite(float(time_to_curve_s))
                else None
            ),
            preview_confidence=(
                float(preview_confidence)
                if isinstance(preview_confidence, (int, float))
                and math.isfinite(float(preview_confidence))
                else None
            ),
            previous_phase=float(self._curve_phase_scheduler_state.get("curve_phase", 0.0) or 0.0),
            previous_state=str(self._curve_phase_scheduler_state.get("curve_phase_state", "STRAIGHT") or "STRAIGHT"),
            previous_entry_frames=int(self._curve_phase_scheduler_state.get("curve_phase_entry_frames", 0) or 0),
            previous_rearm_hold_frames=int(
                self._curve_phase_scheduler_state.get("curve_phase_rearm_hold_frames", 0) or 0
            ),
            config=self.trajectory_config,
        )
        curve_intent = float(curve_phase_diag.get("curve_phase", 0.0) or 0.0)
        curve_intent_raw = float(curve_phase_diag.get("curve_phase_raw", curve_intent) or curve_intent)
        curve_intent_state = str(curve_phase_diag.get("curve_phase_state", "STRAIGHT") or "STRAIGHT")
        curve_intent_term_preview = float(curve_phase_diag.get("curve_phase_term_preview", 0.0) or 0.0)
        curve_intent_term_path = float(curve_phase_diag.get("curve_phase_term_path", 0.0) or 0.0)
        curve_intent_term_rise = float(curve_phase_diag.get("curve_phase_term_rise", 0.0) or 0.0)
        # P2 fix: prevent startup curvature transients from latching _curve_phase_scheduler_state.
        # The controller has its own startup lockout (curve_intent_startup_ignore_frames), but it
        # reads curve_intent_state from reference_point every frame. If _curve_phase_scheduler_state
        # already holds "COMMIT" from a transient spike, the scheduler is fed previous_state="COMMIT"
        # on every subsequent frame, reinstating the latch after the controller's lockout expires.
        # Solution: keep _curve_phase_scheduler_state at STRAIGHT during the startup window so the
        # scheduler's own feedback memory never latches from initialization transients.
        _startup_ignore_n = int(
            self.control_config.get("lateral", {}).get("curve_intent_startup_ignore_frames", 0)
        )
        if self.frame_count <= _startup_ignore_n:
            curve_intent = 0.0
            curve_intent_raw = 0.0
            curve_intent_state = "STRAIGHT"
            curve_phase_diag = {
                **curve_phase_diag,
                "curve_phase": 0.0,
                "curve_phase_raw": 0.0,
                "curve_local_phase": 0.0,
                "curve_local_phase_raw": 0.0,
                "curve_phase_state": "STRAIGHT",
                "curve_local_state": "STRAIGHT",
                "curve_local_gate_weight": 0.0,
                "curve_local_arm_ready": False,
                "curve_local_time_ready": False,
                "curve_local_in_curve_now": False,
                "curve_local_commit_ready": False,
                "curve_local_commit_driver": "none",
                "curve_local_arm_phase_raw": 0.0,
                "curve_local_sustain_phase_raw": 0.0,
                "curve_local_path_sustain_active": False,
                "curve_local_distance_ready": False,
                "curve_local_reentry_ready": False,
                "curve_activation_blocker_mode": "startup_ignore",
                "curve_local_arm_phase_deficit": 0.0,
                "curve_local_arm_effect_score": 0.0,
                "curve_local_arm_effect_heading_term": 0.0,
                "curve_local_arm_effect_lateral_shift_term": 0.0,
                "curve_local_arm_effect_time_support_term": 0.0,
            }
        self._curve_phase_scheduler_state = {
            "curve_phase": float(curve_phase_diag.get("curve_phase", 0.0) or 0.0),
            "curve_phase_state": str(curve_phase_diag.get("curve_phase_state", "STRAIGHT") or "STRAIGHT"),
            "curve_phase_entry_frames": int(curve_phase_diag.get("curve_phase_entry_frames", 0) or 0),
            "curve_phase_rearm_hold_frames": int(
                curve_phase_diag.get("curve_phase_rearm_hold_frames", 0) or 0
            ),
        }

        # Lookahead profile lookup (pre-computed Ld from track geometry)
        _lookahead_profile_ld = None
        if (
            self._lookahead_profiler_enabled
            and self._lookahead_profiler is not None
            and self._lookahead_profile is not None
        ):
            _lookahead_profile_ld = self._lookahead_profiler.lookup_lookahead(
                self._lookahead_profile, self._track_odometer_m
            )

        reference_lookahead_result = compute_reference_lookahead(
            base_lookahead=float(base_reference_lookahead),
            current_speed=float(current_speed),
            path_curvature=float(current_path_curvature),
            config=self.trajectory_config,
            path_curvature_preview=preview_curvature_abs,
            distance_to_curve_start_m=(
                float(distance_to_curve_start_m)
                if isinstance(distance_to_curve_start_m, (int, float))
                else None
            ),
            previous_lookahead=self._last_reference_lookahead,
            anticipation_score=float(self._curve_anticipation_score_filtered),
            anticipation_active=bool(self._curve_anticipation_active),
            curve_scheduler_mode=self._curve_scheduler_mode,
            curve_phase=float(curve_phase_diag.get("curve_local_phase", curve_phase_diag.get("curve_phase", 0.0)) or 0.0),
            curve_local_state=str(
                curve_phase_diag.get("curve_local_state", curve_phase_diag.get("curve_phase_state", "STRAIGHT"))
                or "STRAIGHT"
            ),
            current_curve_progress_ratio=(
                float(entry_preview.get("current_curve_progress_ratio"))
                if isinstance(entry_preview.get("current_curve_progress_ratio"), (int, float))
                and math.isfinite(float(entry_preview.get("current_curve_progress_ratio")))
                else None
            ),
            curve_local_entry_severity=float(
                curve_phase_diag.get("curve_local_entry_severity", 0.0) or 0.0
            ),
            curve_local_arm_effect_score=float(
                curve_phase_diag.get("curve_local_arm_effect_score", 0.0) or 0.0
            ),
            local_gate_weight=float(curve_phase_diag.get("curve_local_gate_weight", 0.0) or 0.0),
            curvature_horizon_signed=self._map_curvature_preview_horizon_signed,
            curvature_horizon_distances=self._map_curvature_preview_horizon_distances,
            lookahead_profile_ld=_lookahead_profile_ld,
            return_diagnostics=True,
        )
        if isinstance(reference_lookahead_result, dict):
            reference_lookahead_diag = reference_lookahead_result
            reference_lookahead = float(reference_lookahead_result.get("lookahead", base_reference_lookahead))
        else:
            reference_lookahead_diag = {
                "lookahead": float(reference_lookahead_result),
                "lookahead_target": float(reference_lookahead_result),
                "lookahead_after_slew": float(reference_lookahead_result),
                "curve_scheduler_mode": str(self._curve_scheduler_mode),
                "curve_phase": float(curve_phase_diag.get("curve_phase", 0.0) or 0.0),
                "reference_lookahead_owner_mode": str(self._curve_scheduler_mode),
                "reference_lookahead_entry_weight_source": "unknown",
                "reference_lookahead_fallback_active": False,
            }
            reference_lookahead = float(reference_lookahead_result)
        self._last_reference_lookahead_diag = dict(reference_lookahead_diag)
        self._last_reference_lookahead = float(reference_lookahead)
        
        # Extract camera_8m_screen_y early so we can use it for lane evaluation
        camera_8m_screen_y = vehicle_state_dict.get('camera8mScreenY')
        if camera_8m_screen_y is None:
            camera_8m_screen_y = vehicle_state_dict.get('camera_8m_screen_y', -1.0)
        camera_lookahead_screen_y = vehicle_state_dict.get('cameraLookaheadScreenY')
        if camera_lookahead_screen_y is None:
            camera_lookahead_screen_y = vehicle_state_dict.get('camera_lookahead_screen_y', -1.0)
        ground_truth_lookahead_distance = vehicle_state_dict.get('groundTruthLookaheadDistance')
        if ground_truth_lookahead_distance is None:
            ground_truth_lookahead_distance = vehicle_state_dict.get('ground_truth_lookahead_distance', 8.0)

        speed_limit = vehicle_state_dict.get('speedLimit')
        if speed_limit is None:
            speed_limit = vehicle_state_dict.get('speed_limit', 0.0)
        speed_limit_preview = vehicle_state_dict.get('speedLimitPreview')
        if speed_limit_preview is None:
            speed_limit_preview = vehicle_state_dict.get('speed_limit_preview', 0.0)
        speed_limit_preview_distance = vehicle_state_dict.get('speedLimitPreviewDistance')
        if speed_limit_preview_distance is None:
            speed_limit_preview_distance = vehicle_state_dict.get(
                'speed_limit_preview_distance',
                self.trajectory_config.get('speed_limit_preview_distance', 0.0),
            )
        speed_limit_preview_min_distance = vehicle_state_dict.get(
            'speedLimitPreviewMinDistance',
            vehicle_state_dict.get('speed_limit_preview_min_distance', 0.0),
        )
        speed_limit_preview_mid = vehicle_state_dict.get(
            'speedLimitPreviewMid',
            vehicle_state_dict.get('speed_limit_preview_mid', 0.0),
        )
        speed_limit_preview_mid_distance = vehicle_state_dict.get(
            'speedLimitPreviewMidDistance',
            vehicle_state_dict.get('speed_limit_preview_mid_distance', 0.0),
        )
        speed_limit_preview_mid_min_distance = vehicle_state_dict.get(
            'speedLimitPreviewMidMinDistance',
            vehicle_state_dict.get('speed_limit_preview_mid_min_distance', 0.0),
        )
        speed_limit_preview_long = vehicle_state_dict.get(
            'speedLimitPreviewLong',
            vehicle_state_dict.get('speed_limit_preview_long', 0.0),
        )
        speed_limit_preview_long_distance = vehicle_state_dict.get(
            'speedLimitPreviewLongDistance',
            vehicle_state_dict.get('speed_limit_preview_long_distance', 0.0),
        )
        speed_limit_preview_long_min_distance = vehicle_state_dict.get(
            'speedLimitPreviewLongMinDistance',
            vehicle_state_dict.get('speed_limit_preview_long_min_distance', 0.0),
        )
        camera_lookahead_screen_y = vehicle_state_dict.get('cameraLookaheadScreenY')
        if camera_lookahead_screen_y is None:
            camera_lookahead_screen_y = vehicle_state_dict.get('camera_lookahead_screen_y', -1.0)
        ground_truth_lookahead_distance = vehicle_state_dict.get('groundTruthLookaheadDistance')
        if ground_truth_lookahead_distance is None:
            ground_truth_lookahead_distance = vehicle_state_dict.get('ground_truth_lookahead_distance', 8.0)
        camera_lookahead_screen_y = vehicle_state_dict.get('cameraLookaheadScreenY')
        if camera_lookahead_screen_y is None:
            camera_lookahead_screen_y = vehicle_state_dict.get('camera_lookahead_screen_y', -1.0)
        ground_truth_lookahead_distance = vehicle_state_dict.get('groundTruthLookaheadDistance')
        if ground_truth_lookahead_distance is None:
            ground_truth_lookahead_distance = vehicle_state_dict.get('ground_truth_lookahead_distance', 8.0)
        camera_lookahead_screen_y = vehicle_state_dict.get('cameraLookaheadScreenY')
        if camera_lookahead_screen_y is None:
            camera_lookahead_screen_y = vehicle_state_dict.get('camera_lookahead_screen_y', -1.0)
        camera_lookahead_screen_y = vehicle_state_dict.get('cameraLookaheadScreenY')
        if camera_lookahead_screen_y is None:
            camera_lookahead_screen_y = vehicle_state_dict.get('camera_lookahead_screen_y', -1.0)
        ground_truth_lookahead_distance = vehicle_state_dict.get('groundTruthLookaheadDistance')
        if ground_truth_lookahead_distance is None:
            ground_truth_lookahead_distance = vehicle_state_dict.get('ground_truth_lookahead_distance', 8.0)
        camera_lookahead_screen_y = vehicle_state_dict.get('cameraLookaheadScreenY')
        if camera_lookahead_screen_y is None:
            camera_lookahead_screen_y = vehicle_state_dict.get('camera_lookahead_screen_y', -1.0)
        lookahead_distance_from_unity = vehicle_state_dict.get('groundTruthLookaheadDistance')
        if lookahead_distance_from_unity is None:
            lookahead_distance_from_unity = vehicle_state_dict.get('ground_truth_lookahead_distance')
        gt_lookahead_distance = None
        if isinstance(lookahead_distance_from_unity, (int, float)) and lookahead_distance_from_unity > 0:
            gt_lookahead_distance = float(lookahead_distance_from_unity)

        dynamic_horizon_diag = compute_dynamic_effective_horizon(
            base_horizon_m=float(reference_lookahead),
            current_speed_mps=float(current_speed),
            path_curvature=float(current_path_curvature),  # Unity's GT κ when it sends a non-zero one, else the map (see ~5560) — NOT map-only (comment corrected 2026-11-13)
            confidence=float(confidence) if isinstance(confidence, (int, float)) else None,
            config=self.trajectory_config,
        )
        
        # DEBUG: Log what we extracted (first few frames only)
        if self.frame_count < 3:
            logger.info(f"[COORD DEBUG] Frame {self.frame_count}: Extracted camera_8m_screen_y={camera_8m_screen_y} "
                       f"(from dict keys: {list(vehicle_state_dict.keys())[:10]}...)")

        # Get image dimensions for gating
        try:
            planner_for_geo = self.trajectory_planner.planner if hasattr(self.trajectory_planner, 'planner') else self.trajectory_planner
            image_height_geo = planner_for_geo.image_height if hasattr(planner_for_geo, 'image_height') else 480.0
            image_width_geo = planner_for_geo.image_width if hasattr(planner_for_geo, 'image_width') else 640.0
        except Exception:
            image_height_geo = 480.0
            image_width_geo = 640.0

        # The camera's own geometry for the lookahead row (perception.lookahead_row_source: camera_model, T-PERC-LANE-WIDTH-ON-GRADE).
        _cam_pitch_up = camera_pitch_up_rad(vehicle_state_dict.get('rotation'))
        try:
            _cam_grade = float(vehicle_state_dict.get('roadGrade', vehicle_state_dict.get('road_grade', 0.0)) or 0.0)
            _cam_fov = float(vehicle_state_dict.get('cameraFieldOfView', vehicle_state_dict.get('camera_field_of_view', 0.0)) or 0.0)
            _cam_mount = float(vehicle_state_dict.get('cameraPosY', vehicle_state_dict.get('camera_pos_y', 0.0)) or 0.0)
        except (TypeError, ValueError):
            _cam_grade, _cam_fov, _cam_mount = 0.0, 0.0, 0.0

        return {
            'camera_vertical_fov_deg': _cam_fov,
            'camera_mount_height_m': _cam_mount,
            'camera_pitch_rel_road_rad': (_cam_pitch_up - math.atan(_cam_grade)) if _cam_pitch_up is not None else 0.0,
            'current_speed': current_speed,
            'current_path_curvature': current_path_curvature,
            'current_path_curvature_map_signed': float(map_curvature_signed),
            'base_reference_lookahead': base_reference_lookahead,
            'reference_lookahead': reference_lookahead,
            'reference_lookahead_diag': reference_lookahead_diag,
            'dynamic_horizon_diag': dynamic_horizon_diag,
            'camera_8m_screen_y': camera_8m_screen_y,
            'camera_lookahead_screen_y': camera_lookahead_screen_y,
            'gt_lookahead_distance': gt_lookahead_distance,
            'speed_limit': speed_limit,
            'speed_limit_preview': speed_limit_preview,
            'speed_limit_preview_distance': speed_limit_preview_distance,
            'speed_limit_preview_min_distance': speed_limit_preview_min_distance,
            'speed_limit_preview_mid': speed_limit_preview_mid,
            'speed_limit_preview_mid_distance': speed_limit_preview_mid_distance,
            'speed_limit_preview_mid_min_distance': speed_limit_preview_mid_min_distance,
            'speed_limit_preview_long': speed_limit_preview_long,
            'speed_limit_preview_long_distance': speed_limit_preview_long_distance,
            'speed_limit_preview_long_min_distance': speed_limit_preview_long_min_distance,
            'preview_curvature_abs': preview_curvature_abs,
            'preview_curvature_signed': float(
                entry_preview.get('preview_curvature_signed', current_path_curvature)
            ),
            'preview_entry_source': preview_entry_source,
            'distance_to_curve_start_m': distance_to_curve_start_m,
            'time_to_curve_s': time_to_curve_s,
            'current_curve_progress_ratio': entry_preview.get('current_curve_progress_ratio'),
            'curvature_horizon_signed': self._map_curvature_preview_horizon_signed,
            'curvature_horizon_distances': self._map_curvature_preview_horizon_distances,
            'curve_phase_diag': curve_phase_diag,
            'curve_intent': curve_intent,
            'curve_intent_raw': curve_intent_raw,
            'curve_intent_state': curve_intent_state,
            'curve_intent_term_preview': curve_intent_term_preview,
            'curve_intent_term_path': curve_intent_term_path,
            'curve_intent_term_rise': curve_intent_term_rise,
            'curvature_rise_abs': curvature_rise_abs,
            'curvature_primary_abs': float(curvature_contract.primary_abs),
            'curvature_primary_source': str(curvature_contract.primary_source),
            'curvature_map_abs': (
                float(curvature_contract.map_abs)
                if curvature_contract.map_abs is not None
                else 0.0
            ),
            'curvature_gt_abs': (
                float(curvature_contract.gt_abs)
                if curvature_contract.gt_abs is not None
                else 0.0
            ),
            'curvature_lane_context_abs': (
                float(curvature_contract.lane_context_abs)
                if curvature_contract.lane_context_abs is not None
                else 0.0
            ),
            'curvature_preview_abs': (
                float(curvature_contract.preview_abs)
                if curvature_contract.preview_abs is not None
                else 0.0
            ),
            'curvature_source_diverged': bool(curvature_contract.diverged),
            'curvature_map_authority_lost': bool(curvature_contract.map_authority_lost),
            'curvature_source_divergence_abs': float(curvature_contract.divergence_abs),
            'curvature_selection_reason': str(curvature_contract.selection_reason),
            'map_health_ok': bool(curvature_contract.map_health_ok),
            'track_match_ok': bool(curvature_contract.track_match_ok),
            'map_segment_lookup_success_rate': float(map_lookup_success_rate),
            'map_teleport_skip_count': int(map_teleport_skip_count),
            'map_odometer_jump_rate': float(map_odometer_jump_rate),
            'image_height': image_height_geo,
            'image_width': image_width_geo,
        }

    def _camera_model_lookahead_row(self, geo: dict, distance_m, image_height) -> Optional[float]:
        """perception.lookahead_row_source: camera_model -> the row of the road point `distance_m` ahead from the camera's own geometry
        (perception/lookahead_row.py); unity_reported (legacy) -> None, and the caller keeps Unity's row or its fallback."""
        cfg = self.config.get("perception", {}) if isinstance(getattr(self, "config", None), dict) else {}
        if str(cfg.get("lookahead_row_source", "unity_reported")) != "camera_model":
            return None
        h = float(geo.get('camera_mount_height_m', 0.0) or 0.0) + float(cfg.get("vehicle_ride_height_m", 0.797))
        return lookahead_row_px(distance_m, image_height, geo.get('camera_vertical_fov_deg', 0.0), h,
                                geo.get('camera_pitch_rel_road_rad', 0.0) or 0.0)

    def _pf_apply_lane_gating(self, pr: dict, geo: dict, vehicle_state_dict: dict, fv: dict, timestamp: float) -> dict:
        """Apply lane position gating/validation. Returns gated dict."""
        lane_coeffs = pr['lane_coeffs']
        confidence = pr['confidence']
        detection_method = pr['detection_method']
        num_lanes_detected = pr['num_lanes_detected']
        fit_points_left = pr['fit_points_left']
        fit_points_right = pr['fit_points_right']
        current_speed = geo['current_speed']
        current_path_curvature = geo['current_path_curvature']
        reference_lookahead = geo['reference_lookahead']
        camera_8m_screen_y = geo['camera_8m_screen_y']
        camera_lookahead_screen_y = geo['camera_lookahead_screen_y']
        gt_lookahead_distance = geo['gt_lookahead_distance']
        preview_curvature_abs = geo['preview_curvature_abs']
        prev_timestamp = fv['prev_timestamp']

        # Initialize diagnostic tracking variables (available for all code paths)
        left_lane_line_x = None
        right_lane_line_x = None
        using_stale_data = False
        stale_data_reason = None
        left_jump_magnitude = None
        right_jump_magnitude = None
        jump_threshold_used = None
        # NEW: Diagnostic fields for perception instability (initialized to None, set only when instability detected)
        actual_detected_left_lane_x = None
        actual_detected_right_lane_x = None
        reject_reason = None
        clamp_events = []
        instability_width_change = None
        instability_center_shift = None

        # DEBUG: Log lane_coeffs format for debugging
        if self.frame_count == 0:
            logger.debug(f"[Frame {self.frame_count}] [DEBUG] lane_coeffs type={type(lane_coeffs)}, len={len(lane_coeffs) if hasattr(lane_coeffs, '__len__') else 'N/A'}")
            if hasattr(lane_coeffs, '__len__') and len(lane_coeffs) > 0:
                logger.debug(f"[Frame {self.frame_count}] [DEBUG] lane_coeffs[0] type={type(lane_coeffs[0])}, value={lane_coeffs[0] if lane_coeffs[0] is not None else 'None'}")
            if hasattr(lane_coeffs, '__len__') and len(lane_coeffs) > 1:
                logger.debug(f"[Frame {self.frame_count}] [DEBUG] lane_coeffs[1] type={type(lane_coeffs[1])}, value={lane_coeffs[1] if lane_coeffs[1] is not None else 'None'}")
            logger.debug(f"[Frame {self.frame_count}] [DEBUG] Condition check: len >= 2: {len(lane_coeffs) >= 2 if hasattr(lane_coeffs, '__len__') else False}, [0] not None: {lane_coeffs[0] is not None if hasattr(lane_coeffs, '__len__') and len(lane_coeffs) > 0 else False}, [1] not None: {lane_coeffs[1] is not None if hasattr(lane_coeffs, '__len__') and len(lane_coeffs) > 1 else False}")

        if len(lane_coeffs) >= 2 and lane_coeffs[0] is not None and lane_coeffs[1] is not None:
            try:
                # Get trajectory planner's conversion parameters
                planner = self.trajectory_planner.planner if hasattr(self.trajectory_planner, 'planner') else self.trajectory_planner
                image_height = planner.image_height if hasattr(planner, 'image_height') else 480.0
                image_width = planner.image_width if hasattr(planner, 'image_width') else 640.0
                pixel_to_meter_y = planner.pixel_to_meter_y if hasattr(planner, 'pixel_to_meter_y') else 0.02
                
                # Ensure pixel_to_meter_y is a numeric value (not a Mock in tests)
                if not isinstance(pixel_to_meter_y, (int, float)):
                    pixel_to_meter_y = 0.02
                
                # CRITICAL FIX: Use actual 8m position from Unity FIRST (most accurate)
                # Unity's WorldToScreenPoint tells us exactly where 8m appears in the image
                # This is more accurate than estimating from camera model
                # Use the already-extracted camera_8m_screen_y (extracted earlier at line 432)
                # DEBUG: Log what we're checking
                logger.debug(f"[COORD DEBUG] Checking camera_8m_screen_y: value={camera_8m_screen_y}, type={type(camera_8m_screen_y)}, >0={camera_8m_screen_y > 0 if camera_8m_screen_y is not None else 'None'}")
                coord_conversion_distance = gt_lookahead_distance if gt_lookahead_distance is not None else reference_lookahead
                coord_distance_was_clamped = False

                # ── Dynamic curve-contamination clamp ────────────────────────────────
                # Prevents the lane-midpoint evaluation point from reaching into an
                # upcoming curve, which biases center_x by κ·Δd²/2.  Logic lives in
                # compute_lane_midpoint_clamp() for testability.
                #
                # Skip for segmentation mode: the seg model's polynomial fit already
                # captures lane curvature, so there's no contamination to clamp.
                # The clamp also causes the fallback y-position formula to evaluate
                # at the wrong image row, producing invalid widths.
                _lm_threshold = float(
                    self.trajectory_config.get(
                        'lane_midpoint_max_curve_contamination_m', 0.05
                    ) or 0.05
                )
                _lm_min_dist = float(
                    self.trajectory_config.get(
                        'lane_midpoint_clamp_min_distance_m', 3.0
                    ) or 3.0
                )
                _kappa_preview = abs(float(geo.get('preview_curvature_abs', 0.0) or 0.0))
                _dist_to_curve = geo.get('distance_to_curve_start_m')
                _in_curve_now = abs(float(geo.get('curvature_map_abs', 0.0) or 0.0)) > 0.003
                if detection_method == "segmentation":
                    coord_distance_was_clamped = False
                else:
                    coord_conversion_distance, coord_distance_was_clamped = compute_lane_midpoint_clamp(
                        lookahead_m=coord_conversion_distance,
                        kappa_preview=_kappa_preview,
                        dist_to_curve_m=(
                            float(_dist_to_curve)
                            if _dist_to_curve is not None else None
                        ),
                        in_curve=_in_curve_now,
                        threshold_m=_lm_threshold,
                        min_distance_m=_lm_min_dist,
                    )
                if coord_distance_was_clamped:
                    logger.debug(
                        f"[LANE_MIDPOINT_CLAMP] fr={self.frame_count} "
                        f"clamped to {coord_conversion_distance:.2f}m "
                        f"(dist_to_curve={_dist_to_curve} kappa={_kappa_preview:.4f})"
                    )
                # ── End curve-contamination clamp ────────────────────────────────────
                # Store for diagnostic recording (picked up by _record_frame via self)
                self._lane_midpoint_clamp_active = 1.0 if coord_distance_was_clamped else 0.0
                self._lane_midpoint_clamp_dist_m = coord_conversion_distance if coord_distance_was_clamped else None
                self._lane_midpoint_clamp_kappa_preview = _kappa_preview if coord_distance_was_clamped else None

                _row_model = self._camera_model_lookahead_row(geo, coord_conversion_distance, image_height)
                if _row_model is not None:
                    y_image_at_lookahead = _row_model
                elif camera_lookahead_screen_y is not None and camera_lookahead_screen_y > 0 and not coord_distance_was_clamped:
                    y_image_at_lookahead = camera_lookahead_screen_y
                    logger.info(
                        f"[COORD DEBUG] ✅ Using Unity's camera_lookahead_screen_y={camera_lookahead_screen_y:.1f}px "
                        f"(lookahead={coord_conversion_distance:.2f}m) for lane evaluation"
                    )
                elif camera_8m_screen_y is not None and camera_8m_screen_y > 0 and abs(coord_conversion_distance - 8.0) < 0.5:
                    # Use Unity's actual 8m position (most accurate for 8m lookahead)
                    y_image_at_lookahead = camera_8m_screen_y
                    logger.info(f"[COORD DEBUG] ✅ Using Unity's camera_8m_screen_y={camera_8m_screen_y:.1f}px for lane evaluation")
                else:
                    # Fallback: Estimate y position from reference_lookahead distance
                    # Use inverse of the coordinate conversion fallback logic
                    # At bottom (y=height): distance ≈ 1.5m
                    # At top (y=0): distance ≈ far
                    # For 8m: y_normalized = 1.5 / 8.0 = 0.1875
                    # y_from_bottom = 0.1875 * image_height = 90 pixels
                    # y_pixels = image_height - 90 = 390 pixels
                    base_distance = 1.5  # meters at bottom
                    if coord_conversion_distance < base_distance:
                        y_image_at_lookahead = image_height
                    else:
                        y_normalized = base_distance / coord_conversion_distance
                        y_from_bottom = y_normalized * image_height
                        y_image_at_lookahead = image_height - y_from_bottom
                    logger.warning(f"[COORD DEBUG] camera_8m_screen_y not available ({camera_8m_screen_y}), using fallback y={y_image_at_lookahead:.1f}px")
                
                y_image_at_lookahead = max(0, min(image_height - 1, int(y_image_at_lookahead)))
                
                # Get lane x positions in image coordinates
                # CRITICAL FIX: Lane detection may return lanes in wrong order
                # Always check and swap if needed to ensure left < right
                lane0_coeffs = lane_coeffs[0]
                lane1_coeffs = lane_coeffs[1]
                
                # CRITICAL: Use the ACTUAL distance from Unity, not a fixed value
                # Unity's camera_8m_screen_y tells us where 8m appears in the image
                # If we're evaluating at that y position, the distance IS 8m
                # Don't use a fixed 7m - use the actual distance Unity reports
                if _row_model is not None or camera_lookahead_screen_y > 0:
                    conversion_distance = coord_conversion_distance
                    logger.info(f"[COORD DEBUG] Using Unity lookahead distance: {coord_conversion_distance:.2f}m")
                elif camera_8m_screen_y > 0 and abs(coord_conversion_distance - 8.0) < 0.5 and abs(y_image_at_lookahead - camera_8m_screen_y) < 5.0:
                    conversion_distance = 8.0
                    logger.info(f"[COORD DEBUG] Using Unity's actual distance: 8.0m (at y={camera_8m_screen_y:.1f}px)")
                else:
                    conversion_distance = coord_conversion_distance
                    logger.warning(f"[COORD DEBUG] Using coord_conversion_distance={coord_conversion_distance}m (Unity distance not available)")
                
                logger.info(f"[COORD DEBUG] Evaluating at y={y_image_at_lookahead}px, "
                           f"using fixed distance={conversion_distance:.2f}m for coordinate conversion")
                
                # Determine which is left and which is right (smaller x = left in image coords)
                # Check at bottom of image (closest to vehicle) for most reliable ordering
                x0_at_bottom = np.polyval(lane0_coeffs, image_height)
                x1_at_bottom = np.polyval(lane1_coeffs, image_height)
                
                # Also check at lookahead distance for consistency
                x0_at_lookahead = np.polyval(lane0_coeffs, y_image_at_lookahead)
                x1_at_lookahead = np.polyval(lane1_coeffs, y_image_at_lookahead)
                
                # Use both checks to be more robust
                # If both agree, use that ordering. If they disagree, use bottom (closer to vehicle)
                if x0_at_bottom < x1_at_bottom and x0_at_lookahead < x1_at_lookahead:
                    # Consistent: lane0 is left, lane1 is right
                    actual_left_coeffs = lane0_coeffs
                    actual_right_coeffs = lane1_coeffs
                elif x0_at_bottom > x1_at_bottom and x0_at_lookahead > x1_at_lookahead:
                    # Consistent: lane0 is right, lane1 is left (swap needed)
                    actual_left_coeffs = lane1_coeffs
                    actual_right_coeffs = lane0_coeffs
                else:
                    # Inconsistent: use bottom position (closer to vehicle, more reliable)
                    if x0_at_bottom < x1_at_bottom:
                        actual_left_coeffs = lane0_coeffs
                        actual_right_coeffs = lane1_coeffs
                    else:
                        actual_left_coeffs = lane1_coeffs
                        actual_right_coeffs = lane0_coeffs
                
                # Get x positions at lookahead in image coordinates
                left_x_image = np.polyval(actual_left_coeffs, y_image_at_lookahead)
                right_x_image = np.polyval(actual_right_coeffs, y_image_at_lookahead)
                
                # CRITICAL FIX: Verify ordering is correct
                # Left lane should have smaller x (left side of image), right should have larger x
                if left_x_image > right_x_image:
                    logger.warning(f"[COORD DEBUG] Lane ordering reversed at y={y_image_at_lookahead}px! "
                                 f"left_x={left_x_image:.1f}px > right_x={right_x_image:.1f}px. Swapping.")
                    # Swap the positions
                    left_x_image, right_x_image = right_x_image, left_x_image
                    # Also swap the coefficients for consistency
                    actual_left_coeffs, actual_right_coeffs = actual_right_coeffs, actual_left_coeffs
                
                # FIXED: Don't clamp to image bounds - allow lanes outside image to be converted
                # This allows us to see true detected positions even if they're beyond image edges
                # The coordinate conversion will handle out-of-bounds values correctly
                # Only log a warning if lanes are way outside reasonable bounds
                if left_x_image < -100 or left_x_image > image_width + 100:
                    logger.warning(f"[COORD DEBUG] Left lane x={left_x_image:.1f}px is way outside image bounds (0-{image_width})")
                if right_x_image < -100 or right_x_image > image_width + 100:
                    logger.warning(f"[COORD DEBUG] Right lane x={right_x_image:.1f}px is way outside image bounds (0-{image_width})")
                
                # Final check: Ensure left < right after clamping
                if left_x_image >= right_x_image:
                    logger.warning(f"[COORD DEBUG] After clamping, lanes still reversed! "
                                 f"left_x={left_x_image:.1f}px, right_x={right_x_image:.1f}px. "
                                 f"Using center of image as fallback.")
                    # Fallback: Use center of image ± half lane width
                    image_center = image_width / 2.0
                    lane_half_width_px = 100  # Approximate half lane width in pixels at lookahead
                    left_x_image = image_center - lane_half_width_px
                    right_x_image = image_center + lane_half_width_px
                
                # Convert from image coordinates to vehicle coordinates
                # CRITICAL FIX: Use calculated distance for conversion (corresponds to y position)
                # This ensures pixel-to-meter conversion matches the actual distance
                logger.info(f"[COORD DEBUG] Input: left_x_image={left_x_image:.1f}, right_x_image={right_x_image:.1f}, "
                           f"y_image_at_lookahead={y_image_at_lookahead:.1f}, conversion_distance={conversion_distance:.2f}m")
                # Use Unity's reported horizontal FOV if available (most accurate)
                camera_horizontal_fov = vehicle_state_dict.get('cameraHorizontalFOV')
                if camera_horizontal_fov is None:
                    camera_horizontal_fov = vehicle_state_dict.get('camera_horizontal_fov', None)
                
                # DEBUG: Log before coordinate conversion (frame 0 only)
                if self.frame_count == 0:
                    logger.debug(f"[Frame {self.frame_count}] [DEBUG] About to call _convert_image_to_vehicle_coords")
                    logger.debug(f"[Frame {self.frame_count}] [DEBUG] left_x_image={left_x_image:.1f}, right_x_image={right_x_image:.1f}, y={y_image_at_lookahead:.1f}, dist={conversion_distance:.2f}m")
                
                # Segmentation model pixel positions are geometrically correct
                # and don't need the CV detector's distance_scaling_factor.
                _skip_dist_scale = (detection_method == "segmentation")
                left_x_vehicle, _ = planner._convert_image_to_vehicle_coords(
                    left_x_image, y_image_at_lookahead, lookahead_distance=conversion_distance,
                    horizontal_fov_override=camera_horizontal_fov if camera_horizontal_fov and camera_horizontal_fov > 0 else None,
                    skip_distance_scaling=_skip_dist_scale,
                )
                right_x_vehicle, _ = planner._convert_image_to_vehicle_coords(
                    right_x_image, y_image_at_lookahead, lookahead_distance=conversion_distance,
                    horizontal_fov_override=camera_horizontal_fov if camera_horizontal_fov and camera_horizontal_fov > 0 else None,
                    skip_distance_scaling=_skip_dist_scale,
                )
                calculated_lane_width = right_x_vehicle - left_x_vehicle
                
                # DEBUG: Log after coordinate conversion (frame 0 only)
                if self.frame_count == 0:
                    logger.debug(f"[Frame {self.frame_count}] [DEBUG] Coordinate conversion SUCCESS!")
                    logger.debug(f"[Frame {self.frame_count}] [DEBUG] left_x_vehicle={left_x_vehicle:.3f}m, right_x_vehicle={right_x_vehicle:.3f}m, width={calculated_lane_width:.3f}m")
                
                logger.info(f"[COORD DEBUG] Result: left_x_vehicle={left_x_vehicle:.3f}m, "
                           f"right_x_vehicle={right_x_vehicle:.3f}m, lane_width={calculated_lane_width:.3f}m")
                
                # FINAL SAFETY CHECK: Ensure left < right after coordinate conversion
                # Coordinate conversion should preserve order, but check just in case
                if left_x_vehicle > right_x_vehicle:
                    logger.warning(f"[COORD DEBUG] Order reversed after conversion! Swapping: "
                                 f"left={left_x_vehicle:.3f}m, right={right_x_vehicle:.3f}m")
                    left_x_vehicle, right_x_vehicle = right_x_vehicle, left_x_vehicle
                    calculated_lane_width = right_x_vehicle - left_x_vehicle

                perception_cfg = self.config.get("perception", {}) if isinstance(self.config, dict) else {}
                low_visibility_fallback_enabled = bool(
                    perception_cfg.get("low_visibility_fallback_enabled", True)
                )
                low_visibility_fallback_blend_alpha = float(
                    perception_cfg.get("low_visibility_fallback_blend_alpha", 0.35)
                )
                low_visibility_fallback_max_consecutive_frames = int(
                    perception_cfg.get("low_visibility_fallback_max_consecutive_frames", 8)
                )
                low_visibility_fallback_center_shift_cap_m = float(
                    perception_cfg.get("low_visibility_fallback_center_shift_cap_m", 0.25)
                )
                low_visibility_fallback_used = False
                # Lookahead-local visibility gate: when dashed centerline gaps land near
                # lookahead row, one lane can be weak while global fit still exists.
                if (
                    low_visibility_fallback_enabled
                    and self.previous_left_lane_x is not None
                    and self.previous_right_lane_x is not None
                    and not using_stale_data
                ):
                    left_low_lookahead = is_lane_low_visibility_at_lookahead(
                        fit_points_left, image_width, "left", y_image_at_lookahead
                    )
                    right_low_lookahead = is_lane_low_visibility_at_lookahead(
                        fit_points_right, image_width, "right", y_image_at_lookahead
                    )
                    if right_low_lookahead and not left_low_lookahead:
                        clamp_events.append("right_lane_lookahead_low_visibility")
                        actual_detected_left_lane_x = left_x_vehicle
                        actual_detected_right_lane_x = right_x_vehicle
                        if self.low_visibility_fallback_streak < low_visibility_fallback_max_consecutive_frames:
                            last_width = float(self.previous_right_lane_x - self.previous_left_lane_x)
                            est_left, est_right = estimate_single_lane_pair(
                                single_x_vehicle=float(left_x_vehicle),
                                is_left_lane=True,
                                last_width=last_width,
                                default_width=7.0,
                                width_min=1.0,
                                width_max=10.0,
                            )
                            left_x_vehicle, right_x_vehicle = blend_lane_pair_with_previous(
                                est_left,
                                est_right,
                                float(self.previous_left_lane_x),
                                float(self.previous_right_lane_x),
                                low_visibility_fallback_blend_alpha,
                                low_visibility_fallback_center_shift_cap_m,
                            )
                            calculated_lane_width = right_x_vehicle - left_x_vehicle
                            using_stale_data = True
                            stale_data_reason = "right_lane_low_visibility"
                            reject_reason = reject_reason or stale_data_reason
                            low_visibility_fallback_used = True
                            logger.warning(
                                f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] "
                                "Right lane low visibility near lookahead; using bounded blended fallback."
                            )
                        else:
                            clamp_events.append("low_visibility_fallback_ttl_exceeded")
                            logger.warning(
                                f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] "
                                "Right lane low visibility fallback skipped (TTL exceeded)."
                            )
                    elif left_low_lookahead and not right_low_lookahead:
                        clamp_events.append("left_lane_lookahead_low_visibility")
                        actual_detected_left_lane_x = left_x_vehicle
                        actual_detected_right_lane_x = right_x_vehicle
                        if self.low_visibility_fallback_streak < low_visibility_fallback_max_consecutive_frames:
                            last_width = float(self.previous_right_lane_x - self.previous_left_lane_x)
                            est_left, est_right = estimate_single_lane_pair(
                                single_x_vehicle=float(right_x_vehicle),
                                is_left_lane=False,
                                last_width=last_width,
                                default_width=7.0,
                                width_min=1.0,
                                width_max=10.0,
                            )
                            left_x_vehicle, right_x_vehicle = blend_lane_pair_with_previous(
                                est_left,
                                est_right,
                                float(self.previous_left_lane_x),
                                float(self.previous_right_lane_x),
                                low_visibility_fallback_blend_alpha,
                                low_visibility_fallback_center_shift_cap_m,
                            )
                            calculated_lane_width = right_x_vehicle - left_x_vehicle
                            using_stale_data = True
                            stale_data_reason = "left_lane_low_visibility"
                            reject_reason = reject_reason or stale_data_reason
                            low_visibility_fallback_used = True
                            logger.warning(
                                f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] "
                                "Left lane low visibility near lookahead; using bounded blended fallback."
                            )
                        else:
                            clamp_events.append("low_visibility_fallback_ttl_exceeded")
                            logger.warning(
                                f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] "
                                "Left lane low visibility fallback skipped (TTL exceeded)."
                            )
                if low_visibility_fallback_used:
                    self.low_visibility_fallback_streak += 1
                else:
                    self.low_visibility_fallback_streak = 0
                
                # CRITICAL FIX: Validate lane side consistency (left should be negative, right positive)
                perception_cfg = self.config.get("perception", {}) if isinstance(self.config, dict) else {}
                enforce_lane_sign = bool(perception_cfg.get("lane_side_sign_enforce", False))
                sign_min_abs = float(perception_cfg.get("lane_side_sign_min_abs_m", 0.2))
                if enforce_lane_sign and \
                   self.previous_left_lane_x is not None and self.previous_right_lane_x is not None:
                    skip_sign_enforce = False
                    skip_sign_on_curve_phase = bool(
                        perception_cfg.get("lane_side_sign_skip_curve_phase", True)
                    )
                    curve_phase_curvature_min = float(
                        perception_cfg.get("lane_side_sign_curve_curvature_min", 0.006)
                    )
                    preview_curve_curvature_min = float(
                        perception_cfg.get(
                            "lane_side_sign_preview_curvature_min",
                            curve_phase_curvature_min,
                        )
                    )
                    road_offset = vehicle_state_dict.get('roadFrameLaneCenterOffset')
                    if road_offset is not None:
                        lane_width_est = float(self.safety_config.get('lane_width', 7.2))
                        lane_edge_threshold = max(0.1, (lane_width_est / 2.0) - 0.1)
                        if abs(float(road_offset)) > lane_edge_threshold:
                            skip_sign_enforce = True
                            clamp_events.append("lane_side_sign_skip_out_of_bounds")
                    if (
                        not skip_sign_enforce
                        and skip_sign_on_curve_phase
                        and (
                            abs(float(current_path_curvature)) >= curve_phase_curvature_min
                            or abs(float(preview_curvature_abs)) >= preview_curve_curvature_min
                        )
                    ):
                        skip_sign_enforce = True
                        clamp_events.append("lane_side_sign_skip_curve_phase")
                    if not skip_sign_enforce and (left_x_vehicle > -sign_min_abs or right_x_vehicle < sign_min_abs):
                        clamp_events.append("lane_side_sign_violation")
                        actual_detected_left_lane_x = left_x_vehicle
                        actual_detected_right_lane_x = right_x_vehicle
                        logger.warning(
                            f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] Lane side sign violation "
                            f"(left={left_x_vehicle:.3f}m right={right_x_vehicle:.3f}m). Using previous."
                        )
                        left_x_vehicle = float(self.previous_left_lane_x)
                        right_x_vehicle = float(self.previous_right_lane_x)
                        calculated_lane_width = right_x_vehicle - left_x_vehicle
                        using_stale_data = True
                        stale_data_reason = "lane_side_sign_violation"
                        reject_reason = reject_reason or stale_data_reason

                # CRITICAL FIX: Validate lane width in vehicle coordinates (meters)
                # This catches perception failures that weren't caught in pixel space
                # Example: Frame 100 had width=1.712m (should be ~7.0m) - this would catch it!
                perception_cfg = self.config.get("perception", {}) if isinstance(self.config, dict) else {}
                min_lane_width = float(perception_cfg.get("lane_width_min_m", 2.0))
                max_lane_width = float(perception_cfg.get("lane_width_max_m", 10.0))
                
                if calculated_lane_width < min_lane_width or calculated_lane_width > max_lane_width:
                    logger.error(
                        f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] ❌ INVALID LANE WIDTH: "
                        f"{calculated_lane_width:.3f}m (expected {min_lane_width}-{max_lane_width}m)"
                    )
                    logger.error(
                        f"[Frame {self.frame_count}]   Left lane: {left_x_vehicle:.3f}m, "
                        f"Right lane: {right_x_vehicle:.3f}m"
                    )
                    
                    filled_from_visibility = False
                    if (
                        low_visibility_fallback_enabled
                        and self.previous_left_lane_x is not None
                        and self.previous_right_lane_x is not None
                    ):
                        left_low = is_lane_low_visibility(
                            fit_points_left, image_width, "left"
                        ) or is_lane_low_visibility_at_lookahead(
                            fit_points_left, image_width, "left", y_image_at_lookahead
                        )
                        right_low = is_lane_low_visibility(
                            fit_points_right, image_width, "right"
                        ) or is_lane_low_visibility_at_lookahead(
                            fit_points_right, image_width, "right", y_image_at_lookahead
                        )
                        last_width = float(self.previous_right_lane_x - self.previous_left_lane_x)

                        if right_low and not left_low:
                            if self.low_visibility_fallback_streak < low_visibility_fallback_max_consecutive_frames:
                                est_left, est_right = estimate_single_lane_pair(
                                    single_x_vehicle=float(left_x_vehicle),
                                    is_left_lane=True,
                                    last_width=last_width,
                                    default_width=7.0,
                                    width_min=min_lane_width,
                                    width_max=max_lane_width,
                                )
                                left_lane_line_x, right_lane_line_x = blend_lane_pair_with_previous(
                                    est_left,
                                    est_right,
                                    float(self.previous_left_lane_x),
                                    float(self.previous_right_lane_x),
                                    low_visibility_fallback_blend_alpha,
                                    low_visibility_fallback_center_shift_cap_m,
                                )
                                calculated_lane_width = right_lane_line_x - left_lane_line_x
                                logger.warning(
                                    f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] "
                                    "Right lane low visibility; using bounded blended fallback to fill right."
                                )
                                using_stale_data = True
                                stale_data_reason = "right_lane_low_visibility"
                                reject_reason = reject_reason or stale_data_reason
                                low_visibility_fallback_used = True
                                filled_from_visibility = True
                            else:
                                clamp_events.append("low_visibility_fallback_ttl_exceeded")
                                logger.warning(
                                    f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] "
                                    "Right lane low visibility fallback skipped (TTL exceeded)."
                                )
                        elif left_low and not right_low:
                            if self.low_visibility_fallback_streak < low_visibility_fallback_max_consecutive_frames:
                                est_left, est_right = estimate_single_lane_pair(
                                    single_x_vehicle=float(right_x_vehicle),
                                    is_left_lane=False,
                                    last_width=last_width,
                                    default_width=7.0,
                                    width_min=min_lane_width,
                                    width_max=max_lane_width,
                                )
                                left_lane_line_x, right_lane_line_x = blend_lane_pair_with_previous(
                                    est_left,
                                    est_right,
                                    float(self.previous_left_lane_x),
                                    float(self.previous_right_lane_x),
                                    low_visibility_fallback_blend_alpha,
                                    low_visibility_fallback_center_shift_cap_m,
                                )
                                calculated_lane_width = right_lane_line_x - left_lane_line_x
                                logger.warning(
                                    f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] "
                                    "Left lane low visibility; using bounded blended fallback to fill left."
                                )
                                using_stale_data = True
                                stale_data_reason = "left_lane_low_visibility"
                                reject_reason = reject_reason or stale_data_reason
                                low_visibility_fallback_used = True
                                filled_from_visibility = True
                            else:
                                clamp_events.append("low_visibility_fallback_ttl_exceeded")
                                logger.warning(
                                    f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] "
                                    "Left lane low visibility fallback skipped (TTL exceeded)."
                                )

                    is_first_frame = (self.frame_count == 0)
                    if is_first_frame and not filled_from_visibility:
                        catastrophic_min = 0.1
                        catastrophic_max = 20.0
                        if calculated_lane_width < catastrophic_min or calculated_lane_width > catastrophic_max:
                            logger.error(
                                f"[Frame {self.frame_count}]   FIRST FRAME: Catastrophically wrong width "
                                f"({calculated_lane_width:.3f}m) - rejecting!"
                            )
                            left_lane_line_x = None
                            right_lane_line_x = None
                            clamp_events.append("invalid_width_reject")
                            clamp_events.append("invalid_width_reject")
                        else:
                            if calculated_lane_width < 2.0 or calculated_lane_width > 10.0:
                                logger.warning(
                                    f"[Frame {self.frame_count}] ⚠️  FIRST FRAME: Invalid width "
                                    f"({calculated_lane_width:.3f}m) but not catastrophic. Using detection anyway."
                                )
                            else:
                                logger.info(
                                    f"[Frame {self.frame_count}] ✓ FIRST FRAME: Valid width "
                                    f"({calculated_lane_width:.3f}m)"
                                )
                            left_lane_line_x = float(left_x_vehicle)
                            right_lane_line_x = float(right_x_vehicle)
                            if not using_stale_data:
                                using_stale_data = False
                                stale_data_reason = None
                    elif not filled_from_visibility:
                        logger.error(
                            f"[Frame {self.frame_count}]   This is a perception failure - rejecting detection!"
                        )
                        left_lane_line_x = None
                        right_lane_line_x = None
                        if self.previous_left_lane_x is not None and self.previous_right_lane_x is not None:
                            using_stale_data = True
                            stale_data_reason = "invalid_width"
                            reject_reason = reject_reason or stale_data_reason
                            left_lane_line_x = float(self.previous_left_lane_x)
                            right_lane_line_x = float(self.previous_right_lane_x)
                            logger.warning(
                                f"[Frame {self.frame_count}] Using STALE perception data "
                                f"(reason: {stale_data_reason}) - invalid lane width detected"
                            )
                else:
                    # NEW: Validate polynomial coefficients to catch extreme curves
                    # Even if width at lookahead is valid, polynomial can produce extreme values elsewhere
                    # This catches cases like frame 398 where width=7.4m is valid but polynomial goes way outside image
                    image_height = planner.image_height if hasattr(planner, 'image_height') else 480.0
                    image_width = planner.image_width if hasattr(planner, 'image_width') else 640.0
                    
                    # Evaluate polynomial at the lookahead distance where we actually use it
                    # CRITICAL: Don't validate at top of image (y=0) - extrapolation there can be extreme on curves
                    # We only use the polynomial at the lookahead distance (y_image_at_lookahead), so validate there
                    # Also check bottom of image (where lanes are closest to vehicle) for consistency
                    is_first_frame = (self.frame_count == 0)
                    
                    # CRITICAL FIX: Only validate where we actually use the polynomial
                    # The lookahead distance is where we evaluate for coordinate conversion
                    # Top of image (y=0) is extrapolation and can be extreme on curves - that's OK
                    # Bottom of image (y=image_height-1) may have missing dashed lines, causing incorrect extrapolation
                    # We only use the polynomial at the lookahead distance, so only validate there
                    y_check_positions = [y_image_at_lookahead]  # Only check where we actually use it
                    
                    # Use reasonable thresholds - allow some extrapolation for curves
                    max_reasonable_x = image_width * 2.5  # Allow up to 2.5x image width (for curves)
                    min_reasonable_x = -image_width * 1.5  # Allow some negative (for curves)
                    
                    # On first frame, be even more lenient since we have no previous data
                    if is_first_frame:
                        max_reasonable_x = image_width * 3.0  # More lenient for first frame
                        min_reasonable_x = -image_width * 2.0
                    
                    extreme_coeffs_detected = False
                    for lane_idx, lane_coeffs_item in enumerate(lane_coeffs):
                        if lane_coeffs_item is not None:
                            # Convert to numpy array and ensure it's 1D
                            lane_coeffs_array = np.asarray(lane_coeffs_item)
                            if lane_coeffs_array.ndim == 1 and len(lane_coeffs_array) >= 3:
                                # Evaluate polynomial: x = a*y^2 + b*y + c
                                for y_check in y_check_positions:
                                    x_eval = lane_coeffs_array[0] * y_check * y_check + lane_coeffs_array[1] * y_check + lane_coeffs_array[2]
                                    if x_eval < min_reasonable_x or x_eval > max_reasonable_x:
                                        extreme_coeffs_detected = True
                                        logger.error(f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] ❌ EXTREME POLYNOMIAL COEFFICIENTS! "
                                                   f"Lane {lane_idx} at y={y_check}px: x={x_eval:.1f}px (expected {min_reasonable_x:.0f} to {max_reasonable_x:.0f}px)")
                                        logger.error(f"[Frame {self.frame_count}]   Coefficients: a={lane_coeffs_array[0]:.6f}, b={lane_coeffs_array[1]:.6f}, c={lane_coeffs_array[2]:.6f}")
                                        if is_first_frame:
                                            logger.warning(f"[Frame {self.frame_count}]   NOTE: First frame - validation relaxed, but this is still extreme!")
                                        break
                                if extreme_coeffs_detected:
                                    break
                    
                    if extreme_coeffs_detected:
                        # Reject this detection - polynomial produces extreme values
                        logger.error(f"[Frame {self.frame_count}]   This is a perception failure - rejecting detection!")
                        
                        # CRITICAL: On first frame, we have no previous data to fall back to
                        # If validation fails on first frame, we need to either:
                        # 1. Accept the detection anyway (risky but better than no data)
                        # 2. Use a default/straight trajectory
                        # For now, we'll log a warning but still try to use the detection if width is reasonable
                        if is_first_frame:
                            logger.warning(f"[Frame {self.frame_count}] ⚠️  FIRST FRAME: Extreme coefficients detected but no previous data available!")
                            logger.warning(f"[Frame {self.frame_count}]   Will attempt to use detection anyway - width check will catch truly bad detections")
                            # Don't set to None - let it continue to see if width check passes
                            # The width check below will catch truly bad detections
                            extreme_coeffs_detected = False  # Allow it through, but width check will catch it
                        else:
                            # Subsequent frames: Reject and use stale data
                            left_lane_line_x = None
                            right_lane_line_x = None
                            clamp_events.append("extreme_coeffs_reject")
                            # Track that we're using stale data due to extreme coefficients
                            if self.previous_left_lane_x is not None and self.previous_right_lane_x is not None:
                                using_stale_data = True
                                stale_data_reason = "extreme_coefficients"
                                left_lane_line_x = float(self.previous_left_lane_x)
                                right_lane_line_x = float(self.previous_right_lane_x)
                                logger.warning(f"[Frame {self.frame_count}] Using STALE perception data (reason: {stale_data_reason}) - extreme polynomial coefficients detected")
                    else:
                        # CRITICAL FIX: Check for sudden jumps in lane positions (temporal validation)
                        # If lane position jumps >2m from previous frame, it's likely a false detection
                        if not hasattr(self, 'previous_left_lane_x'):
                            self.previous_left_lane_x = None
                            self.previous_right_lane_x = None
                        
                        # CRITICAL FIX: On first frame (no previous data), accept current detection immediately
                        # Don't skip the entire block - we need to assign values!
                        if self.previous_left_lane_x is None or self.previous_right_lane_x is None:
                            # First frame or no previous data - accept current detection
                            if self.frame_count == 0:
                                logger.debug(f"[Frame {self.frame_count}] [DEBUG] First frame - assigning values: left={left_x_vehicle:.3f}m, right={right_x_vehicle:.3f}m")
                            left_lane_line_x = float(left_x_vehicle)
                            right_lane_line_x = float(right_x_vehicle)
                            if self.frame_count == 0:
                                logger.debug(f"[Frame {self.frame_count}] [DEBUG] After assignment: left_lane_line_x={left_lane_line_x}, right_lane_line_x={right_lane_line_x}")
                            
                            # Update previous values for next frame
                            self.previous_left_lane_x = left_x_vehicle
                            self.previous_right_lane_x = right_x_vehicle
                        elif self.previous_left_lane_x is not None and self.previous_right_lane_x is not None:
                            left_jump = abs(left_x_vehicle - self.previous_left_lane_x)
                            right_jump = abs(right_x_vehicle - self.previous_right_lane_x)
                            # RECOMMENDED: Increased from 2.0m to 3.5m to handle curves better
                            # On curves, lane positions can change by 2-3m between frames when car is turning
                            # 2.0m was too strict and caused false rejections on curves (e.g., frame 201: 3.094m jump)
                            # NEW: Adaptive threshold based on path curvature for even better curve handling
                            path_curvature = vehicle_state_dict.get('groundTruthPathCurvature') or vehicle_state_dict.get('ground_truth_path_curvature', 0.0)
                            abs_curvature = abs(path_curvature)
                            if abs_curvature > 0.1:  # On a curve
                                max_jump_threshold = 4.5  # meters - more lenient for curves (increased from 3.5m)
                            else:  # On straight road
                                max_jump_threshold = 3.5  # meters - standard threshold for straights
                            
                            # CRITICAL FIX: Check for timestamp gap (Unity pause) OR frozen timestamp before applying jump detection
                            # After a Unity pause, large jumps are expected and should be accepted
                            # Also detect frozen timestamps (dt = 0.0) which indicates Unity stopped updating
                            has_time_gap = False
                            has_frozen_timestamp = False
                            if prev_timestamp is None:
                                dt = 0.0  # First frame - no previous timestamp
                            else:
                                dt = timestamp - prev_timestamp
                                if dt > 0.5:  # Large time gap = Unity paused
                                    has_time_gap = True
                                    logger.info(f"[PERCEPTION VALIDATION] Unity pause detected (time gap: {dt:.3f}s) - relaxing jump detection")
                                    # After Unity pause, accept larger jumps (6.0m instead of 3.5m)
                                    max_jump_threshold = 6.0
                                elif abs(dt) < 0.001:  # Timestamp frozen (dt ≈ 0) = Unity stopped updating
                                    has_frozen_timestamp = True
                                    logger.warning(f"[PERCEPTION VALIDATION] ⚠️  FROZEN TIMESTAMP detected (dt={dt:.6f}s) - Unity stopped updating timestamps!")
                                    logger.warning("  This means Unity paused/froze but Python kept processing the same frame")
                                    logger.warning("  Perception will return identical results until Unity resumes")
                                    # Treat frozen timestamp like a time gap - accept any changes when Unity resumes
                                    # But for now, we're still processing the same frame, so values will be identical
                                    # Don't update last_timestamp - keep it as the last valid timestamp
                                    # This will help detect when Unity resumes (timestamp will jump)
                            
                            # CRITICAL: Detect if perception values are frozen (same as previous frame)
                            # This could indicate:
                            # 1. Unity paused (no new frames) - check timestamp gap
                            # 2. Perception died (no new detections, but Unity still sending frames)
                            # 3. Bridge disconnected (no frames at all)
                            # CRITICAL FIX: Only mark as frozen if timestamp is actually frozen OR values unchanged for 3+ frames
                            # This prevents false positives from legitimate repeated detections (1-2 frames)
                            values_match = (abs(left_x_vehicle - self.previous_left_lane_x) < 0.001 and 
                                          abs(right_x_vehicle - self.previous_right_lane_x) < 0.001)
                            
                            # Check timestamp to distinguish actual freeze from legitimate repeated detections
                            if prev_timestamp is None:
                                dt = 0.0  # First frame - no previous timestamp
                            else:
                                dt = timestamp - prev_timestamp
                            timestamp_frozen = abs(dt) < 0.001  # Timestamp not updating = Unity frozen
                            
                            # Track consecutive frames with matching values
                            if not hasattr(self, 'perception_frozen_frames'):
                                self.perception_frozen_frames = 0
                            
                            if values_match:
                                self.perception_frozen_frames += 1
                            else:
                                self.perception_frozen_frames = 0  # Reset counter if values change
                            
                            # Only mark as frozen if timestamp is frozen OR values unchanged for 3+ frames
                            # This prevents false positives from legitimate repeated detections (1-2 frames)
                            perception_frozen = timestamp_frozen or (values_match and self.perception_frozen_frames >= 3)
                            
                            if perception_frozen:
                                # Perception values are frozen - diagnose the cause
                                # Note: perception_frozen_frames counter already updated above
                                if not hasattr(self, 'last_timestamp_before_freeze'):
                                    self.last_timestamp_before_freeze = None
                                
                                # Track that we're using stale data due to frozen perception
                                if not using_stale_data:  # Only set if not already set by jump detection
                                    using_stale_data = True
                                    stale_data_reason = "frozen"
                                    if timestamp_frozen:
                                        logger.warning(f"[Frame {self.frame_count}] Using STALE perception data (reason: {stale_data_reason}) - timestamp frozen (dt={dt:.6f}s)")
                                    else:
                                        logger.warning(f"[Frame {self.frame_count}] Using STALE perception data (reason: {stale_data_reason}) - perception values unchanged for {self.perception_frozen_frames} frames")
                                
                                # Check timestamp to distinguish Unity pause vs perception failure
                                if not hasattr(self, 'last_timestamp_before_freeze'):
                                    self.last_timestamp_before_freeze = None
                                
                                if self.perception_frozen_frames == 1 or self.last_timestamp_before_freeze is None:
                                    # First frozen frame - record previous timestamp
                                    self.last_timestamp_before_freeze = prev_timestamp if prev_timestamp is not None else timestamp
                                
                                # Diagnose cause
                                if timestamp_frozen:  # Frozen timestamp (dt ≈ 0) = Unity stopped updating timestamps
                                    if self.perception_frozen_frames == 1:
                                        logger.warning(f"[PERCEPTION VALIDATION] ⚠️  FROZEN TIMESTAMP detected (dt={dt:.6f}s) - Unity stopped updating!")
                                        logger.warning("  Unity paused/froze but Python kept processing the same frame")
                                        logger.warning("  Perception will return identical results until Unity resumes")
                                    # Don't update last_timestamp - keep it as the last valid timestamp
                                    # This helps detect when Unity resumes (timestamp will jump)
                                elif dt > 0.5:  # Large time gap = Unity paused
                                    if self.perception_frozen_frames == 1:
                                        logger.warning(f"[PERCEPTION VALIDATION] ⚠️  Unity paused (time gap: {dt:.3f}s) - perception values frozen")
                                    # Don't update last_timestamp here - update at end of function
                                elif dt < 0.1:  # Normal time gap but values frozen = perception died
                                    if self.perception_frozen_frames > 3:
                                        logger.error(f"[PERCEPTION VALIDATION] ❌ PERCEPTION FAILED! "
                                                   f"Values unchanged for {self.perception_frozen_frames} frames "
                                                   f"(Unity still sending frames, dt={dt:.3f}s)")
                                        logger.error(f"  Left: {left_x_vehicle:.3f}m, Right: {right_x_vehicle:.3f}m")
                                        logger.error("  This indicates perception processing has stopped - emergency stop needed")
                                    # Don't update last_timestamp here - update at end of function
                                else:
                                    # Medium time gap - could be either
                                    if self.perception_frozen_frames > 3:
                                        logger.warning(f"[PERCEPTION VALIDATION] ⚠️  Perception values frozen for {self.perception_frozen_frames} frames "
                                                     f"(time gap: {dt:.3f}s)")
                                    # Don't update last_timestamp here - update at end of function
                            else:
                                # Perception is updating - check if we just recovered from frozen timestamp
                                if hasattr(self, 'perception_frozen_frames') and self.perception_frozen_frames > 0:
                                    # Check if timestamp jumped (Unity resumed)
                                    if prev_timestamp is not None:
                                        recovery_dt = timestamp - prev_timestamp
                                        if abs(recovery_dt) > 0.001:  # Timestamp is updating again
                                            logger.info(f"[PERCEPTION VALIDATION] ✓ Unity resumed! Timestamp updated (dt={recovery_dt:.3f}s) after {self.perception_frozen_frames} frozen frames")
                                
                                # Reset frozen counter
                                if hasattr(self, 'perception_frozen_frames'):
                                    if self.perception_frozen_frames > 0:
                                        logger.info(f"[PERCEPTION VALIDATION] ✓ Perception recovered after {self.perception_frozen_frames} frozen frames")
                                    self.perception_frozen_frames = 0
                                # Don't update last_timestamp here - update at end of function
                            
                            if left_jump > max_jump_threshold or right_jump > max_jump_threshold:
                                if has_time_gap:
                                    # After Unity pause, accept the jump (it's expected)
                                    logger.info("[PERCEPTION VALIDATION] Large jump after Unity pause - accepting detection")
                                    logger.info(f"  Left lane jump: {left_jump:.3f}m (threshold: {max_jump_threshold}m)")
                                    logger.info(f"  Right lane jump: {right_jump:.3f}m (threshold: {max_jump_threshold}m)")
                                    logger.info(f"  Previous: left={self.previous_left_lane_x:.3f}m, right={self.previous_right_lane_x:.3f}m")
                                    logger.info(f"  Current: left={left_x_vehicle:.3f}m, right={right_x_vehicle:.3f}m")
                                    # Accept the new detection after Unity pause
                                    left_lane_line_x = float(left_x_vehicle)
                                    right_lane_line_x = float(right_x_vehicle)
                                    # Update previous values
                                    self.previous_left_lane_x = left_x_vehicle
                                    self.previous_right_lane_x = right_x_vehicle
                                else:
                                    if detection_method == "segmentation":
                                        # Segmentation outputs can change more between frames without being wrong.
                                        # Accept the new detection to avoid freezing on stale data.
                                        left_lane_line_x = float(left_x_vehicle)
                                        right_lane_line_x = float(right_x_vehicle)
                                        self.previous_left_lane_x = left_x_vehicle
                                        self.previous_right_lane_x = right_x_vehicle
                                        logger.info(
                                            f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] Segmentation jump accepted "
                                            f"(left={left_jump:.3f}m, right={right_jump:.3f}m, threshold={max_jump_threshold:.3f}m)"
                                        )
                                        # Skip stale handling for segmentation
                                        if not using_stale_data:
                                            using_stale_data = False
                                            stale_data_reason = None
                                    else:
                                        # Normal jump detection (no time gap) - reject if too large
                                        logger.error(f"[PERCEPTION VALIDATION] ❌ SUDDEN LANE JUMP DETECTED! (Frame {self.frame_count})")
                                        logger.error(f"  Left lane jump: {left_jump:.3f}m (threshold: {max_jump_threshold}m)")
                                        logger.error(f"  Right lane jump: {right_jump:.3f}m (threshold: {max_jump_threshold}m)")
                                        logger.error(f"  Previous: left={self.previous_left_lane_x:.3f}m, right={self.previous_right_lane_x:.3f}m")
                                        logger.error(f"  Current: left={left_x_vehicle:.3f}m, right={right_x_vehicle:.3f}m")
                                        logger.error("  Rejecting detection - using previous frame's values")
                                        
                                        # Use previous frame's values instead of current (failed) detection
                                        left_lane_line_x = float(self.previous_left_lane_x)
                                        right_lane_line_x = float(self.previous_right_lane_x)
                                        # Track that we're using stale data due to jump detection
                                        using_stale_data = True
                                        stale_data_reason = "jump_detection"
                                        reject_reason = reject_reason or stale_data_reason
                                        clamp_events.append("jump_detection_reject")
                                        left_jump_magnitude = left_jump
                                        right_jump_magnitude = right_jump
                                        jump_threshold_used = max_jump_threshold
                                        logger.warning(f"[Frame {self.frame_count}] Using STALE perception data (reason: {stale_data_reason}) - jump detected: left={left_jump:.3f}m, right={right_jump:.3f}m (threshold={jump_threshold_used:.3f}m)")
                            else:
                                # NEW: Detect lane width/center changes that indicate perception instability
                                # Even if jump detection didn't trigger, small changes can cause control errors
                                # If lane width or center changes significantly, use stale data to prevent control oscillations
                                lane_center_current = (left_x_vehicle + right_x_vehicle) / 2.0
                                lane_width_current = calculated_lane_width
                                
                                if self.previous_left_lane_x is not None and self.previous_right_lane_x is not None:
                                    lane_center_previous = (self.previous_left_lane_x + self.previous_right_lane_x) / 2.0
                                    lane_width_previous = self.previous_right_lane_x - self.previous_left_lane_x
                                    
                                    perception_cfg = self.config.get("perception", {}) if isinstance(self.config, dict) else {}
                                    max_lane_delta = float(perception_cfg.get("lane_line_change_clamp_m", 0.0))
                                    if max_lane_delta > 0.0:
                                        clamped_left, clamped_right, was_lane_clamped = clamp_lane_line_deltas(
                                            left_x_vehicle,
                                            right_x_vehicle,
                                            self.previous_left_lane_x,
                                            self.previous_right_lane_x,
                                            max_lane_delta,
                                        )
                                        if was_lane_clamped:
                                            clamp_events.append("lane_line_delta_clamped")
                                            left_x_vehicle = clamped_left
                                            right_x_vehicle = clamped_right
                                            lane_center_current = (left_x_vehicle + right_x_vehicle) / 2.0
                                            lane_width_current = right_x_vehicle - left_x_vehicle
                                            calculated_lane_width = lane_width_current
                                            logger.warning(
                                                f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] Lane line clamp "
                                                f"(left_delta={left_x_vehicle - self.previous_left_lane_x:.3f}m, "
                                                f"right_delta={right_x_vehicle - self.previous_right_lane_x:.3f}m)"
                                            )

                                    max_center_delta = float(perception_cfg.get("lane_center_change_clamp_m", 0.4))
                                    max_width_delta = float(perception_cfg.get("lane_width_change_clamp_m", 0.5))
                                    clamped_center, clamped_width, was_clamped = clamp_lane_center_and_width(
                                        lane_center_current,
                                        lane_width_current,
                                        lane_center_previous,
                                        lane_width_previous,
                                        max_center_delta,
                                        max_width_delta,
                                    )
                                    if was_clamped:
                                        clamp_events.append("lane_center_width_clamped")
                                        left_x_vehicle = clamped_center - (clamped_width / 2.0)
                                        right_x_vehicle = clamped_center + (clamped_width / 2.0)
                                        lane_center_current = clamped_center
                                        lane_width_current = clamped_width
                                        calculated_lane_width = lane_width_current
                                        logger.warning(
                                            f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] Lane shift clamped "
                                            f"(center_delta={lane_center_current - lane_center_previous:.3f}m, "
                                            f"width_delta={lane_width_current - lane_width_previous:.3f}m)"
                                        )

                                    # NEW: Temporal filtering + measurement gating for lane center/width
                                    center_gate_m = float(perception_cfg.get("lane_center_gate_m", 0.0))
                                    width_gate_m = float(perception_cfg.get("lane_width_gate_m", 0.0))
                                    center_alpha = float(perception_cfg.get("lane_center_ema_alpha", 0.0))
                                    width_alpha = float(perception_cfg.get("lane_width_ema_alpha", 0.0))
                                    center_beta = float(perception_cfg.get("lane_center_ab_beta", 0.0))
                                    width_beta = float(perception_cfg.get("lane_width_ab_beta", 0.0))
                                    now_time = float(timestamp) if timestamp is not None else None
                                    if self.last_lane_filter_time is None:
                                        dt_lane = 1.0 / 30.0
                                    elif now_time is not None:
                                        dt_lane = max(1e-3, now_time - self.last_lane_filter_time)
                                    else:
                                        dt_lane = 1.0 / 30.0

                                    if center_beta > 0.0 or width_beta > 0.0:
                                        (
                                            lane_center_current,
                                            lane_width_current,
                                            self.lane_center_ab,
                                            self.lane_center_ab_vel,
                                            self.lane_width_ab,
                                            self.lane_width_ab_vel,
                                            gate_events,
                                            gated,
                                        ) = apply_lane_alpha_beta_gating(
                                            lane_center_current,
                                            lane_width_current,
                                            self.lane_center_ab,
                                            self.lane_center_ab_vel,
                                            self.lane_width_ab,
                                            self.lane_width_ab_vel,
                                            center_gate_m,
                                            width_gate_m,
                                            center_alpha,
                                            center_beta,
                                            width_alpha,
                                            width_beta,
                                            dt_lane,
                                        )
                                    elif center_alpha > 0.0 or width_alpha > 0.0:
                                        (
                                            lane_center_current,
                                            lane_width_current,
                                            self.lane_center_ema,
                                            self.lane_width_ema,
                                            gate_events,
                                            gated,
                                        ) = apply_lane_ema_gating(
                                            lane_center_current,
                                            lane_width_current,
                                            self.lane_center_ema,
                                            self.lane_width_ema,
                                            center_gate_m,
                                            width_gate_m,
                                            center_alpha,
                                            width_alpha,
                                        )
                                        if gate_events:
                                            clamp_events.extend(gate_events)
                                        if gated:
                                            using_stale_data = True
                                        stale_data_reason = stale_data_reason or "lane_center_width_gate"
                                        reject_reason = reject_reason or stale_data_reason
                                        left_x_vehicle = lane_center_current - (lane_width_current / 2.0)
                                        right_x_vehicle = lane_center_current + (lane_width_current / 2.0)
                                        calculated_lane_width = lane_width_current
                                    if now_time is not None:
                                        self.last_lane_filter_time = now_time
                                    
                                    # NEW: Adaptive thresholds based on path curvature
                                    
                                    # On curves (|curvature| > 0.1 1/m), lane positions change naturally
                                    # Use more lenient thresholds to avoid rejecting legitimate curve-induced changes
                                    if abs_curvature > 0.1:  # On a curve
                                        width_change_threshold = 1.5  # meters - much more lenient for curves (increased from 1.3m to 1.5m)
                                        center_shift_threshold = 1.2  # meters - more lenient for curves (increased from 0.8m to 1.2m)
                                        threshold_mode = "curve"
                                    else:  # On straight road
                                        width_change_threshold = 0.3  # meters - strict for straights (catches noise)
                                        center_shift_threshold = 0.2  # meters - strict for straights (catches noise)
                                        threshold_mode = "straight"
                                    
                                    # Detect significant lane width change (threshold depends on curvature)
                                    width_change = abs(lane_width_current - lane_width_previous)
                                    
                                    # Detect significant lane center shift (threshold depends on curvature)
                                    center_shift = abs(lane_center_current - lane_center_previous)
                                    
                                    # CRITICAL FIX: Skip instability check on first frame with previous data (frame 1)
                                    # On frame 1, this is the first comparison, and small changes are expected
                                    # due to normal perception variation. Only check instability from frame 2 onwards.
                                    skip_instability_check = (self.frame_count == 1)  # Skip on frame 1 only
                                    instability_breach = (
                                        width_change > width_change_threshold
                                        or center_shift > center_shift_threshold
                                    )
                                    if not skip_instability_check and detection_method == "cv" and instability_breach:
                                        self.cv_instability_breach_frames += 1
                                    elif detection_method == "cv":
                                        self.cv_instability_breach_frames = 0
                                    
                                    if not skip_instability_check and instability_breach:
                                        if detection_method == "segmentation":
                                            # Segmentation can have larger natural shifts without being wrong.
                                            # Accept the new detection to avoid freezing.
                                            left_lane_line_x = float(left_x_vehicle)
                                            right_lane_line_x = float(right_x_vehicle)
                                            self.previous_left_lane_x = left_x_vehicle
                                            self.previous_right_lane_x = right_x_vehicle
                                            logger.info(
                                                f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] Segmentation instability accepted "
                                                f"(width_change={width_change:.3f}m, center_shift={center_shift:.3f}m)"
                                            )
                                            if not using_stale_data:
                                                using_stale_data = False
                                                stale_data_reason = None
                                        elif detection_method == "cv" and self.cv_instability_breach_frames < 2:
                                            # For CV mode, require persistence before freezing to avoid latching on tiny one-frame overshoots.
                                            left_lane_line_x = float(left_x_vehicle)
                                            right_lane_line_x = float(right_x_vehicle)
                                            self.previous_left_lane_x = left_x_vehicle
                                            self.previous_right_lane_x = right_x_vehicle
                                            using_stale_data = False
                                            stale_data_reason = None
                                            logger.info(
                                                f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] CV instability pre-filter accepted "
                                                f"(count={self.cv_instability_breach_frames}, width_change={width_change:.3f}m, center_shift={center_shift:.3f}m)"
                                            )
                                        else:
                                            # Perception instability detected - use stale data to prevent control oscillations
                                            logger.warning(f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] ⚠️  PERCEPTION INSTABILITY DETECTED!")
                                            logger.warning(f"  Width change: {width_change:.3f}m (threshold: {width_change_threshold}m [{threshold_mode}])")
                                            logger.warning(f"  Center shift: {center_shift:.3f}m (threshold: {center_shift_threshold}m [{threshold_mode}])")
                                            logger.warning(f"  Path curvature: {path_curvature:.4f} 1/m (|curvature|={abs_curvature:.4f})")
                                            logger.warning("  Using stale data to prevent control oscillations")
                                            
                                            using_stale_data = True
                                            stale_data_reason = "perception_instability"
                                            reject_reason = reject_reason or stale_data_reason
                                            # Store actual detected values for debugging (even though we reject them)
                                            actual_detected_left_lane_x = float(left_x_vehicle)
                                            actual_detected_right_lane_x = float(right_x_vehicle)
                                            instability_width_change = width_change
                                            instability_center_shift = center_shift
                                            # Use stale values for control
                                            left_lane_line_x = float(self.previous_left_lane_x)
                                            right_lane_line_x = float(self.previous_right_lane_x)
                                            # CRITICAL FIX: Don't update previous values when instability detected
                                            # This allows recovery: next frame will compare against stale values
                                        # If next frame's detection is within thresholds vs stale values, recovery happens
                                    else:
                                        # Valid detection - use it (either first valid detection or recovery from instability)
                                        if using_stale_data and stale_data_reason == "perception_instability":
                                            logger.info(f"[Frame {self.frame_count}] [PERCEPTION VALIDATION] ✅ RECOVERED from perception instability!")
                                            logger.info(f"  Width change: {width_change:.3f}m (threshold: {width_change_threshold}m [{threshold_mode}])")
                                            logger.info(f"  Center shift: {center_shift:.3f}m (threshold: {center_shift_threshold}m [{threshold_mode}])")
                                            logger.info("  Accepting new detection and updating previous values")
                                        
                                        left_lane_line_x = float(left_x_vehicle)
                                        right_lane_line_x = float(right_x_vehicle)
                                        
                                        # Update previous values for next frame (enables recovery)
                                        self.previous_left_lane_x = left_x_vehicle
                                        self.previous_right_lane_x = right_x_vehicle
                                        if detection_method == "cv":
                                            self.cv_instability_breach_frames = 0
                                else:
                                    # First frame or no previous data - accept current detection
                                    if self.frame_count == 0:
                                        logger.debug(f"[Frame {self.frame_count}] [DEBUG] First frame - assigning values: left={left_x_vehicle:.3f}m, right={right_x_vehicle:.3f}m")
                                    left_lane_line_x = float(left_x_vehicle)
                                    right_lane_line_x = float(right_x_vehicle)
                                    if self.frame_count == 0:
                                        logger.debug(f"[Frame {self.frame_count}] [DEBUG] After assignment: left_lane_line_x={left_lane_line_x}, right_lane_line_x={right_lane_line_x}")
                                    
                                    # Update previous values for next frame
                                    self.previous_left_lane_x = left_x_vehicle
                                    self.previous_right_lane_x = right_x_vehicle
            except Exception as e:  # CHANGED: Catch ALL exceptions, not just AttributeError/TypeError/ValueError
                # If planner is a Mock or conversion fails, skip lane data calculation
                # This is acceptable in unit tests
                # CRITICAL: Log the exception so we can diagnose why coordinate conversion failed
                import traceback
                logger.error(f"[Frame {self.frame_count}] [COORD CONVERSION] Exception during coordinate conversion: {type(e).__name__}: {e}")
                logger.error(f"[Frame {self.frame_count}]   Traceback:\n{traceback.format_exc()}")
                logger.error(f"[Frame {self.frame_count}]   This means left_lane_line_x and right_lane_line_x will remain None (converted to 0.0 in recorder)")
                logger.error(f"[Frame {self.frame_count}]   If overlays look good, this is a bug - coordinate conversion should work!")
                
                # DEBUG: Log what we have
                logger.error(f"[Frame {self.frame_count}]   DEBUG: lane_coeffs type={type(lane_coeffs)}, len={len(lane_coeffs) if hasattr(lane_coeffs, '__len__') else 'N/A'}")
                if len(lane_coeffs) >= 2:
                    logger.error(f"[Frame {self.frame_count}]   DEBUG: lane_coeffs[0] type={type(lane_coeffs[0])}, shape={lane_coeffs[0].shape if hasattr(lane_coeffs[0], 'shape') else 'N/A'}")
                    logger.error(f"[Frame {self.frame_count}]   DEBUG: lane_coeffs[1] type={type(lane_coeffs[1])}, shape={lane_coeffs[1].shape if hasattr(lane_coeffs[1], 'shape') else 'N/A'}")
                logger.error(f"[Frame {self.frame_count}]   DEBUG: planner type={type(planner) if 'planner' in locals() else 'not defined'}")
                if 'planner' in locals():
                    logger.error(f"[Frame {self.frame_count}]   DEBUG: planner has image_height={hasattr(planner, 'image_height')}, image_width={hasattr(planner, 'image_width')}")
                    logger.error(f"[Frame {self.frame_count}]   DEBUG: planner has _convert_image_to_vehicle_coords={hasattr(planner, '_convert_image_to_vehicle_coords')}")
                
                # On first frame, try to use a fallback if we have valid coefficients
                if self.frame_count == 0:
                    logger.warning(f"[Frame {self.frame_count}] ⚠️  FIRST FRAME: Coordinate conversion failed but overlays look good!")
                    logger.warning(f"[Frame {self.frame_count}]   This suggests a bug in coordinate conversion, not perception")
                    # Don't set to None - leave as None so the check at line 1013 can catch it
                    # But log a warning so we know what happened
                pass
        elif num_lanes_detected == 1:
            # FIX: Handle single-lane-line detection case
            # When only 1 lane line is detected, estimate the other lane line based on standard lane width
            # CRITICAL: Check if we have valid coefficients (not None)
            valid_coeffs = [c for c in lane_coeffs if c is not None]
            if len(valid_coeffs) >= 1:
                try:
                    perception_cfg = self.config.get("perception", {}) if isinstance(self.config, dict) else {}
                    width_min = float(perception_cfg.get("lane_width_min_m", 1.0))
                    width_max = float(perception_cfg.get("lane_width_max_m", 10.0))
                    last_width = None
                    if self.previous_left_lane_x is not None and self.previous_right_lane_x is not None:
                        last_width = float(self.previous_right_lane_x - self.previous_left_lane_x)

                    planner = self.trajectory_planner.planner if hasattr(self.trajectory_planner, 'planner') else self.trajectory_planner
                    image_height = planner.image_height if hasattr(planner, 'image_height') else 480.0
                    image_width = planner.image_width if hasattr(planner, 'image_width') else 640.0
                    reference_lookahead = planner.lookahead_distance if hasattr(planner, 'lookahead_distance') else 8.0
                    
                    # T-PERC-SINGLE-LINE-FALLBACK (2026-12-03): `perception.single_line_completion`. legacy = the line read at a FIXED row 350 and converted with
                    # the planner's lookahead (20 m × the 0.875 scaling) as that row's depth, the other line 7.0 m away — on the three-lane road the right
                    # divider at +1.8 m read +6.59 m and the pair became (−0.41, +6.59), the recorded "7 m lane". lane_model = the same row, depth and
                    # conversion as the two-line path (the camera-model row of the road point D ahead, D = the ground-truth lookahead, no distance scaling
                    # for segmentation) and the lane model's lane width as the completion — the divider at +1.8 m, right of centre, 3.6 m → (−1.8, +1.8).
                    _single_mode = str(perception_cfg.get("single_line_completion", "legacy") or "legacy")
                    _skip_scaling = False
                    if _single_mode in ("lane_model", "lane_model_width"):
                        _D = geo.get('gt_lookahead_distance')
                        conversion_distance = float(_D) if _D is not None and float(_D) > 0 else float(reference_lookahead)
                        _row_model_single = self._camera_model_lookahead_row(geo, conversion_distance, image_height)
                        y_image_at_lookahead = float(_row_model_single) if _row_model_single is not None else 350
                        _skip_scaling = True
                    else:
                        # Evaluate single lane line at lookahead
                        y_image_at_lookahead = 350  # Within detected range
                        conversion_distance = reference_lookahead
                    single_lane_coeffs = valid_coeffs[0]  # Use first valid coefficient
                    single_x_image = np.polyval(single_lane_coeffs, y_image_at_lookahead)
                    
                    # Convert to vehicle coordinates
                    # Use Unity's reported horizontal FOV if available
                    camera_horizontal_fov = vehicle_state_dict.get('cameraHorizontalFOV')
                    if camera_horizontal_fov is None:
                        camera_horizontal_fov = vehicle_state_dict.get('camera_horizontal_fov', None)
                    
                    single_x_vehicle, _ = planner._convert_image_to_vehicle_coords(
                        single_x_image, y_image_at_lookahead, lookahead_distance=conversion_distance,
                        horizontal_fov_override=camera_horizontal_fov if camera_horizontal_fov and camera_horizontal_fov > 0 else None,
                        skip_distance_scaling=_skip_scaling,
                    )
                    
                    # Estimate other lane based on last known width when available
                    standard_lane_width = 7.0  # meters (legacy: the single-lane 7.2 m road's width)
                    if _single_mode in ("lane_model", "lane_model_width"):
                        _lm_w = getattr(getattr(self, '_lane_model', None), 'lane_width_m', None)
                        if _lm_w is not None and 1.0 <= float(_lm_w) <= 10.0:
                            standard_lane_width = float(_lm_w)
                            if _single_mode == "lane_model_width":
                                # A transient two-line fit during a change can
                                # span two lanes. Do not perpetuate that width
                                # when completing one observed boundary.
                                last_width = None
                    
                    # Determine if detected lane is left or right based on position relative to image center
                    image_center_x = image_width / 2.0
                    is_left_lane = single_x_image < image_center_x
                    left_lane_line_x, right_lane_line_x = estimate_single_lane_pair(
                        single_x_vehicle=single_x_vehicle,
                        is_left_lane=is_left_lane,
                        last_width=last_width,
                        default_width=standard_lane_width,
                        width_min=width_min,
                        width_max=width_max,
                    )
                    
                    logger.warning(f"[SINGLE LANE] Only 1 lane line detected. Detected at x={single_x_vehicle:.3f}m. "
                                 f"Estimated: left={left_lane_line_x:.3f}m, right={right_lane_line_x:.3f}m "
                                 f"(last_width={last_width}, bounds=({width_min}-{width_max}))")
                except (AttributeError, TypeError, ValueError) as e:
                    logger.warning(f"[SINGLE LANE] Failed to process single lane line: {e}")
                    # Leave as 0.0 (default)
                    pass
            else:
                # num_lanes_detected = 1 but no valid coefficients - detection failed
                logger.warning(f"[SINGLE LANE] num_lanes_detected=1 but no valid coefficients! "
                             f"lane_coeffs={lane_coeffs}. Detection may have failed.")
                # Leave as 0.0 (default)
        
        # CRITICAL FIX: If both lanes are 0.0 (perception failed), set to None
        # This ensures reference_point will be None, preventing movement
        if left_lane_line_x is not None and right_lane_line_x is not None:
            if abs(left_lane_line_x) < 0.001 and abs(right_lane_line_x) < 0.001:
                logger.warning("[PERCEPTION] Perception failed (both lanes = 0.0) - setting to None to prevent movement")
                left_lane_line_x = None
                right_lane_line_x = None

        return {
            'left_lane_line_x': left_lane_line_x,
            'right_lane_line_x': right_lane_line_x,
            'using_stale_data': using_stale_data,
            'stale_data_reason': stale_data_reason,
            'reject_reason': reject_reason,
            'clamp_events': clamp_events,
            'left_jump_magnitude': left_jump_magnitude,
            'right_jump_magnitude': right_jump_magnitude,
            'jump_threshold_used': jump_threshold_used,
            'actual_detected_left_lane_x': actual_detected_left_lane_x,
            'actual_detected_right_lane_x': actual_detected_right_lane_x,
            'instability_width_change': instability_width_change,
            'instability_center_shift': instability_center_shift,
            # Pass through geometry fields needed by downstream
            'current_speed': geo['current_speed'],
            'current_path_curvature': geo['current_path_curvature'],
            'current_path_curvature_map_signed': geo.get('current_path_curvature_map_signed', geo['current_path_curvature']),
            'preview_curvature_abs': geo['preview_curvature_abs'],
            'preview_curvature_signed': geo.get('preview_curvature_signed'),
            'preview_entry_source': geo['preview_entry_source'],
            'distance_to_curve_start_m': geo['distance_to_curve_start_m'],
            'time_to_curve_s': geo.get('time_to_curve_s'),
            'current_curve_progress_ratio': geo.get('current_curve_progress_ratio'),
            'curvature_horizon_signed': geo.get('curvature_horizon_signed'),
            'curvature_horizon_distances': geo.get('curvature_horizon_distances'),
            'curve_phase_diag': geo['curve_phase_diag'],
            'curve_intent': geo['curve_intent'],
            'curve_intent_raw': geo['curve_intent_raw'],
            'curve_intent_state': geo['curve_intent_state'],
            'curve_intent_term_preview': geo['curve_intent_term_preview'],
            'curve_intent_term_path': geo['curve_intent_term_path'],
            'curve_intent_term_rise': geo['curve_intent_term_rise'],
            'curvature_rise_abs': geo['curvature_rise_abs'],
            'base_reference_lookahead': geo['base_reference_lookahead'],
            'reference_lookahead': geo['reference_lookahead'],
            'reference_lookahead_diag': geo['reference_lookahead_diag'],
            'dynamic_horizon_diag': geo['dynamic_horizon_diag'],
            'speed_limit': geo['speed_limit'],
            'speed_limit_preview': geo['speed_limit_preview'],
            'speed_limit_preview_distance': geo['speed_limit_preview_distance'],
            'speed_limit_preview_min_distance': geo['speed_limit_preview_min_distance'],
            'speed_limit_preview_mid': geo['speed_limit_preview_mid'],
            'speed_limit_preview_mid_distance': geo['speed_limit_preview_mid_distance'],
            'speed_limit_preview_mid_min_distance': geo['speed_limit_preview_mid_min_distance'],
            'speed_limit_preview_long': geo['speed_limit_preview_long'],
            'speed_limit_preview_long_distance': geo['speed_limit_preview_long_distance'],
            'speed_limit_preview_long_min_distance': geo['speed_limit_preview_long_min_distance'],
            'curvature_primary_abs': geo['curvature_primary_abs'],
            'curvature_primary_source': geo['curvature_primary_source'],
            'curvature_map_abs': geo['curvature_map_abs'],
            'curvature_gt_abs': geo['curvature_gt_abs'],
            'curvature_lane_context_abs': geo['curvature_lane_context_abs'],
            'curvature_preview_abs': geo['curvature_preview_abs'],
            'curvature_source_diverged': geo['curvature_source_diverged'],
            'curvature_map_authority_lost': geo['curvature_map_authority_lost'],
            'curvature_source_divergence_abs': geo['curvature_source_divergence_abs'],
            'curvature_selection_reason': geo['curvature_selection_reason'],
            'map_health_ok': geo['map_health_ok'],
            'track_match_ok': geo['track_match_ok'],
            'map_segment_lookup_success_rate': geo['map_segment_lookup_success_rate'],
            'map_teleport_skip_count': geo['map_teleport_skip_count'],
            'map_odometer_jump_rate': geo['map_odometer_jump_rate'],
        }

    def _pf_score_perception_health(self, pr: dict, gated: dict, fv: dict) -> dict:
        """Score perception health and update state. Returns health dict."""
        lane_coeffs = pr['lane_coeffs']
        num_lanes_detected = pr['num_lanes_detected']
        using_stale_data = gated['using_stale_data']
        stale_data_reason = gated['stale_data_reason']
        clamp_events = gated['clamp_events']
        camera_8m_screen_y = None  # re-read from self state (not available here directly)

        # Record perception output with diagnostic fields
        # NEW: Perception health monitoring
        # Track detection quality (good = 2+ lanes detected)
        is_good_detection = num_lanes_detected >= 2
        timestamp_frozen = False
        
        # NEW: Check events that affect health score.
        bad_events = []
        managed_events = []
        
        # Check 1: Insufficient lanes
        if not is_good_detection:
            bad_events.append("insufficient_lanes")
        
        # Check 2: Extreme polynomial coefficients (if we have coefficients)
        # CRITICAL: Only check where we actually use the polynomial (lookahead distance)
        # Don't check top of image (y=0) - extrapolation there can be extreme on curves
        if lane_coeffs is not None and len(lane_coeffs) >= 2:
            # Get image dimensions (try to get from planner, fallback to defaults)
            try:
                planner = self.trajectory_planner.planner if hasattr(self.trajectory_planner, 'planner') else self.trajectory_planner
                image_height = planner.image_height if hasattr(planner, 'image_height') else 480.0
                image_width = planner.image_width if hasattr(planner, 'image_width') else 640.0
            except:
                image_height = 480.0
                image_width = 640.0
            
            # Get lookahead y position - use camera_8m_screen_y if available (extracted earlier in _process_frame)
            # Otherwise use middle of image as fallback
            if camera_8m_screen_y is not None and camera_8m_screen_y > 0:
                health_y_image_at_lookahead = int(camera_8m_screen_y)
            else:
                # Fallback: Use middle of image (typical lookahead position)
                health_y_image_at_lookahead = int(image_height * 0.7)  # Bottom 30% of image
            
            # Only check at lookahead distance and bottom (where we actually use the polynomial)
            # Only check at lookahead distance (where we actually use the polynomial)
            # Don't check bottom - missing dashed lines can cause incorrect extrapolation there
            health_check_y_positions = [health_y_image_at_lookahead]
            
            # Use same thresholds as validation
            health_max_reasonable_x = image_width * 2.5
            health_min_reasonable_x = -image_width * 1.5
            
            for lane_idx, lane_coeffs_item in enumerate(lane_coeffs):
                # Check if lane_coeffs_item is a valid array (not None, not a scalar)
                if lane_coeffs_item is not None:
                    # Convert to numpy array if needed and check shape
                    lane_coeffs_array = np.asarray(lane_coeffs_item)
                    if lane_coeffs_array.ndim == 1 and len(lane_coeffs_array) >= 3:
                        for y_check in health_check_y_positions:
                            x_eval = lane_coeffs_array[0] * y_check * y_check + lane_coeffs_array[1] * y_check + lane_coeffs_array[2]
                            if x_eval < health_min_reasonable_x or x_eval > health_max_reasonable_x:
                                bad_events.append("extreme_coefficients")
                                break
                        if "extreme_coefficients" in bad_events:
                            break
        
        # Check 3: Using stale data.
        # Treat dashed-line visibility fallback as managed behavior (informational),
        # not a hard health failure, unless additional bad events are present.
        if using_stale_data:
            managed_visibility_fallback = False
            if stale_data_reason in {"left_lane_low_visibility", "right_lane_low_visibility"}:
                managed_visibility_fallback = True
            if not managed_visibility_fallback and clamp_events:
                managed_visibility_fallback = any(
                    ev in {"left_lane_lookahead_low_visibility", "right_lane_lookahead_low_visibility"}
                    for ev in clamp_events
                )
            if not managed_visibility_fallback:
                bad_events.append("stale_data")
            else:
                managed_events.append("managed_visibility_fallback")
        
        # Track most recent bad events for UI visibility when health lags.
        if bad_events:
            self.last_perception_bad_events = list(bad_events)

        # Track health: good detection AND no hard bad events = truly good
        is_truly_good = is_good_detection and len(bad_events) == 0
        
        # DEBUG: Log health monitoring on early frames to diagnose issues
        if self.frame_count <= 5:
            logger.debug(f"[Frame {self.frame_count}] [HEALTH DEBUG] is_good_detection={is_good_detection}, num_lanes={num_lanes_detected}, bad_events={bad_events}, is_truly_good={is_truly_good}")
        
        self.perception_health_history.append(is_truly_good)
        if len(self.perception_health_history) > self.perception_health_history_size:
            self.perception_health_history.pop(0)
        
        # Update consecutive bad detection frames
        if is_truly_good:
            self.consecutive_bad_detection_frames = 0
        else:
            self.consecutive_bad_detection_frames += 1
            # DEBUG: Log why frame is marked as bad
            if self.frame_count <= 5:
                logger.debug(f"[Frame {self.frame_count}] [HEALTH DEBUG] Frame marked as BAD: consecutive_bad={self.consecutive_bad_detection_frames}, is_good_detection={is_good_detection}, bad_events={bad_events}")
        
        # Calculate health score (fraction of recent frames with truly good detection)
        # NEW: Penalize frames with bad events even if detection rate is good
        if len(self.perception_health_history) > 0:
            good_detection_count = sum(self.perception_health_history)
            base_score = good_detection_count / len(self.perception_health_history)
            
            # Apply immediate penalties for current-frame events.
            # Hard failures penalize strongly; managed visibility fallback penalizes lightly.
            hard_penalty = min(0.3, len(bad_events) * 0.1)
            managed_penalty = min(0.06, len(managed_events) * 0.02)
            penalty = hard_penalty + managed_penalty
            self.perception_health_score = max(0.0, base_score - penalty)
        else:
            self.perception_health_score = 1.0 if len(bad_events) == 0 else 0.7
        
        # Determine health status
        if self.perception_health_score >= 0.9:
            self.perception_health_status = "healthy"
        elif self.perception_health_score >= 0.7:
            self.perception_health_status = "degraded"
        elif self.perception_health_score >= 0.5:
            self.perception_health_status = "poor"
        else:
            self.perception_health_status = "critical"

        recent_bad_events = None
        if not bad_events and self.perception_health_status != "healthy":
            recent_bad_events = getattr(self, "last_perception_bad_events", None)
        
        # Log health degradation warnings
        if self.consecutive_bad_detection_frames >= 10 and self.consecutive_bad_detection_frames % 10 == 0:
            logger.warning(f"[Frame {self.frame_count}] ⚠️  Perception health degraded: {self.consecutive_bad_detection_frames} consecutive bad frames, "
                         f"health score: {self.perception_health_score:.2f} ({self.perception_health_status})")

        # Fallback: if lane positions are missing but we have previous values, use stale data
        # This prevents left/right/width from collapsing to 0.0 when validation rejects positions.
        left_lane_line_x = gated['left_lane_line_x']
        right_lane_line_x = gated['right_lane_line_x']
        using_stale_data = gated['using_stale_data']
        stale_data_reason = gated['stale_data_reason']
        reject_reason = gated['reject_reason']
        if (left_lane_line_x is None or right_lane_line_x is None) and \
           hasattr(self, 'previous_left_lane_x') and hasattr(self, 'previous_right_lane_x') and \
           self.previous_left_lane_x is not None and self.previous_right_lane_x is not None:
            using_stale_data = True
            stale_data_reason = stale_data_reason or "missing_lane_positions"
            reject_reason = reject_reason or stale_data_reason
            clamp_events.append("missing_lane_positions")
            left_lane_line_x = float(self.previous_left_lane_x)
            right_lane_line_x = float(self.previous_right_lane_x)
            logger.warning(
                f"[Frame {self.frame_count}] Using STALE perception data (reason: {stale_data_reason}) - "
                "lane positions missing after validation"
            )

        return {
            'bad_events': bad_events,
            'managed_events': managed_events,
            'is_truly_good': is_truly_good,
            'recent_bad_events': recent_bad_events,
            'timestamp_frozen': timestamp_frozen,
            # Potentially updated lane positions (from fallback stale logic)
            'left_lane_line_x': left_lane_line_x,
            'right_lane_line_x': right_lane_line_x,
            'using_stale_data': using_stale_data,
            'stale_data_reason': stale_data_reason,
            'reject_reason': reject_reason,
            'clamp_events': clamp_events,
        }

    def _pf_build_perception_output(self, pr: dict, gated: dict, health: dict, timestamp: float) -> PerceptionOutput:
        """Construct PerceptionOutput dataclass. Returns PerceptionOutput."""
        lane_coeffs = pr['lane_coeffs']
        confidence = pr['confidence']
        detection_method = pr['detection_method']
        num_lanes_detected = pr['num_lanes_detected']
        fit_points_left = pr['fit_points_left']
        fit_points_right = pr['fit_points_right']
        segmentation_mask_png = pr['segmentation_mask_png']
        # Use health's (potentially updated) lane positions
        left_lane_line_x = health['left_lane_line_x']
        right_lane_line_x = health['right_lane_line_x']
        using_stale_data = health['using_stale_data']
        stale_data_reason = health['stale_data_reason']
        reject_reason = health['reject_reason']
        clamp_events = health['clamp_events']
        bad_events = health['bad_events']
        recent_bad_events = health['recent_bad_events']
        timestamp_frozen = health['timestamp_frozen']
        # These only come from gated (not updated by health)
        left_jump_magnitude = gated['left_jump_magnitude']
        right_jump_magnitude = gated['right_jump_magnitude']
        jump_threshold_used = gated['jump_threshold_used']
        actual_detected_left_lane_x = gated['actual_detected_left_lane_x']
        actual_detected_right_lane_x = gated['actual_detected_right_lane_x']
        instability_width_change = gated['instability_width_change']
        instability_center_shift = gated['instability_center_shift']

        # ── Blind perception detection ──────────────────────────────────
        # Check if both lane positions are zero/None (no usable detection).
        # CRITICAL: Use the final lane positions (left_lane_line_x / right_lane_line_x),
        # NOT actual_detected_* which is only populated on *rejected* detections.
        # actual_detected_* stays None when detection is accepted normally, which
        # was incorrectly triggering blind mode on every valid frame.
        _left_det = left_lane_line_x
        _right_det = right_lane_line_x
        _is_no_detection = (
            (_left_det is None or abs(_left_det) < 1e-6)
            and (_right_det is None or abs(_right_det) < 1e-6)
        )
        if _is_no_detection:
            self.consecutive_no_detection_frames += 1
        else:
            self.consecutive_no_detection_frames = 0

        from tools.scoring_registry import PERCEPTION_BLIND_CONSECUTIVE_GATE
        self.perception_blind = (
            self.consecutive_no_detection_frames >= PERCEPTION_BLIND_CONSECUTIVE_GATE
        )
        if self.perception_blind:
            if "blind_no_detection" not in bad_events:
                bad_events.append("blind_no_detection")
            # Force stale fallback so the controller uses last good values
            if not using_stale_data and self.previous_left_lane_x is not None:
                using_stale_data = True
                stale_data_reason = "no_detection"
                left_lane_line_x = self.previous_left_lane_x
                right_lane_line_x = self.previous_right_lane_x
            if self.consecutive_no_detection_frames % 30 == 0:
                logger.warning(
                    f"[Frame {self.frame_count}] ⚠️  Perception BLIND: "
                    f"{self.consecutive_no_detection_frames} consecutive frames "
                    f"with no lane detection"
                )

        # CRITICAL: Update last_timestamp at the END of processing (after all timestamp comparisons)
        self.last_timestamp = timestamp

        perception_output = PerceptionOutput(
            timestamp=timestamp,
            lane_line_coefficients=np.array([c for c in lane_coeffs if c is not None]) if any(c is not None for c in lane_coeffs) else None,
            confidence=confidence,
            detection_method=detection_method,
            num_lanes_detected=num_lanes_detected,
            num_lines_detected=getattr(self.perception, "last_num_lines_detected", None),   # 2026-12-03: line candidates in the mask (nearest_pair)
            left_lane_line_x=left_lane_line_x,
            right_lane_line_x=right_lane_line_x,
            # Diagnostic fields for tracking stale data usage
            using_stale_data=using_stale_data,
            stale_data_reason=stale_data_reason,
            left_jump_magnitude=left_jump_magnitude,
            right_jump_magnitude=right_jump_magnitude,
            jump_threshold=jump_threshold_used,
            # NEW: Diagnostic fields for perception instability
            actual_detected_left_lane_x=actual_detected_left_lane_x,
            actual_detected_right_lane_x=actual_detected_right_lane_x,
            instability_width_change=instability_width_change,
            instability_center_shift=instability_center_shift,
            # NEW: Perception health monitoring fields
            consecutive_bad_detection_frames=self.consecutive_bad_detection_frames,
            perception_health_score=self.perception_health_score,
            perception_health_status=self.perception_health_status,
            perception_bad_events=bad_events if bad_events else None,
            perception_bad_events_recent=recent_bad_events,
            perception_timestamp_frozen=timestamp_frozen,
            perception_clamp_events=clamp_events if clamp_events else None,
            perception_blind=self.perception_blind,
            consecutive_no_detection_frames=self.consecutive_no_detection_frames,
            reject_reason=finalize_reject_reason(reject_reason, stale_data_reason, clamp_events),
            # NEW: Points used for polynomial fitting (for debug visualization)
            fit_points_left=fit_points_left,
            fit_points_right=fit_points_right,
            segmentation_mask_png=segmentation_mask_png
        )
        return perception_output

    def _pf_run_speed_governor(self, pr: dict, gated: dict, vehicle_state_dict: dict, timestamp: float) -> dict:
        """Run speed governor and compute target speed. Returns gov dict."""
        lane_coeffs = pr['lane_coeffs']
        confidence = pr['confidence']
        current_speed = gated['current_speed']
        reference_lookahead = gated['reference_lookahead']
        using_stale_data = gated['using_stale_data']
        # These come from geo (passed through gated passthrough fields)
        curve_intent = gated.get('curve_intent', 0.0)
        speed_limit = gated.get('speed_limit', 0.0)
        dynamic_horizon_diag = gated.get('dynamic_horizon_diag', {})

        # --- Input preparation (single-owner curvature contract) ---
        path_curvature_raw = float(gated.get('curvature_primary_abs', 0.0) or 0.0)
        path_curvature_source = str(gated.get('curvature_primary_source', 'lane_context') or 'lane_context')
        path_curvature_smoothed = self._smooth_path_curvature(
            float(path_curvature_raw),
            current_speed,
            timestamp,
        )
        path_curvature = (
            path_curvature_smoothed
            if self.curvature_smoothing_enabled
            else path_curvature_raw
        )
        max_lateral_accel = self.trajectory_config.get('max_lateral_accel', 2.5)
        min_curve_speed = self.trajectory_config.get('min_curve_speed', 0.0)
        curvature_bins = self.trajectory_config.get('curvature_bins', None)
        if isinstance(path_curvature, (int, float)):
            max_lateral_accel, min_curve_speed = select_curvature_bin_limits(
                abs(path_curvature),
                curvature_bins,
                max_lateral_accel,
                min_curve_speed,
            )

        # Preview curvature stays secondary/anticipatory.
        preview_curvature = float(
            gated.get('curvature_preview_abs', gated.get('preview_curvature_abs', 0.0)) or 0.0
        )
        if preview_curvature <= 0.0:
            preview_curvature = None

        # Use perception horizon (lookahead_distance from config) for guardrail,
        # not the control reference_lookahead
        perception_horizon_m = float(self.trajectory_config.get('lookahead_distance', 20.0))

        # Stale perception speed hold: don't accelerate when blind
        if using_stale_data:
            self.consecutive_stale_frames += 1
        else:
            self.consecutive_stale_frames = 0
        effective_track_limit, stale_speed_hold_active = stale_speed_hold_limit(
            self.original_target_speed, current_speed, self.consecutive_stale_frames, self.stale_speed_hold_threshold,
            enabled=getattr(self, 'stale_speed_hold_enabled', True),
        )

        # --- Velocity profile lookup (if available) ---
        profile_speed = profile_accel_mps2 = None
        if (
            self._velocity_profiler_enabled
            and self._velocity_profiler is not None
            and self._velocity_profile is not None
        ):
            profile_speed, profile_accel_mps2 = self._velocity_profiler.lookup_speed_and_accel(
                self._velocity_profile, self._track_odometer_m
            )
        # Posted-limit ceiling at the car's station (NaN when the switch is off or the track posts none).
        profile_posted_limit = float('nan')
        if (
            self._velocity_profiler_enabled
            and self._velocity_profiler is not None
            and self._velocity_profile is not None
        ):
            profile_posted_limit = self._velocity_profiler.lookup_limit(
                self._velocity_profile, self._track_odometer_m
            )

        self.last_speed_for_injection = float(current_speed) if isinstance(current_speed, (int, float)) else 0.0
        # --- Speed Governor: single call replaces 12 serial suppression layers ---
        gov_output: SpeedGovernorOutput = self.speed_governor.compute_target_speed(
            track_speed_limit=effective_track_limit,
            curvature=float(path_curvature) if isinstance(path_curvature, (int, float)) else 0.0,
            preview_curvature=float(preview_curvature) if preview_curvature is not None else None,
            perception_horizon_m=perception_horizon_m,
            current_speed=float(current_speed),
            timestamp=float(timestamp) if timestamp is not None else 0.0,
            confidence=float(confidence) if isinstance(confidence, (int, float)) else None,
            curve_intent=float(curve_intent),
            curve_intent_state=str(gated.get('curve_intent_state', 'STRAIGHT') or 'STRAIGHT'),
            curve_rise=float(gated.get('curvature_rise_abs', 0.0) or 0.0),
            turn_feasibility_speed_limit_mps=self._last_turn_feasibility_speed_limit_mps,
            turn_feasibility_infeasible=bool(self._last_turn_feasibility_infeasible),
            distance_to_curve=(
                float(gated.get("distance_to_curve_start_m"))
                if isinstance(gated.get("distance_to_curve_start_m"), (int, float))
                and np.isfinite(float(gated.get("distance_to_curve_start_m")))
                else None
            ),
            curve_local_state=str(
                pr.get(
                    "curve_local_state",
                    gated.get("curve_local_state", "STRAIGHT"),
                )
                or "STRAIGHT"
            ),
            curve_local_gate_weight=float(
                pr.get(
                    "reference_lookahead_local_gate_weight",
                    gated.get("reference_lookahead_local_gate_weight", 0.0),
                )
                or 0.0
            ),
            local_curve_reference_active=bool(
                pr.get(
                    "local_curve_reference_active",
                    gated.get("local_curve_reference_active", False),
                )
            ),
            profile_speed=profile_speed,
            profile_accel_mps2=profile_accel_mps2,
            profile_shadow_mode=self._velocity_profiler_shadow_mode,
        )

        adjusted_target_speed = gov_output.target_speed
        target_speed_final = adjusted_target_speed
        base_speed = float(self.original_target_speed)
        target_speed_planned = gov_output.planned_speed
        planned_accel = gov_output.planned_accel
        # Grade compensation for speed planning (Step 3):
        # Adjust planned accel to account for gravity.
        # On downhill (grade<0), gravity assists → effective decel is weaker,
        # so we subtract gravity offset to command more braking.
        _grade = self._smoothed_grade
        if planned_accel is not None:
            planned_accel = planned_accel + planner_grade_offset_mps2(
                _grade, self._grade_ff_gain, bool(getattr(self, '_grade_reference_offset_enabled', True)))
        target_speed_ramp_active = False
        target_speed_slew_active = False
        curve_intent_speed_guardrail_active = False
        curve_intent_speed_guardrail_cap_mps = float(
            self.trajectory_config.get("curve_intent_speed_guardrail_cap_mps", 7.0)
        )
        curve_intent_speed_guardrail_intent_min = float(
            self.trajectory_config.get("curve_intent_speed_guardrail_intent_min", 0.55)
        )
        curve_intent_speed_guardrail_confidence_max = float(
            self.trajectory_config.get("curve_intent_speed_guardrail_confidence_max", 0.55)
        )
        curve_intent_speed_guardrail_confidence = (
            float(confidence) if isinstance(confidence, (int, float)) else float("nan")
        )
        lateral_cfg = self.control_config.get("lateral", {})
        curve_intent_startup_ignore_frames = int(
            lateral_cfg.get("curve_intent_startup_ignore_frames", 0)
        )
        curve_intent_distance_headway_s = float(
            lateral_cfg.get("curve_intent_arm_distance_time_headway_s", 999.0)
        )
        curve_intent_distance_min_m = float(
            lateral_cfg.get("curve_intent_arm_distance_min_m", 0.0)
        )
        curve_intent_distance_max_m = float(
            lateral_cfg.get("curve_intent_arm_distance_max_m", 1000000.0)
        )
        curve_intent_rearm_hysteresis = float(
            lateral_cfg.get("curve_intent_rearm_exit_hysteresis", 0.0)
        )
        distance_to_curve_start_m = gated.get("distance_to_curve_start_m")
        if isinstance(distance_to_curve_start_m, (int, float)) and np.isfinite(
            float(distance_to_curve_start_m)
        ):
            curve_intent_distance_horizon_m = float(
                np.clip(
                    max(0.0, float(current_speed)) * max(0.0, curve_intent_distance_headway_s),
                    max(0.0, curve_intent_distance_min_m),
                    max(max(0.0, curve_intent_distance_min_m), curve_intent_distance_max_m),
                )
            )
            curve_intent_distance_ready = bool(
                float(distance_to_curve_start_m)
                <= (curve_intent_distance_horizon_m + max(0.0, curve_intent_rearm_hysteresis))
            )
        else:
            curve_intent_distance_horizon_m = -1.0
            curve_intent_distance_ready = True
        curve_intent_state_norm = str(gated.get("curve_intent_state", "STRAIGHT") or "STRAIGHT").strip().upper()
        curve_intent_state_active = bool(curve_intent_state_norm in {"ENTRY", "COMMIT"})
        curve_intent_startup_lockout = bool(
            int(self.frame_count) <= max(0, int(curve_intent_startup_ignore_frames))
        )
        curve_cap_authority_active = bool(
            self.speed_governor.config.curve_cap_enabled
            and not self.speed_governor.config.curve_cap_shadow_mode
        )
        if (
            bool(self.trajectory_config.get("curve_intent_speed_guardrail_enabled", True))
            and str(self.trajectory_config.get("speed_owner_mode", "legacy_chain")) != "unified_profile"   # retired proxy in unified mode
            and not curve_cap_authority_active
        ):
            confidence_low = (
                not np.isfinite(curve_intent_speed_guardrail_confidence)
                or curve_intent_speed_guardrail_confidence < curve_intent_speed_guardrail_confidence_max
            )
            if (
                curve_intent >= curve_intent_speed_guardrail_intent_min
                and curve_intent_state_active
                and curve_intent_distance_ready
                and not curve_intent_startup_lockout
                and confidence_low
                and curve_intent_speed_guardrail_cap_mps > 0.0
            ):
                adjusted_target_speed = min(
                    float(adjusted_target_speed),
                    float(curve_intent_speed_guardrail_cap_mps),
                )
                curve_intent_speed_guardrail_active = True
                target_speed_final = adjusted_target_speed

        # Posted-limit BACKSTOP (T-LONG-POSTED-LIMIT-NOT-IN-TARGET, 2026-11-08): the profile owns the posted limit from the
        # track YAML; Unity's at-car posted limit is only a safety net for a YAML/Unity disagreement. Expected to bind on
        # 0 % of frames — lint `posted_limit_in_target` WARNs when it does.
        posted_limit_backstop_bound = False
        if self._posted_limit_ceiling and isinstance(speed_limit, (int, float)) and float(speed_limit) > 0.0:
            if float(target_speed_final) > float(speed_limit) + 0.05:
                posted_limit_backstop_bound = True
            target_speed_final = min(float(target_speed_final), float(speed_limit))
            adjusted_target_speed = min(float(adjusted_target_speed), float(speed_limit))
        # T-LC-DESIGN-SPEED-RAMPING (2026-11-26): what this chain settles at HERE with no lead — the UN-held target under the BASE profile
        # and the posted limit. `adjusted_target_speed` is none of that behind a lead (lead-rebuilt profile, planner ramp) or under the
        # stale-perception hold; the lane-change planner's free-flow speed reads this key (`behavior.lane_change.free_flow_speed_source`).
        base_profile_speed = None
        if (
            self._velocity_profiler_enabled
            and not self._velocity_profiler_shadow_mode
            and self._velocity_profiler is not None
            and self._velocity_profile_base is not None
        ):
            base_profile_speed = self._velocity_profiler.lookup_speed(self._velocity_profile_base, self._track_odometer_m)
        free_flow_target = free_flow_target_speed(
            self.trajectory_config, self.original_target_speed, base_profile_speed,
            speed_limit if self._posted_limit_ceiling and isinstance(speed_limit, (int, float)) else None,
        )
        _active_lim = gov_output.active_limiter if gov_output.active_limiter not in (None, '', 'none') else None
        if posted_limit_backstop_bound:
            speed_owner_binding = 'posted_limit_backstop'
        elif curve_intent_speed_guardrail_active:
            speed_owner_binding = 'guardrail'
        elif (
            _active_lim == 'profile'
            and np.isfinite(profile_posted_limit)
            and profile_speed is not None
            and abs(float(profile_speed) - float(profile_posted_limit)) <= 0.01
            and float(profile_posted_limit) < float(self.original_target_speed) - 0.01
        ):
            speed_owner_binding = 'posted_limit'       # the profile's value IS the posted ceiling here (equality), not a curvature speed
        elif _active_lim is not None:
            speed_owner_binding = _active_lim
        elif gov_output.planned_speed is not None and float(gov_output.planned_speed) < float(gov_output.target_speed) - 0.05:
            speed_owner_binding = 'planner_ramp'
        else:
            speed_owner_binding = 'target_limit'

        # Telemetry compatibility: legacy variables for HDF5 recording
        curve_speed_limit = gov_output.comfort_speed if gov_output.comfort_speed < 1e6 else None
        curve_preview_speed_limit = gov_output.preview_speed
        steering_speed_guard_active = False
        

        # Horizon guardrail diagnostics from governor
        speed_horizon_guardrail_diag = {}
        for k, v in gov_output.horizon_diag.items():
            if k.startswith('diag_speed_horizon_guardrail_'):
                speed_horizon_guardrail_diag[k] = float(v) if isinstance(v, (int, float)) else float('nan')
        if not speed_horizon_guardrail_diag:
            speed_horizon_guardrail_diag = {
                'diag_speed_horizon_guardrail_active': 1.0 if gov_output.horizon_guardrail_active else 0.0,
                'diag_speed_horizon_guardrail_margin_m': gov_output.horizon_guardrail_margin_m,
                'diag_speed_horizon_guardrail_horizon_m': gov_output.effective_horizon_m,
                'diag_speed_horizon_guardrail_time_headway_s': self.speed_governor.config.horizon_guardrail_time_headway_s,
                'diag_speed_horizon_guardrail_margin_buffer_m': self.speed_governor.config.horizon_guardrail_margin_m,
                'diag_speed_horizon_guardrail_allowed_speed_mps': gov_output.horizon_speed if gov_output.horizon_speed is not None else float('nan'),
                'diag_speed_horizon_guardrail_target_speed_before_mps': float(self.original_target_speed),
                'diag_speed_horizon_guardrail_target_speed_after_mps': adjusted_target_speed,
            }

        if adjusted_target_speed < base_speed and self.frame_count % 30 == 0:
            curve_speed = None
            if isinstance(path_curvature, (int, float)) and abs(path_curvature) > 1e-6 and max_lateral_accel > 0:
                curve_speed = (max_lateral_accel / abs(path_curvature)) ** 0.5
                if min_curve_speed > 0:
                    curve_speed = max(curve_speed, min_curve_speed)
            logger.info(
                f"[Frame {self.frame_count}] Speed limit applied: "
                f"base={base_speed:.2f} m/s, "
                f"map_limit={float(speed_limit) if speed_limit else 0.0:.2f} m/s, "
                f"curve_limit={curve_speed:.2f} m/s"
                if curve_speed is not None
                else f"[Frame {self.frame_count}] Speed limit applied: "
                     f"base={base_speed:.2f} m/s, "
                     f"map_limit={float(speed_limit) if speed_limit else 0.0:.2f} m/s"
            )
        
        # Log speed adjustment if health is degraded
        if self.perception_health_status != "healthy" and self.frame_count % 30 == 0:  # Log every second
            logger.warning(f"[Frame {self.frame_count}] ⚠️  Perception health-based speed reduction: "
                         f"{self.perception_health_status} -> target speed: {adjusted_target_speed:.2f} m/s "
                         f"(original: {self.original_target_speed:.2f} m/s)")

        # Phase 2 integration: pass effective horizon policy into trajectory generation.
        gov_horizon_m = gov_output.effective_horizon_m if gov_output.effective_horizon_m > 0 else float(
            dynamic_horizon_diag.get("diag_dynamic_effective_horizon_m", reference_lookahead)
        )
        gov_horizon_applied = 1.0 if gov_output.horizon_guardrail_active else float(
            dynamic_horizon_diag.get("diag_dynamic_effective_horizon_applied", 0.0)
        )
        vehicle_state_dict["dynamicEffectiveHorizonMeters"] = gov_horizon_m
        vehicle_state_dict["dynamic_effective_horizon_m"] = gov_horizon_m
        vehicle_state_dict["dynamicEffectiveHorizonApplied"] = gov_horizon_applied
        vehicle_state_dict["dynamic_effective_horizon_applied"] = gov_horizon_applied

        return {
            'gov_output': gov_output,
            'adjusted_target_speed': adjusted_target_speed,
            'target_speed_final': target_speed_final,
            'governor_target_speed_mps': adjusted_target_speed,
            'free_flow_target_speed_mps': free_flow_target,
            'planned_accel': planned_accel,
            'curve_speed_limit': curve_speed_limit,
            'stale_speed_hold_active': stale_speed_hold_active,
            'path_curvature': path_curvature,
            # Raw (pre-smoothing) curvature fed to the governor — used by the
            # contract consistency check so smoothing lag doesn't cause false mismatches.
            'path_curvature_raw': path_curvature_raw,
            'path_curvature_source': path_curvature_source,
            'speed_horizon_guardrail_diag': speed_horizon_guardrail_diag,
            'curve_intent_speed_guardrail_active': curve_intent_speed_guardrail_active,
            'curve_intent_speed_guardrail_cap_mps': curve_intent_speed_guardrail_cap_mps,
            'curve_intent_speed_guardrail_confidence': curve_intent_speed_guardrail_confidence,
            'curve_intent_speed_guardrail_state_active': curve_intent_state_active,
            'curve_intent_speed_guardrail_distance_ready': curve_intent_distance_ready,
            'curve_intent_speed_guardrail_distance_horizon_m': curve_intent_distance_horizon_m,
            'curve_intent_speed_guardrail_startup_lockout': curve_intent_startup_lockout,
            'curve_cap_speed': gov_output.curve_cap_speed,
            'curve_cap_active': gov_output.curve_cap_active,
            'curve_cap_reason': gov_output.curve_cap_reason,
            'curve_cap_margin_mps': gov_output.curve_cap_margin_mps,
            'curve_cap_shadow_mode': bool(self.speed_governor.config.curve_cap_shadow_mode),
            'speed_governor_active_limiter_code': gov_output.active_limiter_code,
            # Speed owner binding this frame (T-SPEED-OWNER-CONSOLIDATION P2): which term set target_speed_final.
            'speed_owner_binding': speed_owner_binding,
            'profile_posted_limit_mps': float(profile_posted_limit),
            'posted_limit_backstop_bound': bool(posted_limit_backstop_bound),
            'speed_owner_mode': str(self.trajectory_config.get('speed_owner_mode', 'legacy_chain')),
            'speed_governor_cap_tracking_active': gov_output.cap_tracking_active,
            'speed_governor_cap_tracking_error_mps': gov_output.cap_tracking_error_mps,
            'speed_governor_cap_tracking_mode': gov_output.cap_tracking_mode,
            'speed_governor_cap_tracking_mode_code': gov_output.cap_tracking_mode_code,
            'speed_governor_cap_tracking_recovery_frames': gov_output.cap_tracking_recovery_frames,
            'speed_governor_cap_tracking_hard_ceiling_applied': gov_output.cap_tracking_hard_ceiling_applied,
            'speed_governor_feasibility_backstop_active': bool(
                gov_output.feasibility_backstop_active
            ),
            'speed_governor_feasibility_backstop_speed': (
                float(gov_output.feasibility_backstop_speed)
                if gov_output.feasibility_backstop_speed is not None
                else -1.0
            ),
            'velocity_profile_speed_mps': (
                float(gov_output.profile_speed) if gov_output.profile_speed is not None else -1.0
            ),
            'velocity_profile_active': bool(gov_output.profile_active),
            'velocity_profile_station_m': float(self._track_odometer_m),
        }

    def _pf_plan_trajectory(self, pr: dict, gated: dict, gov: dict, vehicle_state_dict: dict, timestamp: float) -> dict:
        """Plan trajectory and compute reference point. Returns traj dict."""
        lane_coeffs = pr['lane_coeffs']
        confidence = pr['confidence']
        left_lane_line_x = gated['left_lane_line_x']
        right_lane_line_x = gated['right_lane_line_x']
        reference_lookahead = gated['reference_lookahead']
        dynamic_horizon_diag = gated.get('dynamic_horizon_diag', {})
        preview_curvature_abs = gated['preview_curvature_abs']
        preview_curvature_signed = gated.get('preview_curvature_signed', preview_curvature_abs)
        preview_entry_source = gated.get('preview_entry_source', 'map_free')
        distance_to_curve_start_m = gated.get('distance_to_curve_start_m')
        time_to_curve_s = gated.get('time_to_curve_s')
        current_curve_progress_ratio = gated.get('current_curve_progress_ratio')
        curve_phase_diag = gated['curve_phase_diag']
        curve_intent = gated.get('curve_intent', 0.0)
        curve_intent_raw = gated.get('curve_intent_raw', curve_intent)
        curve_intent_state = gated.get('curve_intent_state', 'STRAIGHT')
        curve_intent_term_preview = gated.get('curve_intent_term_preview', 0.0)
        curve_intent_term_path = gated.get('curve_intent_term_path', 0.0)
        curve_intent_term_rise = gated.get('curve_intent_term_rise', 0.0)
        curvature_rise_abs = gated.get('curvature_rise_abs', 0.0)
        reference_lookahead_diag = gated.get('reference_lookahead_diag', {})
        base_reference_lookahead = gated.get('base_reference_lookahead', reference_lookahead)
        adjusted_target_speed = gov['adjusted_target_speed']
        curve_intent_speed_guardrail_active = gov['curve_intent_speed_guardrail_active']
        curve_intent_speed_guardrail_cap_mps = gov['curve_intent_speed_guardrail_cap_mps']
        curve_intent_speed_guardrail_confidence = gov['curve_intent_speed_guardrail_confidence']
        current_speed = gated['current_speed']
        current_path_curvature = gated['current_path_curvature']
        curvature_primary_abs = float(gated.get('curvature_primary_abs', abs(current_path_curvature)) or 0.0)
        curvature_primary_source = str(gated.get('curvature_primary_source', 'lane_context') or 'lane_context')
        curvature_map_abs = float(gated.get('curvature_map_abs', 0.0) or 0.0)
        curvature_gt_abs = float(gated.get('curvature_gt_abs', 0.0) or 0.0)
        curvature_lane_context_abs = float(gated.get('curvature_lane_context_abs', 0.0) or 0.0)
        curvature_preview_abs = float(gated.get('curvature_preview_abs', preview_curvature_abs) or 0.0)
        curvature_source_diverged = bool(gated.get('curvature_source_diverged', False))
        curvature_map_authority_lost = bool(
            gated.get('curvature_map_authority_lost', curvature_source_diverged)
        )
        curvature_source_divergence_abs = float(
            gated.get('curvature_source_divergence_abs', 0.0) or 0.0
        )
        curvature_selection_reason = str(gated.get('curvature_selection_reason', 'map_unavailable') or 'map_unavailable')
        map_health_ok = bool(gated.get('map_health_ok', False))
        track_match_ok = bool(gated.get('track_match_ok', False))
        map_segment_lookup_success_rate = float(
            gated.get('map_segment_lookup_success_rate', 0.0) or 0.0
        )
        map_teleport_skip_count = int(gated.get('map_teleport_skip_count', 0) or 0)
        map_odometer_jump_rate = float(gated.get('map_odometer_jump_rate', 0.0) or 0.0)
        planned_accel = gov['planned_accel']
        using_stale_data = gated['using_stale_data']
        dynamic_horizon_diag = gated.get('dynamic_horizon_diag', {})
        curve_local_state = str(
            curve_phase_diag.get("curve_local_state", curve_phase_diag.get("curve_phase_state", "STRAIGHT"))
            or "STRAIGHT"
        )
        reference_distractor_input_guard = self._update_reference_distractor_input_guard(
            vehicle_state_dict=vehicle_state_dict,
            left_lane_line_x=left_lane_line_x,
            right_lane_line_x=right_lane_line_x,
            current_speed_mps=(
                float(current_speed)
                if isinstance(current_speed, (int, float)) and math.isfinite(float(current_speed))
                else 0.0
            ),
            current_path_curvature=(
                float(current_path_curvature)
                if isinstance(current_path_curvature, (int, float))
                and math.isfinite(float(current_path_curvature))
                else 0.0
            ),
            curve_local_state=curve_local_state,
        )
        planner_lane_coeffs = lane_coeffs
        reference_lane_coeffs = lane_coeffs
        reference_lane_positions = {
            'left_lane_line_x': left_lane_line_x,
            'right_lane_line_x': right_lane_line_x,
        }
        if reference_distractor_input_guard.get("lane_positions_override") is not None:
            reference_lane_positions = dict(reference_distractor_input_guard["lane_positions_override"])
        if bool(reference_distractor_input_guard.get("suppress_lane_coeffs", False)):
            if lane_coeffs is None:
                planner_lane_coeffs = []
            else:
                planner_lane_coeffs = [None for _ in lane_coeffs]
            reference_lane_coeffs = None
        if (
            bool(reference_distractor_input_guard.get("center_history_seeded", False))
            and math.isfinite(
                float(reference_distractor_input_guard.get("expected_center_x_m", float("nan")))
            )
            and hasattr(self.trajectory_planner, "_center_x_history")
        ):
            seeded_center = float(reference_distractor_input_guard["expected_center_x_m"])
            history_len = max(
                3,
                min(
                    5,
                    int(getattr(self.trajectory_planner, "_center_x_history_max", 5) or 5),
                ),
            )
            self.trajectory_planner._center_x_history = [seeded_center] * history_len

        # 2. Trajectory Planning: Plan path
        trajectory = self.trajectory_planner.plan(planner_lane_coeffs, vehicle_state_dict)
        guarded_center_trajectory_x = reference_distractor_input_guard.get("center_trajectory_x_m")
        if (
            reference_distractor_input_guard.get("active")
            and isinstance(guarded_center_trajectory_x, (int, float))
            and math.isfinite(float(guarded_center_trajectory_x))
            and trajectory is not None
            and getattr(trajectory, "points", None)
        ):
            guarded_center_trajectory_x = float(guarded_center_trajectory_x)
            for point in trajectory.points:
                point.x = guarded_center_trajectory_x
                point.heading = 0.0
                point.curvature = 0.0
        oracle_points_xy = self._extract_oracle_points_xy(vehicle_state_dict)
        trajectory_source_active = self.trajectory_source if self.trajectory_source in ("planner", "oracle") else "planner"
        
        # Always compute steering (even during braking) for safety
        # Get reference point - use configurable lookahead
        # NEW: Use direct midpoint computation (simpler, more accurate)
        reference_lookahead = float(reference_lookahead)
        dynamic_horizon_applied = float(
            dynamic_horizon_diag.get("diag_dynamic_effective_horizon_applied", 0.0)
        )
        if dynamic_horizon_applied > 0.5:
            reference_lookahead = float(
                dynamic_horizon_diag.get("diag_dynamic_effective_horizon_m", reference_lookahead)
            )
        # Pass timestamp for jump detection (handles Unity pauses)
        _ttc_kw = (
            float(time_to_curve_s)
            if isinstance(time_to_curve_s, (int, float)) and math.isfinite(float(time_to_curve_s))
            else None
        )
        reference_point = self.trajectory_planner.get_reference_point(
            trajectory, 
            lookahead=reference_lookahead,
            lane_coeffs=reference_lane_coeffs,  # Pass lane coefficients for direct computation
            lane_positions=reference_lane_positions,  # Preferred: use vehicle coords
            use_direct=True,  # Use direct midpoint computation
            timestamp=timestamp,  # Pass timestamp for time gap detection
            confidence=confidence,
            dynamic_horizon_diag=dynamic_horizon_diag,
            preview_curvature_abs=preview_curvature_abs,
            curve_preview_far_upcoming=bool(
                curve_phase_diag.get("curve_preview_far_upcoming", False)
            ),
            curve_preview_far_phase=float(curve_phase_diag.get("curve_preview_far_phase", 0.0) or 0.0),
            curve_phase_state=str(curve_phase_diag.get("curve_phase_state", "STRAIGHT") or "STRAIGHT"),
            time_to_curve_s=_ttc_kw,
            local_gate_weight=float(curve_phase_diag.get("curve_local_gate_weight", 0.0) or 0.0),
        )
        if reference_point is not None:
            reference_point['lookahead_entry_preview_source'] = preview_entry_source
            reference_point['curvature_preview'] = float(preview_curvature_abs)
            reference_point['curvature_preview_signed'] = float(preview_curvature_signed)
            reference_point['curvature_primary_abs'] = float(curvature_primary_abs)
            reference_point['curvature_primary_source'] = str(curvature_primary_source)
            reference_point['curvature_map_abs'] = float(curvature_map_abs)
            reference_point['curvature_gt_abs'] = float(curvature_gt_abs)
            reference_point['curvature_lane_context_abs'] = float(curvature_lane_context_abs)
            reference_point['curvature_preview_abs'] = float(curvature_preview_abs)
            reference_point['curvature_source_diverged'] = bool(curvature_source_diverged)
            reference_point['curvature_map_authority_lost'] = bool(curvature_map_authority_lost)
            reference_point['curvature_source_divergence_abs'] = float(
                curvature_source_divergence_abs
            )
            reference_point['curvature_selection_reason'] = str(curvature_selection_reason)
            reference_point['map_health_ok'] = bool(map_health_ok)
            reference_point['track_match_ok'] = bool(track_match_ok)
            reference_point['map_segment_lookup_success_rate'] = float(
                map_segment_lookup_success_rate
            )
            reference_point['map_teleport_skip_count'] = int(map_teleport_skip_count)
            reference_point['map_odometer_jump_rate'] = float(map_odometer_jump_rate)
            # 2026-10-17: sign source is a kill-switch (trajectory.reference_curvature_sign_source). Legacy 'planner'
            # consulted the planner's UNSIGNED value first → +1 on every frame → every consumer saw |κ|.
            curvature_sign = select_reference_curvature_sign(
                reference_point.get('curvature'), reference_point.get('heading'), current_path_curvature,
                str(self.trajectory_config.get('reference_curvature_sign_source', 'planner')))
            reference_point['curvature'] = float(curvature_primary_abs) * float(curvature_sign)
            reference_point['curvature_source'] = 'primary_contract'
            reference_point['distance_to_curve_start_m'] = (
                float(distance_to_curve_start_m)
                if isinstance(distance_to_curve_start_m, (int, float))
                else None
            )
            reference_point['current_curve_progress_ratio'] = (
                float(current_curve_progress_ratio)
                if isinstance(current_curve_progress_ratio, (int, float))
                and math.isfinite(float(current_curve_progress_ratio))
                else None
            )
            reference_point['curve_scheduler_mode'] = str(
                reference_lookahead_diag.get("curve_scheduler_mode", self._curve_scheduler_mode)
            )
            reference_point['curve_phase'] = float(curve_phase_diag.get("curve_phase", 0.0) or 0.0)
            reference_point['curve_phase_raw'] = float(curve_phase_diag.get("curve_phase_raw", 0.0) or 0.0)
            reference_point['curve_phase_state'] = str(curve_phase_diag.get("curve_phase_state", "STRAIGHT") or "STRAIGHT")
            reference_point['curve_phase_rearm_event'] = bool(
                curve_phase_diag.get("curve_phase_rearm_event", False)
            )
            reference_point['curve_phase_entry_frames'] = int(
                curve_phase_diag.get("curve_phase_entry_frames", 0) or 0
            )
            reference_point['curve_phase_rearm_hold_frames'] = int(
                curve_phase_diag.get("curve_phase_rearm_hold_frames", 0) or 0
            )
            reference_point['curve_phase_term_preview'] = float(
                curve_phase_diag.get("curve_phase_term_preview", 0.0) or 0.0
            )
            reference_point['curve_phase_term_path'] = float(
                curve_phase_diag.get("curve_phase_term_path", 0.0) or 0.0
            )
            reference_point['curve_phase_term_rise'] = float(
                curve_phase_diag.get("curve_phase_term_rise", 0.0) or 0.0
            )
            reference_point['curve_phase_term_time'] = float(
                curve_phase_diag.get("curve_phase_term_time", 0.0) or 0.0
            )
            reference_point['curve_phase_curvature_rise_abs'] = float(curvature_rise_abs)
            reference_point['curve_preview_far_upcoming'] = bool(
                curve_phase_diag.get("curve_preview_far_upcoming", False)
            )
            reference_point['curve_preview_far_phase'] = float(
                curve_phase_diag.get("curve_preview_far_phase", 0.0) or 0.0
            )
            reference_point['curve_local_phase'] = float(
                curve_phase_diag.get("curve_local_phase", curve_phase_diag.get("curve_phase", 0.0)) or 0.0
            )
            reference_point['curve_local_phase_raw'] = float(
                curve_phase_diag.get("curve_local_phase_raw", curve_phase_diag.get("curve_phase_raw", 0.0)) or 0.0
            )
            reference_point['curve_local_state'] = str(
                curve_phase_diag.get("curve_local_state", curve_phase_diag.get("curve_phase_state", "STRAIGHT")) or "STRAIGHT"
            )
            reference_point['curve_local_phase_source'] = str(
                curve_phase_diag.get("curve_local_phase_source", "distance_time_path_gate") or "distance_time_path_gate"
            )
            reference_point['curve_local_entry_driver'] = str(
                curve_phase_diag.get("curve_local_entry_driver", "none") or "none"
            )
            reference_point['curve_local_entry_severity'] = float(
                curve_phase_diag.get("curve_local_entry_severity", 0.0) or 0.0
            )
            reference_point['curve_local_entry_on_effective'] = float(
                curve_phase_diag.get("curve_local_entry_on_effective", 0.0) or 0.0
            )
            reference_point['curve_local_phase_distance_start_effective_m'] = float(
                curve_phase_diag.get("curve_local_phase_distance_start_effective_m", 0.0) or 0.0
            )
            reference_point['curve_local_phase_time_start_effective_s'] = float(
                curve_phase_diag.get("curve_local_phase_time_start_effective_s", 0.0) or 0.0
            )
            reference_point['curve_local_arm_ready'] = bool(
                curve_phase_diag.get("curve_local_arm_ready", False)
            )
            reference_point['curve_local_time_ready'] = bool(
                curve_phase_diag.get("curve_local_time_ready", False)
            )
            reference_point['curve_local_in_curve_now'] = bool(
                curve_phase_diag.get("curve_local_in_curve_now", False)
            )
            reference_point['curve_local_commit_ready'] = bool(
                curve_phase_diag.get("curve_local_commit_ready", False)
            )
            reference_point['curve_local_commit_driver'] = str(
                curve_phase_diag.get("curve_local_commit_driver", "none") or "none"
            )
            reference_point['curve_local_arm_phase_raw'] = float(
                curve_phase_diag.get("curve_local_arm_phase_raw", 0.0) or 0.0
            )
            reference_point['curve_local_sustain_phase_raw'] = float(
                curve_phase_diag.get("curve_local_sustain_phase_raw", 0.0) or 0.0
            )
            reference_point['curve_local_path_sustain_active'] = bool(
                curve_phase_diag.get("curve_local_path_sustain_active", False)
            )
            reference_point['curve_local_distance_ready'] = bool(
                curve_phase_diag.get("curve_local_distance_ready", False)
            )
            reference_point['curve_local_distance_horizon_m'] = float(
                curve_phase_diag.get("curve_local_distance_horizon_m", 0.0) or 0.0
            )
            reference_point['curve_local_time_horizon_s'] = float(
                curve_phase_diag.get("curve_local_time_horizon_s", 0.0) or 0.0
            )
            reference_point['curve_local_reentry_ready'] = bool(
                curve_phase_diag.get("curve_local_reentry_ready", False)
            )
            reference_point['curve_activation_blocker_mode'] = str(
                curve_phase_diag.get("curve_activation_blocker_mode", "none") or "none"
            )
            reference_point['curve_local_arm_phase_deficit'] = float(
                curve_phase_diag.get("curve_local_arm_phase_deficit", 0.0) or 0.0
            )
            reference_point['curve_local_arm_effect_score'] = float(
                curve_phase_diag.get("curve_local_arm_effect_score", 0.0) or 0.0
            )
            reference_point['curve_local_arm_effect_heading_term'] = float(
                curve_phase_diag.get("curve_local_arm_effect_heading_term", 0.0) or 0.0
            )
            reference_point['curve_local_arm_effect_lateral_shift_term'] = float(
                curve_phase_diag.get("curve_local_arm_effect_lateral_shift_term", 0.0) or 0.0
            )
            reference_point['curve_local_arm_effect_time_support_term'] = float(
                curve_phase_diag.get("curve_local_arm_effect_time_support_term", 0.0) or 0.0
            )
            reference_point['curve_local_dynamic_sustain_effect_score'] = float(
                curve_phase_diag.get("curve_local_dynamic_sustain_effect_score", 0.0) or 0.0
            )
            reference_point['curve_intent'] = float(curve_intent)
            reference_point['curve_intent_raw'] = float(curve_intent_raw)
            reference_point['curve_intent_state'] = str(curve_intent_state)
            reference_point['curve_intent_term_preview'] = float(curve_intent_term_preview)
            reference_point['curve_intent_term_path'] = float(curve_intent_term_path)
            reference_point['curve_intent_term_rise'] = float(curve_intent_term_rise)
            reference_point['curve_intent_confidence'] = (
                float(curve_intent_speed_guardrail_confidence)
                if np.isfinite(curve_intent_speed_guardrail_confidence)
                else None
            )
            reference_point['curve_intent_speed_guardrail_active'] = bool(
                curve_intent_speed_guardrail_active
            )
            reference_point['curve_intent_speed_guardrail_cap_mps'] = float(
                curve_intent_speed_guardrail_cap_mps
            )
            # MPC curvature preview horizon (signed κ + distance arrays)
            reference_point['curvature_horizon_signed'] = gated.get('curvature_horizon_signed')
            reference_point['curvature_horizon_distances'] = gated.get('curvature_horizon_distances')
            reference_point['reference_lookahead_base'] = float(base_reference_lookahead)
            reference_point['reference_lookahead_target'] = float(
                reference_lookahead_diag.get("lookahead_target", reference_lookahead)
            )
            reference_point['reference_lookahead_target_pre_entry_guard'] = float(
                reference_lookahead_diag.get(
                    "reference_lookahead_target_pre_entry_guard",
                    reference_lookahead_diag.get("lookahead_after_slew", reference_lookahead),
                )
                or 0.0
            )
            reference_point['reference_lookahead_after_slew'] = float(
                reference_lookahead_diag.get("lookahead_after_slew", reference_lookahead)
            )
            reference_point['reference_lookahead_active'] = float(reference_lookahead)
            reference_point['reference_lookahead_owner_nominal_target'] = float(
                reference_lookahead_diag.get(
                    "reference_lookahead_owner_nominal_target",
                    reference_lookahead_diag.get("lookahead_target", reference_lookahead),
                )
                or 0.0
            )
            reference_point['reference_lookahead_owner_commit_band_target'] = float(
                reference_lookahead_diag.get("reference_lookahead_owner_commit_band_target", 0.0)
                or 0.0
            )
            reference_point['reference_lookahead_owner_entry_progress'] = float(
                reference_lookahead_diag.get("reference_lookahead_owner_entry_progress", 0.0)
                or 0.0
            )
            reference_point['reference_lookahead_owner_commit_distance_progress'] = float(
                reference_lookahead_diag.get(
                    "reference_lookahead_owner_commit_distance_progress",
                    0.0,
                )
                or 0.0
            )
            reference_point['reference_lookahead_owner_commit_phase_progress'] = float(
                reference_lookahead_diag.get(
                    "reference_lookahead_owner_commit_phase_progress",
                    0.0,
                )
                or 0.0
            )
            reference_point['reference_lookahead_owner_commit_progress'] = float(
                reference_lookahead_diag.get("reference_lookahead_owner_commit_progress", 0.0)
                or 0.0
            )
            reference_point['reference_lookahead_owner_commit_distance_start_effective_m'] = float(
                reference_lookahead_diag.get(
                    "reference_lookahead_owner_commit_distance_start_effective_m",
                    0.0,
                )
                or 0.0
            )
            reference_point['reference_lookahead_owner_commit_band_clamp_active'] = bool(
                reference_lookahead_diag.get(
                    "reference_lookahead_owner_commit_band_clamp_active",
                    False,
                )
            )
            reference_point['reference_lookahead_owner_commit_band_clamp_delta_m'] = float(
                reference_lookahead_diag.get(
                    "reference_lookahead_owner_commit_band_clamp_delta_m",
                    0.0,
                )
                or 0.0
            )
            reference_point['reference_lookahead_local_gate_weight'] = float(
                reference_lookahead_diag.get(
                    "reference_lookahead_local_gate_weight",
                    curve_phase_diag.get("curve_local_gate_weight", 0.0),
                )
                or 0.0
            )
            reference_point['reference_lookahead_owner_mode'] = str(
                reference_lookahead_diag.get("reference_lookahead_owner_mode", self._curve_scheduler_mode)
                or self._curve_scheduler_mode
            )
            reference_point['reference_lookahead_entry_weight_source'] = str(
                reference_lookahead_diag.get("reference_lookahead_entry_weight_source", "unknown")
                or "unknown"
            )
            reference_point['reference_lookahead_fallback_active'] = bool(
                reference_lookahead_diag.get("reference_lookahead_fallback_active", False)
            )
            reference_point['reference_lookahead_entry_shorten_guard_active'] = bool(
                reference_lookahead_diag.get("reference_lookahead_entry_shorten_guard_active", False)
            )
            reference_point['reference_lookahead_entry_shorten_guard_delta_m'] = float(
                reference_lookahead_diag.get("reference_lookahead_entry_shorten_guard_delta_m", 0.0)
                or 0.0
            )
            reference_point['time_to_next_curve_start_s'] = (
                float(time_to_curve_s)
                if isinstance(time_to_curve_s, (int, float))
                and math.isfinite(float(time_to_curve_s))
                else None
            )
            reference_distractor_guard = self._update_reference_distractor_guard(
                vehicle_state_dict=vehicle_state_dict,
                reference_point=reference_point,
                left_lane_line_x=left_lane_line_x,
                right_lane_line_x=right_lane_line_x,
                current_speed_mps=(
                    float(current_speed)
                    if isinstance(current_speed, (int, float)) and math.isfinite(float(current_speed))
                    else 0.0
                ),
                current_path_curvature=(
                    float(current_path_curvature)
                    if isinstance(current_path_curvature, (int, float))
                    and math.isfinite(float(current_path_curvature))
                    else 0.0
                ),
                curve_local_state=str(
                    curve_local_state
                ),
            )
            if reference_distractor_guard.get("reference_override") is not None:
                reference_point = dict(reference_distractor_guard["reference_override"])
            else:
                reference_point["reference_distractor_guard_active"] = False
                reference_point["reference_distractor_guard_reason"] = str(
                    reference_distractor_guard.get("reason", "inactive") or "inactive"
                )
                reference_point["reference_distractor_guard_dwell_frames"] = int(
                    reference_distractor_guard.get("dwell_frames", 0) or 0
                )
                reference_point["reference_distractor_guard_trigger_center_error_m"] = float(
                    reference_distractor_guard.get("trigger_center_error_m", float("nan"))
                )
                reference_point["reference_distractor_guard_exit_center_error_m"] = float(
                    reference_distractor_guard.get("exit_center_error_m", float("nan"))
                )
                reference_point["reference_distractor_guard_center_error_m"] = float(
                    reference_distractor_guard.get("center_error_m", 0.0) or 0.0
                )
                reference_point["reference_distractor_guard_width_error_m"] = float(
                    reference_distractor_guard.get("width_error_m", 0.0) or 0.0
                )
                reference_point["reference_distractor_guard_trigger_weight"] = float(
                    reference_distractor_guard.get("trigger_weight", 0.0) or 0.0
                )
                reference_point["reference_distractor_guard_blend_weight"] = float(
                    reference_distractor_guard.get("guard_blend_weight", 0.0) or 0.0
                )
                reference_point["reference_distractor_guard_expected_center_x_m"] = float(
                    reference_distractor_guard.get("expected_center_x_m", float("nan"))
                )
                reference_point["reference_distractor_guard_expected_heading_rad"] = float(
                    reference_distractor_guard.get("expected_heading_rad", 0.0) or 0.0
                )
            reference_point["reference_distractor_input_guard_active"] = bool(
                reference_distractor_input_guard.get("active", False)
            )
            reference_point["reference_distractor_input_guard_reason"] = str(
                reference_distractor_input_guard.get("reason", "inactive") or "inactive"
            )
            reference_point["reference_distractor_input_guard_dwell_frames"] = int(
                reference_distractor_input_guard.get("dwell_frames", 0) or 0
            )
            reference_point["reference_distractor_input_guard_trigger_center_error_m"] = float(
                reference_distractor_input_guard.get("trigger_center_error_m", float("nan"))
            )
            reference_point["reference_distractor_input_guard_exit_center_error_m"] = float(
                reference_distractor_input_guard.get("exit_center_error_m", float("nan"))
            )
            reference_point["reference_distractor_input_guard_center_error_m"] = float(
                reference_distractor_input_guard.get("center_error_m", 0.0) or 0.0
            )
            reference_point["reference_distractor_input_guard_width_error_m"] = float(
                reference_distractor_input_guard.get("width_error_m", 0.0) or 0.0
            )
            reference_point["reference_distractor_input_guard_trigger_weight"] = float(
                reference_distractor_input_guard.get("trigger_weight", 0.0) or 0.0
            )
            reference_point["reference_distractor_input_guard_expected_center_x_m"] = float(
                reference_distractor_input_guard.get("expected_center_x_m", float("nan"))
            )
            reference_point["reference_distractor_input_guard_synthetic_left_lane_x_m"] = float(
                reference_distractor_input_guard.get("synthetic_left_lane_x_m", float("nan"))
            )
            reference_point["reference_distractor_input_guard_synthetic_right_lane_x_m"] = float(
                reference_distractor_input_guard.get("synthetic_right_lane_x_m", float("nan"))
            )
            reference_point["reference_distractor_input_guard_synthetic_lane_width_m"] = float(
                reference_distractor_input_guard.get("synthetic_lane_width_m", float("nan"))
            )
            reference_point["reference_distractor_input_guard_suppressed_lane_coeffs"] = bool(
                reference_distractor_input_guard.get("suppress_lane_coeffs", False)
            )
            reference_point["reference_distractor_input_guard_center_history_seeded"] = bool(
                reference_distractor_input_guard.get("center_history_seeded", False)
            )

        if trajectory_source_active == 'oracle':
            oracle_ref = self._build_oracle_reference_point(
                oracle_points_xy,
                reference_lookahead,
                adjusted_target_speed,
            )
            if oracle_ref is not None:
                reference_point = oracle_ref
            elif self.frame_count % 60 == 0:
                logger.warning(
                    "[Frame %s] trajectory_source=oracle requested but oracle points unavailable; falling back to planner reference.",
                    self.frame_count,
                )

        # Optional: Override reference x using vehicle-frame lookahead offset from Unity.
        if reference_point is not None and trajectory_source_active != 'oracle':
            use_vehicle_frame_lookahead = self.trajectory_config.get(
                'use_vehicle_frame_lookahead_ref', True
            )
            lookahead_offset = vehicle_state_dict.get('vehicleFrameLookaheadOffset', None)
            if use_vehicle_frame_lookahead and lookahead_offset is not None:
                try:
                    lookahead_offset = float(lookahead_offset)
                    left_scale = float(
                        self.trajectory_config.get('vehicle_frame_lookahead_scale_left', 1.0)
                    )
                    right_scale = float(
                        self.trajectory_config.get('vehicle_frame_lookahead_scale_right', 1.0)
                    )
                    base_scale = float(
                        self.trajectory_config.get('vehicle_frame_lookahead_scale', 1.0)
                    )
                    curvature_sign = 0.0
                    if reference_point is not None:
                        curvature_sign = float(reference_point.get('curvature', 0.0) or 0.0)
                    if curvature_sign == 0.0:
                        curvature_sign = float(
                            vehicle_state_dict.get('groundTruthPathCurvature', 0.0) or 0.0
                        )
                    if curvature_sign > 0.0:
                        lookahead_scale = left_scale
                    elif curvature_sign < 0.0:
                        lookahead_scale = right_scale
                    else:
                        lookahead_scale = base_scale
                    original_x = reference_point.get('x', 0.0)
                    reference_point['vehicle_frame_lookahead_original_x'] = original_x
                    reference_point['vehicle_frame_lookahead_offset'] = lookahead_offset
                    reference_point['vehicle_frame_lookahead_scale'] = lookahead_scale
                    reference_point['x'] = lookahead_offset * lookahead_scale
                    reference_point['method'] = 'vehicle_frame_lookahead'
                except (TypeError, ValueError):
                    pass

        if reference_point is not None:
            local_curve_progress_ratio = reference_point.get("current_curve_progress_ratio")
            if not (
                isinstance(local_curve_progress_ratio, (int, float))
                and math.isfinite(float(local_curve_progress_ratio))
            ):
                local_curve_progress_ratio = None
            local_curve_speed_mps = (
                float(current_speed)
                if isinstance(current_speed, (int, float)) and math.isfinite(float(current_speed))
                else float(reference_point.get("velocity", 0.0) or 0.0)
            )
            curve_local_state = str(
                reference_point.get(
                    "curve_local_state",
                    curve_phase_diag.get("curve_local_state", "STRAIGHT"),
                )
                or "STRAIGHT"
            )
            curve_local_phase = float(
                reference_point.get(
                    "curve_local_phase",
                    curve_phase_diag.get("curve_local_phase", 0.0),
                )
                or 0.0
            )
            curve_local_entry_severity = float(
                reference_point.get(
                    "curve_local_entry_severity",
                    curve_phase_diag.get("curve_local_entry_severity", 0.0),
                )
                or 0.0
            )
            local_curve_reference = build_local_curve_reference(
                current_speed_mps=local_curve_speed_mps,
                curve_local_state=curve_local_state,
                curve_local_phase=curve_local_phase,
                curve_local_entry_severity=curve_local_entry_severity,
                distance_to_curve_start_m=(
                    float(distance_to_curve_start_m)
                    if isinstance(distance_to_curve_start_m, (int, float))
                    and math.isfinite(float(distance_to_curve_start_m))
                    else None
                ),
                current_curve_progress_ratio=local_curve_progress_ratio,
                road_curvature_abs=(
                    float(curvature_primary_abs)
                    if isinstance(curvature_primary_abs, (int, float))
                    and math.isfinite(float(curvature_primary_abs))
                    else None
                ),
                road_curvature_signed=(
                    float(current_path_curvature)
                    if isinstance(current_path_curvature, (int, float))
                    and math.isfinite(float(current_path_curvature))
                    else None
                ),
                preview_curvature_abs=(
                    float(preview_curvature_abs)
                    if isinstance(preview_curvature_abs, (int, float))
                    and math.isfinite(float(preview_curvature_abs))
                    else None
                ),
                preview_curvature_signed=(
                    float(preview_curvature_signed)
                    if isinstance(preview_curvature_signed, (int, float))
                    and math.isfinite(float(preview_curvature_signed))
                    else None
                ),
                base_reference_point=reference_point,
                config=self.trajectory_config,
            )
            distractor_guard = self._update_local_curve_reference_distractor_guard(
                vehicle_state_dict=vehicle_state_dict,
                local_curve_reference=local_curve_reference,
                current_speed_mps=local_curve_speed_mps,
                curve_local_state=curve_local_state,
                current_curve_progress_ratio=local_curve_progress_ratio,
                road_curvature_abs=(
                    float(curvature_primary_abs)
                    if isinstance(curvature_primary_abs, (int, float))
                    and math.isfinite(float(curvature_primary_abs))
                    else None
                ),
                preview_curvature_abs=(
                    float(preview_curvature_abs)
                    if isinstance(preview_curvature_abs, (int, float))
                    and math.isfinite(float(preview_curvature_abs))
                    else None
                ),
            )
            if distractor_guard.get("rebuild") and distractor_guard.get("config_override") is not None:
                local_curve_reference = build_local_curve_reference(
                    current_speed_mps=local_curve_speed_mps,
                    curve_local_state=curve_local_state,
                    curve_local_phase=curve_local_phase,
                    curve_local_entry_severity=curve_local_entry_severity,
                    distance_to_curve_start_m=(
                        float(distance_to_curve_start_m)
                        if isinstance(distance_to_curve_start_m, (int, float))
                        and math.isfinite(float(distance_to_curve_start_m))
                        else None
                    ),
                    current_curve_progress_ratio=local_curve_progress_ratio,
                    road_curvature_abs=(
                        float(curvature_primary_abs)
                        if isinstance(curvature_primary_abs, (int, float))
                        and math.isfinite(float(curvature_primary_abs))
                        else None
                    ),
                    road_curvature_signed=(
                        float(current_path_curvature)
                        if isinstance(current_path_curvature, (int, float))
                        and math.isfinite(float(current_path_curvature))
                        else None
                    ),
                    preview_curvature_abs=(
                        float(preview_curvature_abs)
                        if isinstance(preview_curvature_abs, (int, float))
                        and math.isfinite(float(preview_curvature_abs))
                        else None
                    ),
                    preview_curvature_signed=(
                        float(preview_curvature_signed)
                        if isinstance(preview_curvature_signed, (int, float))
                        and math.isfinite(float(preview_curvature_signed))
                        else None
                    ),
                    base_reference_point=reference_point,
                    config=distractor_guard["config_override"],
                )
                local_curve_reference["local_curve_reference_requested_mode"] = (
                    "distractor_guarded_bounded"
                )
            local_curve_reference["local_curve_reference_guarded_bounded_active"] = bool(
                distractor_guard.get("active", False)
            )
            local_curve_reference["local_curve_reference_guarded_bounded_reason"] = str(
                distractor_guard.get("reason", "inactive") or "inactive"
            )
            local_curve_reference["local_curve_reference_guarded_bounded_dwell_frames"] = int(
                distractor_guard.get("dwell_frames", 0) or 0
            )
            local_curve_reference["local_curve_reference_guarded_bounded_trigger_raw_delta_m"] = float(
                distractor_guard.get("trigger_raw_delta_m", float("nan"))
            )
            local_curve_reference["local_curve_reference_guarded_bounded_exit_raw_delta_m"] = float(
                distractor_guard.get("exit_raw_delta_m", float("nan"))
            )
            local_curve_reference["local_curve_reference_guarded_bounded_trigger_weight"] = float(
                distractor_guard.get("trigger_weight", 0.0) or 0.0
            )
            local_curve_reference["local_curve_reference_guarded_bounded_blend_floor"] = float(
                distractor_guard.get("guard_blend_floor", 0.0) or 0.0
            )
            for key, value in local_curve_reference.items():
                reference_point[key] = value
            lcr_mode_effective = str(
                local_curve_reference.get("local_curve_reference_mode", "off") or "off"
            )
            if (
                lcr_mode_effective
                in {LOCAL_CURVE_REFERENCE_MODE_ACTIVE, LOCAL_CURVE_REFERENCE_MODE_BOUNDED}
                and bool(local_curve_reference.get("local_curve_reference_valid", False))
                and bool(local_curve_reference.get("local_curve_reference_active", False))
                and not bool(local_curve_reference.get("local_curve_reference_fallback_active", False))
            ):
                reference_point["local_curve_reference_base_x"] = float(reference_point.get("x", 0.0) or 0.0)
                reference_point["local_curve_reference_base_y"] = float(reference_point.get("y", 0.0) or 0.0)
                reference_point["local_curve_reference_base_heading"] = float(
                    reference_point.get("heading", 0.0) or 0.0
                )
                reference_point["x"] = float(
                    local_curve_reference.get("local_curve_reference_target_x", reference_point["x"])
                    or reference_point["x"]
                )
                reference_point["y"] = float(
                    local_curve_reference.get("local_curve_reference_target_y", reference_point["y"])
                    or reference_point["y"]
                )
                reference_point["heading"] = float(
                    local_curve_reference.get(
                        "local_curve_reference_target_heading",
                        reference_point["heading"],
                    )
                    or reference_point["heading"]
                )
                blend_weight = float(
                    local_curve_reference.get("local_curve_reference_blend_weight", 0.0) or 0.0
                )
                if lcr_mode_effective == LOCAL_CURVE_REFERENCE_MODE_BOUNDED:
                    reference_point["local_curve_reference_control_source"] = (
                        "bounded_local_arc"
                    )
                else:
                    reference_point["local_curve_reference_control_source"] = (
                        "local_arc"
                        if blend_weight >= 0.999
                        else "blended_local_arc"
                    )
                reference_point["method"] = "local_curve_reference"
            else:
                reference_point["local_curve_reference_control_source"] = "planner"

        return {
            'trajectory': trajectory,
            'oracle_points_xy': oracle_points_xy,
            'trajectory_source_active': trajectory_source_active,
            'reference_point': reference_point,
            'reference_lookahead': reference_lookahead,
        }

    def _track_snapshot_dict(self, track_yaml_path: Optional[str]) -> dict:
        """The loaded track's lane layout and traffic rule for the runtime snapshot (Phase 3): `lanes`, `lane_width_m`, `ego_lane`,
        `lane_change_permitted`. Also remembers the rule for the behaviour layer on a player that does not report it."""
        out: dict = {"yaml": Path(track_yaml_path).name if track_yaml_path else None}
        route_recorder = getattr(self, '_route_intent_recorder', None)
        if route_recorder is not None:
            out['route_topology'] = route_recorder.snapshot()
            if getattr(route_recorder, 'track_yaml_source', None) is not None:
                out['connected_source_yaml'] = route_recorder.track_yaml_source
        self._track_lane_change_permitted = False
        _v0, _v0_source = resolve_ego_initial_speed(track_yaml_path, getattr(self, '_ego_initial_speed_option', None))
        if _v0 > 0.0:
            out["ego_initial_speed_mps"] = _v0                         # the rolling-start arm; absent = a standing start
        if _v0_source == "launch_option":
            out["ego_initial_speed_source"] = _v0_source               # the launch changed the scenario's start: an experiment recording
        if resolve_start_position_source(track_yaml_path, getattr(self, '_start_position_option', None)) == "launch_option":
            out["start_position_source"] = "launch_option"             # the launch moved the scenario's start point: an experiment recording
        if not track_yaml_path:
            return out
        try:
            import yaml as _yaml
            from av_stack.track_geometry import lane_layout as _lane_layout
            with open(track_yaml_path, 'r') as _fh:
                _cfg = _yaml.safe_load(_fh) or {}
            _lay = _lane_layout(_cfg)
            out.update({"name": _cfg.get("name"), "lanes": int(_lay.lanes), "lane_width_m": float(_lay.lane_width_m),
                        "ego_lane": int(_lay.ego_lane), "lane_change_permitted": bool(_lay.lane_change_permitted)})
            self._track_lane_change_permitted = bool(_lay.lane_change_permitted)
        except Exception as _exc:  # pragma: no cover
            logger.warning("track snapshot unavailable for %s: %r", track_yaml_path, _exc)
        return out

    def _pf_plan_lane_change(self, traj: dict, gov: dict, gated: dict, vehicle_state_dict: dict, frame_values=None) -> None:
        """The behaviour layer's per-frame step (T-CAP-MULTILANE-HIGHWAY Phase 3, 2026-11-12): MOBIL on the production IDM decides the
        TARGET lane and owns the reference path (`_lane_change_path`) that `_lane_reference_cross_track`, both heading helpers and the
        curvature feeds read. Inputs: the LaneModel from this frame's GT state (physical lane, lane count / width, the road's
        `lane_change_permitted`), the ONE radar candidate as per-lane traffic, the free-flow speed (the lead-free settled target — never
        the ACC output, and not the governor's lead-limited reference: `behavior.lane_change.free_flow_speed`), the
        signed map horizon (budget feasibility) and the previous frame's regime (commit only from the LMPC). Off → nothing is set."""
        planner = getattr(self, '_lane_change_planner', None)
        if planner is None:
            return
        if not planner.cfg.enabled:
            self._lane_target_index = None
            self._lane_change_path = None
            self._lane_change_decision = None
            return
        from av_stack.lane_model import LaneModel
        from behavior.lane_change import LaneChangeObservation, LaneTraffic, free_flow_speed
        model = (self._lane_model if _camera_lane_mode(self) else
                 LaneModel.from_vehicle_state(vehicle_state_dict, target_lane_index=getattr(self, '_lane_target_index', None)))
        t_now = _lane_change_vsd_time(vehicle_state_dict)
        if model is None or t_now is None:
            self._lane_change_decision = None
            return
        speed = float(vehicle_state_dict.get('speed', 0.0) or 0.0)
        # The path's parameter: distance travelled, integrated on Unity time (a gap > 2 s = a new run → restart the count).
        _u = getattr(self, '_lane_change_u', None); _tu = getattr(self, '_lane_change_u_time', float('nan'))
        if _u is None or not np.isfinite(_tu) or t_now - _tu > 2.0 or t_now < _tu:
            self._lane_change_u = 0.0 if _u is None else float(_u)
        else:
            self._lane_change_u = float(_u) + max(0.0, speed) * (t_now - _tu)
        self._lane_change_u_time = t_now
        v0 = free_flow_speed(planner.cfg, gov.get('governor_target_speed_mps', gov.get('adjusted_target_speed')),
                             gov.get('free_flow_target_speed_mps'))
        try:
            v0 = float(v0)
        except (TypeError, ValueError):
            v0 = speed
        if not np.isfinite(v0) or v0 <= 0.0:
            v0 = max(speed, 1.0)
        ks = gated.get('curvature_horizon_signed'); kd = gated.get('curvature_horizon_distances')
        horizon = None
        if ks is not None and kd is not None and len(ks) == len(kd) and len(ks) > 0:
            horizon = [(float(d), float(k)) for d, k in zip(kd, ks)]
        range_off = float(((self.config or {}).get('acc') or {}).get('radar_range_offset_m', 4.43) or 0.0) if isinstance(self.config, dict) else 4.43
        # Phase 4 (2026-11-14): the planner's traffic view — the GT per-lane table (every actor ahead AND behind per lane: MOBIL's safety term can see a
        # follower) when the player reports it and the arm says so; the single forward-radar candidate (Phase 3, `radar_candidate`) otherwise.
        _lc_cfg = ((self.config or {}).get('behavior') or {}).get('lane_change', {}) if isinstance(self.config, dict) else {}
        _traffic_src = str((_lc_cfg or {}).get('traffic_source', 'gt_lane_table') or 'gt_lane_table')
        from av_stack.response_prediction import ResponseCoordinationRuntime
        response_runtime=getattr(getattr(self,'_exit_route_runtime',None),'coordination_runtime',None)
        if isinstance(response_runtime,ResponseCoordinationRuntime):
            traffic=response_runtime.planner_traffic(vehicle_state_dict)
        elif _traffic_src == 'gt_lane_table' and vehicle_state_dict.get('gtLaneLeaderGapM'):
            traffic = LaneTraffic.from_gt_lane_table(vehicle_state_dict, range_offset_m=range_off)
        else:
            traffic = LaneTraffic.from_radar_candidate(vehicle_state_dict, lane_count=model.lane_count, lane_width_m=model.lane_width_m,
                                                       range_offset_m=range_off)
        current_target = int(self._lane_target_index) if getattr(self, '_lane_target_index', None) is not None else int(model.ego_lane_index)
        obs = LaneChangeObservation(
            t=t_now, station_m=float(self._lane_change_u), speed_mps=speed, free_flow_speed_mps=v0, lane_count=int(model.lane_count), lane_width_m=float(model.lane_width_m),
            physical_lane=int(model.physical_lane_index), current_target=current_target, traffic=traffic,
            permitted=bool(model.lane_change_permitted or getattr(self, '_track_lane_change_permitted', False)),
            regime_is_lmpc=(int(getattr(self, '_last_regime', 0)) == 1), kappa_horizon=horizon,
        )
        road_permitted = obs.permitted
        route = getattr(self, '_exit_route_runtime', None)
        if route is not None:
            from dataclasses import replace
            target, permitted = route.prepare_lane(self, vehicle_state_dict)
            # Exit preparation shares the joint observer's plan station with
            # every primary/inter-frame path and reference consumer.
            station=float(self._camera_lane_snapshot['mean'][0])
            self._lane_change_u=station
            obs = replace(obs, station_m=station, mandatory_target_lane=target, permitted=bool(obs.permitted and permitted))
            coordination = getattr(route, 'coordination_runtime', None)
            if coordination is not None and (coordination.qualification is not None or getattr(coordination, 'has_unqualified_gap_responses', False)):
                from av_stack.exit_coordination import StagedAdmission
                if coordination.qualification is not None and StagedAdmission.eligible(self, route, obs, road_permitted):
                    self._pending_exit_admission = StagedAdmission(
                        self, obs, gov, vehicle_state_dict, traj.get('reference_point'),
                        frame_values, road_permitted)
                    return
                obs = coordination.admission(self,obs,gov,vehicle_state_dict,
                    traj.get('reference_point'),frame_values,road_permitted)
        self._pf_finish_lane_change(obs, road_permitted, gov)

    def _pf_finish_lane_change(self, obs, road_permitted, gov):
        """Advance the existing planner once, with a resolved current input."""
        planner = self._lane_change_planner
        route = getattr(self, '_exit_route_runtime', None)
        previous_preparation = (planner.prepare_lane, planner.prepare_since)
        decision = planner.step(obs)
        runtime = getattr(route, 'coordination_runtime', None) if route is not None else None
        assessment = getattr(runtime, 'assessment', None)
        if (obs.coordinated_departure_required and isinstance(assessment, dict)
                and assessment.get('time_s') == obs.t):
            target = decision.target_lane if decision.reason == 'committed' else decision.candidate_lane
            lane, since = (previous_preparation if decision.reason == 'committed'
                           else (planner.prepare_lane, planner.prepare_since))
            elapsed = max(0., obs.t - since) if lane == target and math.isfinite(since) else 0.
            assessment['current_gap_confirmation'] = dict(required_s=planner.cfg.confirm_s,
                elapsed_s=elapsed, target_lane=int(target), time_s=obs.t,
                basis='existing_current_measured_gap')
        if route is not None:route.after_decision(decision)
        if route is not None:route.note_decision(planner,obs,decision,road_permitted,gov)
        self._lane_change_decision = decision
        self._lane_change_path = decision.path
        self._lane_target_index = int(decision.target_lane)

    def _pf_compute_steering(self, traj: dict, gov: dict, gated: dict, vehicle_state_dict: dict, fv: dict, timestamp: float) -> dict:
        """Compute steering/throttle/brake control command. Returns cmd dict."""
        reference_point = traj['reference_point']
        # Phase 3 (2026-11-12): the lane-change path's curvature is part of the reference both LMPC writers' feedforward sees.
        from av_stack.lane_change_reference import apply_to_reference as _lc_apply
        _lc_u = _lane_change_station(self, vehicle_state_dict)
        self._lane_change_kappa_ref = (_lc_apply(reference_point, getattr(self, '_lane_change_path', None), _lc_u) if _lc_u is not None else 0.0)
        trajectory = traj['trajectory']
        reference_lookahead = traj['reference_lookahead']
        current_speed = gated['current_speed']
        using_stale_data = gated['using_stale_data']
        current_path_curvature = gated['current_path_curvature']
        preview_curvature_abs = gated['preview_curvature_abs']
        control_dt = fv['control_dt']
        adjusted_target_speed = gov['adjusted_target_speed']
        target_speed_final = gov['target_speed_final']
        governor_target_speed_mps = float(
            gov.get('governor_target_speed_mps', adjusted_target_speed) or adjusted_target_speed
        )
        acc_target_speed_mps = gov.get('acc_target_speed_mps')
        planner_target_speed_applied_mps = float(
            gov.get('planner_target_speed_applied_mps', target_speed_final) or target_speed_final
        )
        final_longitudinal_target_mps = float(
            gov.get('final_longitudinal_target_mps', target_speed_final) or target_speed_final
        )
        final_longitudinal_owner_code = str(
            gov.get('final_longitudinal_owner_code', 'speed_governor') or 'speed_governor'
        )
        planned_accel = gov['planned_accel']
        gov_output = gov['gov_output']
        curve_intent_speed_guardrail_active = gov['curve_intent_speed_guardrail_active']
        curve_intent_speed_guardrail_cap_mps = gov['curve_intent_speed_guardrail_cap_mps']
        curve_intent_speed_guardrail_confidence = gov['curve_intent_speed_guardrail_confidence']
        curve_intent_speed_guardrail_state_active = bool(
            gov.get('curve_intent_speed_guardrail_state_active', False)
        )
        curve_intent_speed_guardrail_distance_ready = bool(
            gov.get('curve_intent_speed_guardrail_distance_ready', True)
        )
        curve_intent_speed_guardrail_distance_horizon_m = float(
            gov.get('curve_intent_speed_guardrail_distance_horizon_m', -1.0) or -1.0
        )
        curve_intent_speed_guardrail_startup_lockout = bool(
            gov.get('curve_intent_speed_guardrail_startup_lockout', False)
        )
        curve_cap_speed = gov.get('curve_cap_speed')
        curve_cap_active = bool(gov.get('curve_cap_active', False))
        curve_cap_reason = str(gov.get('curve_cap_reason', 'inactive') or 'inactive')
        curve_cap_margin_mps = float(gov.get('curve_cap_margin_mps', 0.0) or 0.0)
        curve_cap_shadow_mode = bool(gov.get('curve_cap_shadow_mode', True))
        speed_governor_feasibility_backstop_active = bool(
            gov.get('speed_governor_feasibility_backstop_active', False)
        )
        speed_governor_feasibility_backstop_speed = float(
            gov.get('speed_governor_feasibility_backstop_speed', -1.0) or -1.0
        )
        speed_governor_active_limiter_code = int(
            gov.get('speed_governor_active_limiter_code', 0) or 0
        )
        speed_governor_cap_tracking_active = bool(
            gov.get('speed_governor_cap_tracking_active', False)
        )
        speed_governor_cap_tracking_error_mps = float(
            gov.get('speed_governor_cap_tracking_error_mps', 0.0) or 0.0
        )
        speed_governor_cap_tracking_mode = str(
            gov.get('speed_governor_cap_tracking_mode', 'inactive') or 'inactive'
        )
        speed_governor_cap_tracking_mode_code = int(
            gov.get('speed_governor_cap_tracking_mode_code', 0) or 0
        )
        speed_governor_cap_tracking_recovery_frames = int(
            gov.get('speed_governor_cap_tracking_recovery_frames', 0) or 0
        )
        reference_velocity_effective = None
        post_jump_cooldown_active = self.post_jump_cooldown_frames > 0
        post_jump_reason_code = (
            self.post_jump_reason_code if post_jump_cooldown_active else POST_JUMP_REASON_NONE
        )
        reference_velocity_source_code = "final_longitudinal_target"
        speed_governor_cap_tracking_hard_ceiling_applied = bool(
            gov.get('speed_governor_cap_tracking_hard_ceiling_applied', False)
        )
        velocity_profile_speed_mps = float(
            gov.get('velocity_profile_speed_mps', -1.0) or -1.0
        )
        velocity_profile_active = bool(
            gov.get('velocity_profile_active', False)
        )
        velocity_profile_station_m = float(
            gov.get('velocity_profile_station_m', 0.0) or 0.0
        )
        curvature_primary_abs = float(gated.get('curvature_primary_abs', abs(current_path_curvature)) or 0.0)
        curvature_primary_source = str(gated.get('curvature_primary_source', 'lane_context') or 'lane_context')
        curvature_map_abs = float(gated.get('curvature_map_abs', 0.0) or 0.0)
        curvature_lane_context_abs = float(gated.get('curvature_lane_context_abs', 0.0) or 0.0)
        curvature_preview_abs = float(gated.get('curvature_preview_abs', preview_curvature_abs) or 0.0)
        curvature_source_diverged = bool(gated.get('curvature_source_diverged', False))
        curvature_map_authority_lost = bool(
            gated.get('curvature_map_authority_lost', curvature_source_diverged)
        )
        curvature_source_divergence_abs = float(
            gated.get('curvature_source_divergence_abs', 0.0) or 0.0
        )
        curvature_selection_reason = str(
            gated.get('curvature_selection_reason', 'map_unavailable') or 'map_unavailable'
        )
        map_health_ok = bool(gated.get('map_health_ok', False))
        track_match_ok = bool(gated.get('track_match_ok', False))
        map_segment_lookup_success_rate = float(
            gated.get('map_segment_lookup_success_rate', 0.0) or 0.0
        )
        map_teleport_skip_count = int(gated.get('map_teleport_skip_count', 0) or 0)
        map_odometer_jump_rate = float(gated.get('map_odometer_jump_rate', 0.0) or 0.0)
        teleport_guard_active = fv['teleport_guard_active']
        base_speed = float(self.original_target_speed)
        target_speed_planned = gov_output.planned_speed
        target_speed_ramp_active = False
        target_speed_slew_active = False
        # Safety config reads
        max_speed = self.safety_config.get('max_speed', 10.0)
        emergency_threshold = self.safety_config.get('emergency_brake_threshold', 2.0)
        prevention_threshold = self.safety_config.get('speed_prevention_threshold', 0.85)
        prevention_brake_threshold = self.safety_config.get('speed_prevention_brake_threshold', 0.9)
        prevention_brake_amount = self.safety_config.get('speed_prevention_brake_amount', 0.2)
        # Speed prevention: Check speed BEFORE computing control to prevent acceleration
        emergency_brake = False
        brake_override = 0.0
        if current_speed > max_speed * emergency_threshold:
            speed_excess = current_speed - (max_speed * emergency_threshold)
            brake_override = min(1.0, 0.6 + (speed_excess / 5.0))
            emergency_brake = True
            logger.warning(f"Emergency brake! Speed: {current_speed:.2f} m/s, Brake: {brake_override:.2f}")
        elif current_speed > max_speed:
            speed_excess = current_speed - max_speed
            brake_override = min(0.8, 0.4 + (speed_excess / 2.0))
            logger.warning(f"Speed limit exceeded! Speed: {current_speed:.2f} m/s, Brake: {brake_override:.2f}")

        if reference_point is None:
            # No valid trajectory - stop vehicle safely
            # FIXED: Still compute steering from last known reference or use zero
            if current_speed > 1.0:
                # Apply brake to slow down (proportional to speed)
                brake_override = max(brake_override, min(1.0, 0.3 + (current_speed / 10.0)))
            
            # Use zero steering when no trajectory (safety fallback)
            control_command = {
                'steering': 0.0, 
                'throttle': 0.0, 
                'brake': brake_override,
                'lateral_error': 0.0,
                'heading_error': 0.0,
                'total_error': 0.0,
                'pid_integral': 0.0,
                'pid_derivative': 0.0
            }
        else:
                # Post-jump cooldown: reduce aggressiveness for a short window after teleport
                if self.post_jump_cooldown_frames > 0:
                    cooldown_scale = self.safety_config.get('post_jump_speed_scale', 0.5)
                    reference_point['velocity'] = reference_point.get('velocity', 8.0) * cooldown_scale
                    reference_velocity_source_code = "post_jump_cooldown"

                # Limit reference velocity to prevent requesting high speeds
                if reference_point.get('velocity', 8.0) > max_speed:
                    reference_point['velocity'] = max_speed * 0.9  # 90% of max for safety
                    if reference_velocity_source_code == "final_longitudinal_target":
                        reference_velocity_source_code = "safety_max_speed_cap"
                reference_velocity_effective = float(reference_point.get('velocity', 0.0) or 0.0)
                gov_min_speed = self.speed_governor.config.comfort_governor_min_speed
                if gov_min_speed > 0:
                    reference_point['min_speed_floor'] = float(gov_min_speed)

                anticipation_signal = self._compute_curve_anticipation_signal(
                    reference_point,
                    path_curvature=float(current_path_curvature),
                    preview_curvature_abs=float(preview_curvature_abs),
                    distance_to_curve_start_m=gated.get('distance_to_curve_start_m'),
                )
                reference_point['curve_anticipation_score'] = anticipation_signal['score']
                reference_point['curve_anticipation_score_raw'] = anticipation_signal['score_raw']
                reference_point['curve_anticipation_active'] = anticipation_signal['active']
                reference_point['curve_anticipation_term_curvature'] = anticipation_signal['term_curvature']
                reference_point['curve_anticipation_term_heading'] = anticipation_signal['term_heading']
                reference_point['curve_anticipation_term_far_rise'] = anticipation_signal['term_far_rise']
                reference_point['curve_anticipation_heading_delta_abs'] = anticipation_signal['heading_delta_abs']
                reference_point['curve_anticipation_far_metric_abs'] = anticipation_signal['far_metric_abs']
                reference_point['curve_anticipation_far_metric_rise_abs'] = anticipation_signal['far_metric_rise_abs']
                reference_point['curve_anticipation_source'] = anticipation_signal['source']
                reference_point['curve_anticipation_distance_weight'] = anticipation_signal['distance_weight']

                # Ground-truth state for MPC.
                # Use the at-car selected lane center when Unity exports it; keep the
                # lookahead center separately for debug/perception-alignment analysis.
                gt_lane_center_x_lookahead = vehicle_state_dict.get('groundTruthLaneCenterXLookahead')
                if gt_lane_center_x_lookahead is None:
                    gt_lane_center_x_lookahead = vehicle_state_dict.get(
                        'ground_truth_lane_center_x_lookahead'
                    )
                if gt_lane_center_x_lookahead is None:
                    gt_lane_center_x_lookahead = vehicle_state_dict.get('groundTruthLaneCenterX')
                if gt_lane_center_x_lookahead is None:
                    gt_lane_center_x_lookahead = vehicle_state_dict.get(
                        'ground_truth_lane_center_x'
                    )
                gt_lane_center_x_at_car = vehicle_state_dict.get('groundTruthLaneCenterXAtCar')
                if gt_lane_center_x_at_car is None:
                    gt_lane_center_x_at_car = vehicle_state_dict.get(
                        'ground_truth_lane_center_x_at_car'
                    )
                # The at-car lateral reference for the camera writer — the LaneModel's target-lane cross-track, or Unity's selected-lane field
                # (`trajectory.lane_reference_source`); the inter-frame writer reads the same helper (T-CAP-MULTILANE-HIGHWAY Phase 2).
                gt_lane_cross_track_road_frame_at_car = self._lane_reference_cross_track(vehicle_state_dict)

                gt_cross_track = None
                gt_cross_track_source_code = ''
                if gt_lane_cross_track_road_frame_at_car is not None:
                    gt_cross_track = float(gt_lane_cross_track_road_frame_at_car)
                    gt_cross_track_source_code = 'road_frame_at_car'
                elif gt_lane_center_x_at_car is not None:
                    gt_cross_track = float(gt_lane_center_x_at_car)
                    gt_cross_track_source_code = 'vehicle_frame_at_car'
                elif gt_lane_center_x_lookahead is not None:
                    gt_cross_track = float(gt_lane_center_x_lookahead)
                    gt_cross_track_source_code = 'legacy_lookahead'

                if gt_cross_track is not None:
                    reference_point['gt_cross_track_m'] = gt_cross_track
                if gt_lane_cross_track_road_frame_at_car is not None:
                    reference_point['gt_cross_track_road_frame_at_car_m'] = float(
                        gt_lane_cross_track_road_frame_at_car
                    )
                if gt_lane_center_x_at_car is not None:
                    reference_point['gt_cross_track_at_car_m'] = float(gt_lane_center_x_at_car)
                    reference_point['gt_cross_track_vehicle_frame_at_car_m'] = float(
                        gt_lane_center_x_at_car
                    )
                if gt_lane_center_x_lookahead is not None:
                    reference_point['gt_cross_track_lookahead_m'] = float(
                        gt_lane_center_x_lookahead
                    )
                if gt_cross_track is None:
                    # Gated perception lane center: same convention (+right)
                    gated_left = gated.get('left_lane_line_x')
                    gated_right = gated.get('right_lane_line_x')
                    if gated_left is not None and gated_right is not None:
                        reference_point['gt_cross_track_m'] = float(gated_left + gated_right) / 2.0
                        gt_cross_track_source_code = 'perception_fallback'
                    else:
                        reference_point['gt_cross_track_m'] = None
                        gt_cross_track_source_code = 'none'
                reference_point['gt_cross_track_at_car_m'] = (
                    float(gt_lane_center_x_at_car) if gt_lane_center_x_at_car is not None else None
                )
                reference_point['gt_cross_track_lookahead_m'] = (
                    float(gt_lane_center_x_lookahead)
                    if gt_lane_center_x_lookahead is not None
                    else None
                )
                reference_point['gt_cross_track_control_source_code'] = gt_cross_track_source_code
                reference_point['gt_cross_track_source_code'] = gt_cross_track_source_code
                reference_point['gt_heading_error_rad'] = (float(vehicle_state_dict.get('headingDeltaDeg', 0.0)) * (np.pi / 180.0)
                                                          - _lane_change_path_heading_rad(getattr(self, '_lane_change_path', None), vehicle_state_dict,
                                                                                          _lane_change_station(self, vehicle_state_dict)))   # Phase 3: relative to the lane-change path while active
                # The LMPC's heading state (course when `mpc_heading_error_source: course`); `gt_heading_error_rad` stays the body heading for Stanley.
                reference_point['lmpc_heading_error_rad'] = self._lmpc_heading_error_rad(vehicle_state_dict, float(vehicle_state_dict.get('speed', 0.0) or 0.0))
                # Unity's GT lookahead distance (6.0 m): the ONE preview distance of the LMPC lookahead-augmented cost for both
                # writers (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3, 2026-11-10; `mpc_lookahead_cost_distance_source: gt_lookahead`).
                _gt_ld = vehicle_state_dict.get('groundTruthLookaheadDistance')
                if _gt_ld is None:
                    _gt_ld = vehicle_state_dict.get('ground_truth_lookahead_distance')
                if _gt_ld is not None:
                    try:
                        reference_point['gt_lookahead_distance_m'] = float(_gt_ld)
                    except (TypeError, ValueError):
                        pass

                # 3. Control: Compute control commands
                current_state = {
                    'heading': self._extract_heading(vehicle_state_dict),
                    'speed': current_speed,
                    'position': self._extract_position(vehicle_state_dict),
                    'road_center_reference_t': vehicle_state_dict.get(
                        'roadCenterReferenceT',
                        vehicle_state_dict.get('road_center_reference_t')
                    ),
                    'angular_velocity_y': float(
                        vehicle_state_dict.get('angularVelocity', {}).get('y', 0.0)
                    ),
                    'dynamic_model_lf': float(vehicle_state_dict.get('dynamicModelLf', 0.0)),
                    'dynamic_model_lr': float(vehicle_state_dict.get('dynamicModelLr', 0.0)),
                    'dynamic_model_mass': float(vehicle_state_dict.get('dynamicModelMass', 0.0)),
                    'dynamic_model_iz': float(vehicle_state_dict.get('dynamicModelIz', 0.0)),
                    'steering_angle_actual_deg': float(
                        vehicle_state_dict.get('steeringAngleActual',
                            vehicle_state_dict.get('steering_angle_actual', 0.0))
                    ),
                    # Unity's max steer at the current speed (deg), per frame (T-STANLEY-FF-SPEED-MAP). NaN when absent.
                    'max_steer_angle_deg_at_speed': float(vehicle_state_dict.get('maxSteerAtSpeedDeg', float('nan')) or float('nan')),
                    # Unity's applied brake acceleration (≤ 0), 0.0 on a legacy player (T-ACC-BRAKE-ACTUATOR-SATURATION arm key).
                    'brake_accel_applied_mps2': float(vehicle_state_dict.get('brakeAccelAppliedMps2', 0.0) or 0.0),
                    # Plant audit (T-UNITY-SPEED-PREVENTION-BAND): throttle the wheels got (NaN on a pre-2026-11-08 player), clamp.
                    'throttle_effective': (float(vehicle_state_dict['throttleEffective']) if vehicle_state_dict.get('throttleEffective') is not None else float('nan')),
                    'speed_clamp_active': int(vehicle_state_dict.get('speedClampActive') or 0),
                    'road_heading_centered_tangent': int(vehicle_state_dict.get('roadHeadingCenteredTangent') or 0),
                    'path_curvature_horizontal_projection': int(vehicle_state_dict.get('pathCurvatureHorizontalProjection') or 0),   # 2026-11-13 GT curvature arm
                    'gt_station_projection_traffic': int(vehicle_state_dict.get('gtStationProjectionTraffic') or 0),   # 2026-11-16 GT station arms
                    'gt_station_projection_ego': int(vehicle_state_dict.get('gtStationProjectionEgo') or 0),
                    'gt_station_m': (float(vehicle_state_dict['gtStationM']) if vehicle_state_dict.get('gtStationM') is not None else float('nan')),
                    'traffic_vehicle_typed_visuals': int(vehicle_state_dict.get('trafficVehicleTypedVisuals') or 0),
                    'spawn_at_ride_height': int(vehicle_state_dict.get('spawnAtRideHeight') or 0),   # 2026-11-22 spawn arm + the spawn's collision impulse
                    'chassis_collision_impulse_max_ns': (float(vehicle_state_dict['chassisCollisionImpulseMaxNs']) if vehicle_state_dict.get('chassisCollisionImpulseMaxNs') is not None else float('nan')),
                    'ego_initial_speed_mps': float(vehicle_state_dict.get('egoInitialSpeedMps') or 0.0),   # 2026-11-25 rolling-start arm (0 = a standing start)
                    'course_delta_deg': (float(vehicle_state_dict['courseDeltaDeg']) if vehicle_state_dict.get('courseDeltaDeg') is not None else float('nan')),
                    'body_slip_deg': (float(vehicle_state_dict['bodySlipDeg']) if vehicle_state_dict.get('bodySlipDeg') is not None else float('nan')),
                    'speed_clamp_cut_mps': float(vehicle_state_dict.get('speedClampCutMps') or 0.0),
                    'tyre_substeps': int(vehicle_state_dict.get('tyreSubsteps') or 0),
                }
                
                # One-shot: apply Unity ground truth geometry to MPC params
                if not self._unity_geometry_applied:
                    if vehicle_state_dict.get('dynamicModelParamsReady', False):
                        _lf = float(vehicle_state_dict.get('dynamicModelLf', 0.0))
                        _lr = float(vehicle_state_dict.get('dynamicModelLr', 0.0))
                        _mass = float(vehicle_state_dict.get('dynamicModelMass', 0.0))
                        _iz = float(vehicle_state_dict.get('dynamicModelIz', 0.0))
                        if (0.5 < _lf < 3.0 and 0.5 < _lr < 3.0
                                and 500 < _mass < 5000 and 200 < _iz < 10000):
                            self._apply_unity_geometry(_lf, _lr, _mass, _iz)
                            self._unity_geometry_applied = True

                # ACC IDM-accel routing (acc-idm-accel-plumbing.md Commit C — active).
                # Pre-control decision: when routing is active + not in shadow + ACC
                # is active + IDM wants to decelerate, override planner-side planned_accel
                # with the IDM accel so it reaches the longitudinal controller directly.
                # The post-call block below populates the telemetry fields.
                _long_cfg_pre = self.config.get('control', {}).get('longitudinal', {})
                _acc_routing_enabled = bool(_long_cfg_pre.get('acc_idm_accel_routing_enabled', False))
                _acc_routing_shadow = bool(_long_cfg_pre.get('acc_idm_accel_routing_shadow_mode', True))
                _acc_active_now = bool(vehicle_state_dict.get('acc_active', 0.0))
                _idm_accel_shadow = float(vehicle_state_dict.get('acc_idm_accel_mps2', 0.0) or 0.0)
                _acc_state_code_now = str(vehicle_state_dict.get('acc_state_code', '') or '')
                # T-ACC-EQ-BIAS (2026-09-26): with decel-only routing, IDM's positive
                # acceleration never reached the controller; the ACC overlays also
                # disable the accel PID, so the P-only speed loop needed a standing
                # +1.0–1.6 m/s droop to hold speed against the plant's rolling
                # resistance, and IDM could only supply that target lead by parking
                # the gap 4–6 m above its own equilibrium. Routing both signs closes
                # the loop on IDM's actual command (harness: bias +3.1 → 0.0 m).
                # acc_idm_accel_routing_positive is the kill-switch (code default off).
                _route_positive = bool(_long_cfg_pre.get('acc_idm_accel_routing_positive', False))
                _route_idm_to_ctrl = (
                    _acc_routing_enabled
                    and not _acc_routing_shadow
                    and _acc_active_now
                    and (_idm_accel_shadow < 0.0 or _route_positive)
                )
                _reference_accel_for_ctrl = (
                    _idm_accel_shadow if _route_idm_to_ctrl else planned_accel
                )
                _route_exit_accel = False
                if gov.get('final_longitudinal_owner_code') == 'exit_yield':
                    _exit_accel = float(gov['exit_yield_accel_mps2'])
                    if _reference_accel_for_ctrl is None or _exit_accel < _reference_accel_for_ctrl:
                        _reference_accel_for_ctrl = _exit_accel
                        _route_exit_accel = True


                # T-G2-ROLLBACK-UNSIGNED-SPEED: the longitudinal controller's standstill hold also brakes against a backward roll |v| cannot show.
                _v_signed = signed_longitudinal_speed(vehicle_state_dict)
                self.controller.longitudinal_controller.rolling_back = bool(_v_signed is not None and _v_signed < -ROLLBACK_SPEED_MPS)
                _coord_route = getattr(self, '_exit_route_runtime', None)
                if _coord_route is not None and getattr(_coord_route, 'coordination_runtime', None) is not None:
                    from behavior.coordinated_prediction import FirstControl
                    _coord_route.note_prediction(self, gov, vehicle_state_dict, FirstControl(
                        reference_point.get('velocity'), _reference_accel_for_ctrl,
                        _acc_state_code_now, _idm_accel_shadow,
                        bool(_route_idm_to_ctrl and not _route_exit_accel),
                        bool(getattr(self, 'emergency_stop_latched', False)),
                        control_dt, reference_point.get('curvature'),
                        reference_point.get('min_speed_floor'), fv.get('smoothed_grade', 0.0),
                    ))
                # Get control command with metadata for recording
                control_command = self.controller.compute_control(
                    current_state,
                    reference_point,
                    return_metadata=True,
                    dt=control_dt,
                    reference_accel=_reference_accel_for_ctrl,
                    using_stale_perception=using_stale_data,
                    grade_rad=fv.get('smoothed_grade', 0.0),
                    acc_state_code=_acc_state_code_now,
                    reference_accel_is_idm=bool(_route_idm_to_ctrl and not _route_exit_accel),
                )
                # Silent e_lat dropout detection.
                # A "silent dropout" is when the perception layer returns e_lat≈0
                # (lane centre appears centred) without triggering the stale hold
                # flag — causing the car to drift undetected.  We track consecutive
                # silent frames and annotate each one for post-hoc analysis.
                _mpc_e_lat_now = float(control_command.get('mpc_e_lat', 0.0))
                _on_curve = abs(float(current_path_curvature)) > 0.003 or abs(float(preview_curvature_abs)) > 0.003
                _is_silent = (
                    abs(_mpc_e_lat_now) < self._silent_elat_threshold_m
                    and not using_stale_data
                    and _on_curve
                )
                if _is_silent:
                    self._silent_elat_dropout_frames += 1
                else:
                    self._silent_elat_dropout_frames = 0
                control_command['diag_silent_elat_dropout_active'] = _is_silent
                # mpc_elat_ramp_active is set in VehicleController from mpc_result['elat_ramp_active'].

                control_command['target_speed_raw'] = base_speed
                control_command['target_speed_post_limits'] = governor_target_speed_mps
                control_command['target_speed_planned'] = target_speed_planned
                control_command['target_speed_final'] = target_speed_final
                control_command['governor_target_speed_mps'] = governor_target_speed_mps
                control_command['acc_target_speed_mps'] = (
                    float(acc_target_speed_mps)
                    if acc_target_speed_mps is not None and np.isfinite(float(acc_target_speed_mps))
                    else np.nan
                )
                # ACC IDM-accel routing telemetry. The routing decision itself
                # was made pre-compute_control above; here we just populate the
                # fields so downstream recorders know which path was taken.
                if _route_exit_accel:
                    control_command['reference_accel_mps2'] = _reference_accel_for_ctrl
                    control_command['reference_accel_source'] = 'exit_yield'
                elif _route_idm_to_ctrl:
                    control_command['reference_accel_mps2'] = _idm_accel_shadow
                    control_command['reference_accel_source'] = 'acc_idm'
                else:
                    # T-LONG-ARC-SPEED-SHORTFALL (2026-11-07): record the planner accel the controller actually received
                    # (was NaN whenever IDM was not routed, so no recording showed that the planner asks for 0 at target).
                    control_command['reference_accel_mps2'] = (
                        float(planned_accel) if planned_accel is not None else float('nan')
                    )
                    if not _acc_routing_enabled:
                        control_command['reference_accel_source'] = 'disabled'
                    elif _acc_routing_shadow:
                        control_command['reference_accel_source'] = 'shadow'
                    elif not _acc_active_now:
                        control_command['reference_accel_source'] = 'acc_inactive'
                    else:
                        # routing active + ACC active but IDM accel >= 0 and positive
                        # routing off → planner-owned path (legacy)
                        control_command['reference_accel_source'] = 'planner'
                control_command['acc_idm_accel_shadow_mps2'] = _idm_accel_shadow
                control_command['planner_target_speed_applied_mps'] = planner_target_speed_applied_mps
                control_command['final_longitudinal_target_mps'] = final_longitudinal_target_mps
                control_command['final_longitudinal_owner_code'] = final_longitudinal_owner_code
                control_command['reference_velocity_source_code'] = reference_velocity_source_code
                control_command['target_speed_slew_active'] = target_speed_slew_active
                control_command['target_speed_ramp_active'] = target_speed_ramp_active
                control_command['speed_governor_active_limiter'] = gov_output.active_limiter
                control_command['speed_owner_binding'] = str(gov.get('speed_owner_binding', 'none') or 'none')   # T-SPEED-OWNER-CONSOLIDATION P2
                control_command['profile_posted_limit_mps'] = float(gov.get('profile_posted_limit_mps', np.nan))   # T-LONG-POSTED-LIMIT-NOT-IN-TARGET
                control_command['speed_governor_active_limiter_code'] = (
                    speed_governor_active_limiter_code
                )
                control_command['speed_governor_comfort_speed'] = gov_output.comfort_speed if gov_output.comfort_speed < 1e6 else -1.0
                control_command['speed_governor_preview_speed'] = gov_output.preview_speed if gov_output.preview_speed is not None else -1.0
                control_command['speed_governor_horizon_speed'] = gov_output.horizon_speed if gov_output.horizon_speed is not None else -1.0
                control_command['speed_governor_curve_cap_speed'] = (
                    float(curve_cap_speed) if curve_cap_speed is not None else -1.0
                )
                control_command['speed_governor_curve_cap_active'] = bool(curve_cap_active)
                control_command['speed_governor_curve_cap_reason'] = str(curve_cap_reason)
                control_command['speed_governor_curve_cap_margin_mps'] = float(curve_cap_margin_mps)
                control_command['speed_governor_curve_cap_shadow_mode'] = bool(curve_cap_shadow_mode)
                control_command['speed_governor_cap_tracking_active'] = bool(
                    speed_governor_cap_tracking_active
                )
                control_command['speed_governor_cap_tracking_error_mps'] = float(
                    speed_governor_cap_tracking_error_mps
                )
                control_command['speed_governor_cap_tracking_mode'] = str(
                    speed_governor_cap_tracking_mode
                )
                control_command['speed_governor_cap_tracking_mode_code'] = int(
                    speed_governor_cap_tracking_mode_code
                )
                control_command['speed_governor_cap_tracking_recovery_frames'] = int(
                    speed_governor_cap_tracking_recovery_frames
                )
                control_command['speed_governor_cap_tracking_hard_ceiling_applied'] = bool(
                    speed_governor_cap_tracking_hard_ceiling_applied
                )
                control_command['velocity_profile_speed_mps'] = float(velocity_profile_speed_mps)
                control_command['velocity_profile_active'] = bool(velocity_profile_active)
                control_command['velocity_profile_station_m'] = float(velocity_profile_station_m)
                control_command['curve_intent_speed_guardrail_active'] = bool(
                    curve_intent_speed_guardrail_active
                )
                control_command['curve_intent_speed_guardrail_cap_mps'] = float(
                    curve_intent_speed_guardrail_cap_mps
                )
                control_command['curve_intent_speed_guardrail_confidence'] = (
                    float(curve_intent_speed_guardrail_confidence)
                    if np.isfinite(curve_intent_speed_guardrail_confidence)
                    else float("nan")
                )
                control_command['curve_intent_speed_guardrail_state_active'] = bool(
                    curve_intent_speed_guardrail_state_active
                )
                control_command['curve_intent_speed_guardrail_distance_ready'] = bool(
                    curve_intent_speed_guardrail_distance_ready
                )
                control_command['curve_intent_speed_guardrail_distance_horizon_m'] = float(
                    curve_intent_speed_guardrail_distance_horizon_m
                )
                control_command['curve_intent_speed_guardrail_startup_lockout'] = bool(
                    curve_intent_speed_guardrail_startup_lockout
                )
                control_command['speed_governor_feasibility_backstop_active'] = bool(
                    speed_governor_feasibility_backstop_active
                )
                control_command['speed_governor_feasibility_backstop_speed'] = float(
                    speed_governor_feasibility_backstop_speed
                )
                control_command['curvature_primary_abs'] = float(curvature_primary_abs)
                control_command['curvature_primary_source'] = str(curvature_primary_source)
                control_command['curvature_map_abs'] = float(curvature_map_abs)
                control_command['curvature_lane_context_abs'] = float(curvature_lane_context_abs)
                control_command['curvature_preview_abs'] = float(curvature_preview_abs)
                control_command['curvature_source_diverged'] = bool(curvature_source_diverged)
                control_command['curvature_map_authority_lost'] = bool(
                    curvature_map_authority_lost
                )
                control_command['curvature_source_divergence_abs'] = float(
                    curvature_source_divergence_abs
                )
                control_command['curvature_selection_reason'] = str(curvature_selection_reason)
                control_command['map_health_ok'] = bool(map_health_ok)
                control_command['track_match_ok'] = bool(track_match_ok)
                control_command['map_segment_lookup_success_rate'] = float(
                    map_segment_lookup_success_rate
                )
                control_command['map_teleport_skip_count'] = int(map_teleport_skip_count)
                control_command['map_odometer_jump_rate'] = float(map_odometer_jump_rate)

                consistency_tol = max(1e-3, float(self._curvature_divergence_threshold))
                controller_path = control_command.get('path_curvature_input')
                controller_path_abs = (
                    abs(float(controller_path))
                    if isinstance(controller_path, (int, float))
                    and np.isfinite(float(controller_path))
                    else None
                )
                # Use the raw (pre-smoothing) curvature the governor received as input,
                # not the smoothed value it uses internally — smoothing lag would cause
                # false governor_curvature_mismatch flags after rapid source switches.
                governor_path = gov.get('path_curvature_raw', gov.get('path_curvature'))
                governor_path_abs = (
                    abs(float(governor_path))
                    if isinstance(governor_path, (int, float))
                    and np.isfinite(float(governor_path))
                    else None
                )
                intent_path = control_command.get('curve_intent_term_path')
                intent_path_abs = (
                    abs(float(intent_path))
                    if isinstance(intent_path, (int, float))
                    and np.isfinite(float(intent_path))
                    else None
                )
                consistent_controller = bool(
                    controller_path_abs is not None
                    and abs(float(controller_path_abs) - float(curvature_primary_abs)) <= consistency_tol
                )
                consistent_governor = bool(
                    governor_path_abs is not None
                    and abs(float(governor_path_abs) - float(curvature_primary_abs)) <= consistency_tol
                )
                consistent_intent = bool(
                    intent_path_abs is not None
                    and abs(float(intent_path_abs) - float(curvature_primary_abs)) <= consistency_tol
                )
                mismatch_reasons = []
                if not consistent_controller:
                    mismatch_reasons.append("controller_curvature_mismatch")
                if not consistent_governor:
                    mismatch_reasons.append("governor_curvature_mismatch")
                if not consistent_intent:
                    mismatch_reasons.append("intent_path_mismatch")
                # curve_intent_term_path is a dimensionless [0,1] confidence score,
                # not a curvature in 1/m — comparing it to curvature_primary_abs with
                # the same tolerance is a unit mismatch. Keep consistent_intent as a
                # diagnostic field but exclude it from the core consistent_all gate.
                consistent_all = bool(consistent_controller and consistent_governor)
                control_command['curvature_contract_consistent_controller'] = bool(
                    consistent_controller
                )
                control_command['curvature_contract_consistent_governor'] = bool(
                    consistent_governor
                )
                control_command['curvature_contract_consistent_intent'] = bool(
                    consistent_intent
                )
                control_command['curvature_contract_consistent_all'] = bool(consistent_all)
                control_command['curvature_contract_mismatch_reason'] = (
                    ",".join(mismatch_reasons) if mismatch_reasons else "none"
                )
                
                # If emergency braking was triggered, override throttle/brake but keep steering
                if brake_override > 0:
                    control_command['throttle'] = 0.0
                    control_command['brake'] = brake_override
                    # Keep steering for safety (steer while braking)
                
                # Post-jump cooldown: clamp steering/throttle to avoid oscillation
                if self.post_jump_cooldown_frames > 0:
                    steering_scale = self.safety_config.get('post_jump_steering_scale', 0.6)
                    control_command['steering'] = np.clip(
                        control_command.get('steering', 0.0) * steering_scale,
                        -self.controller.lateral_controller.max_steering,
                        self.controller.lateral_controller.max_steering,
                    )
                    control_command['throttle'] = control_command.get('throttle', 0.0) * cooldown_scale
                
                # Speed prevention: Limit throttle when approaching speed limit
                # FIXED: Start prevention earlier (at 70% instead of 85%)
                longitudinal_cfg = self.control_config.get('longitudinal', {})
                throttle_limit_threshold = longitudinal_cfg.get('throttle_limit_threshold', 0.70)  # FIXED: was 0.8
                throttle_reduction_factor = longitudinal_cfg.get('throttle_reduction_factor', 0.2)  # FIXED: was 0.3
                
                # Start prevention earlier - at 70% of max speed (7.0 m/s for 10 m/s max)
                if current_speed > max_speed * prevention_threshold:
                    # Aggressively reduce throttle to prevent exceeding limit
                    # FIXED: More aggressive reduction
                    throttle_reduction = 1.0 - ((current_speed - max_speed * prevention_threshold) / (max_speed * (1.0 - prevention_threshold)))
                    throttle_reduction = max(0.0, min(1.0, throttle_reduction))
                    control_command['throttle'] = control_command.get('throttle', 0.0) * throttle_reduction * throttle_reduction_factor
                    
                    # If still accelerating, apply light brake (FIXED: start at 80% instead of 90%)
                    if current_speed > max_speed * prevention_brake_threshold:
                        control_command['throttle'] = 0.0
                        # FIXED: More aggressive brake amount (was 0.2, now 0.4)
                        control_command['brake'] = max(control_command.get('brake', 0.0), prevention_brake_amount)
                
                # Launch throttle ramp: cap throttle during stop -> start transitions
                launch_cap_active = False
                launch_cap = 0.0
                if not self.speed_planner_enabled:
                    launch_stop_threshold = longitudinal_cfg.get('launch_throttle_stop_threshold', 0.5)
                    launch_ramp_seconds = longitudinal_cfg.get('launch_throttle_ramp_seconds', 0.0)
                    launch_cap_min = longitudinal_cfg.get('launch_throttle_cap_min', 0.1)
                    launch_cap_max = longitudinal_cfg.get('launch_throttle_cap_max', 0.6)
                    launch_rearm_hysteresis = longitudinal_cfg.get('launch_throttle_rearm_hysteresis', 0.5)
                    launch_stop_hold_seconds = longitudinal_cfg.get('launch_throttle_stop_hold_seconds', 0.5)
                    launch_rearm_speed = float(launch_stop_threshold) + float(launch_rearm_hysteresis)
                    if launch_ramp_seconds > 0.0:
                        if current_speed > launch_rearm_speed:
                            self.launch_throttle_ramp_armed = True
                        if current_speed <= launch_stop_threshold:
                            if self.launch_stop_candidate_start_time is None:
                                self.launch_stop_candidate_start_time = float(timestamp)
                        else:
                            self.launch_stop_candidate_start_time = None
                        if self.launch_throttle_ramp_start_time is None and self.launch_throttle_ramp_armed:
                            if (
                                current_speed <= launch_stop_threshold
                                and control_command.get('throttle', 0.0) > 0.0
                                and self.launch_stop_candidate_start_time is not None
                                and (float(timestamp) - self.launch_stop_candidate_start_time) >= float(launch_stop_hold_seconds)
                            ):
                                self.launch_throttle_ramp_start_time = float(timestamp)
                                self.launch_throttle_ramp_armed = False
                        if self.launch_throttle_ramp_start_time is not None:
                            elapsed = max(0.0, float(timestamp) - self.launch_throttle_ramp_start_time)
                            if elapsed >= float(launch_ramp_seconds):
                                self.launch_throttle_ramp_start_time = None
                            else:
                                ratio = min(1.0, elapsed / float(launch_ramp_seconds))
                                launch_cap = float(launch_cap_min + (launch_cap_max - launch_cap_min) * ratio)
                                launch_cap_active = True
                                if control_command.get('throttle', 0.0) > 0.0:
                                    control_command['throttle'] = min(control_command['throttle'], launch_cap)
                control_command['launch_throttle_cap'] = launch_cap
                control_command['launch_throttle_cap_active'] = launch_cap_active

                # Additional safety: Ensure we don't exceed speed limit
                # CRITICAL FIX: Use proportional brake instead of hard 0.8 to prevent sudden stops
                if current_speed > max_speed:  # Over limit (shouldn't happen with prevention)
                    control_command['throttle'] = 0.0
                    # Use proportional brake (already set by brake_override above, but ensure minimum)
                    # Don't override if brake_override is already set (emergency brake case)
                    if brake_override == 0.0:
                        speed_excess = current_speed - max_speed
                        control_command['brake'] = max(control_command.get('brake', 0.0), min(0.8, 0.4 + (speed_excess / 2.0)))

        control_command.setdefault('speed_governor_feasibility_backstop_active', bool(speed_governor_feasibility_backstop_active))
        control_command.setdefault('speed_governor_feasibility_backstop_speed', float(speed_governor_feasibility_backstop_speed))
        control_command.setdefault('curvature_primary_abs', float(curvature_primary_abs))
        control_command.setdefault('curvature_primary_source', str(curvature_primary_source))
        control_command.setdefault('curvature_map_abs', float(curvature_map_abs))
        control_command.setdefault('curvature_lane_context_abs', float(curvature_lane_context_abs))
        control_command.setdefault('curvature_preview_abs', float(curvature_preview_abs))
        control_command.setdefault('curvature_source_diverged', bool(curvature_source_diverged))
        control_command.setdefault(
            'curvature_map_authority_lost', bool(curvature_map_authority_lost)
        )
        control_command.setdefault('curvature_source_divergence_abs', float(curvature_source_divergence_abs))
        control_command.setdefault('curvature_selection_reason', str(curvature_selection_reason))
        control_command.setdefault('map_health_ok', bool(map_health_ok))
        control_command.setdefault('track_match_ok', bool(track_match_ok))
        control_command.setdefault('map_segment_lookup_success_rate', float(map_segment_lookup_success_rate))
        control_command.setdefault('map_teleport_skip_count', int(map_teleport_skip_count))
        control_command.setdefault('map_odometer_jump_rate', float(map_odometer_jump_rate))
        control_command.setdefault('teleport_detected', bool(fv.get('teleport_detected', False)))
        control_command.setdefault('teleport_jump_m', float(fv.get('teleport_jump_m', 0.0)))
        control_command.setdefault(
            'teleport_expected_motion_m',
            float(fv.get('teleport_expected_motion_m', np.nan)),
        )
        control_command.setdefault(
            'teleport_motion_ratio',
            float(fv.get('teleport_motion_ratio', np.nan)),
        )
        control_command.setdefault(
            'teleport_guard_suppressed',
            bool(fv.get('teleport_guard_suppressed', False)),
        )
        control_command.setdefault(
            'teleport_continuity_suspect',
            bool(fv.get('teleport_continuity_suspect', False)),
        )
        control_command.setdefault(
            'teleport_guard_reason_code',
            str(fv.get('teleport_guard_reason_code', TELEPORT_GUARD_REASON_NONE)),
        )
        control_command.setdefault(
            'teleport_dynamic_threshold_m',
            float(fv.get('teleport_dynamic_threshold_m', np.nan)),
        )
        control_command.setdefault(
            'teleport_hard_override_threshold_m',
            float(fv.get('teleport_hard_override_threshold_m', np.nan)),
        )
        control_command.setdefault(
            'teleport_effective_dt_s',
            float(fv.get('teleport_effective_dt_s', np.nan)),
        )
        control_command.setdefault(
            'teleport_unity_dt_s',
            float(fv.get('teleport_unity_dt_s', np.nan)),
        )
        control_command.setdefault(
            'reference_velocity_effective',
            float(reference_velocity_effective) if reference_velocity_effective is not None else np.nan,
        )
        control_command.setdefault('post_jump_cooldown_active', bool(post_jump_cooldown_active))
        control_command.setdefault(
            'post_jump_cooldown_frames_remaining',
            int(self.post_jump_cooldown_frames),
        )
        control_command.setdefault('post_jump_reason_code', str(post_jump_reason_code))
        control_command.setdefault('curvature_contract_consistent_controller', False)
        control_command.setdefault('curvature_contract_consistent_governor', False)
        control_command.setdefault('curvature_contract_consistent_intent', False)
        control_command.setdefault('curvature_contract_consistent_all', False)
        control_command.setdefault('curvature_contract_mismatch_reason', 'missing_reference')
        control_command.setdefault('path_curvature_source_used', 'missing_reference')
        control_command.setdefault('path_curvature_primary_abs', float(curvature_primary_abs))
        control_command.setdefault('path_curvature_lane_abs', float(curvature_lane_context_abs))
        control_command.setdefault(
            'curve_activation_blocker_mode',
            str(reference_point.get('curve_activation_blocker_mode', 'none') or 'none'),
        )
        control_command.setdefault(
            'curve_local_arm_phase_deficit',
            float(reference_point.get('curve_local_arm_phase_deficit', 0.0) or 0.0),
        )
        control_command.setdefault(
            'curve_local_arm_effect_score',
            float(reference_point.get('curve_local_arm_effect_score', 0.0) or 0.0),
        )
        control_command.setdefault(
            'curve_local_arm_effect_heading_term',
            float(reference_point.get('curve_local_arm_effect_heading_term', 0.0) or 0.0),
        )
        control_command.setdefault(
            'curve_local_arm_effect_lateral_shift_term',
            float(reference_point.get('curve_local_arm_effect_lateral_shift_term', 0.0) or 0.0),
        )
        control_command.setdefault(
            'curve_local_arm_effect_time_support_term',
            float(reference_point.get('curve_local_arm_effect_time_support_term', 0.0) or 0.0),
        )
        control_command.setdefault(
            'curve_local_dynamic_sustain_effect_score',
            float(reference_point.get('curve_local_dynamic_sustain_effect_score', 0.0) or 0.0),
        )
        curve_preactivation_diag = self._compute_curve_preactivation_diag(
            reference_point=reference_point,
            control_command=control_command,
            current_speed=float(current_speed),
        )
        control_command.setdefault(
            'curve_preactivation_authority_weight',
            float(curve_preactivation_diag.get('curve_preactivation_authority_weight', 0.0)),
        )
        control_command.setdefault(
            'curve_preactivation_authority_active',
            bool(curve_preactivation_diag.get('curve_preactivation_authority_active', False)),
        )
        control_command.setdefault(
            'curve_preactivation_blocker_mode',
            str(curve_preactivation_diag.get('curve_preactivation_blocker_mode', 'none') or 'none'),
        )
        control_command.setdefault(
            'curve_preactivation_preview_weight',
            float(curve_preactivation_diag.get('curve_preactivation_preview_weight', 0.0)),
        )
        control_command.setdefault(
            'curve_preactivation_speed_weight',
            float(curve_preactivation_diag.get('curve_preactivation_speed_weight', 0.0)),
        )
        control_command.setdefault(
            'curve_preactivation_curvature_weight',
            float(curve_preactivation_diag.get('curve_preactivation_curvature_weight', 0.0)),
        )
        control_command.setdefault(
            'curve_preactivation_distance_weight',
            float(curve_preactivation_diag.get('curve_preactivation_distance_weight', 0.0)),
        )
        control_command.setdefault(
            'curve_preactivation_kappa_floor',
            float(curve_preactivation_diag.get('curve_preactivation_kappa_floor', 0.0)),
        )
        control_command.setdefault(
            'curve_preactivation_lookahead_target',
            float(curve_preactivation_diag.get('curve_preactivation_lookahead_target', np.nan)),
        )
        control_command.setdefault(
            'curve_preactivation_speed_cap_target',
            float(curve_preactivation_diag.get('curve_preactivation_speed_cap_target', np.nan)),
        )

        self._last_turn_feasibility_active = bool(control_command.get('turn_feasibility_active', False))
        self._last_turn_feasibility_infeasible = bool(control_command.get('turn_feasibility_infeasible', False))
        try:
            tf_limit = control_command.get('turn_feasibility_speed_limit_mps', None)
            self._last_turn_feasibility_speed_limit_mps = (
                float(tf_limit)
                if isinstance(tf_limit, (int, float)) and np.isfinite(float(tf_limit))
                else None
            )
        except (TypeError, ValueError):
            self._last_turn_feasibility_speed_limit_mps = None

        control_command['brake_override'] = brake_override
        return control_command

    def _compute_curve_preactivation_diag(
        self,
        reference_point: dict,
        control_command: dict,
        current_speed: float,
    ) -> dict[str, object]:
        """Build behavior-neutral diagnostics for early mild-curve authority."""
        trajectory_cfg = self.trajectory_config if isinstance(self.trajectory_config, dict) else {}
        mpc_cfg = trajectory_cfg.get('mpc', {}) if isinstance(trajectory_cfg.get('mpc', {}), dict) else {}

        def _norm(value: float, value_on: float, value_full: float) -> float:
            if not np.isfinite(value):
                return 0.0
            if value_full <= value_on:
                return 1.0 if value >= value_on else 0.0
            if value <= value_on:
                return 0.0
            if value >= value_full:
                return 1.0
            return float((value - value_on) / max(1e-6, value_full - value_on))

        speed_on = float(
            trajectory_cfg.get(
                'curve_preactivation_speed_on',
                mpc_cfg.get('bias_active_curve_preserve_speed_on', 13.0),
            )
        )
        speed_full = float(
            trajectory_cfg.get(
                'curve_preactivation_speed_full',
                mpc_cfg.get('bias_active_curve_preserve_speed_full', 15.0),
            )
        )
        curvature_on = float(
            trajectory_cfg.get(
                'curve_preactivation_curvature_on',
                mpc_cfg.get('bias_active_curve_preserve_curvature_on', 0.0015),
            )
        )
        curvature_full = float(
            trajectory_cfg.get(
                'curve_preactivation_curvature_full',
                mpc_cfg.get('bias_active_curve_preserve_curvature_full', 0.0020),
            )
        )
        preview_phase_min = float(
            trajectory_cfg.get('curve_preactivation_preview_phase_min', 0.25)
        )
        distance_near_m = float(
            trajectory_cfg.get('curve_preactivation_distance_near_m', 0.0)
        )
        distance_far_m = float(
            trajectory_cfg.get('curve_preactivation_distance_far_m', 30.0)
        )
        active_weight_min = float(
            trajectory_cfg.get('curve_preactivation_active_weight_min', 0.35)
        )
        lookahead_floor_m = float(
            trajectory_cfg.get('curve_preactivation_lookahead_floor_m', 10.0)
        )
        base_preserve_ratio = float(
            mpc_cfg.get('bias_active_curve_preserve_ratio', 0.75)
        )
        full_preserve_ratio = float(
            mpc_cfg.get('bias_active_curve_preserve_full_ratio', 1.0)
        )

        curve_local_state = str(
            reference_point.get('curve_local_state', control_command.get('curve_local_state', ''))
            or ''
        ).strip().upper()
        blocker_hint = str(
            reference_point.get(
                'curve_activation_blocker_mode',
                control_command.get('curve_activation_blocker_mode', 'none'),
            )
            or 'none'
        ).strip() or 'none'
        preview_far_phase = float(
            reference_point.get(
                'curve_preview_far_phase',
                control_command.get('curve_preview_far_phase', 0.0),
            )
            or 0.0
        )
        preview_weight = _norm(preview_far_phase, preview_phase_min, 1.0)

        curvature_primary_abs = float(
            control_command.get(
                'curvature_primary_abs',
                reference_point.get('road_curvature_abs', reference_point.get('curvature_primary_abs', 0.0)),
            )
            or 0.0
        )
        curvature_primary_abs = abs(curvature_primary_abs)
        if curvature_primary_abs <= 1e-6:
            curvature_primary_abs = abs(
                float(reference_point.get('reference_point_curvature', 0.0) or 0.0)
            )
        curvature_weight = _norm(curvature_primary_abs, curvature_on, curvature_full)

        _raw_dist = reference_point.get(
            'distance_to_next_curve_start_m',
            control_command.get('distance_to_next_curve_start_m', None),
        )
        distance_to_curve_start = float(_raw_dist) if _raw_dist is not None else np.nan
        if np.isfinite(distance_to_curve_start):
            if distance_far_m <= distance_near_m:
                distance_weight = 1.0 if distance_to_curve_start <= distance_near_m else 0.0
            elif distance_to_curve_start <= distance_near_m:
                distance_weight = 1.0
            elif distance_to_curve_start >= distance_far_m:
                distance_weight = 0.0
            else:
                distance_weight = 1.0 - (
                    (distance_to_curve_start - distance_near_m)
                    / max(1e-6, distance_far_m - distance_near_m)
                )
        else:
            distance_weight = 0.0

        speed_weight = _norm(float(current_speed), speed_on, speed_full)
        authority_weight = max(
            0.0,
            min(1.0, speed_weight * curvature_weight * max(preview_weight, distance_weight)),
        )

        ref_lookahead_target = float(
            control_command.get(
                'reference_lookahead_target',
                reference_point.get('reference_lookahead_target', np.nan),
            )
        )
        pp_lookahead = float(
            control_command.get(
                'pp_lookahead_distance',
                reference_point.get('pp_lookahead_distance', np.nan),
            )
        )
        lookahead_floor = max(
            lookahead_floor_m,
            pp_lookahead if np.isfinite(pp_lookahead) and pp_lookahead > 0.0 else lookahead_floor_m,
        )
        if np.isfinite(ref_lookahead_target):
            preactivation_lookahead_target = float(
                ref_lookahead_target
                - authority_weight * max(0.0, ref_lookahead_target - lookahead_floor)
            )
        else:
            preactivation_lookahead_target = float('nan')

        final_target_speed = float(
            control_command.get(
                'target_speed_final',
                control_command.get(
                    'planner_target_speed_applied_mps',
                    control_command.get('final_longitudinal_target_mps', np.nan),
                ),
            )
        )
        turn_speed_limit = float(
            control_command.get('turn_feasibility_speed_limit_mps', np.nan)
        )
        curve_cap_speed = float(
            control_command.get('speed_governor_curve_cap_speed', np.nan)
        )
        speed_cap_candidates = [
            candidate
            for candidate in (turn_speed_limit, curve_cap_speed)
            if np.isfinite(candidate) and candidate > 0.0
        ]
        speed_cap_floor = min(speed_cap_candidates) if speed_cap_candidates else float('nan')
        if np.isfinite(final_target_speed) and np.isfinite(speed_cap_floor):
            preactivation_speed_cap_target = float(
                final_target_speed
                - authority_weight * max(0.0, final_target_speed - speed_cap_floor)
            )
        else:
            preactivation_speed_cap_target = float('nan')

        preserve_ratio = float(
            base_preserve_ratio
            + (full_preserve_ratio - base_preserve_ratio) * authority_weight
        )
        kappa_floor = float(curvature_primary_abs * preserve_ratio)

        local_active = curve_local_state in {'ENTRY', 'COMMIT'}
        lookahead_engaged = bool(
            np.isfinite(ref_lookahead_target)
            and np.isfinite(preactivation_lookahead_target)
            and ref_lookahead_target <= (preactivation_lookahead_target + 0.25)
        )
        speed_cap_engaged = bool(
            np.isfinite(speed_cap_floor)
            and (
                bool(control_command.get('speed_governor_curve_cap_active', False))
                or (
                    np.isfinite(turn_speed_limit)
                    and np.isfinite(final_target_speed)
                    and turn_speed_limit < final_target_speed - 0.05
                )
            )
        )
        authority_active = bool(
            (not local_active)
            and authority_weight >= active_weight_min
            and (lookahead_engaged or speed_cap_engaged)
        )

        if local_active:
            blocker_mode = 'local_state_active'
        elif authority_active:
            blocker_mode = 'none'
        elif blocker_hint and blocker_hint.lower() not in {'', 'none'}:
            blocker_mode = blocker_hint
        elif preview_weight <= 0.0:
            blocker_mode = 'preview_inactive'
        elif speed_weight <= 0.0:
            blocker_mode = 'speed_below_on'
        elif curvature_weight <= 0.0:
            blocker_mode = 'curvature_below_on'
        elif distance_weight <= 0.0:
            blocker_mode = 'distance_far'
        elif authority_weight < active_weight_min:
            blocker_mode = 'weight_below_min'
        else:
            blocker_mode = 'authority_not_applied'

        return {
            'curve_preactivation_authority_weight': float(authority_weight),
            'curve_preactivation_authority_active': bool(authority_active),
            'curve_preactivation_blocker_mode': str(blocker_mode),
            'curve_preactivation_preview_weight': float(preview_weight),
            'curve_preactivation_speed_weight': float(speed_weight),
            'curve_preactivation_curvature_weight': float(curvature_weight),
            'curve_preactivation_distance_weight': float(distance_weight),
            'curve_preactivation_kappa_floor': float(kappa_floor),
            'curve_preactivation_lookahead_target': float(preactivation_lookahead_target),
            'curve_preactivation_speed_cap_target': float(preactivation_speed_cap_target),
        }

    def _pf_apply_safety(self, cmd: dict, traj: dict, gated: dict, gov: dict, vehicle_state_dict: dict, fv: dict, timestamp: float) -> dict:
        """Apply emergency stop, lateral error bounds, out-of-bounds detection. Returns updated cmd dict."""
        import copy as _copy
        control_command = dict(cmd)  # copy so we can mutate
        reference_point = traj['reference_point']
        current_speed = gated['current_speed']
        using_stale_data = gated['using_stale_data']
        teleport_guard_active = fv['teleport_guard_active']
        brake_override = cmd.get('brake_override', 0.0)
        max_speed = self.safety_config.get('max_speed', 10.0)
        max_lateral_error = self.safety_config.get('max_lateral_error', 2.0)
        recovery_lateral_error = self.safety_config.get('recovery_lateral_error', 1.0)
        emergency_stop_error = self.safety_config.get('emergency_stop_error', 3.0)

        if reference_point is None:
            return control_command

        # Safety bounds check for lateral error
        # Use GT at-car cross-track (road-frame) for emergency stop decisions.
        # The control command's lateral_error uses the PP lookahead reference, which
        # diverges geometrically on tight curves (e.g. R15 hairpins: at-car=0.18m but
        # lookahead=1.87m). Using lookahead triggers false emergency stops when the car
        # is actually centered. Fall back to control lateral_error if GT unavailable.
        _gt_at_car = reference_point.get('gt_cross_track_road_frame_at_car_m') if reference_point else None
        if _gt_at_car is not None:
            lateral_error_abs = abs(float(_gt_at_car))
        else:
            lateral_error_abs = abs(control_command.get('lateral_error', 0.0))
        
        # CRITICAL: Emergency stop when car goes out of bounds
        # When perception fails and we keep using stale data, the car can drive off the road
        # Calculate threshold accounting for car width and allowed outside distance
        # Formula: threshold = (lane_width/2 - car_width/2 + allowed_outside_lane)
        # This means: car center can be this far from lane center before emergency stop
        # For 7m lane, 1.85m car, 1.0m allowed: threshold = 3.5 - 0.925 + 1.0 = 3.575m
        lane_width = (
            self.last_gt_lane_width
            if self.last_gt_lane_width is not None
            else self.safety_config.get('lane_width', 7.0)
        )
        car_width = self.safety_config.get('car_width', 1.85)
        allowed_outside_lane = self.safety_config.get('allowed_outside_lane', 1.0)
        out_of_bounds_threshold = (lane_width / 2.0) - (car_width / 2.0) + allowed_outside_lane
        use_gt_lane_boundary_stop = bool(
            self.safety_config.get('emergency_stop_use_gt_lane_boundaries', False)
        )
        gt_lane_boundary_margin = float(
            self.safety_config.get('emergency_stop_gt_lane_boundary_margin', 0.05)
        )
        # T-SAFETY-ESTOP-FRAME: 'at_car' (default) tests the car's own cross-track against the lane half-width;
        # 'lookahead' is the legacy line-position test that false-fired on tight curves (kill-switch).
        gt_lane_boundary_frame = str(
            self.safety_config.get('emergency_stop_gt_lane_boundary_frame', 'at_car')
        )
        gt_lane_boundary_fallback_half_width = float(
            self.safety_config.get('emergency_stop_lane_half_width_m', 1.8)
        )
        def _first_present(keys):
            for key in keys:
                if key in vehicle_state_dict and vehicle_state_dict.get(key) is not None:
                    return vehicle_state_dict.get(key)
            return None

        gt_left_lane_line_x = _first_present(
            [
                'groundTruthLeftLaneLineX',
                'ground_truth_left_lane_line_x',
                'groundTruthLeftLaneX',
                'ground_truth_left_lane_x',
            ]
        )
        gt_right_lane_line_x = _first_present(
            [
                'groundTruthRightLaneLineX',
                'ground_truth_right_lane_line_x',
                'groundTruthRightLaneX',
                'ground_truth_right_lane_x',
            ]
        )
        # The scorer's at-car truth (+right); the lane-line fields above are a LOOKAHEAD quantity.
        gt_at_car_cross_track = _first_present(['groundTruthSelectedLaneCrossTrackRoadFrameAtCar'])
        # T-CAP-MULTILANE-HIGHWAY Phase 3 (2026-11-12): during a commanded lane change Unity's selected lane IS the target lane, so its
        # cross-track and lane lines put the car one lane width 'out of lane' at the commit — the first Unity gate run latched this e-stop
        # 0.9 s after the commit. The lane the car should be in is the commanded PATH: test the car vs the lane reference the controller
        # was steered to (car − y_path, +right) and the lines ∓ half-width around it, exactly as the scorer's lane-change substitution does.
        if getattr(self, '_lane_reference_source_used', '') in ('lane_change_profile', 'camera_lane_map_context_change_path'):
            if _camera_lane_mode(self):
                # Protection compares the actual grader pose with the PLANNED path;
                # it never repairs the estimated steering state.
                _e_path = float(vehicle_state_dict.get('roadFrameLateralOffset', float('nan'))) - float(self._lane_reference_offset_used)
            else:
                _e_path = float(getattr(self, '_lane_reference_cross_track_used', float('nan')))
            if np.isfinite(_e_path):
                gt_at_car_cross_track = _e_path
                if gt_left_lane_line_x is not None and gt_right_lane_line_x is not None:
                    try:
                        _w_lines = float(gt_right_lane_line_x) - float(gt_left_lane_line_x)
                        gt_left_lane_line_x = -_e_path - _w_lines / 2.0
                        gt_right_lane_line_x = -_e_path + _w_lines / 2.0
                    except (TypeError, ValueError):
                        pass
        gt_estop_details = {}
        gt_boundary_offroad_left = False
        gt_boundary_offroad_right = False
        gt_boundary_offroad = False
        if use_gt_lane_boundary_stop:
            try:
                if gt_left_lane_line_x is not None and gt_right_lane_line_x is not None:
                    gt_left_lane_line_x = float(gt_left_lane_line_x)
                    gt_right_lane_line_x = float(gt_right_lane_line_x)
                    # Step 3D: Sanity filter — reject corrupt GT boundaries (>20m)
                    # GroundTruthReporter produces garbage values at track mesh seams
                    # and non-looping track ends. 20m is generous — widest roads are ~7m.
                    gt_sanity_limit = 20.0
                    if abs(gt_left_lane_line_x) > gt_sanity_limit or abs(gt_right_lane_line_x) > gt_sanity_limit:
                        self._gt_boundary_corrupt_streak = getattr(self, '_gt_boundary_corrupt_streak', 0) + 1
                        if self._gt_boundary_corrupt_streak <= 3:
                            logger.warning(
                                f"[Frame {self.frame_count}] GT boundary corrupt: "
                                f"left={gt_left_lane_line_x:.1f}m, right={gt_right_lane_line_x:.1f}m — skipping GT e-stop"
                            )
                        if self._gt_boundary_corrupt_streak >= 10:
                            logger.info(
                                f"[Frame {self.frame_count}] GT boundaries corrupt for "
                                f"{self._gt_boundary_corrupt_streak} consecutive frames — "
                                f"likely end of track. Stopping gracefully."
                            )
                            self._run_end_reason = "gt_boundaries_corrupt"
                            self.running = False
                        gt_left_lane_line_x = None
                        gt_right_lane_line_x = None
                    else:
                        self._gt_boundary_corrupt_streak = 0
                    gt_bounds_available = (
                        gt_left_lane_line_x is not None
                        and gt_right_lane_line_x is not None
                        and (abs(gt_left_lane_line_x) > 1e-6
                             or abs(gt_right_lane_line_x) > 1e-6)
                    )
                    if gt_bounds_available:
                        (gt_boundary_offroad_left, gt_boundary_offroad_right,
                         gt_estop_details) = gt_lane_boundary_offroad(
                            gt_lane_boundary_frame,
                            gt_at_car_cross_track,
                            gt_left_lane_line_x,
                            gt_right_lane_line_x,
                            gt_lane_boundary_margin,
                            gt_lane_boundary_fallback_half_width,
                        )
                        gt_boundary_offroad = (
                            gt_boundary_offroad_left or gt_boundary_offroad_right
                        )
            except (TypeError, ValueError):
                gt_boundary_offroad = False
        
        # Also check if perception is frozen (stopped updating)
        # Distinguish between Unity pause (time gap) vs perception failure (no time gap)
        perception_frozen = hasattr(self, 'perception_frozen_frames') and self.perception_frozen_frames > 5
        perception_failed = False
        
        if perception_frozen:
            # Check if it's a Unity pause (time gap) or perception failure (no time gap)
            if hasattr(self, 'last_timestamp') and hasattr(self, 'last_timestamp_before_freeze'):
                if self.last_timestamp_before_freeze is not None:
                    dt_since_freeze = timestamp - self.last_timestamp_before_freeze
                    # If time gap is small (<0.1s per frame), Unity is still running but perception died
                    # If time gap is large (>0.5s per frame), Unity paused
                    avg_dt_per_frame = dt_since_freeze / self.perception_frozen_frames if self.perception_frozen_frames > 0 else 0
                    if avg_dt_per_frame < 0.1:
                        perception_failed = True  # Perception died (Unity still sending frames)
        
        # CRITICAL: Track if emergency stop was triggered to prevent overwriting
        emergency_stop_triggered = False
        emergency_stop_release_speed = float(
            self.safety_config.get('emergency_stop_release_speed', 0.2)
        )
        
        # Check if emergency condition exists
        is_emergency_condition = (lateral_error_abs > emergency_stop_error or 
                                lateral_error_abs > out_of_bounds_threshold or 
                                perception_failed or
                                gt_boundary_offroad)

        # Teleport/jump guard: skip emergency stop briefly after a position jump
        if (
            not self.emergency_stop_latched
            and (teleport_guard_active or self.post_jump_cooldown_frames > 0)
            and is_emergency_condition
        ):
            logger.warning(
                f"[Frame {self.frame_count}] [TELEPORT GUARD] Emergency stop suppressed during "
                f"post-jump cooldown (jump={self.last_teleport_distance:.2f}m, "
                f"dt={self.last_teleport_dt if self.last_teleport_dt is not None else 'N/A'}s, "
                f"cooldown_frames={self.post_jump_cooldown_frames})."
            )
            is_emergency_condition = False

        if self.emergency_stop_latched and current_speed <= emergency_stop_release_speed:
            logger.info(
                f"[Frame {self.frame_count}] Emergency stop latch released at "
                f"{current_speed:.3f} m/s (threshold {emergency_stop_release_speed:.3f} m/s)"
            )
            self.emergency_stop_latched = False
            self.emergency_stop_latched_since_wall_time = None
        
        # Reset logged flag if emergency condition cleared
        if not is_emergency_condition and not self.emergency_stop_latched:
            if self.emergency_stop_logged:
                logger.info(f"Emergency stop condition cleared. Lateral error: {lateral_error_abs:.3f}m")
            self.emergency_stop_logged = False
            self.emergency_stop_type = None

        # B1 — ACC EMERGENCY_BRAKE hard-brake bypass (Commit D).
        # When the ACC state machine declares EMERGENCY_BRAKE, skip the
        # comfort-limited longitudinal stack and force brake=1.0 immediately.
        # Rationale (probe recording_20260421_214920.h5 frames 56-67):
        # even with Commit C widening + C.1 cooldown bypass, the upstream
        # accel_target_smoothing EMA (α=0.86) pins the commanded decel near
        # nominal for ~0.5s after state onset. For a 4 m/s ego at gap <3 m,
        # that latency is the difference between miss and collision.
        # Non-latched by default: releases brake the frame state exits
        # EMERGENCY_BRAKE (unlike the lateral-emergency latch below which
        # holds until release_speed clears). Steering preserved for lane
        # keeping during the reflex.
        _b1_bypass_enabled = bool(
            self.control_config.get('longitudinal', {}).get(
                'acc_idm_accel_routing_b1_hard_brake_bypass', False
            )
        )
        _acc_state_raw = vehicle_state_dict.get('acc_state_code', '')
        _acc_state_str = (
            _acc_state_raw.decode() if isinstance(_acc_state_raw, bytes) else str(_acc_state_raw or '')
        )
        _b1_bypass_active = (
            _b1_bypass_enabled and _acc_state_str == 'EMERGENCY_BRAKE'
        )
        # Reset per-entry log guard when the state leaves EMERGENCY_BRAKE, so
        # the next entry re-logs (one line per episode, not one per process).
        if not _b1_bypass_active and getattr(self, '_b1_bypass_logged', False):
            self._b1_bypass_logged = False

        if self.emergency_stop_latched and current_speed > emergency_stop_release_speed:
            control_command = {
                'steering': 0.0,
                'throttle': 0.0,
                'brake': 1.0,
                'lateral_error': control_command.get('lateral_error', 0.0),
                'emergency_stop': True,
            }
            emergency_stop_triggered = True
        elif _b1_bypass_active:
            # B1 hard-brake bypass — non-latched; preserves steering for lane
            # keeping. Releases when state exits EMERGENCY_BRAKE.
            if not getattr(self, '_b1_bypass_logged', False):
                logger.warning(
                    f"[Frame {self.frame_count}] B1 HARD-BRAKE BYPASS: "
                    f"ACC state=EMERGENCY_BRAKE, speed={current_speed:.2f} m/s"
                )
                self._b1_bypass_logged = True
            control_command = {
                'steering': control_command.get('steering', 0.0),
                'throttle': 0.0,
                'brake': 1.0,
                'lateral_error': control_command.get('lateral_error', 0.0),
                'heading_error': control_command.get('heading_error', 0.0),
                'emergency_stop': True,
                'b1_bypass_active': True,
            }
            emergency_stop_triggered = True
        elif lateral_error_abs > emergency_stop_error:
            # Emergency stop: Error exceeds 3.0m - stop immediately
            if not self.emergency_stop_logged or self.emergency_stop_type != 'lateral_error_exceeded':
                logger.error(f"[Frame {self.frame_count}] EMERGENCY STOP: Lateral error {lateral_error_abs:.3f}m exceeds {emergency_stop_error}m threshold!")
                self.emergency_stop_logged = True
                self.emergency_stop_type = 'lateral_error_exceeded'
            self.emergency_stop_latched = True
            if self.emergency_stop_latched_since_wall_time is None:
                self.emergency_stop_latched_since_wall_time = time.time()
            control_command = {'steering': 0.0, 'throttle': 0.0, 'brake': 1.0, 'lateral_error': control_command.get('lateral_error', 0.0), 'emergency_stop': True}
            emergency_stop_triggered = True
            # Reset PID to prevent further divergence
            self.controller.lateral_controller.reset()
        elif lateral_error_abs > out_of_bounds_threshold or perception_failed or gt_boundary_offroad:
            # Out of bounds or perception failed - emergency stop
            gt_offroad_type = None
            if gt_boundary_offroad_left and gt_boundary_offroad_right:
                gt_offroad_type = 'gt_both_offroad'
            elif gt_boundary_offroad_left:
                gt_offroad_type = 'gt_left_offroad'
            elif gt_boundary_offroad_right:
                gt_offroad_type = 'gt_right_offroad'
            emergency_type = (
                'perception_failed'
                if perception_failed
                else (gt_offroad_type if gt_offroad_type is not None else 'out_of_bounds')
            )
            if not self.emergency_stop_logged or self.emergency_stop_type != emergency_type:
                if perception_failed:
                    logger.error(f"[Frame {self.frame_count}] EMERGENCY STOP: Perception FAILED! Frozen for {self.perception_frozen_frames} frames "
                               f"(Unity still running, perception processing stopped)")
                    self.emergency_stop_type = 'perception_failed'
                elif gt_offroad_type is not None:
                    _hw = gt_estop_details.get('half_width_m')
                    _ac = gt_estop_details.get('at_car_cross_track_m')
                    logger.error(
                        f"[Frame {self.frame_count}] EMERGENCY STOP: GT lane-boundary offroad "
                        f"(frame={gt_lane_boundary_frame}, at_car_cross_track="
                        f"{_ac if _ac is None else f'{_ac:.3f}m'}, half_width="
                        f"{_hw if _hw is None else f'{_hw:.3f}m'}, lookahead left_x={gt_left_lane_line_x:.3f}m, "
                        f"right_x={gt_right_lane_line_x:.3f}m, margin={gt_lane_boundary_margin:.3f}m, "
                        f"type={gt_offroad_type})"
                    )
                    self.emergency_stop_type = gt_offroad_type
                else:
                    logger.error(f"[Frame {self.frame_count}] EMERGENCY STOP: Car out of bounds! Lateral error {lateral_error_abs:.3f}m exceeds {out_of_bounds_threshold}m threshold!")
                    self.emergency_stop_type = 'out_of_bounds'
                logger.error(f"[Frame {self.frame_count}]   Stopping vehicle to prevent further off-road driving")
                self.emergency_stop_logged = True
            self.emergency_stop_latched = True
            if self.emergency_stop_latched_since_wall_time is None:
                self.emergency_stop_latched_since_wall_time = time.time()
            control_command = {'steering': 0.0, 'throttle': 0.0, 'brake': 1.0, 'lateral_error': control_command.get('lateral_error', 0.0), 'emergency_stop': True}
            emergency_stop_triggered = True
            # Reset PID to prevent further divergence
            self.controller.lateral_controller.reset()
        
        # CRITICAL: If emergency stop was triggered, skip all other control modifications
        mpc_recovery_mode_suppressed = False
        if not emergency_stop_triggered:
            mpc_active = int(control_command.get('regime', 0)) == int(ControlRegime.LINEAR_MPC)
            # Steering multiplier (1.2× / 1.5× post-limiter) was DELETED 2026-04-18.
            # It bypassed the rate/jerk limiter chain, producing a binary-gate sawtooth
            # that measured as 30+ rad/s³ jerk on 32% of hairpin frames. The equivalent
            # continuous correction now fires upstream of the limiters as a proportional
            # recovery term in LateralController (pp_recovery_term_*).
            # Throttle reduction is retained — throttle has its own smoothing, and
            # "slow down when far from lane" remains a valid safety behavior independent
            # of the steering multiplier.
            # Design ref: project_recovery_mode_post_limiter.md
            if lateral_error_abs > max_lateral_error:
                if mpc_active:
                    logger.info(f"[Frame {self.frame_count}] HARD LIMIT suppressed (MPC active): lateral_error={lateral_error_abs:.3f}m")
                    mpc_recovery_mode_suppressed = True
                else:
                    logger.warning(f"[Frame {self.frame_count}] HARD LIMIT throttle reduction: lateral_error={lateral_error_abs:.3f}m exceeds {max_lateral_error}m")
                    control_command['throttle'] = control_command.get('throttle', 0.0) * 0.5
            elif lateral_error_abs > recovery_lateral_error:
                if mpc_active:
                    logger.info(f"[Frame {self.frame_count}] RECOVERY MODE suppressed (MPC active): lateral_error={lateral_error_abs:.3f}m")
                    mpc_recovery_mode_suppressed = True
                else:
                    logger.info(f"[Frame {self.frame_count}] RECOVERY MODE throttle reduction: lateral_error={lateral_error_abs:.3f}m exceeds {recovery_lateral_error}m")
                    control_command['throttle'] = control_command.get('throttle', 0.0) * 0.8

        control_command['mpc_recovery_mode_suppressed'] = mpc_recovery_mode_suppressed
        return control_command

    def _pf_send_control(
        self,
        cmd: dict,
        traj: dict,
        gated: dict,
        input_timing: Optional[dict] = None,
    ) -> dict:
        """Send control command to Unity and trajectory visualization."""
        control_command = cmd
        reference_point = traj['reference_point']
        trajectory = traj['trajectory']
        reference_lookahead = traj['reference_lookahead']
        left_lane_line_x = gated['left_lane_line_x']
        right_lane_line_x = gated['right_lane_line_x']
        latency_ctx = {
            "front_ready_mono_s": float("nan"),
            "vehicle_ready_mono_s": float("nan"),
            "inputs_ready_mono_s": float("nan"),
            "control_sent_mono_s": float("nan"),
            "e2e_latency_ms": float("nan"),
            "e2e_latency_mode": "input_ready_to_command_sent",
        }
        if isinstance(input_timing, dict):
            for key in ("front_ready_mono_s", "vehicle_ready_mono_s", "inputs_ready_mono_s"):
                value = input_timing.get(key)
                if value is not None:
                    try:
                        latency_ctx[key] = float(value)
                    except (TypeError, ValueError):
                        pass
            mode_value = input_timing.get("e2e_latency_mode")
            if isinstance(mode_value, str) and mode_value:
                latency_ctx["e2e_latency_mode"] = mode_value

        # 4. Send control command to Unity
        # CRITICAL: Don't send control if ground truth follower is active
        # Ground truth follower will send its own control command
        if not (hasattr(self, '_gt_control_override') and self._gt_control_override is not None):
            # Only send control if NOT in ground truth mode
            steering_to_send = float(control_command['steering'])
            # Plant-identification excitation (experiment.steering_injection, default OFF):
            # a known multisine added AFTER the controller so the plant sees it as an external
            # disturbance while the controller keeps the lane. control/steering stays the controller's
            # command; vehicle/steering_input records what Unity received. T-LATERAL-LMPC-SPEED-MARGIN.
            _inj = getattr(self, '_steering_injection', None)
            if _inj is not None and _inj.enabled:
                _now = time.monotonic()
                if self._steering_injection_t0 is None:
                    self._steering_injection_t0 = _now
                _r = _inj.value(_now - self._steering_injection_t0, float(control_command.get('speed_now', self.last_speed_for_injection)))
                if _r != 0.0 and not getattr(self, '_steering_injection_logged', False):
                    logger.warning(f"[Frame {self.frame_count}] STEERING INJECTION ACTIVE: multisine amp {_inj.amplitude} "
                                   f"{_inj.f_min_hz}-{_inj.f_max_hz} Hz x{_inj.n_tones} for {_inj.duration_s} s — plant-ID run, not a production drive")
                    self._steering_injection_logged = True
                control_command['steering_injection'] = _r
                steering_to_send = float(np.clip(steering_to_send + _r, -1.0, 1.0))
                # Sidecar log (frame-exact): written next to the recording at stop() as
                # data/reports/sysid/injection_<recording>.npz — the analysis prefers it over regeneration.
                self._steering_injection_log.append((int(self.frame_count), float(self.last_vehicle_unity_time if self.last_vehicle_unity_time is not None else float('nan')), float(_now), float(_r), float(steering_to_send)))
            deadline_args = ({'feedback_deadline_physics_s': control_command['_feedback_deadline_physics_s']}
                             if control_command.get('_feedback_deadline_physics_s') is not None else {})
            sent_target = self._command_target_lane_index()
            control_command['_sent_target_lane_index'] = sent_target
            self.bridge.set_control_command(
                steering=steering_to_send,
                throttle=control_command['throttle'],
                brake=control_command['brake'],
                target_lane_index=sent_target,
                trace_context=control_command.get('_command_trace_context'),
                **deadline_args,
            )
            t_send_end = time.monotonic()
            latency_ctx["control_sent_mono_s"] = float(t_send_end)
            inputs_ready = latency_ctx.get("inputs_ready_mono_s")
            if isinstance(inputs_ready, float) and np.isfinite(inputs_ready):
                latency_ctx["e2e_latency_ms"] = max(0.0, (t_send_end - inputs_ready) * 1000.0)
        else:
            # Ground truth mode active - ground truth follower will send control
            logger.debug("Skipping AV stack control send (ground truth mode active)")
        self.last_steering_command = float(control_command.get('steering', 0.0))
        
        # 4b. Send trajectory data for visualization (if available)
        if reference_point is not None and trajectory and trajectory.points:
            # Convert trajectory points to list format for JSON
            trajectory_points_list = []
            # Send more points for better visualization (Unity will limit if needed)
            for point in trajectory.points[:30]:  # Limit to first 30 points for performance
                trajectory_points_list.append([float(point.x), float(point.y), float(point.heading)])
            
            # Reference point
            ref_point_list = [
                float(reference_point.get('x', 0.0)),
                float(reference_point.get('y', 0.0)),
                float(reference_point.get('heading', 0.0)),
                float(reference_point.get('velocity', 8.0))
            ]
            
            # Use lateral error from controller (already calculated correctly)
            # This ensures Unity sees the same error value the controller uses
            # FIXED: Previously recalculated lateral error here, but this gave different
            # values (mean 0.1979m vs controller's 0.0218m), causing trajectory line to be yellow
            lateral_error = control_command.get('lateral_error', 0.0)
            
            # Ensure lateral_error is a valid float (handle None or invalid values)
            if lateral_error is None or not isinstance(lateral_error, (int, float)):
                lateral_error = 0.0
            lateral_error = float(lateral_error)
            
            # Debug: Log lateral error periodically to verify it's being sent correctly
            if self.frame_count % 30 == 0:  # Every ~1 second
                logger.debug(f"Trajectory visualization: lateral_error={lateral_error:.4f}m (abs={abs(lateral_error):.4f}m)")
            
            perception_left = left_lane_line_x if left_lane_line_x is not None else None
            perception_right = right_lane_line_x if right_lane_line_x is not None else None
            perception_valid = perception_left is not None and perception_right is not None
            perception_center = None
            if perception_valid:
                perception_center = (float(perception_left) + float(perception_right)) / 2.0

            # Send to bridge for Unity visualization
            self.bridge.set_trajectory_data(
                trajectory_points=trajectory_points_list,
                reference_point=ref_point_list,
                lateral_error=lateral_error,
                perception_left_lane_x=perception_left,
                perception_right_lane_x=perception_right,
                perception_center_x=perception_center,
                perception_lookahead_m=reference_lookahead,
                perception_valid=perception_valid,
            )
        return latency_ctx

    def _pf_run_acc_sensor(self, vehicle_state_dict: dict) -> dict:
        """
        Phase A+B — forward radar EMA filter.

        Runs the EMA filter and stores the RadarReading for use by
        _pf_apply_acc_override (Phase B, runs after speed governor).
        ACC output fields (acc_active, target_gap, etc.) are placeholder zeros
        here; _pf_apply_acc_override fills them after the IDM step.
        When acc.enabled=false, returns sentinel zeros.
        """
        if not self._acc_enabled:
            self._acc_radar_reading = None
            return {
                'radar_fwd_detected': 0.0,
                'radar_fwd_distance_m': 0.0,
                'radar_fwd_range_rate_mps': 0.0,
                'radar_fwd_snr': 0.0,
                'radar_fwd_candidate_present': 0.0,
                'radar_fwd_reject_reason': 'acc_disabled',
                'radar_fwd_target_azimuth_deg': 0.0,
                'radar_fwd_target_heading_delta_deg': 0.0,
                'radar_fwd_target_same_lane_confidence': -1.0,
                'radar_fwd_target_lane_offset_m': 0.0,
                'radar_fwd_target_lane_index': -1,
                'radar_fwd_target_arc_distance_m': 0.0,
                'radar_fwd_association_eligible': 0.0,
                'radar_fwd_track_active': 0.0,
                'radar_fwd_track_source': 'none',
                'radar_fwd_track_age_ms': 0.0,
                'radar_fwd_track_confidence': 0.0,
                'radar_fwd_track_hold_reason': 'none',
                'radar_fwd_track_drop_reason': 'none',
                'acc_active': 0.0,
                'acc_target_gap_m': 0.0,
                'acc_gap_error_m': 0.0,
                'acc_ttc_s': 999.0,
                'acc_idm_dynamic_gap_m': 0.0,
                'acc_idm_equilibrium_gap_m': 0.0,
                'acc_idm_accel_mps2': 0.0,
                'acc_lead_speed_estimate_mps': 0.0,
                'acc_closure_reserve_mps': 0.0,
                'acc_convergence_mode': 'unavailable',
                'acc_detection_stable_frames': 0.0,
                'acc_recent_detection_loss': 0.0,
                'acc_detection_loss_event_delta': 0.0,
                'acc_no_detect_run_length': 0.0,
            }

        reading = self.acc_sensor.read_frame(vehicle_state_dict)
        self._acc_radar_reading = reading
        return {
            'radar_fwd_detected': 1.0 if reading.detected else 0.0,
            'radar_fwd_distance_m': reading.gap_m,
            'radar_fwd_range_rate_mps': reading.range_rate_mps,
            'radar_fwd_snr': reading.snr,
            'radar_fwd_candidate_present': float(
                vehicle_state_dict.get('radar_fwd_candidate_present', 0.0) or 0.0
            ),
            'radar_fwd_reject_reason': str(
                vehicle_state_dict.get('radar_fwd_reject_reason', 'none') or 'none'
            ),
            'radar_fwd_target_azimuth_deg': float(
                vehicle_state_dict.get('radar_fwd_target_azimuth_deg', 0.0) or 0.0
            ),
            'radar_fwd_target_heading_delta_deg': float(
                vehicle_state_dict.get('radar_fwd_target_heading_delta_deg', 0.0) or 0.0
            ),
            'radar_fwd_target_same_lane_confidence': float(
                vehicle_state_dict.get('radar_fwd_target_same_lane_confidence', -1.0) or 0.0
            ) if vehicle_state_dict.get('radar_fwd_target_same_lane_confidence', -1.0) is not None else -1.0,
            'radar_fwd_target_lane_offset_m': float(
                vehicle_state_dict.get('radar_fwd_target_lane_offset_m', 0.0) or 0.0
            ),
            'radar_fwd_target_lane_index': int(vehicle_state_dict.get('radar_fwd_target_lane_index', -1) if vehicle_state_dict.get('radar_fwd_target_lane_index') is not None else -1),
            'radar_fwd_target_arc_distance_m': float(
                vehicle_state_dict.get('radar_fwd_target_arc_distance_m', 0.0) or 0.0
            ),
            'radar_fwd_association_eligible': float(
                vehicle_state_dict.get('radar_fwd_association_eligible', 0.0) or 0.0
            ),
            'radar_fwd_track_active': float(
                vehicle_state_dict.get('radar_fwd_track_active', 0.0) or 0.0
            ),
            'radar_fwd_track_source': str(
                vehicle_state_dict.get('radar_fwd_track_source', 'none') or 'none'
            ),
            'radar_fwd_track_age_ms': float(
                vehicle_state_dict.get('radar_fwd_track_age_ms', 0.0) or 0.0
            ),
            'radar_fwd_track_confidence': float(
                vehicle_state_dict.get('radar_fwd_track_confidence', 0.0) or 0.0
            ),
            'radar_fwd_track_hold_reason': str(
                vehicle_state_dict.get('radar_fwd_track_hold_reason', 'none') or 'none'
            ),
            'radar_fwd_track_drop_reason': str(
                vehicle_state_dict.get('radar_fwd_track_drop_reason', 'none') or 'none'
            ),
            # IDM outputs filled by _pf_apply_acc_override after governor
            'acc_active': 0.0,
            'acc_target_gap_m': 0.0,
            'acc_gap_error_m': 0.0,
            'acc_ttc_s': 999.0,
            'acc_idm_dynamic_gap_m': 0.0,
            'acc_idm_equilibrium_gap_m': 0.0,
            'acc_idm_accel_mps2': 0.0,
            'acc_lead_speed_estimate_mps': 0.0,
            'acc_closure_reserve_mps': 0.0,
            'acc_convergence_mode': 'unavailable',
            'acc_detection_stable_frames': 0.0,
            'acc_recent_detection_loss': 0.0,
            'acc_detection_loss_event_delta': 0.0,
            'acc_no_detect_run_length': 0.0,
        }

    def _apply_unity_geometry(self, lf: float, lr: float, mass: float, iz: float):
        """One-shot: override MPC dynamic model geometry from Unity ground truth."""
        mpc = getattr(self.controller, '_mpc_controller', None)
        if mpc is None:
            return
        old_lf = mpc.params.vehicle_lf_m
        old_lr = mpc.params.vehicle_lr_m
        mpc.params.vehicle_lf_m = lf
        mpc.params.vehicle_lr_m = lr
        mpc.params.vehicle_mass_kg = mass
        mpc.params.vehicle_iz_kgm2 = iz
        # Reset EKF state so it converges from correct geometry baseline
        import numpy as np
        mpc._tire_theta = np.array([mpc.params.tire_cf_nominal, mpc.params.tire_cr_nominal])
        mpc._tire_P = np.eye(2) * 1e6
        mpc._tire_ekf_update_count = 0
        mpc._tire_ekf_divergent_count = 0
        mpc._v_y_est = 0.0
        mpc._yaw_rate_est = 0.0
        # Store for recording
        self._unity_lf = lf
        self._unity_lr = lr
        self._unity_mass = mass
        self._unity_iz = iz
        logger.info(
            f"Unity geometry override applied: "
            f"lf={old_lf:.3f}→{lf:.3f}m lr={old_lr:.3f}→{lr:.3f}m "
            f"mass={mass:.1f}kg Iz={iz:.1f}kg*m² "
            f"K_us={mass*lr/(2*(lf+lr)*mpc.params.tire_cf_nominal) - mass*lf/(2*(lf+lr)*mpc.params.tire_cr_nominal):.4f}"
        )

    def _pf_apply_acc_override(self, gov: dict, vehicle_state_dict: dict) -> dict:
        """
        Compute ACC diagnostics and candidate target speed.

        This stage does not decide the final longitudinal owner. It only
        computes ACC outputs and writes them into gov + vehicle_state_dict so a
        later single-owner resolver can choose the final target once.
        """
        if not self._acc_enabled or self._acc_radar_reading is None:
            return gov

        gov = dict(gov)
        ego_speed = float(vehicle_state_dict.get('speed', 0.0))
        free_flow_target = float(gov.get('governor_target_speed_mps', gov.get('adjusted_target_speed', ego_speed)))
        # T-ACC-DT-HARDCODE (2026-09-26): ACC integrates idm_accel × dt into its
        # target speed. The legacy fixed 1/30 s against the measured ~77 ms frame
        # ran every ACC time constant at 43 % of design. acc.use_measured_dt
        # (kill-switch, default false) uses the frame period measured upstream
        # (fv['control_dt'], stashed as self._last_control_dt), clamped to a sane
        # band so a stalled frame cannot integrate a huge step.
        dt = 1.0 / 30.0
        if bool(self._acc_cfg_use_measured_dt):
            measured = float(getattr(self, '_last_control_dt', 0.0) or 0.0)
            if 0.01 <= measured <= 0.25:
                dt = measured

        output = self.acc_controller.compute_target_speed(
            ego_speed=ego_speed,
            free_flow_target=free_flow_target,
            reading=self._acc_radar_reading,
            dt=dt,
        )

        # Update vehicle_state_dict so VehicleState construction (loc 6) and HDF5 get values
        vehicle_state_dict['acc_active'] = output.acc_active
        vehicle_state_dict['acc_target_gap_m'] = output.target_gap_m
        vehicle_state_dict['acc_gap_error_m'] = output.gap_error_m
        vehicle_state_dict['acc_ttc_s'] = output.ttc_s
        vehicle_state_dict['acc_state_code'] = output.state.value
        vehicle_state_dict['acc_target_speed_mps'] = float(output.target_speed)
        vehicle_state_dict['acc_request_estop'] = bool(output.request_estop)
        vehicle_state_dict['acc_safety_mode_code'] = str(output.safety_mode or "none")
        vehicle_state_dict['acc_idm_dynamic_gap_m'] = float(output.dynamic_gap_m)
        vehicle_state_dict['acc_idm_equilibrium_gap_m'] = float(output.equilibrium_gap_m)
        vehicle_state_dict['acc_idm_accel_mps2'] = float(output.idm_accel_mps2)
        vehicle_state_dict['acc_lead_speed_estimate_mps'] = float(output.lead_speed_estimate_mps)
        vehicle_state_dict['acc_closure_reserve_mps'] = float(output.closure_reserve_mps)
        vehicle_state_dict['acc_convergence_mode'] = str(output.convergence_mode or "unavailable")
        vehicle_state_dict['acc_detection_stable_frames'] = float(output.detection_stable_frames)
        vehicle_state_dict['acc_recent_detection_loss'] = 1.0 if output.recent_detection_loss else 0.0
        vehicle_state_dict['acc_detection_loss_event_delta'] = float(output.detection_loss_event_delta)
        vehicle_state_dict['acc_no_detect_run_length'] = float(output.no_detect_run_length)
        gov['acc_active'] = float(output.acc_active)
        gov['acc_state_code'] = output.state.value
        gov['acc_target_speed_mps'] = float(output.target_speed)
        gov['acc_request_estop'] = bool(output.request_estop)
        gov['acc_target_speed_source'] = str(output.target_speed_source or "free_flow")
        gov['acc_safety_mode_code'] = str(output.safety_mode or "none")

        # --- Velocity profile: inject lead vehicle as dynamic constraint ---
        if (
            self._velocity_profiler_enabled
            and self._velocity_profiler is not None
            and self._velocity_profile_base is not None
        ):
            reading = self._acc_radar_reading
            acc_state_active = output.state.value not in (
                'FREE_FLOW', 'DETECTION_LOSS', 'CUTOUT', '',
            )
            if acc_state_active and reading is not None and reading.detected and reading.gap_m > 0:
                lead_station = self._track_odometer_m + reading.gap_m
                # Radar range rate is positive when closing. Reuse ACC's
                # physical lead estimate (ego minus rate), never ego plus rate.
                lead_speed = output.lead_speed_estimate_mps
                self._velocity_profile = self._velocity_profiler.rebuild_with_constraint(
                    self._velocity_profile_base,
                    lead_station,
                    lead_speed,
                )
            else:
                # No active lead — restore base profile
                self._velocity_profile = self._velocity_profile_base

        return gov

    def _set_planner_target_speed(self, target_speed: float) -> None:
        if hasattr(self.trajectory_planner, 'planner') and hasattr(self.trajectory_planner.planner, 'target_speed'):
            self.trajectory_planner.planner.target_speed = float(target_speed)
        elif hasattr(self.trajectory_planner, 'target_speed'):
            self.trajectory_planner.target_speed = float(target_speed)

    def _pf_resolve_longitudinal_target(self, gov: dict, vehicle_state_dict: dict) -> dict:
        """Resolve one final longitudinal owner and propagate it end-to-end."""
        gov = dict(gov)
        governor_target = float(gov.get('governor_target_speed_mps', gov.get('adjusted_target_speed', 0.0)) or 0.0)
        acc_target = gov.get('acc_target_speed_mps')
        acc_state_code = str(gov.get('acc_state_code', '') or '')
        acc_request_estop = bool(gov.get('acc_request_estop', False))
        final_target = governor_target
        final_owner_code = 'speed_governor'

        if acc_target is not None and np.isfinite(float(acc_target)):
            acc_target = max(0.0, float(acc_target))
            acc_state_active = acc_state_code not in {'', 'FREE_FLOW', 'DETECTION_LOSS', 'CUTOUT'}
            if acc_state_active or acc_request_estop:
                final_target = min(governor_target, acc_target)
                final_owner_code = 'acc'
            if acc_request_estop:
                final_target = 0.0
                if acc_state_code == 'COLLAPSED_GAP_STOP':
                    final_owner_code = 'acc_collapsed_gap_stop'
                else:
                    final_owner_code = 'acc_ttc_estop'
                self.emergency_stop_latched = True
                if self.emergency_stop_latched_since_wall_time is None:
                    self.emergency_stop_latched_since_wall_time = time.time()
                stop_type = (
                    'acc_collapsed_gap_stop'
                    if acc_state_code == 'COLLAPSED_GAP_STOP'
                    else 'acc_ttc_violation'
                )
                if not self.emergency_stop_logged or self.emergency_stop_type != stop_type:
                    if acc_state_code == 'COLLAPSED_GAP_STOP':
                        logger.error(
                            f"[Frame {self.frame_count}] ACC COLLAPSED_GAP_STOP: "
                            f"lead gap {float(vehicle_state_dict.get('radar_fwd_distance_m', 0.0)):.2f} m"
                        )
                    else:
                        logger.error(
                            f"[Frame {self.frame_count}] ACC TTC_ESTOP: TTC "
                            f"{float(vehicle_state_dict.get('acc_ttc_s', 999.0)):.2f}s ≤ threshold"
                        )
                    self.emergency_stop_logged = True
                    self.emergency_stop_type = stop_type

        route = getattr(self, '_exit_route_runtime', None)
        if route is not None and route.yield_runtime is not None:
            from behavior.lane_change import free_flow_speed
            # A route proposal can only lower the already resolved normal target.
            # Free-flow design speed remains independent of this temporary cap.
            proposal = route.speed_constraint(
                self, vehicle_state_dict, final_target,
                free_flow_speed(route.lane_cfg, governor_target,
                                gov.get('free_flow_target_speed_mps'))
            )
            cap = proposal.get('cap_mps') if proposal else None
            if cap is not None and math.isfinite(cap) and 0 <= cap < final_target:
                final_target = cap
                final_owner_code = 'exit_yield'
                gov['exit_yield_accel_mps2'] = proposal['cap_accel_mps2']

        gov['adjusted_target_speed'] = final_target
        gov['target_speed_final'] = final_target
        gov['final_longitudinal_target_mps'] = final_target
        gov['final_longitudinal_owner_code'] = final_owner_code
        gov['planner_target_speed_applied_mps'] = final_target
        self._set_planner_target_speed(final_target)

        return gov

    def _pf_record(
        self,
        image,
        timestamp,
        vehicle_state_dict,
        perc_out,
        traj,
        cmd,
        gated,
        gov,
        fv,
        camera_frame_id,
        camera_frame_meta,
        topdown_frame_data,
        latency_ctx: Optional[dict] = None,
    ) -> None:
        """Record frame data if recorder is enabled."""
        control_command = cmd
        trajectory = traj['trajectory']
        reference_point = traj['reference_point']
        trajectory_source_active = traj['trajectory_source_active']
        speed_limit = gated.get('speed_limit', 0.0)
        speed_horizon_guardrail_diag = gov.get('speed_horizon_guardrail_diag', {})
        perception_output = perc_out
        # This runs after command send, including explicit unavailable-camera rows.
        # It reads admitted estimates and cannot modify a command/path/target lane.
        route_recorder = getattr(self, '_route_intent_recorder', None)
        route_intent_json = (route_recorder.observe_json(self, cmd, vehicle_state_dict)
                             if route_recorder is not None else '')

        # 5. Record data if enabled
        if self.recorder:
            topdown_frame_meta: dict | None = None
            if topdown_frame_data is None:
                interval = int(getattr(self, "topdown_recording_interval_frames", 1))
                should_fetch_td = False
                if interval <= 0:
                    should_fetch_td = False
                else:
                    self._topdown_record_tick += 1
                    if (self._topdown_record_tick % interval) == 0:
                        should_fetch_td = True
                if should_fetch_td:
                    try:
                        td_data = self.bridge.get_latest_camera_frame_with_metadata(
                            camera_id="top_down"
                        )
                        if td_data is not None:
                            td_image, td_ts, td_id, td_meta = td_data
                            topdown_frame_data = (td_image, td_ts, td_id)
                            topdown_frame_meta = td_meta
                        else:
                            topdown_frame_data = None
                    except Exception:
                        topdown_frame_data = None
            self._record_frame(
                image,
                timestamp,
                vehicle_state_dict,
                perception_output,
                trajectory,
                control_command,
                speed_limit,
                runtime_reference_point=reference_point,
                trajectory_source=trajectory_source_active,
                camera_frame_id=camera_frame_id,
                camera_frame_meta=camera_frame_meta,
                topdown_frame_data=topdown_frame_data,
                topdown_frame_meta=topdown_frame_meta,
                speed_horizon_guardrail_diag=speed_horizon_guardrail_diag,
                latency_ctx=latency_ctx,
                **({'route_intent_json': route_intent_json} if route_intent_json else {}),
            )

    def _pf_update_frame_state(self, fv: dict, gated: dict, pr: dict, cmd: dict, timestamp: float,
                               vehicle_state_dict: Optional[dict] = None, traj: Optional[dict] = None) -> None:
        """Update per-frame state: teleport countdown, vehicle position, periodic logging."""
        current_position = fv['current_position']
        process_start = fv['process_start']
        lane_coeffs = pr['lane_coeffs']
        confidence = pr['confidence']
        perception_duration = pr['perception_duration']
        control_command = cmd
        reference_point = traj['reference_point'] if traj is not None else None
        if vehicle_state_dict is None:
            vehicle_state_dict = {}

        # Update teleport guard countdown and vehicle position tracking
        if self.teleport_guard_frames_remaining > 0:
            self.teleport_guard_frames_remaining -= 1
        if self.post_jump_cooldown_frames > 0:
            self.post_jump_cooldown_frames -= 1
        self.last_vehicle_position = current_position
        self.last_vehicle_timestamp = timestamp
        current_unity_time = vehicle_state_dict.get(
            'unityTime',
            vehicle_state_dict.get('unity_time', float("nan")),
        )
        try:
            current_unity_time = float(current_unity_time)
        except (TypeError, ValueError):
            current_unity_time = float("nan")
        self.last_vehicle_unity_time = (
            current_unity_time if math.isfinite(current_unity_time) else None
        )

        process_duration = time.time() - process_start
        if process_duration > 0.1:
            unity_frame = vehicle_state_dict.get('unityFrameCount') or vehicle_state_dict.get('unity_frame_count')
            unity_time = vehicle_state_dict.get('unityTime') or vehicle_state_dict.get('unity_time')
            logger.warning(
                "[FRAME_PROCESS_SLOW] duration=%.3fs perception=%.3fs frame=%s unity_frame=%s unity_time=%s",
                process_duration,
                perception_duration,
                self.frame_count,
                unity_frame if unity_frame is not None else "n/a",
                f"{unity_time:.3f}" if unity_time is not None else "n/a",
            )
        
        # Log status periodically (every 30 frames = ~1 second at 30 FPS)
        if self.frame_count % 30 == 0:
            heading = self._extract_heading(vehicle_state_dict)
            num_lanes = sum(1 for c in lane_coeffs if c is not None)
            speed = vehicle_state_dict.get('speed', 0)
            
            # Get reference point for debugging (if available)
            ref_info = ""
            if reference_point is not None:
                ref_x = reference_point.get('x', 0)
                ref_y = reference_point.get('y', 0)
                ref_heading = reference_point.get('heading', 0)
                
                # RUNTIME VALIDATION: Check reference point coordinate system
                if abs(ref_x) > 100.0:
                    logger.error(
                        f"⚠️  CRITICAL: ref_x looks like PIXELS ({ref_x:.1f}), not METERS! "
                        f"Expected < 10m, got {ref_x:.1f}. Coordinate conversion may not be applied!"
                    )
                if abs(ref_heading) > np.pi / 2:  # > 90°
                    logger.warning(
                        f"⚠️  ref_heading is extreme: {np.degrees(ref_heading):.1f}° "
                        f"(expected ~0° for straight road). Coordinate system may be wrong!"
                    )
                
                # Also log lateral error for debugging
                vehicle_pos = self._extract_position(vehicle_state_dict)
                dx = ref_x - vehicle_pos[0]
                dy = ref_y - vehicle_pos[1]
                current_heading = self._extract_heading(vehicle_state_dict)
                cos_h = np.cos(-current_heading)
                sin_h = np.sin(-current_heading)
                lateral_error = dx * cos_h - dy * sin_h  # X component in vehicle frame
                
                # RUNTIME VALIDATION: Check lateral error is reasonable
                if abs(lateral_error) > 10.0:
                    logger.warning(
                        f"⚠️  Lateral error is very large: {lateral_error:.3f}m "
                        f"(expected < 5m). This may indicate coordinate system issue!"
                    )
                
                # VALIDATION: Check steering direction (warn if wrong)
                # Steering should be OPPOSITE sign of lateral_error
                # If lateral_error > 0 (car LEFT of ref), steering should be < 0 (steer LEFT)
                # If lateral_error < 0 (car RIGHT of ref), steering should be > 0 (steer RIGHT)
                if abs(lateral_error) > 0.1 and abs(control_command.get('steering', 0)) > 0.05:
                    steering = control_command.get('steering', 0)
                    # Check if steering and error have same sign (wrong direction)
                    if (lateral_error > 0 and steering > 0) or (lateral_error < 0 and steering < 0):
                        logger.warning(
                            f"⚠️  Steering direction warning: "
                            f"lateral_error={lateral_error:.3f}m, steering={steering:.3f} "
                            f"(same sign - may be wrong direction!)"
                        )
                ref_info = f", Ref=({ref_x:.2f}, {ref_y:.2f}, {np.degrees(ref_heading):.1f}°), LatErr={lateral_error:.3f}"
            
            logger.info(
                f"Frame {self.frame_count}: "
                f"Lanes={num_lanes}, "
                f"Conf={confidence:.2f}, "
                f"Speed={speed:.2f}m/s, "
                f"Heading={np.degrees(heading):.1f}°"
                f"{ref_info}, "
                f"Steering={control_command['steering']:.3f}, "
                f"Throttle={control_command['throttle']:.3f}, "
                f"Brake={control_command['brake']:.3f}"
            )
        
        # Log every frame at DEBUG level (for detailed analysis)
        logger.debug(
            f"Frame {self.frame_count}: "
            f"Lanes={sum(1 for c in lane_coeffs if c is not None)}, "
            f"Conf={confidence:.3f}, "
            f"Speed={vehicle_state_dict.get('speed', 0):.3f}, "
            f"Steering={control_command['steering']:.3f}"
        )
    
    def _extract_heading(self, vehicle_state: dict) -> float:
        """Extract heading from vehicle state (quaternion to yaw angle in radians).
        
        Unity uses left-handed coordinate system with Y-up.
        Yaw is rotation around Y-axis (vertical axis).
        """
        if vehicle_state.get('_lane_feedback_body_yaw_rad') is not None:
            return float(vehicle_state['_lane_feedback_body_yaw_rad'])
        rotation = vehicle_state.get('rotation', {})
        if isinstance(rotation, dict):
            # Unity sends quaternion as {x, y, z, w}
            x = rotation.get('x', 0.0)
            y = rotation.get('y', 0.0)
            z = rotation.get('z', 0.0)
            w = rotation.get('w', 1.0)
            
            # Convert quaternion to Euler angles
            # For Unity: Roll (X), Pitch (Z), Yaw (Y)
            # Yaw around Y-axis: atan2(2*(w*y + x*z), 1 - 2*(y*y + z*z))
            yaw = np.arctan2(2.0 * (w * y + x * z), 1.0 - 2.0 * (y * y + z * z))
            
            return yaw
        return 0.0
    
    def _extract_position(self, vehicle_state: dict) -> np.ndarray:
        """Extract position from vehicle state."""
        position = vehicle_state.get('position', {})
        if isinstance(position, dict):
            return np.array([position.get('x', 0.0), position.get('z', 0.0)])
        return np.array([0.0, 0.0])

    def _smooth_path_curvature(self, raw_curvature: float, current_speed: float, timestamp: float) -> float:
        """Smooth curvature using a distance-based EMA window."""
        if not self.curvature_smoothing_enabled:
            return float(raw_curvature)
        if not isinstance(raw_curvature, (int, float)) or math.isnan(float(raw_curvature)):
            return 0.0
        if self.smoothed_path_curvature is None or self.last_curvature_time is None:
            self.smoothed_path_curvature = float(raw_curvature)
            self.last_curvature_time = float(timestamp)
            return self.smoothed_path_curvature
        dt = float(timestamp) - float(self.last_curvature_time)
        if dt <= 0.0:
            dt = 1e-3
        min_speed = max(0.0, float(self.curvature_smoothing_min_speed))
        distance = max(float(current_speed), min_speed) * dt
        alpha = curvature_smoothing_alpha(distance, float(self.curvature_smoothing_window_m))
        self.smoothed_path_curvature = (
            alpha * float(raw_curvature)
            + (1.0 - alpha) * float(self.smoothed_path_curvature)
        )
        self.last_curvature_time = float(timestamp)
        return float(self.smoothed_path_curvature)

    @staticmethod
    def _apply_speed_limits(
        base_speed: float,
        speed_limit: float,
        path_curvature: float,
        max_lateral_accel: float,
        min_curve_speed: float = 0.0,
        current_speed: float | None = None,
        min_speed_limit_ratio: float = 0.0,
        min_speed_floor: float = 0.0,
        min_speed_curvature_max: float = 0.0,
        curvature_limit_min_abs: float = 0.0,
    ) -> float:
        """Clamp speed using map limits and curvature-based lateral acceleration."""
        adjusted_speed = base_speed

        if isinstance(speed_limit, (int, float)) and speed_limit > 0:
            adjusted_speed = min(adjusted_speed, float(speed_limit))

        if (
            isinstance(path_curvature, (int, float))
            and abs(path_curvature) > max(curvature_limit_min_abs, 1e-6)
        ):
            if isinstance(max_lateral_accel, (int, float)) and max_lateral_accel > 0:
                curve_speed = (max_lateral_accel / abs(path_curvature)) ** 0.5
                if min_curve_speed > 0:
                    curve_speed = max(curve_speed, min_curve_speed)
                adjusted_speed = min(adjusted_speed, curve_speed)
                if current_speed is not None and current_speed > 0.0:
                    current_lat_accel = (current_speed ** 2) * abs(path_curvature)
                    if current_lat_accel > max_lateral_accel and adjusted_speed < current_speed:
                        logger.debug(
                            "Lateral accel cap active: "
                            f"lat_accel={current_lat_accel:.2f} m/s^2 "
                            f"cap={max_lateral_accel:.2f} m/s^2 "
                            f"curve_speed={curve_speed:.2f} m/s"
                        )

        if isinstance(speed_limit, (int, float)) and speed_limit > 0.0:
            if min_speed_limit_ratio > 0.0 or min_speed_floor > 0.0:
                allow_floor = True
                if isinstance(path_curvature, (int, float)) and min_speed_curvature_max > 0.0:
                    allow_floor = abs(path_curvature) <= min_speed_curvature_max
                if allow_floor:
                    dynamic_floor = max(
                        float(min_speed_floor),
                        float(speed_limit) * float(min_speed_limit_ratio),
                    )
                    adjusted_speed = max(adjusted_speed, dynamic_floor)

        return float(adjusted_speed)

    def _compute_dynamic_speed_floor(
        self, speed_limit: float, path_curvature: float
    ) -> float | None:
        ratio = float(self.trajectory_config.get('min_speed_limit_ratio', 0.0))
        floor = float(self.trajectory_config.get('min_speed_floor', 0.0))
        max_curv = float(self.trajectory_config.get('min_speed_curvature_max', 0.0))
        if ratio <= 0.0 and floor <= 0.0:
            return None
        if not isinstance(speed_limit, (int, float)) or float(speed_limit) <= 0.0:
            return None
        if isinstance(path_curvature, (int, float)) and max_curv > 0.0:
            if abs(float(path_curvature)) > max_curv:
                return None
        return max(floor, float(speed_limit) * ratio)

    def _smooth_speed_limit(self, raw_limit: float, timestamp: float) -> float:
        """Smooth speed limit changes to avoid step inputs."""
        if not isinstance(raw_limit, (int, float)) or raw_limit <= 0.0:
            self.last_speed_limit = None
            self.last_speed_limit_time = None
            return 0.0

        slew_rate = self.trajectory_config.get('speed_limit_slew_rate', 0.0)
        slew_rate_up = self.trajectory_config.get('speed_limit_slew_rate_up', slew_rate)
        slew_rate_down = self.trajectory_config.get('speed_limit_slew_rate_down', slew_rate)
        if (slew_rate <= 0.0 and slew_rate_up <= 0.0 and slew_rate_down <= 0.0) or \
           self.last_speed_limit is None or self.last_speed_limit_time is None:
            self.last_speed_limit = float(raw_limit)
            self.last_speed_limit_time = float(timestamp)
            return float(raw_limit)

        dt = max(1e-3, float(timestamp) - float(self.last_speed_limit_time))
        if float(raw_limit) >= float(self.last_speed_limit):
            rate = float(slew_rate_up)
        else:
            rate = float(slew_rate_down)
        if rate <= 0.0:
            smoothed = float(raw_limit)
        else:
            smoothed = _slew_limit_value(float(self.last_speed_limit), float(raw_limit), rate, dt)
        self.last_speed_limit = smoothed
        self.last_speed_limit_time = float(timestamp)
        return smoothed

    def _apply_target_speed_ramp(self, desired_speed: float, current_speed: float,
                                 timestamp: float) -> Tuple[float, bool, bool]:
        """Smooth target speed changes and ramp after stops."""
        if self.last_target_speed is None or self.last_target_speed_time is None:
            self.last_target_speed = float(desired_speed)
            self.last_target_speed_time = float(timestamp)
            return float(desired_speed), False, False

        dt = max(1e-3, float(timestamp) - float(self.last_target_speed_time))
        longitudinal_cfg = self.control_config.get('longitudinal', {})
        rate_up = float(longitudinal_cfg.get('target_speed_slew_rate_up', 0.0))
        rate_down = float(longitudinal_cfg.get('target_speed_slew_rate_down', 0.0))
        slew_error_min = float(longitudinal_cfg.get('target_speed_slew_error_min', 0.5))
        slew_error_max = float(longitudinal_cfg.get('target_speed_slew_error_max', 3.0))
        rate_up_min = float(longitudinal_cfg.get('target_speed_slew_rate_up_min', rate_up))
        rate_up_max = float(longitudinal_cfg.get('target_speed_slew_rate_up_max', rate_up))
        rate_down_min = float(longitudinal_cfg.get('target_speed_slew_rate_down_min', rate_down))
        rate_down_max = float(longitudinal_cfg.get('target_speed_slew_rate_down_max', rate_down))
        stop_threshold = float(longitudinal_cfg.get('target_speed_stop_threshold', 0.5))
        ramp_seconds = float(longitudinal_cfg.get('target_speed_restart_ramp_seconds', 0.0))

        ramped_speed, self.restart_ramp_start_time, ramp_active = _apply_restart_ramp(
            desired_speed,
            current_speed,
            self.restart_ramp_start_time,
            timestamp,
            ramp_seconds,
            stop_threshold,
        )
        speed_error = abs(float(desired_speed) - float(current_speed))
        if slew_error_max > slew_error_min:
            ratio = np.clip(
                (speed_error - slew_error_min) / (slew_error_max - slew_error_min),
                0.0,
                1.0,
            )
        else:
            ratio = 1.0 if speed_error > 0.0 else 0.0
        dynamic_rate_up = rate_up_min + ratio * (rate_up_max - rate_up_min)
        dynamic_rate_down = rate_down_min + ratio * (rate_down_max - rate_down_min)

        adjusted = _apply_target_speed_slew(
            float(self.last_target_speed),
            float(ramped_speed),
            dynamic_rate_up,
            dynamic_rate_down,
            dt,
        )
        slew_active = abs(adjusted - float(ramped_speed)) > 1e-6
        self.last_target_speed = adjusted
        self.last_target_speed_time = float(timestamp)
        return adjusted, ramp_active, slew_active

    def _extract_oracle_points_xy(self, vehicle_state_dict: dict) -> Optional[np.ndarray]:
        """Extract oracle points from Unity payload as [N, 2] array."""
        oracle_raw = vehicle_state_dict.get(
            "oracleTrajectoryXY", vehicle_state_dict.get("oracle_trajectory_xy")
        )
        if oracle_raw is None:
            return None
        try:
            arr = np.asarray(oracle_raw, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError):
            return None
        if arr.size < 4 or arr.size % 2 != 0:
            return None
        arr2 = arr.reshape(-1, 2)
        finite = np.isfinite(arr2[:, 0]) & np.isfinite(arr2[:, 1])
        arr2 = arr2[finite]
        return arr2 if arr2.shape[0] >= 2 else None

    def _build_oracle_reference_point(
        self, oracle_points_xy: np.ndarray, lookahead_m: float, target_speed: float
    ) -> Optional[dict]:
        """Build control reference point from oracle trajectory samples."""
        if oracle_points_xy is None or oracle_points_xy.shape[0] < 2:
            return None
        x = oracle_points_xy[:, 0].astype(float)
        y = oracle_points_xy[:, 1].astype(float)
        valid = np.isfinite(x) & np.isfinite(y) & (y >= 0.0)
        if np.sum(valid) < 2:
            return None
        x = x[valid]
        y = y[valid]
        idx = int(np.argmin(np.abs(y - float(lookahead_m))))
        i0 = max(0, idx - 1)
        i1 = min(len(x) - 1, idx + 1)
        if i1 == i0:
            heading = 0.0
        else:
            dx = float(x[i1] - x[i0])
            dy = float(y[i1] - y[i0])
            heading = float(np.arctan2(dx, dy)) if abs(dy) > 1e-6 else 0.0
        return {
            "x": float(x[idx]),
            "y": float(y[idx]),
            "heading": heading,
            "velocity": float(target_speed),
            "curvature": 0.0,
            "method": "oracle",
            "oracle_ref_index": idx,
        }
    
    def _record_frame(
        self,
        image: np.ndarray,
        timestamp: float,
        vehicle_state_dict: dict,
        perception_output: PerceptionOutput,
        trajectory,
        control_command: dict,
        speed_limit: float = 0.0,
        runtime_reference_point: Optional[dict] = None,
        trajectory_source: str = "planner",
        camera_frame_id: int | None = None,
        camera_frame_meta: dict | None = None,
        topdown_frame_data: tuple[np.ndarray, float, int | None] | None = None,
        topdown_frame_meta: dict | None = None,
        speed_horizon_guardrail_diag: Optional[dict] = None,
        latency_ctx: Optional[dict] = None,
        route_intent_json: str = '',
    ):
        """Record frame data."""
        # Create camera frame
        camera_frame = CameraFrame.from_capture(
            image=image,
            timestamp=timestamp,
            frame_id=camera_frame_id if camera_frame_id is not None else self.frame_count,
            metadata=camera_frame_meta,
        )

        camera_topdown_frame = None
        if topdown_frame_data is not None:
            topdown_image, topdown_timestamp, topdown_frame_id = topdown_frame_data
            camera_topdown_frame = CameraFrame(
                image=topdown_image,
                timestamp=topdown_timestamp,
                frame_id=(
                    topdown_frame_id
                    if topdown_frame_id is not None
                    else camera_frame.frame_id
                ),
                camera_id="top_down",
            )

        # Stream consume-point lag diagnostics (instrumentation-only).
        unity_time_value = vehicle_state_dict.get(
            'unityTime', vehicle_state_dict.get('unity_time')
        )
        stream_front_unity_dt_ms = 0.0
        stream_topdown_unity_dt_ms = 0.0
        stream_topdown_front_dt_ms = 0.0
        stream_front_source_timestamp = float(timestamp)
        stream_topdown_source_timestamp = (
            float(camera_topdown_frame.timestamp) if camera_topdown_frame is not None else 0.0
        )
        if unity_time_value is not None:
            try:
                stream_front_unity_dt_ms = float(timestamp - float(unity_time_value)) * 1000.0
            except (TypeError, ValueError):
                stream_front_unity_dt_ms = 0.0
            if camera_topdown_frame is not None:
                try:
                    stream_topdown_unity_dt_ms = (
                        float(camera_topdown_frame.timestamp - float(unity_time_value)) * 1000.0
                    )
                except (TypeError, ValueError):
                    stream_topdown_unity_dt_ms = 0.0
        if camera_topdown_frame is not None:
            stream_topdown_front_dt_ms = float(camera_topdown_frame.timestamp - timestamp) * 1000.0

        last_front_id = getattr(self, "_last_recorded_front_frame_id", None)
        last_topdown_id = getattr(self, "_last_recorded_topdown_frame_id", None)
        last_front_ts = getattr(self, "_last_recorded_front_timestamp", None)
        last_topdown_ts = getattr(self, "_last_recorded_topdown_timestamp", None)
        stream_front_frame_id_delta = 0.0
        stream_topdown_frame_id_delta = 0.0
        stream_topdown_front_frame_id_delta = 0.0
        stream_front_timestamp_reused = 0.0
        stream_topdown_timestamp_reused = 0.0
        stream_front_timestamp_non_monotonic = 0.0
        stream_topdown_timestamp_non_monotonic = 0.0
        stream_front_negative_frame_delta = 0.0
        stream_topdown_negative_frame_delta = 0.0
        stream_front_frame_id_reused = 0.0
        stream_topdown_frame_id_reused = 0.0
        stream_front_clock_jump = 0.0
        stream_topdown_clock_jump = 0.0
        if camera_frame_id is not None and last_front_id is not None:
            stream_front_frame_id_delta = float(camera_frame_id - last_front_id)
            if stream_front_frame_id_delta < 0.0:
                stream_front_negative_frame_delta = 1.0
            if abs(stream_front_frame_id_delta) < 1e-6:
                stream_front_frame_id_reused = 1.0
        if camera_topdown_frame is not None:
            topdown_id = camera_topdown_frame.frame_id
            if topdown_id is not None and last_topdown_id is not None:
                stream_topdown_frame_id_delta = float(topdown_id - last_topdown_id)
                if stream_topdown_frame_id_delta < 0.0:
                    stream_topdown_negative_frame_delta = 1.0
                if abs(stream_topdown_frame_id_delta) < 1e-6:
                    stream_topdown_frame_id_reused = 1.0
            if camera_frame_id is not None and topdown_id is not None:
                stream_topdown_front_frame_id_delta = float(topdown_id - camera_frame_id)
            self._last_recorded_topdown_frame_id = topdown_id
        if camera_frame_id is not None:
            self._last_recorded_front_frame_id = camera_frame_id

        if last_front_ts is not None:
            dt_front = float(timestamp) - float(last_front_ts)
            if abs(dt_front) < 1e-9:
                stream_front_timestamp_reused = 1.0
            if dt_front < 0.0:
                stream_front_timestamp_non_monotonic = 1.0
            if dt_front > 0.2:
                stream_front_clock_jump = 1.0
        self._last_recorded_front_timestamp = float(timestamp)
        if camera_topdown_frame is not None:
            topdown_ts = float(camera_topdown_frame.timestamp)
            if last_topdown_ts is not None:
                dt_topdown = topdown_ts - float(last_topdown_ts)
                if abs(dt_topdown) < 1e-9:
                    stream_topdown_timestamp_reused = 1.0
                if dt_topdown < 0.0:
                    stream_topdown_timestamp_non_monotonic = 1.0
                if dt_topdown > 0.2:
                    stream_topdown_clock_jump = 1.0
            self._last_recorded_topdown_timestamp = topdown_ts

        # Bridge freshness/queue diagnostics at consume point.
        front_latest_age_ms = 0.0
        front_queue_depth = 0.0
        front_drop_count = 0.0
        front_decode_in_flight = 0.0
        topdown_latest_age_ms = 0.0
        topdown_queue_depth = 0.0
        topdown_drop_count = 0.0
        topdown_decode_in_flight = 0.0
        front_last_realtime_s = 0.0
        topdown_last_realtime_s = 0.0
        stream_front_timestamp_minus_realtime_ms = 0.0
        stream_topdown_timestamp_minus_realtime_ms = 0.0
        if camera_frame_meta is not None:
            try:
                front_latest_age_ms = float(camera_frame_meta.get("latest_age_ms") or 0.0)
                front_queue_depth = float(camera_frame_meta.get("queue_depth") or 0.0)
                front_drop_count = float(camera_frame_meta.get("drop_count") or 0.0)
                front_decode_in_flight = 1.0 if camera_frame_meta.get("decode_in_flight") else 0.0
                front_last_realtime_s = float(
                    camera_frame_meta.get("last_realtime_since_startup") or 0.0
                )
                if front_last_realtime_s > 0.0:
                    stream_front_timestamp_minus_realtime_ms = (
                        float(timestamp) - front_last_realtime_s
                    ) * 1000.0
            except (TypeError, ValueError):
                pass
        if topdown_frame_meta is not None:
            try:
                topdown_latest_age_ms = float(topdown_frame_meta.get("latest_age_ms") or 0.0)
                topdown_queue_depth = float(topdown_frame_meta.get("queue_depth") or 0.0)
                topdown_drop_count = float(topdown_frame_meta.get("drop_count") or 0.0)
                topdown_decode_in_flight = 1.0 if topdown_frame_meta.get("decode_in_flight") else 0.0
                topdown_last_realtime_s = float(
                    topdown_frame_meta.get("last_realtime_since_startup") or 0.0
                )
                if topdown_last_realtime_s > 0.0 and camera_topdown_frame is not None:
                    stream_topdown_timestamp_minus_realtime_ms = (
                        float(camera_topdown_frame.timestamp) - topdown_last_realtime_s
                    ) * 1000.0
            except (TypeError, ValueError):
                pass
        
        # Create vehicle state
        position = self._extract_position(vehicle_state_dict)
        # Extract rotation quaternion properly
        rotation_dict = vehicle_state_dict.get('rotation', {})
        if isinstance(rotation_dict, dict):
            rotation = np.array([
                rotation_dict.get('x', 0.0),
                rotation_dict.get('y', 0.0),
                rotation_dict.get('z', 0.0),
                rotation_dict.get('w', 1.0)
            ])
        else:
            rotation = np.array([0, 0, 0, 1])
        
        # Extract ground truth lane positions if available
        # DEBUG: Log what we're receiving to verify Unity is sending data
        if self.frame_count % 30 == 0:  # Log every 30 frames
            gt_keys = [k for k in vehicle_state_dict.keys() if 'ground' in k.lower() or 'truth' in k.lower()]
            if gt_keys:
                logger.info(f"[GT DEBUG] Ground truth keys found: {gt_keys}")
                for key in gt_keys:
                    logger.info(f"[GT DEBUG]   {key} = {vehicle_state_dict.get(key, 'NOT FOUND')}")
            else:
                logger.warning(f"[GT DEBUG] No ground truth keys found in vehicle_state_dict. "
                             f"Available keys: {list(vehicle_state_dict.keys())[:10]}")
        
        # Try both camelCase and snake_case field names
        # FIXED: Check for ground truth data (try both camelCase and snake_case)
        gt_left_lane_line_x = vehicle_state_dict.get('groundTruthLeftLaneLineX') or vehicle_state_dict.get('ground_truth_left_lane_line_x') or vehicle_state_dict.get('groundTruthLeftLaneX') or vehicle_state_dict.get('ground_truth_left_lane_x', 0.0)  # Backward compatibility
        gt_right_lane_line_x = vehicle_state_dict.get('groundTruthRightLaneLineX') or vehicle_state_dict.get('ground_truth_right_lane_line_x') or vehicle_state_dict.get('groundTruthRightLaneX') or vehicle_state_dict.get('ground_truth_right_lane_x', 0.0)  # Backward compatibility
        gt_lane_center_x_lookahead = vehicle_state_dict.get('groundTruthLaneCenterXLookahead')
        if gt_lane_center_x_lookahead is None:
            gt_lane_center_x_lookahead = vehicle_state_dict.get('ground_truth_lane_center_x_lookahead')
        if gt_lane_center_x_lookahead is None:
            gt_lane_center_x_lookahead = vehicle_state_dict.get('groundTruthLaneCenterX')
        if gt_lane_center_x_lookahead is None:
            gt_lane_center_x_lookahead = vehicle_state_dict.get('ground_truth_lane_center_x', 0.0)
        gt_lane_center_x_at_car = vehicle_state_dict.get('groundTruthLaneCenterXAtCar')
        if gt_lane_center_x_at_car is None:
            gt_lane_center_x_at_car = vehicle_state_dict.get('ground_truth_lane_center_x_at_car', 0.0)
        gt_selected_lane_index = vehicle_state_dict.get('groundTruthSelectedLaneIndex')
        if gt_selected_lane_index is None:
            gt_selected_lane_index = vehicle_state_dict.get('ground_truth_selected_lane_index', 0)
        gt_ego_lane_index = vehicle_state_dict.get('groundTruthEgoLaneIndex')
        if gt_ego_lane_index is None:
            gt_ego_lane_index = vehicle_state_dict.get('ground_truth_ego_lane_index', 0)
        gt_lane_selection_source = str(
            vehicle_state_dict.get('groundTruthLaneSelectionSource')
            or vehicle_state_dict.get('ground_truth_lane_selection_source')
            or ''
        )
        gt_lane_selection_reason = str(
            vehicle_state_dict.get('groundTruthLaneSelectionReason')
            or vehicle_state_dict.get('ground_truth_lane_selection_reason')
            or ''
        )
        gt_lane_selection_matches_ego = vehicle_state_dict.get(
            'groundTruthLaneSelectionMatchesEgo'
        )
        if gt_lane_selection_matches_ego is None:
            gt_lane_selection_matches_ego = vehicle_state_dict.get(
                'ground_truth_lane_selection_matches_ego',
                True,
            )
        gt_ego_lane_center_x_at_car = vehicle_state_dict.get('groundTruthEgoLaneCenterXAtCar')
        if gt_ego_lane_center_x_at_car is None:
            gt_ego_lane_center_x_at_car = vehicle_state_dict.get(
                'ground_truth_ego_lane_center_x_at_car',
                0.0,
            )
        gt_selected_lane_center_offset_road_frame = vehicle_state_dict.get(
            'groundTruthSelectedLaneCenterOffsetRoadFrame'
        )
        if gt_selected_lane_center_offset_road_frame is None:
            gt_selected_lane_center_offset_road_frame = vehicle_state_dict.get(
                'ground_truth_selected_lane_center_offset_road_frame',
                0.0,
            )
        gt_selected_lane_cross_track_road_frame_at_car = vehicle_state_dict.get(
            'groundTruthSelectedLaneCrossTrackRoadFrameAtCar'
        )
        if gt_selected_lane_cross_track_road_frame_at_car is None:
            gt_selected_lane_cross_track_road_frame_at_car = vehicle_state_dict.get(
                'ground_truth_selected_lane_cross_track_road_frame_at_car',
                0.0,
            )
        gt_ego_lane_center_offset_road_frame = vehicle_state_dict.get(
            'groundTruthEgoLaneCenterOffsetRoadFrame'
        )
        if gt_ego_lane_center_offset_road_frame is None:
            gt_ego_lane_center_offset_road_frame = vehicle_state_dict.get(
                'ground_truth_ego_lane_center_offset_road_frame',
                0.0,
            )
        gt_ego_lane_cross_track_road_frame_at_car = vehicle_state_dict.get(
            'groundTruthEgoLaneCrossTrackRoadFrameAtCar'
        )
        if gt_ego_lane_cross_track_road_frame_at_car is None:
            gt_ego_lane_cross_track_road_frame_at_car = vehicle_state_dict.get(
                'ground_truth_ego_lane_cross_track_road_frame_at_car',
                0.0,
            )
        gt_lane_center_x = gt_lane_center_x_lookahead
        gt_path_curvature = vehicle_state_dict.get('groundTruthPathCurvature') or vehicle_state_dict.get('ground_truth_path_curvature', 0.0)
        gt_desired_heading = vehicle_state_dict.get('groundTruthDesiredHeading') or vehicle_state_dict.get('ground_truth_desired_heading', 0.0)

        # Cache ground-truth lane width for safety bounds (track-accurate width).
        if gt_left_lane_line_x or gt_right_lane_line_x:
            gt_lane_width = float(gt_right_lane_line_x - gt_left_lane_line_x)
            if 1.0 <= gt_lane_width <= 20.0:
                self.last_gt_lane_width = gt_lane_width
        
        # Log if we got ground truth data (or if it's missing)
        if self.frame_count % 30 == 0:  # Log every 30 frames
            if gt_left_lane_line_x != 0.0 or gt_right_lane_line_x != 0.0:
                logger.info(f"[GT DEBUG] Ground truth received: left={gt_left_lane_line_x:.3f}m, "
                           f"right={gt_right_lane_line_x:.3f}m, center={gt_lane_center_x:.3f}m")
            else:
                logger.warning(f"[GT DEBUG] Ground truth is 0.0 - check Unity: "
                             f"Is GroundTruthReporter enabled? Is it attached to the car? "
                             f"Vehicle state keys: {list(vehicle_state_dict.keys())}")
        
        # NEW: Extract camera calibration data (try both camelCase and snake_case)
        # CRITICAL: Use 'is not None' check instead of 'or' to handle 0.0 values correctly
        # 'or' treats 0.0 as falsy, which would use the default -1.0 even if Unity sent 0.0
        camera_8m_screen_y = vehicle_state_dict.get('camera8mScreenY')
        if camera_8m_screen_y is None:
            camera_8m_screen_y = vehicle_state_dict.get('camera_8m_screen_y', -1.0)
        camera_lookahead_screen_y = vehicle_state_dict.get('cameraLookaheadScreenY')
        if camera_lookahead_screen_y is None:
            camera_lookahead_screen_y = vehicle_state_dict.get('camera_lookahead_screen_y', -1.0)
        ground_truth_lookahead_distance = vehicle_state_dict.get('groundTruthLookaheadDistance')
        if ground_truth_lookahead_distance is None:
            ground_truth_lookahead_distance = vehicle_state_dict.get('ground_truth_lookahead_distance', 8.0)
        
        # NEW: Extract camera FOV data (what Unity actually uses)
        camera_field_of_view = vehicle_state_dict.get('cameraFieldOfView')
        if camera_field_of_view is None:
            camera_field_of_view = vehicle_state_dict.get('camera_field_of_view', 0.0)
        
        camera_horizontal_fov = vehicle_state_dict.get('cameraHorizontalFOV')
        if camera_horizontal_fov is None:
            camera_horizontal_fov = vehicle_state_dict.get('camera_horizontal_fov', 0.0)
        
        # Debug: Log camera calibration data periodically
        if self.frame_count % 60 == 0:  # Every 60 frames
            if camera_8m_screen_y > 0:
                logger.info(f"[CAMERA CALIB] camera_8m_screen_y = {camera_8m_screen_y:.1f}px (valid, from Unity)")
            else:
                logger.warning(f"[CAMERA CALIB] camera_8m_screen_y = {camera_8m_screen_y:.1f} (not calculated - camera not available or old recording)")
            
            # Log FOV information (critical for understanding Unity's behavior)
            if camera_field_of_view > 0:
                logger.info(f"[CAMERA FOV] Unity fieldOfView = {camera_field_of_view:.2f}° (vertical), "
                           f"calculated horizontal = {camera_horizontal_fov:.2f}°")
            
            # NEW: Log camera position and forward for debugging alignment
            camera_pos_x = vehicle_state_dict.get('cameraPosX', 0.0)
            camera_pos_y = vehicle_state_dict.get('cameraPosY', 0.0)
            camera_pos_z = vehicle_state_dict.get('cameraPosZ', 0.0)
            camera_forward_x = vehicle_state_dict.get('cameraForwardX', 0.0)
            camera_forward_y = vehicle_state_dict.get('cameraForwardY', 0.0)
            camera_forward_z = vehicle_state_dict.get('cameraForwardZ', 0.0)
            if camera_pos_x != 0.0 or camera_pos_y != 0.0 or camera_pos_z != 0.0:
                logger.info(f"[CAMERA POS] position=({camera_pos_x:.3f}, {camera_pos_y:.3f}, {camera_pos_z:.3f}), "
                           f"forward=({camera_forward_x:.3f}, {camera_forward_y:.3f}, {camera_forward_z:.3f})")
                logger.info(f"[CAMERA FOV] Config camera_fov = 110.0° - "
                           f"{'matches horizontal' if abs(camera_horizontal_fov - 110.0) < 1.0 else 'does NOT match horizontal'}")
        
        # CRITICAL: Log every frame to debug why recording shows 0.0
        if self.frame_count < 5:  # Log first 5 frames to debug
            logger.info(f"[CAMERA CALIB DEBUG] Frame {self.frame_count}: camera_8m_screen_y = {camera_8m_screen_y:.1f}, "
                       f"raw dict value = {vehicle_state_dict.get('camera8mScreenY')}, "
                       f"snake_case value = {vehicle_state_dict.get('camera_8m_screen_y')}")
        
        from data.native_body_motion import capture as capture_native_body_motion
        vehicle_state = VehicleState(
            timestamp=timestamp,
            position=np.array([position[0], vehicle_state_dict.get('position', {}).get('y', 0.0), position[1]]),
            rotation=rotation,  # Proper quaternion extraction
            velocity=np.array([0, 0, vehicle_state_dict.get('speed', 0.0)]),
            angular_velocity=np.array([
                float(vehicle_state_dict.get('angularVelocity', {}).get('x', 0.0)),
                float(vehicle_state_dict.get('angularVelocity', {}).get('y', 0.0)),
                float(vehicle_state_dict.get('angularVelocity', {}).get('z', 0.0)),
            ]),
            speed=vehicle_state_dict.get('speed', 0.0),
            steering_angle=vehicle_state_dict.get('steeringAngle', 0.0),
            steering_angle_actual=vehicle_state_dict.get(
                'steeringAngleActual', vehicle_state_dict.get('steering_angle_actual', 0.0)
            ),
            max_steer_angle_deg_at_speed=float(vehicle_state_dict.get('maxSteerAtSpeedDeg', float('nan')) or float('nan')),
            steering_input=vehicle_state_dict.get(
                'steeringInput', vehicle_state_dict.get('steering_input', 0.0)
            ),
            desired_steer_angle=vehicle_state_dict.get(
                'desiredSteerAngle', vehicle_state_dict.get('desired_steer_angle', 0.0)
            ),
            motor_torque=vehicle_state_dict.get('motorTorque', 0.0),
            brake_torque=vehicle_state_dict.get('brakeTorque', 0.0),
            brake_accel_applied_mps2=float(vehicle_state_dict.get('brakeAccelAppliedMps2', 0.0) or 0.0),
            throttle_effective=(float(vehicle_state_dict['throttleEffective']) if vehicle_state_dict.get('throttleEffective') is not None else float('nan')),
            speed_clamp_active=int(vehicle_state_dict.get('speedClampActive') or 0),
            road_heading_centered_tangent=int(vehicle_state_dict.get('roadHeadingCenteredTangent') or 0),
            path_curvature_horizontal_projection=int(vehicle_state_dict.get('pathCurvatureHorizontalProjection') or 0),
            gt_station_projection_traffic=int(vehicle_state_dict.get('gtStationProjectionTraffic') or 0),
            gt_station_projection_ego=int(vehicle_state_dict.get('gtStationProjectionEgo') or 0),
            gt_station_m=(float(vehicle_state_dict['gtStationM']) if vehicle_state_dict.get('gtStationM') is not None else float('nan')),
            traffic_vehicle_typed_visuals=int(vehicle_state_dict.get('trafficVehicleTypedVisuals') or 0),
            spawn_at_ride_height=int(vehicle_state_dict.get('spawnAtRideHeight') or 0),
            chassis_collision_impulse_max_ns=(float(vehicle_state_dict['chassisCollisionImpulseMaxNs']) if vehicle_state_dict.get('chassisCollisionImpulseMaxNs') is not None else float('nan')),
            ego_initial_speed_mps=float(vehicle_state_dict.get('egoInitialSpeedMps') or 0.0),
            course_delta_deg=(float(vehicle_state_dict['courseDeltaDeg']) if vehicle_state_dict.get('courseDeltaDeg') is not None else float('nan')),
            body_slip_deg=(float(vehicle_state_dict['bodySlipDeg']) if vehicle_state_dict.get('bodySlipDeg') is not None else float('nan')),
            speed_clamp_cut_mps=float(vehicle_state_dict.get('speedClampCutMps') or 0.0),
            tyre_substeps=int(vehicle_state_dict.get('tyreSubsteps') or 0),
            unity_time=vehicle_state_dict.get('unityTime', vehicle_state_dict.get('unity_time', 0.0)),
            physics_clock_json=vehicle_state_dict.get('physicsClockJson') or '',
            native_body_motion_json=capture_native_body_motion(vehicle_state_dict),
            command_trace_events_json=vehicle_state_dict.get('commandTraceEventsJson') or '',
            control_client_events_json=self._drain_control_trace_events(),
            unity_frame_count=vehicle_state_dict.get('unityFrameCount', vehicle_state_dict.get('unity_frame_count', 0)),
            unity_delta_time=vehicle_state_dict.get('unityDeltaTime', vehicle_state_dict.get('unity_delta_time', 0.0)),
            unity_smooth_delta_time=vehicle_state_dict.get('unitySmoothDeltaTime', vehicle_state_dict.get('unity_smooth_delta_time', 0.0)),
            unity_unscaled_delta_time=vehicle_state_dict.get('unityUnscaledDeltaTime', vehicle_state_dict.get('unity_unscaled_delta_time', 0.0)),
            unity_time_scale=vehicle_state_dict.get('unityTimeScale', vehicle_state_dict.get('unity_time_scale', 1.0)),
            sync_packet_mode=vehicle_state_dict.get('sync_packet_mode', PACKET_MODE_LATEST_PARALLEL),
            sync_packet_schema_version=int(vehicle_state_dict.get('sync_packet_schema_version', 0) or 0),
            sync_packet_id=int(vehicle_state_dict.get('sync_packet_id', -1) or -1),
            sync_packet_unity_frame_count=int(
                vehicle_state_dict.get('sync_packet_unity_frame_count', -1) or -1
            ),
            sync_packet_consume_policy=vehicle_state_dict.get('sync_packet_consume_policy', ''),
            sync_packet_complete=vehicle_state_dict.get('sync_packet_complete'),
            sync_packet_fallback_active=vehicle_state_dict.get('sync_packet_fallback_active'),
            sync_packet_fallback_reason_code=vehicle_state_dict.get(
                'sync_packet_fallback_reason_code', ''
            ),
            sync_packet_queue_depth=int(vehicle_state_dict.get('sync_packet_queue_depth', 0) or 0),
            sync_packet_drop_count=int(vehicle_state_dict.get('sync_packet_drop_count', 0) or 0),
            sync_packet_payload_queue_depth=int(
                vehicle_state_dict.get('sync_packet_payload_queue_depth', 0) or 0
            ),
            sync_packet_payload_drop_count=int(
                vehicle_state_dict.get('sync_packet_payload_drop_count', 0) or 0
            ),
            sync_packet_orphan_camera_count=int(
                vehicle_state_dict.get('sync_packet_orphan_camera_count', 0) or 0
            ),
            sync_packet_orphan_vehicle_count=int(
                vehicle_state_dict.get('sync_packet_orphan_vehicle_count', 0) or 0
            ),
            sync_packet_timeout_count=int(
                vehicle_state_dict.get('sync_packet_timeout_count', 0) or 0
            ),
            sync_packet_skipped_unity_frames=int(
                vehicle_state_dict.get('sync_packet_skipped_unity_frames', 0) or 0
            ),
            sync_packet_age_ms=float(
                vehicle_state_dict.get('sync_packet_age_ms', float("nan"))
            ),
            sync_packet_payload_oldest_age_ms=float(
                vehicle_state_dict.get('sync_packet_payload_oldest_age_ms', float("nan"))
            ),
            sync_packet_payload_bytes=int(
                vehicle_state_dict.get('sync_packet_payload_bytes', 0) or 0
            ),
            sync_packet_payload_fallback_reason_code=vehicle_state_dict.get(
                'sync_packet_payload_fallback_reason_code', ''
            ),
            sync_packet_payload_selected_age_ms=float(
                vehicle_state_dict.get('sync_packet_payload_selected_age_ms', float("nan"))
            ),
            sync_packet_payload_selected_fresh=vehicle_state_dict.get(
                'sync_packet_payload_selected_fresh'
            ),
            sync_packet_payload_warn_age_exceeded=vehicle_state_dict.get(
                'sync_packet_payload_warn_age_exceeded'
            ),
            sync_packet_payload_stale_drop_count=int(
                vehicle_state_dict.get('sync_packet_payload_stale_drop_count', 0) or 0
            ),
            sync_packet_payload_drained_count=int(
                vehicle_state_dict.get('sync_packet_payload_drained_count', 0) or 0
            ),
            sync_packet_payload_max_drained_age_ms=float(
                vehicle_state_dict.get('sync_packet_payload_max_drained_age_ms', float("nan"))
            ),
            sync_packet_payload_selection_source=vehicle_state_dict.get(
                'sync_packet_payload_selection_source', ''
            ),
            sync_packet_payload_selection_fallback_active=vehicle_state_dict.get(
                'sync_packet_payload_selection_fallback_active'
            ),
            sync_packet_payload_selection_fallback_reason_code=vehicle_state_dict.get(
                'sync_packet_payload_selection_fallback_reason_code', ''
            ),
            sync_packet_payload_server_queue_depth_after_select=int(
                vehicle_state_dict.get(
                    'sync_packet_payload_server_queue_depth_after_select', 0
                )
                or 0
            ),
            sync_packet_payload_server_oldest_age_ms_after_select=float(
                vehicle_state_dict.get(
                    'sync_packet_payload_server_oldest_age_ms_after_select',
                    float("nan"),
                )
            ),
            sync_packet_selection_result=vehicle_state_dict.get(
                'sync_packet_selection_result', ''
            ),
            sync_packet_join_source=vehicle_state_dict.get('sync_packet_join_source', ''),
            sync_packet_join_key_present=vehicle_state_dict.get('sync_packet_join_key_present'),
            sync_packet_join_failure_reason_code=vehicle_state_dict.get(
                'sync_packet_join_failure_reason_code', ''
            ),
            sync_packet_join_failure_side_code=vehicle_state_dict.get(
                'sync_packet_join_failure_side_code', ''
            ),
            sync_packet_selected_failure_contract_reason_code=vehicle_state_dict.get(
                'sync_packet_selected_failure_contract_reason_code', ''
            ),
            sync_packet_selected_failure_source_stage_code=vehicle_state_dict.get(
                'sync_packet_selected_failure_source_stage_code', ''
            ),
            sync_packet_source_key_present_camera=vehicle_state_dict.get(
                'sync_packet_source_key_present_camera'
            ),
            sync_packet_source_key_present_vehicle=vehicle_state_dict.get(
                'sync_packet_source_key_present_vehicle'
            ),
            sync_packet_selected_packet_key=vehicle_state_dict.get(
                'sync_packet_selected_packet_key', ''
            ),
            sync_packet_timeout_event_delta=int(
                vehicle_state_dict.get('sync_packet_timeout_event_delta', 0) or 0
            ),
            sync_packet_coherence_pass=vehicle_state_dict.get(
                'sync_packet_coherence_pass'
            ),
            sync_packet_coherence_reason_code=vehicle_state_dict.get(
                'sync_packet_coherence_reason_code', ''
            ),
            sync_packet_complete_but_incoherent=vehicle_state_dict.get(
                'sync_packet_complete_but_incoherent'
            ),
            sync_packet_front_vehicle_time_delta_budget_exceeded=vehicle_state_dict.get(
                'sync_packet_front_vehicle_time_delta_budget_exceeded'
            ),
            sync_packet_front_vehicle_frame_delta_budget_exceeded=vehicle_state_dict.get(
                'sync_packet_front_vehicle_frame_delta_budget_exceeded'
            ),
            sync_packet_join_wait_budget_exceeded=vehicle_state_dict.get(
                'sync_packet_join_wait_budget_exceeded'
            ),
            sync_packet_component_age_budget_exceeded=vehicle_state_dict.get(
                'sync_packet_component_age_budget_exceeded'
            ),
            sync_packet_source_context_queue_depth=int(
                vehicle_state_dict.get('sync_packet_source_context_queue_depth', 0) or 0
            ),
            sync_packet_source_context_dropped_stale_count=int(
                vehicle_state_dict.get(
                    'sync_packet_source_context_dropped_stale_count', 0
                )
                or 0
            ),
            sync_packet_source_context_missing_count=int(
                vehicle_state_dict.get('sync_packet_source_context_missing_count', 0) or 0
            ),
            sync_packet_source_context_frame_delta=float(
                vehicle_state_dict.get('sync_packet_source_context_frame_delta', float("nan"))
            ),
            sync_packet_source_context_time_delta_ms=float(
                vehicle_state_dict.get(
                    'sync_packet_source_context_time_delta_ms',
                    float("nan"),
                )
            ),
            sync_packet_source_bundle_close_reason=vehicle_state_dict.get(
                'sync_packet_source_bundle_close_reason', ''
            ),
            sync_packet_source_bundle_deadline_ms=float(
                vehicle_state_dict.get(
                    'sync_packet_source_bundle_deadline_ms',
                    float("nan"),
                )
            ),
            sync_packet_source_bundle_age_ms=float(
                vehicle_state_dict.get(
                    'sync_packet_source_bundle_age_ms',
                    float("nan"),
                )
            ),
            sync_packet_source_bundle_inflight_count=int(
                vehicle_state_dict.get(
                    'sync_packet_source_bundle_inflight_count', 0
                )
                or 0
            ),
            sync_packet_source_bundle_vehicle_state_built=vehicle_state_dict.get(
                'sync_packet_source_bundle_vehicle_state_built'
            ),
            sync_packet_source_bundle_vehicle_state_enqueued=vehicle_state_dict.get(
                'sync_packet_source_bundle_vehicle_state_enqueued'
            ),
            sync_packet_source_bundle_vehicle_state_sent=vehicle_state_dict.get(
                'sync_packet_source_bundle_vehicle_state_sent'
            ),
            sync_packet_source_bundle_camera_requested=vehicle_state_dict.get(
                'sync_packet_source_bundle_camera_requested'
            ),
            sync_packet_source_camera_request_attempted=vehicle_state_dict.get(
                'sync_packet_source_camera_request_attempted'
            ),
            sync_packet_source_camera_request_accepted=vehicle_state_dict.get(
                'sync_packet_source_camera_request_accepted'
            ),
            sync_packet_source_camera_request_rejected_reason=str(
                vehicle_state_dict.get(
                    'sync_packet_source_camera_request_rejected_reason', ''
                )
                or ''
            ),
            sync_packet_source_camera_request_skipped_reason=str(
                vehicle_state_dict.get(
                    'sync_packet_source_camera_request_skipped_reason', ''
                )
                or ''
            ),
            sync_packet_source_camera_request_disposition_code=str(
                vehicle_state_dict.get(
                    'sync_packet_source_camera_request_disposition_code', ''
                )
                or ''
            ),
            sync_packet_source_camera_request_attempt_age_ms=float(
                vehicle_state_dict.get(
                    'sync_packet_source_camera_request_attempt_age_ms',
                    float("nan"),
                )
            ),
            sync_packet_source_camera_request_accept_age_ms=float(
                vehicle_state_dict.get(
                    'sync_packet_source_camera_request_accept_age_ms',
                    float("nan"),
                )
            ),
            sync_packet_source_camera_request_queue_depth=int(
                vehicle_state_dict.get(
                    'sync_packet_source_camera_request_queue_depth', 0
                )
                or 0
            ),
            sync_packet_source_bundle_active_transport_eligible=vehicle_state_dict.get(
                'sync_packet_source_bundle_active_transport_eligible'
            ),
            sync_packet_source_bundle_debug_unbundled_capture=vehicle_state_dict.get(
                'sync_packet_source_bundle_debug_unbundled_capture'
            ),
            sync_packet_camera_capture_contract_reason=str(
                vehicle_state_dict.get(
                    'sync_packet_camera_capture_contract_reason', ''
                )
                or ''
            ),
            sync_packet_source_bundle_camera_sent=vehicle_state_dict.get(
                'sync_packet_source_bundle_camera_sent'
            ),
            sync_packet_source_bundle_aborted_before_vehicle_send=vehicle_state_dict.get(
                'sync_packet_source_bundle_aborted_before_vehicle_send'
            ),
            sync_packet_source_bundle_abort_reason=str(
                vehicle_state_dict.get(
                    'sync_packet_source_bundle_abort_reason', ''
                )
                or ''
            ),
            sync_packet_source_vehicle_send_blocked_by_camera_request=vehicle_state_dict.get(
                'sync_packet_source_vehicle_send_blocked_by_camera_request'
            ),
            sync_packet_source_bundle_superseded_before_send=vehicle_state_dict.get(
                'sync_packet_source_bundle_superseded_before_send'
            ),
            sync_packet_active_camera_excluded_event_delta=int(
                vehicle_state_dict.get(
                    'sync_packet_active_camera_excluded_event_delta', 0
                )
                or 0
            ),
            sync_packet_active_camera_excluded_reason_code=str(
                vehicle_state_dict.get(
                    'sync_packet_active_camera_excluded_reason_code', ''
                )
                or ''
            ),
            sync_packet_unbundled_camera_entered_active_path_event_delta=int(
                vehicle_state_dict.get(
                    'sync_packet_unbundled_camera_entered_active_path_event_delta',
                    0,
                )
                or 0
            ),
            sync_packet_join_wait_ms=float(
                vehicle_state_dict.get('sync_packet_join_wait_ms', float("nan"))
            ),
            sync_packet_key_match_count=int(
                vehicle_state_dict.get('sync_packet_key_match_count', 0) or 0
            ),
            sync_packet_unity_fallback_count=int(
                vehicle_state_dict.get('sync_packet_unity_fallback_count', 0) or 0
            ),
            sync_packet_superseded_camera_count=int(
                vehicle_state_dict.get('sync_packet_superseded_camera_count', 0) or 0
            ),
            sync_packet_superseded_vehicle_count=int(
                vehicle_state_dict.get('sync_packet_superseded_vehicle_count', 0) or 0
            ),
            sync_packet_packet_superseded_camera_count=int(
                vehicle_state_dict.get(
                    'sync_packet_packet_superseded_camera_count', 0
                )
                or 0
            ),
            sync_packet_packet_superseded_vehicle_count=int(
                vehicle_state_dict.get(
                    'sync_packet_packet_superseded_vehicle_count', 0
                )
                or 0
            ),
            sync_front_age_ms=float(
                vehicle_state_dict.get('sync_front_age_ms', float("nan"))
            ),
            sync_vehicle_age_ms=float(
                vehicle_state_dict.get('sync_vehicle_age_ms', float("nan"))
            ),
            sync_front_vehicle_frame_delta=float(
                vehicle_state_dict.get('sync_front_vehicle_frame_delta', float("nan"))
            ),
            sync_front_vehicle_time_delta_ms=float(
                vehicle_state_dict.get('sync_front_vehicle_time_delta_ms', float("nan"))
            ),
            sync_packet_missing_front=vehicle_state_dict.get('sync_packet_missing_front'),
            sync_packet_missing_vehicle=vehicle_state_dict.get('sync_packet_missing_vehicle'),
            ground_truth_left_lane_line_x=gt_left_lane_line_x,
            ground_truth_right_lane_line_x=gt_right_lane_line_x,
            ground_truth_lane_center_x=gt_lane_center_x,
            ground_truth_lane_center_x_lookahead=gt_lane_center_x_lookahead,
            ground_truth_lane_center_x_at_car=gt_lane_center_x_at_car,
            ground_truth_selected_lane_index=int(gt_selected_lane_index or 0),
            ground_truth_ego_lane_index=int(gt_ego_lane_index or 0),
            ground_truth_lane_count=int(vehicle_state_dict.get('groundTruthLaneCount') or 0),
            ground_truth_lane_width_m=float(vehicle_state_dict.get('groundTruthLaneWidthM') or 0.0),
            ground_truth_lane_change_permitted=int(bool(vehicle_state_dict.get('groundTruthLaneChangePermitted') or False)),
            ground_truth_lane_selection_source=gt_lane_selection_source,
            ground_truth_lane_selection_reason=gt_lane_selection_reason,
            ground_truth_lane_selection_matches_ego=bool(gt_lane_selection_matches_ego),
            ground_truth_ego_lane_center_x_at_car=float(gt_ego_lane_center_x_at_car or 0.0),
            ground_truth_selected_lane_center_offset_road_frame=gt_selected_lane_center_offset_road_frame,
            ground_truth_selected_lane_cross_track_road_frame_at_car=gt_selected_lane_cross_track_road_frame_at_car,
            ground_truth_ego_lane_center_offset_road_frame=float(
                gt_ego_lane_center_offset_road_frame or 0.0
            ),
            ground_truth_ego_lane_cross_track_road_frame_at_car=float(
                gt_ego_lane_cross_track_road_frame_at_car or 0.0
            ),
            ground_truth_path_curvature=gt_path_curvature,
            ground_truth_desired_heading=gt_desired_heading,
            camera_8m_screen_y=camera_8m_screen_y,  # NEW: Camera calibration data
            camera_lookahead_screen_y=camera_lookahead_screen_y,
            ground_truth_lookahead_distance=ground_truth_lookahead_distance,
            oracle_trajectory_world_xyz=np.asarray(
                vehicle_state_dict.get(
                    'oracleTrajectoryWorldXYZ',
                    vehicle_state_dict.get('oracle_trajectory_world_xyz', []),
                ),
                dtype=np.float32,
            ),
            oracle_trajectory_screen_xy=np.asarray(
                vehicle_state_dict.get(
                    'oracleTrajectoryScreenXY',
                    vehicle_state_dict.get('oracle_trajectory_screen_xy', []),
                ),
                dtype=np.float32,
            ),
            right_lane_fiducials_vehicle_true_xy=np.asarray(
                vehicle_state_dict.get(
                    'rightLaneFiducialsVehicleTrueXY',
                    vehicle_state_dict.get('right_lane_fiducials_vehicle_true_xy', []),
                ),
                dtype=np.float32,
            ),
            right_lane_fiducials_vehicle_monotonic_xy=np.asarray(
                vehicle_state_dict.get(
                    'rightLaneFiducialsVehicleMonotonicXY',
                    vehicle_state_dict.get('right_lane_fiducials_vehicle_monotonic_xy', []),
                ),
                dtype=np.float32,
            ),
            right_lane_fiducials_world_xyz=np.asarray(
                vehicle_state_dict.get(
                    'rightLaneFiducialsWorldXYZ',
                    vehicle_state_dict.get('right_lane_fiducials_world_xyz', []),
                ),
                dtype=np.float32,
            ),
            right_lane_fiducials_vehicle_xy=np.asarray(
                vehicle_state_dict.get(
                    'rightLaneFiducialsVehicleXY',
                    vehicle_state_dict.get(
                        'right_lane_fiducials_vehicle_xy',
                        vehicle_state_dict.get(
                            'rightLaneFiducialsVehicleTrueXY',
                            vehicle_state_dict.get('right_lane_fiducials_vehicle_true_xy', []),
                        ),
                    ),
                ),
                dtype=np.float32,
            ),
            right_lane_fiducials_screen_xy=np.asarray(
                vehicle_state_dict.get(
                    'rightLaneFiducialsScreenXY',
                    vehicle_state_dict.get('right_lane_fiducials_screen_xy', []),
                ),
                dtype=np.float32,
            ),
            right_lane_fiducials_point_count=int(
                vehicle_state_dict.get(
                    'rightLaneFiducialsPointCount',
                    vehicle_state_dict.get('right_lane_fiducials_point_count', 0),
                )
            ),
            right_lane_fiducials_horizon_meters=float(
                vehicle_state_dict.get(
                    'rightLaneFiducialsHorizonMeters',
                    vehicle_state_dict.get('right_lane_fiducials_horizon_meters', 0.0),
                )
            ),
            right_lane_fiducials_spacing_meters=float(
                vehicle_state_dict.get(
                    'rightLaneFiducialsSpacingMeters',
                    vehicle_state_dict.get('right_lane_fiducials_spacing_meters', 0.0),
                )
            ),
            right_lane_fiducials_enabled=bool(
                vehicle_state_dict.get(
                    'rightLaneFiducialsEnabled',
                    vehicle_state_dict.get('right_lane_fiducials_enabled', False),
                )
            ),
            camera_field_of_view=camera_field_of_view,  # NEW: Camera FOV data
            camera_horizontal_fov=camera_horizontal_fov,  # NEW: Camera horizontal FOV
            camera_pos_x=vehicle_state_dict.get('cameraPosX', 0.0),  # NEW: Camera position
            camera_pos_y=vehicle_state_dict.get('cameraPosY', 0.0),
            camera_pos_z=vehicle_state_dict.get('cameraPosZ', 0.0),
            camera_forward_x=vehicle_state_dict.get('cameraForwardX', 0.0),  # NEW: Camera forward
            camera_forward_y=vehicle_state_dict.get('cameraForwardY', 0.0),
            camera_forward_z=vehicle_state_dict.get('cameraForwardZ', 0.0),
            topdown_camera_pos_x=vehicle_state_dict.get(
                'topDownCameraPosX',
                vehicle_state_dict.get('topdown_camera_pos_x', 0.0),
            ),
            topdown_camera_pos_y=vehicle_state_dict.get(
                'topDownCameraPosY',
                vehicle_state_dict.get('topdown_camera_pos_y', 0.0),
            ),
            topdown_camera_pos_z=vehicle_state_dict.get(
                'topDownCameraPosZ',
                vehicle_state_dict.get('topdown_camera_pos_z', 0.0),
            ),
            topdown_camera_forward_x=vehicle_state_dict.get(
                'topDownCameraForwardX',
                vehicle_state_dict.get('topdown_camera_forward_x', 0.0),
            ),
            topdown_camera_forward_y=vehicle_state_dict.get(
                'topDownCameraForwardY',
                vehicle_state_dict.get('topdown_camera_forward_y', 0.0),
            ),
            topdown_camera_forward_z=vehicle_state_dict.get(
                'topDownCameraForwardZ',
                vehicle_state_dict.get('topdown_camera_forward_z', 0.0),
            ),
            topdown_camera_orthographic_size=vehicle_state_dict.get(
                'topDownCameraOrthographicSize',
                vehicle_state_dict.get('topdown_camera_orthographic_size', 0.0),
            ),
            topdown_camera_field_of_view=vehicle_state_dict.get(
                'topDownCameraFieldOfView',
                vehicle_state_dict.get('topdown_camera_field_of_view', 0.0),
            ),
            stream_front_unity_dt_ms=stream_front_unity_dt_ms,
            stream_topdown_unity_dt_ms=stream_topdown_unity_dt_ms,
            stream_topdown_front_dt_ms=stream_topdown_front_dt_ms,
            stream_topdown_front_frame_id_delta=stream_topdown_front_frame_id_delta,
            stream_front_frame_id_delta=stream_front_frame_id_delta,
            stream_topdown_frame_id_delta=stream_topdown_frame_id_delta,
            stream_front_latest_age_ms=front_latest_age_ms,
            stream_front_queue_depth=front_queue_depth,
            stream_front_drop_count=front_drop_count,
            stream_front_decode_in_flight=front_decode_in_flight,
            stream_topdown_latest_age_ms=topdown_latest_age_ms,
            stream_topdown_queue_depth=topdown_queue_depth,
            stream_topdown_drop_count=topdown_drop_count,
            stream_topdown_decode_in_flight=topdown_decode_in_flight,
            stream_front_last_realtime_s=front_last_realtime_s,
            stream_topdown_last_realtime_s=topdown_last_realtime_s,
            stream_front_timestamp_minus_realtime_ms=stream_front_timestamp_minus_realtime_ms,
            stream_topdown_timestamp_minus_realtime_ms=stream_topdown_timestamp_minus_realtime_ms,
            stream_front_source_timestamp=stream_front_source_timestamp,
            stream_topdown_source_timestamp=stream_topdown_source_timestamp,
            stream_front_timestamp_reused=stream_front_timestamp_reused,
            stream_topdown_timestamp_reused=stream_topdown_timestamp_reused,
            stream_front_timestamp_non_monotonic=stream_front_timestamp_non_monotonic,
            stream_topdown_timestamp_non_monotonic=stream_topdown_timestamp_non_monotonic,
            stream_front_negative_frame_delta=stream_front_negative_frame_delta,
            stream_topdown_negative_frame_delta=stream_topdown_negative_frame_delta,
            stream_front_frame_id_reused=stream_front_frame_id_reused,
            stream_topdown_frame_id_reused=stream_topdown_frame_id_reused,
            stream_front_clock_jump=stream_front_clock_jump,
            stream_topdown_clock_jump=stream_topdown_clock_jump,
            # NEW: Debug fields for diagnosing ground truth offset issues
            road_center_at_car_x=vehicle_state_dict.get('roadCenterAtCarX', 0.0),
            road_center_at_car_y=vehicle_state_dict.get('roadCenterAtCarY', 0.0),
            road_center_at_car_z=vehicle_state_dict.get('roadCenterAtCarZ', 0.0),
            road_center_at_lookahead_x=vehicle_state_dict.get('roadCenterAtLookaheadX', 0.0),
            road_center_at_lookahead_y=vehicle_state_dict.get('roadCenterAtLookaheadY', 0.0),
            road_center_at_lookahead_z=vehicle_state_dict.get('roadCenterAtLookaheadZ', 0.0),
            road_center_reference_t=vehicle_state_dict.get('roadCenterReferenceT', 0.0),
            road_frame_lateral_offset=vehicle_state_dict.get('roadFrameLateralOffset', 0.0),
            road_heading_deg=vehicle_state_dict.get('roadHeadingDeg', 0.0),
            car_heading_deg=vehicle_state_dict.get('carHeadingDeg', 0.0),
            heading_delta_deg=vehicle_state_dict.get('headingDeltaDeg', 0.0),
            road_frame_lane_center_offset=vehicle_state_dict.get('roadFrameLaneCenterOffset', 0.0),
            road_frame_lane_center_error=vehicle_state_dict.get('roadFrameLaneCenterError', 0.0),
            vehicle_frame_lookahead_offset=vehicle_state_dict.get('vehicleFrameLookaheadOffset', 0.0),
            gt_rotation_debug_valid=vehicle_state_dict.get(
                'gtRotationDebugValid',
                vehicle_state_dict.get('gt_rotation_debug_valid', False),
            ),
            gt_rotation_used_road_frame=vehicle_state_dict.get(
                'gtRotationUsedRoadFrame',
                vehicle_state_dict.get('gt_rotation_used_road_frame', False),
            ),
            gt_rotation_rejected_road_frame_hop=vehicle_state_dict.get(
                'gtRotationRejectedRoadFrameHop',
                vehicle_state_dict.get('gt_rotation_rejected_road_frame_hop', False),
            ),
            gt_rotation_reference_heading_deg=vehicle_state_dict.get(
                'gtRotationReferenceHeadingDeg',
                vehicle_state_dict.get('gt_rotation_reference_heading_deg', 0.0),
            ),
            gt_rotation_road_frame_heading_deg=vehicle_state_dict.get(
                'gtRotationRoadFrameHeadingDeg',
                vehicle_state_dict.get('gt_rotation_road_frame_heading_deg', 0.0),
            ),
            gt_rotation_input_heading_deg=vehicle_state_dict.get(
                'gtRotationInputHeadingDeg',
                vehicle_state_dict.get('gt_rotation_input_heading_deg', 0.0),
            ),
            gt_rotation_road_vs_ref_delta_deg=vehicle_state_dict.get(
                'gtRotationRoadVsRefDeltaDeg',
                vehicle_state_dict.get('gt_rotation_road_vs_ref_delta_deg', 0.0),
            ),
            gt_rotation_applied_delta_deg=vehicle_state_dict.get(
                'gtRotationAppliedDeltaDeg',
                vehicle_state_dict.get('gt_rotation_applied_delta_deg', 0.0),
            ),
            speed_limit=speed_limit,
            speed_limit_preview=vehicle_state_dict.get(
                'speedLimitPreview', vehicle_state_dict.get('speed_limit_preview', 0.0)
            ),
            speed_limit_preview_distance=vehicle_state_dict.get(
                'speedLimitPreviewDistance',
                vehicle_state_dict.get('speed_limit_preview_distance', 0.0),
            ),
            speed_limit_preview_min_distance=vehicle_state_dict.get(
                'speedLimitPreviewMinDistance',
                vehicle_state_dict.get('speed_limit_preview_min_distance', 0.0),
            ),
            speed_limit_preview_mid=vehicle_state_dict.get(
                'speedLimitPreviewMid',
                vehicle_state_dict.get('speed_limit_preview_mid', 0.0),
            ),
            speed_limit_preview_mid_distance=vehicle_state_dict.get(
                'speedLimitPreviewMidDistance',
                vehicle_state_dict.get('speed_limit_preview_mid_distance', 0.0),
            ),
            speed_limit_preview_mid_min_distance=vehicle_state_dict.get(
                'speedLimitPreviewMidMinDistance',
                vehicle_state_dict.get('speed_limit_preview_mid_min_distance', 0.0),
            ),
            speed_limit_preview_long=vehicle_state_dict.get(
                'speedLimitPreviewLong',
                vehicle_state_dict.get('speed_limit_preview_long', 0.0),
            ),
            speed_limit_preview_long_distance=vehicle_state_dict.get(
                'speedLimitPreviewLongDistance',
                vehicle_state_dict.get('speed_limit_preview_long_distance', 0.0),
            ),
            speed_limit_preview_long_min_distance=vehicle_state_dict.get(
                'speedLimitPreviewLongMinDistance',
                vehicle_state_dict.get('speed_limit_preview_long_min_distance', 0.0),
            ),
            pitch_rad=float(vehicle_state_dict.get(
                'pitchRad',
                vehicle_state_dict.get('pitch_rad', 0.0),
            )),
            roll_rad=float(vehicle_state_dict.get(
                'rollRad',
                vehicle_state_dict.get('roll_rad', 0.0),
            )),
            road_grade=float(vehicle_state_dict.get(
                'roadGrade',
                vehicle_state_dict.get('road_grade', 0.0),
            )),
            chassis_ground_min_clearance_m=vehicle_state_dict.get(
                'chassisGroundMinClearanceM',
                vehicle_state_dict.get('chassis_ground_min_clearance_m', float("nan")),
            ),
            chassis_ground_effective_min_clearance_m=vehicle_state_dict.get(
                'chassisGroundEffectiveMinClearanceM',
                vehicle_state_dict.get('chassis_ground_effective_min_clearance_m', float("nan")),
            ),
            chassis_ground_clearance_m=vehicle_state_dict.get(
                'chassisGroundClearanceM',
                vehicle_state_dict.get('chassis_ground_clearance_m', float("nan")),
            ),
            chassis_ground_penetration_m=vehicle_state_dict.get(
                'chassisGroundPenetrationM',
                vehicle_state_dict.get('chassis_ground_penetration_m', float("nan")),
            ),
            chassis_ground_contact=bool(
                vehicle_state_dict.get(
                    'chassisGroundContact',
                    vehicle_state_dict.get('chassis_ground_contact', False),
                )
            ),
            wheel_grounded_count=int(
                vehicle_state_dict.get(
                    'wheelGroundedCount',
                    vehicle_state_dict.get('wheel_grounded_count', 0),
                )
                or 0
            ),
            wheel_colliders_ready=bool(
                vehicle_state_dict.get(
                    'wheelCollidersReady',
                    vehicle_state_dict.get('wheel_colliders_ready', False),
                )
            ),
            force_fallback_active=bool(
                vehicle_state_dict.get(
                    'forceFallbackActive',
                    vehicle_state_dict.get('force_fallback_active', False),
                )
            ),
            # Per-wheel diagnostics (Step 3D)
            wheel_sideways_slip=np.array(
                vehicle_state_dict.get('wheelSidewaysSlip', [0.0, 0.0, 0.0, 0.0]),
                dtype=np.float32,
            ),
            wheel_forward_slip=np.array(
                vehicle_state_dict.get('wheelForwardSlip', [0.0, 0.0, 0.0, 0.0]),
                dtype=np.float32,
            ),
            wheel_contact_force=np.array(
                vehicle_state_dict.get('wheelContactForce', [0.0, 0.0, 0.0, 0.0]),
                dtype=np.float32,
            ),
            gt_lane_desired_speed_schema=int(vehicle_state_dict.get('gtLaneDesiredSpeedSchema', 0) or 0),
            gt_lane_leader_desired_speed_mps=_pad_lane_table(vehicle_state_dict.get('gtLaneLeaderDesiredSpeedMps')),
            gt_lane_follower_desired_speed_mps=_pad_lane_table(vehicle_state_dict.get('gtLaneFollowerDesiredSpeedMps')),
            gt_lane_leader_gap_m=_pad_lane_table(vehicle_state_dict.get('gtLaneLeaderGapM')),            # Phase 4 (2026-11-14): the GT per-lane traffic table
            gt_lane_leader_speed_mps=_pad_lane_table(vehicle_state_dict.get('gtLaneLeaderSpeedMps')),
            gt_lane_follower_gap_m=_pad_lane_table(vehicle_state_dict.get('gtLaneFollowerGapM')),
            gt_lane_follower_speed_mps=_pad_lane_table(vehicle_state_dict.get('gtLaneFollowerSpeedMps')),
            ego_applied_indication_json=str(vehicle_state_dict.get('egoAppliedIndicationJson', '') or ''),
            response_departure_experiment_json=str(vehicle_state_dict.get('responseDepartureExperimentJson', '') or ''),
            response_qualification_json=str(vehicle_state_dict.get('responseQualificationJson', '') or ''),
            response_operating_support_json=str(vehicle_state_dict.get('responseOperatingSupportJson', '') or ''),
            traffic_driver_response_observation_json=str(vehicle_state_dict.get('trafficDriverResponseObservationJson', '') or ''),
            traffic_driver_response_audit_json=str(vehicle_state_dict.get('trafficDriverResponseAuditJson', '') or ''),
            traffic_actor_reaction=actor_array(vehicle_state_dict.get('trafficActorReaction')),   # T-TRAFFIC-REACTIVE-ACTORS (2026-11-15): per traffic actor
            traffic_actor_speed_mps=actor_array(vehicle_state_dict.get('trafficActorSpeedMps')),
            traffic_actor_desired_speed_mps=actor_array(vehicle_state_dict.get('trafficActorDesiredSpeedMps')),
            traffic_actor_idm_accel_mps2=actor_array(vehicle_state_dict.get('trafficActorIdmAccelMps2')),
            traffic_actor_leader_gap_m=actor_array(vehicle_state_dict.get('trafficActorLeaderGapM')),
            traffic_actor_leader_kind=actor_array(vehicle_state_dict.get('trafficActorLeaderKind')),
            traffic_actor_station_m=actor_array(vehicle_state_dict.get('trafficActorStationM')),
            wheel_rpm=np.array(
                vehicle_state_dict.get('wheelRpm', [0.0, 0.0, 0.0, 0.0]),
                dtype=np.float32,
            ),
            wheel_sprung_mass=np.array(
                vehicle_state_dict.get('wheelSprungMass', [0.0, 0.0, 0.0, 0.0]),
                dtype=np.float32,
            ),
            wheel_contact_normal_y=np.array(
                vehicle_state_dict.get('wheelContactNormalY', [0.0, 0.0, 0.0, 0.0]),
                dtype=np.float32,
            ),
            wheel_steer_angle_actual=float(
                vehicle_state_dict.get('wheelSteerAngleActual', 0.0)
            ),
            # ACC / forward radar (Step 5 — injected by _pf_run_acc_sensor above)
            radar_fwd_detected=float(vehicle_state_dict.get('radar_fwd_detected', 0.0)),
            radar_fwd_distance_m=float(vehicle_state_dict.get('radar_fwd_distance_m', 0.0)),
            radar_fwd_range_rate_mps=float(vehicle_state_dict.get('radar_fwd_range_rate_mps', 0.0)),
            radar_fwd_snr=float(vehicle_state_dict.get('radar_fwd_snr', 0.0)),
            radar_fwd_candidate_present=float(
                vehicle_state_dict.get('radar_fwd_candidate_present', 0.0)
            ),
            radar_fwd_reject_reason=str(
                vehicle_state_dict.get('radar_fwd_reject_reason', 'no_candidate') or 'no_candidate'
            ),
            radar_fwd_target_azimuth_deg=float(
                vehicle_state_dict.get('radar_fwd_target_azimuth_deg', 0.0)
            ),
            radar_fwd_target_heading_delta_deg=float(
                vehicle_state_dict.get('radar_fwd_target_heading_delta_deg', 0.0)
            ),
            radar_fwd_target_same_lane_confidence=float(
                vehicle_state_dict.get('radar_fwd_target_same_lane_confidence', -1.0)
            ),
            radar_fwd_target_lane_offset_m=float(
                vehicle_state_dict.get('radar_fwd_target_lane_offset_m', 0.0)
            ),
            radar_fwd_target_arc_distance_m=float(
                vehicle_state_dict.get('radar_fwd_target_arc_distance_m', 0.0)
            ),
            radar_fwd_target_speed_mps=float(vehicle_state_dict.get('radar_fwd_target_speed_mps', float('nan')) if vehicle_state_dict.get('radar_fwd_target_speed_mps') is not None else float('nan')),
            radar_fwd_association_eligible=float(
                vehicle_state_dict.get('radar_fwd_association_eligible', 0.0)
            ),
            radar_fwd_track_active=float(
                vehicle_state_dict.get('radar_fwd_track_active', 0.0)
            ),
            radar_fwd_track_source=str(
                vehicle_state_dict.get('radar_fwd_track_source', 'none') or 'none'
            ),
            radar_fwd_track_age_ms=float(
                vehicle_state_dict.get('radar_fwd_track_age_ms', 0.0)
            ),
            radar_fwd_track_confidence=float(
                vehicle_state_dict.get('radar_fwd_track_confidence', 0.0)
            ),
            radar_fwd_track_hold_reason=str(
                vehicle_state_dict.get('radar_fwd_track_hold_reason', 'none') or 'none'
            ),
            radar_fwd_track_drop_reason=str(
                vehicle_state_dict.get('radar_fwd_track_drop_reason', 'none') or 'none'
            ),
            lead_collision_detected=bool(
                vehicle_state_dict.get('lead_collision_detected', False)
            ),
            lead_collision_override_active=bool(
                vehicle_state_dict.get('lead_collision_override_active', False)
            ),
            acc_active=float(vehicle_state_dict.get('acc_active', 0.0)),
            acc_target_gap_m=float(vehicle_state_dict.get('acc_target_gap_m', 0.0)),
            acc_gap_error_m=float(vehicle_state_dict.get('acc_gap_error_m', 0.0)),
            acc_ttc_s=float(vehicle_state_dict.get('acc_ttc_s', 999.0)),
            acc_state_code=str(vehicle_state_dict.get('acc_state_code', '') or ''),
            acc_target_speed_mps=float(vehicle_state_dict.get('acc_target_speed_mps', 0.0) or 0.0),
            acc_request_estop=bool(vehicle_state_dict.get('acc_request_estop', False)),
            acc_safety_mode_code=str(vehicle_state_dict.get('acc_safety_mode_code', 'none') or 'none'),
            acc_idm_dynamic_gap_m=float(vehicle_state_dict.get('acc_idm_dynamic_gap_m', 0.0)),
            acc_idm_equilibrium_gap_m=float(vehicle_state_dict.get('acc_idm_equilibrium_gap_m', 0.0)),
            acc_idm_accel_mps2=float(vehicle_state_dict.get('acc_idm_accel_mps2', 0.0)),
            acc_lead_speed_estimate_mps=float(vehicle_state_dict.get('acc_lead_speed_estimate_mps', 0.0)),
            acc_closure_reserve_mps=float(vehicle_state_dict.get('acc_closure_reserve_mps', 0.0)),
            acc_convergence_mode=str(vehicle_state_dict.get('acc_convergence_mode', 'unavailable') or 'unavailable'),
            acc_detection_stable_frames=float(vehicle_state_dict.get('acc_detection_stable_frames', 0.0)),
            acc_recent_detection_loss=bool(vehicle_state_dict.get('acc_recent_detection_loss', False)),
            acc_detection_loss_event_delta=float(vehicle_state_dict.get('acc_detection_loss_event_delta', 0.0)),
            acc_no_detect_run_length=float(vehicle_state_dict.get('acc_no_detect_run_length', 0.0)),
        )
        
        def _latency_float(key: str) -> float:
            if not isinstance(latency_ctx, dict):
                return float("nan")
            value = latency_ctx.get(key)
            if value is None:
                return float("nan")
            try:
                return float(value)
            except (TypeError, ValueError):
                return float("nan")

        e2e_latency_mode = ""
        if isinstance(latency_ctx, dict):
            mode_value = latency_ctx.get("e2e_latency_mode")
            if isinstance(mode_value, str):
                e2e_latency_mode = mode_value

        # Create control command with metadata
        control_cmd = ControlCommand(
            timestamp=timestamp,
            steering=control_command['steering'],
            throttle=control_command['throttle'],
            brake=control_command['brake'],
            steering_before_limits=control_command.get('steering_before_limits'),
            throttle_before_limits=control_command.get('throttle_before_limits'),
            brake_before_limits=control_command.get('brake_before_limits'),
            accel_feedforward=control_command.get('accel_feedforward'),
            brake_feedforward=control_command.get('brake_feedforward'),
            longitudinal_accel_capped=bool(control_command.get('longitudinal_accel_capped', False)),
            longitudinal_jerk_capped=bool(control_command.get('longitudinal_jerk_capped', False)),
            longitudinal_limiter_transition_active=bool(
                control_command.get('longitudinal_limiter_transition_active', False)
            ),
            longitudinal_limiter_state_code=control_command.get('longitudinal_limiter_state_code'),
            longitudinal_accel_cmd_raw=control_command.get('longitudinal_accel_cmd_raw'),
            longitudinal_accel_tracking_measured_mps2=control_command.get('longitudinal_accel_tracking_measured_mps2'),
            longitudinal_speed_loop_accel_mps2=control_command.get('longitudinal_speed_loop_accel_mps2'),
            profile_posted_limit_mps=control_command.get('profile_posted_limit_mps'),
            longitudinal_accel_cmd_smoothed=control_command.get(
                'longitudinal_accel_cmd_smoothed'
            ),
            longitudinal_acc_idm_floor_active=control_command.get(
                'longitudinal_acc_idm_floor_active'
            ),
            longitudinal_acc_idm_floor_candidate_mps2=control_command.get(
                'longitudinal_acc_idm_floor_candidate_mps2'
            ),
            pid_integral=control_command.get('pid_integral'),
            pid_derivative=control_command.get('pid_derivative'),
            pid_error=control_command.get('total_error'),  # Total error before PID
            lateral_error=control_command.get('lateral_error'),
            heading_error=control_command.get('heading_error'),
            total_error=control_command.get('total_error'),
            total_error_scaled=control_command.get('total_error_scaled'),
            path_curvature_input=control_command.get('path_curvature_input'),
            path_curvature_source_used=control_command.get('path_curvature_source_used'),
            path_curvature_primary_abs=control_command.get('path_curvature_primary_abs'),
            path_curvature_lane_abs=control_command.get('path_curvature_lane_abs'),
            feedforward_steering=control_command.get('feedforward_steering'),
            feedback_steering=control_command.get('feedback_steering'),
            straight_sign_flip_override_active=control_command.get(
                'straight_sign_flip_override_active'
            ),
            straight_sign_flip_triggered=control_command.get(
                'straight_sign_flip_triggered'
            ),
            straight_sign_flip_trigger_error=control_command.get(
                'straight_sign_flip_trigger_error'
            ),
            straight_sign_flip_frames_remaining=control_command.get(
                'straight_sign_flip_frames_remaining'
            ),
            is_straight=control_command.get('is_straight'),
            is_control_straight_proxy=control_command.get('is_control_straight_proxy'),
            curve_upcoming=control_command.get('curve_upcoming'),
            curve_at_car=control_command.get('curve_at_car'),
            curve_at_car_distance_remaining_m=control_command.get(
                'curve_at_car_distance_remaining_m'
            ),
            curve_phase_source=control_command.get('curve_phase_source'),
            curve_phase_use_preview_curvature=control_command.get(
                'curve_phase_use_preview_curvature'
            ),
            curve_phase_preview_curvature_abs=control_command.get(
                'curve_phase_preview_curvature_abs'
            ),
            regime_preview_curvature_abs=control_command.get('regime_preview_curvature_abs'),
            regime_preview_distance_m=control_command.get('regime_preview_distance_m'),
            curve_phase_preview_curvature_valid=control_command.get(
                'curve_phase_preview_curvature_valid'
            ),
            curve_phase_preview_upcoming=control_command.get(
                'curve_phase_preview_upcoming'
            ),
            curve_phase_preview_enter_threshold=control_command.get(
                'curve_phase_preview_enter_threshold'
            ),
            curve_phase_preview_exit_threshold=control_command.get(
                'curve_phase_preview_exit_threshold'
            ),
            curve_scheduler_mode=control_command.get('curve_scheduler_mode'),
            curve_phase=control_command.get('curve_phase'),
            curve_phase_raw=control_command.get('curve_phase_raw'),
            curve_phase_state=control_command.get('curve_phase_state'),
            curve_phase_rearm_event=control_command.get('curve_phase_rearm_event'),
            curve_phase_entry_frames=control_command.get('curve_phase_entry_frames'),
            curve_phase_rearm_hold_frames=control_command.get(
                'curve_phase_rearm_hold_frames'
            ),
            curve_phase_term_preview=control_command.get('curve_phase_term_preview'),
            curve_phase_term_path=control_command.get('curve_phase_term_path'),
            curve_phase_term_rise=control_command.get('curve_phase_term_rise'),
            curve_phase_term_time=control_command.get('curve_phase_term_time'),
            curve_phase_curvature_rise_abs=control_command.get(
                'curve_phase_curvature_rise_abs'
            ),
            curve_preview_far_upcoming=control_command.get('curve_preview_far_upcoming'),
            curve_preview_far_phase=control_command.get('curve_preview_far_phase'),
            curve_local_phase=control_command.get('curve_local_phase'),
            curve_local_phase_raw=control_command.get('curve_local_phase_raw'),
            curve_local_state=control_command.get('curve_local_state'),
            curve_local_phase_source=control_command.get('curve_local_phase_source'),
            curve_local_entry_driver=control_command.get('curve_local_entry_driver'),
            curve_local_entry_severity=control_command.get('curve_local_entry_severity'),
            curve_local_entry_on_effective=control_command.get('curve_local_entry_on_effective'),
            curve_local_phase_distance_start_effective_m=control_command.get(
                'curve_local_phase_distance_start_effective_m'
            ),
            curve_local_phase_time_start_effective_s=control_command.get(
                'curve_local_phase_time_start_effective_s'
            ),
            curve_local_arm_ready=control_command.get('curve_local_arm_ready'),
            curve_local_time_ready=control_command.get('curve_local_time_ready'),
            curve_local_in_curve_now=control_command.get('curve_local_in_curve_now'),
            curve_local_commit_ready=control_command.get('curve_local_commit_ready'),
            curve_local_commit_driver=control_command.get('curve_local_commit_driver'),
            curve_local_arm_phase_raw=control_command.get('curve_local_arm_phase_raw'),
            curve_local_sustain_phase_raw=control_command.get(
                'curve_local_sustain_phase_raw'
            ),
            curve_local_path_sustain_active=control_command.get(
                'curve_local_path_sustain_active'
            ),
            curve_local_distance_ready=control_command.get('curve_local_distance_ready'),
            curve_local_distance_horizon_m=control_command.get(
                'curve_local_distance_horizon_m'
            ),
            curve_local_time_horizon_s=control_command.get('curve_local_time_horizon_s'),
            curve_local_reentry_ready=control_command.get('curve_local_reentry_ready'),
            curve_activation_blocker_mode=control_command.get('curve_activation_blocker_mode'),
            curve_local_arm_phase_deficit=control_command.get('curve_local_arm_phase_deficit'),
            curve_local_arm_effect_score=control_command.get('curve_local_arm_effect_score'),
            curve_local_arm_effect_heading_term=control_command.get(
                'curve_local_arm_effect_heading_term'
            ),
            curve_local_arm_effect_lateral_shift_term=control_command.get(
                'curve_local_arm_effect_lateral_shift_term'
            ),
            curve_local_arm_effect_time_support_term=control_command.get(
                'curve_local_arm_effect_time_support_term'
            ),
            curve_local_dynamic_sustain_effect_score=control_command.get(
                'curve_local_dynamic_sustain_effect_score'
            ),
            curve_preactivation_authority_weight=control_command.get(
                'curve_preactivation_authority_weight'
            ),
            curve_preactivation_authority_active=control_command.get(
                'curve_preactivation_authority_active'
            ),
            curve_preactivation_blocker_mode=control_command.get(
                'curve_preactivation_blocker_mode'
            ),
            curve_preactivation_preview_weight=control_command.get(
                'curve_preactivation_preview_weight'
            ),
            curve_preactivation_speed_weight=control_command.get(
                'curve_preactivation_speed_weight'
            ),
            curve_preactivation_curvature_weight=control_command.get(
                'curve_preactivation_curvature_weight'
            ),
            curve_preactivation_distance_weight=control_command.get(
                'curve_preactivation_distance_weight'
            ),
            curve_preactivation_kappa_floor=control_command.get(
                'curve_preactivation_kappa_floor'
            ),
            curve_preactivation_lookahead_target=control_command.get(
                'curve_preactivation_lookahead_target'
            ),
            curve_preactivation_speed_cap_target=control_command.get(
                'curve_preactivation_speed_cap_target'
            ),
            curve_local_rearm_cooldown_active=control_command.get(
                'curve_local_rearm_cooldown_active'
            ),
            curve_local_force_straight_active=control_command.get(
                'curve_local_force_straight_active'
            ),
            curve_local_commit_streak_frames=control_command.get(
                'curve_local_commit_streak_frames'
            ),
            curve_intent=control_command.get('curve_intent'),
            curve_intent_raw=control_command.get('curve_intent_raw'),
            curve_intent_state=control_command.get('curve_intent_state'),
            curve_intent_term_preview=control_command.get('curve_intent_term_preview'),
            curve_intent_term_path=control_command.get('curve_intent_term_path'),
            curve_intent_term_rise=control_command.get('curve_intent_term_rise'),
            curve_intent_confidence=control_command.get('curve_intent_confidence'),
            curve_intent_watchdog_triggered=control_command.get(
                'curve_intent_watchdog_triggered'
            ),
            curve_intent_speed_guardrail_active=control_command.get(
                'curve_intent_speed_guardrail_active'
            ),
            curve_intent_speed_guardrail_cap_mps=control_command.get(
                'curve_intent_speed_guardrail_cap_mps'
            ),
            curve_intent_speed_guardrail_confidence=control_command.get(
                'curve_intent_speed_guardrail_confidence'
            ),
            curve_anticipation_score=control_command.get(
                'curve_anticipation_score'
            ),
            curve_anticipation_score_raw=control_command.get(
                'curve_anticipation_score_raw'
            ),
            curve_anticipation_active=control_command.get(
                'curve_anticipation_active'
            ),
            curve_anticipation_source=control_command.get(
                'curve_anticipation_source'
            ),
            curve_anticipation_term_curvature=control_command.get(
                'curve_anticipation_term_curvature'
            ),
            curve_anticipation_term_heading=control_command.get(
                'curve_anticipation_term_heading'
            ),
            curve_anticipation_term_far_rise=control_command.get(
                'curve_anticipation_term_far_rise'
            ),
            curve_anticipation_distance_weight=control_command.get(
                'curve_anticipation_distance_weight'
            ),
            reference_lookahead_target=control_command.get(
                'reference_lookahead_target'
            ),
            reference_lookahead_target_pre_entry_guard=control_command.get(
                'reference_lookahead_target_pre_entry_guard'
            ),
            reference_lookahead_after_slew=control_command.get(
                'reference_lookahead_after_slew'
            ),
            reference_lookahead_active=control_command.get(
                'reference_lookahead_active'
            ),
            reference_lookahead_owner_nominal_target=control_command.get(
                'reference_lookahead_owner_nominal_target'
            ),
            reference_lookahead_owner_commit_band_target=control_command.get(
                'reference_lookahead_owner_commit_band_target'
            ),
            reference_lookahead_owner_entry_progress=control_command.get(
                'reference_lookahead_owner_entry_progress'
            ),
            reference_lookahead_owner_commit_distance_progress=control_command.get(
                'reference_lookahead_owner_commit_distance_progress'
            ),
            reference_lookahead_owner_commit_phase_progress=control_command.get(
                'reference_lookahead_owner_commit_phase_progress'
            ),
            reference_lookahead_owner_commit_progress=control_command.get(
                'reference_lookahead_owner_commit_progress'
            ),
            reference_lookahead_owner_commit_distance_start_effective_m=control_command.get(
                'reference_lookahead_owner_commit_distance_start_effective_m'
            ),
            reference_lookahead_owner_commit_band_clamp_active=control_command.get(
                'reference_lookahead_owner_commit_band_clamp_active'
            ),
            reference_lookahead_owner_commit_band_clamp_delta_m=control_command.get(
                'reference_lookahead_owner_commit_band_clamp_delta_m'
            ),
            reference_lookahead_local_gate_weight=control_command.get(
                'reference_lookahead_local_gate_weight'
            ),
            reference_lookahead_owner_mode=control_command.get(
                'reference_lookahead_owner_mode'
            ),
            reference_lookahead_entry_weight_source=control_command.get(
                'reference_lookahead_entry_weight_source'
            ),
            reference_lookahead_fallback_active=control_command.get(
                'reference_lookahead_fallback_active'
            ),
            reference_lookahead_entry_shorten_guard_active=control_command.get(
                'reference_lookahead_entry_shorten_guard_active'
            ),
            reference_lookahead_entry_shorten_guard_delta_m=control_command.get(
                'reference_lookahead_entry_shorten_guard_delta_m'
            ),
            local_curve_reference_mode=control_command.get(
                'local_curve_reference_mode'
            ),
            local_curve_reference_requested_mode=control_command.get(
                'local_curve_reference_requested_mode'
            ),
            local_curve_reference_active=control_command.get(
                'local_curve_reference_active'
            ),
            local_curve_reference_shadow_only=control_command.get(
                'local_curve_reference_shadow_only'
            ),
            local_curve_reference_shadow_promotion_active=control_command.get(
                'local_curve_reference_shadow_promotion_active'
            ),
            local_curve_reference_shadow_promotion_weight=control_command.get(
                'local_curve_reference_shadow_promotion_weight'
            ),
            local_curve_reference_shadow_promotion_blend_floor=control_command.get(
                'local_curve_reference_shadow_promotion_blend_floor'
            ),
            local_curve_reference_shadow_promotion_reason=control_command.get(
                'local_curve_reference_shadow_promotion_reason'
            ),
            local_curve_reference_guarded_bounded_active=control_command.get(
                'local_curve_reference_guarded_bounded_active'
            ),
            local_curve_reference_guarded_bounded_reason=control_command.get(
                'local_curve_reference_guarded_bounded_reason'
            ),
            local_curve_reference_guarded_bounded_dwell_frames=control_command.get(
                'local_curve_reference_guarded_bounded_dwell_frames'
            ),
            local_curve_reference_guarded_bounded_trigger_raw_delta_m=control_command.get(
                'local_curve_reference_guarded_bounded_trigger_raw_delta_m'
            ),
            local_curve_reference_guarded_bounded_exit_raw_delta_m=control_command.get(
                'local_curve_reference_guarded_bounded_exit_raw_delta_m'
            ),
            local_curve_reference_guarded_bounded_trigger_weight=control_command.get(
                'local_curve_reference_guarded_bounded_trigger_weight'
            ),
            local_curve_reference_guarded_bounded_blend_floor=control_command.get(
                'local_curve_reference_guarded_bounded_blend_floor'
            ),
            reference_distractor_guard_active=control_command.get(
                'reference_distractor_guard_active'
            ),
            reference_distractor_guard_reason=control_command.get(
                'reference_distractor_guard_reason'
            ),
            reference_distractor_guard_dwell_frames=control_command.get(
                'reference_distractor_guard_dwell_frames'
            ),
            reference_distractor_guard_trigger_center_error_m=control_command.get(
                'reference_distractor_guard_trigger_center_error_m'
            ),
            reference_distractor_guard_exit_center_error_m=control_command.get(
                'reference_distractor_guard_exit_center_error_m'
            ),
            reference_distractor_guard_center_error_m=control_command.get(
                'reference_distractor_guard_center_error_m'
            ),
            reference_distractor_guard_width_error_m=control_command.get(
                'reference_distractor_guard_width_error_m'
            ),
            reference_distractor_guard_trigger_weight=control_command.get(
                'reference_distractor_guard_trigger_weight'
            ),
            reference_distractor_guard_blend_weight=control_command.get(
                'reference_distractor_guard_blend_weight'
            ),
            reference_distractor_guard_expected_center_x_m=control_command.get(
                'reference_distractor_guard_expected_center_x_m'
            ),
            reference_distractor_guard_expected_heading_rad=control_command.get(
                'reference_distractor_guard_expected_heading_rad'
            ),
            reference_distractor_input_guard_active=control_command.get(
                'reference_distractor_input_guard_active'
            ),
            reference_distractor_input_guard_reason=control_command.get(
                'reference_distractor_input_guard_reason'
            ),
            reference_distractor_input_guard_dwell_frames=control_command.get(
                'reference_distractor_input_guard_dwell_frames'
            ),
            reference_distractor_input_guard_trigger_center_error_m=control_command.get(
                'reference_distractor_input_guard_trigger_center_error_m'
            ),
            reference_distractor_input_guard_exit_center_error_m=control_command.get(
                'reference_distractor_input_guard_exit_center_error_m'
            ),
            reference_distractor_input_guard_center_error_m=control_command.get(
                'reference_distractor_input_guard_center_error_m'
            ),
            reference_distractor_input_guard_width_error_m=control_command.get(
                'reference_distractor_input_guard_width_error_m'
            ),
            reference_distractor_input_guard_trigger_weight=control_command.get(
                'reference_distractor_input_guard_trigger_weight'
            ),
            reference_distractor_input_guard_expected_center_x_m=control_command.get(
                'reference_distractor_input_guard_expected_center_x_m'
            ),
            reference_distractor_input_guard_synthetic_left_lane_x_m=control_command.get(
                'reference_distractor_input_guard_synthetic_left_lane_x_m'
            ),
            reference_distractor_input_guard_synthetic_right_lane_x_m=control_command.get(
                'reference_distractor_input_guard_synthetic_right_lane_x_m'
            ),
            reference_distractor_input_guard_synthetic_lane_width_m=control_command.get(
                'reference_distractor_input_guard_synthetic_lane_width_m'
            ),
            reference_distractor_input_guard_suppressed_lane_coeffs=control_command.get(
                'reference_distractor_input_guard_suppressed_lane_coeffs'
            ),
            reference_distractor_input_guard_center_history_seeded=control_command.get(
                'reference_distractor_input_guard_center_history_seeded'
            ),
            local_curve_reference_valid=control_command.get(
                'local_curve_reference_valid'
            ),
            local_curve_reference_source=control_command.get(
                'local_curve_reference_source'
            ),
            local_curve_reference_fallback_active=control_command.get(
                'local_curve_reference_fallback_active'
            ),
            local_curve_reference_fallback_reason=control_command.get(
                'local_curve_reference_fallback_reason'
            ),
            local_curve_reference_blend_weight=control_command.get(
                'local_curve_reference_blend_weight'
            ),
            local_curve_reference_progress_weight=control_command.get(
                'local_curve_reference_progress_weight'
            ),
            local_curve_reference_arc_curvature_abs=control_command.get(
                'local_curve_reference_arc_curvature_abs'
            ),
            local_curve_reference_target_x=control_command.get(
                'local_curve_reference_target_x'
            ),
            local_curve_reference_target_y=control_command.get(
                'local_curve_reference_target_y'
            ),
            local_curve_reference_target_heading=control_command.get(
                'local_curve_reference_target_heading'
            ),
            local_curve_reference_target_distance_m=control_command.get(
                'local_curve_reference_target_distance_m'
            ),
            local_curve_reference_vs_planner_delta_m=control_command.get(
                'local_curve_reference_vs_planner_delta_m'
            ),
            local_curve_reference_raw_delta_m=control_command.get(
                'local_curve_reference_raw_delta_m'
            ),
            local_curve_reference_capped_delta_m=control_command.get(
                'local_curve_reference_capped_delta_m'
            ),
            local_curve_reference_cap_active=control_command.get(
                'local_curve_reference_cap_active'
            ),
            local_curve_reference_curve_direction_sign=control_command.get(
                'local_curve_reference_curve_direction_sign'
            ),
            local_curve_reference_curve_progress_ratio=control_command.get(
                'local_curve_reference_curve_progress_ratio'
            ),
            local_curve_reference_distance_to_curve_start_m=control_command.get(
                'local_curve_reference_distance_to_curve_start_m'
            ),
            pp_curve_local_floor_active=control_command.get(
                'pp_curve_local_floor_active'
            ),
            pp_curve_local_floor_m=control_command.get('pp_curve_local_floor_m'),
            pp_curve_local_lookahead_pre_floor=control_command.get(
                'pp_curve_local_lookahead_pre_floor'
            ),
            pp_curve_local_lookahead_post_floor=control_command.get(
                'pp_curve_local_lookahead_post_floor'
            ),
            pp_curve_local_shorten_slew_active=control_command.get(
                'pp_curve_local_shorten_slew_active'
            ),
            pp_curve_local_shorten_delta_m=control_command.get(
                'pp_curve_local_shorten_delta_m'
            ),
            distance_to_next_curve_start_m=control_command.get(
                'distance_to_next_curve_start_m'
            ),
            time_to_next_curve_start_s=control_command.get(
                'time_to_next_curve_start_s'
            ),
            is_road_straight=control_command.get('is_road_straight'),
            road_curvature_valid=control_command.get('road_curvature_valid'),
            road_curvature_abs=control_command.get('road_curvature_abs'),
            road_curvature_source=control_command.get('road_curvature_source'),
            straight_oscillation_rate=control_command.get('straight_oscillation_rate'),
            tuned_deadband=control_command.get('tuned_deadband'),
            tuned_error_smoothing_alpha=control_command.get('tuned_error_smoothing_alpha'),
            lateral_grade_damping=control_command.get('lateral_grade_damping'),
            lateral_error_smoothing_alpha_effective=control_command.get(
                'lateral_error_smoothing_alpha_effective'
            ),
            # Diagnostic fields for tracking stale perception usage
            using_stale_perception=perception_output.using_stale_data if perception_output else False,
            stale_perception_reason=perception_output.stale_data_reason if perception_output else None,
            emergency_stop=bool(control_command.get('emergency_stop', False)),
            e2e_front_ready_mono_s=_latency_float("front_ready_mono_s"),
            e2e_vehicle_ready_mono_s=_latency_float("vehicle_ready_mono_s"),
            e2e_inputs_ready_mono_s=_latency_float("inputs_ready_mono_s"),
            e2e_control_sent_mono_s=_latency_float("control_sent_mono_s"),
            e2e_latency_ms=_latency_float("e2e_latency_ms"),
            e2e_latency_mode=e2e_latency_mode,
            perf_perception_ms=_latency_float("perf_perception_ms"),
            perf_planning_ms=_latency_float("perf_planning_ms"),
            perf_control_ms=_latency_float("perf_control_ms"),
            perf_wait_input_ms=_latency_float("perf_wait_input_ms"),
            perf_hdf5_write_ms=float("nan"),
            teleport_detected=bool(control_command.get('teleport_detected', False)),
            teleport_jump_m=control_command.get('teleport_jump_m'),
            teleport_guard_suppressed=bool(
                control_command.get('teleport_guard_suppressed', False)
            ),
            teleport_continuity_suspect=bool(
                control_command.get('teleport_continuity_suspect', False)
            ),
            teleport_guard_reason_code=control_command.get(
                'teleport_guard_reason_code', TELEPORT_GUARD_REASON_NONE
            ),
            teleport_dynamic_threshold_m=control_command.get(
                'teleport_dynamic_threshold_m'
            ),
            teleport_hard_override_threshold_m=control_command.get(
                'teleport_hard_override_threshold_m'
            ),
            teleport_effective_dt_s=control_command.get('teleport_effective_dt_s'),
            teleport_unity_dt_s=control_command.get('teleport_unity_dt_s'),
            target_speed_raw=control_command.get('target_speed_raw'),
            target_speed_post_limits=control_command.get('target_speed_post_limits'),
            target_speed_planned=control_command.get('target_speed_planned'),
            target_speed_final=control_command.get('target_speed_final'),
            governor_target_speed_mps=control_command.get('governor_target_speed_mps'),
            acc_target_speed_mps=control_command.get('acc_target_speed_mps'),
            reference_accel_mps2=control_command.get('reference_accel_mps2', float('nan')),
            reference_accel_source=control_command.get('reference_accel_source', ''),
            acc_idm_accel_shadow_mps2=control_command.get('acc_idm_accel_shadow_mps2', 0.0),
            planner_target_speed_applied_mps=control_command.get('planner_target_speed_applied_mps'),
            final_longitudinal_target_mps=control_command.get('final_longitudinal_target_mps'),
            final_longitudinal_owner_code=control_command.get('final_longitudinal_owner_code', ''),
            reference_velocity_source_code=control_command.get('reference_velocity_source_code', ''),
            target_speed_slew_active=bool(control_command.get('target_speed_slew_active', False)),
            target_speed_ramp_active=bool(control_command.get('target_speed_ramp_active', False)),
            reference_velocity_effective=control_command.get('reference_velocity_effective'),
            post_jump_cooldown_active=bool(
                control_command.get('post_jump_cooldown_active', False)
            ),
            post_jump_cooldown_frames_remaining=int(
                control_command.get('post_jump_cooldown_frames_remaining', 0) or 0
            ),
            post_jump_reason_code=control_command.get('post_jump_reason_code', ''),
            teleport_expected_motion_m=control_command.get('teleport_expected_motion_m'),
            teleport_motion_ratio=control_command.get('teleport_motion_ratio'),
            speed_governor_active_limiter=control_command.get('speed_governor_active_limiter', 'none'),
            speed_owner_binding=str(control_command.get('speed_owner_binding', 'none') or 'none'),
            speed_governor_active_limiter_code=control_command.get(
                'speed_governor_active_limiter_code', 0
            ),
            speed_governor_comfort_speed=control_command.get('speed_governor_comfort_speed'),
            speed_governor_preview_speed=control_command.get('speed_governor_preview_speed'),
            speed_governor_horizon_speed=control_command.get('speed_governor_horizon_speed'),
            speed_governor_curve_cap_speed=control_command.get(
                'speed_governor_curve_cap_speed'
            ),
            speed_governor_curve_cap_active=control_command.get(
                'speed_governor_curve_cap_active'
            ),
            speed_governor_curve_cap_reason=control_command.get(
                'speed_governor_curve_cap_reason'
            ),
            speed_governor_curve_cap_margin_mps=control_command.get(
                'speed_governor_curve_cap_margin_mps'
            ),
            speed_governor_curve_cap_shadow_mode=control_command.get(
                'speed_governor_curve_cap_shadow_mode'
            ),
            speed_governor_feasibility_backstop_active=control_command.get(
                'speed_governor_feasibility_backstop_active'
            ),
            speed_governor_feasibility_backstop_speed=control_command.get(
                'speed_governor_feasibility_backstop_speed'
            ),
            speed_governor_cap_tracking_active=bool(
                control_command.get('speed_governor_cap_tracking_active', False)
            ),
            speed_governor_cap_tracking_error_mps=control_command.get(
                'speed_governor_cap_tracking_error_mps'
            ),
            speed_governor_cap_tracking_mode=control_command.get(
                'speed_governor_cap_tracking_mode', 'inactive'
            ),
            speed_governor_cap_tracking_mode_code=control_command.get(
                'speed_governor_cap_tracking_mode_code', 0
            ),
            speed_governor_cap_tracking_recovery_frames=control_command.get(
                'speed_governor_cap_tracking_recovery_frames', 0
            ),
            speed_governor_cap_tracking_hard_ceiling_applied=bool(
                control_command.get('speed_governor_cap_tracking_hard_ceiling_applied', False)
            ),
            velocity_profile_speed_mps=control_command.get('velocity_profile_speed_mps'),
            velocity_profile_active=bool(control_command.get('velocity_profile_active', False)),
            velocity_profile_station_m=float(control_command.get('velocity_profile_station_m', 0.0) or 0.0),
            track_odometer_raw_m=float(getattr(self, '_track_odometer_raw_m', 0.0) or 0.0),                                                        # 2026-11-13 T-MAP-ODOMETER-LEADS-GT
            map_odometer_correction_m=float((getattr(self, '_track_odometer_raw_m', 0.0) or 0.0) - (getattr(self, '_track_odometer_unwrapped_m', 0.0) or 0.0)),
            launch_throttle_cap=control_command.get('launch_throttle_cap'),
            launch_throttle_cap_active=bool(control_command.get('launch_throttle_cap_active', False)),
            steering_pre_rate_limit=control_command.get('steering_pre_rate_limit'),
            steering_post_rate_limit=control_command.get('steering_post_rate_limit'),
            steering_post_jerk_limit=control_command.get('steering_post_jerk_limit'),
            steering_post_sign_flip=control_command.get('steering_post_sign_flip'),
            steering_post_hard_clip=control_command.get('steering_post_hard_clip'),
            steering_post_smoothing=control_command.get('steering_post_smoothing'),
            steering_rate_limited_active=bool(control_command.get('steering_rate_limited_active', False)),
            steering_jerk_limited_active=bool(control_command.get('steering_jerk_limited_active', False)),
            steering_hard_clip_active=bool(control_command.get('steering_hard_clip_active', False)),
            steering_smoothing_active=bool(control_command.get('steering_smoothing_active', False)),
            steering_rate_limited_delta=control_command.get('steering_rate_limited_delta'),
            steering_jerk_limited_delta=control_command.get('steering_jerk_limited_delta'),
            steering_hard_clip_delta=control_command.get('steering_hard_clip_delta'),
            steering_smoothing_delta=control_command.get('steering_smoothing_delta'),
            steering_rate_limit_base_from_error=control_command.get('steering_rate_limit_base_from_error'),
            steering_rate_limit_curve_scale=control_command.get('steering_rate_limit_curve_scale'),
            steering_rate_limit_curve_metric_abs=control_command.get('steering_rate_limit_curve_metric_abs'),
            steering_rate_limit_curve_metric_source=control_command.get('steering_rate_limit_curve_metric_source'),
            steering_rate_limit_curve_min=control_command.get('steering_rate_limit_curve_min'),
            steering_rate_limit_curve_max=control_command.get('steering_rate_limit_curve_max'),
            steering_rate_limit_scale_min=control_command.get('steering_rate_limit_scale_min'),
            steering_rate_limit_curve_regime_code=control_command.get('steering_rate_limit_curve_regime_code'),
            steering_rate_limit_after_curve=control_command.get('steering_rate_limit_after_curve'),
            steering_rate_limit_after_floor=control_command.get('steering_rate_limit_after_floor'),
            steering_rate_limit_effective=control_command.get('steering_rate_limit_effective'),
            steering_rate_limit_effective_raw=control_command.get(
                'steering_rate_limit_effective_raw'
            ),
            steering_rate_limit_effective_smoothed=control_command.get(
                'steering_rate_limit_effective_smoothed'
            ),
            steering_rate_limit_transition_active=bool(
                control_command.get('steering_rate_limit_transition_active', False)
            ),
            steering_rate_limit_requested_delta=control_command.get('steering_rate_limit_requested_delta'),
            steering_rate_limit_margin=control_command.get('steering_rate_limit_margin'),
            steering_rate_limit_unlock_delta_needed=control_command.get('steering_rate_limit_unlock_delta_needed'),
            curve_entry_assist_active=bool(control_command.get('curve_entry_assist_active', False)),
            curve_entry_assist_triggered=bool(control_command.get('curve_entry_assist_triggered', False)),
            curve_entry_assist_rearm_frames_remaining=control_command.get(
                'curve_entry_assist_rearm_frames_remaining'
            ),
            dynamic_curve_authority_active=bool(
                control_command.get('dynamic_curve_authority_active', False)
            ),
            dynamic_curve_rate_request_delta=control_command.get(
                'dynamic_curve_rate_request_delta'
            ),
            dynamic_curve_rate_deficit=control_command.get('dynamic_curve_rate_deficit'),
            dynamic_curve_rate_boost=control_command.get('dynamic_curve_rate_boost'),
            dynamic_curve_jerk_boost_factor=control_command.get(
                'dynamic_curve_jerk_boost_factor'
            ),
            dynamic_curve_lateral_accel_est_g=control_command.get(
                'dynamic_curve_lateral_accel_est_g'
            ),
            dynamic_curve_lateral_jerk_est_gps=control_command.get(
                'dynamic_curve_lateral_jerk_est_gps'
            ),
            dynamic_curve_lateral_jerk_est_smoothed_gps=control_command.get(
                'dynamic_curve_lateral_jerk_est_smoothed_gps'
            ),
            dynamic_curve_speed_scale=control_command.get('dynamic_curve_speed_scale'),
            dynamic_curve_comfort_scale=control_command.get('dynamic_curve_comfort_scale'),
            dynamic_curve_comfort_accel_gate=control_command.get(
                'dynamic_curve_comfort_accel_gate'
            ),
            dynamic_curve_comfort_jerk_penalty=control_command.get(
                'dynamic_curve_comfort_jerk_penalty'
            ),
            dynamic_curve_rate_boost_cap_effective=control_command.get(
                'dynamic_curve_rate_boost_cap_effective'
            ),
            dynamic_curve_jerk_boost_cap_effective=control_command.get(
                'dynamic_curve_jerk_boost_cap_effective'
            ),
            dynamic_curve_hard_clip_boost=control_command.get('dynamic_curve_hard_clip_boost'),
            dynamic_curve_hard_clip_boost_cap_effective=control_command.get(
                'dynamic_curve_hard_clip_boost_cap_effective'
            ),
            dynamic_curve_hard_clip_limit_effective=control_command.get(
                'dynamic_curve_hard_clip_limit_effective'
            ),
            dynamic_curve_entry_governor_active=control_command.get(
                'dynamic_curve_entry_governor_active'
            ),
            dynamic_curve_entry_governor_scale=control_command.get(
                'dynamic_curve_entry_governor_scale'
            ),
            dynamic_curve_authority_deficit_streak=control_command.get(
                'dynamic_curve_authority_deficit_streak'
            ),
            curve_entry_schedule_active=bool(control_command.get('curve_entry_schedule_active', False)),
            curve_entry_schedule_triggered=bool(control_command.get('curve_entry_schedule_triggered', False)),
            curve_entry_schedule_handoff_triggered=bool(
                control_command.get('curve_entry_schedule_handoff_triggered', False)
            ),
            curve_entry_schedule_frames_remaining=control_command.get(
                'curve_entry_schedule_frames_remaining'
            ),
            curve_commit_mode_active=bool(control_command.get('curve_commit_mode_active', False)),
            curve_commit_mode_triggered=bool(
                control_command.get('curve_commit_mode_triggered', False)
            ),
            curve_commit_mode_handoff_triggered=bool(
                control_command.get('curve_commit_mode_handoff_triggered', False)
            ),
            curve_commit_mode_frames_remaining=control_command.get(
                'curve_commit_mode_frames_remaining'
            ),
            steering_jerk_limit_effective=control_command.get('steering_jerk_limit_effective'),
            steering_jerk_curve_scale=control_command.get('steering_jerk_curve_scale'),
            steering_jerk_limit_requested_rate_delta=control_command.get('steering_jerk_limit_requested_rate_delta'),
            steering_jerk_limit_allowed_rate_delta=control_command.get('steering_jerk_limit_allowed_rate_delta'),
            steering_jerk_limit_margin=control_command.get('steering_jerk_limit_margin'),
            steering_jerk_limit_unlock_rate_delta_needed=control_command.get('steering_jerk_limit_unlock_rate_delta_needed'),
            steering_authority_gap=control_command.get('steering_authority_gap'),
            steering_transfer_ratio=control_command.get('steering_transfer_ratio'),
            steering_first_limiter_stage_code=control_command.get('steering_first_limiter_stage_code'),
            curve_unwind_active=bool(control_command.get('curve_unwind_active', False)),
            curve_unwind_frames_remaining=control_command.get('curve_unwind_frames_remaining'),
            curve_unwind_progress=control_command.get('curve_unwind_progress'),
            curve_unwind_rate_scale=control_command.get('curve_unwind_rate_scale'),
            curve_unwind_jerk_scale=control_command.get('curve_unwind_jerk_scale'),
            curve_unwind_integral_decay_applied=control_command.get(
                'curve_unwind_integral_decay_applied'
            ),
            turn_feasibility_active=bool(control_command.get('turn_feasibility_active', False)),
            turn_feasibility_infeasible=bool(control_command.get('turn_feasibility_infeasible', False)),
            turn_feasibility_curvature_abs=control_command.get('turn_feasibility_curvature_abs'),
            turn_feasibility_speed_mps=control_command.get('turn_feasibility_speed_mps'),
            turn_feasibility_required_lat_accel_g=control_command.get(
                'turn_feasibility_required_lat_accel_g'
            ),
            turn_feasibility_comfort_limit_g=control_command.get('turn_feasibility_comfort_limit_g'),
            turn_feasibility_peak_limit_g=control_command.get('turn_feasibility_peak_limit_g'),
            turn_feasibility_selected_limit_g=control_command.get('turn_feasibility_selected_limit_g'),
            turn_feasibility_guardband_g=control_command.get('turn_feasibility_guardband_g'),
            turn_feasibility_margin_g=control_command.get('turn_feasibility_margin_g'),
            turn_feasibility_speed_limit_mps=control_command.get('turn_feasibility_speed_limit_mps'),
            turn_feasibility_speed_delta_mps=control_command.get('turn_feasibility_speed_delta_mps'),
            turn_feasibility_use_peak_bound=bool(
                control_command.get('turn_feasibility_use_peak_bound', True)
            ),
            curvature_primary_abs=control_command.get('curvature_primary_abs'),
            curvature_primary_source=control_command.get('curvature_primary_source'),
            curvature_map_abs=control_command.get('curvature_map_abs'),
            curvature_lane_context_abs=control_command.get('curvature_lane_context_abs'),
            curvature_preview_abs=control_command.get('curvature_preview_abs'),
            curvature_source_diverged=control_command.get('curvature_source_diverged'),
            curvature_map_authority_lost=control_command.get(
                'curvature_map_authority_lost'
            ),
            curvature_source_divergence_abs=control_command.get(
                'curvature_source_divergence_abs'
            ),
            curvature_selection_reason=control_command.get('curvature_selection_reason'),
            map_health_ok=control_command.get('map_health_ok'),
            track_match_ok=control_command.get('track_match_ok'),
            map_segment_lookup_success_rate=control_command.get(
                'map_segment_lookup_success_rate'
            ),
            map_teleport_skip_count=control_command.get('map_teleport_skip_count'),
            map_odometer_jump_rate=control_command.get('map_odometer_jump_rate'),
            curvature_contract_consistent_controller=control_command.get(
                'curvature_contract_consistent_controller'
            ),
            curvature_contract_consistent_governor=control_command.get(
                'curvature_contract_consistent_governor'
            ),
            curvature_contract_consistent_intent=control_command.get(
                'curvature_contract_consistent_intent'
            ),
            curvature_contract_consistent_all=control_command.get(
                'curvature_contract_consistent_all'
            ),
            curvature_contract_mismatch_reason=control_command.get(
                'curvature_contract_mismatch_reason'
            ),
            pp_alpha=control_command.get('pp_alpha'),
            pp_lookahead_distance=control_command.get('pp_lookahead_distance'),
            pp_geometric_steering=control_command.get('pp_geometric_steering'),
            pp_feedback_steering=control_command.get('pp_feedback_steering'),
            pp_ref_jump_clamped=bool(control_command.get('pp_ref_jump_clamped', 0) > 0.5),
            pp_stale_hold_active=bool(control_command.get('pp_stale_hold_active', 0) > 0.5),
            pp_steering_jerk_limited=bool(control_command.get('pp_steering_jerk_limited', 0) > 0.5),
            pp_profile_reversal_detected=bool(control_command.get('pp_profile_reversal_detected', False)),
            pp_profile_reversal_urgency=float(control_command.get('pp_profile_reversal_urgency', 0.0)),
            pp_profile_effective_taper=float(control_command.get('pp_profile_effective_taper', 0.0)),
            pp_effective_steering_rate=float(control_command.get('pp_effective_steering_rate', 0.0)),
            pp_pipeline_bypass_active=bool(control_command.get('pp_pipeline_bypass_active', 0) > 0.5),
            pp_speed_norm_scale=float(control_command.get('pp_speed_norm_scale', 1.0)),
            pp_map_ff_applied=float(control_command.get('pp_map_ff_applied', 0.0)),
            # Lateral-error recovery term (replaces orchestrator post-limiter multiplier)
            lateral_error_recovery_term_applied_rad=float(
                control_command.get('lateral_error_recovery_term_applied_rad', 0.0)
            ),
            lateral_error_recovery_smoothstep_weight=float(
                control_command.get('lateral_error_recovery_smoothstep_weight', 0.0)
            ),
            lateral_error_recovery_e_lat_source=str(
                control_command.get('lateral_error_recovery_e_lat_source', 'none')
            ),
            lateral_error_recovery_shadow_mode=int(
                control_command.get('lateral_error_recovery_shadow_mode', 0)
            ),
            mpc_feasible=bool(control_command.get('mpc_feasible', False)),
            mpc_solver_status=str(control_command.get('mpc_solver_status', '') or ''),
            mpc_solve_time_ms=float(control_command.get('mpc_solve_time_ms', 0.0)),
            mpc_e_lat=float(control_command.get('mpc_e_lat', 0.0)),
            mpc_e_heading=float(control_command.get('mpc_e_heading', 0.0)),
            mpc_heading_slip_steady_rad=float(getattr(self, '_lmpc_slip_steady_rad', float('nan'))),
            mpc_heading_slip_kappa_ref=float(getattr(self, '_lmpc_slip_kappa_ref', float('nan'))),
            mpc_heading_lead_term_rad=float(getattr(self, '_lmpc_lead_term_rad', float('nan'))),
            mpc_heading_lead_T_s=float(getattr(self, '_lmpc_lead_T_s', float('nan'))),
            mpc_heading_lead_kappa_bar=float(getattr(self, '_lmpc_lead_kappa_bar', float('nan'))),
            mpc_heading_slip_lp_rad=float(getattr(self, '_lmpc_slip_lp_rad', None) if getattr(self, '_lmpc_slip_lp_rad', None) is not None else float('nan')),
            mpc_heading_state_rad=float(getattr(self, '_lmpc_heading_state_rad', float('nan'))),
            mpc_kappa_ref=float(control_command.get('mpc_kappa_ref', 0.0)),
            mpc_kappa_bias_correction=float(
                control_command.get('mpc_kappa_bias_correction', 0.0)
            ),
            mpc_kappa_bias_ema=float(control_command.get('mpc_kappa_bias_ema', 0.0)),
            mpc_kappa_bias_guard_active=bool(
                control_command.get('mpc_kappa_bias_guard_active', False)
            ),
            mpc_kappa_bias_guard_limit=float(
                control_command.get('mpc_kappa_bias_guard_limit', 0.0)
            ),
            mpc_kappa_active_curve_preserve_ratio=float(
                control_command.get('mpc_kappa_active_curve_preserve_ratio', 0.0)
            ),
            mpc_kappa_active_curve_preserve_active=bool(
                control_command.get('mpc_kappa_active_curve_preserve_active', False)
            ),
            mpc_kappa_active_curve_preserve_weight=float(
                control_command.get('mpc_kappa_active_curve_preserve_weight', 0.0)
            ),
            mpc_kappa_active_mild_curve_authority_active=bool(
                control_command.get('mpc_kappa_active_mild_curve_authority_active', False)
            ),
            mpc_kappa_active_mild_curve_authority_weight=float(
                control_command.get('mpc_kappa_active_mild_curve_authority_weight', 0.0)
            ),
            mpc_kappa_active_mild_curve_authority_ratio=float(
                control_command.get('mpc_kappa_active_mild_curve_authority_ratio', 0.0)
            ),
            mpc_kappa_active_mild_curve_authority_reason=str(
                control_command.get('mpc_kappa_active_mild_curve_authority_reason', '') or ''
            ),
            mpc_kappa_active_mild_curve_authority_speed_weight=float(
                control_command.get('mpc_kappa_active_mild_curve_authority_speed_weight', 0.0)
            ),
            mpc_kappa_active_mild_curve_authority_curvature_weight=float(
                control_command.get('mpc_kappa_active_mild_curve_authority_curvature_weight', 0.0)
            ),
            mpc_kappa_active_mild_curve_authority_gate_weight=float(
                control_command.get('mpc_kappa_active_mild_curve_authority_gate_weight', 0.0)
            ),
            mpc_fallback_active=bool(control_command.get('mpc_fallback_active', False)),
            mpc_consecutive_failures=int(control_command.get('mpc_consecutive_failures', 0)),
            mpc_gt_cross_track_m=float(control_command.get('mpc_gt_cross_track_m', 0.0)),
            mpc_gt_cross_track_at_car_m=float(
                control_command.get('mpc_gt_cross_track_at_car_m', 0.0)
            ),
            mpc_gt_cross_track_road_frame_at_car_m=float(
                control_command.get('mpc_gt_cross_track_road_frame_at_car_m', 0.0)
            ),
            mpc_gt_cross_track_vehicle_frame_at_car_m=float(
                control_command.get('mpc_gt_cross_track_vehicle_frame_at_car_m', 0.0)
            ),
            mpc_gt_cross_track_lookahead_m=float(
                control_command.get('mpc_gt_cross_track_lookahead_m', 0.0)
            ),
            mpc_gt_cross_track_source_code=str(
                control_command.get('mpc_gt_cross_track_source_code', '') or ''
            ),
            mpc_gt_cross_track_control_source_code=str(
                control_command.get('mpc_gt_cross_track_control_source_code', '') or ''
            ),
            mpc_e_lat_reference_source=str(
                control_command.get('mpc_e_lat_reference_source', '') or ''
            ),
            mpc_e_lat_reference_divergence_m=float(
                control_command.get('mpc_e_lat_reference_divergence_m', 0.0)
            ),
            mpc_e_lat_frenet_linearized_m=float(
                control_command.get('mpc_e_lat_frenet_linearized_m', 0.0)
            ),
            mpc_e_lat_shadow_delta_m=float(
                control_command.get('mpc_e_lat_shadow_delta_m', 0.0)
            ),
            mpc_e_lat_frenet_shadow_mode=int(
                control_command.get('mpc_e_lat_frenet_shadow_mode', 0)
            ),
            mpc_gt_heading_error_rad=float(control_command.get('mpc_gt_heading_error_rad', 0.0)),
            mpc_using_ground_truth=float(control_command.get('mpc_using_ground_truth', 0.0)),
            mpc_state_feedback_active=float(control_command.get('mpc_state_feedback_active', control_command.get('mpc_using_ground_truth', 0.0))),
            lane_feedback_json=(json.dumps(control_command['_command_trace_context']['feedback'], separators=(',', ':'), allow_nan=False)
                if isinstance(control_command.get('_command_trace_context'), dict) and 'feedback' in control_command['_command_trace_context'] else ''),
            route_intent_json=route_intent_json,
            mpc_kappa_preview_used=bool(control_command.get('mpc_kappa_preview_used', False)),
            mpc_kappa_preview_range=float(control_command.get('mpc_kappa_preview_range', 0.0)),
            mpc_leff_value=float(control_command.get('mpc_leff_value', 0.0)),
            mpc_leff_theta=float(control_command.get('mpc_leff_theta', 0.0)),
            mpc_leff_P=float(control_command.get('mpc_leff_P', 0.0)),
            mpc_leff_innovation=float(control_command.get('mpc_leff_innovation', 0.0)),
            mpc_leff_update_count=int(control_command.get('mpc_leff_update_count', 0)),
            mpc_tire_cf=float(control_command.get('mpc_tire_cf', 0.0)),
            mpc_tire_cr=float(control_command.get('mpc_tire_cr', 0.0)),
            mpc_tire_ekf_innovation=float(control_command.get('mpc_tire_ekf_innovation', 0.0)),
            mpc_tire_ekf_P_trace=float(control_command.get('mpc_tire_ekf_P_trace', 0.0)),
            mpc_tire_slip_angle_front=float(control_command.get('mpc_tire_slip_angle_front', 0.0)),
            mpc_tire_slip_angle_rear=float(control_command.get('mpc_tire_slip_angle_rear', 0.0)),
            mpc_tire_understeer_gradient=float(control_command.get('mpc_tire_understeer_gradient', 0.0)),
            mpc_dynamic_model_active=int(control_command.get('mpc_dynamic_model_active', 0)),
            mpc_tire_ekf_update_count=int(control_command.get('mpc_tire_ekf_update_count', 0)),
            mpc_v_y_estimate=float(control_command.get('mpc_v_y_estimate', 0.0)),
            mpc_yaw_rate_estimate=float(control_command.get('mpc_yaw_rate_estimate', 0.0)),
            mpc_yaw_rate_measurement=float(control_command.get('mpc_yaw_rate_measurement', 0.0)),
            mpc_imu_yaw_rate_raw=float(control_command.get('mpc_imu_yaw_rate_raw', 0.0)),
            mpc_unity_geometry_lf=float(getattr(self, '_unity_lf', 0.0)),
            mpc_unity_geometry_lr=float(getattr(self, '_unity_lr', 0.0)),
            mpc_unity_geometry_mass=float(getattr(self, '_unity_mass', 0.0)),
            mpc_unity_geometry_iz=float(getattr(self, '_unity_iz', 0.0)),
            mpc_unity_geometry_active=bool(getattr(self, '_unity_geometry_applied', False)),
            regime=int(control_command.get('regime', 0)),
            regime_blend_weight=float(control_command.get('regime_blend_weight', 1.0)),
            regime_lateral_accel_mps2=float(control_command.get('regime_lateral_accel_mps2', 0.0)),
            regime_lateral_accel_threshold_mps2=float(control_command.get('regime_lateral_accel_threshold_mps2', 0.0)),
            stanley_active=float(control_command.get('stanley_active', 0.0)),
            stanley_heading_term=float(control_command.get('stanley_heading_term', 0.0)),
            stanley_max_steer_rad_used=float(control_command.get('stanley_max_steer_rad_used', float('nan')) or float('nan')),
            stanley_crosstrack_term=float(control_command.get('stanley_crosstrack_term', 0.0)),
            mpc_recovery_mode_suppressed=bool(control_command.get('mpc_recovery_mode_suppressed', False)),
            mpc_last_steering_pre_modify=float(control_command.get('mpc_last_steering_pre_modify', 0.0)),
            mpc_last_steering_actual=float(control_command.get('mpc_last_steering_actual', 0.0)),
            mpc_rate_limiter_active=bool(control_command.get('mpc_rate_limiter_active', False)),
            mpc_smith_raw_e_lat=float(control_command.get('mpc_smith_raw_e_lat', 0.0)),
            mpc_smith_e_lat_predicted=float(control_command.get('mpc_smith_e_lat_predicted', 0.0)),
            mpc_smith_e_heading_predicted=float(control_command.get('mpc_smith_e_heading_predicted', 0.0)),
            mpc_delay_frames_used=int(control_command.get('mpc_delay_frames_used', 0)),
            mpc_r_steer_rate_effective=float(control_command.get('mpc_r_steer_rate_effective', 0.0)),
            mpc_actuator_model_active=bool(control_command.get('mpc_actuator_model_active', False)),
            mpc_q_lat_effective=float(control_command.get('mpc_q_lat_effective', 0.0)),
            mpc_preview_ld_m=float(control_command.get('mpc_preview_ld_m', 0.0)),
            mpc_steering_normalized=float(control_command.get('mpc_steering_normalized', 0.0)),
            mpc_command_scale=float(control_command.get('mpc_command_scale', 0.0)),
            target_lane_index=control_command.get('_sent_target_lane_index', self._command_target_lane_index()),
            lane_change_target_lane_index=getattr(getattr(self, '_lane_change_decision', None), 'target_lane', None),
            lane_reference_source=str(getattr(self, '_lane_reference_source_used', '') or ''),
            lane_reference_cross_track_m=float(getattr(self, '_lane_reference_cross_track_used', float('nan'))),
            # T-CAP-MULTILANE-HIGHWAY Phase 3 (2026-11-12): the behaviour layer's decision and the path the reference followed this frame.
            lane_change_state=str(getattr(getattr(self, '_lane_change_decision', None), 'state', '') or ''),
            lane_change_reason=str(getattr(getattr(self, '_lane_change_decision', None), 'reason', '') or ''),
            lane_change_incentive_mps2=float(getattr(getattr(self, '_lane_change_decision', None), 'incentive_mps2', float('nan'))),
            lane_change_safety_margin_mps2=float(getattr(getattr(self, '_lane_change_decision', None), 'safety_margin_mps2', float('nan'))),
            lane_change_progress=float(getattr(getattr(self, '_lane_change_decision', None), 'progress', float('nan'))),
            lane_change_duration_s=float(getattr(getattr(self, '_lane_change_decision', None), 'duration_s', float('nan'))),
            lane_change_length_m=float(getattr(getattr(self, '_lane_change_decision', None), 'length_m', float('nan'))),
            lane_change_abort_clearance_m=float(getattr(getattr(self, '_lane_change_decision', None), 'abort_clearance_m', float('nan'))),
            lane_change_in_lane_predicted_s=float(getattr(getattr(self, '_lane_change_decision', None), 'in_lane_predicted_s', float('nan'))),
            lane_change_abort_turnaround_m=float(getattr(getattr(self, '_lane_change_decision', None), 'abort_turnaround_m', float('nan'))),
            lane_change_station_m=float(getattr(self, '_lane_change_u', float('nan')) if getattr(self, '_lane_change_u', None) is not None else float('nan')),
            lane_reference_offset_m=float(getattr(self, '_lane_reference_offset_used', float('nan'))),
            lane_change_curvature_ref=float(getattr(self, '_lane_change_kappa_ref', 0.0) or 0.0),
            regime_blend_partner_cmd=float(control_command.get('regime_blend_partner_cmd', float('nan'))),
            regime_blend_partner_source=str(control_command.get('regime_blend_partner_source', '') or ''),
            regime_blend_incoming_cmd=float(control_command.get('regime_blend_incoming_cmd', float('nan'))),
            grade_compensation_active=1.0 if abs(getattr(self, '_smoothed_grade', 0.0)) > 0.001 else 0.0,
            diag_silent_elat_dropout_active=bool(control_command.get('diag_silent_elat_dropout_active', False)),
            mpc_elat_ramp_active=bool(control_command.get('mpc_elat_ramp_active', False)),
            nmpc_used=float(control_command.get('nmpc_used', 0.0)),
            nmpc_feasible=bool(control_command.get('nmpc_feasible', False)),
            nmpc_solve_time_ms=float(control_command.get('nmpc_solve_time_ms', 0.0)),
            nmpc_cost=float(control_command.get('nmpc_cost', 0.0)),
            nmpc_iterations=int(control_command.get('nmpc_iterations', 0)),
            nmpc_fallback_active=bool(control_command.get('nmpc_fallback_active', False)),
            nmpc_consecutive_failures=int(control_command.get('nmpc_consecutive_failures', 0)),
            interframe_active=1.0 if self._interframe_enabled and getattr(self, '_interframe_updates_last_cycle', 0) > 0 else 0.0,
            interframe_updates_this_cycle=getattr(self, '_interframe_updates_last_cycle', 0),
            interframe_total_count=self._interframe_total_count,
            interframe_last_e_lat=self._interframe_last_e_lat,
            interframe_last_e_heading=self._interframe_last_e_heading,
            interframe_dt_actual=self._interframe_dt_actual,
            interframe_steering_sent=float(getattr(self, '_interframe_steering_sent_last_cycle', float('nan'))),
            effective_max_accel=float(getattr(
                getattr(getattr(self, 'controller', None), 'longitudinal_controller', None),
                '_effective_max_accel', 0.0)),
        )

        # Populate calculated_steering_angle_deg for downstream analysis.
        # Previously this field was set ONLY by tools/ground_truth_follower.py,
        # so all regular AV-stack recordings had it as 0.0 (recorder.py:7858
        # writes 0 when the attribute is None). Downstream analysis tools
        # (notably the /acc-sweep playbook for Δsteering criteria) reasonably
        # expected this field to be the controller's commanded steering in
        # degrees, and reading all-zero produced false WARN findings (e.g.
        # the 2026-05-03 A2 ACC scenario WARN). The conversion is the same
        # as in ground_truth_follower (line 667): normalized steering * Unity's
        # max steering angle (30° hardcoded; matches Unity's WheelCollider
        # maxSteerAngle=30f).
        try:
            steer_norm = float(control_cmd.steering)
            control_cmd.calculated_steering_angle_deg = steer_norm * 30.0
        except (TypeError, ValueError):
            pass

        # Create trajectory output
        # Include reference point as first point for analysis
        trajectory_points = None
        velocities = None
        ref_point = None  # Initialize ref_point
        preview_curvature_abs = float(
            control_command.get("curvature_preview_abs")
            or control_command.get("preview_curvature_abs")
            or 0.0
        )
        _rec_ttc = control_command.get("time_to_next_curve_start_s")
        if not isinstance(_rec_ttc, (int, float)) or not math.isfinite(float(_rec_ttc)):
            _rec_ttc = None
        else:
            _rec_ttc = float(_rec_ttc)
        # FIXED: Check if trajectory exists AND has points (not just truthy check)
        if trajectory is not None and hasattr(trajectory, 'points') and len(trajectory.points) > 0:
            confidence = perception_output.confidence if perception_output else None
            # Get reference point for recording
            # Extract lane_coeffs from perception_output for direct computation
            lane_coeffs_for_ref = None
            if perception_output and perception_output.lane_line_coefficients is not None:
                # Convert numpy array back to list of arrays
                # Handle both 2D array (shape (N, 3)) and array of arrays
                coeffs_array = perception_output.lane_line_coefficients
                if coeffs_array.ndim == 2:
                    # 2D array: convert each row to array
                    lane_coeffs_for_ref = [np.array(row) for row in coeffs_array]
                else:
                    # Array of arrays: convert to list
                    lane_coeffs_for_ref = [coeffs for coeffs in coeffs_array]
            
            reference_lookahead = float(self.trajectory_config.get('reference_lookahead', 8.0))
            runtime_ref_diag = runtime_reference_point if isinstance(runtime_reference_point, dict) else {}
            dynamic_horizon_applied = float(
                runtime_ref_diag.get("diag_dynamic_effective_horizon_applied", 0.0)
            )
            if dynamic_horizon_applied > 0.5:
                reference_lookahead = float(
                    runtime_ref_diag.get(
                        "diag_dynamic_effective_horizon_m",
                        reference_lookahead,
                    )
                )
            # Get lane positions from perception_output for most accurate reference point
            lane_positions_for_ref = None
            if perception_output:
                lane_positions_for_ref = {
                    'left_lane_line_x': perception_output.left_lane_line_x,
                    'right_lane_line_x': perception_output.right_lane_line_x
                }
            
            if runtime_reference_point is not None:
                ref_point = dict(runtime_reference_point)
            else:
                ref_point = self.trajectory_planner.get_reference_point(
                    trajectory, 
                    lookahead=reference_lookahead,
                    lane_coeffs=lane_coeffs_for_ref,  # Pass lane coefficients for direct computation
                    lane_positions=lane_positions_for_ref,  # Preferred: use vehicle coords
                    use_direct=True,  # Use direct midpoint computation
                    timestamp=timestamp,
                    confidence=confidence,
                    preview_curvature_abs=preview_curvature_abs,
                    curve_preview_far_upcoming=bool(
                        control_command.get("curve_preview_far_upcoming", False)
                    ),
                    curve_preview_far_phase=float(
                        control_command.get("curve_preview_far_phase", 0.0) or 0.0
                    ),
                    curve_phase_state=str(
                        control_command.get("curve_phase_state", "STRAIGHT") or "STRAIGHT"
                    ),
                    time_to_curve_s=_rec_ttc,
                )
            
            # Build trajectory points array with reference point first
            points_list = []
            vel_list = []
            
            # Add reference point first (for drift analysis)
            if ref_point:
                points_list.append([ref_point['x'], ref_point['y'], ref_point['heading']])
                vel_list.append(ref_point.get('velocity', 8.0))
            
            # Add other trajectory points
            for p in trajectory.points:
                points_list.append([p.x, p.y, p.heading])
                vel_list.append(p.velocity)
            
            trajectory_points = np.array(points_list) if points_list else None
            velocities = np.array(vel_list) if vel_list else None
        
        # Extract debug info from reference point
        ref_point_method = None
        perception_center_x = None
        if ref_point:
            ref_point_method = ref_point.get('method')  # 'lane_positions', 'lane_coeffs', or 'trajectory'
            perception_center_x = ref_point.get('perception_center_x')  # Perception center before trajectory calc
        oracle_points = None
        oracle_point_count = None
        oracle_horizon_meters = None
        oracle_point_spacing_meters = None
        oracle_samples_enabled = False
        oracle_raw = vehicle_state_dict.get(
            'oracleTrajectoryXY',
            vehicle_state_dict.get('oracle_trajectory_xy'),
        )
        if oracle_raw is not None:
            try:
                oracle_arr = np.asarray(oracle_raw, dtype=np.float32).reshape(-1)
                if oracle_arr.size >= 2 and oracle_arr.size % 2 == 0:
                    oracle_points = oracle_arr.reshape(-1, 2)
            except (ValueError, TypeError):
                oracle_points = None
        oracle_point_count = int(
            vehicle_state_dict.get(
                'oraclePointCount',
                vehicle_state_dict.get(
                    'oracle_point_count',
                    oracle_points.shape[0] if oracle_points is not None else 0,
                ),
            )
        )
        oracle_horizon_meters = float(
            vehicle_state_dict.get(
                'oracleHorizonMeters',
                vehicle_state_dict.get('oracle_horizon_meters', 0.0),
            )
        )
        oracle_point_spacing_meters = float(
            vehicle_state_dict.get(
                'oraclePointSpacingMeters',
                vehicle_state_dict.get('oracle_point_spacing_meters', 0.0),
            )
        )
        oracle_samples_enabled = bool(
            vehicle_state_dict.get(
                'oracleSamplesEnabled',
                vehicle_state_dict.get('oracle_samples_enabled', False),
            )
        )
        traj_diag = self.trajectory_planner.get_last_generation_diagnostics()
        ref_diag = {}
        ref_getter = getattr(self.trajectory_planner, 'get_last_reference_diagnostics', None)
        if callable(ref_getter):
            ref_diag = ref_getter() or {}
        ref_point_diag = ref_point if isinstance(ref_point, dict) else {}
        if not isinstance(speed_horizon_guardrail_diag, dict):
            speed_horizon_guardrail_diag = {}
        
        trajectory_output = TrajectoryOutput(
            timestamp=timestamp,
            trajectory_points=trajectory_points,
            trajectory_source=str(trajectory_source),
            oracle_points=oracle_points,
            oracle_point_count=oracle_point_count,
            oracle_horizon_meters=oracle_horizon_meters,
            oracle_point_spacing_meters=oracle_point_spacing_meters,
            oracle_samples_enabled=oracle_samples_enabled,
            velocities=velocities,
            curvature=(
                float(ref_point.get("curvature", 0.0))
                if isinstance(ref_point, dict)
                else None
            ),
            reference_point=ref_point,  # Store reference point for analysis
            reference_point_method=ref_point_method,  # NEW: Track which method was used
            perception_center_x=perception_center_x,  # NEW: Store perception center for comparison
            diag_available=traj_diag.get('diag_available'),
            diag_generated_by_fallback=traj_diag.get('diag_generated_by_fallback'),
            diag_points_generated=traj_diag.get('diag_points_generated'),
            diag_x_clip_count=traj_diag.get('diag_x_clip_count'),
            diag_pre_y0=traj_diag.get('diag_pre_y0'),
            diag_pre_y1=traj_diag.get('diag_pre_y1'),
            diag_pre_y2=traj_diag.get('diag_pre_y2'),
            diag_post_y0=traj_diag.get('diag_post_y0'),
            diag_post_y1=traj_diag.get('diag_post_y1'),
            diag_post_y2=traj_diag.get('diag_post_y2'),
            diag_used_provided_distance0=traj_diag.get('diag_used_provided_distance0'),
            diag_used_provided_distance1=traj_diag.get('diag_used_provided_distance1'),
            diag_used_provided_distance2=traj_diag.get('diag_used_provided_distance2'),
            diag_post_minus_pre_y0=traj_diag.get('diag_post_minus_pre_y0'),
            diag_post_minus_pre_y1=traj_diag.get('diag_post_minus_pre_y1'),
            diag_post_minus_pre_y2=traj_diag.get('diag_post_minus_pre_y2'),
            diag_preclip_x0=traj_diag.get('diag_preclip_x0'),
            diag_preclip_x1=traj_diag.get('diag_preclip_x1'),
            diag_preclip_x2=traj_diag.get('diag_preclip_x2'),
            diag_preclip_x_abs_max=traj_diag.get('diag_preclip_x_abs_max'),
            diag_preclip_x_abs_p95=traj_diag.get('diag_preclip_x_abs_p95'),
            diag_preclip_mean_12_20m_lane_source_x=traj_diag.get('diag_preclip_mean_12_20m_lane_source_x'),
            diag_preclip_mean_12_20m_distance_scale_delta_x=traj_diag.get('diag_preclip_mean_12_20m_distance_scale_delta_x'),
            diag_preclip_mean_12_20m_camera_offset_delta_x=traj_diag.get('diag_preclip_mean_12_20m_camera_offset_delta_x'),
            diag_preclip_abs_mean_12_20m_lane_source_x=traj_diag.get('diag_preclip_abs_mean_12_20m_lane_source_x'),
            diag_preclip_abs_mean_12_20m_distance_scale_delta_x=traj_diag.get('diag_preclip_abs_mean_12_20m_distance_scale_delta_x'),
            diag_preclip_abs_mean_12_20m_camera_offset_delta_x=traj_diag.get('diag_preclip_abs_mean_12_20m_camera_offset_delta_x'),
            diag_heading_zero_gate_active=ref_diag.get('diag_heading_zero_gate_active', ref_point_diag.get('diag_heading_zero_gate_active')),
            diag_small_heading_gate_active=ref_diag.get('diag_small_heading_gate_active', ref_point_diag.get('diag_small_heading_gate_active')),
            diag_multi_lookahead_active=ref_diag.get('diag_multi_lookahead_active', ref_point_diag.get('diag_multi_lookahead_active')),
            diag_smoothing_jump_reject=ref_diag.get('diag_smoothing_jump_reject', ref_point_diag.get('diag_smoothing_jump_reject')),
            diag_ref_x_rate_limit_active=ref_diag.get('diag_ref_x_rate_limit_active', ref_point_diag.get('diag_ref_x_rate_limit_active')),
            diag_raw_ref_x=ref_diag.get('diag_raw_ref_x', ref_point_diag.get('diag_raw_ref_x')),
            diag_smoothed_ref_x=ref_diag.get('diag_smoothed_ref_x', ref_point_diag.get('diag_smoothed_ref_x')),
            diag_ref_x_suppression_abs=ref_diag.get('diag_ref_x_suppression_abs', ref_point_diag.get('diag_ref_x_suppression_abs')),
            diag_raw_ref_heading=ref_diag.get('diag_raw_ref_heading', ref_point_diag.get('diag_raw_ref_heading')),
            diag_smoothed_ref_heading=ref_diag.get('diag_smoothed_ref_heading', ref_point_diag.get('diag_smoothed_ref_heading')),
            diag_heading_suppression_abs=ref_diag.get('diag_heading_suppression_abs', ref_point_diag.get('diag_heading_suppression_abs')),
            diag_smoothing_alpha=ref_diag.get('diag_smoothing_alpha', ref_point_diag.get('diag_smoothing_alpha')),
            diag_smoothing_alpha_x=ref_diag.get('diag_smoothing_alpha_x', ref_point_diag.get('diag_smoothing_alpha_x')),
            diag_multi_lookahead_heading_base=ref_diag.get('diag_multi_lookahead_heading_base', ref_point_diag.get('diag_multi_lookahead_heading_base')),
            diag_multi_lookahead_heading_far=ref_diag.get('diag_multi_lookahead_heading_far', ref_point_diag.get('diag_multi_lookahead_heading_far')),
            diag_multi_lookahead_heading_blended=ref_diag.get('diag_multi_lookahead_heading_blended', ref_point_diag.get('diag_multi_lookahead_heading_blended')),
            diag_multi_lookahead_blend_alpha=ref_diag.get('diag_multi_lookahead_blend_alpha', ref_point_diag.get('diag_multi_lookahead_blend_alpha')),
            diag_dynamic_effective_horizon_m=ref_diag.get('diag_dynamic_effective_horizon_m', ref_point_diag.get('diag_dynamic_effective_horizon_m')),
            diag_dynamic_effective_horizon_base_m=ref_diag.get('diag_dynamic_effective_horizon_base_m', ref_point_diag.get('diag_dynamic_effective_horizon_base_m')),
            diag_dynamic_effective_horizon_min_m=ref_diag.get('diag_dynamic_effective_horizon_min_m', ref_point_diag.get('diag_dynamic_effective_horizon_min_m')),
            diag_dynamic_effective_horizon_max_m=ref_diag.get('diag_dynamic_effective_horizon_max_m', ref_point_diag.get('diag_dynamic_effective_horizon_max_m')),
            diag_dynamic_effective_horizon_speed_scale=ref_diag.get('diag_dynamic_effective_horizon_speed_scale', ref_point_diag.get('diag_dynamic_effective_horizon_speed_scale')),
            diag_dynamic_effective_horizon_curvature_scale=ref_diag.get('diag_dynamic_effective_horizon_curvature_scale', ref_point_diag.get('diag_dynamic_effective_horizon_curvature_scale')),
            diag_dynamic_effective_horizon_confidence_scale=ref_diag.get('diag_dynamic_effective_horizon_confidence_scale', ref_point_diag.get('diag_dynamic_effective_horizon_confidence_scale')),
            diag_dynamic_effective_horizon_final_scale=ref_diag.get('diag_dynamic_effective_horizon_final_scale', ref_point_diag.get('diag_dynamic_effective_horizon_final_scale')),
            diag_dynamic_effective_horizon_speed_mps=ref_diag.get('diag_dynamic_effective_horizon_speed_mps', ref_point_diag.get('diag_dynamic_effective_horizon_speed_mps')),
            diag_dynamic_effective_horizon_curvature_abs=ref_diag.get('diag_dynamic_effective_horizon_curvature_abs', ref_point_diag.get('diag_dynamic_effective_horizon_curvature_abs')),
            diag_dynamic_effective_horizon_confidence_used=ref_diag.get('diag_dynamic_effective_horizon_confidence_used', ref_point_diag.get('diag_dynamic_effective_horizon_confidence_used')),
            diag_dynamic_effective_horizon_limiter_code=ref_diag.get('diag_dynamic_effective_horizon_limiter_code', ref_point_diag.get('diag_dynamic_effective_horizon_limiter_code')),
            diag_dynamic_effective_horizon_applied=ref_diag.get('diag_dynamic_effective_horizon_applied', ref_point_diag.get('diag_dynamic_effective_horizon_applied')),
            diag_speed_horizon_guardrail_active=speed_horizon_guardrail_diag.get('diag_speed_horizon_guardrail_active'),
            diag_speed_horizon_guardrail_margin_m=speed_horizon_guardrail_diag.get('diag_speed_horizon_guardrail_margin_m'),
            diag_speed_horizon_guardrail_horizon_m=speed_horizon_guardrail_diag.get('diag_speed_horizon_guardrail_horizon_m'),
            diag_speed_horizon_guardrail_time_headway_s=speed_horizon_guardrail_diag.get('diag_speed_horizon_guardrail_time_headway_s'),
            diag_speed_horizon_guardrail_margin_buffer_m=speed_horizon_guardrail_diag.get('diag_speed_horizon_guardrail_margin_buffer_m'),
            diag_speed_horizon_guardrail_allowed_speed_mps=speed_horizon_guardrail_diag.get('diag_speed_horizon_guardrail_allowed_speed_mps'),
            diag_speed_horizon_guardrail_target_speed_before_mps=speed_horizon_guardrail_diag.get('diag_speed_horizon_guardrail_target_speed_before_mps'),
            diag_speed_horizon_guardrail_target_speed_after_mps=speed_horizon_guardrail_diag.get('diag_speed_horizon_guardrail_target_speed_after_mps'),
            diag_preclip_abs_mean_0_8m=traj_diag.get('diag_preclip_abs_mean_0_8m'),
            diag_preclip_abs_mean_8_12m=traj_diag.get('diag_preclip_abs_mean_8_12m'),
            diag_preclip_abs_mean_12_20m=traj_diag.get('diag_preclip_abs_mean_12_20m'),
            diag_postclip_x0=traj_diag.get('diag_postclip_x0'),
            diag_postclip_x1=traj_diag.get('diag_postclip_x1'),
            diag_postclip_x2=traj_diag.get('diag_postclip_x2'),
            diag_postclip_abs_mean_0_8m=traj_diag.get('diag_postclip_abs_mean_0_8m'),
            diag_postclip_abs_mean_8_12m=traj_diag.get('diag_postclip_abs_mean_8_12m'),
            diag_postclip_abs_mean_12_20m=traj_diag.get('diag_postclip_abs_mean_12_20m'),
            diag_postclip_near_clip_frac_12_20m=traj_diag.get('diag_postclip_near_clip_frac_12_20m'),
            diag_first_segment_y0_gt_y1_pre=traj_diag.get('diag_first_segment_y0_gt_y1_pre'),
            diag_first_segment_y0_gt_y1_post=traj_diag.get('diag_first_segment_y0_gt_y1_post'),
            diag_inversion_introduced_after_conversion=traj_diag.get('diag_inversion_introduced_after_conversion'),
            diag_far_band_contribution_limited_active=traj_diag.get('diag_far_band_contribution_limited_active'),
            diag_far_band_contribution_limit_start_m=traj_diag.get('diag_far_band_contribution_limit_start_m'),
            diag_far_band_contribution_limit_gain=traj_diag.get('diag_far_band_contribution_limit_gain'),
            diag_far_band_contribution_scale_mean_12_20m=traj_diag.get('diag_far_band_contribution_scale_mean_12_20m'),
            diag_far_band_contribution_limited_frac_12_20m=traj_diag.get('diag_far_band_contribution_limited_frac_12_20m'),
            lane_midpoint_clamp_active=getattr(self, '_lane_midpoint_clamp_active', None),
            lane_midpoint_clamp_dist_m=getattr(self, '_lane_midpoint_clamp_dist_m', None),
            lane_midpoint_clamp_kappa_preview=getattr(self, '_lane_midpoint_clamp_kappa_preview', None),
        )
        
        # Allow ground truth follower to override control command for recording
        if hasattr(self, '_gt_control_override') and self._gt_control_override is not None:
            control_cmd = self._gt_control_override
        
        # Get Unity feedback (if available)
        unity_feedback = None
        if self.bridge:
            try:
                feedback_dict = self.bridge.get_latest_unity_feedback()
                if feedback_dict:
                    from data.formats.data_format import UnityFeedback
                    unity_feedback = UnityFeedback(
                        timestamp=feedback_dict.get('timestamp', timestamp),
                        ground_truth_mode_active=feedback_dict.get('ground_truth_mode_active', False),
                        control_command_received=feedback_dict.get('control_command_received', False),
                        actual_steering_applied=feedback_dict.get('actual_steering_applied'),
                        actual_throttle_applied=feedback_dict.get('actual_throttle_applied'),
                        actual_brake_applied=feedback_dict.get('actual_brake_applied'),
                        chassis_ground_min_clearance_m=feedback_dict.get('chassis_ground_min_clearance_m'),
                        chassis_ground_effective_min_clearance_m=feedback_dict.get(
                            'chassis_ground_effective_min_clearance_m'
                        ),
                        chassis_ground_clearance_m=feedback_dict.get('chassis_ground_clearance_m'),
                        chassis_ground_penetration_m=feedback_dict.get('chassis_ground_penetration_m'),
                        chassis_ground_contact=feedback_dict.get('chassis_ground_contact', False),
                        wheel_grounded_count=feedback_dict.get('wheel_grounded_count'),
                        wheel_colliders_ready=feedback_dict.get('wheel_colliders_ready', False),
                        force_fallback_active=feedback_dict.get('force_fallback_active', False),
                        ground_truth_data_available=feedback_dict.get('ground_truth_data_available', False),
                        ground_truth_reporter_enabled=feedback_dict.get('ground_truth_reporter_enabled', False),
                        path_curvature_calculated=feedback_dict.get('path_curvature_calculated', False),
                        car_controller_mode=feedback_dict.get('car_controller_mode'),
                        av_control_enabled=feedback_dict.get('av_control_enabled', False),
                        unity_frame_count=feedback_dict.get('unity_frame_count'),
                        unity_time=feedback_dict.get('unity_time')
                    )
            except Exception:
                # Unity feedback is optional - don't fail if it's not available
                pass
        
        # Create recording frame
        frame = RecordingFrame(
            timestamp=timestamp,
            frame_id=self.frame_count,
            camera_frame=camera_frame,
            camera_topdown_frame=camera_topdown_frame,
            vehicle_state=vehicle_state,
            control_command=control_cmd,
            perception_output=perception_output,
            trajectory_output=trajectory_output,
            unity_feedback=unity_feedback
        )
        
        t_rec0 = time.perf_counter()
        self.recorder.record_frame(frame)
        rec_ms = (time.perf_counter() - t_rec0) * 1000.0
        control_cmd.perf_hdf5_write_ms = rec_ms
        if isinstance(latency_ctx, dict):
            latency_ctx["perf_hdf5_write_ms"] = float(rec_ms)
    
    def _drain_control_trace_events(self):
        drain = getattr(getattr(self, 'bridge', None), 'drain_control_trace_events', None)
        return drain() if callable(drain) else ''

    def stop(self):
        """Stop AV stack."""
        self.running = False
        # End the declared observation interval before worker/shutdown cleanup.
        detach = getattr(getattr(self, 'bridge', None), 'set_native_observation_sink', None)
        if callable(detach):
            detach(None)
        _coord_route = getattr(self, '_exit_route_runtime', None)
        _close_prediction = getattr(_coord_route, 'close', None)
        if callable(_close_prediction):
            try:
                _close_prediction()
            except Exception as exc:
                logger.warning("Exit prediction worker cleanup failed: %s", exc)
        
        if self.recorder and callable(getattr(self.recorder, 'set_control_trace_tail', None)):
            try:
                final_state = self.bridge.get_latest_vehicle_state() or {}
                self.recorder.set_control_trace_tail(self._drain_control_trace_events(), final_state.get('commandTraceEventsJson') or '')
            except Exception as exc:
                logger.warning("Control trace tail unavailable: %s", exc)

        # CRITICAL: Signal Unity to exit play mode gracefully before stopping
        # This ensures Unity exits play mode when AV stack stops (duration expiry, frame limit, etc.)
        try:
            logger.info("Signaling Unity to exit play mode...")
            self.bridge.signal_shutdown()
        except Exception as e:
            logger.warning(f"Error signaling Unity shutdown: {e}")
        
        if self.recorder:
            logger.info(f"Closing data recorder: {self.recorder.output_file}")
            _provenance = getattr(self.recorder, 'metadata', {}).get("recording_provenance") if isinstance(getattr(self.recorder, 'metadata', None), dict) else None
            if isinstance(_provenance, dict):
                _provenance["run_end_reason"] = getattr(self, '_run_end_reason', '') or "unspecified"
                _provenance["map_odometer_seed"] = getattr(self, '_map_odometer_seed_record', None)
                worker = getattr(getattr(self, 'perception', None), 'mask_prefetch', None)
                if worker is not None and isinstance(getattr(worker, 'timing', None), dict):
                    _provenance["segmentation_timing"] = worker.timing
            self.recorder.close()
            logger.info(f"Recorded {self.frame_count} frames")
            if getattr(self, '_steering_injection_log', None):
                try:
                    _out = Path('data/reports/sysid'); _out.mkdir(parents=True, exist_ok=True)
                    _arr = np.array(self._steering_injection_log, dtype=float)
                    _f = _out / f"injection_{Path(str(self.recorder.output_file)).stem}.npz"
                    np.savez(_f, frame=_arr[:, 0], unity_time=_arr[:, 1], mono=_arr[:, 2], r=_arr[:, 3], steering_sent=_arr[:, 4])
                    logger.warning(f"Steering-injection sidecar written: {_f} ({len(_arr)} frames)")
                except Exception as _e:
                    logger.warning(f"Could not write steering-injection sidecar: {_e}")
        
        logger.info(f"AV Stack stopped (processed {self.frame_count} frames)")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run AV Stack')
    parser.add_argument('--bridge_url', type=str, default='http://localhost:8000',
                       help='Unity bridge server URL')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to trained perception model')
    parser.add_argument('--record', action='store_true', default=True,
                       help='Record data during operation (default: True)')
    parser.add_argument('--no-record', dest='record', action='store_false',
                       help='Disable data recording')
    parser.add_argument('--recording_dir', type=str, default='data/recordings',
                       help='Directory for recordings')
    parser.add_argument('--use-cv', action='store_true',
                       help='Force CV-based perception (override default segmentation)')
    parser.add_argument(
        '--segmentation-checkpoint',
        type=str,
        default='data/segmentation_dataset/checkpoints/segnet_best.pt',
        help='Segmentation checkpoint path (default: segnet_best.pt)',
    )
    parser.add_argument('--max_frames', type=int, default=None,
                       help='Maximum number of frames to process')
    parser.add_argument('--duration', type=float, default=None,
                       help='Maximum duration in seconds (similar to ground_truth_follower.py)')
    parser.add_argument('--duration-clock', choices=('wall','recorded_physics'), default='wall',
                       help='Duration basis; recorded_physics measures the original recorded direct-body interval')
    parser.add_argument('--record-native-observations', action='store_true',
                       help='Record actual decoded native vehicle receipts for independent validation')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to configuration YAML file (default: config/av_stack_config.yaml)')
    parser.add_argument('--track-yaml', type=str, default=None,
                       help='Track YAML path — sets map-based lookahead profile at runtime '
                            '(forwarded automatically from start_av_stack.sh)')
    parser.add_argument('--ego-initial-speed', type=float, default=None,
                       help='Start the drive at this speed, m/s, instead of the track YAML ego_initial_speed_mps (0 = a standing start). '
                            'A value that differs from the YAML marks the recording as an experiment (T-CAP-ROLLING-START)')
    parser.add_argument('--start-distance', type=float, default=None,
                       help='What the launcher told the PLAYER (forwarded by start_av_stack.sh): a start moved from the track YAML start_distance '
                            'marks the recording as an experiment. The stack does not move the car')
    parser.add_argument('--start-t', type=float, default=None, help='As --start-distance, for the launcher option --start-t')
    parser.add_argument('--start-random', type=str, default=None, help='As --start-distance, for the launcher option --start-random')
    parser.add_argument(
        '--profile-cprofile',
        nargs='?',
        const='',
        default=None,
        metavar='OUT.prof',
        help=(
            'Run stack under cProfile and write binary stats to OUT.prof. '
            'If flag is given without a path, uses '
            'RECORDING_DIR/av_stack_cprofile_<UTC_ts>.prof. '
            'Inspect: python -m pstats OUT.prof  then  sort cumulative  /  stats 40'
        ),
    )

    args = parser.parse_args()

    use_segmentation = not args.use_cv
    if use_segmentation and not Path(args.segmentation_checkpoint).exists():
        parser.error(
            f"Segmentation checkpoint not found: {args.segmentation_checkpoint}. "
            "Provide --segmentation-checkpoint or run with --use-cv."
        )
    
    # Create and run AV stack
    av_stack = AVStack(
        bridge_url=args.bridge_url,
        model_path=args.model_path,
        record_data=args.record,
        config_path=args.config,
        recording_dir=args.recording_dir,
        use_segmentation=use_segmentation,
        segmentation_model_path=args.segmentation_checkpoint,
        track_yaml_path=args.track_yaml,
        ego_initial_speed_mps=args.ego_initial_speed,
        start_position_option={"distance": args.start_distance, "t": args.start_t, "random": args.start_random},
    )

    prof_out = getattr(args, 'profile_cprofile', None)
    if prof_out is not None:
        from datetime import datetime, timezone

        out_path = (prof_out or '').strip()
        if not out_path:
            ts = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
            out_path = str(Path(args.recording_dir) / f'av_stack_cprofile_{ts}.prof')
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        import cProfile

        pr = cProfile.Profile()
        pr.enable()
        try:
            av_stack.run(max_frames=args.max_frames, duration=args.duration, duration_clock=args.duration_clock, record_native_observations=args.record_native_observations)
        finally:
            pr.disable()
            pr.dump_stats(str(out_p))
        logger.info(
            'cProfile stats written to %s — inspect: python -m pstats %s',
            out_p,
            out_p,
        )
    else:
        av_stack.run(max_frames=args.max_frames, duration=args.duration, duration_clock=args.duration_clock, record_native_observations=args.record_native_observations)



# ── T-CAP-MULTILANE-HIGHWAY Phase 3 (2026-11-12): the lane-change reference PATH, read by every lateral writer ───────────────────
# A lane change moves the controller's reference along a quintic path (av_stack/lane_change_reference.py). The path hands the writers
# three quantities — offset, heading and curvature — through these helpers, so the camera writer, the inter-frame writer and Stanley
# (the crossfade partner) track ONE moving path. Module functions (not methods): the reference helpers are unit-tested on bare
# namespaces (tests/test_lane_reference_hand_off.py, test_lmpc_heading_source.py).
def _camera_lane_mode(owner) -> bool:
    config = getattr(owner, 'config', None)
    return isinstance(config, dict) and str((config.get('trajectory') or {}).get('lane_reference_source', '')) == 'camera_lane_map_context'


def _lane_change_vsd_time(vehicle_state_dict) -> Optional[float]:
    try:
        t = float(vehicle_state_dict.get('_lane_feedback_physics_time_s', vehicle_state_dict.get('unityTime', vehicle_state_dict.get('unity_time'))))
    except (TypeError, ValueError):
        return None
    return t if np.isfinite(t) else None


def _pad_lane_table(values, n: int = 4, fill: float = -1.0) -> np.ndarray:
    """Phase 4 (2026-11-14): a per-lane list from Unity (length = lane count) padded / truncated to a fixed-width float32 row (-1 = none / no lane)."""
    out = np.full(n, fill, dtype=np.float32)
    try:
        for i, v in enumerate(list(values or [])[:n]):
            out[i] = float(v)
    except (TypeError, ValueError):
        pass
    return out


MAP_ODOMETER_TELEPORT_FIXED_M = 5.0
MAP_ODOMETER_TELEPORT_CAP_M = 50.0


def map_odometer_teleport_bound_m(speed_mps, dt_s, mode: str = "fixed_5m") -> float:
    """The longest position step the map odometer accepts as driving; a longer one is a teleport (reset, editor jump) and is skipped.
    `fixed_5m` (legacy) drops a Unity hitch at speed: 0.52 s at 12 m/s is a 6.2 m step (T-ODOMETER-TELEPORT-GUARD-HITCH, odometer − GT −7.4 m).
    `kinematic`: what the car can have driven since the last update, max(5 m, 1.5·|v|·dt + 1 m), capped at 50 m — identical to the legacy bound
    on every frame shorter than (5 − 1) / (1.5·v) (0.22 s at 12 m/s)."""
    if str(mode) != "kinematic":
        return MAP_ODOMETER_TELEPORT_FIXED_M
    try:
        v, dt = abs(float(speed_mps)), float(dt_s)
    except (TypeError, ValueError):
        return MAP_ODOMETER_TELEPORT_FIXED_M
    if not (math.isfinite(v) and math.isfinite(dt)) or dt <= 0.0:
        return MAP_ODOMETER_TELEPORT_FIXED_M
    return min(MAP_ODOMETER_TELEPORT_CAP_M, max(MAP_ODOMETER_TELEPORT_FIXED_M, 1.5 * v * dt + 1.0))


def plan_view_station_m(station_3d_m, grade_table) -> Optional[float]:
    """Unity's station is the 3-D path length (TrackBuilder raises each sample by grade·d); the map and its odometer are PLAN-VIEW (a YAML `length` and
    radius·angle are horizontal). `grade_table` is the track's (plan length, grade) per segment: each 3-D metre on a grade g is 1/√(1 + g²) plan metres —
    2.4 m over 4 km of a 3.5 % climb. A flat track, or no table, returns the station unchanged; an unreadable station returns None."""
    try:
        s = float(station_3d_m)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(s):
        return None
    if s < 0.0 or not grade_table:
        return s
    plan = 0.0
    for seg_len, grade in grade_table:
        stretch = math.sqrt(1.0 + float(grade) ** 2)
        if s <= float(seg_len) * stretch:
            return plan + s / stretch
        s -= float(seg_len) * stretch
        plan += float(seg_len)
    return plan + s


def map_odometer_seed_m(declared_start_m, gt_station_m, total_length_m, sample_spacing_m=1.0, loop: bool = True,
                        mode: str = "track_yaml") -> Tuple[float, str]:
    """The station the map odometer starts from, and the source that gave it ("track_yaml" | "gt_station").
    `track_yaml` (legacy): the track YAML's `start_distance`, wherever Unity put the car. The launcher's `--start-distance` / `--start-t` /
    `--start-random` reach the player only, so a moved start left every map lookup offset by the move for the whole run
    (T-START-DISTANCE-ODOMETER-SEED: I-79 sections started at 62 m indexed the map 52 m behind for 4.5 km and never reached the geometry stop).
    `gt_station_first_frame`: the declared start is kept while Unity's station on the first frame agrees with it to the station's resolution — half
    a path sample, which a nearest-vertex station cannot resolve, so an unmoved start is bit-identical; otherwise the measurement is the seed. A
    missing, non-finite or off-path station (absent before the 2026-11-16 player, −1 before Unity's first ground-truth update) keeps the declared start."""
    declared = float(declared_start_m)
    if str(mode) != "gt_station_first_frame":
        return declared, "track_yaml"
    try:
        gt, total, spacing = float(gt_station_m), float(total_length_m), abs(float(sample_spacing_m))
    except (TypeError, ValueError):
        return declared, "track_yaml"
    if not (math.isfinite(gt) and math.isfinite(total) and math.isfinite(spacing)) or total <= 0.0 or gt < 0.0 or gt > total + spacing:
        return declared, "track_yaml"
    d = gt - declared
    if loop:
        d = (d + 0.5 * total) % total - 0.5 * total
    if abs(d) <= 0.5 * spacing:
        return declared, "track_yaml"
    return gt, "gt_station"


def signed_longitudinal_speed(vehicle_state_dict: dict) -> Optional[float]:
    """Unity's rigidbody velocity projected on the car's forward axis (m/s, + forward) — the speed with a DIRECTION. `speed` is |velocity|, so a car
    rolling backwards reads as moving forward (T-G2-ROLLBACK-UNSIGNED-SPEED). Unity forward = rotation · (0, 0, 1). None when the state lacks either."""
    vel = vehicle_state_dict.get('velocity'); rot = vehicle_state_dict.get('rotation')
    if not isinstance(vel, dict) or not isinstance(rot, dict):
        return None
    try:
        x, y, z, w = (float(rot.get(k, d)) for k, d in (('x', 0.0), ('y', 0.0), ('z', 0.0), ('w', 1.0)))
        fwd = (2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y))
        v = float(vel.get('x', 0.0)) * fwd[0] + float(vel.get('y', 0.0)) * fwd[1] + float(vel.get('z', 0.0)) * fwd[2]
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


ROLLBACK_SPEED_MPS = 0.05     # signed speed below −this = rolling backwards (rigidbody velocity, noise-free)


def planner_grade_offset_mps2(grade_rad: float, gain: float, enabled: bool) -> float:
    """The grade term the speed planner adds to its acceleration REFERENCE (T-LONG-GRADE-HUNT, 2026-11-20). The reference is kinematic
    (the inner loop compares it with the measured acceleration) and `LongitudinalController` already adds 9.81·sin θ·grade_ff_gain as its throttle
    feed-forward, so the legacy term counted gravity twice: on I-79's 3.5 % climb the car alternated throttle and brake at ≈ 0.9 Hz and braked on
    28 % of climb frames (harness: the same 39 % / 30 % split; one term: throttle 99 %, brake 0 %). `enabled` = the legacy double count — still the
    base: the single term was NOT promoted on 2026-11-20 (clean on I-79, but hill_highway's 5 % descent kept hunting at grade_ff_gain 1.8)."""
    if not enabled or abs(grade_rad) <= 0.001:
        return 0.0
    return 9.81 * math.sin(grade_rad) * gain


def resolve_track_map_path(track_name: str, track_yaml_path: Optional[str] = None) -> Optional[Path]:
    """The track YAML that is the run's map: the launched `--track-yaml` when it exists, else tracks/<name>.yml, else tracks/scenarios/<name>.yml
    (the legacy name lookup, kept for runs launched by config name). None when nothing is found."""
    if track_yaml_path and Path(track_yaml_path).exists():
        return Path(track_yaml_path)
    tracks_root = Path(__file__).resolve().parent.parent / "tracks"
    for cand in (tracks_root / f"{track_name}.yml", tracks_root / "scenarios" / f"{track_name}.yml"):
        if cand.exists():
            return cand
    return None


def track_ego_initial_speed_mps(track_yaml_path: Optional[str]) -> float:
    """The ego's spawn speed a scenario declares (track YAML `ego_initial_speed_mps`, T-CAP-ROLLING-START); 0.0 = a standing start."""
    if not track_yaml_path:
        return 0.0
    try:
        import yaml as _yaml
        with open(track_yaml_path, 'r') as _fh:
            v = float((_yaml.safe_load(_fh) or {}).get('ego_initial_speed_mps', 0.0) or 0.0)
    except Exception:
        return 0.0
    return v if np.isfinite(v) and v > 0.0 else 0.0


def resolve_ego_initial_speed(track_yaml_path: Optional[str], launch_option: Optional[float]) -> Tuple[float, str]:
    """The run's rolling-start speed and where it came from: the scenario's own key (`track_yaml`), or the launch option when it CHANGES that
    value (`launch_option` — an experiment arm, T-CAP-ROLLING-START 2026-11-25). 0.0 = a standing start."""
    declared = track_ego_initial_speed_mps(track_yaml_path)
    if launch_option is None:
        return declared, "track_yaml"
    try:
        v = float(launch_option)
    except (TypeError, ValueError):
        return declared, "track_yaml"
    v = v if np.isfinite(v) and v > 0.0 else 0.0
    return v, ("launch_option" if abs(v - declared) > 1e-9 else "track_yaml")


def resolve_start_position_source(track_yaml_path: Optional[str], launch_option: Optional[dict]) -> str:
    """Where the run's START POINT came from: the track file (`track_yaml`), or the launcher's `--start-distance` / `--start-t` / `--start-random`
    when one MOVES it (`launch_option` — an experiment recording, like a changed start speed: a run that did not start where its track file says is
    not that track's sample, 2026-11-25). An option that repeats the file's own value moves nothing. The measured seed
    (`recording_provenance.map_odometer_seed`) cannot stand in for this: a rolling start reads a metre past an unmoved start on its first frame."""
    opt = launch_option if isinstance(launch_option, dict) else {}
    declared: dict = {}
    if track_yaml_path:
        try:
            import yaml as _yaml
            with open(track_yaml_path, 'r') as _fh:
                declared = _yaml.safe_load(_fh) or {}
        except Exception:
            declared = {}
    if not isinstance(declared, dict):
        declared = {}

    def _num(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if np.isfinite(v) else None

    if str(opt.get("random") or "").strip().lower() in ("true", "1", "yes"):
        return "launch_option"
    t, t_declared = _num(opt.get("t")), _num(declared.get("start_t"))
    if t is not None and (t_declared is None or abs(t - t_declared) > 1e-9):
        return "launch_option"
    d, d_declared = _num(opt.get("distance")), _num(declared.get("start_distance"))
    if d is not None and ((d_declared is None and t_declared) or abs(d - (d_declared or 0.0)) > 1e-6):
        return "launch_option"
    return "track_yaml"


def _lane_change_station(owner, vehicle_state_dict) -> Optional[float]:
    """The path's parameter for this frame: the distance travelled since the behaviour layer started counting (`_lane_change_u`, advanced
    once per camera frame), extrapolated by speed × elapsed Unity time for a fresher state (the inter-frame writer). None = no station."""
    if getattr(owner,'_exit_route_runtime',None) is not None:
        snapshot=getattr(owner,'_camera_lane_snapshot',{})
        if not snapshot.get('local_candidate_eligible'):return None
        return float(snapshot['mean'][0])
    u = getattr(owner, '_lane_change_u', None)
    if u is None:
        return None
    t = _lane_change_vsd_time(vehicle_state_dict)
    t_u = getattr(owner, '_lane_change_u_time', None)
    if t is None or t_u is None or not np.isfinite(float(t_u)):
        return float(u)
    v = float(vehicle_state_dict.get('speed', 0.0) or 0.0)
    return float(u) + max(0.0, min(t - float(t_u), 0.5)) * max(v, 0.0)


def _lane_change_path_offset(path, vehicle_state_dict, u: Optional[float]) -> Optional[float]:
    """A committed path keeps its origin through station revisions; idle after completion."""
    if path is None or u is None or path.finished(u):
        return None
    return float(path.offset(max(float(u), path.u0)))


def _lane_change_path_heading_rad(path, vehicle_state_dict, u: Optional[float]) -> float:
    """The path's heading relative to the road tangent (+right, Unity's headingDeltaDeg sign) at station u; 0 when idle."""
    if path is None or u is None or path.finished(u):
        return 0.0
    return float(path.heading_rad(max(float(u), path.u0)))


def _lane_change_path_curvature(path, vehicle_state_dict, u: Optional[float]) -> float:
    """The path's curvature (+left, the orchestrator's convention) at station u; 0 when idle."""
    if path is None or u is None or path.finished(u):
        return 0.0
    return float(path.curvature(max(float(u), path.u0)))


if __name__ == "__main__":
    main()
