"""
Trajectory planning inference pipeline.
"""

from typing import List, Optional, Dict, Any
import numpy as np
import logging

from .models.trajectory_planner import (
    RuleBasedTrajectoryPlanner, MLTrajectoryPlanner, Trajectory
)

logger = logging.getLogger(__name__)


class TrajectoryPlanningInference:
    """Trajectory planning inference pipeline."""
    
    def __init__(self, planner_type: str = "rule_based", **kwargs):
        """
        Initialize trajectory planning inference.
        
        Args:
            planner_type: Type of planner ("rule_based" or "ml")
            **kwargs: Additional arguments for planner (image_width, image_height, etc.)
        """
        # Extract smoothing parameters before passing to planner
        reference_smoothing = kwargs.pop('reference_smoothing', 0.85)
        lane_smoothing_alpha = kwargs.pop('lane_smoothing_alpha', 0.7)  # NEW: Lane coefficient smoothing
        center_spline_enabled = kwargs.pop('center_spline_enabled', False)
        center_spline_degree = kwargs.pop('center_spline_degree', 2)
        center_spline_samples = kwargs.pop('center_spline_samples', 20)
        center_spline_alpha = kwargs.pop('center_spline_alpha', 0.7)
        lane_position_smoothing_alpha = kwargs.pop('lane_position_smoothing_alpha', 0.1)
        ref_point_jump_clamp_x = kwargs.pop('ref_point_jump_clamp_x', 0.0)
        ref_point_jump_clamp_heading = kwargs.pop('ref_point_jump_clamp_heading', 0.0)
        reference_x_max_abs = kwargs.pop('reference_x_max_abs', 0.0)
        target_lane = kwargs.pop('target_lane', 'center')
        target_lane_width_m = kwargs.pop('target_lane_width_m', 0.0)
        ref_sign_flip_threshold = kwargs.pop('ref_sign_flip_threshold', 0.0)
        ref_x_rate_limit = kwargs.pop('ref_x_rate_limit', 0.0)
        ref_x_rate_limit_turn_heading_min_abs_rad = kwargs.pop(
            'ref_x_rate_limit_turn_heading_min_abs_rad',
            0.08,
        )
        ref_x_rate_limit_turn_scale_max = kwargs.pop(
            'ref_x_rate_limit_turn_scale_max',
            2.5,
        )
        ref_sign_flip_disable_on_turn = kwargs.pop('ref_sign_flip_disable_on_turn', True)
        ref_sign_flip_disable_heading_min_abs_rad = kwargs.pop(
            'ref_sign_flip_disable_heading_min_abs_rad',
            0.03,
        )
        ref_x_rate_limit_precurve_enabled = kwargs.pop('ref_x_rate_limit_precurve_enabled', True)
        ref_x_rate_limit_precurve_heading_min_abs_rad = kwargs.pop(
            'ref_x_rate_limit_precurve_heading_min_abs_rad',
            0.03,
        )
        ref_x_rate_limit_precurve_scale_max = kwargs.pop(
            'ref_x_rate_limit_precurve_scale_max',
            4.0,
        )
        multi_lookahead_enabled = kwargs.pop('multi_lookahead_enabled', False)
        multi_lookahead_far_scale = kwargs.pop('multi_lookahead_far_scale', 1.5)
        multi_lookahead_blend_alpha = kwargs.pop('multi_lookahead_blend_alpha', 0.35)
        multi_lookahead_curvature_threshold = kwargs.pop('multi_lookahead_curvature_threshold', 0.01)
        multi_lookahead_curve_heading_smoothing_alpha = kwargs.pop(
            'multi_lookahead_curve_heading_smoothing_alpha',
            reference_smoothing,
        )
        multi_lookahead_curve_heading_min_abs_rad = kwargs.pop(
            'multi_lookahead_curve_heading_min_abs_rad',
            0.05,
        )
        traj_heading_zero_gate_center_a_on_abs_max = kwargs.pop(
            'traj_heading_zero_gate_center_a_on_abs_max',
            0.004,
        )
        traj_heading_zero_gate_center_a_off_abs_max = kwargs.pop(
            'traj_heading_zero_gate_center_a_off_abs_max',
            0.008,
        )
        traj_heading_zero_gate_heading_on_abs_rad = kwargs.pop(
            'traj_heading_zero_gate_heading_on_abs_rad',
            np.radians(2.0),
        )
        traj_heading_zero_gate_heading_off_abs_rad = kwargs.pop(
            'traj_heading_zero_gate_heading_off_abs_rad',
            np.radians(3.5),
        )
        traj_heading_zero_gate_curvature_preview_off_threshold = kwargs.pop(
            'traj_heading_zero_gate_curvature_preview_off_threshold',
            0.002,
        )
        traj_heading_zero_gate_release_far_preview_enabled = kwargs.pop(
            'traj_heading_zero_gate_release_far_preview_enabled',
            True,
        )
        traj_heading_zero_gate_far_preview_phase_min = kwargs.pop(
            'traj_heading_zero_gate_far_preview_phase_min',
            0.06,
        )
        traj_heading_zero_gate_release_on_scheduler_entry_commit = kwargs.pop(
            'traj_heading_zero_gate_release_on_scheduler_entry_commit',
            True,
        )
        traj_heading_zero_gate_time_to_curve_release_s = kwargs.pop(
            'traj_heading_zero_gate_time_to_curve_release_s',
            1.35,
        )
        traj_heading_zero_gate_proportional_enabled = kwargs.pop(
            'traj_heading_zero_gate_proportional_enabled',
            False,
        )
        direct_reference_curvature_gain = kwargs.pop(
            'direct_reference_curvature_gain',
            1.0,
        )

        # T-LONG-REFERENCE-VELOCITY-CONFIDENCE-DERATE (2026-11-15): False when the lateral reference is not perception (see confidence_speed_scaling_enabled)
        self.confidence_speed_scaling_enabled = bool(kwargs.pop('confidence_speed_scaling_enabled', True))
        # A3: Curvature-aware smoothing parameters
        smoothing_alpha_curve_reduction = kwargs.pop('smoothing_alpha_curve_reduction', 0.15)
        ref_x_rate_limit_curvature_min = kwargs.pop('ref_x_rate_limit_curvature_min', 0.003)
        ref_x_rate_limit_curvature_scale_max = kwargs.pop('ref_x_rate_limit_curvature_scale_max', 3.0)

        if planner_type == "rule_based":
            # Pass lane smoothing to planner
            kwargs['lane_smoothing_alpha'] = lane_smoothing_alpha
            kwargs['center_spline_enabled'] = center_spline_enabled
            kwargs['center_spline_degree'] = center_spline_degree
            kwargs['center_spline_samples'] = center_spline_samples
            kwargs['center_spline_alpha'] = center_spline_alpha
            # Extract camera offset if provided
            camera_offset_x = kwargs.pop('camera_offset_x', 0.0)
            kwargs['camera_offset_x'] = camera_offset_x
            # Extract distance scaling factor if provided
            distance_scaling_factor = kwargs.pop('distance_scaling_factor', 0.875)
            kwargs['distance_scaling_factor'] = distance_scaling_factor
            kwargs['direct_reference_curvature_gain'] = direct_reference_curvature_gain
            self.planner = RuleBasedTrajectoryPlanner(**kwargs)
        elif planner_type == "ml":
            self.planner = MLTrajectoryPlanner(**kwargs)
        else:
            raise ValueError(f"Unknown planner type: {planner_type}")
        
        # Store smoothing parameter for reference point smoothing
        self.reference_smoothing_alpha = reference_smoothing
        self.lane_position_smoothing_alpha = float(np.clip(lane_position_smoothing_alpha, 0.0, 1.0))
        self.ref_point_jump_clamp_x = float(np.clip(ref_point_jump_clamp_x, 0.0, 5.0))
        self.ref_point_jump_clamp_heading = float(np.clip(ref_point_jump_clamp_heading, 0.0, 1.0))
        self.reference_x_max_abs = float(np.clip(reference_x_max_abs, 0.0, 10.0))
        self.target_lane = str(target_lane).lower()
        self.target_lane_width_m = float(np.clip(target_lane_width_m, 0.0, 10.0))
        self.ref_sign_flip_threshold = float(np.clip(ref_sign_flip_threshold, 0.0, 1.0))
        self.ref_x_rate_limit = float(np.clip(ref_x_rate_limit, 0.0, 1.0))
        self.ref_x_rate_limit_turn_heading_min_abs_rad = float(
            np.clip(ref_x_rate_limit_turn_heading_min_abs_rad, 0.0, 1.5)
        )
        self.ref_x_rate_limit_turn_scale_max = float(
            np.clip(ref_x_rate_limit_turn_scale_max, 1.0, 6.0)
        )
        self.ref_sign_flip_disable_on_turn = bool(ref_sign_flip_disable_on_turn)
        self.ref_sign_flip_disable_heading_min_abs_rad = float(
            np.clip(ref_sign_flip_disable_heading_min_abs_rad, 0.0, 1.0)
        )
        self.ref_x_rate_limit_precurve_enabled = bool(ref_x_rate_limit_precurve_enabled)
        self.ref_x_rate_limit_precurve_heading_min_abs_rad = float(
            np.clip(ref_x_rate_limit_precurve_heading_min_abs_rad, 0.0, 1.0)
        )
        self.ref_x_rate_limit_precurve_scale_max = float(
            np.clip(ref_x_rate_limit_precurve_scale_max, 1.0, 8.0)
        )
        self.multi_lookahead_enabled = bool(multi_lookahead_enabled)
        self.multi_lookahead_far_scale = float(np.clip(multi_lookahead_far_scale, 1.0, 3.0))
        self.multi_lookahead_blend_alpha = float(np.clip(multi_lookahead_blend_alpha, 0.0, 1.0))
        self.multi_lookahead_curvature_threshold = float(
            np.clip(multi_lookahead_curvature_threshold, 0.0, 0.1)
        )
        self.multi_lookahead_curve_heading_smoothing_alpha = float(
            np.clip(multi_lookahead_curve_heading_smoothing_alpha, 0.0, 0.99)
        )
        self.multi_lookahead_curve_heading_min_abs_rad = float(
            np.clip(multi_lookahead_curve_heading_min_abs_rad, 0.0, 1.0)
        )
        self.traj_heading_zero_gate_center_a_on_abs_max = float(
            np.clip(traj_heading_zero_gate_center_a_on_abs_max, 0.0, 0.1)
        )
        self.traj_heading_zero_gate_center_a_off_abs_max = float(
            np.clip(
                max(
                    traj_heading_zero_gate_center_a_off_abs_max,
                    self.traj_heading_zero_gate_center_a_on_abs_max,
                ),
                0.0,
                0.2,
            )
        )
        self.traj_heading_zero_gate_heading_on_abs_rad = float(
            np.clip(traj_heading_zero_gate_heading_on_abs_rad, 0.0, 1.0)
        )
        self.traj_heading_zero_gate_heading_off_abs_rad = float(
            np.clip(
                max(
                    traj_heading_zero_gate_heading_off_abs_rad,
                    self.traj_heading_zero_gate_heading_on_abs_rad,
                ),
                0.0,
                1.2,
            )
        )
        self.traj_heading_zero_gate_curvature_preview_off_threshold = float(
            np.clip(traj_heading_zero_gate_curvature_preview_off_threshold, 0.0, 0.1)
        )
        self.traj_heading_zero_gate_release_far_preview_enabled = bool(
            traj_heading_zero_gate_release_far_preview_enabled
        )
        self.traj_heading_zero_gate_far_preview_phase_min = float(
            np.clip(traj_heading_zero_gate_far_preview_phase_min, 0.0, 1.0)
        )
        self.traj_heading_zero_gate_release_on_scheduler_entry_commit = bool(
            traj_heading_zero_gate_release_on_scheduler_entry_commit
        )
        self.traj_heading_zero_gate_time_to_curve_release_s = float(
            max(0.0, traj_heading_zero_gate_time_to_curve_release_s)
        )
        self.traj_heading_zero_gate_proportional_enabled = bool(
            traj_heading_zero_gate_proportional_enabled
        )
        # Map-based preview curvature passed from orchestrator each frame; used to release
        # the heading-zero gate early when a curve is imminent even before the lane
        # polynomial or vehicle heading has reached the hysteretic off-threshold.
        self._map_preview_curvature_abs: float = 0.0
        self._heading_gate_local_gate_weight: float = 0.0
        
        # NEW: Solution 5 - Reference Point Smoothing with Bias Compensation
        # Track smoothed reference point bias for compensation
        self.smoothed_bias_history = []  # History of smoothed reference point biases
        self.smoothed_bias_history_size = 30  # Track last 30 frames
        self.bias_compensation_threshold = 0.02  # 2cm persistent bias triggers compensation
        
        # Track last timestamp for time gap detection
        self.last_timestamp = None
        self.bias_compensation_persistence = 15  # Need 15 frames of persistent bias
        # FIXED: Relaxed std threshold from 0.05 to 0.06m to match current variance (0.0545m)
        # This allows adaptive corrections to trigger even with higher variance
        self.bias_compensation_std_threshold = 0.06  # Allow higher variance (was 0.05, current = 0.0545m)
        
        # For reference point smoothing
        self.last_smoothed_ref_point = None
        self.ref_debug_counter = 0
        self.last_reference_diagnostics: Dict[str, float] = {}
        self.heading_zero_gate_active = False
        self.heading_zero_gate_weight = 0.0
        # Per-frame curve context from orchestrator (heading-zero gate release helpers).
        self._heading_gate_curve_preview_far_upcoming: bool = False
        self._heading_gate_curve_preview_far_phase: float = 0.0
        self._heading_gate_curve_phase_state: str = "STRAIGHT"
        self._heading_gate_time_to_curve_s: Optional[float] = None

        # A2: Lane center history for heading estimation when lane_coeffs unavailable
        self._center_x_history: list = []
        self._center_x_history_max = 5

        # A3: Curvature-aware smoothing and rate limiting
        self._smoothing_alpha_curve_reduction = float(smoothing_alpha_curve_reduction)
        self._ref_x_rate_limit_curvature_min = float(ref_x_rate_limit_curvature_min)
        self._ref_x_rate_limit_curvature_scale_max = float(ref_x_rate_limit_curvature_scale_max)
        self._last_curvature: float = 0.0

        self._curvature_increasing_frames: int = 0
        self._last_raw_x: float = 0.0
        self._raw_x_rate_history: list = []
        self._raw_x_rate_history_max: int = 5

    @staticmethod
    def _heading_gate_smoothstep(value: float, low: float, high: float) -> float:
        """Smoothstep 0→1 as value goes from low→high."""
        if high <= low:
            return 1.0 if value >= low else 0.0
        t = max(0.0, min(1.0, (value - low) / (high - low)))
        return t * t * (3.0 - 2.0 * t)

    def _update_heading_zero_gate(
        self,
        lane_coeffs: Optional[List[Optional[np.ndarray]]],
        raw_heading_rad: float,
    ) -> float:
        """Straightness gate — proportional or binary mode.

        Proportional mode: returns continuous weight 0.0 (curve) to 1.0 (straight).
        Binary mode (legacy): returns 0.0 or 1.0.
        """
        center_a_abs = np.nan
        if lane_coeffs is not None:
            valid_lanes = [coeffs for coeffs in lane_coeffs if coeffs is not None]
            if len(valid_lanes) >= 2:
                c0 = np.asarray(valid_lanes[0], dtype=np.float64).reshape(-1)
                c1 = np.asarray(valid_lanes[1], dtype=np.float64).reshape(-1)
                if c0.size >= 1 and c1.size >= 1 and np.isfinite(c0[0]) and np.isfinite(c1[0]):
                    center_a_abs = abs(0.5 * (float(c0[0]) + float(c1[0])))

        heading_abs = abs(float(raw_heading_rad)) if np.isfinite(float(raw_heading_rad)) else np.nan

        if self.traj_heading_zero_gate_proportional_enabled:
            # Proportional mode: continuous weight replaces binary gate.
            # Smoothstep on heading: 1.0 when heading < on_threshold, 0.0 when > off_threshold
            heading_weight = 1.0 - self._heading_gate_smoothstep(
                heading_abs if np.isfinite(heading_abs) else 1.0,
                self.traj_heading_zero_gate_heading_on_abs_rad,
                self.traj_heading_zero_gate_heading_off_abs_rad,
            )
            # Smoothstep on center_a: same pattern
            if np.isfinite(center_a_abs):
                center_a_weight = 1.0 - self._heading_gate_smoothstep(
                    center_a_abs,
                    self.traj_heading_zero_gate_center_a_on_abs_max,
                    self.traj_heading_zero_gate_center_a_off_abs_max,
                )
            else:
                center_a_weight = 0.0

            straight_confidence = heading_weight * center_a_weight

            # Curve proximity: local_gate_weight (speed-adaptive, lag-free)
            curve_proximity = max(0.0, min(1.0, float(self._heading_gate_local_gate_weight)))

            gate_weight = straight_confidence * (1.0 - curve_proximity)
            gate_weight = max(0.0, min(1.0, gate_weight))

            self.heading_zero_gate_weight = gate_weight
            self.heading_zero_gate_active = gate_weight > 0.5
            return gate_weight

        # Legacy binary mode (unchanged)
        active = bool(self.heading_zero_gate_active)
        if active:
            sched = str(self._heading_gate_curve_phase_state or "STRAIGHT").strip().upper()
            release_sched = (
                self.traj_heading_zero_gate_release_on_scheduler_entry_commit
                and sched in {"ENTRY", "COMMIT"}
            )
            release_far = self.traj_heading_zero_gate_release_far_preview_enabled and (
                self._heading_gate_curve_preview_far_upcoming
                or self._heading_gate_curve_preview_far_phase
                >= self.traj_heading_zero_gate_far_preview_phase_min
            )
            release_ttc = False
            ttc_lim = float(self.traj_heading_zero_gate_time_to_curve_release_s)
            if ttc_lim > 0.0 and self._heading_gate_time_to_curve_s is not None:
                ttc = float(self._heading_gate_time_to_curve_s)
                if np.isfinite(ttc) and ttc <= ttc_lim:
                    release_ttc = True
            if (
                (np.isfinite(center_a_abs) and center_a_abs > self.traj_heading_zero_gate_center_a_off_abs_max)
                or (np.isfinite(heading_abs) and heading_abs > self.traj_heading_zero_gate_heading_off_abs_rad)
                or (self._map_preview_curvature_abs > self.traj_heading_zero_gate_curvature_preview_off_threshold)
                or release_sched
                or release_far
                or release_ttc
            ):
                active = False
        else:
            if (
                np.isfinite(center_a_abs)
                and np.isfinite(heading_abs)
                and center_a_abs < self.traj_heading_zero_gate_center_a_on_abs_max
                and heading_abs < self.traj_heading_zero_gate_heading_on_abs_rad
            ):
                active = True

        self.heading_zero_gate_active = active
        self.heading_zero_gate_weight = 1.0 if active else 0.0
        return active

    def _compute_target_ref_from_coeffs(
        self,
        lane_coeffs: List[Optional[np.ndarray]],
        lookahead: float,
    ) -> Optional[Dict[str, float]]:
        """Compute a target-lane reference from lane coefficients at a lookahead distance."""
        valid_lanes = [coeffs for coeffs in lane_coeffs if coeffs is not None]
        if len(valid_lanes) < 2:
            return None

        lane1 = valid_lanes[0]
        lane2 = valid_lanes[1]
        image_height = getattr(self.planner, "image_height", 480.0)
        y_eval = float(image_height) - 1.0
        lane1_x = float(np.polyval(lane1, y_eval))
        lane2_x = float(np.polyval(lane2, y_eval))
        if lane1_x < lane2_x:
            left_coeffs, right_coeffs = lane1, lane2
        else:
            left_coeffs, right_coeffs = lane2, lane1

        if not hasattr(self.planner, "pixel_to_meter_y"):
            return None
        pixel_to_meter_y = float(self.planner.pixel_to_meter_y)
        if pixel_to_meter_y <= 0.0:
            return None
        y_image = float(image_height) - (float(lookahead) / pixel_to_meter_y)
        y_image = max(0.0, min(float(image_height) - 1.0, y_image))

        left_x_image = float(np.polyval(left_coeffs, y_image))
        right_x_image = float(np.polyval(right_coeffs, y_image))

        left_x_vehicle, _ = self.planner._convert_image_to_vehicle_coords(
            left_x_image, y_image, lookahead_distance=lookahead
        )
        right_x_vehicle, _ = self.planner._convert_image_to_vehicle_coords(
            right_x_image, y_image, lookahead_distance=lookahead
        )

        lane_width = right_x_vehicle - left_x_vehicle
        use_target_width = self.target_lane_width_m > 0.0
        if lane_width <= 0.0:
            center_x = (left_x_vehicle + right_x_vehicle) / 2.0
        elif self.target_lane == "right":
            if use_target_width:
                center_x = right_x_vehicle - (self.target_lane_width_m * 0.5)
            else:
                center_x = left_x_vehicle + (0.75 * lane_width)
        elif self.target_lane == "left":
            if use_target_width:
                center_x = left_x_vehicle + (self.target_lane_width_m * 0.5)
            else:
                center_x = left_x_vehicle + (0.25 * lane_width)
        else:
            center_x = (left_x_vehicle + right_x_vehicle) / 2.0

        heading = 0.0
        curvature = 0.0
        direct_ref = self.planner.compute_reference_point_direct(
            left_coeffs, right_coeffs, lookahead
        )
        if direct_ref is not None:
            heading = direct_ref.get("heading", 0.0)
            curvature = direct_ref.get("curvature", 0.0)

        return {
            "x": float(center_x),
            "y": float(lookahead),
            "heading": float(heading),
            "velocity": float(self.planner.target_speed),
            "curvature": float(curvature),
        }

    def get_curvature_at_lookahead(
        self,
        lane_coeffs: Optional[List[Optional[np.ndarray]]],
        lookahead: float,
    ) -> Optional[float]:
        """Return curvature at lookahead using lane coefficients (if available)."""
        if lane_coeffs is None:
            return None
        ref = self._compute_target_ref_from_coeffs(lane_coeffs, lookahead)
        if ref is None:
            return None
        return float(ref.get("curvature", 0.0))

    def get_curve_context(
        self,
        lane_coeffs: Optional[List[Optional[np.ndarray]]],
        *,
        base_lookahead: float,
        horizon_m: float = 25.0,
        step_m: float = 1.0,
        curve_start_curvature: float = 0.006,
        curvature_gain: float = 1.0,
        current_speed_mps: Optional[float] = None,
        # Map-priority architecture (preferred path when map data available):
        map_curvature_horizon_signed: Optional[np.ndarray] = None,
        map_curvature_distances: Optional[np.ndarray] = None,
        physical_curve_threshold: float = 0.010,
        use_map_priority: bool = True,
        # Vision-fallback hardening (only used when map unavailable or disabled):
        vision_near_field_skip_m: float = 10.0,
        vision_window_size_m: float = 5.0,
        vision_min_consecutive: int = 3,
    ) -> Optional[Dict[str, Any]]:
        """
        Estimate upcoming curve context for higher-level scheduling.

        Two execution paths:
          1. **Map-priority** (preferred): when ``map_curvature_horizon_signed``
             and ``map_curvature_distances`` are provided and ``use_map_priority``
             is True, the function uses the clean ground-truth map curvature
             with a single physics-based threshold (``physical_curve_threshold``,
             default 0.010 = R100). No gain, no heading-derivative fallback,
             no noise.
          2. **Vision fallback** (legacy + hardened): when map is unavailable,
             derives curvature from lane-fit and heading derivative as before,
             but with three new noise-rejection steps:
               (a) skip the near-field where lane-fit noise dominates
               (b) spatial-window median over a sliding window
               (c) hysteresis — require N consecutive points above threshold

        Returns a compact contract for ``compute_curve_phase_scheduler``:
          - path_curvature_abs:        near-field curvature estimate
          - preview_curvature_abs:     horizon peak curvature estimate
          - distance_to_curve_start_m: first distance where κ ≥ threshold
                                        (None when no curve in horizon)
          - time_to_curve_s:           distance / speed (None when speed invalid)
          - curve_proximity_score:     continuous [0,1] — how much of the horizon
                                        is "curve-like" (replaces binary reliance)
          - source:                    which path produced the result
                                        ("map" / "map_no_curve_in_horizon" /
                                         "vision" / "vision_no_curve_in_horizon")
          - confidence:                sample coverage 0..1

        Backward compatibility: when called with only the legacy kwargs
        (no map data), behaviour matches the pre-fix vision path with the
        new hardening applied. Set ``use_map_priority=False`` to force the
        vision branch even if map data is supplied.
        """
        # ── Map-priority branch ───────────────────────────────────────────
        # Validity check: map data must (a) be present, (b) have correct shape,
        # AND (c) have at least one finite non-zero value. The degenerate all-
        # zero case occurs when the orchestrator's _track_map_curvature data
        # isn't populated for the active track (e.g., s_loop track loading
        # quirk — see project_sloop_nonlooping memory). Trusting an all-zero
        # signal would silently disable curve detection on tracks where the
        # vision path was the de-facto source. Defensive: fall back to vision.
        _map_valid = (
            use_map_priority
            and map_curvature_horizon_signed is not None
            and map_curvature_distances is not None
            and len(map_curvature_horizon_signed) >= 3
            and len(map_curvature_distances) == len(map_curvature_horizon_signed)
        )
        if _map_valid:
            _map_arr = np.asarray(map_curvature_horizon_signed, dtype=np.float64)
            _max_abs = float(np.max(np.abs(_map_arr[np.isfinite(_map_arr)]))) if np.any(np.isfinite(_map_arr)) else 0.0
            if _max_abs < 1e-4:
                # Degenerate map — fall through to vision
                _map_valid = False
        if _map_valid:
            return self._curve_context_from_map(
                map_curvature_horizon_signed=np.asarray(
                    map_curvature_horizon_signed, dtype=np.float64
                ),
                map_curvature_distances=np.asarray(
                    map_curvature_distances, dtype=np.float64
                ),
                physical_curve_threshold=float(physical_curve_threshold),
                current_speed_mps=current_speed_mps,
            )

        # ── Vision fallback (legacy + hardened) ───────────────────────────
        if lane_coeffs is None:
            return None

        step = max(0.25, float(step_m))
        start_m = max(0.5, float(base_lookahead))
        end_m = max(start_m + step, float(horizon_m))
        gain = max(0.1, float(curvature_gain))
        start_threshold = max(1e-4, float(curve_start_curvature))

        lookaheads = np.arange(start_m, end_m + (0.5 * step), step, dtype=np.float64)
        refs: list[Dict[str, float]] = []
        valid_lookaheads: list[float] = []
        for lookahead in lookaheads:
            ref = self._compute_target_ref_from_coeffs(lane_coeffs, float(lookahead))
            if ref is None:
                continue
            refs.append(ref)
            valid_lookaheads.append(float(lookahead))

        if len(refs) < 3:
            return {
                "valid": False,
                "source": "horizon_profile",
                "sample_count": int(len(refs)),
                "sample_coverage": float(len(refs) / max(len(lookaheads), 1)),
            }

        ds = np.asarray(valid_lookaheads, dtype=np.float64)
        headings = np.asarray([float(r.get("heading", 0.0)) for r in refs], dtype=np.float64)
        curvature_raw = np.abs(
            np.asarray([float(r.get("curvature", 0.0)) for r in refs], dtype=np.float64)
        )
        # Signed curvature from lane coefficients (preserves left/right turn direction).
        # Used by MPC curvature preview — heading-gradient fallback is unsigned, so we
        # use the direct reference curvature which retains sign convention.
        curvature_raw_signed = np.asarray(
            [float(r.get("curvature", 0.0)) for r in refs], dtype=np.float64
        )

        # Heading-gradient curvature proxy in vehicle-distance coordinates.
        heading_unwrapped = np.unwrap(np.where(np.isfinite(headings), headings, 0.0))
        curvature_heading = np.zeros_like(ds)
        for i in range(len(ds)):
            if i == 0:
                j0, j1 = 0, 1
            elif i == len(ds) - 1:
                j0, j1 = len(ds) - 2, len(ds) - 1
            else:
                j0, j1 = i - 1, i + 1
            delta_s = max(1e-3, float(ds[j1] - ds[j0]))
            curvature_heading[i] = abs(float(heading_unwrapped[j1] - heading_unwrapped[j0])) / delta_s

        curvature_combined = gain * np.maximum(curvature_raw, curvature_heading)
        curvature_combined = np.where(np.isfinite(curvature_combined), curvature_combined, 0.0)

        path_curvature_abs = float(curvature_combined[0])
        preview_curvature_abs = float(np.max(curvature_combined))

        # Vision-fallback hardening (skip near-field + spatial-window median +
        # hysteresis). When the new hardened detection finds nothing, fall back
        # to the original single-point cross to preserve backward compatibility
        # with consumers that expect an answer (the scheduler is None-safe, but
        # raising the threshold from 0.006 to 0.010 already filters most noise).
        distance_to_curve_start_m, _vision_source = self._vision_curve_detection(
            ds=ds,
            curvature_combined=curvature_combined,
            start_threshold=start_threshold,
            near_field_skip_m=float(vision_near_field_skip_m),
            window_size_m=float(vision_window_size_m),
            min_consecutive=int(vision_min_consecutive),
            step_m=step,
        )

        time_to_curve_s: Optional[float] = None
        if (
            distance_to_curve_start_m is not None
            and isinstance(current_speed_mps, (int, float))
            and np.isfinite(float(current_speed_mps))
            and float(current_speed_mps) > 0.3
        ):
            time_to_curve_s = float(distance_to_curve_start_m / float(current_speed_mps))

        sample_coverage = float(len(refs) / max(len(lookaheads), 1))
        confidence = max(0.0, min(1.0, sample_coverage))

        # Continuous curve-proximity score (replaces binary reliance for new
        # consumers; legacy consumers still use distance_to_curve_start_m).
        curve_proximity_score = self._compute_proximity_score(
            preview_curvature_abs=preview_curvature_abs,
            physical_curve_threshold=float(physical_curve_threshold),
        )

        return {
            "valid": True,
            "source": _vision_source,
            "path_curvature_abs": float(path_curvature_abs),
            "preview_curvature_abs": float(preview_curvature_abs),
            "distance_to_curve_start_m": distance_to_curve_start_m,
            "time_to_curve_s": time_to_curve_s,
            "curve_proximity_score": float(curve_proximity_score),
            "confidence": float(confidence),
            "sample_count": int(len(refs)),
            "sample_coverage": float(sample_coverage),
            "horizon_start_m": float(start_m),
            "horizon_end_m": float(ds[-1]),
            "horizon_step_m": float(step),
            # Raw horizon arrays for MPC curvature preview
            "curvature_horizon": curvature_combined.tolist(),
            "distance_horizon_m": ds.tolist(),
            "curvature_horizon_signed": curvature_raw_signed.tolist(),
        }

    @staticmethod
    def _compute_proximity_score(
        *,
        preview_curvature_abs: float,
        physical_curve_threshold: float,
    ) -> float:
        """Continuous [0,1] score: 0 when no upcoming curvature, 1 when peak
        curvature in horizon meets/exceeds the physical threshold. Uses a
        simple linear ramp from 0.4×threshold (noise floor) to threshold.
        """
        thr = max(1e-4, float(physical_curve_threshold))
        floor = 0.4 * thr
        peak = max(0.0, float(preview_curvature_abs))
        if peak <= floor:
            return 0.0
        if peak >= thr:
            return 1.0
        return float((peak - floor) / (thr - floor))

    def _curve_context_from_map(
        self,
        *,
        map_curvature_horizon_signed: np.ndarray,
        map_curvature_distances: np.ndarray,
        physical_curve_threshold: float,
        current_speed_mps: Optional[float],
    ) -> Dict[str, Any]:
        """Map-priority curve detection (cleaner than vision; no noise)."""
        kappa_signed = np.asarray(map_curvature_horizon_signed, dtype=np.float64)
        kappa_signed = np.where(np.isfinite(kappa_signed), kappa_signed, 0.0)
        kappa_abs = np.abs(kappa_signed)
        ds = np.asarray(map_curvature_distances, dtype=np.float64)

        path_curvature_abs = float(kappa_abs[0]) if len(kappa_abs) > 0 else 0.0
        preview_curvature_abs = float(np.max(kappa_abs))

        threshold = max(1e-4, float(physical_curve_threshold))
        tight_mask = kappa_abs >= threshold
        if np.any(tight_mask):
            idx = int(np.argmax(tight_mask))
            distance_to_curve_start_m: Optional[float] = float(ds[idx])
            source = "map"
        else:
            distance_to_curve_start_m = None
            source = "map_no_curve_in_horizon"

        time_to_curve_s: Optional[float] = None
        if (
            distance_to_curve_start_m is not None
            and isinstance(current_speed_mps, (int, float))
            and np.isfinite(float(current_speed_mps))
            and float(current_speed_mps) > 0.3
        ):
            time_to_curve_s = float(distance_to_curve_start_m / float(current_speed_mps))

        curve_proximity_score = self._compute_proximity_score(
            preview_curvature_abs=preview_curvature_abs,
            physical_curve_threshold=threshold,
        )

        return {
            "valid": True,
            "source": source,
            "path_curvature_abs": path_curvature_abs,
            "preview_curvature_abs": preview_curvature_abs,
            "distance_to_curve_start_m": distance_to_curve_start_m,
            "time_to_curve_s": time_to_curve_s,
            "curve_proximity_score": float(curve_proximity_score),
            "confidence": 1.0,  # map data is ground-truth
            "sample_count": int(len(kappa_abs)),
            "sample_coverage": 1.0,
            "horizon_start_m": float(ds[0]) if len(ds) > 0 else 0.0,
            "horizon_end_m": float(ds[-1]) if len(ds) > 0 else 0.0,
            "horizon_step_m": float(ds[1] - ds[0]) if len(ds) > 1 else 1.0,
            "curvature_horizon": kappa_abs.tolist(),
            "distance_horizon_m": ds.tolist(),
            "curvature_horizon_signed": kappa_signed.tolist(),
        }

    @staticmethod
    def _vision_curve_detection(
        *,
        ds: np.ndarray,
        curvature_combined: np.ndarray,
        start_threshold: float,
        near_field_skip_m: float,
        window_size_m: float,
        min_consecutive: int,
        step_m: float,
    ) -> tuple:
        """Hardened vision detection: skip near-field, window-median, hysteresis.

        Returns (distance_to_curve_start_m, source).
        Falls back to the legacy single-point cross when the hardened path
        finds nothing — preserves the existing behaviour for tracks that
        legitimately exit the horizon below the threshold.
        """
        if len(ds) < 3:
            return None, "vision_no_curve_in_horizon"

        # 1) Skip near-field where lane-fit noise dominates
        skip_idx = int(np.searchsorted(ds, max(0.0, float(near_field_skip_m))))
        skip_idx = max(0, min(skip_idx, len(ds) - 3))
        ds_far = ds[skip_idx:]
        kappa_far = curvature_combined[skip_idx:]

        # 2) Spatial-window median to reject single-point spikes
        win = max(1, int(round(float(window_size_m) / max(1e-3, float(step_m)))))
        win = min(win, max(1, len(kappa_far)))
        if win > 1:
            # Rolling median via a manually padded view (no SciPy dependency)
            pad = win // 2
            padded = np.concatenate([
                np.full(pad, kappa_far[0]),
                kappa_far,
                np.full(win - pad - 1, kappa_far[-1]),
            ])
            kappa_smoothed = np.array(
                [np.median(padded[i:i + win]) for i in range(len(kappa_far))]
            )
        else:
            kappa_smoothed = kappa_far

        # 3) Hysteresis — require N consecutive points above threshold
        n_consec = max(1, int(min_consecutive))
        for i in range(len(kappa_smoothed) - n_consec + 1):
            if np.all(kappa_smoothed[i:i + n_consec] >= start_threshold):
                return float(ds_far[i]), "vision"

        # Legacy fallback: any single-point cross of original signal
        # (preserves prior behaviour at locations where the hardened path
        # legitimately found nothing — typically tracks with very short
        # curve segments in the horizon)
        legacy_mask = curvature_combined >= start_threshold
        if np.any(legacy_mask):
            # Mark as "vision" but with weaker confidence via source string
            return float(ds[int(np.argmax(legacy_mask))]), "vision_legacy_single_point"

        return None, "vision_no_curve_in_horizon"
    
    def plan(self, lane_coeffs: List[Optional[np.ndarray]], 
             vehicle_state: Optional[Dict] = None) -> Trajectory:
        """
        Plan trajectory from lane lines.
        
        Args:
            lane_coeffs: List of lane polynomial coefficients from perception
            vehicle_state: Current vehicle state
        
        Returns:
            Planned trajectory
        """
        return self.planner.plan(lane_coeffs, vehicle_state)

    def get_last_generation_diagnostics(self) -> Dict[str, float]:
        """Expose planner generation diagnostics (instrumentation-only)."""
        getter = getattr(self.planner, "get_last_generation_diagnostics", None)
        if callable(getter):
            return getter()
        return {}

    def get_last_reference_diagnostics(self) -> Dict[str, float]:
        """Expose latest reference-point diagnostics."""
        return dict(self.last_reference_diagnostics)
    
    def get_reference_point(self, trajectory: Trajectory,
                           lookahead: float = 10.0,
                           lane_coeffs: Optional[List[Optional[np.ndarray]]] = None,
                           lane_positions: Optional[Dict[str, float]] = None,
                           use_direct: bool = True,
                           timestamp: Optional[float] = None,
                           confidence: Optional[float] = None,
                           dynamic_horizon_diag: Optional[Dict[str, float]] = None,
                           preview_curvature_abs: float = 0.0,
                           curve_preview_far_upcoming: bool = False,
                           curve_preview_far_phase: float = 0.0,
                           curve_phase_state: str = "STRAIGHT",
                           time_to_curve_s: Optional[float] = None,
                           local_gate_weight: float = 0.0) -> Optional[Dict]:
        """
        Get reference point at specified lookahead distance.
        Can use direct midpoint computation (simpler, more accurate) or trajectory-based.
        Applies exponential smoothing to reduce instability.
        
        Args:
            trajectory: Planned trajectory
            lookahead: Lookahead distance in meters
            lane_coeffs: Lane coefficients (for direct computation)
            lane_positions: Dict with 'left_lane_line_x' and 'right_lane_line_x' in vehicle coords (preferred)
            use_direct: If True, compute directly from lane coefficients (simpler, more accurate)
        
        Returns:
            Reference point with x, y, heading, velocity, curvature
            Also includes raw (unsmoothed) values for analysis
        """
        # Expose map-based preview curvature to the heading-zero gate so it can release
        # proactively when a curve is imminent, rather than waiting for heading to build.
        self._map_preview_curvature_abs = float(preview_curvature_abs)
        try:
            self._heading_gate_local_gate_weight = max(0.0, min(1.0, float(local_gate_weight)))
        except (TypeError, ValueError):
            self._heading_gate_local_gate_weight = 0.0
        self._heading_gate_curve_preview_far_upcoming = bool(curve_preview_far_upcoming)
        try:
            self._heading_gate_curve_preview_far_phase = float(curve_preview_far_phase)
        except (TypeError, ValueError):
            self._heading_gate_curve_preview_far_phase = 0.0
        self._heading_gate_curve_phase_state = str(curve_phase_state or "STRAIGHT").strip().upper()
        ttc_raw = time_to_curve_s
        if isinstance(ttc_raw, (int, float)) and np.isfinite(float(ttc_raw)):
            self._heading_gate_time_to_curve_s = float(ttc_raw)
        else:
            self._heading_gate_time_to_curve_s = None

        dynamic_diag_defaults = {
            'diag_dynamic_effective_horizon_m': np.nan,
            'diag_dynamic_effective_horizon_base_m': np.nan,
            'diag_dynamic_effective_horizon_min_m': np.nan,
            'diag_dynamic_effective_horizon_max_m': np.nan,
            'diag_dynamic_effective_horizon_speed_scale': np.nan,
            'diag_dynamic_effective_horizon_curvature_scale': np.nan,
            'diag_dynamic_effective_horizon_confidence_scale': np.nan,
            'diag_dynamic_effective_horizon_final_scale': np.nan,
            'diag_dynamic_effective_horizon_speed_mps': np.nan,
            'diag_dynamic_effective_horizon_curvature_abs': np.nan,
            'diag_dynamic_effective_horizon_confidence_used': np.nan,
            'diag_dynamic_effective_horizon_limiter_code': np.nan,
            'diag_dynamic_effective_horizon_applied': 0.0,
        }

        def _attach_dynamic_horizon_diag(target: Dict) -> None:
            for key, default in dynamic_diag_defaults.items():
                target.setdefault(key, default)
            if dynamic_horizon_diag:
                for key, value in dynamic_horizon_diag.items():
                    if not isinstance(key, str) or not key.startswith('diag_dynamic_effective_horizon_'):
                        continue
                    try:
                        v = float(value)
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(v):
                        target[key] = v

        # PREFERRED: Use lane positions in vehicle coordinates if available (most accurate)
        if use_direct and lane_positions is not None:
            left_lane_line_x = lane_positions.get('left_lane_line_x')  # Backward compatibility
            if left_lane_line_x is None:
                left_lane_line_x = lane_positions.get('left_lane_x')
            right_lane_line_x = lane_positions.get('right_lane_line_x')  # Backward compatibility
            if right_lane_line_x is None:
                right_lane_line_x = lane_positions.get('right_lane_x')
            if left_lane_line_x is not None and right_lane_line_x is not None:
                # CRITICAL FIX: If both lanes are 0.0 (perception failed), return None
                # Don't drive when perception fails - car should not move
                if abs(left_lane_line_x) < 0.001 and abs(right_lane_line_x) < 0.001:
                    # Perception failed - return None to prevent movement
                    logger.warning(f"[TRAJECTORY] Perception failed (both lanes = 0.0) - returning None to prevent movement")
                    return None
                
                # Road center in vehicle coordinates (matches cyan line calculation in visualizer)
                # This is what ref_x should be - the center of the detected road
                lane_width = right_lane_line_x - left_lane_line_x
                
                use_target_width = self.target_lane_width_m > 0.0
                if lane_width <= 0:
                    center_x = (left_lane_line_x + right_lane_line_x) / 2.0
                    logger.debug(f"[TRAJECTORY] Invalid lane_width={lane_width:.3f}, using road center")
                elif self.target_lane == "right":
                    if use_target_width:
                        center_x = right_lane_line_x - (self.target_lane_width_m * 0.5)
                    else:
                        center_x = left_lane_line_x + (0.75 * lane_width)
                elif self.target_lane == "left":
                    if use_target_width:
                        center_x = left_lane_line_x + (self.target_lane_width_m * 0.5)
                    else:
                        center_x = left_lane_line_x + (0.25 * lane_width)
                else:
                    # Road center = midpoint of detected lane lines (same as cyan line)
                    center_x = (left_lane_line_x + right_lane_line_x) / 2.0
                    logger.debug(f"[TRAJECTORY] Road center: left={left_lane_line_x:.3f}, right={right_lane_line_x:.3f}, center={center_x:.3f}")
                
                heading = 0.0
                curvature = 0.0
                heading_from_history = False
                if lane_coeffs is not None:
                    valid_lanes = [coeffs for coeffs in lane_coeffs if coeffs is not None]
                    if len(valid_lanes) >= 2:
                        direct_ref = self.planner.compute_reference_point_direct(
                            valid_lanes[0], valid_lanes[1], lookahead
                        )
                        if direct_ref is not None:
                            heading = direct_ref.get('heading', 0.0)
                            curvature = direct_ref.get('curvature', 0.0)

                # A2: When lane_coeffs didn't provide heading, derive from
                # center_x history (arctan2 of lateral motion over frames).
                if heading == 0.0 and len(self._center_x_history) >= 3:
                    recent = self._center_x_history[-3:]
                    dx_hist = recent[-1] - recent[0]
                    n_hist = len(recent) - 1
                    if abs(dx_hist) > 0.005 and n_hist > 0:
                        heading = float(np.arctan2(dx_hist, lookahead * 0.1 * n_hist))
                        heading_from_history = True

                # Update center_x history ring buffer
                self._center_x_history.append(center_x)
                if len(self._center_x_history) > self._center_x_history_max:
                    self._center_x_history = self._center_x_history[-self._center_x_history_max:]
                
                raw_ref_point = {
                    'x': center_x,
                    'y': lookahead,
                    'heading': heading,  # Use computed heading, not hardcoded 0°
                    'velocity': self.planner.target_speed,
                    'curvature': curvature,
                    'method': 'lane_positions',  # NEW: Track which method was used
                    'perception_center_x': center_x  # NEW: Store perception center for comparison
                }
                
                # Confidence-aware speed scaling (lower confidence => slower)
                if confidence is not None and getattr(self, 'confidence_speed_scaling_enabled', True):
                    conf = float(np.clip(confidence, 0.0, 1.0))
                    if conf < 0.4:
                        scale = 0.5 + 0.5 * (conf / 0.4)  # 0.5 to 1.0
                        raw_ref_point['velocity'] *= scale
                # CRITICAL: When using lane_positions (most accurate), still apply jump detection
                # to prevent large jumps when Unity pauses or perception fails
                # But use minimal smoothing to avoid preserving bias
                raw_ref_point['method'] = 'lane_positions'  # Preserve method
                raw_ref_point['perception_center_x'] = center_x  # Preserve perception center
                # Store raw values for analysis
                raw_ref_point['raw_x'] = center_x
                raw_ref_point['raw_y'] = lookahead
                raw_ref_point['raw_heading'] = heading
                raw_ref_point['diag_heading_from_history'] = 1.0 if heading_from_history else 0.0
                # A4: curvature preview at 1.5x lookahead for feedforward priming
                curvature_preview = self.get_curvature_at_lookahead(
                    lane_coeffs, lookahead * 1.5
                )
                raw_ref_point['curvature_preview'] = (
                    float(curvature_preview) if curvature_preview is not None else 0.0
                )
                raw_ref_point['diag_heading_zero_gate_active'] = (
                    float(self._update_heading_zero_gate(lane_coeffs, heading))
                )
                raw_ref_point['diag_small_heading_gate_active'] = (
                    1.0 if abs(np.degrees(float(heading))) < 1.0 else 0.0
                )
                raw_ref_point['diag_multi_lookahead_active'] = 0.0
                raw_ref_point['diag_multi_lookahead_blend_alpha'] = 0.0
                raw_ref_point['diag_multi_lookahead_heading_base'] = float(heading)
                raw_ref_point['diag_multi_lookahead_heading_far'] = float(heading)
                raw_ref_point['diag_multi_lookahead_heading_blended'] = float(heading)
                # DEBUG: Log calculation details for specific frames
                if hasattr(self, 'frame_count') and self.frame_count in [134, 135, 136]:
                    logger.warning(
                        f"[TRAJECTORY DEBUG Frame {getattr(self, 'frame_count', '?')}] "
                        f"left={left_lane_line_x:.3f} right={right_lane_line_x:.3f} "
                        f"lane_width={lane_width:.3f} road_center={center_x:.3f} "
                        f"raw_x={raw_ref_point['raw_x']:.3f}"
                    )
                # Optional: multi-lookahead blend using lane coefficients (better straight/curve transitions)
                if (
                    self.multi_lookahead_enabled
                    and lane_coeffs is not None
                    and abs(raw_ref_point.get('curvature', 0.0)) <= self.multi_lookahead_curvature_threshold
                ):
                    far_ref = self._compute_target_ref_from_coeffs(lane_coeffs, lookahead * self.multi_lookahead_far_scale)
                    if far_ref is not None:
                        alpha = self.multi_lookahead_blend_alpha
                        base_heading = float(raw_ref_point.get('heading', 0.0))
                        far_heading = float(far_ref.get('heading', base_heading))
                        blended_heading = (1.0 - alpha) * base_heading + alpha * far_heading
                        raw_ref_point['heading'] = (
                            blended_heading
                        )
                        raw_ref_point['curvature'] = (
                            (1.0 - alpha) * raw_ref_point['curvature'] + alpha * far_ref['curvature']
                        )
                        raw_ref_point['velocity'] = (
                            (1.0 - alpha) * raw_ref_point['velocity'] + alpha * far_ref['velocity']
                        )
                        raw_ref_point['method'] = 'multi_lookahead_heading_blend'
                        raw_ref_point['raw_heading'] = raw_ref_point['heading']
                        raw_ref_point['diag_multi_lookahead_active'] = 1.0
                        raw_ref_point['diag_multi_lookahead_blend_alpha'] = float(alpha)
                        raw_ref_point['diag_multi_lookahead_heading_base'] = float(base_heading)
                        raw_ref_point['diag_multi_lookahead_heading_far'] = float(far_heading)
                        raw_ref_point['diag_multi_lookahead_heading_blended'] = float(blended_heading)
                # Apply jump detection even for lane_positions (but with minimal smoothing)
                _attach_dynamic_horizon_diag(raw_ref_point)
                smoothed = self._apply_smoothing(
                    raw_ref_point,
                    use_light_smoothing=True,
                    minimal_smoothing=True,
                    timestamp=timestamp,
                    confidence=confidence,
                )
                smoothed['method'] = 'lane_positions'  # Preserve method
                self.ref_debug_counter += 1
                if self.ref_debug_counter % 10 == 0:
                    logger.info(
                        "[TRAJECTORY REF DEBUG] lane_width=%.3f left=%.3f right=%.3f "
                        "road_center=%.3f raw_x=%.3f smoothed_x=%.3f",
                        lane_width,
                        left_lane_line_x,
                        right_lane_line_x,
                        center_x,
                        raw_ref_point['x'],
                        smoothed.get('x', raw_ref_point['x'])
                    )
                return smoothed
        
        # FALLBACK: Use direct midpoint computation from lane coefficients
        if use_direct and lane_coeffs is not None:
            valid_lanes = [coeffs for coeffs in lane_coeffs if coeffs is not None]
            if len(valid_lanes) >= 2:
                # Determine left and right lanes
                lane1 = valid_lanes[0]
                lane2 = valid_lanes[1]
                
                # Check order at bottom of image
                # Access image_height from planner (it's a RuleBasedTrajectoryPlanner attribute)
                if hasattr(self.planner, 'image_height'):
                    h = self.planner.image_height
                else:
                    h = 480  # Default
                x1 = np.polyval(lane1, h)
                x2 = np.polyval(lane2, h)
                
                if x1 < x2:
                    left_coeffs = lane1
                    right_coeffs = lane2
                else:
                    left_coeffs = lane2
                    right_coeffs = lane1
                
                # Compute reference point directly from lane coefficients
                raw_ref_point = self.planner.compute_reference_point_direct(
                    left_coeffs, right_coeffs, lookahead
                )
                
                if raw_ref_point is not None:
                    # NEW: Track which method was used
                    raw_ref_point['method'] = 'lane_coeffs'
                    # Calculate perception center from coeffs for comparison
                    # (approximate - would need to convert from image coords)
                    raw_ref_point['perception_center_x'] = None  # Not available when using coeffs
                    raw_heading = float(raw_ref_point.get('raw_heading', raw_ref_point.get('heading', 0.0)))
                    raw_ref_point['diag_heading_zero_gate_active'] = (
                        1.0 if self._update_heading_zero_gate(lane_coeffs, raw_heading) else 0.0
                    )
                    raw_ref_point['diag_small_heading_gate_active'] = (
                        1.0 if abs(np.degrees(raw_heading)) < 1.0 else 0.0
                    )
                    _attach_dynamic_horizon_diag(raw_ref_point)
                    smoothed = self._apply_smoothing(raw_ref_point, timestamp=timestamp, confidence=confidence)
                    smoothed['method'] = 'lane_coeffs'  # Preserve method
                    return smoothed
        
        # Fallback to trajectory-based method
        if not trajectory.points:
            return None
        
        # Find point closest to lookahead distance
        target_point = None
        min_dist = float('inf')
        
        for point in trajectory.points:
            dist = np.sqrt(point.x ** 2 + point.y ** 2)
            if abs(dist - lookahead) < min_dist:
                min_dist = abs(dist - lookahead)
                target_point = point
        
        if target_point is None:
            # Use last point
            target_point = trajectory.points[-1]
        
        # Store raw (unsmoothed) reference point
        raw_ref_point = {
            'x': target_point.x,
            'y': target_point.y,
            'heading': target_point.heading,
            'velocity': target_point.velocity,
            'curvature': target_point.curvature,
            'method': 'trajectory',
            'perception_center_x': None,
        }
        # A4: curvature preview for trajectory-based path
        curvature_preview = self.get_curvature_at_lookahead(
            lane_coeffs, lookahead * 1.5
        )
        raw_ref_point['curvature_preview'] = (
            float(curvature_preview) if curvature_preview is not None else 0.0
        )
        raw_heading = float(raw_ref_point.get('raw_heading', raw_ref_point.get('heading', 0.0)))
        raw_ref_point['diag_heading_zero_gate_active'] = (
            1.0 if self._update_heading_zero_gate(lane_coeffs, raw_heading) else 0.0
        )
        raw_ref_point['diag_small_heading_gate_active'] = (
            1.0 if abs(np.degrees(raw_heading)) < 1.0 else 0.0
        )
        
        # Apply smoothing (trajectory-based method uses normal smoothing, not light smoothing)
        _attach_dynamic_horizon_diag(raw_ref_point)
        smoothed = self._apply_smoothing(raw_ref_point, use_light_smoothing=False, confidence=confidence)
        smoothed['method'] = 'trajectory'  # Preserve method
        return smoothed
        raw_heading_for_diag = float(raw_ref_point.get('raw_heading', raw_ref_point.get('heading', 0.0)))
        heading_alpha = alpha
        if (
            float(raw_ref_point.get('diag_multi_lookahead_active', 0.0)) > 0.5
            and abs(raw_heading_for_diag) >= self.multi_lookahead_curve_heading_min_abs_rad
        ):
            # Reduce heading smoothing only on meaningful multi-lookahead turns.
            heading_alpha = min(heading_alpha, self.multi_lookahead_curve_heading_smoothing_alpha)

        if self.last_smoothed_ref_point is not None:
            if is_fallback_trajectory:
                # Lane detection failed - use fallback trajectory directly (no smoothing to preserve bias)
                # This prevents preserving biased ref_x when lanes fail
                smoothed_x = raw_ref_point['x']  # Use centered trajectory (0.0) directly
                smoothed_y = raw_ref_point['y']
                smoothed_heading = raw_ref_point['heading']
                smoothed_velocity = raw_ref_point['velocity']
            else:
                # Normal smoothing
                # Use lighter smoothing for x when use_light_smoothing is True
                smoothed_x = alpha_x * self.last_smoothed_ref_point['x'] + (1 - alpha_x) * raw_ref_point['x']
                smoothed_y = alpha * self.last_smoothed_ref_point['y'] + (1 - alpha) * raw_ref_point['y']
                smoothed_heading = heading_alpha * self.last_smoothed_ref_point['heading'] + (1 - heading_alpha) * raw_ref_point['heading']
                smoothed_velocity = alpha * self.last_smoothed_ref_point['velocity'] + (1 - alpha) * raw_ref_point['velocity']
        else:
            smoothed_x = raw_ref_point['x']
            smoothed_y = raw_ref_point['y']
            smoothed_heading = raw_ref_point['heading']
            smoothed_velocity = raw_ref_point['velocity']
        
        # NEW: Solution 5 - Bias Compensation in Smoothing
        # Track smoothed reference point bias
        self.smoothed_bias_history.append(smoothed_x)
        if len(self.smoothed_bias_history) > self.smoothed_bias_history_size:
            self.smoothed_bias_history.pop(0)
        
        # Check if smoothed reference point has persistent bias
        bias_compensation = 0.0
        if len(self.smoothed_bias_history) >= self.bias_compensation_persistence:
            bias_array = np.array(self.smoothed_bias_history[-self.bias_compensation_persistence:])
            bias_mean = np.mean(bias_array)
            bias_std = np.std(bias_array)
            bias_abs_mean = abs(bias_mean)
            
            # NEW: Alternative correction mechanisms (mean-based, not variance-dependent)
            # Mechanism 1: Variance-based (original) - for low variance biases
            if bias_std < self.bias_compensation_std_threshold and bias_abs_mean > self.bias_compensation_threshold:
                # Persistent bias detected - apply compensation
                bias_compensation = -bias_mean  # Compensate for bias (opposite direction)
            # Mechanism 2: Mean-based correction (for high variance biases)
            # If bias is significant (|mean| > threshold), apply correction regardless of variance
            elif bias_abs_mean > self.bias_compensation_threshold:
                # Significant bias detected - apply compensation with variance adjustment
                # Use reduced compensation factor if variance is high (to avoid overcorrection)
                variance_factor = min(1.0, self.bias_compensation_std_threshold / max(bias_std, 0.01))
                bias_compensation = -bias_mean * variance_factor
            # Mechanism 3: Time-based persistence (if bias persists over time)
            # Check if bias has been consistently in same direction for multiple frames
            if len(self.smoothed_bias_history) >= 20:
                recent_bias = bias_array[-20:] if len(bias_array) >= 20 else bias_array
                consistent_direction = np.all(np.sign(recent_bias) == np.sign(bias_mean))
                if consistent_direction and bias_abs_mean > self.bias_compensation_threshold:
                    # Bias consistently in same direction - apply compensation
                    # Use mean-based compensation (not variance-dependent)
                    if abs(bias_compensation) < abs(bias_mean * 0.3):  # Only if not already compensated
                        bias_compensation = -bias_mean * 0.5  # Partial compensation for high variance
        
        # Apply bias compensation
        smoothed_x += bias_compensation

        if self.reference_x_max_abs > 0.0:
            smoothed_x = float(np.clip(
                smoothed_x, -self.reference_x_max_abs, self.reference_x_max_abs
            ))
        
        # Update raw_ref_point with smoothed and compensated values
        raw_ref_point['x'] = smoothed_x
        raw_ref_point['y'] = smoothed_y
        raw_ref_point['heading'] = smoothed_heading
        raw_ref_point['velocity'] = smoothed_velocity
        
        # Store smoothed values for next iteration
        self.last_smoothed_ref_point = {
            'x': raw_ref_point['x'],
            'y': raw_ref_point['y'],
            'heading': raw_ref_point['heading'],
            'velocity': raw_ref_point['velocity'],
            'curvature': raw_ref_point['curvature']
        }
        
        # Store raw values for analysis (before smoothing)
        raw_ref_point['raw_x'] = target_point.x
        raw_ref_point['raw_y'] = target_point.y
        raw_ref_point['raw_heading'] = target_point.heading
        
        return self._apply_smoothing(raw_ref_point, timestamp=timestamp)
    
    def _apply_smoothing(
        self,
        raw_ref_point: Dict,
        use_light_smoothing: bool = False,
        minimal_smoothing: bool = False,
        timestamp: Optional[float] = None,
        confidence: Optional[float] = None,
    ) -> Dict:
        """
        Apply exponential smoothing to reference point.
        
        Args:
            raw_ref_point: Raw reference point dict
            use_light_smoothing: If True, use lighter smoothing for x coordinate (for lane_positions)
            minimal_smoothing: If True, use minimal smoothing (almost no smoothing) - for accurate lane_positions
        
        Returns:
            Smoothed reference point dict
        """
        # Defaults for instrumentation flags
        raw_ref_point.setdefault('diag_ref_x_rate_limit_active', 0.0)
        raw_ref_point.setdefault('diag_heading_zero_gate_active', 0.0)
        raw_ref_point.setdefault('diag_small_heading_gate_active', 0.0)
        raw_ref_point.setdefault('diag_multi_lookahead_active', 0.0)
        raw_ref_point.setdefault('diag_multi_lookahead_blend_alpha', 0.0)
        raw_ref_point.setdefault('diag_multi_lookahead_heading_base', raw_ref_point.get('raw_heading', raw_ref_point.get('heading', 0.0)))
        raw_ref_point.setdefault('diag_multi_lookahead_heading_far', raw_ref_point.get('raw_heading', raw_ref_point.get('heading', 0.0)))
        raw_ref_point.setdefault('diag_multi_lookahead_heading_blended', raw_ref_point.get('raw_heading', raw_ref_point.get('heading', 0.0)))

        # FIXED: Detect when trajectory planner used fallback (straight trajectory from lane failure)
        # CRITICAL FIX: Also detect when reference point jumps dramatically (perception failure)
        if minimal_smoothing and self.last_smoothed_ref_point is not None:
            raw_x = raw_ref_point.get('raw_x', raw_ref_point['x'])
            last_x = self.last_smoothed_ref_point.get('x', 0.0)
            raw_heading_for_limiters = float(
                raw_ref_point.get('raw_heading', raw_ref_point.get('heading', 0.0))
            )
            heading_abs_for_limiters = (
                abs(raw_heading_for_limiters) if np.isfinite(raw_heading_for_limiters) else 0.0
            )
            if self.ref_sign_flip_threshold > 0.0:
                sign_flip_is_turning = (
                    self.ref_sign_flip_disable_on_turn
                    and heading_abs_for_limiters >= self.ref_sign_flip_disable_heading_min_abs_rad
                )
                if (
                    raw_x * last_x < 0
                    and abs(raw_x) < self.ref_sign_flip_threshold
                    and not sign_flip_is_turning
                ):
                    raw_ref_point['raw_x'] = raw_x
                    raw_ref_point['x'] = last_x
            if self.ref_x_rate_limit > 0.0:
                # Relax ref_x rate limiting on meaningful turns to avoid over-suppressing
                # legitimate curve-entry reference changes.
                effective_ref_x_rate_limit = self.ref_x_rate_limit
                if (
                    self.ref_x_rate_limit_turn_heading_min_abs_rad > 1e-6
                    and np.isfinite(raw_heading_for_limiters)
                ):
                    heading_abs = abs(raw_heading_for_limiters)
                    turn_ratio = heading_abs / self.ref_x_rate_limit_turn_heading_min_abs_rad
                    turn_ratio = float(np.clip(turn_ratio, 0.0, 1.0))
                    turn_scale = (
                        1.0
                        + turn_ratio * (self.ref_x_rate_limit_turn_scale_max - 1.0)
                    )
                    effective_ref_x_rate_limit = self.ref_x_rate_limit * turn_scale
                if (
                    self.ref_x_rate_limit_precurve_enabled
                    and self.ref_x_rate_limit_precurve_heading_min_abs_rad > 1e-6
                    and np.isfinite(raw_heading_for_limiters)
                ):
                    precurve_ratio = (
                        heading_abs_for_limiters
                        / self.ref_x_rate_limit_precurve_heading_min_abs_rad
                    )
                    precurve_ratio = float(np.clip(precurve_ratio, 0.0, 1.0))
                    precurve_scale = (
                        1.0
                        + precurve_ratio * (self.ref_x_rate_limit_precurve_scale_max - 1.0)
                    )
                    effective_ref_x_rate_limit = max(
                        effective_ref_x_rate_limit,
                        self.ref_x_rate_limit * precurve_scale,
                    )
                # A3: Scale rate limit directly from curvature, breaking the
                # self-defeating cycle (heading zeroed → rate limit stays tight).
                curvature_for_rate = abs(float(
                    raw_ref_point.get('curvature', 0.0)
                ))
                diag_curvature_rate_limit_scale = 1.0
                if (
                    self._ref_x_rate_limit_curvature_min > 1e-6
                    and curvature_for_rate > self._ref_x_rate_limit_curvature_min
                ):
                    curv_ratio = min(
                        1.0,
                        curvature_for_rate / (self._ref_x_rate_limit_curvature_min * 3.0),
                    )
                    curv_scale = 1.0 + curv_ratio * (self._ref_x_rate_limit_curvature_scale_max - 1.0)
                    effective_ref_x_rate_limit = max(
                        effective_ref_x_rate_limit,
                        self.ref_x_rate_limit * curv_scale,
                    )
                    diag_curvature_rate_limit_scale = curv_scale
                raw_ref_point['diag_curvature_rate_limit_scale'] = diag_curvature_rate_limit_scale
                raw_x_rate = abs(raw_ref_point['x'] - self._last_raw_x)
                self._raw_x_rate_history.append(raw_x_rate)
                if len(self._raw_x_rate_history) > self._raw_x_rate_history_max:
                    self._raw_x_rate_history.pop(0)
                if len(self._raw_x_rate_history) >= 3:
                    recent_mean_rate = float(np.mean(self._raw_x_rate_history[-3:]))
                    if recent_mean_rate > self.ref_x_rate_limit * 1.5:
                        drift_scale = min(4.0, 1.0 + recent_mean_rate / self.ref_x_rate_limit)
                        effective_ref_x_rate_limit = max(
                            effective_ref_x_rate_limit,
                            self.ref_x_rate_limit * drift_scale,
                        )
                self._last_raw_x = float(raw_ref_point.get('raw_x', raw_ref_point['x']))
                delta_x = raw_ref_point['x'] - last_x
                if abs(delta_x) > effective_ref_x_rate_limit:
                    raw_ref_point['raw_x'] = raw_ref_point.get('raw_x', raw_x)
                    raw_ref_point['x'] = last_x + np.sign(delta_x) * effective_ref_x_rate_limit
                    raw_ref_point['diag_ref_x_rate_limit_active'] = 1.0

        is_fallback_trajectory = (abs(raw_ref_point['x']) < 0.01 and 
                                  abs(raw_ref_point['heading']) < 0.01 and
                                  self.last_smoothed_ref_point is not None and
                                  abs(self.last_smoothed_ref_point['x']) > 0.05)
        
        # CRITICAL FIX: Detect large jumps in reference point (indicates perception failure)
        # When ref_x jumps >0.2m, it's likely a perception failure, not a real trajectory change
        # Also detect time gaps (Unity pauses) - be more conservative with jump detection
        is_large_jump = False
        has_time_gap = False
        if timestamp is not None and self.last_timestamp is not None:
            dt = timestamp - self.last_timestamp
            if dt > 0.5:  # Large time gap (>0.5s) indicates Unity pause
                has_time_gap = True
                # After time gap, reset last_smoothed_ref_point to allow fresh start
                # But still check for jumps to prevent perception failures
                logger.warning(f"Large time gap detected: {dt:.3f}s - resetting reference point state")
                self.last_smoothed_ref_point = None
        
        diag_smoothing_jump_reject = 0.0
        if self.last_smoothed_ref_point is not None:
            ref_x_change = abs(raw_ref_point['x'] - self.last_smoothed_ref_point['x'])
            ref_heading_change = abs(raw_ref_point['heading'] - self.last_smoothed_ref_point['heading'])
            # Large jump: >0.2m lateral change OR >0.1 rad heading change
            # CRITICAL FIX: When using lane_positions (minimal_smoothing=True), perception is accurate
            # and large changes are likely real (car turning, perception improving), not failures
            # Use a more lenient threshold for lane_positions to prevent freezing
            # If time gap exists, use stricter threshold (0.15m instead of 0.2m)
            if minimal_smoothing:
                # Using lane_positions - be more lenient (0.5m instead of 0.2m)
                # Large changes are likely real trajectory changes, not perception failures
                jump_threshold_x = 0.5 if has_time_gap else 0.5  # Same threshold regardless of time gap
                jump_threshold_heading = 0.2 if has_time_gap else 0.2  # More lenient for heading too
            else:
                # Using trajectory-based method - use normal thresholds
                jump_threshold_x = 0.15 if has_time_gap else 0.2
                jump_threshold_heading = 0.08 if has_time_gap else 0.1
            is_large_jump = ref_x_change > jump_threshold_x or ref_heading_change > jump_threshold_heading
        
        # Apply exponential smoothing
        # CRITICAL: When using lane_positions (use_light_smoothing=True), use lighter smoothing
        # to avoid preserving bias. Lane positions are already accurate, so we don't need heavy smoothing.
        # If minimal_smoothing=True, use almost no smoothing (0.02 alpha) to allow fast correction
        # FIXED: Reduced from 0.05 to 0.02 to allow even faster correction and prevent freezing
        # With alpha_x = 0.02, we get 98% new value, 2% old value - should update quickly
        alpha = self.reference_smoothing_alpha
        if minimal_smoothing:
            alpha_x = self.lane_position_smoothing_alpha
        else:
            alpha_x = alpha * 0.2 if use_light_smoothing else alpha

        # A3: Reduce smoothing alpha when curvature is increasing (approaching
        # a curve). Track curvature trend; only reduce after 3+ consecutive
        # frames of increasing curvature to avoid noise-triggered relaxation.
        raw_curvature = abs(float(raw_ref_point.get('curvature', 0.0)))
        diag_curvature_aware_alpha_reduction = 0.0
        if raw_curvature > self._last_curvature + 1e-5:
            self._curvature_increasing_frames += 1
        else:
            self._curvature_increasing_frames = max(0, self._curvature_increasing_frames - 1)
        if self._curvature_increasing_frames >= 3 and self._smoothing_alpha_curve_reduction > 0:
            alpha_reduction = self._smoothing_alpha_curve_reduction
            alpha = max(0.12, alpha - alpha_reduction)
            alpha_x = max(0.05, alpha_x - alpha_reduction)
            diag_curvature_aware_alpha_reduction = alpha_reduction
        self._last_curvature = raw_curvature
        raw_ref_point['diag_curvature_aware_alpha_reduction'] = diag_curvature_aware_alpha_reduction
        
        # Confidence-aware smoothing: lower confidence => more smoothing
        if confidence is not None:
            conf = float(np.clip(confidence, 0.0, 1.0))
            if conf < 0.4:
                boost = (0.4 - conf) / 0.4  # 0..1
                alpha = min(0.95, alpha + boost * 0.4)
                if minimal_smoothing:
                    alpha_x = min(0.8, alpha_x + boost * 0.6)
                else:
                    alpha_x = min(0.9, alpha_x + boost * 0.4)
        raw_heading_for_diag = float(raw_ref_point.get('raw_heading', raw_ref_point.get('heading', 0.0)))
        heading_alpha = alpha
        if (
            float(raw_ref_point.get('diag_multi_lookahead_active', 0.0)) > 0.5
            and abs(raw_heading_for_diag) >= self.multi_lookahead_curve_heading_min_abs_rad
        ):
            # Reduce heading smoothing only on meaningful multi-lookahead turns.
            heading_alpha = min(heading_alpha, self.multi_lookahead_curve_heading_smoothing_alpha)
        if self.last_smoothed_ref_point is not None:
            # Optional jump clamp to reduce reference jitter before smoothing.
            if not has_time_gap:
                if self.ref_point_jump_clamp_x > 0.0:
                    raw_x = raw_ref_point.get('raw_x', raw_ref_point['x'])
                    raw_ref_point['raw_x'] = raw_x
                    last_x = self.last_smoothed_ref_point['x']
                    delta_x = np.clip(raw_ref_point['x'] - last_x,
                                      -self.ref_point_jump_clamp_x,
                                      self.ref_point_jump_clamp_x)
                    raw_ref_point['x'] = last_x + delta_x
                if self.ref_point_jump_clamp_heading > 0.0:
                    raw_heading = raw_ref_point.get('raw_heading', raw_ref_point['heading'])
                    raw_ref_point['raw_heading'] = raw_heading
                    last_heading = self.last_smoothed_ref_point['heading']
                    delta_heading = np.clip(raw_ref_point['heading'] - last_heading,
                                            -self.ref_point_jump_clamp_heading,
                                            self.ref_point_jump_clamp_heading)
                    raw_ref_point['heading'] = last_heading + delta_heading
            if is_fallback_trajectory:
                # Lane detection failed - use fallback trajectory directly
                smoothed_x = raw_ref_point['x']
                smoothed_y = raw_ref_point['y']
                smoothed_heading = raw_ref_point['heading']
                smoothed_velocity = raw_ref_point['velocity']
            elif is_large_jump:
                # CRITICAL FIX: Large jump detected - could be perception failure OR Unity pause recovery OR real trajectory change
                # When using lane_positions (minimal_smoothing=True), perception is accurate and large changes
                # are likely real (car turning, perception improving), not failures
                # Only reject if using trajectory-based method AND no time gap
                if has_time_gap:
                    # After Unity pause, accept the new reference point (it's expected to be different)
                    logger.info(f"[TRAJECTORY] Large jump after Unity pause - accepting new reference point")
                    smoothed_x = raw_ref_point['x']
                    smoothed_y = raw_ref_point['y']
                    smoothed_heading = raw_ref_point['heading']
                    smoothed_velocity = raw_ref_point['velocity']
                elif minimal_smoothing:
                    # Using lane_positions - accept the jump (perception is accurate, changes are real)
                    logger.info(f"[TRAJECTORY] Large jump detected with lane_positions - accepting (perception is accurate)")
                    smoothed_x = raw_ref_point['x']
                    smoothed_y = raw_ref_point['y']
                    smoothed_heading = raw_ref_point['heading']
                    smoothed_velocity = raw_ref_point['velocity']
                else:
                    # Using trajectory-based method AND no time gap - likely perception failure, keep using last known good reference
                    logger.warning(f"[TRAJECTORY] Large jump detected (trajectory-based, no time gap) - keeping last known good reference")
                    smoothed_x = self.last_smoothed_ref_point['x']
                    smoothed_y = self.last_smoothed_ref_point['y']
                    smoothed_heading = self.last_smoothed_ref_point['heading']
                    smoothed_velocity = self.last_smoothed_ref_point['velocity']
                    diag_smoothing_jump_reject = 1.0
            else:
                # Normal smoothing
                # Use lighter smoothing for x when use_light_smoothing is True
                smoothed_x = alpha_x * self.last_smoothed_ref_point['x'] + (1 - alpha_x) * raw_ref_point['x']
                smoothed_y = alpha * self.last_smoothed_ref_point['y'] + (1 - alpha) * raw_ref_point['y']
                smoothed_heading = heading_alpha * self.last_smoothed_ref_point['heading'] + (1 - heading_alpha) * raw_ref_point['heading']
                smoothed_velocity = alpha * self.last_smoothed_ref_point['velocity'] + (1 - alpha) * raw_ref_point['velocity']
        else:
            smoothed_x = raw_ref_point['x']
            smoothed_y = raw_ref_point['y']
            smoothed_heading = raw_ref_point['heading']
            smoothed_velocity = raw_ref_point['velocity']
        
        # Bias compensation
        self.smoothed_bias_history.append(smoothed_x)
        if len(self.smoothed_bias_history) > self.smoothed_bias_history_size:
            self.smoothed_bias_history.pop(0)
        
        # CRITICAL FIX: Disable bias compensation when using lane_positions (minimal_smoothing=True)
        # The bias compensation is trying to correct for perception bias, but it's overcorrecting
        # and causing the reference point to be wrong in the opposite direction.
        # When using lane_positions, we rely on perception directly, so bias compensation
        # should be handled at the perception level, not here.
        # FIXED: Only apply bias compensation when NOT using minimal_smoothing (i.e., when using trajectory-based method)
        bias_compensation = 0.0
        if not minimal_smoothing and len(self.smoothed_bias_history) >= self.bias_compensation_persistence:
            bias_array = np.array(self.smoothed_bias_history[-self.bias_compensation_persistence:])
            bias_mean = np.mean(bias_array)
            bias_std = np.std(bias_array)
            bias_abs_mean = abs(bias_mean)
            
            if bias_std < self.bias_compensation_std_threshold and bias_abs_mean > self.bias_compensation_threshold:
                bias_compensation = -bias_mean
            elif bias_abs_mean > self.bias_compensation_threshold:
                variance_factor = min(1.0, self.bias_compensation_std_threshold / max(bias_std, 0.01))
                bias_compensation = -bias_mean * variance_factor
        
        smoothed_x += bias_compensation
        
        # Update timestamp
        if timestamp is not None:
            self.last_timestamp = timestamp
        
        # Update and return
        result = {
            'x': smoothed_x,
            'y': smoothed_y,
            'heading': smoothed_heading,
            'velocity': smoothed_velocity,
            'curvature': raw_ref_point.get('curvature', 0.0),
            'raw_x': raw_ref_point.get('raw_x', raw_ref_point.get('x', smoothed_x)),  # FIX: Read from 'raw_x' first, not 'x'
            'raw_y': raw_ref_point.get('raw_y', raw_ref_point.get('y', smoothed_y)),
            'raw_heading': raw_ref_point.get('raw_heading', raw_ref_point.get('heading', smoothed_heading)),
            'perception_center_x': raw_ref_point.get('perception_center_x'),  # FIX: Preserve perception center for analysis
            'method': raw_ref_point.get('method', 'unknown'),  # Preserve method for debugging
            'diag_heading_zero_gate_active': float(raw_ref_point.get('diag_heading_zero_gate_active', 0.0)),
            'diag_small_heading_gate_active': float(raw_ref_point.get('diag_small_heading_gate_active', 0.0)),
            'diag_multi_lookahead_active': float(raw_ref_point.get('diag_multi_lookahead_active', 0.0)),
            'diag_smoothing_jump_reject': float(diag_smoothing_jump_reject),
            'diag_ref_x_rate_limit_active': float(raw_ref_point.get('diag_ref_x_rate_limit_active', 0.0)),
            'diag_raw_ref_x': float(raw_ref_point.get('raw_x', raw_ref_point.get('x', smoothed_x))),
            'diag_smoothed_ref_x': float(smoothed_x),
            'diag_ref_x_suppression_abs': float(abs(smoothed_x - raw_ref_point.get('raw_x', raw_ref_point.get('x', smoothed_x)))),
            'diag_raw_ref_heading': float(raw_ref_point.get('raw_heading', raw_ref_point.get('heading', smoothed_heading))),
            'diag_smoothed_ref_heading': float(smoothed_heading),
            'diag_heading_suppression_abs': float(abs(smoothed_heading - raw_ref_point.get('raw_heading', raw_ref_point.get('heading', smoothed_heading)))),
            'diag_smoothing_alpha': float(heading_alpha),
            'diag_smoothing_alpha_x': float(alpha_x),
            'diag_multi_lookahead_heading_base': float(raw_ref_point.get('diag_multi_lookahead_heading_base', raw_ref_point.get('raw_heading', smoothed_heading))),
            'diag_multi_lookahead_heading_far': float(raw_ref_point.get('diag_multi_lookahead_heading_far', raw_ref_point.get('raw_heading', smoothed_heading))),
            'diag_multi_lookahead_heading_blended': float(raw_ref_point.get('diag_multi_lookahead_heading_blended', raw_ref_point.get('raw_heading', smoothed_heading))),
            'diag_multi_lookahead_blend_alpha': float(raw_ref_point.get('diag_multi_lookahead_blend_alpha', 0.0)),
            'curvature_preview': float(raw_ref_point.get('curvature_preview', 0.0)),
            'diag_heading_from_history': float(raw_ref_point.get('diag_heading_from_history', 0.0)),
            'diag_curvature_aware_alpha_reduction': float(raw_ref_point.get('diag_curvature_aware_alpha_reduction', 0.0)),
            'diag_curvature_rate_limit_scale': float(raw_ref_point.get('diag_curvature_rate_limit_scale', 1.0)),
        }
        for key, value in raw_ref_point.items():
            if isinstance(key, str) and key.startswith('diag_dynamic_effective_horizon_'):
                try:
                    v = float(value)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(v):
                    result[key] = v
        
        self.last_smoothed_ref_point = {
            'x': smoothed_x,
            'y': smoothed_y,
            'heading': smoothed_heading,
            'velocity': smoothed_velocity,
            'curvature': raw_ref_point.get('curvature', 0.0)
        }
        self.last_reference_diagnostics = {
            k: float(v)
            for k, v in result.items()
            if isinstance(k, str) and k.startswith('diag_') and np.isfinite(float(v))
        }
        
        return result


def confidence_speed_scaling_enabled(trajectory_cfg: Optional[dict]) -> bool:
    """Whether the perception-confidence speed derate applies (T-LONG-REFERENCE-VELOCITY-CONFIDENCE-DERATE, 2026-11-15).

    `always` = legacy. `reference_aware` derates only when the lateral reference IS perception: with `lane_reference_source: lane_model`
    the controllers steer on the lane model (map + GT), so perception confidence does not describe the reference being driven."""
    cfg = trajectory_cfg or {}
    mode = str(cfg.get('perception_confidence_speed_scaling', 'always') or 'always')
    if mode == 'always':
        return True
    return str(cfg.get('lane_reference_source', 'unity_selected') or 'unity_selected') != 'lane_model'


def stale_speed_hold_enabled(trajectory_cfg: Optional[dict]) -> bool:
    """Whether the stale-perception speed hold applies (T-LC-STALE-HOLD-DURING-CHANGE, 2026-11-29).

    `always` = legacy. `reference_aware` holds only when the lateral reference IS perception: with `lane_reference_source: lane_model`
    the controllers steer on the lane model (map + GT), so a stale lane pair does not make the car blind."""
    cfg = trajectory_cfg or {}
    mode = str((cfg.get('speed_governor', {}) or {}).get('stale_speed_hold_mode', 'always') or 'always')
    if mode == 'always':
        return True
    return str(cfg.get('lane_reference_source', 'unity_selected') or 'unity_selected') != 'lane_model'


def stale_speed_hold_limit(target_speed: float, current_speed: float, consecutive_stale_frames: int, threshold_frames: int,
                           enabled: bool = True) -> tuple:
    """(track limit handed to the speed governor, hold active). The hold is min(target, MEASURED speed): a limit that follows the car."""
    active = bool(enabled) and int(consecutive_stale_frames) >= int(threshold_frames)
    limit = float(target_speed)
    if active and current_speed > 0:
        limit = min(limit, float(current_speed))
    return limit, active
