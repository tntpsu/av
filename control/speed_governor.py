"""
Speed governor: computes target speed from track limits, comfort physics,
and safety constraints.

Architecture:
  1. Comfort governor: v_comfort = sqrt(max_lat_accel_g * 9.81 / |curvature|)
  2. Curve preview: anticipatory deceleration before curves
  3. Perception horizon guardrail: don't outrun vision
  4. Speed planner: jerk-limited smooth transitions

This replaces the 12-layer serial suppression cascade that was previously
inline in av_stack.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from control.curve_capability import compute_turn_feasibility, curve_intent_state_weight
from trajectory.speed_planner import SpeedPlanner, SpeedPlannerConfig
from trajectory.utils import apply_speed_horizon_guardrail, compute_dynamic_effective_horizon


G = 9.81  # m/s^2

ACTIVE_LIMITER_CODE_MAP = {
    "none": 0,
    "comfort": 1,
    "preview": 2,
    "horizon": 3,
    "curve_cap": 4,
    "planner": 5,
    "curve_cap_tracking": 6,
    "feasibility_backstop": 7,
    "profile": 8,
}

CAP_TRACKING_MODE_CODE_MAP = {
    "inactive": 0,
    "catch_up": 1,
    "hold": 2,
}


def active_limiter_code(active_limiter: str) -> int:
    return int(ACTIVE_LIMITER_CODE_MAP.get(str(active_limiter or "none").strip().lower(), 0))


def cap_tracking_mode_code(mode: str) -> int:
    return int(CAP_TRACKING_MODE_CODE_MAP.get(str(mode or "inactive").strip().lower(), 0))


@dataclass
class SpeedGovernorConfig:
    """Configuration for the speed governor."""

    # Speed owner (T-SPEED-OWNER-CONSOLIDATION P2, 2026-10-18). "legacy_chain" = every limiter below runs (comfort →
    # profile → preview → horizon → curve cap → feasibility backstop → planner with speed_limit_bias). "unified_profile" =
    # the velocity profile (one lateral-accel budget, backward braking / forward accel passes) is the ONLY curve-speed
    # owner: comfort, preview, horizon and curve cap are bypassed and the planner bias is 0; the feasibility backstop
    # (a lateral-capability SAFETY ceiling) and the jerk-limited planner ramp remain. Kill-switch: legacy_chain.
    speed_owner_mode: str = "legacy_chain"

    # Comfort governor
    comfort_governor_max_lat_accel_g: float = 0.20
    # T-SPEED-OWNER-CONSOLIDATION P1 (2026-10-11): when the unified trajectory.lateral_accel_budget_g
    # is enabled, comfort and preview read it (scale 1.0) while the curve-cap estimator keeps the
    # legacy comfort value here so the cap's behaviour is unchanged until P2 retires it.
    curve_cap_comfort_lat_accel_g: Optional[float] = None
    comfort_governor_min_speed: float = 3.0
    curvature_calibration_scale: float = 1.0
    curvature_history_frames: int = 5

    # Curve preview (anticipatory deceleration)
    curve_preview_enabled: bool = True
    curve_preview_lookahead_scale: float = 1.6
    curve_preview_max_decel_mps2: float = 1.8
    curve_preview_min_curvature: float = 0.002

    # Horizon guardrail
    horizon_guardrail_enabled: bool = True
    horizon_guardrail_time_headway_s: float = 0.8
    horizon_guardrail_margin_m: float = 1.0
    horizon_guardrail_min_speed_mps: float = 3.0
    horizon_guardrail_gain: float = 1.0

    # Dynamic effective horizon parameters
    dynamic_effective_horizon_enabled: bool = True
    dynamic_effective_horizon_min_m: float = 3.0
    dynamic_effective_horizon_max_m: float = 20.0
    dynamic_effective_horizon_speed_scale: float = 0.35
    dynamic_effective_horizon_curvature_scale: float = 0.15
    dynamic_effective_horizon_confidence_floor: float = 0.6
    dynamic_effective_horizon_confidence_fallback: float = 1.0
    reference_lookahead_speed_min: float = 4.0
    reference_lookahead_speed_max: float = 10.0
    reference_lookahead_curvature_min: float = 0.002
    reference_lookahead_curvature_max: float = 0.015

    # Speed planner (jerk-limited)
    speed_planner_enabled: bool = True
    speed_planner_speed_limit_bias: float = -0.2

    # Curve capability cap (single-owner longitudinal curve authority)
    curve_cap_enabled: bool = False
    curve_cap_shadow_mode: bool = True
    curve_cap_estimator_enabled: bool = True
    curve_cap_hysteresis_enabled: bool = True
    curve_cap_entry_intent_min: float = 0.35
    curve_cap_commit_intent_min: float = 0.55
    curve_cap_max_decel_mps2: float = 1.6
    curve_cap_hysteresis_mps: float = 0.35
    curve_cap_min_speed_mps: float = 3.0
    curve_cap_margin_mps: float = 0.4
    # T-GOVERNOR-CURVE-CAP-LATCH (2026-10-07): only cap when the curve actually binds.
    # Legacy (False) applies `min(target, v_entry) − margin` even when v_entry ≫ target,
    # which pins the ego 0.4 m/s under its target for as long as ANY preview κ ≥
    # curve_cap_curvature_min is in the horizon (highway_65's R500 = exactly 0.002 → the
    # cap latched for whole runs and starved ACC on H2/H4/H8).
    curve_cap_only_when_binding: bool = False
    curve_cap_curvature_min: float = 0.002
    curve_cap_rise_min: float = 0.0005
    curve_cap_peak_lat_accel_g: float = 0.26
    curve_cap_use_preview_curvature: bool = True
    curve_cap_active_mild_enabled: bool = False
    curve_cap_active_mild_gate_min: float = 0.40
    curve_cap_active_mild_speed_on: float = 13.0
    curve_cap_active_mild_speed_full: float = 15.0
    curve_cap_active_mild_curvature_on: float = 0.0015
    curve_cap_active_mild_curvature_full: float = 0.0020
    curve_cap_active_mild_entry_reduction_mps: float = 0.8
    curve_cap_active_mild_commit_reduction_mps: float = 1.6
    feasibility_backstop_enabled: bool = True
    feasibility_backstop_on_frames: int = 3
    feasibility_backstop_overspeed_margin_mps: float = 0.2


@dataclass
class SpeedGovernorOutput:
    """Output from the speed governor."""

    target_speed: float
    comfort_speed: float
    preview_speed: Optional[float]
    horizon_speed: Optional[float]
    planned_speed: Optional[float]
    planned_accel: Optional[float]
    planned_jerk: Optional[float]
    planner_active: bool
    active_limiter: str  # "none", "comfort", "preview", "horizon", "curve_cap", "planner", "curve_cap_tracking"
    active_limiter_code: int = 0

    # Diagnostics for HDF5 / PhilViz
    horizon_guardrail_active: bool = False
    horizon_guardrail_margin_m: float = 0.0
    effective_horizon_m: float = 0.0
    horizon_diag: dict = field(default_factory=dict)
    curve_cap_speed: Optional[float] = None
    curve_cap_active: bool = False
    curve_cap_reason: str = "inactive"
    curve_cap_margin_mps: float = 0.0
    cap_tracking_active: bool = False
    cap_tracking_error_mps: float = 0.0
    cap_tracking_mode: str = "inactive"
    cap_tracking_mode_code: int = 0
    cap_tracking_recovery_frames: int = 0
    cap_tracking_hard_ceiling_applied: bool = False
    feasibility_backstop_active: bool = False
    feasibility_backstop_speed: Optional[float] = None
    profile_speed: Optional[float] = None
    profile_active: bool = False


class SpeedGovernor:
    """Computes target speed from track limits, comfort physics, and safety constraints.

    Replaces the 12-layer serial speed suppression cascade with 4 clean concerns:
    1. Comfort governor (physics-based lat accel limit)
    2. Curve preview (anticipatory deceleration)
    3. Perception horizon guardrail (don't outrun vision)
    4. Speed planner (jerk-limited transitions)
    """

    def __init__(self, config: SpeedGovernorConfig, planner_config: SpeedPlannerConfig) -> None:
        self.config = config
        self.speed_planner: Optional[SpeedPlanner] = None
        if config.speed_planner_enabled:
            self.speed_planner = SpeedPlanner(planner_config)
        self._curvature_history: list[float] = []
        self._curve_cap_last_speed: Optional[float] = None
        self._feasibility_backstop_counter: int = 0

    def reset(self) -> None:
        """Reset internal state (speed planner)."""
        if self.speed_planner is not None:
            self.speed_planner.reset()
        self._curvature_history.clear()
        self._curve_cap_last_speed = None
        self._feasibility_backstop_counter = 0

    def compute_target_speed(
        self,
        track_speed_limit: float,
        curvature: float,
        preview_curvature: Optional[float],
        perception_horizon_m: float,
        current_speed: float,
        timestamp: float,
        confidence: Optional[float] = None,
        curve_intent: float = 0.0,
        curve_intent_state: Optional[str] = None,
        curve_rise: float = 0.0,
        turn_feasibility_speed_limit_mps: Optional[float] = None,
        turn_feasibility_infeasible: bool = False,
        distance_to_curve: Optional[float] = None,
        curve_local_state: Optional[str] = None,
        curve_local_gate_weight: float = 0.0,
        local_curve_reference_active: bool = False,
        profile_speed: Optional[float] = None,
        profile_shadow_mode: bool = True,
        profile_accel_mps2: Optional[float] = None,
    ) -> SpeedGovernorOutput:
        """Compute the target speed for the longitudinal controller.

        Args:
            track_speed_limit: Safety speed limit from track config.
            curvature: Smoothed path curvature at the car position.
            preview_curvature: Curvature at lookahead distance (for preview decel).
            perception_horizon_m: How far perception can reliably see (meters).
            current_speed: Actual vehicle speed (m/s).
            timestamp: Current time (seconds).
            confidence: Perception confidence (0-1), or None.
            curve_intent: Canonical curve-intent score (0..1).
            curve_intent_state: Canonical curve-intent scheduler state.
            curve_rise: Local curvature rise proxy from phase scheduler.
            turn_feasibility_speed_limit_mps: Feasibility-based speed ceiling from controller.
            turn_feasibility_infeasible: Whether turn feasibility is currently infeasible.
            curve_local_state: Local curve scheduler state.
            curve_local_gate_weight: Local curve relevance weight [0, 1].
            local_curve_reference_active: Whether the local curve reference is authoritative.
            profile_accel_mps2: Tangential acceleration at the same station as profile_speed.

        Returns:
            SpeedGovernorOutput with target speed and diagnostics.
        """
        target = max(0.0, float(track_speed_limit))

        # --- 1. Comfort governor (with curvature history stabilization) ---
        abs_curv = abs(float(curvature)) if isinstance(curvature, (int, float)) else 0.0
        self._curvature_history.append(abs_curv)
        max_history = max(1, self.config.curvature_history_frames)
        if len(self._curvature_history) > max_history:
            self._curvature_history = self._curvature_history[-max_history:]
        stabilized_curvature = max(self._curvature_history)
        _unified = str(getattr(self.config, "speed_owner_mode", "legacy_chain")) == "unified_profile"
        comfort_speed = self._compute_comfort_speed(stabilized_curvature)
        if _unified:
            comfort_speed = float("inf")   # retired proxy: the profile owns the curve speed
        target = min(target, comfort_speed)

        # --- 1b. Velocity profile (additional speed ceiling — does NOT skip
        #     preview/curve_cap, which have side effects on lateral controller) ---
        profile_active_flag = False
        if profile_speed is not None and not profile_shadow_mode:
            target = min(target, float(profile_speed))
            profile_active_flag = True

        # --- 2. Curve preview (always runs — side effects feed curve intent/lookahead) ---
        preview_speed = None if _unified else self._compute_preview_speed(target, preview_curvature, distance_to_curve)
        if preview_speed is not None:
            target = min(target, preview_speed)

        # --- 3. Perception horizon guardrail ---
        horizon_speed, horizon_active, horizon_margin, eff_horizon, horizon_diag = (
            self._apply_horizon_guardrail(
                target, perception_horizon_m, current_speed, curvature, confidence
            )
        )
        if _unified:
            horizon_speed = None   # retired proxy
        if horizon_speed is not None:
            target = min(target, horizon_speed)

        # --- 3b. Curve capability cap (always runs — side effects feed intent state) ---
        curve_cap_speed, curve_cap_active, curve_cap_reason, curve_cap_margin_mps = (
            self._compute_curve_cap_speed(
                current_target=target,
                current_speed=current_speed,
                curvature=curvature,
                preview_curvature=preview_curvature,
                curve_intent=curve_intent,
                curve_intent_state=curve_intent_state,
                curve_rise=curve_rise,
                curve_local_state=curve_local_state,
                curve_local_gate_weight=curve_local_gate_weight,
                local_curve_reference_active=local_curve_reference_active,
            )
        )
        if _unified:
            curve_cap_speed = None; curve_cap_active = False   # retired proxy
        if curve_cap_speed is not None and not self.config.curve_cap_shadow_mode:
            target = min(target, curve_cap_speed)

        # --- 3c. Feasibility mismatch backstop ---
        feasibility_backstop_active = False
        feasibility_backstop_speed = None
        feasibility_limit_valid = (
            isinstance(turn_feasibility_speed_limit_mps, (int, float))
            and math.isfinite(float(turn_feasibility_speed_limit_mps))
            and float(turn_feasibility_speed_limit_mps) > 0.0
        )
        if self.config.feasibility_backstop_enabled and feasibility_limit_valid:
            feasibility_limit = float(turn_feasibility_speed_limit_mps)
            overspeed_margin = max(0.0, float(self.config.feasibility_backstop_overspeed_margin_mps))
            if bool(turn_feasibility_infeasible) and float(current_speed) > (feasibility_limit + overspeed_margin):
                self._feasibility_backstop_counter += 1
            else:
                self._feasibility_backstop_counter = max(0, self._feasibility_backstop_counter - 1)
            if self._feasibility_backstop_counter >= max(1, int(self.config.feasibility_backstop_on_frames)):
                feasibility_backstop_active = True
                feasibility_backstop_speed = feasibility_limit
                target = min(target, feasibility_limit)
        else:
            self._feasibility_backstop_counter = 0

        # Determine active limiter before planner smoothing
        active_limiter = "none"
        if target < track_speed_limit - 0.01:
            if comfort_speed <= target + 0.01:
                active_limiter = "comfort"
            elif profile_active_flag and profile_speed is not None and float(profile_speed) <= target + 0.01:
                active_limiter = "profile"
            elif preview_speed is not None and preview_speed <= target + 0.01:
                active_limiter = "preview"
            elif horizon_speed is not None and horizon_speed <= target + 0.01:
                active_limiter = "horizon"
            elif curve_cap_speed is not None and not self.config.curve_cap_shadow_mode:
                if curve_cap_speed <= target + 0.01:
                    active_limiter = "curve_cap"
            elif feasibility_backstop_active and feasibility_backstop_speed is not None:
                if feasibility_backstop_speed <= target + 0.01:
                    active_limiter = "feasibility_backstop"

        # --- 4. Speed planner (jerk-limited) ---
        planned_speed = None
        planned_accel = None
        planned_jerk = None
        planner_active = False
        cap_tracking_active = False
        cap_tracking_error_mps = 0.0
        cap_tracking_mode = "inactive"
        cap_tracking_recovery_frames = 0
        cap_tracking_hard_ceiling_applied = False
        # Cap tracking: use profile speed when profile is active, otherwise curve_cap
        cap_tracking_ceiling = None
        cap_tracking_reason = curve_cap_reason
        if profile_active_flag and profile_speed is not None:
            cap_tracking_ceiling = float(profile_speed)
            cap_tracking_reason = "profile"
        elif curve_cap_active and curve_cap_speed is not None and not self.config.curve_cap_shadow_mode:
            cap_tracking_ceiling = float(curve_cap_speed)
        cap_tracking_context_active = cap_tracking_ceiling is not None
        if self.speed_planner is not None:
            planner_target = target + (0.0 if _unified else self.config.speed_planner_speed_limit_bias)
            planner_target = max(0.0, planner_target)
            ps, pa, pj, pa_flag = self.speed_planner.step(
                planner_target,
                current_speed=current_speed,
                timestamp=timestamp,
                hard_upper_speed=(float(cap_tracking_ceiling) if cap_tracking_context_active else None),
                cap_active=cap_tracking_context_active,
                cap_reason=cap_tracking_reason,
                profile_accel_mps2=profile_accel_mps2 if _unified and profile_active_flag else None,
            )
            planned_speed = ps
            planned_accel = pa
            planned_jerk = pj
            planner_active = pa_flag
            cap_tracking_active = bool(
                getattr(self.speed_planner, "last_cap_tracking_active", False)
            )
            cap_tracking_error_mps = float(
                getattr(self.speed_planner, "last_cap_tracking_error_mps", 0.0) or 0.0
            )
            cap_tracking_mode = str(
                getattr(self.speed_planner, "last_cap_tracking_mode", "inactive") or "inactive"
            )
            cap_tracking_recovery_frames = int(
                getattr(self.speed_planner, "last_cap_tracking_recovery_frames", 0) or 0
            )
            if ps < target - 0.01:
                active_limiter = "planner"
            if cap_tracking_active:
                active_limiter = "curve_cap_tracking"
            target = ps
            if cap_tracking_context_active and cap_tracking_ceiling is not None:
                ceiling_eps = max(
                    0.0,
                    float(self.speed_planner.config.cap_tracking_hard_ceiling_epsilon_mps),
                )
                hard_ceiling = float(cap_tracking_ceiling) + ceiling_eps
                if target > hard_ceiling + 1e-6:
                    target = hard_ceiling
                    planned_speed = hard_ceiling
                    cap_tracking_hard_ceiling_applied = True
                if planned_speed is not None and planned_speed > hard_ceiling + 1e-6:
                    planned_speed = hard_ceiling
                    target = hard_ceiling
                    cap_tracking_hard_ceiling_applied = True
                cap_tracking_error_mps = max(0.0, target - float(cap_tracking_ceiling))
                if cap_tracking_hard_ceiling_applied:
                    cap_tracking_mode = "catch_up" if cap_tracking_active else cap_tracking_mode

        return SpeedGovernorOutput(
            target_speed=target,
            comfort_speed=comfort_speed,
            preview_speed=preview_speed,
            horizon_speed=horizon_speed,
            planned_speed=planned_speed,
            planned_accel=planned_accel,
            planned_jerk=planned_jerk,
            planner_active=planner_active,
            active_limiter=active_limiter,
            active_limiter_code=active_limiter_code(active_limiter),
            horizon_guardrail_active=horizon_active,
            horizon_guardrail_margin_m=horizon_margin,
            effective_horizon_m=eff_horizon,
            horizon_diag=horizon_diag,
            curve_cap_speed=curve_cap_speed,
            curve_cap_active=curve_cap_active,
            curve_cap_reason=curve_cap_reason,
            curve_cap_margin_mps=curve_cap_margin_mps,
            cap_tracking_active=cap_tracking_active,
            cap_tracking_error_mps=float(cap_tracking_error_mps),
            cap_tracking_mode=cap_tracking_mode,
            cap_tracking_mode_code=cap_tracking_mode_code(cap_tracking_mode),
            cap_tracking_recovery_frames=int(cap_tracking_recovery_frames),
            cap_tracking_hard_ceiling_applied=bool(cap_tracking_hard_ceiling_applied),
            feasibility_backstop_active=bool(feasibility_backstop_active),
            feasibility_backstop_speed=(
                float(feasibility_backstop_speed)
                if feasibility_backstop_speed is not None
                else None
            ),
            profile_speed=(
                float(profile_speed) if profile_speed is not None else None
            ),
            profile_active=profile_active_flag,
        )

    def _curve_cap_comfort_g(self) -> float:
        c = self.config.curve_cap_comfort_lat_accel_g
        return float(c) if c is not None else float(self.config.comfort_governor_max_lat_accel_g)

    def _compute_comfort_speed(self, curvature: float, a_lat_g: Optional[float] = None) -> float:
        """Physics-based comfortable speed: v = sqrt(a_lat_max / (|k| * scale))."""
        abs_curv = abs(float(curvature)) if isinstance(curvature, (int, float)) else 0.0
        scaled_curv = abs_curv * self.config.curvature_calibration_scale
        if scaled_curv < 1e-6:
            return float("inf")
        a_lat_max = (float(a_lat_g) if a_lat_g is not None else self.config.comfort_governor_max_lat_accel_g) * G
        v_comfort = math.sqrt(a_lat_max / scaled_curv)
        return max(v_comfort, self.config.comfort_governor_min_speed)

    def _compute_preview_speed(
        self, current_target: float, preview_curvature: Optional[float],
        distance_to_curve: Optional[float] = None,
    ) -> Optional[float]:
        """Anticipatory deceleration based on preview curvature ahead."""
        if not self.config.curve_preview_enabled:
            return None
        if preview_curvature is None:
            return None
        abs_curv = abs(float(preview_curvature))
        if abs_curv < self.config.curve_preview_min_curvature:
            return None

        scaled_curv = abs_curv * self.config.curvature_calibration_scale
        if scaled_curv < 1e-6:
            return None
        a_lat_max = self.config.comfort_governor_max_lat_accel_g * G
        curve_speed = math.sqrt(a_lat_max / scaled_curv)
        curve_speed = max(curve_speed, self.config.comfort_governor_min_speed)

        if curve_speed >= current_target:
            return None

        # v_entry^2 = v_curve^2 + 2 * decel * distance
        # For now use a fixed preview distance based on current speed
        if distance_to_curve is not None and distance_to_curve > 1.0:
            preview_distance = distance_to_curve
        else:
            preview_distance = max(1.0, current_target * 1.5)  # 1.5× speed ≈ 1.5s preview
        max_decel = self.config.curve_preview_max_decel_mps2
        v_entry_sq = curve_speed ** 2 + 2.0 * max_decel * preview_distance
        v_entry = math.sqrt(max(0.0, v_entry_sq))
        return min(current_target, v_entry)

    def _compute_curve_cap_speed(
        self,
        *,
        current_target: float,
        current_speed: float,
        curvature: float,
        preview_curvature: Optional[float],
        curve_intent: float,
        curve_intent_state: Optional[str],
        curve_rise: float,
        curve_local_state: Optional[str],
        curve_local_gate_weight: float,
        local_curve_reference_active: bool,
    ) -> tuple[Optional[float], bool, str, float]:
        """Compute optional curve capability cap speed and diagnostics."""
        if not self.config.curve_cap_enabled:
            self._curve_cap_last_speed = None
            return None, False, "disabled", 0.0

        k_now = abs(float(curvature)) if isinstance(curvature, (int, float)) else 0.0
        k_preview = (
            abs(float(preview_curvature))
            if isinstance(preview_curvature, (int, float))
            else 0.0
        )
        k_cap = max(k_now, k_preview)
        if k_cap < self.config.curve_cap_curvature_min:
            self._curve_cap_last_speed = None
            return None, False, "low_curvature", 0.0

        state_weight = curve_intent_state_weight(curve_intent_state)
        intent_value = max(float(curve_intent), float(state_weight))
        entry_active = intent_value >= self.config.curve_cap_entry_intent_min
        commit_active = intent_value >= self.config.curve_cap_commit_intent_min
        rise_active = float(curve_rise) >= self.config.curve_cap_rise_min
        # Map curvature preview bypasses perception-based intent gate:
        # if the map says a curve is ahead (k_preview > curvature_min), that
        # is sufficient intent — no need for perception-based curve_intent.
        map_preview_active = k_preview >= self.config.curve_cap_curvature_min
        if not (entry_active or commit_active or rise_active or map_preview_active):
            self._curve_cap_last_speed = None
            return None, False, "intent_low", 0.0

        k_used = k_cap
        if not self.config.curve_cap_use_preview_curvature:
            k_used = max(k_now, self.config.curve_cap_curvature_min)

        if self.config.curve_cap_estimator_enabled:
            feasibility = compute_turn_feasibility(
                speed_mps=max(float(current_target), float(current_speed)),
                curvature_abs=k_used,
                comfort_limit_g=self._curve_cap_comfort_g(),
                peak_limit_g=max(
                    self._curve_cap_comfort_g(),
                    self.config.curve_cap_peak_lat_accel_g,
                ),
                use_peak_bound=True,
                guardband_g=0.015,
                curvature_min=self.config.curve_cap_curvature_min,
                active_when=True,
            )
            curve_speed = float(feasibility.speed_limit_mps)
        else:
            curve_speed = self._compute_comfort_speed(k_used, a_lat_g=self._curve_cap_comfort_g())

        if not math.isfinite(curve_speed) or curve_speed <= 0.0:
            self._curve_cap_last_speed = None
            return None, False, "invalid_speed", 0.0

        preview_distance = max(1.0, float(current_target) * self.config.curve_preview_lookahead_scale)
        v_entry_sq = curve_speed ** 2 + 2.0 * self.config.curve_cap_max_decel_mps2 * preview_distance
        v_entry = math.sqrt(max(0.0, v_entry_sq))
        if self.config.curve_cap_only_when_binding and (v_entry - self.config.curve_cap_margin_mps) >= float(current_target):
            # The curve ahead allows a higher speed than the target already is: no cap.
            # (Legacy path below subtracts the margin from the target regardless.)
            self._curve_cap_last_speed = None
            return None, False, "not_binding", 0.0
        cap_speed = min(float(current_target), v_entry)
        cap_speed = max(self.config.curve_cap_min_speed_mps, cap_speed - self.config.curve_cap_margin_mps)

        if commit_active:
            reason = "commit"
        elif entry_active:
            reason = "entry"
        elif rise_active:
            reason = "rise"
        else:
            reason = "map_preview"   # was mislabelled "rise" before 2026-10-07
        local_state = str(curve_local_state or "").strip().upper()
        if local_state in {"ENTRY", "COMMIT"}:
            dynamic_state = local_state
        elif commit_active:
            dynamic_state = "COMMIT"
        elif entry_active:
            dynamic_state = "ENTRY"
        else:
            dynamic_state = str(curve_intent_state or "").strip().upper()
        dynamic_state_active = dynamic_state in {"ENTRY", "COMMIT"}
        if self.config.curve_cap_active_mild_enabled and dynamic_state_active:
            gate_min = float(self.config.curve_cap_active_mild_gate_min)
            gate_signal = float(curve_local_gate_weight or 0.0)
            gate_signal = max(gate_signal, curve_intent_state_weight(dynamic_state))
            if gate_signal <= 0.0 and not bool(local_curve_reference_active):
                gate_signal = intent_value
            gate_signal = max(0.0, min(1.0, gate_signal))
            if gate_signal >= gate_min:
                if gate_min >= 1.0:
                    gate_weight = 1.0
                else:
                    gate_weight = max(
                        0.0,
                        min(1.0, (gate_signal - gate_min) / max(1e-6, 1.0 - gate_min)),
                    )
                speed_on = float(self.config.curve_cap_active_mild_speed_on)
                speed_full = float(self.config.curve_cap_active_mild_speed_full)
                if speed_full <= speed_on:
                    speed_weight = 1.0 if float(current_speed) >= speed_on else 0.0
                elif float(current_speed) <= speed_on:
                    speed_weight = 0.0
                elif float(current_speed) >= speed_full:
                    speed_weight = 1.0
                else:
                    speed_weight = (float(current_speed) - speed_on) / max(1e-6, speed_full - speed_on)
                curvature_on = float(self.config.curve_cap_active_mild_curvature_on)
                curvature_full = float(self.config.curve_cap_active_mild_curvature_full)
                if curvature_full <= curvature_on:
                    curvature_weight = 1.0 if k_used >= curvature_on else 0.0
                elif k_used <= curvature_on:
                    curvature_weight = 0.0
                elif k_used >= curvature_full:
                    curvature_weight = 1.0
                else:
                    curvature_weight = (k_used - curvature_on) / max(1e-6, curvature_full - curvature_on)
                dynamic_weight = max(
                    0.0,
                    min(1.0, speed_weight * curvature_weight * gate_weight),
                )
                if dynamic_weight > 0.0:
                    reduction = (
                        float(self.config.curve_cap_active_mild_commit_reduction_mps)
                        if dynamic_state == "COMMIT"
                        else float(self.config.curve_cap_active_mild_entry_reduction_mps)
                    )
                    dynamic_cap = max(
                        self.config.curve_cap_min_speed_mps,
                        float(current_target) - reduction * dynamic_weight,
                    )
                    if dynamic_cap < cap_speed - 1e-6:
                        cap_speed = dynamic_cap
                        reason = (
                            "commit_dynamic_mild" if dynamic_state == "COMMIT" else "entry_dynamic_mild"
                        )

        if self.config.curve_cap_hysteresis_enabled and self._curve_cap_last_speed is not None:
            release_ceiling = self._curve_cap_last_speed + self.config.curve_cap_hysteresis_mps
            cap_speed = min(cap_speed, release_ceiling)
        self._curve_cap_last_speed = cap_speed

        margin_mps = max(0.0, float(current_target) - float(cap_speed))
        return float(cap_speed), True, reason, float(margin_mps)

    def _apply_horizon_guardrail(
        self,
        target_speed: float,
        perception_horizon_m: float,
        current_speed: float,
        curvature: float,
        confidence: Optional[float],
    ) -> tuple[Optional[float], bool, float, float, dict]:
        """Apply perception horizon guardrail: don't outrun your vision."""
        if not self.config.horizon_guardrail_enabled:
            return None, False, 0.0, perception_horizon_m, {}

        horizon_config = {
            "dynamic_effective_horizon_enabled": self.config.dynamic_effective_horizon_enabled,
            "dynamic_effective_horizon_min_m": self.config.dynamic_effective_horizon_min_m,
            "dynamic_effective_horizon_max_m": self.config.dynamic_effective_horizon_max_m,
            "dynamic_effective_horizon_speed_scale": self.config.dynamic_effective_horizon_speed_scale,
            "dynamic_effective_horizon_curvature_scale": self.config.dynamic_effective_horizon_curvature_scale,
            "dynamic_effective_horizon_confidence_floor": self.config.dynamic_effective_horizon_confidence_floor,
            "dynamic_effective_horizon_confidence_fallback": self.config.dynamic_effective_horizon_confidence_fallback,
            "reference_lookahead_speed_min": self.config.reference_lookahead_speed_min,
            "reference_lookahead_speed_max": self.config.reference_lookahead_speed_max,
            "reference_lookahead_curvature_min": self.config.reference_lookahead_curvature_min,
            "reference_lookahead_curvature_max": self.config.reference_lookahead_curvature_max,
            "speed_horizon_guardrail_enabled": True,
            "speed_horizon_guardrail_time_headway_s": self.config.horizon_guardrail_time_headway_s,
            "speed_horizon_guardrail_margin_m": self.config.horizon_guardrail_margin_m,
            "speed_horizon_guardrail_min_speed_mps": self.config.horizon_guardrail_min_speed_mps,
            "speed_horizon_guardrail_gain": self.config.horizon_guardrail_gain,
        }

        horizon_diag = compute_dynamic_effective_horizon(
            base_horizon_m=float(perception_horizon_m),
            current_speed_mps=float(current_speed),
            path_curvature=float(curvature),
            confidence=float(confidence) if isinstance(confidence, (int, float)) else None,
            config=horizon_config,
        )

        eff_horizon = float(horizon_diag.get("diag_dynamic_effective_horizon_m", perception_horizon_m))
        applied = float(horizon_diag.get("diag_dynamic_effective_horizon_applied", 0.0)) > 0.5

        guardrail_result = apply_speed_horizon_guardrail(
            target_speed_mps=float(target_speed),
            effective_horizon_m=eff_horizon,
            dynamic_horizon_applied=applied,
            config=horizon_config,
        )

        horizon_speed = float(guardrail_result.get("target_speed_mps", target_speed))
        guardrail_active = float(guardrail_result.get("diag_speed_horizon_guardrail_active", 0.0)) > 0.5
        margin = float(guardrail_result.get("diag_speed_horizon_guardrail_margin_m", 0.0))

        full_diag = {**horizon_diag, **guardrail_result}

        if not guardrail_active:
            return None, False, margin, eff_horizon, full_diag

        return horizon_speed, True, margin, eff_horizon, full_diag


def unified_lateral_accel_budget_g(trajectory_cfg: dict) -> Optional[float]:
    """The single lateral-accel budget (g) when `trajectory.lateral_accel_budget_enabled` is true,
    else None (legacy per-owner values apply). T-SPEED-OWNER-CONSOLIDATION P1."""
    if not isinstance(trajectory_cfg, dict) or not bool(trajectory_cfg.get("lateral_accel_budget_enabled", False)):
        return None
    try:
        g = float(trajectory_cfg.get("lateral_accel_budget_g", 0.08))
    except (TypeError, ValueError):
        return None
    return g if g > 0.0 else None


def free_flow_target_speed(trajectory_cfg: dict, cruise_mps: float, base_profile_speed_mps: Optional[float],
                           posted_limit_mps: Optional[float] = None) -> Optional[float]:
    """The speed the unified profile settles at HERE with no lead in front (T-LC-DESIGN-SPEED-RAMPING, 2026-11-26): the configured
    target under the BASE velocity profile and the posted limit — no planner ramp, no lead-rebuilt profile, no stale-perception hold.
    None when no profile owns the speed (`speed_owner_mode` ≠ unified_profile, or no base profile): the legacy chain's other limiters
    have no closed form."""
    if not isinstance(trajectory_cfg, dict) or str(trajectory_cfg.get("speed_owner_mode", "legacy_chain")) != "unified_profile":
        return None
    if base_profile_speed_mps is None:
        return None
    try:
        limits = [float(cruise_mps), float(base_profile_speed_mps)]
        if posted_limit_mps is not None and float(posted_limit_mps) > 0.0:
            limits.append(float(posted_limit_mps))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(x) and x > 0.0 for x in limits):   # min() does not propagate NaN: test the inputs, not the result
        return None
    return min(limits)


def build_speed_governor(trajectory_cfg: dict, speed_planner_cfg: dict) -> SpeedGovernor:
    """Build a SpeedGovernor from the config dictionaries."""
    gov_cfg_section = trajectory_cfg.get("speed_governor", {})

    # T-SPEED-OWNER-CONSOLIDATION P1: one lateral-accel budget for every owner that computes
    # v = sqrt(a_lat / kappa) — velocity profile (orchestrator), comfort governor, curve preview.
    # Legacy: comfort 0.20 g / curvature_calibration_scale 2.5 = 0.08 g effective; profile 0.05 g.
    legacy_comfort_g = float(gov_cfg_section.get("comfort_governor_max_lat_accel_g", 0.20))
    legacy_scale = float(gov_cfg_section.get("curvature_calibration_scale", 1.0))
    budget_g = unified_lateral_accel_budget_g(trajectory_cfg)
    comfort_g = budget_g if budget_g is not None else legacy_comfort_g
    scale = 1.0 if budget_g is not None else legacy_scale
    # The curve-cap estimator keeps the legacy comfort limit until P2 retires the cap.
    cap_comfort_g = legacy_comfort_g if budget_g is not None else None

    gov_config = SpeedGovernorConfig(
        speed_owner_mode=str(trajectory_cfg.get("speed_owner_mode", "legacy_chain")),
        comfort_governor_max_lat_accel_g=comfort_g,
        curve_cap_comfort_lat_accel_g=cap_comfort_g,
        comfort_governor_min_speed=float(
            gov_cfg_section.get("comfort_governor_min_speed",
                                trajectory_cfg.get("min_speed_floor", 3.0))
        ),
        curvature_calibration_scale=scale,
        curvature_history_frames=int(
            gov_cfg_section.get("curvature_history_frames", 5)
        ),
        curve_preview_enabled=bool(
            gov_cfg_section.get("curve_preview_enabled",
                                trajectory_cfg.get("curve_speed_preview_enabled", True))
        ),
        curve_preview_lookahead_scale=float(
            gov_cfg_section.get("curve_preview_lookahead_scale",
                                trajectory_cfg.get("curve_speed_preview_lookahead_scale", 1.6))
        ),
        curve_preview_max_decel_mps2=float(
            gov_cfg_section.get("curve_preview_max_decel_mps2",
                                trajectory_cfg.get("curve_speed_preview_decel", 1.8))
        ),
        curve_preview_min_curvature=float(
            gov_cfg_section.get("curve_preview_min_curvature",
                                trajectory_cfg.get("curve_speed_preview_min_curvature", 0.002))
        ),
        horizon_guardrail_enabled=bool(
            gov_cfg_section.get("horizon_guardrail_enabled",
                                trajectory_cfg.get("speed_horizon_guardrail_enabled", True))
        ),
        horizon_guardrail_time_headway_s=float(
            gov_cfg_section.get("horizon_guardrail_time_headway_s",
                                trajectory_cfg.get("speed_horizon_guardrail_time_headway_s", 0.8))
        ),
        horizon_guardrail_margin_m=float(
            gov_cfg_section.get("horizon_guardrail_margin_m",
                                trajectory_cfg.get("speed_horizon_guardrail_margin_m", 1.0))
        ),
        horizon_guardrail_min_speed_mps=float(
            gov_cfg_section.get("horizon_guardrail_min_speed_mps",
                                trajectory_cfg.get("speed_horizon_guardrail_min_speed_mps", 3.0))
        ),
        horizon_guardrail_gain=float(
            gov_cfg_section.get("horizon_guardrail_gain",
                                trajectory_cfg.get("speed_horizon_guardrail_gain", 1.0))
        ),
        dynamic_effective_horizon_enabled=bool(
            gov_cfg_section.get("dynamic_effective_horizon_enabled",
                                trajectory_cfg.get("dynamic_effective_horizon_enabled", True))
        ),
        dynamic_effective_horizon_min_m=float(
            gov_cfg_section.get("dynamic_effective_horizon_min_m",
                                trajectory_cfg.get("dynamic_effective_horizon_min_m", 3.0))
        ),
        dynamic_effective_horizon_max_m=float(
            gov_cfg_section.get("dynamic_effective_horizon_max_m",
                                trajectory_cfg.get("dynamic_effective_horizon_max_m", 20.0))
        ),
        dynamic_effective_horizon_speed_scale=float(
            gov_cfg_section.get("dynamic_effective_horizon_speed_scale",
                                trajectory_cfg.get("dynamic_effective_horizon_speed_scale", 0.35))
        ),
        dynamic_effective_horizon_curvature_scale=float(
            gov_cfg_section.get("dynamic_effective_horizon_curvature_scale",
                                trajectory_cfg.get("dynamic_effective_horizon_curvature_scale", 0.15))
        ),
        dynamic_effective_horizon_confidence_floor=float(
            gov_cfg_section.get("dynamic_effective_horizon_confidence_floor",
                                trajectory_cfg.get("dynamic_effective_horizon_confidence_floor", 0.6))
        ),
        dynamic_effective_horizon_confidence_fallback=float(
            gov_cfg_section.get("dynamic_effective_horizon_confidence_fallback",
                                trajectory_cfg.get("dynamic_effective_horizon_confidence_fallback", 1.0))
        ),
        reference_lookahead_speed_min=float(
            trajectory_cfg.get("reference_lookahead_speed_min", 4.0)
        ),
        reference_lookahead_speed_max=float(
            trajectory_cfg.get("reference_lookahead_speed_max", 10.0)
        ),
        reference_lookahead_curvature_min=float(
            trajectory_cfg.get("reference_lookahead_curvature_min", 0.002)
        ),
        reference_lookahead_curvature_max=float(
            trajectory_cfg.get("reference_lookahead_curvature_max", 0.015)
        ),
        speed_planner_enabled=bool(speed_planner_cfg.get("enabled", False)),
        speed_planner_speed_limit_bias=float(
            speed_planner_cfg.get("speed_limit_bias", 0.0)
        ),
        curve_cap_enabled=bool(
            gov_cfg_section.get("curve_cap_enabled", trajectory_cfg.get("curve_cap_enabled", False))
        ),
        curve_cap_shadow_mode=bool(
            gov_cfg_section.get(
                "curve_cap_shadow_mode",
                trajectory_cfg.get("curve_cap_shadow_mode", True),
            )
        ),
        curve_cap_estimator_enabled=bool(
            gov_cfg_section.get(
                "curve_cap_estimator_enabled",
                trajectory_cfg.get("curve_cap_estimator_enabled", True),
            )
        ),
        curve_cap_hysteresis_enabled=bool(
            gov_cfg_section.get(
                "curve_cap_hysteresis_enabled",
                trajectory_cfg.get("curve_cap_hysteresis_enabled", True),
            )
        ),
        curve_cap_entry_intent_min=float(
            gov_cfg_section.get(
                "curve_cap_entry_intent_min",
                trajectory_cfg.get("curve_cap_entry_intent_min", 0.35),
            )
        ),
        curve_cap_commit_intent_min=float(
            gov_cfg_section.get(
                "curve_cap_commit_intent_min",
                trajectory_cfg.get("curve_cap_commit_intent_min", 0.55),
            )
        ),
        curve_cap_max_decel_mps2=float(
            gov_cfg_section.get(
                "curve_cap_max_decel_mps2",
                trajectory_cfg.get("curve_cap_max_decel_mps2", 1.6),
            )
        ),
        curve_cap_hysteresis_mps=float(
            gov_cfg_section.get(
                "curve_cap_hysteresis_mps",
                trajectory_cfg.get("curve_cap_hysteresis_mps", 0.35),
            )
        ),
        curve_cap_min_speed_mps=float(
            gov_cfg_section.get(
                "curve_cap_min_speed_mps",
                trajectory_cfg.get("curve_cap_min_speed_mps", 3.0),
            )
        ),
        curve_cap_margin_mps=float(
            gov_cfg_section.get(
                "curve_cap_margin_mps",
                trajectory_cfg.get("curve_cap_margin_mps", 0.4),
            )
        ),
        curve_cap_only_when_binding=bool(
            gov_cfg_section.get("curve_cap_only_when_binding", False)
        ),
        curve_cap_curvature_min=float(
            gov_cfg_section.get(
                "curve_cap_curvature_min",
                trajectory_cfg.get("curve_cap_curvature_min", 0.002),
            )
        ),
        curve_cap_rise_min=float(
            gov_cfg_section.get(
                "curve_cap_rise_min",
                trajectory_cfg.get("curve_cap_rise_min", 0.0005),
            )
        ),
        curve_cap_peak_lat_accel_g=float(
            gov_cfg_section.get(
                "curve_cap_peak_lat_accel_g",
                trajectory_cfg.get("curve_cap_peak_lat_accel_g", 0.26),
            )
        ),
        curve_cap_use_preview_curvature=bool(
            gov_cfg_section.get(
                "curve_cap_use_preview_curvature",
                trajectory_cfg.get("curve_cap_use_preview_curvature", True),
            )
        ),
        curve_cap_active_mild_enabled=bool(
            gov_cfg_section.get(
                "curve_cap_active_mild_enabled",
                trajectory_cfg.get("curve_cap_active_mild_enabled", False),
            )
        ),
        curve_cap_active_mild_gate_min=float(
            gov_cfg_section.get(
                "curve_cap_active_mild_gate_min",
                trajectory_cfg.get("curve_cap_active_mild_gate_min", 0.40),
            )
        ),
        curve_cap_active_mild_speed_on=float(
            gov_cfg_section.get(
                "curve_cap_active_mild_speed_on",
                trajectory_cfg.get("curve_cap_active_mild_speed_on", 13.0),
            )
        ),
        curve_cap_active_mild_speed_full=float(
            gov_cfg_section.get(
                "curve_cap_active_mild_speed_full",
                trajectory_cfg.get("curve_cap_active_mild_speed_full", 15.0),
            )
        ),
        curve_cap_active_mild_curvature_on=float(
            gov_cfg_section.get(
                "curve_cap_active_mild_curvature_on",
                trajectory_cfg.get("curve_cap_active_mild_curvature_on", 0.0015),
            )
        ),
        curve_cap_active_mild_curvature_full=float(
            gov_cfg_section.get(
                "curve_cap_active_mild_curvature_full",
                trajectory_cfg.get("curve_cap_active_mild_curvature_full", 0.0020),
            )
        ),
        curve_cap_active_mild_entry_reduction_mps=float(
            gov_cfg_section.get(
                "curve_cap_active_mild_entry_reduction_mps",
                trajectory_cfg.get("curve_cap_active_mild_entry_reduction_mps", 0.8),
            )
        ),
        curve_cap_active_mild_commit_reduction_mps=float(
            gov_cfg_section.get(
                "curve_cap_active_mild_commit_reduction_mps",
                trajectory_cfg.get("curve_cap_active_mild_commit_reduction_mps", 1.6),
            )
        ),
        feasibility_backstop_enabled=bool(
            gov_cfg_section.get(
                "feasibility_backstop_enabled",
                trajectory_cfg.get("feasibility_backstop_enabled", True),
            )
        ),
        feasibility_backstop_on_frames=int(
            gov_cfg_section.get(
                "feasibility_backstop_on_frames",
                trajectory_cfg.get("feasibility_backstop_on_frames", 3),
            )
        ),
        feasibility_backstop_overspeed_margin_mps=float(
            gov_cfg_section.get(
                "feasibility_backstop_overspeed_margin_mps",
                trajectory_cfg.get("feasibility_backstop_overspeed_margin_mps", 0.2),
            )
        ),
    )

    planner_config = SpeedPlannerConfig(
        max_accel=float(speed_planner_cfg.get("max_accel", 2.0)),
        max_decel=float(speed_planner_cfg.get("max_decel", 2.5)),
        max_jerk=float(speed_planner_cfg.get("max_jerk", 1.2)),
        max_jerk_min=float(speed_planner_cfg.get("max_jerk_min", 0.0)),
        max_jerk_max=float(speed_planner_cfg.get("max_jerk_max", 0.0)),
        jerk_error_min=float(speed_planner_cfg.get("jerk_error_min", 0.0)),
        jerk_error_max=float(speed_planner_cfg.get("jerk_error_max", 0.0)),
        min_speed=float(speed_planner_cfg.get("min_speed", 0.0)),
        launch_speed_floor=float(speed_planner_cfg.get("launch_speed_floor", 0.0)),
        launch_speed_floor_threshold=float(speed_planner_cfg.get("launch_speed_floor_threshold", 0.0)),
        reset_gap_seconds=float(speed_planner_cfg.get("reset_gap_seconds", 0.5)),
        sync_speed_threshold=float(speed_planner_cfg.get("sync_speed_threshold", 3.0)),
        default_dt=float(speed_planner_cfg.get("default_dt", 1.0 / 30.0)),
        speed_error_gain=float(speed_planner_cfg.get("speed_error_gain", 0.0)),
        speed_error_max_delta=float(speed_planner_cfg.get("speed_error_max_delta", 0.0)),
        speed_error_deadband=float(speed_planner_cfg.get("speed_error_deadband", 0.0)),
        sync_under_target=bool(speed_planner_cfg.get("sync_under_target", True)),
        sync_under_target_error=float(speed_planner_cfg.get("sync_under_target_error", 0.2)),
        use_speed_dependent_limits=bool(speed_planner_cfg.get("use_speed_dependent_limits", False)),
        accel_speed_min=float(speed_planner_cfg.get("accel_speed_min", 0.0)),
        accel_speed_max=float(speed_planner_cfg.get("accel_speed_max", 0.0)),
        max_accel_at_speed_min=float(speed_planner_cfg.get("max_accel_at_speed_min", 0.0)),
        max_accel_at_speed_max=float(speed_planner_cfg.get("max_accel_at_speed_max", 0.0)),
        decel_speed_min=float(speed_planner_cfg.get("decel_speed_min", 0.0)),
        decel_speed_max=float(speed_planner_cfg.get("decel_speed_max", 0.0)),
        max_decel_at_speed_min=float(speed_planner_cfg.get("max_decel_at_speed_min", 0.0)),
        max_decel_at_speed_max=float(speed_planner_cfg.get("max_decel_at_speed_max", 0.0)),
        enforce_desired_speed_slew=bool(speed_planner_cfg.get("enforce_desired_speed_slew", False)),
        cap_tracking_enabled=bool(speed_planner_cfg.get("cap_tracking_enabled", False)),
        cap_tracking_error_on_mps=float(speed_planner_cfg.get("cap_tracking_error_on_mps", 0.35)),
        cap_tracking_error_off_mps=float(speed_planner_cfg.get("cap_tracking_error_off_mps", 0.12)),
        cap_tracking_hold_frames=int(speed_planner_cfg.get("cap_tracking_hold_frames", 4)),
        cap_tracking_decel_gain=float(speed_planner_cfg.get("cap_tracking_decel_gain", 2.0)),
        cap_tracking_jerk_gain=float(speed_planner_cfg.get("cap_tracking_jerk_gain", 1.2)),
        cap_tracking_max_decel_mps2=float(speed_planner_cfg.get("cap_tracking_max_decel_mps2", 3.4)),
        cap_tracking_max_jerk_mps3=float(speed_planner_cfg.get("cap_tracking_max_jerk_mps3", 2.8)),
        cap_tracking_hard_ceiling_epsilon_mps=float(
            speed_planner_cfg.get("cap_tracking_hard_ceiling_epsilon_mps", 0.05)
        ),
    )

    return SpeedGovernor(gov_config, planner_config)
