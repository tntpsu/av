"""
Unit tests for control/speed_governor.py.

Tests the SpeedGovernor in isolation (no av_stack.py dependency):
- Comfort governor physics
- Preview deceleration
- Horizon guardrail
- Speed planner integration
- Edge cases
- Active limiter attribution
"""

import math

import pytest

from control.speed_governor import (
    SpeedGovernor,
    SpeedGovernorConfig,
    SpeedGovernorOutput,
    active_limiter_code,
    build_speed_governor,
    free_flow_target_speed,
    G,
)
from trajectory.speed_planner import SpeedPlannerConfig


def _make_governor(
    max_lat_accel_g: float = 0.25,
    planner_enabled: bool = True,
    horizon_enabled: bool = True,
    preview_enabled: bool = True,
    curvature_calibration_scale: float = 1.0,
    curvature_history_frames: int = 5,
    **overrides,
) -> SpeedGovernor:
    """Helper to build a SpeedGovernor with common defaults."""
    gov_cfg = SpeedGovernorConfig(
        comfort_governor_max_lat_accel_g=max_lat_accel_g,
        comfort_governor_min_speed=3.0,
        curvature_calibration_scale=curvature_calibration_scale,
        curvature_history_frames=curvature_history_frames,
        curve_preview_enabled=preview_enabled,
        curve_preview_lookahead_scale=1.6,
        curve_preview_max_decel_mps2=1.8,
        curve_preview_min_curvature=0.002,
        horizon_guardrail_enabled=horizon_enabled,
        horizon_guardrail_time_headway_s=overrides.get("time_headway", 0.8),
        horizon_guardrail_margin_m=1.0,
        horizon_guardrail_min_speed_mps=3.0,
        horizon_guardrail_gain=1.0,
        dynamic_effective_horizon_enabled=horizon_enabled,
        speed_planner_enabled=planner_enabled,
        speed_planner_speed_limit_bias=0.0,
        curve_cap_enabled=bool(overrides.get("curve_cap_enabled", False)),
        curve_cap_shadow_mode=bool(overrides.get("curve_cap_shadow_mode", True)),
        curve_cap_estimator_enabled=bool(overrides.get("curve_cap_estimator_enabled", True)),
        curve_cap_hysteresis_enabled=bool(overrides.get("curve_cap_hysteresis_enabled", True)),
        curve_cap_entry_intent_min=float(overrides.get("curve_cap_entry_intent_min", 0.35)),
        curve_cap_commit_intent_min=float(overrides.get("curve_cap_commit_intent_min", 0.55)),
        curve_cap_max_decel_mps2=float(overrides.get("curve_cap_max_decel_mps2", 1.6)),
        curve_cap_hysteresis_mps=float(overrides.get("curve_cap_hysteresis_mps", 0.35)),
        curve_cap_min_speed_mps=float(overrides.get("curve_cap_min_speed_mps", 3.0)),
        curve_cap_margin_mps=float(overrides.get("curve_cap_margin_mps", 0.4)),
        curve_cap_curvature_min=float(overrides.get("curve_cap_curvature_min", 0.002)),
        curve_cap_rise_min=float(overrides.get("curve_cap_rise_min", 0.0005)),
        curve_cap_peak_lat_accel_g=float(overrides.get("curve_cap_peak_lat_accel_g", 0.26)),
        curve_cap_use_preview_curvature=bool(overrides.get("curve_cap_use_preview_curvature", True)),
        curve_cap_active_mild_enabled=bool(overrides.get("curve_cap_active_mild_enabled", False)),
        curve_cap_active_mild_gate_min=float(overrides.get("curve_cap_active_mild_gate_min", 0.40)),
        curve_cap_active_mild_speed_on=float(overrides.get("curve_cap_active_mild_speed_on", 13.0)),
        curve_cap_active_mild_speed_full=float(overrides.get("curve_cap_active_mild_speed_full", 15.0)),
        curve_cap_active_mild_curvature_on=float(
            overrides.get("curve_cap_active_mild_curvature_on", 0.0015)
        ),
        curve_cap_active_mild_curvature_full=float(
            overrides.get("curve_cap_active_mild_curvature_full", 0.0020)
        ),
        curve_cap_active_mild_entry_reduction_mps=float(
            overrides.get("curve_cap_active_mild_entry_reduction_mps", 0.8)
        ),
        curve_cap_active_mild_commit_reduction_mps=float(
            overrides.get("curve_cap_active_mild_commit_reduction_mps", 1.6)
        ),
        feasibility_backstop_enabled=bool(overrides.get("feasibility_backstop_enabled", True)),
        feasibility_backstop_on_frames=int(overrides.get("feasibility_backstop_on_frames", 3)),
        feasibility_backstop_overspeed_margin_mps=float(
            overrides.get("feasibility_backstop_overspeed_margin_mps", 0.2)
        ),
    )
    planner_cfg = SpeedPlannerConfig(
        max_accel=2.0, max_decel=2.5, max_jerk=1.2, default_dt=1.0 / 30.0,
    )
    return SpeedGovernor(gov_cfg, planner_cfg)


# --- Comfort Governor Physics ---

class TestComfortGovernor:
    def test_straight_road_no_limit(self):
        """Zero curvature should not limit speed."""
        gov = _make_governor(planner_enabled=False, horizon_enabled=False)
        out = gov.compute_target_speed(
            track_speed_limit=12.0, curvature=0.0, preview_curvature=None,
            perception_horizon_m=20.0, current_speed=5.0, timestamp=0.0,
        )
        assert out.target_speed == 12.0
        assert out.comfort_speed == float("inf")
        assert out.active_limiter == "none"

    def test_comfort_speed_matches_physics(self):
        """v_comfort = sqrt(a_lat_max / |curvature|) should match."""
        max_g = 0.25
        curvature = 0.01  # 100m radius
        expected = math.sqrt(max_g * G / curvature)

        gov = _make_governor(max_lat_accel_g=max_g, planner_enabled=False,
                             horizon_enabled=False, preview_enabled=False)
        out = gov.compute_target_speed(
            track_speed_limit=20.0, curvature=curvature, preview_curvature=None,
            perception_horizon_m=20.0, current_speed=5.0, timestamp=0.0,
        )
        assert abs(out.comfort_speed - expected) < 0.01
        assert abs(out.target_speed - expected) < 0.01
        assert out.active_limiter == "comfort"

    def test_comfort_respects_min_speed(self):
        """Very tight curvature should floor at min_speed."""
        gov = _make_governor(planner_enabled=False, horizon_enabled=False,
                             preview_enabled=False)
        out = gov.compute_target_speed(
            track_speed_limit=12.0, curvature=1.0, preview_curvature=None,
            perception_horizon_m=20.0, current_speed=5.0, timestamp=0.0,
        )
        assert out.comfort_speed >= 3.0

    def test_higher_lat_accel_allows_higher_speed(self):
        """Raising max_lat_accel_g should increase comfort speed."""
        curvature = 0.01
        gov_low = _make_governor(max_lat_accel_g=0.15, planner_enabled=False,
                                  horizon_enabled=False, preview_enabled=False)
        gov_high = _make_governor(max_lat_accel_g=0.35, planner_enabled=False,
                                   horizon_enabled=False, preview_enabled=False)
        out_low = gov_low.compute_target_speed(
            20.0, curvature, None, 20.0, 5.0, 0.0)
        out_high = gov_high.compute_target_speed(
            20.0, curvature, None, 20.0, 5.0, 0.0)
        assert out_high.comfort_speed > out_low.comfort_speed

    def test_track_limit_caps_comfort(self):
        """If track limit is below comfort speed, target should be track limit."""
        gov = _make_governor(planner_enabled=False, horizon_enabled=False,
                             preview_enabled=False)
        out = gov.compute_target_speed(
            track_speed_limit=5.0, curvature=0.0, preview_curvature=None,
            perception_horizon_m=20.0, current_speed=3.0, timestamp=0.0,
        )
        assert out.target_speed == 5.0
        assert out.active_limiter == "none"


# --- Preview Deceleration ---

class TestPreviewDecel:
    def test_preview_reduces_speed_before_curve(self):
        """Preview curvature tighter than current should reduce speed."""
        gov = _make_governor(planner_enabled=False, horizon_enabled=False)
        out = gov.compute_target_speed(
            track_speed_limit=12.0, curvature=0.0,
            preview_curvature=0.05,  # tight curve ahead (20m radius)
            perception_horizon_m=20.0, current_speed=10.0, timestamp=0.0,
        )
        assert out.preview_speed is not None
        assert out.target_speed < 12.0
        assert out.active_limiter in ("comfort", "preview")

    def test_no_preview_on_straight(self):
        """No preview decel when preview curvature is below threshold."""
        gov = _make_governor(planner_enabled=False, horizon_enabled=False)
        out = gov.compute_target_speed(
            track_speed_limit=12.0, curvature=0.0,
            preview_curvature=0.001,  # below min threshold
            perception_horizon_m=20.0, current_speed=5.0, timestamp=0.0,
        )
        assert out.preview_speed is None
        assert out.target_speed == 12.0

    def test_no_preview_when_disabled(self):
        """Preview should not fire when disabled."""
        gov = _make_governor(planner_enabled=False, horizon_enabled=False,
                             preview_enabled=False)
        out = gov.compute_target_speed(
            track_speed_limit=12.0, curvature=0.0,
            preview_curvature=0.03,
            perception_horizon_m=20.0, current_speed=10.0, timestamp=0.0,
        )
        assert out.preview_speed is None


# --- Horizon Guardrail ---

class TestHorizonGuardrail:
    def test_long_horizon_no_limit(self):
        """With 20m perception horizon and 0.8s headway, speed up to
        (20-1)/0.8 = 23.75 m/s allowed, so 12 m/s target should pass."""
        gov = _make_governor(planner_enabled=False, preview_enabled=False)
        out = gov.compute_target_speed(
            track_speed_limit=12.0, curvature=0.0, preview_curvature=None,
            perception_horizon_m=20.0, current_speed=5.0, timestamp=0.0,
        )
        assert out.target_speed == 12.0
        assert not out.horizon_guardrail_active

    def test_short_horizon_caps_speed(self):
        """With only 5m perception horizon: allowed = (5-1)/0.8 = 5.0 m/s."""
        gov = _make_governor(planner_enabled=False, preview_enabled=False)
        out = gov.compute_target_speed(
            track_speed_limit=12.0, curvature=0.0, preview_curvature=None,
            perception_horizon_m=5.0, current_speed=3.0, timestamp=0.0,
        )
        assert out.target_speed <= 5.5
        assert out.horizon_guardrail_active
        assert out.active_limiter == "horizon"

    def test_guardrail_disabled(self):
        """When guardrail is disabled, no horizon speed limit."""
        gov = _make_governor(planner_enabled=False, horizon_enabled=False,
                             preview_enabled=False)
        out = gov.compute_target_speed(
            track_speed_limit=12.0, curvature=0.0, preview_curvature=None,
            perception_horizon_m=3.0, current_speed=5.0, timestamp=0.0,
        )
        assert out.target_speed == 12.0
        assert not out.horizon_guardrail_active


# --- Speed Planner Integration ---

class TestPlannerIntegration:
    def test_planner_jerk_limits_ramp(self):
        """With planner enabled, speed should ramp gradually, not jump."""
        gov = _make_governor(horizon_enabled=False, preview_enabled=False)
        out = gov.compute_target_speed(
            track_speed_limit=12.0, curvature=0.0, preview_curvature=None,
            perception_horizon_m=20.0, current_speed=0.0, timestamp=0.0,
        )
        assert out.planned_speed is not None
        assert out.planned_speed < 12.0
        assert out.planned_speed > 0.0
        assert out.planner_active

    def test_planner_eventually_reaches_target(self):
        """Over many steps, planner should converge to target."""
        gov = _make_governor(horizon_enabled=False, preview_enabled=False)
        dt = 1.0 / 30.0
        speed = 0.0
        for i in range(300):
            out = gov.compute_target_speed(
                track_speed_limit=10.0, curvature=0.0, preview_curvature=None,
                perception_horizon_m=20.0, current_speed=speed, timestamp=i * dt,
            )
            speed = out.target_speed
        assert speed > 9.0, f"Should converge to ~10, got {speed}"

    def test_planner_disabled(self):
        """Without planner, target speed is computed but not jerk-limited."""
        gov = _make_governor(planner_enabled=False, horizon_enabled=False,
                             preview_enabled=False)
        out = gov.compute_target_speed(
            track_speed_limit=12.0, curvature=0.0, preview_curvature=None,
            perception_horizon_m=20.0, current_speed=0.0, timestamp=0.0,
        )
        assert out.planned_speed is None
        assert out.target_speed == 12.0


# --- Active Limiter Attribution ---

class TestActiveLimiter:
    def test_limiter_none_on_straight(self):
        """No limiter should be active on straight road at track limit."""
        gov = _make_governor(planner_enabled=False, horizon_enabled=False,
                             preview_enabled=False)
        out = gov.compute_target_speed(
            12.0, 0.0, None, 20.0, 5.0, 0.0)
        assert out.active_limiter == "none"

    def test_limiter_comfort_on_curve(self):
        """Comfort governor should be the limiter on a curve."""
        gov = _make_governor(planner_enabled=False, horizon_enabled=False,
                             preview_enabled=False)
        # curvature=0.03: v_comfort = sqrt(0.25*9.81/0.03) = 9.04 < 12
        out = gov.compute_target_speed(
            12.0, 0.03, None, 20.0, 5.0, 0.0)
        assert out.active_limiter == "comfort"
        assert out.target_speed < 12.0

    def test_limiter_horizon_on_short_perception(self):
        """Horizon should be the limiter when perception is short."""
        gov = _make_governor(planner_enabled=False, preview_enabled=False)
        out = gov.compute_target_speed(
            12.0, 0.0, None, 4.0, 3.0, 0.0)
        assert out.active_limiter == "horizon"


# --- Builder Function ---

class TestBuildSpeedGovernor:
    def test_build_from_config_dicts(self):
        """build_speed_governor should produce a working governor."""
        trajectory_cfg = {
            "speed_governor": {
                "comfort_governor_max_lat_accel_g": 0.3,
            },
            "lookahead_distance": 20.0,
            "min_speed_floor": 3.0,
        }
        speed_planner_cfg = {
            "enabled": True,
            "max_accel": 2.0,
            "max_decel": 2.5,
            "max_jerk": 1.2,
        }
        gov = build_speed_governor(trajectory_cfg, speed_planner_cfg)
        assert gov.config.comfort_governor_max_lat_accel_g == 0.3
        assert gov.speed_planner is not None

        out = gov.compute_target_speed(
            track_speed_limit=12.0, curvature=0.0, preview_curvature=None,
            perception_horizon_m=20.0, current_speed=0.0, timestamp=0.0,
        )
        assert out.target_speed > 0.0

    def test_build_with_calibration_scale(self):
        """build_speed_governor should read curvature_calibration_scale."""
        trajectory_cfg = {
            "speed_governor": {
                "comfort_governor_max_lat_accel_g": 0.20,
                "curvature_calibration_scale": 2.5,
                "curvature_history_frames": 5,
            },
        }
        speed_planner_cfg = {"enabled": False}
        gov = build_speed_governor(trajectory_cfg, speed_planner_cfg)
        assert gov.config.curvature_calibration_scale == 2.5
        assert gov.config.curvature_history_frames == 5

    def test_build_fallback_to_trajectory_cfg(self):
        """When speed_governor section is absent, should fall back to
        trajectory config values."""
        trajectory_cfg = {
            "curve_speed_preview_enabled": False,
            "speed_horizon_guardrail_enabled": False,
            "min_speed_floor": 2.0,
        }
        speed_planner_cfg = {"enabled": False}
        gov = build_speed_governor(trajectory_cfg, speed_planner_cfg)
        assert not gov.config.curve_preview_enabled
        assert not gov.config.horizon_guardrail_enabled
        assert gov.speed_planner is None


# --- Curvature Calibration Scale ---

class TestCurvatureCalibrationScale:
    def test_scaled_curvature_gives_lower_speed(self):
        """With calibration scale > 1, comfort speed should be lower than unscaled."""
        curvature = 0.01
        gov_unscaled = _make_governor(
            max_lat_accel_g=0.20, curvature_calibration_scale=1.0,
            planner_enabled=False, horizon_enabled=False, preview_enabled=False,
        )
        gov_scaled = _make_governor(
            max_lat_accel_g=0.20, curvature_calibration_scale=2.5,
            planner_enabled=False, horizon_enabled=False, preview_enabled=False,
        )
        out_unscaled = gov_unscaled.compute_target_speed(
            20.0, curvature, None, 20.0, 5.0, 0.0)
        out_scaled = gov_scaled.compute_target_speed(
            20.0, curvature, None, 20.0, 5.0, 0.0)
        assert out_scaled.comfort_speed < out_unscaled.comfort_speed
        ratio = out_unscaled.comfort_speed / out_scaled.comfort_speed
        expected_ratio = math.sqrt(2.5)
        assert abs(ratio - expected_ratio) < 0.01


class TestCapTrackingIntegration:
    def test_curve_cap_tracking_sets_limiter_and_telemetry(self):
        gov_cfg = SpeedGovernorConfig(
            comfort_governor_max_lat_accel_g=0.25,
            comfort_governor_min_speed=3.0,
            curve_preview_enabled=True,
            horizon_guardrail_enabled=False,
            speed_planner_enabled=True,
            speed_planner_speed_limit_bias=0.0,
            curve_cap_enabled=True,
            curve_cap_shadow_mode=False,
            curve_cap_estimator_enabled=False,
            curve_cap_use_preview_curvature=True,
        )
        planner_cfg = SpeedPlannerConfig(
            max_accel=1.2,
            max_decel=2.5,
            max_jerk=1.0,
            default_dt=1.0 / 30.0,
            cap_tracking_enabled=True,
            cap_tracking_error_on_mps=0.25,
            cap_tracking_error_off_mps=0.08,
            cap_tracking_hold_frames=3,
        )
        gov = SpeedGovernor(gov_cfg, planner_cfg)
        out = gov.compute_target_speed(
            track_speed_limit=14.0,
            curvature=0.02,
            preview_curvature=0.12,
            perception_horizon_m=30.0,
            current_speed=12.0,
            timestamp=0.0,
            curve_intent=0.8,
            curve_intent_state="ENTRY",
            curve_rise=0.002,
        )
        assert out.curve_cap_active is True
        assert out.cap_tracking_active is True
        assert out.active_limiter == "curve_cap_tracking"
        assert out.active_limiter_code == active_limiter_code("curve_cap_tracking")
        assert out.cap_tracking_mode in {"catch_up", "hold"}

    def test_hard_ceiling_fallback_is_telemetry_visible(self):
        gov_cfg = SpeedGovernorConfig(
            comfort_governor_max_lat_accel_g=0.25,
            comfort_governor_min_speed=3.0,
            curve_preview_enabled=True,
            horizon_guardrail_enabled=False,
            speed_planner_enabled=True,
            speed_planner_speed_limit_bias=0.5,
            curve_cap_enabled=True,
            curve_cap_shadow_mode=False,
            curve_cap_estimator_enabled=False,
            curve_cap_use_preview_curvature=True,
        )
        planner_cfg = SpeedPlannerConfig(
            max_accel=1.2,
            max_decel=2.5,
            max_jerk=1.0,
            default_dt=1.0 / 30.0,
            cap_tracking_enabled=False,
            cap_tracking_hard_ceiling_epsilon_mps=0.02,
        )
        gov = SpeedGovernor(gov_cfg, planner_cfg)
        out = gov.compute_target_speed(
            track_speed_limit=12.0,
            curvature=0.005,
            preview_curvature=0.03,
            perception_horizon_m=30.0,
            current_speed=10.0,
            timestamp=0.0,
            curve_intent=0.9,
            curve_intent_state="COMMIT",
            curve_rise=0.003,
        )
        assert out.curve_cap_active is True
        assert out.target_speed <= (out.curve_cap_speed + planner_cfg.cap_tracking_hard_ceiling_epsilon_mps)
        assert isinstance(out.cap_tracking_hard_ceiling_applied, bool)

    def test_calibration_scale_applies_to_preview(self):
        """Preview governor should also use calibration scale."""
        preview_k = 0.01
        gov_unscaled = _make_governor(
            max_lat_accel_g=0.20, curvature_calibration_scale=1.0,
            planner_enabled=False, horizon_enabled=False,
        )
        gov_scaled = _make_governor(
            max_lat_accel_g=0.20, curvature_calibration_scale=2.5,
            planner_enabled=False, horizon_enabled=False,
        )
        out_unscaled = gov_unscaled.compute_target_speed(
            20.0, 0.0, preview_k, 20.0, 10.0, 0.0)
        out_scaled = gov_scaled.compute_target_speed(
            20.0, 0.0, preview_k, 20.0, 10.0, 0.0)
        assert out_scaled.target_speed < out_unscaled.target_speed

    def test_scale_1_matches_unscaled_physics(self):
        """With scale=1.0, formula should match original physics exactly."""
        curvature = 0.015
        max_g = 0.20
        expected = math.sqrt(max_g * G / curvature)
        gov = _make_governor(
            max_lat_accel_g=max_g, curvature_calibration_scale=1.0,
            planner_enabled=False, horizon_enabled=False, preview_enabled=False,
        )
        out = gov.compute_target_speed(20.0, curvature, None, 20.0, 5.0, 0.0)
        assert abs(out.comfort_speed - expected) < 0.01


# --- Curvature History Max ---

class TestCurvatureHistoryMax:
    def test_zero_curvature_after_curve_holds_speed(self):
        """After seeing curvature, a transition to zero should still limit speed
        via history max for N frames."""
        gov = _make_governor(
            max_lat_accel_g=0.20, curvature_calibration_scale=2.5,
            curvature_history_frames=5,
            planner_enabled=False, horizon_enabled=False, preview_enabled=False,
        )
        out_curve = gov.compute_target_speed(
            20.0, 0.010, None, 20.0, 5.0, 0.0)
        comfort_during_curve = out_curve.comfort_speed

        out_zero = gov.compute_target_speed(
            20.0, 0.0, None, 20.0, 5.0, 0.1)
        assert out_zero.comfort_speed == comfort_during_curve, (
            "History max should hold the curvature from previous frame"
        )

    def test_history_expires_after_n_frames(self):
        """After N+1 frames of zero curvature, history should clear."""
        gov = _make_governor(
            max_lat_accel_g=0.20, curvature_calibration_scale=2.5,
            curvature_history_frames=3,
            planner_enabled=False, horizon_enabled=False, preview_enabled=False,
        )
        gov.compute_target_speed(20.0, 0.010, None, 20.0, 5.0, 0.0)
        for i in range(4):
            out = gov.compute_target_speed(
                20.0, 0.0, None, 20.0, 5.0, (i + 1) * 0.033)
        assert out.comfort_speed == float("inf"), (
            "After 4 zero-curvature frames with history=3, curve should expire"
        )

    def test_reset_clears_history(self):
        """reset() should clear curvature history."""
        gov = _make_governor(
            max_lat_accel_g=0.20, curvature_calibration_scale=2.5,
            curvature_history_frames=5,
            planner_enabled=False, horizon_enabled=False, preview_enabled=False,
        )
        gov.compute_target_speed(20.0, 0.010, None, 20.0, 5.0, 0.0)
        gov.reset()
        out = gov.compute_target_speed(20.0, 0.0, None, 20.0, 5.0, 0.1)
        assert out.comfort_speed == float("inf")


# --- Different Radii Produce Different Speeds ---

class TestDifferentRadiiSpeeds:
    def test_tighter_curve_slower_speed(self):
        """Tighter curvature (smaller radius) should produce lower comfort speed."""
        gov = _make_governor(
            max_lat_accel_g=0.20, curvature_calibration_scale=2.5,
            planner_enabled=False, horizon_enabled=False, preview_enabled=False,
        )
        radii = [80, 60, 40, 25]  # meters
        speeds = []
        for r in radii:
            gov.reset()
            k = 1.0 / r
            out = gov.compute_target_speed(20.0, k, None, 20.0, 5.0, 0.0)
            speeds.append(out.comfort_speed)

        for i in range(len(speeds) - 1):
            assert speeds[i] > speeds[i + 1], (
                f"Radius {radii[i]}m ({speeds[i]:.1f} m/s) should give higher "
                f"speed than {radii[i+1]}m ({speeds[i+1]:.1f} m/s)"
            )

    def test_expected_speed_at_sloop_curvature(self):
        """At typical S-loop measured curvature (0.010), speed should be ~8.9 m/s."""
        gov = _make_governor(
            max_lat_accel_g=0.20, curvature_calibration_scale=2.5,
            planner_enabled=False, horizon_enabled=False, preview_enabled=False,
        )
        out = gov.compute_target_speed(20.0, 0.010, None, 20.0, 5.0, 0.0)
        expected = math.sqrt(0.20 * G / (0.010 * 2.5))
        assert abs(out.comfort_speed - expected) < 0.1
        assert 8.0 < out.comfort_speed < 10.0, f"Expected ~8.9, got {out.comfort_speed}"


class TestCurveCapAuthority:
    def test_curve_cap_shadow_mode_has_no_actuation_change(self):
        gov = _make_governor(
            max_lat_accel_g=0.8,
            planner_enabled=False,
            horizon_enabled=False,
            preview_enabled=False,
            curve_cap_enabled=True,
            curve_cap_shadow_mode=True,
        )
        out = gov.compute_target_speed(
            track_speed_limit=12.0,
            curvature=0.0,
            preview_curvature=0.03,
            perception_horizon_m=20.0,
            current_speed=10.0,
            timestamp=0.0,
            curve_intent=0.9,
            curve_intent_state="COMMIT",
            curve_rise=0.001,
        )
        assert out.curve_cap_active is True
        assert out.curve_cap_speed is not None
        assert abs(out.target_speed - 12.0) < 1e-6

    def test_curve_cap_active_limits_target_speed(self):
        gov = _make_governor(
            max_lat_accel_g=0.8,
            planner_enabled=False,
            horizon_enabled=False,
            preview_enabled=False,
            curve_cap_enabled=True,
            curve_cap_shadow_mode=False,
        )
        out = gov.compute_target_speed(
            track_speed_limit=12.0,
            curvature=0.0,
            preview_curvature=0.03,
            perception_horizon_m=20.0,
            current_speed=10.0,
            timestamp=0.0,
            curve_intent=0.9,
            curve_intent_state="COMMIT",
            curve_rise=0.001,
        )
        assert out.curve_cap_active is True
        assert out.curve_cap_speed is not None
        assert out.target_speed <= out.curve_cap_speed + 1e-6
        assert out.target_speed < 12.0

    def test_curve_cap_hysteresis_limits_release(self):
        gov = _make_governor(
            max_lat_accel_g=0.8,
            planner_enabled=False,
            horizon_enabled=False,
            preview_enabled=False,
            curve_cap_enabled=True,
            curve_cap_shadow_mode=False,
            curve_cap_hysteresis_enabled=True,
            curve_cap_hysteresis_mps=0.2,
        )
        first = gov.compute_target_speed(
            track_speed_limit=12.0,
            curvature=0.0,
            preview_curvature=0.03,
            perception_horizon_m=20.0,
            current_speed=10.0,
            timestamp=0.0,
            curve_intent=0.9,
            curve_intent_state="COMMIT",
            curve_rise=0.001,
        )
        second = gov.compute_target_speed(
            track_speed_limit=12.0,
            curvature=0.0,
            preview_curvature=0.012,
            perception_horizon_m=20.0,
            current_speed=10.0,
            timestamp=0.033,
            curve_intent=0.9,
            curve_intent_state="COMMIT",
            curve_rise=0.001,
        )
        assert first.curve_cap_speed is not None
        assert second.curve_cap_speed is not None
        assert second.curve_cap_speed <= first.curve_cap_speed + 0.21

    def test_active_mild_curve_cap_tightens_entry_speed_when_local_curve_is_active(self):
        gov = _make_governor(
            max_lat_accel_g=0.8,
            planner_enabled=False,
            horizon_enabled=False,
            preview_enabled=False,
            curve_cap_enabled=True,
            curve_cap_shadow_mode=False,
            curve_cap_estimator_enabled=False,
            curve_cap_use_preview_curvature=False,
            curve_cap_active_mild_enabled=True,
            curve_cap_active_mild_gate_min=0.40,
            curve_cap_active_mild_speed_on=13.0,
            curve_cap_active_mild_speed_full=15.0,
            curve_cap_active_mild_curvature_on=0.0015,
            curve_cap_active_mild_curvature_full=0.0020,
            curve_cap_active_mild_entry_reduction_mps=0.8,
        )
        out = gov.compute_target_speed(
            track_speed_limit=15.0,
            curvature=0.002,
            preview_curvature=None,
            perception_horizon_m=30.0,
            current_speed=15.0,
            timestamp=0.0,
            curve_intent=0.9,
            curve_intent_state="ENTRY",
            curve_rise=0.001,
            curve_local_state="ENTRY",
            curve_local_gate_weight=1.0,
            local_curve_reference_active=True,
        )
        assert out.curve_cap_active is True
        assert out.curve_cap_reason == "entry_dynamic_mild"
        assert out.curve_cap_speed == pytest.approx(14.2, rel=1e-6)
        assert out.target_speed <= 14.2 + 1e-6

    def test_active_mild_curve_cap_falls_back_to_intent_score_when_local_state_not_available(self):
        gov = _make_governor(
            max_lat_accel_g=0.8,
            planner_enabled=False,
            horizon_enabled=False,
            preview_enabled=False,
            curve_cap_enabled=True,
            curve_cap_shadow_mode=False,
            curve_cap_estimator_enabled=False,
            curve_cap_use_preview_curvature=False,
            curve_cap_active_mild_enabled=True,
            curve_cap_active_mild_gate_min=0.40,
            curve_cap_active_mild_speed_on=13.0,
            curve_cap_active_mild_speed_full=15.0,
            curve_cap_active_mild_curvature_on=0.0015,
            curve_cap_active_mild_curvature_full=0.0020,
            curve_cap_active_mild_commit_reduction_mps=1.6,
        )
        out = gov.compute_target_speed(
            track_speed_limit=15.0,
            curvature=0.002,
            preview_curvature=None,
            perception_horizon_m=30.0,
            current_speed=15.0,
            timestamp=0.0,
            curve_intent=0.55,
            curve_intent_state="STRAIGHT",
            curve_rise=0.001,
            curve_local_state="STRAIGHT",
            curve_local_gate_weight=0.0,
            local_curve_reference_active=False,
        )
        assert out.curve_cap_active is True
        assert out.curve_cap_reason == "commit_dynamic_mild"
        assert out.curve_cap_speed == pytest.approx(13.4, rel=1e-6)
        assert out.target_speed <= 13.4 + 1e-6


class TestFeasibilityBackstop:
    def test_backstop_activates_after_persistent_infeasible_overspeed(self):
        gov = _make_governor(
            planner_enabled=False,
            horizon_enabled=False,
            preview_enabled=False,
            feasibility_backstop_enabled=True,
            feasibility_backstop_on_frames=2,
            feasibility_backstop_overspeed_margin_mps=0.2,
        )
        out0 = gov.compute_target_speed(
            track_speed_limit=20.0,
            curvature=0.0,
            preview_curvature=None,
            perception_horizon_m=30.0,
            current_speed=10.0,
            timestamp=0.0,
            turn_feasibility_speed_limit_mps=6.0,
            turn_feasibility_infeasible=True,
        )
        assert out0.feasibility_backstop_active is False
        out1 = gov.compute_target_speed(
            track_speed_limit=20.0,
            curvature=0.0,
            preview_curvature=None,
            perception_horizon_m=30.0,
            current_speed=10.0,
            timestamp=0.033,
            turn_feasibility_speed_limit_mps=6.0,
            turn_feasibility_infeasible=True,
        )
        assert out1.feasibility_backstop_active is True
        assert out1.feasibility_backstop_speed == 6.0
        assert out1.target_speed <= 6.0 + 1e-6

    def test_backstop_does_not_activate_when_feasible(self):
        gov = _make_governor(
            planner_enabled=False,
            horizon_enabled=False,
            preview_enabled=False,
            feasibility_backstop_enabled=True,
            feasibility_backstop_on_frames=1,
        )
        out = gov.compute_target_speed(
            track_speed_limit=20.0,
            curvature=0.0,
            preview_curvature=None,
            perception_horizon_m=30.0,
            current_speed=10.0,
            timestamp=0.0,
            turn_feasibility_speed_limit_mps=6.0,
            turn_feasibility_infeasible=False,
        )
        assert out.feasibility_backstop_active is False
        assert out.active_limiter != "feasibility_backstop"


class TestUnifiedProfileOwnerMode:
    """T-SPEED-OWNER-CONSOLIDATION P2 (2026-10-18): in `speed_owner_mode: unified_profile` the velocity profile is the only
    curve-speed owner — comfort governor, preview, horizon guardrail and curve cap are bypassed and the planner's
    speed_limit_bias is 0; the feasibility backstop and the jerk-limited planner ramp remain. legacy_chain is bit-exact."""

    @staticmethod
    def _gov(mode, **kw):
        gov = _make_governor(**kw)
        gov.config.speed_owner_mode = mode     # the helper forwards only a fixed set of keys
        return gov

    def _run(self, gov, profile_speed, curvature=0.025, preview_curvature=0.025, n=400):
        """Closed loop on speed: the governor's target_speed is the jerk-limited planner output relative to the current
        speed, so the current speed follows it; after n frames the ramp has converged to the upstream limiter target."""
        out = None; v = 5.0
        for i in range(n):
            out = gov.compute_target_speed(track_speed_limit=12.0, curvature=curvature, preview_curvature=preview_curvature,
                                           perception_horizon_m=8.0, current_speed=v, timestamp=i * 0.05,
                                           confidence=0.9, distance_to_curve=10.0,
                                           profile_speed=profile_speed, profile_shadow_mode=False)
            v = float(out.target_speed)
        return out

    def test_unified_target_is_min_of_limit_and_profile(self):
        gov = self._gov("unified_profile", max_lat_accel_g=0.05)   # comfort at 0.05 g would bind at 4.4 m/s on R40
        out = self._run(gov, profile_speed=8.9)
        assert out.target_speed == pytest.approx(8.9, abs=0.05)          # converged to the profile, no bias
        assert out.active_limiter in ("profile", "planner")

    def test_legacy_lets_the_comfort_governor_bind_below_the_profile(self):
        gov = self._gov("legacy_chain", max_lat_accel_g=0.05)
        out = self._run(gov, profile_speed=8.9)
        assert out.target_speed < 8.9 - 0.5 and out.active_limiter in ("comfort", "preview", "planner")

    def test_unified_never_reports_a_retired_limiter(self):
        gov = self._gov("unified_profile", max_lat_accel_g=0.05, preview_enabled=True, horizon_enabled=True)
        for prof in (3.0, 5.6, 8.9, 12.0):
            out = self._run(gov, profile_speed=prof, curvature=0.067, preview_curvature=0.067)
            assert out.active_limiter in ("profile", "none", "feasibility_backstop", "planner"), out.active_limiter

    def test_unified_planner_target_has_no_bias(self):
        gov = self._gov("unified_profile")
        out = self._run(gov, profile_speed=5.6)
        assert out.target_speed == pytest.approx(5.6, abs=0.05)          # legacy settles at 5.6 − 0.2 (the bias)
        gov_l = self._gov("legacy_chain", max_lat_accel_g=0.25); gov_l.config.speed_planner_speed_limit_bias = -0.2   # production value (the helper zeroes it)
        out_l = self._run(gov_l, profile_speed=5.6)
        assert out_l.target_speed == pytest.approx(5.6 - 0.2, abs=0.05)

    def test_default_mode_is_legacy(self):
        assert SpeedGovernorConfig().speed_owner_mode == "legacy_chain"

    def test_production_yaml_promotes_unified_profile_at_0p12g(self):
        """PROMOTED 2026-10-18 (journal #67/#68) at 0.08 g; 0.10 g PROMOTED 2026-11-11 00:20 (journal #76, T-SPEED-BUDGET-STAIRCASE-RESUME);
        0.12 g PROMOTED 2026-11-19 (T-SPEED-BUDGET-0-12-CERTIFY: s_loop SpeedCompliance 86.6 → 99.6, hill / s_loop / hairpin margin probes at
        0.15–0.17 g all layers ≥ 95, 80 L runs 0 FAIL, the abort margin re-identified at 0.20 m). The YAML runs unified_profile at the ONE
        budget; the dataclass default above stays legacy_chain so the kill-switch position is one key away. If this fails, someone flipped
        production — the kill-switch is config/exp_ab_budget_0_10.yaml, which restores the budget AND the margin identified with it."""
        import yaml
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        cfg = yaml.safe_load(root.joinpath("config", "av_stack_config.yaml").read_text())
        tr = cfg["trajectory"]
        assert tr["speed_owner_mode"] == "unified_profile"
        assert abs(float(tr["lateral_accel_budget_g"]) - 0.12) < 1e-9
        assert float(cfg["behavior"]["lane_change"]["abort_tracking_margin_m"]) == 0.20
        for kill in ("exp_ab_budget_0_10.yaml", "exp_ab_budget_0_10_acc_highway.yaml"):
            ov = yaml.safe_load(root.joinpath("config", kill).read_text())
            assert ov["trajectory"]["lateral_accel_budget_g"] == 0.10 and ov["behavior"]["lane_change"]["abort_tracking_margin_m"] == 0.15
        assert tr["lateral_accel_budget_enabled"] is True


class TestFreeFlowTargetSpeed:
    """T-LC-DESIGN-SPEED-RAMPING (2026-11-26): the speed the unified profile settles at here with no lead — what the lane-change planner sizes
    a path for. The governor's own output is not it behind a lead (lead-rebuilt profile, planner ramp) or under the stale-perception hold."""

    UNIFIED = {"speed_owner_mode": "unified_profile"}

    def test_it_is_the_target_under_the_base_profile_and_the_posted_limit(self):
        assert free_flow_target_speed(self.UNIFIED, 12.0, 12.0) == 12.0
        assert free_flow_target_speed(self.UNIFIED, 12.0, 8.4) == 8.4              # a curve ahead in the BASE profile
        assert free_flow_target_speed(self.UNIFIED, 12.0, 15.0) == 12.0
        assert free_flow_target_speed(self.UNIFIED, 12.0, 12.0, posted_limit_mps=10.0) == 10.0
        assert free_flow_target_speed(self.UNIFIED, 12.0, 12.0, posted_limit_mps=0.0) == 12.0    # Unity reports 0 when it has no limit
        assert free_flow_target_speed(self.UNIFIED, 12.0, 12.0, posted_limit_mps=None) == 12.0

    def test_it_is_none_where_no_profile_owns_the_speed(self):
        assert free_flow_target_speed({"speed_owner_mode": "legacy_chain"}, 12.0, 12.0) is None
        assert free_flow_target_speed({}, 12.0, 12.0) is None and free_flow_target_speed(None, 12.0, 12.0) is None
        assert free_flow_target_speed(self.UNIFIED, 12.0, None) is None             # no base profile (shadow mode, profiler off, track without one)

    def test_it_rejects_a_value_that_is_not_a_speed(self):
        assert free_flow_target_speed(self.UNIFIED, 12.0, float("nan")) is None    # min(12.0, nan) is 12.0 in Python — the inputs are tested
        assert free_flow_target_speed(self.UNIFIED, float("nan"), 12.0) is None
        assert free_flow_target_speed(self.UNIFIED, 12.0, 12.0, posted_limit_mps=float("nan")) == 12.0   # as the backstop: not > 0 = no limit
        assert free_flow_target_speed(self.UNIFIED, 12.0, 0.0) is None
        assert free_flow_target_speed(self.UNIFIED, "fast", 12.0) is None

    def test_the_production_yaml_selects_it(self):
        import yaml
        from pathlib import Path
        tr = yaml.safe_load(Path(__file__).resolve().parents[1].joinpath("config", "av_stack_config.yaml").read_text())["trajectory"]
        assert free_flow_target_speed(tr, float(tr["target_speed"]), float(tr["target_speed"])) == float(tr["target_speed"])
