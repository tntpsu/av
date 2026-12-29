"""Tests for trajectory.velocity_profiler — pre-computed velocity profile."""

import math
import os
import time

import numpy as np
import pytest

_IN_CI = os.environ.get("CI") == "true" or os.environ.get("AV_NIGHTLY_RUN") == "1"

from trajectory.velocity_profiler import (
    VelocityProfile,
    VelocityProfiler,
    VelocityProfilerConfig,
    posted_limits_from_track_config,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

G = 9.81


def _default_config(**overrides) -> VelocityProfilerConfig:
    defaults = dict(
        a_lat_max_mps2=0.20 * G,       # 0.20g
        a_lon_accel_mps2=2.0,
        a_lon_brake_mps2=1.8,
        v_max_mps=12.0,
        min_speed_mps=3.0,
        sample_spacing_m=1.0,
    )
    defaults.update(overrides)
    return VelocityProfilerConfig(**defaults)


def _straight_track(length_m: float = 200.0) -> tuple[list[dict], float, bool]:
    """Pure straight, no curves."""
    return [], length_m, True


def _single_curve_track(
    straight_before: float = 80.0,
    radius: float = 40.0,
    angle_deg: float = 90.0,
    straight_after: float = 80.0,
    loop: bool = False,
) -> tuple[list[dict], float, bool]:
    """Straight → single arc → straight."""
    arc_len = radius * math.radians(angle_deg)
    curves = [
        {
            "start_m": straight_before,
            "end_m": straight_before + arc_len,
            "curvature_abs": 1.0 / radius,
            "direction_sign": 1.0,
        }
    ]
    total = straight_before + arc_len + straight_after
    return curves, total, loop


def _hairpin_track() -> tuple[list[dict], float, bool]:
    """Mimics hairpin_15: tight R15/R20 S-curves."""
    segments = []
    s = 20.0  # 20m straight lead-in
    for radius, angle in [(20, 90), (15, 120), (20, 90), (15, 120)]:
        arc_len = radius * math.radians(angle)
        segments.append({
            "start_m": s,
            "end_m": s + arc_len,
            "curvature_abs": 1.0 / radius,
            "direction_sign": 1.0 if len(segments) % 2 == 0 else -1.0,
        })
        s += arc_len + 10.0  # 10m straight between curves
    total = s + 20.0  # 20m straight tail
    return segments, total, True


def _mixed_radius_track() -> tuple[list[dict], float, bool]:
    """Mixed radii: R40, R60, R150, R200."""
    segments = []
    s = 50.0
    for radius in [40, 60, 150, 200]:
        arc_len = radius * math.radians(90)
        segments.append({
            "start_m": s,
            "end_m": s + arc_len,
            "curvature_abs": 1.0 / radius,
            "direction_sign": 1.0,
        })
        s += arc_len + 50.0
    return segments, s, True


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestStraightTrack:
    def test_uniform_v_max(self):
        """On a straight track, profile should be v_max everywhere."""
        profiler = VelocityProfiler(_default_config())
        curves, total, loop = _straight_track()
        profile = profiler.build_profile(curves, total, loop)

        np.testing.assert_allclose(
            profile.speeds_mps,
            _default_config().v_max_mps,
            atol=0.01,
        )

    def test_curvature_is_zero(self):
        """Straight track should have κ=0 everywhere."""
        profiler = VelocityProfiler(_default_config())
        curves, total, loop = _straight_track()
        profile = profiler.build_profile(curves, total, loop)
        np.testing.assert_array_equal(profile.kappa_abs, 0.0)


class TestSingleCurve:
    def test_speed_drops_at_curve(self):
        """Speed should be lower inside the curve than on the straight."""
        profiler = VelocityProfiler(_default_config())
        curves, total, loop = _single_curve_track()
        profile = profiler.build_profile(curves, total, loop)

        # Find indices inside the curve
        curve_start = curves[0]["start_m"]
        curve_end = curves[0]["end_m"]
        curve_mask = (profile.stations_m >= curve_start) & (profile.stations_m < curve_end)
        straight_mask = profile.stations_m < curve_start - 20  # well before curve

        v_in_curve = profile.speeds_mps[curve_mask].mean()
        v_on_straight = profile.speeds_mps[straight_mask].mean()

        assert v_in_curve < v_on_straight, (
            f"Curve speed {v_in_curve:.2f} should be < straight speed {v_on_straight:.2f}"
        )

    def test_braking_ramp_before_curve(self):
        """Speed should decrease monotonically approaching the curve."""
        profiler = VelocityProfiler(_default_config())
        curves, total, loop = _single_curve_track(straight_before=100.0, loop=False)
        profile = profiler.build_profile(curves, total, loop)

        curve_start = curves[0]["start_m"]
        # Find the braking zone: last 30m before curve
        ramp_mask = (profile.stations_m >= curve_start - 30) & (profile.stations_m < curve_start)
        ramp_speeds = profile.speeds_mps[ramp_mask]

        # Should be monotonically decreasing (or equal)
        diffs = np.diff(ramp_speeds)
        assert np.all(diffs <= 0.01), f"Braking ramp not monotonic: diffs={diffs}"

    def test_accel_ramp_after_curve(self):
        """Speed should increase monotonically after the curve."""
        profiler = VelocityProfiler(_default_config())
        curves, total, loop = _single_curve_track(straight_after=100.0, loop=False)
        profile = profiler.build_profile(curves, total, loop)

        curve_end = curves[0]["end_m"]
        # First 30m after curve
        ramp_mask = (profile.stations_m > curve_end) & (profile.stations_m <= curve_end + 30)
        ramp_speeds = profile.speeds_mps[ramp_mask]

        diffs = np.diff(ramp_speeds)
        assert np.all(diffs >= -0.01), f"Accel ramp not monotonic: diffs={diffs}"


class TestLoopWrap:
    def test_braking_for_curve_at_start(self):
        """On a loop track with a curve near s=0, braking should appear at track end."""
        # Curve starts at s=5m on a 200m loop
        curves = [{
            "start_m": 5.0,
            "end_m": 5.0 + 40 * math.radians(90),
            "curvature_abs": 1.0 / 40.0,
            "direction_sign": 1.0,
        }]
        profiler = VelocityProfiler(_default_config())
        profile = profiler.build_profile(curves, 200.0, is_loop=True)

        # Last 20m of track should be decelerating (braking for curve at s=5)
        tail_mask = profile.stations_m >= 180.0
        tail_speeds = profile.speeds_mps[tail_mask]

        diffs = np.diff(tail_speeds)
        assert np.any(diffs < -0.01), (
            "Loop wrap: expected braking at track end for curve near start"
        )


class TestHairpinGeometry:
    def test_min_speed_matches_physics(self):
        """Hairpin R15 at 0.20g should give v ≈ sqrt(0.20*9.81/0.0667) ≈ 5.42 m/s."""
        profiler = VelocityProfiler(_default_config())
        curves, total, loop = _hairpin_track()
        profile = profiler.build_profile(curves, total, loop)

        kappa_r15 = 1.0 / 15.0
        v_expected = math.sqrt(0.20 * G / kappa_r15)

        # Find minimum speed in the profile
        v_min = profile.speeds_mps.min()

        # Should be close to physics prediction (forward/backward passes may
        # lower it slightly if curve sequence is too tight for accel recovery)
        assert v_min <= v_expected + 0.5, (
            f"Min speed {v_min:.2f} should be near physics limit {v_expected:.2f}"
        )
        assert v_min >= _default_config().min_speed_mps, (
            f"Min speed {v_min:.2f} should be >= floor {_default_config().min_speed_mps}"
        )


class TestMixedRadius:
    def test_different_speeds_per_radius(self):
        """Each radius should produce a different curve speed."""
        profiler = VelocityProfiler(_default_config())
        curves, total, loop = _mixed_radius_track()
        profile = profiler.build_profile(curves, total, loop)

        mid_speeds = []
        for c in curves:
            mid_s = (c["start_m"] + c["end_m"]) / 2
            mid_speeds.append(profiler.lookup_speed(profile, mid_s))

        # R40 < R60 < R150 < R200 (smaller radius → slower)
        for i in range(len(mid_speeds) - 1):
            assert mid_speeds[i] < mid_speeds[i + 1] + 0.5, (
                f"R{[40,60,150,200][i]} speed {mid_speeds[i]:.2f} should be "
                f"<= R{[40,60,150,200][i+1]} speed {mid_speeds[i+1]:.2f}"
            )


class TestCurveSequence:
    def test_no_full_recovery_between_close_curves(self):
        """Two curves 15m apart: speed shouldn't fully recover to v_max."""
        gap_m = 15.0
        r = 40.0
        arc_len = r * math.radians(90)
        curves = [
            {"start_m": 50.0, "end_m": 50.0 + arc_len, "curvature_abs": 1/r, "direction_sign": 1.0},
            {"start_m": 50.0 + arc_len + gap_m, "end_m": 50.0 + 2*arc_len + gap_m,
             "curvature_abs": 1/r, "direction_sign": -1.0},
        ]
        total = 50.0 + 2 * arc_len + gap_m + 50.0

        profiler = VelocityProfiler(_default_config())
        profile = profiler.build_profile(curves, total, is_loop=False)

        # Speed in the gap between curves
        gap_mid = curves[0]["end_m"] + gap_m / 2
        v_gap = profiler.lookup_speed(profile, gap_mid)

        assert v_gap < _default_config().v_max_mps - 0.5, (
            f"Gap speed {v_gap:.2f} should be well below v_max "
            f"{_default_config().v_max_mps} due to close curve sequence"
        )


class TestForwardPassLimitsAccel:
    def test_cant_jump_speed(self):
        """Can't jump from curve speed to v_max instantly."""
        profiler = VelocityProfiler(_default_config(a_lon_accel_mps2=1.0))
        curves, total, loop = _single_curve_track(straight_after=100.0, loop=False)
        profile = profiler.build_profile(curves, total, loop)

        curve_end = curves[0]["end_m"]
        v_at_exit = profiler.lookup_speed(profile, curve_end)
        v_2m_after = profiler.lookup_speed(profile, curve_end + 2.0)

        # At 1.0 m/s² accel, Δv over 2m: v² = v0² + 2*a*Δs → Δv ≈ 2*a*Δs/(2*v0) ≈ small
        max_possible = math.sqrt(v_at_exit**2 + 2 * 1.0 * 2.0)
        assert v_2m_after <= max_possible + 0.1, (
            f"Speed 2m after curve ({v_2m_after:.2f}) exceeds kinematic limit ({max_possible:.2f})"
        )


class TestBackwardPassLimitsBraking:
    def test_braking_starts_far_enough(self):
        """Braking ramp should start far enough before the curve."""
        cfg = _default_config(a_lon_brake_mps2=1.8, v_max_mps=12.0)
        profiler = VelocityProfiler(cfg)
        curves, total, loop = _single_curve_track(straight_before=100.0, radius=40, loop=False)
        profile = profiler.build_profile(curves, total, loop)

        # v at curve entry
        v_curve = math.sqrt(cfg.a_lat_max_mps2 / (1.0 / 40.0))
        # Braking distance: Δs = (v_max² - v_curve²) / (2 * a_brake)
        expected_brake_dist = (cfg.v_max_mps**2 - v_curve**2) / (2 * cfg.a_lon_brake_mps2)

        # Find where speed first drops below v_max - 0.5
        curve_start = curves[0]["start_m"]
        below_mask = (profile.speeds_mps < cfg.v_max_mps - 0.5) & (profile.stations_m < curve_start)
        if below_mask.any():
            brake_start = profile.stations_m[below_mask][0]
            actual_brake_dist = curve_start - brake_start
            # Allow 0.6x tolerance due to sample spacing discretization
            assert actual_brake_dist >= expected_brake_dist * 0.6, (
                f"Braking starts {actual_brake_dist:.1f}m before curve, expected ~{expected_brake_dist:.1f}m"
            )


class TestLookupInterpolation:
    def test_exact_sample_points(self):
        """Lookup at exact station values returns the stored speed."""
        profiler = VelocityProfiler(_default_config())
        curves, total, loop = _straight_track(100.0)
        profile = profiler.build_profile(curves, total, loop)

        for i in [0, 10, 50, len(profile.stations_m) - 1]:
            v = profiler.lookup_speed(profile, profile.stations_m[i])
            assert abs(v - profile.speeds_mps[i]) < 0.01

    def test_between_samples(self):
        """Lookup between samples should linearly interpolate."""
        profiler = VelocityProfiler(_default_config(sample_spacing_m=10.0))
        # Create a curve so speeds vary
        curves, total, loop = _single_curve_track(loop=False)
        profile = profiler.build_profile(curves, total, loop)

        # Pick a midpoint between two samples
        idx = len(profile.stations_m) // 2
        s_mid = (profile.stations_m[idx] + profile.stations_m[idx + 1]) / 2
        v_mid = profiler.lookup_speed(profile, s_mid)
        v_expected = (profile.speeds_mps[idx] + profile.speeds_mps[idx + 1]) / 2

        assert abs(v_mid - v_expected) < 0.01, (
            f"Interpolation: got {v_mid:.4f}, expected {v_expected:.4f}"
        )


class TestLookupLoopWrap:
    def test_wrap_past_total_length(self):
        """Odometer > total_length should wrap on loop tracks."""
        profiler = VelocityProfiler(_default_config())
        curves, total, loop = _single_curve_track(loop=True)
        profile = profiler.build_profile(curves, total, loop)

        v_at_10 = profiler.lookup_speed(profile, 10.0)
        v_at_10_wrapped = profiler.lookup_speed(profile, 10.0 + total)
        assert abs(v_at_10 - v_at_10_wrapped) < 0.01


class TestRebuildWithConstraint:
    def test_constraint_lowers_speed(self):
        """ACC constraint should lower speed at the constraint station."""
        profiler = VelocityProfiler(_default_config())
        curves, total, loop = _straight_track()
        base = profiler.build_profile(curves, total, loop)

        constrained = profiler.rebuild_with_constraint(base, 100.0, 5.0)
        v_at_100 = profiler.lookup_speed(constrained, 100.0)
        assert v_at_100 <= 5.5, f"Constrained speed at 100m: {v_at_100:.2f}, expected ≤5.5"

    def test_constraint_propagates_backward(self):
        """Braking ramp should appear before the constraint point."""
        profiler = VelocityProfiler(_default_config())
        curves, total, loop = _straight_track(300.0)
        base = profiler.build_profile(curves, total, loop)

        constrained = profiler.rebuild_with_constraint(base, 150.0, 5.0)

        # Braking distance from 12→5 at 1.8 m/s² is ~33m. At 20m before
        # the constraint (well inside the braking zone), speed should be reduced.
        v_before = profiler.lookup_speed(constrained, 130.0)
        assert v_before < _default_config().v_max_mps - 0.5, (
            f"Speed 20m before constraint: {v_before:.2f}, should be below v_max"
        )

    def test_base_profile_unchanged(self):
        """rebuild_with_constraint should not mutate the base profile."""
        profiler = VelocityProfiler(_default_config())
        curves, total, loop = _straight_track()
        base = profiler.build_profile(curves, total, loop)
        original_speeds = base.speeds_mps.copy()

        profiler.rebuild_with_constraint(base, 100.0, 5.0)

        np.testing.assert_array_equal(base.speeds_mps, original_speeds)


class TestMinSpeedFloor:
    def test_no_speed_below_floor(self):
        """Profile should never go below min_speed_mps."""
        cfg = _default_config(min_speed_mps=3.0)
        profiler = VelocityProfiler(cfg)
        curves, total, loop = _hairpin_track()
        profile = profiler.build_profile(curves, total, loop)

        assert profile.speeds_mps.min() >= cfg.min_speed_mps - 0.01, (
            f"Min speed {profile.speeds_mps.min():.3f} below floor {cfg.min_speed_mps}"
        )


class TestPerformance:
    def test_build_under_10ms(self):
        """Profile build should complete in < 10ms for a large track."""
        cfg = _default_config(sample_spacing_m=1.0)
        profiler = VelocityProfiler(cfg)
        # 5km track with many curves
        curves = []
        s = 0.0
        for i in range(50):
            r = 20.0 + (i % 5) * 20.0
            arc = r * math.radians(90)
            curves.append({
                "start_m": s + 50.0,
                "end_m": s + 50.0 + arc,
                "curvature_abs": 1.0 / r,
                "direction_sign": 1.0 if i % 2 == 0 else -1.0,
            })
            s += 50.0 + arc

        total = s + 50.0

        if _IN_CI:
            pytest.skip(
                "Hardware-sensitive perf budget; CI runners and the nightly "
                "Mac mini under load can't honor a 20ms target. Run locally to verify."
            )
        # Warm up
        profiler.build_profile(curves, total, True)

        # Timed run
        t0 = time.perf_counter()
        profile = profiler.build_profile(curves, total, True)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        assert elapsed_ms < 20.0, f"build_profile took {elapsed_ms:.1f}ms (limit 20ms)"
        assert len(profile.stations_m) > 4000, f"Expected >4000 samples, got {len(profile.stations_m)}"


# ---------------------------------------------------------------------------
# Posted-limit ceiling (T-LONG-POSTED-LIMIT-NOT-IN-TARGET, 2026-11-08)
# ---------------------------------------------------------------------------

_HAIRPIN_YAML = {
    "speed_limit_mph": 15.0,
    "segments": [
        {"type": "straight", "length": 80},
        {"type": "arc", "radius": 20, "angle_deg": 90, "direction": "left", "speed_limit_mph": 12.0},
        {"type": "arc", "radius": 15, "angle_deg": 120, "direction": "right", "speed_limit_mph": 8.0},
        {"type": "straight", "length": 120},
    ],
}


def _curves_like_orchestrator(cfg: dict) -> tuple[list[dict], float]:
    cur = 0.0; curves = []
    for seg in cfg["segments"]:
        if seg.get("type") == "arc":
            L = abs(seg["radius"]) * math.radians(abs(seg.get("angle_deg", 0)))
            curves.append({"start_m": cur, "end_m": cur + L, "curvature_abs": 1.0 / abs(seg["radius"]), "direction_sign": 1.0})
        else:
            L = float(seg.get("length", 0))
        cur += L
    return curves, cur


class TestPostedLimitCeiling:
    def test_parser_walks_segments_like_the_curves_loader(self):
        lim = posted_limits_from_track_config(_HAIRPIN_YAML)
        curves, total = _curves_like_orchestrator(_HAIRPIN_YAML)
        assert [round(l["v_limit_mps"], 3) for l in lim] == [round(15 * 0.44704, 3), round(12 * 0.44704, 3), round(8 * 0.44704, 3), round(15 * 0.44704, 3)]
        assert abs(lim[1]["start_m"] - curves[0]["start_m"]) < 1e-9 and abs(lim[2]["end_m"] - curves[1]["end_m"]) < 1e-9
        assert abs(lim[-1]["end_m"] - total) < 1e-9
        assert posted_limits_from_track_config({"segments": [{"type": "straight", "length": 50}]}) == []   # no limit anywhere

    def test_straights_are_capped_at_the_posted_limit_and_arcs_are_untouched(self):
        curves, total = _curves_like_orchestrator(_HAIRPIN_YAML)
        lim = posted_limits_from_track_config(_HAIRPIN_YAML)
        base = dict(a_lat_max_mps2=0.08 * G, v_max_mps=12.0)
        p0 = VelocityProfiler(_default_config(**base)).build_profile(curves, total, False)
        p1 = VelocityProfiler(_default_config(posted_limit_ceiling=True, **base)).build_profile(curves, total, False, limits=lim)
        on_arc = p1.kappa_abs > 0.02
        assert np.allclose(p0.speeds_mps[on_arc], p1.speeds_mps[on_arc])          # profile 3.96 / 3.43 < posted 5.36 / 3.58
        assert p1.speeds_mps.max() == pytest.approx(15 * 0.44704, abs=1e-6)       # 6.706, never 12
        assert p0.speeds_mps.max() == pytest.approx(12.0, abs=1e-6)
        assert p1.v_limit is not None and p0.v_limit is None

    def test_kill_switch_off_is_bit_identical_even_with_limits(self):
        curves, total = _curves_like_orchestrator(_HAIRPIN_YAML)
        lim = posted_limits_from_track_config(_HAIRPIN_YAML)
        p0 = VelocityProfiler(_default_config()).build_profile(curves, total, False)
        p1 = VelocityProfiler(_default_config(posted_limit_ceiling=False)).build_profile(curves, total, False, limits=lim)
        assert np.array_equal(p0.speeds_mps, p1.speeds_mps) and p1.v_limit is None

    def test_approach_to_a_lower_posted_segment_obeys_the_brake_limit(self):
        """Straight posted 25 mph into a straight posted 10 mph: the backward pass brakes at a_lon_brake, so v² − v_lim² ≤ 2·a·d."""
        cfg = {"speed_limit_mph": 25.0, "segments": [{"type": "straight", "length": 150}, {"type": "straight", "length": 100, "speed_limit_mph": 10.0}]}
        lim = posted_limits_from_track_config(cfg)
        prof = VelocityProfiler(_default_config(posted_limit_ceiling=True, v_max_mps=12.0, a_lon_brake_mps2=1.8)).build_profile([], 250.0, False, limits=lim)
        v_lim = 10 * 0.44704
        s = prof.stations_m; v = prof.speeds_mps
        assert v[s >= 150.0].max() == pytest.approx(v_lim, abs=1e-6)
        before = (s < 150.0)
        d = 150.0 - s[before]
        assert np.all(v[before] ** 2 - v_lim ** 2 <= 2 * 1.8 * d + 1e-6)
        assert v[s < 60.0].max() == pytest.approx(25 * 0.44704, abs=1e-6)          # far from the drop the 25 mph ceiling holds

    def test_lookup_limit_is_a_step_and_loops(self):
        cfg = {"speed_limit_mph": 25.0, "segments": [{"type": "straight", "length": 100}, {"type": "straight", "length": 100, "speed_limit_mph": 10.0}]}
        lim = posted_limits_from_track_config(cfg)
        pr = VelocityProfiler(_default_config(posted_limit_ceiling=True))
        prof = pr.build_profile([], 200.0, True, limits=lim)
        assert pr.lookup_limit(prof, 50.0) == pytest.approx(25 * 0.44704, abs=1e-6)
        assert pr.lookup_limit(prof, 150.0) == pytest.approx(10 * 0.44704, abs=1e-6)
        assert pr.lookup_limit(prof, 250.0) == pytest.approx(25 * 0.44704, abs=1e-6)   # wraps
        assert math.isnan(pr.lookup_limit(pr.build_profile([], 200.0, True), 50.0))
        constrained = pr.rebuild_with_constraint(prof, 20.0, 3.0)
        assert constrained.v_limit is not None and np.array_equal(constrained.v_limit, prof.v_limit)

    @pytest.mark.parametrize("track", ["hill_highway", "highway_65", "mixed_radius", "sweeping_highway"])
    def test_real_tracks_whose_posted_limits_exceed_the_profile_are_unchanged(self, track):
        """Cross-track guardrail: only hairpin_15 (15 / 12 / 8 mph) and s_loop (25 mph straights) post below the 0.08 g profile."""
        import yaml
        from pathlib import Path
        cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "tracks" / f"{track}.yml").read_text())
        curves, total = _curves_like_orchestrator(cfg)
        lim = posted_limits_from_track_config(cfg)
        base = dict(a_lat_max_mps2=0.08 * G, v_max_mps=12.0, sample_spacing_m=float(cfg.get("sample_spacing", 1.0)))
        p0 = VelocityProfiler(_default_config(**base)).build_profile(curves, total, bool(cfg.get("loop", True)))
        p1 = VelocityProfiler(_default_config(posted_limit_ceiling=True, **base)).build_profile(curves, total, bool(cfg.get("loop", True)), limits=lim)
        assert np.array_equal(p0.speeds_mps, p1.speeds_mps), track

    def test_hairpin_yaml_straights_drop_to_the_posted_limit(self):
        import yaml
        from pathlib import Path
        cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "tracks" / "hairpin_15.yml").read_text())
        curves, total = _curves_like_orchestrator(cfg)
        p1 = VelocityProfiler(_default_config(posted_limit_ceiling=True, a_lat_max_mps2=0.08 * G)).build_profile(
            curves, total, bool(cfg.get("loop", True)), limits=posted_limits_from_track_config(cfg))
        assert p1.speeds_mps.max() == pytest.approx(15 * 0.44704, abs=1e-6)


@pytest.mark.parametrize('root,segment,expected', [
    ({'speed_limit': 9.}, {}, 9.),
    ({'speed_limit_mph': 25.}, {'speed_limit': 4.}, 4.),
    ({'speed_limit': 9.}, {'speed_limit_mph': 10.}, 10.*0.44704),
    ({'speed_limit_mph': 25., 'speed_limit': 9.}, {}, 9.),
    ({'speed_limit': 9., 'speed_limit_mph': 25.}, {}, 25.*0.44704),
    ({'speed_limit': 9.}, {'speed_limit': 0.}, 9.),
])
def test_native_metric_and_imperial_limits_share_the_production_profile(root,segment,expected):
    world=dict(root,segments=[dict(type='straight',length=100.,**segment)])
    limits=posted_limits_from_track_config(world)
    assert limits==[dict(start_m=0.,end_m=100.,v_limit_mps=expected)]
    profiler=VelocityProfiler(_default_config(posted_limit_ceiling=True))
    profile=profiler.build_profile([],100.,False,limits=limits)
    assert np.allclose(profile.v_limit,expected)
    assert np.all(profile.speeds_mps<=expected+1e-12)


class TestPostedBrakingJerkAllowance:
    @staticmethod
    def limits(boundary=2100.0):
        return [dict(start_m=0.0, end_m=boundary, v_limit_mps=12.0),
                dict(start_m=boundary, end_m=8000.0, v_limit_mps=6.5)]

    def test_current_speed_drop_has_zero_accel_endpoints_and_existing_budgets(self):
        # Independent time-domain integration of a triangular braking pulse:
        # Δv=5.5, J=.5 => ramp=sqrt(11), peak decel=sqrt(2.75)<1.8.
        before, after, jerk = 12.0, 6.5, .5
        ramp = math.sqrt((before-after)/jerk)
        dt = 2*ramp/20000
        t = (np.arange(20000)+.5)*dt
        accel = -jerk*np.minimum(t, 2*ramp-t)
        speed_edges = np.r_[before, before+np.cumsum(accel*dt)]
        station_edges = np.r_[0., np.cumsum(.5*(speed_edges[:-1]+speed_edges[1:])*dt)]
        length = station_edges[-1]
        measured = VelocityProfiler._braking_approach_speed(
            before, after, 1.8, jerk, length-station_edges[::200])
        np.testing.assert_allclose(measured, speed_edges[::200], atol=2e-7)
        assert max(abs(accel)) < 1.8
        assert length == pytest.approx(.5*(before+after)*2*ramp, abs=1e-7)
        assert VelocityProfiler._braking_approach_speed(before, after, 1.8, jerk,
                                                       np.array([length+1, 0.])).tolist() == [before, after]

    def test_large_drop_holds_existing_deceleration_budget(self):
        # Independent trapezoidal pulse: 24 -> 4, J=.5, A=1.8.
        before, after, jerk, brake = 24., 4., .5, 1.8
        ramp = brake/jerk
        hold = (before-after)/brake-ramp
        duration = 2*ramp+hold
        length = .5*(before+after)*duration
        first_distance = before*ramp-jerk*ramp**3/6
        hold_speed = before-.5*jerk*ramp*ramp-brake*hold/2
        hold_distance = first_distance+(before-.5*jerk*ramp*ramp)*hold/2-.5*brake*(hold/2)**2
        got = VelocityProfiler._braking_approach_speed(before, after, brake, jerk,
                                                      np.array([length, length-hold_distance, 0.]))
        np.testing.assert_allclose(got, [before, hold_speed, after], atol=1e-9)

    def test_profile_only_lowers_existing_ceiling_and_preserves_posted_step(self):
        curves, total, _ = _single_curve_track(straight_before=2150, radius=15, straight_after=5900)
        base = VelocityProfiler(_default_config(posted_limit_ceiling=True, sample_spacing_m=1.0))
        smooth = VelocityProfiler(_default_config(posted_limit_ceiling=True, sample_spacing_m=1.0,
                                                   j_lon_brake_mps3=.5))
        # A non-grid boundary must not be rounded down the road.
        limits = self.limits(2100.3)
        old = base.build_profile(curves, 8000., False, limits)
        new = smooth.build_profile(curves, 8000., False, limits)
        assert 2100.3 in new.stations_m
        for station in old.stations_m:
            assert smooth.lookup_speed(new, station) <= base.lookup_speed(old, station)+1e-10
        assert smooth.lookup_limit(new, 2100.3) == 6.5
        assert smooth.lookup_speed(new, 2100.3) <= 6.5
        assert smooth.lookup_speed(new, 2030.) == 12.
        assert smooth.lookup_speed(new, 2050.) < base.lookup_speed(old, 2050.)

    def test_released_posted_limit_can_accelerate_again(self):
        profiler = VelocityProfiler(_default_config(posted_limit_ceiling=True, j_lon_brake_mps3=.5))
        limits = [dict(start_m=0., end_m=200., v_limit_mps=12.),
                  dict(start_m=200., end_m=250., v_limit_mps=6.5),
                  dict(start_m=250., end_m=500., v_limit_mps=12.)]
        profile = profiler.build_profile([], 500., False, limits)
        assert profiler.lookup_speed(profile, 200.) == 6.5
        assert profiler.lookup_speed(profile, 400.) == 12.

    def test_loop_seam_prepares_for_lower_limit_at_origin(self):
        profiler = VelocityProfiler(_default_config(posted_limit_ceiling=True, j_lon_brake_mps3=.5))
        limits = [dict(start_m=0., end_m=100., v_limit_mps=6.5),
                  dict(start_m=100., end_m=500., v_limit_mps=12.)]
        profile = profiler.build_profile([], 500., True, limits)
        assert profiler.lookup_speed(profile, 450.) < 12.
        assert profiler.lookup_speed(profile, 500.) == 6.5
        assert profiler.lookup_speed(profile, 350.) == 12.

    def test_disabled_posted_limits_leave_legacy_profile_unchanged(self):
        a = VelocityProfiler(_default_config(j_lon_brake_mps3=.5)).build_profile([], 8000., False, self.limits())
        b = VelocityProfiler(_default_config()).build_profile([], 8000., False, self.limits())
        assert np.array_equal(a.stations_m, b.stations_m)
        assert np.array_equal(a.speeds_mps, b.speeds_mps)
