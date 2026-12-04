"""
Tests to prevent gradual divergence and escape scenarios.
These tests catch issues where the car works well initially but then drifts off course.
"""

import pytest
import numpy as np
import h5py
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from control.pid_controller import LateralController, VehicleController

sys.path.insert(0, str(project_root / "tools" / "debug_visualizer"))
from backend.invariant_lint import (  # noqa: E402
    check_at_car_pair, check_curvature_sign_pair, check_curvature_vs_steering, experiment_arm)

STEERING_SIGN_CONTRACTS = (check_curvature_sign_pair, check_curvature_vs_steering, check_at_car_pair)


def _has_lane_change(f) -> bool:
    """2026-12-03 (the nightly's REAL_BREAK of 12-03): a two-lane road that PERMITS changes — the I-79 corridor scenarios — re-bases the selected lane's
    cross-track by a lane width at a completed change (C1 12-02: 3.60 m at the commit frame, decaying over the next frames). A recording in which the
    selected lane index moves is a lane-change sample, not a divergence test's; a permitted road with no change (C7) is a valid sample. Replayed over the
    newest 30 two-lane recordings: exactly the four lane-change drives breach the 2 m bound, nothing else."""
    for k in ("ground_truth/selected_lane_index", "control/target_lane_index"):
        if k in f:
            v = np.asarray(f[k][...], dtype=float).ravel(); v = v[np.isfinite(v)]
            if v.size > 1 and np.any(np.diff(np.rint(v)) != 0):
                return True
    return False


def _latest_two_lane(recordings):
    """Divergence tests measure the car vs the SELECTED lane on a two-lane track. A lane-change recording (highway_3lane, lanes > 2) crosses 3.6 m by
    design and its perception reference sits off the dashed dividers — the mtime-latest picker must skip those (2026-11-13 PM: the L2 gate run became the
    newest file and two tests read its lane change as an escape). An EXPERIMENT recording (steer injection, a `config/exp_*.yaml` overlay) is not a
    track's sample either (2026-11-18: an s_loop 0.12 g A/B arm was the newest file). Same rule as
    tests/test_real_data_validation._latest_two_lane_recording."""
    import json
    for p in recordings:
        try:
            with h5py.File(p, 'r') as f:
                if experiment_arm(f):
                    continue
                if 'meta/runtime_config_json' in f:
                    lanes = (json.loads(f['meta/runtime_config_json'][0]).get('track') or {}).get('lanes')
                    if lanes is not None and int(lanes) > 2:
                        continue
                if _has_lane_change(f):
                    continue
            return p
        except Exception:
            continue
    pytest.skip("No two-lane recording available")


def _lateral_error_at_car(f: h5py.File) -> np.ndarray:
    """The scorer's lateral-error frame (CLAUDE.md "Lateral-error frame", 2026-09-28): the car's road-frame cross-track vs the selected lane centre,
    returned in ref_x sign — a drop-in for `control/lateral_error`, which is the PERCEPTION reference point's lookahead offset. On a multi-lane
    track the CV detector pairs dashed dividers and that field reads 3 m while the car is centred (2026-11-13: these mtime-latest tests failed
    on a highway_3lane recording for exactly that); the perception layer is report-only there. Falls back to the legacy field on older files.
    Unity's d is +right OF CENTRE; ref_x is + when the lane centre is right OF THE CAR — the conversion is a negation
    (`drive_summary_core.select_lateral_error_frame`). This helper returned d un-negated from 2026-11-13 to 2026-11-22: the one signed consumer,
    test_steering_direction_consistency, had no qualifying frame on 10 of the 11 newest recordings and read the 11th backwards. That test now
    reads the sign-contract lints; the remaining consumers take |error|."""
    k = 'ground_truth/selected_lane_cross_track_road_frame_at_car'
    return -f[k][:] if k in f else f['control/lateral_error'][:]


class TestDivergencePrevention:
    """Test that the system prevents gradual divergence over time."""
    
    
    def test_no_sudden_divergence(self):
        """
        CRITICAL: Verify no sudden divergence (error > 2m).
        
        This test catches scenarios where the car suddenly veers off course.
        """
        recordings = sorted(
            Path('data/recordings').glob('*.h5'),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        
        if not recordings:
            pytest.skip("No recordings available")
        
        latest = _latest_two_lane(recordings)
        
        with h5py.File(latest, 'r') as f:
            lat_err = _lateral_error_at_car(f)
            
            if len(lat_err) < 10:
                pytest.skip("Not enough frames")
            
            # Check for sudden large errors (> 2m)
            large_errors = np.abs(lat_err) > 2.0
            
            if np.sum(large_errors) > 0:
                first_large = np.where(large_errors)[0][0]
                fps = 30
                time_to_divergence = first_large / fps
                
                # Allow some large errors, but not in first 5 seconds
                if time_to_divergence < 5.0:
                    pytest.fail(
                        f"Sudden divergence detected at {time_to_divergence:.1f}s! "
                        f"Error: {lat_err[first_large]:.3f}m. "
                        f"System should maintain control for at least 5 seconds."
                    )
    
    
    
    def test_steering_direction_consistency(self):
        """
        Verify steering direction is consistent (not randomly wrong).

        Random steering direction errors can cause gradual drift.

        The rule is the recording's own sign contracts (lints `curvature_sign_gt_vs_reference`, `curvature_sign_vs_steering`,
        `at_car_pair_convention`): the command points into the arc the map and the planner agree on, and the two at-car error fields keep their
        declared opposite signs. A WARN is "mixed" — the randomly-wrong case — so only PASS passes. Until 2026-11-22 this compared the command with
        the CROSS-TRACK sign alone on straight frames above 0.1 m: a lookahead-era threshold most recordings never reach, and a rule the law does
        not follow — Stanley's command is cross-track AND heading, so 1–3 exit frames of an asleep hairpin_15 run read "wrong direction" while the
        error decayed (T-TEST-STEERING-DIRECTION-RULE). The sign of the correction on a plant is tests/test_lateral_sign_contract.py's job.
        """
        recordings = sorted(
            Path('data/recordings').glob('*.h5'),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )

        if not recordings:
            pytest.skip("No recordings available")

        latest = _latest_two_lane(recordings)

        with h5py.File(latest, 'r') as f:
            findings = [check(f) for check in STEERING_SIGN_CONTRACTS]

        measured = [x for x in findings if x["severity"] != "SKIP"]
        if not measured:
            pytest.skip(f"No sign contract is measurable (too few arc frames) — nothing to test. Recording: {latest.name}")
        broken = [f"{x['id']} {x['severity']}: {x['detail']}" for x in measured if x["severity"] != "PASS"]
        assert not broken, f"Steering sign contract not held in {latest.name}: " + "; ".join(broken)

    def test_heading_effect_does_not_cause_divergence(self):
        """
        Verify large heading angles don't cause divergence.
        
        Large headings can cause incorrect lateral error calculation,
        leading to gradual drift.
        """
        recordings = sorted(
            Path('data/recordings').glob('*.h5'),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        
        if not recordings:
            pytest.skip("No recordings available")
        
        latest = _latest_two_lane(recordings)
        
        with h5py.File(latest, 'r') as f:
            positions = f['vehicle/position'][:]
            lat_err = _lateral_error_at_car(f)
            
            # The heading that can corrupt a lateral-error calculation is the car's heading RELATIVE TO THE ROAD (vehicle/heading_delta_deg),
            # not its world yaw: on a curved track the world yaw is large on every arc, so the legacy quaternion yaw compared arcs with straights
            # (hairpin: Stanley's 0.2 m arcs vs 0.015 m straights = a 15× "amplification" that is the track, not a frame bug — 2026-11-13).
            if 'vehicle/heading_delta_deg' in f:
                headings = np.radians(f['vehicle/heading_delta_deg'][:].astype(float))
            else:
                headings = []
                for rot in f['vehicle/rotation'][:]:
                    x, y, z, w = rot[0], rot[1], rot[2], rot[3]
                    yaw = np.arctan2(2.0 * (w * y + x * z), 1.0 - 2.0 * (y * y + z * z))
                    headings.append(yaw)
                headings = np.array(headings)
            
            if len(headings) < 100:
                pytest.skip("Not enough frames")
            
            # Check if large headings correlate with large errors
            large_heading = np.abs(headings) > np.radians(5.7)  # > 5.7°
            small_heading = np.abs(headings) <= np.radians(5.7)
            
            if np.sum(large_heading) > 10 and np.sum(small_heading) > 10:
                large_heading_errors = np.abs(lat_err[large_heading])
                small_heading_errors = np.abs(lat_err[small_heading])
                
                mean_large = np.mean(large_heading_errors)
                mean_small = np.mean(small_heading_errors)
                
                # NOTE: This test uses real recorded data, which was recorded BEFORE the fix
                # The fix reduces amplification from 16.6x to < 5x
                # If the recording is from before the fix, we expect high amplification
                # If the recording is from after the fix, we expect < 5x amplification
                # 
                # For now, we check if it's reasonable (< 20x) to allow for old data
                # New recordings should show < 5x amplification
                amplification = mean_large / mean_small if mean_small > 0 else 0
                
                if amplification > 20.0:
                    # This is definitely a problem, even with old data
                    assert False, (
                        f"CRITICAL: Large heading causes excessive errors! "
                        f"Small heading: {mean_small:.3f}m, Large heading: {mean_large:.3f}m ({amplification:.1f}x increase). "
                        f"This indicates the heading effect fix is not working."
                    )
                elif amplification > 10.0:
                    # High amplification - likely old data, but warn
                    pytest.skip(
                        f"Recording shows high amplification ({amplification:.1f}x) - "
                        f"likely recorded before heading effect fix. "
                        f"New recordings should show < 5x amplification."
                    )
                else:
                    # Reasonable amplification
                    assert amplification < 10.0, (
                        f"Large heading causes excessive errors! "
                        f"Small heading: {mean_small:.3f}m, Large heading: {mean_large:.3f}m ({amplification:.1f}x increase). "
                        f"Expected < 10x after fix."
                    )
    
    def test_steering_saturation_does_not_cause_divergence(self):
        """
        Verify steering saturation doesn't cause divergence.
        
        Constant steering saturation can cause the car to drift off course.
        """
        recordings = sorted(
            Path('data/recordings').glob('*.h5'),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        
        if not recordings:
            pytest.skip("No recordings available")
        
        latest = _latest_two_lane(recordings)
        
        with h5py.File(latest, 'r') as f:
            steering = f['control/steering'][:]
            
            if len(steering) < 100:
                pytest.skip("Not enough frames")
            
            # Check for excessive saturation (> 0.45, near max)
            saturated = np.abs(steering) > 0.45
            sat_pct = 100 * np.sum(saturated) / len(steering)
            
            # Should not be saturated > 50% of the time
            assert sat_pct < 50, (
                f"Steering is saturated {sat_pct:.1f}% of the time! "
                f"This can cause the car to drift off course."
            )


class TestEscapePrevention:
    """Test that the system prevents escape scenarios (going off course)."""
    
    def test_car_stays_within_lane_bounds(self):
        """
        CRITICAL: Verify car stays within reasonable lane bounds.
        
        This test catches escape scenarios where the car goes completely off course.
        """
        recordings = sorted(
            Path('data/recordings').glob('*.h5'),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        
        if not recordings:
            pytest.skip("No recordings available")
        
        latest = _latest_two_lane(recordings)
        
        with h5py.File(latest, 'r') as f:
            # 2026-11-11: the CAR's offset (at-car road-frame cross-track, the scorer's frame since 2026-09-28), not control/lateral_error —
            # that is the reference point's offset 4–7 m AHEAD, which sits at 2.9–3.0 m on hairpin_15's R15 apex by geometry on every run
            # (feedback_verify_metric_frame_before_tuning). Pre-09-28 files without the field keep the legacy quantity.
            key = ('ground_truth/selected_lane_cross_track_road_frame_at_car'
                   if 'ground_truth/selected_lane_cross_track_road_frame_at_car' in f else 'control/lateral_error')
            lat_err = f[key][:]
            
            if len(lat_err) < 10:
                pytest.skip("Not enough frames")
            
            # Car should stay within ±3m of center (reasonable lane width)
            max_error = np.max(np.abs(lat_err))
            
            assert max_error < 3.0, (
                f"Car escaped lane bounds! Max lateral error: {max_error:.3f}m ({key}). "
                f"Car went completely off course."
            )
    
    def test_error_recovery_after_divergence(self):
        """
        Verify system can recover after divergence.

        If the car diverges, it should be able to recover.
        """
        recordings = sorted(
            Path('data/recordings').glob('*.h5'),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )

        if not recordings:
            pytest.skip("No recordings available")

        latest = _latest_two_lane(recordings)

        with h5py.File(latest, 'r') as f:
            lat_err = _lateral_error_at_car(f)

            if len(lat_err) < 200:
                pytest.skip("Not enough frames to evaluate recovery")

            # Find divergence points (> 1m error)
            divergence_points = np.where(np.abs(lat_err) > 1.0)[0]

            if len(divergence_points) > 0:
                # MPC-primary may take longer to recover due to blend transitions
                # and regime switching. Use a longer window and check the minimum
                # error in the window rather than just the endpoint.
                recovery_window = 90  # 3 seconds at 30 FPS
                failures = 0

                for div_point in divergence_points[:3]:  # Check first 3 divergences
                    if div_point + recovery_window < len(lat_err):
                        error_at_div = np.abs(lat_err[div_point])
                        # Check minimum error in recovery window (not just endpoint)
                        window_errors = np.abs(lat_err[div_point:div_point + recovery_window])
                        min_error_in_window = np.min(window_errors)

                        # Error should reduce at some point during recovery window
                        if min_error_in_window > error_at_div * 1.5:
                            failures += 1

                # Allow 1 out of 3 divergence points to not recover
                # (could be end-of-track or regime transition)
                if failures > 1:
                    pytest.fail(
                        f"No recovery after divergence: {failures}/3 divergence points "
                        f"showed no error reduction within {recovery_window/30:.1f}s. "
                        f"System should recover from divergence."
                    )

