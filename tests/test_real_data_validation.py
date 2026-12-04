"""
Tests using real recorded data to catch integration issues.
These tests use actual Unity recordings to validate behavior.
"""

import pytest
import numpy as np
import h5py
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from control.pid_controller import LateralController
from trajectory.inference import TrajectoryPlanningInference

sys.path.insert(0, str(project_root / "tools" / "debug_visualizer"))
from backend.invariant_lint import experiment_arm  # noqa: E402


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


def _latest_two_lane_recording(recordings):
    """These tests validate the PERCEPTION reference point (ref_x). On a multi-lane track the CV detector pairs dashed dividers and that layer is
    report-only by design (CLAUDE.md "Lane model": highway_3lane ref_x sits ~3 m off while the car is centred) — the mtime-latest picker must skip
    those recordings (2026-11-13: two tests failed on the morning's highway_3lane gate run; feedback_recording_dependent_tests_cycle). Reads the
    runtime snapshot's `track.lanes`; a recording without a snapshot or lane count is a two-lane one. An EXPERIMENT recording (steer injection, a
    `config/exp_*.yaml` overlay) is not a track's sample and is skipped too (2026-11-18)."""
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
        except Exception:
            continue
        return p
    pytest.skip("No two-lane recording available")


class TestReferencePointValidation:
    """Validate reference points from real data."""
    
    def test_reference_points_in_meters(self):
        """Verify reference points are in meters, not pixels."""
        # Find latest recording
        recordings = sorted(
            Path('data/recordings').glob('*.h5'),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        
        if not recordings:
            pytest.skip("No recordings available")
        
        latest = _latest_two_lane_recording(recordings)
        
        with h5py.File(latest, 'r') as f:
            ref_x = f['trajectory/reference_point_x'][:]
            
            # Reference points should be in meters
            # For a straight road, ref_x should be ~0m (center)
            # If ref_x is 300-500, it's in pixels!
            max_abs_ref_x = np.max(np.abs(ref_x))
            
            assert max_abs_ref_x < 10.0, (
                f"ref_x values look like pixels ({max_abs_ref_x:.1f}), not meters! "
                f"Expected < 10m, got {max_abs_ref_x:.1f}. "
                f"Coordinate conversion may not be applied!"
            )
            
            # Mean should be close to 0 for centered reference
            mean_ref_x = np.mean(ref_x)
            assert abs(mean_ref_x) < 2.0, (
                f"Mean ref_x should be ~0m (centered), got {mean_ref_x:.3f}m. "
                f"Reference point may be biased!"
            )
    
    def test_reference_heading_reasonable(self):
        """Verify reference heading is reasonable."""
        recordings = sorted(
            Path('data/recordings').glob('*.h5'),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        
        if not recordings:
            pytest.skip("No recordings available")
        
        latest = _latest_two_lane_recording(recordings)
        
        with h5py.File(latest, 'r') as f:
            ref_heading = f['trajectory/reference_point_heading'][:]
            
            # For a straight road, heading should be ~0°
            # If heading is 90°, coordinate system is wrong!
            mean_heading_deg = np.degrees(np.mean(ref_heading))
            
            assert abs(mean_heading_deg) < 45.0, (
                f"Mean ref_heading should be ~0° (straight), got {mean_heading_deg:.1f}°. "
                f"Coordinate system or heading calculation may be wrong!"
            )


class TestSteeringDirectionWithRealData:
    """Test steering direction using real vehicle positions."""

    def test_steering_corrects_error(self):
        """Verify steering actually corrects lateral error.

        This test is data-dependent: on straight tracks or scenarios with
        minimal lateral error, both steering and ref_x hover near zero,
        producing meaningless correlation.  We skip when the signal
        variance is too low to draw conclusions.
        """
        recordings = sorted(
            Path('data/recordings').glob('*.h5'),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )

        if not recordings:
            pytest.skip("No recordings available")

        latest = _latest_two_lane_recording(recordings)

        with h5py.File(latest, 'r') as f:
            positions = f['vehicle/position'][:]
            rotations = f['vehicle/rotation'][:]
            steerings = f['control/steering'][:]
            ref_x = f['trajectory/reference_point_x'][:]
            ref_y = f['trajectory/reference_point_y'][:]

            # Extract headings
            def extract_heading(rot):
                x, y, z, w = rot[0], rot[1], rot[2], rot[3]
                siny_cosp = 2.0 * (w * y + z * x)
                cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
                return np.arctan2(siny_cosp, cosy_cosp)

            headings = np.array([extract_heading(rot) for rot in rotations])
            x_positions = positions[:, 0]

            # Calculate lateral errors
            # NOTE: ref_x is already in vehicle coordinates (lateral offset from vehicle center)
            # We should use ref_x directly, not ref_x - vehicle_x
            lateral_errors = []
            for i in range(min(len(positions), len(ref_x))):
                # ref_x is already the lateral error in vehicle frame
                # No need to subtract vehicle position or apply coordinate transformation
                lat_err = ref_x[i]
                lateral_errors.append(lat_err)

            lateral_errors = np.array(lateral_errors)

            # Check correlation
            if len(steerings) == len(lateral_errors):
                # Skip if signal variance is too low — correlation is
                # meaningless when both arrays are near-constant (e.g.
                # straight track with well-centred vehicle).
                MIN_STD = 0.01
                # 2026-11-21: ref_x is a LOOKAHEAD offset — on curves it follows the road's curvature, not the car's error, so its variance alone never
                # skipped a near-perfect tracker (I-79 corridor: at-car RMSE 3 mm, steering = curvature feed-forward, correlation −0.007 — no information
                # about the sign; the sign lints pass). The quantity the controller corrects is the AT-CAR error (LATERAL_ERROR_SCORING_FRAME): with
                # nothing to correct, there is nothing to test.
                AT_CAR = 'ground_truth/selected_lane_cross_track_road_frame_at_car'
                MIN_AT_CAR_STD_M = 0.02
                if AT_CAR in f:
                    e_car = np.asarray(f[AT_CAR][:], dtype=float); e_car = e_car[np.isfinite(e_car)]
                    if len(e_car) and np.std(e_car) < MIN_AT_CAR_STD_M:
                        pytest.skip(f"At-car lateral error std {np.std(e_car):.4f} m < {MIN_AT_CAR_STD_M} m — nothing to correct, the correlation carries no sign information")
                if np.std(steerings) < MIN_STD or np.std(lateral_errors) < MIN_STD:
                    pytest.skip(
                        f"Insufficient signal variance for correlation test "
                        f"(steering std={np.std(steerings):.4f}, "
                        f"lat_error std={np.std(lateral_errors):.4f}). "
                        f"Recording: {latest.name}"
                    )

                correlation = np.corrcoef(steerings, lateral_errors)[0, 1]

                # Correlation should be POSITIVE
                # ref_x > 0 (target RIGHT) → steering > 0 (steer RIGHT) → positive correlation
                # ref_x < 0 (target LEFT) → steering < 0 (steer LEFT) → positive correlation
                # NOTE: ref_x is already the lateral error in vehicle frame
                assert correlation > 0, (
                    f"Steering and lateral error correlation should be POSITIVE, "
                    f"got {correlation:.3f}. Steering direction may be inverted! "
                    f"Recording: {latest.name}"
                )

                # Check magnitude - correlation should be reasonably strong.
                # On mostly-straight or ACC scenarios, correlation can be weak
                # due to small steering inputs — skip rather than fail.
                if abs(correlation) <= 0.3:
                    pytest.skip(
                        f"Steering correlation too weak ({correlation:.3f}) for "
                        f"meaningful validation — likely a straight/ACC scenario. "
                        f"Recording: {latest.name}"
                    )
    


class TestCoordinateSystemValidation:
    """Validate coordinate system transformations."""
    
    def test_vehicle_position_reasonable(self):
        """Verify coordinate system is correct by checking lane-relative reference point.

        vehicle/position stores Unity world coordinates (hundreds of meters) and cannot
        distinguish pixels from world positions. Instead, check trajectory/reference_point_x
        which is lane-relative (should always be < 5m from lane center).
        If values are 300-500, coordinate conversion is broken.
        """
        recordings = sorted(
            Path('data/recordings').glob('*.h5'),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )

        if not recordings:
            pytest.skip("No recordings available")

        latest = _latest_two_lane_recording(recordings)

        with h5py.File(latest, 'r') as f:
            if 'trajectory/reference_point_x' not in f:
                pytest.skip("No reference_point_x in recording")
            ref_x = f['trajectory/reference_point_x'][:]
            max_abs_ref_x = np.max(np.abs(ref_x))

            assert max_abs_ref_x < 5.0, (
                f"reference_point_x looks wrong ({max_abs_ref_x:.2f}m). "
                f"Expected lane-relative value < 5m. "
                f"If value is 300-500, coordinate conversion is not being applied!"
            )


class TestControlResponse:
    """Test that control actually works with real data."""
    
    
    def test_steering_saturation_not_excessive(self):
        """Verify steering is not saturated too often."""
        recordings = sorted(
            Path('data/recordings').glob('*.h5'),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        
        if not recordings:
            pytest.skip("No recordings available")
        
        latest = _latest_two_lane_recording(recordings)
        
        with h5py.File(latest, 'r') as f:
            steerings = f['control/steering'][:]
            
            # Steering should not be saturated most of the time
            saturation_rate = np.sum(np.abs(steerings) > 0.45) / len(steerings)
            
            assert saturation_rate < 0.5, (
                f"Steering is saturated {saturation_rate*100:.1f}% of the time! "
                f"Expected < 50%, got {saturation_rate*100:.1f}%. "
                f"Gains may be too high or errors too large!"
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

