"""Independent feasible-pose controls for the rejection-only acceleration."""
from dataclasses import replace
import numpy as np
import pytest
from perception.junction_bounds import PixelSupportBound, hypothesis_possible
from perception.lane_association import AssociationPrior
from perception.lane_geometry import Calibration, project, fit_lane
from tests.test_lane_geometry import CASES, scene


@pytest.mark.parametrize('case', CASES)
def test_frame_cache_exactly_preserves_pose_covariance_and_reuses_predictions(case):
    evidence, calibration, context, gravity, _ = scene(*case)
    expected = fit_lane(evidence, calibration, context, gravity, include_uncertainty=True)
    for points in (context.left_boundary_xyz, context.right_boundary_xyz):
        points.setflags(write=False)
    cache = {}
    actual = fit_lane(evidence, calibration, context, gravity, include_uncertainty=True, prediction_cache=cache)
    assert actual == expected
    size = len(cache)
    assert size > 0
    assert fit_lane(evidence, calibration, context, gravity, include_uncertainty=True, prediction_cache=cache) == expected
    assert len(cache) == size
    changed = replace(evidence, left_x_px=evidence.left_x_px + 2, right_x_px=evidence.right_x_px + 2)
    assert fit_lane(changed, calibration, context, gravity, include_uncertainty=True, prediction_cache=cache) == fit_lane(changed, calibration, context, gravity, include_uncertainty=True)
    assert len(cache) > size


def test_cache_requires_immutable_geometry_but_default_still_accepts_mutable_map():
    evidence, calibration, context, gravity, _ = scene(*CASES[0])
    assert fit_lane(evidence, calibration, context, gravity)['optimizer_success']
    with pytest.raises(ValueError, match='immutable'):
        fit_lane(evidence, calibration, context, gravity, prediction_cache={})


def test_bounds_never_remove_feasible_projected_points_or_segment_interiors():
    rng = np.random.default_rng(80423)
    calibration = Calibration(640, 480, 101.33174, 84.93)
    exercised = 0
    for i in range(256):
        map_heading = rng.uniform(-np.pi, np.pi)
        local_center = rng.choice([rng.uniform(-.34, .34), np.pi - .001, -np.pi + .001])
        prior = AssociationPrior(rng.uniform(-5, 5), map_heading + local_center, rng.uniform(.01, .3), rng.choice([.001, .02, 1.2]))
        dr = 3 * max(.05, prior.position_sigma_m)
        hr = 3 * max(.005, prior.heading_sigma_rad)
        offset_bounds = (-8., 8.)
        bound = PixelSupportBound(calibration, [0, 1, 0], prior, map_heading, offset_bounds, cost_limit=9, pixel_limit=6)
        lo, hi = max(-.35, local_center-hr), min(.35, local_center+hr)
        if abs(local_center)+hr >= np.pi:
            lo, hi = -.35, .35
        if lo > hi:
            continue
        heading = rng.uniform(lo, hi)
        offset = rng.uniform(max(-8, prior.road_offset_right_m-dr), min(8, prior.road_offset_right_m+dr))
        gravity = np.array([rng.uniform(-.15, .15), 1., rng.uniform(-.15, .15)])
        gravity /= np.linalg.norm(gravity)
        gravity *= rng.choice([1., 1.002])
        bound = PixelSupportBound(calibration, gravity, prior, map_heading, offset_bounds, cost_limit=9, pixel_limit=6)
        # Include near-plane, rolled/graded support, distant points and points
        # along actual 3-D segments, independently projected by the old code.
        geometry = rng.uniform([-15, -.5, .1], [15, .5, 100], (30, 3))
        interiors = .37 * geometry[:-1] + .63 * geometry[1:]
        pixels = project(np.concatenate([geometry, interiors]), calibration, gravity, offset, heading)
        pixels = pixels[np.isfinite(pixels).all(axis=1)]
        angles = rng.uniform(-np.pi, np.pi, len(pixels))
        radii = rng.uniform(0, 6, len(pixels))
        pixels += np.column_stack([np.cos(angles), np.sin(angles)]) * radii[:, None]
        assert bound.possible(geometry, pixels).all(), (i, prior, heading, offset)
        exercised += len(pixels)
    assert exercised > 5000


def test_combined_percentile_censors_one_outlier_without_per_side_rejection():
    assert hypothesis_possible(np.ones(20, bool), [True, False], pixel_limit=6)
    assert not hypothesis_possible(np.zeros(20, bool), np.zeros(20, bool), pixel_limit=6)
    assert not hypothesis_possible([], [], pixel_limit=6)
