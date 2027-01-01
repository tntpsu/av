"""Forecast acceleration must preserve the scalar production profile result."""
from dataclasses import replace

import numpy as np
import pytest

from trajectory.velocity_profiler import VelocityProfile, VelocityProfiler, VelocityProfilerConfig


@pytest.mark.parametrize("seed", range(8))
def test_vectorized_rebuild_matches_existing_passes_on_nonuniform_profiles(seed):
    rng = np.random.default_rng(seed)
    stations = 1e6 + np.r_[0, np.cumsum(rng.uniform(0.2, 2.0, 2000))]
    speeds = rng.uniform(0.0, 15.0, len(stations))
    profiler = VelocityProfiler(VelocityProfilerConfig(0.981, 0.6, 3.0, 15, 0, 1))
    profile = VelocityProfile(
        stations, speeds, float(stations[-1]), False, np.zeros(len(stations)), speeds.copy()
    )
    original = profile.speeds_mps.copy()
    for station, speed in [(stations[0] - 5, 0), (stations[300], 4.0), (stations[-1] + 5, 7.0)]:
        scalar = profiler.rebuild_with_constraint(profile, station, speed)
        vector = profiler.rebuild_with_constraint(
            profile, station, speed, vectorized_open_profile=True
        )
        np.testing.assert_allclose(vector.speeds_mps, scalar.speeds_mps, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(profile.speeds_mps, original)


def test_vectorized_path_does_not_silently_apply_open_road_rules_to_a_loop():
    profiler = VelocityProfiler(VelocityProfilerConfig(0.981, 0.6, 3.0, 12, 0, 1))
    profile = VelocityProfile(
        np.array([0.0, 1.0, 2.0]), np.full(3, 12.0), 2.0, False, np.zeros(3), np.full(3, 12.0)
    )
    with pytest.raises(ValueError):
        profiler.rebuild_with_constraint(
            replace(profile, is_loop=True), 1.0, 3.0, vectorized_open_profile=True
        )
