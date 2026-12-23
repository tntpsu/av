"""Numeric representation, geometry cache and full-tail validation invariants."""
from copy import deepcopy
import numpy as np
import pytest

from control.pid_controller import _clip_scalar
from av_stack.lane_change_reference import _quintic_coeffs
from behavior.coordinated_assessment import assess
from tests.test_coordinated_assessment import scene


@pytest.mark.parametrize('dtype', [float, np.float32, np.float64, np.int64])
@pytest.mark.parametrize('bounds', [(-1, 1), (2, -2), (0., 0.), (-0., 0.),
                                    (np.nan, 1.), (-1., np.nan), (None, 1.), (-1., None)])
def test_scalar_clipping_matches_public_numpy_including_dtype_and_signed_zero(dtype, bounds):
    values = [-3., -0., 0., 1., 4.] if dtype is np.int64 else [-np.inf, -3., -0., 0., 1., 4., np.inf, np.nan]
    for value in values:
        a = dtype(value)
        expected = np.clip(a, *bounds)
        actual = _clip_scalar(a, *bounds)
        assert np.asarray(actual).dtype == np.asarray(expected).dtype
        assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()


@pytest.mark.parametrize('geometry', [(0., 0., 0., 3.6, 61.76562657973865),
    (3.6, -.1, .01, 0., 70.), (-3.6, .2, -.03, 0., 45.), (0., 0., 0., 0., 60.)])
def test_cached_geometry_retains_original_polynomial_and_immutable_result(geometry):
    expected = _quintic_coeffs.__wrapped__(*geometry)
    assert _quintic_coeffs(*geometry) == expected
    assert _quintic_coeffs(*geometry) == expected
    assert isinstance(_quintic_coeffs(*geometry), tuple)


def test_geometry_cache_is_bounded():
    for i in range(530):
        _quintic_coeffs(0., 0., 0., 3.6, 30. + i)
    assert _quintic_coeffs.cache_info().currsize <= 512


def test_full_assessment_still_rejects_invalid_actors_after_path_completion():
    case = deepcopy(scene(actors=((2, 450, 8, 0, 9), (2, 200, 8, 0, 9))))
    # Make a long, otherwise-valid tail after the safe maneuver has completed.
    last = deepcopy(case['prediction']['trace'][-1])
    last['time_s'] += .05
    last['station_m'] += last['speed_mps'] * .05
    last['actors'][0]['speed_mps'] = float('nan')
    case['prediction']['trace'].append(last)
    with pytest.raises(ValueError):
        assess(**case)


def test_scalar_clipping_public_fallback_keeps_the_same_values(monkeypatch):
    import control.pid_controller as module
    monkeypatch.setattr(module, '_numeric_clip', np.clip)
    for value in [-np.inf, -0., .25, np.inf, np.nan]:
        assert np.asarray(module._clip_scalar(value, -1., 1.)).tobytes() == np.asarray(np.clip(value, -1., 1.)).tobytes()


def test_actor_order_does_not_change_physical_dynamics_or_identity():
    from behavior.coordinated_prediction import actor_step
    from tests.test_coordinated_prediction import scene as motion_scene
    obs, owners = motion_scene()
    actors, demands = actor_step(obs.actors, obs.station_m, obs.speed_mps,
        obs.path.offset(obs.station_m), obs, owners['lane_cfg'], .05)
    shuffled = tuple(reversed(obs.actors))
    other, other_demands = actor_step(shuffled, obs.station_m, obs.speed_mps,
        obs.path.offset(obs.station_m), obs, owners['lane_cfg'], .05)
    assert {a.id:(a,d) for a,d in zip(actors,demands)} == {a.id:(a,d) for a,d in zip(other,other_demands)}
