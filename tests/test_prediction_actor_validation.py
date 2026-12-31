"""Every evolving actor still needs finite, nonnegative, source-typed state."""
from dataclasses import replace
import math

import numpy as np
import pytest

from behavior.coordinated_assessment import assess
from tests.test_coordinated_assessment import scene
from tests.test_exit_yield import observation, planner


@pytest.mark.parametrize('field', ['station_m', 'speed_mps', 'desired_speed_mps'])
@pytest.mark.parametrize('bad', [-1., math.nan, math.inf, -math.inf])
def test_unusable_actor_clears_route_speed_proposal(field, bad):
    obs = observation()
    actors = (replace(obs.actors[0], **{field: bad}), *obs.actors[1:])
    result = planner().step(replace(obs, actors=actors), 8.2)
    assert result['reason'] == 'invalid_observation'
    assert result['cap_mps'] is None
    assert result['lane_change_authority'] is False


@pytest.mark.parametrize('field', ['station_m', 'speed_mps', 'desired_speed_mps'])
@pytest.mark.parametrize('bad', [-1., math.nan, math.inf, -math.inf, True, '8', np.float64(8.)])
def test_unusable_or_untyped_actor_rejects_entire_forecast(field, bad):
    case = scene(actors=((2, 450, 8, 0, 9),))
    case['prediction']['trace'][4]['actors'][0][field] = bad
    with pytest.raises(ValueError):
        assess(**case)
