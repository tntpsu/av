"""Causal activation geometry, including the original quantised-station failure."""
from dataclasses import replace
from decimal import Decimal, localcontext
import json
from pathlib import Path
import random

import pytest

from behavior.driver_response_model import ResponseBounds, ResponseMode
from behavior.response_hypotheses import (
    ResponseDomain, ResponseHistory, _relative_station_interval,
)
from behavior.response_observation import decode_observation
from tests.test_response_hypotheses import DOMAIN, observed


def test_original_first_application_remains_supported_in_all_three_modes():
    value = json.loads((Path(__file__).parent / 'fixtures' /
        'response_activation_application_20261224.json').read_bytes())
    domain = dict(value['domain'])
    domain['bounds'] = ResponseBounds(**domain['bounds'])
    domain['base_preferences'] = tuple(tuple(x) for x in domain['base_preferences'])
    history = ResponseHistory(ResponseDomain(**domain))
    for row in value['observations']:
        history.update(decode_observation(row['raw'], row['camera'],
            actor_lanes=tuple(value['actor_lanes']), lane_count=3))
    seeds = history.freeze()
    assert {s.mode for s in seeds} == {ResponseMode.OPEN, ResponseMode.HOLD, ResponseMode.CLOSE}
    assert all(s.response.role == -1 and s.response.phase == 1 for s in seeds)
    start = value['observations'][-1]['raw']['egoAppliedIndicationJson']
    event_time = json.loads(start)['events'][0]['physics_time_s']
    assert all(s.response.age_s == pytest.approx(s.source_time_s-event_time) for s in seeds)
    assert all(s.response.bounds == DOMAIN.bounds for s in seeds)


@pytest.mark.parametrize('sign', [-1, 1])
def test_event_epoch_can_resolve_role_without_changing_the_uncertainty(sign):
    history = ResponseHistory(DOMAIN)
    history.update(observed(9.9, gap=sign*2.1))
    history.update(observed(10., target=2, changed=9.99, gap=sign*2.1))
    assert all(s.response.role == sign for s in history.freeze())
    assert history.domain.activation_relative_bound_m == 1.1
    assert history.domain.maximum_source_gap_s == .2


@pytest.mark.parametrize('gap', [-.9, 0., .9, -74.5, 74.5])
def test_event_near_a_measurement_does_not_erase_position_or_range_ambiguity(gap):
    history = ResponseHistory(DOMAIN)
    history.update(observed(9.9, gap=gap))
    with pytest.raises(ValueError, match='role or range'):
        history.update(observed(10., target=2, changed=9.99, gap=gap))
    with pytest.raises(ValueError):
        history.freeze()


def test_disjoint_endpoint_motion_is_latched_unavailable():
    history = ResponseHistory(DOMAIN)
    history.update(observed(9.9, gap=-20.))
    with pytest.raises(ValueError, match='no admissible relative motion'):
        history.update(observed(10., target=2, changed=9.95, gap=20.))
    with pytest.raises(ValueError):
        history.freeze()


def test_an_unobserved_lane_change_still_blocks_activation():
    history = ResponseHistory(DOMAIN)
    history.update(observed(9.9, gap=-50.))
    current = replace(observed(10., target=2, changed=9.95, gap=-50.), physical_lane=0)
    with pytest.raises(ValueError, match='role or range'):
        history.update(current)


@pytest.mark.parametrize('gap', [-80., 80.])
def test_provably_outside_the_original_range_cannot_start_an_episode(gap):
    history = ResponseHistory(DOMAIN)
    history.update(observed(9.9, gap=gap))
    history.update(observed(10., target=2, changed=9.95, gap=gap))
    assert all(not s.response.episode and s.response.phase == 0 for s in history.freeze())


def test_enclosure_contains_independently_integrated_accelerating_speed_box_paths():
    # Decimal integration is an independent oracle. Speeds vary between the
    # receipts; endpoint measurement errors can have opposite extreme signs.
    # Include physical speed extremes and exact role/range boundaries.
    rng = random.Random(20261225)
    with localcontext() as ctx:
        ctx.prec = 60
        decimal = Decimal.from_float
        for i in range(2400):
            before = rng.choice([0., .02, .04, .1])
            after = rng.choice([0., .02, .04, .1])
            if before+after == 0:
                after = .02
            own0, own1 = [rng.choice([0., 6., 13.]) for _ in range(2)]
            actor0, actor1 = [rng.choice([0., 9., 15.1]) for _ in range(2)]
            gap = rng.choice([-75., -2., 0., 2., 75.])
            true0 = decimal(gap)
            event = true0+(decimal(actor0)-decimal(own0))*decimal(before)
            true1 = event+(decimal(actor1)-decimal(own1))*decimal(after)
            error0, error1 = [rng.choice([-1.1, 0., 1.1]) for _ in range(2)]
            measured0 = float(true0+decimal(error0))
            measured1 = float(true1+decimal(error1))
            lower, upper = _relative_station_interval(measured0, measured1,
                before, after, DOMAIN)
            assert decimal(lower) <= event <= decimal(upper), i


@pytest.mark.parametrize('before,after', [(-.01, .1), (.1, -.01), (float('nan'), .1)])
def test_invalid_event_epochs_cannot_supply_activation_geometry(before, after):
    with pytest.raises(ValueError):
        _relative_station_interval(-20., -20., before, after, DOMAIN)
