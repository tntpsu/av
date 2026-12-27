"""Independent physical-clearance prerequisite; never response-model authority."""
from dataclasses import FrozenInstanceError, replace
import math
import pytest

from behavior.characterization_clearance import BoundedBody, BodyBox, SpeedBox, assess_separation


BODY = BodyBox(4.43, 1.9, .1)


def body(identity, station, current=9., *, minimum=0., maximum=15.1, shape=BODY):
    return BoundedBody(identity, station, current, SpeedBox(minimum, maximum), shape)


def assess(actors, *, own=None, horizon=12., ids=None):
    if own is None:
        own = body('ego', 300., maximum=13.)
    return assess_separation(own, actors, actor_ids=ids or tuple(a.id for a in actors), horizon_s=horizon)


def test_far_front_and_rear_are_separated_for_complete_motion_boxes():
    result = assess((body('front', 500.), body('rear', 100.)))
    assert result['state'] == 'kinematically_separated'
    assert [r['initial_relative_role'] for r in result['actors']] == [1, -1]
    assert all(r['minimum_body_clearance_lower_m'] > 13 for r in result['actors'])
    assert result['command_authority'] is False
    assert result['native_speed_bounds_verified'] is False
    assert result['source_and_geometry_admission_verified'] is False
    assert result['independent_model_qualification'] is False


def test_same_current_speeds_do_not_imply_future_separation():
    # Both currently travel at9m/s, but the front may stop and ego may reach13.
    result = assess((body('front', 320.),))
    assert result['state'] == 'not_certified'
    assert result['actors'][0]['minimum_body_clearance_lower_m'] < -140


def test_rear_can_catch_a_stopped_ego_inside_the_full_horizon():
    assert assess((body('rear', 100.),))['state'] == 'kinematically_separated'
    assert assess((body('rear', 120.),))['state'] == 'not_certified'


def test_lane_entry_time_cannot_replace_full_recovery_horizon():
    actor = (body('front', 400.),)
    assert assess(actor, horizon=5.)['state'] == 'kinematically_separated'
    assert assess(actor, horizon=12.)['state'] == 'not_certified'


def test_footprint_covers_rotation_and_contact_is_not_certified():
    shape = BodyBox(3., 4., 0.)
    own = body('ego', 300., current=0., minimum=0., maximum=0., shape=shape)
    actor = body('actor', 305., current=0., minimum=0., maximum=0., shape=shape)
    assert shape.longitudinal_radius_m > 2.5
    assert assess((actor,), own=own)['state'] == 'not_certified'
    near = replace(actor, station_m=math.nextafter(305., -math.inf))
    assert assess((near,), own=own)['state'] == 'not_certified'
    assert assess((replace(actor, station_m=306.),), own=own)['state'] == 'kinematically_separated'


def test_current_station_uncertainty_is_included_for_both_bodies():
    own = body('ego', 300., minimum=9., maximum=9.)
    actor = body('actor', 305.5, minimum=9., maximum=9.)
    assert assess((actor,), own=own)['state'] == 'kinematically_separated'
    uncertain = replace(actor, body=replace(BODY, station_error_m=1.))
    assert assess((uncertain,), own=own)['state'] == 'not_certified'


@pytest.mark.parametrize('actors,ids', [
    ((), ()),
    ((body('a', 500.),), ('a', 'b')),
    ((body('a', 500.), body('b', 100.)), ('b', 'a')),
    ((body('a', 500.), body('a', 100.)), ('a', 'a')),
    ((body('ego', 500.),), ('ego',)),
    ([body('a', 500.)], ('a',)),
])
def test_missing_reordered_duplicate_or_mutable_actor_registry_rejects(actors, ids):
    with pytest.raises(ValueError):
        assess_separation(body('ego', 300.), actors, actor_ids=ids, horizon_s=12.)


@pytest.mark.parametrize('value', [True, False, -1., math.nan, math.inf, '12', 10**1000, 2**53+1])
def test_invalid_physical_bounds_reject(value):
    with pytest.raises(ValueError):
        SpeedBox(0., value)


@pytest.mark.parametrize('horizon', [0., -1., math.nan, math.inf, True])
def test_complete_finite_positive_horizon_required(horizon):
    with pytest.raises(ValueError):
        assess((body('front', 500.),), horizon=horizon)


def test_exact_current_motion_limits_and_invalid_shapes_reject():
    with pytest.raises(ValueError):
        body('ego', 300., current=math.nextafter(13., math.inf), maximum=13.)
    with pytest.raises(ValueError):
        SpeedBox(2., 1.)
    with pytest.raises(ValueError):
        BodyBox(0., 1., 0.)
    with pytest.raises(ValueError):
        BoundedBody('a', 300., 1., {'minimum_mps': 0., 'maximum_mps': 13.}, BODY)
    with pytest.raises(ValueError):
        BoundedBody('a', 300., 1., SpeedBox(0., 13.), None)


def test_arithmetic_overflow_cannot_certify():
    own = body('ego', 300., maximum=1e308)
    with pytest.raises(ValueError):
        assess((body('front', 500.),), own=own, horizon=1e308)


def test_immutable_bodies_and_no_native_trait_or_forecast_input():
    own = body('ego', 300.)
    with pytest.raises(FrozenInstanceError):
        own.station_m = 400.
    with pytest.raises(TypeError):
        BoundedBody('a', 500., 9., SpeedBox(0., 15.1), BODY, mode='open')
    with pytest.raises(ValueError):
        assess(({'id': 'a', 'station_m': 500., 'response_mode': 'open'},), ids=('a',))


def test_continuously_varying_independent_motion_stays_outside_proved_clearance():
    own = body('ego', 300., current=5., maximum=13.)
    actors = (body('front', 500., current=9.), body('rear', 100., current=10.))
    result = assess(actors, own=own)
    # Analytic motions: ego accelerates .5m/s2, front brakes .75m/s2,
    # rear accelerates .25m/s2. Their actual speeds stay in the input boxes.
    for i in range(1201):
        t = i/100
        ego = 300+5*t+.25*t*t
        front = 500+9*t-.375*t*t
        rear = 100+10*t+.125*t*t
        for gap, row in zip((front-ego, ego-rear), result['actors']):
            actual_clearance = gap-math.hypot(4.43, 1.9)-.2
            assert actual_clearance >= row['minimum_body_clearance_lower_m']


def test_wider_speed_boxes_and_longer_horizon_cannot_improve_certificate():
    actor = body('front', 500., minimum=2., maximum=15.1)
    initial = assess((actor,), horizon=6.)['actors'][0]['minimum_body_clearance_lower_m']
    longer = assess((actor,), horizon=12.)['actors'][0]['minimum_body_clearance_lower_m']
    wider = assess((replace(actor, speed=SpeedBox(0., 15.1)),), horizon=12.)['actors'][0]['minimum_body_clearance_lower_m']
    assert wider < longer < initial
