from dataclasses import asdict, replace
import math
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.lane_state import LaneStateObserver, MotionSample, LaneObservation, ObserverSettings, wrap_angle
from control.sideslip_plant import A_M, B_S2, L_EFF_M


def motion(t=0., **kw):
    return replace(MotionSample(t, 10., 0., 0., 0., 0., 'road'), **kw)


def observation(t=0., frame=0, **kw):
    return replace(LaneObservation(t, frame, 0., 0., .05, .01, 'road', 'lane:0,1', True), **kw)


def initialized(settings=None):
    observer = LaneStateObserver(settings)
    observer.update(motion(), observation())
    return observer


def test_initial_absence_and_research_status_are_explicit():
    observer = LaneStateObserver()
    assert observer.predict(0.).state is None
    assert observer.update(motion()).state is None
    state = observer.update(motion(), observation()).state
    assert state.observation_freshness == 'fresh'
    assert state.course_observable
    assert not state.clearance_budget_met
    assert not state.qualified_for_control
    assert state.uncertainty_model == 'provisional_research_priors'


@pytest.mark.parametrize('vx,kappa', [(5., .06), (5., -.06), (10., .01), (10., -.01), (12., .006), (12., -.006)])
def test_body_and_course_differ_on_analytic_steady_bicycle(vx, kappa):
    r_left = vx * kappa
    vy_left = r_left * (A_M - B_S2 * vx ** 2)
    beta = math.atan2(vy_left, vx)
    speed = math.hypot(vx, vy_left)
    observer = LaneStateObserver()
    for i, t in enumerate(np.arange(0., 3., .05)):
        heading = -r_left * t
        m = motion(float(t), speed_horizontal_mps=speed, yaw_rate_right_radps=-r_left,
                   wheel_angle_left_rad=L_EFF_M * kappa, map_heading_right_rad=heading,
                   map_curvature_left_per_m=r_left / speed)
        o = observation(float(t), i, body_heading_world_right_rad=heading + beta)
        result = observer.update(m, o)
        assert result.observation_accepted
    state = result.state
    assert state.lateral_velocity_body_left_mps == pytest.approx(vy_left, abs=.002)
    assert state.course_heading_reference_right_rad == pytest.approx(0., abs=.001)
    assert state.body_heading_reference_right_rad == pytest.approx(beta, abs=.001)
    assert abs(state.road_offset_right_m) < .005
    predicted = observer.predict(state.time_s + .1).state
    assert abs(predicted.road_offset_right_m) < .005
    assert predicted.course_heading_reference_right_rad == pytest.approx(0., abs=.001)
    assert predicted.body_heading_reference_right_rad == pytest.approx(beta, abs=.001)
    assert predicted.measurement_age_s == pytest.approx(.1)


def test_heading_wrap_does_not_create_an_innovation_jump():
    observer = LaneStateObserver()
    observer.update(motion(map_heading_right_rad=math.pi - .01), observation(body_heading_world_right_rad=math.pi - .01))
    result = observer.update(motion(.05, yaw_rate_right_radps=.4, map_heading_right_rad=-math.pi + .01),
                             observation(.05, 1, body_heading_world_right_rad=-math.pi + .01))
    assert result.observation_accepted
    assert result.innovation_squared < 1
    assert abs(result.state.body_heading_reference_right_rad) < .01


def test_reference_frame_change_is_not_physical_body_yaw():
    observer = initialized()
    result = observer.update(motion(.01, map_heading_right_rad=.02), observation(.01, 1))
    assert abs(result.state.body_heading_world_right_rad) < .001
    assert result.state.body_heading_reference_right_rad == pytest.approx(-.02, abs=.001)


def test_left_wheel_encoder_produces_leftward_course_with_fixed_body():
    observer = LaneStateObserver()
    observer.update(motion(wheel_angle_left_rad=.03), observation())
    state = observer.predict(.1).state
    assert state.lateral_velocity_body_left_mps > 0
    assert state.course_heading_world_right_rad < 0
    assert state.road_offset_right_m < 0


def test_prediction_does_not_mutate_or_consume_future_images():
    observer = initialized()
    before = observer.predict(.05)
    observer.predict(.1)
    assert observer.predict(.05) == before
    result = observer.update(motion(.05), observation(.05, 1))
    assert result.observation_accepted


def test_duplicate_frame_never_reduces_uncertainty_or_refreshes_age():
    observer = initialized()
    old = observation()
    result = observer.update(motion(.05), old)
    assert not result.observation_accepted
    assert result.reason == 'duplicate_image_not_reused'
    assert result.state.measurement_age_s == pytest.approx(.05)
    assert result.state.observation_freshness == 'propagated'
    assert result.state.position_sigma_m > .05


def test_stale_frame_cannot_reinitialize_after_a_gap():
    observer = initialized()
    result = observer.update(motion(.4), observation(.4, 0))
    assert result.state is None
    assert not result.observation_accepted
    result = observer.update(motion(.45), observation(.45, 1))
    assert result.observation_accepted
    assert not result.state.qualified_for_control


def test_dropout_expiry_then_fresh_reacquisition():
    observer = initialized()
    for t in [.05, .1, .15, .2]:
        observer.update(motion(t))
    assert observer.predict(.201).state is None
    result = observer.update(motion(.25), observation(.25, 1))
    assert result.observation_accepted
    assert result.state.measurement_age_s == 0
    assert not result.state.clearance_budget_met


def test_outlier_is_rejected_and_does_not_refresh_observation_time():
    observer = initialized()
    result = observer.update(motion(.05), observation(.05, 1, road_offset_right_m=5.))
    assert not result.observation_accepted
    assert result.reason == 'image_innovation_rejected'
    assert result.state.measurement_age_s == pytest.approx(.05)
    assert abs(result.state.road_offset_right_m) < .01


def test_unqualified_association_change_is_explicitly_unavailable():
    observer = initialized()
    result = observer.update(motion(.05), observation(.05, 1, association_id='lane:1,2'))
    assert result.state is None
    assert result.reason == 'unqualified_boundary_association_change'


def test_clock_and_road_mismatch_fail_before_state_changes():
    observer = initialized()
    before = observer.predict(.05)
    with pytest.raises(ValueError, match='epoch and road'):
        observer.update(motion(.05), observation(.04, 1))
    assert observer.predict(.05) == before
    with pytest.raises(ValueError, match='epoch and road'):
        observer.update(motion(.05), observation(.05, 1, road_id='other'))
    with pytest.raises(ValueError, match='clock'):
        observer.update(motion(.05, clock_domain='wall'), observation(.05, 1))


def test_out_of_order_input_does_not_rewind_state():
    observer = initialized()
    observer.update(motion(.05), observation(.05, 1))
    before = observer.predict(.1)
    with pytest.raises(ValueError, match='Out-of-order'):
        observer.update(motion(.04), observation(.04, 2))
    with pytest.raises(ValueError, match='Out-of-order'):
        observer.update(motion(.1), observation(.1, 0))
    assert observer.predict(.1) == before


def test_new_frame_cannot_double_count_the_same_epoch():
    observer = initialized()
    with pytest.raises(ValueError, match='reuse an observation epoch'):
        observer.update(motion(), observation(0., 1))


def test_noise_covariance_uses_physical_seconds_not_substep_count():
    a = initialized(ObserverSettings(integration_step_s=.02))
    b = initialized(ObserverSettings(integration_step_s=.01))
    sa, sb = a.predict(.1).state, b.predict(.1).state
    assert sa.position_sigma_m == pytest.approx(sb.position_sigma_m, rel=1e-6)
    assert sa.course_heading_sigma_rad == pytest.approx(sb.course_heading_sigma_rad, rel=1e-6)
    assert np.linalg.eigvalsh(a._p).min() >= 0


def test_unverified_capture_alignment_is_never_upgraded():
    observer = LaneStateObserver()
    state = observer.update(motion(), observation(capture_alignment_verified=False)).state
    assert not state.capture_alignment_verified
    assert not observer.predict(.05).state.capture_alignment_verified
    assert not state.qualified_for_control


def test_numpy_sensor_scalars_round_trip_to_strict_json():
    observer = LaneStateObserver()
    result = observer.update(motion(speed_horizontal_mps=np.float64(10.)), observation())
    payload = json.loads(json.dumps(asdict(result), allow_nan=False))
    assert payload['state']['clearance_budget_met'] is False
    assert payload['state']['course_observable'] is True


@pytest.mark.parametrize('field,value', [('time_s', float('nan')), ('speed_horizontal_mps', -1.), ('yaw_rate_right_radps', float('inf'))])
def test_invalid_motion_rejected(field, value):
    with pytest.raises(ValueError):
        LaneStateObserver().update(motion(**{field: value}))


@pytest.mark.parametrize('t', [-1., float('nan')])
def test_invalid_prediction_time_rejected(t):
    with pytest.raises(ValueError):
        LaneStateObserver().predict(t)
