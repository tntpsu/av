from dataclasses import replace
import numpy as np
import pytest
from perception.lane_state import ObserverSettings
from tests.test_lane_state import motion,observation,initialized


def test_correlated_image_uncertainty_is_not_discarded():
    o=initialized();obs=observation(.05,1,position_heading_cov_m_rad=.0004)
    result=o.update(motion(.05),obs)
    assert result.observation_accepted
    assert abs(o._p[0,1])>1e-5
    with pytest.raises(ValueError,match='positive definite'):
        replace(obs,position_heading_cov_m_rad=.0005).validate()


def test_intervening_gyro_sample_affects_prediction_without_consuming_image_epoch():
    a,b=initialized(),initialized()
    history=(motion(.05,yaw_rate_right_radps=1.),motion(.1))
    state=a.predict(.1,motion_history=history).state
    baseline=b.predict(.1).state
    assert state.body_heading_world_right_rad-baseline.body_heading_world_right_rad==pytest.approx(.05,abs=1e-8)
    assert a._motion.time_s==0.
    assert a.update(motion(.05),observation(.05,1)).observation_accepted


@pytest.mark.parametrize('history',[(motion(.08),motion(.04)),(motion(.11),),(motion(.04,road_id='other'),)])
def test_history_rejects_reversal_future_or_other_road(history):
    with pytest.raises(ValueError):initialized().predict(.1,motion_history=history)


def test_systematic_floors_survive_repeated_identical_images():
    settings=ObserverSettings(position_uncertainty_floor_m=.04,body_uncertainty_floor_rad=.02,
                              course_uncertainty_floor_rad=.03,uncertainty_model='coverage_fixture')
    o=initialized(settings)
    for i in range(1,30):s=o.update(motion(i*.05),observation(i*.05,i)).state
    assert s.position_sigma_m>=.04 and s.body_heading_sigma_rad>=.02 and s.course_heading_sigma_rad>=.03
    assert s.uncertainty_model=='coverage_fixture'
    assert not s.clearance_budget_met
    assert o._p[1,1]<.02**2


@pytest.mark.parametrize('field', ['position_uncertainty_floor_m','body_uncertainty_floor_rad','course_uncertainty_floor_rad'])
def test_negative_systematic_floor_is_rejected(field):
    with pytest.raises(ValueError):ObserverSettings(**{field:-.01})


def test_course_systematic_error_in_velocity_units_scales_with_observed_speed():
    settings=ObserverSettings(course_lateral_velocity_uncertainty_floor_mps=.035)
    for speed in [5.,15.]:
        o=initialized(settings)
        # Inspect a well-determined synthetic covariance, leaving the empirical
        # velocity floor as the controlling allowance.
        state=o._state(np.array([0.,0.,0.]),np.eye(3)*1e-14,motion(speed_horizontal_mps=speed))
        assert state.course_heading_sigma_rad==pytest.approx(.035/speed)
    with pytest.raises(ValueError):ObserverSettings(course_lateral_velocity_uncertainty_floor_mps=-.1)


@pytest.mark.parametrize('speed', [0.,.04])
def test_enabled_standstill_own_speed_bound_limits_all_lateral_velocity(speed):
    settings=ObserverSettings(standstill_velocity_bound_mps=.05)
    o=initialized(settings)
    for i in range(1,40):
        o.update(motion(i*.05,speed_horizontal_mps=speed),observation(i*.05,i))
    assert o._x[2]==0.
    assert 3*np.sqrt(o._p[2,2])==pytest.approx(max(speed,.005))
    assert abs(o._p[0,2])+abs(o._p[1,2])==0.
    assert np.linalg.eigvalsh(o._p).min()>=0.


def test_standstill_bound_does_not_clamp_moving_slip():
    o=initialized(ObserverSettings(standstill_velocity_bound_mps=.05))
    x,p=o._standstill_bound(np.array([0.,0.,.4]),np.eye(3),motion(speed_horizontal_mps=5.))
    assert x[2]==.4 and p[2,2]==1.


def test_association_only_moments_cannot_extend_control_age_or_cross_motion_holes():
    o=initialized()
    hist=tuple(motion(i*.05) for i in range(1,9))
    x,p,m=o.association_moments(.4,motion_history=hist)
    assert m.time_s==.4 and np.isfinite(x).all() and np.isfinite(p).all()
    assert o.predict(.4).state is None
    assert o._motion.time_s==0.
    with pytest.raises(ValueError,match='continuous causal'):o.association_moments(.4)
    with pytest.raises(ValueError,match='bounded observation'):o.association_moments(1.1,motion_history=hist)


def test_course_bias_envelope_preserves_turn_uncertainty_without_changing_mean():
    settings=ObserverSettings(course_lateral_velocity_uncertainty_floor_mps=.009,
                              course_lateral_velocity_yaw_gain_m=.135)
    o=initialized(settings);x=np.array([.02,.003,.01]);p=np.eye(3)*1e-14
    straight=o._state(x,p,motion(speed_horizontal_mps=16.))
    after_turn=o._state(x,p,motion(speed_horizontal_mps=16.,recent_abs_yaw_rate_radps=.3))
    assert straight.course_heading_sigma_rad==pytest.approx(.009/16.)
    assert after_turn.course_heading_sigma_rad==pytest.approx((.009+.135*.3)/16.)
    assert straight.course_heading_world_right_rad==after_turn.course_heading_world_right_rad
    assert straight.road_offset_right_m==after_turn.road_offset_right_m
    with pytest.raises(ValueError):ObserverSettings(course_lateral_velocity_yaw_gain_m=-.01)
    with pytest.raises(ValueError):motion(recent_abs_yaw_rate_radps=-.01).validate()


def test_observer_prediction_retains_systematic_turn_bias_without_changing_mean():
    settings=ObserverSettings(lateral_accel_noise_mps2_per_sqrt_hz=.03,
                              gyro_noise_radps_per_sqrt_hz=.0008,
                              course_lateral_velocity_uncertainty_floor_mps=.009,
                              course_lateral_velocity_yaw_gain_m=.135)
    a,b=initialized(settings),initialized(settings)
    for o in [a,b]:o._p=np.eye(3)*1e-14
    history=motion(.05,speed_horizontal_mps=10.,recent_abs_yaw_rate_radps=.3)
    baseline=replace(history,recent_abs_yaw_rate_radps=0.)
    x=a.predict(.05,motion_history=(history,)).state
    y=b.predict(.05,motion_history=(baseline,)).state
    assert x.course_heading_sigma_rad>=.00495
    assert x.course_heading_sigma_rad>y.course_heading_sigma_rad
    assert x.road_offset_right_m==y.road_offset_right_m
    assert x.body_heading_world_right_rad==y.body_heading_world_right_rad
    assert x.course_heading_world_right_rad==y.course_heading_world_right_rad
