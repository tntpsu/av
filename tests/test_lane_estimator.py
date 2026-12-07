from dataclasses import replace
import numpy as np
import pytest
from perception.lane_association import LaneMap
from perception.lane_estimator import CameraLaneEstimator
from perception.lane_inputs import LaneSensorSample
from perception.lane_state import ObserverSettings
from tests.test_lane_association import road, evidence, CAL


def sensor(t, **kw):
    return replace(LaneSensorSample(t,0.,0.,0.,(0.,1.,0.),20.,'road',int(t*100),t,.02),**kw)


def estimator():
    return CameraLaneEstimator(LaneMap(road()),'road',1,ObserverSettings(
        position_uncertainty_floor_m=.02,body_uncertainty_floor_rad=.002,
        course_uncertainty_floor_rad=.002,uncertainty_model='synthetic_test_only'))


def test_starts_from_observed_image_and_configured_spawn_without_truth():
    e=estimator();e.add_sensor(sensor(10.))
    assert e.snapshot()['state'] is None
    assert e.observe(evidence(.03,.01,time=10.),CAL)
    s=e.snapshot()
    assert s['state']['road_offset_right_m']==pytest.approx(.03,abs=.003)
    assert s['state']['body_heading_world_right_rad']==pytest.approx(.01,abs=.0005)
    assert s['local_candidate_eligible']
    assert not s['qualified_for_control']
    assert s['observed_boundary_ids']==dict(left=1,right=2)
    assert s['physical_lane_index']==1


def test_delayed_image_can_follow_newer_nonmutating_command_prediction():
    e=estimator();e.add_sensor(sensor(10.));e.observe(evidence(0.,0.,time=10.),CAL)
    e.add_sensor(sensor(10.04));e.add_sensor(sensor(10.08))
    assert e.snapshot()['state']['time_s']==10.08
    assert e.observe(evidence(0.,0.,time=10.04,fid=2),CAL)
    s=e.snapshot();assert s['state']['observation_time_s']==10.04
    assert s['state']['time_s']==10.08
    assert s['state']['measurement_age_s']==pytest.approx(.04)


def test_repeated_epoch_is_not_a_fresh_image_or_sensor():
    e=estimator();e.add_sensor(sensor(10.));e.observe(evidence(0.,0.,time=10.),CAL)
    assert not e.add_sensor(sensor(10.,yaw_rate_right_radps=9.))
    assert not e.observe(evidence(0.,0.,time=10.,fid=2),CAL)
    assert e.snapshot()['state']['observation_frame_id']==1
    assert e.sensors[-1].yaw_rate_right_radps==0.


def test_missing_paint_does_not_refresh_age_or_use_spawn_as_new_pose():
    e=estimator();e.add_sensor(sensor(10.));e.observe(evidence(.1,0.,time=10.),CAL)
    e.add_sensor(sensor(10.1))
    empty=replace(evidence(0.,0.,time=10.1,fid=2),rows_px=np.array([]),left_x_px=np.array([]),right_x_px=np.array([]),right_rows_px=np.array([]))
    assert not e.observe(empty,CAL)
    s=e.snapshot();assert s['state']['measurement_age_s']==pytest.approx(.1)
    e.add_sensor(sensor(10.22))
    assert e.snapshot()['state'] is None
    assert e.observe(evidence(.1,0.,time=10.22,fid=3),CAL)
    assert e.snapshot()['local_candidate_eligible']
    assert e.snapshot()['state']['road_offset_right_m']==pytest.approx(.1,abs=.003)
    assert e.snapshot()['state']['observation_time_s']==10.22


def test_one_edge_remains_observed_and_other_side_inferred():
    e=estimator();e.add_sensor(sensor(10.))
    assert e.observe(evidence(0.,0.,pair=(1,None),time=10.),CAL)
    s=e.snapshot();assert s['observed_boundary_ids']==dict(left=1,right=None)
    assert s['inferred_boundary_sides']==['right']


def test_future_sensor_is_not_used_to_fit_older_image():
    e=estimator();e.add_sensor(sensor(10.1))
    assert not e.observe(evidence(0.,0.,time=10.),CAL)
    assert e.last_image_reason=='No causal own-sensor/map anchor'
    assert e.snapshot()['state'] is None


def test_road_change_and_time_reversal_require_explicit_reset():
    e=estimator();e.add_sensor(sensor(10.))
    with pytest.raises(ValueError,match='Road change'):e.add_sensor(sensor(10.1,road_id='other'))
    with pytest.raises(ValueError,match='Out-of-order'):e.add_sensor(sensor(9.))
    e.observe(evidence(0.,0.,time=10.),CAL)
    with pytest.raises(ValueError,match='Out-of-order'):e.observe(evidence(0.,0.,time=9.,fid=2),CAL)
    e.reset('teleport');assert not e.sensors and e.snapshot()['state'] is None


@pytest.mark.parametrize('destination', [0.,2.0])
def test_continuous_road_identity_survives_pass_or_abort_and_return(destination):
    lane_map=LaneMap(road())
    e=CameraLaneEstimator(lane_map,'road',2,ObserverSettings(lateral_accel_noise_mps2_per_sqrt_hz=.14,
          gyro_noise_radps_per_sqrt_hz=.001,position_uncertainty_floor_m=.02,
          body_uncertainty_floor_rad=.0045,course_uncertainty_floor_rad=.0045))
    ids=[];prior_yaw=0.;accepted=0
    for i,t in enumerate(np.arange(0.,12.01,.05)):
        start,end=(3.6,destination) if t<6 else (destination,3.6)
        f=np.clip((t if t<6 else t-6)/5,0,1)
        d=start+(end-start)*(10*f**3-15*f**4+6*f**5)
        derivative=(end-start)*(30*f**2-60*f**3+30*f**4)/5 if f<1 else 0.
        yaw=np.arctan2(derivative,10.)
        gyro=(yaw-prior_yaw)/.05 if i else 0.;prior_yaw=yaw
        station=20+10*t;epoch=10+t
        e.add_sensor(sensor(epoch,speed_3d_mps=10.,yaw_rate_right_radps=gyro,
                 wheel_angle_left_rad=-gyro*3.6/10,station_plan_m=station))
        # The visible pair follows the camera's forward footprint, independently
        # of the body lane; this switches before the center crosses a divider.
        lane=lane_map.containing_lane(d+np.tan(yaw)*15)
        accepted+=e.observe(evidence(d,yaw,pair=(lane,lane+1),time=epoch,fid=i,station=station),CAL)
        snap=e.snapshot();assert snap['state'] is not None,(i,snap)
        assert snap['state']['association_id']=='road-frame:road'
        assert abs(snap['state']['road_offset_right_m']-d)<.12
        ids.append(snap['observed_boundary_ids'])
    assert accepted>=len(ids)*.99
    assert any(x!=ids[0] for x in ids) and ids[-1]==ids[0]
    assert snap['physical_lane_index']==2


@pytest.mark.parametrize('gap,reason',[(.4,'continuous causal'),(1.2,'bounded observation')])
def test_reacquisition_rejects_missing_motion_or_unbounded_image_gap(gap,reason):
    e=estimator();e.add_sensor(sensor(10.));e.observe(evidence(.1,0.,time=10.),CAL)
    if gap>1:
        for t in np.arange(10.1,10+gap,.1):e.add_sensor(sensor(float(t)))
    e.add_sensor(sensor(10+gap))
    assert not e.observe(evidence(.1,0.,time=10+gap,fid=2),CAL)
    assert reason in e.last_image_reason
    assert e.snapshot()['state'] is None


def test_recent_gyro_envelope_is_causal_survives_reversal_and_expires():
    e=estimator()
    for t,r in [(9.9,.3),(10.,0.),(10.1,-.1),(10.2,99.)]:
        e.add_sensor(sensor(t,yaw_rate_right_radps=r,speed_3d_mps=10.))
    assert e._at(10.1)[0].recent_abs_yaw_rate_radps==.3
    assert e._at(10.)[0].recent_abs_yaw_rate_radps==.3
    for t in np.arange(10.3,12.01,.1):e.add_sensor(sensor(float(t),speed_3d_mps=10.))
    assert e._at(12.)[0].recent_abs_yaw_rate_radps==0.


def test_command_prediction_keeps_the_recent_turn_uncertainty_through_motion_copy():
    e=CameraLaneEstimator(LaneMap(road()),'road',1,ObserverSettings(
        lateral_accel_noise_mps2_per_sqrt_hz=.03,gyro_noise_radps_per_sqrt_hz=.0008,
        course_lateral_velocity_uncertainty_floor_mps=.009,course_lateral_velocity_yaw_gain_m=.135))
    e.add_sensor(sensor(9.9,speed_3d_mps=10.,yaw_rate_right_radps=.3))
    e.add_sensor(sensor(10.,speed_3d_mps=10.))
    assert e.observe(evidence(0.,0.,time=10.),CAL)
    e.observer._p=np.eye(3)*1e-14 # Well-determined image posterior: isolate the systematic allowance.
    e.add_sensor(sensor(10.04,speed_3d_mps=10.))
    result=e.snapshot(10.04)
    assert result['state']['course_heading_sigma_rad'] >= (.009+.135*.3)/10.-1e-12
    assert result['state']['measurement_age_s']==pytest.approx(.04)
    assert e.observer._motion.time_s==10. # Prediction must remain nonmutating.
