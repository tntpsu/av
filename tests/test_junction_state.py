from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import yaml
from av_stack.road_network import RoadNetwork
from perception.junction_state import JointLaneStateObserver, JointSettings, StationObservation, chart_transform, derivative
from perception.lane_state import MotionSample, ObserverSettings


@pytest.fixture
def observer():
    n = RoadNetwork.from_track(yaml.safe_load((Path(__file__).parent/'fixtures/o4_road_network_geometry.yml').read_text()))
    frame = n.curves['main'].frame(850)
    motion = MotionSample(1., 12., 0., 0., frame.heading_right_rad, 0., 'main')
    settings = ObserverSettings(position_uncertainty_floor_m=.031, body_uncertainty_floor_rad=.0045,
                                course_lateral_velocity_uncertainty_floor_mps=.009,
                                gyro_noise_radps_per_sqrt_hz=.0008, lateral_accel_noise_mps2_per_sqrt_hz=.03)
    return JointLaneStateObserver(n, 'main', [850., 3.6, frame.heading_right_rad, 0.],
         np.diag([.01, .001, .00001, .0001]), motion, JointSettings(.01, .001, 'test_native_bounds'), settings)


def image(observer, offset=None, yaw=None, ids=None, jacobian=None):
    return dict(measurement=[observer.mean[1] if offset is None else offset, observer.mean[2] if yaw is None else yaw],
                jacobian=np.array([[0., 1., 0., 0.], [0., 0., 1., 0.]]) if jacobian is None else jacobian,
                covariance=np.diag([.05**2, .01**2]), observed_boundary_ids=ids or {'left':'main/b2','right':'exit/b1'})


def test_straight_flow_matches_independent_cartesian_motion(observer):
    observer.mean[2] += .02
    origin = observer.network.curves['main'].world_point(observer.mean[0], observer.mean[1])
    direction = np.array([np.sin(observer.mean[2]), 0., np.cos(observer.mean[2])])
    observer.advance(replace(observer.motion, time_s=1.1))
    point = observer.network.curves['main'].world_point(observer.mean[0], observer.mean[1])
    assert np.allclose(point, origin + 12 * .1 * direction, atol=1e-8)
    assert np.linalg.eigvalsh(observer.p).min() >= 0


def test_curved_chart_flow_matches_world_straight_motion_and_creates_cross_terms(observer):
    observer.road_id='exit'; observer.mean[:2]=[80., .1]
    observer.mean[2]=observer.network.curves['exit'].frame(80).heading_right_rad+.03
    observer.motion=observer._map_motion(observer.motion,observer.mean)
    observer.floor_road_id='exit'
    origin=observer.network.curves['exit'].world_point(*observer.mean[:2])
    direction=np.array([np.sin(observer.mean[2]),0,np.cos(observer.mean[2])])
    observer.advance(replace(observer.motion,time_s=1.1))
    assert np.allclose(observer.network.curves['exit'].world_point(*observer.mean[:2]),origin+1.2*direction,atol=1e-7)
    assert abs(observer.p[0,1])>1e-9


def test_straight_image_does_not_invent_station_information(observer):
    station_before=observer.p[0,0]
    assert observer.observe_images(1.,42,[image(observer)],identity_unique=True)
    assert observer.p[0,0]==pytest.approx(station_before,abs=1e-15)
    assert observer.snapshot()['paint_identity_unique']
    assert not observer.snapshot()['road_membership_verified']


def test_station_sensitive_image_conditions_full_joint_cross_terms(observer):
    h=np.array([[.2,1,0,0],[.01,0,1,0]])
    assert observer.observe_images(1.,42,[image(observer,offset=3.62,jacobian=h)],identity_unique=True)
    assert observer.p[0,0]<.01 and abs(observer.p[0,1])>0
    assert np.linalg.eigvalsh(observer.p).min()>0


def test_unresolved_pose_union_preserves_all_ids_and_dominates_each_covariance(observer):
    hypotheses=[image(observer,offset=3.59),image(observer,offset=3.61,ids={'left':'main/b2','right':'main/b3'})]
    singles=[]
    for h in hypotheses:
        c=deepcopy(observer);c.observe_images(1.,42,[h],identity_unique=True);singles.append(c)
    assert observer.observe_images(1.,42,hypotheses,identity_unique=False)
    result=observer.snapshot();assert result['pose_available'] and not result['paint_identity_unique']
    assert len(result['paint_hypotheses'])==2
    for c in singles:
        delta=c.mean-observer.mean
        assert np.linalg.eigvalsh(observer.p-c.p-np.outer(delta,delta)).min()>-1e-12


def test_duplicate_image_and_sensor_cannot_reduce_uncertainty(observer):
    observer.observe_images(1.,42,[image(observer)],identity_unique=True);before=observer.snapshot()
    assert not observer.observe_images(1.,42,[image(observer,offset=3.62)],identity_unique=True)
    assert not observer.advance(replace(observer.motion,yaw_rate_right_radps=.5))
    assert np.array_equal(observer.p,before['statistical_covariance'])
    assert observer.motion.yaw_rate_right_radps==0


def test_chart_transfer_preserves_world_pose_full_covariance_clock_and_identity(observer):
    observer.observe_images(1.,42,[image(observer),image(observer,ids={'left':'main/b2','right':'main/b3'})],identity_unique=False)
    before=observer.snapshot();world=observer.network.curves['main'].world_point(*observer.mean[:2]);old=observer.mean.copy()
    numerical=derivative(lambda x:chart_transform(observer.network,'main','exit',x,(0.,250))[0],old)
    j=observer.reframe('exit_1',source_window=(780.,950.),destination_window=(0.,250.))
    after=observer.snapshot()
    assert np.allclose(j,numerical,atol=2e-7)
    assert np.allclose(observer.network.curves['exit'].world_point(*observer.mean[:2]),world,atol=1e-8)
    assert np.allclose(after['covariance'],j@before['covariance']@j.T,atol=1e-9)
    assert abs(after['covariance'][0,1])>0
    assert after['observation_time_s']==1 and after['observation_frame_id']==42
    assert not after['paint_identity_unique'] and len(after['paint_hypotheses'])==2


def test_localization_after_transfer_uses_source_station_without_true_lateral_pose(observer):
    observer.observe_images(1.,42,[image(observer)],identity_unique=True)
    observer.reframe('exit_1',source_window=(780.,950.),destination_window=(0.,250.))
    p=observer.p.copy()
    s=StationObservation(1.,7,'main',850.001,.001,'assisted_gnss_map_station','native_continuous')
    assert observer.observe_station(s)
    assert not np.array_equal(p,observer.p)
    assert abs(observer.p[0,1])>0


def test_expired_image_cannot_be_reframed_into_freshness_and_failure_is_transactional(observer):
    observer.observe_images(1.,42,[image(observer)],identity_unique=True)
    for t in [1.1,1.2,1.3]:observer.advance(replace(observer.motion,time_s=t))
    before=observer.mean.copy()
    assert not observer.snapshot()['pose_available']
    with pytest.raises(ValueError):observer.reframe('exit_1',source_window=(780.,950.),destination_window=(0.,250.))
    assert observer.road_id=='main' and np.array_equal(observer.mean,before)


def test_sensor_gap_is_not_reinitialized_to_spawn(observer):
    before=observer.mean.copy()
    with pytest.raises(ValueError,match='gap'):observer.advance(replace(observer.motion,time_s=2.))
    assert np.array_equal(observer.mean,before)


@pytest.mark.parametrize('changes',[dict(sigma_m=0),dict(time_s=-1),dict(source='raw_truth_lateral'),dict(frame_id=True)])
def test_station_requires_explicit_valid_source_clock_and_uncertainty(changes):
    observation=StationObservation(1.,7,'main',850.,.001,'assisted_gnss_map_station','native_continuous')
    with pytest.raises(ValueError):replace(observation,**changes).validate()


def test_identical_geometry_hypotheses_do_not_double_count_same_image_covariance(observer):
    unique=deepcopy(observer)
    unique.observe_images(1.,42,[image(observer)],identity_unique=True)
    duplicate=image(observer,ids={'left':'main/b2','right':'main/b3'})
    observer.observe_images(1.,42,[image(observer),duplicate],identity_unique=False)
    assert np.allclose(observer.p,unique.p,atol=1e-14)
    assert len(observer.paint_hypotheses)==2 and not observer.image_identity_unique


def test_persistent_floors_match_existing_max_contract_in_physical_source_basis(observer):
    p=observer.effective_covariance()
    assert p[1,1]==pytest.approx(max(observer.p[1,1],.031**2),abs=1e-14)
    assert p[2,2]==pytest.approx(max(observer.p[2,2],.0045**2),abs=1e-14)


def test_return_to_mainline_is_coordinate_only_and_does_not_renew_image(observer):
    observer.observe_images(1.,42,[image(observer)],identity_unique=True)
    before=observer.snapshot()
    observer.reframe('exit_1',source_window=(780.,950.),destination_window=(0.,250.))
    observer.reframe('exit_1',source_window=(0.,250.),destination_window=(780.,950.),reverse=True)
    after=observer.snapshot()
    assert np.allclose(before['mean'],after['mean'],atol=1e-8)
    assert np.allclose(before['covariance'],after['covariance'],atol=1e-9)
    assert after['observation_time_s']==before['observation_time_s']
    assert not after['road_membership_verified']


def test_two_physics_epochs_in_one_render_frame_are_distinct_localization_samples(observer):
    a=StationObservation(1.,7,'main',850.,.001,'assisted_gnss_map_station','native_bound')
    assert observer.observe_station(a)
    observer.advance(replace(observer.motion,time_s=1.02))
    b=replace(a,time_s=1.02,station_m=850.24)
    assert observer.observe_station(b)
    assert not observer.observe_station(b)


def test_bounded_localization_errors_remain_inside_reported_station_uncertainty(observer):
    for i in range(12):
        if i:observer.advance(replace(observer.motion,time_s=1+i*.02))
        true_station=850+12*i*.02
        s=StationObservation(observer.motion.time_s,i,'main',true_station+(-1)**i*.0009,.001,'assisted_gnss_map_station','native_bound')
        assert observer.observe_station(s)
        assert abs(observer.mean[0]-true_station)<3*np.sqrt(observer.effective_covariance()[0,0])


def test_singular_image_covariance_is_rejected_before_conditioning(observer):
    h=image(observer);h['covariance']=np.zeros((2,2));before=observer.mean.copy()
    with pytest.raises(ValueError,match='positive definite'):observer.observe_images(1.,42,[h],identity_unique=True)
    assert np.array_equal(before,observer.mean)


def test_rejected_localization_cannot_refresh_the_last_accepted_source_epoch(observer):
    first=StationObservation(1.,7,'main',850.,.001,'assisted_gnss_map_station','native_bound')
    assert observer.observe_station(first)
    observer.advance(replace(observer.motion,time_s=1.02))
    bad=replace(first,time_s=1.02,frame_id=8,station_m=860.)
    assert not observer.observe_station(bad)
    assert observer.last_station.time_s==first.time_s


class TestMeasuredNativeSpeedStep:
    @staticmethod
    def narrow(observer):
        observer.p[0, :] = observer.p[:, 0] = 0.
        observer.p[0, 0] = 1e-6
        observer.motion = replace(observer.motion, speed_horizontal_mps=7.715101718902588)
        return observer

    def test_recorded_speed_cap_endpoint_does_not_invent_station_innovation(self, observer):
        self.narrow(observer)
        dt = .01999999291384
        sample = replace(observer.motion, time_s=observer.motion.time_s + dt,
                         speed_horizontal_mps=6.812344074249268)
        expected = observer.mean[0] + sample.speed_horizontal_mps * dt
        assert observer.advance(sample, measured_speed_step_s=.019999992102384567)
        assert observer.mean[0] == pytest.approx(expected, abs=1e-10)
        station = StationObservation(sample.time_s, 7, 'main', expected, .001,
                                     'assisted_gnss_map_station', 'test_native_bounds')
        assert observer.observe_station(station)
        assert observer.last_station_innovation_squared == pytest.approx(0., abs=1e-10)
        assert np.linalg.eigvalsh(observer.p).min() >= 0

    @pytest.mark.parametrize('speed', [6.5, 9., 12.])
    def test_ordinary_prediction_keeps_held_speed_without_measured_endpoint(self, observer, speed):
        previous = observer.motion.speed_horizontal_mps
        start = observer.mean[0]
        observer.advance(replace(observer.motion, time_s=1.02, speed_horizontal_mps=speed))
        assert observer.mean[0] == pytest.approx(start + previous*.02)

    @pytest.mark.parametrize('step', [.01, .04])
    def test_nonmatching_native_interval_keeps_original_gap_model(self, observer, step):
        start = observer.mean[0]
        observer.advance(replace(observer.motion, time_s=1.02, speed_horizontal_mps=6.5),
                         measured_speed_step_s=step)
        assert observer.mean[0] == pytest.approx(start + 12.*.02)

    @pytest.mark.parametrize('step', [0., -1., True, float('nan'), float('inf'), 1.01])
    def test_invalid_native_step_cannot_select_endpoint_propagation(self, observer, step):
        with pytest.raises(ValueError, match='native physics step'):
            observer.advance(replace(observer.motion, time_s=1.02), measured_speed_step_s=step)

    def test_measured_endpoint_does_not_waive_source_gap_limit(self, observer):
        with pytest.raises(ValueError, match='gap'):
            observer.advance(replace(observer.motion, time_s=1.3), measured_speed_step_s=.02)


@pytest.mark.parametrize('speed', [.4999919533729553, np.nextafter(.5, 0.), .5, .500005])
def test_speed_noise_linearization_stays_in_measured_motion_regime(observer, speed):
    """At creep the observed 0.5 m/s mode switch is not a noise derivative."""
    observer.mean[3] = -.0486
    observer.motion = replace(observer.motion, speed_horizontal_mps=speed,
                              wheel_angle_left_rad=-.00079, yaw_rate_right_radps=.00086)
    nearby = deepcopy(observer)
    nearby.motion = replace(nearby.motion, speed_horizontal_mps=.49998 if speed < .5 else .50002)
    for model in (observer, nearby):
        model.advance(replace(model.motion, time_s=1.02))
    # Compare to an ordinary centered difference just inside the same regime.
    assert np.allclose(observer.p, nearby.p, rtol=2e-3, atol=1e-8)
    assert np.linalg.eigvalsh(observer.p).min() >= 0.
    assert observer.effective_covariance()[1, 1] >= .031**2
    if speed < .5:
        # In creep, yaw and longitudinal speed cannot inject lateral velocity noise.
        assert observer.p[3, 3] == pytest.approx(.0001 + .02 * .03**2)
        assert observer.p[0, 0] > .01
