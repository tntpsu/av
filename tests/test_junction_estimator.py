from pathlib import Path
from dataclasses import replace
import hashlib
import numpy as np
import pytest
import yaml
from av_stack.road_network import RoadNetwork
from av_stack.junction_surface import build_surface
from perception.junction_paint import VisiblePaintMap, predict_unique_rows
from perception.junction_estimator import JunctionLaneEstimator
from perception.junction_state import JointSettings, StationObservation
from perception.lane_inputs import LaneSensorSample
from perception.lane_state import ObserverSettings
from perception.lane_geometry import Calibration, LaneEvidence


@pytest.fixture
def rig():
    root=Path(__file__).parent/'fixtures';track=root/'o4_road_network_geometry.yml';spec=root/'o4_junction_mounted_surface_spec.yml'
    n=RoadNetwork.from_track(yaml.safe_load(track.read_text()));payload=build_surface(n,yaml.safe_load(spec.read_text()),include_boundaries=True)
    payload['source_file_sha256']=hashlib.sha256(track.read_bytes()).hexdigest();payload['specification_file_sha256']=hashlib.sha256(spec.read_bytes()).hexdigest()
    m=VisiblePaintMap(n,payload,expected_track_sha256=payload['source_file_sha256'],expected_specification_sha256=payload['specification_file_sha256'])
    c=Calibration(640,480,float(np.degrees(2*np.arctan(4/3*np.tan(np.deg2rad(84.93/2))))),84.93)
    settings=ObserverSettings(standstill_velocity_bound_mps=.05,position_uncertainty_floor_m=.031,body_uncertainty_floor_rad=.0045,
                             gyro_noise_radps_per_sqrt_hz=.0008,lateral_accel_noise_mps2_per_sqrt_hz=.03)
    estimator=JunctionLaneEstimator(m,'main',2,JointSettings(.01,.001,'native_bound'),settings)
    return n,m,c,estimator


def add(rig,t,station,speed=0.,yaw_rate=0.,fid=None):
    frame=int(round(100*t)) if fid is None else fid
    sensor=LaneSensorSample(t,speed,yaw_rate,0.,(0,1,0),station,'main',frame,t,.02)
    loc=StationObservation(t,frame,'main',station,.001,'assisted_gnss_map_station','native_bound')
    return rig[3].add_sensor(sensor,loc)


def pixels(rig,t,station,fid,*,left='main/b2',right='exit/b1',offset=3.6):
    n,m,c,_=rig;rows=np.arange(280.,360.,4);heading=n.curves['main'].frame(station).heading_right_rad;sides=[]
    for bid in (left,right):
        paths=m.project_paths(bid,'main',station,c,[0,1,0],offset_right_m=offset,body_heading_world_right_rad=heading)
        x=predict_unique_rows(paths,rows);ok=np.isfinite(x);sides.append((rows[ok],x[ok]))
    return LaneEvidence(sides[0][0],sides[0][1],sides[1][1],t,fid,right_rows_px=sides[1][0])


def test_causal_future_sensor_cannot_change_earlier_snapshot(rig):
    add(rig,0.,850.)
    assert rig[3].observe(pixels(rig,0.,850.,1),rig[2])
    add(rig,.05,850.)
    before=rig[3].snapshot(.05)
    add(rig,.10,850.,speed=12.,yaw_rate=.5)
    after=rig[3].snapshot(.05)
    assert np.array_equal(before['mean'],after['mean'])
    assert np.array_equal(before['covariance'],after['covariance'])
    assert after['observation_time_s']==0 and after['observation_frame_id']==1


def test_continuous_images_retain_pose_through_identity_overlap(rig):
    add(rig,0.,810.)
    e=pixels(rig,0.,810.,1,right='main/b3')
    assert rig[3].observe(e,rig[2]),rig[3].last_reason
    snap=rig[3].snapshot(0)
    assert snap['pose_available'] and not snap['paint_identity_unique']
    assert len(snap['paint_hypotheses'])>=2 and not snap['road_membership_verified']
    assert all(abs(h['jacobian'][0,0])<1e-5 for h in snap['paint_hypotheses'])


def test_after_transfer_native_source_anchor_stays_causal_without_spawn_reset(rig):
    add(rig,0.,850.)
    assert rig[3].observe(pixels(rig,0.,850.,1),rig[2])
    before=rig[3].snapshot(0)
    rig[3].reframe('exit_1',0.,source_window=(780.,950.),destination_window=(0.,250.))
    after=rig[3].snapshot(0)
    assert after['road_id']=='exit' and after['observation_frame_id']==before['observation_frame_id']
    add(rig,.05,850.)
    assert rig[3].observe(pixels(rig,.05,850.,2),rig[2]),rig[3].last_reason
    result=rig[3].snapshot(.05)
    a=rig[0].curves['exit'].world_point(*result['mean'][:2]);b=rig[0].curves['main'].world_point(850.,3.6)
    assert np.linalg.norm(a-b)<.003 and not result['qualified_for_control']


def test_expiration_and_reacquisition_do_not_reuse_spawn_prior(rig):
    add(rig,0.,850.)
    assert rig[3].observe(pixels(rig,0.,850.,1,offset=3.64),rig[2])
    for t in [.05,.10,.15,.20,.25]:add(rig,t,850.)
    result=rig[3].snapshot(.25)
    assert not result['pose_available']
    assert rig[3].observer.last_image.frame_id==1
    assert rig[3].observe(pixels(rig,.25,850.,2,offset=3.64),rig[2])
    assert rig[3].snapshot(.25)['mean'][1]>3.62


def test_moving_first_sample_cannot_create_perfect_spawn_initialization(rig):
    add(rig,0.,850.,speed=12.)
    assert not rig[3].observe(pixels(rig,0.,850.,1),rig[2])
    assert rig[3].observer is None and 'stationary spawn' in rig[3].last_reason


def test_duplicate_inputs_are_idempotent_and_missing_inputs_are_unavailable(rig):
    assert not rig[3].snapshot(0)['pose_available']
    assert add(rig,0.,850.) and not add(rig,0.,850.,yaw_rate=10.)
    e=pixels(rig,0.,850.,1)
    assert rig[3].observe(e,rig[2]);before=rig[3].observer.p.copy()
    assert not rig[3].observe(e,rig[2])
    assert np.array_equal(before,rig[3].observer.p)
    with pytest.raises(ValueError):add(rig,-1.,850.)


def test_missing_gnss_cannot_be_fabricated_from_a_stale_sensor_station(rig):
    s=LaneSensorSample(0.,0.,0.,0.,(0,1,0),850.,'main',0,0.,.02)
    rig[3].add_sensor(s)
    assert not rig[3].observe(pixels(rig,0.,850.,1),rig[2])
    assert rig[3].observer is None and 'No measured localization' in rig[3].last_reason


def test_localization_dropout_preserves_age_and_never_reinitializes_spawn(rig):
    add(rig,0.,850.)
    assert rig[3].observe(pixels(rig,0.,850.,1,offset=3.63),rig[2])
    for i,t in enumerate([.05,.10,.15,.20,.25],2):
        s=LaneSensorSample(t,0.,0.,0.,(0,1,0),999.,'main',i,t,.02)
        rig[3].add_sensor(s)
        assert rig[3].observe(pixels(rig,t,850.,i,offset=3.63),rig[2])
    result=rig[3].snapshot(.25)
    assert result['pose_available'] and result['localization_age_s']==.25
    assert result['reason']=='localization_age_exceeded' and not result['local_candidate_eligible']
    assert abs(result['mean'][0]-850)<.001 and result['mean'][1]>3.62


@pytest.mark.parametrize('identity',[True,42.5])
def test_selected_image_identity_cannot_be_coerced(rig,identity):
    e=replace(pixels(rig,0.,850.,1),frame_id=identity)
    with pytest.raises(ValueError,match='integer'):rig[3].observe(e,rig[2])


def test_first_gnss_measurement_is_not_conditioned_twice(rig):
    add(rig,0.,850.)
    observer,_=rig[3]._at(0.)
    assert observer.p[0,0]==pytest.approx(.001**2,abs=1e-14)


def test_reused_prediction_is_detached_from_callers_and_image_updates(rig):
    add(rig,0.,850.)
    assert rig[3].observe(pixels(rig,0.,850.,1),rig[2])
    add(rig,.05,850.)
    before=rig[3].snapshot(.05)
    candidate,_=rig[3]._at(.05)
    candidate.mean[:]=99.;candidate.p[:]=0.
    after=rig[3].snapshot(.05)
    assert np.array_equal(before['mean'],after['mean'])
    assert np.array_equal(before['covariance'],after['covariance'])
    assert rig[3].observe(pixels(rig,.05,850.,2,offset=3.64),rig[2])
    updated=rig[3].snapshot(.05)
    assert updated['observation_frame_id']==2
    assert updated['mean'][1]>before['mean'][1]


def test_native_speed_step_uses_only_current_measured_speed_and_keeps_station_updates(rig):
    # Native semi-implicit position uses the speed at the completed step. The
    # abrupt measured endpoint is the actual failed limit-clamp geometry.
    station = 850.
    add(rig, 0., station)
    estimator = rig[3]
    assert estimator.observe(pixels(rig, 0., station, 1), rig[2])
    for i, speed in enumerate([7.715101718902588]*8 + [6.812344074249268]*8, 1):
        station += speed*.02
        add(rig, i*.02, station, speed=speed, fid=i+1)
        observer, _ = estimator._at(i*.02)
        assert observer.last_station_accepted
        assert observer.last_station.time_s == pytest.approx(i*.02)
        assert observer.mean[0] == pytest.approx(station, abs=.001)
        # Accept this existing image state for the next ordinary prediction.
        estimator.observer = observer
    earlier = estimator._at(.32)[0].snapshot()
    add(rig, .34, station+10., speed=13., fid=30)
    after = estimator._at(.32)[0].snapshot()
    assert np.array_equal(earlier['mean'], after['mean'])
    assert np.array_equal(earlier['covariance'], after['covariance'])
