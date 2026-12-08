from dataclasses import replace
import json
import numpy as np
import pytest
from perception.junction_feedback import JunctionFeedback
from perception.lane_estimator import ImageNoise
from tests.test_junction_estimator import rig,add,pixels


def adapter(rig):
    inner=rig[3]
    a=JunctionFeedback(rig[1],'main',2,inner.joint_settings,inner.settings,ImageNoise(),localization_sigma_m=.001,delivery_horizon_s=.2,delivery_uncertainty_m=.0353)
    a.inner=inner;return a


def test_runtime_projection_keeps_measured_pose_covariance_and_original_image(rig):
    add(rig,0,850);assert rig[3].observe(pixels(rig,0,850,1),rig[2])
    a=adapter(rig);raw=a.inner.snapshot(0);out=a.snapshot(0)
    assert np.array_equal(out['covariance'],raw['covariance'])
    assert out['state']['road_offset_right_m']==raw['state'].road_offset_right_m
    assert out['state']['observation_frame_id']==1
    assert out['feedback_deadline_physics_s']==.2
    assert not out['road_membership_verified'] and not out['qualified_for_control']
    json.dumps(out,allow_nan=False)


def test_unobservable_standstill_course_is_explicit_and_still_subject_to_launch_envelope(rig):
    add(rig,0,850)
    for i in range(20):
        add(rig,i*.02,850)
        rig[3].observe(pixels(rig,i*.02,850,i+1),rig[2])
    a=adapter(rig);out=a.snapshot(.38)
    assert out['local_candidate_eligible'] and not out['state']['course_observable']
    assert a.launch_heading_bound(12)<.1
    assert a.launch_heading_bound(100)>.1


def test_failed_destination_image_preserves_active_filter_history_and_world_pose(rig):
    add(rig,0,850);assert rig[3].observe(pixels(rig,0,850,1),rig[2]);add(rig,.05,850)
    a=adapter(rig);before=a.inner.snapshot(.05)
    image=pixels(rig,.05,850,2);bad=replace(image,left_x_px=np.array([]),rows_px=np.array([]),right_x_px=np.array([]),right_rows_px=np.array([]))
    with pytest.raises(ValueError):a.prepare_destination('exit_1',bad,rig[2])
    after=a.inner.snapshot(.05)
    assert a.road_id=='main' and a.inner.last_seen_image==(0,1)
    assert np.array_equal(before['mean'],after['mean']) and np.array_equal(before['covariance'],after['covariance'])


def test_destination_activation_requires_a_new_capture_and_preserves_source_identity(rig):
    for i in range(20):
        add(rig,i*.02,850)
        assert rig[3].observe(pixels(rig,i*.02,850,i+1),rig[2])
    add(rig,.4,850)
    a=adapter(rig)
    # Standstill is permitted for a mathematical handoff control, but moving
    # release and native command qualification are separate external gates.
    dest=a.prepare_destination('exit_1',pixels(rig,.4,850,21),rig[2])
    snap=dest.snapshot(.4)
    assert a.road_id=='main' and dest.road_id=='exit'
    assert snap['state']['observation_frame_id']==21 and snap['observation_chart_road_id']=='exit'
    assert not snap['road_membership_verified']
    assert dest.spawn_lane==0 and a.spawn_lane==2
