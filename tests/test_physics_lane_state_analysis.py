"""Native physics timing, causal sensor selection and grader separation."""
import sys
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_capture_context import native_fixture, analysis as capture_analysis
from test_lane_geometry import CASES
from perception.capture_context import SensorAnchor, StationMap, align_capture
from perception.lane_geometry import fit_lane
prepare_capture_inputs = capture_analysis.prepare_capture_inputs
spec=importlib.util.spec_from_file_location('physics_lane_state_analysis', Path(__file__).resolve().parents[1]/'tools/analyze/analyze_physics_lane_state.py')
analysis=importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)
physics_sensor_anchor, map_motion, grade_states = analysis.physics_sensor_anchor, analysis.map_motion, analysis.grade_states


def sensor_clock():
    return dict(supported=True, timestamps=np.array([9.,10.,11.]),observed_valid=np.ones(3,dtype=bool))


def test_physics_anchor_uses_only_causal_rows_available_at_processing_time():
    recording,_,_,_=native_fixture(CASES[0]); clock=sensor_clock()
    assert physics_sensor_anchor(recording,1,9.05,clock).row==0
    clock['timestamps']=np.array([9.,9.01,9.02])
    assert physics_sensor_anchor(recording,0,9.05,clock).row==0
    clock['observed_valid'][0]=False
    with pytest.raises(ValueError,match='No causal'):physics_sensor_anchor(recording,0,9.05,clock)
    with pytest.raises(ValueError,match='unavailable'):physics_sensor_anchor(recording,0,9.05,dict(clock,supported=False))


@pytest.mark.parametrize('case',CASES)
def test_direct_physics_geometry_forbidden_truth_poison_and_image_positive_control(case):
    recording,road,profile,clock=native_fixture(case); clock['clock']='direct_unity_physics'
    anchor=physics_sensor_anchor(recording,1,9.05,sensor_clock())
    prepared,context=prepare_capture_inputs(recording,1,road,profile,clock,sensor_anchor=anchor,pose_phase_uncertainty_s=0.)
    baseline=fit_lane(*prepared)
    assert context.capture_time_s==9.05 and context.sensor_time_s==9.
    assert context.pose_phase_uncertainty_s==0. and not context.qualified_for_control
    forbidden=['vehicle/position','vehicle/road_frame_lateral_offset','vehicle/heading_delta_deg',
               'vehicle/course_delta_deg','vehicle/body_slip_deg','vehicle/velocity',
               'vehicle/ground_truth_lookahead_distance','ground_truth/selected_lane_cross_track_road_frame_at_car']
    for field in forbidden:recording[field]=np.full((3,3),1e6)
    poisoned,new_context=prepare_capture_inputs(recording,1,road,profile,clock,sensor_anchor=anchor,pose_phase_uncertainty_s=0.)
    assert fit_lane(*poisoned)==baseline and new_context==context
    assert not set(recording.reads).intersection(forbidden)
    shifted,_,_,_=native_fixture((*case[:-1],case[-1]+.2))
    for side in ('left','right'):recording['perception/fit_points_'+side]=shifted['perception/fit_points_'+side]
    changed,_=prepare_capture_inputs(recording,1,road,profile,clock,sensor_anchor=anchor,pose_phase_uncertainty_s=0.)
    assert fit_lane(*changed)['offset_right_m']-baseline['offset_right_m']==pytest.approx(.2,abs=.003)


def test_render_clock_cannot_claim_zero_physics_phase_uncertainty():
    recording,road,profile,clock=native_fixture(CASES[0])
    with pytest.raises(ValueError,match='direct physics'):
        prepare_capture_inputs(recording,1,road,profile,clock,sensor_anchor=SensorAnchor(9.,0.,0.,(0.,1.,0.),0,0),pose_phase_uncertainty_s=0.)


def test_motion_uses_declared_plan_view_station_and_horizontal_speed_on_grade():
    profile=StationMap([[0.,0.,0.],[0.,3.,4.],[0.,6.,8.]],[0.,5.,10.])
    context=align_capture(SensorAnchor(9.,2.,5.,(0.,1.,0.),0,0),9.1,profile)
    motion=map_motion({'vehicle/speed':[5.],'vehicle/angular_velocity':np.array([[0.,.1,0.]]),
                      'vehicle/wheel_steer_angle_actual':[2.]},context,profile,'grade')
    motion.validate()
    assert motion.speed_horizontal_mps==pytest.approx(4.) and motion.time_s==9.1
    assert motion.map_curvature_left_per_m==0. and motion.yaw_rate_right_radps==.1
    assert motion.wheel_angle_left_rad==pytest.approx(np.deg2rad(2.))


def test_exact_physics_edge_is_graded_without_flooring_and_sparse_brackets_are_labeled():
    times=np.array([9.,9.02,9.04]);profile=StationMap([[0.,0.,0.],[0.,0.,100.]],[0.,100.])
    recording={'vehicle/position':np.array([[0.,0.,0.],[.02,0.,1.],[.04,0.,2.]]),
               'vehicle/rotation':np.tile([0.,0.,0.,1.],(3,1)), 'vehicle/body_slip_deg':np.zeros(3),
               'vehicle/speed':np.full(3,5.), 'control/lane_change_state':np.array(['keep']*3)}
    rows=[dict(grader_map_station_plan_m=0.,state=dict(time_s=t,road_offset_right_m=d,
               body_heading_world_right_rad=0.,course_heading_world_right_rad=0.)) for t,d in [(9.02,.02),(9.01,.01),(9.06,.06)]]
    grade_states(rows,recording,dict(observed_valid=np.ones(3,dtype=bool),timestamps=times),profile)
    assert rows[0]['grade_status']=='exact_recorded_physics_pose_development' and rows[0]['position_error_m']==0.
    assert rows[1]['grade_status']=='interpolated_direct_physics_pose_development' and abs(rows[1]['position_error_m'])<1e-10
    assert rows[1]['grader_bracket_s']==[9.,9.02]
    assert rows[2]['grade_status']=='outside_supported_truth_bracket' and 'position_error_m' not in rows[2]
