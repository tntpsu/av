import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.lane_geometry import Calibration, LaneEvidence, MapContext, body_rotation, fit_lane


CASES = [(0., 0., 0., 0., .10), (.08, 0., 0., .025, -.20),
         (0., .05, 0., -.03, .15), (.07, -.04, .008, .02, -.12),
         (-.08, .03, -.012, -.04, .18)]


def scene(pitch, roll, curvature, heading, offset):
    z = np.linspace(1, 40, 2000)
    center_x = -curvature * z ** 2 / 2
    points = [np.column_stack([center_x + side * 1.8, .03 * z, z]) for side in [-1, 1]]
    calibration = Calibration(640, 480, 101.33174, 84.93)
    context = MapContext(*points, 0., 3.6, ('synthetic map station', 'synthetic gravity'))
    rotation = Rotation.from_euler('YXZ', [heading, pitch, roll]).as_matrix()
    gravity = rotation.T @ np.array([0., 1., 0.])
    camera = np.array([offset, .797, 0.]) + rotation @ np.array([0., 1.2, 0.])
    # Independent pinhole oracle, specified by the synthetic camera pose.
    rows = np.linspace(288, 360, 24)
    observed = []
    for boundary in points:
        local = (boundary - camera) @ rotation
        x = 320 + local[:, 0] / local[:, 2] * 320 / np.tan(np.deg2rad(101.33174 / 2))
        y = 240 - local[:, 1] / local[:, 2] * 240 / np.tan(np.deg2rad(84.93 / 2))
        order = np.argsort(y)
        observed.append(np.interp(rows, y[order], x[order]))
    evidence = LaneEvidence(rows, *observed, 10., 123)
    return evidence, calibration, context, gravity, rotation


@pytest.mark.parametrize('case', CASES)
def test_recovers_position_heading_on_grade_roll_and_curvature(case):
    evidence, calibration, context, gravity, rotation = scene(*case)
    assert np.allclose(body_rotation(gravity, case[3]), rotation)
    estimate = fit_lane(evidence, calibration, context, gravity)
    assert estimate['offset_right_m'] == pytest.approx(case[4], abs=.005)
    assert estimate['body_heading_right_rad'] == pytest.approx(case[3], abs=np.deg2rad(.05))
    assert estimate['qualified_for_control'] is False


@pytest.mark.parametrize('case', CASES)
def test_source_isolation_and_image_positive_control(case):
    evidence, calibration, context, gravity, rotation = scene(*case)
    # Global yaw changes leave the simulated gravity sensor unchanged.
    yaw_poison = Rotation.from_euler('Y', 1.4).as_matrix() @ rotation
    poisoned_gravity = yaw_poison.T @ np.array([0., 1., 0.])
    baseline = fit_lane(evidence, calibration, context, gravity)
    poisoned = fit_lane(evidence, calibration, context, poisoned_gravity)
    assert poisoned['offset_right_m'] == pytest.approx(baseline['offset_right_m'], abs=1e-9)
    assert poisoned['body_heading_right_rad'] == pytest.approx(baseline['body_heading_right_rad'], abs=1e-9)
    shifted = dataclasses.replace(evidence, left_x_px=evidence.left_x_px + 3, right_x_px=evidence.right_x_px + 3)
    changed = fit_lane(shifted, calibration, context, gravity)
    assert abs(changed['body_heading_right_rad'] - baseline['body_heading_right_rad']) > .005
    shift = .05 * (evidence.rows_px - calibration.height / 2)
    displaced = dataclasses.replace(evidence, left_x_px=evidence.left_x_px + shift, right_x_px=evidence.right_x_px + shift)
    changed = fit_lane(displaced, calibration, context, gravity)
    assert abs(changed['offset_right_m'] - baseline['offset_right_m']) > .02


@pytest.mark.parametrize('failure', ['nan', 'crossed', 'missing', 'gravity', 'calibration'])
def test_bad_inputs_do_not_produce_a_state(failure):
    evidence, calibration, context, gravity, _ = scene(*CASES[0])
    if failure == 'nan':
        evidence = dataclasses.replace(evidence, left_x_px=evidence.left_x_px * np.nan)
    if failure == 'crossed':
        evidence = dataclasses.replace(evidence, right_x_px=evidence.left_x_px - 1)
    if failure == 'missing':
        evidence = dataclasses.replace(evidence, rows_px=np.array([]))
    if failure == 'gravity':
        gravity = np.zeros(3)
    if failure == 'calibration':
        calibration = dataclasses.replace(calibration, vertical_fov_deg=0)
    with pytest.raises(ValueError):
        fit_lane(evidence, calibration, context, gravity)


def test_unprojectable_map_is_not_an_optimizer_success():
    evidence, calibration, context, gravity, _ = scene(*CASES[0])
    points = context.left_boundary_xyz.copy()
    points[:, 2] = -np.abs(points[:, 2])
    context = dataclasses.replace(context, left_boundary_xyz=points)
    with pytest.raises(ValueError, match='does not cover'):
        fit_lane(evidence, calibration, context, gravity)


def test_independently_sampled_crossed_boundaries_fail_closed():
    evidence, calibration, context, gravity, _ = scene(*CASES[0])
    evidence = dataclasses.replace(evidence, right_rows_px=evidence.rows_px.copy(), right_x_px=evidence.left_x_px - 1)
    with pytest.raises(ValueError, match='ordered'):
        fit_lane(evidence, calibration, context, gravity)


@pytest.mark.parametrize('residue',[0.,1e-12,-1e-12,1e-8])
def test_centered_joint_solve_is_not_starved_by_near_zero_spawn_roundoff(residue):
    evidence,calibration,context,gravity,_=scene(0.,0.,0.,.012,.07)
    result=fit_lane(evidence,calibration,context,gravity,initial_offset_right_m=residue,
        initial_heading_right_rad=residue,max_evaluations=20,centered_pose=True,include_uncertainty=True)
    assert result['optimizer_success'] and not result['at_bound']
    assert result['offset_right_m']==pytest.approx(.07,abs=1e-5)
    assert result['cross_track_right_m']==pytest.approx(.07,abs=1e-5)
    assert result['body_heading_right_rad']==pytest.approx(.012,abs=1e-6)
    assert result['image_residual_p95_px']<.001
    assert np.linalg.eigvalsh(result['jacobian_covariance_unit_px']).min()>0


@pytest.mark.parametrize('case',CASES)
def test_projection_pose_jacobian_matches_independent_finite_differences(case):
    from perception.lane_geometry import project
    evidence,calibration,context,gravity,_=scene(*case)
    state=np.array([case[4],case[3]]);points=context.left_boundary_xyz
    uv,jac=project(points,calibration,gravity,*state,with_pose_jacobian=True)
    np.testing.assert_array_equal(uv,project(points,calibration,gravity,*state))
    numerical=[]
    for j in range(2):
        delta=np.eye(2)[j]*1e-6
        numerical.append((project(points,calibration,gravity,*(state+delta))-project(points,calibration,gravity,*(state-delta)))/(2e-6))
    np.testing.assert_allclose(jac,np.stack(numerical,axis=2),atol=2e-5,rtol=2e-6)


@pytest.mark.parametrize('case',CASES)
def test_analytic_joint_fit_keeps_the_same_image_objective_and_pose(case):
    evidence,calibration,context,gravity,_=scene(*case)
    options=dict(include_uncertainty=True,centered_pose=True,max_evaluations=20,initial_offset_right_m=1e-12)
    numeric=fit_lane(evidence,calibration,context,gravity,**options)
    analytic=fit_lane(evidence,calibration,context,gravity,analytic_pose_jacobian=True,**options)
    assert analytic['optimizer_success'] and not analytic['at_bound']
    assert analytic['offset_right_m']==pytest.approx(numeric['offset_right_m'],abs=1e-7)
    assert analytic['body_heading_right_rad']==pytest.approx(numeric['body_heading_right_rad'],abs=1e-8)
    assert analytic['image_residual_p95_px']<.001
    np.testing.assert_allclose(analytic['jacobian_covariance_unit_px'],numeric['jacobian_covariance_unit_px'],rtol=2e-5,atol=1e-9)
