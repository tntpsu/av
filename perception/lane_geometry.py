"""Offline map-assisted image fit. No vehicle/lane truth dictionary is accepted.

Prototype for the Phase 0 geometry gate, not a runtime controller reference.
The caller supplies declared map localization and a simulated gravity sensor.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class Calibration:
    width: int
    height: int
    horizontal_fov_deg: float
    vertical_fov_deg: float
    mount_height_m: float = 1.2
    ride_height_m: float = .797

    def validate(self):
        if not (self.width > 0 and self.height > 0 and
                1 < self.horizontal_fov_deg < 179 and 1 < self.vertical_fov_deg < 179 and
                0 < self.mount_height_m < 5 and 0 < self.ride_height_m < 3):
            raise ValueError('Invalid static camera calibration')


@dataclass(frozen=True)
class LaneEvidence:
    rows_px: np.ndarray
    left_x_px: np.ndarray
    right_x_px: np.ndarray
    capture_time_s: float
    frame_id: int
    right_rows_px: np.ndarray | None = None


@dataclass(frozen=True)
class MapContext:
    # Map geometry in a horizontal road frame: x right, y up, z forward.
    left_boundary_xyz: np.ndarray | None
    right_boundary_xyz: np.ndarray | None
    lane_center_right_m: float
    lane_width_m: float
    assistance: tuple[str, ...]


def body_rotation(gravity_up_body, heading_right_rad):
    gravity = np.asarray(gravity_up_body, dtype=float)
    if gravity.shape != (3,) or not np.isfinite(gravity).all() or abs(np.linalg.norm(gravity) - 1) > .01:
        raise ValueError('Gravity direction must be a finite unit vector')
    forward = np.array([0., 0., 1.])
    horizontal = forward - np.dot(forward, gravity) * gravity
    if np.linalg.norm(horizontal) < .5:
        raise ValueError('Camera too steep for a lane-state estimate')
    horizontal /= np.linalg.norm(horizontal)
    right = np.cross(gravity, horizontal)
    yaw_right = np.array([np.cos(heading_right_rad), 0., -np.sin(heading_right_rad)])
    yaw_forward = np.array([np.sin(heading_right_rad), 0., np.cos(heading_right_rad)])
    return np.outer(yaw_right, right) + np.outer([0., 1., 0.], gravity) + np.outer(yaw_forward, horizontal)


def project(points, calibration, gravity_up_body, offset_right_m, heading_right_rad):
    rotation = body_rotation(gravity_up_body, heading_right_rad)
    origin = np.array([offset_right_m, calibration.ride_height_m, 0.]) + rotation @ np.array([0., calibration.mount_height_m, 0.])
    camera = (np.asarray(points) - origin) @ rotation
    with np.errstate(divide='ignore', invalid='ignore'):
        x = calibration.width / 2 + camera[:, 0] / camera[:, 2] * calibration.width / (2 * np.tan(np.deg2rad(calibration.horizontal_fov_deg / 2)))
        y = calibration.height / 2 - camera[:, 1] / camera[:, 2] * calibration.height / (2 * np.tan(np.deg2rad(calibration.vertical_fov_deg / 2)))
    uv = np.column_stack([x, y])
    uv[camera[:, 2] <= .5] = np.nan
    return uv


def fit_lane(evidence, calibration, context, gravity_up_body, *, allow_single_boundary=False,
             offset_bounds=None, initial_offset_right_m=None, initial_heading_right_rad=0.,
             include_uncertainty=False, clip_to_image=False, max_evaluations=60, prediction_cache=None):
    calibration.validate()
    if isinstance(max_evaluations, bool) or not isinstance(max_evaluations, int) or max_evaluations < 1:
        raise ValueError('Optimizer evaluation limit must be a positive integer')
    rows = np.asarray(evidence.rows_px, dtype=float)
    right_rows = rows if evidence.right_rows_px is None else np.asarray(evidence.right_rows_px, dtype=float)
    left = np.asarray(evidence.left_x_px, dtype=float)
    right = np.asarray(evidence.right_x_px, dtype=float)
    if (rows.ndim != 1 or right_rows.ndim != 1 or left.shape != rows.shape or right.shape != right_rows.shape or
            not allow_single_boundary and min(len(rows), len(right_rows)) < 6):
        raise ValueError('Need aligned multi-depth observations of both boundaries')
    if not np.isfinite(np.r_[rows, right_rows, left, right]).all():
        raise ValueError('Lane observations must be finite')
    observations = []
    for side, points, observed, observed_rows in [('left', context.left_boundary_xyz, left, rows),
                                                ('right', context.right_boundary_xyz, right, right_rows)]:
        if len(observed_rows) < 6 or np.ptp(observed_rows) < 20:
            if allow_single_boundary:
                continue
            raise ValueError('Insufficient image depth span')
        if np.shape(points)[1:] != (3,) or len(points) < 10 or not np.isfinite(points).all():
            raise ValueError('Invalid mapped boundary')
        observations.append((side, points, observed, observed_rows))
    if not observations:
        raise ValueError('No supported observed boundary')
    if len(observations) == 2:
        if evidence.right_rows_px is None and np.any(right <= left):
            raise ValueError('Lane observations must be ordered')
        overlap = np.linspace(max(rows.min(), right_rows.min()), min(rows.max(), right_rows.max()), 10)
        if overlap[-1] <= overlap[0]:
            raise ValueError('Boundary depth ranges do not overlap')
        left_order, right_order = np.argsort(rows), np.argsort(right_rows)
        if np.any(np.interp(overlap, right_rows[right_order], right[right_order]) <=
                  np.interp(overlap, rows[left_order], left[left_order])):
            raise ValueError('Lane observations must be ordered')
    if not np.isfinite(evidence.capture_time_s) or not 1 < context.lane_width_m < 10:
        raise ValueError('Invalid capture clock or map width')

    if prediction_cache is not None and any(np.asarray(points).flags.writeable for _, points, _, _ in observations):
        raise ValueError('Cached image prediction requires immutable mapped points')

    def residual(state):
        result = []
        for _, points, observed, observed_rows in observations:
            key = None
            if prediction_cache is not None:
                key = (id(points), calibration, tuple(gravity_up_body), clip_to_image,
                       tuple(observed_rows), tuple(observed), float(state[0]), float(state[1]))
                cached = prediction_cache.get(key)
                if cached is not None:
                    result.extend(cached[1])
                    continue
            uv = project(points, calibration, gravity_up_body, *state)
            good = np.isfinite(uv).all(axis=1)
            if clip_to_image:
                visible = good & (uv[:, 0] >= 0) & (uv[:, 0] <= calibration.width) & (uv[:, 1] >= 0) & (uv[:, 1] <= calibration.height)
                adjacent = np.r_[False, visible[:-1]] | np.r_[visible[1:], False]
                good &= visible | adjacent
            uv = uv[good]
            order = np.argsort(uv[:, 1])
            if len(uv) < 2:
                side_residual = np.full(len(observed_rows), 1000.)
            else:
                predicted = np.interp(observed_rows, uv[order, 1], uv[order, 0], left=np.nan, right=np.nan)
                side_residual = np.nan_to_num(predicted - observed, nan=1000.)
            if prediction_cache is not None:
                side_residual.setflags(write=False)
                prediction_cache[key] = (points, side_residual)  # retain geometry owner; IDs cannot be reused
            result.extend(side_residual)
        return np.asarray(result)

    center = context.lane_center_right_m
    low, high = offset_bounds if offset_bounds is not None else (center - context.lane_width_m * .49, center + context.lane_width_m * .49)
    if not np.isfinite([low, high, initial_heading_right_rad]).all() or not low < high:
        raise ValueError('Invalid pose hypothesis bounds')
    initial = center if initial_offset_right_m is None else float(initial_offset_right_m)
    if not np.isfinite(initial):
        raise ValueError('Invalid pose hypothesis initialization')
    initial = float(np.clip(initial, low + 1e-9, high - 1e-9))
    heading = float(np.clip(initial_heading_right_rad, -.35 + 1e-9, .35 - 1e-9))
    fit = least_squares(residual, [initial, heading], bounds=([low, -.35], [high, .35]), loss='soft_l1', f_scale=2., max_nfev=max_evaluations)
    error = residual(fit.x)
    if np.any(np.abs(error) >= 500):
        raise ValueError('Mapped boundary does not cover the observed image depths')
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    if len(singular) < 2 or singular[-1] < 1e-6:
        raise ValueError('Image geometry cannot distinguish offset from heading')
    result = {'frame_id': evidence.frame_id, 'capture_time_s': evidence.capture_time_s,
              'offset_right_m': float(fit.x[0]), 'cross_track_right_m': float(fit.x[0] - center),
              'body_heading_right_rad': float(fit.x[1]),
              'image_residual_p95_px': float(np.percentile(np.abs(error), 95)),
              'optimizer_success': bool(fit.success), 'evaluations': int(fit.nfev),
              'jacobian_condition': float(singular[0] / singular[-1]), 'at_bound': bool(np.any(fit.active_mask)),
              'assistance': list(context.assistance), 'observed_boundaries': len(observations),
              'source': 'offline_camera_fit_with_map_localization_and_simulated_gravity', 'qualified_for_control': False}
    if include_uncertainty:
        covariance = np.linalg.pinv(fit.jac.T @ fit.jac)
        sigma = max(1 / np.sqrt(12), 1.4826 * float(np.median(np.abs(error - np.median(error)))))
        sides = [side for side, _, _, _ in observations]
        result.update(jacobian_covariance_unit_px=covariance.tolist(), residual_sigma_px=sigma,
                      observed_boundary_sides=sides, inferred_boundary_sides=[side for side in ('left', 'right') if side not in sides],
                      observed_support_points=sum(len(observed) for _, _, observed, _ in observations))
    return result
