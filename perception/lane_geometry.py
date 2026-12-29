"""Image fit using declared map geometry and a simulated gravity sensor.

No vehicle/lane truth dictionary is accepted. Consumers separately enforce
capture provenance, freshness, uncertainty and controller eligibility.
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


def _body_axes(gravity_up_body):
    gravity = np.asarray(gravity_up_body, dtype=float)
    if gravity.shape != (3,) or not np.isfinite(gravity).all() or abs(np.linalg.norm(gravity) - 1) > .01:
        raise ValueError('Gravity direction must be a finite unit vector')
    forward = np.array([0., 0., 1.])
    horizontal = forward - np.dot(forward, gravity) * gravity
    if np.linalg.norm(horizontal) < .5:
        raise ValueError('Camera too steep for a lane-state estimate')
    horizontal /= np.linalg.norm(horizontal)
    right = np.cross(gravity, horizontal)
    return gravity, horizontal, right


def _rotation_from_axes(gravity, horizontal, right, heading_right_rad, up_outer=None):
    yaw_right = np.array([np.cos(heading_right_rad), 0., -np.sin(heading_right_rad)])
    yaw_forward = np.array([np.sin(heading_right_rad), 0., np.cos(heading_right_rad)])
    return (np.outer(yaw_right, right) +
            (np.outer([0., 1., 0.], gravity) if up_outer is None else up_outer) +
            np.outer(yaw_forward, horizontal))


def body_rotation(gravity_up_body, heading_right_rad):
    return _rotation_from_axes(*_body_axes(gravity_up_body), heading_right_rad)


class _ProjectionConstants:
    """Per-fit camera/gravity terms; pose-dependent arithmetic stays unchanged."""
    def __init__(self, calibration, gravity_up_body, *, with_jacobian):
        self.calibration = calibration
        self._pose = None
        self.gravity, self.horizontal, self.right = _body_axes(gravity_up_body)
        self.gravity = self.gravity.copy()
        self.up_outer = np.outer([0., 1., 0.], self.gravity)
        self.mount = np.array([0., calibration.mount_height_m, 0.])
        self.xden = 2 * np.tan(np.deg2rad(calibration.horizontal_fov_deg / 2))
        self.yden = 2 * np.tan(np.deg2rad(calibration.vertical_fov_deg / 2))
        if with_jacobian:
            # Retain the derivative's original operation order separately from
            # body_rotation's dot-product construction, including signed zero.
            self.jhorizontal = np.array([0., 0., 1.]) - self.gravity[2] * self.gravity
            self.jhorizontal /= np.linalg.norm(self.jhorizontal)
            self.jright = np.cross(self.gravity, self.jhorizontal)
            self.fx = calibration.width / self.xden
            self.fy = calibration.height / self.yden
        for value in vars(self).values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)

    def transform(self, offset, heading, with_jacobian):
        # Both observed boundaries use this exact pose. Hex keys distinguish
        # signed zero and the cache remains local to one image fit.
        key = (float(offset).hex(), float(heading).hex(), with_jacobian)
        if self._pose is not None and self._pose[0] == key:
            return self._pose[1]
        rotation = _rotation_from_axes(self.gravity, self.horizontal, self.right, heading, self.up_outer)
        origin = np.array([offset, self.calibration.ride_height_m, 0.]) + rotation @ self.mount
        derivative = None
        if with_jacobian:
            angle = float(heading)
            derivative = (np.outer([-np.sin(angle), 0., -np.cos(angle)], self.jright) +
                          np.outer([np.cos(angle), 0., -np.sin(angle)], self.jhorizontal))
        for value in (rotation, origin, derivative):
            if value is not None:
                value.setflags(write=False)
        result = (rotation, origin, derivative)
        self._pose = (key, result)
        return result


def project(points, calibration, gravity_up_body, offset_right_m, heading_right_rad, *, with_pose_jacobian=False, _prepared=None):
    prepared = _prepared or _ProjectionConstants(calibration, gravity_up_body, with_jacobian=with_pose_jacobian)
    rotation, origin, derivative = prepared.transform(offset_right_m, heading_right_rad, with_pose_jacobian)
    camera = (np.asarray(points) - origin) @ rotation
    with np.errstate(divide='ignore', invalid='ignore'):
        x = calibration.width / 2 + camera[:, 0] / camera[:, 2] * calibration.width / prepared.xden
        y = calibration.height / 2 - camera[:, 1] / camera[:, 2] * calibration.height / prepared.yden
    uv = np.column_stack([x, y])
    uv[camera[:, 2] <= .5] = np.nan
    if with_pose_jacobian:
        dc=np.empty((len(camera),3,2))
        dc[:,:,0]=-rotation[0,:]
        dc[:,:,1]=(np.asarray(points)-origin)@derivative-(derivative@prepared.mount)@rotation
        fx=prepared.fx
        fy=prepared.fy
        z=camera[:,2,None];dz=dc[:,2,:]
        with np.errstate(divide='ignore',invalid='ignore'):
            jac=np.stack([fx*(dc[:,0,:]*z-camera[:,0,None]*dz)/(z*z),
                          -fy*(dc[:,1,:]*z-camera[:,1,None]*dz)/(z*z)],axis=1)
        jac[camera[:,2]<=.5]=np.nan
        return uv,jac
    return uv


def fit_lane(evidence, calibration, context, gravity_up_body, *, allow_single_boundary=False,
             offset_bounds=None, initial_offset_right_m=None, initial_heading_right_rad=0.,
             include_uncertainty=False, clip_to_image=False, max_evaluations=60, prediction_cache=None, centered_pose=False, analytic_pose_jacobian=False):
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

    analytic_cache={}
    def residual_jacobian(state):
        key=tuple(map(float,state))
        if key in analytic_cache:return analytic_cache[key]
        residuals=[];jacobians=[]
        for _,points,observed,observed_rows in observations:
            shared=None
            if prediction_cache is not None:
                shared=(id(points),calibration,tuple(gravity_up_body),clip_to_image,
                        tuple(observed_rows),tuple(observed),*key,'analytic_pose')
                cached=prediction_cache.get(shared)
                if cached is not None:
                    residuals.append(cached[1]);jacobians.append(cached[2]);continue
            uv,jac=project(points,calibration,gravity_up_body,*state,with_pose_jacobian=True,_prepared=projection)
            good=np.isfinite(uv).all(axis=1)
            if clip_to_image:
                visible=good&(uv[:,0]>=0)&(uv[:,0]<=calibration.width)&(uv[:,1]>=0)&(uv[:,1]<=calibration.height)
                adjacent=np.r_[False,visible[:-1]]|np.r_[visible[1:],False]
                good&=visible|adjacent
            uv,jac=uv[good],jac[good];order=np.argsort(uv[:,1]);uv,jac=uv[order],jac[order]
            sr=np.full(len(observed_rows),1000.);sj=np.zeros((len(observed_rows),2))
            if len(uv)>=2:
                predicted=np.interp(observed_rows,uv[:,1],uv[:,0],left=np.nan,right=np.nan)
                sr=np.nan_to_num(predicted-observed,nan=1000.)
                index=np.clip(np.searchsorted(uv[:,1],observed_rows,side='right')-1,0,len(uv)-2)
                a,b=uv[index],uv[index+1];ja,jb=jac[index],jac[index+1];dy=b[:,1]-a[:,1]
                valid=np.isfinite(predicted)&(abs(dy)>1e-12)
                t=np.zeros(len(observed_rows));t[valid]=(observed_rows[valid]-a[valid,1])/dy[valid]
                dt=np.zeros((len(observed_rows),2))
                dt[valid]=(-ja[valid,1,:]-t[valid,None]*(jb[valid,1,:]-ja[valid,1,:]))/dy[valid,None]
                sj[valid]=ja[valid,0,:]+t[valid,None]*(jb[valid,0,:]-ja[valid,0,:])+(b[valid,0]-a[valid,0])[:,None]*dt[valid]
            sr.setflags(write=False);sj.setflags(write=False)
            if shared is not None:prediction_cache[shared]=(points,sr,sj)
            residuals.append(sr);jacobians.append(sj)
        value=(np.concatenate(residuals),np.vstack(jacobians))
        analytic_cache.clear();analytic_cache[key]=value
        return value

    def residual(state):
        if analytic_pose_jacobian:return residual_jacobian(state)[0]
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
            uv = project(points, calibration, gravity_up_body, *state, _prepared=projection)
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
    initial_pose = np.array([initial, heading])
    projection = _ProjectionConstants(calibration, gravity_up_body, with_jacobian=analytic_pose_jacobian)
    if centered_pose:
        # TRF derives its initial trust radius from ||x0||. A physically centered
        # lane can have a nonzero 1e-12 rounding residue: that tiny radius spends
        # the entire bounded solve growing instead of fitting observed paint.
        # Optimize exact pose increments from zero with the same physical bounds,
        # residual, loss, evaluation budget and covariance Jacobian.
        fit = least_squares(lambda delta: residual(initial_pose + delta), np.zeros(2),
                            bounds=(np.array([low, -.35])-initial_pose, np.array([high, .35])-initial_pose),
                            loss='soft_l1', f_scale=2., max_nfev=max_evaluations,
                            jac=(lambda delta:residual_jacobian(initial_pose+delta)[1]) if analytic_pose_jacobian else '2-point')
        fitted_pose = initial_pose + fit.x
    else:
        fit = least_squares(residual, initial_pose, bounds=([low, -.35], [high, .35]), loss='soft_l1', f_scale=2., max_nfev=max_evaluations,
                            jac=(lambda state:residual_jacobian(state)[1]) if analytic_pose_jacobian else '2-point')
        fitted_pose = fit.x
    error = residual(fitted_pose)
    if np.any(np.abs(error) >= 500):
        raise ValueError('Mapped boundary does not cover the observed image depths')
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    if len(singular) < 2 or singular[-1] < 1e-6:
        raise ValueError('Image geometry cannot distinguish offset from heading')
    result = {'frame_id': evidence.frame_id, 'capture_time_s': evidence.capture_time_s,
              'offset_right_m': float(fitted_pose[0]), 'cross_track_right_m': float(fitted_pose[0] - center),
              'body_heading_right_rad': float(fitted_pose[1]),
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
