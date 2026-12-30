"""Joint, causal junction localization in research shadow only.

One state owns [station, right offset, world body yaw, body-left velocity].
The released mainline observer is unchanged. Its bicycle dynamics, lane-state
projection and calibrated floors are reused, never run as a second filter.
Chart selection carries no road membership or maneuver authority.
"""
from copy import deepcopy
from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.linalg import expm

from perception.lane_state import (BICYCLE_MIN_SPEED_MPS, LaneStateObserver, MotionSample,
                                   ObserverSettings, _dynamics, wrap_angle)


def covariance(value, size=4):
    p = np.asarray(value, dtype=float)
    if (p.shape != (size, size) or not np.isfinite(p).all() or
            not np.allclose(p, p.T, atol=1e-12, rtol=0) or np.linalg.eigvalsh(p).min() < -1e-11):
        raise ValueError('Finite symmetric positive-semidefinite joint covariance required')
    return .5 * (p + p.T)


def derivative(function, state, *, angle_rows=(), step=1e-5):
    x = np.asarray(state, float)
    columns = []
    for i in range(len(x)):
        delta = np.zeros(len(x)); delta[i] = step
        diff = np.asarray(function(x + delta)) - np.asarray(function(x - delta))
        for row in angle_rows:
            diff[row] = wrap_angle(diff[row])
        columns.append(diff / (2 * step))
    return np.array(columns).T


def chart_transform(network, source_id, target_id, mean, window):
    """Coordinate operation only; no observed road choice or station clamp."""
    source, target = network.curves[source_id], network.curves[target_id]
    x = np.asarray(mean, float)
    s, d = target.project(source.world_point(x[0], x[1]), window)
    a, b = source.frame(x[0]), target.frame(s)
    source_scale = 1 + a.curvature_left_per_m * x[1]
    target_scale = 1 + b.curvature_left_per_m * d
    if min(source_scale, target_scale) <= 1e-6:
        raise ValueError('Folded coordinate chart')
    j = np.eye(4)
    j[:2, :2] = [[np.dot(b.tangent, a.tangent) * source_scale / target_scale, np.dot(b.tangent, a.right) / target_scale],
                 [np.dot(b.right, a.tangent) * source_scale, np.dot(b.right, a.right)]]
    return np.r_[s, d, x[2:]], j


@dataclass(frozen=True)
class StationObservation:
    time_s: float
    frame_id: int
    source_road_id: str
    station_m: float
    sigma_m: float
    source: str
    uncertainty_model: str

    def validate(self):
        if (not np.isfinite([self.time_s, self.station_m, self.sigma_m]).all() or
                min(self.time_s, self.station_m) < 0 or self.sigma_m <= 0 or
                isinstance(self.frame_id, bool) or not isinstance(self.frame_id, (int, np.integer)) or self.frame_id < 0 or
                self.source != 'assisted_gnss_map_station' or not self.source_road_id or not self.uncertainty_model):
            raise ValueError('Explicit native-clock assisted station and uncertainty required')


@dataclass(frozen=True)
class JointSettings:
    station_speed_noise_mps_per_sqrt_hz: float
    station_floor_sigma_m: float
    station_uncertainty_model: str

    def __post_init__(self):
        if (not np.isfinite([self.station_speed_noise_mps_per_sqrt_hz, self.station_floor_sigma_m]).all() or
                min(self.station_speed_noise_mps_per_sqrt_hz, self.station_floor_sigma_m) <= 0 or not self.station_uncertainty_model):
            raise ValueError('Declared positive station process/source uncertainty required')


@dataclass(frozen=True)
class ImageEpoch:
    time_s: float
    frame_id: int
    road_id: str
    capture_alignment_verified: bool = True


class JointLaneStateObserver:
    """Single joint state; no reset/reinitialization after construction.

    Statistical covariance is separate from persistent source/model floors.
    Floors live in the original localization chart and transform into the
    current chart on every report; repeated images cannot erase them.
    """
    def __init__(self, network, road_id, mean, p, motion, joint_settings, settings=None):
        self.network, self.road_id = network, road_id
        self.mean = np.asarray(mean, float).copy()
        self.p = covariance(p).copy()
        self.settings = settings or ObserverSettings()
        self.joint_settings = joint_settings
        motion.validate()
        if self.mean.shape != (4,) or not np.isfinite(self.mean).all():
            raise ValueError('Four finite joint state coordinates required')
        self.motion = self._map_motion(motion, self.mean)
        self.floor_road_id = road_id
        self.last_image = None
        self.last_station = None
        self._last_seen_station = None
        self.last_station_accepted = False
        self.last_station_innovation_squared = None
        self.paint_hypotheses = []
        self.image_identity_unique = False
        self.reason = 'awaiting_first_image'
        self.history = []
        self._last_seen_image = None

    def __deepcopy__(self, memo):
        # The immutable source-bound map contains mapping proxies. Share that
        # owner and copy only the mutable candidate state/history.
        candidate = object.__new__(type(self)); memo[id(self)] = candidate
        for key, value in self.__dict__.items():
            setattr(candidate, key, value if key == 'network' else deepcopy(value, memo))
        return candidate

    def _map_motion(self, sample, x):
        frame = self.network.curves[self.road_id].frame(float(x[0]))
        return replace(sample, road_id=self.road_id, map_heading_right_rad=frame.heading_right_rad,
                       map_curvature_left_per_m=frame.curvature_left_per_m)

    def dynamics(self, x, sample):
        mapped = self._map_motion(sample, x)
        lateral = _dynamics(x[1:], mapped)
        vy = x[3] if sample.speed_horizontal_mps >= BICYCLE_MIN_SPEED_MPS else 0.
        vx = math.sqrt(max(sample.speed_horizontal_mps ** 2 - vy ** 2, .25))
        course = x[2] - math.atan2(vy, vx) - mapped.map_heading_right_rad
        scale = 1 + mapped.map_curvature_left_per_m * x[1]
        if scale <= 1e-6:
            raise ValueError('Joint propagation entered a folded Frenet chart')
        return np.r_[sample.speed_horizontal_mps * math.cos(course) / scale, lateral]

    def _step(self, sample, dt):
        x = self.mean
        def rk4(x, dt):
            k1 = self.dynamics(x, sample); k2 = self.dynamics(x + dt * k1 / 2, sample)
            k3 = self.dynamics(x + dt * k2 / 2, sample); k4 = self.dynamics(x + dt * k3, sample)
            return x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        midpoint = rk4(x, dt / 2)
        a = derivative(lambda value: self.dynamics(value, sample), midpoint)
        speed = sample.speed_horizontal_mps
        delta = 1e-5
        # Differentiate the measured motion model. Straddling the discrete
        # creep/bicycle switch divides the model jump by 2*delta and creates
        # spurious process noise. Use a one-sided derivative at that boundary.
        lo, hi = max(0., speed - delta), speed + delta
        if lo < BICYCLE_MIN_SPEED_MPS <= hi:
            if speed < BICYCLE_MIN_SPEED_MPS:
                hi = speed
            else:
                lo = speed
        high = replace(sample, speed_horizontal_mps=hi)
        low = replace(sample, speed_horizontal_mps=lo)
        g = (self.dynamics(midpoint, high) - self.dynamics(midpoint, low)) / (high.speed_horizontal_mps - low.speed_horizontal_mps)
        q = np.outer(g, g) * self.joint_settings.station_speed_noise_mps_per_sqrt_hz ** 2
        q[2, 2] += self.settings.gyro_noise_radps_per_sqrt_hz ** 2
        q[3, 3] += self.settings.lateral_accel_noise_mps2_per_sqrt_hz ** 2
        transition = expm(np.block([[a, q], [np.zeros((4, 4)), -a.T]]) * dt)
        f = transition[:4, :4]
        self.mean = rk4(x, dt); self.mean[2] = wrap_angle(self.mean[2])
        self.p = covariance(f @ self.p @ f.T + transition[:4, 4:] @ f.T)

    def advance(self, sample, *, measured_speed_step_s=None):
        """Predict causally, using a measured speed endpoint only for one native step.

        Ordinary/future predictions retain the existing zero-order hold. A
        validated native own-sensor endpoint can supply the speed used by its
        completed semi-implicit physics step; no future sample or station truth
        is used. Gaps spanning multiple steps keep the original hold model.
        """
        sample.validate()
        if measured_speed_step_s is not None and (
                isinstance(measured_speed_step_s, bool)
                or not isinstance(measured_speed_step_s, (int, float))
                or not math.isfinite(measured_speed_step_s)
                or not 0 < measured_speed_step_s <= 1):
            raise ValueError('A finite positive native physics step is required')
        duration = sample.time_s - self.motion.time_s
        if duration < -1e-9:
            raise ValueError('Future state cannot be rewritten by past own sensors')
        if duration <= 1e-9:
            return False  # preserve first input at a native epoch
        if duration > self.settings.max_unobserved_s + 1e-9:
            raise ValueError('Own-sensor gap exceeded; no moving spawn reset')
        interval_motion = self.motion
        if (measured_speed_step_s is not None
                and abs(duration - measured_speed_step_s) <= 1e-6):
            # The endpoint is already observed at this native epoch. Keep the
            # original gyro/wheel hold while integrating its measured speed.
            interval_motion = replace(self.motion, speed_horizontal_mps=sample.speed_horizontal_mps)
        steps = max(1, math.ceil(duration / self.settings.integration_step_s))
        for _ in range(steps):
            self._step(interval_motion, duration / steps)
        self.motion = self._map_motion(sample, self.mean)
        if self.settings.standstill_velocity_bound_mps > 0 and sample.speed_horizontal_mps <= self.settings.standstill_velocity_bound_mps:
            self.mean[3] = 0.
            self.p[3, :] = self.p[:, 3] = 0.
            self.p[3, 3] = (max(sample.speed_horizontal_mps, .005) / 3) ** 2
        return True

    def _condition(self, residual, h, r):
        r = covariance(r, len(residual))
        if np.linalg.eigvalsh(r).min() <= 0:
            raise ValueError('Measurement covariance must be positive definite')
        innovation = h @ self.p @ h.T + r
        score = float(residual @ np.linalg.solve(innovation, residual))
        if score > self.settings.innovation_squared_limit:
            return False, score
        gain = np.linalg.solve(innovation, h @ self.p).T
        self.mean += gain @ residual; self.mean[2] = wrap_angle(self.mean[2])
        a = np.eye(4) - gain @ h
        self.p = covariance(a @ self.p @ a.T + gain @ r @ gain.T)
        return True, score

    def observe_station(self, observation):
        observation.validate()
        if observation.time_s != self.motion.time_s:
            raise ValueError('Localization must share the current native epoch')
        if observation.source_road_id != self.floor_road_id:
            raise ValueError('Station source chart cannot silently change')
        if self._last_seen_station is not None:
            if observation.time_s < self._last_seen_station.time_s or observation.frame_id < self._last_seen_station.frame_id:
                raise ValueError('Out-of-order localization')
            # Unity can take multiple physics steps in one render frame. The
            # native epoch, not Unity's render counter alone, owns this sample.
            if observation.time_s == self._last_seen_station.time_s:
                return False
        target = self.network.curves[observation.source_road_id]
        predicted, jacobian = chart_transform(self.network, self.road_id, observation.source_road_id,
                                              self.mean, (0., target.road.length_m))
        self._last_seen_station = observation
        accepted, score = self._condition(np.array([observation.station_m - predicted[0]]), jacobian[:1],
                                      np.array([[observation.sigma_m ** 2]]))
        self.last_station_accepted = accepted
        self.last_station_innovation_squared = score
        if accepted:
            self.last_station = observation
        return accepted

    def observe_images(self, time_s, frame_id, hypotheses, *, identity_unique):
        if time_s != self.motion.time_s or not math.isfinite(time_s) or frame_id < 0:
            raise ValueError('Selected image must share the native state epoch')
        if self._last_seen_image is not None:
            old_time, old_id = self._last_seen_image
            if time_s < old_time or frame_id < old_id:
                raise ValueError('Out-of-order selected image')
            if time_s == old_time or frame_id == old_id:
                return False
        self._last_seen_image = time_s, frame_id
        candidates, accepted_hypotheses = [], []
        for hypothesis in hypotheses:
            candidate = deepcopy(self)
            z = np.asarray(hypothesis['measurement'], float)
            h = np.asarray(hypothesis['jacobian'], float)
            if z.shape != (2,) or h.shape != (2, 4) or not np.isfinite(np.r_[z, h.ravel()]).all():
                raise ValueError('Invalid joint image measurement')
            residual = z - self.mean[[1, 2]]; residual[1] = wrap_angle(residual[1])
            accepted, score = candidate._condition(residual, h, hypothesis['covariance'])
            if accepted:
                candidates.append(candidate)
                accepted_hypotheses.append(dict(hypothesis, innovation_squared=score))
        if not candidates:
            self.reason = 'no_accepted_image_hypothesis'
            return False
        # A covariance union must dominate every candidate, without summing
        # duplicate copies of the SAME image uncertainty at every frame.
        means = np.array([c.mean for c in candidates])
        means[:, 2] = self.mean[2] + np.array([wrap_angle(v - self.mean[2]) for v in means[:, 2]])
        mean = means.mean(axis=0); p = np.zeros((4, 4))
        for candidate, value in zip(candidates, means):
            delta = value - mean
            p += candidate.p + np.outer(delta, delta)
        p /= len(candidates)
        lower = np.linalg.cholesky(p); scale = 1.
        for candidate, value in zip(candidates, means):
            delta = value - mean; required = candidate.p + np.outer(delta, delta)
            whitened = np.linalg.solve(lower, required)
            whitened = np.linalg.solve(lower, whitened.T).T
            scale = max(scale, float(np.linalg.eigvalsh(.5 * (whitened + whitened.T)).max()))
        self.mean, self.p = mean, covariance(scale * p); self.mean[2] = wrap_angle(self.mean[2])
        self.last_image = ImageEpoch(time_s, int(frame_id), self.road_id)
        self.paint_hypotheses = accepted_hypotheses
        self.image_identity_unique = bool(identity_unique and len(candidates) == 1)
        self.reason = 'image_updated' if self.image_identity_unique else 'pose_updated_paint_identity_unresolved'
        return True

    def _lane_projection(self, p=None):
        """Ephemeral compatibility view; never a second state estimator."""
        # Position floors already live in the original physical source chart
        # and are rotated in effective_covariance, rather than reapplied in a
        # new basis after a coordinate change.
        observer = LaneStateObserver(replace(self.settings, position_uncertainty_floor_m=0.))
        observer._x = self.mean[1:].copy(); observer._p = self.p[1:, 1:].copy() if p is None else p[1:, 1:].copy()
        observer._motion = self._map_motion(self.motion, self.mean)
        observer._observation = self.last_image
        observer._active_association_id = 'junction-image-pose'
        observer._assistance = ('GT-assisted map station; simulated speed/gyro/wheel/gravity', 'joint junction shadow; no road membership or controller authority')
        return observer

    def effective_covariance(self):
        source = self.network.curves[self.floor_road_id]
        floor_mean, _ = chart_transform(self.network, self.road_id, self.floor_road_id, self.mean, (0., source.road.length_m))
        _, j = chart_transform(self.network, self.floor_road_id, self.road_id, floor_mean,
                               (0., self.network.curves[self.road_id].road.length_m))
        settings = self.settings
        velocity_floor = settings.course_lateral_velocity_uncertainty_floor_mps + settings.course_lateral_velocity_yaw_gain_m * max(
            abs(self.motion.yaw_rate_right_radps), self.motion.recent_abs_yaw_rate_radps)
        _, to_source = chart_transform(self.network, self.road_id, self.floor_road_id, self.mean, (0., source.road.length_m))
        source_p = to_source @ self.p @ to_source.T
        required = np.array([self.joint_settings.station_floor_sigma_m ** 2, settings.position_uncertainty_floor_m ** 2,
                             settings.body_uncertainty_floor_rad ** 2, velocity_floor ** 2])
        # Match the released max(floor, statistical sigma) contract, adding
        # positive deficits in the physical source basis and preserving cross
        # terms. Floors are not independent errors to count twice.
        deficit = np.diag(np.maximum(0., required - np.diag(source_p)))
        return covariance(self.p + j @ deficit @ j.T)

    def snapshot(self):
        age = None if self.last_image is None else self.motion.time_s - self.last_image.time_s
        p = self.effective_covariance()
        lane = self._lane_projection(p)
        state = None if self.last_image is None else lane._state(self.mean[1:], p[1:, 1:], self._map_motion(self.motion, self.mean))
        return dict(time_s=self.motion.time_s, road_id=self.road_id, mean=self.mean.copy(), covariance=p,
                    statistical_covariance=self.p.copy(), state=state, measurement_age_s=age,
                    pose_available=bool(state is not None), paint_identity_unique=self.image_identity_unique,
                    paint_hypotheses=deepcopy(self.paint_hypotheses), reason=self.reason,
                    observation_time_s=None if self.last_image is None else self.last_image.time_s,
                    observation_frame_id=None if self.last_image is None else self.last_image.frame_id,
                    observation_chart_road_id=None if self.last_image is None else self.last_image.road_id,
                    qualified_for_control=False, road_membership_verified=False,
                    station_uncertainty_model=self.joint_settings.station_uncertainty_model)

    def reframe(self, connection_id, *, source_window, destination_window, reverse=False):
        candidate = deepcopy(self)
        j = candidate._reframe(connection_id, source_window=source_window, destination_window=destination_window, reverse=reverse)
        self.__dict__.update(candidate.__dict__)
        return j

    def _reframe(self, connection_id, *, source_window, destination_window, reverse):
        connection = self.network.topology.connections[connection_id]
        from_id, to_id = (connection.to_road, connection.from_road) if reverse else (connection.from_road, connection.to_road)
        from_station, to_station = (connection.to_station_m, connection.from_station_m) if reverse else (connection.from_station_m, connection.to_station_m)
        if from_id != self.road_id or self.last_image is None:
            raise ValueError('Explicit matching connection and existing camera state required')
        age = self.motion.time_s - self.last_image.time_s
        if age > self.settings.max_unobserved_s:
            raise ValueError('Coordinate changes cannot renew an expired image')
        source = self.network.curves[self.road_id]; target = self.network.curves[to_id]
        lo, hi = source.validate_window(source_window)
        radius = 3 * math.sqrt(self.effective_covariance()[0, 0])
        if not lo <= from_station <= hi or not lo <= self.mean[0] - radius <= self.mean[0] + radius <= hi or not source.smooth_support(self.mean[0], radius):
            raise ValueError('Source joint uncertainty leaves the smooth declared chart')
        target_mean, j = chart_transform(self.network, self.road_id, to_id, self.mean, destination_window)
        station, offset = target_mean[:2]
        before = self.snapshot(); transformed = j @ before['covariance'] @ j.T
        rad = 3 * math.sqrt(transformed[0, 0]); tlo, thi = target.validate_window(destination_window)
        if not tlo <= to_station <= thi or not tlo <= station - rad <= station + rad <= thi or not target.smooth_support(station, rad):
            raise ValueError('Destination joint uncertainty leaves the smooth declared chart')
        for curve, s, d, p in ((source, self.mean[0], self.mean[1], before['covariance']), (target, station, offset, transformed)):
            kappa = curve.frame(s).curvature_left_per_m; radius_d = 3 * math.sqrt(p[1, 1])
            if min(1 + kappa * (d - radius_d), 1 + kappa * (d + radius_d)) <= 1e-6:
                raise ValueError('Joint uncertainty includes a folded chart')
        self.mean[:2] = [station, offset]; self.p = covariance(j @ self.p @ j.T)
        self.road_id = to_id; self.motion = self._map_motion(self.motion, self.mean)
        after = self.snapshot()
        if not np.allclose(after['covariance'], transformed, atol=1e-9, rtol=1e-9):
            raise ValueError('Persistent floor or joint cross terms lost during chart change')
        self.history.append(dict(connection_id=connection_id, reverse=reverse, time_s=self.motion.time_s,
                                 observation_time_s=self.last_image.time_s, observation_frame_id=self.last_image.frame_id,
                                 road_membership_verified=False, qualified_for_control=False))
        return j
