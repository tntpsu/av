"""Research shadow lane-state observer. No controller or truth-state inputs.

Uncertainty is a provisional model, not calibrated coverage. Every result is
explicitly unqualified for control. See the perception lane-feedback plan.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import expm

from control.sideslip_plant import NEUTRAL_BICYCLE_2026_11_13, SideslipLead


BICYCLE_MIN_SPEED_MPS = .5


def wrap_angle(value: float) -> float:
    return (float(value) + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class MotionSample:
    time_s: float
    speed_horizontal_mps: float
    yaw_rate_right_radps: float
    wheel_angle_left_rad: float
    map_heading_right_rad: float
    map_curvature_left_per_m: float
    road_id: str
    clock_domain: str = 'unity_simulation'
    assistance: tuple[str, ...] = ()
    recent_abs_yaw_rate_radps: float = 0.

    def validate(self):
        values = (self.time_s, self.speed_horizontal_mps, self.yaw_rate_right_radps,
                  self.wheel_angle_left_rad, self.map_heading_right_rad, self.map_curvature_left_per_m,
                  self.recent_abs_yaw_rate_radps)
        if not all(math.isfinite(v) for v in values) or self.time_s < 0 or self.speed_horizontal_mps < 0 or self.recent_abs_yaw_rate_radps < 0:
            raise ValueError('Motion sample must be finite with nonnegative time/speed')
        if self.clock_domain != 'unity_simulation' or not self.road_id:
            raise ValueError('Motion sample needs an explicit simulation clock and road identity')


@dataclass(frozen=True)
class LaneObservation:
    time_s: float
    frame_id: int
    road_offset_right_m: float
    body_heading_world_right_rad: float
    position_sigma_m: float
    heading_sigma_rad: float
    road_id: str
    association_id: str
    capture_alignment_verified: bool
    clock_domain: str = 'unity_simulation'
    assistance: tuple[str, ...] = ()
    position_heading_cov_m_rad: float = 0.

    def validate(self):
        values = (self.time_s, self.road_offset_right_m, self.body_heading_world_right_rad,
                  self.position_sigma_m, self.heading_sigma_rad, self.position_heading_cov_m_rad)
        if abs(self.position_heading_cov_m_rad) >= self.position_sigma_m * self.heading_sigma_rad:
            raise ValueError('Image covariance must be positive definite')
        if not all(math.isfinite(v) for v in values) or self.time_s < 0 or min(self.position_sigma_m, self.heading_sigma_rad) <= 0:
            raise ValueError('Image lane observation and positive uncertainties must be finite')
        if self.clock_domain != 'unity_simulation' or not self.road_id or not self.association_id or self.frame_id < 0:
            raise ValueError('Image lane observation needs clock/frame/road/association identity')


@dataclass(frozen=True)
class ObserverSettings:
    lateral_accel_noise_mps2_per_sqrt_hz: float = 0.12 * 9.80665
    gyro_noise_radps_per_sqrt_hz: float = .01
    initial_slip_sigma_rad: float = .2
    max_unobserved_s: float = .2
    integration_step_s: float = .02
    innovation_squared_limit: float = 25.
    calibration_map_margin_m: float = .05
    position_uncertainty_floor_m: float = 0.
    body_uncertainty_floor_rad: float = 0.
    course_uncertainty_floor_rad: float = 0.
    course_lateral_velocity_uncertainty_floor_mps: float = 0.
    course_lateral_velocity_yaw_gain_m: float = 0.
    standstill_velocity_bound_mps: float = 0.
    uncertainty_model: str = 'provisional_research_priors'

    def __post_init__(self):
        floors = ('position_uncertainty_floor_m', 'body_uncertainty_floor_rad', 'course_uncertainty_floor_rad', 'course_lateral_velocity_uncertainty_floor_mps', 'course_lateral_velocity_yaw_gain_m', 'standstill_velocity_bound_mps')
        for name, value in vars(self).items():
            if name == 'uncertainty_model':
                if not isinstance(value, str) or not value:
                    raise ValueError('Uncertainty model requires an explicit label')
            elif not math.isfinite(value) or (value < 0 if name in floors else value <= 0):
                raise ValueError('Observer priors must be positive and finite, with nonnegative calibrated floors')


@dataclass(frozen=True)
class LaneState:
    time_s: float
    observation_time_s: float
    observation_frame_id: int
    measurement_age_s: float
    road_offset_right_m: float
    body_heading_world_right_rad: float
    course_heading_world_right_rad: float
    body_heading_reference_right_rad: float
    course_heading_reference_right_rad: float
    lateral_velocity_body_left_mps: float
    position_sigma_m: float
    body_heading_sigma_rad: float
    course_heading_sigma_rad: float
    clearance_uncertainty_3sigma_m: float
    clearance_budget_met: bool
    observation_freshness: str
    course_observable: bool
    capture_alignment_verified: bool
    association_id: str
    assistance: tuple[str, ...]
    uncertainty_model: str = 'provisional_research_priors'
    qualified_for_control: bool = False


@dataclass(frozen=True)
class LaneStateResult:
    state: LaneState | None
    reason: str
    observation_accepted: bool = False
    innovation_squared: float | None = None


def _dynamics(state, sample):
    d, body_yaw, vy_left = state
    speed = sample.speed_horizontal_mps
    if speed < BICYCLE_MIN_SPEED_MPS:
        return np.array([0., sample.yaw_rate_right_radps, 0.])
    vx = math.sqrt(max(speed * speed - vy_left * vy_left, .25))
    beta = math.atan2(vy_left, vx)
    course = body_yaw - beta - sample.map_heading_right_rad
    c = NEUTRAL_BICYCLE_2026_11_13
    r_left = -sample.yaw_rate_right_radps
    force_front = c.Cf * (sample.wheel_angle_left_rad - (vy_left + c.lf * r_left) / vx)
    force_rear = c.Cr * (-(vy_left - c.lr * r_left) / vx)
    vy_dot = (force_front + force_rear) / c.m - vx * r_left
    return np.array([speed * math.sin(course), sample.yaw_rate_right_radps, vy_dot])


def _rk4(state, sample, dt):
    k1 = _dynamics(state, sample)
    k2 = _dynamics(state + .5 * dt * k1, sample)
    k3 = _dynamics(state + .5 * dt * k2, sample)
    k4 = _dynamics(state + dt * k3, sample)
    return state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def _interpolate(a, b, fraction, time_s):
    def blend(name):
        return getattr(a, name) + fraction * (getattr(b, name) - getattr(a, name))
    return MotionSample(time_s, blend('speed_horizontal_mps'), blend('yaw_rate_right_radps'),
                        blend('wheel_angle_left_rad'), a.map_heading_right_rad + fraction * wrap_angle(b.map_heading_right_rad - a.map_heading_right_rad),
                        blend('map_curvature_left_per_m'), a.road_id, assistance=tuple(sorted(set(a.assistance + b.assistance))),
                        recent_abs_yaw_rate_radps=max(a.recent_abs_yaw_rate_radps,b.recent_abs_yaw_rate_radps))


class LaneStateObserver:
    def __init__(self, settings: ObserverSettings | None = None):
        self.settings = settings or ObserverSettings()
        self._lead = SideslipLead()
        self._controller_feedback_blocked_reason = None
        self.reset('initial_absence')

    def reset(self, reason='explicit_reset'):
        self._x = self._p = self._motion = self._observation = None
        self._reason = reason
        self._assistance = ()
        self._active_association_id = None
        self._handoff_pending_image = False
        self._frame_handoff_history = ()

    def _propagate(self, state, covariance, first, last):
        duration = last.time_s - first.time_s
        count = max(1, math.ceil(duration / self.settings.integration_step_s))
        dt = duration / count
        state, covariance = state.copy(), covariance.copy()
        for step in range(count):
            sample = _interpolate(first, last, (step + .5) / count, first.time_s + (step + .5) * dt)
            midpoint = _rk4(state, sample, dt / 2)
            jacobian = np.empty((3, 3))
            for j in range(3):
                perturbation = np.zeros(3)
                perturbation[j] = 1e-5
                jacobian[:, j] = (_dynamics(midpoint + perturbation, sample) - _dynamics(midpoint - perturbation, sample)) / 2e-5
            state = _rk4(state, sample, dt)
            density = np.diag([0., self.settings.gyro_noise_radps_per_sqrt_hz ** 2,
                               self.settings.lateral_accel_noise_mps2_per_sqrt_hz ** 2])
            van_loan = np.block([[jacobian, density], [np.zeros((3, 3)), -jacobian.T]])
            transition = expm(van_loan * dt)
            f = transition[:3, :3]
            q = transition[:3, 3:] @ f.T
            covariance = f @ covariance @ f.T + q
            covariance = .5 * (covariance + covariance.T)
        state[1] = wrap_angle(state[1])
        if not np.isfinite(state).all() or not np.isfinite(covariance).all():
            raise ValueError('Motion propagation became nonfinite')
        return state, covariance

    def _propagate_history(self, state, covariance, first, last, history):
        previous = first
        for sample in history:
            sample.validate()
            if sample.road_id != first.road_id or not previous.time_s < sample.time_s <= last.time_s:
                raise ValueError('Motion history must be ordered, causal and in the same road frame')
            state, covariance = self._propagate(state, covariance, previous, sample)
            previous = sample
        state, covariance = self._propagate(state, covariance, previous, last)
        return self._standstill_bound(state, covariance, last)

    def _standstill_bound(self, state, covariance, motion):
        threshold = self.settings.standstill_velocity_bound_mps
        if threshold <= 0 or motion.speed_horizontal_mps > threshold:
            return state, covariance
        state, covariance = state.copy(), covariance.copy()
        # An ideal own scalar-speed magnitude bounds every velocity component.
        # This is not a heading/course/GT-slip measurement. Retain 5mm/s
        # numerical resolution and the full measured-speed bound at creep.
        state[2] = 0.
        bound_sigma = max(motion.speed_horizontal_mps, .005) / 3
        covariance[2, :] = covariance[:, 2] = 0.
        covariance[2, 2] = bound_sigma ** 2
        return state, covariance

    def _history_covers(self, first, last, history):
        samples = (first,) + tuple(history) + (last,)
        return all(a.road_id == b.road_id and 0 <= b.time_s - a.time_s <= self.settings.max_unobserved_s + 1e-9
                   for a, b in zip(samples, samples[1:]))

    @staticmethod
    def _image_covariance(observation):
        return np.array([[observation.position_sigma_m ** 2, observation.position_heading_cov_m_rad],
                         [observation.position_heading_cov_m_rad, observation.heading_sigma_rad ** 2]])

    def update(self, motion: MotionSample, observation: LaneObservation | None = None, *, motion_history=(), allow_reacquisition=False):
        motion.validate()
        duplicate = False
        if observation is not None:
            observation.validate()
            if self._observation is not None and (observation.road_id == self._observation.road_id or self._frame_handoff_history):
                if observation.frame_id < self._observation.frame_id:
                    raise ValueError('Out-of-order image cannot overwrite the current state')
                if observation.frame_id == self._observation.frame_id:
                    duplicate, observation = True, None
        if observation is not None:
            if abs(observation.time_s - motion.time_s) > 1e-7 or observation.road_id != motion.road_id:
                raise ValueError('Image and motion must share an explicit observation epoch and road')
        if self._motion is not None:
            if motion.time_s < self._motion.time_s:
                raise ValueError('Out-of-order motion is not a new measurement')
            if (motion.road_id != self._motion.road_id or
                    motion.time_s - self._motion.time_s > self.settings.max_unobserved_s and
                    not (allow_reacquisition and self._history_covers(self._motion, motion, motion_history))):
                self.reset('road_change_or_time_gap')
            elif observation is not None and motion.time_s - self._observation.time_s > self.settings.max_unobserved_s and not allow_reacquisition:
                self.reset('image_reacquisition_after_gap')
        if self._x is None:
            if observation is None:
                self._reason = 'no_image_state'
                return LaneStateResult(None, self._reason)
            self._x = np.array([observation.road_offset_right_m, observation.body_heading_world_right_rad, 0.])
            self._p = np.diag([observation.position_sigma_m ** 2, observation.heading_sigma_rad ** 2,
                               (max(motion.speed_horizontal_mps, .5) * self.settings.initial_slip_sigma_rad) ** 2])
            self._p[:2, :2] = self._image_covariance(observation)
            self._x, self._p = self._standstill_bound(self._x, self._p, motion)
            self._observation = observation
            self._active_association_id = observation.association_id
            self._motion = motion
            self._assistance = tuple(sorted(set(motion.assistance + observation.assistance)))
            self._reason = 'image_initialized_course_uncertain'
            return LaneStateResult(self._state(self._x, self._p, motion), self._reason, True)
        x, p = self._propagate_history(self._x, self._p, self._motion, motion, motion_history)
        accepted, innovation_squared = False, None
        reason = 'duplicate_image_not_reused' if duplicate else 'motion_only'
        if observation is not None:
            if observation.frame_id < self._observation.frame_id or observation.time_s < self._observation.time_s:
                raise ValueError('Out-of-order image cannot overwrite the current state')
            if observation.frame_id == self._observation.frame_id:
                reason = 'duplicate_image_not_reused'
            elif observation.time_s <= self._observation.time_s:
                raise ValueError('New frame identity cannot reuse an observation epoch')
            elif observation.association_id != self._active_association_id:
                self.reset('unqualified_boundary_association_change')
                return LaneStateResult(None, self._reason)
            else:
                residual = np.array([observation.road_offset_right_m - x[0], wrap_angle(observation.body_heading_world_right_rad - x[1])])
                h = np.array([[1., 0., 0.], [0., 1., 0.]])
                r = self._image_covariance(observation)
                s = h @ p @ h.T + r
                innovation_squared = float(residual @ np.linalg.solve(s, residual))
                if innovation_squared <= self.settings.innovation_squared_limit:
                    gain = np.linalg.solve(s, h @ p).T
                    x = x + gain @ residual
                    x[1] = wrap_angle(x[1])
                    a = np.eye(3) - gain @ h
                    p = a @ p @ a.T + gain @ r @ gain.T
                    self._observation = observation
                    self._active_association_id = observation.association_id
                    self._handoff_pending_image = False
                    accepted, reason = True, 'image_updated'
                    self._assistance = tuple(sorted(set(self._assistance + observation.assistance)))
                else:
                    reason = 'image_innovation_rejected'
        x, p = self._standstill_bound(x, p, motion)
        self._x, self._p, self._motion = x, .5 * (p + p.T), motion
        self._assistance = tuple(sorted(set(self._assistance + motion.assistance)))
        self._reason = reason
        state = self._state(x, p, motion)
        return LaneStateResult(state, reason if state is not None else 'observation_age_exceeded', accepted, innovation_squared)

    def association_moments(self, time_s, *, motion_history=(), max_age_s=1.):
        if (self._motion is None or not math.isfinite(time_s) or time_s < self._motion.time_s or
                not 0 < max_age_s <= 1. or time_s - self._observation.time_s > max_age_s):
            raise ValueError('Association-only propagation outside its bounded observation interval')
        history = tuple(motion_history)
        m = history[-1] if history else self._motion
        if m.time_s > time_s:
            raise ValueError('Future own motion cannot support association')
        dt = time_s - m.time_s
        station_rate = m.speed_horizontal_mps / max(.2, 1 + m.map_curvature_left_per_m * self._x[0])
        future = MotionSample(time_s, m.speed_horizontal_mps, m.yaw_rate_right_radps, m.wheel_angle_left_rad,
            m.map_heading_right_rad - m.map_curvature_left_per_m * station_rate * dt,
            m.map_curvature_left_per_m, m.road_id, assistance=m.assistance,
            recent_abs_yaw_rate_radps=m.recent_abs_yaw_rate_radps)
        if not self._history_covers(self._motion, future, history):
            raise ValueError('Association requires continuous causal own-sensor history')
        x, p = self._propagate_history(self._x, self._p, self._motion, future, history)
        return x, p, future

    def predict(self, time_s: float, *, motion_history=()):
        if not math.isfinite(time_s) or time_s < 0 or self._motion is not None and time_s < self._motion.time_s:
            raise ValueError('Prediction time must be finite and not precede the state')
        if self._x is None:
            return LaneStateResult(None, self._reason)
        if time_s - self._observation.time_s > self.settings.max_unobserved_s:
            return LaneStateResult(None, 'observation_age_exceeded')
        history = tuple(motion_history)
        m = history[-1] if history else self._motion
        if m.time_s > time_s:
            raise ValueError('Future motion is unavailable at prediction time')
        dt = time_s - m.time_s
        station_rate = m.speed_horizontal_mps / max(.2, 1 + m.map_curvature_left_per_m * self._x[0])
        future = MotionSample(time_s, m.speed_horizontal_mps, m.yaw_rate_right_radps, m.wheel_angle_left_rad,
                              m.map_heading_right_rad - m.map_curvature_left_per_m * station_rate * dt,
                              m.map_curvature_left_per_m, m.road_id, assistance=m.assistance,
            recent_abs_yaw_rate_radps=m.recent_abs_yaw_rate_radps)
        x, p = self._propagate_history(self._x, self._p, self._motion, future, history)
        return LaneStateResult(self._state(x, p, future), 'nonmutating_command_prediction')

    def _state(self, x, p, motion):
        if self._handoff_pending_image:
            return None
        age = motion.time_s - self._observation.time_s
        if age > self.settings.max_unobserved_s + 1e-9:
            return None
        speed = motion.speed_horizontal_mps
        vx = math.sqrt(max(speed * speed - x[2] * x[2], .25))
        beta = math.atan2(x[2], vx) if speed >= .5 else 0.
        gradient = np.array([0., 1., -1 / vx if speed >= .5 else 0.])
        # Bicycle mismatch creates a persistent lateral-velocity bias during
        # turns. Preserve its causal recent-gyro envelope through reversals;
        # repeated images cannot average this calibrated systematic term away.
        velocity_floor = (self.settings.course_lateral_velocity_uncertainty_floor_mps +
                          self.settings.course_lateral_velocity_yaw_gain_m *
                          max(abs(motion.yaw_rate_right_radps), motion.recent_abs_yaw_rate_radps))
        course_sigma = max(math.sqrt(max(0., float(gradient @ p @ gradient))), self.settings.course_uncertainty_floor_rad,
                           velocity_floor / max(speed, .5))
        position_sigma = max(math.sqrt(max(0., float(p[0, 0]))), self.settings.position_uncertainty_floor_m)
        horizon = max(.25, self._lead.T(speed)) + age
        uncertainty = float(3 * position_sigma + 3 * speed * horizon * course_sigma + self.settings.calibration_map_margin_m)
        return LaneState(motion.time_s, self._observation.time_s, self._observation.frame_id, age, float(x[0]), wrap_angle(x[1]),
                         wrap_angle(x[1] - beta), wrap_angle(x[1] - motion.map_heading_right_rad),
                         wrap_angle(x[1] - beta - motion.map_heading_right_rad), float(x[2]), position_sigma,
                         max(math.sqrt(max(0., float(p[1, 1]))), self.settings.body_uncertainty_floor_rad), course_sigma, uncertainty, bool(uncertainty <= .30),
                         'fresh' if age < 1e-7 else 'propagated', bool(speed >= 2.), self._observation.capture_alignment_verified,
                         self._active_association_id, self._assistance, uncertainty_model=self.settings.uncertainty_model)
