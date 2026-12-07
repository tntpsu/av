"""One causal camera lane estimate for camera and inter-frame consumers.

Static map geometry/localization and simulated own sensors remain declared
assistance. No perfect lane offset, absolute yaw or physical lane is accepted.
Local candidate eligibility is distinct from a closed-loop release approval.
"""
from collections import deque
from dataclasses import asdict, dataclass
import math
import numpy as np

from perception.lane_association import AssociationPrior, BoundaryAssociator, TemporalBoundaryAssociator, LaneMap
from perception.lane_inputs import LaneSensorSample
from perception.lane_state import LaneObservation, LaneStateObserver, MotionSample, ObserverSettings


@dataclass(frozen=True)
class ImageNoise:
    position_sigma_m: float = .05
    heading_sigma_rad: float = .01
    pixel_sigma_floor_px: float = 1.

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError('Image noise must be finite and positive')


class CameraLaneEstimator:
    def __init__(self, lane_map: LaneMap, road_id: str, spawn_lane: int,
                 settings: ObserverSettings | None = None, noise: ImageNoise | None = None, *, retain_boundary_identity=False, enforce_physical_allocations=False,
                 delivery_horizon_s=0., delivery_lateral_accel_bound_mps2=0.):
        if not road_id or not 0 <= spawn_lane < lane_map.lanes:
            raise ValueError('Explicit road and configured spawn lane required')
        if (not math.isfinite(delivery_horizon_s) or not 0 <= delivery_horizon_s <= .2 or
                not math.isfinite(delivery_lateral_accel_bound_mps2) or delivery_lateral_accel_bound_mps2 < 0):
            raise ValueError('Invalid explicit delivery uncertainty envelope')
        self.enforce_physical_allocations = bool(enforce_physical_allocations)
        self.delivery_horizon_s = float(delivery_horizon_s)
        self.delivery_uncertainty_m = .5 * delivery_lateral_accel_bound_mps2 * delivery_horizon_s ** 2
        if self.delivery_uncertainty_m > .05:
            raise ValueError('Delivery envelope exceeds unchanged 0.05m allocation')
        self.map, self.road_id, self.spawn_lane = lane_map, road_id, spawn_lane
        self.observer = LaneStateObserver(settings)
        self.noise = noise or ImageNoise()
        self.associator = (TemporalBoundaryAssociator(lane_map) if retain_boundary_identity else BoundaryAssociator(lane_map))
        self.reset('initial_absence')

    def reset(self, reason='explicit_reset'):
        self.observer.reset(reason)
        self.sensors = deque(maxlen=512)
        self.last_image_time = self.last_image_id = None
        self.associator.last_observed_ids = None
        if hasattr(self.associator, 'last_capture_time'):
            self.associator.last_capture_time = None
        self.last_observed_ids = None
        self.last_inferred_sides = []
        self.last_image_reason = reason
        self.last_fit = None
        self.last_sensor_hold_age_s = None

    def add_sensor(self, sample: LaneSensorSample):
        sample.validate()
        if sample.road_id != self.road_id:
            raise ValueError('Road change requires an explicit estimator reset/reconstruction')
        if self.sensors and sample.time_s < self.sensors[-1].time_s:
            raise ValueError('Out-of-order sensor sample')
        if self.sensors and sample.time_s == self.sensors[-1].time_s:
            # Another render callback at the same physics epoch is not a new
            # observation. Preserve the first causally available sensor values.
            return False
        self.sensors.append(sample)
        return True

    def _at(self, time_s):
        anchors = [s for s in self.sensors if s.time_s <= time_s and s.road_id == self.road_id]
        if not anchors:
            raise ValueError('No causal own-sensor/map anchor')
        sample = anchors[-1]
        age = time_s - sample.time_s
        if age > self.observer.settings.max_unobserved_s + 1e-9:
            raise ValueError('Own-sensor hold age exceeded')
        d = (float(self.observer._x[0]) if self.observer._x is not None
             else self.map.lane_center(self.spawn_lane))
        _, _, grade = self.map.frame(sample.station_plan_m)
        speed = sample.speed_3d_mps / math.sqrt(1 + grade * grade)
        _, kappa = self.map.heading_curvature(sample.station_plan_m)
        station = self.map.station(sample.station_plan_m + speed * age / max(.2, 1 + kappa * d))
        heading, curvature = self.map.heading_curvature(station)
        # Same physical lead horizon used in clearance, plus the maximum
        # unobserved interval. Future sensors must not shrink or enlarge an
        # earlier capture's systematic uncertainty.
        window = max(.25, self.observer._lead.T(speed)) + self.observer.settings.max_unobserved_s
        recent_yaw = max(abs(s.yaw_rate_right_radps) for s in self.sensors
                         if s.time_s <= time_s and (s.time_s >= time_s - window or s is sample))
        motion = MotionSample(time_s, speed, sample.yaw_rate_right_radps,
                              sample.wheel_angle_left_rad, heading, curvature,
                              self.road_id, assistance=sample.assistance +
                              ('causal held own sensors; map-aligned station extrapolation',),
                              recent_abs_yaw_rate_radps=recent_yaw)
        return motion, station, sample.gravity_up_body, age

    def _history(self, start, end):
        return tuple(self._at(s.time_s)[0] for s in self.sensors if start < s.time_s < end and s.road_id == self.road_id)

    def _predict(self, time_s):
        if self.observer._motion is None:
            return self.observer.predict(time_s)
        history = self._history(self.observer._motion.time_s, time_s)
        # Include the sensor at the requested epoch; predict is nonmutating so
        # a subsequent delayed image can still update its earlier capture epoch.
        motion = self._at(time_s)[0]
        return self.observer.predict(time_s, motion_history=history + (motion,)
                                     if time_s > self.observer._motion.time_s else ())

    def observe(self, evidence, calibration):
        capture, fid = float(evidence.capture_time_s), int(evidence.frame_id)
        if not math.isfinite(capture) or capture < 0 or fid < 0:
            raise ValueError('Invalid selected-image identity/pose epoch')
        if self.last_image_id is not None:
            if fid < self.last_image_id or capture < self.last_image_time:
                raise ValueError('Out-of-order selected image')
            if fid == self.last_image_id or capture == self.last_image_time:
                self.last_image_reason = 'duplicate_image_or_physics_pose_not_fused'
                return False
        self.last_image_id, self.last_image_time = fid, capture
        try:
            motion, station, gravity, hold_age = self._at(capture)
            prior_state = self._predict(capture).state
            reacquiring = False
            if prior_state is None:
                if self.observer._observation is not None:
                    # Loss of association cannot be repaired by assuming that
                    # the car returned to its configured spawn lane.
                    history = self._history(self.observer._motion.time_s, capture)
                    history += (motion,) if capture > self.observer._motion.time_s else ()
                    x, p, _ = self.observer.association_moments(capture, motion_history=history)
                    prior = AssociationPrior(float(x[0]), float(x[1]),
                        max(math.sqrt(p[0, 0]), self.observer.settings.position_uncertainty_floor_m),
                        max(math.sqrt(p[1, 1]), self.observer.settings.body_uncertainty_floor_rad))
                    if 6 * prior.position_sigma_m >= self.map.lane_width_m or 6 * prior.heading_sigma_rad >= .35:
                        raise ValueError('Association lost; explicit reinitialization required')
                    reacquiring = True
                if not reacquiring:
                    prior = AssociationPrior(self.map.lane_center(self.spawn_lane),
                                         motion.map_heading_right_rad,
                                         self.map.lane_width_m / 6, .35 / 3)
            else:
                prior = AssociationPrior(prior_state.road_offset_right_m,
                                         prior_state.body_heading_world_right_rad,
                                         prior_state.position_sigma_m,
                                         prior_state.body_heading_sigma_rad)
            result = self.associator.fit(evidence, calibration, station, gravity, prior)
            if not result['available']:
                self.last_image_reason = result['reason']
                return False
            fit = result['pose']
            covariance = np.asarray(fit['jacobian_covariance_unit_px'], dtype=float)
            covariance *= max(self.noise.pixel_sigma_floor_px, fit['residual_sigma_px']) ** 2
            # Finite per-image model error does not vanish with more line pixels.
            covariance += np.diag([self.noise.position_sigma_m ** 2, self.noise.heading_sigma_rad ** 2])
            observation = LaneObservation(capture, fid, fit['offset_right_m'],
                fit['body_heading_world_right_rad'], math.sqrt(covariance[0, 0]),
                math.sqrt(covariance[1, 1]), self.road_id, 'road-frame:' + self.road_id,
                True, assistance=tuple(fit['assistance']),
                position_heading_cov_m_rad=float(covariance[0, 1]))
            start = self.observer._motion.time_s if self.observer._motion is not None else capture
            update = self.observer.update(motion, observation, motion_history=self._history(start, capture), allow_reacquisition=reacquiring)
            self.last_image_reason = update.reason
            if update.observation_accepted:
                self.last_fit = fit
                self.last_observed_ids = fit['observed_boundary_ids']
                self.last_inferred_sides = fit['inferred_boundary_sides']
                self.last_sensor_hold_age_s = hold_age
            return update.observation_accepted
        except ValueError as error:
            self.last_image_reason = str(error)
            return False

    def snapshot(self, time_s=None):
        if time_s is None:
            time_s = self.sensors[-1].time_s if self.sensors else 0.
        state, reason = None, 'no_own_sensor'
        hold_age = None
        try:
            motion, station, _, hold_age = self._at(time_s)
            prediction = self._predict(time_s)
            state, reason = prediction.state, prediction.reason
        except ValueError as error:
            reason = str(error)
        blocked = self.observer._controller_feedback_blocked_reason
        eligible = bool(state is not None and state.clearance_budget_met and state.capture_alignment_verified and not blocked)
        if blocked:
            reason = blocked
        position_bound = 3 * state.position_sigma_m if state else None
        heading_bound = (3 * motion.speed_horizontal_mps *
            (max(.25, self.observer._lead.T(motion.speed_horizontal_mps)) + state.measurement_age_s) *
            state.course_heading_sigma_rad) if state else None
        total_bound = state.clearance_uncertainty_3sigma_m + self.delivery_uncertainty_m if state else None
        if self.enforce_physical_allocations:
            eligible = bool(eligible and position_bound <= .10 and heading_bound <= .10 and total_bound <= .30)
        return dict(schema_version='camera_lane_estimate_v1', requested_source='camera_lane_map_context',
                    effective_source='camera_lane_map_context' if eligible else 'camera_lane_unavailable',
                    input_physics_time_s=time_s, state=asdict(state) if state else None,
                    own_horizontal_speed_mps=motion.speed_horizontal_mps if state else None,
                    position_bound_3sigma_m=position_bound, heading_displacement_bound_3sigma_m=heading_bound,
                    delivery_horizon_s=self.delivery_horizon_s, delivery_uncertainty_m=self.delivery_uncertainty_m,
                    clearance_with_delivery_3sigma_m=total_bound,
                    feedback_deadline_physics_s=min(time_s+self.delivery_horizon_s, state.observation_time_s+self.observer.settings.max_unobserved_s) if self.delivery_horizon_s and state else None,
                    reason=reason, image_reason=self.last_image_reason,
                    sensor_hold_age_s=hold_age, image_sensor_hold_age_s=self.last_sensor_hold_age_s,
                    association_method=self.last_fit.get('association_method', 'full_static_map_hypothesis_search') if self.last_fit else None,
                    observed_boundary_ids=self.last_observed_ids,
                    inferred_boundary_sides=self.last_inferred_sides,
                    physical_lane_index=self.map.containing_lane(state.road_offset_right_m) if state else None,
                    local_candidate_eligible=eligible, qualified_for_control=False,
                    assistance=list(state.assistance) if state else [],
                    uncertainty_model=self.observer.settings.uncertainty_model)
