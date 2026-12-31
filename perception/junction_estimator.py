"""Causal moving junction image hypotheses; shadow use, no steering hook."""
from collections import deque
from copy import deepcopy
from dataclasses import replace
import math
import numpy as np

from perception.junction_association import JunctionBoundaryAssociator
from perception.junction_state import JointLaneStateObserver
from perception.lane_association import AssociationPrior
from perception.lane_estimator import ImageNoise
from perception.lane_geometry import MapContext, fit_lane
from perception.lane_state import MotionSample, ObserverSettings, wrap_angle
from control.sideslip_plant import SideslipLead


class JunctionLaneEstimator:
    def __init__(self, visible_map, road_id, spawn_lane, joint_settings, settings=None, noise=None):
        self.map, self.road_id, self.spawn_lane = visible_map, road_id, spawn_lane
        self.settings, self.noise = settings or ObserverSettings(), noise or ImageNoise()
        self.joint_settings = joint_settings
        self.associator = JunctionBoundaryAssociator(visible_map)
        self.sensors = deque(maxlen=512)
        self.observer = None
        self.last_seen_image = None
        self.last_result = None
        self.last_reason = 'initial_absence'
        self._lead = SideslipLead()
        self._prediction_cache = {}

    def add_sensor(self, sensor, station=None):
        sensor.validate()
        if station is not None:
            station.validate()
        if station is not None and (sensor.time_s != station.time_s or sensor.unity_frame_count != station.frame_id or sensor.road_id != station.source_road_id):
            raise ValueError('Own sensor/localization identity mismatch')
        if self.sensors:
            previous = self.sensors[-1][0]
            if sensor.time_s < previous.time_s:
                raise ValueError('Out-of-order native own sample')
            if sensor.time_s == previous.time_s:
                return False
        self.sensors.append((sensor, station))
        self._prediction_cache.clear()
        return True

    def _motion(self, sensor):
        speed = sensor.speed_3d_mps  # this network's explicitly flat charts
        window = max(.25, self._lead.T(speed)) + self.settings.max_unobserved_s
        yaw = max([abs(s.yaw_rate_right_radps) for s, _ in self.sensors
                   if sensor.time_s - window <= s.time_s <= sensor.time_s] or [abs(sensor.yaw_rate_right_radps)])
        return MotionSample(sensor.time_s, speed, sensor.yaw_rate_right_radps, sensor.wheel_angle_left_rad,
                            0., 0., self.road_id, assistance=sensor.assistance, recent_abs_yaw_rate_radps=yaw)

    def _at(self, time_s):
        if time_s in self._prediction_cache:
            observer, gravity = self._prediction_cache[time_s]
            return deepcopy(observer), gravity
        available = [(s, l) for s, l in self.sensors if s.time_s <= time_s]
        if not available or time_s - available[-1][0].time_s > self.settings.max_unobserved_s:
            raise ValueError('No recent causal own-sensor/localization anchor')
        if self.observer is None:
            anchors = [(s, l) for s, l in available if l is not None]
            if not anchors:
                raise ValueError('No measured localization for first initialization')
            sensor, station = anchors[0]
            if sensor.speed_3d_mps > self.settings.standstill_velocity_bound_mps:
                raise ValueError('First initialization requires the registered stationary spawn')
            curve = self.map.network.curves[self.road_id]
            lane = list(curve.road.section(station.station_m).layout(station.station_m).values())[self.spawn_lane]
            # Only the first ever initialization uses configured spawn. A gap
            # or an unavailable image never reconstructs this prior later.
            mean = [station.station_m, lane[0], curve.frame(station.station_m).heading_right_rad, 0.]
            p = np.diag([station.sigma_m ** 2, (lane[1] / 6) ** 2, (.35 / 3) ** 2,
                         (max(sensor.speed_3d_mps, .005) * self.settings.initial_slip_sigma_rad) ** 2])
            self.observer = JointLaneStateObserver(self.map.network, self.road_id, mean, p,
                                                   self._motion(sensor), self.joint_settings, self.settings)
            # That datum already supplied the initial station and variance.
            # Mark its real epoch as consumed instead of conditioning it twice.
            self.observer.last_station = self.observer._last_seen_station = station
            self.observer.last_station_accepted = True
            self.observer.last_station_innovation_squared = 0.
        candidate = deepcopy(self.observer)
        if candidate.motion.time_s > time_s:
            raise ValueError('Requested epoch precedes the last accepted image state')
        for sensor, localization in available:
            if sensor.time_s < candidate.motion.time_s:
                continue
            candidate.advance(self._motion(sensor), measured_speed_step_s=sensor.fixed_delta_time_s)
            if localization is not None:
                candidate.observe_station(localization)
        if candidate.motion.time_s < time_s:
            candidate.advance(replace(candidate.motion, time_s=time_s))
        gravity = available[-1][0].gravity_up_body
        if len(self._prediction_cache) >= 4:
            self._prediction_cache.clear()
        self._prediction_cache[time_s] = (deepcopy(candidate), gravity)
        return candidate, gravity

    def _fixed_fit(self, evidence, calibration, gravity, observer, original, station):
        ids = original['observed_boundary_ids']
        curve = self.map.network.curves[observer.road_id]
        paths = {side: self.map.local_paths(bid, observer.road_id, station) if bid else () for side, bid in ids.items()}
        points = lambda side: np.concatenate(paths[side]) if paths[side] else None
        layout = list(curve.road.section(station).layout(station).values())
        context = MapContext(points('left'), points('right'), 0., min(v[1] for v in layout if v[1] > 0), ('same observed paint identity; conditional station sensitivity',))
        selected = evidence
        if ids['left'] is None:
            selected = replace(selected, rows_px=np.array([]), left_x_px=np.array([]),
                               right_rows_px=evidence.rows_px if evidence.right_rows_px is None else evidence.right_rows_px)
        if ids['right'] is None:
            selected = replace(selected, right_rows_px=np.array([]), right_x_px=np.array([]))
        radius = 3 * math.sqrt(observer.effective_covariance()[1, 1])
        bounds = (min(layout[0][0] - layout[0][1] / 2, observer.mean[1] - radius),
                  max(layout[-1][0] + layout[-1][1] / 2, observer.mean[1] + radius))
        fit = fit_lane(selected, calibration, context, gravity, allow_single_boundary=True,
                       initial_offset_right_m=original['offset_right_m'],
                       initial_heading_right_rad=wrap_angle(original['body_heading_world_right_rad'] - curve.frame(station).heading_right_rad),
                       offset_bounds=bounds,
                       include_uncertainty=True, clip_to_image=True, max_evaluations=20, centered_pose=True,analytic_pose_jacobian=True)
        if not fit['optimizer_success'] or fit['at_bound']:
            raise ValueError('Station sensitivity fit is unsupported or bounded')
        return np.array([fit['offset_right_m'], wrap_angle(fit['body_heading_right_rad'] + curve.frame(station).heading_right_rad)])

    def observe(self, evidence, calibration):
        if isinstance(evidence.frame_id, (bool, np.bool_)) or not isinstance(evidence.frame_id, (int, np.integer)):
            raise ValueError('Selected-image identity must be an integer')
        epoch, fid = float(evidence.capture_time_s), int(evidence.frame_id)
        if not math.isfinite(epoch) or epoch < 0 or fid < 0:
            raise ValueError('Invalid selected native image epoch/identity')
        if self.last_seen_image is not None:
            t, i = self.last_seen_image
            if epoch < t or fid < i:
                raise ValueError('Out-of-order image')
            if epoch == t or fid == i:
                self.last_reason = 'duplicate_image_not_fused'
                return False
        self.last_seen_image = epoch, fid
        try:
            observer, gravity = self._at(epoch)
            p = observer.effective_covariance()
            prior = AssociationPrior(observer.mean[1], observer.mean[2], math.sqrt(p[1, 1]), math.sqrt(p[2, 2]))
            result = self.associator.fit(evidence, calibration, observer.road_id, observer.mean[0], gravity, prior,
                                         retain_partial_identity_pose=True)
            self.last_result = result
            fits = result['candidates'] or result['partial_pose_candidates']
            hypotheses = []
            for fit in fits:
                try:
                    # No independent image estimate of station is invented.
                    # Couple the conditional image fit through its actual ds
                    # sensitivity; longitudinally invariant paint gives Hs=0.
                    step = .01
                    high = self._fixed_fit(evidence, calibration, gravity, observer, fit, observer.mean[0] + step)
                    low = self._fixed_fit(evidence, calibration, gravity, observer, fit, observer.mean[0] - step)
                    delta = high - low; delta[1] = wrap_angle(delta[1]); sensitivity = delta / (2 * step)
                    h = np.array([[-sensitivity[0], 1., 0., 0.], [-sensitivity[1], 0., 1., 0.]])
                    r = np.array(fit['jacobian_covariance_unit_px']) * max(self.noise.pixel_sigma_floor_px, fit['residual_sigma_px']) ** 2
                    r += np.diag([self.noise.position_sigma_m ** 2, self.noise.heading_sigma_rad ** 2])
                    hypotheses.append(dict(measurement=[fit['offset_right_m'], fit['body_heading_world_right_rad']], jacobian=h,
                                           covariance=r, observed_boundary_ids=fit['observed_boundary_ids'],
                                           observed_boundary_sides=fit['observed_boundary_sides'],
                                           unresolved_boundary_sides=fit.get('unresolved_boundary_sides', []),
                                           image_chart_road_id=observer.road_id, image_station_m=float(observer.mean[0]),
                                           station_sensitivity=sensitivity, image_frame_id=fid, image_time_s=epoch))
                except ValueError:
                    continue
            accepted = observer.observe_images(epoch, fid, hypotheses, identity_unique=result['available'])
            self.observer = observer
            self._prediction_cache.clear()
            self.last_reason = observer.reason
            return accepted
        except ValueError as error:
            self.last_reason = str(error)
            return False

    def snapshot(self, time_s):
        try:
            observer, _ = self._at(time_s)
            result = observer.snapshot()
            result['image_reason'] = self.last_reason
            state = result['state']
            result['localization_age_s'] = None if observer.last_station is None else time_s - observer.last_station.time_s
            result['last_localization_accepted'] = observer.last_station_accepted
            result['localization_innovation_squared'] = observer.last_station_innovation_squared
            horizon = max(.25, self._lead.T(observer.motion.speed_horizontal_mps))
            result['position_bound_3sigma_m'] = 3 * math.sqrt(result['covariance'][1, 1])
            result['heading_displacement_bound_3sigma_m'] = None if state is None else 3 * observer.motion.speed_horizontal_mps * (horizon + state.measurement_age_s) * state.course_heading_sigma_rad
            result['delivery_reserve_m'] = .05
            result['clearance_with_delivery_3sigma_m'] = None if state is None else state.clearance_uncertainty_3sigma_m + .05
            result['local_candidate_eligible'] = bool(state is not None and state.course_observable and
                result['localization_age_s'] is not None and result['localization_age_s'] <= self.settings.max_unobserved_s and
                result['position_bound_3sigma_m'] <= .10 and result['heading_displacement_bound_3sigma_m'] <= .10 and result['clearance_with_delivery_3sigma_m'] <= .30)
            if result['localization_age_s'] is None or result['localization_age_s'] > self.settings.max_unobserved_s:
                result['reason'] = 'localization_age_exceeded'
            return result
        except ValueError as error:
            return dict(time_s=time_s, state=None, pose_available=False, local_candidate_eligible=False,
                        reason=str(error), qualified_for_control=False, road_membership_verified=False)

    def reframe(self, connection_id, time_s, *, source_window, destination_window, reverse=False):
        observer, _ = self._at(time_s)
        j = observer.reframe(connection_id, source_window=source_window, destination_window=destination_window, reverse=reverse)
        self.observer = observer; self.road_id = observer.road_id
        self._prediction_cache.clear()
        return j
