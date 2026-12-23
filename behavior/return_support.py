"""Current measured source and existing return geometry, without authority.

The native clock, camera state/covariance and executed distance path share one
epoch. Future actuator/tracking uncertainty is deliberately not inferred from
this current-state observation or the nominal reference enclosure.
"""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math

import numpy as np

from av_stack.lane_change_reference import LaneChangePath, TwoPhaseReturnPath
from av_stack.lane_model import lane_center_offset
from behavior.coordinated_assessment import body_half_extents, geometry_bounds
from behavior.lane_change import abort_reachable, change_duration_s
from perception.junction_state import covariance
from physics_clock_contract import parse_physics_clock


CAMERA_FIELDS = ('schema_version', 'effective_source', 'local_candidate_eligible',
    'input_physics_time_s', 'feedback_deadline_physics_s', 'observation_time_s',
    'observation_frame_id', 'road_id', 'mean', 'covariance', 'own_horizontal_speed_mps',
    'privileged_lateral_feedback_used', 'state')
STATE_FIELDS = ('time_s', 'observation_time_s', 'observation_frame_id',
    'measurement_age_s', 'road_offset_right_m', 'body_heading_world_right_rad',
    'body_heading_reference_right_rad', 'course_heading_reference_right_rad',
    'lateral_velocity_body_left_mps', 'position_sigma_m', 'body_heading_sigma_rad',
    'course_heading_sigma_rad', 'course_observable', 'capture_alignment_verified',
    'uncertainty_model')


def capture_source(camera, raw, *, feedback_source=None):
    """Small immutable worker input; no geometry/forecast runs on this path."""
    camera = camera if isinstance(camera, dict) else {}
    source = {k: deepcopy(camera.get(k)) for k in CAMERA_FIELDS if k != 'state'}
    state = camera.get('state')
    source['state'] = ({k: deepcopy(state.get(k)) for k in STATE_FIELDS}
                       if isinstance(state, dict) else None)
    return dict(camera=source, active_lateral_feedback_source=feedback_source,
                unity_frame_count=raw.get('unityFrameCount'),
                physics_clock_json=raw.get('physicsClockJson'))


def number(value, name, *, minimum=-math.inf):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError('Invalid return source: ' + name)
    return float(value)


def _same(value, expected, name):
    if number(value, name) != expected:
        raise ValueError('Return source mismatch: ' + name)


def assess_source(source, motion, cfg):
    """Observe a current executed departure/return; never grant permission.

    Current intervals are marginal three-sigma boxes enclosing the joint
    ellipsoid, not hard physical guarantees. Cross terms remain in the source
    and in the projected course variance. The common geometry owner supplies
    continuous reference/body bounds. No future lateral model is claimed.
    """
    result = dict(schema='measured_return_source_v1', state='unavailable',
        command_authority=False, qualified_for_admission=False,
        future_lateral_dynamics_qualified=False,
        missing_qualification=['future_lateral_velocity_and_actuator_tracking_tube',
                               'actual_source_bound_cancellation_and_physical_return'])
    try:
        c = source['camera']; s = c['state']
        t = number(motion.time_s, 'motion epoch', minimum=0)
        frame = source['unity_frame_count']
        if type(frame) is not int or frame < 0:
            raise ValueError('Current native frame required')
        clock = parse_physics_clock(source['physics_clock_json'], expected_kind='vehicle',
                                    expected_unity_frame_count=frame)
        if clock.clock is None or not clock.clock.pose_clock_supported or clock.clock.physics_time_s != t:
            raise ValueError('Current direct body clock required')
        if (c['schema_version'] != 'camera_lane_estimate_v1'
                or c['effective_source'] != 'camera_lane_map_context'
                or c['local_candidate_eligible'] is not True
                or (c['privileged_lateral_feedback_used'] is not None
                    and c['privileged_lateral_feedback_used'] is not False)
                or not isinstance(c['road_id'], str) or not c['road_id']
                or not isinstance(s, dict) or s['course_observable'] is not True
                or s['capture_alignment_verified'] is not True
                or not isinstance(s['uncertainty_model'], str) or not s['uncertainty_model']):
            raise ValueError('Current camera-only lateral state required')
        if (c['privileged_lateral_feedback_used'] is not False
                and source.get('active_lateral_feedback_source') not in
                ('camera_lane_map_context', 'camera_lane_map_context_change_path')):
            raise ValueError('Actual camera reference owner required')
        _same(c['input_physics_time_s'], t, 'camera epoch')
        _same(s['time_s'], t, 'state epoch')
        deadline = number(c['feedback_deadline_physics_s'], 'deadline', minimum=t)
        image = number(c['observation_time_s'], 'image epoch', minimum=0)
        image_frame = c['observation_frame_id']
        if image > t or type(image_frame) is not int or image_frame < 0:
            raise ValueError('Causal image identity required')
        _same(s['observation_time_s'], image, 'state image epoch')
        if type(s['observation_frame_id']) is not int or s['observation_frame_id'] != image_frame:
            raise ValueError('State image identity differs')
        age = number(s['measurement_age_s'], 'image age', minimum=0)
        # Both values are subtraction results from the same physical clock.
        if not math.isclose(age, t-image, rel_tol=0, abs_tol=1e-12):
            raise ValueError('State image age differs')
        mean = c['mean']; raw_cov = c['covariance']
        if (not isinstance(mean, (list, tuple)) or len(mean) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in mean)
                or not isinstance(raw_cov, (list, tuple)) or len(raw_cov) != 4
                or any(not isinstance(row, (list, tuple)) or len(row) != 4
                       or any(type(v) not in (int, float) or not math.isfinite(v) for v in row)
                       for row in raw_cov)):
            raise ValueError('Complete typed joint state/covariance required')
        p = covariance(raw_cov)
        _same(mean[0], motion.station_m, 'station')
        for key, coordinate in [('road_offset_right_m', 1), ('body_heading_world_right_rad', 2),
                                ('lateral_velocity_body_left_mps', 3)]:
            _same(s[key], mean[coordinate], key)
        speed = number(c['own_horizontal_speed_mps'], 'horizontal speed', minimum=.5)
        _same(speed, motion.speed_mps, 'motion speed')
        if abs(mean[3]) >= speed:
            raise ValueError('Unsupported lateral/total speed')
        body = number(s['body_heading_reference_right_rad'], 'body heading')
        course = number(s['course_heading_reference_right_rad'], 'course heading')
        beta = math.atan2(mean[3], math.sqrt(speed*speed-mean[3]*mean[3]))
        delta = (body-beta-course+math.pi)%(2*math.pi)-math.pi
        if abs(delta) > 1e-12:
            raise ValueError('Body/course state inconsistent')
        position_sigma = max(math.sqrt(max(0., p[1,1])), number(s['position_sigma_m'], 'position sigma', minimum=0))
        body_sigma = max(math.sqrt(max(0., p[2,2])), number(s['body_heading_sigma_rad'], 'body sigma', minimum=0))
        vx = math.sqrt(speed*speed-mean[3]*mean[3])
        gradient = np.array([0., 0., 1., -1/vx])
        course_sigma = max(math.sqrt(max(0., float(gradient @ p @ gradient))),
                           number(s['course_heading_sigma_rad'], 'course sigma', minimum=0))
        angle = abs(body)+3*body_sigma
        course_lo, course_hi = course-3*course_sigma, course+3*course_sigma
        if angle >= math.pi/2 or not -math.pi/2 < course_lo <= course_hi < math.pi/2:
            raise ValueError('Forward aligned current state required')
        if (type(motion.lane_count) is not int or motion.lane_count < 2
                or type(motion.origin_lane) is not int or not 0 <= motion.origin_lane < motion.lane_count
                or type(motion.target_lane) is not int or not 0 <= motion.target_lane < motion.lane_count
                or number(motion.lane_width_m,'lane width',minimum=0) <= 0):
            raise ValueError('Supported origin lane required')
        path = motion.path
        if not isinstance(path, (LaneChangePath, TwoPhaseReturnPath)) or not path.active(motion.station_m):
            raise ValueError('Current active distance path required')
        # This helper is called only on the response model's straight root.
        origin_lane = path.to_lane if isinstance(path, TwoPhaseReturnPath) else path.from_lane
        origin = lane_center_offset(origin_lane, motion.lane_count, motion.lane_width_m)
        already_returning = isinstance(path, TwoPhaseReturnPath)
        if already_returning:
            ret = path; reachable = None; reference_clearance = None
        else:
            _, remaining = change_duration_s(cfg, motion.lane_width_m, speed, None)
            reachable, reference_clearance, _, ret = abort_reachable(cfg, path, motion.station_m,
                origin, origin_lane, motion.lane_width_m, max(speed, path.design_speed_mps), remaining, t=t)
        low, high, slope, _ = geometry_bounds(ret, motion.station_m, ret.u0+ret.length_m)
        _, reference_half = body_half_extents(cfg, slope, 3*position_sigma+cfg.abort_tracking_margin_m)
        _, current_half = body_half_extents(cfg, math.tan(angle), 3*position_sigma)
        path_state = asdict(path)
        identity = dict(time_s=t, unity_frame_count=frame, image_time_s=image,
            image_frame_id=image_frame, road_id=c['road_id'], mean=list(mean), covariance=raw_cov, path=path_state,
            measured_state=deepcopy(s), own_horizontal_speed_mps=speed,
            active_lateral_feedback_source=source.get('active_lateral_feedback_source'),
            feedback_deadline_physics_s=deadline, native_clock=asdict(clock.clock),
            lane_count=motion.lane_count,lane_width_m=motion.lane_width_m,planner_configuration=asdict(cfg))
        fingerprint = hashlib.sha256(json.dumps(identity,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
        result.update(state='current_source_observed', source_sha256=fingerprint,
            source=deepcopy(identity), feedback_deadline_physics_s=deadline,
            existing_return_selected=already_returning,
            current_lateral_speed_right_mps=speed*math.sin(course),
            current_lateral_speed_interval_3sigma_mps=[speed*math.sin(course_lo),speed*math.sin(course_hi)],
            current_body_interval_3sigma_m=[mean[1]-current_half,mean[1]+current_half],
            current_origin_body_clearance_3sigma_m=motion.lane_width_m/2-abs(mean[1]-origin)-current_half,
            measured_reference_offset_error_m=mean[1]-path.offset(motion.station_m),
            measured_reference_course_error_rad=course-path.heading_rad(motion.station_m),
            projected_course_sigma_rad=course_sigma,
            planner_reference_reachable=reachable,
            planner_reference_clearance_before_tracking_m=reference_clearance,
            nominal_return_body_interval_with_current_position_tube_m=[low-reference_half,high+reference_half],
            nominal_return_origin_clearance_m=motion.lane_width_m/2-max(abs(low-origin),abs(high-origin))-reference_half,
            return_path=asdict(ret), return_duration_at_design_speed_s=ret.duration_s,
            assumptions=['straight current root chart', 'current marginal three-sigma boxes are statistical support',
                         'reference enclosure uses current position uncertainty plus existing identified tracking reserve',
                         'future course/actuator/feedback uncertainty is not bounded by this observation'])
    except (ValueError, KeyError, TypeError, IndexError, OverflowError, np.linalg.LinAlgError) as error:
        result.update(reason=str(error))
    return result
