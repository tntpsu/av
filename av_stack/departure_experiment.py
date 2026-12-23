"""Independent, monitored development permission; never model qualification.

The native contract is audited at every physics step. Its configured velocity
limit is an operating assumption, not a proof about arbitrary PhysX impulses.
Any native violation invalidates the experiment; no new clamp repairs motion.
"""
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import struct

from av_stack.signal_experiment import base_identity
from behavior.characterization_clearance import BoundedBody, BodyBox, SpeedBox, assess_separation
from behavior.lane_change import change_duration_s
from behavior.response_observation import decode_observation

SCHEMA = 'response_departure_experiment_v1'
SCOPE = 'monitored_development_departure_no_model_authority'
KEYS = frozenset(('schema', 'partition', 'scope', 'case_id', 'track_sha256', 'surface_sha256',
    'domain_sha256', 'model_config_sha256', 'model_sources_sha256', 'native_tree',
    'origin_lane', 'target_lane', 'lane_count', 'start_time_s', 'end_time_s', 'horizon_s',
    'signal_start_time_s', 'signal_end_time_s', 'physics_step_s', 'maximum_own_speed_mps',
    'actor_speed_upper_mps', 'actor_lanes', 'own_body_length_m', 'actor_body_length_m',
    'body_width_m', 'own_station_error_m', 'actor_station_error_m'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError('Duplicate experiment member')
        value[key] = item
    return value


def f32_up(value):
    """Outward binary32 bound on the native scalar integration arithmetic."""
    if not finite_number(value) or value < 0:
        raise ValueError('Finite nonnegative native bound required')
    try:
        bits = struct.unpack('!I', struct.pack('!f', value))[0]
        rounded = struct.unpack('!f', struct.pack('!I', bits))[0]
        if rounded < value:
            rounded = struct.unpack('!f', struct.pack('!I', bits+1))[0]
    except (OverflowError, struct.error) as error:
        raise ValueError('Native bound overflow') from error
    if not math.isfinite(rounded):
        raise ValueError('Native bound overflow')
    return rounded


def idm_speed_ceiling(base, delta, acceleration, fixed_dt):
    # Above the largest preference the IDM acceleration cannot be positive.
    # A positive Euler step begins below it and adds at most a*dt. Include
    # native multiplication/addition rounding, without reading a truth mode.
    values = (base, delta, acceleration, fixed_dt)
    if any(not finite_number(v) or v < 0 for v in values) or min(base, acceleration, fixed_dt) <= 0:
        raise ValueError('Explicit constant-base IDM physical parameters required')
    return f32_up(f32_up(base+delta)+f32_up(acceleration*fixed_dt))


@dataclass
class DepartureExperiment:
    value: dict
    sha256: str
    committed: bool = False
    completed: bool = False
    last: dict = None

    def keep_program(self):
        from behavior.signal_program import DepartureSignalProgram
        v = self.value
        return DepartureSignalProgram(v['lane_count'], v['origin_lane'], v['target_lane'],
            ((v['signal_start_time_s'], v['target_lane']), (v['signal_end_time_s'], -1)), v['signal_end_time_s']+v['horizon_s'])

    def packet(self, runtime, owner, raw):
        p = self.packet_at(owner._camera_lane_snapshot, raw)
        if runtime.route.estimator.road_id != runtime.route.topology.root_road_id:
            raise ValueError('Fresh root-chart camera/control source required')
        return p

    def packet_at(self, camera, raw):
        v = self.value
        p = json.loads(raw.get('responseDepartureExperimentJson', ''), object_pairs_hook=unique_object)
        now = camera.get('input_physics_time_s')
        if (type(p) is not dict or p.get('schema') != 'native_departure_permission_v1'
                or p.get('manifest_sha256') != self.sha256 or p.get('case_id') != v['case_id']
                or not finite_number(p.get('physics_time_s')) or p['physics_time_s'] != now
                or type(p.get('unity_frame_count')) is not int or p['unity_frame_count'] != raw.get('unityFrameCount')
                or p.get('native_tree') != v['native_tree'] or p.get('bounds_valid') is not True
                or type(p.get('native_samples')) is not int or p['native_samples'] < 1
                or type(p.get('violations')) is not int or p['violations'] != 0
                or type(p.get('new_departure_allowed')) is not bool or type(p.get('committed')) is not bool
                or type(p.get('completed')) is not bool
                or p.get('maximum_own_speed_mps') != v['maximum_own_speed_mps']
                or p.get('actor_speed_upper_mps') != v['actor_speed_upper_mps']):
            raise ValueError('Matching current native monitored experiment receipt required')
        if (camera.get('local_candidate_eligible') is not True
                or not finite_number(now)
                or not finite_number(camera.get('feedback_deadline_physics_s'))
                or now > camera['feedback_deadline_physics_s']):
            raise ValueError('Fresh root-chart camera/control source required')
        return p

    def request(self, runtime, owner):
        v = self.value
        camera = owner._camera_lane_snapshot or {}
        now = camera.get('input_physics_time_s')
        model = owner._lane_model
        state = getattr(getattr(owner, '_lane_change_decision', None), 'state', 'keep')
        fresh = (finite_number(now) and now >= 0
                 and camera.get('local_candidate_eligible') is True
                 and finite_number(camera.get('feedback_deadline_physics_s'))
                 and now <= camera['feedback_deadline_physics_s']
                 and runtime.route.estimator.road_id == runtime.route.topology.root_road_id
                 and model.physical_lane_index in (v['origin_lane'], v['target_lane'])
                 and camera.get('physical_lane_index') == model.physical_lane_index
                 and model.lane_change_permitted is True
                 and model.lane_count == v['lane_count']
                 and not any((runtime.route.committed, runtime.route.missed, runtime.route.aborted)))
        target = -1
        if fresh and v['signal_start_time_s'] <= now < v['signal_end_time_s']:
            if state == 'changing' or not self.committed and model.physical_lane_index == v['origin_lane']:
                target = v['target_lane']
        return dict(schema='lane_indication_request_v1', target_lane=target,
                    side=(1 if v['target_lane'] > v['origin_lane'] else -1) if target >= 0 else 0,
                    lane_count=v['lane_count'], experiment_case_id=v['case_id'],
                    experiment_sha256=self.sha256, experiment_owner='independent_monitored_departure_development')

    def current_separation(self, runtime, owner, raw):
        v = self.value
        o = decode_observation(raw, owner._camera_lane_snapshot,
            actor_lanes=runtime.route.yield_runtime.lanes, lane_count=v['lane_count'])
        own = BoundedBody('ego', o.own_station_m, o.own_speed_mps,
            SpeedBox(0., v['maximum_own_speed_mps']), BodyBox(v['own_body_length_m'], v['body_width_m'], v['own_station_error_m']))
        actors = tuple(BoundedBody(a.id, a.station_m, a.speed_mps, SpeedBox(0., maximum),
            BodyBox(v['actor_body_length_m'], v['body_width_m'], v['actor_station_error_m']))
            for a, maximum in zip(o.actors, v['actor_speed_upper_mps']))
        separation = assess_separation(own, actors,
            actor_ids=tuple(k for k, _ in runtime.domain.base_preferences), horizon_s=v['horizon_s'])
        return o, separation

    def admission(self, runtime, owner, observation, raw):
        v = self.value
        blocked = replace(observation, permitted=False, mandatory_target_lane=None,
                          coordinated_departure_required=True, coordinated_timing=None)
        self.last = dict(schema='departure_experiment_decision_v1', case_id=v['case_id'],
                         manifest_sha256=self.sha256, time_s=observation.t,
                         experiment_permission=False, model_qualification=False,
                         reason='outside_registered_development_departure')
        try:
            packet = self.packet(runtime, owner, raw)
            state = getattr(getattr(owner, '_lane_change_decision', None), 'state', 'keep')
            if state in ('changing', 'abort'):
                return observation  # existing committed path/reachable recovery keeps ownership
            if self.committed or self.completed or packet.get('committed') or packet.get('completed'):
                return blocked
            if (not v['start_time_s'] <= observation.t <= v['end_time_s']
                    or observation.physical_lane != v['origin_lane']
                    or observation.current_target != v['origin_lane']
                    or packet.get('new_departure_allowed') is not True
                    or owner._lane_model.lane_change_permitted is not True):
                return blocked
            o, separation = self.current_separation(runtime, owner, raw)
            duration, _ = change_duration_s(runtime.route.lane_cfg, observation.lane_width_m,
                                            max(observation.speed_mps, observation.free_flow_speed_mps), observation.kappa_horizon)
            if separation['state'] != 'kinematically_separated' or not math.isfinite(duration) or 2*duration > v['horizon_s']:
                self.last.update(reason='independent_full_horizon_clearance_or_recovery_budget', separation=separation)
                return blocked
            self.last.update(experiment_permission=True, reason='independent_native_and_camera_clearance',
                             separation=separation, native_samples=packet['native_samples'])
            # This is an explicitly attributed experimental request. Ordinary
            # response admission remains unqualified. Existing MOBIL, path/time,
            # regime, speed, confirmation and recovery checks still run.
            return replace(observation, permitted=True, mandatory_target_lane=v['target_lane'],
                           coordinated_departure_required=False, coordinated_timing=None)
        except (ValueError, KeyError, TypeError, IndexError) as error:
            self.last.update(reason='experiment_source_unavailable:'+str(error))
            return blocked

    def note(self, decision):
        if decision.state == 'changing':
            self.committed = True
        elif self.committed and decision.state == 'cooldown':
            self.completed = True


def load_experiment(route, settings):
    if 'departure_experiment_path' not in settings:
        return None
    if (settings['mode'] != 'shadow' or route.cfg['requested'] is not False
            or route.cfg['yield_behind'] is not False or route.cfg['coordination_mode'] != 'off'
            or route.track.get('lane_change_permitted') is not True
            or route.track.get('driver_signal_probe_lane', -1) != -1):
        raise ValueError('Unrequested shadow-only native-monitored departure experiment required')
    raw = Path(settings['departure_experiment_path']).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != settings['departure_experiment_sha256']:
        raise ValueError('Departure experiment changed')
    v = json.loads(raw, object_pairs_hook=unique_object)
    if (type(v) is not dict or set(v) != KEYS or v['schema'] != SCHEMA
            or v['partition'] != 'development' or v['scope'] != SCOPE
            or not isinstance(v['case_id'], str) or not v['case_id']):
        raise ValueError('Explicit narrow development departure manifest required')
    base = base_identity(route.config)
    if (v['track_sha256'] != route.track_sha256 or v['surface_sha256'] != route.cfg['surface_sha256']
            or v['domain_sha256'] != settings['domain_sha256']
            or v['model_config_sha256'] != base['config_sha256']
            or v['model_sources_sha256'] != digest(base['source_sha256'])):
        raise ValueError('Departure source/model/world identity differs')
    integers = ('origin_lane', 'target_lane', 'lane_count')
    if any(type(v[k]) is not int for k in integers) or not (
            v['origin_lane'] == route.initial_spawn == route.track.get('ego_lane')
            and v['target_lane'] == route.required_lane and abs(v['target_lane']-v['origin_lane']) == 1
            and v['lane_count'] == route.track.get('lanes') and 0 <= min(v['origin_lane'], v['target_lane'])
            and max(v['origin_lane'], v['target_lane']) < v['lane_count']):
        raise ValueError('Exact adjacent experiment geometry required')
    numbers = ('start_time_s', 'end_time_s', 'horizon_s', 'signal_start_time_s', 'signal_end_time_s',
        'physics_step_s', 'maximum_own_speed_mps', 'own_body_length_m', 'actor_body_length_m',
        'body_width_m', 'own_station_error_m', 'actor_station_error_m')
    if any(not finite_number(v[k]) or v[k] <= 0 for k in numbers):
        raise ValueError('Explicit finite positive physical/window contract required')
    if not (v['signal_start_time_s'] < v['start_time_s'] <= v['end_time_s']
            and v['end_time_s']+v['horizon_s'] <= v['signal_end_time_s']
            and v['horizon_s'] == 12. and v['physics_step_s'] <= .2
            and v['maximum_own_speed_mps'] <= route.yield_runtime.domain.maximum_own_speed_mps
            and v['own_station_error_m'] == .1 and v['actor_station_error_m'] == 1.):
        raise ValueError('Complete horizon and original position budgets required')
    if (not isinstance(v['native_tree'], str) or len(v['native_tree']) != 40
            or any(c not in '0123456789abcdef' for c in v['native_tree'])):
        raise ValueError('Exact native tree required')
    actors = [a for a in route.track.get('traffic_actors', []) if a.get('enabled', True)]
    if route.track.get('lead_vehicle', {}).get('enabled', False):
        actors.insert(0, route.track['lead_vehicle'])
    if (type(v['actor_lanes']) is not list or any(type(lane) is not int for lane in v['actor_lanes'])
            or type(v['actor_speed_upper_mps']) is not list
            or v['actor_lanes'] != list(route.yield_runtime.lanes)
            or len(actors) != len(v['actor_speed_upper_mps'])):
        raise ValueError('Complete native actor registry required')
    for actor, cap, (_, base_speed) in zip(actors, v['actor_speed_upper_mps'], route.yield_runtime.domain.base_preferences):
        expected = idm_speed_ceiling(base_speed, actor.get('gap_response_delta_speed_mps', 0.),
                                    route.lane_cfg.idm.max_accel_mps2, v['physics_step_s'])
        if type(cap) not in (int, float) or cap != expected or cap > route.yield_runtime.domain.maximum_actor_speed_mps:
            raise ValueError('Derived native actor speed ceiling differs')
    if route.track.get('loop', True) or any(s.get('type') != 'straight' or s.get('grade', 0.) != 0 for s in route.track.get('segments', [])):
        raise ValueError('Straight nonlooping level root geometry required')
    return DepartureExperiment(v, sha)
