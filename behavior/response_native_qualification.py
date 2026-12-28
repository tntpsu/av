"""Match model qualification to the loaded native operating domain.

This adds no prediction, geometry permission or vehicle control. The original
response-union and current-command gates still decide each new departure.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math

from behavior.coordination_evidence import digest
from behavior.response_operating_profile import QUALIFICATION_SCHEMA, registered_profile


SCOPE_KEYS = frozenset(('schema', 'operating_contract', 'native_tree', 'domain_sha256',
    'model_config_sha256', 'model_sources_sha256', 'physics_step_s', 'maximum_source_gap_s',
    'minimum_own_speed_mps', 'maximum_own_speed_mps', 'maximum_actor_speed_mps',
    'own_body_length_m', 'actor_body_length_m', 'body_width_m', 'own_station_error_m',
    'actor_station_error_m', 'actor_lanes', 'actor_idm_max_accel_mps2',
    'actor_speed_upper_mps','idm_comfortable_decel_mps2','idm_min_gap_m','idm_time_headway_s'))
OPERATING_CONTRACT = 'source_bound_monitored_physics_not_general_plant_proof'


def hex_string(value, length=64):
    return isinstance(value, str) and len(value) == length and all(c in '0123456789abcdef' for c in value)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def parse_json(raw):
    def unique(pairs):
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError('Duplicate qualification field: ' + name)
            result[name] = value
        return result
    return json.loads(raw, object_pairs_hook=unique)


def verify_scope(scope, registration, probe, domain, identity, actor_lanes):
    """An unchanged native enclosure and complete registry, never a new knob."""
    if type(scope) is not dict or set(scope) != SCOPE_KEYS:
        raise ValueError('Complete native response qualification scope required')
    from control.acc_controller import ACCParams
    idm=ACCParams.from_config(registration['production_model_configuration']['acc'])
    fixed = dict(schema='native_response_qualification_scope_v1', operating_contract=OPERATING_CONTRACT,
        native_tree=registration.get('native_tree'), domain_sha256=registration.get('domain',{}).get('sha256'),
        model_config_sha256=identity['config_sha256'], model_sources_sha256=digest(identity['source_sha256']),
        physics_step_s=probe.get('physics_step_s'), maximum_source_gap_s=domain.maximum_source_gap_s,
        minimum_own_speed_mps=6., maximum_own_speed_mps=domain.maximum_own_speed_mps,
        maximum_actor_speed_mps=domain.maximum_actor_speed_mps, own_body_length_m=5.,
        actor_body_length_m=5., body_width_m=2.5, own_station_error_m=.1, actor_station_error_m=1.,
        idm_comfortable_decel_mps2=idm.comfortable_decel_mps2,idm_min_gap_m=idm.min_gap_m,idm_time_headway_s=idm.time_headway_s)
    if (any(scope.get(k) != value for k,value in fixed.items()) or not hex_string(scope['native_tree'],40)
            or probe.get('schema') != 'unity_departure_operating_parameters_v1'
            or probe.get('maximum_own_speed_mps') != domain.maximum_own_speed_mps
            or probe.get('source_is_editor') is not True or probe.get('play_mode') is not False
            or probe.get('drive_started') is not False or probe.get('corrected_input_native_parse_pass') is not True
            or not finite(scope['physics_step_s']) or not 0 < scope['physics_step_s'] <= domain.maximum_source_gap_s):
        raise ValueError('Qualified model and native operating parameters differ')
    lanes = scope['actor_lanes']; accels = scope['actor_idm_max_accel_mps2']; speeds = scope['actor_speed_upper_mps']
    n = len(domain.base_preferences)
    if (type(lanes) is not list or type(accels) is not list or type(speeds) is not list
            or len(lanes) != n or len(accels) != n or len(speeds) != n or tuple(lanes) != tuple(actor_lanes)
            or any(type(l) is not int or l < 0 for l in lanes)
            or any(not finite(a) or a <= 0 or a!=idm.max_accel_mps2 for a in accels)):
        raise ValueError('Complete native actor operating registry required')
    from av_stack.departure_experiment import idm_speed_ceiling
    for (_,base), accel, upper in zip(domain.base_preferences,accels,speeds):
        if (not finite(upper) or upper != idm_speed_ceiling(base,domain.bounds.delta_mps,accel,scope['physics_step_s'])
                or upper > domain.maximum_actor_speed_mps):
            raise ValueError('Native actor integration ceiling differs from the qualified domain')
    return scope


@lru_cache(maxsize=64)
def _path_epoch(path):
    from av_stack.lane_change_reference import LaneChangePath,TwoPhaseReturnPath
    if (not isinstance(path,(LaneChangePath,TwoPhaseReturnPath)) or not finite(path.u0) or not finite(path.t0)
            or type(path.from_lane) is not int or type(path.to_lane) is not int):
        raise ValueError('Exact executed path epoch required')
    # Immutable paths are serialized only when their complete shape changes.
    # This binds both phases of a return without hashing on every command.
    return digest(path.to_dict())


@dataclass(frozen=True)
class NativeQualification:
    receipt_sha256: str
    scope: dict
    operating_profile: dict | None = None

    def command_context(self, path):
        return dict(response_qualification_sha256=self.receipt_sha256,
                    response_path_epoch='' if path is None else _path_epoch(path))

    @classmethod
    def from_verified_receipt(cls, raw, verified, domain, actor_lanes):
        if hashlib.sha256(raw).hexdigest() != verified.receipt_sha256:
            raise ValueError('Native gate and verified model receipt differ')
        p = parse_json(raw)
        if p.get('schema_version') not in ('driver_response_holdout_qualification_v2',QUALIFICATION_SCHEMA):
            raise ValueError('Source-bound native response qualification required before driving')
        registration = parse_json(p['registration_json'])
        probe_raw = p['native_operating_probe_json'].encode()
        if hashlib.sha256(probe_raw).hexdigest() != registration['native_operating_probe']['sha256']:
            raise ValueError('Native operating probe differs from the frozen registration')
        scope = verify_scope(p['native_scope'], registration, parse_json(probe_raw), domain, verified.identity, actor_lanes)
        profile=registered_profile(registration)
        if p['schema_version']==QUALIFICATION_SCHEMA and (profile is None or profile!=p.get('operating_profile')):
            raise ValueError('Native and registered operating profiles differ')
        return cls(verified.receipt_sha256,scope,profile)

    def check_current(self, raw, *, frame, time_s):
        """Only native receipt identity and present bounds enter this gate."""
        p = parse_json(raw.get('responseQualificationJson',''))
        s = self.scope
        expected = dict(schema='native_response_qualification_v1',qualification_sha256=self.receipt_sha256,
            native_tree=s['native_tree'],domain_sha256=s['domain_sha256'],
            model_config_sha256=s['model_config_sha256'],model_sources_sha256=s['model_sources_sha256'],
            physics_time_s=time_s,unity_frame_count=frame,actor_speed_upper_mps=s['actor_speed_upper_mps'],
            operating_contract=OPERATING_CONTRACT)
        if (type(p) is not dict or any(p.get(k) != value for k,value in expected.items())
                or type(p.get('unity_frame_count')) is not int or not finite(time_s)
                or type(p.get('native_samples')) is not int or p['native_samples'] <= 0
                or type(p.get('violations')) is not int or p['violations'] != 0
                or p.get('bounds_valid') is not True or p.get('source_supported') is not True
                or p.get('root_reporting_chart') is not True):
            raise ValueError('Current loaded native response qualification is unavailable or differs')
        if self.operating_profile is not None:
            age=p.get('operating_observation_age_s')
            if (p.get('operating_profile_sha256')!=digest(self.operating_profile)
                    or p.get('operating_support_valid') is not True
                    or type(p.get('operating_observation_seq')) is not int or p['operating_observation_seq']<=0
                    or not finite(age) or not 0<=age<=self.operating_profile['maximum_observation_age_s']):
                raise ValueError('Current display-on operating support is unavailable or differs')
        return p


def command_fields(feedback):
    keys = {'response_qualification_sha256','response_path_epoch'}
    if not keys.intersection(feedback):
        return {}
    if (not keys <= feedback.keys() or not hex_string(feedback['response_qualification_sha256'])
            or not isinstance(feedback['response_path_epoch'],str) or len(feedback['response_path_epoch'])>256):
        raise ValueError('Complete source-bound response command qualification required')
    return {k:feedback[k] for k in keys}
