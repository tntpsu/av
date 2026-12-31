"""Current-source role selection for a monitored development signal.

This child can delay/cancel the parent's signal. It grants no speed, lateral,
model or release authority. Every candidate carries its own original command
deadline; first application is bound to the actual native transition.
"""
from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path

from av_stack.departure_experiment import DepartureExperiment, digest, finite_number, unique_object
from av_stack.signal_experiment import base_identity
from behavior.response_observation import decode_observation

SCHEMA = 'response_activation_experiment_v1'
SCOPE = 'current_source_initial_role_signal_only_no_model_authority'
KEYS = frozenset(('schema', 'partition', 'scope', 'case_id',
    'departure_manifest_sha256', 'track_sha256', 'surface_sha256', 'domain_sha256',
    'model_config_sha256', 'model_sources_sha256', 'native_tree',
    'initial_relative_role', 'start_time_s', 'end_time_s'))
RAW_FIELDS = ('unityFrameCount', 'physicsClockJson', 'speed', 'trafficActorStationM',
    'trafficActorSpeedMps', 'trafficActorReaction', 'egoAppliedIndicationJson',
    'responseDepartureExperimentJson')


def validate_manifest(v, parent, parent_sha256):
    if (type(v) is not dict or set(v) != KEYS or v['schema'] != SCHEMA
            or v['partition'] != 'development' or v['scope'] != SCOPE
            or v['case_id'] != parent['case_id']
            or v['departure_manifest_sha256'] != parent_sha256
            or type(v['initial_relative_role']) is not int or v['initial_relative_role'] not in (-1, 1)
            or any(v[k] != parent[k] for k in ('track_sha256', 'surface_sha256', 'domain_sha256',
                'model_config_sha256', 'model_sources_sha256', 'native_tree'))
            or any(not finite_number(v[k]) for k in ('start_time_s', 'end_time_s'))
            or not parent['signal_start_time_s'] <= v['start_time_s'] < v['end_time_s'] < parent['start_time_s']):
        raise ValueError('Exact source-bound initial-role signal child required')


def source_proof(raw, camera, v, sha256, parent, parent_sha256, domain):
    """Enclose role/range until THIS source's original feedback deadline.

    The full physical speed boxes are used, never an unqualified forecast,
    hidden actor intent or a favorable constant-speed extrapolation.
    """
    if not isinstance(raw,dict):
        raise ValueError('Complete original native source required')
    if (len(parent['actor_lanes'])!=len(parent['actor_speed_upper_mps'])
            or len(parent['actor_lanes'])!=len(domain.base_preferences)
            or parent['own_station_error_m']!=.1 or parent['actor_station_error_m']!=1.
            or parent['maximum_own_speed_mps']>domain.maximum_own_speed_mps
            or any(cap>domain.maximum_actor_speed_mps for cap in parent['actor_speed_upper_mps'])):
        raise ValueError('Complete original physical source enclosure required')
    native = DepartureExperiment(parent, parent_sha256).packet_at(camera, raw)
    o = decode_observation(raw, camera, actor_lanes=tuple(parent['actor_lanes']),
        lane_count=parent['lane_count'])
    deadline = camera.get('feedback_deadline_physics_s')
    if (not v['start_time_s'] <= o.time_s <= deadline <= v['end_time_s']
            or deadline > o.time_s+domain.maximum_source_gap_s
            or o.physical_lane != parent['origin_lane']
            or o.indication.target_lane != -1 or o.indication.last_event_seq != 0
            or o.indication.dropped_before_seq != 0
            or native['committed'] or native['completed']
            or o.own_speed_mps > parent['maximum_own_speed_mps']
            or any(a.speed_mps > cap for a, cap in zip(o.actors, parent['actor_speed_upper_mps']))):
        raise ValueError('Fresh inactive first-episode source within the original native bounds required')
    responder = next(a for a in o.actors if a.id == domain.responder_id)
    if responder.lane != parent['target_lane']:
        raise ValueError('Responder must occupy the declared adjacent target lane')
    index = [a.id for a in o.actors].index(responder.id)
    down = lambda x: math.nextafter(x, -math.inf)
    up = lambda x: math.nextafter(x, math.inf)
    delta_lo = down(responder.station_m-o.own_station_m)
    delta_hi = up(responder.station_m-o.own_station_m)
    error = up(max(parent['own_station_error_m']+parent['actor_station_error_m'],domain.activation_relative_bound_m))
    delay = up(deadline-o.time_s)
    lower = down(down(delta_lo-error)-up(parent['maximum_own_speed_mps']*delay))
    upper = up(up(delta_hi+error)+up(parent['actor_speed_upper_mps'][index]*delay))
    if (not all(math.isfinite(x) for x in (lower, upper))
            or lower < -domain.bounds.range_m or upper > domain.bounds.range_m
            or (lower <= 0 if v['initial_relative_role'] == 1 else upper >= 0)):
        raise ValueError('Requested initial role/range not certain through the original application deadline')
    proof = dict(schema='response_activation_source_v1', manifest_sha256=sha256,
        departure_manifest_sha256=parent_sha256, time_s=o.time_s, unity_frame_count=o.unity_frame,
        feedback_deadline_physics_s=deadline, responder_id=responder.id,
        initial_relative_role=v['initial_relative_role'], relative_station_interval_m=[lower, upper],
        observation=asdict(o), native_permission=native,
        source_input={k: raw[k] for k in RAW_FIELDS})
    return json.loads(json.dumps(proof, allow_nan=False))


@dataclass
class ActivationExperiment:
    value: dict
    sha256: str
    candidates: deque = field(default_factory=lambda: deque(maxlen=64))
    receipt: dict | None = None
    failed: str | None = None
    ended: bool = False

    @property
    def activated(self):
        return self.receipt is not None and self.failed is None

    def _observe(self, raw, camera, parent):
        p = decode_observation(raw, camera, actor_lanes=tuple(parent.value['actor_lanes']),
            lane_count=parent.value['lane_count']).indication
        if p.dropped_before_seq:
            self.failed = 'incomplete_first_applied_signal_history'
            return
        events = json.loads(raw['egoAppliedIndicationJson'])['events']
        if not events:
            return
        first = events[0]
        if self.receipt is None:
            candidates = [s for s in self.candidates
                if s['feedback_deadline_physics_s'] == first['feedback_deadline_physics_s']
                and s['time_s'] <= first['physics_time_s'] <= s['feedback_deadline_physics_s']]
            if (first['event_seq'] != 1 or not first['accepted']
                    or first['target_lane'] != parent.value['target_lane']
                    or first['side'] != (1 if parent.value['target_lane'] > parent.value['origin_lane'] else -1)
                    or not candidates):
                self.failed = 'first_application_does_not_match_an_original_candidate'
                return
            self.receipt = dict(schema='response_activation_receipt_v1', manifest_sha256=self.sha256,
                first_applied_event=deepcopy(first))
        elif first != self.receipt['first_applied_event']:
            self.failed = 'first_applied_signal_identity_changed'
        # One first episode only. A cancellation cannot reset role selection.
        self.ended = any(e['target_lane'] < 0 for e in events)
        if sum(e['target_lane'] >= 0 for e in events) > 1:
            self.failed = 'second_signal_episode_not_registered'

    def request(self, runtime, owner, raw):
        parent = runtime.departure_experiment
        request = parent.request(runtime, owner)
        camera = owner._camera_lane_snapshot or {}
        if raw is not None:
            try:
                self._observe(raw, camera, parent)
            except (ValueError, KeyError, TypeError, IndexError, StopIteration, OverflowError):
                pass  # passive receipt delay cannot cancel an already established intention
        if request['target_lane'] >= 0 and not (self.failed or self.ended):
            if self.activated:
                request['activation'] = dict(state='applied', **deepcopy(self.receipt))
                return request
            try:
                if runtime.route.estimator.road_id != runtime.route.topology.root_road_id:
                    raise ValueError('Current root-chart source required')
                source = source_proof(raw, camera, self.value, self.sha256,
                    parent.value, parent.sha256, runtime.domain)
                # Both writers can see the same source. Keep its immutable
                # original proof, rather than extending an old command ID.
                if not any(s == source for s in self.candidates):
                    self.candidates.append(source)
                request['activation'] = dict(state='candidate', manifest_sha256=self.sha256,
                    source_sha256=digest(source), source=source)
                return request
            except (ValueError, KeyError, TypeError, IndexError, StopIteration, OverflowError):
                # A newer camera source can be ambiguous while an earlier
                # writer's candidate is still in flight. Do not turn that
                # absence of a new proof into an explicit cancellation.
                # Native hold can retain only an already applied same-session
                # intention; it cannot apply this candidate or renew its key.
                if self.candidates:
                    pending=self.candidates[-1]
                    request.update(target_lane=-1,side=0,hold_applied_indication=True,
                        activation=dict(state='awaiting_application',manifest_sha256=self.sha256,
                            original_source_sha256=digest(pending),
                            original_deadline_physics_s=pending['feedback_deadline_physics_s']))
                    return request
        request.update(target_lane=-1, side=0,
            activation=dict(state='inactive', manifest_sha256=self.sha256, reason=self.failed))
        return request

    def keep_program(self, parent):
        if not self.activated:
            raise ValueError('Actual first application required before forecasting a signal program')
        from behavior.signal_program import DepartureSignalProgram
        v = parent.value
        return DepartureSignalProgram(v['lane_count'], v['origin_lane'], v['target_lane'],
            ((self.receipt['first_applied_event']['physics_time_s'], v['target_lane']),
             (v['signal_end_time_s'], -1)), v['signal_end_time_s']+v['horizon_s'])


def load_experiment(route, settings, parent):
    if 'activation_experiment_path' not in settings:
        return None
    if parent is None or settings['mode'] != 'shadow':
        raise ValueError('Role activation requires its independent shadow departure parent')
    raw = Path(settings['activation_experiment_path']).read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    if sha256 != settings['activation_experiment_sha256']:
        raise ValueError('Role activation experiment changed')
    v = json.loads(raw, object_pairs_hook=unique_object)
    validate_manifest(v, parent.value, parent.sha256)
    base = base_identity(route.config)
    if (v['track_sha256'] != route.track_sha256 or v['surface_sha256'] != route.cfg['surface_sha256']
            or v['domain_sha256'] != settings['domain_sha256']
            or v['model_config_sha256'] != base['config_sha256']
            or v['model_sources_sha256'] != digest(base['source_sha256'])):
        raise ValueError('Activation source/model/world identity differs')
    return ActivationExperiment(deepcopy(v), sha256)
