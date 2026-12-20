"""Read prospectively declared actual native receipts; never manufacture truth.

Camera/control rows keep their original indices. This additional observation
channel supplies independent body/actor truth at actual vehicle GET epochs.
It grants no camera freshness, controller eligibility or command authority.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math

import numpy as np

from data.native_observations import FIELDS, POLICY, SCHEMA
from data.native_body_motion import SCHEMA as BODY_SCHEMA, SOURCE as BODY_SOURCE, _checked
from driver_response_contract import parse_observation


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate native receipt field')
        result[key] = value
    return result


def _json(raw):
    def bad(value):
        raise ValueError('Nonfinite native receipt number: ' + value)
    value = json.loads(raw, object_pairs_hook=_unique, parse_constant=bad)
    if type(value) is not dict:
        raise ValueError('Complete native receipt object required')
    return value


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Finite original native receipt number required')
    return float(value)


def _vector(value, axes):
    if type(value) is not dict or set(value) != set(axes):
        raise ValueError('Complete original native receipt vector required')
    return [_number(value[k]) for k in axes]


@dataclass(frozen=True)
class NativeTruth:
    times: np.ndarray
    frames: np.ndarray
    positions: np.ndarray
    speed: np.ndarray
    actor_stations: np.ndarray
    actor_speeds: np.ndarray
    counts: np.ndarray
    source_packets: tuple
    original_camera_times: np.ndarray
    recording_path: str
    recording_sha256: str
    case_id: str
    recorded_receipts: int
    uninitialized_receipts: int = 0
    policy: str = POLICY

    def evidence(self):
        return dict(policy=self.policy, actual_receipts=len(self.times),
            recorded_receipts=self.recorded_receipts,
            uninitialized_receipts=self.uninitialized_receipts,
            outside_registered_interval_receipts=self.recorded_receipts-len(self.times),
            first_physics_s=float(self.times[0]), last_physics_s=float(self.times[-1]),
            maximum_gap_s=float(np.diff(self.times).max()),
            original_camera_rows=len(self.original_camera_times),
            recording_sha256=self.recording_sha256, case_id=self.case_id,
            registered_interval='original camera-body first through last epoch',
            actual_observations_only=True, command_authority=False)


def load_native_truth(f, case, domain, *, parent=None, parent_sha256=None, scope=None):
    """Require the declared channel, every packet, original camera identity and bounds.

    The registered interval is still the first through last original camera-row
    body epoch. Startup/cleanup receipts are retained and structurally checked;
    they cannot extend the registered future or create a longer drive.
    """
    if case.get('native_observation_policy') != POLICY:
        raise ValueError('Prospectively pinned native receipt policy required')
    meta = _json(f.attrs.get('metadata', '{}'))
    provenance = meta.get('recording_provenance', {})
    evidence = provenance.get('native_observation_evidence', {})
    group = f.get('native_observations')
    if (provenance.get('native_observation_policy') != POLICY or group is None
            or group.attrs.get('policy') != POLICY or 'packets_json' not in group):
        raise ValueError('Original declared native receipt channel missing')
    dataset = group['packets_json']
    if any(type(evidence.get(k)) is not int for k in ('received_packets', 'stored_packets')):
        raise ValueError('Original integer native receipt counts required')
    if (len(dataset) < 2 or evidence.get('received_packets') != len(dataset)
            or evidence.get('stored_packets') != len(dataset) or evidence.get('writer_error') is not None
            or evidence.get('capture_scope') != 'decoded vehicle GET receipts during run, before stop cleanup'):
        raise ValueError('Complete original native receipt write evidence required')
    camera_clocks = [_json(x) for x in f['vehicle/physics_clock_json'][:]]
    camera_times = np.array([c['physics_time_s'] for c in camera_clocks], float)
    if len(camera_times) < 2 or not np.isfinite(camera_times).all() or np.any(np.diff(camera_times) < 0):
        raise ValueError('Original camera body epochs remain required')
    first, last = float(camera_times[0]), float(camera_times[-1])
    n = len(domain.base_preferences)
    subject = [key for key, _ in domain.base_preferences].index(domain.responder_id)
    modes = [0] * n
    modes[subject] = {'open': 1, 'hold': 2, 'close': 3}[case['truth_branch']]
    if parent is None and (scope is None or case.get('source_selection') != 'no_request_off_control'):
        raise ValueError('Original registered parent or explicit off-control physical scope required')
    physical = parent if parent is not None else scope
    maximum_own = physical['maximum_own_speed_mps']
    actor_caps = np.asarray(physical['actor_speed_upper_mps'], float)
    from control.acc_controller import ACCParams
    idm = ACCParams.from_config(_json(f['meta/runtime_config_json'][0])['acc'])
    traits = dict(idmMaxAccelMps2=idm.max_accel_mps2, deltaMps=domain.bounds.delta_mps,
        delayS=domain.bounds.delay_s, rateMps2=domain.bounds.rate_mps2,
        jerkMps3=domain.bounds.jerk_mps3, rangeM=domain.bounds.range_m)
    previous_time = previous_frame = previous_receipt = None
    same_identity = {}
    all_samples = []
    selected = []
    native_history = []
    initialized_seen = False
    startup_station = None
    uninitialized_receipts = 0
    for index, encoded in enumerate(dataset):
        receipt = _json(encoded)
        if (set(receipt) != {'schema', 'receipt_seq', 'received_monotonic_ns', 'capture_site', 'packet'}
                or receipt['schema'] != SCHEMA or type(receipt['receipt_seq']) is not int
                or receipt['receipt_seq'] != index + 1
                or type(receipt['received_monotonic_ns']) is not int or receipt['received_monotonic_ns'] <= 0
                or previous_receipt is not None and receipt['received_monotonic_ns'] < previous_receipt
                or receipt['capture_site'] != 'vehicle_state_latest_http_response'):
            raise ValueError('Complete ordered original native HTTP receipt required')
        previous_receipt = receipt['received_monotonic_ns']
        raw = receipt['packet']
        if type(raw) is not dict or set(raw) != set(FIELDS):
            raise ValueError('Complete original native receipt fields required')
        # Locate the immutable registered interval using a valid original clock.
        # Initialization receipts remain stored; they grant no future/drive credit.
        from physics_clock_contract import parse_physics_clock
        parsed = parse_physics_clock(raw['physicsClockJson'], expected_kind='vehicle',
            expected_unity_frame_count=raw['unityFrameCount'])
        if parsed.clock is None:
            raise ValueError('Original native receipt clock required: ' + parsed.reason)
        t, frame = parsed.clock.physics_time_s, raw['unityFrameCount']
        if previous_time is not None and (t < previous_time or frame < previous_frame):
            raise ValueError('Native receipt source epoch or frame rewound')
        previous_time, previous_frame = t, frame
        if not first <= t <= last:
            continue
        body = dict(schema=BODY_SCHEMA, source=BODY_SOURCE,
            unity_frame_count=frame, physics_clock_json=raw['physicsClockJson'],
            position_m=_vector(raw['position'], 'xyz'), rotation_xyzw=_vector(raw['rotation'], 'xyzw'),
            world_velocity_mps=_vector(raw['velocity'], 'xyz'), speed_mps=_number(raw['speed']))
        _checked(body)
        if _json(raw['physicsClockJson'])['fixed_delta_time_s'] != physical['physics_step_s']:
            raise ValueError('Native receipt differs from the loaded original physics step')
        arrays = {}
        for name in ('trafficActorStationM', 'trafficActorSpeedMps', 'trafficActorDesiredSpeedMps',
                     'trafficActorIdmAccelMps2', 'trafficActorLeaderKind', 'trafficActorReaction'):
            values = raw[name]
            if type(values) is not list or len(values) != n:
                raise ValueError('Complete registered native actor arrays required')
            arrays[name] = np.array([_number(x) for x in values])
        if (not 0 <= body['speed_mps'] <= maximum_own
                or np.any(arrays['trafficActorStationM'] < 0)
                or np.any(arrays['trafficActorSpeedMps'] < 0)
                or np.any(arrays['trafficActorSpeedMps'] > actor_caps)
                or np.any(arrays['trafficActorDesiredSpeedMps'] < 0)
                or np.any(arrays['trafficActorReaction'] != 1)
                or not np.isin(arrays['trafficActorLeaderKind'], [0, 1, 2]).all()):
            raise ValueError('Original native physical/IDM actor bounds exceeded')
        # Same exact native frame/body identity cannot be changed between GETs.
        identity = (t, frame)
        fingerprint = json.dumps(body, sort_keys=True, separators=(',', ':'), allow_nan=False)
        if identity in same_identity and same_identity[identity] != fingerprint:
            raise ValueError('Conflicting original same-frame native body receipts')
        same_identity[identity] = fingerprint
        sample = dict(time=t, frame=frame, raw=raw, body=body, arrays=arrays)
        all_samples.append(sample)
        observed = parse_observation(raw['trafficDriverResponseObservationJson'], expected_frame=frame, actor_count=n)
        audit = _json(raw['trafficDriverResponseAuditJson'])
        if audit != dict(schema=1, unityFrameCount=frame, actorIds=list(range(n)), modes=modes):
            raise ValueError('Native receipt differs from the registered truth world')
        if observed['signalProbe'] is not False:
            raise ValueError('Native receipt cannot substitute a signal probe')
        initialized = raw['trafficActorDesiredSpeedInitialized']
        if (type(initialized) is not list or len(initialized) != n
                or any(type(value) is not bool for value in initialized)):
            raise ValueError('Complete original native initialization flags required')
        ready = all(initialized)
        if not ready:
            if any(initialized) or initialized_seen:
                raise ValueError('Native actor initialization is partial or rewound')
            # Actual pre-first-step samples remain in truth, with their actual
            # zeros. They never impersonate the registered initialized profile.
            if (observed['targetLane'] != -1 or observed['side'] != 0 or observed['lit'] is not False
                    or any(np.any(arrays[key] != 0) for key in (
                        'trafficActorSpeedMps','trafficActorDesiredSpeedMps','trafficActorIdmAccelMps2'))
                    or any(any(actor[key] != 0 for key in (
                        'phase','role','baseDesiredMps','effectiveDesiredMps','ageS','offsetMps','offsetRateMps2'))
                        for actor in observed['actors'])):
                raise ValueError('Uninitialized native actors cannot claim motion or response')
            if startup_station is not None and not np.array_equal(startup_station, arrays['trafficActorStationM']):
                raise ValueError('Uninitialized native actors cannot change station')
            startup_station = arrays['trafficActorStationM'].copy()
            if raw['egoAppliedIndicationJson']:
                indication = _json(raw['egoAppliedIndicationJson'])
                if (indication.get('target_lane') != -1 or indication.get('side') != 0
                        or indication.get('last_event_seq') != 0 or indication.get('dropped_before_seq') != 0
                        or indication.get('events') != []):
                    raise ValueError('Uninitialized native actors cannot acquire an active indication or history')
                from tools.response_activation_validation import inactive_startup_indication
                from behavior.response_observation import decode_indication
                if not inactive_startup_indication(indication,_json(raw['physicsClockJson']),body['speed_mps']):
                    # A canonical inactive command can already have a sequence,
                    # including a physics_source_unavailable rejection. Reuse
                    # the original identity/clock/deadline parser; never infer
                    # actor initialization from own-car command chronology.
                    lane_count = physical.get('lane_count')
                    if type(lane_count) is not int:
                        lanes = physical.get('actor_lanes')
                        if type(lanes) not in (list,tuple) or not lanes:
                            raise ValueError('Original lane scope required for native indication')
                        lane_count = max(lanes)+1
                    decode_indication(raw['egoAppliedIndicationJson'],time_s=t,
                        unity_frame=frame,lane_count=lane_count)
            uninitialized_receipts += 1
        else:
            initialized_seen = True
        for j, actor in enumerate(observed['actors']):
            if (actor['capable'] is not (j == subject)
                    or actor['baseDesiredMps'] != (domain.base_preferences[j][1] if ready else 0)):
                raise ValueError('Native receipt response registry or base preference changed')
        if any(abs(observed['actors'][subject][key] - value) > 1e-9 for key, value in traits.items()):
            raise ValueError('Native receipt response operating traits changed')
        if not np.allclose([a['effectiveDesiredMps'] for a in observed['actors']],
                           arrays['trafficActorDesiredSpeedMps'], rtol=1e-6, atol=2e-6):
            raise ValueError('Same-source native preference diagnostics differ')
        if parent is not None:
            monitor = _json(raw['responseDepartureExperimentJson'])
            if (monitor.get('schema') != 'native_departure_permission_v1'
                    or monitor.get('case_id') != case['id'] or monitor.get('manifest_sha256') != parent_sha256
                    or monitor.get('native_tree') != parent['native_tree']
                    or monitor.get('physics_time_s') != t or monitor.get('unity_frame_count') != frame
                    or type(monitor.get('violations')) is not int or monitor['violations'] != 0
                    or monitor.get('maximum_own_speed_mps') != maximum_own
                    or monitor.get('actor_speed_upper_mps') != parent['actor_speed_upper_mps']):
                raise ValueError('Native receipt physical monitor identity or violation')
            count = monitor.get('native_samples')
            if type(count) is not int or count < 0:
                raise ValueError('Original native receipt monitoring counter required')
            if not ready and (count != 0 or t >= parent['signal_start_time_s']):
                raise ValueError('Uninitialized actors cannot claim monitored response-domain coverage')
            if count > 0 and (monitor.get('bounds_valid') is not True
                    or not 0 <= _number(monitor.get('maximum_observed_own_speed_mps')) <= maximum_own):
                raise ValueError('Original native receipt monitoring bounds required')
            native_history.append((float(t), count))
        elif case.get('source_selection') == 'no_request_off_control':
            if (observed['targetLane'] != -1 or observed['side'] != 0 or observed['lit'] is not False
                    or any(any(a[k] != 0 for k in ('phase', 'role', 'ageS', 'offsetMps', 'offsetRateMps2'))
                           for a in observed['actors'])):
                raise ValueError('Off-control native receipt has an actual response or indication')
        selected.append(sample)
    if not initialized_seen:
        raise ValueError('Original native actor initialization was never observed')
    if len(selected) < 2 or selected[0]['time'] != first or selected[-1]['time'] != last:
        raise ValueError('Native receipts must cover both unchanged registered camera-body endpoints')
    # Preserve every original camera body observation and its exact storage form.
    by_identity = {}
    for sample in all_samples:
        by_identity.setdefault((sample['time'], sample['frame']), []).append(sample)
    mapping = {'position': ('position', 'xyz'), 'rotation': ('rotation', 'xyzw')}
    for i, camera in enumerate(camera_clocks):
        identity = (camera['physics_time_s'], camera['unity_frame_count'])
        candidates = by_identity.get(identity, [])
        def matches(sample):
            if sample['raw']['physicsClockJson'] != f['vehicle/physics_clock_json'].asstr()[i]:
                return False
            for field, (raw_name, axes) in mapping.items():
                dataset = f['vehicle/' + field]
                if not np.array_equal(np.array(_vector(sample['raw'][raw_name], axes), dtype=dataset.dtype), dataset[i]):
                    return False
            for field, raw_name in (('speed', 'speed'), ('traffic_actor_station_m', 'trafficActorStationM'),
                                    ('traffic_actor_speed_mps', 'trafficActorSpeedMps'),
                                    ('traffic_actor_desired_speed_mps','trafficActorDesiredSpeedMps'),
                                    ('traffic_actor_idm_accel_mps2','trafficActorIdmAccelMps2'),
                                    ('traffic_actor_leader_kind','trafficActorLeaderKind'),
                                    ('traffic_actor_reaction','trafficActorReaction')):
                dataset = f['vehicle/' + field]
                actual = np.asarray(sample['raw'][raw_name], dtype=dataset.dtype)
                stored = dataset[i]
                expected = stored if field == 'speed' else stored[:n]
                if field != 'speed' and np.any(stored[n:] != -1):
                    return False
                if not np.array_equal(actual, expected):
                    return False
            for field, raw_name in (
                    ('ego_applied_indication_json','egoAppliedIndicationJson'),
                    ('response_departure_experiment_json','responseDepartureExperimentJson'),
                    ('traffic_driver_response_observation_json','trafficDriverResponseObservationJson'),
                    ('traffic_driver_response_audit_json','trafficDriverResponseAuditJson')):
                value=sample['raw'][raw_name]
                if type(value) is not str or value != f['vehicle/'+field].asstr()[i]:
                    return False
            return True
        # All candidates were independently checked and remain in selected;
        # this finds the exact stored camera source, without discarding another receipt.
        if not candidates or not any(matches(sample) for sample in candidates):
            raise ValueError('Original camera body/actor observation missing from actual native receipts')
        if int(f['vehicle/traffic_actor_count'][i]) != n:
            raise ValueError('Original camera actor registry changed')
    times = np.array([s['time'] for s in selected], float)
    dt = np.diff(times)
    if np.any(dt > domain.maximum_source_gap_s):
        raise ValueError('Original native source gap exceeded in complete actual receipts')
    station = np.array([s['arrays']['trafficActorStationM'] for s in selected])
    actor_speed = np.array([s['arrays']['trafficActorSpeedMps'] for s in selected])
    if (np.any(np.diff(station, axis=0) < -2.)
            or np.any(abs(np.diff(station, axis=0) - actor_speed[1:] * dt[:, None]) > 2 + 12*dt[:, None]**2 + 1e-4)):
        raise ValueError('Original native receipt actor motion continuity bound exceeded')
    if parent is not None:
        from tools.response_mechanism_validation import native_monitor_progress
        if not native_monitor_progress(native_history):
            raise ValueError('Continuous original native receipt physical monitoring required')
    return NativeTruth(times=times, frames=np.array([s['frame'] for s in selected]),
        positions=np.array([s['body']['position_m'] for s in selected]),
        speed=np.array([s['body']['speed_mps'] for s in selected]),
        actor_stations=station, actor_speeds=actor_speed, counts=np.full(len(selected), n),
        source_packets=tuple(s['raw'] for s in selected), original_camera_times=camera_times,
        recording_path=str(Path(f.filename).resolve()), recording_sha256=_file_sha(f.filename), case_id=case['id'],
        recorded_receipts=len(dataset), uninitialized_receipts=uninitialized_receipts)


def _file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bind_native_truth(truth, recording, *, recording_sha256=None, case_id=None):
    if (type(truth) is not NativeTruth or truth.policy != POLICY
            or truth.recording_path != str(Path(recording).resolve())
            or truth.recording_sha256 != (recording_sha256 or _file_sha(recording))
            or case_id is not None and truth.case_id != case_id):
        raise ValueError('Native receipt truth must bind to this original recording and case')
