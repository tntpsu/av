"""Lossless, non-authoritative observations from original bridge receipts.

The opt-in history consists only of states already received from Unity. It
neither creates camera frames nor supplies data to a planner or controller.
"""
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import json
import math

LEGACY_POLICY = 'recorded_vehicle_get_receipts_v2'
LEGACY_SCHEMA = 'recorded_native_vehicle_receipt_v2'
POLICY = 'recorded_vehicle_get_and_post_history_v3'
ISOLATED_WRITER = 'single_owner_hdf5_v1'
SCHEMA = 'recorded_native_vehicle_receipt_v3'
SUPPORTED_POLICIES = (LEGACY_POLICY, POLICY)
HISTORY_KEY = '_native_observation_receive_history'
HISTORY_SCHEMA = 'original_bridge_vehicle_receive_history_v1'
HISTORY_CAPACITY = 600


def requires_isolated_writer(case):
    """Older cases keep their original capture contract, including the writer."""
    if 'native_recording_writer' not in case:
        return False
    if case['native_recording_writer'] != ISOLATED_WRITER or case.get('native_observation_policy') != POLICY:
        raise ValueError('Unknown writer or missing native observation policy')
    return True


def verify_isolated_writer(recording):
    """Check the child's close acknowledgement against the original HDF datasets."""
    meta = json.loads(recording.attrs.get('metadata', '{}'))
    provenance = meta.get('recording_provenance', {}) if isinstance(meta, dict) else {}
    if not isinstance(provenance, dict):
        raise ValueError('Missing or incomplete isolated writer provenance')
    evidence = provenance.get('native_observation_evidence')
    if not isinstance(evidence, dict) or 'writer_error' not in evidence:
        raise ValueError('Missing or incomplete isolated writer evidence')
    writer = provenance.get('native_recording_writer', {})
    frames = meta.get('total_frames')
    packets = evidence.get('received_packets')
    if (not isinstance(writer, dict) or writer.get('policy') != ISOLATED_WRITER
            or provenance.get('native_observation_policy') != POLICY
            or evidence.get('writer_error') is not None
            or type(frames) is not int or frames <= 0 or type(packets) is not int or packets <= 0
            or type(writer.get('closed_frames')) is not int or writer['closed_frames'] != frames
            or type(writer.get('closed_packets')) is not int or writer['closed_packets'] != packets
            or type(evidence.get('stored_packets')) is not int or evidence['stored_packets'] != packets
            or 'native_observations/packets_json' not in recording
            or len(recording['native_observations/packets_json']) != packets
            or any(key not in recording or len(recording[key]) != frames for key in (
                'vehicle/physics_clock_json', 'camera/images', 'camera/frame_ids', 'control/lane_feedback_json'))):
        raise ValueError('Missing or incomplete isolated writer evidence')


FIELDS = (
    'unityFrameCount', 'physicsClockJson', 'position', 'rotation', 'velocity', 'speed',
    'trafficActorStationM', 'trafficActorSpeedMps',
    'trafficActorDesiredSpeedMps', 'trafficActorDesiredSpeedInitialized',
    'trafficActorIdmAccelMps2', 'trafficActorLeaderKind',
    'trafficActorReaction', 'egoAppliedIndicationJson', 'responseDepartureExperimentJson',
    'trafficDriverResponseObservationJson', 'trafficDriverResponseAuditJson',
)


def _packet_fields(raw):
    return ({name: raw.get(name) for name in FIELDS}
            if isinstance(raw, dict) else {'invalid_root': raw})


def snapshot(raw):
    """Detached snapshots can outlive the current HTTP request."""
    return deepcopy(_packet_fields(raw))


@lru_cache(maxsize=2 * HISTORY_CAPACITY)
def _finite_clock_epoch(raw):
    # Pure immutable clock text only; no observation, authority or result cache.
    try:
        value = json.loads(raw)['physics_time_s']
    except (ValueError, KeyError, TypeError):
        return False, None
    return (True, value) if type(value) in (int, float) and math.isfinite(value) else (False, None)


def _clock_epoch(state):
    try:
        raw = state['physicsClockJson']
        if type(raw) is str and len(raw) <= 4096:
            valid, value = _finite_clock_epoch(raw)
            if valid:
                return value
        # Preserve every original malformed/nonfinite value for strict rejection,
        # including mutable JSON values; none is borrowed from a cached object.
        return json.loads(raw)['physics_time_s']
    except (ValueError, KeyError, TypeError):
        return None


def receive_history(states, latest, after_physics_s):
    """Copy original queue values in receive order; retain malformed sources.

    The latest response fixes the upper epoch. Invalid clocks are retained for
    strict offline rejection instead of being repaired or quietly discarded.
    """
    if type(after_physics_s) not in (int, float) or not math.isfinite(after_physics_s) or after_physics_s < 0:
        raise ValueError('Native observation cursor must be a finite nonnegative physics epoch')
    through = _clock_epoch(latest)
    rows=[]
    for state in states:
        epoch = _clock_epoch(state)
        if (type(epoch) not in (int,float) or not math.isfinite(epoch)
                or epoch>after_physics_s):
            rows.append(snapshot(state))
    if len(rows)>HISTORY_CAPACITY:raise ValueError('Original bounded receive queue required')
    return dict(schema=HISTORY_SCHEMA,source='bridge_vehicle_state_receive_queue',capacity=HISTORY_CAPACITY,
        after_physics_s=after_physics_s,through_physics_s=through,
        through_unity_frame_count=latest.get('unityFrameCount'),rows=rows)


@dataclass(frozen=True)
class NativeObservationBatch:
    packets: tuple[str, ...]


def encode_receipt(raw, sequence, received_monotonic_ns):
    """Serialize the client's private response before returning to the caller.

    The recorder queues only the immutable JSON string. The latest-state
    request holds its history cursor until this call finishes, so there is
    no need to copy every actor and history row before encoding them.
    """
    history=raw.get(HISTORY_KEY) if isinstance(raw,dict) else None
    return json.dumps(dict(schema=SCHEMA,receipt_seq=sequence,
        received_monotonic_ns=received_monotonic_ns,capture_site='vehicle_state_latest_http_response',
        packet=_packet_fields(raw),native_post_history=history),separators=(',', ':'),allow_nan=True)
