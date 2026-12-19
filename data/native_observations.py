"""Lossless, non-authoritative observations from actual vehicle GET receipts.

This channel records current native truth for offline validation. It neither
creates a camera frame nor supplies data to a planner or controller.
"""
from copy import deepcopy
from dataclasses import dataclass
import json

POLICY = 'recorded_vehicle_get_receipts_v2'
SCHEMA = 'recorded_native_vehicle_receipt_v2'
FIELDS = (
    'unityFrameCount', 'physicsClockJson', 'position', 'rotation', 'velocity', 'speed',
    'trafficActorStationM', 'trafficActorSpeedMps',
    'trafficActorDesiredSpeedMps', 'trafficActorDesiredSpeedInitialized',
    'trafficActorIdmAccelMps2', 'trafficActorLeaderKind',
    'trafficActorReaction', 'egoAppliedIndicationJson', 'responseDepartureExperimentJson',
    'trafficDriverResponseObservationJson', 'trafficDriverResponseAuditJson',
)


@dataclass(frozen=True)
class NativeObservationBatch:
    packets: tuple[str, ...]


def encode_receipt(raw, sequence, received_monotonic_ns):
    """Copy actual values before the caller can mutate them; retain invalid input.

    Missing values stay None and nonfinite JSON numbers stay nonfinite. The
    strict reader must reject them; capture must not replace them with zeros.
    """
    packet = ({name: deepcopy(raw.get(name)) for name in FIELDS}
              if isinstance(raw, dict) else {'invalid_root': deepcopy(raw)})
    return json.dumps(dict(schema=SCHEMA, receipt_seq=sequence,
        received_monotonic_ns=received_monotonic_ns,
        capture_site='vehicle_state_latest_http_response', packet=packet),
        separators=(',', ':'), allow_nan=True)
