"""Control provenance only: immutable source identity and a thread-safe event journal."""
from collections import deque
import json
import threading
import time
import uuid


def _integer(value):
    try:
        if value is None or isinstance(value, bool):
            return -1
        integer = int(value)
        return integer if integer == value or isinstance(value, str) and value == str(integer) else -1
    except (ValueError, TypeError, OverflowError):
        return -1


def camera_source(frame_id, metadata):
    meta = metadata if isinstance(metadata, dict) else {}
    return dict(selected_frame_id=_integer(frame_id), source_frame_id=_integer(meta.get('source_frame_id')),
                unity_frame_count=_integer(meta.get('unity_frame_count')),
                physics_clock_json=meta.get('capture_clock_json') if isinstance(meta.get('capture_clock_json'), str) else '')


def source_context(writer, vehicle, camera=None, feedback_source="unknown"):
    vehicle = vehicle if isinstance(vehicle, dict) else {}
    return dict(schema='control_source_v1', writer=str(writer), feedback_source=str(feedback_source), camera=dict(camera or camera_source(None, None)),
                vehicle=dict(unity_frame_count=_integer(vehicle.get('unityFrameCount', vehicle.get('unity_frame_count'))),
                             physics_clock_json=vehicle.get('physicsClockJson') if isinstance(vehicle.get('physicsClockJson'), str) else ''))


class ControlJournal:
    def __init__(self, session=None):
        self.session = session or uuid.uuid4().hex
        self._lock = threading.Lock()
        self._command_seq = 0
        self._event_seq = 0
        self._events = deque(maxlen=4096)
        self._dropped_event_count = 0

    def _note(self, stage, command, **details):
        self._event_seq += 1
        if len(self._events) == self._events.maxlen:
            self._dropped_event_count += 1
        self._events.append(dict(event_seq=self._event_seq, session=self.session,
                                 command_seq=command['trace_seq'], stage=stage,
                                 host_monotonic_s=time.monotonic(), **details))

    def enqueue(self, command, context=None):
        try:
            context = json.loads(json.dumps(context or source_context('unspecified', {}), allow_nan=False))
        except (TypeError, ValueError):
            context = dict(schema='control_source_v1', writer='invalid', reason='unserializable_source_context')
        with self._lock:
            self._command_seq += 1
            command = dict(command, trace_session=self.session, trace_seq=self._command_seq)
            self._note('enqueued', command, source=context,
                       controls={key:command[key] for key in ('steering','throttle','brake')})
            return command

    def note(self, stage, command, **details):
        if not isinstance(command, dict) or command.get('trace_session') != self.session:
            return
        with self._lock:
            self._note(stage, command, **details)

    def drain_json(self):
        with self._lock:
            events = list(self._events)
            self._events.clear()
            return json.dumps(dict(schema='python_control_events_v1', session=self.session,
                                   last_event_seq=self._event_seq, dropped_event_count=self._dropped_event_count, events=events), separators=(',', ':'), allow_nan=False)
