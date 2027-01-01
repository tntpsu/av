"""Stop acquisition after its original interval in actually recorded body time."""
import math
import threading

from physics_clock_contract import parse_physics_clock


class RecordedPhysicsDuration:
    def __init__(self, target_s):
        if type(target_s) not in (int,float) or not math.isfinite(target_s) or target_s<=0:
            raise ValueError('Recorded physics duration requires a finite positive target')
        self.target_s=float(target_s)
        self._lock=threading.RLock()
        self._first=None
        self._latest=None
        self._frame=None
        self._rows=0
        self._error=None

    def observe(self, raw_clock, unity_frame_count):
        """Called for the same vehicle row queued for the original HDF writer."""
        with self._lock:
            if self._error is not None:return
            if type(unity_frame_count) is not int:
                self._error='invalid_recorded_frame_identity'
                return
            parsed=parse_physics_clock(raw_clock,expected_kind='vehicle',
                expected_unity_frame_count=unity_frame_count)
            if parsed.clock is None or not parsed.clock.pose_clock_supported:
                self._error=parsed.reason if parsed.clock is None else 'recorded_pose_clock_unsupported'
                return
            clock=parsed.clock
            if self._latest is not None and (clock.physics_time_s<self._latest or clock.unity_frame_count<self._frame):
                self._error='recorded_physics_epoch_rewound'
                return
            if self._first is None:self._first=clock.physics_time_s
            self._latest=clock.physics_time_s
            self._frame=clock.unity_frame_count
            self._rows+=1

    @property
    def error(self):
        with self._lock:return self._error

    @property
    def complete(self):
        with self._lock:
            return self._error is None and self._first is not None and self._latest-self._first>=self.target_s

    def snapshot(self):
        with self._lock:
            return dict(schema='recorded_physics_duration_v1',basis='recorded_physics',target_s=self.target_s,
                first_physics_time_s=self._first,last_physics_time_s=self._latest,
                span_s=None if self._first is None else self._latest-self._first,
                last_unity_frame_count=self._frame,vehicle_rows=self._rows,error=self._error,complete=self.complete)
