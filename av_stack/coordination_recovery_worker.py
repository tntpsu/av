"""Bounded parallel recovery for one exact current admission input.

The worker never reads a live owner or sends commands. Results are accepted only
by the still-blocking caller for that input/epoch, within its existing feedback
deadline. No older result is carried into another frame.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import math
import multiprocessing
import pickle
import time
import uuid

from behavior.coordinated_options import initial_recovery


def _warmup():
    return True


def _payload(job, arguments):
    return pickle.dumps(dict(job=job, arguments=arguments), protocol=5)


def _calculate(blob, token):
    value = pickle.loads(blob)
    job = value['job']
    hold = initial_recovery(job, value['arguments'])
    return dict(token=token, input_sha256=hashlib.sha256(blob).hexdigest(),
        source_time_s=job['input'].time_s,
        source_unity_frame_count=job['source_unity_frame_count'],
        source_recording_frame=job['source_recording_frame'],
        assessment=hold['assessment'], kind=hold['kind'], horizon_s=hold['horizon_s'],
        command_authority=False)


@dataclass(frozen=True)
class RecoveryRequest:
    token: str
    input_sha256: str
    deadline_wall_s: float
    future: object | None


class InitialRecoveryWorker:
    """At most two outstanding calculations, including abandoned requests."""
    def __init__(self, *, executor=None, clock=time.monotonic):
        self.clock = clock
        self.executor = executor or ProcessPoolExecutor(
            max_workers=2, mp_context=multiprocessing.get_context('spawn'))
        self.warmup = [self.executor.submit(_warmup) for _ in range(2)]
        self.pending = {}
        self.closed = False
        self.current_token = None

    def prepare(self, job, arguments, *, deadline_wall_s):
        if self.closed:
            raise RuntimeError('Recovery worker is closed')
        self.current_token = None
        if not math.isfinite(deadline_wall_s) or deadline_wall_s <= self.clock():
            raise TimeoutError('Current feedback deadline already exhausted')
        if any(type(job.get(k)) is not int or job[k] < 0
               for k in ('source_recording_frame', 'source_unity_frame_count')):
            raise ValueError('Explicit current recovery source identity required')
        # Completed abandoned work is removed; outstanding work stays counted.
        self.pending = {k: f for k, f in self.pending.items() if not f.done()}
        blob = _payload(job, arguments)
        digest = hashlib.sha256(blob).hexdigest()
        token = uuid.uuid4().hex
        self.current_token = token
        future = None
        ready = all(f.done() and f.exception() is None for f in self.warmup)
        if ready and len(self.pending) < 2:
            future = self.executor.submit(_calculate, blob, token)
            self.pending[token] = future
        return RecoveryRequest(token, digest, deadline_wall_s, future)

    def finish(self, request, job, arguments, horizon_s):
        if self.closed:
            raise RuntimeError('Recovery worker is closed')
        if request.token != self.current_token:
            raise ValueError('Recovery request is no longer the current request')
        if request.future is not None and self.pending.get(request.token) is not request.future:
            raise ValueError('Recovery request does not belong to this worker')
        if hashlib.sha256(_payload(job, arguments)).hexdigest() != request.input_sha256:
            raise ValueError('Recovery request input changed')
        remaining = request.deadline_wall_s - self.clock()
        if remaining <= 0:
            raise TimeoutError('Current feedback deadline exhausted')
        if request.future is None:
            # Preserve the same-source serial path while starting/saturated.
            result = initial_recovery(job, arguments, horizon_s=horizon_s)
            delivery = 'serial_current_epoch'
        else:
            packet = request.future.result(timeout=remaining)
            if (not isinstance(packet, dict)
                    or packet.get('token') != request.token
                    or packet.get('input_sha256') != request.input_sha256
                    or packet.get('source_time_s') != job['input'].time_s
                    or packet.get('source_unity_frame_count') != job['source_unity_frame_count']
                    or packet.get('source_recording_frame') != job['source_recording_frame']
                    or packet.get('horizon_s') != horizon_s
                    or packet.get('command_authority') is not False
                    or packet.get('kind') != 'origin_hold_cancel'):
                raise ValueError('Recovery result does not belong to this exact current request')
            result = dict(assessment=packet['assessment'], kind=packet['kind'],
                          horizon_s=packet['horizon_s'])
            delivery = 'parallel_current_epoch'
        assessment = result['assessment']
        required = {'mapped_crossing', 'body_clearance', 'traffic_braking',
            'road_body_clearance', 'recovery_lane_containment',
            'lateral_acceleration', 'profile_completion'}
        checks = assessment.get('checks', {}) if isinstance(assessment, dict) else {}
        if (not isinstance(assessment, dict)
                or assessment.get('schema_version') != 'coupled_motion_assessment_v1'
                or assessment.get('command_authority') is not False
                or assessment.get('qualified_for_admission') is not False
                or not isinstance(checks, dict)
                or set(checks) != required
                or any(not isinstance(c, dict)
                       or c.get('status') not in ('pass', 'fail', 'not_applicable')
                       for c in checks.values())
                or assessment.get('result') != ('blocked' if any(
                    c['status'] == 'fail' for c in checks.values()) else 'conditional_pass')):
            raise ValueError('Complete independent recovery assessment required')
        if self.clock() > request.deadline_wall_s:
            raise TimeoutError('Recovery completed after current feedback deadline')
        result['delivery'] = dict(kind=delivery, input_sha256=request.input_sha256,
            source_time_s=job['input'].time_s,
            source_unity_frame_count=job['source_unity_frame_count'],
            source_recording_frame=job['source_recording_frame'])
        self.current_token = None
        return result

    def discard(self, request):
        if request.token == self.current_token:
            self.current_token = None
        if request.future is not None:
            request.future.cancel()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.current_token = None
        futures = [*self.warmup, *self.pending.values()]
        for future in futures:
            future.cancel()
        if all(future.done() for future in futures):
            # No calculation remains. Let the manager finish its public join
            # path so close returns with idle workers fully reaped.
            self.executor.shutdown(wait=True, cancel_futures=True)
        else:
            # Python3.14 is pinned locally and in CI. Pure calculation workers
            # have no command/file-write authority. Outstanding/faulty work must
            # not hold up reset or shutdown; kill only this executor's workers.
            self.executor.kill_workers()
        self.pending.clear()
