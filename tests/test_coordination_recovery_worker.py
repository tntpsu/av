"""Exact-epoch protocol, bounded work, failures and real process parity."""
from concurrent.futures import Future
from dataclasses import replace
import time

import pytest

from av_stack.coordination_recovery_worker import InitialRecoveryWorker, _calculate, _warmup
from behavior.coordinated_options import assessment_arguments, initial_recovery, evaluate
from tests.test_coordinated_assessment import scene
from tests.test_coordinated_prediction import scene as motion_scene


class ManualExecutor:
    def __init__(self):
        self.calls = []
        self.closed = False

    def submit(self, fn, *args):
        future = Future()
        if fn is _warmup:
            future.set_result(True)
        else:
            future.set_running_or_notify_cancel()
            self.calls.append((fn, args, future))
        return future

    def complete(self, index=-1, transform=lambda packet: packet):
        fn, args, future = self.calls[index]
        future.set_result(transform(fn(*args)))

    def kill_workers(self):
        self.closed = True

    def shutdown(self, *, wait, cancel_futures):
        assert wait and cancel_futures
        self.closed = True


def inputs():
    obs, owners = motion_scene()
    job = dict(input=obs, owners=owners, source_recording_frame=7,
               source_unity_frame_count=100)
    context = dict(envelope=scene()['envelope'], lateral_bound_m=.1,
                   deadline_station_m=700, crossing_permitted=True)
    return job, context, assessment_arguments(job, **context)


def prepared():
    job, context, arguments = inputs()
    executor = ManualExecutor()
    clock = [0.]
    worker = InitialRecoveryWorker(executor=executor, clock=lambda: clock[0])
    request = worker.prepare(job, arguments, deadline_wall_s=1.)
    expected = initial_recovery(job, arguments)
    return job, context, arguments, executor, clock, worker, request, expected


def test_exact_current_result_matches_the_original_independent_hold():
    job, _, args, executor, _, worker, request, expected = prepared()
    executor.complete()
    result = worker.finish(request, job, args, expected['horizon_s'])
    assert result['assessment'] == expected['assessment']
    assert result['kind'] == expected['kind']
    assert result['delivery']['kind'] == 'parallel_current_epoch'
    with pytest.raises(ValueError, match='current request'):
        worker.finish(request, job, args, expected['horizon_s'])
    worker.close()
    assert executor.closed


@pytest.mark.parametrize('fault', [
    'token', 'hash', 'time', 'native_frame', 'recording_frame', 'horizon',
    'authority', 'kind', 'missing_check', 'unknown_check', 'inconsistent_result', 'authority_flag',
])
def test_wrong_or_incomplete_reply_cannot_authorize_recovery(fault):
    job, _, args, executor, _, worker, request, expected = prepared()
    def corrupt(packet):
        field = dict(token='token', hash='input_sha256', time='source_time_s',
            native_frame='source_unity_frame_count', recording_frame='source_recording_frame',
            horizon='horizon_s', authority='command_authority', kind='kind').get(fault)
        if field is not None:
            packet[field] = 'stale' if field in ('token', 'input_sha256', 'kind') else -1
        elif fault == 'missing_check':
            packet['assessment']['checks'].pop('body_clearance')
        elif fault == 'unknown_check':
            packet['assessment']['checks']['body_clearance']['status'] = 'not_evaluated'
        elif fault == 'inconsistent_result':
            packet['assessment']['result'] = 'blocked'
        else:
            packet['assessment']['command_authority'] = True
        return packet
    executor.complete(transform=corrupt)
    with pytest.raises(ValueError):
        worker.finish(request, job, args, expected['horizon_s'])
    worker.close()


def test_changed_input_and_an_older_request_are_rejected():
    job, _, args, executor, _, worker, request, expected = prepared()
    executor.complete()
    changed = dict(job, input=replace(job['input'], speed_mps=job['input'].speed_mps+.01))
    with pytest.raises(ValueError, match='input changed'):
        worker.finish(request, changed, args, expected['horizon_s'])
    newer = worker.prepare(job, args, deadline_wall_s=1.)
    with pytest.raises(ValueError, match='current request'):
        worker.finish(request, job, args, expected['horizon_s'])
    worker.discard(newer)
    with pytest.raises(ValueError, match='current request'):
        worker.finish(newer, job, args, expected['horizon_s'])
    worker.close()


def test_failed_new_request_also_invalidates_an_older_reply():
    job, _, args, executor, _, worker, request, expected = prepared()
    executor.complete()
    with pytest.raises(ValueError):
        worker.prepare(dict(job, source_unity_frame_count=None), args, deadline_wall_s=1.)
    with pytest.raises(ValueError, match='current request'):
        worker.finish(request, job, args, expected['horizon_s'])
    worker.close()


@pytest.mark.parametrize('value', [None, [], {'checks': []}])
def test_malformed_recovery_reply_is_unavailable(value):
    job, _, args, executor, _, worker, request, expected = prepared()
    def corrupt(packet):
        if value is None:
            return None
        packet['assessment'] = value
        return packet
    executor.complete(transform=corrupt)
    with pytest.raises(ValueError):
        worker.finish(request, job, args, expected['horizon_s'])
    worker.close()


def test_missing_reply_times_out_and_never_becomes_a_later_result():
    job, _, args, executor, _, worker, request, expected = prepared()
    request = replace(request, deadline_wall_s=.001)
    with pytest.raises(TimeoutError):
        worker.finish(request, job, args, expected['horizon_s'])
    worker.discard(request)
    executor.complete()
    with pytest.raises(ValueError, match='current request'):
        worker.finish(request, job, args, expected['horizon_s'])
    worker.close()


def test_abandoned_work_stays_bounded_and_saturation_uses_current_serial_hold():
    job, _, args, executor, _, worker, first, expected = prepared()
    worker.discard(first)
    second = worker.prepare(job, args, deadline_wall_s=1.)
    worker.discard(second)
    third = worker.prepare(job, args, deadline_wall_s=1.)
    assert third.future is None and len(executor.calls) == len(worker.pending) == 2
    result = worker.finish(third, job, args, expected['horizon_s'])
    assert result['assessment'] == expected['assessment']
    assert result['delivery']['kind'] == 'serial_current_epoch'
    executor.complete(0)
    executor.complete(1)
    fourth = worker.prepare(job, args, deadline_wall_s=1.)
    assert fourth.future is not None and len(worker.pending) == 1
    worker.close()


def test_expired_and_late_reply_are_rejected_without_extending_feedback_deadline():
    job, _, args, executor, clock, worker, request, expected = prepared()
    clock[0] = 2.
    with pytest.raises(TimeoutError):
        worker.finish(request, job, args, expected['horizon_s'])
    clock[0] = 0.
    packet = _calculate(*executor.calls[0][1])
    def late_result(timeout):
        assert timeout == 1.
        clock[0] = 2.
        return packet
    request.future.result = late_result
    with pytest.raises(TimeoutError, match='after current feedback deadline'):
        worker.finish(request, job, args, expected['horizon_s'])
    worker.close()


def test_timeout_child_error_and_closed_worker_do_not_produce_a_result():
    job, _, args, executor, _, worker, request, expected = prepared()
    request.future.set_exception(RuntimeError('child failed'))
    with pytest.raises(RuntimeError, match='child failed'):
        worker.finish(request, job, args, expected['horizon_s'])
    worker.close()
    worker.close()
    with pytest.raises(RuntimeError, match='closed'):
        worker.prepare(job, args, deadline_wall_s=1.)
    with pytest.raises(RuntimeError, match='closed'):
        worker.finish(request, job, args, expected['horizon_s'])


def test_invalid_source_identity_cannot_start_a_request():
    job, _, args, executor, _, worker, _, _ = prepared()
    for field in ('source_recording_frame', 'source_unity_frame_count'):
        with pytest.raises(ValueError, match='source identity'):
            worker.prepare(dict(job, **{field: None}), args, deadline_wall_s=1.)
    with pytest.raises(TimeoutError):
        worker.prepare(job, args, deadline_wall_s=0.)
    worker.close()


def test_real_spawned_worker_preserves_assessment_and_terminates_owned_processes():
    job, _, args = inputs()
    expected = initial_recovery(job, args)
    worker = InitialRecoveryWorker()
    processes = []
    try:
        assert all(f.result(timeout=15) for f in worker.warmup)
        processes = list(worker.executor._processes.values())
        request = worker.prepare(job, args, deadline_wall_s=time.monotonic()+10)
        result = worker.finish(request, job, args, expected['horizon_s'])
        assert result['assessment'] == expected['assessment']
        assert result['delivery']['kind'] == 'parallel_current_epoch'
    finally:
        worker.close()
    for process in processes:
        process.join(timeout=3)
        assert not process.is_alive()


def test_default_diagnostics_keep_full_recovery_forecast():
    job, context, args = inputs()
    result = evaluate(job, **context)
    hold = initial_recovery(job, args, horizon_s=result['prediction']['trace'][-1]['time_s'])
    assert result['recovery'] == hold['assessment']
    assert result['recovery_prediction'] == hold['prediction']


def prepared_pair():
    job, context, args = inputs()
    executor = ManualExecutor()
    clock = [0.]
    worker = InitialRecoveryWorker(executor=executor, clock=lambda: clock[0])
    request = worker.prepare(job, args, deadline_wall_s=1., include_primary=True)
    return job, context, args, executor, clock, worker, request


def test_both_branches_match_the_original_full_same_input_results():
    job, context, args, executor, _, worker, request = prepared_pair()
    before = __import__('pickle').dumps(job)
    expected = evaluate(job, **context, skip_blocked_recovery=True)
    executor.complete(0)
    executor.complete(1)
    actual = worker.finish_departure(request, job, args)
    assert actual['primary'] == expected['primary']
    assert actual['recovery'] == expected['recovery']
    assert actual['primary_delivery']['kind'] == 'parallel_current_epoch'
    assert __import__('pickle').dumps(job) == before
    assert len(worker.pending) == 2
    worker.close()


@pytest.mark.parametrize('fault', [
    'token', 'hash', 'time', 'native_frame', 'recording_frame', 'horizon', 'authority',
    'kind', 'missing_check', 'unknown_check', 'inconsistent_result', 'authority_flag', 'malformed',
])
def test_wrong_or_incomplete_departure_reply_cannot_authorize_a_crossing(fault):
    job, _, args, executor, _, worker, request = prepared_pair()
    def corrupt(packet):
        field = dict(token='token', hash='input_sha256', time='source_time_s',
            native_frame='source_unity_frame_count', recording_frame='source_recording_frame',
            horizon='horizon_s', authority='command_authority', kind='kind').get(fault)
        if field is not None:
            packet[field] = 'stale' if field in ('token', 'input_sha256', 'kind') else -1
        elif fault == 'missing_check':
            packet['assessment']['checks'].pop('body_clearance')
        elif fault == 'unknown_check':
            packet['assessment']['checks']['body_clearance']['status'] = 'not_evaluated'
        elif fault == 'inconsistent_result':
            packet['assessment']['result'] = 'blocked' if packet['assessment']['result'] != 'blocked' else 'conditional_pass'
        elif fault == 'malformed':
            return None
        else:
            packet['assessment']['command_authority'] = True
        return packet
    executor.complete(0)
    executor.complete(1, transform=corrupt)
    with pytest.raises(ValueError):
        worker.finish_departure(request, job, args)
    worker.close()


def test_blocked_primary_never_waits_for_or_consumes_the_other_branch():
    job, _, args, executor, _, worker, request = prepared_pair()
    worker.discard(request)
    executor.complete(0)
    executor.complete(1)
    args = dict(args, deadline_station_m=0.)
    request = worker.prepare(job, args, deadline_wall_s=1., include_primary=True)
    executor.complete(3)  # Hold intentionally remains running.
    actual = worker.finish_departure(request, job, args)
    assert actual['primary']['result'] == 'blocked' and actual['recovery'] is None
    assert not request.future.done()
    worker.discard(request)
    assert len(worker.pending) == 2
    worker.close()


def test_pair_saturation_keeps_original_current_serial_fallback_and_two_slot_bound():
    job, _, args, executor, _, worker, request = prepared_pair()
    worker.discard(request)
    second = worker.prepare(job, args, deadline_wall_s=1., include_primary=True)
    assert second.future is second.primary_future is None
    assert len(worker.pending) == len(executor.calls) == 2
    executor.complete(0)
    executor.complete(1)
    third = worker.prepare(job, args, deadline_wall_s=1., include_primary=True)
    assert third.future is not None and third.primary_future is not None
    assert len(worker.pending) == 2
    worker.close()


def test_departure_late_changed_old_and_failed_results_never_transfer_to_another_epoch():
    job, _, args, executor, clock, worker, request = prepared_pair()
    executor.complete(0)
    executor.complete(1)
    changed = dict(job, input=replace(job['input'], speed_mps=job['input'].speed_mps+.01))
    with pytest.raises(ValueError, match='input changed'):
        worker.finish_departure(request, changed, args)
    clock[0] = 2.
    with pytest.raises(TimeoutError):
        worker.finish_departure(request, job, args)
    clock[0] = 0.
    newer = worker.prepare(job, args, deadline_wall_s=1., include_primary=True)
    with pytest.raises(ValueError, match='current worker'):
        worker.finish_departure(request, job, args)
    newer.primary_future.set_exception(RuntimeError('departure child failed'))
    with pytest.raises(RuntimeError, match='departure child failed'):
        worker.finish_departure(newer, job, args)
    worker.discard(newer)
    with pytest.raises(ValueError, match='current worker'):
        worker.finish_departure(newer, job, args)
    worker.close()


def test_real_pair_performs_no_primary_forecast_on_the_waiting_control_thread(monkeypatch):
    import av_stack.coordination_recovery_worker as module
    job, context, args = inputs()
    expected = evaluate(job, **context, skip_blocked_recovery=True)
    worker = InitialRecoveryWorker()
    try:
        assert all(f.result(timeout=15) for f in worker.warmup)
        def forbidden(*a, **kw):
            pytest.fail('Primary forecast executed on waiting control thread')
        monkeypatch.setattr(module, 'initial_departure', forbidden)
        request = worker.prepare(job, args, deadline_wall_s=time.monotonic()+10, include_primary=True)
        actual = worker.finish_departure(request, job, args)
        assert actual['primary'] == expected['primary']
        assert actual['recovery'] == expected['recovery']
    finally:
        worker.close()
