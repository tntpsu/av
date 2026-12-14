"""The current-job worker integrates without granting older-epoch authority."""
from copy import deepcopy
from concurrent.futures import Future
import pickle

import pytest

from av_stack.coordination_recovery_worker import InitialRecoveryWorker
from behavior.coordinated_options import evaluate
from tests import test_coordinated_admission as helpers
from tests.test_coordinated_admission import scene
from tests.test_coordinated_assessment import scene as assessment_scene
from tests.test_coordinated_prediction import scene as motion_scene


class ImmediateExecutor:
    def __init__(self):
        self.closed = False

    def submit(self, fn, *args):
        future = Future()
        try:
            future.set_result(fn(*args))
        except Exception as error:
            future.set_exception(error)
        return future

    def kill_workers(self):
        self.closed = True

    def shutdown(self, *, wait, cancel_futures):
        assert wait and cancel_futures
        self.closed = True


@pytest.fixture(autouse=True)
def close_owned_workers():
    yield
    for runtime in [*helpers.active, *helpers.helpers.active_runtimes]:
        runtime.close()
    helpers.active.clear()
    helpers.helpers.active_runtimes.clear()


def test_current_parallel_result_matches_the_original_admission(scene):
    r, owner, raw, gov, obs, _, ref, fv = helpers.setup(scene)
    runtime = r.coordination_runtime
    assert runtime.recovery_worker is None  # Synthetic fixture began in shadow.
    original = runtime.admission(owner, obs, gov, raw, ref, fv, True)
    old = deepcopy(runtime.assessment)
    assert old['result'] == 'pass'
    r.prepare_lane(owner, raw)
    # Synthetic unit budget only; native startup supplies its actual camera
    # feedback deadline. This test checks source/protocol, not native cadence.
    owner._camera_lane_snapshot['feedback_deadline_physics_s'] = obs.t+10
    executor = ImmediateExecutor()
    runtime.recovery_worker = InitialRecoveryWorker(executor=executor)
    before = pickle.dumps((owner.controller, owner.acc_controller, owner.acc_sensor,
                           r.yield_runtime.planner))
    actual = runtime.admission(owner, obs, gov, raw, ref, fv, True)
    assert runtime.assessment['result'] == 'pass', runtime.assessment
    assert actual == original
    assert runtime.assessment['primary'] == old['primary']
    assert runtime.assessment['recovery'] == old['recovery']
    assert runtime.assessment['recovery_delivery']['kind'] == 'parallel_current_epoch'
    assert runtime.assessment['recovery_delivery']['source_time_s'] == obs.t
    assert before == pickle.dumps((owner.controller, owner.acc_controller, owner.acc_sensor,
                                   r.yield_runtime.planner))
    runtime.close()
    assert executor.closed and runtime.recovery_worker is None


@pytest.mark.parametrize('error', [TimeoutError('late'), ValueError('stale'), RuntimeError('child failed')])
def test_worker_failure_retains_original_owner_without_coordinated_authority(scene, error):
    r, owner, raw, gov, obs, _, ref, fv = helpers.setup(scene)
    runtime = r.coordination_runtime
    owner._camera_lane_snapshot['feedback_deadline_physics_s'] = obs.t+10
    class FailedWorker:
        discarded = False
        def prepare(self, *a, **kw):
            return object()
        def finish(self, *a, **kw):
            raise error
        def discard(self, request):
            self.discarded = True
        def close(self):
            pass
    worker = FailedWorker()
    runtime.recovery_worker = worker
    actual = runtime.admission(owner, obs, gov, raw, ref, fv, True)
    assert actual == obs
    assert runtime.assessment['result'] == 'unavailable'
    assert actual.coordinated_timing is None
    assert worker.discarded


def test_blocked_departure_never_uses_a_precomputed_recovery_to_authorize_motion():
    obs, owners = motion_scene()
    def forbidden(*args):
        pytest.fail('A blocked departure must not consume recovery authority')
    result = evaluate(dict(input=obs, owners=owners), envelope=assessment_scene()['envelope'],
        lateral_bound_m=.1, deadline_station_m=0, crossing_permitted=True,
        skip_blocked_recovery=True, recovery_provider=forbidden)
    assert result['primary']['result'] == 'blocked' and result['recovery'] is None


@pytest.mark.parametrize('fault', ['short_horizon', 'missing_check', 'wrong_time', 'child_error'])
def test_passing_primary_reply_must_still_be_complete_current_and_owned(scene, fault):
    r, owner, raw, gov, obs, _, ref, fv = helpers.setup(scene)
    runtime = r.coordination_runtime
    owner._camera_lane_snapshot['feedback_deadline_physics_s'] = obs.t+10
    class CorruptExecutor(ImmediateExecutor):
        def submit(self, fn, *args):
            future = super().submit(fn, *args)
            if fn.__name__ == '_calculate_departure':
                packet = future.result()
                assert packet['assessment']['result'] == 'conditional_pass'
                if fault == 'short_horizon':
                    packet['horizon_s'] -= .05
                elif fault == 'missing_check':
                    packet['assessment']['checks'].pop('deadline')
                elif fault == 'wrong_time':
                    packet['source_time_s'] += .02
                else:
                    failed = Future()
                    failed.set_exception(RuntimeError('primary child failed'))
                    return failed
            return future
    runtime.recovery_worker = InitialRecoveryWorker(executor=CorruptExecutor())
    actual = runtime.admission(owner, obs, gov, raw, ref, fv, True)
    assert actual == obs and actual.coordinated_timing is None
    assert runtime.assessment['result'] == 'unavailable'
