"""Command publication order using the real camera dispatcher, planner and PID.

Image/geometry/MPC output is synthetic; full coupled admission remains real.
The injected 35 ms Future wait is an ordering witness, not native qualification.
"""
from copy import deepcopy
import pickle
import time
from types import SimpleNamespace

import numpy as np
import pytest

from av_stack.orchestrator import AVStack
from av_stack.coordination_recovery_worker import InitialRecoveryWorker
from tests import test_coordinated_admission as helpers
from tests.test_coordinated_admission import scene
from tests.test_coordination_parallel_admission import ImmediateExecutor


@pytest.fixture(autouse=True)
def close_workers():
    yield
    for runtime in [*helpers.active, *helpers.helpers.active_runtimes]:
        runtime.close()
    helpers.active.clear()
    helpers.helpers.active_runtimes.clear()


def dispatcher(scene):
    route, source, raw, gov, obs, planner, ref, fv = helpers.setup(scene)
    raw["unityTime"] = obs.t
    owner = AVStack.__new__(AVStack)
    owner.__dict__.update(source.__dict__)
    owner._exit_route_runtime = route
    owner._lane_change_planner = planner
    owner._lane_target_index = obs.current_target
    owner._lane_model.lane_width_m = 3.6
    owner._lane_model.target_lane_index = obs.current_target
    owner._lane_change_path = None
    owner._lane_change_decision = None
    owner._last_regime = 1
    owner._lane_change_u = obs.station_m
    owner._lane_change_u_time = obs.t
    owner._prev_frame_control_sent_mono_s = None
    owner._camera_rolling_start_done = True
    owner._camera_was_holding = False
    owner._interframe_enabled = False
    # Synthetic ordering budget only, as in the parallel-admission fixture.
    # CPU contention must not turn this ordering test into native cadence credit.
    owner._camera_lane_snapshot.update(feedback_deadline_physics_s=obs.t+10.,
        observation_frame_id=9, observation_time_s=obs.t-.04)
    owner._camera_accepted_camera = None
    owner._lane_reference_source_used = 'camera_lane_map_context'
    owner.bridge = SimpleNamespace(get_latest_vehicle_state=lambda **kw: None,
                                   require_new_camera_prefetch_frames=False)
    fv.update(current_position={}, teleport_detected=False)
    gov.update(adjusted_target_speed=12., governor_target_speed_mps=12.,
               free_flow_target_speed_mps=12.)
    owner._pf_validate_frame = lambda *a: fv
    owner._apply_sync_packet_shadow = lambda *a: None
    owner._camera_lane_estimator = lambda: SimpleNamespace(sensors=[])
    owner._camera_lane_recover_pre_frame_history = lambda *a: 0
    owner._update_track_odometer = lambda *a: None
    owner._camera_lane_ingest = lambda *a, **kw: owner._camera_lane_snapshot
    owner._camera_lane_control_view = lambda raw: raw
    owner._camera_lane_ready = lambda: True
    owner._camera_lane_gating = lambda pr, gated: (pr, gated)
    owner._camera_lane_reference = lambda *a: None
    owner._camera_lane_apply_reference = lambda *a: None
    owner._pf_run_acc_sensor = lambda *a: {}
    owner._pf_run_perception = lambda *a: {}
    owner._pf_compute_lane_geometry = lambda *a, **kw: {}
    owner._pf_apply_lane_gating = lambda *a: {}
    owner._pf_score_perception_health = lambda *a: {}
    owner._pf_build_perception_output = lambda *a: {}
    owner._pf_run_speed_governor = lambda *a: gov
    owner._pf_apply_acc_override = lambda g, *a: g
    owner._pf_resolve_longitudinal_target = lambda g, *a: g
    owner._pf_plan_trajectory = lambda *a: dict(reference_point=ref)
    owner._pf_apply_safety = lambda cmd, *a: cmd
    owner._pf_update_frame_state = lambda *a, **kw: None
    owner.controller.update_last_steering_norm = lambda *a: None
    events, sent, notes, recorded = [], [], [], []
    expected_lon = deepcopy(owner.controller.longitudinal_controller)
    def control(lon, first):
        return lon.compute_control(current_speed=raw['speed'],
            reference_velocity=first.final_target_mps,
            reference_accel=first.reference_accel_mps2,
            reference_accel_is_idm=first.reference_accel_is_idm,
            dt=first.control_dt_s, current_curvature=first.curvature_per_m,
            min_speed_floor=first.min_speed_floor_mps, grade_rad=first.grade_rad,
            acc_state_code=first.acc_state, idm_accel_mps2=first.idm_accel_mps2)
    def steering(*a):
        first = route.coordination_runtime.preview_first_control(owner, gov, raw, ref, fv)
        route.note_prediction(owner, gov, raw, first)
        events.append('pid')
        throttle, brake = control(owner.controller.longitudinal_controller, first)
        return dict(steering=.01, throttle=throttle, brake=brake, regime=1)
    owner._pf_compute_steering = steering
    def send(cmd, *a, **kw):
        events.append('send')
        sent.append(deepcopy(cmd))
        return dict(control_sent_mono_s=time.monotonic())
    owner._pf_send_control = send
    owner._pf_record = lambda *a, **kw: recorded.append(deepcopy(a[5]))
    runtime = route.coordination_runtime
    def note(frozen, observation, decision, *a):
        notes.append((pickle.dumps(frozen.controller.longitudinal_controller),
                      observation, decision))
    runtime.note = note
    class WaitExecutor(ImmediateExecutor):
        def submit(self, fn, *args):
            future = super().submit(fn, *args)
            if fn.__name__ == '_calculate_departure':
                result = future.result
                def wait(timeout=None):
                    events.append('wait')
                    time.sleep(.035)
                    return result(timeout)
                future.result = wait
            return future
    runtime.recovery_worker = InitialRecoveryWorker(executor=WaitExecutor())
    first = runtime.preview_first_control(owner, gov, raw, ref, fv)
    before = pickle.dumps(owner.controller.longitudinal_controller)
    control(expected_lon, first)
    return SimpleNamespace(owner=owner, raw=raw, events=events, sent=sent, notes=notes,
        recorded=recorded, runtime=runtime, route=route, fv=fv, gov=gov, ref=ref,
        before=before, expected_lon=expected_lon)


def run(d):
    d.owner._process_frame(np.zeros((2, 2, 3), dtype=np.uint8), 10., d.raw,
                          camera_frame_id=9)


def test_camera_command_is_sent_before_same_input_worker_wait(scene):
    d = dispatcher(scene)
    run(d)
    assert d.runtime.assessment['result'] == 'pass', d.runtime.assessment
    assert d.events == ['pid', 'send', 'wait'], d.events
    assert len(d.sent) == len(d.recorded) == 1
    assert pickle.dumps(d.owner.controller.longitudinal_controller) == pickle.dumps(d.expected_lon)
    assert d.notes[0][0] == d.before
    assert d.notes[0][1].t == 10.
    assert d.runtime.assessment['current_gap_confirmation'] == dict(
        required_s=1., elapsed_s=0., target_lane=2, time_s=10.,
        basis='existing_current_measured_gap')


@pytest.mark.parametrize('fault', ['first_command', 'missing_first_command', 'nan_first_command',
    'first_command_type', 'stale_reply', 'missing_capture', 'double_capture',
    'source_at_send', 'source_during_wait', 'traffic_at_send', 'lane_model_at_send',
    'cycle_at_send', 'safety', 'regime',
    'clock_trace', 'target_trace', 'send_skipped', 'deadline', 'worker_error', 'blocked'])
def test_staged_failure_never_gets_new_lane_authority(scene, fault):
    d = dispatcher(scene)
    # A previously confirmed gap cannot bypass any latest departure veto.
    d.owner._lane_change_planner.prepare_lane = 2
    d.owner._lane_change_planner.prepare_since = 8.
    if fault in ('first_command', 'missing_first_command', 'nan_first_command',
                  'first_command_type', 'stale_reply', 'worker_error', 'blocked'):
        submit = d.runtime.recovery_worker.executor.submit
        def corrupt(fn, *args):
            future = submit(fn, *args)
            if fn.__name__ == '_calculate_departure':
                if fault == 'worker_error':
                    from concurrent.futures import Future
                    future = Future()
                    future.set_exception(RuntimeError('injected child fault'))
                else:
                    packet = future.result()
                    if fault == 'first_command':
                        packet['first_command']['throttle'] += .01
                    elif fault == 'missing_first_command':
                        packet.pop('first_command')
                    elif fault == 'nan_first_command':
                        packet['first_command']['throttle'] = float('nan')
                    elif fault == 'first_command_type':
                        packet['first_command']['throttle'] = True
                    elif fault == 'stale_reply':
                        packet['source_unity_frame_count'] += 1
                    else:
                        packet['assessment']['checks']['body_clearance']['status'] = 'fail'
                        packet['assessment']['result'] = 'blocked'
            return future
        d.runtime.recovery_worker.executor.submit = corrupt
    elif fault in ('missing_capture', 'double_capture'):
        hook = d.route.note_prediction
        def capture(*args):
            if fault == 'double_capture':
                hook(*args)
                hook(*args)
        d.route.note_prediction = capture
    elif fault in ('source_at_send', 'traffic_at_send', 'lane_model_at_send',
                   'cycle_at_send', 'clock_trace', 'target_trace',
                   'send_skipped', 'deadline'):
        send = d.owner._pf_send_control
        def changed(cmd, *args, **kw):
            if fault == 'source_at_send':
                d.owner._camera_lane_snapshot['mean'][0] += .1
            elif fault == 'traffic_at_send':
                d.raw['trafficActorStationM'][0] += 1.
            elif fault == 'lane_model_at_send':
                d.owner._lane_model.physical_lane_index = 2
            elif fault == 'cycle_at_send':
                d.owner._admission_cycle_token = object()
            elif fault == 'clock_trace':
                cmd['_command_trace_context']['vehicle']['physics_clock_json'] = ''
            elif fault == 'target_trace':
                cmd['_command_trace_context']['feedback']['target_lane_index'] = 2
            elif fault == 'deadline':
                # Exhaust the *original* pre-control budget without sleeping.
                d.owner._pending_exit_admission.deadline = 0.
            result = send(cmd, *args, **kw)
            return {} if fault == 'send_skipped' else result
        d.owner._pf_send_control = changed
    elif fault == 'source_during_wait':
        finish = d.runtime.recovery_worker.finish_departure
        def changed(*args):
            result = finish(*args)
            d.owner._camera_lane_snapshot['state']['time_s'] += .02
            return result
        d.runtime.recovery_worker.finish_departure = changed
    else:
        def safety(cmd, *args):
            return dict(cmd, **({'emergency_stop': True, 'throttle': 0., 'brake': 1.}
                               if fault == 'safety' else {'regime': 0}))
        d.owner._pf_apply_safety = safety
    run(d)
    assert d.runtime.assessment['result'] != 'pass', d.runtime.assessment
    assert d.route.last_intent['state'] == 'approach'
    assert d.owner._lane_change_path is None and d.owner._lane_target_index == 1
    assert d.owner._pending_exit_admission is None
    if fault == 'blocked':
        assert d.owner._lane_change_decision.reason == 'awaiting_coordinated_candidate'
        assert d.runtime.assessment['current_gap_confirmation']['elapsed_s'] == 2.
    assert pickle.dumps(d.owner.controller.longitudinal_controller) == pickle.dumps(d.expected_lon)


def test_committed_decision_keeps_published_origin_feedback_and_pre_pid_model(scene):
    d = dispatcher(scene)
    d.owner._lane_change_planner.prepare_lane = 2
    d.owner._lane_change_planner.prepare_since = 8.
    run(d)
    assert d.owner._lane_change_decision.reason == 'committed'
    assert d.owner._lane_target_index == 2
    assert d.sent[0]['_command_trace_context']['feedback']['target_lane_index'] == 1
    assert d.recorded[0]['_command_trace_context'] == d.sent[0]['_command_trace_context']
    assert d.sent[0]['_feedback_deadline_physics_s'] == 20.
    assert d.sent[0]['_command_trace_context']['camera']['selected_frame_id'] == 9
    assert d.sent[0]['_command_trace_context']['vehicle']['unity_frame_count'] == 300
    assert d.notes[0][0] == d.before
    assert d.notes[0][2].reason == 'committed'
    assert d.runtime.assessment['current_gap_confirmation'] == dict(
        required_s=1., elapsed_s=2., target_lane=2, time_s=10.,
        basis='existing_current_measured_gap')
    assert d.notes[0][1].station_m == d.owner._lane_change_path.u0
    assert d.events == ['pid', 'send', 'wait']


def test_duplicate_camera_cycle_cannot_reuse_a_pending_result(scene):
    d = dispatcher(scene)
    run(d)
    before = (list(d.events), pickle.dumps(d.owner._lane_change_planner))
    d.owner._pf_validate_frame = lambda *a: None
    run(d)
    assert (d.events, pickle.dumps(d.owner._lane_change_planner)) == before
    assert d.owner._admission_cycle_token is None
    assert d.owner._pending_exit_admission is None


def test_next_camera_cycle_cannot_reuse_previous_pre_control_capture(scene):
    d = dispatcher(scene)
    run(d)
    d.route.prepare_lane(d.owner, d.raw)
    d.route.note_prediction = lambda *a: None
    run(d)
    assert d.runtime.assessment['result'] == 'unavailable'
    assert 'pre-control capture' in d.runtime.assessment['reason']
    assert d.owner._lane_change_path is None


def test_staging_private_owners_preserve_aliases_and_ignore_real_pid_advance(scene):
    d = dispatcher(scene)
    from av_stack.exit_coordination import StagedAdmission
    d.owner._admission_cycle_token = object()
    pending = StagedAdmission(d.owner, d.route._prediction_context[0], d.gov,
                             d.raw, d.ref, d.fv, True)
    first = d.runtime.preview_first_control(d.owner, d.gov, d.raw, d.ref, d.fv)
    pending.capture(d.owner, d.gov, d.raw, first)
    assert pending.error is None
    assert pending.frozen._velocity_profile is pending.frozen._velocity_profile_base
    assert pending.frozen._velocity_profile is not d.owner._velocity_profile
    assert pending.frozen.controller.longitudinal_controller is not d.owner.controller.longitudinal_controller
    assert not hasattr(pending.frozen.controller, 'update_last_steering_norm')
    assert vars(pending.frozen.recorder) == vars(d.owner.recorder)
    d.owner.controller.longitudinal_controller.compute_control(12., 10., dt=.05)
    assert pickle.dumps(pending.frozen.controller.longitudinal_controller) == d.before
    pending.finish(d.owner, {}, None)
    with pytest.raises(ValueError, match='already consumed'):
        pending.finish(d.owner, {}, None)


@pytest.mark.parametrize('mode', ['shadow', 'off', 'direct', 'active_path'])
def test_existing_nonstaged_paths_keep_their_order(scene, mode):
    d = dispatcher(scene)
    if mode == 'direct':
        d.owner._pf_plan_lane_change(dict(reference_point=d.ref), d.gov, {}, d.raw, d.fv)
        assert d.events == ['wait']
        assert getattr(d.owner, '_pending_exit_admission', None) is None
        return
    if mode == 'shadow':
        d.runtime.qualification = None
    elif mode == 'off':
        d.route.coordination_runtime = None
    else:
        from av_stack.lane_change_reference import LaneChangePath
        d.owner._lane_change_path = LaneChangePath.minimum_jerk(400., 0., 3.6, 60., 1, 2, design_speed_mps=12.)
    if mode == 'off':
        # Synthetic controller needs no observer when the feature is off.
        d.route.coordination_runtime = SimpleNamespace(qualification=None,
            preview_first_control=d.runtime.preview_first_control,
            note=d.runtime.note)
    run(d)
    assert d.events == (['wait', 'pid', 'send'] if mode == 'active_path' else ['pid', 'send'])
    assert d.owner._pending_exit_admission is None


def test_real_camera_steering_hook_captures_before_live_pid_step():
    from tests.test_camera_feedback_writers import stack_fixture
    from av_stack.exit_route import ExitRouteRuntime
    owner, raw, meta = stack_fixture()
    seen = []
    original = owner._pf_compute_steering
    route = SimpleNamespace(coordination_runtime=object(),
                            estimator=owner._camera_lane_estimator_instance,
                            layout=lambda: owner._camera_lane_layout,
                            command_context=lambda: {})
    route.note_prediction = lambda *a: ExitRouteRuntime.note_prediction(route, *a)
    pending = SimpleNamespace(capture=lambda own, gov, vsd, first:
        seen.append((pickle.dumps(own.controller.longitudinal_controller), first)),
        finish=lambda *a: None)
    def compute(*args):
        # This narrow hook probe uses the ordinary camera fixture; the route
        # station adapter expects the joint snapshot's mean representation.
        owner._camera_lane_snapshot['mean'] = [owner._track_odometer_m, 0., 0., 0.]
        owner._exit_route_runtime = route
        owner._pending_exit_admission = pending
        return original(*args)
    owner._pf_compute_steering = compute
    before = pickle.dumps(owner.controller.longitudinal_controller)
    owner._process_frame(np.zeros((480, 640, 3), dtype=np.uint8), 10.013, raw,
                         camera_frame_id=21, camera_frame_meta=meta)
    assert len(seen) == 1
    assert seen[0][0] == before
    assert seen[0][1].control_dt_s > 0
    assert pickle.dumps(owner.controller.longitudinal_controller) != before
    assert owner.bridge.set_control_command.call_count == 1


@pytest.mark.parametrize('fault', ['rollback', 'post_jump'])
def test_staged_capture_preserves_existing_longitudinal_domain_gates(scene, fault):
    d = dispatcher(scene)
    hook = d.route.note_prediction
    def gated(*args):
        if fault == 'rollback':
            d.owner.controller.longitudinal_controller.rolling_back = True
        else:
            d.owner.post_jump_cooldown_frames = 3
        hook(*args)
    d.route.note_prediction = gated
    run(d)
    assert d.runtime.assessment['result'] == 'unavailable'
    assert 'Unmodified current longitudinal source required' in d.runtime.assessment['reason']
    assert d.owner._lane_change_path is None
    assert d.events == ['pid', 'send']
    assert not d.notes


def test_staged_serial_fallback_uses_the_same_published_first_command(scene):
    d = dispatcher(scene)
    d.runtime.recovery_worker.close()
    d.runtime.recovery_worker = None
    run(d)
    assert d.runtime.assessment['result'] == 'pass', d.runtime.assessment
    assert d.events == ['pid', 'send']
    assert d.notes[0][0] == d.before
    assert pickle.dumps(d.owner.controller.longitudinal_controller) == pickle.dumps(d.expected_lon)


def test_unavailable_independent_recovery_cannot_authorize_staged_departure(scene):
    d = dispatcher(scene)
    def fail(*a):
        raise TimeoutError('independent hold missing')
    d.runtime.recovery_worker.finish = fail
    run(d)
    assert d.runtime.assessment['result'] == 'unavailable'
    assert d.route.last_intent['state'] == 'approach'
    assert d.owner._lane_change_path is None
    assert d.events == ['pid', 'send', 'wait']


def test_staging_captures_the_original_budget_before_control(scene, monkeypatch):
    from av_stack.exit_coordination import StagedAdmission
    d = dispatcher(scene)
    d.owner._admission_cycle_token = object()
    d.owner._camera_lane_snapshot['feedback_deadline_physics_s'] = 10.2
    monkeypatch.setattr('av_stack.exit_coordination.time.monotonic', lambda: 100.)
    pending = StagedAdmission(d.owner, d.route._prediction_context[0], d.gov,
                             d.raw, d.ref, d.fv, True)
    assert pending.started == 100.
    assert pending.deadline == pytest.approx(100.2, abs=1e-12)
    monkeypatch.setattr('av_stack.exit_coordination.time.monotonic', lambda: 100.15)
    assert pending.deadline == pytest.approx(100.2, abs=1e-12)
