"""Feedback scheduling checks without wall-time performance assertions."""
import asyncio
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

import bridge.server as srv
from tests.test_fresh_camera_prefetch import asgi_get, camera_server, fresh_client
from tests.test_native_observation_capture import raw


def test_idle_wakeup_does_not_consume_or_fabricate_a_frame(monkeypatch):
    client = fresh_client()
    frame = (object(), 3., 77, {"capture_clock_json": "original"})
    waited = Mock()
    monkeypatch.setattr(client._cam_ready, "wait", waited)
    client.wait_for_camera_or_timeout(.011)
    waited.assert_called_once_with(.011)
    assert client.get_latest_camera_frame_with_metadata() is None
    client._cam_slot = frame
    client._cam_ready.set()
    client.wait_for_camera_or_timeout(.012)
    assert client.get_latest_camera_frame_with_metadata() is frame
    assert client.get_latest_camera_frame_with_metadata() is None
    assert not client._cam_ready.is_set()


@pytest.mark.parametrize("mode", ["stopped", "other_camera", "legacy"])
def test_unrelated_camera_does_not_accelerate_poll(monkeypatch, mode):
    client = fresh_client()
    client._cam_ready.set()
    if mode == "stopped":
        client._cam_stop.set()
    if mode == "other_camera":
        client._prefetch_camera_id = "top_down"
    if mode == "legacy":
        client.require_new_camera_prefetch_frames = False
    sleep = Mock()
    monkeypatch.setattr("bridge.client.time.sleep", sleep)
    client.wait_for_camera_or_timeout(.019)
    sleep.assert_called_once_with(.019)


def test_arrival_during_vehicle_request_keeps_original_frame_and_both_clocks():
    client = fresh_client()
    frame = (object(), 3., 77, {"capture_clock_json": "original"})
    vehicle = raw()
    def complete():
        client._cam_slot = frame
        client._cam_ready.set()
        return vehicle, 0.5
    client._parallel_executor = SimpleNamespace(submit=lambda worker: SimpleNamespace(result=complete))
    image, state, front_ready, vehicle_ready = client.get_latest_camera_and_vehicle_parallel()
    assert image is frame and state is vehicle
    assert front_ready > vehicle_ready == .5
    assert client.get_latest_camera_frame_with_metadata() is None


def test_only_new_frame_for_requested_camera_wakes_readers_and_cancellation_cleans_up(camera_server):
    stream = io.BytesIO()
    Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(stream, format="JPEG")
    async def run():
        async def send(stream_id, fid):
            await srv._decode_and_store_camera_frame(stream.getvalue(), "1.0", str(fid), stream_id)
        await send("front_center", 1)
        async def read():
            return await srv.get_latest_camera_frame_raw("front_center", 1, 100)
        tasks = [asyncio.create_task(read()) for _ in range(3)]
        await asyncio.sleep(0)
        assert len(srv.camera_frame_waiters) == 3
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]
        await send("top_down", 2)
        assert all(not w.done() for w in srv.camera_frame_waiters)
        await send("front_center", 1)
        await asyncio.sleep(0)
        assert not any(task.done() for task in tasks[1:])
        await send("front_center", 2)
        results = await asyncio.gather(*tasks[1:])
        assert all(result.headers["X-AV-Frame-Id"] == "2" for result in results)
        assert not srv.camera_frame_waiters
        assert (await srv.get_latest_camera_frame_raw("front_center", 2, 1)).status_code == 204
        assert not srv.camera_frame_waiters
    asyncio.run(run())


def test_native_wire_receipts_preserve_each_sample_and_sanitized_state(monkeypatch):
    previous = raw()
    latest = raw(1.02, 51)
    latest["optional"] = float("nan")
    monkeypatch.setattr(srv, "latest_vehicle_state", latest)
    monkeypatch.setattr(srv, "vehicle_state_queue", [previous, previous, latest])
    async def run():
        for cursor in (None, .99):
            opts = dict(own_history_after_physics_s=.99, include_response_history=True,
                        native_observation_after_physics_s=cursor, native_observation_history=cursor is None)
            original = await srv.get_latest_vehicle_state(**opts)
            from urllib.parse import urlencode
            response = await asgi_get("/api/vehicle/state/latest", urlencode(
                {k: v for k, v in opts.items() if v is not None}).encode())
            assert response.status_code == 200
            assert json.loads(response.content) == original and original["optional"] is None
            history = original["_native_observation_receive_history"]
            assert len(history["rows"]) == (0 if cursor is None else 3)
    asyncio.run(run())


@pytest.mark.parametrize("connected", [False, True])
def test_missing_frame_preserves_interframe_writer_and_original_timeout(monkeypatch, connected):
    import av_stack.orchestrator as orchestrator
    import av_stack.runtime_gc as runtime_gc
    monkeypatch.setattr(runtime_gc, "RuntimeGcEpoch", Mock())
    events = []
    clock = SimpleNamespace(time=lambda: 1., monotonic=lambda: 1.,
                            sleep=lambda dt: events.append(("sleep", dt)))
    monkeypatch.setattr(orchestrator, "time", clock)
    owner = SimpleNamespace(
        config={"trajectory": {"lane_reference_source": "camera_lane_map_context"}},
        safety_config={}, _exit_route_runtime=object() if connected else None,
        _wait_for_bridge=lambda **kw: True, _wait_for_first_frame=lambda **kw: True,
        _track_end_reached=Mock(side_effect=[None, None, "done"]),
        _interframe_enabled=True, _interframe_cfg=SimpleNamespace(min_interframe_dt_s=.025),
        sync_packet_mode=orchestrator.PACKET_MODE_PACKET_SHADOW,
        _last_full_frame_context={"prior": True},
        _fetch_legacy_ingest_inputs=lambda: (None, None, 0., 0.),
        _run_interframe_update=lambda: events.append("hold"),
        bridge=SimpleNamespace(wait_for_camera_or_timeout=lambda dt: events.append(("wake", dt))),
        stop=lambda: events.append("stop"),
    )
    orchestrator.AVStack.run(owner)
    assert events == [("sleep", .025), "hold", ("wake" if connected else "sleep", .025), "hold", "stop"]


def paired_owner():
    from tests.test_camera_early_history import owner, own
    stack = owner()
    stack._exit_route_runtime = SimpleNamespace(estimator=stack._camera_lane_estimator_instance)
    del stack._camera_lane_estimator_instance
    stack._parallel_vehicle_state_fetch = True
    early = dict(own(10.), _camera_own_sensor_history=[])
    stack.last_processed_unity_frame_count = early["unityFrameCount"]
    stack.last_camera_frame_id = 60
    frame = (object(), 10., 61, {"capture_clock_json": "unchanged"})
    stack.bridge.get_latest_camera_and_vehicle_parallel.return_value = (frame, early, 1., 2.)
    return stack, frame, early


def test_repeated_early_state_can_pair_once_with_a_genuinely_newer_receipt():
    from tests.test_camera_early_history import own
    stack, frame, early = paired_owner()
    later = dict(own(10.04), _camera_own_sensor_history=[own(10.02), own(10.04)])
    stack.bridge.refresh_repeated_vehicle_frame.return_value = later
    image, state, front_time, state_time = stack._fetch_legacy_ingest_inputs()
    assert image is frame and state is later and front_time == 1. and state_time > 2.
    assert stack._camera_early_history_receipt[0] is later
    assert stack.last_processed_unity_frame_count == early["unityFrameCount"]
    stack.bridge.refresh_repeated_vehicle_frame.assert_called_once_with(
        early["unityFrameCount"], own_history_after_physics_s=10.)


@pytest.mark.parametrize("fault", ["timeout", "duplicate", "older", "missing", "clock", "missing_history"])
def test_failed_refresh_still_hits_the_original_duplicate_guard(fault):
    from tests.test_camera_early_history import own
    stack, frame, early = paired_owner()
    later = dict(own(10.04), _camera_own_sensor_history=[])
    stack.bridge.refresh_repeated_vehicle_frame.return_value = {
        "timeout": None, "duplicate": early, "older": own(9.98),
        "missing": {}, "clock": dict(later, physicsClockJson=early["physicsClockJson"]),
        "missing_history": own(10.04),
    }[fault]
    stack.frame_count = 1
    result = stack._fetch_legacy_ingest_inputs()
    assert result == (frame, early, 1., 2.)
    assert stack._pf_validate_frame(frame[1], result[1]) is None
    assert stack.bridge.refresh_repeated_vehicle_frame.call_count == 1


@pytest.mark.parametrize("reason", ["same_image", "missing", "ordinary", "first", "new_vehicle", "fallback"])
def test_no_repair_without_new_image_and_exact_duplicate_vehicle(reason):
    stack, frame, early = paired_owner()
    if reason == "same_image":
        stack.last_camera_frame_id = frame[2]
    if reason == "missing":
        stack.bridge.get_latest_camera_and_vehicle_parallel.return_value = (None, early, 1., 2.)
    if reason == "ordinary":
        stack._exit_route_runtime = None
    if reason == "first":
        stack._exit_route_runtime.estimator.sensors.clear()
    if reason == "new_vehicle":
        stack.last_processed_unity_frame_count -= 1
    stack._fetch_legacy_ingest_inputs(include_vehicle=reason == "fallback")
    stack.bridge.refresh_repeated_vehicle_frame.assert_not_called()


def test_vehicle_wait_timeout_duplicate_cancellation_and_next_real_post(monkeypatch):
    from collections import deque
    from tests.test_bridge_vehicle_state_sanitization import _base_state
    monkeypatch.setattr(srv, "vehicle_state_queue", deque(maxlen=600))
    monkeypatch.setattr(srv, "latest_vehicle_state", dict(_base_state(), unityFrameCount=5))
    async def run():
        async def wait():
            return await srv.latest_vehicle_response(wait_after_unity_frame=5)
        assert (await wait())["unityFrameCount"] == 5
        assert not srv.vehicle_frame_waiters
        task = asyncio.create_task(wait())
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not srv.vehicle_frame_waiters
        actual = asyncio.create_task(wait())
        await asyncio.sleep(0)
        assert len(srv.vehicle_frame_waiters) == 1
        await srv.receive_vehicle_state(srv.VehicleState(**_base_state(), unityFrameCount=6))
        assert (await actual)["unityFrameCount"] == 6
        assert not srv.vehicle_frame_waiters
    asyncio.run(run())


def test_retry_preserves_original_receipts_and_native_cursor():
    from copy import deepcopy
    from tests.test_native_observation_capture import client, with_history
    first, second = raw(), raw(1.04, 52)
    bridge, calls = client([with_history(first), with_history(second, [second], 1.)])
    recorded = []
    bridge.set_native_observation_sink(lambda x: recorded.append(deepcopy(x)))
    bridge.get_latest_vehicle_state()
    retry = bridge.refresh_repeated_vehicle_frame(50, own_history_after_physics_s=1., include_response_history=True)
    assert retry == second and len(recorded) == 2
    assert calls[1][1]["params"] == dict(own_history_after_physics_s=1., include_response_history=True,
                                         wait_after_unity_frame=50, native_observation_after_physics_s=1.)
    assert calls[1][1]["timeout"] == .020


def test_route_owner_supplies_response_cursor_before_first_reset_and_after_handoff():
    from av_stack.response_prediction import ResponseCoordinationRuntime
    stack, _, _ = paired_owner()
    route = stack._exit_route_runtime
    route.coordination_runtime = ResponseCoordinationRuntime.__new__(ResponseCoordinationRuntime)
    assert stack._camera_early_history_options() == {
        "own_history_after_physics_s": 10., "include_response_history": True}
    stack._camera_lane_estimator_instance = route.estimator
    route.estimator = SimpleNamespace(sensors=[])
    assert stack._camera_early_history_options() == {}
    route.estimator.sensors.append(SimpleNamespace(time_s=10.2))
    assert stack._camera_early_history_options() == {
        "own_history_after_physics_s": 10.2, "include_response_history": True}


def test_actual_exit_route_uses_the_same_early_receipt_for_sensor_recovery():
    from tests.test_camera_early_history import own
    stack, _, _ = paired_owner()
    stack._exit_route_runtime.layout = Mock()
    latest = dict(own(10.04), _camera_own_sensor_history=[own(10.02), own(10.04)])
    stack.bridge.refresh_repeated_vehicle_frame.return_value = latest
    stack._camera_lane_admit_own_history = Mock(return_value=1)
    _, state, _, _ = stack._fetch_legacy_ingest_inputs()
    assert stack._camera_lane_recover_pre_frame_history(state) == 1
    stack.bridge.get_latest_vehicle_state.assert_not_called()
    stack._camera_lane_admit_own_history.assert_called_once_with(
        latest, after_physics_s=10., through_physics_s=10.04, include_endpoint=False)


@pytest.mark.parametrize("period_ms,expected", [(25, 25), (12, 12), (50, 25), (8, 8)])
def test_repeated_pose_retry_uses_at_most_one_exit_poll(period_ms, expected):
    from tests.test_camera_early_history import own
    from tests.test_physics_clock import snapshot
    stack, frame, early = paired_owner()
    stack._interframe_enabled = True
    stack._interframe_cfg = SimpleNamespace(min_interframe_dt_s=period_ms / 1000.)
    frame[3].update(source_frame_id=61, unity_frame_count=1499,
                    capture_clock_json=snapshot('camera', 61, 1499, 9.98))
    later = dict(own(10.04), _camera_own_sensor_history=[own(10.02), own(10.04)])
    stack.bridge.refresh_repeated_vehicle_frame.return_value = later
    result = stack._fetch_legacy_ingest_inputs()
    assert result[:3] == (frame, later, 1.)
    stack.bridge.refresh_repeated_vehicle_frame.assert_called_once_with(
        early["unityFrameCount"], own_history_after_physics_s=10., camera_pair_wait_ms=expected)


@pytest.mark.parametrize('arrival_ms', [15, 22, 31])
def test_camera_pair_wait_includes_late_pose_but_never_renews_budget(monkeypatch, arrival_ms):
    # Virtual time. Repeated publications keep the original absolute cutoff.
    from tests.test_bridge_vehicle_state_sanitization import _base_state
    from collections import deque
    monkeypatch.setattr(srv, 'vehicle_state_queue', deque(maxlen=600))
    monkeypatch.setattr(srv, 'latest_vehicle_state', dict(_base_state(), unityFrameCount=5))
    class Clock:
        now = 0.
        def time(self):
            return self.now
        def create_future(self):
            return asyncio.get_running_loop().create_future()
        async def wait_for(self, waiter, timeout):
            self.now += min(.005, timeout, arrival_ms / 1000. - self.now)
            if self.now >= arrival_ms / 1000.:
                srv.latest_vehicle_state['unityFrameCount'] = 6
            elif self.now >= .025:
                raise asyncio.TimeoutError
    clock = Clock()
    monkeypatch.setattr(srv, 'asyncio', SimpleNamespace(get_running_loop=lambda: clock,
                        wait_for=clock.wait_for, TimeoutError=asyncio.TimeoutError))
    result = asyncio.run(srv.latest_vehicle_response(wait_after_unity_frame=5, camera_pair_wait_ms=25))
    assert result['unityFrameCount'] == (6 if arrival_ms <= 25 else 5)
    assert clock.now == pytest.approx(min(arrival_ms, 25) / 1000.)
    assert not srv.vehicle_frame_waiters


def test_camera_pair_wait_is_bounded_on_the_wire():
    from tests.test_native_observation_capture import client
    bridge, calls = client([raw(1.04, 52)])
    bridge.set_native_observation_sink(None)
    bridge.refresh_repeated_vehicle_frame(50, own_history_after_physics_s=1., camera_pair_wait_ms=25)
    assert calls[0][1]['params']['camera_pair_wait_ms'] == 25
    assert calls[0][1]['timeout'] == pytest.approx(.037)
    for bad in (-1, 26, True, 25.5):
        with pytest.raises(ValueError):
            bridge.refresh_repeated_vehicle_frame(50, camera_pair_wait_ms=bad)
    assert len(calls) == 1


def test_unverified_camera_never_extends_pose_wait_or_bypasses_duplicate_guard():
    stack, frame, early = paired_owner()
    stack._interframe_enabled = True
    stack._interframe_cfg = SimpleNamespace(min_interframe_dt_s=.025)
    stack.bridge.refresh_repeated_vehicle_frame.return_value = early
    assert stack._fetch_legacy_ingest_inputs() == (frame, early, 1., 2.)
    stack.bridge.refresh_repeated_vehicle_frame.assert_called_once_with(
        early['unityFrameCount'], own_history_after_physics_s=10.)
