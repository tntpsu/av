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
