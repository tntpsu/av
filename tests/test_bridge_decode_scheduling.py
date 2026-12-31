"""Block the real JPEG worker without starving vehicle or control requests."""
import asyncio
import threading

import numpy as np
import pytest
import bridge.server as bridge
from tests.test_bridge_ingest_consumer import _tiny_jpeg_bytes
from tests.test_bridge_vehicle_state_sanitization import _base_state


@pytest.fixture
def clean(monkeypatch):
    for name in ("latest_camera_frames", "latest_frame_ids_by_id", "latest_frame_timestamps_by_id",
                 "camera_frame_queues", "camera_drop_count", "camera_decode_in_flight",
                 "last_camera_arrival_time", "last_camera_frame_id", "last_camera_timestamp",
                 "last_camera_realtime", "last_camera_unscaled", "camera_frame_waiters"):
        monkeypatch.setattr(bridge, name, {})
    for name in ("latest_camera_frame", "latest_frame_timestamp", "latest_frame_id",
                 "latest_control_command", "latest_vehicle_state"):
        monkeypatch.setattr(bridge, name, None)
    from collections import deque
    monkeypatch.setattr(bridge, "vehicle_state_queue", deque(maxlen=600))


def send(data, fid, stream="front_center"):
    return bridge._decode_and_store_camera_frame(
        data, str(fid), str(fid), stream, unity_frame_count=100 + fid, unity_time=float(fid),
        arrival_wall_time=200. + fid, realtime_since_startup=300. + fid,
        unscaled_time=400. + fid, capture_clock_json='{"frame":%d}' % fid)


@pytest.mark.parametrize("cancel", [False, True])
def test_ordered_and_cancellable_decode_keeps_original_clocks_and_control_live(clean, monkeypatch, cancel):
    async def exercise():
        pixels = _tiny_jpeg_bytes()
        await send(pixels, 1)
        loop = asyncio.get_running_loop()
        release = threading.Event()
        started = asyncio.Event()
        original = bridge._decode_camera_pixels
        def blocking_decode(buf):
            if buf == b"waiting":
                loop.call_soon_threadsafe(started.set)
                assert release.wait(5), "camera decoding blocked control delivery"
                return np.ones((8, 8, 3), dtype=np.uint8)
            return original(buf)
        monkeypatch.setattr(bridge, "_decode_camera_pixels", blocking_decode)
        slow = asyncio.create_task(send(b"waiting", 2))
        try:
            await asyncio.wait_for(started.wait(), 3)
            following = asyncio.create_task(send(pixels, 3))
            await asyncio.sleep(0)
            assert not following.done()
            assert bridge.camera_decode_in_flight["front_center"]
            current = await bridge.get_latest_camera_frame_raw()
            assert current.headers["X-AV-Frame-Id"] == "1"
            assert bridge.last_camera_arrival_time["front_center"] == 201.
            assert bridge.last_camera_realtime["front_center"] == 301.
            assert bridge.last_camera_unscaled["front_center"] == 401.
            await send(pixels, 4, "top_down")
            assert bridge.latest_frame_ids_by_id["top_down"] == "4"
            await bridge.receive_vehicle_state(bridge.VehicleState(**_base_state(), unityFrameCount=73))
            assert (await bridge.get_latest_vehicle_state())["unityFrameCount"] == 73
            await bridge.set_control_command(bridge.ControlCommand(steering=.1, brake=.5, throttle=0.))
            assert (await bridge.get_control_command())["brake"] == .5
            if cancel:
                slow.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await slow
                await following
        finally:
            release.set()
        if not cancel:
            await slow
        await following
        frames = list(bridge.camera_frame_queues["front_center"])
        expected = [1, 3] if cancel else [1, 2, 3]
        assert [row["frame_id"] for row in frames] == list(map(str, expected))
        for row, n in zip(frames, expected):
            assert row["unity_frame_count"] == 100 + n and row["arrival_wall_time"] == 200 + n
            assert row["capture_clock_json"] == '{"frame":%d}' % n
        assert bridge.latest_frame_ids_by_id["front_center"] == "3"
        assert not bridge.camera_decode_in_flight["front_center"]
    asyncio.run(exercise())


def test_decode_error_does_not_publish_a_false_arrival_or_hold_the_next_frame(clean):
    async def run():
        await send(_tiny_jpeg_bytes(), 1)
        with pytest.raises(OSError):
            await send(b"corrupt", 2)
        assert bridge.last_camera_arrival_time["front_center"] == 201.
        assert bridge.latest_frame_ids_by_id["front_center"] == "1"
        assert not bridge.camera_decode_in_flight["front_center"]
        await send(_tiny_jpeg_bytes(), 3)
        assert bridge.latest_frame_ids_by_id["front_center"] == "3"
    asyncio.run(run())
