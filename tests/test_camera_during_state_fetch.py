"""Reproduce two front images arriving across one vehicle-state request."""
from types import SimpleNamespace

import pytest

from tests.test_fresh_camera_prefetch import fresh_client
from tests.test_physics_clock import snapshot


def frame(fid, unity, t):
    return object(), t, fid, dict(unity_frame_count=unity, capture_clock_json=snapshot("camera", fid, unity, t))


def fetch(client, old, new, pose, **opts):
    client._cam_slot = old
    client._cam_ready.set()

    def complete():
        assert client._cam_slot is None
        client._cam_slot = new
        client._cam_ready.set()
        return pose, 0.25

    client._parallel_executor = SimpleNamespace(submit=lambda worker: SimpleNamespace(result=complete))
    return client.get_latest_camera_and_vehicle_parallel(**opts)


def test_two_arrivals_keep_latest_causal_pixels_and_original_clocks():
    client = fresh_client()
    old, new = frame(6686, 17275, 288.06), frame(6687, 17277, 288.10)
    pose = dict(unityFrameCount=17281, physicsClockJson=snapshot("vehicle", -1, 17281, 288.22))
    image, vehicle, got, ready = fetch(client, old, new, pose, own_history_after_physics_s=288.04)
    assert image is new and vehicle is pose and got > ready == 0.25
    assert client._cam_slot is None and not client._cam_ready.is_set()
    client._sync_get_latest_camera_frame_with_metadata.assert_not_called()


@pytest.mark.parametrize("fault", [
    "future", "future_unity", "repeat", "regression", "wrong_identity", "bad_clock", "no_vehicle",
    "bad_vehicle", "wrong_step", "unsupported", "bad_first", "no_cursor", "other_stream", "legacy",
])
def test_cannot_promote_incompatible_images_or_lose_pending_frame(fault):
    client = fresh_client()
    old, new = frame(1, 10, 1.), frame(2, 12, 1.02)
    pose = dict(unityFrameCount=13, physicsClockJson=snapshot("vehicle", -1, 13, 1.04))
    opts = dict(own_history_after_physics_s=0.98)
    if fault == "future":
        new = frame(2, 12, 1.06)
    elif fault == "future_unity":
        new = frame(2, 14, 1.04)
    elif fault == "repeat":
        new = frame(1, 12, 1.02)
    elif fault == "regression":
        new = frame(2, 12, 0.98)
    elif fault == "wrong_identity":
        new[3]["capture_clock_json"] = snapshot("camera", 3, 12, 1.02)
    elif fault == "bad_clock":
        new[3]["capture_clock_json"] = ""
    elif fault == "no_vehicle":
        pose = None
    elif fault == "bad_vehicle":
        pose["unityFrameCount"] = 15
    elif fault == "wrong_step":
        new[3]["capture_clock_json"] = snapshot("camera", 2, 12, 1.02, fixed_delta_time_s=.01)
    elif fault == "unsupported":
        new[3]["capture_clock_json"] = snapshot("camera", 2, 12, 1.02, direct_body_attachment=False,
                                                pose_clock_supported=False)
    elif fault == "bad_first":
        old[3]["capture_clock_json"] = "{}"
    elif fault == "no_cursor":
        opts.clear()
    elif fault == "other_stream":
        opts["camera_id"] = client._prefetch_camera_id = "top_down"
    elif fault == "legacy":
        client.require_new_camera_prefetch_frames = False
    image, vehicle, _, _ = fetch(client, old, new, pose, **opts)
    assert image is old and vehicle is pose
    assert client._cam_ready.is_set() and client._cam_slot is new
