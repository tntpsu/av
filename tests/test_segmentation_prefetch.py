"""Only selected camera pixels can supply a controller mask."""
import threading
import numpy as np
import pytest

from bridge.client import UnityBridgeClient
from perception.inference import SegmentationPrefetch


def test_timing_tracks_only_fitted_masks_and_bounds_diagnostics():
    worker = SegmentationPrefetch(lambda x: x * 2)
    try:
        for i in range(12):
            image = np.array([i])
            if i % 2:
                worker.offer(image)
            mask, _ = worker.take(image)
            assert mask.tolist() == [2 * i]
            worker.record_fit()
        assert worker.timing['selected_masks'] == 12
        assert worker.timing['on_demand'] == 6
        peaks = worker.timing['peaks']
        assert set(peaks) == {'queue_ms', 'predict_ms', 'wait_ms', 'fit_ms'}
        for stage, row in peaks.items():
            assert row[stage] >= 0 and row['worker_cpu_ms'] >= 0
            assert row['fitted_mono_s'] >= max(row['submitted_mono_s'], row['selected_mono_s'])
    finally:
        worker.close()


def test_network_pass_overlaps_input_wait_without_building_a_backlog():
    entered = threading.Event()
    release = threading.Event()
    calls = []
    def predict(pixels):
        calls.append(int(pixels[0]))
        entered.set()
        assert release.wait(3)
        return pixels * 2
    first = np.array([5])
    later = np.array([8])
    worker = SegmentationPrefetch(predict)
    try:
        worker.offer(first)
        assert entered.wait(3)
        for n in range(100):
            worker.offer(np.array([n]))
        assert calls == [5]
        release.set()
        mask, overlap = worker.take(first)
        assert mask.tolist() == [10] and overlap > 0
        assert worker.take(later)[0].tolist() == [16]
        assert calls == [5, 8]
    finally:
        release.set()
        worker.close()
    worker.offer(first)
    with pytest.raises(RuntimeError):
        worker.take(first)


def test_no_reuse_for_other_images_or_rewritten_array_and_surface_errors():
    calls = []
    def predict(pixels):
        calls.append(int(pixels[0]))
        if pixels[0] == 9:
            raise ValueError("network failure")
        return pixels * 2
    worker = SegmentationPrefetch(predict)
    image = np.array([3])
    try:
        worker.offer(image)
        assert worker.take(image)[0].tolist() == [6]
        assert worker.take(image.copy())[0].tolist() == [6]
        image[0] = 4
        assert worker.take(image)[0].tolist() == [8]
        bad = np.array([9])
        worker.offer(bad)
        with pytest.raises(ValueError, match="network failure"):
            worker.take(bad)
        assert worker.take(np.array([7]))[0].tolist() == [14]
        assert calls == [3, 3, 4, 9, 7]
    finally:
        worker.close()


@pytest.mark.parametrize("fails", [True, False])
def test_front_worker_keeps_original_image_and_clock_even_when_offer_fails(fails):
    client = UnityBridgeClient.__new__(UnityBridgeClient)
    client._trust_proxy_env = False
    client._cam_ready = threading.Event()
    client._cam_stop = threading.Event()
    client._cam_lock = threading.Lock()
    client._prefetch_camera_id = "front_center"
    client.require_new_camera_prefetch_frames = True
    image = np.array([8])
    receipt = (image, 34.2038, 123, {"capture_clock_json": "original", "unity_frame_count": 2051})
    def fetch(*args, **kwargs):
        client._cam_stop.set()
        return receipt
    client._sync_get_latest_camera_frame_with_metadata = fetch
    seen = []
    def offer(array):
        seen.append(array)
        if fails:
            raise RuntimeError("speculative work unavailable")
    client.prepare_front_image = offer
    client._camera_prefetch_loop()
    assert len(seen) == 1 and seen[0] is image
    assert client._take_prefetched_camera(True) is receipt
