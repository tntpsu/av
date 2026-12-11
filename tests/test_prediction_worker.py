"""Slow or failed forecasts must never wait in the control process."""
from functools import partial
import json
import multiprocessing
import time

from av_stack.prediction_worker import PredictionWorker


def gated(entered, release, blob):
    entered.set()
    if not release.wait(10):
        raise TimeoutError("test gate")
    return dict(snapshot=blob.decode())


def broken(blob):
    raise ValueError("injected background failure")


def result(worker):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        value = worker.poll()
        if value is not None:
            return value
        time.sleep(0.01)
    raise AssertionError("Background result missing")


def test_slow_calculation_is_bounded_and_does_not_wait_for_release(tmp_path):
    context = multiprocessing.get_context("spawn")
    entered, release = context.Event(), context.Event()
    worker = PredictionWorker(tmp_path / "source.coordination", partial(gated, entered, release))
    try:
        assert worker.submit(b"original", dict(source_time_s=10, source_recording_frame=0))
        assert entered.wait(15)
        # The first submit has returned while the calculation is still gated.
        assert not release.is_set()
        assert worker.poll() is None
        assert worker.submit(b"replacement", dict(source_time_s=11)) is False
        release.set()
        completed = result(worker)
        assert completed["state"] == "shadow"
        assert completed["command_authority"] is False
        data = json.loads((tmp_path / completed["artifact_relative_path"]).read_text())
        assert data == dict(snapshot="original")
        assert (tmp_path / completed["input_relative_path"]).read_bytes() == b"original"
    finally:
        release.set()
        worker.close()
    assert not worker.process.is_alive()


def test_worker_error_is_visible_and_the_original_snapshot_is_retained(tmp_path):
    worker = PredictionWorker(tmp_path / "source.coordination", broken)
    try:
        assert worker.submit(b"failed-input", dict(source_time_s=10, source_recording_frame=0))
        completed = result(worker)
        assert completed["state"] == "unavailable"
        assert completed["reason"].startswith("prediction_error:ValueError:")
        assert (tmp_path / completed["input_relative_path"]).read_bytes() == b"failed-input"
        assert "artifact_relative_path" not in completed
    finally:
        worker.close()
