"""Slow or failed forecasts must never wait in the control process."""
from functools import partial
import json
import multiprocessing
import time
import pytest

from av_stack.prediction_worker import PredictionWorker


def gated(entered, release, blob):
    entered.set()
    if not release.wait(10):
        raise TimeoutError("test gate")
    return dict(snapshot=blob.decode())


def broken(blob):
    raise ValueError("injected background failure")


def test_parked_prime_never_invokes_model_or_consumes_first_epoch(tmp_path):
    folder = tmp_path / "parked.coordination"
    worker = PredictionWorker(folder, broken)
    try:
        worker.prime()
        assert worker.sequence == 0 and not worker.busy
        assert worker.poll() is None and not list(folder.iterdir())
        assert worker.submit(b"first-at-signal", dict(source_time_s=65.9))
        with pytest.raises(RuntimeError):
            worker.prime()
        first = result(worker)
        assert first["source_time_s"] == 65.9 and worker.sequence == 1
        assert first["reason"].startswith("prediction_error:ValueError:")
        assert (tmp_path / first["input_relative_path"]).read_bytes() == b"first-at-signal"
    finally:
        worker.close()


def test_first_indication_reuses_parked_worker_and_freezes_current_source(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    from av_stack import exit_coordination as coord
    calls = []
    class Worker:
        busy = False
        def __init__(self, directory, calculate):
            calls.append(("create", directory))
        def prime(self): calls.append("prime")
        def poll(self): return None
        def submit(self, blob, info):
            calls.append((blob, info["source_time_s"]))
            return True
        def close(self): calls.append("closed")
    monkeypatch.setattr(coord, "PredictionWorker", Worker)
    r = coord.ExitCoordinationRuntime.__new__(coord.ExitCoordinationRuntime)
    r.route = NS(last_intent={},lane_cfg=NS(confirm_s=.25))
    r.worker = r.ready = r.waiting = r.last_state = r.recovery_worker = None
    r.last_sample = -float("inf")
    owner = NS(recorder=NS(output_file=tmp_path / "drive.h5"))
    r.prepare_recording_worker(None)
    assert not calls
    for _ in range(2):
        r.prepare_recording_worker(owner.recorder.output_file)
    assert calls == [("create", tmp_path / "drive.coordination"), "prime"]
    r.snapshot = lambda *args: dict(source_recording_frame=123,role="executed_keep",frame=args[4]["unityFrameCount"])
    r.freeze_snapshot = lambda job: str(job["frame"]).encode()
    r.note(owner, NS(t=65.9), NS(state="keep",reason="following"), {}, {"unityFrameCount":3954}, None)
    assert calls[2:] == [(b"3954",65.9)]
    r.close()
    assert calls[-1] == "closed"
    class Failed(Worker):
        def prime(self): raise TimeoutError
    monkeypatch.setattr(coord, "PredictionWorker", Failed)
    with pytest.raises(TimeoutError):
        r.prepare_recording_worker(owner.recorder.output_file)
    assert r.worker is None and calls[-1] == "closed"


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
