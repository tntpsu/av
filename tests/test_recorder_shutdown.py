"""Shutdown must drain the live writer before finalizing its HDF5 file."""
import threading
import h5py
import pytest
from data.recorder import DataRecorder
from data.formats.data_format import ControlCommand, RecordingFrame


def blocked_writer(tmp_path, monkeypatch):
    rec = DataRecorder(str(tmp_path), recording_name="shutdown_contract")
    rec.flush_every = 1
    entered, release = threading.Event(), threading.Event()
    original_flush = rec._flush_frames
    def paused(frames):
        entered.set()
        assert release.wait(30), "test must release its writer"
        original_flush(frames)
    monkeypatch.setattr(rec, "_flush_frames", paused)
    rec.record_frame(RecordingFrame(timestamp=0., frame_id=0,
        control_command=ControlCommand(timestamp=0., steering=0., throttle=.03, brake=0.)))
    assert entered.wait(10)
    return rec, release, rec.flush_thread.join


def cleanup(rec, release, original_join):
    rec.flush_thread.join = original_join
    release.set()
    original_join(30)
    assert not rec.flush_thread.is_alive()
    if rec.h5_file.id.valid:
        rec.close()


def test_close_preserves_final_frame_when_a_timed_join_would_expire(tmp_path, monkeypatch):
    rec, release, original_join = blocked_writer(tmp_path, monkeypatch)
    # Simulate a finite join reaching its deadline while the writer is paused.
    # A join without a deadline waits for the real writer to complete.
    def elapsed_deadline(timeout=None):
        if timeout is None:
            release.set()
            original_join(30)
            assert not rec.flush_thread.is_alive()
    monkeypatch.setattr(rec.flush_thread, "join", elapsed_deadline)
    try:
        rec.close()
    finally:
        cleanup(rec, release, original_join)
    with h5py.File(rec.output_file, "r") as f:
        assert len(f["control/throttle"]) == 1
        assert float(f["control/throttle"][0]) == pytest.approx(.03)


def test_failed_writer_join_keeps_the_file_open_and_reports_failure(tmp_path, monkeypatch):
    rec, release, original_join = blocked_writer(tmp_path, monkeypatch)
    def failed_join(timeout=None):
        raise RuntimeError("writer join failed")
    monkeypatch.setattr(rec.flush_thread, "join", failed_join)
    try:
        with pytest.raises(RuntimeError, match="writer join failed"):
            rec.close()
        assert rec.h5_file.id.valid
    finally:
        cleanup(rec, release, original_join)
    with h5py.File(rec.output_file, "r") as f:
        assert float(f["control/throttle"][0]) == pytest.approx(.03)
