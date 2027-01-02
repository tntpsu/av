"""Process isolation must preserve all recorded evidence or fail capture."""
import gc
import json

import h5py
import numpy as np
import pytest

from data.formats.data_format import CameraFrame, ControlCommand, RecordingFrame, VehicleState
from data.recorder import DataRecorder
from data.native_observations import verify_isolated_writer
from tests.test_native_observation_capture import raw, with_history


def record(directory, monkeypatch, isolated):
    monkeypatch.setenv('AV_ISOLATED_HDF5_WRITER', str(int(isolated)))
    monkeypatch.setenv('AV_RECORD_CAMERA_STRIDE', '2')
    callbacks = list(gc.callbacks)
    rec = DataRecorder(directory, 'isolated' if isolated else 'original')
    rec.flush_every = 3
    rec.enable_native_observations()
    assert bool(rec.h5_file) != isolated
    try:
        for i in range(7):
            t = 1. + i * .02
            rec.record_native_observation(with_history(raw(t, 50 + i)))
            state = VehicleState(timestamp=t, position=(1., 2., 3.), rotation=(0., 0., 0., 1.),
                                 velocity=(0., 0., 12.), angular_velocity=(0., 0., 0.), speed=12.,
                                 steering_angle=0., motor_torque=0., brake_torque=0.)
            image = np.full((720, 1280, 3), i + 1, dtype=np.uint8)
            control = ControlCommand(t, 0., 0., 0., lane_feedback_json=json.dumps({'row': i}))
            rec.record_frame(RecordingFrame(t, i, camera_frame=CameraFrame(image, t, i),
                                            vehicle_state=state, control_command=control))
        rec.set_control_trace_tail('{"client":1}', '{"unity":2}')
    finally:
        rec.close()
    assert gc.callbacks == callbacks
    if isolated:
        assert rec._isolated_writer.process.exitcode == 0
    return rec.output_file


def test_isolated_writer_matches_evidence_including_final_partial_batch(tmp_path, monkeypatch):
    normal = record(tmp_path, monkeypatch, False)
    separate = record(tmp_path, monkeypatch, True)
    with h5py.File(normal) as a, h5py.File(separate) as b:
        def datasets(f):
            names = []
            f.visititems(lambda k, v: names.append(k) if isinstance(v, h5py.Dataset) else None)
            return names
        assert datasets(a) == datasets(b)
        for name in datasets(a):
            assert a[name].shape == b[name].shape
            assert a[name].dtype == b[name].dtype
            if name == 'native_observations/packets_json':
                for first, second in zip(a[name][:], b[name][:], strict=True):
                    x, y = json.loads(first), json.loads(second)
                    assert x.pop('received_monotonic_ns') < y.pop('received_monotonic_ns')
                    assert x == y
            elif a[name].dtype.kind == 'O' and a[name].size:
                for first, second in zip(a[name][:], b[name][:], strict=True):
                    np.testing.assert_equal(first, second, err_msg=name)
            elif a[name].size:
                np.testing.assert_equal(a[name][()], b[name][()], err_msg=name)
        meta = json.loads(b.attrs['metadata'])
        verify_isolated_writer(b)
        with pytest.raises(ValueError, match='isolated writer'):
            verify_isolated_writer(a)
        assert meta['total_frames'] == 7
        assert meta['isolated_writer_timing']['max_gc_s'] >= 0
        assert 'isolated_writer_timing' not in json.loads(a.attrs['metadata'])
        assert meta['recording_provenance']['native_observation_evidence']['stored_packets'] == 7
        assert b['camera/images'][:, 0, 0, 0].tolist() == [1, 0, 3, 0, 5, 0, 7]
        assert b['control_trace/tail_unity_json'][0] == b'{"unity":2}'


@pytest.mark.parametrize('fault', ['worker_exit', 'missing_batch', 'bad_image', 'serialization'])
def test_isolated_writer_rejects_loss_and_preserves_file(tmp_path, monkeypatch, fault):
    monkeypatch.setenv('AV_ISOLATED_HDF5_WRITER', '1')
    rec = DataRecorder(tmp_path, 'failure')
    rec.enable_native_observations()
    rec.record_native_observation(raw())
    if fault == 'worker_exit':
        rec._isolated_writer.process.terminate()
        rec._isolated_writer.process.join()
    elif fault == 'missing_batch':
        rec._native_observation_count += 1
    elif fault == 'bad_image':
        rec.record_frame(RecordingFrame(1., 1, camera_frame=CameraFrame(None, 1., 1)))
    else:
        rec.record_frame(RecordingFrame(1., 1, metadata={'invalid': lambda: 1}))
    with pytest.raises(RuntimeError, match='writer failed'):
        rec.close()
    assert not rec._isolated_writer.process.is_alive()
    assert rec.output_file.exists()
    with h5py.File(rec.output_file) as f:
        evidence = json.loads(f.attrs['metadata'])['recording_provenance']['native_observation_evidence']
        assert evidence['writer_error']


def test_child_acknowledgement_must_match_original_rows(tmp_path, monkeypatch):
    path = record(tmp_path, monkeypatch, True)
    with h5py.File(path, 'r+') as f:
        original = f.attrs['metadata']
        for field in ('native_observation_evidence', 'native_recording_writer'):
            meta = json.loads(original)
            del meta['recording_provenance'][field]
            f.attrs['metadata'] = json.dumps(meta)
            with pytest.raises(ValueError, match='isolated writer'):
                verify_isolated_writer(f)
        for field, wrong in [('closed_frames', 6), ('closed_packets', 6),
                             ('closed_packets', 7.), ('policy', 'legacy')]:
            meta = json.loads(original)
            meta['recording_provenance']['native_recording_writer'][field] = wrong
            f.attrs['metadata'] = json.dumps(meta)
            with pytest.raises(ValueError, match='isolated writer'):
                verify_isolated_writer(f)
        f.attrs['metadata'] = original
        f['control/lane_feedback_json'].resize((6,))
        with pytest.raises(ValueError, match='isolated writer'):
            verify_isolated_writer(f)
        del f['control/lane_feedback_json']
        with pytest.raises(ValueError, match='isolated writer'):
            verify_isolated_writer(f)
