"""Single-owner HDF5 writing for registered native recordings."""
import multiprocessing
import time

import h5py

from data.native_observations import NativeObservationBatch


def _write(connection, path, stride, debug):
    # Spawn fresh. Never fork with a live HDF5 handle or copy a live recorder.
    from data.recorder import DataRecorder
    writer = DataRecorder.__new__(DataRecorder)
    writer.debug_timing = debug
    writer.camera_stride = stride
    writer._camera_frames_seen = writer._topdown_frames_seen = 0
    writer.last_unity_time = writer.last_unity_frame_count = None
    writer._strict_writes = True
    frames = packets = 0
    with connection:
        try:
            with h5py.File(path, 'r+') as writer.h5_file:
                connection.send('ready')
                while True:
                    item = connection.recv()
                    if item is None:
                        break
                    if isinstance(item, NativeObservationBatch):
                        writer._flush_native_observations(item)
                        packets += len(item.packets)
                    elif type(item) is int and item > 0:
                        writer._flush_frames([connection.recv() for _ in range(item)])
                        frames += item
                    else:
                        raise ValueError('Invalid recorder batch')
                    connection.send('written')
                if len(writer.h5_file['native_observations/packets_json']) != packets:
                    raise RuntimeError('Native packet count differs from appended data')
                if len(writer.h5_file['vehicle/physics_clock_json']) != frames:
                    raise RuntimeError('Frame count differs from appended data')
            # Acknowledge ownership transfer only after the file has closed.
            connection.send(('closed', frames, packets))
        except Exception as exc:
            connection.send(('error', repr(exc)))
            raise


class IsolatedWriter:
    """Only the existing asynchronous flush thread sends data to this child."""

    def __init__(self, path, stride, debug):
        ctx = multiprocessing.get_context('spawn')
        self.channel, child = ctx.Pipe()
        self.process = ctx.Process(target=_write, args=(child, path, stride, debug),
                                   name='NativeRecordingWriter', daemon=True)
        try:
            self.process.start()
        except BaseException:
            self.channel.close()
            raise
        finally:
            child.close()
        try:
            self._expect('ready')
        except BaseException:
            self._join()
            raise

    def _expect(self, expected):
        response = self.channel.recv()
        if response != expected:
            raise RuntimeError(f'Recorder expected {expected!r}, got {response!r}')

    def append(self, batch):
        if isinstance(batch, NativeObservationBatch):
            self.channel.send(batch)
        else:
            # Send individual frames so the controller never competes with a
            # whole batch of raw images being serialized under one GIL hold.
            self.channel.send(len(batch))
            for frame in batch:
                self.channel.send(frame)
        self._expect('written')

    def _join(self):
        self.channel.close()
        self.process.join()

    def finish(self, frames, packets, *, failed):
        try:
            if not failed:
                self.channel.send(None)
                self._expect(('closed', frames, packets))
        finally:
            self._join()
        if not failed and self.process.exitcode:
            raise RuntimeError(f'Recorder worker exited with {self.process.exitcode}')


class CollectionTiming:
    """Record slow interpreter collections without changing thresholds or schedules."""

    def __init__(self):
        import gc
        self.started = None
        self.maximum = 0.
        self.slow = []
        gc.callbacks.append(self._observe)

    def _observe(self, phase, info):
        now = time.monotonic()
        if phase == 'start':
            self.started = now
        elif self.started is not None:
            duration = now - self.started
            self.maximum = max(self.maximum, duration)
            if duration >= .025:
                self.slow.append((self.started, duration, info['generation']))
            self.started = None

    def finish(self):
        import gc
        gc.callbacks.remove(self._observe)
        return dict(max_gc_s=self.maximum, collections_over_25ms=self.slow)
