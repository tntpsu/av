"""One bounded background process for non-commanding model observations.

The control thread serializes a current snapshot and never waits for a forecast.
Large outputs are written atomically beside the recording, not through its loop.
"""
import hashlib
import json
import multiprocessing
from pathlib import Path
import queue
import time
import uuid


def _atomic_bytes(path, data):
    if path.exists():
        raise ValueError("Prediction artifacts must never be overwritten")
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_bytes(data)
    temporary.replace(path)


def _run(requests, replies, calculate, directory):
    directory = Path(directory)
    while True:
        item = requests.get()
        if item is None:
            return
        if item == ():
            # Parked startup handshake. No actor input, forecast or artifact.
            replies.put(())
            continue
        name, blob, info = item
        started = time.monotonic()
        input_path = directory / (name + ".pickle")
        _atomic_bytes(input_path, blob)
        metadata = dict(
            info,
            input_relative_path=str(input_path.relative_to(directory.parent)),
            input_sha256=hashlib.sha256(blob).hexdigest(),
        )
        try:
            result = calculate(blob)
            data = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
            path = directory / (name + ".json")
            _atomic_bytes(path, data)
            metadata.update(
                state="shadow",
                artifact_relative_path=str(path.relative_to(directory.parent)),
                artifact_sha256=hashlib.sha256(data).hexdigest(),
            )
            if "return_source_support" in result:
                metadata["return_source_support_present"] = True
        except Exception as error:
            metadata.update(
                state="unavailable",
                reason="prediction_error:" + type(error).__name__ + ":" + str(error),
            )
        metadata.update(
            computation_wall_s=time.monotonic() - started,
            delivery_kind="bounded_background_snapshot",
            command_authority=False,
            qualified_for_admission=False,
            schema_version="coupled_motion_prediction_v1",
        )
        replies.put(metadata)


class PredictionWorker:
    def __init__(self, directory, calculate):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        context = multiprocessing.get_context("spawn")
        self.requests = context.Queue(maxsize=1)
        self.replies = context.Queue(maxsize=1)
        self.process = context.Process(
            target=_run,
            args=(self.requests, self.replies, calculate, str(self.directory)),
            daemon=True,
        )
        self.process.start()
        self.busy = False
        self.sequence = 0
        self.token = uuid.uuid4().hex
        self.closed = False

    def prime(self, timeout_s=10.0):
        """Start both queue feeders before any live snapshot is selected."""
        if self.closed or self.busy or self.sequence:
            raise RuntimeError("Only a new, idle prediction worker can be primed")
        self.requests.put_nowait(())
        if self.replies.get(timeout=timeout_s) != ():
            raise RuntimeError("Unexpected prediction startup reply")

    def submit(self, blob, info):
        if self.busy:
            return False
        if not self.process.is_alive():
            raise RuntimeError("Prediction process exited")
        self.sequence += 1
        self.requests.put_nowait((self.token + "-" + str(self.sequence), blob, info))
        self.busy = True
        return True

    def poll(self):
        try:
            value = self.replies.get_nowait()
        except queue.Empty:
            if self.busy and not self.process.is_alive():
                self.busy = False
                raise RuntimeError("Prediction process exited with pending snapshot")
            return None
        self.busy = False
        return value

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(timeout=1.0)
        for channel in (self.requests, self.replies):
            channel.cancel_join_thread()
            channel.close()
