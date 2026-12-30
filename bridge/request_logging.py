"""Keep potentially blocking access and diagnostic writes out of the bridge loop."""
from contextlib import contextmanager
from copy import copy
import logging
from logging.handlers import QueueHandler, QueueListener
from queue import Full, Queue
import time


class _PendingLog(QueueHandler):
    def __init__(self, pending, targets):
        super().__init__(pending)
        self.targets = targets
        self.dropped = 0

    def prepare(self, record):
        # Uvicorn's access formatter unpacks record.args. QueueHandler's default
        # cross-process preparation erases them. This queue stays in-process.
        return self.targets, copy(record)

    def enqueue(self, item):
        try:
            self.queue.put_nowait(item)
        except Full:
            # Never report a blocked disk by doing another synchronous write.
            self.dropped += 1


class _Writer(QueueListener):
    max_write_ms = 0.0
    failures = 0
    processed = 0

    def handle(self, item):
        targets, record = item
        start = time.monotonic()
        for handler in targets:
            if record.levelno >= handler.level:
                try:
                    handler.handle(record)
                except Exception:
                    # One faulty sink must not stop the consumer or block shutdown.
                    self.failures += 1
        self.processed += 1
        self.max_write_ms = max(self.max_write_ms, (time.monotonic() - start) * 1000)

    def enqueue_sentinel(self):
        # Producers have been detached. A full queue must still drain at exit.
        self.queue.put(self._sentinel)


@contextmanager
def defer_log_writes(*loggers: logging.Logger, capacity=4096):
    """Share one bounded FIFO for the duration of an owned server lifespan."""
    pending = Queue(maxsize=capacity)
    writer = _Writer(pending)
    sinks = {}
    writer.start()
    try:
        for log in loggers:
            # External consumers (e.g. test log capture) own their own handlers.
            if log.propagate or not log.handlers:
                continue
            sink = _PendingLog(pending, log.handlers)
            sinks[log] = sink
            log.handlers = [sink]
        yield
    finally:
        for log, sink in sinks.items():
            log.handlers = sink.targets
        writer.stop()
        for sink in sinks.values():
            sink.close()
        dropped = sum(sink.dropped for sink in sinks.values())
        level = logging.WARNING if dropped or writer.failures else logging.INFO
        loggers[0].log(level, "[BRIDGE LOG] processed=%d dropped=%d handler_errors=%d max_write_ms=%.3f",
                       writer.processed, dropped, writer.failures, writer.max_write_ms)
