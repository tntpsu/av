"""Exercise the bridge's real log routing with a stalled destination."""
import asyncio
import io
import logging
import threading

import pytest
from uvicorn.logging import AccessFormatter

import bridge.server as bridge
from bridge.request_logging import defer_log_writes
from tests.test_bridge_vehicle_state_sanitization import _base_state


@pytest.fixture(autouse=True)
def enable_request_logs():
    # Other suites silence INFO and WARNING at collection time. Exercise real
    # logger dispatch here, then give the worker its original threshold back.
    previous = logging.root.manager.disable
    logging.disable(logging.NOTSET)
    try:
        yield
    finally:
        logging.disable(previous)


def local_logger(name, handler):
    log = logging.Logger(name, logging.INFO)
    log.propagate = False
    log.addHandler(handler)
    return log


class BlockOnce(logging.StreamHandler):
    def __init__(self):
        super().__init__(io.StringIO())
        self.started = threading.Event()
        self.release = threading.Event()
        self.timed_out = False

    def emit(self, record):
        if not self.started.is_set():
            self.started.set()
            self.timed_out = not self.release.wait(3)
        super().emit(record)


def test_control_and_vehicle_requests_continue_while_access_write_is_blocked(monkeypatch):
    output = BlockOnce()
    output.setFormatter(AccessFormatter('%(request_line)s %(status_code)s', use_colors=False))
    access = logging.getLogger("uvicorn.access")
    monkeypatch.setattr(access, "handlers", [output])
    monkeypatch.setattr(access, "propagate", False)
    monkeypatch.setattr(access, "disabled", False)
    monkeypatch.setattr(access, "level", logging.INFO)
    diagnostics = io.StringIO()
    monkeypatch.setattr(bridge, "logger", local_logger("test", logging.StreamHandler(diagnostics)))
    for key in ("latest_vehicle_state", "latest_control_command", "last_state_arrival_time",
                "last_control_arrival_time", "last_unity_time", "last_unity_send_realtime"):
        monkeypatch.setattr(bridge, key, None)
    monkeypatch.setattr(bridge, "vehicle_state_queue", bridge.deque(maxlen=600))

    async def run():
        async with bridge._measure_bridge_delay(bridge.app):
            try:
                access.info('%s - "%s %s HTTP/%s" %d', 'test', 'GET', '/api/camera/latest/raw', '1.1', 200)
                assert await asyncio.to_thread(output.started.wait, 1)
                bridge.logger.warning("delay %s", 179)
                await bridge.receive_vehicle_state(bridge.VehicleState(**_base_state(), unityFrameCount=91))
                await bridge.set_control_command(bridge.ControlCommand(steering=0., brake=.5, throttle=0.))
                assert (await bridge.get_latest_vehicle_state())["unityFrameCount"] == 91
                assert (await bridge.get_control_command())["brake"] == .5
                assert not output.timed_out and not diagnostics.getvalue()
            finally:
                output.release.set()

    asyncio.run(run())
    assert access.handlers == [output]
    assert "GET /api/camera/latest/raw HTTP/1.1 200 OK" in output.stream.getvalue()
    assert "delay 179" in diagnostics.getvalue()
    assert "dropped=0 handler_errors=0" in diagnostics.getvalue()


def test_full_queue_is_bounded_and_reports_loss_after_draining():
    output = BlockOnce()
    log = local_logger("bounded", output)
    with defer_log_writes(log, capacity=1):
        try:
            log.info("first")
            assert output.started.wait(1)
            log.info("second")
            log.info("excess")
            assert not output.timed_out
        finally:
            output.release.set()
    lines = output.stream.getvalue().splitlines()
    assert lines[:2] == ["first", "second"]
    assert "processed=2 dropped=1 handler_errors=0" in lines[-1]


def test_writer_continues_after_a_sink_error_and_restores_handlers():
    class FailOnce(logging.Handler):
        def emit(self, record):
            if record.msg == "bad":
                raise OSError("simulated write error")

    stream = io.StringIO()
    log = local_logger("errors", FailOnce())
    log.addHandler(logging.StreamHandler(stream))
    original = log.handlers
    with defer_log_writes(log):
        log.info("bad")
        log.info("good")
    assert log.handlers is original
    assert stream.getvalue().startswith("bad\ngood\n")
    assert "handler_errors=1" in stream.getvalue()
