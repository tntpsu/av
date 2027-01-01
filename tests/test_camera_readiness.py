"""Small, deterministic camera startup and memory tests. No torch or editor import."""
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from tools.benchmarks import camera_readiness as cr
from tools.benchmarks.camera_pipeline import META, MODEL_SHA, schedule
from tools.benchmarks.observe_camera import report
from tools.benchmarks.replay_camera_memory import RecordedPackets
from tools.benchmarks.surround_budget import SEQUENCE

TOKEN = "a"*32
MASK = "c"*64


def prediction(mask=MASK):
    return dict(mask=mask, confidence=1., lines=2)


def probes(times, masks=None):
    stamps = iter(v for elapsed in times for v in (0, elapsed))
    results = iter(masks or [MASK]*len(times))
    return cr.prime(lambda: prediction(next(results)), clock=lambda: next(stamps))


def meter(path, start, last, first_pages=10, last_pages=10, level=1):
    path.write_text("utc_ms,swapout_pages,pressure,editor_bytes\n"
                    f"{start},{first_pages},1,1000\n{last},{last_pages},{level},3000\n")


class CameraReadinessTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/"render"
        self.folder.mkdir()
        (self.folder/"prime-request.txt").write_text(TOKEN)
        (self.folder/"packets.bin").touch()

    def test_keep_cold_start_and_require_two_consecutive_results(self):
        result = probes([156_000_000, 12_000_000, cr.AGE_NS, 9_000_000, 11_000_000])
        self.assertTrue(result["ready"])
        self.assertEqual(len(result["attempts"]), 5)
        self.assertEqual(result["attempts"][0]["elapsed_ns"], 156_000_000)
        cr.publish(self.folder, TOKEN, result)
        self.assertEqual((self.folder/"prime-ready.txt").read_text(), TOKEN)
        self.assertFalse(json.loads((self.folder/"prime.json").read_text())["authority"])

    def test_disagreeing_masks_or_slow_model_never_release(self):
        self.assertFalse(probes([1]*6, [MASK, "d"*64]*3)["ready"])
        failed = probes([cr.AGE_NS]*6)
        with self.assertRaisesRegex(ValueError, "failed startup"):
            cr.publish(self.folder, TOKEN, failed)
        self.assertTrue((self.folder/"prime.json").exists())
        self.assertFalse((self.folder/"prime-ready.txt").exists())

    def test_calibration_rejects_invalid_results(self):
        for fields in (dict(lines=1), dict(confidence=float("nan")), dict(mask="")):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                cr.prime(lambda: prediction() | fields)

    def test_unrelated_token_or_already_live_stream_rejected(self):
        with self.assertRaises(ValueError):
            cr.publish(self.folder, "b"*32, probes([1, 1]))
        (self.folder/"packets.bin").write_bytes(b"started")
        with self.assertRaises(ValueError):
            cr.publish(self.folder, TOKEN, probes([1, 1]))

    def test_invalid_monitoring_cannot_look_quiet(self):
        for args in [(0, 0), (1, 2000), (1, 101, 10, 9), (1, 101, 10, 10, 0)]:
            meter(self.root/"host.csv", *args)
            with self.assertRaises(ValueError):
                cr.memory_series(self.root/"host.csv")

    def fixture(self, stale=False):
        root, folder = self.root, self.folder
        plugins = root/"project/Assets/Plugins"
        plugins.mkdir(parents=True)
        lib = plugins/"libCameraWorker.dylib"
        lib.write_bytes(b"fixture")
        (root/"observer.json").write_text(json.dumps(dict(library=cr.sha(lib), model=MODEL_SHA,
                                                          command_authority=False)))
        (root/"invocation.json").write_text(json.dumps(["-budgetObserver", TOKEN, "-budgetSeconds", "1"]))
        frame = folder/"front-640.rgba"
        frame.write_bytes(b"fixture")
        jpeg = b"sample"
        digest = hashlib.sha256(jpeg).hexdigest()
        cr.publish(folder, TOKEN, dict(probes([5, 5]), frame=cr.sha(frame), jpeg=digest))
        rows = []
        with (folder/"packets.bin").open("wb") as f:
            for i, mode in enumerate(SEQUENCE):
                for tick in range(120):
                    for v, w in schedule(mode, tick):
                        seq = 120*i + tick
                        message = META.pack(v, seq, 10, 20, 30, 40, w, w*3//4, 50) + jpeg
                        f.write(struct.pack("!I",len(message)) + message)
                        late = stale and not seq
                        rows.append(dict(view=v, tick=seq, origin=10, bytes=len(jpeg), jpeg=digest,
                                         ready_ms=156 if late else 15, decode_ms=.5,
                                         mask=MASK, lines=2, fresh=not late))
        (root/"observations.json").write_text(json.dumps(rows))
        (root/"observation-summary.json").write_text(json.dumps(report(rows, 1)))
        (folder/"ticks.csv").write_text("utc_ms\n1100\n")
        meter(root/"import-host.csv", 0, 500)
        meter(root/"host.csv", 600, 2000)
        meter(root/"observer-host.csv", 900, 2100)

    def test_warmup_miss_holds_even_if_timed_ticks_are_fresh(self):
        self.fixture(stale=True)
        check = cr.review(self.root, TOKEN, 16384)
        self.assertFalse(check["startup_fresh"])
        self.assertFalse(check["startup_and_memory_pass"])

    def test_host_swap_is_counted_once_across_overlapping_meters(self):
        self.fixture()
        self.assertTrue(cr.review(self.root, TOKEN, 16384)["startup_and_memory_pass"])
        meter(self.root/"host.csv", 600, 2000, 10, 12)
        meter(self.root/"observer-host.csv", 900, 2100, 10, 12)
        check = cr.review(self.root, TOKEN, 16384)
        self.assertEqual(check["host_swapout_bytes"], 32768)
        self.assertFalse(check["startup_and_memory_pass"])

    def test_swap_between_processes_is_retained(self):
        self.fixture()
        meter(self.root/"host.csv", 600, 2000, 15, 15)
        meter(self.root/"observer-host.csv", 900, 2100, 15, 15)
        result = cr.review(self.root, TOKEN, 16384)
        self.assertEqual(result["host_swapout_bytes"], 5*16384)
        self.assertFalse(result["memory_clear"])

    def test_restart_gap_or_host_counter_reset_invalidates_measurement(self):
        self.fixture()
        for start, end, pages in [(-2500, -2000, 10), (0, 500, 11)]:
            meter(self.root/"import-host.csv", start, end, pages, pages)
            with self.subTest(end=end), self.assertRaisesRegex(ValueError, "discontinuous"):
                cr.review(self.root, TOKEN, 16384)

    def test_changed_calibration_evidence_cannot_clear(self):
        self.fixture()
        path = self.folder/"prime.json"
        receipt = json.loads(path.read_text())
        receipt["attempts"][0]["elapsed_ns"] = cr.AGE_NS
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "invalid readiness"):
            cr.review(self.root, TOKEN, 16384)

    def test_pressure_or_late_monitor_blocks_clearance(self):
        self.fixture()
        meter(self.root/"observer-host.csv", 900, 2100, level=2)
        self.assertFalse(cr.review(self.root, TOKEN, 16384)["memory_clear"])
        meter(self.root/"observer-host.csv", 1200, 2100)
        with self.assertRaisesRegex(ValueError, "uncovered"):
            cr.review(self.root, TOKEN, 16384)


class ObserverControlTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        (self.folder/"finished.txt").write_text("native-worker")
        self.clock = 10_000
        self.delays = []

    def sleep(self, seconds):
        self.delays.append(round(seconds*1e9))
        self.clock += self.delays[-1]

    def stream(self, offsets):
        with (self.folder/"packets.bin").open("wb") as packets:
            for tick, origin in enumerate(offsets):
                header = META.pack(0, tick, origin, origin+1, origin+2, origin+3, 640, 480, origin+4)
                packets.write(struct.pack("!I", len(header)+4) + header + b"jpeg")
        return RecordedPackets(self.folder, lambda: self.clock, self.sleep)

    def test_one_clock_shift_keeps_source_spacing_and_original_bytes(self):
        with self.stream([500, 1500]) as stream:
            self.assertEqual(stream.recv_bytes(), META.pack(
                0, 0, 10000, 10001, 10002, 10003, 640, 480, 10004) + b"jpeg")
            self.assertEqual(stream.recv_bytes(), META.pack(
                0, 1, 11000, 11001, 11002, 11003, 640, 480, 11004) + b"jpeg")
            self.assertEqual(self.delays, [4, 1000])
            with self.assertRaises(EOFError):
                stream.recv_bytes()

    def test_slow_consumer_never_restarts_the_clock(self):
        with self.stream([1000, 2000]) as stream:
            stream.recv_bytes()
            self.clock += 2000
            fields = META.unpack_from(stream.recv_bytes())
            self.assertEqual(fields[8], 11004)
            self.assertEqual(self.delays, [4])

    def test_damaged_timeline_cannot_stall_replay(self):
        with self.stream([100, 3_000_000_100]) as stream:
            stream.recv_bytes()
            with self.assertRaisesRegex(ValueError, "unexpected gap"):
                stream.recv_bytes()


class LauncherTests(unittest.TestCase):
    def exercise(self, behavior):
        from unittest.mock import patch
        from tools.benchmarks import run_surround_budget as launcher

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        folder = root/"render"
        folder.mkdir()
        events = []

        class Child:
            def __init__(self, cmd, **_):
                self.name = Path(cmd[0]).name
                self.pid = len(events)+1
                self.returncode = None
                events.append(self.name)
                if self.name == "observer":
                    assert (folder/"prime-request.txt").exists()

            def poll(self):
                return self.returncode

            def terminate(self):
                self.returncode = -15

            def wait(self, **_):
                return self.returncode

        children = []

        def spawn(*args, **kwargs):
            children.append(Child(*args, **kwargs))
            return children[-1]

        def step(_):
            if len(children) == 2:
                if behavior == "no request":
                    children[0].returncode = children[1].returncode = 0
                elif behavior == "broken meter":
                    children[1].returncode = 0
                else:
                    (folder/"prime-request.txt").write_text(TOKEN)
            else:
                if behavior == "failed observer":
                    children[2].returncode = 1
                else:
                    (folder/"finished.txt").write_text("native-worker")
                    for p in children:
                        p.returncode = 0

        with patch.object(launcher.subprocess, "Popen", spawn), patch.object(launcher.time, "sleep", step):
            if behavior == "normal":
                launcher.measure(["editor"], root, 10**10, observer=["observer"])
            else:
                with self.assertRaises(RuntimeError):
                    launcher.measure(["editor"], root, 10**10, observer=["observer"])
        self.assertTrue(all(p.poll() is not None for p in children))
        return events, json.loads((root/"exit.json").read_text())

    def test_observer_starts_after_request(self):
        events, codes = self.exercise("normal")
        self.assertEqual(events, ["editor", "monitor", "observer", "monitor"])
        self.assertEqual(codes, dict(editor=0, monitor=0, observer=0, observer_monitor=0))

    def test_missing_request_never_imports_model(self):
        events, _ = self.exercise("no request")
        self.assertNotIn("observer", events)

    def test_failed_observer_releases_editor(self):
        _, codes = self.exercise("failed observer")
        self.assertEqual(codes["observer"], 1)
        self.assertEqual(codes["editor"], -15)

    def test_missing_memory_evidence_stops_run(self):
        events, _ = self.exercise("broken meter")
        self.assertNotIn("observer", events)
