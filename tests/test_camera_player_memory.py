"""Standalone memory comparisons are design-only and require matched inputs."""
import hashlib
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from tools.benchmarks.camera_pipeline import META
from tools.benchmarks.camera_player_memory import check_schedule, paired_memory, summarize, validate_packets
from tools.benchmarks.run_camera_player import ORDER


def series(start, size):
    return [dict(utc_ms=start+i*250, editor_bytes=v) for i, v in enumerate(size)]


def matched():
    plan = dict(smoke=False, order=ORDER, build="a", seconds=110)
    rows = []
    for i, mode in enumerate(ORDER):
        extra = [0, 10, 22, 9][i]
        images = {"front-640.rgba": "identical"}
        if mode == "staggered":
            images["left-320.rgba"] = "left"
        rows.append(dict(arm=mode, build="a", rig=["Metal"], token=str(i), observer="model",
                         images=images, mask="sha", elapsed_ms=110000, pressure_max=1, swap_bytes=0,
                         stale=0, decoded=99, frames=99, front_matched=40, valid_front=40, front=40,
                         player_median=100+extra, observer_median=99, combined_median=199+extra,
                         combined_peak=201+extra, combined_p95=200+extra))
    return rows, plan


class MemoryTests(unittest.TestCase):
    def test_peaks_must_be_simultaneous(self):
        p = series(0, [10, 10, 90, 10, 10, 10, 10, 10])
        o = series(50, [40, 40, 30, 40, 40, 90, 40, 40])
        result = paired_memory(p, o, 0, 2000)
        self.assertEqual(result["player_peak"], 90)
        self.assertEqual(result["observer_peak"], 90)
        self.assertEqual(result["combined_peak"], 120)
        self.assertEqual(result["combined_median"], 50)

    def test_holes_or_dead_process_are_invalid(self):
        samples = series(0, [30]*16)
        for observer in (samples[:4], series(0, [0]*16), samples[4:]):
            with self.assertRaises(ValueError):
                paired_memory(samples, observer, 0, 4000)
        with self.assertRaises(ValueError):
            paired_memory(samples[:6]+samples[8:], samples, 0, 4000)

    def test_order_balanced_paired_difference(self):
        result = summarize(*matched())
        self.assertEqual(result["extra_bytes"]["combined_median"], dict(pairs=[10, 13], mean=11.5))
        self.assertTrue(result["memory_clear"])
        self.assertFalse(result["qualification_credit"])
        self.assertFalse(result["command_authority"])

    def test_control_mismatches_invalidate_comparison(self):
        for key, value in (("arm", "front"), ("observer", "other"), ("build", "another"),
                           ("token", "0"), ("elapsed_ms", 115000), ("rig", []), ("mask", "other")):
            rows, plan = matched()
            rows[1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(rows, plan)

    def test_camera_inputs_cannot_change(self):
        for key in ("left-320.rgba", "front-640.rgba"):
            rows, plan = matched()
            rows[1]["images"][key] = "different"
            with self.assertRaises(ValueError):
                summarize(rows, plan)

    def test_subpixel_variation_retains_diagnostics_without_parity_credit(self):
        rows, plan = matched()
        rows[1]["images"]["front-640.rgba"] = "tiny variation"
        rows[1]["mask"] = "different"
        rows[1]["front_matched"] = 0
        diff = [{k: [0.03, 0.03, 0.02, 0.] for k in r["images"]} for r in rows]
        summary = summarize(rows, plan, diff)
        self.assertTrue(summary["pressure_and_swap_clear"])
        self.assertTrue(summary["decoded_and_timely"])
        self.assertFalse(summary["exact_references"])
        self.assertFalse(summary["frame_checks"])
        self.assertFalse(summary["memory_clear"])
        diff[1]["front-640.rgba"][1] = .25
        with self.assertRaisesRegex(ValueError, "different camera input"):
            summarize(rows, plan, diff)

    def test_bad_memory_or_missed_output_prevents_clearance(self):
        for key, value in (("pressure_max", 2), ("swap_bytes", 16384), ("stale", 1),
                           ("decoded", 98), ("front_matched", 39), ("valid_front", 39)):
            rows, plan = matched()
            rows[2][key] = value
            self.assertFalse(summarize(rows, plan)["memory_clear"])

    def test_smoke_never_counts_as_memory_clearance(self):
        rows, plan = matched()
        self.assertFalse(summarize(rows[:2], dict(plan, smoke=True, order=ORDER[:2]))["memory_clear"])

    def test_camera_schedule_both_layouts(self):
        ticks = [dict(tick=i, origin_ns=i+1, work_ns=1,
                      mask=1+(2 if i%5 in (0, 2) else 0)) for i in range(60)]
        self.assertEqual(len(check_schedule(ticks, "front", 1)), 24)
        for i in range(0, 60, 2):
            ticks[i]["mask"] |= [4, 8, 16][(i//2)%3]
        expected = check_schedule(ticks, "staggered", 1)
        self.assertEqual(len(expected), 54)
        self.assertEqual(expected[3, 4], (5, 320))
        with self.assertRaises(ValueError):
            check_schedule(ticks, "front", 1)
        ticks[2]["mask"] |= 16
        with self.assertRaises(ValueError):
            check_schedule(ticks, "staggered", 1)

    def test_reject_wrong_origin_and_false_freshness(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"packets.bin"
            jpeg = bytes.fromhex("ffd8ffd9")
            message = META.pack(0, 0, 10, 20, 30, 40, 640, 480, 50)+jpeg
            path.write_bytes(struct.pack("!I", len(message))+message)
            good = dict(view=0, tick=0, origin=10, ready_ms=30, fresh=True, bytes=4,
                        jpeg=hashlib.sha256(jpeg).hexdigest())
            validate_packets(path, {(0, 0): (10, 640)}, [good])
            for origin, ms in ((9, 30), (10, 100)):
                with self.assertRaises(ValueError):
                    validate_packets(path, {(0, 0): (origin, 640)}, [dict(good, ready_ms=ms)])
