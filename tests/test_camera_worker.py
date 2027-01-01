"""Offline native handoff, deadline, overload, identity and receipt checks."""
import io
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest
from PIL import Image

from tools.benchmarks import camera_pipeline as cp, surround_budget as budget


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    root = Path(os.getenv("CAMERA_JPEG_ROOT", "/opt/homebrew/opt/jpeg-turbo"))
    if not (root / "include/turbojpeg.h").is_file():
        pytest.skip("native camera tests need libturbojpeg development headers")
    mac = sys.platform == "darwin"
    path = tmp_path_factory.mktemp("codec") / ("libCameraWorker.dylib" if mac else "worker.so")
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2", "-pthread",
                    "-dynamiclib" if mac else "-shared", "-fPIC", "-I" + str(root/"include"),
                    str(cp.HERE/"camera_worker.cpp"), "-L" + str(root/"lib"), "-lturbojpeg",
                    "-o", str(path)], check=True)
    return path


def colors(w):
    # Readback row zero is bottom. Expect blue sky above a red floor.
    return (b"\xff\x00\x00\xff" * (w*w*3//8) + b"\x00\x00\xff\xff" * (w*w*3//8))


def drain(cam):
    cam.finish()
    rows = []
    while (r := cam.take()) is not None:
        if r:
            rows.append(r)
    return rows, cam.destroy()


@pytest.mark.parametrize("w,v", [(640, 0), (640, 1), (320, 1), (320, 2), (320, 3)])
def test_bytes_orientation_and_clock_parity(library, w, v):
    outputs = []
    for worker in (False, True):
        cam = cp.Camera(library, worker, 2_000_000_000)
        data = colors(w)
        origin = cam.now()
        assert cam.submit(v, 0, origin, data, w)
        rows, counts = drain(cam)
        assert counts["submitted"] == counts["retrieved"] == len(rows) == 1
        ((view, seq, t, queued, started, finished, width, height), jpeg), = rows
        assert (view, seq, t, width, height) == (v, 0, origin, w, w*3//4)
        assert t <= queued <= started <= finished
        with Image.open(io.BytesIO(jpeg)) as image:
            assert image.size == (width, height)
            assert image.getpixel((3, 3))[2] > 245
            assert image.getpixel((3, height-3))[0] > 245
        outputs.append(jpeg)
    assert outputs[0] == outputs[1]


def test_latest_output_per_view_front_first(library):
    cam = cp.Camera(library, False, 2_000_000_000)
    small, large = colors(320), colors(640)
    for seq in range(4):
        for v in (3, 2, 1):
            cam.submit(v, seq, cam.now(), small, 320)
        cam.submit(0, seq, cam.now(), large, 640)
    rows, counts = drain(cam)
    assert [meta[:2] for meta, _ in rows] == [(0, 3), (3, 3), (2, 3), (1, 3)]
    assert counts["result_replaced"] == 12
    assert counts["retrieved"] == 4


def test_overload_owns_bytes_and_accounts_for_every_offer(library):
    cam = cp.Camera(library, True, 2_000_000_000)
    frame = colors(640)
    for i in range(150):
        cam.submit(0, i, cam.now(), frame, 640)
    rows, counts = drain(cam)
    assert len(rows) == 1 and rows[0][0][1] == 149
    assert counts["pending_replaced"] + counts["result_replaced"] == 149
    assert counts["failed"] == counts["expired"] == 0


def test_reject_bad_frames_and_stale_work(library):
    cam = cp.Camera(library, True, 2_000_000_000)
    data = colors(320)
    now = cam.now()
    for v, seq, stamp, payload in ((4, 0, now, data), (0, 0, now, data),
                                    (1, 0, now + 10**10, data), (1, 0, now, b"")):
        with pytest.raises(ValueError):
            cam.submit(v, seq, stamp, payload, 320)
    assert not cam.submit(1, 0, now-3_000_000_000, data, 320)
    assert cam.submit(1, 2, now, data, 320)
    for seq in (1, 2):
        with pytest.raises(ValueError):
            cam.submit(1, seq, now, data, 320)
    cam.finish()
    with pytest.raises(ValueError):
        cam.submit(1, 3, now, data, 320)
    rows, counts = drain(cam)
    assert counts["expired"] == 1 and len(rows) == 1


@pytest.mark.parametrize("mode,expected", [(0, [24, 0, 0, 0]), (3, [24, 10, 10, 10])])
def test_rates_and_phase(mode, expected):
    views = [[v for v, _ in cp.schedule(mode, i)] for i in range(60)]
    assert [sum(v in tick for tick in views) for v in range(4)] == expected
    assert all(len(set(tick)-{0}) <= 1 for tick in views)


def test_cannot_hide_lost_delivery():
    t = dict(mode=0, worker=True, rows=[], totals=dict.fromkeys(cp.COUNTERS, 0),
             ticks=[dict(count=1, main_ms=1, origin=1)])
    with pytest.raises(ValueError, match="unaccounted"):
        cp.summarize(t, True)
    t["totals"].update(submitted=1, expired=1)
    assert not cp.summarize(t, True)["complete"]


def test_audit_native_packets(tmp_path):
    expected = []
    trials = []
    for trial, mode in enumerate(budget.SEQUENCE):
        trials.append([dict(size=0) for _ in range(60)])
        for t in range(120):
            for view, w in cp.schedule(mode, t):
                data = cp.META.pack(view, trial*120+t, 1, 2, 3, 4, w, w*3//4, 5) + b"\xff\xd8\xff\xd9"
                expected.append(struct.pack("!I", len(data))+data)
    count = len(expected)
    (tmp_path/"worker-counts.csv").write_text(f"{count},0,0,0,0,{count}")
    path = tmp_path/"packets.bin"
    path.write_bytes(b"".join(expected))
    result = budget.verify_native(tmp_path, trials, 1)
    assert result["counts"][0] == count
    path.write_bytes(b"".join(expected[:-1]))
    with pytest.raises(ValueError, match="missing"):
        budget.verify_native(tmp_path, trials, 1)
    path.write_bytes(expected[0]*2)
    with pytest.raises(ValueError, match="duplicated"):
        budget.verify_native(tmp_path, trials, 1)
    (tmp_path/"worker-counts.csv").write_text(f"{count},1,0,0,0,{count-1}")
    with pytest.raises(ValueError, match="lost"):
        budget.verify_native(tmp_path, trials, 1)


def test_incomplete_journal_is_never_a_clean_close(tmp_path):
    from tools.benchmarks.observe_camera import Journal

    data = cp.META.pack(0, 0, 1, 2, 3, 4, 640, 480, 5) + b"jpeg"
    packet = struct.pack("!I", len(data)) + data
    (tmp_path/"packets.bin").write_bytes(packet+packet[:-1])
    (tmp_path/"finished.txt").write_text("native-worker")
    with Journal(tmp_path) as stream:
        assert stream.recv_bytes() == data
        with pytest.raises(ValueError, match="truncated"):
            stream.recv_bytes()


def test_observer_accounts_for_warmups_and_stale_results():
    from tools.benchmarks.observe_camera import report

    rows = [dict(view=view, tick=i*120+t, fresh=True, decode_ms=1., mask="a", lines=2)
            for i, mode in enumerate(budget.SEQUENCE)
            for t in range(120) for view, _ in cp.schedule(mode, t)]
    stats = report(rows, 1)
    assert stats["all_fresh"] and stats["warmup_count"] * 2 == len(rows)
    assert all(t["inferred"] == 24 for t in stats["trials"])
    rows[0]["fresh"] = False
    stats = report(rows, 1)
    assert stats["warmup_stale"] == 1 and stats["all_fresh"]
    rows[-1]["fresh"] = False
    assert not report(rows, 1)["all_fresh"]
    with pytest.raises(ValueError, match="missing"):
        report(rows[:-1], 1)
    with pytest.raises(ValueError, match="duplicate"):
        report(rows + rows[-1:], 1)
