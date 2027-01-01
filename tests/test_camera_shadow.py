"""The camera-only observer never provides a route to the vehicle."""
from __future__ import annotations

import hashlib
import io
import struct
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from tools.benchmarks.camera_pipeline import META
from tools.benchmarks.camera_shadow import camera_app, transport
from tools.review_camera_shadow import host_metrics, stats, verify_transport


def test_shadow_server_exposes_only_the_two_camera_routes():
    app = camera_app()
    assert {(route.path, tuple(route.methods)) for route in app.routes} == {
        ("/api/camera", ("POST",)), ("/api/camera/next/raw", ("GET",))}


@pytest.mark.parametrize("header,bad", [("X-AV-Camera-Id", "rear"), ("X-AV-Drop-Count", "1"),
                                       ("X-AV-Frame-Id", "9"), ("X-AV-Queue-Remaining", "1"),
                                       ("X-AV-Timestamp", "1.5")])
def test_transport_rejects_wrong_or_dropped_exposures(header, bad):
    headers = {"X-AV-Shape": "1,2,3", "X-AV-Timestamp": "1.0", "X-AV-Frame-Id": "60",
               "X-AV-Camera-Id": "right", "X-AV-Drop-Count": "0", "X-AV-Queue-Remaining": "0"}
    response = SimpleNamespace(headers=headers, content=b"ABCDEF", raise_for_status=lambda: None,
        json=lambda: dict(status="received", camera_id="right", frame_id="60", dropped=False))
    session = SimpleNamespace(post=lambda *a, **kw: response, get=lambda *a, **kw: response)
    assert transport(session, "", 1, 60, b"image", lambda: 1)[0].shape == (1, 2, 3)
    headers[header] = bad
    with pytest.raises(ValueError, match="lost camera identity"):
        transport(session, "", 1, 60, b"image", lambda: 1)


def test_replay_checks_decoded_bytes_timing_and_coverage(tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (2, 1)).save(buf, format="JPEG")
    raw = buf.getvalue()
    body = META.pack(1, 60, 10, 11, 12, 13, 2, 1, 14) + raw
    path = tmp_path / "journal"
    path.write_bytes(struct.pack("!I", len(body)) + body)
    row = dict(view=1, tick=60, origin=10, bytes=len(raw), ready_ms=100., fresh=False,
               mask="0"*64, confidence=0., lines=0, coeffs=[None, None],
               jpeg=hashlib.sha256(raw).hexdigest(), rgb=hashlib.sha256(bytes(6)).hexdigest())
    verify_transport(path, [row])
    for k, value in [("view", 2), ("fresh", True), ("rgb", "x"), ("lines", 2), ("mask", ""),
                     ("confidence", np.nan), ("jpeg", "x"), ("tick", 61)]:
        with pytest.raises(ValueError):
            verify_transport(path, [{**row, k: value}])
    with pytest.raises(ValueError, match="extra"):
        verify_transport(path, [])


def test_simultaneous_footprints_include_bridge_and_writer_without_summing_peaks(tmp_path):
    for name, sizes in [("host", [10, 30, 10, 10]), ("observer-host", [5, 5, 10, 10]),
                        ("writer-host", [2, 2, 2, 12]), ("bridge-host", [1, 1, 1, 1])]:
        with (tmp_path / (name+".csv")).open("w") as f:
            f.write("utc_ms,user,system,idle,nice,gpu_pct,pressure,swapout_pages,editor_bytes\n")
            for i, size in enumerate(sizes):
                # The OS may return unchanged cumulative CPU counters on adjacent polls.
                v = (0, 1, 1, 3)[i]
                f.write(f"{250*i},{v},{v},{2*v},0,15,1,4,{size*2**20}\n")
    result = host_metrics(tmp_path, 0, 1000, 16384)
    assert result["footprint_mib"]["peak"] == 38
    assert result["cpu_pct"] == 50 and result["repeated_cpu_samples"] == 1
    assert result["swapout_bytes"] == 0
    with pytest.raises(ValueError):
        stats([1, -2])


def test_stability_counts_missing_boundaries_and_excludes_extrapolations():
    from tools.replay_lane_stability import shift, summary

    both = ([np.array([1., 0.]), np.array([2.])], [(10, 20), (1, 10)])
    other = ([np.array([2., -15.]), np.array([2.])], [(15, 17), (1, 10)])
    single = ([None, np.array([2.])], [None, (1, 10)])
    apart = (both[0], [(1, 9), (1, 10)])
    assert shift(both, other) == 2.
    assert shift(both, apart) is None
    result = summary([both, other, single, both])
    assert result["two_lines"] == 3 and result["missing_pairs"] == 2
    assert result["horizontal_px"]["n"] == result["over_one_pixel"] == 1
    assert summary([single, single])["horizontal_px"] is None
