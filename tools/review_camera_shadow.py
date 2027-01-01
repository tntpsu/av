"""Reconstruct standalone shadow performance from the original files after shutdown."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import struct

import numpy as np

from tools.benchmarks.camera_pipeline import META
from tools.benchmarks.camera_player_memory import audit_arm, read, reference_differences, summarize, table
from tools.benchmarks.camera_readiness import memory_series
from tools.benchmarks.camera_shadow import MODE, VIEWS, save
from tools.benchmarks.run_camera_player import check_build
from tools.benchmarks.run_camera_shadow import source
from tools.benchmarks.surround_budget import require, quantile, sha

MONITORS = ("host", "observer-host", "bridge-host", "writer-host")
STAGES = ("handoff_ms", "queue_ms", "encode_ms", "pickup_ms", "pipe_ms", "dispatch_ms",
          "post_decode_ms", "get_rgb_ms", "mask_ms", "fit_and_checks_ms", "record_ms", "ready_ms")


def stats(values):
    require(len(values) > 0 and np.isfinite(values).all() and min(values) >= 0, "invalid timing")
    return dict(n=len(values), median=median(values), p95=quantile(values, .95),
                p99=quantile(values, .99), peak=max(values))


def host_metrics(run, start, end, page_size):
    paths = [run/(name+".csv") for name in MONITORS]
    series = [memory_series(p) for p in paths]
    samples = [table(p) for p in paths]
    player = [row for row in samples[0] if start <= row["utc_ms"] < end]
    require(len(player) >= (end-start)/400 and player[0]["utc_ms"] <= start+400
            and player[-1]["utc_ms"] >= end-400, "host measurement gap")
    totals = []
    by_process = {k: [] for k in MONITORS}
    for p in player:
        values = []
        for name, rows in zip(MONITORS, samples):
            nearest = min(rows, key=lambda r: abs(r["utc_ms"]-p["utc_ms"]))
            require(abs(nearest["utc_ms"]-p["utc_ms"]) <= 300 and nearest["editor_bytes"] > 0,
                    "missing simultaneous process sample")
            size = nearest["editor_bytes"]/2**20
            by_process[name].append(size)
            values.append(size)
        totals.append(sum(values))
    # macOS can publish the same host CPU counters for several monitor polls.
    # Compute utilization from all accumulated ticks, never treat repeats as idle.
    busy = ticks = repeats = 0
    for a, b in zip(player, player[1:]):
        deltas = [b[k]-a[k] for k in ("user", "system", "nice", "idle")]
        require(min(deltas) >= 0, "CPU clock reversed")
        repeats += sum(deltas) == 0
        busy += sum(deltas[:3])
        ticks += sum(deltas)
    require(ticks > 0, "no CPU clock progress")
    return dict(footprint_mib=stats(totals),
                process_mib={k: stats(v) for k, v in by_process.items()},
                cpu_pct=100*busy/ticks, repeated_cpu_samples=repeats, gpu_pct=stats([r["gpu_pct"] for r in player]),
                pressure_max=max(s["pressure_max"] for s in series),
                swapout_bytes=(max(s["last_swap_pages"] for s in series) -
                               min(s["first_swap_pages"] for s in series))*page_size)


def verify_transport(path, rows):
    from bridge.server import _decode_camera_pixels
    with path.open("rb") as stream:
        for row in rows:
            size, = struct.unpack("!I", stream.read(4))
            require(size == META.size + row["bytes"], "journal length")
            msg = stream.read(size)
            v, tick, origin, *_, width, height, pickup = META.unpack_from(msg)
            require((v, tick, origin) == (row["view"], row["tick"], row["origin"])
                    and 0 <= v < len(VIEWS) and pickup >= origin, "different exposure")
            payload = msg[META.size:]
            require(hashlib.sha256(payload).hexdigest() == row["jpeg"], "different JPEG")
            rgb = _decode_camera_pixels(payload)
            require(rgb.shape == (height, width, 3) and hashlib.sha256(rgb).hexdigest() == row["rgb"],
                    "HTTP changed the decoded image")
            require(row["fresh"] == (0 <= row["ready_ms"] < 100), "invalid freshness")
            require(0 <= row["lines"] <= 2 and np.isfinite(row["confidence"])
                    and 0 <= row["confidence"] <= 1 and len(row["mask"]) == 64
                    and len(row["coeffs"]) == 2 and row["lines"] == sum(c is not None for c in row["coeffs"])
                    and all(len(c) == 3 and np.isfinite(c).all() for c in row["coeffs"] if c is not None),
                    "inference coverage missing")
        require(not stream.read(1), "extra transport data")


def verify_recorded_images(path, rows):
    """Verify full consecutive chunks so validation does not inflate the same chunk per image."""
    import h5py
    front = [r for r in rows if r["view"] == 0]
    with h5py.File(path, "r") as f:
        images = f["camera/images"]
        require(images.shape == (len(front), 480, 640, 3), "recording coverage")
        require(np.array_equal(f["camera/frame_ids"][:], [r["tick"] for r in front]), "recording order")
        require(np.allclose(f["perception/confidence"][:], [r["confidence"] for r in front],
                            rtol=0, atol=1e-6), "confidence mismatch")
        count = images.chunks[0]
        curves = f["perception/lane_line_coefficients"][:]
        require(len(curves) == len(front), "curve coverage")
        for start in range(0, len(front), count):
            for i, image in enumerate(images[start:start+count], start):
                require(hashlib.sha256(image).hexdigest() == front[i]["rgb"], "RGB mismatch")
                require(np.array_equal(curves[i], np.asarray(front[i]["coeffs"], np.float32).ravel()),
                        "curve mismatch")


def gpu_samples(run, ticks, start_tick, rows):
    """Nearest quarter-second host reading, a coarse association only."""
    from bisect import bisect_left
    all_samples = table(run/"host.csv")
    stamps = [s["utc_ms"] for s in all_samples]
    groups = {"at_100": [], "below_100": []}
    active = [s for s in all_samples if ticks[start_tick]["utc_ms"] <= s["utc_ms"] < ticks[-1]["utc_ms"]+17]
    for r in rows:
        if r["tick"] < start_tick or r["view"] != 0:
            continue
        t = ticks[r["tick"]]["utc_ms"]
        i = bisect_left(stamps, t)
        s = min(all_samples[max(0, i-1):i+1], key=lambda p: abs(p["utc_ms"]-t))
        require(0 <= s["gpu_pct"] <= 100 and abs(s["utc_ms"]-t) <= 300, "GPU sample missing")
        groups["at_100" if s["gpu_pct"] == 100 else "below_100"].append(r["ready_ms"])
    return dict(samples=len(active), full=sum(s["gpu_pct"] == 100 for s in active),
                front_ms={k: stats(v) if v else None for k, v in groups.items()})


def review_arm(run, lab, plan, arm):
    result = audit_arm(run, lab, plan, arm)
    original = read(run/"result.json")
    result["recording"] = original["recording"]
    require(result == original, "raw verification failed")
    path = Path(plan["storage"])/run.name/"stationary_shadow.h5"
    require(path.stat().st_size == result["recording"]["bytes"] and
            sha(path) == result["recording"]["sha256"], "original verified HDF changed")
    obs = result["observer"]
    require(obs["options"]["lane_assignment"] == MODE and obs["transport"] == "camera HTTP"
            and obs["device"] == "mps" and not obs["command_authority"], "wrong pipeline")
    rows = read(run/"observations.json")
    verify_transport(run/"render/packets.bin", rows)
    verify_recorded_images(path, rows)
    ticks = table(run/"render/ticks.csv")
    start_tick = 60*plan["warmup"]
    start, end = ticks[start_tick]["utc_ms"], ticks[-1]["utc_ms"]+17
    metrics = host_metrics(run, start, end, plan["page_size"])
    metrics["gpu_nearest"] = gpu_samples(run, ticks, start_tick, rows)
    cameras = {}
    for v in range(1 if arm == "front" else 4):
        all_rows = [r for r in rows if r["view"] == v]
        timed = [r for r in all_rows if r["tick"] >= start_tick]
        cameras[VIEWS[v]] = dict(total=len(all_rows), stale=sum(not r["fresh"] for r in all_rows),
            peak_including_startup_ms=max(r["ready_ms"] for r in all_rows),
            two_lines=sum(r["lines"] == 2 for r in all_rows),
            timing={k: stats([r[k] for r in timed]) for k in STAGES})
    costs = [t["work_ns"]/1e6 for t in ticks[start_tick:]]
    details = dict(arm=arm, host=metrics, cameras=cameras, render_ms=stats(costs),
                   over_full=sum(t > 1000/60 for t in costs), over_half=sum(t > 1000/120 for t in costs),
                   writer_batches_max=max(r["writer_batches"] for r in rows),
                   recording=result["recording"], elapsed_ms=end-start,
                   result_sha256=sha(run/"result.json"))
    return result, details


def review(lab, folder):
    plan = read(folder/"plan.json")
    check_build(lab)
    require(plan["code"] == source() and plan["mode"] == MODE and plan["age_budget_ms"] == 100
            and plan["command_authority"] is False and plan["qualification_credit"] is False
            and plan["vehicle_detection"] is False, "incompatible study")
    runs, details = zip(*(review_arm(folder/f"{i}-{arm}", lab, plan, arm)
                          for i, arm in enumerate(plan["order"])))
    summary = summarize(list(runs), plan, reference_differences(folder, plan["order"]))
    require(summary == read(folder/"standalone-checks.json"), "summary does not reproduce")
    require(not plan["smoke"] and len(details) == 4, "smoke cannot establish a comparison")
    metrics = dict(front_p99_ms=lambda d: d["cameras"]["front_center"]["timing"]["ready_ms"]["p99"],
                   process_median_mib=lambda d: d["host"]["footprint_mib"]["median"],
                   render_p99_ms=lambda d: d["render_ms"]["p99"],
                   cpu_mean_pct=lambda d: d["host"]["cpu_pct"],
                   gpu_median_pct=lambda d: d["host"]["gpu_pct"]["median"])
    pairs = {}
    for name, fn in metrics.items():
        values = [fn(d) for d in details]
        changes = [values[1]-values[0], values[2]-values[3]]
        pairs[name] = dict(values=values, changes=changes, mean_change=mean(changes))
    return dict(acquisition=sha(folder/"plan.json"), audit=sha(Path(__file__)), runs=details,
                pairs=pairs, command_authority=False, qualification_credit=False, vehicle_detection=False,
                exact_references=summary["exact_references"], frame_checks=summary["frame_checks"],
                channel_mae=summary["channel_mae"], timely=summary["decoded_and_timely"],
                pressure_clear=all(d["host"]["pressure_max"] == 1 and not d["host"]["swapout_bytes"]
                                   for d in details))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lab", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    value = review(args.lab.resolve(), args.folder.resolve())
    save(args.report, value)
    print(json.dumps(value["pairs"], indent=2))
