"""Startup and memory checks for the isolated camera experiment only."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import time

from tools.benchmarks.surround_budget import require, sha

# This is the existing experimental image-age budget, never a control deadline.
AGE_NS = 100_000_000
MAX_PROBES = 6
MAX_SAMPLE_GAP_MS = 1500


def valid_calibration(result):
    return (result["lines"] == 2 and math.isfinite(result["confidence"])
            and 0 < result["confidence"] <= 1 and len(result["mask"]) == 64
            and all(char in "0123456789abcdef" for char in result["mask"]))


def prime(evaluate, *, clock=time.monotonic_ns):
    """Measure startup separately. Require two consecutive timely, identical masks."""
    samples = []
    previous = None
    for _ in range(MAX_PROBES):
        start = clock()
        result = evaluate()
        elapsed = clock() - start
        require(elapsed > 0, "nonmonotonic startup clock")
        require(valid_calibration(result), "invalid front calibration result")
        samples.append(dict(result, elapsed_ns=elapsed))
        current = result["mask"] if elapsed < AGE_NS else None
        if current is not None and previous == current:
            return dict(ready=True, attempts=samples)
        previous = current
    return dict(ready=False, attempts=samples)


def publish(folder, token, result):
    """A new run directory and run-specific token prevent stale readiness."""
    require(len(token) == 32 and all(c in "0123456789abcdef" for c in token),
            "invalid observer token")
    request = folder/"prime-request.txt"
    require(request.read_text().strip() == token and (folder/"packets.bin").stat().st_size == 0,
            "wrong observer or capture already started")
    receipt = folder/"prime.json"
    with receipt.open("x") as stream:
        json.dump(dict(result, token=token, authority=False), stream, allow_nan=False, indent=2)
    require(result["ready"], "perception failed startup checks")
    temporary = folder/"prime-ready.tmp"
    with temporary.open("x") as stream:
        stream.write(token)
    temporary.rename(folder/"prime-ready.txt")


def memory_series(path: Path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) >= 2, "missing memory timeline")
    stamps = [int(r["utc_ms"]) for r in rows]
    pages = [int(r["swapout_pages"]) for r in rows]
    pressure = [int(r["pressure"]) for r in rows]
    sizes = [int(r["editor_bytes"]) for r in rows]  # PID passed to surround_host
    require(all(0 < b-a <= MAX_SAMPLE_GAP_MS for a, b in zip(stamps, stamps[1:]))
            and all(a <= b for a, b in zip(pages, pages[1:]))
            and min(pressure) >= 1 and min(sizes) >= 0 and max(sizes) > 0,
            "invalid memory timeline")
    return dict(start_ms=stamps[0], end_ms=stamps[-1], samples=len(rows),
                observed_swap_pages=pages[-1]-pages[0],
                warning_samples=sum(level > 1 for level in pressure),
                peak_process_bytes=max(sizes), pressure_max=max(pressure),
                first_swap_pages=pages[0], last_swap_pages=pages[-1], sha256=sha(path))


def review(run, token, page_size):
    """Review host-wide swap once across all phases, including the restart gap."""
    folder = run/"render"
    request = (folder/"prime-request.txt").read_text().strip()
    ready = (folder/"prime-ready.txt").read_text()
    receipt = json.loads((folder/"prime.json").read_text())
    observer = json.loads((run/"observer.json").read_text())
    require(request == token == ready == receipt["token"] and receipt["ready"] is True
            and receipt["authority"] is False and observer["command_authority"] is False
            and observer["library"] == sha(run/"project/Assets/Plugins/libCameraWorker.dylib")
            and receipt["frame"] == sha(folder/"front-640.rgba"), "unbound observer")
    attempts = receipt["attempts"]
    require(2 <= len(attempts) <= MAX_PROBES
            and all(a["elapsed_ns"] > 0 and valid_calibration(a) for a in attempts)
            and all(a["elapsed_ns"] < AGE_NS for a in attempts[-2:])
            and attempts[-1]["mask"] == attempts[-2]["mask"], "invalid readiness evidence")
    from tools.benchmarks.camera_pipeline import MODEL_SHA, verify_journal
    from tools.benchmarks.observe_camera import report
    require(observer["model"] == MODEL_SHA, "wrong checkpoint")
    command = json.loads((run/"invocation.json").read_text())
    require(command[command.index("-budgetObserver")+1] == token, "wrong invocation")
    seconds = int(command[command.index("-budgetSeconds")+1])
    rows = json.loads((run/"observations.json").read_text())
    verify_journal(folder/"packets.bin", rows)
    require(all(r["jpeg"] == receipt["jpeg"] for r in rows if r["view"] == 0),
            "calibration and front frames differ")
    metrics = report(rows, seconds)
    require(metrics == json.loads((run/"observation-summary.json").read_text()),
            "observer summary differs from measured rows")
    phases = {key: memory_series(run/name) for key, name in
              (("import", "import-host.csv"), ("editor", "host.csv"),
               ("observer", "observer-host.csv"))}
    with (folder/"ticks.csv").open() as f:
        stamps = [int(r["utc_ms"]) for r in csv.DictReader(f)]
    gap = phases["editor"]["start_ms"] - phases["import"]["end_ms"]
    require(0 <= gap <= MAX_SAMPLE_GAP_MS
            and phases["import"]["last_swap_pages"] <= phases["editor"]["first_swap_pages"]
            and phases["editor"]["first_swap_pages"] <= phases["observer"]["first_swap_pages"]
            and phases["editor"]["start_ms"] <= phases["observer"]["start_ms"],
            "discontinuous monitoring between processes")
    require(all(phases[key]["start_ms"] <= min(stamps)
                and phases[key]["end_ms"] >= max(stamps)+700
                for key in ("editor", "observer")), "uncovered measurement")
    # The host counter is cumulative. Never sum observations of the same swap event.
    delta = max(m["last_swap_pages"] for m in phases.values()) - phases["import"]["first_swap_pages"]
    require(delta >= 0 and page_size > 0, "invalid swap counters")
    quiet = delta == 0 and all(m["pressure_max"] == 1 for m in phases.values())
    fresh = metrics["all_fresh"] and metrics["warmup_stale"] == 0 and all(
        r["fresh"] and 0 <= r["ready_ms"] < AGE_NS/1e6 and "decode_ms" in r for r in rows)
    masks_match = all(r.get("mask") == attempts[-1]["mask"] and r["lines"] == 2
                      for r in rows if r["view"] == 0)
    return dict(phases=phases, host_swapout_bytes=delta*page_size, page_size=page_size,
                cold_ms=attempts[0]["elapsed_ns"]/1e6,
                calibration_ms=[a["elapsed_ns"]/1e6 for a in attempts],
                first_front_ms=next(r["ready_ms"] for r in rows if r["view"] == 0),
                memory_clear=quiet,
                startup_fresh=fresh, masks_match=masks_match,
                startup_and_memory_pass=bool(quiet and fresh and masks_match),
                command_authority=False)
