"""Paired standalone camera + real HTTP + isolated recorder benchmark. No driving."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import os
from pathlib import Path
import shutil
import sys
import time
from uuid import uuid4

from tools.benchmarks.camera_player_memory import audit_arm, read, reference_differences, summarize
from tools.benchmarks.camera_shadow import save, MODE
from tools.benchmarks.run_camera_player import APP, ORDER, check_build
from tools.benchmarks.run_surround_budget import measure
from tools.benchmarks.surround_budget import HERE, require, sha

ROOT = HERE.parents[1]


def source():
    paths = [*(HERE.glob("*.py")), *(ROOT/n for n in (
        "bridge/server.py", "bridge/client.py", "perception/inference.py",
        "config/av_stack_config.yaml", "data/recorder.py", "data/recording_writer.py",
        "data/formats/data_format.py", "data/segmentation_dataset/checkpoints/segnet_best.pt"))]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def recording(run, storage):
    """Reopen every HDF row, without recycling delivery results from the writer."""
    import h5py
    import json
    import numpy as np
    path = storage/"stationary_shadow.h5"
    closed = read(run/"closed.json")
    require(closed["recording"] == str(path) and not closed["command_authority"], "wrong HDF")
    rows = [r for r in read(run/"observations.json") if r["view"] == 0]
    with h5py.File(path, "r") as f:
        meta = json.loads(f.attrs["metadata"])
        require(meta["command_authority"] is False and meta["vehicle_fixture"] == "static placeholder"
                and meta["recording_type"] == "perception_replay" and "isolated_writer_timing" in meta,
                "non-driving writer provenance missing")
        for key in ("camera/frame_ids", "camera/timestamps", "camera/images", "perception/confidence",
                    "perception/lane_line_coefficients", "vehicle/physics_clock_json"):
            require(len(f[key]) == len(rows), "incomplete HDF dataset " + key)
        require(len(f["native_observations/packets_json"]) == 0, "unexpected native packets")
        require(np.array_equal(f["camera/frame_ids"][:], [r["tick"] for r in rows]), "HDF IDs")
        require(np.allclose(f["camera/timestamps"][:], [r["tick"]/60 for r in rows], rtol=0, atol=1e-5),
                "HDF clock")
        require(np.allclose(f["perception/confidence"][:], [r["confidence"] for r in rows],
                            rtol=0, atol=1e-6), "HDF confidence")
        images = f["camera/images"]
        coeffs = f["perception/lane_line_coefficients"][:]
        for i, r in enumerate(rows):
            require(hashlib.sha256(images[i]).hexdigest() == r["rgb"], "HDF pixel mismatch")
            require(np.array_equal(coeffs[i], np.array(r["coeffs"], np.float32).ravel()), "HDF fit mismatch")
    return dict(bytes=path.stat().st_size, sha256=sha(path), rows=len(rows), drain_ms=closed["drain_ms"])


def compare(lab, out, storage, stop, smoke):
    order = ORDER[:2] if smoke else ORDER
    warmup, seconds = (2, 4) if smoke else (10, 110)
    duration = warmup+seconds
    require(stop-time.time() > (duration+90)*len(order), "insufficient window")
    require(not out.exists() and not storage.exists(), "fresh folders required")
    out.mkdir()
    storage.mkdir()
    plan = dict(build=sha(lab/"build.json"), order=order, warmup=warmup, seconds=seconds,
                storage=str(storage), stop=stop, page_size=os.sysconf("SC_PAGE_SIZE"),
                code=source(), smoke=smoke, command_authority=False, qualification_credit=False,
                mode=MODE, age_budget_ms=100, scene="static", vehicle_detection=False)
    save(out/"plan.json", plan)
    results = []
    for i, arm in enumerate(order):
        require(time.time()+duration+90 < stop and sha(lab/"build.json") == plan["build"]
                and source() == plan["code"], "window or source changed")
        record = check_build(lab)
        run = out/f"{i}-{arm}"
        run.mkdir()
        shutil.copy2(lab/"monitor", run/"monitor")
        token = uuid4().hex
        cmd = [str(lab/APP/record["exe"]), "-batchmode", "-screen-fullscreen", "0",
               "-screen-width", "1280", "-screen-height", "720", "-logFile", str(run/"player.log"),
               "-labArm", arm, "-labDuration", str(duration), "-budgetOutput", str(run/"render"),
               "-budgetObserver", token]
        observer = [sys.executable, "-B", "-m", "tools.benchmarks.camera_shadow", str(run),
                    str(lab/APP/record["plugin"]), token, arm, "--record-root", str(storage/run.name)]
        save(run/"observer-invocation.json", observer)
        print("Starting", run.name, duration, "seconds", flush=True)
        measure(cmd, run, min(stop, time.time()+duration+75), observer=observer)
        check_build(lab)
        require(plan["code"] == source(), "source drift")
        result = audit_arm(run, lab, plan, arm)
        result["recording"] = recording(run, storage/run.name)
        save(run/"result.json", result)
        results.append(result)
        print(run.name, result["frames"], "frames, stale", result["stale"], "front p99",
              result["front_p99_ms"], "ms, worst", result["worst_age_ms"], "ms", flush=True)
        if i+1 != len(order):
            time.sleep(3)
    # The existing two-process figures omit the extra bridge and writer. Keep
    # them as diagnostics only. Report four-process footprints separately.
    summary = summarize(results, plan, reference_differences(out, order))
    save(out/"standalone-checks.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lab", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("storage", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--stop-by", type=datetime.fromisoformat, required=True)
    args = p.parse_args()
    require(args.stop_by.tzinfo is not None, "timezone required")
    compare(args.lab.resolve(), args.out.resolve(), args.storage.resolve(),
            args.stop_by.timestamp(), args.smoke)
