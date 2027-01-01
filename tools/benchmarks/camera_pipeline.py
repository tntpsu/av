"""Measured camera development pipeline. No simulator, command publisher or truth inputs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import gzip
import hashlib
import json
from multiprocessing import Pipe
from pathlib import Path
import struct
import subprocess
from threading import Timer
import time

from tools.benchmarks.surround_budget import HERE, PHASES, audit, require, sha, timings
from tools.benchmarks.camera_readiness import AGE_NS, prime

ROOT = HERE.parents[1]
CAMERAS = ("front", "right", "left", "rear")
COUNTERS = ("submitted", "pending_replaced", "result_replaced", "expired", "failed", "retrieved")
META = struct.Struct("=9q")
CHECKPOINT = ROOT / "data/segmentation_dataset/checkpoints/segnet_best.pt"
MODEL_SHA = "0f248764299ab5b65d5db8b0acb3d07d88929d67bba312ac2cce3af1a641c261"


class Camera:
    """Single writer and reader. Finish wakes the reader. Join it before destroy."""
    def __init__(self, path, worker, age=AGE_NS):
        lib = self.lib = ct.CDLL(str(path.resolve()))
        ptr, num, i64 = ct.c_void_p, ct.c_int, ct.c_int64
        for name, ret, args in (
            ("camera_now", i64, []),
            ("camera_create", ptr, [num, i64]),
            ("camera_submit", num, [ptr, num, i64, i64, ct.c_char_p, num, num, num]),
            ("camera_take", num, [ptr, ptr, num, ptr, num]),
            ("camera_finish", None, [ptr]),
            ("camera_destroy", None, [ptr, ptr]),
        ):
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = ret, args
        self.now = lib.camera_now
        self.data = ct.create_string_buffer(640*480*4)
        self.fields = (i64 * 8)()
        self.ptr = lib.camera_create(int(worker), age)
        require(self.ptr, "cannot start camera worker")

    def submit(self, view, seq, origin, data, width):
        require(type(data) is bytes and len(data) == width*(width*3//4)*4, "invalid RGBA")
        rc = self.lib.camera_submit(self.ptr, view, seq, origin, data, len(data), width, width*3//4)
        require(rc >= 0, "invalid frame or closed worker")
        return bool(rc)

    def take(self, wait=50):
        size = self.lib.camera_take(self.ptr, self.data, len(self.data), self.fields, wait)
        if size == -2:
            return None
        require(size >= 0, "invalid camera read")
        if size == 0:
            return ()
        return tuple(self.fields), self.data[:size]

    def finish(self):
        self.lib.camera_finish(self.ptr)

    def destroy(self):
        counts = (ct.c_int64 * len(COUNTERS))()
        self.lib.camera_destroy(self.ptr, counts)
        self.ptr = None
        return dict(zip(COUNTERS, counts))


def schedule(mode, tick):
    bits = PHASES[mode][tick % 6] | (2 if tick % 5 in (0, 2) else 0)
    return [(v, 640 if v == 0 or mode == 5 else 320)
            for v in range(4) if bits & (2 << v)]


def images(source, seconds, *, load=True):
    receipt = audit(source, seconds)
    require(receipt["kind"] == "render-only", "use original raw reference run")
    if not load:
        return {}
    return {(view, width): (source / "render" / f"{name}-{width}.rgba").read_bytes()
            for view, name in enumerate(CAMERAS)
            for width in ([640] if not view else [320, 640])}


def new_model():
    import cv2
    import torch
    import yaml
    from perception.inference import LaneDetectionInference

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cfg = yaml.safe_load((ROOT / "config/av_stack_config.yaml").read_text())["perception"]
    options = {k: cfg[k] for k in ("use_gpu", "prefer_mps", "segmentation_input_size",
               "segmentation_fit_min_row_ratio", "segmentation_fit_max_row_ratio",
               "segmentation_ransac_enabled", "segmentation_ransac_residual_px",
               "segmentation_ransac_min_inliers", "segmentation_ransac_max_trials",
               "lane_assignment")}
    require(sha(CHECKPOINT) == MODEL_SHA, "unexpected checkpoint")
    model = LaneDetectionInference(segmentation_mode=True, fallback_to_cv=False,
                                   segmentation_model_path=str(CHECKPOINT), **options)
    require(model.segmentation_model_loaded and model.segmentation_model.checkpoint_sha256 == MODEL_SHA,
            "missing measured model")
    predict = model._predict_mask

    def timed_mask(image):
        start = time.monotonic_ns()
        mask = predict(image)
        model.measured_mask_ms = (time.monotonic_ns()-start)/1e6
        return mask

    model._predict_mask = timed_mask
    return model, options


def front_result(model, image):
    import numpy as np
    lanes, confidence = model.detect(image)
    require(model.last_detection_method == "segmentation" and np.isfinite(confidence)
            and all(np.isfinite(c).all() for c in lanes if c is not None),
            "invalid or fallback inference")
    return dict(lines=sum(c is not None for c in lanes), confidence=float(confidence),
                mask=hashlib.sha256(model.last_segmentation_debug["mask"].tobytes()).hexdigest())


def prime_model(library, model, path):
    """Encode one independent calibration image. No capture timestamps are reused."""
    from bridge.server import _decode_camera_pixels
    pixels = path.read_bytes()
    require(len(pixels) == 640*480*4, "missing calibration image")
    encoder = Camera(library, False)
    try:
        require(encoder.submit(0, 0, encoder.now(), pixels, 640), "stale calibration input")
        frame = encoder.take()
        require(frame and frame[0][:2] == (0, 0), "missing calibration JPEG")
        payload = frame[1]
    finally:
        encoder.destroy()
    del pixels, encoder

    def evaluate():
        image = _decode_camera_pixels(payload)
        require(image.shape == (480, 640, 3), "wrong calibration shape")
        return front_result(model, image)

    return dict(prime(evaluate), frame=sha(path), jpeg=hashlib.sha256(payload).hexdigest())


def send(cam, writer):
    # Neither pipe I/O nor compression can block the timed producer in worker mode.
    with writer:
        while True:
            item = cam.take()
            if item is None:
                return
            if item:
                fields, data = item
                writer.send_bytes(META.pack(*fields, cam.now()) + data)


def receive(cam, reader, model, record):
    results = []
    with reader:
        from bridge.server import _decode_camera_pixels
        while True:
            try:
                message = reader.recv_bytes()
            except EOFError:
                break
            arrived = cam.now()
            view, tick, origin, queued, start, end, taken = unpack_times(message)
            payload = message[META.size:]
            row = dict(view=view, tick=tick, origin=origin, handoff_ms=(queued-origin)/1e6,
                       queue_ms=(start-queued)/1e6, encode_ms=(end-start)/1e6,
                       pickup_ms=(taken-end)/1e6, pipe_ms=(arrived-taken)/1e6,
                       bytes=len(payload), jpeg=hashlib.sha256(payload).hexdigest())
            if model is not None and arrived-origin < AGE_NS:
                before = cam.now()
                image = _decode_camera_pixels(payload)
                decoded = cam.now()
                w, h = META.unpack_from(message)[6:8]
                require(image.shape == (h, w, 3), "decoded shape mismatch")
                row["decode_ms"] = (decoded-before)/1e6
                if view == 0 and decoded-origin < AGE_NS:
                    row.update(front_result(model, image))
                    detect = (cam.now()-decoded)/1e6
                    row.update(detect_ms=detect, mask_ms=model.measured_mask_ms,
                               fit_and_checks_ms=detect-model.measured_mask_ms)
            ready = cam.now()
            row.update(ready_ms=(ready-origin)/1e6, fresh=ready-origin < AGE_NS)
            if record is not None:
                framed = struct.pack("!I", len(message)) + message
                require(record.write(framed) == len(framed), "short journal write")
                row["journal_ms"] = (cam.now()-ready)/1e6
            row["finished_ms"] = (cam.now()-origin)/1e6
            results.append(row)
    return results


def verify_journal(path, rows):
    with path.open("rb") as stream:
        for row in rows:
            (length,) = struct.unpack("!I", stream.read(4))
            require(length == META.size + row["bytes"], "bad journal length")
            message = stream.read(length)
            require(unpack_times(message)[:3] == (row["view"], row["tick"], row["origin"])
                    and hashlib.sha256(message[META.size:]).hexdigest() == row["jpeg"],
                    "journal mismatch")
        require(not stream.read(1), "trailing journal records")


def unpack_times(message):
    view, tick, origin, queued, start, end, w, h, taken = META.unpack_from(message)
    require(origin <= queued <= start <= end <= taken, "invalid clock order")
    return view, tick, origin, queued, start, end, taken


def replay(lib, refs, mode, worker, n, model=None, journal=None):
    """Paced 60 Hz source. The immutable readback bytes are already available."""
    cam = Camera(lib, worker)
    reader, writer = Pipe(duplex=False)
    ticks = []
    try:
        with ThreadPoolExecutor(2, thread_name_prefix="jpeg-probe") as pool:
            rx = pool.submit(receive, cam, reader, model, journal)
            tx = pool.submit(send, cam, writer)
            try:
                epoch = cam.now()
                for i in range(n):
                    due = epoch + i * 1_000_000_000 // 60
                    frames = schedule(mode, i)
                    delay = due - cam.now()
                    if delay > 0:
                        time.sleep(delay/1e9)
                    start = cam.now()
                    for view, w in frames:
                        cam.submit(view, i, start, refs[view, w], w)
                    done = cam.now()
                    ticks.append(dict(tick=i, count=len(frames), main_ms=(done-start)/1e6,
                                      start_late_ms=(start-due)/1e6, origin=start))
                    if tx.done() or rx.done():
                        if rx.done():
                            rx.result()
                        if tx.done():
                            tx.result()
                        raise RuntimeError("early pipeline shutdown")
            finally:
                cam.finish()
            rows = rx.result()
            tx.result()
    finally:
        totals = cam.destroy()
    return dict(worker=worker, mode=mode, ticks=ticks, rows=rows, totals=totals)


def managed(args, mode, worker, n, model, journal, log):
    """Run the C# adapter in its own process. Never enter Unity or request a display."""
    clock = ct.CDLL(str(args.library.resolve()))
    clock.now = clock.camera_now
    clock.now.restype = ct.c_int64
    cmd = [str(args.mono), str(args.adapter), str(args.source/"render"), str(n), str(mode),
           str(int(worker)), str(log)]
    reader, writer = Pipe(duplex=False)
    with subprocess.Popen(cmd, stdout=writer.fileno()) as child:
        writer.close()
        deadline = Timer(30, child.kill)
        deadline.start()
        try:
            rows = receive(clock, reader, model, journal)
            require(child.wait(timeout=5) == 0, "adapter failed")
        finally:
            deadline.cancel()
            if child.poll() is None:
                child.kill()
    text = log.read_text().splitlines()
    require(len(text) == n+2, "missing managed timing")
    epoch = int(text[0])
    totals = dict(zip(COUNTERS, map(int, text[1].split(",")), strict=True))
    ticks = []
    for i, line in enumerate(text[2:]):
        start, end = map(int, line.split(","))
        due = epoch + i * 1_000_000_000 // 60
        require(due <= start <= end, "invalid managed times")
        ticks.append(dict(tick=i, count=len(schedule(mode, i)), main_ms=(end-start)/1e6,
                          start_late_ms=(start-due)/1e6, origin=start))
    return dict(worker=worker, mode=mode, ticks=ticks, rows=rows, totals=totals)


def summarize(trial, inference):
    rows = trial["rows"]
    ticks = trial["ticks"]
    totals = trial["totals"]
    expected = {(i, v) for i in range(len(ticks)) for v, _ in schedule(trial["mode"], i)}
    ids = {(r["tick"], r["view"]) for r in rows}
    require(len(ids) == len(rows) == totals["retrieved"] and ids <= expected
            and totals["submitted"] == len(expected) == sum(totals[k] for k in COUNTERS[1:]),
            "unaccounted frame, duplicate or wrong schedule")
    require(all(r["origin"] == ticks[r["tick"]]["origin"] for r in rows), "stale frame identity")
    front = [r for r in rows if r["view"] == 0]
    active = [t["main_ms"] for t in ticks if t["count"]]
    fields = ["handoff_ms", "encode_ms", "queue_ms", "pickup_ms", "pipe_ms", "decode_ms",
              "mask_ms", "fit_and_checks_ms", "detect_ms", "journal_ms", "finished_ms"]
    return dict(mode=trial["mode"], worker=trial["worker"], totals=totals, lost=len(expected-ids),
                stale=sum(not r["fresh"] for r in rows),
                main_active=timings(active), main_all=timings([t["main_ms"] for t in ticks]),
                front_ready=timings([r["ready_ms"] for r in front]) if front else None,
                front_stages={k: timings([r[k] for r in front if k in r])
                              for k in fields if any(k in r for r in front)},
                two_lines=sum(r.get("lines") == 2 for r in front),
                inferred=sum("mask" in r for r in front),
                complete=(ids == expected and all(r["fresh"] for r in rows)
                          and (not inference or all("decode_ms" in r and
                               (r["view"] != 0 or "mask" in r) for r in rows))))


def measure_radar(path):
    """Independent workload. Radar and image scenes are unrelated and never fused."""
    from perception.surround_radar import Packet
    from perception.surround_tracking import Tracker
    samples = []
    with gzip.open(path, "rb") as stream:
        for line in stream:
            tracker = Tracker()
            for wire in json.loads(line):
                start = time.perf_counter_ns()
                packet = Packet.parse(wire)
                result = tracker.step(packet.receipt_ms, packet)
                duration = (time.perf_counter_ns()-start)/1e6
                require(result.command_authority is False, "unexpected authority")
                samples.append(dict(ms=duration, count=len(result.tracks)))
    return dict(packets=len(samples), costs=timings([r["ms"] for r in samples]),
                tracked=sum(r["count"] > 0 for r in samples), source=sha(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seconds", type=int, choices=range(1, 11), default=4)
    p.add_argument("--pipeline", action="store_true")
    p.add_argument("--radar", type=Path)
    p.add_argument("--mono", type=Path)
    p.add_argument("--adapter", type=Path)
    args = p.parse_args()
    if bool(args.adapter) != bool(args.mono):
        p.error("specify both --mono and --adapter")
    if args.adapter:
        require(args.library.resolve().parent == args.adapter.resolve().parent and
                args.library.name == "libCameraWorker.dylib", "co-locate the measured adapter and library")
    out = args.out
    out.mkdir()
    refs = images(args.source, 8, load=not args.adapter)
    model, options = new_model() if args.pipeline else (None, None)
    summary = dict(command_authority=False, source=sha(args.source/"render/ticks.csv"),
                   code=sha(Path(__file__)), native=sha(HERE/"camera_worker.cpp"),
                   library=sha(args.library), seconds=args.seconds, options=options,
                   device=str(model.device) if model else None,
                   checkpoint=MODEL_SHA if model else None, trials=[])
    if args.adapter:
        summary.update(adapter=sha(args.adapter), adapter_source=sha(HERE/"CameraWorker.cs"),
                       replay_source=sha(HERE/"CameraWorkerReplay.cs"))
    (out/"plan.json").write_text(json.dumps(summary, indent=2))
    import bridge.server  # load decoder before the first reader starts
    if model is not None:
        readiness = prime_model(args.library, model, args.source/"render/front-640.rgba")
        (out/"prime.json").write_text(json.dumps(readiness, allow_nan=False))
        require(readiness["ready"], "model startup failed")

    # Keep all warmup observations visible after the readiness barrier.
    def exercise(mode, worker, n, tag, journal=None):
        if args.adapter:
            return managed(args, mode, worker, n, model, journal, out/f"ticks-{tag}.csv")
        return replay(args.library, refs, mode, worker, n, model, journal)

    warmup = exercise(3, True, 60, "warmup")
    (out/"warmup.json").write_text(json.dumps(warmup, allow_nan=False))
    summary["warmup"] = summarize(warmup, args.pipeline)
    fingerprints = {}
    masks = set()
    designs = [(0, False), (0, True), (3, False), (3, True)]
    for i, (mode, worker) in enumerate(designs + designs[::-1]):
        if model:
            with (out/f"frames-{i}.bin").open("xb", buffering=0) as journal:
                run = exercise(mode, worker, 60*args.seconds, i, journal)
            verify_journal(out/f"frames-{i}.bin", run["rows"])
        else:
            run = exercise(mode, worker, 60*args.seconds, i)
        (out/f"trial-{i}.json").write_text(json.dumps(run, allow_nan=False))
        for row in run["rows"]:
            require(fingerprints.setdefault(row["view"], row["jpeg"]) == row["jpeg"],
                    "JPEG mismatch across repetitions or worker modes")
            if "mask" in row:
                masks.add(row["mask"])
        stats = summarize(run, args.pipeline)
        print(i, mode, worker, stats["totals"], stats["inferred"], flush=True)
        summary["trials"].append(stats)
    summary["jpeg_fingerprints"] = fingerprints
    summary["mask_fingerprints"] = sorted(masks)
    if args.radar:
        summary["radar_separate"] = measure_radar(args.radar)
    summary["all_delivered"] = (summary["warmup"]["complete"]
                                and len(fingerprints) == 4 and len(masks) == int(args.pipeline)
                                and all(t["complete"] for t in summary["trials"]))
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("All delivered", summary["all_delivered"], "device", summary["device"])


if __name__ == "__main__":
    main()
