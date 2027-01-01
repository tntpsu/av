"""Isolated standalone perception observer. No vehicle routes or command publisher.

Unity owns exposure, encoding and the complete JPEG journal. A local relay sends
those same bytes through the real HTTP camera handlers. Only front results go to
the normal vehicle recorder. Auxiliary segmentation measures compute, never
vehicle detection or evidence of free space.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import ctypes
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import subprocess
import threading
import time

import numpy as np

from tools.benchmarks.camera_pipeline import META, MODEL_SHA, new_model, prime_model
from tools.benchmarks.camera_readiness import AGE_NS, publish
from tools.benchmarks.observe_camera import Journal
from tools.benchmarks.surround_budget import require, sha

VIEWS = ("front_center", "right", "left", "rear")
MODE = "nearest_pair_unambiguous"


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False)


def camera_app():
    from fastapi import FastAPI
    from bridge.server import receive_camera_frame, get_next_camera_frame_raw
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.post("/api/camera")(receive_camera_frame)
    app.get("/api/camera/next/raw")(get_next_camera_frame_raw)
    return app


def serve(sock, ready, done):
    import uvicorn
    config = uvicorn.Config(camera_app(), access_log=False, log_level="warning",
                            lifespan="off", loop="asyncio")
    server = uvicorn.Server(config)

    def watch():
        while not server.started and not done.wait(.01):
            pass
        if server.started:
            ready.set()
        done.wait()
        server.should_exit = True

    threading.Thread(target=watch, daemon=True).start()
    server.run(sockets=[sock])


@contextmanager
def camera_server():
    ctx = mp.get_context("spawn")
    ready, done = ctx.Event(), ctx.Event()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        host, port = sock.getsockname()
        child = ctx.Process(target=serve, args=(sock, ready, done), daemon=True)
        child.start()
        try:
            require(ready.wait(15) and child.is_alive(), "no local camera service")
            yield f"http://{host}:{port}", child.pid
        finally:
            done.set()
            child.join(5)
            if child.is_alive():
                child.kill()
                child.join()
        require(child.exitcode == 0, "local camera service failed")


def monitor(stack, folder, name, pid):
    stream = stack.enter_context((folder / (name + "-host.csv")).open("x"))
    meter = subprocess.Popen([str(folder/"monitor"), str(pid)], stdout=stream)

    def finish():
        try:
            require(meter.wait(timeout=5) == 0, "missing process samples")
        finally:
            if meter.poll() is None:
                meter.kill()
                meter.wait()
    return finish


def transport(session, base, view, tick, payload, now):
    from bridge.client import UnityBridgeClient
    name = VIEWS[view]
    stamp = tick/60.
    submitted = now()
    post = session.post(base+"/api/camera", files={"image": ("img.jpg", payload, "image/jpeg")},
                        data=dict(frame_id=str(tick), timestamp=str(stamp), camera_id=name),
                        timeout=2, allow_redirects=False)
    post.raise_for_status()
    reply = post.json()
    require(reply["status"] == "received" and reply["dropped"] is False and
            int(reply["frame_id"]) == tick and reply["camera_id"] == name, "bad upload receipt")
    stored = now()
    get = session.get(base+"/api/camera/next/raw", params={"camera_id": name},
                      timeout=2, allow_redirects=False)
    get.raise_for_status()
    image, ts, fid, meta = UnityBridgeClient._parse_raw_camera_response(get)
    require(get.headers["X-AV-Camera-Id"] == name and ts == stamp and fid == tick
            and meta["queue_remaining"] == 0 and meta["drop_count"] == 0, "lost camera identity")
    return image, submitted, stored, now()


def record(recorder, tick, image, lanes, confidence, model):
    from data.formats.data_format import CameraFrame, PerceptionOutput, RecordingFrame, VehicleState
    stamp = tick/60.
    # The isolated writer checks one vehicle row per recorded frame. These
    # explicitly tagged, static placeholders have no live vehicle provenance.
    state = VehicleState(stamp, np.zeros(3), np.array([0., 0., 0., 1.]),
                         np.zeros(3), np.zeros(3), 0., 0., 0., 0.)
    perception = PerceptionOutput(timestamp=stamp, lane_line_coefficients=np.asarray(lanes),
                                  confidence=float(confidence), detection_method="segmentation",
                                  num_lanes_detected=2, num_lines_detected=model.last_num_lines_detected)
    recorder.record_frame(RecordingFrame(timestamp=stamp, frame_id=tick, vehicle_state=state,
                          camera_frame=CameraFrame(image, stamp, tick), perception_output=perception))


def process(message, arrival, now, session, base, model, recorder):
    v, tick, origin, queued, start, end, width, height, pickup = META.unpack_from(message)
    payload = message[META.size:]
    image, sent, stored, decoded = transport(session, base, v, tick, payload, now)
    require(image.shape == (height, width, 3), "wrong delivered resolution")
    begin = now()
    lanes, confidence = model.detect(image)
    require(model.last_detection_method == "segmentation" and np.isfinite(confidence)
            and all(np.isfinite(c).all() for c in lanes if c is not None), "invalid inference")
    lines = sum(c is not None for c in lanes)
    mask = hashlib.sha256(model.last_segmentation_debug["mask"].tobytes()).hexdigest()
    inferred = now()
    backlog = 0
    if v == 0:
        require(lines == 2 and confidence > 0, "missing front lines")
        record(recorder, tick, image, lanes, confidence, model)
        backlog = recorder.flush_queue.qsize()
        require(backlog < recorder.flush_queue_warn_threshold, "recorder falling behind")
    ready = now()
    return dict(view=v, tick=tick, origin=origin, bytes=len(payload), jpeg=hashlib.sha256(payload).hexdigest(),
                rgb=hashlib.sha256(image).hexdigest(), lines=lines, confidence=float(confidence),
                coeffs=[c.tolist() if c is not None else None for c in lanes],
                mask=mask, abstained=model.last_shared_lane_clusters, writer_batches=backlog,
                handoff_ms=(queued-origin)/1e6, queue_ms=(start-queued)/1e6, encode_ms=(end-start)/1e6,
                pickup_ms=(pickup-end)/1e6, pipe_ms=(arrival-pickup)/1e6, dispatch_ms=(sent-arrival)/1e6,
                post_decode_ms=(stored-sent)/1e6, get_rgb_ms=(decoded-stored)/1e6,
                decode_ms=(decoded-sent)/1e6, mask_ms=model.measured_mask_ms,
                fit_and_checks_ms=(inferred-begin)/1e6-model.measured_mask_ms,
                detect_ms=(inferred-begin)/1e6, record_ms=(ready-inferred)/1e6,
                ready_ms=(ready-origin)/1e6, fresh=0 <= ready-origin < AGE_NS)


def observe(folder, library, token, count, base, recorder):
    import requests
    from bridge.client import UnityBridgeClient  # import before clocked frames
    clock = ctypes.CDLL(str(library)).camera_now
    clock.restype = ctypes.c_int64
    models = []
    for _ in range(1 if count == 1 else 2):
        model, options = new_model()
        require(str(model.device) == "mps" and options["lane_assignment"] == "nearest_pair",
                "unexpected front compute path")
        model.lane_assignment = MODE
        models.append(model)
    save(folder/"observer.json", dict(command_authority=False, device="mps", model=MODEL_SHA,
         library=sha(library), options=dict(options, lane_assignment=MODE), transport="camera HTTP",
         vehicle_state="static recorder fixture", aux_role="lane compute only"))
    render = folder/"render"
    work = []
    with ExitStack() as stack:
        sessions = [stack.enter_context(requests.Session()) for _ in range(count)]
        for session in sessions:
            session.trust_env = False
        pools = [stack.enter_context(ThreadPoolExecutor(max_workers=1)) for _ in models]
        # Warm each worker before release. No measurement is discarded after release.
        for i in reversed(range(len(models))):
            prime = pools[i].submit(prime_model, library, models[i], render/"front-640.rgba").result()
            require(prime["ready"], "calibration failed")
            if i:
                save(folder/"aux-prime.json", prime)
        pending = [[] for _ in range(count)]
        publish(render, token, prime)
        with Journal(render) as journal:
            while True:
                try:
                    msg = journal.recv_bytes()
                except EOFError:
                    break
                arrived = clock()
                v = META.unpack_from(msg)[0]
                require(0 <= v < count, "unregistered view")
                pending[v] = [f for f in pending[v] if not f.done()]
                require(len(pending[v]) < 2, "view backlog exceeded one pending frame")
                i = int(v != 0)
                task = pools[i].submit(process, msg, arrived, clock, sessions[v], base, models[i], recorder)
                pending[v].append(task)
                work.append(task)
    return [task.result() for task in work]


def main():
    from data.recorder import DataRecorder
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("token")
    parser.add_argument("--record-root", type=Path, required=True)
    parser.add_argument("arm", choices=("front", "staggered"))
    a = parser.parse_args()
    d = a.folder
    require((d/"render/prime-request.txt").read_text().strip() == a.token and not a.record_root.exists(),
            "missing new standalone handshake")
    os.environ.update(AV_ISOLATED_HDF5_WRITER="1", AV_RECORD_CAMERA_STRIDE="1")
    with ExitStack() as scope:
        with camera_server() as (base, pid):
            join_bridge = monitor(scope, d, "bridge", pid)
            a.record_root.mkdir()
            with DataRecorder(str(a.record_root), recording_name="stationary_shadow",
                              recording_type="perception_replay") as rec:
                rec.metadata.update(command_authority=False, control_credit=False,
                                    vehicle_fixture="static placeholder", scene="standalone_camera_lab")
                rec.enable_native_observations()
                require(rec._isolated_writer is not None, "isolated HDF writer required")
                join_writer = monitor(scope, d, "writer", rec._isolated_writer.process.pid)
                rows = observe(d, a.library, a.token, 1 if a.arm == "front" else 4, base, rec)
                closed = time.monotonic()
            drain_ms = 1000*(time.monotonic()-closed)
            join_writer()
        join_bridge()
    save(d/"observations.json", rows)
    save(d/"closed.json", dict(drain_ms=drain_ms, command_authority=False,
                               recording=str(rec.output_file)))


if __name__ == "__main__":
    main()
