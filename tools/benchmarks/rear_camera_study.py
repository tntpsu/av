"""Paired native-resolution rear images with exposure-matched scoring and camera faults."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from perception.image_tracks import RIG, REAR_RIG
from perception.vehicle_mask import Box, VehicleDetector
from tools.benchmarks.distant_vehicle_study import FAR_M, station_labels
from tools.benchmarks.moving_camera import ARMS, REVIEW, Exposure, exposures, inventory, save, truth
from tools.benchmarks.review_moving_vehicles import assignment, instances, track
from tools.benchmarks.surround_budget import require, sha


class LargeRear(Exposure):
    @property
    def shape(self):
        require(self.view == "rear", "only rear exposures have paired renders")
        return (480, 640)


def rear_frames():
    for scene in REVIEW:
        for frame in exposures(scene):
            if frame.view == "rear":
                yield frame


def pair_inventory(root):
    inputs = inventory(root, REVIEW)
    for name in ("stations.csv", "rig.csv", "map.sha256"):
        inputs[name] = sha(root/name)
    for folder, suffix in (("rgb", ".jpg"), ("labels", ".png")):
        path = root/"rear640"/folder
        keys = [f.key+suffix for f in rear_frames()]
        require(sorted(keys) == sorted(p.name for p in path.iterdir()), "incomplete rear pair")
        digest = hashlib.sha256()
        for key in keys:
            digest.update((key+" "+sha(path/key)+"\n").encode())
        inputs["large_"+folder] = digest.hexdigest()
    return inputs


def infer_pair(root, detector):
    # Alternate order to balance first-call effects. The other views are shared.
    rows = {RIG: {}, REAR_RIG: {}}
    for scene in REVIEW:
        for frame in exposures(scene):
            jobs = [(RIG, frame, root)]
            if frame.view == "rear":
                jobs.append((REAR_RIG, LargeRear(scene, frame.tick, frame.view), root/"rear640"))
                if (frame.tick//6) % 2:
                    jobs.reverse()
            for rig, f, src in jobs:
                rgb = f.rgb(src)
                start = perf_counter()
                boxes = detector.detect(rgb)
                ms = (perf_counter()-start)*1000
                rows[rig][f.key] = dict(boxes=[asdict(b) for b in boxes], ms=ms)
            if frame.view != "rear":
                rows[REAR_RIG][frame.key] = rows[RIG][frame.key]
    return rows


def twice(box):
    return Box(2*box.x0, 2*box.y0, 2*box.x1, 2*box.y1, box.score)


def score_rear(rows, frames, references, stations, *, scale=False):
    stats = Counter()
    last = {}
    for f in rear_frames():
        snap = frames[f.key]
        ref = references[f.key]
        require(not snap.command_authority and snap.free_space == "unknown", "authority leak")
        raw = [Box(**d) for d in rows[f.key]["boxes"]] if snap.available else []
        active = [t for t in snap.tracks if t.status == "observed"]
        require(snap.available or not active, "unsupported confirmation")
        stats["frames"] += 1
        stats["missing"] += int(not snap.available)
        far = {k for k in ref if stations[f.scene, f.tick][k][0] <= -FAR_M}
        stats["visible"] += len(ref)
        stats["far"] += len(far)
        if not snap.available:
            stats["far_missing"] += len(far)
        for kind, boxes in (("raw", raw), ("confirmed", [t.last_box for t in active])):
            match = assignment(ref, [twice(b) for b in boxes] if scale else boxes)
            stats[kind+"_tp"] += len(match)
            stats[kind+"_fp"] += len(boxes)-len(match)
            stats[kind+"_far"] += len(far & match.keys())
            if f.scene == 7:
                require(not ref, "false empty labels")
                stats[kind+"_empty"] += len(boxes)
            if kind == "confirmed":
                for actor, j in match.items():
                    key = f.scene, actor
                    if key in last:
                        tick, identity = last[key]
                        stats["gaps"] += int(f.tick != tick+6)
                        stats["id_changes"] += int(active[j].local_id != identity)
                    last[key] = (f.tick, active[j].local_id)
    return stats


def run(root, weights, out, device):
    out.mkdir()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    plan = dict(inputs=pair_inventory(root), model=sha(weights), device=device,
                code=sha(Path(__file__)), far_m=FAR_M)
    save(out/"plan.json", plan)
    data = infer_pair(root, VehicleDetector(weights, device, separate=True))
    results = {}
    for rig, rows in data.items():
        save(out/(rig+".json"), rows)
        for arm in ARMS:
            snapshots = {k: v for s in REVIEW for k, v in
                         track(s, rows, arm, stable_motion=True, calibration=rig).items()}
            results[rig, arm] = snapshots
            save(out/f"{rig}-{arm}.json", {k: asdict(v) for k, v in snapshots.items()})
    stations = station_labels(root/"stations.csv")
    small = {f.key: instances(truth(root, f)) for f in rear_frames()}
    large = {f.key: instances(truth(root/"rear640", LargeRear(f.scene, f.tick, f.view)))
             for f in rear_frames()}
    summary = {}
    for rig, rows in data.items():
        times = [rows[f.key]["ms"] for f in rear_frames()]
        summary[rig] = dict(detector_ms=np.percentile(times, [50, 99, 100]).tolist())
        for arm in ARMS:
            snapshots = results[rig, arm]
            stats = score_rear(rows, snapshots, large, stations, scale=rig == RIG)
            summary[rig][arm] = stats
            if rig == RIG:
                summary[rig][arm+"_native"] = score_rear(rows, snapshots, small, stations)
            print(rig, arm, stats, flush=True)
    require(plan["inputs"] == pair_inventory(root) and sha(weights) == plan["model"], "input drift")
    save(out/"summary.json", summary)
    save(out/"hashes.json", {p.name: sha(p) for p in sorted(out.glob("*.json"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    run(args.root, args.weights, args.out, args.device)
