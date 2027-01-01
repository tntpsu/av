"""Paired image acquisition and frozen RGB detector replay for the pass study."""
import argparse
import csv
from dataclasses import asdict
import hashlib
from pathlib import Path

import cv2
import torch

from perception.vehicle_mask import VehicleDetector
from tools.benchmarks.fusion_study import verify_calibration
from tools.benchmarks.moving_camera import REVIEW, exposures, save
from tools.benchmarks.rear_camera_study import LargeRear, pair_inventory
from tools.benchmarks.surround_budget import require, sha

SIDES = ("left", "right")


def inputs(root):
    verify_calibration(root/"rig.csv")
    with (root/"wide/rig.csv").open() as stream:
        require(list(csv.DictReader(stream)) == [{"yaw_abs_deg": "92", "vertical_deg": "112"}],
                "unsupported flank optics")
    result = pair_inventory(root)
    for key in ("motion.csv", "bodies.csv", "wide/rig.csv"):
        result[key] = sha(root/key)
    frames = [f for scene in REVIEW for f in exposures(scene)]
    for path, suffix, group in (
            ("wide/rgb", ".jpg", [f for f in frames if f.view in SIDES]),
            ("wide/labels", ".png", [f for f in frames if f.view in SIDES]),
            ("solo/labels", ".png", [f for f in frames if f.view == "rear" and f.scene != 7])):
        names = [f.key+suffix for f in group]
        require(sorted(names) == sorted(p.name for p in (root/path).iterdir()), "incomplete "+path)
        digest = hashlib.sha256()
        for name in names:
            digest.update((name+" "+sha(root/path/name)+"\n").encode())
        result[path] = digest.hexdigest()
    return result


def run(root, weights, out, device):
    out.mkdir()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    plan = dict(inputs=inputs(root), model=sha(weights), device=device, source=sha(Path(__file__)))
    save(out/"plan.json", plan)
    detector = VehicleDetector(weights, device, separate=True)
    results = {"standard": {}, "wide": {}}
    for scene in REVIEW:
        for f in exposures(scene):
            frame = LargeRear(scene, f.tick, f.view) if f.view == "rear" else f
            sources = [("standard", root/"rear640" if f.view == "rear" else root)]
            if f.view in SIDES:
                sources.append(("wide", root/"wide"))
            for rig, src in sources:
                boxes = detector.detect(frame.rgb(src))
                results[rig][frame.key] = dict(boxes=[asdict(b) for b in boxes])
            if f.view not in SIDES:
                results["wide"][frame.key] = results["standard"][frame.key]
    for rig, rows in results.items():
        save(out/(rig+".json"), rows)
    require(sha(weights) == plan["model"] and inputs(root) == plan["inputs"], "input drift")
    save(out/"hashes.json", {p.name: sha(p) for p in sorted(out.glob("*.json"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "weights", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    args = parser.parse_args()
    run(args.root, args.weights, args.out, args.device)
