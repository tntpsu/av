"""Paired image acquisition and frozen RGB detector replay for the pass study."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import math
from pathlib import Path

import cv2
import torch

from perception.vehicle_mask import VehicleDetector
from tools.benchmarks.fusion_study import verify_calibration
from tools.benchmarks.moving_camera import Exposure, REVIEW, exposures, save
from tools.benchmarks.rear_camera_study import LargeRear, pair_inventory
from tools.benchmarks.surround_budget import require, sha

SIDES = ("left", "right")


class BalancedSide(Exposure):
    @property
    def shape(self):
        require(self.view in SIDES, "expected a flank camera")
        return 240, 480


def scaled_inputs(root):
    with (root/"dimensions.csv").open() as stream:
        rows = list(csv.DictReader(stream))
        require([int(r["instance"]) for r in rows] == list(range(3, 8)), "missing traffic dimensions")
        require(all(math.isclose(float(r[key]), expected, abs_tol=.001) for r in rows
                    for key, expected in (("width", 1.8), ("height", 1.5), ("length", 4.43))),
                "incorrect traffic size")
    with (root/"balanced/rig.csv").open() as stream:
        require(list(csv.DictReader(stream)) == [
            dict(yaw_abs_deg="86", vertical_deg="112", width="480", height="240")], "incorrect flank rig")
    return {key: sha(root/key) for key in ("dimensions.csv", "balanced/rig.csv")}


def inputs(root):
    verify_calibration(root/"rig.csv")
    with (root/"wide/rig.csv").open() as stream:
        require(list(csv.DictReader(stream)) == [{"yaw_abs_deg": "92", "vertical_deg": "112"}],
                "unsupported flank optics")
    result = pair_inventory(root)
    for key in ("motion.csv", "bodies.csv", "wide/rig.csv"):
        result[key] = sha(root/key)
    frames = [f for scene in REVIEW for f in exposures(scene)]
    groups = [("solo/labels", ".png", [f for f in frames if f.view == "rear" and f.scene != 7])]
    sides = [f for f in frames if f.view in SIDES]
    layouts = ["wide"]
    if (root/"dimensions.csv").exists() or (root/"balanced").exists():
        result.update(scaled_inputs(root))
        layouts.append("balanced")
    for layout in layouts:
        groups.extend([(layout+"/rgb", ".jpg", sides), (layout+"/labels", ".png", sides)])
    for path, suffix, group in groups:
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
    plan["detector"] = sha(Path(__file__).resolve().parents[2]/"perception/vehicle_mask.py")
    save(out/"plan.json", plan)
    detector = VehicleDetector(weights, device, separate=True)
    results = {"standard": {}, "wide": {}}
    if "dimensions.csv" in plan["inputs"]:
        results["balanced"] = {}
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
                for rows in results.values():
                    rows[frame.key] = results["standard"][frame.key]
            elif "balanced" in results:
                rgb = BalancedSide(scene, f.tick, f.view).rgb(root/"balanced")
                boxes = detector.detect(rgb, balanced_side=True)
                results["balanced"][f.key] = dict(boxes=[asdict(b) for b in boxes])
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
