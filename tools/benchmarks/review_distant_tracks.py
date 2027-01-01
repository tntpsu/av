"""Audit precomputed distance comparisons by signed road station. No detector or tracker calls."""
import argparse
from collections import Counter
import json
from pathlib import Path

from perception.vehicle_mask import Box
from tools.benchmarks.distant_vehicle_study import FAR_M, station_labels
from tools.benchmarks.moving_camera import ARMS, REVIEW, deliveries, exposures, inventory, save, truth
from tools.benchmarks.review_moving_vehicles import assignment, instances
from tools.benchmarks.surround_budget import require, sha


def accumulate(counts, labels, distances, snapshot, raw):
    boxes = [Box(**b) for b in raw] if snapshot["available"] else []
    active = [Box(**t["last_box"]) for t in snapshot["tracks"] if t["status"] == "observed"]
    require(snapshot["available"] or not active, "unsupported confirmation")
    detections = assignment(labels, boxes)
    tracks = assignment(labels, active)
    for actor in labels:
        delta = distances[actor][0]
        if abs(delta) < FAR_M:
            continue
        for group in ("total", "ahead" if delta > 0 else "behind"):
            counts[group+"_visible"] += 1
            counts[group+"_confirmed"] += int(actor in tracks)
            counts[group+"_raw"] += int(actor in detections)
            counts[group+"_unavailable"] += int(not snapshot["available"])


def review(root, run):
    hashes = json.loads((run/"hashes.json").read_text())

    def read(name):
        require(sha(run/name) == hashes[name], "comparison artifact changed")
        return json.loads((run/name).read_text())

    plan = read("plan.json")
    require(plan["kind"] == "distance" and plan["far_m"] == FAR_M
            and inventory(root, REVIEW) == plan["inputs"]["images"]
            and sha(root/"stations.csv") == plan["inputs"]["stations"]
            and sha(root/"map.sha256") == plan["inputs"]["road"], "wrong distance evidence")
    stations = station_labels(root/"stations.csv")
    labels = {f.key: instances(truth(root, f)) for s in REVIEW for f in exposures(s)}
    totals = read("summary.json")
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for name, folder in (("baseline", "baseline"), ("candidate", "detector")):
            frames = read(f"{arm}-{name}.json")
            detections = read(f"{folder}/detections.json")
            counts = Counter()
            for scene in REVIEW:
                for _, f, status in deliveries(scene, arm):
                    shot = frames[f.key]
                    require(shot["available"] == (status == "received"), "unmatched fault arm")
                    accumulate(counts, labels[f.key], stations.get((scene, f.tick), {}), shot,
                               detections[f.key]["boxes"])
            original = totals[arm][name]["far"]
            require(counts["total_confirmed"] == original["matched"]
                    and counts["total_visible"] == original["visible"]
                    and counts["total_unavailable"] == original["unavailable"], "range totals differ")
            result[arm][name] = counts
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, review(args.root, args.run))
