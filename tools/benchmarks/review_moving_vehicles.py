"""Offline camera-only replay followed by a separate visible-box evaluator."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from perception.image_tracks import ImageTracker, Observation, RIG, SHAPE
from perception.vehicle_mask import Box
from tools.benchmarks.moving_camera import ARMS, REVIEW, deliveries, exposures, inventory, save, truth
from tools.benchmarks.surround_budget import require, sha


def track(scene, rows, arm, *, stable_motion=False, calibration=RIG):
    """Independent per-view clocks. Never consult labels or filenames inside the estimator."""
    trackers = {view: ImageTracker(view, stable_motion=stable_motion, calibration=calibration) for view in SHAPE}
    accepted = {f.key: now for now, f, state in deliveries(scene, arm) if state == "received"}
    result = {}
    for f in exposures(scene):
        now = f.capture_ns+20_000_000
        packet = None
        if f.key in accepted:
            require(accepted[f.key] == now, "unexpected nominal arrival")
            packet = Observation(f.view, f.capture_ns, f.capture_ns+10_000_000, now,
                                 tuple(Box(**d) for d in rows[f.key]["boxes"]), calibration)
        result[f.key] = trackers[f.view].step(now, packet)
    return result


def instances(label):
    boxes = {}
    for key in range(3, 8):
        x, y, w, h = cv2.boundingRect((label == key).astype(np.uint8))
        if w and h:
            boxes[key] = Box(x, y, x+w, y+h, 1.)
    return boxes


def iou(a, b):
    w = max(0, min(a.x1, b.x1)-max(a.x0, b.x0))
    h = max(0, min(a.y1, b.y1)-max(a.y0, b.y0))
    return w*h/(a.size[0]*a.size[1]+b.size[0]*b.size[1]-w*h)


def assignment(labels, boxes):
    """Maximize valid matches first, then IoU. Each detection and label counts once."""
    if not boxes or not labels:
        return {}
    scores = np.array([[iou(a, b) for b in boxes] for a in labels.values()])
    valid = scores >= .5
    r, c = linear_sum_assignment(np.where(valid, scores+len(labels), 0.), maximize=True)
    ids = list(labels)
    return {ids[i]: int(j) for i, j in zip(r, c, strict=True) if valid[i, j]}


def add_boxes(totals, prefix, labels, boxes):
    pairs = assignment(labels, boxes)
    totals[prefix+"_tp"] += len(pairs)
    totals[prefix+"_fp"] += len(boxes)-len(pairs)
    totals[prefix+"_fn"] += len(labels)-len(pairs)
    return pairs


def evaluate(root, rows, snapshots, *, references=None):
    scores = defaultdict(Counter)
    for scene in REVIEW:
        prior = {}
        prior_ids = {}
        previous = {}
        for f in exposures(scene):
            labels = instances(truth(root, f)) if references is None else references[f.key]
            require(scene != 7 or not labels, "unexpected empty-road labels")
            snap = snapshots[f.key]
            stats = scores[f.view]
            stats["frames"] += 1
            stats["visible"] += len(labels)
            stats["unavailable"] += int(not snap.available)
            if not snap.available:
                stats["visible_during_loss"] += len(labels)
            stats["ambiguous"] += snap.ambiguous_boxes
            stats["coasting"] += sum(t.status == "coasting" for t in snap.tracks)
            require(snap.free_space == "unknown" and not snap.command_authority, "authority leak")
            boxes = [Box(**d) for d in rows[f.key]["boxes"]] if snap.available else []
            add_boxes(stats, "det", labels, boxes)
            active = [t for t in snap.tracks if t.status == "observed"]
            require(snap.available or not active, "prediction reported as a fresh observation")
            pairs = add_boxes(stats, "confirmed", labels, [t.last_box for t in active])
            tiny = {key for key, box in labels.items() if max(box.size) < 10}
            stats["small_visible"] += len(tiny)
            stats["small_confirmed_fn"] += len(tiny - pairs.keys())
            if scene == 7:
                stats["empty_road_fp"] += len(boxes)
                stats["empty_road_confirmed_fp"] += len(active)
            current = set()
            for actor, j in pairs.items():
                key = f.view, actor
                local = f.view, active[j].local_id
                current.add(key)
                if key in prior:
                    stats["id_changes"] += int(prior[key] != local)
                    stats["fragmentations"] += int(key not in previous[f.view])
                if local in prior_ids:
                    stats["reassigned_ids"] += int(prior_ids[local] != key)
                prior[key] = local
                prior_ids[local] = key
            previous[f.view] = current
    scores["total"] = Counter()
    for view in SHAPE:
        scores["total"].update(scores[view])
    for values in scores.values():
        for method in ("det", "confirmed"):
            tp = values[method+"_tp"]
            values[method+"_precision"] = tp/max(1, tp+values[method+"_fp"])
            values[method+"_recall"] = tp/max(1, values["visible"])
    return scores


def review(root, run, out):
    out.mkdir()
    receipt = json.loads((run/"finished.json").read_text())
    require(sha(run/"detections.json") == receipt["detections"]
            and sha(run/"vehicle.pt") == receipt["weights"], "incorrect detector result")
    rows = json.loads((run/"detections.json").read_text())
    require(set(rows) == {f.key for s in REVIEW for f in exposures(s)}, "missing or extra observations")
    summary = dict(source=receipt["detections"], weights=receipt["weights"], arms={}, ms={})
    for view in SHAPE:
        ms = [rows[f.key]["ms"] for s in REVIEW for f in exposures(s) if f.view == view]
        summary["ms"][view] = np.percentile(ms, [50, 95, 99, 100]).tolist()
    # Serialise complete track histories before there is any join to labels.
    snapshots = {}
    for arm in ARMS:
        snapshots[arm] = {k:v for s in REVIEW for k, v in track(s, rows, arm).items()}
        save(out/(arm+".json"), {k:asdict(v) for k, v in snapshots[arm].items()})
    plan = json.loads((run/"plan.json").read_text())
    if "frozen" in plan:
        require(plan["frozen"] == receipt["weights"] and plan["training"] == [],
                "transfer weights changed or new training occurred")
    require((inventory(root, REVIEW) if "frozen" in plan else inventory(root)) == plan["dataset"],
            "dataset changed")
    for arm, streams in snapshots.items():
        summary["arms"][arm] = evaluate(root, rows, streams)
        print(arm, summary["arms"][arm]["total"], flush=True)
    save(out/"summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("render", type=Path)
    parser.add_argument("detector", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    review(args.render, args.detector, args.out)
