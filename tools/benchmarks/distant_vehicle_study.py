"""Paired offline RGB comparison. Join visibility and station labels only after tracking."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
import itertools
import json
from math import dist, isfinite
from pathlib import Path

import cv2
import numpy as np
import torch

from tools.benchmarks.moving_camera import ARMS, REVIEW, TRAIN, exposures, inventory, save, truth
from tools.benchmarks.moving_vehicles import infer
from tools.benchmarks.review_moving_vehicles import assignment, evaluate, instances, track
from tools.benchmarks.surround_budget import require, sha

VARIANTS = ("baseline", "detector", "candidate")
FAR_M = 40.


def station_labels(path):
    """Check the independent label stream, including hidden actors, at each render tick."""
    expected = {(s, f.tick) for s in REVIEW if s != 7 for f in exposures(s)}
    result = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = int(row["episode"]), int(row["tick"])
            actor = int(row["instance"])
            ds, lateral = float(row["delta_s_m"]), float(row["lateral_m"])
            values = result.setdefault(key, {})
            require(actor not in values and all(map(isfinite, (ds, lateral))), "bad actor label")
            values[actor] = (ds, lateral)
    require(set(result) == expected, "missing or extra label times")
    for actors in result.values():
        require(set(actors) == set(range(3, 8)), "missing or extra actors")
        for (s1, x1), (s2, x2) in itertools.combinations([*actors.values(), (0., 0.)], 2):
            require(abs(x1-x2) >= 2 or abs(s1-s2) >= 5, "overlapping scripted bodies")
    return result


def project(track_estimate, dt):
    return tuple(c+dt*v for c, v in zip(track_estimate.last_box.center,
                                         track_estimate.velocity_px_s, strict=True))


def diagnostics(references, snapshots, stations):
    # One-step prediction errors apply to observed tracks and the immediately
    # following scheduled image. They are never counted as detections.
    errors = {}
    counts = Counter()
    for scene in REVIEW:
        prior = {}
        for f in exposures(scene):
            labels = references[f.key]
            snap = snapshots[f.key]
            current = [t for t in snap.tracks if t.status == "observed"]
            pairs = assignment(labels, [t.last_box for t in current])
            require(snap.available or not current, "unsupported observation")
            if stations is not None:
                for actor in labels:
                    delta = stations[scene, f.tick][actor][0]
                    if abs(delta) >= FAR_M:
                        counts["visible"] += 1
                        counts["matched"] += int(actor in pairs)
                        counts["unavailable"] += int(not snap.available)
            if f.view in prior:
                stamp, tracks = prior[f.view]
                for actor, t in tracks.items():
                    if actor in labels and max(t.last_box.size) < 10:
                        dt = (f.capture_ns-stamp)/1e9
                        errors[f.key, actor] = dist(project(t, dt), labels[actor].center)
            prior[f.view] = f.capture_ns, {actor: current[j] for actor, j in pairs.items()}
    return dict(counts), errors


def paired_errors(before, after):
    keys = sorted(before.keys() & after.keys())
    result = dict(samples=len(keys), before_only=len(before)-len(keys), after_only=len(after)-len(keys))
    for name, values in (("before", before), ("after", after)):
        if keys:
            data = [values[k] for k in keys]
            result[name] = dict(mean_px=float(np.mean(data)), p95_px=float(np.percentile(data, 95)))
    return result


def compare(root, rows, out, *, ranged):
    # Replay before reading the label directories. No estimator accepts an actor key.
    streams = {}
    for arm in ARMS:
        for variant in VARIANTS:
            data = rows["baseline" if variant == "baseline" else "detector"]
            snaps = {k: v for s in REVIEW for k, v in
                     track(s, data, arm, stable_motion=variant == "candidate").items()}
            streams[arm, variant] = snaps
            save(out/f"{arm}-{variant}.json", {k: asdict(v) for k, v in snaps.items()})
    references = {f.key: instances(truth(root, f)) for s in REVIEW for f in exposures(s)}
    stations = station_labels(root/"stations.csv") if ranged else None
    result = {}
    for arm in ARMS:
        predictions = {}
        result[arm] = {}
        for variant in VARIANTS:
            data = rows["baseline" if variant == "baseline" else "detector"]
            snapshots = streams[arm, variant]
            scores = evaluate(root, data, snapshots, references=references)
            far, predictions[variant] = diagnostics(references, snapshots, stations)
            result[arm][variant] = dict(scores=scores, far=far)
        result[arm]["motion"] = paired_errors(predictions["detector"], predictions["candidate"])
    return result


def run(root, baseline, candidate, out, device, kind):
    out.mkdir()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    scenes = (*TRAIN, *REVIEW) if kind == "development" else REVIEW
    ranged = kind == "distance"

    def inputs():
        return dict(images=inventory(root, scenes), baseline=sha(baseline), candidate=sha(candidate),
                    stations=sha(root/"stations.csv") if ranged else None,
                    road=sha(root/"map.sha256") if ranged else None)

    plan = inputs()
    save(out/"plan.json", dict(inputs=plan, device=device, kind=kind, code=sha(Path(__file__)),
                               torch=str(torch.__version__), far_m=FAR_M))
    rows = {}
    for name, weights in (("baseline", baseline), ("detector", candidate)):
        folder = out/name
        folder.mkdir()
        infer(root, folder, device, weights, separate=name == "detector")
        rows[name] = json.loads((folder/"detections.json").read_text())
    results = compare(root, rows, out, ranged=ranged)
    require(inputs() == plan, "comparison input drift")
    save(out/"summary.json", results)
    save(out/"hashes.json", {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*.json"))})
    for arm, group in results.items():
        print(arm, group["candidate"]["scores"]["total"], group["candidate"]["far"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--kind", choices=("development", "transfer", "distance"), required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    run(args.root, args.baseline, args.candidate, args.out, args.device, args.kind)
