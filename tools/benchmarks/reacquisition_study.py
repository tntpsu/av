"""Matched flank optics, intermittent sensors and identity recovery on passing fixtures."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import hashlib
import json
from math import hypot
from pathlib import Path

import numpy as np

from perception.image_tracks import REAR_RIG, WIDE_RIG
from perception.pass_overlap import FlankSupport
from perception.reacquisition import History, contested_boxes
from perception.visual_continuity import Continuity
from tools.benchmarks import fusion_study as study
from tools.benchmarks.continuity_study import identity_score, image_actors, read
from tools.benchmarks.moving_camera import REVIEW, exposures, save, truth
from tools.benchmarks.reacquisition_images import SIDES, inputs
from tools.benchmarks.rear_camera_study import LargeRear
from tools.benchmarks.review_moving_vehicles import instances
from tools.benchmarks.surround_budget import require, sha

OPTICS = {"standard": REAR_RIG, "wide": WIDE_RIG}
FAULTS = ("noise", "shift", "loss", "blackout")


def characterize(root, bodies):
    for group in bodies.values():
        cars = list(group.values())
        require(all(hypot(a.x-b.x, a.y-b.y) > (hypot(a.length, a.width)+hypot(b.length, b.width))/2
                    for i, a in enumerate(cars) for b in cars[:i]), "intersecting body bounds")
    return visibility(root, bodies)


def visibility(root, bodies):
    """Check heading and independently measure the target's visible fraction."""
    angles = {}
    with (root/"motion.csv").open() as f:
        for row in csv.DictReader(f):
            key = int(row["episode"]), int(row["tick"])
            require(key in bodies and key not in angles, "motion key mismatch")
            angles[key] = float(row["yaw_deg"])
    require(set(angles) == set(bodies), "incomplete pose review")
    summary = {}
    for scene in REVIEW:
        yaw = np.unwrap(np.radians([angles[scene, t] for t in study.TICKS_10HZ]))
        turn = float(np.degrees(yaw[-1]-yaw[0]))
        require(abs(turn) < .1 if scene == 4 else abs(turn) > 5, "wrong road geometry")
        summary[scene] = {"turn_deg": turn}
        if scene == 7:
            continue
        fractions = {}
        for tick in range(4, study.TICKS, 6):
            f = LargeRear(scene, tick, "rear")
            solo = np.count_nonzero(truth(root/"solo", f) == 3)
            seen = np.count_nonzero(truth(root/"rear640", f) == 3)
            if solo:
                fractions[tick] = seen/solo
        low = [tick for tick, v in fractions.items() if v < .5]
        require(bool(low) == (scene in (5, 6)), "unexpected occlusion")
        summary[scene].update(minimum_visible=min(fractions.values()), obscured_ticks=low)
    return summary


def references(root, scene):
    normal = study.labels(root, scene)
    wide = dict(normal)
    for f in exposures(scene):
        if f.view in SIDES:
            wide[f.view, f.capture_ns] = instances(truth(root/"wide", f))
    return {"standard": normal, "wide": wide}


def losses(scene, draw):
    """Both flank cameras miss 400 ms. Move the outage relative to the pass."""
    start = 4500+400*(draw % 10)
    return {f.key for f in exposures(scene) if f.view in SIDES
            and start <= f.capture_ns/1e6 < start+400}


def coverage(scene, snaps, refs, bodies):
    counts = Counter()
    for t, snap in zip(study.TICKS_10HZ, snaps, strict=True):
        views = defaultdict(set)
        for (view, _, _), actor in image_actors(snap, refs).items():
            views[actor].add(view)
        for actor, b in bodies[scene, t].items():
            side = "ahead" if b.x > 0 else "behind"
            counts[side+"_total"] += 1
            counts[side+"_matched"] += bool(views[actor])
            if views[actor].intersection(SIDES):
                counts["rear_overlap"] += "rear" in views[actor]
                counts["front_overlap"] += "front" in views[actor]
    return counts


def evaluate(scene, snaps, refs, bodies, *, outage=None, linker=None, reports=None, gate_merged=False,
             flank=False):
    observer, history = Continuity(), History(linker=linker)
    extra = FlankSupport() if flank else None
    original, updated, events = [], [], []
    for snap in snaps:
        before = observer.step(snap, exclude=contested_boxes(snap) if gate_merged else ())
        after, joins = history.step(snap, before)
        if extra:
            after = extra.step(snap, after)
        original.append(before)
        updated.append(after)
        events.append(joins)
    if reports is not None:
        reports.extend(updated)
    if outage is not None:
        start, end = outage
        retired = set()
        for snap, items in zip(snaps, updated, strict=True):
            ids = {q.label for q in items}
            if snap.radar.now_ms < start:
                retired.update(ids)
            elif snap.radar.now_ms < end:
                require(not ids, "label during simultaneous loss")
            else:
                require(ids.isdisjoint(retired), "pre-outage history reused")
    # Resolve ownership only after all inference. Never expose actor keys to a tracker.
    counts = identity_score(scene, snaps, updated, bodies, refs)
    owners = defaultdict(set)
    for snap, items, joins in zip(snaps, original, events, strict=True):
        matches = image_actors(snap, refs)
        for item in items:
            key = item.image.view, item.image.local_id, item.image.capture_ns
            if key in matches:
                owners[item.label].add(matches[key])
        for j in joins:
            earlier, later = owners[j.before], owners[j.after]
            counts["joins"] += 1
            if len(earlier) != 1 or len(later) != 1:
                counts["unknown_join"] += 1
            elif earlier != later:
                counts["wrong_join"] += 1
            else:
                counts["correct_join"] += 1
                if earlier == {3} and scene in (5, 6):
                    counts["occluded_recovered"] = 1
    counts["occluded_targets"] = int(scene in (5, 6))
    return (identity_score(scene, snaps, original, bodies, refs), counts,
            [asdict(j) for group in events for j in group])


def run(root, paired, out, draws, first_draw=310):
    require(draws >= 1 and first_draw >= 1, "need positive radar draw indices")
    out.mkdir()
    hashes = read(paired/"hashes.json")
    base = Path(__file__).resolve().parents[2]
    sources = ["perception/"+name+".py" for name in (
        "image_tracks", "surround_radar", "surround_tracking", "surround_fusion",
        "visual_continuity", "reacquisition", "vehicle_mask")]
    sources += ["tools/benchmarks/"+name+".py" for name in (
        "continuity_study", "fusion_study", "reacquisition_images", "reacquisition_study",
        "moving_camera", "rear_camera_study", "review_moving_vehicles")]
    sources += ["tools/benchmarks/MovingCameraCLI.cs", "training/surround_sensor.py"]
    code = {n: sha(base/n) for n in sources}

    def verify():
        require(all(sha(paired/name) == hashes[name] for name in ("standard.json", "wide.json", "plan.json")),
                "changed camera boxes")
        require(inputs(root) == read(paired/"plan.json")["inputs"], "changed scene")
        require(all(sha(base/n) == v for n, v in code.items()), "source drift")

    verify()
    save(out/"plan.json", dict(code=code, paired=hashes, draws=draws, start_draw=first_draw))
    rows = {rig: read(paired/(rig+".json")) for rig in OPTICS}
    bodies = study.geometry(root/"bodies.csv")
    save(out/"geometry.json", characterize(root, bodies))
    summaries = defaultdict(lambda: defaultdict(Counter))
    refs = {s: references(root, s) for s in REVIEW}
    for draw in range(-1, draws):
        samples = {}
        for arm in (("ideal",) if draw == -1 else FAULTS):
            condition = "noise" if arm == "shift" else arm
            arm_rows = {}
            for scene in REVIEW:
                packets = study.scans(bodies, scene, condition, first_draw+draw)
                withheld = losses(scene, draw) if arm == "shift" else ()
                result = {"packets": hashlib.sha256(json.dumps(packets, sort_keys=True).encode()).hexdigest()}
                for rig, calibration in OPTICS.items():
                    snaps = study.replay(scene, rows[rig], packets, study.ARMS[condition][0],
                                         calibration=calibration, withheld=withheld)
                    labels = refs[scene][rig]
                    if draw == -1:
                        summaries[arm][rig+"_coverage"].update(coverage(scene, snaps, labels, bodies))
                    before, after, joins = evaluate(scene, snaps, labels, bodies)
                    require(before["opportunities"] == after["opportunities"] == {4: 1, 5: 3, 6: 3, 7: 0}[scene],
                            "pass denominator drift")
                    summaries[arm][rig].update(before)
                    summaries[arm][rig+"_history"].update(after)
                    result[rig] = dict(before=before, after=after, joins=joins)
                arm_rows[scene] = result
            samples[arm] = arm_rows
        save(out/f"draw-{draw}.json", samples)
        print(draw, {k: [c["handoffs"] for key, c in v.items() if "coverage" not in key]
                     for k, v in summaries.items()}, flush=True)
    verify()
    save(out/"summary.json", summaries)
    save(out/"hashes.json", {p.name: sha(p) for p in sorted(out.glob("*.json"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--first-draw", type=int, default=310)
    args = parser.parse_args()
    run(args.root, args.paired, args.out, args.draws, args.first_draw)
