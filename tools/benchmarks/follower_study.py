"""Graded offline replays of fresh Unity deceleration and lookalike replacement footage."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import cv2

from perception.image_tracks import BALANCED_RIG
from tools.benchmarks import fusion_study as study
from tools.benchmarks.continuity_study import digest, read
from tools.benchmarks.curve_overlap import refine
from tools.benchmarks.identity_review import compare, references, summarize
from tools.benchmarks.moving_camera import REVIEW, save
from tools.benchmarks.reacquisition_images import inputs
from tools.benchmarks.reacquisition_study import losses, visibility
from tools.benchmarks.recovery_study import blackout, check_sizes
from tools.benchmarks.surround_budget import HERE, TRACK, require, sha


def verify_motion(root, replacement):
    """Independently check stations, relative braking and physical order on both bends."""
    stations = {}
    with (root/"stations.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = tuple(int(row[k]) for k in ("episode", "tick", "instance"))
            require(key not in stations, "duplicate actor pose")
            stations[key] = (float(row["delta_s_m"]), float(row["lateral_m"]))
    for scene in (5, 6):
        def at(actor, tick):
            return stations[scene, tick, actor]

        def rate(actor, tick):
            return at(actor, tick+60)[0]-at(actor, tick)[0]

        for actor in (3, 4, 5):
            require(all((scene, t, actor) in stations for t in study.TICKS_10HZ), "missing car")
            require(all(abs(at(actor, t)[0]-at(actor, t-6)[0]) < 1.2 and
                        abs(at(actor, t)[1]-at(actor, t-6)[1]) < .2
                        for t in range(6, 720, 6)), "discontinuous trajectory")
        require(abs(rate(4, 60)-rate(4, 540)) < .01, "blocker speed changed")
        require(abs(at(3, 180)[1]) > 3.5, "no original follower")
        if replacement:
            require(abs(at(3, 420)[1]) < .01 and at(3, 714)[0] < -5
                    and abs(at(5, 420)[1]-at(3, 180)[1]) < .01
                    and at(5, 180)[0] < at(3, 180)[0] and at(5, 600)[0] > at(3, 600)[0],
                    "missing replacement")
        else:
            require(abs(at(3, 420)[1]-at(3, 180)[1]) < .01, "follower left the lane")
        target = 5 if replacement else 3
        require(abs(rate(target, 60)-rate(target, 540)-1.65) < .01, "missing slowdown")


def run(root, paired, weights, out, first_draw=1710, draws=5):
    require(draws > 0 and first_draw > 0, "positive sample range required")
    cv2.setNumThreads(1)
    base = HERE.parents[1]
    mode = (root/"follower-case.txt").read_text()
    require(mode in ("slowing-exit", "slowing-highway", "replacement-exit", "replacement-highway"),
            "unrecognized capture")
    replacement = mode.startswith("replacement-")
    road = base/"tracks/highway_3lane.yml" if mode.endswith("-highway") else TRACK
    command = read(root.parent/"invocation.json")
    require(command[command.index("-motionCases")+1] == mode
            and Path(command[command.index("-budgetOutput")+1]).resolve() == root.resolve()
            and read(root.parent/"exit.json") == {"editor": 0, "monitor": 0}
            and (root/"finished.txt").read_text() == "edit-mode-only", "wrong or incomplete render")
    hashes = read(paired/"hashes.json")
    plan = read(paired/"plan.json")
    sources = [*sorted((base/"perception").glob("*.py")), *sorted(HERE.glob("*.py")),
               base/"training/surround_sensor.py", HERE/"MovingCameraCLI.cs"]
    code = {str(p.relative_to(base)): sha(p) for p in sources}

    def verify():
        require(all(sha(base/k) == v for k, v in code.items()), "source drift")
        require(sha(root.parent/"MovingCameraCLI.cs") == sha(HERE/"MovingCameraCLI.cs")
                and (root/"map.sha256").read_text().strip() == sha(road), "renderer or map drift")
        require(all(sha(paired/k) == hashes[k] for k in ("plan.json", "balanced.json"))
                and inputs(root) == plan["inputs"] and plan["model"] == sha(weights)
                and plan["source"] == sha(HERE/"reacquisition_images.py")
                and plan["detector"] == sha(base/"perception/vehicle_mask.py"), "RGB evidence drift")

    verify()
    verify_motion(root, replacement)
    bodies = study.geometry(root/"bodies.csv", actors=3)
    check_sizes(root, bodies)
    geometry = visibility(root, bodies)
    for scene in (5, 6):
        require(any(198 <= t < 288 for t in geometry[scene]["obscured_ticks"]),
                "follower visible through the entire maneuver")
    out.mkdir()
    save(out/"plan.json", dict(mode=mode, code=code, images=hashes, first_draw=first_draw, draws=draws,
                               geometry=geometry, map=sha(road), model=sha(weights)))
    rows = refine(root, read(paired/"balanced.json"), weights, out)
    refs = {s: references(root, s) for s in REVIEW}
    totals = defaultdict(Counter)
    for draw in range(first_draw, first_draw+draws):
        sample = {}
        for arm in ("noise", "shift", "blind"):
            sample[arm] = {}
            for scene in REVIEW:
                packets = study.scans(bodies, scene, "noise", draw, extended=True)
                held = losses(scene, draw-first_draw) if arm == "shift" else ()
                outage = None
                if arm == "blind":
                    outage = (3200, 5200)
                    packets, held = blackout(scene, packets, *outage)
                snaps = study.replay(scene, rows, packets, "clean", calibration=BALANCED_RIG,
                                     withheld=held, extended=True, restart=True)
                negative = replacement and scene in (5, 6)
                result = compare(scene, snaps, refs[scene], bodies, outage, trio=not negative,
                                 slowing=True, replacement=negative)
                for name, data in result.items():
                    totals[arm+"_"+name].update(data["scores"])
                sample[arm][scene] = dict(result, radar=digest(packets), withheld=sorted(held))
        save(out/f"draw-{draw}.json", sample)
    verify()
    summarize(out, totals)
    if replacement:
        for arm in ("noise", "shift"):
            scores = totals[arm+"_slowing"]
            require(scores["distinct_replacements"] == scores["replacement_trials"] == 2*draws,
                    "unobserved or transferred replacement identity")
    else:
        require(totals["noise_slowing"]["occluded_recovered"] >
                totals["noise_continuity"]["occluded_recovered"], "no recovery improvement")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "paired", "weights", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--first-draw", type=int, default=1710)
    parser.add_argument("--draws", type=int, default=5)
    run(**vars(parser.parse_args()))
