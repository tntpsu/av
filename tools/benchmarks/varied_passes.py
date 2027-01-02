"""Offline stress tests on Unity trajectories with synthetic visual and radar measurements."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
from itertools import combinations, product
from pathlib import Path

import cv2

from perception.image_tracks import BALANCED_RIG
from tools.benchmarks import fusion_study as study
from tools.benchmarks.continuity_study import digest, read
from tools.benchmarks.identity_review import compare, summarize
from tools.benchmarks.moving_camera import exposures, save
from tools.benchmarks.recovery_study import check_sizes, disjoint
from tools.benchmarks.review_moving_vehicles import instances
from tools.benchmarks.surround_budget import require, sha
from training.pass_variants import (CHANGES, ONSET, RAMP, SIZES, pose_at, replacement_path,
                                    synthetic_image, trajectory)
from training.surround_sensor import Body


def fixture(original, headings, scene, sizes, profile, *, raw_front=False):
    if profile == "replacement":
        require(sizes == "standard", "replacement requires identical sedans")
        bodies, headings = replacement_path(original, headings, scene)
    else:
        bodies = trajectory(original, headings, scene, sizes, profile)
    rows, refs, blocked = {}, {}, []
    frames = defaultdict(list)
    for f in exposures(scene):
        frames[f.tick].append(f)
    minimum = 1.
    for tick in range(720):
        poses = pose_at(bodies, headings, scene, tick)
        vehicles = [(Body(0., 0., 0.), 0.), *poses.values()]
        require(all(disjoint(a, b) for a, b in combinations(vehicles, 2)), "intersecting vehicles")
        for f in frames[tick]:
            rows[f.key], raster, visible = synthetic_image(f.view, poses, sizes, raw_front=raw_front)
            refs[f.view, f.capture_ns] = instances(raster)
            if visible is not None:
                minimum = min(minimum, visible)
                if visible < .5 and ONSET <= tick/60 < ONSET+RAMP:
                    blocked.append(tick)
    require(blocked, "no measured occlusion in the speed-change interval")
    detail = dict(minimum_visible=minimum, obscured_during_ramp=blocked, images=digest(rows),
                  rejected=sum(r["rejected"] for r in rows.values()),
                  path=digest([[asdict(p) for p in group.values()] for group in bodies.values()]))
    return bodies, rows, refs, detail


def run(root, paired, reference, out, first_draw=1410, draws=3, raw_front=False, slowing=False, challenge=False):
    require(first_draw > 0 and draws > 0, "positive sample range required")
    hashes = read(reference/"hashes.json")
    require(sha(reference/"plan.json") == hashes["plan.json"], "reference plan changed")
    plan = read(reference/"plan.json")
    require(sha(paired/"plan.json") == plan["inputs"]["plan.json"], "image plan changed")
    require(plan["review"] == "trio" and plan["overlap"], "expected three-car overlap study")
    pins = {key: sha(root/key) for key in ("bodies.csv", "motion.csv", "dimensions.csv", "map.sha256")}
    recorded = read(paired/"plan.json")["inputs"]
    require(all(recorded[key] == value for key, value in pins.items()), "trajectory drift")
    require(sha(root.parent/"MovingCameraCLI.cs") == plan["renderer"]
            and (root/"map.sha256").read_text().strip() == plan["map"], "wrong road or renderer")
    require(read(root.parent/"exit.json") == {"editor": 0, "monitor": 0}, "incomplete render")
    base = Path(__file__).resolve().parents[2]
    files = [*plan["code"], "training/pass_variants.py", "tools/benchmarks/identity_review.py",
             "tools/benchmarks/varied_passes.py"]
    code = {n: sha(base/n) for n in files}
    require(all(code[n] == v for n, v in plan["code"].items() if n != "perception/pass_history.py"),
            "replay dependency changed")
    cv2.setNumThreads(1)
    original = study.geometry(root/"bodies.csv", actors=3)
    check_sizes(root, original)
    with (root/"bodies.csv").open() as stream:
        headings = {(int(r["episode"]), int(r["tick"]), int(r["instance"])): float(r["yaw_deg"])
                    for r in csv.DictReader(stream)}
    cases = list(product((5, 6), SIZES, CHANGES))
    if challenge:
        require(slowing and not raw_front, "use the guarded slowing observer for the challenge")
        cases = [c for c in cases if c[2] == "fall_back"]+[(s, "standard", "replacement") for s in (5, 6)]
    out.mkdir()
    save(out/"plan.json", dict(reference=hashes["plan.json"], paired=plan["inputs"]["plan.json"],
                               source="synthetic silhouettes on prior Unity paths", code=code, inputs=pins,
                               renderer=plan["renderer"], first_draw=first_draw, draws=draws,
                               sizes={k: [asdict(p) for p in v] for k, v in SIZES.items()},
                               onset=ONSET, ramp=RAMP, changes=CHANGES, raw_front=raw_front,
                               slowing=slowing, cases=cases))
    totals = defaultdict(Counter)
    for scene, sizes, profile in cases:
        bodies, rows, refs, meta = fixture(original, headings, scene, sizes, profile, raw_front=raw_front)
        trials = {}
        for draw in range(first_draw, first_draw+draws):
            packets = study.scans(bodies, scene, "noise", draw, extended=True)
            snaps = study.replay(scene, rows, packets, "clean", calibration=BALANCED_RIG,
                                 restart=True, extended=True)
            negative = profile == "replacement"
            result = compare(scene, snaps, refs, bodies, slowing=slowing, trio=not negative, replacement=negative)
            for key, data in result.items():
                totals[profile+"_"+key].update(data["scores"])
            result["radar"] = digest(packets)
            trials[draw] = result
        save(out/f"{scene}-{sizes}-{profile}.json", dict(geometry=meta, trials=trials))
        print(scene, sizes, profile, len(meta["obscured_during_ramp"]), flush=True)
    require(all(sha(root/k) == h for k, h in pins.items()) and all(sha(base/k) == h for k, h in code.items()),
            "input or code drift")
    summarize(out, totals)
    if challenge:
        require(totals["replacement_slowing"]["distinct_replacements"] == 2*draws,
                "replacement unseen or transferred")
        require(totals["fall_back_slowing"]["occluded_recovered"] >
                totals["fall_back_continuity"]["occluded_recovered"], "no recovery improvement")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "paired", "reference", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--first-draw", type=int, default=1410)
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--raw-front", action="store_true", help="Reproduce the merged-roof diagnostic")
    parser.add_argument("--slowing", action="store_true", help="Compare against the previous continuity observer")
    parser.add_argument("--challenge", action="store_true", help="Slowing and sedan replacement controls only")
    run(**vars(parser.parse_args()))
