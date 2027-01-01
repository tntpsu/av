"""Compare history labels on identical full-size vehicle observations from two roads."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from perception.image_tracks import BALANCED_RIG
from perception.pass_history import PassReacquisition
from tools.benchmarks import curve_overlap, fusion_study as study, vehicle_order
from tools.benchmarks.continuity_study import digest, read
from tools.benchmarks.moving_camera import REVIEW, exposures, save, truth
from tools.benchmarks.reacquisition_images import BalancedSide, SIDES, inputs
from tools.benchmarks.reacquisition_study import evaluate, losses, visibility
from tools.benchmarks.recovery_study import blackout, check_sizes
from tools.benchmarks.review_moving_vehicles import instances
from tools.benchmarks.surround_budget import require, sha


def paired_scores(scene, snapshots, refs, bodies, outage=None, *, review="history"):
    result = {}
    trio = review == "trio"
    expected = {4: 2 if trio else 1, 5: 3, 6: 3, 7: 0}[scene]
    old = None if review == "history" else PassReacquisition()
    revised = PassReacquisition(track_blocker=review != "history")
    for key, linker in (("baseline", old), ("paired", revised)):
        reports = []
        _, scores, joins = evaluate(scene, snapshots, refs, bodies, outage=outage,
                                    linker=linker, reports=reports, gate_merged=review != "history")
        require(scores["opportunities"] == expected, "pass denominator drift")
        result[key] = dict(scores=scores, joins=joins)
        if review != "history":
            more, details = vehicle_order.grade(scene, snapshots, reports, bodies, refs, joins, trio=trio)
            scores.update(more)
            result[key]["order"] = details
    for metric in ("reports", "gaps", "same_radar", "camera_matches", "visual", "fused", "full", "direct"):
        require(result["baseline"]["scores"][metric] == result["paired"]["scores"][metric],
                "a history association changed sensor support")
    return result


def run(root, paired, out, draws=10, first_draw=710, review="history", overlap_weights=None):
    require(review in ("history", "blocker", "trio"), "unknown comparison")
    require(draws > 0 and first_draw > 0, "positive draws required")
    require(overlap_weights is None or review != "history", "overlap requires full-size passing fixtures")
    out.mkdir()
    base = Path(__file__).resolve().parents[2]
    files = ["perception/"+n+".py" for n in ("pass_history", "pass_overlap", "rear_separation",
             "blocker_evidence", "reacquisition", "visual_continuity",
             "surround_fusion", "image_tracks", "surround_radar", "surround_tracking", "vehicle_mask")]
    files += ["tools/benchmarks/"+n+".py" for n in ("pass_history_study", "curve_overlap", "vehicle_order", "recovery_study",
              "reacquisition_study", "reacquisition_images", "continuity_study", "fusion_study",
              "moving_camera", "rear_camera_study", "review_moving_vehicles", "surround_budget")]
    files.append("training/surround_sensor.py")
    code = {n: sha(base/n) for n in files}
    # Retain the renderer that actually produced this input, including the
    # original scaled fixtures when scoring them alongside the new layouts.
    renderer = root.parent/"MovingCameraCLI.cs"
    producer = sha(renderer)
    plan = read(paired/"plan.json")
    hashes = read(paired/"hashes.json")

    def verify():
        if overlap_weights:
            require(sha(overlap_weights) == plan["model"], "rear model mismatch")
        require(sha(renderer) == producer and read(root.parent/"exit.json") == {"editor": 0, "monitor": 0},
                "unverified renderer or incomplete render")
        require(all(sha(paired/n) == hashes[n] for n in ("plan.json", "balanced.json")), "image drift")
        require("balanced/rig.csv" in plan["inputs"] and inputs(root) == plan["inputs"], "scene drift")
        require(plan["source"] == code["tools/benchmarks/reacquisition_images.py"]
                and plan["detector"] == code["perception/vehicle_mask.py"], "changed detector")
        require(all(sha(base/n) == h for n, h in code.items()), "review code changed")

    verify()
    save(out/"plan.json", dict(code=code, review=review, overlap=bool(overlap_weights),
                               renderer=producer, model=plan["model"], inputs=hashes,
                               draws=draws, first_draw=first_draw, map=(root/"map.sha256").read_text().strip()))
    rows = read(paired/"balanced.json")
    if overlap_weights:
        revised = curve_overlap.refine(root, rows, overlap_weights, out)
    bodies = study.geometry(root/"bodies.csv", actors=3 if review == "trio" else 5)
    check_sizes(root, bodies)
    save(out/"geometry.json", visibility(root, bodies))
    refs = {s: study.labels(root, s) for s in REVIEW}
    for scene in REVIEW:
        for f in exposures(scene):
            if f.view in SIDES:
                flank = BalancedSide(scene, f.tick, f.view)
                refs[scene][f.view, f.capture_ns] = instances(truth(root/"balanced", flank))

    totals = defaultdict(Counter)
    for i in range(-1, draws):
        draw = first_draw+i
        trial = {}
        for arm in (("ideal",) if i == -1 else ("noise", "shift", "blind")):
            trial[arm] = {}
            for scene in REVIEW:
                packets = study.scans(bodies, scene, "ideal" if i == -1 else "noise", draw)
                withheld = losses(scene, i) if arm == "shift" else ()
                outage = None
                if arm == "blind":
                    outage = (3200, 5200)
                    packets, withheld = blackout(scene, packets, *outage)
                if overlap_weights:
                    result = curve_overlap.compare(scene, rows, revised, packets, refs[scene], bodies, outage,
                                                   withheld, draw, i == -1, review == "trio")
                else:
                    snaps = study.replay(scene, rows, packets, "clean", calibration=BALANCED_RIG,
                                         withheld=withheld, restart=True)
                    result = paired_scores(scene, snaps, refs[scene], bodies, outage, review=review)
                for key, data in result.items():
                    totals[arm+"_"+key].update(data["scores"])
                result.update(packet_sha256=digest(packets), lost=sorted(withheld))
                trial[arm][scene] = result
        save(out/("ideal.json" if i == -1 else f"draw-{draw}.json"), trial)
        print(draw, "complete", flush=True)
    verify()
    save(out/"summary.json", totals)
    save(out/"hashes.json", {p.name: sha(p) for p in sorted(out.glob("*.json"))})
    for key, counts in totals.items():
        require(not any(counts[k] for k in ("wrong", "wrong_join", "unknown_join", "unverified",
                                             "reassigned", "empty", "wrong_order", "unverified_blocker")), "review identity errors in "+key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "paired", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--overlap-weights", type=Path, help="Enable paired camera and radar coverage study")
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--first-draw", type=int, default=710)
    parser.add_argument("--review", choices=("history", "blocker", "trio"), default="history")
    run(**vars(parser.parse_args()))
