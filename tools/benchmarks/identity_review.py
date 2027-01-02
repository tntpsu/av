"""Compare two identity histories on the same anonymous camera and radar observations."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from perception.image_tracks import BALANCED_RIG
from perception.pass_history import PassReacquisition
from perception.visual_continuity import PERIOD_MS
from tools.benchmarks import fusion_study as study, vehicle_order
from tools.benchmarks.continuity_study import digest, image_actors, read
from tools.benchmarks.moving_camera import REVIEW, exposures, save, truth
from tools.benchmarks.reacquisition_images import BalancedSide, SIDES, inputs
from tools.benchmarks.reacquisition_study import evaluate, losses
from tools.benchmarks.recovery_study import blackout, check_sizes
from tools.benchmarks.review_moving_vehicles import instances
from tools.benchmarks.surround_budget import require, sha

ERRORS = ("wrong", "unknown_join", "wrong_join", "unverified", "reassigned", "empty",
          "wrong_order", "unverified_blocker")


def interruptions(snaps, reports, refs):
    """Grade only a verified return after at least one missing decision.

    Omit leading and trailing absences. Expose actor IDs to the grader only.
    The duration excludes both supported endpoint decisions.
    """
    last, gaps = {}, []
    for snap, items in zip(snaps, reports, strict=True):
        owners = image_actors(snap, refs)
        now = snap.radar.now_ms
        for item in items:
            image = item.image
            actor = owners[image.view, image.local_id, image.capture_ns]
            if actor in last:
                stamp, label = last[actor]
                missing = now-stamp-PERIOD_MS
                if missing > 0:
                    gaps.append(dict(actor=actor, return_ms=now, missing_ms=missing,
                                     retained=label == item.label))
            last[actor] = now, item.label
    return gaps


def replacement_score(snaps, reports, refs):
    """Demand actual joint observations of the old and replacement vehicles.

    Only call after every emitted identity has passed the ownership checks.
    A missed car gets no credit, even if there was no incorrect transfer.
    """
    prior, later = set(), set()
    before, after = set(), set()
    for snap, items in zip(snaps, reports, strict=True):
        owners = image_actors(snap, refs)
        now = snap.radar.now_ms
        for q in items:
            if q.radar_id is None:
                continue
            im = q.image
            actor = owners[im.view, im.local_id, im.capture_ns]
            if actor == 3 and now < 3300:
                prior.add(q.label)
                before.add(now)
            if actor == 5 and now >= 6300:
                later.add(q.label)
                after.add(now)
    seen = all(any(t-PERIOD_MS in group for t in group) for group in (before, after))
    return int(seen and prior.isdisjoint(later))


def compare(scene, snaps, refs, bodies, outage=None, *, trio=True, slowing=False, replacement=False):
    """Observe once per arm. Labels may change, measurements must remain identical."""
    result, previous = {}, None
    names = ("continuity", "slowing") if slowing else ("previous", "continuity")
    for enabled, name in enumerate(names):
        reports = []
        _, scores, joins = evaluate(scene, snaps, refs, bodies, outage=outage,
                                    linker=PassReacquisition(track_blocker=True, continuity=slowing or bool(enabled),
                                                             slowing=slowing and bool(enabled)),
                                    reports=reports, gate_merged=True, flank=True)
        more, detail = vehicle_order.grade(scene, snaps, reports, bodies, refs, joins, trio=trio)
        scores.update(more)
        signature = [[(q.image, q.radar_id, q.source) for q in row] for row in reports]
        require(previous is None or previous == signature, "sensor support changed")
        previous = signature
        gaps = None
        if not any(scores[k] for k in ERRORS):
            gaps = interruptions(snaps, reports, refs)
            require(len(gaps) == scores["gaps"], "gap denominator mismatch")
        if replacement:
            scores["replacement_trials"] = 1
            scores["distinct_replacements"] = replacement_score(snaps, reports, refs) if gaps is not None else 0
        result[name] = dict(scores=scores, joins=joins, order=detail, interruptions=gaps)
    result[names[0]]["support"] = result[names[1]]["support"] = digest(
        [[(asdict(link), key, source) for link, key, source in row] for row in previous])
    return result


def summarize(out, totals):
    save(out/"summary.json", totals)
    save(out/"hashes.json", {p.name: sha(p) for p in sorted(out.glob("*.json"))})
    for name, scores in totals.items():
        require(not any(scores[k] for k in ERRORS), "identity error in "+name)


def references(root, scene):
    refs = study.labels(root, scene)
    for f in exposures(scene):
        if f.view in SIDES:
            image = BalancedSide(scene, f.tick, f.view)
            refs[f.view, f.capture_ns] = instances(truth(root/"balanced", image))
    return refs


def run(root, paired, reference, out, first_draw=None, draws=10):
    prior = read(reference/"plan.json")
    require(prior["overlap"] and prior["review"] in ("trio", "blocker"), "expected overlap evidence")
    require(draws > 0 and (first_draw is None or first_draw > 0), "invalid sample range")
    if first_draw is None:
        require(draws == prior["draws"], "matched replay needs the entire reference set")
    start = prior["first_draw"] if first_draw is None else first_draw
    trio = prior["review"] == "trio"
    base = Path(__file__).resolve().parents[2]
    files = [*prior["code"], "tools/benchmarks/identity_review.py"]
    code = {n: sha(base/n) for n in files}
    hashes = read(reference/"hashes.json")

    def verify():
        require(all(sha(reference/n) == v for n, v in hashes.items()), "reference evidence changed")
        require(all(sha(paired/n) == v for n, v in prior["inputs"].items()), "detector evidence changed")
        require(inputs(root) == read(paired/"plan.json")["inputs"]
                and sha(root.parent/"MovingCameraCLI.cs") == prior["renderer"]
                and (root/"map.sha256").read_text().strip() == prior["map"], "layout drift")
        require(all(sha(base/n) == v for n, v in code.items()), "source drift")
        require(all(code[n] == v for n, v in prior["code"].items() if n != "perception/pass_history.py"),
                "replay dependency changed")

    verify()
    out.mkdir()
    save(out/"plan.json", dict(code=code, reference=sha(reference/"hashes.json"), first_draw=start,
                               draws=draws, matched=first_draw is None))
    rows = read(paired/"balanced.json")
    rows.update(read(reference/"changes.json"))
    bodies = study.geometry(root/"bodies.csv", actors=3 if trio else 5)
    check_sizes(root, bodies)
    refs = {s: references(root, s) for s in REVIEW}
    totals = defaultdict(Counter)
    for draw in range(start, start+draws):
        sample = {}
        original = read(reference/f"draw-{draw}.json") if first_draw is None else None
        for arm in ("noise", "shift", "blind"):
            sample[arm] = {}
            for scene in REVIEW:
                packets = study.scans(bodies, scene, "noise", draw, extended=True)
                held = losses(scene, draw-start) if arm == "shift" else ()
                outage = None
                if arm == "blind":
                    outage = (3200, 5200)
                    packets, held = blackout(scene, packets, *outage)
                snaps = study.replay(scene, rows, packets, "clean", calibration=BALANCED_RIG,
                                     withheld=held, extended=True, restart=True)
                result = compare(scene, snaps, refs[scene], bodies, outage, trio=trio)
                if original:
                    ref = original[arm][str(scene)]
                    require(ref["wide"]["scan_hash"] == digest(packets) and sorted(held) == ref["lost"],
                            "input mismatch")
                    before = result["previous"]
                    require(all(ref["wide"]["scores"].get(k, 0) == v for k, v in before["scores"].items())
                            and ref["wide"]["joins"] == before["joins"]
                            and digest(ref["wide"]["order"]) == digest(before["order"]), "reference mismatch")
                for key, data in result.items():
                    totals[arm+"_"+key].update(data["scores"])
                result.update(packets=digest(packets), lost=sorted(held))
                sample[arm][scene] = result
        save(out/f"draw-{draw}.json", sample)
        print(draw, "verified", flush=True)
    verify()
    summarize(out, totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "paired", "reference", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--first-draw", type=int)
    parser.add_argument("--draws", type=int, default=10)
    run(**vars(parser.parse_args()))
