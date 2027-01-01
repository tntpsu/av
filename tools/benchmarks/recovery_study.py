"""Full-size traffic, paired side camera layouts and synchronized sensor loss."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
from math import cos, radians, sin
from pathlib import Path

from perception.image_tracks import BALANCED_RIG
from perception.surround_radar import Packet
from tools.benchmarks import fusion_study as study
from tools.benchmarks.continuity_study import digest, image_actors, read
from tools.benchmarks.moving_camera import REVIEW, deliveries, save, truth
from tools.benchmarks.reacquisition_images import BalancedSide, SIDES, inputs
from tools.benchmarks.reacquisition_study import OPTICS, coverage, evaluate, references, visibility
from tools.benchmarks.review_moving_vehicles import instances
from tools.benchmarks.surround_budget import require, sha
from training.surround_sensor import Body

LAYOUTS = dict(OPTICS, balanced=BALANCED_RIG)
DURATIONS = (1000, 1500, 2000, 3000)
MS = 10**6


def disjoint(first, second):
    """Separating-axis test for two oriented footprints, including the ego car."""
    def axes(degrees):
        c, s = cos(radians(degrees)), sin(radians(degrees))
        return (c, s), (-s, c)

    def radius(body, angle, x, y):
        a, b = axes(angle)
        return (body.length*abs(x*a[0]+y*a[1])+body.width*abs(x*b[0]+y*b[1]))/2

    a, u = first
    b, v = second
    return any(abs(x*(a.x-b.x)+y*(a.y-b.y)) > radius(a, u, x, y)+radius(b, v, x, y)
               for x, y in axes(u)+axes(v))


def check_sizes(root, bodies):
    angles = {}
    with (root/"bodies.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = tuple(int(row[k]) for k in ("episode", "tick", "instance"))
            angles[key] = float(row["yaw_deg"])
    ego = Body(0., 0., 0.)
    for (scene, tick), group in bodies.items():
        cars = [(ego, 0.)]
        for actor, body in group.items():
            angle = angles[scene, tick, actor]
            require(abs(body.length-ego.length) < .001 and abs(body.width-ego.width) < .001
                    and -180 <= angle <= 180, "body dimensions or yaw")
            cars.append((body, angle))
        require(all(disjoint(a, b) for a, b in combinations(cars, 2)), "intersecting vehicles")


def blackout(scene, packets, start, end):
    """Lose all sensors on the same decisions, including staggered image deliveries."""
    require(type(start) is type(end) is int and 0 < start < end <= 11000
            and start % 100 == end % 100 == 0, "invalid outage")
    withheld = {f.key for ns, f, _ in deliveries(scene, "clean")
                if start*MS <= f.capture_ns < end*MS
                or (start-100+study.DELAY)*MS < ns <= (end-100+study.DELAY)*MS}
    result = list(packets)
    for stamp in range(start, end, 100):
        calibration = packets[stamp//100]["calibration"]
        result[stamp//100] = Packet(stamp, stamp+study.DELAY, (), (), calibration).wire()
    return result, withheld


def verified(snap, bodies, refs, stats):
    """Only fresh, supported range and bearing for the same independently scored car."""
    actual = {k: (b.x+b.vx*study.DELAY/1000, b.y+b.vy*study.DELAY/1000) for k, b in bodies.items()}
    radar = study.position_matches(actual, [t for t in snap.radar.tracks if t.status == "observed"])
    fused = study.position_matches(actual, snap.fused)
    images = image_actors(snap, refs)
    result = set()
    for f in snap.fused:
        actor = radar.get(f.track_id)
        matches = [images.get((link.view, link.local_id, link.capture_ns)) for link in f.support]
        require(matches and f.bearing in f.support and snap.radar.healthy, "unsupported report")
        stats["reports"] += 1
        if actor is None or None in matches:
            stats["unverified"] += 1
        elif any(k != actor for k in matches):
            stats["wrong"] += 1
        elif fused.get(f.track_id) != actor:
            stats["position_lost"] += 1
        else:
            result.add(actor)
    return result


def grade(scene, snaps, bodies, refs, start, end):
    """Fixed physical actors, including occlusions and cars outside radar coverage."""
    counts = Counter()
    times = {k: None for k in bodies[scene, 0]}
    before, retired = set(), set()
    for tick, snap in zip(study.TICKS_10HZ, snaps, strict=True):
        stamp = tick//6*100
        require(not snap.command_authority and snap.free_space == "unknown", "authority leak")
        if stamp < start:
            retired.update(t.track_id for t in snap.radar.tracks)
        elif stamp >= end:
            require(not any(t.track_id in retired for t in snap.radar.tracks), "expired radar ID")
            require(all(im.now_ns-t.age_ns >= end*MS for im in snap.images for t in im.tracks),
                    "stale image after recovery")
        if start <= stamp < end:
            require(not (snap.images or snap.radar.healthy or snap.fused)
                    and all(p.status != "observed" for p in snap.radar.tracks), "leak into blackout")
            counts["blind_decisions"] += 1
        elif start-300 <= stamp < start:
            before.update(verified(snap, bodies[scene, tick], refs, Counter()))
        elif end <= stamp < end+1000:
            for actor in verified(snap, bodies[scene, tick], refs, counts):
                if times[actor] is None:
                    times[actor] = snap.radar.now_ms-end
    for actor, ms in times.items():
        for prefix in (("", "recent_") if actor in before else ("",)):
            counts[prefix+"targets"] += 1
            for limit in (200, 300, 500, 1000):
                counts[prefix+str(limit)] += int(ms is not None and ms <= limit)
    return counts, times


def compare(scene, rows, bodies, refs, packets, start, end):
    dropped, withheld = blackout(scene, packets, start, end)
    results = {}
    for enabled in (False, True):
        snaps = study.replay(scene, rows, dropped, "clean", calibration=BALANCED_RIG,
                             withheld=withheld, restart=enabled)
        counts, times = grade(scene, snaps, bodies, refs, start, end)
        if not enabled:
            control = snaps
            baseline = times
        else:
            for original, changed in zip(control, snaps, strict=True):
                require(original.radar == changed.radar and original.images == changed.images,
                        "changed sensor observations")
                if not end+100 <= changed.radar.now_ms < end+500:
                    require(original == changed, "unexpected non-restart change")
                else:
                    require(all(f in changed.fused for f in original.fused), "displaced existing bearing")
            for actor, ms in times.items():
                diff = (ms or 1001)-(baseline[actor] or 1001)
                counts["earlier"] += int(diff < 0)
                counts["later"] += int(diff > 0)
        _, ids, joins = evaluate(scene, snaps, refs, bodies, outage=(start, end))
        results["restart" if enabled else "control"] = dict(counts=counts, times=times, ids=ids, joins=joins)
    return results


def run(root, paired, out, draws=10, first_draw=610):
    require(draws > 0 and first_draw > 0, "need positive draws")
    out.mkdir()
    base = Path(__file__).resolve().parents[2]
    names = ["perception/"+n+".py" for n in ("image_tracks", "surround_radar", "surround_tracking",
             "surround_fusion", "visual_continuity", "reacquisition", "vehicle_mask")]
    names += ["tools/benchmarks/"+n+".py" for n in ("moving_camera", "fusion_study", "continuity_study",
              "reacquisition_images", "reacquisition_study", "recovery_study", "rear_camera_study",
              "review_moving_vehicles", "surround_budget")]
    names += ["tools/benchmarks/MovingCameraCLI.cs", "training/surround_sensor.py"]
    code = {n: sha(base/n) for n in names}
    hashes = read(paired/"hashes.json")

    def verify():
        for name in ["plan.json"]+[rig+".json" for rig in LAYOUTS]:
            require(sha(paired/name) == hashes[name], "changed boxes or plan")
        plan = read(paired/"plan.json")
        require("dimensions.csv" in plan["inputs"] and inputs(root) == plan["inputs"], "changed scene")
        require(plan["detector"] == code["perception/vehicle_mask.py"]
                and plan["source"] == code["tools/benchmarks/reacquisition_images.py"], "detector drift")
        require(all(sha(base/n) == h for n, h in code.items()), "source drift")

    verify()
    save(out/"plan.json", dict(code=code, inputs=hashes, draws=draws, first_draw=first_draw,
                                durations=DURATIONS, model=read(paired/"plan.json")["model"]))
    bodies = study.geometry(root/"bodies.csv")
    check_sizes(root, bodies)
    save(out/"geometry.json", visibility(root, bodies))
    rows = {key: read(paired/(key+".json")) for key in LAYOUTS}
    labels = {s: references(root, s) for s in REVIEW}
    totals = defaultdict(Counter)
    for scene, refs in labels.items():
        refs["balanced"] = dict(refs["standard"])
        for _, f, _ in deliveries(scene, "clean"):
            if f.view in SIDES:
                flank = BalancedSide(scene, f.tick, f.view)
                refs["balanced"][f.view, f.capture_ns] = instances(truth(root/"balanced", flank))
    for i in range(draws):
        start = 3200+400*(i % 10)
        draw = first_draw+i
        trial = {}
        for scene, refs in labels.items():
            packets = study.scans(bodies, scene, "noise", draw)
            details = dict(start_ms=start, packet_sha256=digest(packets))
            for layout, calibration in LAYOUTS.items():
                snaps = study.replay(scene, rows[layout], packets, "clean", calibration=calibration)
                if not i:
                    totals[layout+"_coverage"].update(coverage(scene, snaps, refs[layout], bodies))
                _, scores, joins = evaluate(scene, snaps, refs[layout], bodies)
                require(scores["opportunities"] == {4: 1, 5: 3, 6: 3, 7: 0}[scene], "pass denominator drift")
                details[layout] = dict(scores=scores, joins=joins)
                totals[layout].update(scores)
            for length in DURATIONS:
                result = compare(scene, rows["balanced"], bodies, refs["balanced"], packets, start, start+length)
                details[str(length)] = result
                for key, data in result.items():
                    totals[f"{length}_{key}"].update(data["counts"])
                    totals[f"{length}_{key}_identity"].update(data["ids"])
            trial[scene] = details
        save(out/f"draw-{draw}.json", trial)
        print(draw, "finished", flush=True)
    verify()
    save(out/"summary.json", totals)
    save(out/"hashes.json", {p.name: sha(p) for p in sorted(out.glob("*.json"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "paired", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--first-draw", type=int, default=610)
    run(**vars(parser.parse_args()))
