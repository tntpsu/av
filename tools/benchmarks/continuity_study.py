"""Paired review of visual identity, independent of the unchanged position filter."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from perception.visual_continuity import Continuity
from tools.benchmarks import fusion_study as study
from tools.benchmarks.moving_camera import REVIEW, save
from tools.benchmarks.review_moving_vehicles import assignment
from tools.benchmarks.surround_budget import require, sha


def image_actors(snap, visible):
    result = {}
    for image in snap.images:
        observed = [t for t in image.tracks if t.status == "observed"]
        if observed:
            stamp = image.now_ns-observed[0].age_ns
            refs = visible[image.view, stamp]
            for actor, j in assignment(refs, [t.last_box for t in observed]).items():
                result[image.view, observed[j].local_id, stamp] = actor
    return result


def identity_score(scene, snapshots, decisions, bodies, visible):
    """Labels are opened only on the scoring side. Score all outputs and abstentions."""
    totals = Counter()
    ids = defaultdict(lambda: defaultdict(set))
    same_radar = defaultdict(lambda: defaultdict(set))
    baseline_last = {}
    owners = {}
    last = {}
    views = defaultdict(set)
    for (view, _), actors in visible.items():
        for actor in actors:
            views[actor].add(view)
    for tick, snap, items in zip(study.TICKS_10HZ, snapshots, decisions, strict=True):
        actual = {k: (b.x+b.vx*study.DELAY/1000, b.y+b.vy*study.DELAY/1000)
                  for k, b in bodies[scene, tick].items()}
        radar = study.position_matches(actual, [p for p in snap.radar.tracks if p.status == "observed"])
        for f in snap.fused:
            if f.track_id in radar:
                k = radar[f.track_id]
                if k in baseline_last:
                    totals["baseline_gaps"] += int(tick != baseline_last[k]+6)
                baseline_last[k] = tick
        labels = image_actors(snap, visible)
        totals["camera_matches"] += len(labels)
        totals["empty"] += len(items) if scene == 7 else 0
        require(len({q.label for q in items}) == len(items), "duplicate history")
        if not snap.images:
            require(not items, "missing camera evidence")
        for q in items:
            image = q.image
            actor = labels.get((image.view, image.local_id, image.capture_ns))
            totals["reports"] += 1
            totals[q.source] += 1
            if q.radar_id is None:
                require(q.source == "visual", "unsupported radar association")
                if not snap.radar.healthy:
                    totals["visual_during_outage"] += 1
            else:
                require(snap.radar.healthy and q.source != "visual", "false radar support")
            if actor is None or (q.radar_id is not None and q.radar_id not in radar):
                totals["unverified"] += 1
                continue
            if q.radar_id is not None and radar[q.radar_id] != actor:
                totals["wrong"] += 1
                continue
            totals["verified"] += 1
            totals["reassigned"] += int(owners.setdefault(q.label, actor) != actor)
            if actor in last:
                old, old_tick, old_radar = last[actor]
                totals["switches"] += int(old != q.label)
                totals["gaps"] += int(tick != old_tick+6)
                if old == q.label and q.radar_id is not None and old_radar != q.radar_id:
                    totals["reacquired"] += 1
            else:
                old_radar = None
            last[actor] = q.label, tick, q.radar_id if q.radar_id is not None else old_radar
            if q.radar_id is not None:
                # Same denominator and view requirements as the original study.
                # A camera-only report never earns handoff credit by itself.
                ids[actor][image.view].add(q.label)
                same_radar[actor][image.view].add(q.radar_id)
    for actor, seen in views.items():
        if "rear" in seen:
            for side in seen & {"left", "right"}:
                a, b = ids[actor]["rear"], ids[actor][side]
                totals["opportunities"] += 1
                totals["handoffs"] += int(len(a) == 1 and a == b)
                a, b = same_radar[actor]["rear"], same_radar[actor][side]
                totals["same_radar"] += int(len(a) == 1 and a == b)
    return totals


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(json.dumps(data, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def run(root, paired, frozen, out, extra):
    require(extra >= 0, "negative additional draws")
    out.mkdir()
    plan = read(frozen/"plan.json")
    checks = read(frozen/"hashes.json")
    base = Path(__file__).resolve().parents[2]
    def verify():
        study.verify_calibration(root/"rig.csv")
        require(sha(frozen/"plan.json") == checks["plan.json"]
                and sha(frozen/"summary.json") == checks["summary.json"]
                and sha(frozen/"additional_draws.json") == checks["additional_draws.json"]
                and all(sha(base/k) == v for k, v in plan["code"].items())
                and study.pair_inventory(root) == plan["inputs"]
                and sha(root/"bodies.csv") == plan["geometry"]
                and sha(paired/study.BOXES) == plan["cameras"], "baseline drift")
    verify()
    bodies = study.geometry(root/"bodies.csv")
    rows = read(paired/study.BOXES)
    expected = read(frozen/"summary.json")
    repeats = read(frozen/"additional_draws.json")
    sources = {name: sha(base/name) for name in (
        "perception/visual_continuity.py", "tools/benchmarks/continuity_study.py")}
    save(out/"plan.json", dict(source=sources, baseline=sha(frozen/"hashes.json"),
                               original_draws=plan["draws"], new_draws=extra))
    refs = {}
    results = {}
    for draw in [*range(plan["draws"]), *range(100, 100+extra)]:
        results[draw] = {}
        for arm, (mode, _) in study.ARMS.items():
            if arm == "ideal" and draw:
                continue
            old, new = Counter(), Counter()
            radar_hash = hashlib.sha256()
            for scene in REVIEW:
                packets = study.scans(bodies, scene, arm, draw)
                radar_hash.update(json.dumps(packets, sort_keys=True, allow_nan=False).encode())
                if draw == 0:
                    path = frozen/f"{arm}-{scene}-radar.json"
                    require(sha(path) == checks[path.name] and read(path) == packets, "packet drift")
                snapshots = study.replay(scene, rows, packets, mode)
                observer = Continuity()
                decisions = [observer.step(snap) for snap in snapshots]
                if draw == 0:
                    require(digest([asdict(s) for s in snapshots]) == checks[f"{arm}-{scene}-output.json"],
                            "position filter changed")
                    save(out/f"{arm}-{scene}.json", [[asdict(q) for q in seq] for seq in decisions])
                if scene not in refs:
                    refs[scene] = study.labels(root, scene)
                before = study.score(scene, snapshots, bodies, refs[scene])[0]
                after = identity_score(scene, snapshots, decisions, bodies, refs[scene])
                require(before["opportunities"] == after["opportunities"], "denominator drift")
                old.update(before)
                new.update(after)
            if draw < plan["draws"]:
                record = expected[arm] if draw == 0 else repeats[str(draw)][arm]
                require(old == record["counts"], "baseline score drift")
                if draw:
                    require(radar_hash.hexdigest() == record["radar_sha256"], "radar draw drift")
            results[draw][arm] = dict(baseline=old, observer=new, radar_sha256=radar_hash.hexdigest())
        print(draw, {k: v["observer"]["handoffs"] for k, v in results[draw].items()}, flush=True)
    verify()
    require(all(sha(base/k) == v for k, v in sources.items()), "study code changed")
    save(out/"results.json", results)
    save(out/"hashes.json", {p.name: sha(p) for p in sorted(out.glob("*.json"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "frozen", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--extra", type=int, default=0)
    args = parser.parse_args()
    run(args.root, args.paired, args.frozen, args.out, args.extra)
