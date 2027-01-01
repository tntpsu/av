"""Generate anonymous radar packets, replay with RGB boxes, then score from separate labels."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import hashlib
import json
from math import hypot
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from perception.image_tracks import Observation, REAR_RIG
from perception.surround_fusion import Fusion, HEIGHT, POSE, VERTICAL
from perception.surround_radar import CALIBRATION, OVERLAP, Packet, RIG
from perception.vehicle_mask import Box
from tools.benchmarks.moving_camera import REVIEW, TICKS, deliveries, save, truth
from tools.benchmarks.rear_camera_study import LargeRear, pair_inventory
from tools.benchmarks.review_moving_vehicles import assignment, instances
from tools.benchmarks.surround_budget import require, sha
from training.surround_sensor import Body, Effects, capture, wide_capture

# Align 10 Hz decisions just after the staggered camera arrivals. The same
# latency applies to every radar arm, including ideal measurements.
DELAY = 90
ARMS = {"ideal": ("clean", Effects(False, 0., 0., DELAY)),
        "noise": ("clean", Effects(delay_ms=DELAY)),
        "loss": ("compound", Effects(delay_ms=DELAY)),
        "blackout": ("compound", Effects(delay_ms=DELAY))}
BOXES = REAR_RIG+".json"
TICKS_10HZ = range(0, TICKS, 6)


def verify_calibration(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len(POSE) and {r["view"] for r in rows} == set(POSE), "missing camera")
    for r in rows:
        x, y, yaw = POSE[r["view"]]
        actual = [float(r[k]) for k in ("forward_m", "right_m", "height_m", "vertical_deg", "aspect")]
        require(np.allclose(actual, [x, y, HEIGHT, VERTICAL, 4/3], rtol=0., atol=.001)
                and abs((float(r["yaw_deg"])-yaw+180) % 360-180) < .001, "unsupported lab rig")


def geometry(path, *, actors=5):
    require(actors in (3, 5), "unsupported actor count")
    samples = defaultdict(dict)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            s, t, k = (int(row[n]) for n in ("episode", "tick", "instance"))
            require(s in REVIEW and s != 7 and t in TICKS_10HZ and 3 <= k < 3+actors
                    and k not in samples[s, t], "unexpected actor geometry")
            samples[s, t][k] = tuple(float(row[n]) for n in ("forward_m", "right_m", "length_m", "width_m"))
    result = {}
    for scene in REVIEW:
        for t in TICKS_10HZ:
            current = samples[scene, t]
            require(len(current) == (0 if scene == 7 else actors), "missing geometry")
            result[scene, t] = {}
            for k, (x, y, length, width) in current.items():
                old = samples[scene, max(0, t-6)][k]
                result[scene, t][k] = Body(x, y, (x-old[0])*10, (y-old[1])*10, length, width)
    return result


def scans(bodies, scene, arm, draw=0, *, extended=False):
    # First scan withheld until we have a past sample for relative velocity.
    render = wide_capture if extended else capture
    packets = []
    for tick in TICKS_10HZ:
        ms = tick//6*100
        offline = not tick or (arm == "blackout" and 4600 <= ms < 5600)
        packet = render(bodies[scene, tick].values(), ms, 81000+10*draw+scene, ARMS[arm][1],
                         healthy=() if offline else tuple(RIG))
        packets.append(packet.wire())
    return packets


def replay(scene, rows, packets, camera_arm, *, calibration=REAR_RIG, withheld=(), restart=False, extended=False):
    """No geometry, asset paths, masks or simulator IDs enter this replay."""
    sensor = OVERLAP if extended else CALIBRATION
    tracker = Fusion(calibration=calibration, restart=restart, radar_calibration=sensor)
    incoming = iter((now, f) for now, f, status in deliveries(scene, camera_arm)
                    if status == "received" and f.key not in withheld)
    pending = next(incoming, None)
    snapshots = []
    for tick, wire in zip(TICKS_10HZ, packets, strict=True):
        now = tick//6*100+DELAY
        packet = Packet.parse(wire, calibration=sensor)
        require(packet.receipt_ms == now and packet.capture_ms == now-DELAY, "scan clock drift")
        images = []
        while pending and pending[0] <= now*10**6:
            arrival, frame = pending
            images.append(Observation(frame.view, frame.capture_ns, frame.capture_ns+10**7, arrival,
                                      tuple(Box(**d) for d in rows[frame.key]["boxes"]), calibration))
            pending = next(incoming, None)
        snapshots.append(tracker.step(now, packet, images))
    return snapshots


def labels(root, scene):
    visible = {}
    for _, f, _ in deliveries(scene, "clean"):
        base = root
        if f.view == "rear":
            f = LargeRear(scene, f.tick, f.view)
            base = root/"rear640"
        visible[f.view, f.capture_ns] = instances(truth(base, f))
    return visible


def position_matches(actual, tracks):
    """Independent one-to-one 2 m scoring gate in ego coordinates, never used for association."""
    if not actual or not tracks:
        return {}
    d = np.array([[hypot(x-t.state[0], y-t.state[1]) for t in tracks] for x, y in actual.values()])
    r, c = linear_sum_assignment(np.where(d <= 2., d, 100.))
    return {tracks[j].track_id: list(actual)[i] for i, j in zip(r, c, strict=True) if d[i, j] <= 2.}


def score(scene, snapshots, bodies, visible):
    stats = Counter()
    errors = []
    linked = defaultdict(lambda: defaultdict(set))
    seen = defaultdict(set)
    for (view, _), refs in visible.items():
        for actor in refs:
            seen[actor].add(view)
    identities = {}
    owners = {}
    for tick, snap in zip(TICKS_10HZ, snapshots, strict=True):
        require(not snap.command_authority and snap.free_space == "unknown", "unexpected authority")
        # Constant relative velocity fixtures. Score both states at the same decision time.
        actual = {k: (b.x+b.vx*DELAY/1000, b.y+b.vy*DELAY/1000)
                  for k, b in bodies[scene, tick].items()}
        priors = {t.track_id: t for t in snap.radar.tracks if t.status == "observed"}
        radar_ids = position_matches(actual, list(priors.values()))
        fused_ids = position_matches(actual, snap.fused)
        camera_ids = {}
        for image in snap.images:
            tracks = [t for t in image.tracks if t.status == "observed"]
            if tracks:
                stamp = image.now_ns-tracks[0].age_ns
                pairs = assignment(visible[image.view, stamp], [t.last_box for t in tracks])
                for actor, index in pairs.items():
                    camera_ids[image.view, tracks[index].local_id, stamp] = actor
        stats["ambiguous_candidates"] += snap.ambiguous
        stats["pending"] += snap.pending
        stats["radar_matched"] += len(radar_ids)
        stats["radar_unmatched"] += len(priors)-len(radar_ids)
        stats["camera_matched"] += len(camera_ids)
        stats["fused"] += len(snap.fused)
        stats["empty"] += len(snap.fused) if scene == 7 else 0
        if not snap.radar.healthy or not snap.images:
            require(not snap.fused, "unsupported fusion during loss")
        for f in snap.fused:
            actor = radar_ids.get(f.track_id)
            require(f.track_id in priors and f.bearing in f.support, "missing measurement")
            stats["links"] += len(f.support)
            for link in f.support:
                ref = camera_ids.get((link.view, link.local_id, link.capture_ns))
                if actor is None or ref is None:
                    stats["unverified"] += 1
                elif ref != actor:
                    stats["wrong"] += 1
                else:
                    stats["verified"] += 1
                    linked[actor][link.view].add(f.track_id)
            if actor is None:
                continue
            stats["position_lost"] += int(fused_ids.get(f.track_id) != actor)
            stats["switches"] += int(identities.get(actor, f.track_id) != f.track_id)
            stats["reassigned"] += int(owners.get(f.track_id, actor) != actor)
            identities[actor], owners[f.track_id] = f.track_id, actor
            y = actual[actor][1]
            errors.append([abs(priors[f.track_id].state[1]-y), abs(f.state[1]-y)])
    # Count each actual rear/flank crossing once. A single shared ID must
    # cover every verified link in both views. No credit for reacquisition.
    details = []
    for actor, views in sorted(seen.items()):
        for side in sorted(views & {"left", "right"}):
            if "rear" not in views:
                continue
            a, b = linked[actor]["rear"], linked[actor][side]
            stats["opportunities"] += 1
            stats["handoffs"] += int(len(a) == 1 and a == b)
            details.append(dict(actor=actor, side=side, rear_ids=sorted(a), side_ids=sorted(b)))
    return stats, errors, details


def repeat_noise(rows, bodies, references, draws):
    """Change only radar randomness. Pair each draw across the three fault arms."""
    results = {}
    for draw in range(1, draws):
        results[draw] = {}
        for arm in ("noise", "loss", "blackout"):
            totals, errors = Counter(), []
            digest = hashlib.sha256()
            for scene in REVIEW:
                packets = scans(bodies, scene, arm, draw)
                digest.update(json.dumps(packets, sort_keys=True, allow_nan=False).encode())
                snapshots = replay(scene, rows, packets, ARMS[arm][0])
                counts, e, _ = score(scene, snapshots, bodies, references[scene])
                totals.update(counts)
                errors.extend(e)
            results[draw][arm] = dict(counts=totals, radar_sha256=digest.hexdigest(),
                                      paired_samples=len(errors),
                                      lateral_m_p95=np.percentile(errors, 95, axis=0).tolist()
                                      if errors else None)
    return results


def run(root, paired, out, draws=1):
    require(type(draws) is int and draws >= 1, "expected at least one draw")
    out.mkdir()
    verify_calibration(root/"rig.csv")
    plan = json.loads((paired/"plan.json").read_bytes())
    hashes = json.loads((paired/"hashes.json").read_bytes())
    require(all(hashes[k] == sha(paired/k) for k in (BOXES, "plan.json"))
            and plan["inputs"] == pair_inventory(root), "inconsistent render or camera files")
    body_hash = sha(root/"bodies.csv")
    base = Path(__file__).resolve().parents[2]
    code = {name: sha(base/name) for name in (
        "tools/benchmarks/fusion_study.py", "tools/benchmarks/moving_camera.py",
        "tools/benchmarks/review_moving_vehicles.py", "tools/benchmarks/rear_camera_study.py",
        "perception/image_tracks.py", "perception/surround_fusion.py", "perception/surround_radar.py",
        "perception/surround_tracking.py", "training/surround_sensor.py", "perception/vehicle_mask.py")}
    save(out/"plan.json", dict(cameras=hashes[BOXES], model=plan["model"], geometry=body_hash,
                               inputs=plan["inputs"], code=code, delay_ms=DELAY, draws=draws))
    rows = json.loads((paired/BOXES).read_bytes())
    bodies = geometry(root/"bodies.csv")
    summary, references = {}, {}
    for arm, (camera_arm, _) in ARMS.items():
        totals, errors, details = Counter(), [], {}
        for scene in REVIEW:
            path = out/f"{arm}-{scene}-radar.json"
            save(path, scans(bodies, scene, arm))
            snapshots = replay(scene, rows, json.loads(path.read_bytes()), camera_arm)
            # Freeze inference before opening any instance labels for this episode.
            path = out/f"{arm}-{scene}-output.json"
            with path.open("x") as stream:
                json.dump([asdict(s) for s in snapshots], stream, allow_nan=False, separators=(",", ":"))
            if scene not in references:
                references[scene] = labels(root, scene)
            counts, e, info = score(scene, snapshots, bodies, references[scene])
            totals.update(counts)
            errors.extend(e)
            details[scene] = dict(counts=counts, transitions=info)
        summary[arm] = dict(counts=totals, episodes=details, paired_samples=len(errors),
                            lateral_m_p50_p95_p99=np.percentile(errors, [50, 95, 99], axis=0).tolist()
                            if errors else None)
        print(arm, dict(totals), flush=True)
    if draws > 1:
        save(out/"additional_draws.json", repeat_noise(rows, bodies, references, draws))
    require(all(sha(base/k) == h for k, h in code.items()), "source drift")
    require(sha(root/"bodies.csv") == body_hash and sha(paired/BOXES) == hashes[BOXES]
            and plan["inputs"] == pair_inventory(root), "input drift")
    save(out/"summary.json", summary)
    save(out/"hashes.json", {p.name: sha(p) for p in sorted(out.glob("*.json"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "paired", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--draws", type=int, default=1, help="number of paired radar draws including the main run")
    args = parser.parse_args()
    run(args.root, args.paired, args.out, args.draws)
