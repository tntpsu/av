"""Compare the original observer, RGB and flank support, then wider simulated radar."""
from dataclasses import asdict

import torch

from perception.image_tracks import BALANCED_RIG
from perception.pass_history import PassReacquisition
from perception.rear_separation import candidate, separate
from perception.vehicle_mask import Box, VehicleDetector
from tools.benchmarks import fusion_study as study, vehicle_order
from tools.benchmarks.continuity_study import digest, image_actors
from tools.benchmarks.moving_camera import REVIEW, exposures, save
from tools.benchmarks.reacquisition_study import evaluate
from tools.benchmarks.rear_camera_study import LargeRear
from tools.benchmarks.recovery_study import blackout
from tools.benchmarks.surround_budget import require


def refine(root, rows, model, out):
    """Keep the original images and detector outputs intact. Record every replacement."""
    torch.set_num_threads(2)
    detector = VehicleDetector(model, "cpu", separate=True)
    changes = {}
    for scene in REVIEW:
        for f in exposures(scene):
            if f.view != "rear":
                continue
            boxes = [Box(**d) for d in rows[f.key]["boxes"]]
            if any(candidate(b) for b in boxes):
                rgb = LargeRear(scene, f.tick, f.view).rgb(root/"rear640")
                updated = separate(detector, rgb, boxes)
                if updated != boxes:
                    changes[f.key] = dict(boxes=[asdict(p) for p in updated])
    save(out/"changes.json", changes)
    return {**rows, **changes}


def support(snaps, reports, refs):
    """Index supported samples by vehicle only after the observer has finished."""
    joint = set()
    for i, (snap, report) in enumerate(zip(snaps, reports, strict=True)):
        require(not snap.command_authority and snap.free_space == "unknown", "authority drift")
        fresh = {t.track_id for t in snap.radar.tracks if t.status == "observed"}
        images = image_actors(snap, refs)
        for q in report:
            if q.radar_id is None:
                continue
            require(q.radar_id in fresh, "missing radar measurement")
            actor = images.get((q.image.view, q.image.local_id, q.image.capture_ns))
            if actor is not None:
                require((i, actor) not in joint, "duplicate report")
                joint.add((i, actor))
    return joint


def compare(scene, rows, revised, packets, refs, bodies, outage, withheld, draw, ideal, trio):
    wide = study.scans(bodies, scene, "ideal" if ideal else "noise", draw, extended=True)
    if outage:
        wide, missing = blackout(scene, wide, *outage)
        require(missing == withheld, "blackout mismatch")
    for before, after in zip(packets, wide, strict=True):
        require(all(before[k] == after[k] for k in ("capture_ms", "receipt_ms", "healthy"))
                and all(d in after["returns"] for d in before["returns"]), "shared radar observations changed")
    result = {}
    for name, images, scans in (("baseline", rows, packets), ("vision", revised, packets),
                                 ("wide", revised, wide)):
        snaps = study.replay(scene, images, scans, "clean", calibration=BALANCED_RIG,
                             withheld=withheld, restart=True, extended=name == "wide")
        reports = []
        _, scores, joins = evaluate(scene, snaps, refs, bodies, outage=outage,
                                    linker=PassReacquisition(track_blocker=True), reports=reports,
                                    gate_merged=True, flank=name != "baseline")
        require(scores["opportunities"] == {4: 2 if trio else 1, 5: 3, 6: 3, 7: 0}[scene],
                "pass denominator drift")
        more, details = vehicle_order.grade(scene, snaps, reports, bodies, refs, joins, trio=trio)
        scores.update(more)
        joint = support(snaps, reports, refs)
        if name == "baseline":
            reference = joint
        scores["joint"] = len(joint)
        scores["added"] = len(joint-reference)
        scores["lost"] = len(reference-joint)
        scores["consecutive"] = sum((i-1, k) in joint for i, k in joint)
        scores["joint_slots"] = sum(len(bodies[scene, t]) for t in study.TICKS_10HZ)
        result[name] = dict(scores=scores, joins=joins, order=details, scan_hash=digest(scans))
    return result
