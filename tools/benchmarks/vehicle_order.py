"""Grader only. Compare measured forward positions and histories after replay."""
from collections import Counter, defaultdict
from itertools import combinations

from tools.benchmarks import fusion_study as study
from tools.benchmarks.continuity_study import image_actors
from tools.benchmarks.surround_budget import require

ORDER_MARGIN_M = 1.


def reversals(truth):
    """Only scheduled changes in longitudinal order count, even if never observed."""
    result = {}
    for a, b in combinations(sorted(truth[0]), 2):
        order = [(i, row[a]-row[b] > 0) for i, row in enumerate(truth)
                 if abs(row[a]-row[b]) >= ORDER_MARGIN_M]
        require(order, "indistinguishable physical order")
        changes = [j for (_, earlier), (j, later) in zip(order, order[1:]) if earlier != later]
        require(len(changes) <= 1, "multiple reversals per pair")
        if changes:
            result[a, b] = changes[0]
    return result


def assess(truth, observations, labels):
    """Require two consecutive joint decisions on each side of each reversal."""
    scores, details = Counter(), []
    for (a, b), after in reversals(truth).items():
        witnessed = [False, False]
        previous = None
        wrong = 0
        for index, (row, seen) in enumerate(zip(truth, observations, strict=True)):
            d = row[a]-row[b]
            if a not in seen or b not in seen or abs(d) < ORDER_MARGIN_M:
                previous = None
                continue
            estimate = seen[a]-seen[b]
            if abs(estimate) < ORDER_MARGIN_M:
                previous = None
                continue
            scores["ordered_decisions"] += 1
            phase = int(index >= after)
            if d*estimate < 0:
                wrong += 1
                previous = None
                continue
            if previous == phase:
                witnessed[phase] = True
            previous = phase
        stable = (len(labels.get(a, ())) == len(labels.get(b, ())) == 1 and labels[a] != labels[b])
        complete = all(witnessed) and stable and not wrong
        scores["reversals"] += 1
        scores["both_sides"] += int(all(witnessed))
        scores["wrong_order"] += wrong
        scores["retained_order"] += int(complete)
        details.append(dict(pair=(a, b), after_ms=100*after+study.DELAY, observed=witnessed,
                            stable=stable, complete=complete, wrong=wrong))
    return scores, details


def grade(scene, snaps, decisions, bodies, refs, joins, *, trio):
    """Use only observed camera + radar pairs for order. Grade every blocker ID."""
    truth, observations, labels = [], [], defaultdict(set)
    blocker_owners = defaultdict(set)
    for tick, snap, items in zip(study.TICKS_10HZ, snaps, decisions, strict=True):
        dt = study.DELAY/1000
        actual = {k: (p.x+dt*p.vx, p.y+dt*p.vy) for k, p in bodies[scene, tick].items()}
        truth.append({k: coords[0] for k, coords in actual.items()})
        tracks = {t.track_id: t for t in snap.radar.tracks if t.status == "observed"}
        radar = study.position_matches(actual, list(tracks.values()))
        for link in joins:
            if link["lost_ms"] <= snap.radar.now_ms <= link["linked_ms"] and link["blocker"] in tracks:
                blocker_owners[link["blocker"]].add(radar.get(link["blocker"]))
        positions = {}
        if trio:
            images = image_actors(snap, refs)
            for q in items:
                actor = images.get((q.image.view, q.image.local_id, q.image.capture_ns))
                if actor is None:
                    continue
                labels[actor].add(q.label)
                if radar.get(q.radar_id) == actor:
                    require(actor not in positions, "duplicate vehicle observation")
                    positions[actor] = tracks[q.radar_id].state[0]
        observations.append(positions)

    scores, details = assess(truth, observations, labels) if trio else (Counter(), [])
    for link in joins:
        owners = blocker_owners[link["blocker"]]
        # In the curved fixtures the fourth instance moves in front of the third.
        if scene not in (5, 6) or owners != {4}:
            scores["unverified_blocker"] += 1
        else:
            scores["verified_blocker"] += 1
    if trio:
        require(scores["reversals"] == {4: 3, 5: 2, 6: 2, 7: 0}[scene], "order denominator drift")
    return scores, details
