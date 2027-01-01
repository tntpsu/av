"""Offline side-view corroboration. No location updates, extrapolated reports or control."""
from collections import Counter
from math import cos, sin

from perception.blocker_evidence import HALF_LENGTH_M, HALF_WIDTH_M
from perception.image_tracks import BALANCED_RIG, MAX_AGE_NS, dimensions
from perception.reacquisition import contested_boxes
from perception.surround_fusion import HEIGHT, Link, optics
from perception.visual_continuity import Identity, MS, PERIOD_MS, _overlap


def _projects(scan, image, box, track):
    """At exposure time, compare both visible edges with the projected sedan footprint."""
    ox, oy, yaw, f = optics(image)
    dt = (scan.now_ms*MS-image.now_ns+box.age_ns)/1e9
    x, y, vx, vy = track.state
    x, y = x-ox-vx*dt, y-oy-vy*dt
    c, s = cos(yaw), sin(yaw)
    width, height = dimensions(image)
    b = box.last_box
    if not b.y0 or b.size[0] < 40 or b.size[1] < 20:
        return False
    depth = c*x+s*y
    if depth <= .5 or not b.x0 <= width/2+f*(c*y-s*x)/depth < b.x1:
        return False
    edges, feet = [], []
    for dx in (x-HALF_LENGTH_M, x+HALF_LENGTH_M):
        for dy in (y-HALF_WIDTH_M, y+HALF_WIDTH_M):
            z = c*dx+s*dy
            if z <= .5:
                return False
            edges.append(width/2+f*(c*dy-s*dx)/z)
            feet.append(height/2+f*HEIGHT/z)
    left, right = max(0., min(edges)), min(width, max(edges))
    # Compare the clipped projection, never treat the clipped box's center as
    # a measured bearing. Require the visible width and tire line to agree.
    common = min(right, b.x1)-max(left, b.x0)
    union = max(right, b.x1)-min(left, b.x0)
    return common >= .75*union and abs(min(height, max(feet))-b.y1) <= .30*b.size[1]


def _matches(snapshot):
    scan = snapshot.radar
    if (scan.ambiguous_returns or scan.capture_ms is None
            or not 0 <= scan.now_ms-scan.capture_ms <= PERIOD_MS):
        return
    excluded = contested_boxes(snapshot)
    for im in snapshot.images:
        if (im.view not in ("left", "right") or not im.available or im.ambiguous_boxes
                or getattr(im, "calibration", None) != BALANCED_RIG or im.view not in scan.healthy):
            continue
        boxes = [t for t in im.tracks if t.status in ("observed", "tentative")]
        pairs = [(p, t) for p in scan.tracks for t in boxes if _projects(scan, im, t, p)]
        rows = Counter(p.track_id for p, _ in pairs)
        cols = Counter(t.local_id for _, t in pairs)
        for p, t in pairs:
            stamp = im.now_ns-t.age_ns
            if (p.status != "observed" or scan.now_ms-p.age_ms != scan.capture_ms
                    or im.view not in p.last_sensors or t.status != "observed" or t.age_ns < 0
                    or im.now_ns > scan.now_ms*MS
                    or rows[p.track_id] != 1 or cols[t.local_id] != 1
                    or (im.view, t.local_id) in excluded or not 0 <= scan.now_ms*MS-stamp < MAX_AGE_NS
                    or any(u is not t and _overlap(t.last_box, u.last_box) for u in boxes)):
                continue
            yield (im.view, t.local_id, p.track_id), Link(im.view, t.local_id, stamp)


class FlankSupport:
    """Supplement an existing history only. Never seed another association."""
    def __init__(self):
        self._now = -1
        self._prior = {}
        self._anchors = {}

    def step(self, snapshot, items):
        scan = snapshot.radar
        if scan.now_ms <= self._now:
            raise ValueError("Increasing decision times required")
        if scan.now_ms-self._now != PERIOD_MS or not scan.healthy or not snapshot.images:
            self._prior.clear()
            self._anchors.clear()
        self._now = scan.now_ms
        live = {p.track_id for p in scan.tracks}
        self._anchors = {k: v for k, v in self._anchors.items() if k in live}
        fresh = dict(_matches(snapshot))
        extras = []
        for key, link in fresh.items():
            rid = key[2]
            label = self._anchors.get(rid)
            previous = self._prior.get(key)
            if label is None or not previous or link.capture_ns <= previous.capture_ns:
                continue
            if any(q.label == label or q.radar_id == rid or q.image == link for q in items):
                continue
            extras.append(Identity(label, link, rid, "footprint"))
        self._prior = fresh
        supported = {(f.track_id, link) for f in snapshot.fused for link in f.support}
        for q in items:
            if (q.source == "fused" and (q.radar_id, q.image) in supported
                    and 0 <= scan.now_ms*MS-q.image.capture_ns < MAX_AGE_NS):
                self._anchors[q.radar_id] = q.label
        # Even when two camera tracks agree on range, keep just one owner.
        counts = Counter(q.label for q in extras)
        return tuple(items)+tuple(q for q in extras if counts[q.label] == 1)
