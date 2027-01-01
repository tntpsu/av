"""Read-only identity layer over the straight-road lab's fusion snapshots.

A history label has no state, range, velocity or authority. Radar track IDs
stay local to the original filter, even when visual evidence spans a restart.
"""
from collections import Counter
from dataclasses import dataclass
from math import cos, sin

from perception.image_tracks import MAX_AGE_NS, dimensions
from perception.surround_fusion import HEIGHT, Link, Snapshot, _candidate, optics

MS = 10**6
PERIOD_MS = 100


@dataclass(frozen=True)
class Identity:
    label: int
    image: Link
    radar_id: int | None
    source: str


def _edge_hint(now, prior, image, t):
    """One-sided consistency only. Never use a cropped center as a bearing."""
    b = t.last_box
    w, h = dimensions(image)
    if (image.view not in ("left", "right") or not b.y0 or b.size[0] < 6
            or (b.x0 == 0) == (b.x1 == w)):
        return False
    dt = (now-image.now_ns+t.age_ns)/1e9
    x, y, vx, vy = prior.state
    ox, oy, yaw, f = optics(image)
    dx, dy = x-ox-vx*dt, y-oy-vy*dt
    c, s = cos(yaw), sin(yaw)
    depth = c*dx+s*dy
    if depth <= .5:
        return False
    u = w/2+f*(c*dy-s*dx)/depth
    foot = h/2+HEIGHT*f/depth
    if b.y1 == h:
        foot = min(foot, h)
    # A visible center must fall inside the half nearest the clipped edge.
    inside = 0 <= u <= b.center[0] if not b.x0 else b.center[0] <= u <= w
    return inside and abs(foot-b.y1) <= 3+.65*b.size[1]


def _overlap(a, b):
    return min(a.x1, b.x1) > max(a.x0, b.x0) and min(a.y1, b.y1) > max(a.y0, b.y0)


def _evidence(snap):
    """Reject contested pairs on either axis, including possible competitors."""
    now = snap.radar.now_ms*MS
    direct = {(a.view, a.local_id): f.track_id for f in snap.fused for a in f.support}
    for im in snap.images:
        if not im.available:
            continue
        tracks = [t for t in im.tracks if t.status in ("observed", "tentative")]
        for t in tracks:
            stamp = im.now_ns-t.age_ns
            if t.status != "observed" or not 0 <= now-stamp < MAX_AGE_NS:
                continue
            link = Link(im.view, t.local_id, stamp)
            key = im.view, t.local_id
            # Respect an independently confirmed association even if another
            # object is ambiguous. Do not use it to start or extend a bridge.
            if (im.ambiguous_boxes or snap.radar.ambiguous_returns
                    or any(_overlap(t.last_box, other.last_box) for other in tracks if other is not t)):
                if key in direct:
                    yield key, link, direct[key], "direct"
                continue
            hits = []
            for p in snap.radar.tracks:
                full = _candidate(now, p, im, t) is not None
                if full or _edge_hint(now, p, im, t):
                    hits.append((p, full))
            if len(hits) > 1 or (hits and any(
                    other is not t and (_candidate(now, hits[0][0], im, other) is not None
                                        or _edge_hint(now, hits[0][0], im, other)) for other in tracks)):
                if key in direct:
                    yield key, link, direct[key], "direct"
                continue
            if hits:
                p, full = hits[0]
                if p.status == "observed" and full:
                    yield key, link, p.track_id, "fused" if direct.get(key) == p.track_id else "full"
                    continue
                if full and p.status == "coasting":
                    yield key, link, p.track_id, "pause"
                    continue
                # Only an actual first return or observed edge can precede
                # a match. A coast is never a second radar measurement.
                if (p.status == "observed" or (p.status == "tentative" and full
                        and snap.radar.now_ms-p.age_ms == snap.radar.capture_ms)):
                    yield key, link, p.track_id, "first" if full else "hint"
                    continue
            if t.last_box.x0 > 0 and t.last_box.x1 < dimensions(im)[0]:
                yield key, link, None, "visual"


class Continuity:
    """10 Hz observer. Consume one ordered snapshot per decision, including outages."""
    def __init__(self):
        self._now = -1
        self._serial = 0
        self._anchors = {}
        self._camera = {}
        self._prior = {}

    def step(self, snap: Snapshot, *, exclude=()):
        if type(snap) is not Snapshot or snap.radar.now_ms <= self._now:
            raise ValueError("Expected increasing fusion decisions")
        now = snap.radar.now_ms
        if now-self._now != PERIOD_MS:
            self._camera.clear()
            self._prior.clear()
        self._now = now
        live = {t.track_id for t in snap.radar.tracks}
        self._anchors = {k: v for k, v in self._anchors.items() if k in live}
        proposals = []
        prior = {}
        for key, link, rid, mode in _evidence(snap):
            # A merged box cannot establish ownership or carry the previous
            # visual chain forward, even if fusion selected a single return.
            if key in exclude:
                continue
            old = self._camera.get(key) if mode != "direct" else None
            # The 24 Hz front images are sampled by a 10 Hz consumer. Intervals
            # between selected exposures can exceed a decision period. Require
            # a new, fresh capture at every decision, independent of its phase.
            if old and link.capture_ns <= old.image.capture_ns:
                continue
            previous = self._prior.get(key)
            consistent = previous is not None and previous[0] == rid
            if mode == "pause":
                # Keep a pending match across at most one missed radar scan,
                # with continuous fresh imagery. Never refresh its timestamp.
                if consistent and now-previous[1] == PERIOD_MS:
                    prior[key] = previous
            elif rid is not None and mode != "direct":
                prior[key] = rid, now
            if mode in ("direct", "fused") or (mode == "full" and consistent):
                label = self._anchors.get(rid)
                if old and label is not None and label != old.label:
                    continue
                if old and label is None:
                    # Reacquisition can relate two distinct radar lifetimes
                    # only through an uninterrupted, unambiguous image chain.
                    if old.label in self._anchors.values():
                        continue
                    if mode != "fused":
                        proposals.append((key, Identity(old.label, link, None, "visual")))
                        continue
                    label = old.label
                if label is None:
                    self._serial += 1
                    label = self._serial
                proposals.append((key, Identity(label, link, rid, mode)))
            elif old and mode != "hint":
                # A pending new pair cannot refresh range. Keep only the
                # currently observed local image, with the radar field absent.
                if rid is None or self._anchors.get(rid, old.label) == old.label:
                    proposals.append((key, Identity(old.label, link, None, "visual")))
        self._prior = prior
        # One label per decision and at most one camera owner per radar ID.
        labels = Counter(item.label for _, item in proposals)
        radars = Counter(item.radar_id for _, item in proposals if item.radar_id is not None)
        self._camera = {}
        result = []
        for key, item in proposals:
            if labels[item.label] != 1 or (item.radar_id is not None and radars[item.radar_id] != 1):
                continue
            if item.radar_id is not None:
                self._anchors[item.radar_id] = item.label
            if item.source != "direct":
                self._camera[key] = item
            result.append(item)
        return tuple(result)
