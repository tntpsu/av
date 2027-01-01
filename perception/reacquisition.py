"""Offline, causal history links after a witnessed rear occlusion.

Read-only observer for the experimental rig. A possible predecessor never
reinstates an expired radar track or supplies a missing image or position.
"""
from collections import Counter
from dataclasses import dataclass, replace
from math import cos, hypot, sin

from perception.image_tracks import dimensions
from perception.surround_fusion import HEIGHT, optics
from perception.surround_radar import RIG
from perception.surround_tracking import Estimate
from perception.visual_continuity import PERIOD_MS

# Association bounds in this motion study only. No clearance or control use.
HISTORY_MS = 2000
VISUAL_WAIT_MS = 1500
MAX_POSITION_M = 2.
MAX_VELOCITY_MPS = 2.


@dataclass(frozen=True)
class HistoryLink:
    before: int
    after: int
    old_radar: int
    new_radar: int
    blocker: int
    lost_ms: int
    linked_ms: int


@dataclass
class _Memory:
    track: Estimate
    stamp: int
    label: int | None = None
    observations: int = 0
    blocker: int | None = None
    shadows: int = 0
    last_live: int = -1


def occludes(track, other):
    """A closer return lies along the last supporting rear radar ray."""
    x, y = track.state[:2]
    a, b = other.state[:2]
    if x >= -4 or not x+2 < a < -2.2:
        return False
    for name in track.last_sensors:
        if name == "front":
            continue
        sensor = RIG[name]
        dx, dy = x-sensor.x_m, y-sensor.y_m
        u, v = a-sensor.x_m, b-sensor.y_m
        if (0 < u*dx+v*dy < dx*dx+dy*dy
                and abs(u*dy-v*dx) <= .9*hypot(dx, dy)):
            return True
    return False


def consistent(prior, observed, now):
    """Both motion estimates must explain the other endpoint of the gap."""
    dt = (now-prior.stamp)/1000
    x, y, vx, vy = prior.track.state
    a, b, va, vb = observed.state
    return (0 < dt <= HISTORY_MS/1000 and a < -4 and hypot(vx-va, vy-vb) <= MAX_VELOCITY_MPS
            and hypot(a-x-vx*dt, b-y-vy*dt) <= MAX_POSITION_M
            and hypot(a-x-va*dt, b-y-vb*dt) <= MAX_POSITION_M)


class Reacquisition:
    """Join only unambiguous, independently confirmed histories on this episode."""
    def __init__(self):
        self._now = -1
        self._memory = {}
        self._pending = set()
        self._waiting = {}
        self._reported = set()
        self._birth = {}

    def step(self, snapshot, identities):
        scan = snapshot.radar
        now = scan.now_ms
        if now <= self._now:
            raise ValueError("Increasing decision times required")
        complete = now-self._now == PERIOD_MS
        self._now = now
        if not complete or not snapshot.images or set(scan.healthy) != set(RIG):
            self._memory.clear()
            self._pending.clear()
            self._waiting.clear()
        if not snapshot.images or set(scan.healthy) != set(RIG):
            return ()
        self._memory = {k: v for k, v in self._memory.items() if now-v.stamp <= HISTORY_MS}
        live = {p.track_id: p for p in scan.tracks}
        current = {k: p for k, p in live.items() if p.status == "observed"}
        self._reported.intersection_update(live)
        self._birth = {k: self._birth.get(k, now) for k in live}
        confirmed = {(f.track_id, a) for f in snapshot.fused for a in f.support}
        rear = {q.radar_id: q.label for q in identities
                if q.image.view == "rear" and q.radar_id in current
                and (q.radar_id, q.image) in confirmed}
        # Require repeated evidence of one particular blocker during the
        # original radar coast. Plain expiry alone never opens a search.
        for key, m in self._memory.items():
            if key in live:
                m.last_live = now
            if key in live and live[key].status == "coasting":
                blockers = [k for k, p in current.items() if occludes(live[key], p)]
                if len(blockers) == 1 and not scan.ambiguous_returns:
                    m.shadows = m.shadows+1 if m.blocker == blockers[0] else 1
                    m.blocker = blockers[0]
                elif len(blockers) > 1:
                    m.shadows = 0
                    m.blocker = None
            if m.blocker is not None and m.blocker not in live:
                m.shadows = 0
                m.blocker = None

        pairs = []
        if not scan.ambiguous_returns:
            for key, m in self._memory.items():
                if (key in live or m.shadows < 2 or m.observations < 2
                        or m.blocker not in current):
                    continue
                # Include tentative competitors in the ambiguity check.
                for k, p in live.items():
                    if k != m.blocker and consistent(m, p, now):
                        pairs.append((key, k))
        sources = Counter(a for a, _ in pairs)
        targets = Counter(b for _, b in pairs)
        # A similar-looking neighbor already tracked alongside the lost car
        # cannot be its successor. It can still veto another ambiguous pair.
        eligible = {(a, b) for a, b in pairs if sources[a] == targets[b] == 1 and b in current
                    and self._birth[b] > self._memory[a].last_live}
        # Freeze a possible association at the second matching radar scan.
        # The camera can separate the cars later. Do not extrapolate the lost
        # track any further or keep a proposal if fresh radar support lapses.
        for a, b in sorted(eligible & self._pending):
            if b not in self._reported and b not in self._waiting:
                self._waiting[b] = (now, self._memory.pop(a))
        links = []
        for b, (start, m) in list(self._waiting.items()):
            if (b not in current or m.blocker not in current or scan.ambiguous_returns
                    or now-start > VISUAL_WAIT_MS or current[b].state[0]+2 >= current[m.blocker].state[0]
                    or any(q.label == m.label for q in identities) or b in self._reported
                    or any(k != b and hypot(p.state[0]-current[b].state[0],
                                            p.state[1]-current[b].state[1]) <= MAX_POSITION_M
                           for k, p in live.items())):
                del self._waiting[b]
            elif b in rear:
                if rear[b] != m.label:
                    links.append(HistoryLink(m.label, rear[b], m.track.track_id, b, m.blocker, m.stamp, now))
                del self._waiting[b]
        self._pending = eligible
        self._reported.update(q.radar_id for q in identities if q.radar_id is not None)
        for key, p in current.items():
            m = self._memory.get(key, _Memory(p, now))
            m.track, m.stamp, m.last_live = p, now, now
            m.blocker, m.shadows = None, 0
            if key in rear:
                m.observations = m.observations+1 if m.label == rear[key] else 1
                m.label = rear[key]
            self._memory[key] = m
        return tuple(links)


def _projects_into(scan, image, track, radar):
    """A second projected center can veto a label, never establish one."""
    ox, oy, yaw, f = optics(image)
    width, height = dimensions(image)
    seconds = (scan.now_ms*10**6-image.now_ns+track.age_ns)/1e9
    x, y, vx, vy = radar.state
    dx, dy = x-ox-vx*seconds, y-oy-vy*seconds
    depth = dx*cos(yaw)+dy*sin(yaw)
    if depth <= .5:
        return False
    u = width/2+f*(dy*cos(yaw)-dx*sin(yaw))/depth
    foot = height/2+HEIGHT*f/depth
    box = track.last_box
    return box.x0 <= u < box.x1 and box.y0 <= foot <= box.y1+3


def contested_boxes(snapshot):
    """Detect merged boxes before they can seed an identity or a pending bridge."""
    contested = set()
    for image in snapshot.images:
        for t in image.tracks:
            if t.status != "observed":
                continue
            box = t.last_box
            if sum(_projects_into(snapshot.radar, image, t, p) for p in snapshot.radar.tracks
                   if p.status in ("coasting", "observed")) > 1:
                contested.add((image.view, t.local_id))
            for other in image.tracks:
                if other.status == "coasting":
                    x, y = other.center_px
                    if box.x0 <= x < box.x1 and box.y0 <= y < box.y1:
                        contested.add((image.view, t.local_id))
    return contested


def separated(snapshot, identities):
    """Withhold a merged image box that also contains a recently lost track."""
    contested = contested_boxes(snapshot)
    return tuple(q for q in identities if (q.image.view, q.image.local_id) not in contested)


class History:
    """Maintain an optional label for analysis. Keep original sensor IDs and sources."""
    def __init__(self, *, linker=None):
        self._linker = Reacquisition() if linker is None else linker
        self._names = {}

    def step(self, snapshot, identities):
        identities = separated(snapshot, identities)
        links = self._linker.step(snapshot, identities)
        aliases = dict(self._names)
        for link in links:
            aliases[link.after] = aliases.get(link.before, link.before)
        updated = tuple(replace(item, label=aliases.get(item.label, item.label)) for item in identities)
        if len({q.label for q in updated}) != len(updated):
            # Conflicting histories must stay separate.
            return identities, ()
        self._names = aliases
        return updated, links
