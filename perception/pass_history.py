"""Offline identity evidence for an overtaking pair on shallow bends.

A continuously tracked blocker provides a longitudinal reference while the
following vehicle is hidden. Only relabel a *new* independently supported
identity. Never emit a hidden estimate or restore an expired sensor track.
"""
from collections import Counter, deque
from dataclasses import dataclass, replace
from math import hypot
from statistics import median

from perception.blocker_evidence import conflicts, corner_witnesses, witnessed_gap
from perception.image_tracks import MAX_AGE_NS
from perception.reacquisition import (HISTORY_MS, MAX_POSITION_M, MAX_VELOCITY_MPS,
                                      VISUAL_WAIT_MS, HistoryLink, Reacquisition,
                                      _projects_into, occludes)
from perception.surround_radar import RIG
from perception.visual_continuity import MS, PERIOD_MS

# Bound the evidence search, independently of the filters' expiry times.
MAX_SHADOW_MS = 5000
PRELUDE_MS = 1500
MAX_AGE_MS = 300
PAIR_WAIT_MS = 500
MAX_SPACING_ERROR_M = 1.


@dataclass
class _Frame:
    now_ms: int
    tracks: dict
    rear: dict
    images: dict
    labels: set

    def measured(self, key):
        p = self.tracks.get(key)
        return p if p and p.status == "observed" else None


def _boxes(image):
    return [t for t in image.tracks if t.status in ("observed", "tentative")]


def _clear(frame, item):
    """The returning image must be a distinct box with a unique current owner."""
    image = frame.images[item.image.view]
    boxes = _boxes(image)
    target = next((t for t in boxes if t.local_id == item.image.local_id), None)
    if (not target or target.status != "observed" or image.ambiguous_boxes
            or image.now_ns-target.age_ns != item.image.capture_ns
            or any(conflicts(frame, image, target, t) for t in boxes)):
        return False
    owners = [k for k, p in frame.tracks.items() if _projects_into(frame, image, target, p)]
    return owners == [item.radar_id]


def _split(frames, item, blocker):
    """Check the lead car separately if it has just left radar coverage."""
    last = frames[-1]
    if not _clear(last, item):
        return False
    view = item.image.view
    if view == "rear":
        return last.measured(blocker) is not None
    if view not in ("left", "right"):
        return False
    # At the flank the lead may have crossed the radar boundary. Require
    # the same, separate lead box through the split, with a recent projection
    # onto it while the blocker ID was still live. A coast can veto a swap,
    # never supply a target observation.
    witness = None
    for index, f in enumerate(reversed(frames[-4:])):
        image = f.images.get(view)
        if not image or image.ambiguous_boxes:
            return False
        boxes = [t for t in _boxes(image) if t.status == "observed"]
        target = next((t for t in boxes if t.local_id == item.image.local_id), None)
        if not target:
            return False
        leads = [t for t in boxes if (t.last_box.x1 <= target.last_box.x0 if view == "right"
                                      else t.last_box.x0 >= target.last_box.x1)]
        if len(leads) != 1 or (witness is not None and leads[0].local_id != witness):
            return False
        witness = leads[0].local_id
        if index and blocker in f.tracks:
            owners = [k for k, p in f.tracks.items() if _projects_into(f, image, leads[0], p)]
            return owners == [blocker] and not _projects_into(f, image, target, f.tracks[blocker])
    return False


def _shadow(frames, old, lost, start, track_blocker):
    """Identify one occluder during the original coast and follow its live ID."""
    witnesses = Counter()
    for f in frames[lost+1:start]:
        if old not in f.tracks or f.tracks[old].status != "coasting":
            break
        for key, p in f.tracks.items():
            if p.status == "observed" and occludes(f.tracks[old], p):
                witnesses[key] += 1
    corners = corner_witnesses(frames[lost+1:start], old) if track_blocker else set()
    candidates = set(witnesses) | corners
    if len(candidates) != 1:
        return None
    blocker, = candidates
    first = frames[lost]
    lead = first.tracks.get(blocker)
    if ((witnesses[blocker] < 2 and blocker not in corners)
            or not lead or lead.status == "tentative" or lead.age_ms > MAX_AGE_MS):
        return None
    x, _, vx, _ = first.tracks[old].state
    spacing = lead.state[0]-x
    if spacing < 4 or vx <= 0:
        return None
    # Renew evidence only from the SAME blocker. No unexplained disappearance,
    # sharp speed change or unobserved handoff across the missing interval.
    seen = []
    interval = frames[lost:start]
    for index, f in enumerate(interval):
        b = f.tracks.get(blocker)
        if not b or (b.age_ms > MAX_AGE_MS and not (
                track_blocker and witnessed_gap(interval, index, blocker))):
            return None
        if any(k not in (old, blocker) and hypot(q.state[0]+spacing-b.state[0],
                                               q.state[1]-b.state[1]) <= MAX_POSITION_M
               for k, q in f.tracks.items()):
            return None
        if not f.measured(blocker):
            continue
        dx = b.state[0]-lead.state[0]
        if (abs(dx-vx*(f.now_ms-first.now_ms)/1000) > MAX_POSITION_M
                or abs(b.state[2]-vx) > MAX_VELOCITY_MPS):
            return None
        if blocker in f.rear:
            seen.append(f.rear[blocker])
    if len(seen) < 3 or len(set(seen)) != 1:
        return None
    return blocker, spacing


def _early_flank(frames, item, deadline):
    """Find the earliest confirmed split leading to the current fusion report.

    Every intervening decision must have a fresh, unique projection of the
    same measured radar track in the same local box. No missing-frame credit.
    """
    view = item.image.view
    if view not in ("left", "right"):
        return False
    later = None
    for f in reversed(frames):
        image = f.images.get(view)
        if not image or not f.measured(item.radar_id):
            return False
        box = next((t for t in image.tracks if t.local_id == item.image.local_id), None)
        if not box:
            return False
        stamp = image.now_ns-box.age_ns
        if (box.age_ns < 0 or not 0 <= f.now_ms*MS-stamp < MAX_AGE_NS
                or (later is not None and stamp >= later)
                or not _clear(f, replace(item, image=replace(item.image, capture_ns=stamp)))):
            return False
        if f.now_ms <= deadline:
            return True
        later = stamp
    return False


def _trend(frames, lost, old):
    """Use a median only for a coherent pre-loss series of independent returns."""
    window = frames[max(0, lost-4):lost+1]
    samples = [f.measured(old) for f in window]
    if len(samples) != 5 or not all(samples):
        return None
    vx, vy = (median(p.state[i] for p in samples) for i in (2, 3))
    if any(hypot(p.state[2]-vx, p.state[3]-vy) > MAX_VELOCITY_MPS/2 for p in samples):
        return None
    return vx, vy


def _shared_speed_change(interval, blocker, distance, vx, va):
    """Check a speed ramp against an independent history of the same blocker.

    Integrate only measured velocities. Anchor the integral at each of the
    follower's endpoint speeds in turn. Reject long gaps, an unchanged
    leader speed and inconsistent changes in speed or distance.
    """
    samples = [(f.now_ms, p.state[0], p.state[2]) for f in interval if (p := f.measured(blocker))]
    if (len(samples) < 6 or samples[0][0] != interval[0].now_ms
            or samples[-1][0] != interval[-1].now_ms):
        return False
    t0, x0, u0 = samples[0]
    t1, _, u1 = samples[-1]
    change = median(p[2] for p in samples[-3:])-median(p[2] for p in samples[:3])
    if (abs(change) < .75 or change*(va-vx) <= 0 or abs(change-(va-vx)) > .5
            or abs(vx-u0) > .5 or abs(va-u1) > .5):
        return False
    integral = 0.
    for (t, _, u), (end, x, v) in zip(samples, samples[1:]):
        if end-t > MAX_AGE_MS or abs(v-u) > MAX_VELOCITY_MPS:
            return False
        integral += (end-t)*(u+v)/2000
        if abs(x-x0-integral) > MAX_SPACING_ERROR_M:
            return False
    dt = (t1-t0)/1000
    return max(abs(distance-integral-offset*dt) for offset in (vx-u0, va-u1)) <= MAX_POSITION_M


def _motion(frames, old, new, blocker, spacing, lost, start, *, item=None, trend=None):
    """Test both trajectories against repeated independent returns.

    Average the endpoint velocities to account for changing lateral speed
    through the bend. Check longitudinal motion in both directions as well.
    """
    first = frames[lost]
    x, y, vx, vy = first.tracks[old].state
    raw_vx, raw_vy = vx, vy
    if trend is not None:
        vx, vy = trend
    pairs = 0
    for index, f in enumerate(frames[start:], start):
        p = f.tracks[new]
        a, b, va, vb = p.state
        if any(k not in (new, blocker) and hypot(q.state[0]-a, q.state[1]-b) <= MAX_POSITION_M
               for k, q in f.tracks.items()):
            return False
        if p.age_ms > MAX_AGE_MS or (f.measured(new) and max(
                abs(va-vx), abs(va-raw_vx)) > MAX_VELOCITY_MPS):
            return False
        if pairs < 2 and (blocker not in f.tracks or f.tracks[blocker].age_ms > MAX_AGE_MS):
            return False
        lead = f.measured(blocker)
        if not f.measured(new) or not lead:
            if pairs < 2:
                pairs = 0
            continue
        gap = lead.state[0]-a
        if gap < 4 or abs(gap-spacing) > MAX_SPACING_ERROR_M or abs(lead.state[1]-b) > 1.:
            return False
        if pairs >= 2:
            continue
        dt = (f.now_ms-first.now_ms)/1000
        straight = max(abs(a-x-vx*dt), abs(a-x-va*dt)) <= MAX_POSITION_M
        projected = straight or (item is not None and _shared_speed_change(
            frames[lost:index+1], blocker, a-x, raw_vx, va))
        if (a < -4 and projected
                and max(hypot(va-vx, vb-vy), hypot(va-raw_vx, vb-raw_vy)) <= MAX_VELOCITY_MPS
                and hypot(a-x-(vx+va)*dt/2, b-y-(vy+vb)*dt/2) <= MAX_POSITION_M):
            pairs += 1
            if pairs == 2:
                deadline = f.now_ms+VISUAL_WAIT_MS
                if f.now_ms-frames[start].now_ms > PAIR_WAIT_MS:
                    return False
                if frames[-1].now_ms > deadline and (
                        item is None or not _early_flank(frames[start:], item, deadline)):
                    return False
        else:
            pairs = 0
    return pairs == 2


def _slower_return(frames, old, new, blocker, spacing, lost, start, item):
    """Alternative for a braking follower behind a steadily moving blocker.

    Require a continuously witnessed blocker (checked by _shadow), a coherent
    pre-loss velocity and a separate rear return. Never use a coasting track
    as evidence of braking. A rival along either possible path vetoes reuse.
    """
    if item.image.view != "rear":
        return False
    trend = _trend(frames, lost, old)
    if not trend:
        return False
    first = frames[lost]
    x, y, vx, vy = first.tracks[old].state
    speed, lateral = trend
    lead_x = first.tracks[blocker].state[0]
    if speed <= 0 or abs(y) < MAX_POSITION_M or not first.measured(blocker):
        return False

    # Exclude competitors throughout the gap, including short-lived tracks
    # which have already expired when the follower is confirmed again.
    for f in frames[lost:]:
        dt = (f.now_ms-first.now_ms)/1000
        lower = x+(min(vx, speed)-MAX_VELOCITY_MPS)*dt-MAX_POSITION_M
        upper = x+max(vx, speed)*dt+MAX_POSITION_M
        for key, p in f.tracks.items():
            if key in (old, blocker, new):
                continue
            a, b = p.state[:2]
            if lower <= a <= upper and (abs(b-y) <= MAX_POSITION_M or
                                        abs(b-y-lateral*dt) <= MAX_POSITION_M):
                return False

    # Use the return sequence, including the current decision, to estimate
    # the new speed. Require two paired hits within the original deadline.
    pairs = []
    for f in frames[start:]:
        target, lead = f.measured(new), f.measured(blocker)
        if (blocker not in f.tracks or max(f.tracks[new].age_ms, f.tracks[blocker].age_ms) > MAX_AGE_MS
                or any(key not in (new, blocker) and
                       hypot(q.state[0]-f.tracks[new].state[0],
                             q.state[1]-f.tracks[new].state[1]) <= MAX_POSITION_M
                       for key, q in f.tracks.items())):
            return False
        if pairs and not lead:
            return False
        if target and lead:
            pairs.append((f.now_ms, target.state, lead.state))
    if (len(pairs) < 3 or pairs[1][0]-frames[start].now_ms > PAIR_WAIT_MS
            or pairs[1][0]-pairs[0][0] != PERIOD_MS or frames[-1].now_ms-pairs[1][0] > VISUAL_WAIT_MS
            or [p[0] for p in pairs[-3:]] != [f.now_ms for f in frames[-3:]]):
        return False
    va, vb = (median(row[i] for _, row, _ in pairs) for i in (2, 3))
    if (va <= 0 or min(vx, speed)-va < .75
            or max(hypot(vx-va, vy-vb), hypot(speed-va, lateral-vb)) > MAX_VELOCITY_MPS):
        return False

    # Model braking between the last old and first new measurements.
    # Once measured again, propagate from the return at its *new* speed.
    # Do not continually refit the hidden interval to later observations.
    dt = (pairs[0][0]-first.now_ms)/1000
    for stamp, (a, b, u, v), lead in pairs:
        elapsed = (stamp-pairs[0][0])/1000
        gap = lead[0]-a
        lead_travel = lead[0]-lead_x
        leader_speed = lead_travel/(dt+elapsed)
        if (a >= -4 or b*y <= 0 or abs(lead[1]-b) > 1.
                or abs(leader_speed-speed) > .75 or leader_speed-va < .75
                or gap-spacing <= MAX_SPACING_ERROR_M
                or abs(u-va) > 1. or hypot(u-va, v-vb) > MAX_VELOCITY_MPS):
            return False
        travel = (speed+va)*dt/2+va*elapsed
        expected_gap = spacing+lead_travel-travel
        if (abs(gap-expected_gap) > MAX_SPACING_ERROR_M
                or hypot(a-x-(vx+va)*dt/2-va*elapsed, b-y-(vy+vb)*dt/2-vb*elapsed) > MAX_POSITION_M
                or hypot(a-x-travel, b-y-(lateral+vb)*dt/2-vb*elapsed) > MAX_POSITION_M):
            return False
    return True


def _proposal(frames, item, track_blocker, continuity, slowing):
    new = item.radar_id
    last = frames[-1]
    start = len(frames)-1
    while start > 0 and new in frames[start-1].tracks:
        start -= 1
    if not start or last.now_ms-frames[start].now_ms > VISUAL_WAIT_MS+PAIR_WAIT_MS:
        return None
    if any(item.label in f.labels for f in frames[:-1]):
        return None
    candidates = []
    # Last observed sample of each prior, with all previous lifetimes excluded.
    seen = set().union(*(f.tracks for f in frames[start:]))
    for lost in range(start-1, -1, -1):
        first = frames[lost]
        dt = frames[start].now_ms-first.now_ms
        if dt > MAX_SHADOW_MS:
            break
        for old, p in first.tracks.items():
            if p.status != "observed" or old in seen:
                continue
            seen.add(old)
            if dt <= HISTORY_MS or p.state[0] >= -4:
                continue
            labels = [f.rear[old] for f in frames[:lost+1]
                      if first.now_ms-f.now_ms <= PRELUDE_MS and old in f.rear]
            if len(labels) < 2 or len(set(labels)) != 1 or any(labels[0] in f.labels for f in frames[lost+1:]):
                continue
            shadow = _shadow(frames, old, lost, start, track_blocker)
            if not shadow:
                continue
            blocker, spacing = shadow
            args = (frames, old, new, blocker, spacing, lost, start)
            motion = _motion(*args, item=item if continuity else None)
            if continuity and not motion:
                trend = _trend(frames, lost, old)
                if trend:
                    motion = _motion(*args, item=item, trend=trend)
            if slowing and not motion:
                motion = _slower_return(*args, item)
            if motion and _split(frames[start:], item, blocker):
                candidates.append(HistoryLink(labels[0], item.label, old, new, blocker, first.now_ms, last.now_ms))
    return candidates[0] if len(candidates) == 1 else None


class PassReacquisition:
    """Supplement short occlusions with a separately bounded moving-pair test."""
    def __init__(self, *, track_blocker=False, continuity=False, slowing=False):
        if type(track_blocker) is not bool:
            raise ValueError("Expected explicit blocker tracking flag")
        if type(continuity) is not bool or (continuity and not track_blocker):
            raise ValueError("Continuity requires the tracked blocker observer")
        if type(slowing) is not bool or (slowing and not continuity):
            raise ValueError("Independent slowing requires the continuity observer")
        self._slowing = slowing
        self._continuity = continuity
        self._track_blocker = track_blocker
        self._short = Reacquisition()
        self._frames = deque(maxlen=1+(PRELUDE_MS+MAX_SHADOW_MS+VISUAL_WAIT_MS+PAIR_WAIT_MS)//PERIOD_MS)
        self._reported = set()

    def step(self, snapshot, identities):
        normal = self._short.step(snapshot, identities)
        scan = snapshot.radar
        now = scan.now_ms
        images = {im.view: im for im in snapshot.images if im.available
                  and 0 <= now*MS-im.now_ns < MAX_AGE_NS}
        if self._frames and now-self._frames[-1].now_ms != PERIOD_MS:
            self._frames.clear()
        if ("rear" not in images or set(scan.healthy) != set(RIG) or scan.ambiguous_returns):
            self._frames.clear()
            return normal
        tracks = {t.track_id: t for t in scan.tracks}
        self._reported.intersection_update(tracks)
        support = {(f.track_id, link) for f in snapshot.fused for link in f.support}
        confirmed = [q for q in identities if q.image.view in images and (q.radar_id, q.image) in support
                     and q.radar_id in tracks and tracks[q.radar_id].status == "observed"
                     and now-tracks[q.radar_id].age_ms == scan.capture_ms
                     and 0 <= now*MS-q.image.capture_ns < MAX_AGE_NS]
        rear = {q.radar_id: q.label for q in confirmed if q.image.view == "rear"}
        self._frames.append(_Frame(now, tracks, rear, images, {q.label for q in identities}))
        proposals = []
        for q in confirmed:
            if q.radar_id not in self._reported and not normal:
                proposal = _proposal(list(self._frames), q, self._track_blocker, self._continuity, self._slowing)
                if proposal:
                    proposals.append(proposal)
        self._reported.update(q.radar_id for q in identities if q.radar_id is not None)
        return tuple(proposals) if len(proposals) == 1 else normal
