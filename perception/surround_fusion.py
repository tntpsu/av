"""Offline, level lab rig with short-horizon local constant-velocity projection. No lane, clearance or vehicle interface.

The radar track supplies identity. A bearing can refine its readout once at
this decision. The radar filter itself stays independent, including on dropout.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import atan, atan2, cos, pi, radians, sin, sqrt, tan

import numpy as np

from perception import image_tracks as camera
from perception import surround_tracking as radar
from perception.surround_radar import CALIBRATION, Packet, RIG, clock

# Forward, right, yaw (degrees). Verified against the exported rig before replay.
POSE = {"front": (0., 0., 0.), "left": (0., -.9, -75.),
        "right": (0., .9, 75.), "rear": (-1.8, 0., 180.)}
HEIGHT = 1.997
VERTICAL = 84.93


@dataclass(frozen=True)
class Link:
    view: str
    local_id: int
    capture_ns: int


@dataclass(frozen=True)
class Fused:
    track_id: int
    state: tuple
    covariance: tuple
    bearing: Link
    support: tuple[Link, ...]


@dataclass(frozen=True)
class Snapshot:
    radar: radar.Snapshot
    images: tuple[camera.Snapshot, ...]
    fused: tuple[Fused, ...]
    ambiguous: int
    pending: int
    free_space: str = "unknown"
    command_authority: bool = False


@dataclass
class _Candidate:
    prior: radar.Estimate
    link: Link
    residual: float
    jacobian: np.ndarray
    variance: float
    innovation: float

    def update(self, support):
        p = np.asarray(self.prior.covariance)
        gain = (p @ self.jacobian) / self.innovation
        x = np.asarray(self.prior.state) + gain*self.residual
        a = np.eye(4) - np.outer(gain, self.jacobian)
        p = a @ p @ a.T + self.variance*np.outer(gain, gain)
        return Fused(self.prior.track_id, tuple(x.tolist()), tuple(map(tuple, ((p+p.T)/2).tolist())),
                     self.link, tuple(c.link for c in support))


def optics(image):
    """Pixel scale and pose come from the same named image calibration."""
    ox, oy, deg = POSE[image.view]
    vertical = VERTICAL
    if isinstance(image, camera.WideSnapshot) and image.view in ("left", "right"):
        yaw = 86. if image.calibration == camera.BALANCED_RIG else 92.
        deg = yaw if image.view == "right" else -yaw
        vertical = 112.
    height = camera.dimensions(image)[1]
    return ox, oy, radians(deg), height/2 / tan(radians(vertical)/2)


def _candidate(now_ns, prior, image, track):
    view = image.view
    stamp = image.now_ns-track.age_ns
    dt = (now_ns-stamp)/1e9
    width, height = camera.dimensions(image)
    box = track.last_box
    # A side edge removes bearing evidence. The lower boundary can crop
    # the wheels during a pass while leaving both horizontal edges visible.
    if box.x0 == 0 or box.x1 == width or box.y0 == 0:
        return None
    ox, oy, yaw, f = optics(image)
    x, y, vx, vy = prior.state
    dx, dy = x-vx*dt-ox, y-vy*dt-oy
    depth = cos(yaw)*dx+sin(yaw)*dy
    if depth <= .5:
        return None
    foot = height/2+HEIGHT*f/depth
    if box.y1 == height:
        foot = min(foot, height)
    if abs(foot-box.y1) > 3+.65*box.size[1]:
        return None
    angle = atan((box.center[0]-width/2)/f)
    residual = (yaw+angle-atan2(dy, dx)+pi) % (2*pi)-pi
    h = np.array([-dy, dx, dt*dy, -dt*dx])/(dx*dx+dy*dy)
    # Include pixel quantization and silhouette-center bias. This is an
    # experimental uncertainty model, not a calibrated coverage guarantee.
    variance = (max(1.5, .2*box.size[0])/f)**2
    innovation = float(h @ np.asarray(prior.covariance) @ h)+variance
    if abs(residual) > min(radians(12), 3*sqrt(innovation)):
        return None
    return _Candidate(prior, Link(view, track.local_id, stamp), residual, h, variance, innovation)


def _unique_restart_pairs(scan, images):
    """One-to-one associations, including tentative competitors at both decisions."""
    if scan.ambiguous_returns or set(scan.healthy) != set(RIG):
        return set()
    now = scan.now_ms*10**6
    pairs = set()
    for image in images:
        if image.ambiguous_boxes or not image.available:
            continue
        matches = [(p, t) for p in scan.tracks for t in image.tracks
                   if _candidate(now, p, image, t) is not None]
        rows = Counter(p.track_id for p, _ in matches)
        cols = Counter(t.local_id for _, t in matches)
        for p, t in matches:
            b = t.last_box
            if (rows[p.track_id] != 1 or cols[t.local_id] != 1
                    or p.status not in ("tentative", "observed")
                    or t.status not in ("tentative", "observed")
                    or scan.now_ms-p.age_ms != scan.capture_ms
                    or not 0 <= now-image.now_ns+t.age_ns < camera.MAX_AGE_NS
                    or any(other is not t and min(b.x1, other.last_box.x1) > max(b.x0, other.last_box.x0)
                           and min(b.y1, other.last_box.y1) > max(b.y0, other.last_box.y0)
                           for other in image.tracks)):
                continue
            pairs.add((image.view, t.local_id, p.track_id))
    return pairs


class _Restart:
    """At 10 Hz, a new pair can corroborate only the following decision.

    Never carry a pre-loss association across blindness. The normal filters
    must independently confirm both tracks before a bearing can be used.
    """
    def __init__(self):
        self.online = False
        self.missing = 0
        self.remaining = 0
        self.pending = set()

    def step(self, previous_ms, scan, images):
        if scan.now_ms-previous_ms != 100:
            self.online = False
            self.missing = self.remaining = 0
            self.pending.clear()
        if not scan.healthy and not images:
            self.missing += 1
            self.remaining = 0
            self.pending.clear()
            return set()
        if self.online and self.missing >= 10:
            # Cover staggered first detections for 500 ms after a full second
            # of blindness. No old association or extra coast time survives.
            self.remaining = 5
        self.online = self.online or bool(scan.healthy and images)
        self.missing = 0
        if not self.remaining:
            return set()
        pairs = _unique_restart_pairs(scan, images)
        confirmed = self.pending & pairs
        self.remaining -= 1
        self.pending = pairs if self.remaining else set()
        return confirmed


class Fusion:
    """One instance per episode. Inputs are new, delivered measurements only."""
    def __init__(self, *, calibration=camera.REAR_RIG, restart=False, radar_calibration=CALIBRATION):
        if calibration not in (camera.REAR_RIG, camera.WIDE_RIG, camera.BALANCED_RIG):
            raise ValueError("Unsupported fusion rig")
        if type(restart) is not bool:
            raise ValueError("Expected an explicit restart flag")
        self._restart = _Restart() if restart else None
        self._calibration = calibration
        self._radar = radar.Tracker(calibration=radar_calibration)
        self._cameras = {v: camera.ImageTracker(v, stable_motion=True, calibration=calibration)
                         for v in POSE}
        self._last = {}
        self._now = -1
        self._bindings = {}

    def step(self, now_ms, packet=None, observations=()):
        if not clock(now_ms) or now_ms <= self._now or not camera.clock(now_ms*10**6):
            raise ValueError("Invalid fusion clock")
        now = now_ms*10**6
        last = self._last.copy()
        observations = tuple(observations)
        for obs in observations:
            if (type(obs) is not camera.Observation or obs.calibration != self._calibration
                    or not self._now*10**6 < obs.receipt_ns <= now
                    or obs.receipt_ns-obs.capture_ns >= camera.MAX_AGE_NS
                    or obs.capture_ns <= last.get(obs.view, (-1, -1))[0]
                    or obs.receipt_ns <= last.get(obs.view, (-1, -1))[1]):
                raise ValueError("Wrong calibration, replayed, stale or premature image")
            last[obs.view] = obs.capture_ns, obs.receipt_ns
        if packet is not None and (type(packet) is not Packet or packet.receipt_ms <= self._now):
            raise ValueError("Previously delivered radar packet")
        scan = self._radar.step(now_ms, packet)
        images = {}
        for obs in observations:
            snap = self._cameras[obs.view].step(obs.receipt_ns, obs)
            if now-obs.capture_ns < camera.MAX_AGE_NS:
                images[obs.view] = snap
        ordered = tuple(images[v] for v in sorted(images))
        groups, ambiguous, pending = self._associate(now, scan, ordered)
        self._now, self._last = now_ms, last
        # Only one bearing per radar prior, even in overlapping fields of view.
        fused = tuple(min(items, key=lambda c: c.variance).update(items)
                      for _, items in sorted(groups.items()))
        return Snapshot(scan, ordered, fused, ambiguous, pending)

    def _associate(self, now, scan, images):
        groups = defaultdict(list)
        ambiguous = pending = 0
        extra = defaultdict(list)
        restored = self._restart.step(self._now, scan, images) if self._restart else set()
        old = {k: v for k, v in self._bindings.items() if now-v[1] <= camera.HOLD_NS}
        self._bindings = old.copy()
        for image in images:
            candidates = [c for track in image.tracks if track.status == "observed"
                          for prior in scan.tracks if prior.status == "observed"
                          if (c := _candidate(now, prior, image, track)) is not None]
            rows = Counter(c.prior.track_id for c in candidates)
            cols = Counter(c.link.local_id for c in candidates)
            for c in candidates:
                key = (image.view, c.link.local_id)
                identity = c.prior.track_id
                previous = old.get(key)
                if (rows[identity] != 1 or cols[key[1]] != 1
                        or (previous and previous[0] != identity)):
                    ambiguous += 1
                    continue
                self._bindings[key] = identity, now
                consecutive = previous and previous[1] == self._now*10**6
                if consecutive:
                    groups[identity].append(c)
                elif (*key, identity) in restored:
                    extra[identity].append(c)
                else:
                    pending += 1
        # Never displace an existing bearing, including in overlapping views.
        for identity, items in extra.items():
            if identity not in groups:
                groups[identity] = items
            else:
                pending += len(items)
        return groups, ambiguous, pending
