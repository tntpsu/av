"""Synthetic radar renderer. Only anonymous noisy measurements cross into tracking."""
from dataclasses import dataclass
from math import atan2, hypot, pi
from random import Random

from perception.surround_radar import (EXTRA_SECTORS, MIN_RANGE_M, OVERLAP, RIG, SIGMA, Detection,
                                       Packet, WideDetection, extra_sector, number)


@dataclass(frozen=True, order=True)
class Body:
    x: float
    y: float
    vx: float
    vy: float = 0.
    length: float = 4.43
    width: float = 1.8

    def __post_init__(self):
        if (not all(number(v) for v in (self.x, self.y, self.vx, self.vy, self.length, self.width))
                or min(self.length, self.width) <= 0):
            raise ValueError("Invalid synthetic body")


@dataclass(frozen=True)
class Effects:
    noise: bool = True
    miss: float = .08
    clutter: float = .025
    delay_ms: int = 100

    def __post_init__(self):
        if (type(self.noise) is not bool or type(self.delay_ms) is not int or self.delay_ms < 0
                or any(not number(p) or not 0 <= p <= 1 for p in (self.miss, self.clutter))):
            raise ValueError("Invalid radar effects")


CLEAN = Effects(False, 0., 0., 0)
DEGRADED = Effects()


def blocks(m, target, other):
    """Segment from sensor to target center intersects another axis-aligned body."""
    lo, hi = 0., 1.
    for start, end, center, size in ((m.x_m, target.x, other.x, other.length),
                                     (m.y_m, target.y, other.y, other.width)):
        a, b = center-size/2-start, center+size/2-start
        if end == start:
            if not a <= 0 <= b:
                return False
        else:
            t, u = a/(end-start), b/(end-start)
            lo, hi = max(lo, min(t, u)), min(hi, max(t, u))
            if lo > hi:
                return False
    return hi > 0 and lo < 1


def ray(sensor, body, scene):
    """Ideal return or the reason it is absent. Reasons remain simulator-side."""
    m = RIG[sensor]
    x, y = body.x-m.x_m, body.y-m.y_m
    r = hypot(x, y)
    bearing = (atan2(y, x)-m.yaw+pi) % (2*pi)-pi
    if r < MIN_RANGE_M or r > m.range_m:
        return "range", None
    if abs(bearing) > m.half_angle:
        return "angle", None
    if any(blocks(m, body, other) for other in scene if other is not body):
        return "blocked", None
    return "visible", Detection(sensor, r, bearing, (x*body.vx+y*body.vy)/r)


def capture(scene, stamp, seed, effects=DEGRADED, healthy=tuple(RIG)):
    """Sample by geometry in deterministic order. Even a missed body can block sight."""
    rng = Random(f"{seed}/{stamp}")
    hits = []
    bodies = sorted(scene)
    for name in sorted(healthy):
        mount = RIG[name]
        for body in bodies:
            _, hit = ray(name, body, bodies)
            if hit is None or rng.random() < effects.miss:
                continue
            if effects.noise:
                distance, angle, rate = (v+rng.gauss(0, s) for v, s in zip(
                    (hit.range_m, hit.bearing_rad, hit.rate_mps), SIGMA, strict=True))
                if not MIN_RANGE_M <= distance <= mount.range_m or abs(angle) > mount.half_angle:
                    continue
                hit = Detection(name, distance, angle, rate)
            hits.append(hit)
        if rng.random() < effects.clutter:
            hits.append(Detection(name, rng.uniform(MIN_RANGE_M, mount.range_m),
                                  rng.uniform(-mount.half_angle, mount.half_angle), rng.uniform(-9., 9.)))
    return Packet(stamp, stamp+effects.delay_ms, tuple(sorted(healthy)), tuple(sorted(hits)))


def wide_capture(scene, stamp, seed, effects=DEGRADED, healthy=tuple(RIG)):
    """Retain every original return. Sample the extra sectors independently."""
    bodies = sorted(scene)
    original = capture(bodies, stamp, seed, effects, healthy)
    hits = [WideDetection(d.sensor, d.range_m, d.bearing_rad, d.rate_mps) for d in original.returns]
    for name in original.healthy:
        m = RIG[name]
        rng = Random(f"wide/{name}/{seed}/{stamp}")
        for body in bodies:
            x, y = body.x-m.x_m, body.y-m.y_m
            distance = hypot(x, y)
            angle = (atan2(y, x)-m.yaw+pi) % (2*pi)-pi
            if (not extra_sector(name, distance, angle)
                    or any(blocks(m, body, other) for other in bodies if other is not body)
                    or rng.random() < effects.miss):
                continue
            rate = (x*body.vx+y*body.vy)/distance
            if effects.noise:
                distance, angle, rate = (v+rng.gauss(0, s) for v, s in zip(
                    (distance, angle, rate), SIGMA, strict=True))
            if extra_sector(name, distance, angle):
                hits.append(WideDetection(name, distance, angle, rate))
        if rng.random() < effects.clutter:
            limit, reach = EXTRA_SECTORS[name]
            sign = rng.choice((-1, 1)) if name == "front" else (1 if limit > 0 else -1)
            angle = sign*rng.uniform(m.half_angle, abs(limit))
            hits.append(WideDetection(name, rng.uniform(MIN_RANGE_M, reach), angle, rng.uniform(-9., 9.)))
    return Packet(stamp, original.receipt_ms, original.healthy, tuple(sorted(hits)), OVERLAP)
