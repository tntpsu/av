"""Offline radar-only tracks. No simulator, lane table, world IDs or planner interface."""
from dataclasses import dataclass
from math import atan2, cos, hypot, pi, sin

import numpy as np
from scipy.optimize import linear_sum_assignment

from perception.surround_radar import CALIBRATION, MAX_DELAY_MS, Packet, RIG, SIGMA, OVERLAP, clock

# Diagnostic association parameters for this experiment, never maneuver thresholds.
GATE = 14.2
AMBIGUITY = 2.
CONFIRM_MS = 250
EXPIRE_MS = 500
NOISE = np.diag(np.square(SIGMA))


@dataclass(frozen=True)
class Estimate:
    track_id: int
    state: tuple  # relative x, y, vx, vy at decision time
    covariance: tuple
    age_ms: int
    status: str
    last_sensors: tuple


@dataclass(frozen=True)
class Snapshot:
    now_ms: int
    capture_ms: int | None
    healthy: tuple
    tracks: tuple[Estimate, ...]
    ambiguous_returns: int
    free_space: str = "unknown"
    command_authority: bool = False


def advance(x, p, dt):
    # Continuous white acceleration in a nonrotating ego frame. Covariance
    # composes across missing frames independent of display polling rate.
    f = np.eye(4)
    f[0, 2] = f[1, 3] = dt
    q = np.diag([5., .65])
    process = np.block([[q*(dt**3/3), q*(dt**2/2)], [q*(dt**2/2), q*dt]])
    return f@x, f@p@f.T + process


def initial(d):
    m = RIG[d.sensor]
    a = m.yaw+d.bearing_rad
    direction = np.array([cos(a), sin(a)])
    tangent = np.array([-direction[1], direction[0]])
    loc = np.array([m.x_m, m.y_m])+direction*d.range_m
    pos = SIGMA[0]**2*np.outer(direction, direction)+(d.range_m*SIGMA[1])**2*np.outer(tangent, tangent)
    # One Doppler measurement constrains only radial velocity. Condition a broad
    # road-aligned prior instead of interpreting range rate as longitudinal speed.
    prior = np.diag([100., 2.25])
    gain = prior@direction/(direction@prior@direction+SIGMA[2]**2)
    velocity = prior-np.outer(gain, direction@prior)
    p = np.zeros((4, 4))
    p[:2, :2], p[2:, 2:] = pos, velocity
    return np.r_[loc, gain*d.rate_mps], p


def innovation(x, p, d):
    m = RIG[d.sensor]
    dx, dy = x[0]-m.x_m, x[1]-m.y_m
    r = hypot(dx, dy)
    if r < .1:
        return None
    u, v = dx/r, dy/r
    rate = u*x[2]+v*x[3]
    angle = (d.bearing_rad+m.yaw-atan2(dy, dx)+pi) % (2*pi)-pi
    delta = np.array([d.range_m-r, angle, d.rate_mps-rate])
    h = np.array([[u, v, 0., 0.], [-v/r, u/r, 0., 0.],
                  [(x[2]-rate*u)/r, (x[3]-rate*v)/r, u, v]])
    s = h@p@h.T + NOISE
    cost = float(delta@np.linalg.solve(s, delta))
    return cost, delta, h, s


@dataclass
class _Track:
    key: int
    x: np.ndarray
    p: np.ndarray
    last: int
    sensors: tuple
    confirmed: bool = False

    def update(self, residual, sensor, stamp):
        _, delta, h, s = residual
        gain = np.linalg.solve(s, h@self.p).T
        self.x += gain@delta
        a = np.eye(4)-gain@h
        self.p = a@self.p@a.T + gain@NOISE@gain.T
        self.p = (self.p+self.p.T)/2
        if stamp != self.last:
            self.confirmed |= 0 < stamp-self.last <= CONFIRM_MS
            self.sensors = ()
        self.last = stamp
        self.sensors += (sensor,)


class Tracker:
    """Synchronous rig, arbitrary receipt delay within the supported window.

    Keep the posterior at capture time. Extrapolation on readout cannot update
    the measurement clock, extend a track or reveal a packet before receipt.
    """
    def __init__(self, *, calibration=CALIBRATION):
        if calibration not in (CALIBRATION, OVERLAP):
            raise ValueError("Unknown radar calibration")
        self._calibration = calibration
        self._now = -1
        self._epoch = -1
        self._next = 1
        self._tracks = []

    def _associate(self, stamp, returns):
        if not returns:
            return 0
        # Canonical ordering makes input permutations immaterial. Each radar
        # supplies at most one update to a track per exposure.
        n, k = len(self._tracks), len(returns)
        cost = np.full((n, k), np.inf)
        candidates = {}
        for i, t in enumerate(self._tracks):
            for j, d in enumerate(returns):
                item = innovation(t.x, t.p, d)
                if item is not None and item[0] <= GATE:
                    cost[i, j] = item[0]
                    candidates[i, j] = item
        # A tentative echo cannot steal the next observation from an
        # established track. Continue to flag conflicts between peers.
        established = np.array([t.confirmed for t in self._tracks], dtype=bool)
        supported = np.isfinite(cost[established]).any(axis=0)
        cost[np.ix_(~established, supported)] = np.inf
        contested = set()
        for row in cost:
            cols = np.flatnonzero(np.isfinite(row) & (row <= row.min()+AMBIGUITY))
            if len(cols) > 1:
                contested.update(cols)
        for j, col in enumerate(cost.T):
            if n and (np.isfinite(col) & (col <= col.min()+AMBIGUITY)).sum() > 1:
                contested.add(j)
        if n:
            grid = np.c_[cost, np.full((n, n), GATE+1)]
            if contested:
                grid[:, list(contested)] = np.inf
            rows, cols = linear_sum_assignment(grid)
            for i, j in zip(rows, cols, strict=True):
                if j < k:
                    self._tracks[i].update(candidates[i, j], returns[j].sensor, stamp)
        for j, d in enumerate(returns):
            if not np.isfinite(cost[:, j]).any():
                x, p = initial(d)
                self._tracks.append(_Track(self._next, x, p, stamp, (d.sensor,)))
                self._next += 1
        return len(contested)

    def step(self, now_ms, packet=None):
        if not clock(now_ms) or now_ms <= self._now:
            raise ValueError("Decision clock must increase")
        if packet is not None and (type(packet) is not Packet or packet.calibration != self._calibration
                                   or packet.receipt_ms > now_ms
                                   or packet.capture_ms <= self._epoch
                                   or now_ms-packet.capture_ms > MAX_DELAY_MS):
            raise ValueError("Premature, stale or out-of-order scan")
        self._now = now_ms
        ambiguous = 0
        if packet is not None:
            stamp = packet.capture_ms
            self._tracks = [t for t in self._tracks
                            if stamp-t.last <= (EXPIRE_MS if t.confirmed else CONFIRM_MS)]
            for t in self._tracks:
                t.x, t.p = advance(t.x, t.p, (stamp-self._epoch)/1000)
            self._epoch = stamp
            for sensor in sorted(packet.healthy):
                returns = sorted({d for d in packet.returns if d.sensor == sensor})
                ambiguous += self._associate(stamp, returns)
        self._tracks = [t for t in self._tracks
                        if now_ms-t.last <= (EXPIRE_MS if t.confirmed else CONFIRM_MS)]
        estimates = []
        for t in self._tracks:
            x, p = advance(t.x, t.p, (now_ms-self._epoch)/1000)
            status = "tentative"
            if t.confirmed:
                status = "observed" if packet is not None and t.last == self._epoch else "coasting"
            estimates.append(Estimate(t.key, tuple(x.tolist()), tuple(map(tuple, p.tolist())),
                                      now_ms-t.last, status, t.sensors))
        return Snapshot(now_ms, packet.capture_ms if packet else None,
                        tuple(sorted(packet.healthy)) if packet else (), tuple(estimates), ambiguous)
