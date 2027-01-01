"""Offline, independent image-plane tracks. No range, lane identity or command output."""
from dataclasses import dataclass
from math import hypot, log

from perception.vehicle_mask import Box


SHAPE = {"front": (640, 480), "rear": (320, 240), "left": (320, 240), "right": (320, 240)}
RIG = "moving_lab_v1"
REAR_RIG = "moving_lab_rear640_v1"
WIDE_RIG = "moving_lab_rear640_side112_v1"
BALANCED_RIG = "moving_lab_rear640_side480_yaw86_v1"
SHAPES = {RIG: SHAPE, REAR_RIG: dict(SHAPE, rear=(640, 480)),
          WIDE_RIG: dict(SHAPE, rear=(640, 480)),
          BALANCED_RIG: dict(SHAPE, rear=(640, 480), left=(480, 240), right=(480, 240))}
MAX_AGE_NS = 100_000_000
HOLD_NS = 300_000_000


def clock(x):
    return type(x) is int and 0 <= x < 2**63


@dataclass(frozen=True, slots=True)
class Observation:
    view: str
    capture_ns: int
    publish_ns: int
    receipt_ns: int
    boxes: tuple[Box, ...]
    calibration: str = RIG

    def __post_init__(self):
        if (type(self.view) is not str or self.view not in SHAPE or type(self.calibration) is not str
                or self.calibration not in SHAPES
                or not all(clock(t) for t in (self.capture_ns, self.publish_ns, self.receipt_ns))
                or not self.capture_ns <= self.publish_ns <= self.receipt_ns):
            raise ValueError("Unsupported camera or invalid timestamp")
        w, h = SHAPES[self.calibration][self.view]
        if (type(self.boxes) is not tuple or any(type(b) is not Box or b.x1>w or b.y1>h
                                               for b in self.boxes)
                or len({(b.center, b.size) for b in self.boxes}) != len(self.boxes)):
            raise ValueError("Duplicate or invalid camera detections")


@dataclass(frozen=True, slots=True)
class Estimate:
    local_id: int
    last_box: Box
    age_ns: int
    status: str
    center_px: tuple[float, float]
    velocity_px_s: tuple[float, float]


@dataclass(frozen=True, slots=True)
class Snapshot:
    view: str
    now_ns: int
    available: bool
    tracks: tuple[Estimate, ...]
    ambiguous_boxes: int
    free_space: str = "unknown"
    command_authority: bool = False


@dataclass(frozen=True, slots=True)
class WideSnapshot(Snapshot):
    """Keep the original snapshot wire format intact for earlier trials."""
    calibration: str = WIDE_RIG


def dimensions(image):
    # Old fusion snapshots have no calibration field and use the 640 rear.
    return SHAPES[getattr(image, "calibration", REAR_RIG)][image.view]


@dataclass
class _Track:
    key: int
    box: Box
    stamp: int
    velocity: tuple = (0., 0.)
    confirmed: bool = False
    history: tuple = ()

    def predict(self, stamp):
        dt = (stamp-self.stamp)/1e9
        return tuple(p+v*dt for p, v in zip(self.box.center, self.velocity))

    def distance(self, box, stamp):
        x, y = self.predict(stamp)
        a, b = box.center
        w, h = self.box.size
        u, v = box.size
        # Normalize by apparent scale. Keep a quantization floor for very small boxes.
        dx = (a-x)/max(6, w, u)
        dy = (b-y)/max(6, h, v)
        return hypot(dx, dy) + .25*(abs(log(w/u))+abs(log(h/v)))

    def update(self, box, stamp, stable_motion):
        weight = .65 if self.confirmed else 1.
        dt = (stamp-self.stamp)/1e9
        self.velocity = tuple(weight*(a-b)/dt + (1-weight)*v
                              for a, b, v in zip(box.center, self.box.center, self.velocity))
        if stable_motion:
            # A center rounded to a half-pixel can move by a large fraction of
            # a distant car's width between ticks. Fit velocity in exposure time,
            # never by frame index. Only matched measurements enter the fit.
            samples = self.history or ((self.stamp, self.box),)
            self.history = tuple((t, b) for t, b in samples[-4:]
                                 if stamp-t <= 250_000_000) + ((stamp, box),)
            if len(self.history) >= 3 and all(max(b.size) <= 12 for _, b in self.history):
                times = [(t-stamp)/1e9 for t, _ in self.history]
                mean = sum(times)/len(times)
                centered = [t-mean for t in times]
                variance = sum(t*t for t in centered)
                self.velocity = tuple(
                    sum(t*(b.center[i]-box.center[i])
                        for t, (_, b) in zip(centered, self.history, strict=True))/variance
                    for i in (0, 1))
        self.stamp, self.box, self.confirmed = stamp, box, True


class ImageTracker:
    """One tracker per camera. Predict from exposure time and never refresh age on a miss."""
    def __init__(self, view, *, stable_motion=False, calibration=RIG):
        if view not in SHAPE or calibration not in SHAPES:
            raise ValueError("Unknown camera")
        self.view = view
        self.calibration = calibration
        self._stable_motion = stable_motion
        self._tracks = []
        self._now = self._capture = -1
        self._next = 1

    def _associate(self, obs):
        boxes = sorted(obs.boxes)
        costs = [[t.distance(box, obs.capture_ns) for box in boxes] for t in self._tracks]

        def plausible(values):
            # Only an unambiguous mutual best may refresh an existing track.
            best = min(values, default=float("inf"))
            return [i for i, v in enumerate(values) if v <= min(1., best+.12)]

        choices = [plausible(row) for row in costs]
        ambiguous = 0
        for j, box in enumerate(boxes):
            eligible = plausible([row[j] for row in costs])
            if not eligible:
                self._tracks.append(_Track(self._next, box, obs.capture_ns))
                self._next += 1
            elif len(eligible)==1 and choices[eligible[0]] == [j]:
                self._tracks[eligible[0]].update(box, obs.capture_ns, self._stable_motion)
            else:
                ambiguous += 1
        return ambiguous

    def step(self, now_ns, observation=None):
        obs = observation
        if not clock(now_ns) or now_ns <= self._now:
            raise ValueError("Non-increasing decision clock")
        if obs is not None and (type(obs) is not Observation or obs.view != self.view
                or obs.calibration != self.calibration
                or obs.capture_ns <= self._capture or obs.receipt_ns > now_ns
                or now_ns-obs.capture_ns >= MAX_AGE_NS):
            raise ValueError("Wrong view, repeated, premature or stale observation")
        self._now = now_ns
        self._tracks = [t for t in self._tracks if now_ns-t.stamp <= HOLD_NS]
        ambiguous = 0
        if obs is not None:
            self._capture = obs.capture_ns
            ambiguous = self._associate(obs)
        estimates = []
        for t in self._tracks:
            if obs is not None and t.stamp == obs.capture_ns:
                state = "observed" if t.confirmed else "tentative"
            else:
                state = "coasting" if t.confirmed else "unconfirmed_miss"
            estimates.append(Estimate(t.key, t.box, now_ns-t.stamp, state, t.predict(now_ns), t.velocity))
        args = self.view, now_ns, obs is not None, tuple(estimates), ambiguous
        if self.calibration in (WIDE_RIG, BALANCED_RIG):
            return WideSnapshot(*args, calibration=self.calibration)
        return Snapshot(*args)
