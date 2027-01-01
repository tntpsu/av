"""Anonymous object-level radar packets for offline, straight-road experiments.

Coordinates in the moving ego frame have x forward and y right. Angles increase
towards the right. Positive range rate means increasing distance from the mount.
"""
from dataclasses import asdict, dataclass
from math import isfinite, radians


@dataclass(frozen=True, slots=True)
class Mount:
    x_m: float
    y_m: float
    yaw: float
    half_angle: float
    range_m: float


# Research assumptions only. This rig does not drive the existing ACC radar.
RIG = {
    "front": Mount(2.2, 0., 0., radians(5.), 60.),
    "left": Mount(-2.2, -.9, radians(-115.), radians(70.), 90.),
    "right": Mount(-2.2, .9, radians(115.), radians(70.), 90.),
}
CALIBRATION = "offline_three_radar_v1"
OVERLAP = "offline_three_radar_overlap_v1"
# Extra coverage only at short range. Angles are relative to each mount.
# Corner extensions face outward, never through ego toward the opposite lane.
EXTRA_SECTORS = {
    "front": (radians(75.), 40.),
    "left": (radians(95.), 12.),
    "right": (radians(-95.), 12.),
}
SIGMA = (.25, radians(.8), .25)
MIN_RANGE_M = .5
MAX_DELAY_MS = 250


def number(x):
    return type(x) in (int, float) and isfinite(x)


def clock(t):
    return type(t) is int and 0 <= t < 2**53


@dataclass(frozen=True, order=True, slots=True)
class Detection:
    sensor: str
    range_m: float
    bearing_rad: float
    rate_mps: float

    def __post_init__(self):
        if type(self.sensor) is not str or self.sensor not in RIG:
            raise ValueError("Unknown radar")
        if (not all(number(v) for v in (self.range_m, self.bearing_rad, self.rate_mps))
                or abs(self.rate_mps) > 100 or not self._in_beam()):
            raise ValueError("Outside the radar measurement domain")

    def _in_beam(self):
        mount = RIG[self.sensor]
        return MIN_RANGE_M <= self.range_m <= mount.range_m and abs(self.bearing_rad) <= mount.half_angle


def extra_sector(sensor, distance, angle):
    limit, reach = EXTRA_SECTORS[sensor]
    return (MIN_RANGE_M <= distance <= reach and RIG[sensor].half_angle < abs(angle) <= abs(limit)
            and (sensor == "front" or angle*limit > 0))


class WideDetection(Detection):
    """Explicit experimental near-field calibration for the same three mounts."""
    __slots__ = ()

    def _in_beam(self):
        return super()._in_beam() or extra_sector(self.sensor, self.range_m, self.bearing_rad)


@dataclass(frozen=True, slots=True)
class Packet:
    capture_ms: int
    receipt_ms: int
    healthy: tuple[str, ...]
    returns: tuple[Detection, ...]
    calibration: str = CALIBRATION

    def __post_init__(self):
        if (self.calibration not in (CALIBRATION, OVERLAP)
                or not clock(self.capture_ms) or not clock(self.receipt_ms)
                or not 0 <= self.receipt_ms-self.capture_ms <= MAX_DELAY_MS):
            raise ValueError("Invalid radar calibration or capture clock")
        expected = WideDetection if self.calibration == OVERLAP else Detection
        if (type(self.healthy) is not tuple or type(self.returns) is not tuple
                or any(type(s) is not str or s not in RIG for s in self.healthy)
                or len(set(self.healthy)) != len(self.healthy)
                or any(type(d) is not expected or d.sensor not in self.healthy for d in self.returns)):
            raise ValueError("Invalid scan or return from unavailable sensor")

    def wire(self):
        return dict(calibration=self.calibration, capture_ms=self.capture_ms, receipt_ms=self.receipt_ms,
                    healthy=sorted(self.healthy), returns=[asdict(d) for d in sorted(self.returns)])

    @classmethod
    def parse(cls, row, *, calibration=CALIBRATION):
        # Fail closed on unknown keys (including actor ID, true lane or visibility tags).
        if (type(row) is not dict or set(row) != {"calibration", "capture_ms", "receipt_ms", "healthy", "returns"}
                or row["calibration"] != calibration
                or type(row["healthy"]) is not list or type(row["returns"]) is not list
                or any(type(d) is not dict or set(d) != {"sensor", "range_m", "bearing_rad", "rate_mps"}
                       for d in row["returns"])):
            raise ValueError("Unexpected measurement fields")
        detection = WideDetection if calibration == OVERLAP else Detection
        return cls(row["capture_ms"], row["receipt_ms"], tuple(row["healthy"]),
                   tuple(detection(**d) for d in row["returns"]), row["calibration"])
