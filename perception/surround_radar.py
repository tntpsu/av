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
        mount = RIG[self.sensor]
        if (not all(number(v) for v in (self.range_m, self.bearing_rad, self.rate_mps))
                or not MIN_RANGE_M <= self.range_m <= mount.range_m
                or abs(self.bearing_rad) > mount.half_angle or abs(self.rate_mps) > 100):
            raise ValueError("Outside the radar measurement domain")


@dataclass(frozen=True, slots=True)
class Packet:
    capture_ms: int
    receipt_ms: int
    healthy: tuple[str, ...]
    returns: tuple[Detection, ...]
    calibration: str = CALIBRATION

    def __post_init__(self):
        if (self.calibration != CALIBRATION or not clock(self.capture_ms) or not clock(self.receipt_ms)
                or not 0 <= self.receipt_ms-self.capture_ms <= MAX_DELAY_MS):
            raise ValueError("Invalid radar calibration or capture clock")
        if (type(self.healthy) is not tuple or type(self.returns) is not tuple
                or any(type(s) is not str or s not in RIG for s in self.healthy)
                or len(set(self.healthy)) != len(self.healthy)
                or any(type(d) is not Detection or d.sensor not in self.healthy for d in self.returns)):
            raise ValueError("Invalid scan or return from unavailable sensor")

    def wire(self):
        return dict(calibration=self.calibration, capture_ms=self.capture_ms, receipt_ms=self.receipt_ms,
                    healthy=sorted(self.healthy), returns=[asdict(d) for d in sorted(self.returns)])

    @classmethod
    def parse(cls, row):
        # Fail closed on unknown keys (including actor ID, true lane or visibility tags).
        if (type(row) is not dict or set(row) != {"calibration", "capture_ms", "receipt_ms", "healthy", "returns"}
                or type(row["healthy"]) is not list or type(row["returns"]) is not list
                or any(type(d) is not dict or set(d) != {"sensor", "range_m", "bearing_rad", "rate_mps"}
                       for d in row["returns"])):
            raise ValueError("Unexpected measurement fields")
        return cls(row["capture_ms"], row["receipt_ms"], tuple(row["healthy"]),
                   tuple(Detection(**d) for d in row["returns"]), row["calibration"])
