"""Private conditional copy of the native bounded driver response law.

Modes are hypotheses, never decoded from native actor intent telemetry. This
module provides no qualification or command authority.
"""
from dataclasses import dataclass
from enum import IntEnum
import math
import struct


class ResponseMode(IntEnum):
    OFF = 0
    OPEN = 1
    HOLD = 2
    CLOSE = 3


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def native_float(value):
    """The native preferred-speed interface is IEEE binary32."""
    return struct.unpack('f', struct.pack('f', value))[0]


@dataclass(frozen=True)
class ResponseBounds:
    delta_mps: float
    delay_s: float
    rate_mps2: float
    jerk_mps3: float
    range_m: float

    def __post_init__(self):
        values = (self.delta_mps, self.delay_s, self.rate_mps2, self.jerk_mps3, self.range_m)
        if not all(finite(v) for v in values) or self.delay_s < 0 or min(
            self.delta_mps, self.rate_mps2, self.jerk_mps3, self.range_m
        ) <= 0:
            raise ValueError('Explicit finite positive response bounds required')

    @property
    def duration_s(self):
        return max(1.875 * self.delta_mps / self.rate_mps2,
                   math.sqrt((10. / math.sqrt(3.)) * self.delta_mps / self.jerk_mps3))


@dataclass
class DriverResponse:
    mode: ResponseMode
    bounds: ResponseBounds
    phase: int = 0
    role: int = 0
    age_s: float = 0.
    offset_mps: float = 0.
    offset_rate_mps2: float = 0.
    from_offset: float = 0.
    target_offset: float = 0.
    duration_s: float = 0.
    episode: bool = False
    release_requested: bool = False

    def __post_init__(self):
        if type(self.mode) is not ResponseMode or type(self.bounds) is not ResponseBounds:
            raise ValueError('Explicit conditional mode and immutable domain bounds required')

    def observe(self, indicated, indicated_lane, actor_lane, adjacent, actor_minus_ego_m):
        if self.mode == ResponseMode.OFF:
            return
        if type(indicated) is not bool or type(adjacent) is not bool:
            raise ValueError('Explicit observed indication and adjacency required')
        same = indicated and indicated_lane == actor_lane
        if self._observe_existing(same):
            return
        if same and adjacent and finite(actor_minus_ego_m) and abs(actor_minus_ego_m) <= self.bounds.range_m:
            self.role = 1 if actor_minus_ego_m >= 0 else -1
            sign = self.role if self.mode == ResponseMode.OPEN else -self.role if self.mode == ResponseMode.CLOSE else 0
            self.from_offset = self.offset_mps
            self.target_offset = sign * self.bounds.delta_mps
            self.duration_s = self.bounds.duration_s
            self.age_s = 0.
            self.phase = 1
            self.episode = True
            self.release_requested = False

    def _observe_existing(self, same):
        if self.episode:
            self.release_requested = not same
            if self.release_requested and self.phase == 1 and self.offset_mps == 0:
                self.episode = False
                self.phase = self.role = 0
                self.age_s = 0.
            elif self.release_requested and self.phase == 3:
                self._begin_return()
            return True
        if self.phase == 4:
            return True
        return False

    def observe_without_geometry(self, indicated, indicated_lane, actor_lane):
        """Only an existing episode or an inactive indication needs no lane."""
        if self.mode == ResponseMode.OFF:
            return
        if type(indicated) is not bool:
            raise ValueError('Explicit observed indication required')
        same = indicated and indicated_lane == actor_lane
        if not self._observe_existing(same) and same:
            raise ValueError('Observed adjacency and relative geometry required for activation')

    def _begin_return(self):
        self.episode = False
        self.from_offset = self.offset_mps
        self.target_offset = 0.
        self.duration_s = self.bounds.duration_s
        self.age_s = 0.
        self.phase = 4

    def preference(self, base_mps):
        if not finite(base_mps) or base_mps < 0:
            raise ValueError('Finite nonnegative base preference required')
        base = native_float(base_mps)
        if self.mode == ResponseMode.OFF or self.phase == 0:
            return base
        return max(0., native_float(base + native_float(self.offset_mps)))

    def step(self, base_mps, dt):
        if self.mode == ResponseMode.OFF:
            return native_float(base_mps)
        if not finite(base_mps) or base_mps < 0 or not finite(dt) or dt <= 0:
            raise ValueError('Finite current preference and positive step required')
        if self.phase == 0:
            return native_float(base_mps)
        self.age_s += dt
        age = self.age_s - self.bounds.delay_s if self.episode else self.age_s
        if age <= 0:
            self.offset_mps = self.from_offset
            self.offset_rate_mps2 = 0.
            return self.preference(base_mps)
        u = min(1., age / self.duration_s) if self.duration_s > 0 else 1.
        q = u*u*u*(10 + u*(-15 + 6*u))
        dq = 30*u*u*(1-u)*(1-u)
        self.offset_mps = self.from_offset + (self.target_offset - self.from_offset)*q
        self.offset_rate_mps2 = (self.target_offset - self.from_offset)*dq/self.duration_s if self.duration_s > 0 else 0.
        self.phase = (2 if u < 1 else 3) if self.episode else (4 if u < 1 else 0)
        if not self.episode and self.phase == 0:
            self.role = 0
        if self.episode and self.phase == 3 and self.release_requested:
            self._begin_return()
        # Native Step returns the just-computed offset, including on the step
        # which completes a return. Both equal base at that exact endpoint.
        return self.preference(base_mps)
