"""Shared identified longitudinal plant for harnesses and non-commanding prediction.

This is the existing ACC harness model, moved without changing its numeric
behavior. It is a model, not a replacement controller or an execution guarantee.
Current qualification/source/error-envelope requirements belong to the active
prediction contract.
"""
import collections
from dataclasses import dataclass
import math
from typing import Optional

G_MPS2 = 9.81


@dataclass
class PointMassPlant:
    # 2026-11-08 identification on the sub-stepped player (T-HARNESS-PLANT-REFIT-POST-TYRE;
    # recordings 192037 … 193033 +
    # 214351 / 214632 / 214915 / 215059): throttle gain 10.1 m/s² per unit EFFECTIVE throttle (8.8 …
    # 11.2 across eight tracks,
    # gravity removed, 1-frame lag), brake −5.23·b (linear, the −5·b contract; 1 208 braking
    # frames), actuator lag 70–100 ms
    # (2–3 frames at 35 ms). The September constants (7.0 / 4.5 / 1 frame at 77 ms) were fitted on
    # the limit-cycling tyre in the
    # synthetic time base — `legacy_constants()` keeps them for the reproducers.
    k_throttle: float = 10.1  # m/s² per unit throttle (2026-11-08 player)
    k_brake: float = 5.0  # m/s² per unit brake (2026-11-08 player; Unity brakeDecelMax)
    gravity_gain: float = 1.0  # 1.0 = physical g·sin(grade)
    drag_per_mps: float = 0.0
    actuator_lag_s: float = (
        0.09  # command → delivered acceleration (a TIME; frames derived from the run's dt)
    )
    # Unity's REAL standstill (T-G2-ROLLBACK-UNSIGNED-SPEED, 2026-11-20): `CarController` holds the
    # car with wheel brake torque only while brakeInput > 0
    # at |v| ≤ brakeHoldSpeed (0.3 m/s); with throttle and brake both 0 a car on a grade ROLLS BACK,
    # and above 0.3 m/s the brake is a deceleration
    # request against the velocity. Off by default (the legacy clamp at 0 below), so every existing
    # reproducer is unchanged.
    unity_brake_hold: bool = False
    brake_hold_speed_mps: float = 0.3
    actuator_lag_frames: Optional[
        int
    ] = None  # explicit override (legacy tests); None → round(actuator_lag_s / dt), min 1
    # Unity's posted-limit plant (T-UNITY-SPEED-PREVENTION-BAND, 2026-11-08). `speed_clamp_mps`: the
    # hard velocity clamp
    # (CarController L1618, v = min(v, limit) after the step). `prevention_band`: the LEGACY soft
    # governor — throttle × 0.15
    # above 0.90 · limit, 0 above 0.98 · limit (speedPreventionThreshold / Cutoff / ThrottleFactor)
    # — which held a
    # limit-bound car at ≈ 0.975 × limit whatever the controller asked. The player rebuilt
    # 2026-11-08 has the clamp only.
    speed_clamp_mps: Optional[float] = None
    prevention_band: bool = False
    band_threshold: float = 0.90
    band_cutoff: float = 0.98
    band_factor: float = 0.15

    def __post_init__(self) -> None:
        self._buf: Optional[collections.deque] = None
        self._buf_frames: int = -1
        self.last_throttle_effective: float = 0.0
        self.last_clamp_active: bool = False

    @classmethod
    def legacy_constants(cls, **kw) -> "PointMassPlant":
        """
        The September 2026 plant: fitted on recording_20260908_041941 (limit-cycling tyre, synthetic
        1/13 s clock).
        """
        return cls(
            k_throttle=kw.pop("k_throttle", 7.0),
            k_brake=kw.pop("k_brake", 4.5),
            actuator_lag_frames=kw.pop("actuator_lag_frames", 1),
            **kw
        )

    def lag_frames(self, dt: float) -> int:
        if self.actuator_lag_frames is not None:
            return max(0, int(self.actuator_lag_frames))
        return max(1, int(round(self.actuator_lag_s / max(1e-3, float(dt)))))

    def _delayed(self, throttle: float, brake: float, dt: float):
        frames = self.lag_frames(dt)
        if self._buf is None or frames != self._buf_frames:
            old = list(self._buf) if self._buf is not None else []
            n = frames + 1
            # A longer buffer repeats the oldest command it holds (T-HARNESS-LAG-BUFFER-RESIZE):
            # zero-padding it delivered (0, 0) on every
            # 34 ms frame of the asleep pattern, where the frame count alternates 1 ↔ 3.
            pad = old[0] if old else (0.0, 0.0)
            self._buf = collections.deque(([pad] * n + old)[-n:], maxlen=n)
            self._buf_frames = frames
        self._buf.append((float(throttle), float(brake)))
        return self._buf[0]

    def step(self, v: float, throttle: float, brake: float, grade_rad: float, dt: float) -> float:
        thr, brk = self._delayed(throttle, brake, dt)
        if self.prevention_band and self.speed_clamp_mps is not None and self.speed_clamp_mps > 0.0:
            if v > self.speed_clamp_mps * self.band_threshold:
                thr = thr * self.band_factor
            if v > self.speed_clamp_mps * self.band_cutoff:
                thr = 0.0
        self.last_throttle_effective = float(thr)
        if self.unity_brake_hold:
            if brk > 0.0 and abs(v) <= self.brake_hold_speed_mps:
                if (
                    self.k_throttle * thr
                    <= G_MPS2 * abs(math.sin(grade_rad)) * self.gravity_gain + self.k_brake * brk
                ):
                    self.last_clamp_active = False
                    return 0.0  # wheel brake torque holds the car
            sgn = 1.0 if v > 0.0 else (-1.0 if v < 0.0 else 0.0)
            a = (
                self.k_throttle * thr
                - self.k_brake
                * brk
                * sgn  # the decel request opposes the motion (Unity: −velocity.normalized)
                - G_MPS2 * math.sin(grade_rad) * self.gravity_gain
                - self.drag_per_mps * v
            )
            v_new = v + a * dt
            if (
                sgn != 0.0
                and brk > 0.0
                and (v_new > 0.0) != (sgn > 0.0)
                and abs(v_new) < self.k_brake * brk * dt
            ):
                v_new = 0.0  # one step can never reverse the car on the brake alone
            self.last_clamp_active = bool(
                self.speed_clamp_mps is not None and v_new > self.speed_clamp_mps
            )
            if self.last_clamp_active:
                v_new = float(self.speed_clamp_mps)
            return float(v_new)
        a = (
            self.k_throttle * thr
            - self.k_brake * brk
            - G_MPS2 * math.sin(grade_rad) * self.gravity_gain
            - self.drag_per_mps * v
        )
        v_new = v + a * dt
        self.last_clamp_active = bool(
            self.speed_clamp_mps is not None and v_new > self.speed_clamp_mps
        )
        if self.last_clamp_active:
            v_new = float(self.speed_clamp_mps)
        # Legacy assumption (kept for the existing reproducers): the car never rolls back. FALSE in
        # Unity — see unity_brake_hold.
        return max(0.0, v_new)
