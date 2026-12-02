"""Unity-free closed-loop harness for the ACC longitudinal stack.

Closes the loop  radar → ACCController → owner-resolver → LongitudinalController
→ safety clip → point-mass plant  for N frames, with a scripted lead vehicle and
a configurable grade.  This is the longitudinal counterpart of
``test_closedloop_stability.py`` (which does the same for the MPC lateral loop
with a bicycle model).  It exists because every ACC failure in ``docs/agent/
tasks.md`` could only be reproduced by a 90 s Unity run producing a 600 MB HDF5.

Every controller in the loop is the PRODUCTION object, constructed from the real
merged YAML (``av_stack.config.load_config``), so the harness tracks config drift
for free.  Only two things are modelled:

  * the plant — a point mass on a grade with a 1-frame actuator lag
  * the radar — perfect detection inside ``acc.detection_range_m``, reporting the
    CENTRE-TO-CENTRE range like Unity does (``radar_range_offset_m``, default the
    measured 4.43 m) and the 0.1 m collision override on contact. The production
    ``ForwardRadarSensor`` subtracts ``acc.radar_range_offset_m`` from it.

Orchestrator glue that sits between the controllers is reproduced verbatim from
``av_stack/orchestrator.py`` and cited by line so it can be re-checked:

  * ACC is stepped with a HARDCODED dt of 1/30 s  (orchestrator.py:9864) while
    the plant and the longitudinal controller see the frame period.  Until
    2026-10-05 that period was believed to be 76.9 ms (13 FPS) — it was the
    synthetic capture counter (T-CLOCK-SYNTHETIC-CAPTURE-TIMESTAMP).  The real
    frame period is ~36 ms median (28 Hz with the nightly camera stride, 46 ms
    at full-rate recording), so the hardcode was ~7 % off, not 57 %.  ``acc_dt``
    is still exposed so tests can show the effect of any mismatch.
  * ``_pf_resolve_longitudinal_target`` (orchestrator.py:9927) — ACC owns the
    target only in states outside {FREE_FLOW, DETECTION_LOSS, CUTOUT}.  In CUTOUT
    the governor's free-flow target is applied unmodified.
  * IDM→reference_accel routing (orchestrator.py:8560) — IDM accel reaches the
    controller as ``reference_accel`` only when acc_active AND idm < 0.
  * Post-controller safety clip (orchestrator.py:9489) — latched e-stop forces
    brake=1.0 until speed ≤ ``safety.emergency_stop_release_speed``; the B1
    EMERGENCY_BRAKE bypass forces brake=1.0 non-latched.

Plant calibration (recording_20260908_041941.h5 — hill_g2, 2026-09-08 04:19,
5 % uphill, frames 204–406):
  throttle 0.24 → +0.98 m/s² net uphill   ⇒  K_THROTTLE ≈ 7 m/s² per unit
  brake    1.00 → −5.0  m/s² net uphill   ⇒  K_BRAKE    ≈ 4.5 m/s² per unit
  cross-correlation of accel_cmd vs measured accel peaks at lag = 1 frame
Gravity is physical (g·sin θ).  Note the production ``grade_ff_gain`` is 1.8,
"calibrated for Unity WheelCollider physics", so on a 5 % grade the controller
adds +0.88 m/s² of feedforward against a −0.49 m/s² physical load — a standing
+0.39 m/s² propulsive bias.  That is preserved here deliberately; it is part of
the system under test.

G2 anchor, production config (T-ACC-G2-APPROACH-AUTHORITY-UNMASKED, 2026-11-04): with
``UNITY_NOISE`` the harness gives TTC 2.02 / 1.70 / 1.59 on the legacy-map / linear /
deceleration-request plants under the 2026-02-10 accel-tracking measurement — Unity gave
2.10 (wheel lock) → 1.94 / 1.56 (deceleration request). The strict xfail that blamed the
plant for this since 09-22 was wrong: the controller's inner loop read ≈ 4.6× the true
acceleration. With ``accel_tracking_measured_accel_source: same_filter`` the same runs
give 2.42 / 2.23 / 2.15 and the h6 following speed std drops 0.07 → 0.02.

The per-frame trace uses the HDF5 field names (``acc_state_code``,
``radar_fwd_distance_m``, ``target_speed_final`` …) so a harness run can be
compared column-for-column against a real recording.
"""
from __future__ import annotations

import collections
import inspect
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:      # pytest puts rootdir on the path; `python3 tests/…` does not
    sys.path.insert(0, str(REPO_ROOT))

from av_stack.config import load_config                        # noqa: E402
from control.acc_controller import ACCController, ACCParams    # noqa: E402
from control.pid_controller import LongitudinalController      # noqa: E402
from control.radar_sensor import ForwardRadarSensor            # noqa: E402

# Measured, not assumed — see feedback_recording_dependent_tests_cycle / cadence memos.
# 2026-10-07: 0.0769 is NOT the machine's frame period — it was the synthetic capture
# counter (T-CLOCK-SYNTHETIC-CAPTURE-TIMESTAMP). The real period is FRAME_DT_REAL_S below.
# The harness stays on 0.0769 because its plant constants (K_throttle, K_brake, the
# 1-frame actuator lag) and both calibration anchors (H5 known-good, G2 known-bad) were
# identified in that time base; at the real dt the same plant predicts an H5 collision
# that Unity never shows (see TestRealFramePeriod). Re-identify the plant on post-10-05
# recordings before switching (T-ACC-HARNESS-REAL-DT).
# 2026-11-08 (T-HARNESS-PLANT-REFIT-POST-TYRE): the plant was re-identified on the sub-stepped tyre (6af51ce) in the REAL time
# base — every 11-08 recording runs at a 35 ms median period, alternating 34 / 70 ms with the display asleep (the nightly's regime)
# and a regular 50 ms awake. The synthetic 0.0769 s base is kept only for the September reproducers (`FRAME_DT_LEGACY_SYNTHETIC_S`).
FRAME_DT_MEASURED_S = 0.035           # harness time base: the 2026-11-08 player's median frame period (display asleep)
FRAME_DT_REAL_S = 0.036               # real frame period: median of 19,394 post-clock-fix frames (2026-10-05/06)
FRAME_DT_AWAKE_S = 0.050              # display awake: vsync-locked, regular (T-LAT-FOLLOWING-WEAVE-12MPS cadence regime)
FRAME_DT_PATTERN_ASLEEP = (0.034, 0.070)   # display asleep: alternating 2 / 4 render frames per control frame
FRAME_DT_LEGACY_SYNTHETIC_S = 0.0769  # the synthetic capture counter the September plant was fitted in (T-CLOCK-SYNTHETIC-CAPTURE-TIMESTAMP)
ACC_DT_PRODUCTION_S = 1.0 / 30.0      # orchestrator.py:9864 hardcode

G_MPS2 = 9.81

# Radar range FRAME. AVBridge.cs:3048-3051 measures |leadCenter - egoTransform| —
# centre-to-centre, not bumper-to-bumper. LeadVehicle.OnTriggerEnter (physical
# contact) fired at a reported 4.34-4.64 m in all 11 hill_g2 recordings examined
# on 2026-09-22 (median 4.43). Every gap threshold in ACCController and
# scoring_registry (s0 2.0, EB floor 3.0, collapsed 0.5, near-miss 2.0) is
# therefore INSIDE the lead vehicle's body. ``run_closedloop(radar_range_offset_m=
# RADAR_RANGE_OFFSET_MEASURED_M)`` models the real sensor; the default 0.0 keeps
# the idealised bumper-gap radar the earlier tests were written against.
RADAR_RANGE_OFFSET_MEASURED_M = 4.43
# Unity-like sensor noise for the controllers: AVBridge.cs radarDistanceNoiseSigma 0.15 m / radarRateNoiseSigma
# 0.05 m/s; measured per-frame speed noise 0.02–0.03 m/s. Needed to see the measured-jerk brake cap fire the way
# it does in recordings (37–40 % of approach frames on G2; the noise-free loop gives 0–35 %).
UNITY_NOISE = dict(speed_noise_sigma_mps=0.03, radar_noise_sigma_m=0.15, radar_rate_noise_sigma_mps=0.05)
COLLISION_OVERRIDE_RANGE_M = 0.1      # AVBridge.cs:3070 — what the radar reports on contact

_ACC_OWNER_INACTIVE_STATES = {"", "FREE_FLOW", "DETECTION_LOSS", "CUTOUT"}
_ESTOP_STATES = {"TTC_ESTOP", "COLLAPSED_GAP_STOP"}


# ---------------------------------------------------------------------------
# Config → production controllers
# ---------------------------------------------------------------------------

def load_scenario_config(overlay: str = "config/acc_hill_highway.yaml") -> dict:
    """Merged config exactly as ``start_av_stack.sh --config <overlay>`` sees it."""
    return load_config(str(REPO_ROOT / overlay))


def build_acc_controller(cfg: dict, **param_overrides) -> ACCController:
    params = ACCParams.from_stack_config(cfg)
    for k, v in param_overrides.items():
        setattr(params, k, v)
    return ACCController(params)


def build_longitudinal_controller(cfg: dict, **overrides) -> LongitudinalController:
    """Construct LongitudinalController the way orchestrator.py:440-580 does.

    Ctor parameter names equal the YAML keys except three the orchestrator
    remaps: ``target_speed`` (longitudinal.target_speed), ``max_speed``
    (safety.max_speed) and ``speed_smoothing_alpha`` (longitudinal.speed_smoothing).
    ``max_accel/max_decel/max_jerk`` fall back to trajectory.speed_planner.
    """
    lon = dict(cfg.get("control", {}).get("longitudinal", {}))
    safety = cfg.get("safety", {})
    planner = cfg.get("trajectory", {}).get("speed_planner", {})

    sig = inspect.signature(LongitudinalController.__init__)
    kwargs: Dict[str, object] = {}
    for name in sig.parameters:
        if name == "self":
            continue
        if name in lon:
            kwargs[name] = lon[name]
    kwargs["target_speed"] = lon.get("target_speed", 8.0)
    kwargs["max_speed"] = safety.get("max_speed", 10.0)
    kwargs["speed_smoothing_alpha"] = lon.get("speed_smoothing", 0.6)
    kwargs["max_accel"] = float(lon.get("max_accel", planner.get("max_accel", 2.5)))
    kwargs["max_decel"] = float(lon.get("max_decel", planner.get("max_decel", 3.0)))
    kwargs["max_jerk"] = float(lon.get("max_jerk", planner.get("max_jerk", 2.0)))
    kwargs["max_jerk_min"] = lon.get("max_jerk_min", kwargs["max_jerk"])
    kwargs["max_jerk_max"] = lon.get("max_jerk_max", max(kwargs["max_jerk"], 6.0))
    kwargs.update(overrides)
    return LongitudinalController(**kwargs)


# ---------------------------------------------------------------------------
# Scripted lead vehicle  (mirrors unity/.../SpeedProfiler.cs)
# ---------------------------------------------------------------------------

@dataclass
class LeadProfile:
    """Scripted lead speed v(t), mirroring SpeedProfiler.cs profiles.

    ``hard_brake`` (default): hold ``speed`` until ``brake_at_s``, then decelerate
    at ``decel`` toward ``brake_to``.  SpeedProfiler.cs declares 3.0 m/s²; the
    2026-09-08 G2 recording shows the lead closing at ~1.5 m/s² equivalent
    (range-rate ramp 0.6→9.4 m/s over 6.5 s).  Default to the measured value —
    the milder lead makes any reproduction here conservative.

    ``stop_go``: SpeedProfiler's sinusoid, speed = top·½·(1 − cos 2πt/T).

    ``go_at_s`` (hard_brake only; None = never): from that time the lead leaves again, from rest, at ``go_accel`` up to ``speed``.
    """
    speed: float = 10.0
    brake_at_s: float = 0.0
    decel: float = 1.5
    brake_to: float = 0.0
    kind: str = "hard_brake"
    stop_go_top_speed: float = 8.0
    stop_go_period_s: float = 20.0
    go_at_s: Optional[float] = None
    go_accel: float = 1.5

    def speed_at(self, t: float) -> float:
        if self.kind == "stop_go":
            phase = (t % self.stop_go_period_s) / self.stop_go_period_s
            return self.stop_go_top_speed * 0.5 * (1.0 - math.cos(2.0 * math.pi * phase))
        if self.kind == "constant":
            return self.speed
        if self.go_at_s is not None and t >= self.go_at_s:
            return min(self.speed, self.go_accel * (t - self.go_at_s))
        if t < self.brake_at_s:
            return self.speed
        v = self.speed - self.decel * (t - self.brake_at_s)
        return max(self.brake_to, v)


# ---------------------------------------------------------------------------
# Plant
# ---------------------------------------------------------------------------

@dataclass
class PointMassPlant:
    # 2026-11-08 identification on the sub-stepped player (T-HARNESS-PLANT-REFIT-POST-TYRE; recordings 192037 … 193033 +
    # 214351 / 214632 / 214915 / 215059): throttle gain 10.1 m/s² per unit EFFECTIVE throttle (8.8 … 11.2 across eight tracks,
    # gravity removed, 1-frame lag), brake −5.23·b (linear, the −5·b contract; 1 208 braking frames), actuator lag 70–100 ms
    # (2–3 frames at 35 ms). The September constants (7.0 / 4.5 / 1 frame at 77 ms) were fitted on the limit-cycling tyre in the
    # synthetic time base — `legacy_constants()` keeps them for the reproducers.
    k_throttle: float = 10.1       # m/s² per unit throttle (2026-11-08 player)
    k_brake: float = 5.0           # m/s² per unit brake (2026-11-08 player; Unity brakeDecelMax)
    gravity_gain: float = 1.0      # 1.0 = physical g·sin(grade)
    drag_per_mps: float = 0.0
    actuator_lag_s: float = 0.09   # command → delivered acceleration (a TIME; frames derived from the run's dt)
    # Unity's REAL standstill (T-G2-ROLLBACK-UNSIGNED-SPEED, 2026-11-20): `CarController` holds the car with wheel brake torque only while brakeInput > 0
    # at |v| ≤ brakeHoldSpeed (0.3 m/s); with throttle and brake both 0 a car on a grade ROLLS BACK, and above 0.3 m/s the brake is a deceleration
    # request against the velocity. Off by default (the legacy clamp at 0 below), so every existing reproducer is unchanged.
    unity_brake_hold: bool = False
    brake_hold_speed_mps: float = 0.3
    actuator_lag_frames: Optional[int] = None   # explicit override (legacy tests); None → round(actuator_lag_s / dt), min 1
    # Unity's posted-limit plant (T-UNITY-SPEED-PREVENTION-BAND, 2026-11-08). `speed_clamp_mps`: the hard velocity clamp
    # (CarController L1618, v = min(v, limit) after the step). `prevention_band`: the LEGACY soft governor — throttle × 0.15
    # above 0.90 · limit, 0 above 0.98 · limit (speedPreventionThreshold / Cutoff / ThrottleFactor) — which held a
    # limit-bound car at ≈ 0.975 × limit whatever the controller asked. The player rebuilt 2026-11-08 has the clamp only.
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
        """The September 2026 plant: fitted on recording_20260908_041941 (limit-cycling tyre, synthetic 1/13 s clock)."""
        return cls(k_throttle=kw.pop("k_throttle", 7.0), k_brake=kw.pop("k_brake", 4.5),
                   actuator_lag_frames=kw.pop("actuator_lag_frames", 1), **kw)

    def lag_frames(self, dt: float) -> int:
        if self.actuator_lag_frames is not None:
            return max(0, int(self.actuator_lag_frames))
        return max(1, int(round(self.actuator_lag_s / max(1e-3, float(dt)))))

    def _delayed(self, throttle: float, brake: float, dt: float):
        frames = self.lag_frames(dt)
        if self._buf is None or frames != self._buf_frames:
            old = list(self._buf) if self._buf is not None else []
            n = frames + 1
            # A longer buffer repeats the oldest command it holds (T-HARNESS-LAG-BUFFER-RESIZE): zero-padding it delivered (0, 0) on every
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
                if self.k_throttle * thr <= G_MPS2 * abs(math.sin(grade_rad)) * self.gravity_gain + self.k_brake * brk:
                    self.last_clamp_active = False
                    return 0.0                                                  # wheel brake torque holds the car
            sgn = 1.0 if v > 0.0 else (-1.0 if v < 0.0 else 0.0)
            a = (self.k_throttle * thr
                 - self.k_brake * brk * sgn                                     # the decel request opposes the motion (Unity: −velocity.normalized)
                 - G_MPS2 * math.sin(grade_rad) * self.gravity_gain
                 - self.drag_per_mps * v)
            v_new = v + a * dt
            if sgn != 0.0 and brk > 0.0 and (v_new > 0.0) != (sgn > 0.0) and abs(v_new) < self.k_brake * brk * dt:
                v_new = 0.0                                                     # one step can never reverse the car on the brake alone
            self.last_clamp_active = bool(self.speed_clamp_mps is not None and v_new > self.speed_clamp_mps)
            if self.last_clamp_active:
                v_new = float(self.speed_clamp_mps)
            return float(v_new)
        a = (self.k_throttle * thr
             - self.k_brake * brk
             - G_MPS2 * math.sin(grade_rad) * self.gravity_gain
             - self.drag_per_mps * v)
        v_new = v + a * dt
        self.last_clamp_active = bool(self.speed_clamp_mps is not None and v_new > self.speed_clamp_mps)
        if self.last_clamp_active:
            v_new = float(self.speed_clamp_mps)
        # Legacy assumption (kept for the existing reproducers): the car never rolls back. FALSE in Unity — see unity_brake_hold.
        return max(0.0, v_new)


# ---------------------------------------------------------------------------
# Measured Unity brake maps (T-ACC-BRAKE-ACTUATOR-SATURATION, 2026-11-04)
# ---------------------------------------------------------------------------
# p50 net deceleration (m/s²) by brake INPUT bin (brake input = vehicle/brake_torque / 5000 — the
# CarController.cs reporting scale), flat road, throttle 0.
#
# LEGACY (WheelCollider brakeTorque path, 23 recordings 2026-10-10 .. 11-03): below ~9 m/s the
# actuator saturated at the tyre friction limit at ANY input — brake 0.005–0.02 already gave −3.5
# where the linear plant predicts −0.06; brake 1.0 ≈ −5 at every speed; graded above 9 m/s. The two
# rows are blended linearly over 8–10 m/s; below 3 m/s (no data) the low-speed row is used.
# Verbatim p50s, not smoothed — the low-speed row is flat within noise (−3.0 … −4.3). Kept as the
# reproducer plant for the h6 limit cycle (LegacyBrakeMapPlant).
UNITY_BRAKE_MAP_INPUT_PTS = (0.0, 0.0125, 0.03, 0.055, 0.095, 0.185, 1.0)
UNITY_BRAKE_MAP_LEGACY_DECEL_LOW_SPEED = (0.0, -3.5, -3.0, -4.3, -4.2, -3.2, -5.0)    # 3–9 m/s
UNITY_BRAKE_MAP_LEGACY_DECEL_HIGH_SPEED = (0.0, -0.6, -0.7, -0.95, -1.6, -2.8, -5.0)  # 9–16 m/s
UNITY_BRAKE_MAP_BLEND_SPEED_MPS = (8.0, 10.0)
#
# DECELERATION-REQUEST brake (CarController.brakeAsDecelRequest, player rebuilt 2026-11-04), identified on
# three h6 close-gap runs (recording_20261104_201026/201425/201713, 2 959 braking frames at 3–9 m/s):
# measured p50 −0.04 / −0.08 / −0.14 / −0.22 / −0.37 / −0.45 per bin, applied −0.01 / −0.06 / −0.14 / −0.27 /
# −0.44 / −0.71 — linear, least-squares 5.5 (measured) / 4.9 (applied) m/s² per unit; 1.0 = brakeDecelMax 5.0
# by construction. Speed-independent (ForceMode.Acceleration), so one row. PointMassPlant.k_brake 4.5 is within
# 10 % of the applied gain and is left as calibrated (its time base is the open T-ACC-HARNESS-REAL-DT).
UNITY_BRAKE_MAP_2026_11_04_DECEL = (0.0, -0.08, -0.14, -0.22, -0.37, -0.45, -5.0)
# 2026-11-08 player (sub-stepped tyre; h5 214351 + h6 214632 + g2 214915, 1 208 braking frames at 3–12 m/s, gravity removed):
# measured p50 per bin −0.06 / −0.15 / −0.27 / −0.46 / −1.07, applied −0.07 / −0.14 / −0.26 / −0.44 / −1.04 — linear least
# squares −5.23·b + 0.05. The 11-04 table's −0.45 at 0.12–0.25 was the limit-cycling tyre, not the actuator. This is the table
# `MeasuredBrakeMapPlant` defaults to; it is the −5·b contract within 10 %, so `PointMassPlant(k_brake=5.0)` is equivalent.
UNITY_BRAKE_MAP_2026_11_08_DECEL = (0.0, -0.06, -0.15, -0.27, -0.46, -1.07, -5.0)


def _interp(x: float, xs, ys) -> float:
    if x <= xs[0]:
        return ys[0]
    for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return ys[-1]


@dataclass
class MeasuredBrakeMapPlant(PointMassPlant):
    """``PointMassPlant`` with Unity's MEASURED brake response (table lookup instead of ``-k_brake * b``).

    Throttle, gravity, drag and the actuator lag are unchanged (the throttle side was not
    re-identified). Default tables = the deceleration-request player (2026-11-04), which is linear;
    ``LegacyBrakeMapPlant`` carries the WheelCollider step map on which the h6 limit cycle
    reproduces while the proportional ``PointMassPlant`` follows at jerk 0.2 (the false negative
    that hid T-ACC-BRAKE-ACTUATOR-SATURATION for 25 days).
    """
    input_pts: tuple = UNITY_BRAKE_MAP_INPUT_PTS
    decel_low_speed: tuple = UNITY_BRAKE_MAP_2026_11_08_DECEL
    decel_high_speed: tuple = UNITY_BRAKE_MAP_2026_11_08_DECEL
    blend_speed_mps: tuple = UNITY_BRAKE_MAP_BLEND_SPEED_MPS

    def brake_decel(self, v: float, brake: float) -> float:
        """Net deceleration (≤ 0, m/s²) Unity delivers for brake input ``brake`` at speed ``v``."""
        b = min(1.0, max(0.0, float(brake)))
        if b <= 0.0:
            return 0.0
        lo = _interp(b, self.input_pts, self.decel_low_speed)
        hi = _interp(b, self.input_pts, self.decel_high_speed)
        v0, v1 = self.blend_speed_mps
        w = min(1.0, max(0.0, (v - v0) / (v1 - v0)))     # 0 → low-speed row, 1 → high-speed row
        return lo + (hi - lo) * w

    def step(self, v: float, throttle: float, brake: float, grade_rad: float, dt: float) -> float:
        thr, brk = self._delayed(throttle, brake, dt)
        a = (self.k_throttle * thr
             + self.brake_decel(v, brk)
             - G_MPS2 * math.sin(grade_rad) * self.gravity_gain
             - self.drag_per_mps * v)
        return max(0.0, v + a * dt)


def measured_map_plant_2026_11_04(**kw) -> "MeasuredBrakeMapPlant":
    """The 2026-11-04 player as the harness knew it on 11-04/05: deceleration-request brake table of that day, September
    gains (7.0 / 4.5) and a 1-frame lag — the plant on which the inner-loop (559f68f) and jerk-cap reproducers were anchored
    to Unity 1.56 / 1.94 / 2.29. Kept so those tests keep documenting what they found; production anchors use the 11-08 plant."""
    return MeasuredBrakeMapPlant.legacy_constants(decel_low_speed=UNITY_BRAKE_MAP_2026_11_04_DECEL,
                                                   decel_high_speed=UNITY_BRAKE_MAP_2026_11_04_DECEL, **kw)


@dataclass
class LegacyBrakeMapPlant(MeasuredBrakeMapPlant):
    """The pre-2026-11-04 WheelCollider brake: a step to the friction limit below ~9 m/s. Reproduces the
    h6 close-gap limit cycle (period 2.5 s, brake p95 0.05, 0.4 dips/s — the recording's rate)."""
    decel_low_speed: tuple = UNITY_BRAKE_MAP_LEGACY_DECEL_LOW_SPEED
    decel_high_speed: tuple = UNITY_BRAKE_MAP_LEGACY_DECEL_HIGH_SPEED


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class ClosedLoopResult:
    trace: Dict[str, List] = field(default_factory=lambda: collections.defaultdict(list))
    collided: bool = False
    contact_frame: int = -1

    # -- derived metrics -------------------------------------------------------
    def col(self, name: str) -> List:
        return self.trace[name]

    def states(self) -> List[str]:
        return list(dict.fromkeys(self.col("acc_state_code")))

    def frames_in(self, *states: str) -> int:
        return sum(1 for s in self.col("acc_state_code") if s in states)

    def min_gap(self) -> float:
        """Minimum REPORTED gap (radar frame) — comparable to the sweep's numbers."""
        return min(self.col("radar_fwd_distance_m"))

    def min_true_gap(self) -> float:
        """Minimum TRUE bumper-to-bumper gap; <= 0 means physical contact."""
        return min(self.col("true_bumper_gap_m"))

    def ttc_min(self, min_ego_speed: float = 0.5, min_gap: float = 0.5) -> float:
        """TTC minimum over frames where the number is meaningful.

        Excludes near-standstill and collapsed-gap frames, where gap/range-rate
        degenerates (the raw recording hits 0.80 s at v=0.04 m/s, gap 0.36 m).
        """
        best = math.inf
        for ttc, v, gap, det in zip(self.col("acc_ttc_s"), self.col("speed"),
                                    self.col("radar_fwd_distance_m"), self.col("radar_fwd_detected")):
            if det and v > min_ego_speed and gap > min_gap:
                best = min(best, ttc)
        return best

    def ttc_min_acc_active(self) -> float:
        """TTC minimum the way acc_pipeline_analysis._card3 computes it:
        min over frames with acc_active > 0.5 (finite values)."""
        vals = [ttc for ttc, a in zip(self.col("acc_ttc_s"), self.col("acc_active"))
                if a > 0.5 and math.isfinite(ttc)]
        return min(vals) if vals else math.inf

    def cutout_throttle_frames(self, gap_below_m: float = 15.0) -> int:
        """Frames in CUTOUT where the stack is THROTTLING toward a stopped lead.

        This is the G2 mechanism signature: ACC cuts out below cutout_speed_mps,
        hands ownership to the governor's free-flow target, and the longitudinal
        controller accelerates into a stationary obstacle.
        """
        n = 0
        for st, thr, gap, v_lead in zip(self.col("acc_state_code"), self.col("throttle"),
                                        self.col("radar_fwd_distance_m"), self.col("lead_speed")):
            if st == "CUTOUT" and thr > 0.0 and gap < gap_below_m and v_lead < 0.1:
                n += 1
        return n

    def summary(self) -> str:
        return (f"frames={len(self.col('speed'))} states={self.states()} "
                f"min_gap={self.min_gap():.2f}m true_min_gap={self.min_true_gap():.2f}m ttc_min={self.ttc_min():.2f}s "
                f"estop_frames={self.frames_in(*_ESTOP_STATES)} "
                f"eb_frames={self.frames_in('EMERGENCY_BRAKE')} "
                f"cutout_throttle_frames={self.cutout_throttle_frames()} "
                f"collided={self.collided}")


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------

def run_closedloop(
    *,
    cfg: dict,
    lead: LeadProfile,
    grade_rad: float = 0.0,
    grade_profile: Optional[Callable[[float], float]] = None,   # ego station (m) → road grade (rad); None → the constant grade_rad
    station0_m: float = 0.0,               # the ego's station at t = 0 (what grade_profile is first called with)
    ego_speed0: float = 0.0,
    gap0: float = 15.0,
    free_flow_target: float = 12.0,
    free_flow_profile: Optional[Callable[[float], float]] = None,   # ego station (m) → free-flow target (m/s); None → the constant free_flow_target
    n_frames: int = 400,
    dt: float = FRAME_DT_MEASURED_S,
    dt_pattern: Optional[tuple] = None,    # per-frame dt sequence, e.g. FRAME_DT_PATTERN_ASLEEP (34 / 70 ms alternating); None → constant dt
    acc_dt: Optional[float] = None,        # None → 1/30 unless cfg acc.use_measured_dt (T-ACC-DT-HARDCODE)
    plant: Optional[PointMassPlant] = None,
    acc: Optional[ACCController] = None,
    longitudinal: Optional[LongitudinalController] = None,
    planned_accel: float = 0.0,
    planned_accel_profile: Optional[Callable[[float], float]] = None,   # ego station (m) → the planner's reference accel (m/s²) on planner-owned frames; None → planned_accel
    radar_detect_fn: Optional[Callable[[int, float], bool]] = None,
    stop_on_collision: bool = True,
    radar_range_offset_m: float = RADAR_RANGE_OFFSET_MEASURED_M,
    contact_frames_after: int = 40,
    route_positive_idm_accel: Optional[bool] = None,  # None → cfg acc_idm_accel_routing_positive (T-ACC-EQ-BIAS probe)
    speed_noise_sigma_mps: float = 0.0,      # measured-speed noise seen by the controllers (Unity ≈ 0.02–0.03 per frame)
    radar_noise_sigma_m: float = 0.0,        # AVBridge.cs radarDistanceNoiseSigma = 0.15
    radar_rate_noise_sigma_mps: float = 0.0, # AVBridge.cs radarRateNoiseSigma   = 0.05
    rng_seed: int = 7,
) -> ClosedLoopResult:
    """Run the ACC longitudinal stack against a scripted lead.

    ``radar_detect_fn(frame, gap) -> bool`` can inject dropouts; default is
    perfect detection inside ``acc.detection_range_m``.

    ``gap`` is always the TRUE bumper-to-bumper gap. ``radar_range_offset_m`` is
    added to what the radar reports (Unity's centre-to-centre frame, measured
    4.43 m); on contact (true gap <= 0) the radar reports
    ``COLLISION_OVERRIDE_RANGE_M`` like AVBridge.cs does, the lead stops, and the
    run continues for ``contact_frames_after`` frames so post-contact behaviour
    is visible. The production ``ForwardRadarSensor`` subtracts
    ``cfg["acc"]["radar_range_offset_m"]`` — pass a cfg with 0.0 to model the
    pre-2026-09-22 stack, or ``radar_range_offset_m=0.0`` for an idealised radar.
    """
    acc_cfg = cfg.get("acc", {})
    lon_cfg = cfg.get("control", {}).get("longitudinal", {})
    safety_cfg = cfg.get("safety", {})
    if acc_dt is None:
        acc_dt = dt if bool(acc_cfg.get("use_measured_dt", False)) else ACC_DT_PRODUCTION_S

    sensor = ForwardRadarSensor(gap_alpha=float(acc_cfg.get("gap_alpha", 0.30)),
                                rate_alpha=float(acc_cfg.get("rate_alpha", 0.20)),
                                range_offset_m=float(acc_cfg.get("radar_range_offset_m", 0.0)))
    acc = acc or build_acc_controller(cfg)
    lon = longitudinal or build_longitudinal_controller(cfg)
    plant = plant or PointMassPlant()

    detection_range = float(acc_cfg.get("detection_range_m", 60.0))
    release_speed = float(safety_cfg.get("emergency_stop_release_speed", 0.2))

    # orchestrator.py:8560 routing flags + VehicleController.compute_control kwargs
    routing_enabled = bool(lon_cfg.get("acc_idm_accel_routing_enabled", False))
    routing_shadow = bool(lon_cfg.get("acc_idm_accel_routing_shadow_mode", True))
    relax_enabled = bool(lon_cfg.get("acc_idm_accel_routing_emergency_relax_in_estate", False))
    relax_decel_floor = float(lon_cfg.get("acc_idm_accel_routing_emergency_decel_floor", -3.0))
    relax_jerk_max = float(lon_cfg.get("acc_idm_accel_routing_emergency_jerk_max", 4.0))
    b1_bypass = bool(lon_cfg.get("acc_idm_accel_routing_b1_hard_brake_bypass", False))
    floor_mode = str(lon_cfg.get("acc_idm_accel_floor_mode", "off"))
    floor_states = tuple(lon_cfg.get("acc_idm_accel_floor_states", ()) or ())
    floor_min_neg = float(lon_cfg.get("acc_idm_accel_floor_min_negative", 0.0))

    res = ClosedLoopResult()
    tr = res.trace
    _rng = __import__('numpy').random.default_rng(rng_seed)

    v = float(ego_speed0)
    gap = float(gap0)
    station = float(station0_m)
    estop_latched = False
    t = 0.0

    _dt_nominal = float(dt)
    for i in range(n_frames):
        dt = float(dt_pattern[i % len(dt_pattern)]) if dt_pattern else _dt_nominal
        v_lead = lead.speed_at(t)
        if grade_profile is not None:
            grade_rad = float(grade_profile(station))       # the grade under the car: controller feed-forward and plant read the same value
        if planned_accel_profile is not None:
            planned_accel = float(planned_accel_profile(station))      # the profile's own v·dv/ds — what the production planner feeds forward on its frames
        if free_flow_profile is not None:
            free_flow_target = float(free_flow_profile(station))   # the planner's curve-capped profile AT THE CAR: IDM's v0 and the resolver's governor
                                                                    # target read the same value, as in orchestrator.py:10691 (T-ACC-CURVE-OWNER-WITH-LEAD-UNTESTED)

        # ── radar (centre-to-centre frame + collision override) ─────────────
        if res.collided:
            v_lead = 0.0                                    # LeadVehicle.StopMovement()
            reported = COLLISION_OVERRIDE_RANGE_M
            detected = True
        else:
            reported = gap + radar_range_offset_m
            detected = 0.0 < reported <= detection_range
            if radar_detect_fn is not None:
                detected = detected and bool(radar_detect_fn(i, gap))
        rr_raw = 0.0 if res.collided else v - v_lead                       # + = closing
        if radar_noise_sigma_m > 0.0 and detected and not res.collided:
            reported = max(0.1, reported + float(_rng.normal(0.0, radar_noise_sigma_m)))
        if radar_rate_noise_sigma_mps > 0.0 and detected and not res.collided:
            rr_raw = rr_raw + float(_rng.normal(0.0, radar_rate_noise_sigma_mps))
        raw = {
            "radar_fwd_detected": detected,
            "radar_fwd_distance_m": reported,
            "radar_fwd_range_rate_mps": rr_raw,
            "radar_fwd_snr": 1.0,
        }
        reading = sensor.read_frame(raw)

        # ── measured speed (the controllers never see the true state) ───────
        v_meas = abs(v) + (float(_rng.normal(0.0, speed_noise_sigma_mps)) if speed_noise_sigma_mps > 0.0 else 0.0)   # Unity reports |v|
        v_meas = max(0.0, v_meas)

        # ── ACC (note: production steps this with a fixed 1/30 s) ───────────
        out = acc.compute_target_speed(ego_speed=v_meas, free_flow_target=free_flow_target,
                                       reading=reading, dt=acc_dt)
        state = out.state.value

        # ── single-owner resolver  (orchestrator.py:9927) ───────────────────
        final_target = free_flow_target
        owner = "speed_governor"
        acc_state_active = state not in _ACC_OWNER_INACTIVE_STATES
        if acc_state_active or out.request_estop:
            final_target = min(free_flow_target, max(0.0, out.target_speed))
            owner = "acc"
        if out.request_estop:
            final_target = 0.0
            owner = "acc_collapsed_gap_stop" if state == "COLLAPSED_GAP_STOP" else "acc_ttc_estop"
            estop_latched = True

        # ── IDM → reference_accel routing  (orchestrator.py:8560) ───────────
        _pos_ok = (bool(lon_cfg.get("acc_idm_accel_routing_positive", False))
                   if route_positive_idm_accel is None else bool(route_positive_idm_accel))
        route_idm = (routing_enabled and not routing_shadow and bool(out.acc_active)
                     and (out.idm_accel_mps2 < 0.0 or _pos_ok))
        reference_accel = out.idm_accel_mps2 if route_idm else planned_accel

        # ── longitudinal controller  (VehicleController.compute_control) ────
        lon.rolling_back = bool(v < -0.05)                 # the orchestrator's signed-speed flag (always False on the legacy plant: v ≥ 0)
        throttle, brake = lon.compute_control(
            current_speed=v_meas,
            reference_velocity=final_target,
            dt=dt,
            reference_accel=reference_accel,
            current_curvature=0.0,
            min_speed_floor=None,
            grade_rad=grade_rad,
            acc_state_code=state,
            emergency_relax_enabled=relax_enabled,
            emergency_decel_floor=relax_decel_floor,
            emergency_jerk_max=relax_jerk_max,
            idm_accel_mps2=out.idm_accel_mps2,
            acc_idm_accel_floor_mode=floor_mode,
            acc_idm_accel_floor_states=floor_states,
            acc_idm_accel_floor_min_negative=floor_min_neg,
        )
        accel_cmd_raw = float(getattr(lon, "last_accel_cmd_raw", float("nan")))
        jerk_capped = bool(getattr(lon, "last_jerk_capped", False))

        # ── safety clip  (orchestrator.py:9445-9530) ────────────────────────
        if estop_latched and v <= release_speed:
            estop_latched = False
        forced = None
        if estop_latched and v > release_speed:
            forced = "estop_latch"
        elif b1_bypass and state == "EMERGENCY_BRAKE":
            forced = "b1_bypass"
        if forced:
            throttle, brake = 0.0, 1.0

        # ── record (HDF5 names) ─────────────────────────────────────────────
        tr["t"].append(t)
        tr["speed"].append(v)
        tr["lead_speed"].append(v_lead)
        tr["free_flow_target_mps"].append(free_flow_target)
        tr["road_grade"].append(grade_rad)
        tr["ego_station_m"].append(station)
        tr["radar_fwd_detected"].append(detected)
        tr["radar_fwd_distance_m"].append(reported)
        tr["true_bumper_gap_m"].append(gap)
        tr["radar_fwd_range_rate_mps"].append(v - v_lead)
        tr["acc_state_code"].append(state)
        tr["acc_active"].append(out.acc_active)
        tr["acc_target_speed_mps"].append(out.target_speed)
        tr["acc_idm_accel_mps2"].append(out.idm_accel_mps2)
        tr["acc_ttc_s"].append(out.ttc_s)
        tr["acc_request_estop"].append(out.request_estop)
        tr["target_speed_final"].append(final_target)
        tr["final_longitudinal_owner_code"].append(owner)
        tr["reference_accel_source"].append("acc_idm" if route_idm else "planner")
        tr["longitudinal_accel_cmd_raw"].append(accel_cmd_raw)
        tr["longitudinal_jerk_capped"].append(jerk_capped)
        tr["throttle"].append(throttle)
        tr["brake"].append(brake)
        tr["safety_override"].append(forced or "")

        # ── plant ───────────────────────────────────────────────────────────
        v_next = plant.step(v, throttle, brake, grade_rad, dt)
        gap_next = gap + (v_lead - 0.5 * (v + v_next)) * dt
        if gap_next <= 0.0 and not res.collided:
            res.collided = True
            res.contact_frame = i
        if res.collided:
            gap_next = max(0.0, gap_next)
            if stop_on_collision and i >= res.contact_frame + contact_frames_after:
                v, gap, t = v_next, gap_next, t + dt
                break
        station += 0.5 * (v + v_next) * dt
        v, gap, t = v_next, gap_next, t + dt

    return res


# ---------------------------------------------------------------------------
# Scenario shortcuts
# ---------------------------------------------------------------------------

def run_g2_from_brake_onset(cfg: Optional[dict] = None, **kw) -> ClosedLoopResult:
    """hill_g2_stop_on_grade from the instant the lead begins braking.

    Initial state is the recorded onset in recording_20260908_041941.h5 frame
    210: ego 10.2 m/s, gap 58.6 m, lead 10 m/s, grade 0.050.  Starting here
    skips ~23 s of startup and keeps the test under a second.
    """
    cfg = cfg or load_scenario_config("config/acc_hill_highway.yaml")
    params = dict(
        cfg=cfg,
        lead=LeadProfile(speed=10.0, brake_at_s=0.0, decel=1.5, brake_to=0.0),
        grade_rad=0.050,
        ego_speed0=10.2,
        gap0=58.6,
        free_flow_target=12.0,
        n_frames=int(40.0 / FRAME_DT_MEASURED_S),
    )
    params.update(kw)
    return run_closedloop(**params)


def run_g2_from_rest(cfg: Optional[dict] = None, **kw) -> ClosedLoopResult:
    """Full scenario: ego from rest 15 m behind a 10 m/s lead that brakes later.

    Used as a plant self-consistency check — the real run reached ~58 m gap by
    the time the lead braked.
    """
    cfg = cfg or load_scenario_config("config/acc_hill_highway.yaml")
    params = dict(
        cfg=cfg,
        lead=LeadProfile(speed=10.0, brake_at_s=23.0, decel=1.5, brake_to=0.0),
        grade_rad=0.050,
        ego_speed0=0.0,
        gap0=15.0,
        free_flow_target=12.0,
        n_frames=int(65.0 / FRAME_DT_MEASURED_S),
    )
    params.update(kw)
    return run_closedloop(**params)


def run_h5_stop_go(cfg: Optional[dict] = None, **kw) -> ClosedLoopResult:
    """highway_h5_stop_go: flat highway_65, lead sinusoid 0↔8 m/s over 20 s,
    17 m initial gap, ego target 15 m/s.  Sweep verdict on 2026-09-08: PASS 100.0
    — this scenario is the harness's known-GOOD calibration point.
    """
    cfg = cfg or load_scenario_config("config/acc_highway.yaml")
    params = dict(
        cfg=cfg,
        lead=LeadProfile(kind="stop_go", stop_go_top_speed=8.0, stop_go_period_s=20.0),
        grade_rad=0.0,
        ego_speed0=0.0,
        gap0=17.0,
        free_flow_target=15.0,
        n_frames=int(60.0 / FRAME_DT_MEASURED_S),
    )
    params.update(kw)
    return run_closedloop(**params)

def run_h6_close_gap(cfg: Optional[dict] = None, **kw) -> ClosedLoopResult:
    """highway_h6_close_gap: flat highway_65, lead CONSTANT 5 m/s, ego from rest 22 m behind
    (the scenario spawns 25 m centre-to-centre), ego target 15 m/s, 120 s.  Sweep 2026-11-03:
    LongitudinalComfort 93.9 on a 7.2 m/s³ following-jerk P95 — a 3 s speed limit cycle
    3.3 ↔ 6.3 m/s around the lead driven by brake inputs of 0.03–0.05 (T-ACC-BRAKE-
    ACTUATOR-SATURATION).  Pass ``plant=LegacyBrakeMapPlant()`` to reproduce it; the
    proportional plant and the re-identified ``MeasuredBrakeMapPlant`` (2026-11-04 player) do
    not — Unity confirmed 0 dips / jerk 2.1–2.3 on three runs after the rebuild.
    """
    cfg = cfg or load_scenario_config("config/acc_highway.yaml")
    params = dict(
        cfg=cfg,
        lead=LeadProfile(kind="constant", speed=5.0),
        grade_rad=0.0,
        ego_speed0=0.0,
        gap0=22.0,
        free_flow_target=15.0,
        n_frames=int(120.0 / FRAME_DT_MEASURED_S),
    )
    params.update(kw)
    return run_closedloop(**params)


def run_corridor_brake_to_stop(cfg: Optional[dict] = None, *, cadence: str = "asleep", **kw) -> ClosedLoopResult:
    """C5 (2026-11-29, O2), `i79_nb_km3_c5_brake_to_stop`: the I-79 km 3 descent (−2.9 %), ego from rest 30 m centre-to-centre behind a
    10 m/s lead that brakes at 3 m/s² to a STOP at 45 s, ego target 12 m/s, 90 s, on the corridor overlay. ``cadence`` picks the frame
    pattern the two display modes produce (``"awake"``: regular 50 ms; ``"asleep"``: alternating 34 / 70 ms).

    An upper bound on the approach, not a prediction: the deepest IDM demand here is −1.48 (awake) / −1.84 m/s² (asleep) where Unity's
    probes of 2026-11-27 (18:11 / 18:15) read −1.29 in both modes with TTC min 3.15 / 3.11 s. What this twin certifies is the ordering —
    no contact, no e-stop, TTC above the gate, the car at rest behind the lead — on a spec harder than the one Unity drove.
    """
    cfg = cfg or load_scenario_config("config/acc_corridor.yaml")
    awake = cadence == "awake"
    mean_dt = FRAME_DT_AWAKE_S if awake else sum(FRAME_DT_PATTERN_ASLEEP) / 2.0
    params = dict(
        cfg=cfg,
        lead=LeadProfile(speed=10.0, brake_at_s=45.0, decel=3.0, brake_to=0.0),
        grade_rad=-0.029,
        ego_speed0=0.0,
        gap0=30.0 - RADAR_RANGE_OFFSET_MEASURED_M,
        free_flow_target=12.0,
        n_frames=int(90.0 / mean_dt),
        dt=mean_dt,
        dt_pattern=None if awake else FRAME_DT_PATTERN_ASLEEP,
    )
    params.update(kw)
    return run_closedloop(**params)


def track_grade_profile(track_yaml: str) -> Callable[[float], float]:
    """Station (m) → road grade (rad) from a track YAML's segments: piecewise constant, as the file declares it. Past the last segment the
    last grade holds."""
    import bisect
    import yaml
    doc = yaml.safe_load((REPO_ROOT / track_yaml).read_text())
    ends: List[float] = []
    grades: List[float] = []
    s = 0.0
    for seg in doc["segments"]:        # the same plan-view lengths the orchestrator's `_track_grade_table` is built from
        if str(seg.get("type", "straight")).strip().lower() == "arc":
            s += abs(float(seg["radius"])) * math.radians(abs(float(seg.get("angle_deg", seg.get("angle", 0.0)))))
        else:
            s += float(seg.get("length", 0.0) or 0.0)
        ends.append(s)
        grades.append(math.atan(float(seg.get("grade", 0.0) or 0.0)))

    def grade_at(station_m: float) -> float:
        return grades[min(bisect.bisect_right(ends, station_m), len(grades) - 1)]

    return grade_at


CORRIDOR_STEADY_FOLLOW_YAML = "tracks/scenarios/i79_nb_km37_c6_steady_follow_blocked.yml"
CORRIDOR_STEADY_FOLLOW_LEAD_MPS = 8.0


def curve_cap_profile(*, cruise_mps: float = 12.0, cap_mps: float = 6.86, s_curve_m: float = 300.0, arc_length_m: float = 62.8,
                      a_brake_mps2: float = 1.8, a_accel_mps2: float = 2.0) -> Callable[[float], float]:
    """A straight-road velocity profile with ONE curve cap, in station — the VelocityProfiler's two passes by hand (T-ACC-CURVE-OWNER-WITH-LEAD-UNTESTED,
    2026-12-01): the backward pass brakes at `a_brake_mps2` into `cap_mps` at `s_curve_m` (the R40 arc of `s_loop` at 0.12 g reads 6.86 m/s), holds it
    for `arc_length_m`, and the forward pass accelerates out at `a_accel_mps2` (`trajectory.velocity_profiler.a_lon_brake_mps2` / `a_lon_accel_mps2`)."""
    s_end = s_curve_m + arc_length_m
    def at(s: float) -> float:
        if s < s_curve_m:
            return min(cruise_mps, math.sqrt(cap_mps ** 2 + 2.0 * a_brake_mps2 * (s_curve_m - s)))
        if s <= s_end:
            return cap_mps
        return min(cruise_mps, math.sqrt(cap_mps ** 2 + 2.0 * a_accel_mps2 * (s - s_end)))
    return at


def curve_cap_accel_profile(*, cruise_mps: float = 12.0, cap_mps: float = 6.86, s_curve_m: float = 300.0, arc_length_m: float = 62.8,
                            a_brake_mps2: float = 1.8, a_accel_mps2: float = 2.0) -> Callable[[float], float]:
    """The companion of `curve_cap_profile`: its v·dv/ds — −a_brake on the brake pass, 0 on the cap and at cruise, +a_accel on the way out."""
    v_at = curve_cap_profile(cruise_mps=cruise_mps, cap_mps=cap_mps, s_curve_m=s_curve_m, arc_length_m=arc_length_m, a_brake_mps2=a_brake_mps2, a_accel_mps2=a_accel_mps2)
    s_end = s_curve_m + arc_length_m
    def at(s: float) -> float:
        if s < s_curve_m:
            return -a_brake_mps2 if v_at(s) < cruise_mps else 0.0
        if s <= s_end:
            return 0.0
        return a_accel_mps2 if v_at(s) < cruise_mps else 0.0
    return at


def run_curve_cap_with_lead(cfg: Optional[dict] = None, *, cadence: str = "asleep", lead_speed: Optional[float] = 12.0, gap0: float = 60.0,
                            duration_s: float = 50.0, **kw) -> ClosedLoopResult:
    """T-ACC-CURVE-OWNER-WITH-LEAD-UNTESTED (2026-12-01): the car at its 12 m/s cruise behind a lead that holds 12 m/s THROUGH a curve the ego's
    0.12 g budget caps at 6.86 m/s (`curve_cap_profile`, the cap at station 300 m). Behind the lead the frames are IDM-owned: the resolver hands
    min(profile, IDM target) to the controller and routes IDM's acceleration, and the outer speed loop is bypassed — so the curve deceleration is
    whatever IDM's free-road term a·(1 − (v/v0)⁴) delivers as v0 falls along the profile. `lead_speed=None` runs the same profile with no lead
    (planner-owned frames, with the profile's own v·dv/ds as the planner's reference acceleration — `curve_cap_accel_profile` — so the free car
    runs the production outer loop with the feed-forward the production planner gives it).
    On the corridor overlay (the base car with ACC on). ``cadence`` as in ``run_corridor_brake_to_stop``."""
    cfg = cfg or load_scenario_config("config/acc_corridor.yaml")
    awake = cadence == "awake"
    mean_dt = FRAME_DT_AWAKE_S if awake else sum(FRAME_DT_PATTERN_ASLEEP) / 2.0
    params = dict(
        cfg=cfg,
        lead=LeadProfile(speed=float(lead_speed if lead_speed is not None else 12.0), kind="constant"),
        free_flow_profile=kw.pop("free_flow_profile", curve_cap_profile()),
        planned_accel_profile=kw.pop("planned_accel_profile", curve_cap_accel_profile()),
        ego_speed0=12.0,
        gap0=gap0,
        free_flow_target=12.0,
        n_frames=int(duration_s / mean_dt),
        dt=mean_dt,
        dt_pattern=None if awake else FRAME_DT_PATTERN_ASLEEP,
        radar_detect_fn=(lambda i, g: False) if lead_speed is None else None,
    )
    params.update(kw)
    return run_closedloop(**params)


def run_corridor_steady_follow_rolling(cfg: Optional[dict] = None, *, cadence: str = "asleep", **kw) -> ClosedLoopResult:
    """C6 (2026-11-30, O2), `i79_nb_km37_c6_steady_follow_blocked`: the I-79 km 37 rolling section read from the scenario file itself —
    −3.7 % descent, the sag, then the +2.95 % climb — ego from rest at station 10 m, 30 m centre-to-centre behind a constant 8 m/s lead,
    ego target 12 m/s, 120 s, on the corridor overlay. ``cadence`` picks the frame pattern as in ``run_corridor_brake_to_stop``.

    Longitudinal only: the lane-0 actor that keeps the car behind its lead in Unity, the arcs and the radar's lane assignment are not in it.
    What it certifies is the gap loop on a grade that changes sign under the car. It also sized the scenario: a 10 m/s lead is not caught
    until station ≈ 550 m (past the sag), an 8 m/s lead by ≈ 222 m.
    """
    cfg = cfg or load_scenario_config("config/acc_corridor.yaml")
    awake = cadence == "awake"
    mean_dt = FRAME_DT_AWAKE_S if awake else sum(FRAME_DT_PATTERN_ASLEEP) / 2.0
    params = dict(
        cfg=cfg,
        lead=LeadProfile(speed=CORRIDOR_STEADY_FOLLOW_LEAD_MPS, kind="constant"),
        grade_profile=track_grade_profile(CORRIDOR_STEADY_FOLLOW_YAML),
        station0_m=10.0,
        ego_speed0=0.0,
        gap0=30.0 - RADAR_RANGE_OFFSET_MEASURED_M,
        free_flow_target=12.0,
        n_frames=int(120.0 / mean_dt),
        dt=mean_dt,
        dt_pattern=None if awake else FRAME_DT_PATTERN_ASLEEP,
    )
    params.update(kw)
    return run_closedloop(**params)


def run_corridor_stop_then_go(cfg: Optional[dict] = None, *, cadence: str = "asleep", grade_rad: float = -0.029, **kw) -> ClosedLoopResult:
    """T-ACC-STANDSTILL-GAP-CREEP (2026-11-29): the restart the standstill launch admission must not block. C5's approach on the corridor
    overlay, but the lead brakes at 20 s to a stop, STANDS, and leaves again at 1.5 m/s² from 45 s; 75 s, on Unity's real standstill plant.

    Harness-only evidence: no Unity scenario brings the ego back into the hold band behind a lead that later departs (H5's and C2's
    leads never let it stop), so the restart delay this twin reads has no Unity anchor.
    """
    cfg = cfg or load_scenario_config("config/acc_corridor.yaml")
    awake = cadence == "awake"
    mean_dt = FRAME_DT_AWAKE_S if awake else sum(FRAME_DT_PATTERN_ASLEEP) / 2.0
    params = dict(
        cfg=cfg,
        lead=LeadProfile(speed=10.0, brake_at_s=20.0, decel=3.0, brake_to=0.0, go_at_s=45.0, go_accel=1.5),
        grade_rad=grade_rad,
        ego_speed0=0.0,
        gap0=30.0 - RADAR_RANGE_OFFSET_MEASURED_M,
        free_flow_target=12.0,
        n_frames=int(75.0 / mean_dt),
        dt=mean_dt,
        dt_pattern=None if awake else FRAME_DT_PATTERN_ASLEEP,
        acc_dt=ACC_DT_PRODUCTION_S,
        plant=PointMassPlant(unity_brake_hold=True),
    )
    params.update(kw)
    return run_closedloop(**params)


@dataclass
class ProfileHoldResult:
    """Speed-hold run with no lead: the planner at target hands the controller reference_accel 0."""
    t: List[float]
    v: List[float]
    throttle: List[float]
    brake: List[float]
    a_speed: List[float]
    v_ref: float
    integral: List[float] = field(default_factory=list)       # outer-loop integral state (anti-windup check at a clamp)
    clamp_active: List[bool] = field(default_factory=list)    # plant hard clamp fired this step

    def steady_ratio(self, settle_s: float = 8.0) -> float:
        """Median v / v_ref after settle_s (the posted-limit plant reads 0.975 with the legacy band, 1.00 clamp-only)."""
        sel = sorted(vv / self.v_ref for tt, vv in zip(self.t, self.v) if tt >= settle_s)
        return sel[len(sel) // 2] if sel else float("nan")

    def steady_std(self, settle_s: float = 8.0) -> float:
        import statistics
        sel = [vv for tt, vv in zip(self.t, self.v) if tt >= settle_s]
        return statistics.pstdev(sel) if len(sel) > 1 else float("nan")

    def steady_error(self, settle_s: float = 8.0) -> float:
        """Median (v − v_ref) after settle_s."""
        sel = [vv - self.v_ref for tt, vv in zip(self.t, self.v) if tt >= settle_s]
        sel.sort()
        return sel[len(sel) // 2] if sel else float("nan")

    def command_duty(self, settle_s: float = 8.0, eps: float = 0.01) -> Tuple[float, float]:
        n = 0; th = 0; br = 0
        for tt, a, b in zip(self.t, self.throttle, self.brake):
            if tt < settle_s:
                continue
            n += 1; th += int(a > eps); br += int(b > eps)
        return (th / max(1, n), br / max(1, n))


def run_profile_hold(cfg: Optional[dict] = None, *, v_ref: float = 5.6, v0: Optional[float] = None,
                     drag_mps2: float = 0.1, grade_rad: float = 0.0, T: float = 20.0,
                     dt: float = FRAME_DT_MEASURED_S, plant: Optional[PointMassPlant] = None,
                     speed_noise_sigma_mps: float = 0.0, seed: int = 0, **lon_overrides) -> ProfileHoldResult:
    """T-LONG-ARC-SPEED-SHORTFALL (2026-11-07): hold the profile speed on an arc with constant drag (cornering / rolling
    resistance, 0.05–0.3 m/s² on s_loop R40 / hairpin R13), no lead, planner at target → reference_accel = 0. The legacy
    speed-error bias (0.12 × 0.35 = 0.042 m/s² per m/s, under the 0.05 deadband) leaves the car where the entry braking
    put it; the outer PI (speed_loop_mode closed_pi) closes it. `drag_mps2` is applied at v_ref and scales with v."""
    cfg = cfg or load_scenario_config("config/acc_highway.yaml")
    lon = build_longitudinal_controller(cfg, **lon_overrides)
    lon.max_speed = max(float(lon.max_speed), v_ref + 5.0)
    plant = plant or PointMassPlant(drag_per_mps=(drag_mps2 / max(0.1, v_ref)))
    import random as _random
    rng = _random.Random(seed)
    v = float(v_ref - 0.2) if v0 is None else float(v0)
    out = ProfileHoldResult(t=[], v=[], throttle=[], brake=[], a_speed=[], v_ref=float(v_ref))
    n = int(T / dt)
    for k in range(n):
        v_meas = max(0.0, v + (float(rng.gauss(0.0, speed_noise_sigma_mps)) if speed_noise_sigma_mps > 0.0 else 0.0))
        throttle, brake = lon.compute_control(current_speed=v_meas, reference_velocity=v_ref, dt=dt,
                                              reference_accel=0.0, current_curvature=0.025, grade_rad=grade_rad,
                                              acc_state_code="ACC_INACTIVE")
        out.t.append(k * dt); out.v.append(v); out.throttle.append(float(throttle)); out.brake.append(float(brake))
        out.a_speed.append(float(getattr(lon, "last_speed_loop_accel_mps2", float("nan"))))
        out.integral.append(float(getattr(lon, "_speed_loop_integral", 0.0)))
        v = plant.step(v, throttle, brake, grade_rad, dt)
        out.clamp_active.append(bool(getattr(plant, "last_clamp_active", False)))
    return out


def following_metrics(res: ClosedLoopResult, settle_s: float = 30.0) -> dict:
    """Steady-following numbers comparable to the scorer and the h6 diagnosis.

    ``jerk_p95`` is ``drive_summary_core.acc_rate_metrics`` (uniform grid, the production
    gate's method) over ACC-active frames; ``speed_mean/std/p2p`` and ``brake_p95`` are
    taken after ``settle_s`` so the approach phase is excluded; ``cycle_period_s`` is the
    mean spacing of speed-minimum crossings below ``speed_mean`` (0.0 when there is no cycle).
    """
    from tools.drive_summary_core import acc_rate_metrics  # local: heavy import
    import statistics
    t = res.col("t"); v = res.col("speed"); a = res.col("longitudinal_accel_cmd_raw")
    act = res.col("acc_active"); brk = res.col("brake")
    idx = [i for i, on in enumerate(act) if on]
    jerk = acc_rate_metrics([t[i] for i in idx], [v[i] for i in idx], [a[i] for i in idx], grid="uniform")
    sl = [i for i in idx if t[i] >= settle_s]
    vs = [v[i] for i in sl]; bs = sorted(brk[i] for i in sl)
    out = {"jerk_p95": float(jerk["jerk_p95_filtered"]), "frames": len(sl)}
    if len(vs) < 10:
        out.update(speed_mean=float("nan"), speed_std=float("nan"), speed_p2p=float("nan"),
                   brake_p95=float("nan"), cycle_period_s=0.0)
        return out
    mean = statistics.fmean(vs)
    out.update(speed_mean=mean, speed_std=statistics.pstdev(vs), speed_p2p=max(vs) - min(vs),
               brake_p95=bs[int(0.95 * (len(bs) - 1))])
    # local minima more than 0.3 m/s under the mean → one per cycle
    mins = [t[i] for k, i in enumerate(sl[1:-1], 1)
            if v[i] < v[sl[k - 1]] and v[i] <= v[sl[k + 1]] and v[i] < mean - 0.3]
    out["cycle_period_s"] = (mins[-1] - mins[0]) / (len(mins) - 1) if len(mins) >= 3 else 0.0
    out["dips"] = len(mins)
    return out



def print_trace(res: ClosedLoopResult, every: int = 3, start: int = 0, stop: Optional[int] = None) -> None:
    """Debug printer with the same columns as the recording dump."""
    tr = res.trace
    n = len(tr["speed"]); stop = n if stop is None else min(stop, n)
    print(f"{'fr':>4} {'t':>6} {'v':>5} {'vl':>5} {'gap':>6} {'rr':>5} {'ttc':>6} {'state':<18} "
          f"{'acc_ts':>6} {'idm':>6} {'final':>6} {'owner':<16} {'a_raw':>6} {'thr':>5} {'brk':>5} ovr")
    for i in range(start, stop, every):
        print(f"{i:4d} {tr['t'][i]:6.2f} {tr['speed'][i]:5.2f} {tr['lead_speed'][i]:5.2f} "
              f"{tr['radar_fwd_distance_m'][i]:6.2f} {tr['radar_fwd_range_rate_mps'][i]:5.2f} "
              f"{min(tr['acc_ttc_s'][i], 99):6.2f} {tr['acc_state_code'][i]:<18} "
              f"{tr['acc_target_speed_mps'][i]:6.2f} {tr['acc_idm_accel_mps2'][i]:6.2f} "
              f"{tr['target_speed_final'][i]:6.2f} {tr['final_longitudinal_owner_code'][i]:<16} "
              f"{tr['longitudinal_accel_cmd_raw'][i]:6.2f} {tr['throttle'][i]:5.2f} {tr['brake'][i]:5.2f} "
              f"{tr['safety_override'][i]}")


if __name__ == "__main__":  # exploratory: python3 tests/acc_closedloop_harness.py
    import logging
    logging.disable(logging.WARNING)
    r = run_g2_from_brake_onset()
    print(r.summary())
    print_trace(r, every=4)
