"""
Adaptive Cruise Control (ACC) longitudinal controller.

Uses the Intelligent Driver Model (IDM) to maintain a safe following gap
at the ego vehicle's target speed.

State machine (6 states, evaluated in priority order each frame):
  1. TTC_ESTOP       — TTC < 1.5s → fires emergency_stop(), overrides everything
  2. EMERGENCY_BRAKE — gap < 1.5×v AND closing (> emergency_brake_min_closing_mps) → hard -4.0 m/s² override
  3. CUTOUT          — ego_speed < cutout_speed_mps → disengage ramp to free-flow
                       (skipped while a lead is detected if cutout_requires_no_lead)
  4. DETECTION_LOSS  — ≥ fallback_frames with no detection → disengage ramp
  5. ACC_ACTIVE      — normal IDM following
  6. FREE_FLOW       — default, no lead detected

Bumpless transfer:
  Disengage: v_target ramps toward free_flow_target at disengage_ramp_mps2 (m/s²).
  Engage: v_target_prev seeded to ego_speed on first ACC_ACTIVE frame after
  a non-ACC state (soft-engage) — prevents an IDM step-command on detection.

IDM formula:
  a_IDM = a_max × [1 - (v/v0)^4 - (s*(v,Δv)/gap)^2]
  s*(v,Δv) = s0 + max(0, v×T + v×Δv / (2×√(a_max×b)))
  where Δv = range_rate_mps (+ = closing)

Output is a target_speed, not a direct acceleration. The existing longitudinal
PID + jerk limiter chain is the sole authority on actual commanded acceleration.

See docs/plans/step5_acc_plan.md ## ACC Authority, State Machine & Control Integration
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from control.radar_sensor import RadarReading


class ACCState(Enum):
    FREE_FLOW       = "FREE_FLOW"
    ACC_ACTIVE      = "ACC_ACTIVE"
    DETECTION_LOSS  = "DETECTION_LOSS"
    CUTOUT          = "CUTOUT"
    EMERGENCY_BRAKE = "EMERGENCY_BRAKE"
    TTC_ESTOP       = "TTC_ESTOP"
    COLLAPSED_GAP_STOP = "COLLAPSED_GAP_STOP"


@dataclass
class ACCParams:
    """ACC controller parameters. All fields map to acc: block in config YAML."""
    enabled: bool = False
    min_gap_m: float = 2.0               # s0 — standstill gap (m)
    time_headway_s: float = 1.5          # T  — time headway (s)
    max_accel_mps2: float = 2.0          # a_max — IDM max acceleration (m/s²)
    comfortable_decel_mps2: float = 2.5  # b  — IDM comfortable deceleration (m/s²)
    detection_range_m: float = 60.0      # forward radar max range (m)
    cutout_speed_mps: float = 5.0        # ACC disengages below this ego speed (m/s)
    fallback_frames: int = 5             # consecutive no-detect frames before DETECTION_LOSS
    reengage_frames: int = 3             # consecutive detected frames to re-arm from DETECTION_LOSS
    disengage_ramp_mps2: float = 2.0    # ramp rate on disengage, m/s² (matches max_accel_mps2)
    cutout_requires_no_lead: bool = False  # T-ACC-G2-TTC: never CUTOUT while a lead is detected
    emergency_brake_min_closing_mps: float = 0.0  # T-ACC-EB-STANDSTILL: EB needs a real closing rate; 0.0 = legacy (> 0.0)
    emergency_brake_abs_gap_m: float = 3.0        # EB absolute gap floor; must be < min_gap_m or IDM's standstill point sits inside it
    standstill_launch_mode: str = "legacy"        # T-ACC-STANDSTILL-GAP-CREEP: idm_admission = a standing car starts only if IDM at the launch speed would not brake; legacy = integrate IDM from v = 0
    standstill_launch_speed_mps: float = 0.6      # the speed a minimum launch reaches (Unity's first hop peaks at 0.47–0.63 m/s)
    standstill_speed_mps: float = 0.3             # "standing" = the longitudinal controller's hold band; from_stack_config reads it from its owner

    @classmethod
    def from_config(cls, cfg: dict) -> "ACCParams":
        """Construct from the `acc:` YAML block. Keys follow YAML naming conventions."""
        return cls(
            enabled=bool(cfg.get("enabled", False)),
            min_gap_m=float(cfg.get("min_gap_s0_m", 2.0)),
            time_headway_s=float(cfg.get("target_gap_time_headway_s", 1.5)),
            max_accel_mps2=float(cfg.get("idm_max_accel_mps2", 2.0)),
            comfortable_decel_mps2=float(cfg.get("idm_comfortable_decel_mps2", 2.5)),
            detection_range_m=float(cfg.get("detection_range_m", 60.0)),
            cutout_speed_mps=float(cfg.get("cutout_speed_mps", 5.0)),
            fallback_frames=int(cfg.get("fallback_frames", 5)),
            reengage_frames=int(cfg.get("reengage_frames", 3)),
            disengage_ramp_mps2=float(cfg.get("disengage_ramp_mps2", 2.0)),
            cutout_requires_no_lead=bool(cfg.get("cutout_requires_no_lead", False)),
            emergency_brake_min_closing_mps=float(cfg.get("emergency_brake_min_closing_mps", 0.0)),
            emergency_brake_abs_gap_m=float(cfg.get("emergency_brake_abs_gap_m", 3.0)),
            standstill_launch_mode=str(cfg.get("standstill_launch_mode", "legacy")),
            standstill_launch_speed_mps=float(cfg.get("standstill_launch_speed_mps", 0.6)),
        )

    @classmethod
    def from_stack_config(cls, config: dict) -> "ACCParams":
        """Construct from the MERGED stack config: the `acc:` block plus the one value another block owns — the
        longitudinal controller's standstill hold band, which is what "standing" means to the launch admission."""
        params = cls.from_config(dict(config.get("acc", {}) or {}))
        lon = (config.get("control", {}) or {}).get("longitudinal", {}) or {}
        params.standstill_speed_mps = float(lon.get("standstill_hold_speed_mps", params.standstill_speed_mps))
        return params


def idm_acceleration(p: "ACCParams", ego_speed: float, free_flow_speed: float, gap: float, delta_v: float) -> float:
    """The Intelligent Driver Model's acceleration (m/s²) — ONE car-following model for the longitudinal behaviour (ACC) and the
    lateral behaviour (MOBIL, `behavior/lane_change.py`, T-CAP-MULTILANE-HIGHWAY Phase 3).

    a_IDM = a·[1 − (v/v0)⁴ − (s*(v, Δv)/gap)²],  s* = s0 + max(0, v·T + v·Δv / (2√(a·b))).
    delta_v: + = closing (ego faster than the vehicle ahead), − = pulling away. gap = ∞ (or any value ≥ 1e6) means free road.
    Clamped to [−4b, a].
    """
    v = float(ego_speed)
    v0 = max(float(free_flow_speed), 1e-6)
    sqrt_ab = math.sqrt(p.max_accel_mps2 * p.comfortable_decel_mps2)
    s_star = p.min_gap_m + max(0.0, v * p.time_headway_s + v * float(delta_v) / (2.0 * sqrt_ab))
    gap_safe = max(float(gap), 1e-3)
    ratio_v = (v / v0) ** 4
    ratio_s = (s_star / gap_safe) ** 2
    a_idm = p.max_accel_mps2 * (1.0 - ratio_v - ratio_s)
    return float(max(-4.0 * p.comfortable_decel_mps2, min(p.max_accel_mps2, a_idm)))


@dataclass
class ACCOutput:
    """
    All outputs produced by one call to ACCController.compute_target_speed().

    target_speed   — longitudinal speed setpoint to hand to the PID chain (m/s)
    acc_active     — 1.0 when IDM is controlling; 0.0 when free-flow/ramp/cutout
    target_gap_m   — desired gap = s0 + v×T (m); useful for diagnostics
    gap_error_m    — filtered_gap − target_gap (m); + = too close, − = too far
    ttc_s          — time-to-contact (s); capped at 999.0 when not applicable
    request_estop  — True if TTC guard fired; orchestrator MUST call emergency_stop()
    state          — current ACCState enum value for logging / HDF5
    """
    target_speed: float
    acc_active: float
    target_gap_m: float
    gap_error_m: float
    ttc_s: float
    request_estop: bool
    state: ACCState
    target_speed_source: str = "free_flow"
    safety_mode: str = "none"
    dynamic_gap_m: float = 0.0
    equilibrium_gap_m: float = 0.0
    idm_accel_mps2: float = 0.0
    lead_speed_estimate_mps: float = 0.0
    closure_reserve_mps: float = 0.0
    convergence_mode: str = "unavailable"
    detection_stable_frames: int = 0
    recent_detection_loss: bool = False
    detection_loss_event_delta: int = 0
    no_detect_run_length: int = 0


# ── Module-level constants (used before scoring_registry is available) ────────
_TTC_ESTOP_THRESHOLD_S: float = 1.5      # Phase D wires to ACC_TTC_CRITICAL_S in registry
_EMERGENCY_BRAKE_ACCEL_MPS2: float = -4.0
_EMERGENCY_BRAKE_GAP_FACTOR: float = 1.5  # gap < factor × ego_speed → emergency brake
_EMERGENCY_BRAKE_ABS_GAP_M: float = 3.0  # absolute floor: fire regardless of ego speed if gap < 3m
                                           # Prevents IDM sign-flip re-collision after TTC_ESTOP:
                                           # at ego≈0.05 m/s, speed-proportional check needs gap<0.075m
                                           # (useless). Absolute 3m fires well before contact.
_TTC_CAP: float = 999.0                   # sentinel: TTC not meaningful (no lead / pulling away)
_COLLAPSED_GAP_STOP_M: float = 0.5


class ACCController:
    """
    ACC longitudinal controller implementing the 6-state priority state machine.

    Usage:
        params = ACCParams(enabled=True, ...)
        ctrl = ACCController(params)
        output = ctrl.compute_target_speed(ego_speed, free_flow_target, reading, dt)
        if output.request_estop:
            orchestrator.emergency_stop("acc_ttc_violation")
        target_speed = output.target_speed
    """

    def __init__(self, params: ACCParams) -> None:
        self._p = params
        # Detection-loss state
        self._detection_loss_count: int = 0
        self._rearm_count: int = 0
        self._in_loss: bool = False
        self._detection_stable_frames: int = 0
        # Bumpless transfer state
        self._was_acc_active: bool = False
        self._v_target_prev: float = 0.0

    def reset(self) -> None:
        """Reset all state (call on Unity scene reset between runs)."""
        self._detection_loss_count = 0
        self._rearm_count = 0
        self._in_loss = False
        self._detection_stable_frames = 0
        self._was_acc_active = False
        self._v_target_prev = 0.0

    def compute_target_speed(
        self,
        ego_speed: float,
        free_flow_target: float,
        reading: RadarReading,
        dt: float,
    ) -> ACCOutput:
        """
        Evaluate state machine and return ACCOutput for this frame.

        Parameters
        ----------
        ego_speed        Current vehicle speed (m/s)
        free_flow_target Speed target when ACC is inactive (m/s)
        reading          Processed RadarReading from ForwardRadarSensor
        dt               Frame time step (s); typically 1/30 s
        """
        p = self._p

        # ── TTC — always computed (guard evaluates in ALL states) ─────────────
        ttc_s = _TTC_CAP
        if reading.detected and reading.range_rate_mps > 0.0:
            ttc_s = reading.gap_m / max(reading.range_rate_mps, 1e-6)

        # ── Detection counters ────────────────────────────────────────────────
        detection_loss_event_delta = 0
        if reading.detected:
            self._detection_loss_count = 0
            self._detection_stable_frames += 1
            if self._in_loss:
                self._rearm_count += 1
                # Re-arm when enough consecutive detected frames AND above cutout speed
                if (self._rearm_count >= p.reengage_frames
                        and ego_speed >= p.cutout_speed_mps):
                    self._in_loss = False
                    self._rearm_count = 0
        else:
            if self._detection_loss_count == 0:
                detection_loss_event_delta = 1
            self._rearm_count = 0
            self._detection_loss_count += 1
            self._detection_stable_frames = 0
            if self._detection_loss_count >= p.fallback_frames:
                self._in_loss = True

        recent_detection_loss = bool(
            self._detection_loss_count > 0 or self._in_loss or self._rearm_count > 0
        )
        no_detect_run_length = int(self._detection_loss_count if not reading.detected else 0)

        # ── Desired gap and gap error ─────────────────────────────────────────
        target_gap_m = p.min_gap_m + ego_speed * p.time_headway_s
        gap_error_m = (reading.gap_m - target_gap_m) if reading.detected else 0.0
        dynamic_gap_m = (
            self._dynamic_gap(ego_speed=ego_speed, delta_v=reading.range_rate_mps)
            if reading.detected
            else 0.0
        )
        idm_accel_mps2 = (
            self._idm(
                ego_speed=ego_speed,
                free_flow_speed=free_flow_target,
                gap=reading.gap_m,
                delta_v=reading.range_rate_mps,
            )
            if reading.detected
            else 0.0
        )
        equilibrium_gap_m = (
            self._equilibrium_gap(
                ego_speed=ego_speed,
                free_flow_speed=free_flow_target,
                dynamic_gap_m=dynamic_gap_m,
            )
            if reading.detected
            else 0.0
        )
        lead_speed_estimate_mps = (
            self._lead_speed_estimate(ego_speed=ego_speed, delta_v=reading.range_rate_mps)
            if reading.detected
            else 0.0
        )

        def _build_output(
            *,
            target_speed: float,
            acc_active: float,
            request_estop: bool,
            state: ACCState,
            target_speed_source: str,
            safety_mode: str,
        ) -> ACCOutput:
            closure_reserve_mps = (
                float(target_speed) - lead_speed_estimate_mps if reading.detected else 0.0
            )
            return ACCOutput(
                target_speed=float(target_speed),
                acc_active=acc_active,
                target_gap_m=target_gap_m,
                gap_error_m=gap_error_m,
                ttc_s=ttc_s,
                request_estop=request_estop,
                state=state,
                target_speed_source=target_speed_source,
                safety_mode=safety_mode,
                dynamic_gap_m=dynamic_gap_m,
                equilibrium_gap_m=equilibrium_gap_m,
                idm_accel_mps2=idm_accel_mps2,
                lead_speed_estimate_mps=lead_speed_estimate_mps,
                closure_reserve_mps=closure_reserve_mps,
                convergence_mode=self._classify_convergence(
                    detected=reading.detected,
                    gap=reading.gap_m,
                    dynamic_gap_m=dynamic_gap_m,
                    equilibrium_gap_m=equilibrium_gap_m,
                    target_speed=float(target_speed),
                    lead_speed_estimate_mps=lead_speed_estimate_mps,
                    recent_detection_loss=recent_detection_loss,
                ),
                detection_stable_frames=int(self._detection_stable_frames),
                recent_detection_loss=recent_detection_loss,
                detection_loss_event_delta=int(detection_loss_event_delta),
                no_detect_run_length=no_detect_run_length,
            )

        # ── State machine — highest priority first ────────────────────────────

        # 1. TTC_ESTOP: fires emergency_stop — overrides everything
        if reading.detected and ttc_s < _TTC_ESTOP_THRESHOLD_S:
            self._was_acc_active = False
            return _build_output(
                target_speed=0.0,
                acc_active=0.0,
                request_estop=True,
                state=ACCState.TTC_ESTOP,
                target_speed_source="ttc_estop",
                safety_mode="ttc_estop",
            )

        # Lead already inside the ego safety envelope. This must not depend on
        # positive closing rate because the sim collision override reports a
        # collapsed gap with zero range-rate.
        if reading.detected and reading.gap_m <= _COLLAPSED_GAP_STOP_M:
            self._was_acc_active = False
            self._v_target_prev = 0.0
            return _build_output(
                target_speed=0.0,
                acc_active=1.0,
                request_estop=True,
                state=ACCState.COLLAPSED_GAP_STOP,
                target_speed_source="collapsed_gap_stop",
                safety_mode="collapsed_gap_stop",
            )

        # 2. EMERGENCY_BRAKE: hard deceleration, no e-stop
        # Use v_target_prev as the integration base (not ego_speed) so the target
        # compounds downward at _EMERGENCY_BRAKE_ACCEL_MPS2 per second rather than
        # resetting to ego-0.133m/s each frame (which produces only ~0.036 m/s² brake).
        # emergency_brake_min_closing_mps (T-ACC-EB-STANDSTILL, 2026-09-22): the
        # EMA range rate never settles at exactly 0 (Unity Doppler noise σ=0.05
        # m/s, α=0.2), so with the legacy `> 0.0` test a car stopped 2 m behind
        # the lead re-enters EMERGENCY_BRAKE every few frames for the rest of the
        # run — 124 phantom "e-stop events" in one 90 s recording. A real closing
        # approach is > 0.1 m/s by the time gap < 3 m; COLLAPSED_GAP_STOP still
        # backs this up at gap <= 0.5 m regardless of range rate.
        if (reading.detected
                and (reading.gap_m < _EMERGENCY_BRAKE_GAP_FACTOR * ego_speed
                     or reading.gap_m < p.emergency_brake_abs_gap_m)
                and reading.range_rate_mps > p.emergency_brake_min_closing_mps):
            # Cap integration base at ego_speed on EB entry so we never target
            # above current speed (which would cause acceleration into the lead).
            v_start = min(ego_speed, self._v_target_prev)
            v_emergency = max(0.0, v_start + _EMERGENCY_BRAKE_ACCEL_MPS2 * dt)
            self._v_target_prev = v_emergency
            self._was_acc_active = False
            return _build_output(
                target_speed=v_emergency,
                acc_active=1.0,
                request_estop=False,
                state=ACCState.EMERGENCY_BRAKE,
                target_speed_source="emergency_brake",
                safety_mode="emergency_brake",
            )

        # 3. CUTOUT: ego too slow — disengage ramp
        # Note: detection_loss_count is NOT reset; hysteresis state preserved.
        # cutout_requires_no_lead (T-ACC-G2-TTC, 2026-09-22): with a detected
        # lead, cutting out here ramps v_target UP toward free-flow and the
        # owner-resolver hands the governor target to the controller while a
        # stopped car sits metres ahead — the hill_g2 TTC_ESTOP. Stay in
        # ACC_ACTIVE so IDM finishes the stop; standstill is then held by the
        # EMERGENCY_BRAKE absolute gap floor.
        cutout_allowed = not (p.cutout_requires_no_lead and reading.detected)
        if ego_speed < p.cutout_speed_mps and cutout_allowed:
            v_ramped = self._ramp(self._v_target_prev, free_flow_target, dt)
            self._v_target_prev = v_ramped
            self._was_acc_active = False
            return _build_output(
                target_speed=v_ramped,
                acc_active=0.0,
                request_estop=False,
                state=ACCState.CUTOUT,
                target_speed_source="cutout_ramp",
                safety_mode="none",
            )

        # 4. DETECTION_LOSS: ramp back to free-flow
        if self._in_loss:
            v_ramped = self._ramp(self._v_target_prev, free_flow_target, dt)
            self._v_target_prev = v_ramped
            self._was_acc_active = False
            return _build_output(
                target_speed=v_ramped,
                acc_active=0.0,
                request_estop=False,
                state=ACCState.DETECTION_LOSS,
                target_speed_source="detection_loss_ramp",
                safety_mode="none",
            )

        # 5. ACC_ACTIVE: lead detected, all guards clear
        if reading.detected:
            # Soft-engage: seed v_target_prev at ego_speed on first active frame
            if not self._was_acc_active:
                self._v_target_prev = ego_speed

            # T-ACC-STANDSTILL-GAP-CREEP: at v = 0 IDM is a·(1 − (s0/gap)²), positive for every gap above s0, so the
            # target below integrates up, releases the controller's standstill hold, and the car hops, brakes and
            # repeats. A standing car starts only a move IDM would not brake out of at the speed the launch reaches.
            if self._standstill_launch_refused(ego_speed, free_flow_target, reading.gap_m, lead_speed_estimate_mps):
                self._v_target_prev = 0.0
                self._was_acc_active = True
                return _build_output(
                    target_speed=0.0,
                    acc_active=1.0,
                    request_estop=False,
                    state=ACCState.ACC_ACTIVE,
                    target_speed_source="standstill_launch_hold",
                    safety_mode="none",
                )

            # When IDM says decelerate, don't integrate from above ego_speed.
            # Without this cap, _v_target_prev built up while lead was at peak speed
            # (e.g. 8 m/s) causes the target to stay above ego during lead decel,
            # making the car accelerate into the decelerating lead for several frames.
            idm_base = (
                min(self._v_target_prev, ego_speed)
                if idm_accel_mps2 < 0.0
                else self._v_target_prev
            )
            v_target = float(
                max(0.0, min(free_flow_target, idm_base + idm_accel_mps2 * dt))
            )
            self._v_target_prev = v_target
            self._was_acc_active = True
            return _build_output(
                target_speed=v_target,
                acc_active=1.0,
                request_estop=False,
                state=ACCState.ACC_ACTIVE,
                target_speed_source="acc_active",
                safety_mode="none",
            )

        # 6. FREE_FLOW: default
        # If we just left ACC_ACTIVE (e.g. first no-detect frame before fallback_frames),
        # ramp v_target toward free_flow_target rather than stepping immediately.
        # This covers the "lead temporarily occluded" window before DETECTION_LOSS.
        if self._was_acc_active and self._v_target_prev != free_flow_target:
            v_ramped = self._ramp(self._v_target_prev, free_flow_target, dt)
            self._v_target_prev = v_ramped
            # Keep _was_acc_active=True while still ramping (ramp must reach free_flow_target
            # before we snap to True free-flow — avoids re-triggering ramp next call)
            self._was_acc_active = v_ramped < free_flow_target - 1e-4
            return _build_output(
                target_speed=v_ramped,
                acc_active=0.0,
                request_estop=False,
                state=ACCState.FREE_FLOW,
                target_speed_source="free_flow_ramp",
                safety_mode="none",
            )

        self._was_acc_active = False
        self._v_target_prev = free_flow_target
        return _build_output(
            target_speed=free_flow_target,
            acc_active=0.0,
            request_estop=False,
            state=ACCState.FREE_FLOW,
            target_speed_source="free_flow",
            safety_mode="none",
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    def _ramp(self, v_current: float, v_target: float, dt: float) -> float:
        """Ramp v_current toward v_target at disengage_ramp_mps2 per second."""
        step = self._p.disengage_ramp_mps2 * dt
        if v_target > v_current:
            return min(v_current + step, v_target)
        if v_target < v_current:
            return max(v_current - step, v_target)
        return v_target

    def _idm(
        self,
        ego_speed: float,
        free_flow_speed: float,
        gap: float,
        delta_v: float,
    ) -> float:
        """
        IDM acceleration (m/s²).

        delta_v: + = closing (ego faster than lead), − = pulling away.
        Returns a_IDM clamped to [−4b, a_max].
        """
        return idm_acceleration(self._p, ego_speed, free_flow_speed, gap, delta_v)

    def _standstill_launch_refused(self, ego_speed: float, free_flow_speed: float, gap: float, lead_speed: float) -> bool:
        p = self._p
        if getattr(p, "standstill_launch_mode", "legacy") != "idm_admission" or ego_speed > p.standstill_speed_mps:
            return False
        v_launch = p.standstill_launch_speed_mps
        return self._idm(v_launch, free_flow_speed, gap, v_launch - lead_speed) < 0.0

    def _dynamic_gap(self, ego_speed: float, delta_v: float) -> float:
        p = self._p
        sqrt_ab = math.sqrt(p.max_accel_mps2 * p.comfortable_decel_mps2)
        return float(
            p.min_gap_m + max(0.0, ego_speed * p.time_headway_s + ego_speed * delta_v / (2.0 * sqrt_ab))
        )

    def _equilibrium_gap(self, ego_speed: float, free_flow_speed: float, dynamic_gap_m: float) -> float:
        v0 = max(free_flow_speed, 1e-6)
        ratio_v = min(0.999, max(0.0, (ego_speed / v0) ** 4))
        denom = max(1e-3, 1.0 - ratio_v)
        # Cap for telemetry stability; the exact asymptote is not useful in summaries.
        return float(min(max(dynamic_gap_m, 0.0) / math.sqrt(denom), self._p.detection_range_m * 4.0))

    def _lead_speed_estimate(self, ego_speed: float, delta_v: float) -> float:
        return float(max(0.0, ego_speed - delta_v))

    def _classify_convergence(
        self,
        *,
        detected: bool,
        gap: float,
        dynamic_gap_m: float,
        equilibrium_gap_m: float,
        target_speed: float,
        lead_speed_estimate_mps: float,
        recent_detection_loss: bool,
    ) -> str:
        if not detected:
            return "detection_limited_following" if recent_detection_loss else "unavailable"

        dynamic_gap_error = gap - dynamic_gap_m
        closure_reserve = float(target_speed) - float(lead_speed_estimate_mps)
        if recent_detection_loss:
            return "detection_limited_following"
        if dynamic_gap_error < -2.0:
            return "compressed"
        if abs(dynamic_gap_error) <= 2.0:
            return "tracking_dynamic_gap"
        if equilibrium_gap_m > gap + 5.0 and closure_reserve <= 0.5:
            return "equilibrium_limited_tracking"
        if closure_reserve <= 0.1:
            return "lead_limited_tracking"
        return "policy_limited_tracking"
