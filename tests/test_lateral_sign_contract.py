"""Lateral sign-convention contract — one plant in Unity's measured frame, every lateral controller must drive it.

A minus sign has been blamed four times (NMPC e_lat b6a8c5b, NMPC κ 2026-04, LMPC e_lat Frenet alignment
2026-04-18, LMPC κ `mpc_curvature_sign` 2026-10-11) and each time it was found in Unity after the fact because
the only closed-loop test (`test_closedloop_stability.py`) writes its plant in the SOLVER's own convention —
self-consistent by construction, blind to a disagreement between the orchestrator and the solver, and driven
in one direction only. This file pins the conventions measured on two production recordings that are exact
mirrors of each other and closes the loop through the production `VehicleController.compute_control`.

CONVENTIONS (recording_20261011_140140.h5 hill_highway, all LEFT arcs; recording_20261011_140830.h5
mixed_radius, all RIGHT arcs; medians over arc frames |κ| > 0.003):

    orchestrator / planner curvature (`reference_point['curvature']`, `mpc_kappa_ref`)   + = LEFT turn
    Unity steering command (`control/steering` == `vehicle/steering_input`)              + = RIGHT (−0.081 on left arcs)
    Unity yaw rate (`vehicle/angular_velocity[1]`)                                        − on left arcs; |ω| = κ·v
    `groundTruthLaneCenterX{AtCar,Lookahead}` → `gt_cross_track_{at_car,lookahead}_m`    lane-CENTRE offset from the car,
                                                                                          + = centre to the RIGHT of the car
    `gt_cross_track_road_frame_at_car_m` (= scorer's at-car error)                        CAR offset from the centre, + = RIGHT
    `headingDeltaDeg` → `gt_heading_error_rad` → `mpc_e_heading`                          + = pointing RIGHT of the path
                                                                                          (corr with d/dt at-car cross-track +0.85)
    `mpc_e_lat` = −gt_cross_track_lookahead_m                                             + = car RIGHT of the lookahead centre
    `reference_point['x']`                                                                centre offset at the lookahead, + RIGHT
    `reference_point['heading']`                                                          path heading in vehicle frame, + RIGHT
    Unity ground-truth lookahead distance                                                 6.0 m; lookahead − at-car offset = −½Ld²κ

PROMOTED 2026-10-11 23:40: mpc_curvature_sign -1.0 after the valid A/B (highway 99.4→99.8, sweeping Traj 92.8→96.0, hill
neutral, mixed@9.8 within bimodal noise with more steering activity, mixed@11.6 margin unchanged). 1.0 is the kill-switch.

TWO WRITERS: the orchestrator sends steering from compute_control once per camera frame AND from
compute_interframe_steering up to three times in between (57 % of recorded frames carry an inter-frame update,
and the inter-frame command differs from the camera-frame one by > 0.03 on 64–74 % of arc frames). Any sign
adaptation must therefore live where both paths meet (MPCParams.curvature_sign), never at one call site: the
2026-10-11 hill A/B that flipped only the camera-frame site had Unity's steering input alternating sign every frame.

Actuator (closed-loop multisine identification 2026-10-11 and the two recordings above): wheel angle settles at
≈ 0.8 × max_steer_map(v) per unit of the raw command (map 0.5236 rad @ 0 m/s → 0.2793 @ 12), τ ≈ 0.25 s,
≈ 2 frames of pipeline delay; vehicle ≈ kinematic bicycle with understeer, L_eff = 2.5·(1 + 0.0046·v²).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pytest

from av_stack.config import load_config
from control.mpc_controller import MPCController
from control.pid_controller import VehicleController
from control.sideslip_plant import NEUTRAL_BICYCLE_2026_11_13, BicycleConstants, bicycle_step   # 2026-11-13: the sideslip plant generation (one source: control/)
from control.regime_selector import ControlRegime

FRAME_DT = 0.05           # 20 Hz control loop (the machine runs ~21.6 Hz)
GT_LOOKAHEAD_M = 6.0      # Unity's ground-truth lookahead distance (vehicle/ground_truth_lookahead_distance)
ACTUATOR_GAIN = 0.80      # fraction of the modelled max-steer map actually delivered (the 2026-10-11 plant; calibration pins)
PLANT_DC_GAIN_2026_11_08 = 1.0   # wheel actual ÷ desired 1.02–1.07 on the sub-stepped tyre — the plant the fixed LMPC model (g 1.0) is identified against
ACTUATOR_TAU_S = 0.25
PIPELINE_DELAY_FRAMES = 2
TRACK_SPEED_LIMIT_MPS = 15.7   # vehicle/speed_limit on the mixed_radius arcs; hill is 15.1


def max_steer_map(v: float) -> float:
    return float(np.interp(v, [0.0, 12.0], [0.5236, 0.2793]))


def l_eff_legacy_2026_10_11(v: float) -> float:
    """The 2026-10-11 sysid's steer-to-yaw wheelbase law on the OLD tyre (understeer growing with v²): 3.6 m at 9.8 m/s, 4.16 at 12, 5.09 at 15.
    The plant of every reproducer pinned before 2026-11-08 (TestHarnessCalibration, LEGACY_REFERENCE arms)."""
    return 2.5 * (1.0 + 0.0046 * v * v)


L_EFF_2026_11_08 = 3.6   # the sub-stepped tyre (player rebuilt 2026-11-08): tan(wheel)/κ_car on SETTLED Unity arcs 3.61 (h11 15.0 m/s, κ 0.002), 3.60 (h9 15.0),
#   3.59 (highway_65 12.0), 3.61 / 3.60 (hill 9.8 / 9.9), 3.61 (mixed R200 12.0) — speed-INDEPENDENT, 3.60 ± 0.07 (2026-11-13, T-LMPC-LOOP-GAIN-VS-SPEED Phase 0);
#   = the production model's mpc_plant_leff_m. The legacy law read 41 % high at 15 m/s and made the lane-change harness agree with Unity's 20 m per 1/m by
#   a plant/model mismatch Unity does not have (feedback_harness_sensor_frame_and_ab_loop: re-identify after ANY plant change — the 11-08 tyre was one).


def l_eff_2026_11_08(v: float) -> float:
    return L_EFF_2026_11_08


l_eff = l_eff_legacy_2026_10_11   # the module-level name every pre-11-13 call used


# ---------------------------------------------------------------------------
# Path: a straight run-in followed by a constant-radius arc (signed, + = left)
# ---------------------------------------------------------------------------

@dataclass
class Path:
    """Straight along +x for `straight_m`, then an arc of signed curvature `kappa` (+ = left, the
    orchestrator's convention). World frame is right-handed with heading counter-clockwise from +x."""
    kappa: float
    straight_m: float = 40.0

    def heading(self, s: float) -> float:
        return 0.0 if s <= self.straight_m else self.kappa * (s - self.straight_m)

    def point(self, s: float) -> np.ndarray:
        if s <= self.straight_m or abs(self.kappa) < 1e-9:
            return np.array([s, 0.0])
        R = 1.0 / abs(self.kappa)
        sgn = 1.0 if self.kappa > 0 else -1.0
        centre = np.array([self.straight_m, sgn * R])
        ang = -sgn * math.pi / 2.0 + self.kappa * (s - self.straight_m)
        return centre + R * np.array([math.cos(ang), math.sin(ang)])

    def nearest(self, q: np.ndarray) -> Tuple[float, np.ndarray, float]:
        """Return (s, centre point, path heading) of the nearest path point to q."""
        s_line = float(np.clip(q[0], 0.0, self.straight_m))
        c_line = np.array([s_line, 0.0])
        if abs(self.kappa) < 1e-9:
            c_line = np.array([q[0], 0.0])
            return float(q[0]), c_line, 0.0
        R = 1.0 / abs(self.kappa)
        sgn = 1.0 if self.kappa > 0 else -1.0
        centre = np.array([self.straight_m, sgn * R])
        rel = q - centre
        ang = math.atan2(rel[1], rel[0])
        ang0 = -sgn * math.pi / 2.0
        dang = (ang - ang0) * sgn
        dang = dang % (2.0 * math.pi)
        s_arc = self.straight_m + dang * R
        c_arc = centre + R * np.array([math.cos(ang), math.sin(ang)])
        if np.linalg.norm(q - c_arc) <= np.linalg.norm(q - c_line) and q[0] >= self.straight_m - 1e-9:
            return s_arc, c_arc, self.heading(s_arc)
        return s_line, c_line, 0.0

    def curvature_at(self, s: float) -> float:
        return 0.0 if s <= self.straight_m else self.kappa


# ---------------------------------------------------------------------------
# Plant in Unity's conventions
# ---------------------------------------------------------------------------

@dataclass
class UnityFramePlant:
    path: Path
    speed: float
    d0_right: float = 0.0                      # initial car offset, + right (road frame)
    gain: float = ACTUATOR_GAIN
    tau_s: float = ACTUATOR_TAU_S
    delay_frames: int = PIPELINE_DELAY_FRAMES
    ref_x_offset_m: float = 0.0                # 2026-11-11: a PERCEPTION error on the trajectory's reference point only (GT fields stay truthful)
    entry_preview: bool = False               # 2026-11-11: publish the reference entry preview's stand-in (max κ over the horizon: the NEXT curve however far away)
    wheelbase_law: Optional[Callable[[float], float]] = None   # 2026-11-13: the plant generation's steer-to-yaw wheelbase; None = the legacy 10-11 law (pinned reproducers)
    station_quantisation_m: float = 0.0        # 2026-11-16 (T-TRAFFIC-STATION-QUANTISED-1M): > 0 = Unity's legacy GT station, the NEAREST path sample (1.0 m; hairpin 0.5); 0 = the continuous projection
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2))
    theta: float = 0.0                         # CCW heading, world frame
    wheel_rad: float = 0.0                     # signed in Unity's command sense (+ right)
    yaw_rate_ccw: float = 0.0
    _queue: List[float] = field(default_factory=list)

    def __post_init__(self):
        self.pos = np.array([5.0, -self.d0_right])   # +right (road frame along +x) is −y
        self._queue = [0.0] * self.delay_frames

    # -- observation in the orchestrator's reference_point / current_state shape --------------------
    def observe(self) -> Tuple[Dict, Dict]:
        fwd = np.array([math.cos(self.theta), math.sin(self.theta)])
        right = np.array([math.sin(self.theta), -math.cos(self.theta)])
        s_car, c_car, th_path = self.path.nearest(self.pos)
        s_gt = s_car
        if self.station_quantisation_m > 0.0:
            # Unity's `FindClosestPointOnOval` returns the nearest pre-sampled vertex: the road heading (centred tangent AT that vertex), the path
            # point of the lateral offset and the GT curvature are all read there. The MAP horizon below stays on the true station (the odometer's).
            s_gt = round(s_car / self.station_quantisation_m) * self.station_quantisation_m
            c_car = self.path.point(s_gt); th_path = self.path.heading(s_gt)
        right_path = np.array([math.sin(th_path), -math.cos(th_path)])
        d_car_right = float(np.dot(self.pos - c_car, right_path))          # car offset, + right
        centre_at_car_right = float(np.dot(c_car - self.pos, right))       # centre offset, + right
        heading_err_right = float(-(self.theta - th_path))                  # + pointing right
        heading_err_right = (heading_err_right + math.pi) % (2 * math.pi) - math.pi
        p_look = self.pos + GT_LOOKAHEAD_M * fwd
        _, c_look, th_look = self.path.nearest(p_look)
        centre_at_look_right = float(np.dot(c_look - p_look, right))
        kappa_here = self.path.curvature_at(s_gt)
        dists = np.arange(0.0, 62.0, 2.0)
        kappas = np.array([self.path.curvature_at(s_car + d) for d in dists])
        reference_point = {
            'x': centre_at_look_right + self.ref_x_offset_m,
            'y': GT_LOOKAHEAD_M,
            'heading': float(-(th_look - self.theta)),                      # path heading in vehicle frame, + right
            'velocity': self.speed,
            'curvature': kappa_here,
            'curvature_map_abs': abs(kappa_here),
            'curvature_horizon_signed': kappas,
            'curvature_horizon_distances': dists,
            # 2026-11-11: the reference entry preview's stand-in — the max κ over the horizon (the NEXT curve however far away), which
            # the legacy regime guard reads (`curve_entry_preview`); the hand-off-horizon guard reads the arrays above instead.
            'curvature_preview': float(np.max(np.abs(kappas))) if self.entry_preview else None,
            'gt_cross_track_m': d_car_right,
            'gt_cross_track_road_frame_at_car_m': d_car_right,
            'gt_cross_track_at_car_m': centre_at_car_right,
            'gt_cross_track_vehicle_frame_at_car_m': centre_at_car_right,
            'gt_cross_track_lookahead_m': centre_at_look_right,
            'gt_cross_track_control_source_code': 'road_frame_at_car',
            'gt_cross_track_source_code': 'road_frame_at_car',
            'gt_heading_error_rad': heading_err_right,
            # 2026-11-10: the ONE preview distance of the lookahead-augmented cost (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3). The
            # harness hands the planner Ld the same 6.0 m so `planner` and `gt_lookahead` sources coincide offline.
            'gt_lookahead_distance_m': GT_LOOKAHEAD_M,
            'reference_lookahead_active': GT_LOOKAHEAD_M,
        }
        current_state = {
            'heading': self.theta,
            'speed': self.speed,
            'position': (float(self.pos[0]), float(self.pos[1])),
            'angular_velocity_y': -self.yaw_rate_ccw,                        # Unity: negative = left turn
            # 2026-11-10: the measured wheel angle the camera writer feeds the actuator-augmented QP (Unity's steering_angle_actual has the
            # opposite sign to the command; the orchestrator negates it). Without it the camera QP saw an actuator at zero every frame.
            'steering_angle_actual_deg': -math.degrees(self.wheel_rad),
        }
        return current_state, reference_point

    def d_car_right(self) -> float:
        return self.observe()[1]['gt_cross_track_road_frame_at_car_m']

    # -- one frame: apply the raw command Unity would receive -----------------------------------------
    def step(self, command: float, dt: float = FRAME_DT) -> None:
        self._queue.append(float(command))
        cmd = self._queue.pop(0)
        target = self.gain * max_steer_map(self.speed) * cmd
        a = dt / max(self.tau_s, 1e-6)
        self.wheel_rad += (target - self.wheel_rad) * min(1.0, a)
        _law = self.wheelbase_law or l_eff_legacy_2026_10_11
        self.yaw_rate_ccw = -self.speed * math.tan(self.wheel_rad) / _law(self.speed)   # + command = right = CW
        # Midpoint heading for the translation (2026-11-13): stepping the position along θ_new made the reported heading LEAD the chord of travel by
        # κ·v·dt/2 (0.086° on R200 at 12 m/s) — a fake heading error the controller offset through K_ψ/K_e (+0.03 m on every harness arc; Unity ±0.003).
        th_mid = self.theta + 0.5 * self.yaw_rate_ccw * dt
        self.theta += self.yaw_rate_ccw * dt
        self.pos = self.pos + self.speed * dt * np.array([math.cos(th_mid), math.sin(th_mid)])


@dataclass
class DynamicBicyclePlant(UnityFramePlant):
    """The 2026-11-13 plant generation WITH sideslip dynamics (T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING stage 1a): a 2-DOF linear bicycle (v_y, r)
    on the 11-08 actuator (τ 0.25 s, 2-frame delay, DC gain 1.0) with EFFECTIVE constants pinned by Unity's two measured facts — the speed-independent
    steer-to-yaw wheelbase 3.60 and the sideslip law β_ss/κ = 1.714 − 0.02239·v² — and Iz_eff 4000 fitted on the slip's lead over the car's
    curvature (0.40 s at 12 m/s; `tools/sideslip_plant_fit.py`). It publishes what Unity publishes and the kinematic plant cannot: `headingDeltaDeg`
    (BODY heading vs the road, + right), `courseDeltaDeg` (velocity direction vs the road) and `body_slip_deg` (body − course), so the orchestrator's
    heading-state helper can be driven on `course`, `body` or `body_minus_slow_slip` exactly as in the stack. The base class's heading IS its course."""
    constants: BicycleConstants = NEUTRAL_BICYCLE_2026_11_13
    vy: float = 0.0                                # lateral velocity at the CoM, + left (body frame)

    def beta_right_rad(self) -> float:
        """Body heading minus course, + right: a left-turning car's CoM velocity points LEFT of its body (v_y > 0) → body is right of course."""
        return math.atan2(self.vy, max(self.speed, 0.5))

    def observe(self) -> Tuple[Dict, Dict]:
        state, ref = super().observe()
        beta_right = self.beta_right_rad()
        body_err_right = float(ref['gt_heading_error_rad'])            # the base computes it from θ, the BODY heading
        ref['headingDeltaDeg'] = math.degrees(body_err_right)
        ref['courseDeltaDeg'] = math.degrees(body_err_right - beta_right)
        state['body_slip_deg'] = math.degrees(beta_right)
        state['course_heading_error_rad'] = body_err_right - beta_right
        return state, ref

    def step(self, command: float, dt: float = FRAME_DT) -> None:
        self._queue.append(float(command))
        cmd = self._queue.pop(0)
        target = self.gain * max_steer_map(self.speed) * cmd
        a = dt / max(self.tau_s, 1e-6)
        self.wheel_rad += (target - self.wheel_rad) * min(1.0, a)
        delta_left = -self.wheel_rad                                     # + command = right = CW; the bicycle is written left-positive
        vy_new, r = bicycle_step(self.constants, self.speed, self.vy, self.yaw_rate_ccw, delta_left, dt)
        th_mid = self.theta + 0.5 * r * dt; vy_mid = 0.5 * (self.vy + vy_new)      # midpoint heading and lateral velocity for the translation
        self.vy = vy_new; self.yaw_rate_ccw = r
        self.theta += r * dt
        fwd = np.array([math.cos(th_mid), math.sin(th_mid)]); left = np.array([-math.sin(th_mid), math.cos(th_mid)])
        self.pos = self.pos + dt * (self.speed * fwd + vy_mid * left)


def _heading_owner_cls():
    """The orchestrator class owning `_lmpc_heading_error_rad` (called unbound on a SimpleNamespace owner — the lane-change harness's pattern)."""
    import av_stack.orchestrator as _orch
    return next(c for c in vars(_orch).values() if isinstance(c, type) and "_lmpc_heading_error_rad" in vars(c))


def make_plant(cfg: dict, path: 'Path', speed: float, plant: str = "kinematic", plant_gain: Optional[float] = None, **kw) -> UnityFramePlant:
    """kinematic (default: the 10-11 or 11-08 generation by `_plant_for`) or dynamic (the 11-13 bicycle with sideslip, DC gain 1.0)."""
    _g, _law = _plant_for(cfg, plant_gain)
    if plant == "dynamic":
        return DynamicBicyclePlant(path, speed, gain=_g, wheelbase_law=_law, **kw)
    return UnityFramePlant(path, speed, gain=_g, wheelbase_law=_law, **kw)


# ---------------------------------------------------------------------------
# Production controller driver
# ---------------------------------------------------------------------------

LEGACY_INTERFACE = dict(mpc_output_units='normalized_legacy', mpc_plant_gain_model='kinematic', mpc_actuator_gain_ratio=0.78,
                        mpc_feedforward_wheelbase_m=3.65, mpc_ff_decomposition_actuator_consistent=False,
                        mpc_actuator_state_source='measured')   # the LMPC command interface + model of every A/B before 2026-11-10
LEGACY_REFERENCE = dict(mpc_e_lat_reference_mode='lookahead_gt_legacy', mpc_lookahead_cost_enabled=False, **LEGACY_INTERFACE)   # the camera writer of every A/B before 2026-11-10
INTERFACE_FIX = dict(mpc_output_units='speed_map', mpc_plant_gain_model='measured_leff', mpc_plant_leff_m=3.6, mpc_actuator_gain_ratio=1.0,
                     mpc_feedforward_wheelbase_m=0.0, mpc_ff_decomposition_actuator_consistent=True, mpc_actuator_state_source='command')   # items 1–2 (2026-11-10)
ONE_REFERENCE = dict(mpc_e_lat_reference_mode='at_car_gt_legacy', mpc_lookahead_cost_enabled=False, **LEGACY_INTERFACE)   # C1 (2026-11-10 morning): at-car for both writers on the legacy interface/model
ONE_REFERENCE_COST = dict(mpc_e_lat_reference_mode='at_car_gt_legacy', mpc_lookahead_cost_enabled=True, **LEGACY_INTERFACE)   # C2 (2026-11-10): + explicit preview cost — collapsed the DC gain on e_car


def _production_cfg(**mpc_overrides) -> dict:
    """Production controller for the SIGN / reference / warm-up contract, which is the kinematic plant. The
    actuator-lag model (promoted 2026-10-12, mpc_actuator_model_enabled true, speed gate 9.0) is orthogonal to
    these mechanisms and has its own calibrated steady offset — it is exercised in test_mpc_actuator_model.py,
    not here. Force it OFF so this file's steady-offset numbers stay the Unity SIGN-A/B calibration (actuator off)
    and do not become speed-dependent across the 9 m/s gate. A test can still override it."""
    cfg = copy.deepcopy(load_config(None))
    # This renderless plant supplies truth state, without camera images or native clocks.
    # Keep its controller/plant assertions on the explicit legacy reference.
    cfg["trajectory"]["lane_reference_source"] = "lane_model"
    cfg['trajectory']['mpc'].setdefault('mpc_actuator_model_enabled', False)
    cfg['trajectory']['mpc']['mpc_actuator_model_enabled'] = False
    cfg['trajectory']['mpc']['mpc_actuator_speed_gate_mps'] = 0.0
    cfg['trajectory']['mpc'].update(mpc_overrides)
    # 2026-11-10 (T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2): the fixed command interface (speed_map) is identified WITH the actuator-
    # augmented model (g 1.0, L_eff 3.6, actuator state from the command); the kinematic 3-state variant at the identity interface runs
    # 1/0.7 hotter than it was ever validated and oscillates on this plant. Production tests therefore keep the actuator model ON unless
    # a test overrides it; the legacy-interface arms (LEGACY_REFERENCE / LEGACY_INTERFACE) stay on the kinematic calibration plant.
    if str(cfg['trajectory']['mpc'].get('mpc_output_units', 'normalized_legacy')) == 'speed_map' and 'mpc_actuator_model_enabled' not in mpc_overrides:
        cfg['trajectory']['mpc']['mpc_actuator_model_enabled'] = True
    return cfg


def _plant_for(cfg: dict, plant_gain: Optional[float]) -> Tuple[float, Callable[[float], float]]:
    """(DC gain, wheelbase law) of the plant a reproducer was measured against — ONE selector for both (2026-11-13). The legacy command
    interface (normalized_legacy, every A/B before 2026-11-10) → the 10-11 plant: ACTUATOR_GAIN 0.8 and the v² wheelbase law; the fixed set
    (speed_map, the model identified on the sub-stepped tyre) → the 11-08 plant: DC gain 1.0 and L_eff 3.6 constant (Unity 3.60 ± 0.07 at
    9.8–15 m/s). An explicit plant_gain names a pinned legacy reproducer and keeps the legacy law with it."""
    if plant_gain is not None:
        return float(plant_gain), l_eff_legacy_2026_10_11
    units = str((cfg or {}).get('trajectory', {}).get('mpc', {}).get('mpc_output_units', 'normalized_legacy'))
    if units == 'normalized_legacy':
        return ACTUATOR_GAIN, l_eff_legacy_2026_10_11
    return PLANT_DC_GAIN_2026_11_08, l_eff_2026_11_08


def _plant_gain_for(cfg: dict, plant_gain: Optional[float]) -> float:
    """The DC gain alone (callers that build their own plant); see `_plant_for`."""
    return _plant_for(cfg, plant_gain)[0]


def run_closed_loop(kappa: float, speed: float, n_frames: int = 400, d0_right: float = 0.0,
                    cfg: Optional[dict] = None, plant_gain: Optional[float] = None, plant: str = "kinematic",
                    station_quantisation_m: float = 0.0, dt_pattern: Optional[Tuple[float, ...]] = None,
                    kick: Optional[Tuple[int, float]] = None) -> Dict[str, np.ndarray]:
    """Drive the production VehicleController around `Path(kappa)` at constant speed. Returns the
    at-car offset (+right), the raw command, the regime and the controller's e_lat per frame.

    `plant="dynamic"` (2026-11-13): the sideslip bicycle; the LMPC heading state is then formed each frame by the ORCHESTRATOR's own helper
    `_lmpc_heading_error_rad` from the plant's body / course fields under the cfg's `mpc_heading_error_source` (course | body |
    body_minus_slow_slip), exactly as in the stack — the lane-change harness's pattern. The kinematic plant's heading is its course.

    2026-11-16 (T-TRAFFIC-STATION-QUANTISED-1M Phase 0.5): `station_quantisation_m` > 0 = the legacy GT station (see the plant); `dt_pattern` = the
    per-frame dt sequence of a cadence regime (None = regular FRAME_DT, the display-awake regime; (0.034, 0.070) = asleep); `kick` = (frame, metres
    right) displaces the car once — a step ON the arc, where the station sawtooth lives (a straight's road heading has none)."""
    cfg = cfg or _production_cfg()
    vc = VehicleController(full_config=cfg)
    # The orchestrator sets the longitudinal max_speed to the track limit at runtime (hill 15.1, mixed 15.7 m/s);
    # built from config alone it is 10.0, and the QP's speed bound then makes every solve above 10 m/s
    # "infeasible" → fallback (harness artifact found 2026-10-11; Unity solves 100 % of arc frames at 11.6).
    vc.longitudinal_controller.max_speed = TRACK_SPEED_LIMIT_MPS
    pl = make_plant(cfg, Path(kappa), speed, plant=plant, plant_gain=plant_gain, d0_right=d0_right, station_quantisation_m=station_quantisation_m)
    owner = None
    if plant == "dynamic":
        from types import SimpleNamespace
        owner = SimpleNamespace(config=cfg, _lane_change_path=None, _lane_change_u=None, _lane_change_u_time=float('nan')); owner_cls = _heading_owner_cls()
    d, u, regime, e_lat, beta, psi, course_err, ts, hdg = [], [], [], [], [], [], [], [], []
    t = 0.0
    for i in range(n_frames):
        dt_i = float(dt_pattern[i % len(dt_pattern)]) if dt_pattern else FRAME_DT
        if kick is not None and i == int(kick[0]):
            _th = pl.path.nearest(pl.pos)[2]
            pl.pos = pl.pos + float(kick[1]) * np.array([math.sin(_th), -math.cos(_th)])
        state, ref = pl.observe()
        if owner is not None:
            vsd = {'headingDeltaDeg': ref['headingDeltaDeg'], 'courseDeltaDeg': ref['courseDeltaDeg'], 'groundTruthPathCurvature': float(ref['curvature']),
                   'unityTime': t, 'speed': speed, 'angularVelocity': {'y': float(state['angular_velocity_y'])}}   # the IMU yaw rate (course_yaw_lead reads it)
            # stage 1c (2026-11-13): the course lead's reference is the mean path κ over the next v·T — the orchestrator's map horizon, here the plant's
            owner._map_curvature_preview_horizon_signed = [float(x) for x in ref['curvature_horizon_signed']]
            owner._map_curvature_preview_horizon_distances = [float(x) for x in ref['curvature_horizon_distances']]
            ref['lmpc_heading_error_rad'] = float(owner_cls._lmpc_heading_error_rad(owner, vsd, speed))
            beta.append(float(state['body_slip_deg'])); psi.append(ref['lmpc_heading_error_rad']); course_err.append(float(state['course_heading_error_rad']))
        out = vc.compute_control(state, ref, return_metadata=True, dt=dt_i)
        cmd = float(out['steering'])
        vc.update_last_steering_norm(cmd)                    # 2026-11-13: commit the sent command like the orchestrator (the QP's warm start / rate anchor)
        d.append(ref['gt_cross_track_road_frame_at_car_m']); u.append(cmd); ts.append(t); hdg.append(float(ref['gt_heading_error_rad']))
        regime.append(int(out.get('regime', -9))); e_lat.append(float(out.get('mpc_e_lat', np.nan)))
        pl.step(cmd, dt_i); t += dt_i
    return {'d': np.array(d), 'u': np.array(u), 'regime': np.array(regime), 'e_lat': np.array(e_lat), 't': np.array(ts), 'heading_err_rad': np.array(hdg),
            'beta_deg': np.array(beta), 'psi_state_rad': np.array(psi), 'course_err_rad': np.array(course_err)}


def run_launch(cfg: Optional[dict] = None, ref_x_offset_m: float = 0.0, v0: float = 0.3, v1: float = 4.5, ramp_s: float = 3.0,
               n_frames: int = 160) -> Dict[str, np.ndarray]:
    """A launch on a straight: the plant's speed ramps v0 → v1 over ramp_s so the regime selector walks LMPC → Stanley (< 2 m/s) → LMPC
    (> 2.5 m/s) with its hold and crossfade windows, while the trajectory's reference point carries a perception error of
    ref_x_offset_m (T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE, 2026-11-11). Returns d (+right), u, regime, blend weight."""
    cfg = cfg or _production_cfg()
    vc = VehicleController(full_config=cfg)
    vc.longitudinal_controller.max_speed = TRACK_SPEED_LIMIT_MPS
    _g, _law = _plant_for(cfg, None)
    plant = UnityFramePlant(Path(0.0), v0, gain=_g, wheelbase_law=_law, ref_x_offset_m=ref_x_offset_m)
    d, u, regime, w = [], [], [], []
    for i in range(n_frames):
        plant.speed = v0 + (v1 - v0) * min(1.0, i * FRAME_DT / ramp_s)
        state, ref = plant.observe()
        out = vc.compute_control(state, ref, return_metadata=True)
        cmd = float(out['steering'])
        d.append(ref['gt_cross_track_road_frame_at_car_m']); u.append(cmd)
        regime.append(int(out.get('regime', -9))); w.append(float(out.get('regime_blend_weight', 1.0)))
        plant.step(cmd)
    return {'d': np.array(d), 'u': np.array(u), 'regime': np.array(regime), 'w': np.array(w)}


def _blend_partner_cfg(mode: str) -> dict:
    cfg = _production_cfg()
    cfg['control']['regime']['transition_blend_partner'] = mode
    return cfg


def _arc_frames(speed: float, straight_m: float = 40.0, settle_s: float = 6.0) -> slice:
    """Frames after the car has been on the arc for `settle_s` seconds (steady state)."""
    start = int((straight_m / speed + settle_s) / FRAME_DT)
    return slice(start, None)


# ---------------------------------------------------------------------------
# Inter-frame harness: the real effective control rate, both writers
# ---------------------------------------------------------------------------
#
# The single-rate run_closed_loop above steps once per camera frame (0.05 s) and is calibrated to Unity's
# STEADY-STATE offset (TestHarnessCalibration). It cannot carry the dynamic failure: on R200 @ 11.6 m/s with
# the 0.08 g budget Unity leaves the lane (0.42 Hz mode growing 1.6–3× along the arc) while this plant sits
# quietly at 0.19 m — the harness predicted no OOL and was wrong (noted at the sign promotion, 2026-10-11).
# The piece it is missing is the SECOND writer: the orchestrator runs the LMPC through compute_control once
# per 0.05 s camera frame AND through compute_interframe_steering ~1× in between (recorded 57 % of frames),
# so Unity receives steering at ~0.025 s with the 100 ms pipeline delay unchanged — a higher effective loop
# rate against the same delay, which is exactly what pushes a lightly-damped mode toward instability.
#
# This harness steps the plant at FINE_DT = 0.025 s, keeps the physical delay at 100 ms (= 4 fine steps),
# calls compute_control at the camera ticks and compute_interframe_steering on the intermediate tick, and
# commits each command through update_last_steering_norm like the orchestrator. Optional perception noise on
# the camera-frame observation (σ from test_closedloop_stability's Unity calibration).
#
# NEGATIVE RESULT (2026-10-12). Adding the second writer did NOT reproduce the speed-dependent 0.42 Hz
# margin. A single seed on R200 @ 11.6 showed growth 1.87 (vs ~0.2 single-rate), which looked like the
# mechanism — but across 6 seeds and longer runs it washes to ~1.1 and does not separate the R200 reproducer
# (mean 1.33) from the stable R500 @ 12 (0.98) or R100 @ 6.6 (1.13); white perception noise drives equal
# command jitter (u_std ≈ 0.040) at every speed. The kinematic bicycle's phase at the mode frequency is too
# benign to cross unity gain where Unity does (9.8 → 11.6 m/s). **The margin lives in the identified loop
# transfer function, not a time-domain kinematic plant** — design the margin fix on the frequency-domain
# oracle (tools/analyze/lmpc_closed_loop_oracle.py, the measured 6–16× / 17–67× sensitivity peak), with
# Unity as the final gate. This harness stays as a FAITHFUL two-writer model: use it to confirm a candidate
# fix does not destabilise under the real cadence, and for steady-state/sign work, not to predict the margin.

FINE_DT = 0.025
PERCEPTION_NOISE_LAT = 0.10      # m, 1σ (recording_20260320_222115 straight frames)
PERCEPTION_NOISE_HEADING = 0.022  # rad, 1σ


def run_closed_loop_interframe(kappa: float, speed: float, n_camera: int = 220, d0_right: float = 0.0,
                               cfg: Optional[dict] = None, noise: bool = True,
                               seed: int = 0, interframe_curvature: str = 'signed', writers: int = 2,
                               plant_gain: Optional[float] = None, station_quantisation_m: float = 0.0) -> Dict[str, np.ndarray]:
    """Drive the production VehicleController with BOTH writers around Path(kappa). One camera-frame
    compute_control per 0.05 s and one compute_interframe_steering on the 0.025 s half-tick, plant stepping
    at FINE_DT. Records the at-car offset / command / regime at the camera ticks (what the recorder logs)."""
    cfg = cfg or _production_cfg()
    vc = VehicleController(full_config=cfg)
    vc.longitudinal_controller.max_speed = TRACK_SPEED_LIMIT_MPS
    _g, _law = _plant_for(cfg, plant_gain)
    plant = UnityFramePlant(Path(kappa), speed, d0_right=d0_right,
                            delay_frames=max(1, round(0.10 / FINE_DT)), gain=_g, wheelbase_law=_law, station_quantisation_m=station_quantisation_m)
    rng = np.random.default_rng(seed)
    d, u, regime, u_inter = [], [], [], []
    kappa_cam = 0.0
    for _ in range(n_camera):
        # --- camera frame: full compute_control (perception noise on the observed error) ---
        state, ref = plant.observe()
        kappa_cam = float(ref['curvature'])
        # Production (orchestrator ctx 'curvature_signed') hands the inter-frame writer Unity's groundTruthPathCurvature,
        # which is UNSIGNED (2026-10-17 finding) — 'unsigned_like_production' reproduces that; 'signed' is the plant's κ.
        if interframe_curvature == 'unsigned_like_production':
            kappa_cam = abs(kappa_cam)
        if noise:
            ref = dict(ref)
            nl = float(rng.normal(0, PERCEPTION_NOISE_LAT)); nh = float(rng.normal(0, PERCEPTION_NOISE_HEADING))
            ref['gt_cross_track_lookahead_m'] = ref['gt_cross_track_lookahead_m'] + nl
            ref['gt_cross_track_at_car_m'] = ref['gt_cross_track_at_car_m'] + nl
            ref['gt_cross_track_vehicle_frame_at_car_m'] = ref['gt_cross_track_at_car_m']
            ref['gt_heading_error_rad'] = ref['gt_heading_error_rad'] + nh
        out = vc.compute_control(state, ref, return_metadata=True)
        cmd = float(out['steering'])
        vc.update_last_steering_norm(cmd)
        d.append(plant.d_car_right()); u.append(cmd); regime.append(int(out.get('regime', -9)))
        plant.step(cmd, dt=FINE_DT)
        # --- inter-frame half-tick: compute_interframe_steering on FRESH GT state (no perception noise) ---
        istate, iref = plant.observe()
        res = None if writers < 2 else vc.compute_interframe_steering(
            e_lat=iref['gt_cross_track_road_frame_at_car_m'], e_heading=iref['gt_heading_error_rad'],
            speed=speed, curvature=kappa_cam, dt=FINE_DT,
            imu_yaw_rate=-istate['angular_velocity_y'])
        if res is not None and res.get('steering') is not None:
            icmd = float(res['steering']); vc.update_last_steering_norm(icmd); u_inter.append(icmd)
            plant.step(icmd, dt=FINE_DT)
        else:
            plant.step(cmd, dt=FINE_DT)   # no inter-frame update this cycle: hold the camera command
    return {'d': np.array(d), 'u': np.array(u), 'regime': np.array(regime), 'u_inter': np.array(u_inter)}


def _mode_growth(d: np.ndarray, sl: slice) -> float:
    """Second-half RMS / first-half RMS of the detrended at-car error over `sl` — the recordings' own
    'oscillation amplitude runaway' measure (project_lmpc_speed_margin_r200)."""
    seg = d[sl]
    seg = seg - np.mean(seg)
    h = len(seg) // 2
    first = np.sqrt(np.mean(seg[:h] ** 2)); second = np.sqrt(np.mean(seg[h:] ** 2))
    return float(second / max(1e-6, first))


# ===========================================================================
# 1. The plant obeys the measured contract
# ===========================================================================

class TestPlantMatchesRecordedConventions:

    def test_left_arc_on_centre_has_negative_lookahead_centre_offset(self):
        """hill: lookahead − at-car = −0.184 m for κ=+0.010, Ld=6 → −½Ld²κ = −0.180."""
        p = UnityFramePlant(Path(0.010, straight_m=0.0), speed=6.6)
        p.pos = p.path.point(20.0); p.theta = p.path.heading(20.0)
        _, ref = p.observe()
        assert ref['gt_cross_track_road_frame_at_car_m'] == pytest.approx(0.0, abs=1e-6)
        assert ref['gt_cross_track_lookahead_m'] == pytest.approx(-0.5 * GT_LOOKAHEAD_M ** 2 * 0.010, rel=0.05)
        assert ref['heading'] < 0.0, "path bends left → path heading in vehicle frame is negative (+ = right)"

    def test_right_arc_is_the_exact_mirror(self):
        pl = UnityFramePlant(Path(+0.005, straight_m=0.0), speed=11.6); pr = UnityFramePlant(Path(-0.005, straight_m=0.0), speed=11.6)
        for p in (pl, pr):
            p.pos = p.path.point(30.0); p.theta = p.path.heading(30.0)
        _, a = pl.observe(); _, b = pr.observe()
        for k in ('x', 'heading', 'curvature', 'gt_cross_track_lookahead_m', 'gt_cross_track_at_car_m',
                  'gt_cross_track_road_frame_at_car_m', 'gt_heading_error_rad'):
            assert float(a[k]) == pytest.approx(-float(b[k]), abs=1e-9), k

    def test_car_right_of_centre_reads_positive_road_frame_and_negative_centre_offset(self):
        p = UnityFramePlant(Path(0.0), speed=10.0, d0_right=+0.3)
        _, ref = p.observe()
        assert ref['gt_cross_track_road_frame_at_car_m'] == pytest.approx(+0.3)
        assert ref['gt_cross_track_at_car_m'] == pytest.approx(-0.3)
        assert ref['gt_cross_track_lookahead_m'] == pytest.approx(-0.3)

    def test_positive_command_turns_right_and_unity_yaw_rate_is_negative_on_left_turns(self):
        p = UnityFramePlant(Path(0.0), speed=10.0)
        for _ in range(40):
            p.step(-0.1)                                   # negative command = left (hill: −0.081 on left arcs)
        state, ref = p.observe()
        assert p.yaw_rate_ccw > 0 and state['angular_velocity_y'] < 0
        assert ref['gt_cross_track_road_frame_at_car_m'] < 0, "turning left moves the car LEFT of a straight centre"

    def test_steady_yaw_rate_matches_kappa_v_for_the_recorded_command(self):
        """hill: command −0.081 at 6.6 m/s on κ=0.010 → |ω| ≈ κ·v = 0.066 rad/s (recorded 0.061)."""
        p = UnityFramePlant(Path(0.0), speed=6.6)
        for _ in range(100):
            p.step(-0.081)
        assert abs(p.yaw_rate_ccw) == pytest.approx(0.066, rel=0.25)


# ===========================================================================
# 2. Mirror symmetry of the LMPC wrapper: u(−x) must equal −u(x)
# ===========================================================================

def _wrapper_sequence(sign: float, speed: float = 6.6, kappa: float = 0.010, n: int = 60, entry: int = 10,
                      **mpc_overrides) -> np.ndarray:
    c = MPCController(_production_cfg(**mpc_overrides))
    out, last, dact = [], 0.0, 0.0
    e, psi = 0.28 * sign, 0.01 * sign
    for k in range(n):
        kap = kappa * sign if k >= entry else 0.0
        r = c.compute_steering(e_lat=e, e_heading=psi, current_speed=speed, last_delta_norm=last, kappa_ref=kap,
                               v_target=12.0, v_max=15.0, dt=FRAME_DT, delta_actual_norm=dact)
        u = float(r['steering_normalized']); out.append(u); last = u; dact = 0.8 * dact + 0.2 * u
    return np.array(out)


class TestLMPCMirrorSymmetry:

    def test_steady_state_is_symmetric(self):
        a, b = _wrapper_sequence(+1.0), _wrapper_sequence(-1.0)
        # Tolerance 1e-5, not 1e-6: OSQP is an iterative solver and its last-digit result shifts with the
        # BLAS backend and under xdist worker subprocesses (feedback_mpc_tests_xdist_flaky, feedback_solver_
        # cold_start_determinism). Serial runs sit ~1e-9; a 2026-10-12 full-suite xdist run measured 3.1e-6.
        # 1e-5 still catches a real sign/gain asymmetry (those are O(1e-1)) without flagging solver jitter.
        assert float(np.max(np.abs(a[30:] + b[30:]))) < 1e-5

    def test_arc_entry_is_symmetric(self):
        """FIXED 2026-10-12 (mpc_kappa_transition_warmup_symmetric). The warmup used to fire on a SIGNED
        curvature increase `κ − κ_last > threshold`, so only one arc direction got the rate-relax burst at
        turn-in (left before the sign flip, right after) — asymmetry 0.27. Firing on |κ| rising makes both
        directions get it; entry is now mirror-symmetric to solver precision."""
        a, b = _wrapper_sequence(+1.0), _wrapper_sequence(-1.0)
        assert float(np.max(np.abs(a + b))) < 1e-5

    def test_legacy_signed_warmup_is_asymmetric_at_entry(self):
        """The defect on record: the legacy signed trigger relaxes the rate limit for one arc direction only."""
        a = _wrapper_sequence(+1.0, mpc_kappa_transition_warmup_symmetric=False)
        b = _wrapper_sequence(-1.0, mpc_kappa_transition_warmup_symmetric=False)
        assert float(np.max(np.abs(a + b))) > 0.1


# ===========================================================================
# 3. Feedforward direction: zero error on a LEFT arc must command LEFT (negative)
# ===========================================================================

class TestLMPCFeedforwardDirection:

    @staticmethod
    def _zero_error_command(kappa, speed, sign=None):
        cfg = _production_cfg() if sign is None else _production_cfg(mpc_curvature_sign=sign)
        c = MPCController(cfg); u = 0.0
        for _ in range(8):
            r = c.compute_steering(e_lat=0.0, e_heading=0.0, current_speed=speed, last_delta_norm=u,
                                   kappa_ref=kappa, v_target=12.0, v_max=15.0, dt=FRAME_DT, delta_actual_norm=u)
            u = float(r['steering_normalized'])
        return u

    @pytest.mark.parametrize("kappa,speed", [(+0.010, 6.6), (+0.005, 11.6)])
    def test_zero_error_feedforward_points_into_the_left_arc(self, kappa, speed):
        """Production config (mpc_curvature_sign promoted to -1.0 on 2026-10-11): on an orchestrator LEFT arc
        the zero-error command must be negative, like the recorded -0.081 on hill's left arcs."""
        u = self._zero_error_command(kappa, speed)
        assert u < 0.0, f"zero-error command {u:+.4f} on a left arc must be negative (left)"

    @pytest.mark.parametrize("kappa,speed", [(+0.010, 6.6), (+0.005, 11.6)])
    def test_legacy_sign_pointed_the_feedforward_out_of_the_arc(self, kappa, speed):
        """The defect on record: with curvature_sign 1.0 the LMPC heading row e_heading += steer_gain*delta - kappa*v*dt
        makes +kappa demand +delta (RIGHT) while the orchestrator's +kappa is a LEFT turn — the kinematic feedforward
        opposed every arc (+0.03 to +0.045 for kappa=+0.005 at every speed) and the feedback carried the curve. The NMPC
        path had negated kappa at dispatch since April; the LMPC path never did. Kill-switch: mpc_curvature_sign 1.0."""
        u = self._zero_error_command(kappa, speed, sign=1.0)
        assert u > 0.0, f"legacy zero-error command {u:+.4f} should point out of the left arc (documented defect)"

    def test_feedforward_is_mirror_symmetric(self):
        def ff(k):
            c = MPCController(_production_cfg())
            return float(c.compute_steering(e_lat=0.0, e_heading=0.0, current_speed=6.6, last_delta_norm=0.0, kappa_ref=k,
                                            v_target=12.0, v_max=15.0, dt=FRAME_DT, delta_actual_norm=0.0)['steering_normalized'])
        assert ff(+0.010) == pytest.approx(-ff(-0.010), abs=1e-9)


# ===========================================================================
# 4. Closed loop through the production dispatch, both directions, in Unity's frame
# ===========================================================================

ARCS = [
    pytest.param(+0.010, 6.6, id="hill_R100_left_6.6"),
    pytest.param(-0.010, 6.6, id="R100_right_6.6"),
    pytest.param(-0.005, 11.6, id="mixed_R200_right_11.6"),
    pytest.param(+0.005, 11.6, id="R200_left_11.6"),
    pytest.param(+0.002, 12.0, id="highway_R500_left_12"),
    pytest.param(-0.005, 13.5, id="R200_right_13.5"),
]


class TestClosedLoopUnityFrame:

    @pytest.mark.parametrize("kappa,speed", ARCS)
    def test_production_lmpc_stays_in_lane_on_both_arc_directions(self, kappa, speed):
        r = run_closed_loop(kappa, speed)   # production cfg → the 11-08 plant (DC gain 1.0) by _plant_gain_for
        steady = _arc_frames(speed)
        assert (r['regime'][steady] == int(ControlRegime.LINEAR_MPC)).all(), f"regimes {np.unique(r['regime'][steady])}"
        assert float(np.max(np.abs(r['d']))) < 0.60, f"left the lane: max |d| {np.max(np.abs(r['d'])):.2f} m"
        assert abs(float(np.mean(r['d'][steady]))) < 0.30, f"steady offset {np.mean(r['d'][steady]):+.3f} m"

    def test_legacy_sign_parked_0p3m_outside_at_r200_13p5(self):
        """Speed-margin reproducer on record (T-LATERAL-LMPC-SPEED-MARGIN): with the legacy sign the production LMPC
        parks 0.31 m outside at R200/13.5 m/s (0.19 at 11.6, 0.11 at R500/12 — Unity 0.102). The promoted sign
        halves these (0.16 / 0.07 / 0.05) but does NOT restore the dynamic margin at 11.6 on the real stack
        (Unity 2026-10-11: 3 OOL in 4 flipped runs vs 7 in 5 legacy; the 0.42 Hz mode grows 1.6-3x in both)."""
        r = run_closed_loop(-0.005, 13.5, cfg=_production_cfg(mpc_curvature_sign=1.0))
        assert abs(float(np.mean(r['d'][_arc_frames(13.5)]))) > 0.28

    def test_straight_from_offset_converges_without_sign_reversal(self):
        r = run_closed_loop(0.0, 10.0, n_frames=200, d0_right=+0.3)
        assert r['u'][0] < 0.0, "car right of centre must steer LEFT (negative) first"
        assert abs(float(r['d'][-1])) < 0.05 and float(np.max(np.abs(r['d']))) < 0.35

    @pytest.mark.parametrize("kappa,speed", [(0.010, 6.6), (0.005, 11.6)])
    def test_left_and_right_arcs_reach_mirrored_steady_offsets(self, kappa, speed):
        a, b = run_closed_loop(+kappa, speed), run_closed_loop(-kappa, speed)
        steady = _arc_frames(speed)
        assert float(np.mean(a['d'][steady])) == pytest.approx(-float(np.mean(b['d'][steady])), abs=0.02)

    @pytest.mark.parametrize("owner", ["pp_legacy_routing", "stanley_production"])
    @pytest.mark.parametrize("direction", [+1.0, -1.0], ids=["left", "right"])
    def test_tight_arc_owner_steers_toward_the_reference(self, owner, direction):
        """The tight-arc slot (map κ ≥ mpc_max_map_curvature 0.015) is Stanley's since the 2026-10-16 promotion
        (`stanley_tight_curve_routing`); Pure Pursuit keeps it under the legacy routing and remains the solver-failure
        fallback, so BOTH owners are held to the same sign contract. Sign only — the plant is identified for 6–13 m/s and
        is not a verdict on tight-arc convergence (it diverges at R15 for every controller); the direction of the net
        reaction is asserted. PP is checked at R15/4 m/s as before; Stanley at R40/5.3 m/s, inside the regime where
        the harness is at least stable for it. 2026-11-10: the LMPC that drives the APPROACH runs on the legacy interface here —
        under the fixed set (speed_map, g 1.0, L_eff 3.6) it saturates on this R40 approach, which the plant is not identified for,
        and Stanley's first frames then correct the LMPC's displacement; the fixed set's tight-arc entry is measured in Unity
        (hairpin_15 / s_loop runs), not here."""
        cfg = _production_cfg(**LEGACY_INTERFACE)
        if owner == "pp_legacy_routing":
            cfg['control']['regime']['stanley_tight_curve_routing'] = False
            kappa, speed, want = direction / 15.0, 4.0, int(ControlRegime.PURE_PURSUIT)
        else:
            kappa, speed, want = direction / 40.0, 5.3, int(ControlRegime.STANLEY)
        r = run_closed_loop(kappa, speed, n_frames=260, cfg=cfg)
        on_arc = r['regime'] == want
        assert on_arc.any(), f"{owner}: expected regime {want} on the arc, saw {np.unique(r['regime'])}"
        u = r['u'][on_arc]
        # Net reaction, not every frame (per-frame checks over a >1e-3 deadband were xdist-brittle, 2026-10-12).
        assert np.sign(np.mean(u)) == -direction and abs(np.mean(u)) > 5e-3, \
            f"{owner} must steer into the arc: mean command {np.mean(u):+.4f}, expected sign {-direction:+.0f}"
        wrong = u[np.sign(u) == direction]
        assert not np.any(np.abs(wrong) > 5e-3), f"{owner}: a clearly-large command pointed OUT of the arc: {wrong[np.abs(wrong) > 5e-3]}"


# ===========================================================================
# 5. Two writers, one sign: the camera-frame dispatch and the inter-frame extrapolation
# ===========================================================================

class TestInterframePathSharesTheCurvatureSign:
    """The orchestrator runs the LMPC twice per camera cycle: once through compute_control (camera frame) and
    up to three times through compute_interframe_steering (fresh GT state, orchestrator curvature). On
    2026-10-11 `mpc_curvature_sign: -1` was applied at the camera-frame call site only: the two writers alternated
    opposite-sign commands into Unity (recorded `vehicle/steering_input` flipped sign every frame on hill while
    the camera-frame command sat at −0.105), and the hill arm parked 0.4–0.9 m outside. That Unity A/B was
    invalid, not a refutation. The sign now lives in MPCParams.curvature_sign; this pins both paths to it."""

    @staticmethod
    def _kappa_used_by_both_paths(sign: float, kappa: float = 0.010, speed: float = 6.6):
        from control import mpc_controller as mc
        seen = []
        orig = mc.MPCController.compute_steering
        def spy(self, *a, **k):
            r = orig(self, *a, **k); seen.append(float(r.get('kappa_ref_used'))); return r
        mc.MPCController.compute_steering = spy
        try:
            vc = VehicleController(full_config=_production_cfg(mpc_curvature_sign=sign))
            vc.longitudinal_controller.max_speed = TRACK_SPEED_LIMIT_MPS
            plant = UnityFramePlant(Path(kappa, straight_m=0.0), speed)
            plant.pos = plant.path.point(30.0); plant.theta = plant.path.heading(30.0)
            state, ref = plant.observe()
            for _ in range(3):
                vc.compute_control(state, ref, return_metadata=True)
            camera = seen[-1]
            seen.clear()
            r = vc.compute_interframe_steering(e_lat=0.0, e_heading=0.0, speed=speed, curvature=kappa, dt=0.033)
            assert r is not None, "inter-frame path must run while the regime is LINEAR_MPC"
            interframe = seen[-1]
        finally:
            mc.MPCController.compute_steering = orig
        return camera, interframe

    @pytest.mark.parametrize("sign", [1.0, -1.0], ids=["legacy", "flipped"])
    def test_both_paths_hand_the_solver_the_same_signed_curvature(self, sign):
        camera, interframe = self._kappa_used_by_both_paths(sign)
        assert camera == pytest.approx(sign * 0.010, abs=1e-9)
        assert interframe == pytest.approx(sign * 0.010, abs=1e-9)

    def test_interframe_command_agrees_in_sign_with_the_camera_frame_command(self):
        """Same state, same sign: the two writers must not fight (left arc → both negative)."""
        vc = VehicleController(full_config=_production_cfg())
        vc.longitudinal_controller.max_speed = TRACK_SPEED_LIMIT_MPS
        plant = UnityFramePlant(Path(0.010, straight_m=0.0), 6.6, d0_right=0.05)
        plant.pos = plant.path.point(30.0) + 0.05 * np.array([0.0, -1.0]); plant.theta = plant.path.heading(30.0)
        out = None
        for _ in range(3):
            state, ref = plant.observe(); out = vc.compute_control(state, ref, return_metadata=True)
        inter = vc.compute_interframe_steering(e_lat=float(out['mpc_e_lat']), e_heading=float(out['mpc_e_heading']),
                                               speed=6.6, curvature=0.010, dt=0.033)
        assert out['steering'] < 0 and inter['steering'] < 0, (out['steering'], inter['steering'])


# ===========================================================================
# 6. Harness calibration against Unity (known-good / known-bad rule)
# ===========================================================================

class TestInterframeHarnessIsAFaithfulTwoWriterModel:
    """The inter-frame harness runs both writers at the real cadence. It is NOT a margin predictor (see the
    NEGATIVE RESULT note above the function): these smoke tests pin only what is robust, so the tool does
    not rot and nobody mistakes it for a margin gate."""

    def test_both_writers_run_and_the_arc_stays_in_regime_one(self):
        r = run_closed_loop_interframe(-0.005, 11.6, n_camera=200, noise=False)
        assert set(r['regime'].tolist()) == {int(ControlRegime.LINEAR_MPC)}
        assert np.all(np.isfinite(r['d'])) and float(np.max(np.abs(r['d']))) < 0.6

    def test_the_second_writer_adds_command_activity_the_single_rate_loop_lacks(self):
        """The whole point of the upgrade: the inter-frame path puts real steering between camera frames.
        Under perception noise its arc command std is far above the single-rate loop's (~0.001)."""
        sl = slice(int((40.0 / 11.6 + 4.0) / FRAME_DT), None)
        single = run_closed_loop(-0.005, 11.6, n_frames=400)
        inter = run_closed_loop_interframe(-0.005, 11.6, n_camera=400, noise=True, seed=0)
        assert float(np.std(single['u'][sl])) < 0.01
        assert float(np.std(inter['u'][slice(int((40.0 / 11.6 + 4.0) / FRAME_DT), None)])) > 0.02

    @pytest.mark.parametrize("kappa,speed", [(-0.005, 11.6), (+0.002, 12.0), (+0.010, 6.6)])
    def test_does_not_claim_to_separate_the_margin(self, kappa, speed):
        """Documents the negative result as an executable fact: mean mode-growth over seeds does NOT exceed
        1.5 on the reproducer and is not cleanly below 1.0 on the stable arcs — i.e. this metric cannot gate
        the margin. If a future plant upgrade makes the reproducer robustly separate, DELETE this test and
        promote the harness to a margin gate (and update the NEGATIVE RESULT note)."""
        def arc(n):
            return slice(int((40.0 / speed + 4.0) / FRAME_DT), n)
        g = np.mean([_mode_growth(run_closed_loop_interframe(kappa, speed, n_camera=400, noise=True, seed=s)['d'],
                                   arc(400)) for s in range(4)])
        assert 0.6 < g < 1.6, f"mode-growth {g:.2f} — if this now separates reproducer from stable, see docstring"


class TestHarnessCalibration:
    """A harness that cannot reproduce Unity's ranking is missing a mechanism — diff the plant, do not trust it.
    Legacy sign, production config, steady at-car offset: highway R500 @12 Unity +0.094 m / harness +0.107;
    hill R100 @6.6 Unity +0.05–0.08 (command −0.081) / harness +0.033 (−0.096); mixed R200 @11.6 Unity 0.33–0.49 RMSE
    and 2/2 out-of-lane with the lateral budget on / harness 0.19 m steady (the kinematic plant has no inter-frame
    writer and no perception noise, so it under-states the margin loss). The flipped-sign Unity arms of 2026-10-11
    are NOT calibration points: they flipped one writer of two (TestInterframePathSharesTheCurvatureSign)."""

    @staticmethod
    def _steady(kappa, speed, sign):
        r = run_closed_loop(kappa, speed, cfg=_production_cfg(mpc_curvature_sign=sign, **LEGACY_REFERENCE))
        return float(np.mean(np.abs(r['d'][_arc_frames(speed)]))), float(np.max(np.abs(r['d'])))

    @pytest.mark.parametrize("kappa,speed,sign,unity_signed", [
        pytest.param(+0.002, 12.0, 1.0, +0.102, id="highway_R500_left_12-legacy"),
        pytest.param(+0.002, 12.0, -1.0, +0.048, id="highway_R500_left_12-flipped"),
        pytest.param(+0.010, 6.6, 1.0, +0.050, id="hill_R100_left_6.6-legacy"),
        pytest.param(+0.010, 6.6, -1.0, -0.070, id="hill_R100_left_6.6-flipped"),
    ])
    def test_steady_offset_matches_the_valid_unity_ab_within_0p04m(self, kappa, speed, sign, unity_signed):
        """Valid A/B 2026-10-11 20:25–21:04 (sign in MPCParams, 5 pairs/track, steady arc frames): highway
        +0.102 → +0.048 m, hill +0.050 → −0.070 m. Harness: +0.107 → +0.048, +0.033 → −0.082."""
        harness = self._steady_signed(kappa, speed, sign)
        assert harness == pytest.approx(unity_signed, abs=0.04), f"harness {harness:+.3f} vs Unity {unity_signed:+.3f}"

    @staticmethod
    def _steady_signed(kappa, speed, sign):
        r = run_closed_loop(kappa, speed, cfg=_production_cfg(mpc_curvature_sign=sign, **LEGACY_REFERENCE))
        return float(np.mean(r['d'][_arc_frames(speed)]))

    # 2026-11-13 PM: pins re-measured on the corrected driver (the sent command committed through update_last_steering_norm each frame, dt 0.05) —
    # the legacy arm now reads hill 6.6 +0.0506 vs Unity +0.050 (was +0.033 with the uncommitted warm start).
    @pytest.mark.parametrize("kappa,speed,legacy_m,flipped_m", [
        pytest.param(+0.010, 6.6, +0.0506, -0.0645, id="hill_R100_left_6.6"),
        pytest.param(+0.010, 9.8, +0.2825, +0.0818, id="R100_left_9.8"),
        pytest.param(-0.005, 11.6, -0.192, -0.073, id="mixed_R200_right_11.6"),
        pytest.param(+0.002, 12.0, +0.107, +0.048, id="highway_R500_left_12"),
    ])
    def test_flipping_the_sign_for_both_writers_moves_the_car_inward_on_every_arc(self, kappa, speed, legacy_m, flipped_m):
        """What a VALID Unity A/B (both writers flipped) must show. The flip always moves the car toward the
        inside of the arc; it shrinks |offset| from 9.8 m/s up but OVERSHOOTS inside at 6.6 m/s (0.033 out →
        0.082 in): the lookahead reference `−gt_cross_track_lookahead` carries a −½Ld²κ bias (0.18 m at R100)
        that the wrong-way feedforward happened to cancel. The sign is half of the curve-offset story; the
        reference bias is the other half. If Unity disagrees with these numbers, diff the plant
        (feedback_harness_sensor_frame_and_ab_loop) — do not tune."""
        inward = -np.sign(kappa)                      # left arc: inward = negative (left) in +right coordinates
        legacy, flipped = self._steady_signed(kappa, speed, 1.0), self._steady_signed(kappa, speed, -1.0)
        assert legacy == pytest.approx(legacy_m, abs=0.02) and flipped == pytest.approx(flipped_m, abs=0.02), (legacy, flipped)
        assert (flipped - legacy) * inward > 0.04, "flip must move the car inward"
        if speed >= 9.0:
            assert abs(flipped) < abs(legacy)


class TestInterframeWriterCurvatureSign:
    # The 2026-10-17 reproducer was measured with the lookahead-reference camera writer; it runs on that reference (LEGACY_REFERENCE),
    # as the calibration tests do — a reproducer runs on the configuration it was measured against (2026-11-10).
    """2026-10-17 (T-LATERAL-DUAL-CURVATURE-SIGN): the orchestrator hands compute_interframe_steering
    `gated['current_path_curvature']` = Unity's groundTruthPathCurvature, which is UNSIGNED (on sweeping_highway, all left
    curves, reference_point_curvature is +0.0033 on every frame), while the camera-frame writer runs the solver on the signed
    map horizon. Feedback keeps the inter-frame SIGN right, but its feedforward fights on every RIGHT-hand curve: at R200 /
    8 m/s the inter-frame command falls to 0.28 of the camera-frame command (0.71 with a signed feed), the camera writer
    overcompensates (+0.087 vs +0.066) and the steady offset doubles (−0.077 vs −0.038 m). Left-hand curves are untouched by
    luck — mixed_radius (all right) 95–98 with a weave vs sweeping (all left) 99.3. This runner had always handed the
    inter-frame call the plant's SIGNED κ (the sensor-model mismatch that hid it). Production fix:
    `trajectory.mpc.mpc_interframe_curvature_source: map_signed`."""

    @staticmethod
    def _steady(r):
        cam = r['u'][len(r['u']) // 2:]; inter = r['u_inter'][len(r['u_inter']) // 2:]; d = r['d'][len(r['d']) // 2:]
        assert cam.size > 50 and inter.size > 50
        return float(np.mean(cam)), float(np.mean(inter)), float(np.mean(d))

    def test_signed_feed_is_mirror_symmetric_across_turning_direction(self):
        L = self._steady(run_closed_loop_interframe(+0.005, 8.0, n_camera=400, noise=False, interframe_curvature='signed', cfg=_production_cfg(**LEGACY_REFERENCE)))
        R = self._steady(run_closed_loop_interframe(-0.005, 8.0, n_camera=400, noise=False, interframe_curvature='signed', cfg=_production_cfg(**LEGACY_REFERENCE)))
        assert L[1] / L[0] == pytest.approx(R[1] / R[0], abs=0.05)           # same inter/camera ratio both ways
        assert L[2] == pytest.approx(-R[2], abs=0.01)                         # mirrored steady offset

    def test_unsigned_feed_is_harmless_on_a_left_curve(self):
        S = self._steady(run_closed_loop_interframe(+0.005, 8.0, n_camera=400, noise=False, interframe_curvature='signed', cfg=_production_cfg(**LEGACY_REFERENCE)))
        U = self._steady(run_closed_loop_interframe(+0.005, 8.0, n_camera=400, noise=False, interframe_curvature='unsigned_like_production', cfg=_production_cfg(**LEGACY_REFERENCE)))
        assert U[1] / U[0] == pytest.approx(S[1] / S[0], abs=0.05) and U[2] == pytest.approx(S[2], abs=0.01)

    def test_unsigned_feed_starves_the_interframe_writer_on_a_right_curve(self):
        """The defect on record: inter-frame command < 0.5 of the camera command and the steady offset ≥ 1.5× the signed case."""
        S = self._steady(run_closed_loop_interframe(-0.005, 8.0, n_camera=400, noise=False, interframe_curvature='signed', cfg=_production_cfg(**LEGACY_REFERENCE)))
        U = self._steady(run_closed_loop_interframe(-0.005, 8.0, n_camera=400, noise=False, interframe_curvature='unsigned_like_production', cfg=_production_cfg(**LEGACY_REFERENCE)))
        assert np.sign(U[1]) == np.sign(U[0])                                 # sign survives (feedback) ...
        assert U[1] / U[0] < 0.5 and S[1] / S[0] > 0.6                        # ... magnitude does not
        assert abs(U[2]) > 1.5 * abs(S[2])


# ===========================================================================
# 8. One reference for both writers (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3, 2026-11-10)
# ===========================================================================

class TestOneReferenceTwoWriters:
    """The camera writer's lookahead e_lat is e_car + Ld·sin ψ + ½Ld²κ_left (the recordings' identity, residual ≤ 0.03 m); the
    inter-frame writer steers to e_car. ONE_REFERENCE / ONE_REFERENCE_COST feed both writers the at-car error (the latter keeps the
    heading preview as the lookahead-augmented cost with ONE Ld) so the two QP inputs agree — measured in Unity 2026-11-10, NOT
    promoted (tasks.md). Direction-only on this plant: its 0.45 lateral ratio carries an outside load Unity does not (at-car
    R200 right @ 13.5: legacy −0.161 → at-car −0.258 → with the cost −0.315 m), so no steady offset here is a Unity prediction."""

    def test_harness_lookahead_field_obeys_the_recordings_identity(self):
        """Drive onto the left R100 arc first (the harness path has a straight run-in), then check the geometry at the car."""
        _, plant = self._writer_inputs(_production_cfg(**ONE_REFERENCE), n_camera=150)
        _, ref = plant.observe()
        kappa_here = float(ref['curvature'])
        assert kappa_here == pytest.approx(0.010, rel=0.05)              # on the arc
        e_look = -ref['gt_cross_track_lookahead_m']
        d = ref['gt_cross_track_road_frame_at_car_m']; psi = ref['gt_heading_error_rad']; Ld = ref['gt_lookahead_distance_m']
        assert Ld == GT_LOOKAHEAD_M
        assert e_look == pytest.approx(d + Ld * math.sin(psi) + 0.5 * Ld ** 2 * kappa_here, abs=0.01)

    @staticmethod
    def _writer_inputs(cfg, n_camera=120, kappa=+0.010, speed=8.8):
        """Run both writers and capture the e_lat / Ld each hands the QP (wrapping MPCController.compute_steering)."""
        vc = VehicleController(full_config=cfg)
        vc.longitudinal_controller.max_speed = TRACK_SPEED_LIMIT_MPS
        plant = UnityFramePlant(Path(kappa), speed, delay_frames=max(1, round(0.10 / FINE_DT)))
        calls = []
        real = vc._mpc_controller.compute_steering

        def spy(*a, **kw):
            res = real(*a, **kw)
            calls.append((kw.get('e_lat'), kw.get('lookahead_distance', 'missing'), res.get('preview_ld_m')))
            return res
        vc._mpc_controller.compute_steering = spy
        for _ in range(n_camera):
            state, ref = plant.observe()
            out = vc.compute_control(state, ref, return_metadata=True)
            cmd = float(out['steering']); vc.update_last_steering_norm(cmd); plant.step(cmd, dt=FINE_DT)
            istate, iref = plant.observe()
            res = vc.compute_interframe_steering(e_lat=iref['gt_cross_track_road_frame_at_car_m'], e_heading=iref['gt_heading_error_rad'],
                                                 speed=speed, curvature=float(ref['curvature']), dt=FINE_DT, imu_yaw_rate=-istate['angular_velocity_y'])
            icmd = float(res['steering']) if res else cmd
            vc.update_last_steering_norm(icmd); plant.step(icmd, dt=FINE_DT)
        return calls, plant

    def test_one_reference_writers_agree_on_the_qp_input_and_share_one_ld(self):
        calls, _ = self._writer_inputs(_production_cfg(**ONE_REFERENCE_COST))
        cam = calls[-20::2]; inter = calls[-19::2]                       # alternate camera / inter-frame calls at the end of the run
        gaps = [abs(c[0] - i[0]) for c, i in zip(cam, inter)]
        assert max(gaps) < 0.02, gaps                                    # both writers hand the QP the at-car error
        assert all(c[1] == pytest.approx(GT_LOOKAHEAD_M) for c in cam)  # camera frame passes the GT Ld
        assert all(i[1] is None for i in inter)                         # inter-frame passes None → inherits
        assert all(abs(x[2] - GT_LOOKAHEAD_M) < 1e-6 for x in cam + inter)   # and both ran the cost with Ld 6.0

    def test_legacy_reference_writers_disagree_by_the_geometry(self):
        calls, _ = self._writer_inputs(_production_cfg(**LEGACY_REFERENCE))
        cam = calls[-20::2]; inter = calls[-19::2]
        gaps = [c[0] - i[0] for c, i in zip(cam, inter)]
        assert 0.08 < np.mean(gaps) < 0.25                               # ½Ld²κ = 0.18 at R100 plus Ld·sin ψ of the harness car's inward heading
        assert all(x[2] == 0.0 for x in cam + inter)                     # cost off on the legacy arm

    def test_camera_only_legacy_sits_further_inside_than_two_writers(self):
        """The hold-fraction mechanism: with the inter-frame writer off, the lookahead reference's geometry sets the whole offset."""
        cfg = _production_cfg(**LEGACY_REFERENCE)
        two = run_closed_loop_interframe(+0.010, 8.8, n_camera=200, cfg=cfg, noise=False, writers=2)
        one = run_closed_loop_interframe(+0.010, 8.8, n_camera=200, cfg=cfg, noise=False, writers=1)
        d2 = float(np.mean(two['d'][120:])); d1 = float(np.mean(one['d'][120:]))
        assert d1 < d2 - 0.03, (d1, d2)                                  # camera-only is further left (inside the left arc)


class TestLaunchHandOff:
    """T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE (2026-11-11): a regime crossfade blends from the OUTGOING controller's command. With the
    perception reference 3 m right (highway_3lane: the CV fallback's mis-paired dividers) the Pure Pursuit pipeline sits at its clip; the
    legacy partner (`pp_pipeline`) injects it into both launch windows (Unity: 1.06 m at 4 s), `stanley_law` does not."""

    def test_launch_walks_through_both_windows(self):
        r = run_launch(_blend_partner_cfg('stanley_law'), ref_x_offset_m=0.0)
        regs = [int(x) for x in r['regime']]
        assert -1 in regs and regs[-1] == 1, set(regs)                     # Stanley at low speed, LMPC once the ramp passes 2.5 m/s
        assert np.sum(r['w'] < 1.0) >= 10                                  # at least one crossfade window seen

    def test_legacy_partner_injects_the_perception_reference(self):
        r = run_launch(_blend_partner_cfg('pp_pipeline'), ref_x_offset_m=3.0)
        assert np.max(np.abs(r['d'][: int(4.0 / FRAME_DT)])) >= 0.08, np.max(np.abs(r['d']))   # 0.104 on the corrected driver (0.15+ with the uncommitted warm start); stanley_law ≤ 0.05 below
        win = r['w'] < 1.0
        assert np.max(np.abs(r['u'][win])) >= 0.2

    def test_stanley_law_partner_ignores_the_perception_reference(self):
        r = run_launch(_blend_partner_cfg('stanley_law'), ref_x_offset_m=3.0)
        assert np.max(np.abs(r['d'])) <= 0.05, np.max(np.abs(r['d']))
        win = r['w'] < 1.0
        assert np.max(np.abs(r['u'][win])) <= 0.05

    def test_agreeing_perception_makes_the_arms_identical(self):
        a = run_launch(_blend_partner_cfg('pp_pipeline'), ref_x_offset_m=0.0)
        b = run_launch(_blend_partner_cfg('stanley_law'), ref_x_offset_m=0.0)
        assert np.max(np.abs(a['u'] - b['u'])) < 2e-3 and np.max(np.abs(a['d'] - b['d'])) < 2e-3


def run_straight_into_arc(cfg: Optional[dict] = None, straight_m: float = 150.0, kappa: float = 1.0 / 60.0, speed: float = 12.0,
                          n_frames: int = 400) -> Dict[str, np.ndarray]:
    """A long straight into a tight arc at speed on the production controller: when does Stanley take over relative to the arc start?
    (T-REGIME-PREVIEW-HANDOFF-TOO-EARLY, 2026-11-11.) Returns d, u, regime, s (station), t_arc (arc start time), t_switch."""
    cfg = cfg or _production_cfg()
    vc = VehicleController(full_config=cfg)
    vc.longitudinal_controller.max_speed = TRACK_SPEED_LIMIT_MPS
    plant = UnityFramePlant(Path(kappa, straight_m=straight_m), speed, gain=_plant_for(cfg, None)[0], wheelbase_law=_plant_for(cfg, None)[1], entry_preview=True)
    d, u, regime, s_arr = [], [], [], []
    for _ in range(n_frames):
        state, ref = plant.observe()
        out = vc.compute_control(state, ref, return_metadata=True)
        cmd = float(out['steering'])
        d.append(ref['gt_cross_track_road_frame_at_car_m']); u.append(cmd); regime.append(int(out.get('regime', -9)))
        s_arr.append(float(plant.path.nearest(plant.pos)[0]))
        plant.step(cmd)
    d, regime, s_arr = np.array(d), np.array(regime), np.array(s_arr)
    t = np.arange(n_frames) * FRAME_DT
    sw = np.where((regime[1:] == -1) & (regime[:-1] != -1))[0]
    return {'d': d, 'u': np.array(u), 'regime': regime, 's': s_arr, 't': t,
            't_arc': float(t[np.argmax(s_arr >= straight_m)]), 't_switch': float(t[sw[0] + 1]) if len(sw) else float('nan')}


def _preview_cfg(mode: str) -> dict:
    cfg = _production_cfg()
    cfg['control']['regime']['regime_preview_mode'] = mode
    return cfg


class TestHandoffLead:
    """T-REGIME-PREVIEW-HANDOFF-TOO-EARLY (2026-11-11): the tight-curve hand-off arms within the hand-off horizon v·1.6 s, not as soon as the
    next curve is anywhere on the map. 150 m straight into R60 at 12 m/s; the harness's entry-preview stand-in sees the arc from 62 m."""

    def test_legacy_preview_hands_off_as_soon_as_the_arc_is_on_the_horizon(self):
        r = run_straight_into_arc(_preview_cfg('curve_entry_preview'))
        assert r['t_arc'] - r['t_switch'] > 3.0, (r['t_arc'], r['t_switch'])            # measured 4.3 s (62 m horizon − hold)

    def test_handoff_horizon_hands_off_just_before_the_arc(self):
        r = run_straight_into_arc(_preview_cfg('handoff_horizon'))
        lead = r['t_arc'] - r['t_switch']
        assert 0.3 <= lead <= 1.6, lead                                                   # measured 0.8 s: 1.6 s horizon − the 15-frame hold
        assert np.sum((r['regime'] == -1) & (r['s'] < 150.0)) <= 25                       # Stanley on the straight only for the blend tail

    def test_both_arms_enter_and_track_the_arc_on_stanley_alike(self):
        a = run_straight_into_arc(_preview_cfg('curve_entry_preview')); b = run_straight_into_arc(_preview_cfg('handoff_horizon'))
        for r in (a, b):
            assert (r['regime'][r['s'] >= 150.0] == -1).all()                            # every arc frame on Stanley
        on_arc = lambda r: r['d'][r['s'] >= 160.0]
        assert abs(np.sqrt(np.mean(on_arc(a) ** 2)) - np.sqrt(np.mean(on_arc(b) ** 2))) < 0.01   # measured 0.160 both


class TestPlantGeneration:
    """2026-11-13 (T-LMPC-LOOP-GAIN-VS-SPEED Phase 0): the harness plant's steer-to-yaw wheelbase is a PLANT-GENERATION fact, like its DC gain.
    Unity's sub-stepped tyre (player 2026-11-08) reads tan(wheel)/κ_car 3.60 ± 0.07 on settled arcs at 9.8, 12.0 and 15.0 m/s — speed-independent
    and equal to the model's mpc_plant_leff_m; the 10-11 law 2.5·(1 + 0.0046 v²) (the old tyre) read 5.09 m at 15 m/s and gave the lane-change
    harness a 30 m per 1/m steady κ offset at 14.5 m/s that Unity does not have (−0.004 m on the h11 15 m/s arc). The fixed command interface
    selects the 11-08 plant; the legacy interface and every explicit plant_gain keep the 10-11 plant (TestHarnessCalibration's pins)."""

    def test_fixed_set_drives_the_constant_wheelbase_plant(self):
        g, law = _plant_for(_production_cfg(), None)
        assert g == PLANT_DC_GAIN_2026_11_08 and law(15.0) == pytest.approx(3.6) and law(5.0) == pytest.approx(3.6)

    def test_legacy_interface_and_explicit_gain_keep_the_2026_10_11_law(self):
        g, law = _plant_for(_production_cfg(**LEGACY_REFERENCE), None)
        assert g == ACTUATOR_GAIN and law(15.0) == pytest.approx(2.5 * (1 + 0.0046 * 225), rel=1e-6) and law(9.8) == pytest.approx(3.6, abs=0.01)
        g2, law2 = _plant_for(_production_cfg(), 0.8)
        assert g2 == 0.8 and law2 is l_eff_legacy_2026_10_11

    def test_steady_kappa_offset_at_speed_is_small_on_the_right_plant(self):
        """Production controller, constant κ 0.0048 at 14.5 m/s: the shipped law parked the car 0.146 m outside (30 m per 1/m — a 36 % L_eff mismatch);
        on the 11-08 plant the steady offset is the loop's actuator-lag residual only (0.043 m, 9 m per 1/m)."""
        cfg = _production_cfg(); cfg['trajectory']['mpc']['mpc_actuator_model_enabled'] = True; cfg['trajectory']['mpc']['mpc_actuator_speed_gate_mps'] = 0.0
        r = run_closed_loop(0.0048, 14.5, n_frames=400, cfg=cfg)
        off = np.asarray(r[list(r.keys())[0]], float); ss = float(off[-100:].mean())
        assert abs(ss) <= 0.01, ss                                                     # 0.000: the loop holds a constant arc exactly once the warm start is committed
        legacy = run_closed_loop(0.0048, 14.5, n_frames=400, cfg=cfg, plant_gain=1.0)   # explicit gain → the legacy law: the false reproducer
        ss_leg = float(np.asarray(legacy[list(legacy.keys())[0]], float)[-100:].mean())
        assert abs(ss_leg) > 0.05 and abs(ss_leg) > 4 * abs(ss), (ss_leg, ss)             # 0.079 vs 0.000 on the corrected driver
