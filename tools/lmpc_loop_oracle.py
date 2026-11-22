#!/usr/bin/env python3
"""LMPC closed-loop oracle on an ARC — the production controller against the identified plant, judged by the production metric.

T-LMPC-ARC-OSCILLATION-GROWTH-R100 (2026-11-09). The straight-line oracle (`tools/analyze/lmpc_closed_loop_oracle.py`, 2026-10-11)
drives `MPCSolver` directly in the solver's own convention, at a fixed 50 ms, on the 10-11 plant, with κ = 0 — so it never saw the
κ-scheduled `q_lat`, the two-solver speed-gate dispatch, `curvature_sign` or the arc at all, and its first run off a straight (11-09)
disagreed between +κ and −κ. This module closes the loop through `VehicleController.compute_control` (the camera-frame writer, Smith
predictor, κ-schedule, gate dispatch and sign handling are production's) around the sign-contract harness's `Path` / `UnityFramePlant`
(Unity's measured frame, calibrated for the steady arc offset), with:

  * the plant as a named identification — `PLANT_2026_11_08` (sub-stepped tyre: 0.87 of the max-steer map per unit, τ 0.25 s,
    0.10 s pipeline delay as a TIME, lateral displacement 1.0 × Ackermann) and `PLANT_2026_10_11` (0.80, τ 0.25, 0.10 s, lateral
    0.45 × Ackermann — the limit-cycling tyre slid against the turn);
  * a per-frame dt pattern — `CADENCE_ASLEEP` (0.034, 0.070 s: the nightly, display asleep) / `CADENCE_AWAKE` (0.050: vsync-locked);
  * two outputs per cell: a ring-down on the arc scored by `drive_summary_core.oscillation_envelope_growth()` (the Control
    "Oscillation Growth" metric: stretches, growing, slope, ρ) plus the steady at-car offset, and the multisine loop sensitivity
    |G_ur| at the tones when an `InjectionConfig` is given (added AFTER the controller, as `_pf_send_control` does).

`acceptance()` is the gate: symmetry (±κ), the 12 m/s straight sensitivity pin (233841: 1.4–1.7×), the R100 @ 8.9 m/s steady offsets
per solver (recordings 2026-11-08: actuator −0.083 m, kinematic −0.002 m) and the SPLIT (kinematic solver at the κ-scheduled q_lat
grows on R100 @ 8.9, the actuator solver does not). Rankings (`rank()`) are read only when the gate passes.

Usage: python3 tools/lmpc_loop_oracle.py --acceptance [--cadence asleep|awake|both] [--plant 1108|1011]
       python3 tools/lmpc_loop_oracle.py --rank
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path as _P
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from av_stack.config import load_config                                     # noqa: E402
from control.pid_controller import VehicleController                        # noqa: E402
from tools.drive_summary_core import oscillation_envelope_growth            # noqa: E402
from tools.sysid_injection import InjectionConfig                           # noqa: E402
from tests.test_lateral_sign_contract import (                              # noqa: E402  (tools importing tests has precedent)
    Path, UnityFramePlant, TRACK_SPEED_LIMIT_MPS, max_steer_map,
)

# ---------------------------------------------------------------------------------------------------------------------
# Plants and cadences
# ---------------------------------------------------------------------------------------------------------------------
PLANT_2026_11_08 = dict(gain=1.0, tau_s=0.25, delay_s=0.10, lateral_ratio=1.0)    # DC gain: wheel actual / desired 1.03–1.07 on the 11-08 arcs; the 0.87 of 233841 is |1/(1+jωτ)| at 0.45 Hz
PLANT_2026_11_08_MIDBAND = dict(gain=0.87, tau_s=0.25, delay_s=0.10, lateral_ratio=1.0)  # the mid-band reading taken as a DC gain (what the first cut used)
PLANT_2026_10_11 = dict(gain=0.80, tau_s=0.25, delay_s=0.10, lateral_ratio=0.45)  # sysid_2026-10-11 (re-read per rad 2026-11-08)
PLANTS = {"1108": PLANT_2026_11_08, "1108mid": PLANT_2026_11_08_MIDBAND, "1011": PLANT_2026_10_11}
CADENCE_ASLEEP: Tuple[float, ...] = (0.034, 0.070)
CADENCE_AWAKE: Tuple[float, ...] = (0.050,)
CADENCES = {"asleep": CADENCE_ASLEEP, "awake": CADENCE_AWAKE}
# Operating points (κ signed +left, m/s): the arcs the 2026-11-09 measurement named.
OPERATING_POINTS = {
    "straight 8.9": (0.0, 8.9), "straight 12.0": (0.0, 12.0),
    "R100 @ 8.9 (hill)": (0.010, 8.9), "R300 @ 11.2 (sweeping)": (1.0 / 300.0, 11.2),
    "R200 @ 11.8 (mixed)": (-0.005, 11.8), "R500 @ 12.0 (highway)": (0.002, 12.0),
}
# 2026-11-08 hill recordings, 14 arc stretches: steady at-car offset (+right; left arcs → inside is negative) per solver.
MEASURED_R100_OFFSET_M = {"actuator": -0.083, "kinematic": -0.002}
MEASURED_OFFSET_TOL_M = 0.03
# 233841 (12.0 m/s straight, amplitude 0.25, actuator solver above the gate): |G_ur| mid-band 1.4–1.7×.
MEASURED_SENS_12MPS = (1.4, 1.7)
SENS_TOL_FRACTION = 0.30
SYMMETRY_TOL = 0.05
GROWTH_RATIO_MIN = 1.5          # demeaned envelope, last 4-s window / first 4-s window after a 3-s settle on the arc
GROWTH_MIN_ENV_M = 0.010        # and the last window must be a real oscillation (164254 arc 1: 0.008 → 0.020 m), not solver noise


@dataclass
class OraclePlant(UnityFramePlant):
    """UnityFramePlant with the pipeline delay as a TIME (any dt pattern) and the old tyre's lateral ratio."""
    delay_s: float = 0.10
    lateral_ratio: float = 1.0
    _tq: List[Tuple[float, float]] = field(default_factory=list)
    _applied: float = 0.0
    _t: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        self._tq = []
        self._applied = 0.0
        self._t = 0.0

    def step(self, command: float, dt: float = 0.05) -> None:   # noqa: D401
        self._t += dt
        self._tq.append((self._t - dt + self.delay_s, float(command)))
        while self._tq and self._tq[0][0] <= self._t:
            self._applied = self._tq.pop(0)[1]
        target = self.gain * max_steer_map(self.speed) * self._applied
        a = dt / max(self.tau_s, 1e-6)
        self.wheel_rad += (target - self.wheel_rad) * min(1.0, a)
        from tests.test_lateral_sign_contract import l_eff
        self.yaw_rate_ccw = -self.speed * math.tan(self.wheel_rad) / l_eff(self.speed)
        self.theta += self.yaw_rate_ccw * dt
        if self.lateral_ratio >= 1.0:
            direction = self.theta
        else:
            # Limit-cycling tyre (10-11): the body slid against the turn — a fraction of the heading error does not become
            # lateral displacement. Velocity direction = path heading + ratio × (heading − path heading).
            _, _, th_path = self.path.nearest(self.pos)
            direction = th_path + self.lateral_ratio * ((self.theta - th_path + math.pi) % (2 * math.pi) - math.pi)
        self.pos = self.pos + self.speed * dt * np.array([math.cos(direction), math.sin(direction)])


REFERENCE_ARMS = {   # T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3 (2026-11-10): the camera writer's reference / preview arms
    'P_lookahead': dict(mpc_e_lat_reference_mode='lookahead_gt_legacy', mpc_lookahead_cost_enabled=False),   # pre-2026-11-10 production
    'C1_at_car': dict(mpc_e_lat_reference_mode='at_car_gt_legacy', mpc_lookahead_cost_enabled=False),         # one reference, no preview — Unity 2026-11-10: writers agree, offset = model load; not promoted
    'C2_at_car_cost': dict(mpc_e_lat_reference_mode='at_car_gt_legacy', mpc_lookahead_cost_enabled=True,       # measured 2026-11-10: DC gain on e_car collapses (hill +0.08…+0.16 outside)
                           mpc_lookahead_cost_distance_source='gt_lookahead'),
    # items 1–2 (2026-11-10): the command interface (×0.7 legacy), the plant L_eff (3.6 vs 2.5/0.78) and the actuator-row feedforward
    'A_legacy_interface': dict(mpc_e_lat_reference_mode='at_car_gt_legacy', mpc_lookahead_cost_enabled=False, mpc_output_units='normalized_legacy',
                               mpc_plant_gain_model='kinematic', mpc_actuator_gain_ratio=0.78, mpc_feedforward_wheelbase_m=3.65, mpc_ff_decomposition_actuator_consistent=False, mpc_actuator_state_source='measured'),
    'V1_model_fix': dict(mpc_e_lat_reference_mode='at_car_gt_legacy', mpc_lookahead_cost_enabled=False, mpc_output_units='speed_map',
                         mpc_plant_gain_model='measured_leff', mpc_plant_leff_m=3.6, mpc_actuator_gain_ratio=1.0, mpc_feedforward_wheelbase_m=0.0, mpc_ff_decomposition_actuator_consistent=True, mpc_actuator_state_source='command'),
}


LEGACY_PRODUCTION_2026_11_09 = dict(   # the LMPC the oracle's acceptance gate and negative result were recorded against (journal #71)
    mpc_output_units='normalized_legacy', mpc_plant_gain_model='kinematic', mpc_actuator_gain_ratio=0.78, mpc_feedforward_wheelbase_m=3.65,
    mpc_ff_decomposition_actuator_consistent=False, mpc_actuator_state_source='measured',
    mpc_e_lat_reference_mode='lookahead_gt_legacy', mpc_lookahead_cost_enabled=False)


def oracle_cfg(actuator: bool, gate_mps: float = 0.0, **mpc_overrides) -> dict:
    """The 2026-11-09 production LMPC (LEGACY_PRODUCTION_2026_11_09 applied over today's YAML) with ONE solver (gate 0) of the requested
    structure; `mpc_overrides` are trajectory.mpc keys — the REFERENCE_ARMS rows override the legacy set to reach today's production (V1)."""
    cfg = copy.deepcopy(load_config(None))
    m = cfg["trajectory"]["mpc"]
    m.update(LEGACY_PRODUCTION_2026_11_09)
    m["mpc_actuator_model_enabled"] = bool(actuator)
    m["mpc_actuator_speed_gate_mps"] = float(gate_mps)
    m.update(mpc_overrides)
    return cfg


# ---------------------------------------------------------------------------------------------------------------------
# One closed-loop run
# ---------------------------------------------------------------------------------------------------------------------
ARC_MAX_DEG = 170.0           # harness Path geometry limit (see run_arc)
STATE_TICK_S = 0.050          # Unity vehicle-state packets arrive at 20 Hz; the inter-frame writer runs on them
CAMERA_GUARD_AFTER_S = 0.020  # a state packet landing while the camera path is still processing the frame (~e2e latency) is consumed by it
CAMERA_GUARD_BEFORE_S = 0.010 # one landing just before the next capture is folded into that camera frame
INTERFRAME_DT_MIN_S, INTERFRAME_DT_MAX_S = 0.025, 0.10   # control.interframe_extrapolation min/max_interframe_dt_s


def run_arc(kappa: float, speed: float, cfg: dict, *, plant: dict = PLANT_2026_11_08, dt_pattern: Sequence[float] = CADENCE_AWAKE,
            T_s: float = 36.0, straight_m: float = 20.0, d0_right: float = 0.0, inject: Optional[InjectionConfig] = None,
            writers: int = 2, state_phase_s: float = 0.025, max_abs_d: float = 3.0) -> Dict[str, np.ndarray]:
    """Drive the production VehicleController around Path(kappa) at constant speed, with BOTH production writers.

    Camera frames follow `dt_pattern` (compute_control, Smith predictor, lookahead reference). Vehicle-state packets arrive every
    STATE_TICK_S from `state_phase_s`; a packet that lands ≥ CAMERA_GUARD_AFTER_S after the last camera frame and ≥ CAMERA_GUARD_BEFORE_S
    before the next one runs compute_interframe_steering with
    the AT-CAR error and the signed map curvature (orchestrator `_run_interframe_update`), dt = wall-clock since the previous
    inter-frame call clamped to [0.025, 0.10] s. Every sent command is committed with update_last_steering_norm, as the orchestrator
    does. Measured 2026-11-08 (164254 / 115331, 34/70 ms): one inter-frame update in 0.90 of the 70 ms cycles, 0.06 of the 34 ms
    ones, interframe_dt_actual 100 ms — this schedule reproduces that. `writers=1` is the single-writer (camera-only) loop.
    Returns per-camera-frame arrays: t, d (at-car, +right), u (camera command), u_sent (last command Unity holds at the frame),
    r (injection), kappa, q_lat_eff, actuator_active, regime, e_lat, solve_ms, n_interframe."""
    vc = VehicleController(full_config=cfg)
    vc.longitudinal_controller.max_speed = TRACK_SPEED_LIMIT_MPS
    # The harness Path's nearest-point search is valid for arcs up to 180 deg (beyond it the straight wins); stop at 170 deg.
    if abs(kappa) > 1e-9:
        T_s = min(T_s, (straight_m - 5.0) / speed + math.radians(ARC_MAX_DEG) / abs(kappa) / speed)
    pl = OraclePlant(Path(kappa, straight_m=straight_m), speed, d0_right=d0_right, gain=plant["gain"], tau_s=plant["tau_s"],
                     delay_s=plant["delay_s"], lateral_ratio=plant["lateral_ratio"])
    mpc = vc._mpc_controller
    cols = {k: [] for k in ("t", "d", "u", "u_sent", "r", "kappa", "q_lat_eff", "actuator_active", "regime", "e_lat", "solve_ms", "n_interframe")}
    # camera-frame times
    cam_t = [0.0]
    k = 0
    while cam_t[-1] < T_s:
        cam_t.append(cam_t[-1] + float(dt_pattern[k % len(dt_pattern)])); k += 1
    cam_t = np.array(cam_t)
    cam_dt = np.diff(cam_t, append=cam_t[-1] + float(dt_pattern[k % len(dt_pattern)]))
    events = [(float(tc), 0, float(dc)) for tc, dc in zip(cam_t, cam_dt)]        # (time, kind 0 = camera, cam dt)
    if writers >= 2:
        st = np.arange(state_phase_s, T_s + STATE_TICK_S, STATE_TICK_S)
        def _blocked(x: float) -> bool:
            prev = cam_t[cam_t <= x]; nxt = cam_t[cam_t > x]
            return bool((prev.size and x - prev[-1] < CAMERA_GUARD_AFTER_S) or (nxt.size and nxt[0] - x < CAMERA_GUARD_BEFORE_S))
        events += [(float(x), 1, 0.0) for x in st if not _blocked(float(x))]
    events.sort(key=lambda e: (e[0], e[1]))
    sent = 0.0
    last_if_t = None
    n_if = 0
    t_prev = 0.0
    diverged = False
    for i, (te, kind, dc) in enumerate(events):
        # advance the plant to this event
        if te > t_prev:
            pl.step(sent + (float(inject.value(t_prev, speed)) if inject is not None else 0.0), te - t_prev)
            t_prev = te
        if te >= T_s:
            break
        state, ref = pl.observe()
        if kind == 0:
            out = vc.compute_control(state, ref, return_metadata=True, dt=dc)
            cmd = float(out["steering"])
            vc.update_last_steering_norm(cmd)
            d = pl.d_car_right()
            cols["t"].append(te); cols["d"].append(d); cols["u"].append(cmd); cols["u_sent"].append(sent)
            cols["r"].append(float(inject.value(te, speed)) if inject is not None else 0.0)
            cols["kappa"].append(float(ref["curvature"]))
            cols["q_lat_eff"].append(float(getattr(getattr(mpc, "solver", None), "_current_q_lat", np.nan)))
            cols["actuator_active"].append(bool(getattr(mpc, "_actuator_active", mpc.params.actuator_model_enabled)))
            cols["regime"].append(int(out.get("regime", -9))); cols["e_lat"].append(float(out.get("mpc_e_lat", np.nan)))
            cols["solve_ms"].append(float(out.get("mpc_solve_time_ms", np.nan))); cols["n_interframe"].append(n_if)
            n_if = 0
            sent = cmd
            if abs(d) > max_abs_d:
                diverged = True
                break
        else:
            dt_if = INTERFRAME_DT_MAX_S if last_if_t is None else float(np.clip(te - last_if_t, INTERFRAME_DT_MIN_S, INTERFRAME_DT_MAX_S))
            res = vc.compute_interframe_steering(
                e_lat=float(ref["gt_cross_track_road_frame_at_car_m"]), e_heading=float(ref["gt_heading_error_rad"]),
                speed=speed, curvature=float(ref["curvature"]), dt=dt_if, imu_yaw_rate=-float(state["angular_velocity_y"]))
            last_if_t = te
            if res is not None and res.get("steering") is not None:
                icmd = float(res["steering"])
                vc.update_last_steering_norm(icmd)
                sent = icmd
                n_if += 1
    res = {kk: np.asarray(v) for kk, v in cols.items()}
    res["speed"] = float(speed); res["kappa_arc"] = float(kappa); res["T_s"] = float(T_s)
    res["diverged"] = bool(diverged)
    return res


def score_arc(res: Dict[str, np.ndarray], settle_s: float = 3.0, window_s: float = 4.0, steady_s: float = 10.0) -> Dict[str, float]:
    """Production stationary metric on the run + an envelope ratio and the steady offset on the arc."""
    t, d, kap = res["t"], res["d"], np.abs(res["kappa"])
    n = len(t)
    out = dict(growing=False, slope_mps=0.0, rho=float("nan"), zcr_hz=float("nan"), env_first_m=float("nan"), env_last_m=float("nan"),
               env_ratio=float("nan"), steady_offset_m=float("nan"), steady_rms_m=float("nan"), diverged=bool(res["diverged"]),
               actuator_frac=float(np.mean(res["actuator_active"])) if n else float("nan"),
               q_lat_eff_arc=float("nan"), n_stretches=0)
    if n < 20:
        return out
    # The oracle keeps the 2026-11-09 rank rule: its own size test (GROWTH_MIN_ENV_M, GROWTH_RATIO_MIN) was calibrated against that verdict.
    osc = oscillation_envelope_growth(d, t, kap, np.full(n, res["speed"]), n_frames=n, amplitude_floor_m=0.0, end_ratio_min=0.0)
    arcs = [s for s in osc["oscillation_stretches"] if s["kappa"] > 0.0025] if abs(res["kappa_arc"]) > 0.0025 else osc["oscillation_stretches"]
    out["n_stretches"] = len(arcs)
    if arcs:
        g = [s for s in arcs if s["growing"]]
        pick = max(g, key=lambda s: s["slope_mps"]) if g else max(arcs, key=lambda s: s["n_windows"])
        out.update(growing=bool(g), slope_mps=float(pick["slope_mps"]), rho=float(pick["rho"]), zcr_hz=float(pick["zero_crossing_rate_hz"]))
    on = kap > 0.0025 if abs(res["kappa_arc"]) > 0.0025 else np.ones(n, bool)
    idx = np.flatnonzero(on)
    if idx.size:
        t_on = t[idx[0]] + settle_s
        seg = idx[t[idx] >= t_on]
        if seg.size:
            def _env(sl):
                x = d[sl]; return float(np.sqrt(np.mean((x - x.mean()) ** 2))) if len(x) > 3 else float("nan")
            first = seg[t[seg] < t[seg[0]] + window_s]
            last = seg[t[seg] >= t[seg[-1]] - window_s]
            out["env_first_m"] = _env(first); out["env_last_m"] = _env(last)
            out["env_ratio"] = out["env_last_m"] / max(out["env_first_m"], 1e-4)
            st = seg[t[seg] >= t[seg[-1]] - steady_s]
            out["steady_offset_m"] = float(np.mean(d[st])); out["steady_rms_m"] = _env(st)
            out["q_lat_eff_arc"] = float(np.nanmedian(res["q_lat_eff"][seg]))
    return out


def sensitivity(res: Dict[str, np.ndarray], inject: InjectionConfig) -> Dict[str, np.ndarray]:
    """Loop sensitivity |G_ur| and plant gain |P_d| per unit at the injection tones (the 10-11 oracle's estimator, on the
    recorded time stamps — the cadence pattern is not a uniform grid, so the DFT is evaluated at the true frame times)."""
    t, u, r, d = res["t"], res["u"], res["r"], res["d"]
    m = r != 0
    if m.sum() < 200:
        return dict(G=np.array([]), Pd=np.array([]), tones=inject.tones_hz(), peak=float("nan"), peak_hz=float("nan"))
    sl = slice(int(np.flatnonzero(m)[0]), int(np.flatnonzero(m)[-1]) + 1)
    tt = t[sl] - t[sl][0]
    w = np.hanning(len(tt))
    tones = inject.tones_hz()

    def X(x):
        x = (x - x.mean()) * w
        return np.array([np.sum(x * np.exp(-2j * math.pi * f * tt)) for f in tones])
    R, U, D = X(r[sl]), X(u[sl]), X(d[sl])
    G = np.abs(U * np.conj(R)) / np.maximum(np.abs(R * np.conj(R)), 1e-12)
    Pd = np.abs(D * np.conj(R)) / np.maximum(np.abs(U * np.conj(R) + R * np.conj(R)), 1e-12)
    band = (tones >= 0.25) & (tones <= 0.65)
    k = int(np.argmax(np.where(band, G, -1.0)))
    return dict(G=G, Pd=Pd, tones=tones, peak=float(G[k]), peak_hz=float(tones[k]), band=band)


# ---------------------------------------------------------------------------------------------------------------------
# Acceptance gate and ranking
# ---------------------------------------------------------------------------------------------------------------------
def _fmt(s: Dict[str, float]) -> str:
    return (f"env {s['env_first_m']:.3f}->{s['env_last_m']:.3f} (x{s['env_ratio']:.2f}) slope {s['slope_mps'] * 1000:+.1f} mm/s "
            f"ρ {s['rho']:+.2f} {'GROWING' if s['growing'] else 'flat   '} off {s['steady_offset_m']:+.3f} m q_lat {s['q_lat_eff_arc']:.2f}"
            f"{' DIVERGED' if s['diverged'] else ''}")


def acceptance(plant: dict = PLANT_2026_11_08, dt_pattern: Sequence[float] = CADENCE_AWAKE, T_s: float = 40.0, verbose: bool = True) -> Dict[str, bool]:
    """The four gates. Returns {name: passed}. Nothing below the gate is a ranking until every gate passes."""
    cfg_kin = oracle_cfg(actuator=False)
    cfg_act = oracle_cfg(actuator=True)
    results: Dict[str, bool] = {}
    say = print if verbose else (lambda *a, **k: None)
    say(f"plant {plant} cadence {tuple(dt_pattern)} T {T_s:.0f} s")
    # 1. symmetry on the kinematic solver, R100 @ 8.9
    sp = score_arc(run_arc(+0.010, 8.9, cfg_kin, plant=plant, dt_pattern=dt_pattern, T_s=T_s))
    sm = score_arc(run_arc(-0.010, 8.9, cfg_kin, plant=plant, dt_pattern=dt_pattern, T_s=T_s))
    ok_env = (np.isfinite(sp["env_ratio"]) and np.isfinite(sm["env_ratio"]) and abs(sp["env_ratio"] - sm["env_ratio"]) <= SYMMETRY_TOL * max(sp["env_ratio"], sm["env_ratio"], 1e-6))
    ok_off = abs(abs(sp["steady_offset_m"]) - abs(sm["steady_offset_m"])) <= 0.01 and sp["steady_offset_m"] * sm["steady_offset_m"] <= 0
    results["symmetry"] = bool(ok_env and ok_off)
    say(f"  [{'PASS' if results['symmetry'] else 'FAIL'}] symmetry  +κ: {_fmt(sp)}\n{'':22s}−κ: {_fmt(sm)}")
    # 2. 12 m/s straight sensitivity pin, actuator solver, production weights, amplitude 0.25 (233841)
    inj = InjectionConfig(enabled=True, amplitude=0.25, f_min_hz=0.15, f_max_hz=1.5, n_tones=12, start_s=5.0, duration_s=50.0, min_speed_mps=3.0)
    r12 = run_arc(0.0, 12.0, cfg_act, plant=plant, dt_pattern=dt_pattern, T_s=60.0, inject=inj)
    s12 = sensitivity(r12, inj)
    lo, hi = MEASURED_SENS_12MPS[0] * (1 - SENS_TOL_FRACTION), MEASURED_SENS_12MPS[1] * (1 + SENS_TOL_FRACTION)
    results["sensitivity_12mps"] = bool(np.isfinite(s12["peak"]) and lo <= s12["peak"] <= hi and not r12["diverged"])
    say(f"  [{'PASS' if results['sensitivity_12mps'] else 'FAIL'}] 12 m/s straight, actuator solver: |G_ur| mid-band peak {s12['peak']:.2f}x @ {s12['peak_hz']:.2f} Hz "
        f"(measured 1.4–1.7x; accept {lo:.2f}–{hi:.2f}); |P_d| mid-band {np.round(s12['Pd'][s12['band']], 2).tolist() if len(s12['Pd']) else '—'} m/unit; d_rms {np.sqrt(np.mean(r12['d']**2)):.3f}")
    # 3. R100 @ 8.9 steady offsets per solver (left arc, +right offsets)
    sa = score_arc(run_arc(+0.010, 8.9, cfg_act, plant=plant, dt_pattern=dt_pattern, T_s=T_s))
    ok_a = abs(sa["steady_offset_m"] - MEASURED_R100_OFFSET_M["actuator"]) <= MEASURED_OFFSET_TOL_M
    ok_k = abs(sp["steady_offset_m"] - MEASURED_R100_OFFSET_M["kinematic"]) <= MEASURED_OFFSET_TOL_M
    results["r100_offsets"] = bool(ok_a and ok_k)
    say(f"  [{'PASS' if results['r100_offsets'] else 'FAIL'}] R100 @ 8.9 steady offset  actuator {sa['steady_offset_m']:+.3f} (measured −0.083)  kinematic {sp['steady_offset_m']:+.3f} (measured −0.002)  ± {MEASURED_OFFSET_TOL_M}")
    # 4. the split
    kin_grows = (sp["growing"] or (np.isfinite(sp["env_ratio"]) and sp["env_ratio"] >= GROWTH_RATIO_MIN)) and sp["env_last_m"] >= GROWTH_MIN_ENV_M
    act_flat = (not sa["growing"]) and (not sa["diverged"]) and (not np.isfinite(sa["env_ratio"]) or sa["env_ratio"] < GROWTH_RATIO_MIN)
    results["split"] = bool(kin_grows and act_flat)
    say(f"  [{'PASS' if results['split'] else 'FAIL'}] split  kinematic: {_fmt(sp)}\n{'':18s}actuator:  {_fmt(sa)}")
    say(f"  GATE: {'PASS' if all(results.values()) else 'FAIL'} ({sum(results.values())}/{len(results)})")
    return results


def candidates() -> Dict[str, dict]:
    """Phase 0.5 candidate set (configs), in the plan's order."""
    return {
        "today: two solvers, gate 9.0 (production)": oracle_cfg(actuator=True, gate_mps=9.0),
        "kinematic solver (what hill's growing arcs ran)": oracle_cfg(actuator=False),
        "actuator solver, ratio 0.78 (C1a: ungated, today's constant)": oracle_cfg(actuator=True, mpc_actuator_gain_ratio=0.78),
        "actuator solver, ratio 0.87 (C1: ungated, 11-08 plant)": oracle_cfg(actuator=True, mpc_actuator_gain_ratio=0.87),
        "C1 + κ-schedule off (C2, info)": oracle_cfg(actuator=True, mpc_actuator_gain_ratio=0.87, mpc_q_lat_kappa_gain=0.0),
        "kinematic, κ-schedule off (negative control)": oracle_cfg(actuator=False, mpc_q_lat_kappa_gain=0.0),
        # Reference arms (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3, 2026-11-10) — direction only: the oracle's own at-car load
        # (−0.15 m camera-only at R100) is not Unity's (≈ 0 at 8.9 m/s); Unity in both cadence regimes certifies the offsets.
        "P: lookahead reference (camera writer before 2026-11-10)": oracle_cfg(actuator=True, **REFERENCE_ARMS["P_lookahead"]),
        "C1: at-car reference for both writers, no preview (Unity 2026-11-10: hill +0.02 asleep / +0.03…+0.075 awake)": oracle_cfg(actuator=True, **REFERENCE_ARMS["C1_at_car"]),
        "C2: at-car + lookahead cost, one Ld (Unity 2026-11-10: gain collapse, rejected)": oracle_cfg(actuator=True, **REFERENCE_ARMS["C2_at_car_cost"]),
    }


def rank(plant: dict = PLANT_2026_11_08, cadences: Sequence[str] = ("asleep", "awake"), T_s: float = 40.0,
         points: Optional[Dict[str, Tuple[float, float]]] = None) -> None:
    points = points or {k: v for k, v in OPERATING_POINTS.items() if v[0] != 0.0}
    for pname, (kap, v) in points.items():
        print(f"\n### {pname}  κ {kap:+.4f}  v {v}  plant gain {plant['gain']} τ {plant['tau_s']} delay {plant['delay_s']} lateral {plant['lateral_ratio']}")
        for cname, cfg in candidates().items():
            row = []
            for cad in cadences:
                s = score_arc(run_arc(kap, v, cfg, plant=plant, dt_pattern=CADENCES[cad], T_s=T_s))
                row.append(f"{cad:6s} {_fmt(s)}")
            print(f"  {cname:58s} | " + " | ".join(row))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--acceptance", action="store_true"); ap.add_argument("--rank", action="store_true")
    ap.add_argument("--plant", choices=sorted(PLANTS), default="1108")
    ap.add_argument("--cadence", choices=["asleep", "awake", "both"], default="both")
    ap.add_argument("--T", type=float, default=40.0)
    a = ap.parse_args(argv)
    cads = ["asleep", "awake"] if a.cadence == "both" else [a.cadence]
    ok = True
    if a.acceptance or not a.rank:
        for cad in cads:
            print(f"\n=== ACCEPTANCE — cadence {cad} ===")
            ok &= all(acceptance(PLANTS[a.plant], CADENCES[cad], T_s=a.T).values())
    if a.rank:
        rank(PLANTS[a.plant], cads, T_s=a.T)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
