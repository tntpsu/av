"""Which LMPC QP structure drove each frame — recorded since 2026-11-09, reconstructed from speed before.

T-LMPC-ARC-OSCILLATION-GROWTH-R100 (2026-11-09). `MPCController` can hold two solvers (kinematic / actuator-augmented) and dispatch by
speed with hysteresis (`trajectory.mpc.mpc_actuator_speed_gate_mps` ± `_hysteresis_mps`); the state machine starts BELOW the gate.
On the seven 2026-11-08 hill runs the gate (9.0 ± 0.5) sat on the arcs' 8.86 m/s profile speed, so whether an arc ran the kinematic
solver (grew a 0.5 Hz oscillation on 5 of 8 stretches) or the actuator one (flat 6 of 6, −0.08 m inside) was decided by the entry
braking. Fields `control/mpc_actuator_model_active` / `control/mpc_q_lat_effective` record the state since 2026-11-09; before that
this module reconstructs it from `vehicle/speed` with the snapshot's gate — labelled `reconstructed`. One helper, every consumer
(invariant lint `lmpc_solver_dispatch`, analyze §3 / §26, PhilViz issue / triage / layer-health flag) reads it.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

import h5py
import numpy as np

SNAPSHOT = "meta/runtime_config_json"
SPEED = "vehicle/speed"
REGIME = "control/regime"
KAPPA_MAP_ABS = "control/curvature_map_abs"
RECORDED_ACTIVE = "control/mpc_actuator_model_active"
RECORDED_Q_LAT = "control/mpc_q_lat_effective"
LINEAR_MPC_CODE = 1          # control.regime_selector.ControlRegime.LINEAR_MPC
ARC_KAPPA_MIN = 0.003        # |κ_map| above this is an arc (the scorer's straight threshold)
DWELL_WARN_FRACTION = 0.20   # LMPC frames inside the hysteresis band — the operating point sits ON the gate


def _snapshot(f: h5py.File) -> Dict[str, Any]:
    if SNAPSHOT not in f:
        return {}
    try:
        raw = f[SNAPSHOT][0]
        return json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
    except Exception:
        return {}


def gate_params(f_or_cfg) -> Dict[str, Any]:
    """{enabled, gate_mps, hysteresis_mps} from a recording's snapshot or a config dict."""
    cfg = f_or_cfg if isinstance(f_or_cfg, dict) else _snapshot(f_or_cfg)
    m = (cfg.get("trajectory") or {}).get("mpc") or {}
    return {"enabled": bool(m.get("mpc_actuator_model_enabled", False)),
            "gate_mps": float(m.get("mpc_actuator_speed_gate_mps", 0.0) or 0.0),
            "hysteresis_mps": float(m.get("mpc_actuator_speed_gate_hysteresis_mps", 0.5) or 0.5)}


def reconstruct_active(speed: np.ndarray, gate_mps: float, hysteresis_mps: float, enabled: bool = True) -> np.ndarray:
    """The controller's dispatch state machine replayed on the speed trace (starts below the gate, as __init__ does)."""
    n = len(speed)
    if not enabled:
        return np.zeros(n, dtype=bool)
    if gate_mps <= 0.0:
        return np.ones(n, dtype=bool)
    out = np.zeros(n, dtype=bool)
    active = False
    hi, lo = gate_mps + hysteresis_mps, gate_mps - hysteresis_mps
    for i, v in enumerate(speed):
        if not active and v >= hi:
            active = True
        elif active and v <= lo:
            active = False
        out[i] = active
    return out


def solver_dispatch(f: h5py.File) -> Dict[str, Any]:
    """Per-frame solver structure plus the gate diagnostics.

    Returns: actuator_active (bool per frame), source ('recorded' | 'reconstructed' | 'absent'), enabled, gate_mps, hysteresis_mps,
    lmpc_mask, in_band (LMPC frames with gate−hys < v < gate+hys), dwell_in_band_frac (of LMPC frames), switches (frame indices where
    the structure flips), switches_on_arc (those with |κ_map| ≥ ARC_KAPPA_MIN), arc_speed_median_mps (LMPC arc frames),
    q_lat_effective (per frame or None)."""
    gp = gate_params(f)
    n = int(f[SPEED].shape[0]) if SPEED in f else 0
    out: Dict[str, Any] = {**gp, "n_frames": n, "source": "absent", "actuator_active": np.zeros(n, dtype=bool),
                           "lmpc_mask": np.zeros(n, dtype=bool), "in_band": np.zeros(n, dtype=bool), "dwell_in_band_frac": 0.0,
                           "switches": np.array([], dtype=int), "switches_on_arc": np.array([], dtype=int),
                           "arc_speed_median_mps": float("nan"), "q_lat_effective": None}
    if n == 0:
        return out
    speed = f[SPEED][:].astype(float)
    regime = f[REGIME][:].astype(float) if REGIME in f and f[REGIME].shape[0] == n else np.full(n, np.nan)
    lmpc = regime == LINEAR_MPC_CODE
    kap = np.abs(f[KAPPA_MAP_ABS][:].astype(float)) if KAPPA_MAP_ABS in f and f[KAPPA_MAP_ABS].shape[0] == n else np.zeros(n)
    if RECORDED_ACTIVE in f and f[RECORDED_ACTIVE].shape[0] == n:
        active = f[RECORDED_ACTIVE][:].astype(bool)
        src = "recorded"
    else:
        active = reconstruct_active(speed, gp["gate_mps"], gp["hysteresis_mps"], gp["enabled"])
        src = "reconstructed"
    if RECORDED_Q_LAT in f and f[RECORDED_Q_LAT].shape[0] == n:
        out["q_lat_effective"] = f[RECORDED_Q_LAT][:].astype(float)
    flips = np.flatnonzero(np.diff(active.astype(int)) != 0) + 1
    on_arc = flips[(kap[flips] >= ARC_KAPPA_MIN) & lmpc[flips]] if flips.size else flips
    if gp["enabled"] and gp["gate_mps"] > 0.0:
        in_band = lmpc & (speed > gp["gate_mps"] - gp["hysteresis_mps"]) & (speed < gp["gate_mps"] + gp["hysteresis_mps"])
    else:
        in_band = np.zeros(n, dtype=bool)
    arc_lmpc = lmpc & (kap >= ARC_KAPPA_MIN)
    out.update(source=src, actuator_active=active, lmpc_mask=lmpc, in_band=in_band,
               dwell_in_band_frac=float(in_band.sum() / max(int(lmpc.sum()), 1)),
               switches=flips, switches_on_arc=on_arc,
               arc_speed_median_mps=float(np.median(speed[arc_lmpc])) if arc_lmpc.any() else float("nan"))
    return out


def solver_label(dispatch: Dict[str, Any], start: int, end: int) -> str:
    """'actuator' / 'kinematic' / 'mixed' over frames [start, end), with the source suffix for reconstructed state."""
    a = dispatch["actuator_active"][start:end]
    if a.size == 0:
        return "n/a"
    lm = dispatch.get("lmpc_mask")
    if lm is not None and lm[start:end].size and float(lm[start:end].mean()) < 0.5:
        return "not-LMPC"          # Stanley / PP frames carry no QP structure (mixed R60, hairpin, s_loop arcs)
    frac = float(a.mean())
    word = "actuator" if frac > 0.95 else ("kinematic" if frac < 0.05 else f"mixed({frac:.0%} actuator)")
    return word if dispatch["source"] == "recorded" else f"{word}(reconstructed)"
