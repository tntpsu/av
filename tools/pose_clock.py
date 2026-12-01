"""
pose_clock — the clock a Unity pose belongs on (T-LC-OVERHEAD-RULER-POSE-CLOCK, 2026-12-01).

A recorded frame carries a STAMP (`vehicle/unity_time` = `Time.time` of the render frame) and a POSE (position, road-frame offset, cross-track — the car's
rigidbody, not interpolated). Unity runs physics in whole 20 ms steps before the frame's `Update`, while fixedTime + 0.02 ≤ Time.time, so the pose a frame
carries is the state at 0.02·floor(stamp / 0.02): up to 20 ms older than its stamp, by an amount that changes every frame (a 50 ms loop and a 36 / 70 ms loop
both beat against 20 ms). A rate formed from a pose against the stamp differentiates that beat — a car placed EXACTLY on its commanded lane-change path
read a median +0.07 and up to +0.23 m/s² over the path's own lateral-accel p95 (205 lane changes in the pool, 2026-12-01); on the physics clock it reads
the path's number to 0.01 on every one of them.

Re-time the POSE only. A quantity Python computes on the frame's stamp (the planner's path, a command) stays on the stamp.

Within a fraction of a millisecond below a step edge the stamp cannot say whether that step had run: the stamp is a float32 and the band grows with it
(0.02 ms at 60 s, 0.14 ms at 383 s; over the pool on 2026-12-01 every one of 5,720 such frames carried the pose one step AHEAD of floor(stamp), none
behind, none further than 0.14 ms from an edge). So the
stamp decides wherever it is clear of an edge (`EDGE_AMBIGUOUS_S`), and inside the band the DISTANCE the car moved decides — a whole number of steps at the
recorded speed (the distance per frame sits within 0.01 of a whole step on a typical run). Between frames clear of an edge the two counts agree on
every interval of every recording measured (545), and with the edge frames placed, on every countable interval. Display awake, the stamp advances in
near-whole 1/60 s ticks and ≈ 15 % of frames sit within 1 ms of an edge (11–12 % asleep). No lane change in the pool happens later than 80 s, where
floor(stamp) alone is right to 0.002 m/s²; on a synthetic irregular cadence 300 s into a run it reads the on-path car +0.03 … +0.18 high, and with the
edge frames placed by distance within 0.003 (tests/test_pose_clock.py). That case is covered by the synthetic test only.

The physics clock is used only where the recording shows it: the distance moved per frame is a whole number of steps, and the step index assigned to each
frame reproduces that number (`step_evidence`). A harness or synthetic recording, whose pose is consistent with its stamp, keeps the stamp.
Switch: `scoring_registry.POSE_RATE_TIME_BASE` ("physics_step"; "render_stamp" = legacy).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import h5py
import numpy as np

PHYSICS_STEP_S = 0.02                 # ProjectSettings/TimeManager.asset `Fixed Timestep` (sent as fixedDeltaTime, not recorded)
MOVING_SPEED_MPS = 2.0                # below this a frame's distance is too short to count steps
MAX_FRAME_GAP_S = 0.2
MIN_MOVING_FRAMES = 50
WHOLE_STEP_RESIDUAL_P95_MAX = 0.15    # steps; pool 2026-12-01 (533 recordings): median 0.006, max 0.095; ≥ 0.33 for a pose that follows its stamp
FOLLOWS_STAMP_RESIDUAL_P95_MAX = 0.15 # steps; distance per frame vs speed × the stamp interval — ≈ 0 for a pose computed AT its stamp (a harness, an interpolated
                                      # rigidbody), 0.65–0.81 on every pool recording (545, 2026-12-01): that difference IS the beat
COUNTABLE_RESIDUAL_MAX = 0.20         # one frame's distance is a usable step count when it is this close to a whole number
EDGE_AMBIGUOUS_S = 0.001              # the stamp is not trusted within this of a step edge. Measured band ≈ 6 float32 quanta of the stamp (0.02 ms at 60 s,
                                      # 0.14 ms at 383 s, the longest run in the pool) — 1 ms covers a stamp to ≈ 2,000 s
STEP_AGREEMENT_MIN = 0.98             # assigned step count = distance count, over every countable interval: 1.0000 on every pool recording; 0.11–0.37 for a
                                      # grid half a step off. Below this the band has outgrown EDGE_AMBIGUOUS_S or the pose is not on this grid
F_TIME = "vehicle/unity_time"
F_POSITION = "vehicle/position"
F_SPEED = "vehicle/speed"


def _reg():
    try:
        from tools import scoring_registry as reg
    except ImportError:  # tools/ on sys.path
        import scoring_registry as reg  # type: ignore
    return reg


def physics_time(t, step: float = PHYSICS_STEP_S) -> np.ndarray:
    """The stamp's own answer: the last step edge at or before it. Wrong by one step for a frame inside the edge band — see `pose_steps`."""
    return step * np.floor(np.asarray(t, dtype=float) / step + 1e-9)


def _step_counts(t: np.ndarray, pos: np.ndarray, v: np.ndarray, step: float):
    """Per interval i → i+1: is the car moving, the steps by distance (float), the nearest whole count, and whether that count is usable."""
    dt = np.diff(t); ds = np.linalg.norm(np.diff(pos, axis=0), axis=1); vm = 0.5 * (v[1:] + v[:-1])
    moving = np.isfinite(dt) & np.isfinite(ds) & np.isfinite(vm) & (vm > MOVING_SPEED_MPS) & (dt > 0.0) & (dt < MAX_FRAME_GAP_S)
    x = np.where(moving, ds / (np.maximum(vm, 1e-6) * step), np.nan)
    whole = np.round(x)
    with np.errstate(invalid="ignore"):
        countable = moving & (np.abs(x - whole) <= COUNTABLE_RESIDUAL_MAX)
    return moving, x, whole, countable


def pose_steps(t, position, speed, step: float = PHYSICS_STEP_S) -> Optional[Dict[str, Any]]:
    """The physics step each frame's pose belongs to, and the evidence that the pose is on that grid. None without enough moving frames.

    k = floor(stamp / step) where the stamp is clear of a step edge. Inside the band the candidate is the neighbour's step plus the whole number of
    steps the car moved in between; it is taken when it is the stamp's own step or the one across the edge the stamp is next to (a stopped car keeps
    the stamp's — its pose is not changing)."""
    t = np.asarray(t, dtype=float); pos = np.asarray(position, dtype=float); v = np.asarray(speed, dtype=float)
    if pos.ndim != 2 or pos.shape[1] < 3:
        return None
    n = min(len(t), len(pos), len(v))
    if n < 3:
        return None
    t, pos, v = t[:n], pos[:n, :3], v[:n]
    moving, x, whole, countable = _step_counts(t, pos, v, step)
    frames = int(moving.sum())
    if frames < MIN_MOVING_FRAMES:
        return None
    k_stamp = np.floor(t / step + 1e-9).astype(np.int64)
    phase = t - step * k_stamp; edge = np.minimum(phase, step - phase); across = np.where(phase < 0.5 * step, -1, 1)
    clear = edge > EDGE_AMBIGUOUS_S
    k = k_stamp.copy(); known = clear.copy()
    for j in np.flatnonzero(~clear):                       # forward: from the frame before
        if j > 0 and known[j - 1] and countable[j - 1]:
            c = k[j - 1] + int(whole[j - 1])
            if c == k_stamp[j] or c == k_stamp[j] + across[j]:
                k[j] = c; known[j] = True
    for j in np.flatnonzero(~known)[::-1]:                 # backward: from the frame after
        if j < n - 1 and known[j + 1] and countable[j]:
            c = k[j + 1] - int(whole[j])
            if c == k_stamp[j] or c == k_stamp[j] + across[j]:
                k[j] = c; known[j] = True
    both_clear = countable & clear[:-1] & clear[1:]          # the stamp alone, no distance used: the independent half of the evidence
    residual = float(np.percentile(np.abs(x[moving] - whole[moving]), 95))
    vs_stamp = float(np.percentile(np.abs(x[moving] - np.diff(t)[moving] / step), 95))
    agreement = float(np.mean(np.diff(k)[countable] == whole[countable])) if countable.any() else float("nan")
    agreement_clear = float(np.mean(np.diff(k_stamp)[both_clear] == whole[both_clear])) if both_clear.any() else float("nan")
    moved = np.flatnonzero(k != k_stamp)
    age_ms = 1000.0 * (t - step * k)
    return {"k": k, "frames": frames, "step_s": step, "whole_step_residual_p95": residual, "stamp_residual_p95": vs_stamp,
            "follows_stamp": bool(vs_stamp <= FOLLOWS_STAMP_RESIDUAL_P95_MAX), "agreement": agreement, "agreement_intervals": int(countable.sum()),
            "agreement_clear_of_edges": agreement_clear, "agreement_clear_of_edges_intervals": int(both_clear.sum()),
            "on_physics_grid": bool(residual <= WHOLE_STEP_RESIDUAL_P95_MAX and np.isfinite(agreement) and agreement >= STEP_AGREEMENT_MIN),
            "edge_frames": int((~clear).sum()), "edge_frames_moved_a_step": int(moved.size), "edge_frames_left_on_the_stamp": int((~known).sum()),
            "edge_frames_left_on_the_stamp_moving": int((~known & (v > MOVING_SPEED_MPS)).sum()),
            "edge_band_ms_max": float(1000.0 * edge[moved].max()) if moved.size else 0.0,
            "pose_age_ms_median": float(np.median(age_ms)), "pose_age_ms_p95": float(np.percentile(age_ms, 95)),
            "pose_age_step_ms_p95": float(np.percentile(np.abs(np.diff(age_ms)), 95))}


def step_evidence(t, position, speed, step: float = PHYSICS_STEP_S) -> Optional[Dict[str, Any]]:
    """`pose_steps` without the per-frame index (JSON-able)."""
    r = pose_steps(t, position, speed, step)
    return None if r is None else {key: val for key, val in r.items() if key != "k"}


def pose_clock(f: h5py.File, n: Optional[int] = None) -> Dict[str, Any]:
    """The clock this recording's pose-derived rates are formed on: {"clock": "physics_step" | "render_stamp", "reason", "t" (per-frame pose time, None on
    the stamp), "evidence"}."""
    mode = str(getattr(_reg(), "POSE_RATE_TIME_BASE", "render_stamp"))
    out: Dict[str, Any] = {"clock": "render_stamp", "switch": mode, "t": None, "evidence": None}
    if mode != "physics_step":
        return dict(out, reason="scoring_registry.POSE_RATE_TIME_BASE")
    missing = [key for key in (F_TIME, F_POSITION, F_SPEED) if key not in f]
    if missing:
        return dict(out, reason="no " + ", ".join(missing))
    r = pose_steps(f[F_TIME][:], f[F_POSITION][:], f[F_SPEED][:])
    if r is None:
        return dict(out, reason="too few moving frames to read the physics step")
    ev = {key: val for key, val in r.items() if key != "k"}
    if not ev["on_physics_grid"]:
        return dict(out, evidence=ev, reason="the pose does not advance in whole physics steps on the stamp's grid")
    tp = PHYSICS_STEP_S * r["k"].astype(float)
    return dict(out, clock="physics_step", t=tp if n is None else tp[:int(n)], evidence=ev, reason="the pose advances in whole physics steps")


def pose_window(clock: Dict[str, Any], t, x, a: int, b: int) -> Tuple[np.ndarray, np.ndarray]:
    """Frames a..b of a pose series with the time it belongs on. Two frames inside one physics step carry the same pose: keep the first."""
    xs = x[a:b + 1]
    if clock.get("clock") != "physics_step" or clock.get("t") is None:
        return t[a:b + 1], xs
    tp = np.asarray(clock["t"][a:b + 1], dtype=float)
    keep = np.concatenate([[True], np.diff(tp) > 0.0])
    return tp[keep], np.asarray(xs)[keep]


def label(clock: Dict[str, Any]) -> str:
    ev = clock.get("evidence") or {}
    if clock.get("clock") == "physics_step":
        return (f"physics_step (pose re-timed to {1000 * PHYSICS_STEP_S:.0f} ms steps: agreement {ev.get('agreement', float('nan')):.3f}, "
                f"pose age median {ev.get('pose_age_ms_median', float('nan')):.1f} ms, {ev.get('edge_frames_moved_a_step', 0)} edge frames placed by distance)")
    return f"render_stamp ({clock.get('reason')})"
