"""
ACC Pipeline Analysis CLI — Step 5.

Mirrors mpc_pipeline_analysis.py. Four analysis cards:
  1. Radar Health    — detection rate, SNR, dropout events, raw vs filtered gap
  2. IDM State       — gap error, range rate, s* vs actual gap
  3. Safety Layer    — TTC distribution, emergency brake, fallback transitions
  4. Worst Frames    — top-N frames by |acc_gap_error_m| with context

Usage:
    python tools/analyze/acc_pipeline_analysis.py --latest
    python tools/analyze/acc_pipeline_analysis.py --file data/recordings/foo.h5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from scoring_registry import (
    ACC_TTC_CRITICAL_S,
    ACC_TTC_WARNING_S,
    ACC_TTC_MIN_GATE_S,
    ACC_NEAR_MISS_GAP_M,
    ACC_RADAR_RANGE_OFFSET_M,
    ACC_GAP_RMSE_GATE_M,
    ACC_GAP_RMSE_POST_CONV_GATE_M,
    ACC_POST_CONV_TOL_FRAC,
    ACC_DETECTION_RATE_GATE,
    ACC_JERK_P95_GATE_MPS3,
    ACC_MIN_ACTIVE_FRAME_RATE,
    ACC_SCORE_WEIGHT_SAFETY,
    ACC_SCORE_WEIGHT_TRACKING,
    ACC_SCORE_WEIGHT_BEHAVIOR,
    ACC_SCORE_ESTOP_PENALTY,
    ACC_SCORE_NEAR_MISS_PENALTY,
    ACC_SCORE_TTC_WARN_PENALTY,
    ACC_SCORE_TTC_CRIT_PENALTY,
    ACC_SCORE_COLLISION_FORCES_ZERO,
    ACC_SCORE_GAP_RMSE_FREE_M,
    ACC_SCORE_GAP_RMSE_PENALTY_PER_M,
    ACC_SCORE_GAP_RMSE_PENALTY_CAP,
    ACC_SCORE_HUNTING_FREE_PER_MIN,
    ACC_SCORE_HUNTING_PENALTY_PER_UNIT,
    ACC_SCORE_HUNTING_PENALTY_CAP,
    ACC_SCORE_JERK_FREE_MPS3,
    ACC_SCORE_JERK_PENALTY_PER_MPS3,
    ACC_SCORE_JERK_PENALTY_CAP,
    ACC_SCORE_OSC_FREE_PER_MIN,
    ACC_SCORE_OSC_PENALTY_PER_UNIT,
    ACC_SCORE_OSC_PENALTY_CAP,
    ACC_SCORE_BANGBANG_PENALTY,
    ACC_SCORE_BANGBANG_PENALTY_CAP,
    ACC_SCORE_MIN_ACTIVE_FRAMES,
    ACC_SCORE_OSC_DEADBAND_MPS2,
    ACC_SCORE_HUNTING_DEADBAND_M,
    ACC_SCORE_SOFT_CAPS,
    ACC_SCORE_TRACKING_WINDOW,
    ACC_SCORE_CONV_TIME_FREE_S,
    ACC_SCORE_CONV_TIME_PENALTY_PER_S,
    ACC_SCORE_CONV_TIME_PENALTY_CAP,
    ACC_SCORE_CONV_TIME_ORIGIN,
    ACC_SCORE_ENGAGE_EDGES_FREE_PER_MIN,
    ACC_SCORE_ENGAGE_EDGE_PENALTY_PER_UNIT,
    ACC_SCORE_ENGAGE_EDGE_PENALTY_CAP,
    ACC_POST_CONV_EQ_MAX_OVER_TARGET,
)


def _safe_float(v, default=0.0):
    try:
        f = float(v)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _latest_recording() -> Path:
    recordings_dir = REPO_ROOT / "data" / "recordings"
    files = sorted(recordings_dir.glob("*.h5"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"No .h5 files in {recordings_dir}")
    return files[-1]


def _overspeed_pin_from_snapshot(f) -> float:
    """overspeed_brake_max · max_decel from the runtime snapshot (the −0.43 accel_cmd_raw pin); 0.432 when absent."""
    try:
        import json as _json
        raw = f["meta/runtime_config_json"][()]
        raw = raw.flat[0] if hasattr(raw, "flat") else raw
        cfg = _json.loads(raw.decode() if isinstance(raw, bytes) else raw)
        lon = (cfg.get("control") or {}).get("longitudinal") or {}
        return float(lon.get("overspeed_brake_max", 0.18)) * float(lon.get("max_decel", 2.4))
    except Exception:
        return 0.18 * 2.4


def _free_flow_kinematics_from_snapshot(f) -> tuple:
    """(acc.idm_max_accel_mps2, trajectory.target_speed) from the runtime snapshot — what the convergence-time term's kinematic
    minimum is built on; (None, None) when the snapshot is absent, which leaves the term on its legacy origin."""
    try:
        import json as _json
        raw = f["meta/runtime_config_json"][()]
        raw = raw.flat[0] if hasattr(raw, "flat") else raw
        cfg = _json.loads(raw.decode() if isinstance(raw, bytes) else raw)
        return float((cfg.get("acc") or {})["idm_max_accel_mps2"]), float((cfg.get("trajectory") or {})["target_speed"])
    except Exception:
        return None, None


def _load_acc_arrays(path: Path) -> dict | None:
    """Load all ACC-related arrays from HDF5. Returns None if ACC not present/active."""
    with h5py.File(path, "r") as f:
        if "vehicle/acc_active" not in f:
            return None

        n = len(f["vehicle/acc_active"])

        def arr(key, default=None):
            if key not in f:
                return np.full(n, default) if default is not None else None
            return np.array(f[key][:n], dtype=float)

        def strs(key):
            if key not in f:
                return None
            raw = f[key][:n]
            return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in raw])

        # Radar frame (T-ACC-RADAR-FRAME). The recorded radar_fwd_distance_m is the
        # sensor's EMA-filtered gap AFTER acc.radar_range_offset_m was subtracted
        # (orchestrator.py:9760 writes reading.gap_m into the state dict). Recordings
        # made before 2026-09-22 have no provenance key → offset 0 → centre-to-centre.
        # bumper_gap = recorded − (ACC_RADAR_RANGE_OFFSET_M − offset_recorded).
        offset_recorded = 0.0
        try:
            import json as _json
            _m = f.attrs.get("metadata", "{}")
            _m = _json.loads(_m.decode() if isinstance(_m, bytes) else _m)
            offset_recorded = float((_m.get("recording_provenance") or {}).get("radar_range_offset_m", 0.0) or 0.0)
        except Exception:
            offset_recorded = 0.0

        acc_active = arr("vehicle/acc_active", 0.0)
        acc_active_pct = float(np.mean(acc_active > 0.5))
        if acc_active_pct < ACC_MIN_ACTIVE_FRAME_RATE:
            return None

        # Longitudinal-control fields used by the Behavior sub-score (Card 5).
        # These live in /control/, not /vehicle/. Missing → behavior score skipped.
        def ctrl(key):
            return np.array(f[key][:n], dtype=float) if key in f else None

        # Real capture rate, for rate-per-minute metrics. Must NOT be assumed:
        # this stack runs at ~13 FPS, not 30 (see docs/agent/performance.md), and
        # a hardcoded 30 inflates every per-minute rate by ~2.3x.
        fps_measured = None
        if "camera/timestamps" in f:
            _ts = np.array(f["camera/timestamps"][:n], dtype=float)
            if _ts.size >= 2:
                _span = float(_ts[-1] - _ts[0])
                if _span > 0:
                    fps_measured = (_ts.size - 1) / _span

        idm_max_accel, target_speed = _free_flow_kinematics_from_snapshot(f)

        return {
            "n": n,
            "fps": fps_measured,
            "acc_active": acc_active,
            "acc_active_pct": acc_active_pct,
            "detected": arr("vehicle/radar_fwd_detected", 0.0),
            "distance": arr("vehicle/radar_fwd_distance_m"),
            "range_rate": arr("vehicle/radar_fwd_range_rate_mps"),
            "snr": arr("vehicle/radar_fwd_snr"),
            "acc_active_flag": acc_active,
            "acc_ttc_s": arr("vehicle/acc_ttc_s"),
            "acc_gap_error": arr("vehicle/acc_gap_error_m"),
            "acc_target_gap": arr("vehicle/acc_target_gap_m"),
            "acc_equilibrium_gap": arr("vehicle/acc_idm_equilibrium_gap_m"),
            "speed": arr("vehicle/speed"),
            "unity_time":         arr("vehicle/unity_time"),
            "brake_torque":       arr("vehicle/brake_torque"),
            "throttle_cmd":       ctrl("control/throttle"),
            "brake_applied":      arr("vehicle/brake_accel_applied_mps2"),
            "accel_cmd_raw":      ctrl("control/longitudinal_accel_cmd_raw"),
            "pid_measured":       ctrl("control/longitudinal_accel_tracking_measured_mps2"),   # since 2026-11-04
            "idm_accel":          arr("vehicle/acc_idm_accel_mps2"),
            "overspeed_pin_mps2": _overspeed_pin_from_snapshot(f),
            "speed_limit":        arr("vehicle/speed_limit"),
            "idm_max_accel_mps2": idm_max_accel,                 # with target_speed_mps: the convergence-time kinematic minimum
            "target_speed_mps":   target_speed,
            "long_jerk_capped":   ctrl("control/longitudinal_jerk_capped"),
            "long_accel_smoothed": ctrl("control/longitudinal_accel_cmd_smoothed"),
            "brake_cmd":          ctrl("control/brake"),
            "emergency_stop":     ctrl("control/emergency_stop"),
            # Physical contact flag from LeadVehicle.OnTriggerEnter (recorder.py:396).
            # The ONLY honest collision signal: on contact Unity clamps
            # radar_fwd_distance_m to 0.1 (AVBridge.cs:3070), so `distance < 0`
            # below can never be true. None on recordings that predate the field.
            "lead_collision":     arr("vehicle/lead_collision_detected"),
            "acc_state_code":     strs("vehicle/acc_state_code"),
            "radar_range_offset_recorded_m": offset_recorded,
            "bumper_frame_correction_m": ACC_RADAR_RANGE_OFFSET_M - offset_recorded,
        }


def _card1_radar_health(d: dict) -> None:
    print("\n" + "=" * 72)
    print("  CARD 1 — RADAR HEALTH")
    print("=" * 72)

    detected = d["detected"]
    snr = d["snr"]
    distance = d["distance"]
    n = d["n"]

    detection_rate = float(np.mean(detected > 0.5))
    gate = "PASS" if detection_rate >= ACC_DETECTION_RATE_GATE else "FAIL"
    print(f"  Detection Rate:   {detection_rate * 100:.1f}%  [{gate} ≥ {ACC_DETECTION_RATE_GATE * 100:.0f}%]")

    if snr is not None and not np.all(np.isnan(snr)):
        snr_valid = snr[np.isfinite(snr)]
        print(f"  SNR:              P05={np.percentile(snr_valid, 5):.2f}  "
              f"P50={np.percentile(snr_valid, 50):.2f}  "
              f"P95={np.percentile(snr_valid, 95):.2f}  "
              f"max={float(np.max(snr_valid)):.2f}")

    # Dropout events (runs of no-detect ≥ 3 frames)
    no_detect = detected < 0.5
    dropout_events = 0
    run_len = 0
    for nd in no_detect:
        if nd:
            run_len += 1
            if run_len == 3:
                dropout_events += 1
        else:
            run_len = 0
    print(f"  Dropout Events:   {dropout_events}  (≥3 consecutive no-detect frames)")

    if distance is not None:
        dist_valid = distance[np.isfinite(distance) & (distance > 0.0)]
        if dist_valid.size > 0:
            print(f"  Gap range (when detected): "
                  f"min={float(np.min(dist_valid)):.1f}m  "
                  f"P50={np.percentile(dist_valid, 50):.1f}m  "
                  f"max={float(np.max(dist_valid)):.1f}m")


def _post_convergence_mask(acc_mask: np.ndarray, gap: np.ndarray, eq: np.ndarray,
                           target_gap: np.ndarray | None = None) -> np.ndarray:
    """ACC-active frames from the first one where the gap is within
    max(2 m, ACC_POST_CONV_TOL_FRAC × EQ) of the IDM equilibrium gap, onward.
    Startup catch-up (H7: ego from rest, lead 10 m/s, gap > 40 m for ~60 s) is
    excluded by construction; a run that never converges yields an empty mask.

    EQ validity (2026-10-10): IDM's equilibrium s*/sqrt(1 − (v/v0)^4) diverges as the ego
    approaches its free-flow speed, so during a catch-up at near-free-flow speed EQ can
    equal the 145 m gap and the run "converges" at once (H8). Frames with
    EQ > ACC_POST_CONV_EQ_MAX_OVER_TARGET × target gap carry no usable equilibrium and
    are excluded, both for the convergence instant and from the post-conv window."""
    valid = acc_mask & np.isfinite(gap) & np.isfinite(eq) & (eq > 0.0)
    if target_gap is not None:
        tg = np.asarray(target_gap, dtype=float)
        valid &= np.isfinite(tg) & (eq <= ACC_POST_CONV_EQ_MAX_OVER_TARGET * np.maximum(tg, 0.1))
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return np.zeros_like(acc_mask, dtype=bool)
    close = np.abs(gap[idx] - eq[idx]) < np.maximum(2.0, ACC_POST_CONV_TOL_FRAC * eq[idx])
    if not close.any():
        return np.zeros_like(acc_mask, dtype=bool)
    out = np.zeros_like(acc_mask, dtype=bool)
    out[idx[int(np.argmax(close))]:] = True
    return out & valid


def _kinematic_min_convergence_frame(d: dict, gap: np.ndarray, first_active: int, first_post: int) -> int:
    """The earliest frame at which ANY longitudinal controller could have closed this run's start gap to the gap it converged at
    (T-ACC-H8-FAR-DETECTION-CONV-TIME): the ego flat out at IDM's max accel from its recorded speed at the first ACC frame up to the
    free-flow speed min(target, posted limit), held there, against the lead as recorded. A lower bound by construction — IDM's
    acceleration ceiling rather than the planner's gentler ramp, the highest speed the run allowed, no braking back to the lead's
    speed — so the term can under-forgive a far start, never over-forgive one. The kinematics run on unity_time; the answer is a
    FRAME, so the caller keeps both instants on its own frames / fps clock.

    Returns `first_active` (no minimum → the legacy number) when the gap has to OPEN to converge or an input is missing."""
    t, v, det = d.get("unity_time"), d.get("speed"), d.get("detected")
    a_max, v_tgt, v_lim = d.get("idm_max_accel_mps2"), d.get("target_speed_mps"), d.get("speed_limit")
    if t is None or v is None or a_max is None or v_tgt is None or not a_max > 0.0:
        return first_active
    g_conv = float(gap[first_post])
    if not np.isfinite(gap[first_active]) or gap[first_active] <= g_conv:
        return first_active
    sl = slice(first_active, first_post + 1)
    tt = np.asarray(t[sl], dtype=float) - float(t[first_active])
    vv, gg = np.asarray(v[sl], dtype=float), np.asarray(gap[sl], dtype=float)
    ok = np.isfinite(gg) & ((np.asarray(det[sl], dtype=float) > 0.5) if det is not None else True)
    if tt.size < 2 or not (np.isfinite(tt).all() and np.isfinite(vv).all()) or (np.diff(tt) < 0.0).any() or ok.sum() < 2:
        return first_active
    lim = float(np.nanmax(v_lim)) if v_lim is not None and np.isfinite(v_lim).any() else float("inf")
    v_free = max(min(float(v_tgt), lim) if lim > 0.0 else float(v_tgt), float(vv[0]))
    ego = np.concatenate(([0.0], np.cumsum(0.5 * (vv[1:] + vv[:-1]) * np.diff(tt))))
    lead = np.interp(tt, tt[ok], (ego + gg)[ok])                                   # the lead's position along the road, as recorded
    t_ramp = (v_free - vv[0]) / float(a_max)
    ego_min = np.where(tt < t_ramp, vv[0] * tt + 0.5 * a_max * tt ** 2,
                       vv[0] * t_ramp + 0.5 * a_max * t_ramp ** 2 + v_free * (tt - t_ramp))
    hit = np.flatnonzero(lead - ego_min <= g_conv)
    return first_active + int(hit[0]) if hit.size else first_post


def compute_post_convergence_gap(d: dict) -> dict | None:
    """Post-convergence gap tracking vs the IDM equilibrium (T-ACC-RMSE-GATE).

    Returns None when the recording lacks the equilibrium field or ACC never
    converged. `bias_m` is the median (gap − EQ): the standing +3–5 m offset
    seen across the pool on 2026-09-26 is T-ACC-EQ-BIAS.
    """
    eq = d.get("acc_equilibrium_gap")
    ge, tg = d.get("acc_gap_error"), d.get("acc_target_gap")
    if eq is None or ge is None or tg is None:
        return None
    acc_mask = d["acc_active"] > 0.5
    gap = ge + tg
    post = _post_convergence_mask(acc_mask, gap, eq, tg)
    if post.sum() < 30:
        return {"converged": False, "n_post": int(post.sum())}
    e = gap[post] - eq[post]
    first = int(np.flatnonzero(post)[0])
    fps = d.get("fps") or 13.0
    return {
        "converged": True,
        "n_post": int(post.sum()),
        "converged_at_s": first / float(fps),
        "rmse_vs_eq_m": float(np.sqrt(np.mean(e ** 2))),
        "bias_m": float(np.median(e)),
        "rmse_vs_target_m": float(np.sqrt(np.mean((gap[post] - tg[post]) ** 2))),
        "eq_over_target": float(np.median(eq[post] / np.maximum(tg[post], 0.1))),
        "gate_pass": bool(np.sqrt(np.mean(e ** 2)) <= ACC_GAP_RMSE_POST_CONV_GATE_M),
    }


def _card2_idm_state(d: dict) -> None:
    print("\n" + "=" * 72)
    print("  CARD 2 — IDM STATE QUALITY")
    print("=" * 72)

    acc_mask = d["acc_active"] > 0.5
    gap_error = d["acc_gap_error"]
    target_gap = d["acc_target_gap"]
    distance = d["distance"]

    if gap_error is not None:
        ge_acc = gap_error[acc_mask & np.isfinite(gap_error)]
        if ge_acc.size > 0:
            rmse = float(np.sqrt(np.mean(ge_acc ** 2)))
            gate = "PASS" if rmse <= ACC_GAP_RMSE_GATE_M else "FAIL"
            print(f"  Gap Error RMSE:   {rmse:.3f}m  [{gate} ≤ {ACC_GAP_RMSE_GATE_M}m]  (full run, vs s* — startup included)")
            print(f"  Gap Error P05/P95: {np.percentile(ge_acc, 5):.2f}m / {np.percentile(ge_acc, 95):.2f}m")
            pc = compute_post_convergence_gap(d)
            if pc is None:
                print("  Post-conv RMSE vs EQ: n/a (no acc_idm_equilibrium_gap_m in recording)")
            elif not pc["converged"]:
                print(f"  Post-conv RMSE vs EQ: n/a — ACC never converged to the IDM equilibrium ({pc['n_post']} frames)")
            else:
                g2 = "PASS" if pc["gate_pass"] else "FAIL"
                print(f"  Post-conv RMSE vs EQ: {pc['rmse_vs_eq_m']:.2f}m  [{g2} ≤ {ACC_GAP_RMSE_POST_CONV_GATE_M}m]  "
                      f"converged at {pc['converged_at_s']:.0f}s; bias (gap−EQ) {pc['bias_m']:+.1f}m; "
                      f"EQ/s* {pc['eq_over_target']:.2f}; vs s* would be {pc['rmse_vs_target_m']:.1f}m")
            # Same fps bug as _sign_flips_per_min had: 30.0 was hardcoded while
            # the stack captures at ~13 FPS. Also `max(1.0, ...)` floored the
            # duration at one minute, silently under-reporting any run shorter
            # than that. Use the measured rate and the real duration.
            _fps = d.get("fps") or 30.0
            sign_changes = int(np.sum(np.diff(np.sign(ge_acc)) != 0))
            duration_min = max(1.0 / 60.0, len(ge_acc) / _fps / 60.0)
            print(f"  IDM Sign Changes:  {sign_changes / duration_min:.1f}/min  "
                  f"(>20/min = hunting pattern)")

    if target_gap is not None and distance is not None:
        both_valid = acc_mask & np.isfinite(target_gap) & np.isfinite(distance) & (distance > 0.0)
        if np.any(both_valid):
            ratio = distance[both_valid] / np.maximum(target_gap[both_valid], 0.1)
            print(f"  Gap/s* ratio:      P05={np.percentile(ratio, 5):.2f}  "
                  f"P50={np.percentile(ratio, 50):.2f}  "
                  f"P95={np.percentile(ratio, 95):.2f}  "
                  f"(1.0 = exactly at desired gap)")

    range_rate = d["range_rate"]
    if range_rate is not None:
        rr_acc = range_rate[acc_mask & np.isfinite(range_rate)]
        if rr_acc.size > 0:
            print(f"  Range Rate:        P05={np.percentile(rr_acc, 5):.2f} m/s  "
                  f"P95={np.percentile(rr_acc, 95):.2f} m/s  "
                  f"(+closing, −pulling away)")


def _card3_safety_timeline(d: dict) -> None:
    print("\n" + "=" * 72)
    print("  CARD 3 — SAFETY LAYER STATUS")
    print("=" * 72)

    acc_mask = d["acc_active"] > 0.5
    ttc = d["acc_ttc_s"]

    if ttc is not None:
        ttc_acc = ttc[acc_mask & np.isfinite(ttc)]
        if ttc_acc.size > 0:
            ttc_min = float(np.min(ttc_acc))
            ttc_p05 = float(np.percentile(ttc_acc, 5))
            gate_min = "PASS" if ttc_min >= ACC_TTC_MIN_GATE_S else "FAIL"
            gate_p05 = "PASS" if ttc_p05 >= ACC_TTC_MIN_GATE_S else "FAIL"
            print(f"  TTC Minimum:       {ttc_min:.2f}s  [{gate_min} ≥ {ACC_TTC_MIN_GATE_S}s]")
            print(f"  TTC P05:           {ttc_p05:.2f}s  [{gate_p05} ≥ {ACC_TTC_MIN_GATE_S}s]")
            ttc_crit_pct = float(np.mean(ttc_acc < ACC_TTC_CRITICAL_S) * 100.0)
            ttc_warn_pct = float(np.mean(
                (ttc_acc >= ACC_TTC_CRITICAL_S) & (ttc_acc < ACC_TTC_WARNING_S)
            ) * 100.0)
            print(f"  TTC < {ACC_TTC_CRITICAL_S}s (e-stop):    {ttc_crit_pct:.1f}% of ACC frames")
            print(f"  TTC {ACC_TTC_CRITICAL_S}–{ACC_TTC_WARNING_S}s (warn):    {ttc_warn_pct:.1f}% of ACC frames")

    # Near-miss events — in the BUMPER frame (T-ACC-RADAR-FRAME): the recorded
    # distance is centre-to-centre, contact happens at ~ACC_RADAR_RANGE_OFFSET_M.
    distance = d["distance"]
    if distance is not None:
        corr = float(d.get("bumper_frame_correction_m", ACC_RADAR_RANGE_OFFSET_M))
        bumper = distance - corr
        moving = (d["speed"] > 0.5) if d.get("speed") is not None else np.ones_like(bumper, dtype=bool)
        nm_frames = acc_mask & moving & (bumper > 0.0) & (bumper < ACC_NEAR_MISS_GAP_M)
        nm_count = 0
        run_len = 0
        for nd in nm_frames:
            if nd:
                run_len += 1
                if run_len == 3:
                    nm_count += 1
            else:
                run_len = 0
        print(f"  Near-Miss Events:  {nm_count}  (bumper gap < {ACC_NEAR_MISS_GAP_M}m while moving; recorded frame offset {d.get('radar_range_offset_recorded_m', 0.0):.2f}m → correction {corr:+.2f}m; sustained ≥3 frames)")
        collision_count = int(np.sum(distance < 0.0))
        print(f"  Collision Frames:  {collision_count}  (distance < 0)")
        # T-ACC-SCORER-COLLISION-BLIND (2026-09-22): `distance < 0` is unsatisfiable
        # because the Unity collision override clamps the range to 0.1 m. Report the
        # recorded contact flag alongside it. Informational only — does not change
        # the composite score (that is a scoring change requiring a baseline
        # re-freeze; see docs/agent/tasks.md).
        contact = d.get("lead_collision")
        if contact is not None:
            contact_frames = int(np.sum(contact > 0.5))
            marker = "  ⚠️  PHYSICAL CONTACT — treat as a collision regardless of the line above" if contact_frames > 0 else ""
            print(f"  Physical Contact:  {contact_frames} frame(s)  (vehicle/lead_collision_detected){marker}")


def _card4_worst_frames(d: dict, top_n: int = 5) -> None:
    print("\n" + "=" * 72)
    print(f"  CARD 4 — WORST FRAME INSPECTOR (top {top_n} by |gap_error|)")
    print("=" * 72)

    gap_error = d["acc_gap_error"]
    acc_mask = d["acc_active"] > 0.5
    if gap_error is None:
        print("  (no acc_gap_error_m data)")
        return

    abs_ge = np.abs(gap_error)
    abs_ge[~acc_mask] = 0.0
    abs_ge[~np.isfinite(abs_ge)] = 0.0

    top_frames = np.argsort(abs_ge)[-top_n:][::-1]
    print(f"  {'Frame':>6}  {'|gap_err|':>9}  {'gap_m':>7}  {'ttc_s':>6}  "
          f"{'rr_mps':>7}  {'speed':>6}  {'acc_active':>10}")
    print("  " + "-" * 62)
    for fr in top_frames:
        ge = _safe_float(gap_error[fr] if gap_error is not None else None, 0.0)
        gap = _safe_float(d["distance"][fr] if d["distance"] is not None else None, 0.0)
        ttc = _safe_float(d["acc_ttc_s"][fr] if d["acc_ttc_s"] is not None else None, 999.0)
        rr = _safe_float(d["range_rate"][fr] if d["range_rate"] is not None else None, 0.0)
        spd = _safe_float(d["speed"][fr] if d["speed"] is not None else None, 0.0)
        active = _safe_float(d["acc_active"][fr])
        print(f"  {fr:>6d}  {abs(ge):>9.3f}  {gap:>7.2f}  "
              f"{'999+' if ttc > 99 else f'{ttc:>6.2f}'}  "
              f"{rr:>7.2f}  {spd:>6.1f}  {active:>10.0f}")


def _count_sustained_events(mask: np.ndarray, min_run: int = 3) -> int:
    """Count distinct runs of `mask==True` of length ≥ min_run.

    A "near-miss event" is one such run, regardless of how long it persists.
    Used for both near-miss (gap<2m) and bang-bang (brake+throttle within window).
    """
    if mask.size == 0:
        return 0
    count = 0
    run = 0
    for v in mask:
        if v:
            run += 1
            if run == min_run:
                count += 1
        else:
            run = 0
    return count


def _soft_cap(raw_penalty: float, cap: float) -> float:
    """Cap a penalty. Soft-knee (T-METRIC-UNCAP): cap·(1 − e^(−raw/cap)) — monotone in `raw`,
    asymptotic to `cap`, so two runs beyond the old hard cap still rank. Legacy hard min()
    when ACC_SCORE_SOFT_CAPS is False."""
    raw_penalty = max(0.0, float(raw_penalty))
    if cap <= 0.0:
        return 0.0
    if not ACC_SCORE_SOFT_CAPS:
        return min(cap, raw_penalty)
    return float(cap * (1.0 - np.exp(-raw_penalty / cap)))


def _sign_flips_per_min(values: np.ndarray, n_frames: int, fps: float | None = None,
                        deadband: float = 0.0) -> float:
    """Sign-flip rate of `values`. Used for hunting (gap_error) and oscillation (accel_cmd).

    Treats zeros as "same sign as previous" so a steady-zero region doesn't fake flips.
    `deadband` (T-METRIC-DEADBAND, 2026-10-10): samples with |value| < deadband are treated
    as zero, i.e. they inherit the previous sign — a flip counts only when the signal
    leaves the band on the other side. 0.0 reproduces the legacy count exactly.

    2026-08-14 — two bugs fixed here; together they inflated every reported rate
    by ~2.5x and pegged the oscillation penalty at its cap on every scenario, so
    the metric could neither rank scenarios nor detect improvement:

      1. `fps` defaulted to 30.0 and was never passed by either call site, but
         this stack captures at ~13 FPS. Duration was understated 2.3x, so the
         rate was overstated by the same factor. Now takes the measured fps from
         the recording (d["fps"]) and only falls back to 30.0 if unavailable.
      2. The zero guard `s[s == 0] = 0` was a no-op — it assigned 0 to elements
         already 0, so the documented "same sign as previous" behaviour never
         happened. A signal passing through exact zero (+ -> 0 -> +) counted TWO
         spurious flips where there was no sign change at all.

    Measured effect on highway_h3_hard_brake (recording_20260812_104557):
    109.5/min as-is -> 46.9 with real fps -> 43.0 with both fixed, against a
    30/min free threshold. Still genuinely over, but 1.4x rather than 3.6x.
    """
    if values.size < 2:
        return 0.0
    if fps is None or not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    values = np.asarray(values, dtype=float)
    if deadband > 0.0:
        values = np.where(np.abs(values) < deadband, 0.0, values)
    s = np.sign(values)
    # Carry the previous non-zero sign across zeros, so flat-zero regions and
    # zero crossings are not counted as sign changes.
    nz = s != 0
    if not nz.any():
        return 0.0
    idx = np.where(nz, np.arange(s.size), 0)
    np.maximum.accumulate(idx, out=idx)
    s = s[idx]
    s = s[s != 0]
    if s.size < 2:
        return 0.0
    flips = int(np.sum(np.diff(s) != 0))
    duration_min = max(1.0 / 60.0, n_frames / fps / 60.0)
    return flips / duration_min


def _compute_acc_score(d: dict) -> dict | None:
    """Compute the ACC composite score (0-100) and per-sub-layer breakdown.

    Returns a dict with keys:
        composite, safety, tracking, behavior  (all 0-100 floats; None when N/A)
        deductions: {layer_name: [(reason, points), ...]}
        n_active_frames, gates_summary
    Returns None if there's not enough ACC-active data to score meaningfully.
    """
    acc_mask = d["acc_active"] > 0.5
    n_active = int(np.sum(acc_mask))
    if n_active < ACC_SCORE_MIN_ACTIVE_FRAMES:
        return None

    # ── Safety sub-layer ───────────────────────────────────────────────────────
    safety = 100.0
    safety_deductions: list[tuple[str, float]] = []

    # Collisions. `distance < 0` is kept for schema compatibility but is
    # structurally unsatisfiable: the Unity collision override clamps the range
    # to 0.1 m. The honest signal is vehicle/lead_collision_detected
    # (T-ACC-SCORER-COLLISION-BLIND, 2026-09-22) — count its frames as collisions.
    distance = d["distance"]
    n_collision = 0
    if distance is not None:
        n_collision = int(np.sum(np.isfinite(distance) & (distance < 0.0)))
    contact = d.get("lead_collision")
    n_contact_frames = int(np.sum(contact > 0.5)) if contact is not None else 0
    n_collision += n_contact_frames
    forced_zero = ACC_SCORE_COLLISION_FORCES_ZERO and n_collision > 0

    # Emergency stops: the orchestrator's emergency_stop flag.
    estop = d.get("emergency_stop")
    n_estop = 0
    if estop is not None:
        flag = estop > 0.5
        # The B1 hard-brake bypass (orchestrator.py:9505) tags every EMERGENCY_BRAKE
        # frame with emergency_stop=True so the safety clip forces brake=1.0. That
        # is a braking REFLEX, not an e-stop — the controller's own taxonomy
        # reserves "e-stop" for TTC_ESTOP / COLLAPSED_GAP_STOP (acc_request_estop)
        # and the lateral/off-road stops. Counting reflex frames produced 124
        # "e-stop events" on a clean stop (2026-09-22). Mask them out.
        states = d.get("acc_state_code")
        if states is not None:
            flag = flag & (states != "EMERGENCY_BRAKE")
        # Count distinct e-stop events (rising edges), not every frame the flag is high.
        edges = np.diff(flag.astype(int))
        n_estop = int(np.sum(edges == 1))
        # Edge case: if the run starts already in e-stop, count that as one event.
        if flag[0]:
            n_estop += 1
    if n_estop > 0:
        pen = min(100.0, n_estop * ACC_SCORE_ESTOP_PENALTY)
        safety -= pen
        safety_deductions.append((f"{n_estop} e-stop event(s)", pen))

    # Near-miss events: BUMPER gap < 2m sustained ≥3 frames during ACC. The
    # recorded distance is centre-to-centre (T-ACC-RADAR-FRAME); contact frames
    # are collisions, not near-misses, so they fall out via bumper <= 0.
    if distance is not None:
        bumper = distance - float(d.get("bumper_frame_correction_m", ACC_RADAR_RANGE_OFFSET_M))
        # A near-miss is CLOSING inside the minimum gap. A car parked 1.7 m behind a
        # stopped lead is not one — exclude standstill frames.
        speed = d.get("speed")
        moving = (speed > 0.5) if speed is not None else np.ones_like(bumper, dtype=bool)
        nm_mask = acc_mask & moving & np.isfinite(bumper) & (bumper > 0.0) & (bumper < ACC_NEAR_MISS_GAP_M)
        n_nm = _count_sustained_events(nm_mask, min_run=3)
        if n_nm > 0:
            pen = n_nm * ACC_SCORE_NEAR_MISS_PENALTY
            safety -= pen
            safety_deductions.append((f"{n_nm} near-miss event(s) (gap<{ACC_NEAR_MISS_GAP_M}m)", pen))

    # TTC penalties.
    ttc = d["acc_ttc_s"]
    ttc_min_val = None
    if ttc is not None:
        ttc_acc = ttc[acc_mask & np.isfinite(ttc)]
        if ttc_acc.size > 0:
            ttc_min_val = float(np.min(ttc_acc))
            if ttc_min_val < ACC_TTC_CRITICAL_S:
                pen = ACC_SCORE_TTC_CRIT_PENALTY
                safety -= pen
                safety_deductions.append((f"TTC_min={ttc_min_val:.2f}s < {ACC_TTC_CRITICAL_S}s critical", pen))
            elif ttc_min_val < ACC_TTC_MIN_GATE_S:
                pen = ACC_SCORE_TTC_WARN_PENALTY
                safety -= pen
                safety_deductions.append((f"TTC_min={ttc_min_val:.2f}s < {ACC_TTC_MIN_GATE_S}s gate", pen))

    safety = max(0.0, safety)

    # ── Tracking sub-layer ─────────────────────────────────────────────────────
    tracking = 100.0
    tracking_deductions: list[tuple[str, float]] = []
    tracking_window = "none"
    conv_time_s = conv_time_min_s = conv_time_scored_s = None

    gap_error = d["acc_gap_error"]
    eq = d.get("acc_equilibrium_gap")
    tg = d.get("acc_target_gap")
    post = None
    if (ACC_SCORE_TRACKING_WINDOW == "post_conv" and gap_error is not None
            and eq is not None and tg is not None):
        gap = gap_error + tg
        post = _post_convergence_mask(acc_mask, gap, eq, tg)
        if post.sum() < 30:
            post = None
            if acc_mask.any():
                # Following never settled: full-run RMSE below, plus the convergence-time cap.
                pen = ACC_SCORE_CONV_TIME_PENALTY_CAP
                tracking -= pen
                tracking_deductions.append(("never converged to the IDM equilibrium", pen))
                tracking_window = "full_run (never converged)"
    if gap_error is not None:
        if post is not None:
            tracking_window = "post_conv"
            fps = d.get("fps") or 13.0
            first_active = int(np.flatnonzero(acc_mask)[0])
            first_post = int(np.flatnonzero(post)[0])
            conv_time_s = max(0.0, (first_post - first_active) / float(fps))
            # T-ACC-H8-FAR-DETECTION-CONV-TIME (2026-12-01): score the time PAST the kinematic minimum for this start. Both instants
            # are frames on this term's own clock, so minimum + scored = conv_time_s, and a start with no minimum is the legacy
            # number to the bit.
            k_min = (_kinematic_min_convergence_frame(d, gap, first_active, first_post)
                     if ACC_SCORE_CONV_TIME_ORIGIN == "kinematic_minimum" else first_active)
            conv_time_min_s = max(0.0, (k_min - first_active) / float(fps))
            conv_time_scored_s = max(0.0, (first_post - k_min) / float(fps))
            e_post = (gap - eq)[post]
            rmse = float(np.sqrt(np.mean(e_post ** 2)))
            if rmse > ACC_SCORE_GAP_RMSE_FREE_M:
                pen = _soft_cap((rmse - ACC_SCORE_GAP_RMSE_FREE_M) * ACC_SCORE_GAP_RMSE_PENALTY_PER_M,
                                ACC_SCORE_GAP_RMSE_PENALTY_CAP)
                tracking -= pen
                tracking_deductions.append((f"post-conv gap RMSE vs EQ {rmse:.2f}m (free ≤{ACC_SCORE_GAP_RMSE_FREE_M}m)", pen))
            if conv_time_scored_s > ACC_SCORE_CONV_TIME_FREE_S:
                pen = _soft_cap((conv_time_scored_s - ACC_SCORE_CONV_TIME_FREE_S) * ACC_SCORE_CONV_TIME_PENALTY_PER_S,
                                ACC_SCORE_CONV_TIME_PENALTY_CAP)
                tracking -= pen
                if k_min == first_active:
                    label = f"converged {conv_time_s:.1f}s after first engagement (free ≤{ACC_SCORE_CONV_TIME_FREE_S:.0f}s)"
                else:
                    label = (f"converged {conv_time_scored_s:.1f}s past the {conv_time_min_s:.1f}s kinematic minimum for this start "
                             f"({conv_time_s:.1f}s after first engagement; free ≤{ACC_SCORE_CONV_TIME_FREE_S:.0f}s)")
                tracking_deductions.append((label, pen))
            hunting_rate = _sign_flips_per_min(e_post, int(post.sum()), d.get("fps"),
                                               deadband=ACC_SCORE_HUNTING_DEADBAND_M)
        else:
            if tracking_window == "none":
                tracking_window = "full_run"
            ge_acc = gap_error[acc_mask & np.isfinite(gap_error)]
            hunting_rate = None
            if ge_acc.size > 0:
                rmse = float(np.sqrt(np.mean(ge_acc ** 2)))
                if rmse > ACC_SCORE_GAP_RMSE_FREE_M:
                    pen = _soft_cap((rmse - ACC_SCORE_GAP_RMSE_FREE_M) * ACC_SCORE_GAP_RMSE_PENALTY_PER_M,
                                    ACC_SCORE_GAP_RMSE_PENALTY_CAP)
                    tracking -= pen
                    tracking_deductions.append((f"gap RMSE {rmse:.2f}m (free ≤{ACC_SCORE_GAP_RMSE_FREE_M}m)", pen))
                hunting_rate = _sign_flips_per_min(ge_acc, n_active, d.get("fps"),
                                                   deadband=ACC_SCORE_HUNTING_DEADBAND_M)
        if hunting_rate is not None and hunting_rate > ACC_SCORE_HUNTING_FREE_PER_MIN:
            pen = _soft_cap((hunting_rate - ACC_SCORE_HUNTING_FREE_PER_MIN) * ACC_SCORE_HUNTING_PENALTY_PER_UNIT,
                            ACC_SCORE_HUNTING_PENALTY_CAP)
            tracking -= pen
            tracking_deductions.append(
                (f"gap-error hunting {hunting_rate:.1f}/min (free ≤{ACC_SCORE_HUNTING_FREE_PER_MIN:.0f})", pen)
            )

    tracking = max(0.0, tracking)

    # ── Behavior sub-layer ─────────────────────────────────────────────────────
    behavior = 100.0
    behavior_deductions: list[tuple[str, float]] = []
    behavior_skipped_reason = None

    jerk = d.get("long_jerk_capped")
    accel = d.get("long_accel_smoothed")
    brake = d.get("brake_cmd")

    if jerk is None and accel is None and brake is None:
        behavior_skipped_reason = "no longitudinal control fields in HDF5"
        behavior = None
    else:
        if jerk is not None:
            j_acc = np.abs(jerk[acc_mask & np.isfinite(jerk)])
            if j_acc.size > 0:
                jerk_p95 = float(np.percentile(j_acc, 95))
                if jerk_p95 > ACC_SCORE_JERK_FREE_MPS3:
                    pen = _soft_cap((jerk_p95 - ACC_SCORE_JERK_FREE_MPS3) * ACC_SCORE_JERK_PENALTY_PER_MPS3,
                                    ACC_SCORE_JERK_PENALTY_CAP)
                    behavior -= pen
                    behavior_deductions.append(
                        (f"longitudinal jerk P95 {jerk_p95:.2f} m/s³ (free ≤{ACC_SCORE_JERK_FREE_MPS3:.0f})", pen)
                    )

        if accel is not None:
            a_acc = accel[acc_mask & np.isfinite(accel)]
            if a_acc.size > 0:
                osc_rate = _sign_flips_per_min(a_acc, n_active, d.get("fps"),
                                               deadband=ACC_SCORE_OSC_DEADBAND_MPS2)
                if osc_rate > ACC_SCORE_OSC_FREE_PER_MIN:
                    pen = _soft_cap((osc_rate - ACC_SCORE_OSC_FREE_PER_MIN) * ACC_SCORE_OSC_PENALTY_PER_UNIT,
                                    ACC_SCORE_OSC_PENALTY_CAP)
                    behavior -= pen
                    behavior_deductions.append(
                        (f"accel sign-flips {osc_rate:.1f}/min beyond ±{ACC_SCORE_OSC_DEADBAND_MPS2:.3g} m/s² (free ≤{ACC_SCORE_OSC_FREE_PER_MIN:.0f}) — oscillating", pen)
                    )

        # ACC engage/disengage toggling — whole-run rate (dropouts leave the active mask).
        acc_flag = np.asarray(d["acc_active"], dtype=float) > 0.5
        n_edges = int(np.sum(np.abs(np.diff(acc_flag.astype(int)))))
        fps_e = d.get("fps") or 13.0
        edge_rate = n_edges / max(1.0 / 60.0, d["n"] / float(fps_e) / 60.0)
        if edge_rate > ACC_SCORE_ENGAGE_EDGES_FREE_PER_MIN:
            pen = _soft_cap((edge_rate - ACC_SCORE_ENGAGE_EDGES_FREE_PER_MIN) * ACC_SCORE_ENGAGE_EDGE_PENALTY_PER_UNIT,
                            ACC_SCORE_ENGAGE_EDGE_PENALTY_CAP)
            behavior -= pen
            behavior_deductions.append(
                (f"ACC engage/disengage {n_edges} edges = {edge_rate:.1f}/min (free ≤{ACC_SCORE_ENGAGE_EDGES_FREE_PER_MIN:.0f}) — hunting", pen)
            )

        if accel is not None and brake is not None:
            # Bang-bang: brake>0.05 AND accel>0.5 within a 30-frame (~1s) window.
            # We approximate by counting frames where both signals are active simultaneously
            # (sustained ≥3 frames = one bang-bang event). True windowed XOR would catch
            # alternating brake↔throttle cycles too — leave as a future refinement.
            both_active = (brake > 0.05) & (accel > 0.5) & acc_mask
            n_bb = _count_sustained_events(both_active, min_run=3)
            if n_bb > 0:
                pen = _soft_cap(n_bb * ACC_SCORE_BANGBANG_PENALTY, ACC_SCORE_BANGBANG_PENALTY_CAP)
                behavior -= pen
                behavior_deductions.append((f"{n_bb} bang-bang event(s) (brake+throttle simultaneous)", pen))

        behavior = max(0.0, behavior)

    # ── Composite ──────────────────────────────────────────────────────────────
    if forced_zero:
        composite = 0.0
    elif behavior is None:
        # Re-weight Safety+Tracking to fill the missing 20% behavior weight.
        renorm = ACC_SCORE_WEIGHT_SAFETY + ACC_SCORE_WEIGHT_TRACKING
        composite = (ACC_SCORE_WEIGHT_SAFETY * safety + ACC_SCORE_WEIGHT_TRACKING * tracking) / renorm
    else:
        composite = (
            ACC_SCORE_WEIGHT_SAFETY  * safety   +
            ACC_SCORE_WEIGHT_TRACKING * tracking +
            ACC_SCORE_WEIGHT_BEHAVIOR * behavior
        )
    composite = round(composite, 1)

    return {
        "composite": composite,
        "safety": round(safety, 1),
        "tracking": round(tracking, 1),
        "behavior": (round(behavior, 1) if behavior is not None else None),
        "behavior_skipped_reason": behavior_skipped_reason,
        "n_active_frames": n_active,
        "tracking_window": tracking_window,
        "conv_time_s": conv_time_s,
        "conv_time_kinematic_min_s": conv_time_min_s,
        "conv_time_scored_s": conv_time_scored_s,
        "conv_time_origin": ACC_SCORE_CONV_TIME_ORIGIN,
        "engage_edges": n_edges if "n_edges" in dir() else None,
        "n_collision": n_collision,
        "n_contact_frames": n_contact_frames,
        "post_convergence_gap": compute_post_convergence_gap(d),   # informational; not in the composite yet
        "n_estop": n_estop,
        "ttc_min": ttc_min_val,
        "deductions": {
            "safety":   safety_deductions,
            "tracking": tracking_deductions,
            "behavior": behavior_deductions,
        },
    }


def _card5_acc_score(d: dict) -> dict | None:
    """Print Card 5 (composite ACC score) and return the score dict for callers."""
    print("\n" + "=" * 72)
    print("  CARD 5 — ACC COMPOSITE SCORE  (continuous 0-100; lives BESIDE gates)")
    print("=" * 72)

    score = _compute_acc_score(d)
    if score is None:
        print(f"  N/A — fewer than {ACC_SCORE_MIN_ACTIVE_FRAMES} ACC-active frames; score not meaningful.")
        return None

    comp = score["composite"]
    band = "GREEN" if comp >= 90 else "YELLOW" if comp >= 70 else "ORANGE" if comp >= 40 else "RED"
    print(f"  ACC SCORE:  {comp:>5.1f} / 100   [{band}]")
    sub = (
        f"Safety {score['safety']:.1f}"
        f"  ·  Tracking {score['tracking']:.1f}"
        f"  ·  Behavior "
        + (f"{score['behavior']:.1f}" if score['behavior'] is not None else f"N/A ({score['behavior_skipped_reason']})")
    )
    print(f"  Sub-layers: {sub}")
    print(f"  Weights:    Safety×{ACC_SCORE_WEIGHT_SAFETY:.2f}  Tracking×{ACC_SCORE_WEIGHT_TRACKING:.2f}  Behavior×{ACC_SCORE_WEIGHT_BEHAVIOR:.2f}")
    if score.get("conv_time_s") is not None:
        t_min, t_scored = score["conv_time_kinematic_min_s"], score["conv_time_scored_s"]
        split = f" = {t_min:.1f}s kinematic minimum for this start + {t_scored:.1f}s" if t_min > 0.0 else ""
        print(f"  Convergence: {score['conv_time_s']:.1f}s after first engagement{split}; scored {t_scored:.1f}s "
              f"(free ≤{ACC_SCORE_CONV_TIME_FREE_S:.0f}s, origin {score['conv_time_origin']})")
    if score["n_collision"] > 0:
        print(f"  ⚠️  COMPOSITE FORCED TO 0 by {score['n_collision']} collision frame(s) ({score.get('n_contact_frames', 0)} physical-contact).")

    for layer in ("safety", "tracking", "behavior"):
        deds = score["deductions"][layer]
        if not deds:
            continue
        print(f"  {layer.title()} deductions:")
        for reason, pts in deds:
            print(f"    -{pts:5.1f}  {reason}")
    return score


def _card6_brake_actuator(d: dict) -> dict | None:
    """Card 6 — the PLANT's brake response (T-ACC-BRAKE-ACTUATOR-SATURATION, 2026-11-04): delivered decel per brake input
    by speed, coast decel, onset response, and applied-vs-measured when the player records it. A STEP RESPONSE verdict
    means slow-following jerk numbers above are the actuator's, not the controller's."""
    try:
        from tools.actuator_map import brake_response, format_text
    except ImportError:  # pragma: no cover
        from actuator_map import brake_response, format_text  # type: ignore
    print("\n" + "=" * 72)
    print("  CARD 6 — BRAKE ACTUATOR RESPONSE  (plant: delivered decel per brake input, by speed)")
    print("=" * 72)
    t = d.get("unity_time")
    if t is None or d.get("speed") is None:
        print("  N/A — no vehicle/unity_time (pre-2026-10-05 recording) or no speed.")
        return None
    if d.get("brake_torque") is not None and np.nanmax(np.abs(d["brake_torque"])) > 0:
        b, src = np.clip(d["brake_torque"] / 5000.0, 0.0, 1.0), "vehicle/brake_torque/5000"
    elif d.get("brake_cmd") is not None:
        b, src = d["brake_cmd"], "control/brake"
    else:
        print("  N/A — no brake field.")
        return None
    resp = brake_response(d["speed"], t, b, d.get("throttle_cmd"), d.get("brake_applied"))
    print("  " + format_text(resp, brake_source=src).replace("\n", "\n  "))
    return resp


def _card7_idm_delivery(d: dict) -> dict | None:
    """Card 7 — IDM DEMAND DELIVERY (T-ACC-G2-APPROACH-AUTHORITY-UNMASKED, 2026-11-04): how much of IDM's braking demand the
    stack delivered, whether it throttled toward a braking lead, how often accel_cmd_raw sat at the overspeed floor, and whether
    the accel-tracking inner loop measured the true acceleration. On every G2 / H5 recording before the fix: delivered/IDM ≈ 0.5
    while IDM asked ≥ 1 m/s² — the one-liner that would have flagged 2026-10-09."""
    try:
        from tools.longitudinal_delivery import idm_delivery, measurement_ratio, DELIVERY_RATIO_OK, THROTTLE_WHILE_BRAKING_MAX_FRAC
    except ImportError:  # pragma: no cover
        from longitudinal_delivery import idm_delivery, measurement_ratio, DELIVERY_RATIO_OK, THROTTLE_WHILE_BRAKING_MAX_FRAC  # type: ignore
    print("\n" + "=" * 72)
    print("  CARD 7 — IDM DEMAND DELIVERY  (controller: what IDM asked vs what the stack did)")
    print("=" * 72)
    t = d.get("unity_time")
    if t is None or d.get("speed") is None or d.get("idm_accel") is None:
        print("  N/A — needs vehicle/unity_time, vehicle/speed and vehicle/acc_idm_accel_mps2.")
        return None
    deliv = idm_delivery(d["speed"], t, d["idm_accel"], acc_active=d.get("acc_active"), throttle=d.get("throttle_cmd"),
                         brake=d.get("brake_cmd"), accel_cmd_raw=d.get("accel_cmd_raw"), pin_mps2=float(d.get("overspeed_pin_mps2") or 0.432))
    meas = measurement_ratio(d.get("pid_measured"), d["speed"], t)
    tag = {"ok": "[PASS]", "under_delivered": "[FAIL]", "not_exercised": "[SKIP]"}[deliv["verdict"]]
    print(f"  {tag} {deliv['summary']}")
    mtag = {"ok": "[PASS]", "mismatch": "[WARN]"}.get(meas["verdict"], "[SKIP]")
    print(f"  {mtag} {meas['summary']}")
    if deliv["verdict"] == "under_delivered":
        print("         → IDM's braking demand is not reaching the plant. Check the inner-loop measurement above, then the measured-jerk")
        print("           cap / overspeed floor (control.longitudinal.measured_jerk_cap_enabled); do not raise max_decel or idm_comfortable_decel.")
    return {"delivery": deliv, "measurement": meas}


def run_analysis(path: Path) -> None:
    print(f"\nACC Pipeline Analysis: {path.name}")

    d = _load_acc_arrays(path)
    if d is None:
        print("  ACC not active in this recording (acc_active_pct below threshold).")
        return

    print(f"  ACC Active: {d['acc_active_pct'] * 100:.1f}%  ({d['n']} total frames)")

    _card1_radar_health(d)
    _card2_idm_state(d)
    _card3_safety_timeline(d)
    _card4_worst_frames(d)
    _card5_acc_score(d)
    _card6_brake_actuator(d)
    _card7_idm_delivery(d)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="ACC pipeline diagnostic analysis")
    parser.add_argument("--file", type=Path, help="Recording file path")
    parser.add_argument("--latest", action="store_true", help="Analyze latest recording")
    parser.add_argument("--top-n", type=int, default=5, help="Worst frames to show (card 4)")
    args = parser.parse_args()

    if args.latest:
        path = _latest_recording()
    elif args.file:
        path = args.file
    else:
        parser.print_help()
        sys.exit(1)

    if not path.exists():
        print(f"Error: file not found: {path}")
        sys.exit(1)

    run_analysis(path)


if __name__ == "__main__":
    main()
