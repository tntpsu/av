"""
Recording invariant lint — cross-field contract checks (T-PHILVIZ-INVARIANT-LINT, 2026-11-03).

Why this exists. Ten of the 22 fixes logged between 2026-09-23 and 2026-10-18 were convention errors — four sign
flips, three measurement-frame mismatches, two unit errors and one clock — and none of them was caught by PhilViz.
PhilViz's ~200 detectors are thresholds on single signals, and a convention error produces data that looks normal
frame by frame. Every one of those ten was found by hand with a cross-field agreement check: two fields for one
physical quantity that should agree and did not (zero variance of a "signed" field across left and right arcs;
corr = -1.000 between two at-car fields; actual/commanded steer ratio by speed bin; recorded clock 2x unity time;
layer total != 100 - listed deductions). This module declares those agreements as invariants and evaluates them per
recording. Each invariant names the improvement-log entry that motivated it.

Severity:  PASS — contract holds; WARN — degraded or unverifiable with the frames available; FAIL — the contract is
broken (a convention, clock or frame defect — read this before any lateral number from the recording); SKIP — fields
absent. The scorer's own switches are resolved through backend/scoring_frames.py so the clock check uses the same
ratio the scorer prints.

Public API: lint(f, summary=None) -> dict ; lint_path(path, summary=None) -> dict (mtime-keyed cache) ;
summary_counts(report) -> dict ; CLI wrapper: tools/analyze/lint_recording_invariants.py.
"""
from __future__ import annotations

import json
import math
import threading
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import h5py
import numpy as np

try:  # package import (tests: from backend import invariant_lint)
    from . import scoring_frames as _sf
except ImportError:  # server.py puts tools/debug_visualizer/backend on sys.path
    try:
        from backend import scoring_frames as _sf  # type: ignore
    except ImportError:
        import scoring_frames as _sf  # type: ignore

SCHEMA_VERSION = "invariant_lint_v1"

# ── Field contracts (one place) ─────────────────────────────────────────────────────────────────────────────────
GT_CURVATURE = "ground_truth/path_curvature"                       # +left since 2026-10-17 (9d482b1)
REF_CURVATURE = "trajectory/reference_point_curvature"             # +left since 2026-10-17 (gt_map source)
STEERING_CMD = "control/steering"                                  # normalized; Unity: negative = left
STEER_ACTUAL_DEG = "vehicle/steering_angle_actual"                 # Unity wheel angle (deg); sign opposite to input
STEER_INPUT = "vehicle/steering_input"                             # normalized input Unity received
MAX_STEER_DEG_AT_SPEED = "vehicle/max_steer_angle_deg_at_speed"    # Unity Lerp(30,16,v/12); recorded since 2026-10-17
SPEED = "vehicle/speed"
AT_CAR_LANE_CENTER_X = "ground_truth/lane_center_x_at_car"         # lane centre in the car frame (+right of car)
AT_CAR_CROSS_TRACK = "ground_truth/selected_lane_cross_track_road_frame_at_car"  # car offset from centre (+right)
UNITY_TIME = "vehicle/unity_time"
RECORDED_CLOCK = "vehicle/timestamps"
SNAPSHOT = "meta/runtime_config_json"
EXPERIMENT_ARM_KEY = "experiment.steering_injection.enabled"       # plant-ID excitation (tools/sysid_injection.py); in the snapshot since 2026-11-09
EXPERIMENT_START_OVERRIDE = "start_override:ego_initial_speed"    # the launch changed the scenario's start speed (T-CAP-ROLLING-START)
EXPERIMENT_START_POSITION = "start_override:start_position"       # the launch moved the scenario's start point (--start-distance / --start-t / --start-random)
EXPERIMENT_OVERLAY_PREFIX = "exp_"                                 # config/exp_sysid*.yaml — the only arm the 2026-10/11 injection recordings carry
BRAKE_TORQUE = "vehicle/brake_torque"                             # brakeInput·5000 — what Unity received (reporting scale)
BRAKE_CMD = "control/brake"
THROTTLE_CMD = "control/throttle"
BRAKE_APPLIED = "vehicle/brake_accel_applied_mps2"                 # ≤ 0, since 2026-11-04; 0 on a legacy player
THROTTLE_EFFECTIVE = "vehicle/throttle_effective"                  # throttle the wheels got (band × slew); absent before the 2026-11-08 player
SPEED_CLAMP_ACTIVE = "vehicle/speed_clamp_active"                  # Unity hard velocity clamp fired this frame
SPEED_CLAMP_CUT = "vehicle/speed_clamp_cut_mps"
WHEEL_FWD_SLIP = "vehicle/wheel_forward_slip"                      # (N, 4) WheelCollider forward slip
TYRE_SUBSTEPS = "vehicle/tyre_substeps"                           # 0 = legacy single-step player (absent before the 2026-11-08 tyre rebuild)
GT_SEL_LANE_IDX = "ground_truth/selected_lane_index"
GT_EGO_LANE_IDX = "ground_truth/ego_lane_index"
GT_SEL_LANE_OFF = "ground_truth/selected_lane_center_offset_road_frame"
GT_EGO_LANE_OFF = "ground_truth/ego_lane_center_offset_road_frame"
TARGET_LANE_IDX = "control/target_lane_index"                     # written by the behaviour layer (T-CAP-MULTILANE-HIGHWAY Phase 3); absent until then
GT_LANE_COUNT = "ground_truth/lane_count"                         # Phase 1; two lanes assumed until recorded
GT_LEFT_LINE = "ground_truth/left_lane_line_x"                    # lookahead-frame GT lane lines (spacing = lane width)
GT_RIGHT_LINE = "ground_truth/right_lane_line_x"
PERC_LEFT_LINE = "perception/left_lane_line_x"                    # vehicle frame at the same lookahead as the GT lines (6.0 m)
PERC_RIGHT_LINE = "perception/right_lane_line_x"
STANLEY_ACTIVE = "control/stanley_active"                          # 1 on frames the Stanley tight-curve law wrote (since 2026-10-16)
PID_MEASURED = "control/longitudinal_accel_tracking_measured_mps2"  # what the accel-tracking PID compared against; since 2026-11-04
TARGET_FINAL = "control/target_speed_final"                        # the speed the controller was asked to hold
SPEED_OWNER = "control/speed_owner_binding"                        # which governor term set it (profile / planner / target_limit / ...)
ACCEL_CMD_RAW = "control/longitudinal_accel_cmd_raw"
REFERENCE_ACCEL = "control/reference_accel_mps2"                   # planner accel the controller received (NaN before 2026-11-07 outside ACC)
CURVATURE_MAP_ABS = "control/curvature_map_abs"
ACC_ACTIVE = "vehicle/acc_active"
SPEED_LIMIT_POSTED = "vehicle/speed_limit"                         # Unity's posted limit at the car (per-segment speed_limit_mph)

CURVATURE_MIN_ABS = 0.0025           # below this the sign of a curvature is noise (sweeping R300 = 0.0033)
STEER_MIN_ABS = 0.05                 # normalized; arc-following commands, not small corrections (weave on a one-direction track)
STEER_CMD_MIN_DEG = 2.0              # steer-gain ratio only where the command is > 2 deg
STEER_BIN_MIN_FRAMES = 60            # a 2 m/s speed bin needs this many frames (~3 s at 20 Hz; transients wash out)
ONE_SIGNED_FRAC = 0.02               # a field with < 2 % of one sign while its partner has >= 10 % of both is UNSIGNED
CLOCK_RATIO_TOL = 0.05               # same 5 % the scorer uses (TIME_BASE_FIELDS / select_time_base)
SIGN_AGREE_PASS = 0.90
SIGN_AGREE_FAIL = 0.10               # below this the convention is inverted, not noisy
PAIR_CORR_MAG = 0.90
PAIR_VALUE_AGREE_M = 0.010           # a declared-opposite pair whose a + b stays inside this is ONE quantity; the scorer resolves no lateral amplitude below it
PAIR_SIGNAL_TO_RESIDUAL = 2.0        # |corr| 0.9 from co-variation needs the cross-track at about twice the residual of the convention it supports
STEER_GAIN_RANGE = (0.5, 1.15)       # |actual / commanded| per speed bin (measured 0.72–0.78 LMPC speeds, ~0.99 Stanley)
STEER_GAIN_BIN_SPREAD = 1.5          # max/min of per-bin |ratio| (the 2026-10-17 Lerp finding was ~1.9)
MIN_FRAMES = 30

# Experiment-arm keys the scorer / A/B scorers assert from the snapshot (feedback_uncommitted_config_in_recording_snapshot).
# Value = the UTC instant the SWITCH came to exist (the first commit with it in consumer code or the base config, or the first
# recording that carried the key, whichever is earlier) — NOT when the snapshot began to carry it. A recording made before it
# predates the key; one made at or after it without the key keeps its WARN. Too early leaves a WARN standing, too late hides a
# gap: when unsure, go early. New key: `date -u +%Y-%m-%dT%H:%M:%SZ` in the commit that adds the switch (SCRIPT_RUNBOOK, lint entry).
UTC_FMT = "%Y-%m-%dT%H:%M:%SZ"                # recording_provenance.recorded_at_utc; fixed width, so instants compare as strings
ARM_KEY_SINCE_UTC = {
    "perception.lookahead_row_source": "2026-11-21T18:20:10Z",
    "perception.lane_assignment": "2026-12-04T02:24:33Z",          # switch introduced 2a30be4; snapshot gap fixed 2026-12-05
    "perception.single_line_completion": "2026-12-04T02:24:33Z",
    "trajectory.map_odometer_teleport_bound": "2026-11-21T20:32:42Z",
    "trajectory.map_odometer_seed_source": "2026-11-23T14:01:18Z",              # 2026-11-23: where the map odometer starts (track_yaml | gt_station_first_frame)
    "trajectory.speed_owner_mode": "2026-10-18T21:16:59Z",
    "trajectory.lateral_accel_budget_g": "2026-10-11T13:55:58Z",
    "trajectory.mpc.mpc_curvature_sign": "2026-10-11T18:01:40Z",
    "trajectory.mpc.mpc_interframe_curvature_source": "2026-10-17T05:23:14Z",
    "trajectory.mpc.mpc_plant_gain_model": "2026-11-03T09:09:34Z",
    "trajectory.mpc.mpc_actuator_speed_gate_mps": "2026-10-12T23:41:25Z",       # 2026-11-09: 0 = one actuator-augmented solver; 9.0 = legacy two-solver dispatch
    "trajectory.mpc.mpc_e_lat_reference_mode": "2026-04-19T17:54:23Z",          # 2026-11-10: at_car_gt_legacy = ONE reference for both LMPC writers; lookahead_gt_legacy = legacy camera writer
    "trajectory.mpc.mpc_lookahead_cost_enabled": "2026-04-17T04:05:58Z",        # 2026-11-10: the heading preview as an explicit cost term (both writers)
    "trajectory.mpc.mpc_lookahead_cost_distance_source": "2026-11-10T14:58:10Z",# 2026-11-10: gt_lookahead (6.0 m, one Ld) | planner (legacy)
    "control.interframe_extrapolation.enabled": "2026-04-01T20:03:11Z",         # 2026-11-10: the inter-frame writer (diagnostic arm C3 = off)
    "trajectory.mpc.mpc_output_units": "2026-11-11T01:42:33Z",                   # 2026-11-10: speed_map = QP command sent as-is; normalized_legacy = × max_steering 0.7
    "trajectory.mpc.mpc_plant_leff_m": "2026-11-11T01:42:33Z",                   # 2026-11-10: the model's steer-to-yaw wheelbase (3.6 measured; with mpc_plant_gain_model measured_leff)
    "trajectory.mpc.mpc_actuator_gain_ratio": "2026-10-11T16:59:46Z",            # 2026-11-10: 1.0 = plant DC gain; 0.78 = the legacy shadow of the 0.7 interface
    "trajectory.mpc.mpc_ff_decomposition_actuator_consistent": "2026-11-11T01:42:33Z",   # 2026-11-10: actuator row carries α·g·δ_ff (false = legacy double count)
    "trajectory.mpc.mpc_actuator_state_source": "2026-11-11T01:42:33Z",          # 2026-11-10: command = actuator model on the controller's own command for both writers; measured = legacy stale wheel
    "trajectory.mpc.mpc_heading_error_source": "2026-11-11T03:46:52Z",           # 2026-11-10 evening: body_minus_slow_slip = body heading − LP(sideslip) for both writers; course = velocity direction (UNSTABLE, negative result); body = legacy
    "trajectory.mpc.mpc_heading_slip_filter_tau_s": "2026-11-11T03:56:48Z",      # 2026-11-10 evening: τ of the slip-bias filter (3.0 s)
    "trajectory.mpc.mpc_heading_slip_steady_model": "2026-11-12T05:06:19Z",      # 2026-11-11 PM: kappa_scheduled = β_ss(κ, v) subtracted at once, LP on the deviation; none = legacy LP of the whole slip
    "trajectory.lane_reference_source": "2026-11-11T06:01:25Z",                  # 2026-11-11: lane_model = the orchestrator's LaneModel owns the at-car reference (T-CAP-MULTILANE-HIGHWAY Phase 2); unity_selected = legacy
    "behavior.lane_change.enabled": "2026-11-12T23:20:02Z",                      # 2026-11-12: the lane-change behaviour (MOBIL on the production IDM, Phase 3); false = kill-switch
    "trajectory.mpc.mpc_solver_accept_inaccurate": "2026-11-12T23:20:02Z",      # 2026-11-12: true = OSQP 'solved inaccurate' is a solution; false = legacy (counted as a failure → PP fallback)
    "trajectory.mpc.mpc_heading_slip_curvature_source": "2026-11-13T11:20:38Z",  # 2026-11-13: reference = β_ss scheduled on road κ + the lane-change path's κ; road_gt = legacy (the road alone)
    "trajectory.mpc.mpc_heading_slip_steady_a_m": "2026-11-12T05:06:19Z",         # 2026-11-13: the identified sideslip constants (β_ss = κ·(a − b·v²); 1.714 / 0.02239 in β/κ space, 1.647 / 0.02034 = the 11-11 pair)
    "trajectory.mpc.mpc_heading_slip_steady_b_s2": "2026-11-12T05:06:19Z",
    "trajectory.mpc.mpc_heading_lead_filter_tau_s": "2026-11-13T19:01:29Z",       # 2026-11-13 PM: course_yaw_lead — the gyro low-pass on ψ̇ (0.10 s)
    "trajectory.mpc.mpc_heading_lead_reference": "2026-11-13T23:13:55Z",          # 2026-11-13 evening (stage 1c): path_extrapolated = the lead's reference rate is v·κ̄ over the next v·T; at_car = the 1b form (fought the pre-steer)
    "trajectory.map_odometer_lane_offset_correction": "2026-11-14T01:08:03Z",     # 2026-11-13 evening: true = the map station is the CENTRELINE's (ds/(1 + κ·e)); false = the car's path length (legacy, 2–6 m off on arc tracks)
    "behavior.lane_change.traffic_source": "2026-11-14T16:19:44Z",                 # 2026-11-14 (Phase 4): gt_lane_table = Unity's per-lane traffic table (followers visible); radar_candidate = the Phase-3 single candidate
    "behavior.lane_change.keep_right_bias_mps2": "2026-11-14T16:19:44Z",           # 2026-11-14 (Phase 4): Treiber's asymmetric MOBIL bias (0.5; 0 = symmetric)
    "behavior.lane_change.target_lane_command_writers": "2026-11-18T22:38:51Z",    # 2026-11-18 (T-LANE-CHANGE-COMMIT-TRANSPORT): all = both steering writers' commands carry the target lane; camera_only = the legacy transport (the inter-frame command erased it)
    "behavior.lane_change.abort_path_sizing": "2026-11-14T17:55:35Z",              # 2026-11-14 (T-LANE-CHANGE-ABORT-PATH-SIZING): two_phase = arrest then return; budget = one quintic within the budget; full_change = legacy 80 m return
    "behavior.lane_change.abort_lateral_accel_budget_mps2": "2026-11-14T23:32:39Z",   # 2026-11-14 (T-LANE-CHANGE-ABORT-REACHABLE-SET): the evasive ARREST budget (1.5 = the scored comfort limit; 0 = comfort-budget arrest)
    "behavior.lane_change.abort_decision": "2026-11-14T23:32:39Z",                 # 2026-11-14: reachable_set (body clearance ≥ 0 AND progress ceiling) | progress (legacy)
    "behavior.lane_change.abort_tracking_margin_m": "2026-11-14T23:52:38Z",        # 2026-11-14: identified car overshoot beyond the planned arrest turnaround (0.15)
    "behavior.lane_change.free_flow_speed_source": "2026-11-26T19:24:13Z",         # 2026-11-26 (T-LC-DESIGN-SPEED-RAMPING): free_flow_profile = v0 is the lead-free target under the BASE profile; governor_reference = the governor's output (legacy)
    "behavior.lane_change.in_lane_fraction_source": "2026-11-26T23:31:20Z",        # 2026-11-26 (T-LC-IN-LANE-FRACTION): lane_geometry = the path fraction at which the body is inside the target lane; legacy_constant = 0.58
    "trajectory.perception_confidence_speed_scaling": "2026-11-15T23:40:00Z",      # 2026-11-15: the perception-confidence speed derate (reference_aware | always)
    "trajectory.speed_governor.stale_speed_hold_mode": "2026-11-29T15:02:00Z",        # 2026-11-29: the stale-perception speed hold (always = legacy | reference_aware)
    "acc.standstill_launch_mode": "2026-11-30T04:07:08Z",                                    # 2026-11-29 (T-ACC-STANDSTILL-GAP-CREEP): idm_admission = a standing car starts only if IDM at the launch speed would not brake; legacy = integrate IDM from v = 0
    "acc.standstill_launch_speed_mps": "2026-11-30T04:07:08Z",                               # 2026-11-29: the launch speed the admission is evaluated at (0.6 = Unity's first-hop peak)
    "control.regime.stanley_tight_curve_routing": "2026-10-16T08:30:10Z",
    "control.regime.transition_blend_partner": "2026-11-11T22:46:21Z",
    "control.regime.regime_preview_mode": "2026-11-12T00:42:56Z",              # 2026-11-11 PM: handoff_horizon = max map κ within v·t_handoff; curve_entry_preview = legacy (the next curve's κ however far away)         # 2026-11-11: stanley_law = crossfade from the live GT-based Stanley law; pp_pipeline = legacy (PP live on the perception reference)
    "control.longitudinal.accel_tracking_measured_accel_source": "2026-11-05T05:11:21Z",
    "control.longitudinal.measured_jerk_cap_enabled": "2026-11-05T05:11:21Z",
    "control.longitudinal.speed_loop_mode": "2026-11-08T06:52:09Z",
    "trajectory.velocity_profiler.posted_limit_ceiling": "2026-11-08T18:26:50Z",
    EXPERIMENT_ARM_KEY: "2026-10-11T16:52:16Z",
}
ARM_KEYS = tuple(ARM_KEY_SINCE_UTC)

# Constant fields normally identify recorder zero-fill. Zero lateral signals on a
# corroborated, unexcited straight are unobservable instead (reported WARN below).
MUST_VARY = (SPEED, STEERING_CMD, UNITY_TIME, AT_CAR_CROSS_TRACK, STEER_ACTUAL_DEG, "control/lateral_error")
# Dataset groups that legitimately run on their own cadence (length != frame count is not a defect there).
OWN_CADENCE_PREFIXES = ("camera/topdown", "camera/images", "unity_feedback/", "meta/", "recording_provenance", "events/")
# String labels whose constant value over a whole run is the state machine's IDLE value, not an event
# (feedback_diagnostic_labels_can_be_buggy: vehicle/acc_state_code read DETECTION_LOSS on a run with no lead).
LABEL_NAME_HINTS = ("reason", "state", "source", "code", "owner", "mode")


# ── helpers ────────────────────────────────────────────────────────────────────────────────────────────────────
def _arr(f: h5py.File, name: str) -> Optional[np.ndarray]:
    if name not in f:
        return None
    try:
        a = np.asarray(f[name][:], dtype=float)
    except (TypeError, ValueError):
        return None
    return a if a.ndim == 1 else None


def _finding(fid: str, title: str, severity: str, detail: str, *, value=None, threshold=None,
             fields=(), motivated_by: str = "") -> Dict[str, Any]:
    return {
        "id": fid, "title": title, "severity": severity, "detail": detail,
        "value": None if value is None else (float(value) if np.isscalar(value) else value),
        "threshold": threshold, "fields": list(fields), "motivated_by": motivated_by,
    }


def _skip(fid, title, missing, motivated_by):
    return _finding(fid, title, "SKIP", f"fields absent: {', '.join(missing)}", fields=missing, motivated_by=motivated_by)


def _track_id(f: h5py.File) -> Optional[str]:
    try:
        meta = json.loads(f.attrs["metadata"]) if "metadata" in f.attrs else {}
        return (meta.get("recording_provenance") or {}).get("track_id")
    except Exception:
        return None


def _recorded_at_utc(f: h5py.File) -> Optional[str]:
    try:
        meta = json.loads(f.attrs["metadata"]) if "metadata" in f.attrs else {}
        at = (meta.get("recording_provenance") or {})["recorded_at_utc"]
        return datetime.strptime(at, UTC_FMT).strftime(UTC_FMT)       # canonical width: strptime also accepts unpadded fields
    except Exception:
        return None


def _frame_count(f: h5py.File) -> int:
    for k in (UNITY_TIME, RECORDED_CLOCK, STEERING_CMD):
        if k in f:
            return int(len(f[k]))
    return 0


def read_snapshot(f: h5py.File) -> Optional[Dict[str, Any]]:
    """The runtime config snapshot (`meta/runtime_config_json`) as a dict, or None when absent or unreadable."""
    if SNAPSHOT not in f:
        return None
    try:
        raw = f[SNAPSHOT][0]
        cfg = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
        return cfg if isinstance(cfg, dict) else None
    except Exception:
        return None


def experiment_arm(f_or_snapshot) -> Optional[str]:
    """Name of the experiment a recording was made under, or None for a production drive (T-LINT-INJECTION-ARM, 2026-11-09).

    `steering_injection` when the snapshot's `experiment.steering_injection.enabled` is set (in the snapshot since 2026-11-09);
    `overlay:<file>` when the overlay path is a `config/exp_*.yaml` (the 2026-10-11 and 2026-11-08 injection recordings predate
    the key). An experiment recording is NOT a track's sample: every freshest-per-track picker (the sweep's `latest_per_track()`,
    `suite_history.latest_per_track()`, the lint test's `_fresh_per_track()`) rejects it, and `steer_gain_by_speed` SKIPs on it —
    the excitation is added AFTER the recorded command, so the actual/commanded ratio is diluted by construction (the 2026-11-09
    test-nightly REAL_BREAK on recording_20261108_234030: lmpc_pp −0.48 at 8–10 m/s, and the same night's sweep would have scored
    that file as highway_65's lateral row, Control 85). `start_override:ego_initial_speed` (2026-11-25) when the launch option changed
    the start speed the scenario file declares (snapshot `track.ego_initial_speed_source: launch_option`) — a rolling-start A/B arm;
    `start_override:start_position` (2026-11-25 evening) when it moved the start POINT (`track.start_position_source: launch_option`) — a
    run that began elsewhere on the path covers different road in the same duration."""
    if f_or_snapshot is None:
        return None
    cfg = f_or_snapshot if isinstance(f_or_snapshot, dict) else read_snapshot(f_or_snapshot)
    if not cfg:
        return None
    inj = (cfg.get("experiment") or {}).get("steering_injection") or {}
    if isinstance(inj, dict) and inj.get("enabled"):
        return "steering_injection"
    overlay = str(cfg.get("config_overlay_path") or "").replace("\\", "/").rsplit("/", 1)[-1]
    if overlay.startswith(EXPERIMENT_OVERLAY_PREFIX):
        return f"overlay:{overlay}"
    if str((cfg.get("track") or {}).get("ego_initial_speed_source") or "") == "launch_option":
        return EXPERIMENT_START_OVERRIDE
    if str((cfg.get("track") or {}).get("start_position_source") or "") == "launch_option":
        return EXPERIMENT_START_POSITION
    return None


# ── invariants ─────────────────────────────────────────────────────────────────────────────────────────────────
def check_clock(f: h5py.File) -> Dict[str, Any]:
    """Recorded clock span over unity_time span within 5 % — the 2026-10-05 synthetic +1/13 s counter ran 1.9–2.0×."""
    fid, title, ref = "clock_recorded_vs_unity", "Recorded clock agrees with vehicle/unity_time (span ratio)", "8d55428 (2026-10-05)"
    rec, ut = _arr(f, RECORDED_CLOCK), _arr(f, UNITY_TIME)
    if rec is None or ut is None or len(rec) < 2 or len(ut) < 2:
        return _skip(fid, title, [k for k, a in ((RECORDED_CLOCK, rec), (UNITY_TIME, ut)) if a is None], ref)
    n = min(len(rec), len(ut))
    span_u = float(ut[n - 1] - ut[0])
    if span_u <= 0:
        return _finding(fid, title, "FAIL", "unity_time span is not positive", value=span_u, fields=[UNITY_TIME], motivated_by=ref)
    ratio = float(rec[n - 1] - rec[0]) / span_u
    mono = bool(np.all(np.diff(rec[:n]) >= 0)) and bool(np.all(np.diff(ut[:n]) >= 0))
    sev = "PASS" if abs(ratio - 1.0) <= CLOCK_RATIO_TOL and mono else "FAIL"
    detail = f"recorded/unity span ratio {ratio:.3f}" + ("" if mono else "; a clock is non-monotonic")
    if sev == "FAIL" and abs(ratio - 1.0) > CLOCK_RATIO_TOL:
        detail += " — synthetic recorded clock; every rate on it is wrong by this factor (scorer substitutes unity_time)"
    return _finding(fid, title, sev, detail, value=ratio, threshold=f"|ratio-1| <= {CLOCK_RATIO_TOL}",
                    fields=[RECORDED_CLOCK, UNITY_TIME], motivated_by=ref)


def check_selected_camera_capture_clock(f: h5py.File) -> Dict[str, Any]:
    """Selected image identity and direct simulation capture epoch agree; no proxy-clock fallback."""
    from tools.camera_clock import FIELDS, selected_camera_clock
    fid, title, ref = "selected_camera_capture_clock", "Selected image has a matching direct capture clock", "capture epoch provenance (2026-12-06)"
    capture_fields = FIELDS[:-1]
    if not any(name in f for name in capture_fields):
        return _skip(fid, title, list(capture_fields), ref)
    clock = selected_camera_clock(f)
    if not clock['supported']:
        return _finding(fid, title, "FAIL", clock['reason'], fields=list(FIELDS), motivated_by=ref)
    n = clock['frames']
    if not n:
        return _finding(fid, title, "SKIP", "no selected image frames", fields=list(FIELDS), motivated_by=ref)
    claimed = np.asarray(f['camera/capture_clock_valid'][:]) == 1
    contradicted = claimed & ~clock['metadata_valid']
    reset = clock['metadata_valid'] & ~clock['monotonic_valid']
    unknown = n - clock['metadata_valid_frames']
    severity = 'FAIL' if contradicted.any() or reset.any() else ('WARN' if unknown else 'PASS')
    detail = (f"{clock['metadata_valid_frames']}/{n} image-bound epochs; "
              f"{int(contradicted.sum())} invalid claims; {int(reset.sum())} nonmonotonic; {unknown} unsupported. "
              "This verifies capture provenance, not sensor alignment or capture-to-command age.")
    return _finding(fid, title, severity, detail, value=clock['monotonic_valid_frames'] / n,
                    threshold='matching source/selected IDs and strictly increasing valid epochs',
                    fields=list(FIELDS), motivated_by=ref)


def check_direct_physics_clock(f: h5py.File) -> Dict[str, Any]:
    """Direct image/vehicle physics clocks agree with their independent identities and phase."""
    from tools.camera_clock import direct_physics_clock
    fid, title, ref = 'direct_physics_clock', 'Direct physics epoch provenance', 'perception physics alignment (2026-12-06)'
    fields = ['camera/physics_clock_json', 'vehicle/physics_clock_json']
    if not any(name in f for name in fields):
        return _skip(fid, title, fields, ref)
    details, failures, unknowns = [], 0, 0
    for stream in ('camera', 'vehicle'):
        clock = direct_physics_clock(f, stream)
        if not clock['supported']:
            failures += 1
            details.append(stream + ': ' + clock['reason'])
            continue
        raw = np.asarray(f[stream + '/physics_clock_json'][:])
        claimed = np.array([bool(value) for value in raw])
        invalid = claimed & ~clock['metadata_valid']
        backwards = clock['metadata_valid'] & ~clock['monotonic_valid']
        age = clock['simulation_timestamps'] - clock['timestamps']
        bad_phase = clock['pose_supported'] & (age > clock['fixed_delta_s'] + 1e-6)
        failures += int(invalid.sum() + backwards.sum() + bad_phase.sum())
        unknown = int((~clock['metadata_valid'] | ~clock['pose_supported']).sum())
        unknowns += unknown
        details.append(f"{stream}: {clock['metadata_valid_frames']}/{clock['frames']} identities; "
                       f"{int(invalid.sum())} invalid; {int(backwards.sum())} backwards; "
                       f"{int(bad_phase.sum())} stale physics phases; {unknown} unavailable poses")
    severity = 'FAIL' if failures else ('WARN' if unknowns else 'PASS')
    return _finding(fid, title, severity, '; '.join(details) + '. No historical clock reconstruction or control qualification.',
                    value=failures, threshold='image identity, monotonic direct clocks, supported pose age <= recorded step',
                    fields=fields, motivated_by=ref)


def check_command_application_clock(f: h5py.File) -> Dict[str, Any]:
    """Selected-image and actual command-application clocks agree across all writers."""
    from tools.command_clock import FIELDS, analyze_command_clock
    fid, title, ref = 'command_application_clock', 'Image-to-physics command provenance', 'command trace contract (2026-12-06)'
    if not any(field in f for field in FIELDS):
        return _skip(fid, title, list(FIELDS), ref)
    report = analyze_command_clock(f)
    summary = report['summary']
    failures = report['failures']
    severity = ('WARN' if report.get('reason') == 'missing_command_trace_values' else
                ('FAIL' if failures or not report['supported'] else ('PASS' if report.get('pass_metadata_gate') else 'WARN')))
    details = (f"{summary.get('verified_primary_commands', 0)} verified primary physics commands; "
               f"{summary.get('startup_commands', 0)} startup; {len(failures)} provenance errors. "
               "Queue supersession and end-censored commands retained; no host/simulation clock conversion. "
               "This checks provenance, not controller qualification.")
    startup = summary.get('startup_unapplied_physics_rows', 0)
    if startup:
        details += f' {startup} unavailable startup physics rows before first traced application; no healthy authority credit.'
        if severity == 'PASS': severity = 'WARN'
    if failures:
        details += ' First errors: ' + '; '.join(str(x.get('reason')) for x in failures[:3])
    return _finding(fid, title, severity, details, value=len(failures), threshold='complete causal source/stage identities, no event gaps',
                    fields=list(FIELDS), motivated_by=ref)


def check_camera_lane_feedback(f: h5py.File) -> Dict[str, Any]:
    """One source/epoch/budget convention shared by the CLI and PhilViz."""
    from tools.camera_lane_feedback import analyze_camera_lane_feedback
    report = analyze_camera_lane_feedback(f)
    fid, title, ref = 'camera_lane_feedback', 'Camera steering source and physical uncertainty budget', 'camera feedback contract (2026-12-06)'
    fields = ['control/lane_feedback_json', 'control/lane_reference_source', 'control/mpc_state_feedback_active']
    if not report['requested']:
        return _skip(fid, title, fields, ref)
    details = (f"{report.get('available_frames',0)} available camera frames; "
               f"{len(report.get('unavailable_frames',[]))} unavailable/priming; "
               f"moving availability {report.get('moving_available_pct')}%; {len(report['failures'])} source/clock/budget errors. "
               "Map localization/planning and simulated own sensors remain declared assistance.")
    if report['failures']:
        details += ' First: ' + '; '.join(str(e.get('reason')) for e in report['failures'][:3])
    return _finding(fid, title, report['status'], details, value=len(report['failures']),
                    threshold='0.10m position/heading;0.05m delivery;0.30m total; explicit source and independent epochs',
                    fields=fields, motivated_by=ref)


def check_route_intent(f: h5py.File) -> Dict[str, Any]:
    from tools.route_intent import analyze_route_intent
    report = analyze_route_intent(f)
    fid, title = 'route_intent', 'Route intent and declared coverage'
    evidence = ['control/route_intent_json', 'meta/runtime_config_json']
    if not report['requested'] and report['status'] == 'not_requested':
        return _skip(fid, title, evidence, 'O4 passive route contract')
    detail = f"States {report['states']}; {len(report['failures'])} contract errors; command authority {report.get("command_authority", False)}; physical completion graded separately."
    if report['failures']:
        detail += ' First: ' + str(report['failures'][0])
    return _finding(fid, title, report['status'], detail, value=len(report['failures']),
                    threshold='explicit mode/schema, known map identity and native coverage/assistance',
                    fields=evidence, motivated_by='O4 passive route contract')


def _sign_agreement(a: np.ndarray, b: np.ndarray, mask: np.ndarray, expect_opposite: bool = False):
    sa, sb = np.sign(a[mask]), np.sign(b[mask])
    if expect_opposite:
        sb = -sb
    return float(np.mean(sa == sb)) if mask.sum() else float("nan"), int(mask.sum())


def _sign_fracs(x: np.ndarray) -> Dict[str, float]:
    return {"neg": float(np.mean(x < 0)), "pos": float(np.mean(x > 0))}


def _unsigned_partner(a: np.ndarray, b: np.ndarray, names) -> Optional[str]:
    """Name the field that never changes sign while its partner carries both signs (>= 10 % each) — an UNSIGNED field.
    The 2026-10-17 Unity defect: ground_truth/path_curvature had zero sign variance across left and right arcs."""
    fa, fb = _sign_fracs(a), _sign_fracs(b)
    both_a = fa["neg"] >= 0.10 and fa["pos"] >= 0.10
    both_b = fb["neg"] >= 0.10 and fb["pos"] >= 0.10
    if both_b and min(fa["neg"], fa["pos"]) < ONE_SIGNED_FRAC:
        return names[0]
    if both_a and min(fb["neg"], fb["pos"]) < ONE_SIGNED_FRAC:
        return names[1]
    return None


def _sign_finding(fid, title, agree, n, fields, ref, extra="", unsigned: Optional[str] = None):
    if n < MIN_FRAMES:
        return _finding(fid, title, "SKIP", f"only {n} frames with both signals above threshold", value=n, fields=fields, motivated_by=ref)
    if unsigned is not None:
        sev, why = "FAIL", f"{unsigned} never changes sign while its partner carries both: UNSIGNED field (|value| recorded as signed)"
    elif agree >= SIGN_AGREE_PASS:
        sev, why = "PASS", "same convention"
    elif agree <= SIGN_AGREE_FAIL:
        sev, why = "FAIL", "INVERTED convention — one writer carries the opposite sign"
    else:
        sev, why = "WARN", "mixed — a writer flips per arc direction or the fields are not one quantity"
    return _finding(fid, title, sev, f"sign agreement {agree:.3f} over {n} frames: {why}{extra}", value=agree,
                    threshold=f">= {SIGN_AGREE_PASS} PASS, <= {SIGN_AGREE_FAIL} FAIL, unsigned partner FAIL", fields=fields, motivated_by=ref)


def check_curvature_sign_pair(f: h5py.File) -> Dict[str, Any]:
    """GT map curvature and the planner's reference-point curvature share the +left convention."""
    fid, title, ref = "curvature_sign_gt_vs_reference", "GT path curvature and reference_point_curvature share one sign convention", "9d482b1 + 6b858ef (2026-10-17)"
    k_gt, k_ref = _arr(f, GT_CURVATURE), _arr(f, REF_CURVATURE)
    if k_gt is None or k_ref is None:
        return _skip(fid, title, [k for k, a in ((GT_CURVATURE, k_gt), (REF_CURVATURE, k_ref)) if a is None], ref)
    n = min(len(k_gt), len(k_ref)); k_gt, k_ref = k_gt[:n], k_ref[:n]
    mask = np.isfinite(k_gt) & np.isfinite(k_ref) & (np.abs(k_gt) > CURVATURE_MIN_ABS) & (np.abs(k_ref) > CURVATURE_MIN_ABS / 2)
    agree, cnt = _sign_agreement(k_gt, k_ref, mask)
    unsigned = _unsigned_partner(k_gt[mask], k_ref[mask], (GT_CURVATURE, REF_CURVATURE)) if cnt else None
    extra = ""
    if cnt:
        fg, fr = _sign_fracs(k_gt[mask]), _sign_fracs(k_ref[mask])
        extra = f"; frac<0 gt {fg['neg']:.2f} / ref {fr['neg']:.2f}"
        if unsigned is None and min(fg["neg"], fg["pos"]) < ONE_SIGNED_FRAC and min(fr["neg"], fr["pos"]) < ONE_SIGNED_FRAC:
            extra += " (both one-signed on this run — a shared UNSIGNED convention is invisible here; see curvature_sign_vs_steering)"
    return _sign_finding(fid, title, agree, cnt, [GT_CURVATURE, REF_CURVATURE], ref, extra, unsigned=unsigned)


def check_curvature_vs_steering(f: h5py.File) -> Dict[str, Any]:
    """+left curvature must draw a negative (left) normalized steering command on the arc."""
    fid, title, ref = "curvature_sign_vs_steering", "Steering command points into the GT arc (κ +left ↔ steering negative)", "9d482b1 (2026-10-17); Lateral Sign Contract"
    k, st = _arr(f, GT_CURVATURE), _arr(f, STEERING_CMD)
    if k is None or st is None:
        return _skip(fid, title, [x for x, a in ((GT_CURVATURE, k), (STEERING_CMD, st)) if a is None], ref)
    n = min(len(k), len(st)); k, st = k[:n], st[:n]
    mask = np.isfinite(k) & np.isfinite(st) & (np.abs(k) > CURVATURE_MIN_ABS) & (np.abs(st) > STEER_MIN_ABS)
    agree, cnt = _sign_agreement(k, st, mask, expect_opposite=True)
    unsigned = _unsigned_partner(k[mask], st[mask], (GT_CURVATURE, STEERING_CMD)) if cnt else None
    extra = ""
    if cnt:
        fk, fs = _sign_fracs(k[mask]), _sign_fracs(st[mask])
        extra = f"; frac<0 κ {fk['neg']:.2f} / steering {fs['neg']:.2f}"
    return _sign_finding(fid, title, agree, cnt, [GT_CURVATURE, STEERING_CMD], ref, extra, unsigned=unsigned)


def check_at_car_pair(f: h5py.File) -> Dict[str, Any]:
    """lane_center_x_at_car (+right of car) and the road-frame cross-track (+right of centre) are the same quantity with
    opposite sign: corr must be <= -0.9. Stanley read one with the other's sign (7dc39b7).

    A correlation of -0.9 needs the cross-track to be about twice the pair's own disagreement. Where the car holds the lane to a few mm (the hill ACC
    scenarios: 0.1-4 mm std against a 0.1-6 mm disagreement) a weak NEGATIVE correlation with a + b inside PAIR_VALUE_AGREE_M is not measurable — SKIP,
    not "the fields diverged" (57 of the 58 WARNs since 2026-10-18; the 58th, a kicked spawn, disagrees by 474 mm).

    A POSITIVE correlation claims a = +b, and that claim is checked against its own model: by the same factor of two the cross-track must be twice the
    SAME-sign residual |a - b|. A car that stands for most of a run is one sample repeated — with the moving frames at (0, 0), any standing offset gives
    |corr| near 1 with an arbitrary sign (hill G2 held at a stop, 2026-11-29: corr +0.93 / +0.83 on a 0.07 mm cross-track, the pair agreeing to 0.4 mm
    as declared and |a - b| 2-4 times the signal). Where neither convention explains the pair and it agrees as declared inside PAIR_VALUE_AGREE_M, the
    sign is not measurable. A flipped writer leaves |a - b| at the pair's noise and still FAILs."""
    fid, title, ref = "at_car_pair_convention", "At-car lane-centre x and road-frame cross-track are anti-correlated (declared opposite sign)", "7dc39b7 (2026-10-16)"
    a, b = _arr(f, AT_CAR_LANE_CENTER_X), _arr(f, AT_CAR_CROSS_TRACK)
    if a is None or b is None:
        return _skip(fid, title, [k for k, x in ((AT_CAR_LANE_CENTER_X, a), (AT_CAR_CROSS_TRACK, b)) if x is None], ref)
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < MIN_FRAMES or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return _finding(fid, title, "SKIP", f"{int(m.sum())} finite frames or a constant field", fields=[AT_CAR_LANE_CENTER_X, AT_CAR_CROSS_TRACK], motivated_by=ref)
    corr = float(np.corrcoef(a[m], b[m])[0, 1])
    disagree_m = float(np.percentile(np.abs(a[m] + b[m]), 95))
    same_sign_residual_m, cross_track_m = float(np.percentile(np.abs(a[m] - b[m]), 95)), float(np.percentile(np.abs(b[m]), 95))
    if corr <= -PAIR_CORR_MAG:
        sev, why = "PASS", "opposite conventions as declared"
    elif corr > 0 and disagree_m <= PAIR_VALUE_AGREE_M and cross_track_m < PAIR_SIGNAL_TO_RESIDUAL * min(disagree_m, same_sign_residual_m):
        sev, why = "SKIP", (f"NOT MEASURABLE — neither convention explains the pair: the cross-track is {cross_track_m * 1000:.2f} mm (p95) against "
                            f"{same_sign_residual_m * 1000:.2f} mm of same-sign residual (p95 |a - b|) and {disagree_m * 1000:.2f} mm as declared (p95 |a + b|)")
    elif corr >= PAIR_CORR_MAG:
        sev, why = "FAIL", "SAME sign — a writer changed convention; any consumer converting between them now flips the error"
    elif corr < 0 and disagree_m <= PAIR_VALUE_AGREE_M:
        sev, why = "SKIP", (f"NOT MEASURABLE — the pair agrees in value to {disagree_m * 1000:.1f} mm (p95 |a + b|) and the cross-track is only "
                            f"{float(np.std(b[m])) * 1000:.1f} mm std, too small for the correlation to resolve")
    else:
        sev, why = "WARN", "weakly related — the fields no longer measure one quantity (lane selection or frame changed?)"
    return _finding(fid, title, sev, f"corr {corr:+.4f}: {why}", value=corr, threshold=f"<= -{PAIR_CORR_MAG}",
                    fields=[AT_CAR_LANE_CENTER_X, AT_CAR_CROSS_TRACK], motivated_by=ref)


def _declared_max_steer_deg(v: np.ndarray) -> np.ndarray:
    # CarController.cs: maxSteerAtSpeed = Lerp(30, 16, v / 12) — fallback for recordings before 2026-10-17.
    t = np.clip(v / 12.0, 0.0, 1.0)
    return 30.0 + (16.0 - 30.0) * t


def check_steer_gain_by_speed(f: h5py.File) -> Dict[str, Any]:
    """|actual wheel angle| / |commanded angle| per speed bin: within a plausible band, same sign in every bin, and
    the bins agree — PER STEERING LAW. Since 2026-10-16 tight curves (map κ ≥ 0.015) run Stanley (gain ≈ 0.95–1.0 through
    the radians_speed_map interface) and the rest LMPC (≈ 0.57–0.78); on mixed_radius the 6–8 m/s bin is Stanley and the
    10–12 bin LMPC, so a cross-law spread is the design, not a normalisation defect (the 11-03 run sat at 1.49, the 11-05
    run at 1.71). Bins are grouped by `control/stanley_active` when it is recorded. The stack once normalised by a fixed
    30° while Unity's limit fell to 16° at 12 m/s (898606a) — that defect shows as a spread WITHIN one law."""
    fid, title, ref = "steer_gain_by_speed", "Actual/commanded steer ratio is one gain across speed bins (per steering law)", "898606a (2026-10-17); 7dc39b7 radians (2026-10-16); T-LINT-STEER-GAIN-BY-CONTROLLER (2026-11-05); T-LINT-INJECTION-ARM (2026-11-09)"
    arm = experiment_arm(f)
    if arm and arm not in (EXPERIMENT_START_OVERRIDE, EXPERIMENT_START_POSITION):      # a start override adds no steering excitation
        return _finding(fid, title, "SKIP", f"experiment recording ({arm}): the steering excitation is added AFTER the recorded command, "
                        "so the actual/commanded ratio is diluted by construction — not a plant or normalisation number; not a track sample",
                        value={"experiment_arm": arm}, fields=[SNAPSHOT], motivated_by=ref)
    act, inp, v = _arr(f, STEER_ACTUAL_DEG), _arr(f, STEER_INPUT), _arr(f, SPEED)
    if act is None or inp is None or v is None:
        return _skip(fid, title, [k for k, a in ((STEER_ACTUAL_DEG, act), (STEER_INPUT, inp), (SPEED, v)) if a is None], ref)
    n = min(len(act), len(inp), len(v)); act, inp, v = act[:n], inp[:n], v[:n]
    mx = _arr(f, MAX_STEER_DEG_AT_SPEED)
    source = "recorded_map"
    if mx is None or not np.isfinite(mx[:n]).any():
        mx, source = _declared_max_steer_deg(v), "declared_lerp_fallback"
    else:
        mx = mx[:n]
        mx = np.where(np.isfinite(mx), mx, _declared_max_steer_deg(v))
    cmd_deg = inp * mx
    base = np.isfinite(act) & np.isfinite(cmd_deg) & (np.abs(cmd_deg) > STEER_CMD_MIN_DEG)
    stanley = _arr(f, STANLEY_ACTIVE)
    laws: List[Tuple[str, np.ndarray]] = [("all", np.ones(n, dtype=bool))]
    if stanley is not None and np.isfinite(stanley[:n]).any():
        st = np.nan_to_num(stanley[:n]) > 0.5
        laws = [("lmpc_pp", ~st), ("stanley", st)]
    bins: List[Dict[str, Any]] = []
    for law, lm in laws:
        for lo in range(0, 20, 2):
            b = base & lm & (v >= lo) & (v < lo + 2)
            if b.sum() >= STEER_BIN_MIN_FRAMES:
                # least-squares gain through the origin (weights large commands; actuator lag averages out over a bin)
                slope = float(np.sum(act[b] * cmd_deg[b]) / np.sum(cmd_deg[b] ** 2))
                bins.append({"law": law, "speed_mps": [lo, lo + 2], "n": int(b.sum()), "gain": slope,
                             "ratio_median": float(np.median(act[b] / cmd_deg[b])),
                             "frac_opposite_sign": float(np.mean(np.sign(act[b]) == -np.sign(cmd_deg[b])))})
    if not bins:
        return _finding(fid, title, "SKIP", f"no speed bin with >= {STEER_BIN_MIN_FRAMES} frames above {STEER_CMD_MIN_DEG} deg", fields=[STEER_ACTUAL_DEG, STEER_INPUT, SPEED], motivated_by=ref)
    mags = np.array([abs(b["gain"]) for b in bins])
    signs = np.array([np.sign(b["gain"]) for b in bins])
    problems = []
    if not (signs == signs[0]).all():
        problems.append("sign of the ratio differs between speed bins")
    if (mags < STEER_GAIN_RANGE[0]).any() or (mags > STEER_GAIN_RANGE[1]).any():
        problems.append(f"|gain| outside {STEER_GAIN_RANGE} in some bin (units/normalisation defect)")
    spread = 1.0
    for law in dict.fromkeys(b["law"] for b in bins):
        lm = np.array([abs(b["gain"]) for b in bins if b["law"] == law])
        if len(lm) >= 2:
            spread = max(spread, float(lm.max() / max(lm.min(), 1e-9)))
    if spread > STEER_GAIN_BIN_SPREAD:
        problems.append(f"bin spread {spread:.2f} > {STEER_GAIN_BIN_SPREAD} within one steering law: the command is normalised by a speed-INdependent max")
    sev = "PASS" if not problems else "FAIL"
    summary = ", ".join(f"{(b['law'] + ' ') if b['law'] != 'all' else ''}{b['speed_mps'][0]}-{b['speed_mps'][1]} m/s gain {b['gain']:+.2f} (n={b['n']})" for b in bins)
    return _finding(fid, title, sev, f"[{source}] " + summary + ("" if not problems else "; " + "; ".join(problems)),
                    value={"bins": bins, "spread": spread, "map_source": source},
                    threshold=f"|gain| in {STEER_GAIN_RANGE}, bin spread <= {STEER_GAIN_BIN_SPREAD}, one sign",
                    fields=[STEER_ACTUAL_DEG, STEER_INPUT, SPEED, MAX_STEER_DEG_AT_SPEED, STANLEY_ACTIVE], motivated_by=ref)


def check_brake_gain_by_speed(f: h5py.File) -> Dict[str, Any]:
    """Small brake inputs deliver a proportional deceleration (contract −5·b), not the friction limit. Unity's
    WheelCollider brake locked the wheels at any input below ~9 m/s — brake 0.005 → −3.8 m/s² one frame later — while the
    controller and the harness assumed a proportional actuator (T-ACC-BRAKE-ACTUATOR-SATURATION, 2026-11-04). WARN, not
    FAIL: the recording's conventions are intact, the PLANT is; every slow-following comfort number inherits it."""
    fid, title, ref = "brake_gain_by_speed", "Brake input is a proportional deceleration request (no step response below 9 m/s)", "T-ACC-BRAKE-ACTUATOR-SATURATION (2026-11-04)"
    try:
        from tools.actuator_map import brake_input_arrays, brake_response
    except ImportError:  # pragma: no cover - import layout
        from actuator_map import brake_input_arrays, brake_response  # type: ignore
    v = _arr(f, SPEED)
    t = _arr(f, UNITY_TIME) if UNITY_TIME in f else _arr(f, RECORDED_CLOCK)
    b, source = brake_input_arrays(f)
    if v is None or t is None or b is None:
        return _skip(fid, title, [k for k, a in ((SPEED, v), (UNITY_TIME, t), (BRAKE_TORQUE + "|" + BRAKE_CMD, b)) if a is None], ref)
    th = _arr(f, THROTTLE_CMD)
    ap = _arr(f, BRAKE_APPLIED)
    resp = brake_response(v, t, b, th, ap)
    small = resp["small_request"]
    fields = [SPEED, UNITY_TIME, source.split("/5000")[0], THROTTLE_CMD] + ([BRAKE_APPLIED] if ap is not None else [])
    value = {"small_request": small, "coast": resp["coast"], "onset": resp["onset"], "bins": resp["bins"],
             "applied": resp["applied"], "brake_source": source}
    thr = f"p50 decel at brake <= {small['brake_max']} and {small['speed_range_mps'][0]:g}-{small['speed_range_mps'][1]:g} m/s > -2.0 m/s² (contract -5·b)"
    if small["n"] < 20:
        return _finding(fid, title, "SKIP", f"[{source}] {resp['summary']}", value=value, threshold=thr, fields=fields, motivated_by=ref)
    if resp["step_response"]:
        return _finding(fid, title, "WARN", f"[{source}] {resp['summary']} — actuator step response: fix the PLANT "
                        f"(CarController.brakeAsDecelRequest), not the controller; slow-following jerk/comfort numbers from this recording are the plant's",
                        value=value, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "PASS", f"[{source}] {resp['summary']}", value=value, threshold=thr, fields=fields, motivated_by=ref)


def check_accel_tracking_measurement(f: h5py.File) -> Dict[str, Any]:
    """The accel-tracking inner loop compares reference_accel against the TRUE acceleration. From 2026-02-10 to 2026-11-04 it
    compared against this frame's 0.3-EMA speed minus LAST frame's 0.8-EMA speed — ≈ 4.6× the true acceleration — and pushed
    back against its own braking (delivered ≈ 45 % of any reference; hill_g2 lost its TTC margin once the brake plant was
    proportional). WARN, not FAIL: the recording's conventions are intact, the controller's estimate is what is wrong."""
    fid, title, ref = "accel_tracking_measurement", "Accel-tracking inner loop measures the true acceleration (ratio ≈ 1)", "T-ACC-G2-APPROACH-AUTHORITY-UNMASKED (2026-11-04)"
    try:
        from tools.longitudinal_delivery import measurement_ratio
    except ImportError:  # pragma: no cover - import layout
        from longitudinal_delivery import measurement_ratio  # type: ignore
    pm = _arr(f, PID_MEASURED)
    v = _arr(f, SPEED)
    t = _arr(f, UNITY_TIME) if UNITY_TIME in f else _arr(f, RECORDED_CLOCK)
    if pm is None or v is None or t is None:
        return _skip(fid, title, [k for k, a in ((PID_MEASURED, pm), (SPEED, v), (UNITY_TIME, t)) if a is None], ref)
    res = measurement_ratio(pm, v, t)
    lo, hi = res["ratio_ok"]
    thr = f"p50(PID-measured / true accel) within {lo}–{hi} over |a| > 1.0 m/s² (n >= 20)"
    fields = [PID_MEASURED, SPEED, UNITY_TIME]
    if res["verdict"] in ("absent", "not_exercised"):
        return _finding(fid, title, "SKIP", res["summary"], value=res, threshold=thr, fields=fields, motivated_by=ref)
    if res["verdict"] == "mismatch":
        return _finding(fid, title, "WARN", res["summary"] + " — the inner loop reads a mis-scaled acceleration: fix the controller's "
                        "estimate (control.longitudinal.accel_tracking_measured_accel_source), never the gains; approach/TTC numbers from this recording are the loop's",
                        value=res, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "PASS", res["summary"], value=res, threshold=thr, fields=fields, motivated_by=ref)


REF_VELOCITY = "trajectory/reference_point_velocity"
PERCEPTION_CONF = "perception/confidence"


def check_reference_velocity_vs_target(f: h5py.File) -> Dict[str, Any]:
    """The speed loop's reference velocity equals target_speed_final on planner-owned frames (T-LONG-REFERENCE-VELOCITY-CONFIDENCE-DERATE,
    2026-11-15). The trajectory layer derated the reference by perception confidence (× 0.5…1.0 below 0.4) outside the owner chain —
    speed_owner_binding read target_limit while L3b's lane 0 ran 1.3 m/s short. WARN when the reference sits > 0.3 m/s under the target on
    > 5 % of those frames, naming the share the confidence derate explains."""
    fid, title, ref = "reference_velocity_vs_target", "Speed-loop reference velocity = target_speed_final (no owner outside the chain)", "T-LONG-REFERENCE-VELOCITY-CONFIDENCE-DERATE (2026-11-15)"
    v_ref, tgt, t = _arr(f, REF_VELOCITY), _arr(f, TARGET_FINAL), _arr(f, UNITY_TIME)
    if v_ref is None or tgt is None or t is None:
        return _skip(fid, title, [k for k, a in ((REF_VELOCITY, v_ref), (TARGET_FINAL, tgt), (UNITY_TIME, t)) if a is None], ref)
    n = min(len(v_ref), len(tgt), len(t)); v_ref, tgt, t = v_ref[:n], tgt[:n], t[:n] - t[0]
    acc = _arr(f, ACC_ACTIVE)
    acc = (acc[:n] > 0.5) if acc is not None and len(acc) >= n else np.zeros(n, bool)
    m = (t > 10.0) & ~acc & (tgt > 3.0) & np.isfinite(v_ref) & np.isfinite(tgt)
    fields = [REF_VELOCITY, TARGET_FINAL, PERCEPTION_CONF]
    thr = "reference velocity > 0.3 m/s under target_speed_final on ≤ 5 % of planner-owned frames (t > 10 s, ACC inactive)"
    if m.sum() < 40:
        return _finding(fid, title, "SKIP", f"{int(m.sum())} planner-owned frames", threshold=thr, fields=fields, motivated_by=ref)
    short = (tgt - v_ref)[m] > 0.3
    frac = float(np.mean(short))
    value = {"frames": int(m.sum()), "short_frac": round(frac, 3), "median_short_mps": round(float(np.median((tgt - v_ref)[m][short])) if short.any() else 0.0, 2)}
    conf = _arr(f, PERCEPTION_CONF)
    if conf is not None and len(conf) >= n:
        c = np.clip(conf[:n].astype(float), 0.0, 1.0)
        derate = np.where(c < 0.4, 0.5 + 0.5 * c / 0.4, 1.0)
        explained = (derate < 0.98)[m] & short
        value["confidence_derate_share"] = round(float(explained.sum() / max(1, short.sum())), 3)
    if frac <= 0.05:
        return _finding(fid, title, "PASS", f"reference = target on {100 * (1 - frac):.1f} % of {int(m.sum())} planner-owned frames", value=value, threshold=thr,
                        fields=fields, motivated_by=ref)
    why = (f"; {100 * value['confidence_derate_share']:.0f} % of them under the perception-confidence derate (confidence < 0.4) — "
           "trajectory.perception_confidence_speed_scaling") if value.get("confidence_derate_share") else ""
    return _finding(fid, title, "WARN", f"reference {value['median_short_mps']:.2f} m/s (median) under target_speed_final on {100 * frac:.1f} % of planner-owned frames"
                    + why + " — an owner outside the chain; speed_hold_authority's shortfall on these frames is the reference's, not the loop's",
                    value=value, threshold=thr, fields=fields, motivated_by=ref)


STALE_DATA = "perception/using_stale_data"
TARGET_RAW = "control/target_speed_raw"                             # the configured target before any limiter
GOVERNOR_TRACK_TARGET = "trajectory/diag_speed_horizon_guardrail_target_speed_after_mps"   # the governor's target before the planner
LANE_REFERENCE_SOURCE = "control/lane_reference_source"


def check_stale_speed_hold_binding(f: h5py.File) -> Dict[str, Any]:
    """The stale-perception speed hold does not own the speed target while the car steers on the lane model (T-LC-STALE-HOLD-DURING-CHANGE,
    2026-11-29). After `stale_speed_hold_frames` stale frames the governor's track limit is min(target, MEASURED speed): a target that follows
    the car, outside the owner chain (speed_owner_binding reads target_limit or planner). In the corridor's passing lane every two-line frame
    is stale and one run coasted from 11 to 4.8 m/s on a climb. WARN when the governor's target sits ON the car's speed, > 0.3 m/s under the
    configured target, on > 5 % of planner-owned frames steered on the lane model."""
    fid, title, ref = "stale_speed_hold_binding", "Stale-perception speed hold does not own the target on the lane model", "T-LC-STALE-HOLD-DURING-CHANGE (2026-11-29)"
    stale, raw, gov, v, t = _arr(f, STALE_DATA), _arr(f, TARGET_RAW), _arr(f, GOVERNOR_TRACK_TARGET), _arr(f, SPEED), _arr(f, UNITY_TIME)
    absent = [k for k, a in ((STALE_DATA, stale), (TARGET_RAW, raw), (GOVERNOR_TRACK_TARGET, gov), (SPEED, v), (UNITY_TIME, t)) if a is None]
    if absent:
        return _skip(fid, title, absent, ref)
    n = min(len(stale), len(raw), len(gov), len(v), len(t)); stale, raw, gov, v, t = stale[:n] > 0.5, raw[:n], gov[:n], v[:n], t[:n] - t[0]
    cfg_t = (read_snapshot(f) or {}).get("trajectory", {}) or {}
    cfg_g = cfg_t.get("speed_governor", {}) or {}
    frames, mode = int(cfg_g.get("stale_speed_hold_frames", 3) or 3), str(cfg_g.get("stale_speed_hold_mode", "always") or "always")
    run, c = np.zeros(n, int), 0
    for i in range(n):
        c = c + 1 if stale[i] else 0; run[i] = c
    acc = _arr(f, ACC_ACTIVE)
    acc = (acc[:n] > 0.5) if acc is not None and len(acc) >= n else np.zeros(n, bool)
    m = (t > 10.0) & ~acc & (raw > 3.0) & np.isfinite(gov) & np.isfinite(v)
    fields = [STALE_DATA, GOVERNOR_TRACK_TARGET, TARGET_RAW, SPEED, LANE_REFERENCE_SOURCE]
    thr = "governor target on the car's speed (± 0.02 m/s) and > 0.3 m/s under the configured target on ≤ 5 % of planner-owned frames (t > 10 s, ACC inactive)"
    if m.sum() < 40:
        return _finding(fid, title, "SKIP", f"{int(m.sum())} planner-owned frames", threshold=thr, fields=fields, motivated_by=ref)
    held = (run >= frames) & (np.abs(gov - v) <= 0.02) & (raw - gov > 0.3)
    cfg_on_model = str(cfg_t.get("lane_reference_source", "unity_selected")) == "lane_model"
    on_model = np.full(n, cfg_on_model)
    if LANE_REFERENCE_SOURCE in f and len(f[LANE_REFERENCE_SOURCE]) >= n:
        src = [s.decode() if isinstance(s, bytes) else str(s) for s in f[LANE_REFERENCE_SOURCE][:n]]
        # the field is 16 characters wide: `lane_change_profile` is recorded as `lane_change_prof`
        on_model = np.array([s.startswith("lane_") if s else cfg_on_model for s in src])
    bound = held & m
    frac = float(bound.sum() / m.sum())
    frac_model = float((bound & on_model).sum() / m.sum())
    value = {"frames": int(m.sum()), "stale_run_share": round(float((run >= frames)[m].mean()), 3), "hold_binding_share": round(frac, 3),
             "hold_binding_on_lane_model_share": round(frac_model, 3), "worst_target_loss_mps": round(float((raw - gov)[bound].max()) if bound.any() else 0.0, 2),
             "stale_speed_hold_mode": mode}
    if frac_model <= 0.05:
        note = f"; {100 * frac:.1f} % with a perception reference (the hold is the blind-speed guard there)" if frac > 0.05 else ""
        return _finding(fid, title, "PASS", f"the hold sets the target on {100 * frac_model:.1f} % of {int(m.sum())} planner-owned lane-model frames" + note,
                        value=value, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "WARN", f"the stale-perception hold set the speed target to the car's own speed on {100 * frac_model:.1f} % of planner-owned frames "
                    f"(worst {value['worst_target_loss_mps']:.2f} m/s under the configured target) while the car steered on the lane model — an owner outside the "
                    "chain (trajectory.speed_governor.stale_speed_hold_mode); a speed loss on these frames is the hold's, not the loop's or the plant's",
                    value=value, threshold=thr, fields=fields, motivated_by=ref)


TA_REACTION, TA_SPEED, TA_DESIRED, TA_ACCEL, TA_GAP, TA_KIND = ("vehicle/traffic_actor_reaction", "vehicle/traffic_actor_speed_mps",
    "vehicle/traffic_actor_desired_speed_mps", "vehicle/traffic_actor_idm_accel_mps2", "vehicle/traffic_actor_leader_gap_m", "vehicle/traffic_actor_leader_kind")
ACTOR_IDM_COMFORTABLE_DECEL_MPS2 = 3.0   # = TrackConfig.cs idmComfortableDecelMps2 = acc.idm_comfortable_decel_mps2 (pinned by tests/test_traffic_reactive_actors.py)


def check_traffic_actor_reaction(f: h5py.File) -> Dict[str, Any]:
    """Traffic actors move as their reaction says (T-TRAFFIC-REACTIVE-ACTORS, 2026-11-15). Scripted: speed == desired speed on every frame (the
    profile IS the speed — every ACC lead). IDM: never above the desired speed on free road (+0.1 m/s), accel within the IDM clamp [−4b, a];
    WARN when a reactive actor braked harder than b — ATTRIBUTED by its leader (2026-11-16, L3d): behind the EGO, the ego forced a hard brake on a road
    user (MOBIL's safety premise is ≤ b); behind another ACTOR, the scenario spawned it below its IDM equilibrium or a chain reaction reached it (the
    gate's before/after-commit split says which). WARN too when an actor-behind-actor gap reaches 0: Unity raises no actor-to-actor contact event."""
    fid, title, ref = "traffic_actor_reaction", "Traffic actors move as their reaction says (scripted = profile; IDM within its envelope)", "T-TRAFFIC-REACTIVE-ACTORS (2026-11-15)"
    if TA_REACTION not in f or TA_SPEED not in f or TA_DESIRED not in f:
        return _skip(fid, title, [k for k in (TA_REACTION, TA_SPEED, TA_DESIRED) if k not in f], ref)
    r, v, v0 = f[TA_REACTION][:], f[TA_SPEED][:], f[TA_DESIRED][:]
    acc = f[TA_ACCEL][:] if TA_ACCEL in f else np.zeros_like(v); kind = f[TA_KIND][:] if TA_KIND in f else np.zeros_like(v)
    gap = f[TA_GAP][:] if TA_GAP in f else np.full_like(v, -1.0)
    fields = [TA_REACTION, TA_SPEED, TA_DESIRED, TA_ACCEL, TA_KIND, TA_GAP]
    present = (v >= 0.0) & (r >= 0.0)
    if not present.any():
        return _finding(fid, title, "SKIP", "no traffic actors recorded", fields=fields, motivated_by=ref)
    b = ACTOR_IDM_COMFORTABLE_DECEL_MPS2
    problems, value = [], {}
    scripted = present & (r < 0.5)
    if scripted.any():
        dev = float(np.max(np.abs(v[scripted] - v0[scripted])))
        value["scripted_max_speed_dev_mps"] = round(dev, 4)
        if dev > 1e-3:
            problems.append(f"a scripted actor's speed left its profile by {dev:.3f} m/s")
    idm = present & (r >= 0.5)
    sev = "PASS"; warns = []
    if idm.any():
        free = idm & (kind < 0.5)
        over = float(np.max(v[free] - v0[free])) if free.any() else 0.0
        amin = float(np.min(acc[idm])); value.update({"idm_frames": int(idm.sum()), "idm_min_accel_mps2": round(amin, 3), "idm_free_over_v0_mps": round(over, 3),
                                                      "idm_ego_led_frames": int((idm & (kind > 1.5)).sum())})
        allowed=np.full(v.shape,0.1)
        response_field="vehicle/traffic_driver_response_observation_json"
        if response_field in f and any(f[response_field].asstr()[:]):
            from driver_response_contract import parse_observation,free_road_response_excess_bound
            try:
                for i,raw in enumerate(f[response_field].asstr()[:]):
                    p=parse_observation(raw,expected_frame=int(f["vehicle/unity_frame_count"][i]),
                        actor_count=int(f["vehicle/traffic_actor_count"][i]))
                    for a in p["actors"]:
                        allowed[i,a["actorId"]]=free_road_response_excess_bound(a)
                value["bounded_response_free_excess_allowance_max_mps"]=float(allowed.max())
            except (ValueError,TypeError,KeyError,IndexError) as e:
                problems.append("invalid bounded response observation: "+str(e))
        excess=(v-v0)-allowed
        if np.any(excess[free]>0):
            problems.append(f"a reactive actor exceeded its free-road preference bound by {float(excess[free].max()):.3f} m/s")
        if amin < -4.0 * b - 1e-3:
            problems.append(f"a reactive actor's accel {amin:.2f} is outside the IDM clamp −4b")
        elif amin < -b:
            sev = "WARN"
            hard = idm & (acc < -b)
            ego_led, actor_led = hard & (kind > 1.5), hard & (kind > 0.5) & (kind < 1.5)
            if ego_led.any():
                value["idm_min_accel_ego_led_mps2"] = round(float(np.min(acc[ego_led])), 3)
                warns.append(f"a reactive actor braked at {value['idm_min_accel_ego_led_mps2']:.2f} m/s² (< −b {b}) behind the EGO — the ego forced a hard brake on a road user")
            if actor_led.any():
                value["idm_min_accel_actor_led_mps2"] = round(float(np.min(acc[actor_led])), 3)
                warns.append(f"a reactive actor braked at {value['idm_min_accel_actor_led_mps2']:.2f} m/s² (< −b {b}) behind another ACTOR — spawned below its IDM "
                             "equilibrium, or a chain reaction (lane_change_scenario_gate's before/after-commit split says which)")
            if not warns:
                warns.append(f"a reactive actor braked at {amin:.2f} m/s² (< −b {b}) with no leader — its desired speed dropped under it")
        led = idm & (kind > 0.5) & (kind < 1.5) & (gap >= 0.0)
        if led.any():
            value["idm_actor_led_frames"] = int(led.sum()); value["idm_min_actor_led_gap_m"] = round(float(np.min(gap[led])), 2)
            if value["idm_min_actor_led_gap_m"] <= 1e-3:
                sev = "WARN"
                warns.append("two traffic actors TOUCHED (actor-behind-actor bumper gap 0; Unity raises no actor-to-actor contact event)")
    thr = "scripted |v − v0| ≤ 0.001; IDM free-road v ≤ v0 + 0.1 (bounded-response actors add the declared-rate IDM comparison bound), accel ≥ −4b; WARN on accel < −b (3.0, attributed by leader) or an actor-behind-actor gap of 0"
    if problems:
        return _finding(fid, title, "FAIL", "; ".join(problems) + " — fix the WRITER (TrackWaypointFollower / AVBridge.UpdateReactiveTrafficLeaders)",
                        value=value, threshold=thr, fields=fields, motivated_by=ref)
    if sev == "WARN":
        return _finding(fid, title, "WARN", "; ".join(warns), value=value, threshold=thr, fields=fields, motivated_by=ref)
    detail = (f"{int(scripted.any())} scripted / {int(idm.any())} reactive actor class(es); "
              + (f"reactive min accel {value['idm_min_accel_mps2']:.2f}, ego-led frames {value['idm_ego_led_frames']}" if idm.any() else "scripted actors follow their profile exactly"))
    return _finding(fid, title, "PASS", detail, value=value, threshold=thr, fields=fields, motivated_by=ref)


def check_speed_hold_authority(f: h5py.File) -> Dict[str, Any]:
    """On planner-owned STEADY frames the car holds target_speed_final. Until 2026-11-07 the speed planner never re-closed on the
    car and the controller's speed-error bias (0.12 × 0.35 = 0.042 m/s² per m/s) sat under the 0.05 m/s² command deadband, so the
    stack parked s_loop's R40 arcs 0.1 m/s under the 5.60 profile (= 0.70 × the limit, the SpeedCompliance threshold) and
    hairpin's R13 0.7 m/s under, with the command inside the deadband on most of those frames. WARN, not FAIL: the
    recording's conventions are intact; the controller's outer loop has no authority (T-LONG-ARC-SPEED-SHORTFALL)."""
    fid, title, ref = "speed_hold_authority", "Outer speed loop holds the planner's target on steady frames", "T-LONG-ARC-SPEED-SHORTFALL (2026-11-07)"
    try:
        from tools.longitudinal_delivery import speed_hold_authority
    except ImportError:  # pragma: no cover - import layout
        from longitudinal_delivery import speed_hold_authority  # type: ignore
    v = _arr(f, SPEED); tgt = _arr(f, TARGET_FINAL); cmd = _arr(f, ACCEL_CMD_RAW)
    own = f[SPEED_OWNER][:] if SPEED_OWNER in f else None
    if v is None or tgt is None or cmd is None or own is None:
        return _skip(fid, title, [k for k, a in ((SPEED, v), (TARGET_FINAL, tgt), (ACCEL_CMD_RAW, cmd), (SPEED_OWNER, own)) if a is None], ref)
    res = speed_hold_authority(v, tgt, own, cmd, curvature=_arr(f, CURVATURE_MAP_ABS), reference_accel=_arr(f, REFERENCE_ACCEL),
                               acc_active=_arr(f, ACC_ACTIVE), speed_limit=_arr(f, SPEED_LIMIT_POSTED),
                               throttle=_arr(f, THROTTLE_CMD), throttle_effective=_arr(f, THROTTLE_EFFECTIVE))
    thr = "|median(v − min(target, posted limit))| ≤ 0.05 m/s on planner-owned steady frames (n ≥ 40); the dead-zone fraction is reported, not judged"
    fields = [SPEED, TARGET_FINAL, SPEED_OWNER, ACCEL_CMD_RAW, SPEED_LIMIT_POSTED]
    if res["verdict"] in ("absent", "not_exercised"):
        return _finding(fid, title, "SKIP", res["summary"], value=res, threshold=thr, fields=fields, motivated_by=ref)
    tyre_note = ""
    try:
        from tools.actuator_map import wheel_slip_by_speed as _wsbs
        _sl = f[WHEEL_FWD_SLIP][:] if WHEEL_FWD_SLIP in f else None
        _ws = _wsbs(v, _sl, _arr(f, THROTTLE_CMD), _arr(f, BRAKE_CMD)) if _sl is not None else None
        if _ws is not None and _ws["limit_cycle"]:
            tyre_note = " (tyre limit cycle on this recording — see wheel_slip_band; the hold error in that speed band is the plant's)"
    except Exception:  # pragma: no cover - advisory only
        tyre_note = ""
    if res["verdict"] == "shortfall":
        return _finding(fid, title, "WARN", res["summary"] + " — the outer speed loop has no authority here: "
                        "control.longitudinal.speed_loop_mode (closed_pi), never speed_error_gain_* / the deadband / the profile" + tyre_note,
                        value=res, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "PASS", res["summary"], value=res, threshold=thr, fields=fields, motivated_by=ref)


def check_posted_limit_in_target(f: h5py.File) -> Dict[str, Any]:
    """The owner chain binds min(config target, posted limit): target_speed_final never sits above vehicle/speed_limit on a moving
    planner-owned frame. Until 2026-11-08 the governor's `track_speed_limit` argument carried the config target and the profile's only
    ceiling was the same number, so on hairpin_15's 15 mph straights the stack commanded 12.0 m/s and Unity's CarController clamp held
    the car at 6.63 while the outer speed loop saturated (+0.6 m/s², throttle pinned at the 0.45 cap). WARN names the owner chain;
    a second WARN names a track-YAML / Unity disagreement when the runtime backstop (owner `posted_limit_backstop`) binds.
    SKIP on recordings whose snapshot predates the arm key (legacy chain by construction)."""
    fid, title, ref = "posted_limit_in_target", "Owner chain binds the posted speed limit", "T-LONG-POSTED-LIMIT-NOT-IN-TARGET (2026-11-08)"
    try:
        from tools.longitudinal_delivery import posted_limit_unbound, POSTED_LIMIT_UNBOUND_WARN_FRAC, POSTED_LIMIT_UNBOUND_TOL_MPS, POSTED_LIMIT_BACKSTOP_WARN_FRAC
    except ImportError:  # pragma: no cover - import layout
        from longitudinal_delivery import posted_limit_unbound, POSTED_LIMIT_UNBOUND_WARN_FRAC, POSTED_LIMIT_UNBOUND_TOL_MPS, POSTED_LIMIT_BACKSTOP_WARN_FRAC  # type: ignore
    v = _arr(f, SPEED); tgt = _arr(f, TARGET_FINAL); lim = _arr(f, SPEED_LIMIT_POSTED)
    if v is None or tgt is None or lim is None:
        return _skip(fid, title, [k for k, a in ((SPEED, v), (TARGET_FINAL, tgt), (SPEED_LIMIT_POSTED, lim)) if a is None], ref)
    arm = None
    if SNAPSHOT in f:
        try:
            raw = f[SNAPSHOT][0]
            cfg = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
            arm = cfg.get("trajectory", {}).get("velocity_profiler", {}).get("posted_limit_ceiling")
        except Exception:
            arm = None
    fields = [SPEED, TARGET_FINAL, SPEED_LIMIT_POSTED, SPEED_OWNER]
    thr = f"≤ {100 * POSTED_LIMIT_UNBOUND_WARN_FRAC:.0f} % of moving planner frames with target_speed_final > posted limit + {POSTED_LIMIT_UNBOUND_TOL_MPS:.2f} m/s; backstop owner on ≤ {100 * POSTED_LIMIT_BACKSTOP_WARN_FRAC:.0f} % (1–2 % is odometer offset at segment boundaries)"
    res = posted_limit_unbound(v, tgt, lim, acc_active=_arr(f, ACC_ACTIVE))
    if arm is None:
        return _finding(fid, title, "SKIP", f"legacy chain (snapshot predates trajectory.velocity_profiler.posted_limit_ceiling): {res['summary']}",
                        value=res, threshold=thr, fields=fields, motivated_by=ref)
    if res["verdict"] == "absent":
        return _finding(fid, title, "SKIP", res["summary"], value=res, threshold=thr, fields=fields, motivated_by=ref)
    backstop_frac = 0.0
    if SPEED_OWNER in f:
        own = np.asarray([o.decode() if isinstance(o, (bytes, np.bytes_)) else str(o) for o in f[SPEED_OWNER][:]])
        backstop_frac = float(np.mean(own == "posted_limit_backstop")) if len(own) else 0.0
    res["backstop_frac"] = backstop_frac
    if res["verdict"] == "unbound":
        return _finding(fid, title, "WARN", res["summary"] + " — the owner chain never bound the posted limit; Unity's CarController clamp "
                        "supplied the compliance (trajectory.velocity_profiler.posted_limit_ceiling, the profile's v_lim(s)), never the throttle cap",
                        value=res, threshold=thr, fields=fields, motivated_by=ref)
    if backstop_frac > POSTED_LIMIT_BACKSTOP_WARN_FRAC:
        return _finding(fid, title, "WARN", f"runtime posted-limit backstop bound on {100 * backstop_frac:.1f} % of frames — the track YAML's "
                        "segment limits and Unity's at-car speedLimit disagree (check tracks/<track>.yml vs TrackBuilder); 1–2 % at segment "
                        "boundaries is the stack's odometer running 2–3 m behind Unity's station",
                        value=res, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "PASS", res["summary"] + (f"; backstop {100 * backstop_frac:.1f} %" if backstop_frac else ""),
                    value=res, threshold=thr, fields=fields, motivated_by=ref)


def check_throttle_band(f: h5py.File) -> Dict[str, Any]:
    """Near the posted limit the plant applies the commanded throttle; only the hard clamp bounds the car. Unity's legacy
    speed-prevention band multiplied the throttle by 0.15 above 0.90 of the posted limit and cut it above 0.98, so a limit-bound
    car held 0.975 of the limit on throttle ≈ 0 whatever the stack commanded (hairpin_15 straights) and the outer loop's
    integral wound to its clip (T-UNITY-SPEED-PREVENTION-BAND, 2026-11-08). WARN, not FAIL: the PLANT is what is wrong — never
    the throttle cap or the outer loop. A second WARN names the hard clamp firing on > 1 % of moving frames (the stack is not
    owning the limit, or the odometer offset at segment boundaries is growing). SKIP on a player before the rebuild (field absent).

    A third WARN (T-LINT-CLAMP-CUT-SAMPLED, 2026-11-23): the car ARRIVES at a posted-limit step-down more than 0.35 m/s over the new limit.
    At a step the clamp's cut is one FixedUpdate long and the recorded field holds it only when a sample lands there, so the step is read
    from the speed and the limit (states) and the recorded cut is judged only away from the steps."""
    fid, title, ref = "throttle_band", "Plant applies the commanded throttle near the posted limit (hard clamp only)", "T-UNITY-SPEED-PREVENTION-BAND (2026-11-08)"
    try:
        from tools.actuator_map import throttle_band_response, clamp_events, CLAMP_WARN_FRAC, CLAMP_WARN_CUT_MPS, CLAMP_ARRIVAL_WARN_MPS
    except ImportError:  # pragma: no cover - import layout
        from actuator_map import throttle_band_response, clamp_events, CLAMP_WARN_FRAC, CLAMP_WARN_CUT_MPS, CLAMP_ARRIVAL_WARN_MPS  # type: ignore
    v = _arr(f, SPEED); lim = _arr(f, SPEED_LIMIT_POSTED); cmd = _arr(f, THROTTLE_CMD); eff = _arr(f, THROTTLE_EFFECTIVE)
    if v is None or lim is None or cmd is None or eff is None:
        return _skip(fid, title, [k for k, a in ((SPEED, v), (SPEED_LIMIT_POSTED, lim), (THROTTLE_CMD, cmd), (THROTTLE_EFFECTIVE, eff)) if a is None], ref)
    t = _arr(f, UNITY_TIME) if UNITY_TIME in f else _arr(f, RECORDED_CLOCK)
    band = throttle_band_response(v, lim, cmd, eff)
    clamp = clamp_events(_arr(f, SPEED_CLAMP_ACTIVE), t, speed=v, clamp_cut=_arr(f, SPEED_CLAMP_CUT), speed_limit=lim)
    fields = [SPEED, SPEED_LIMIT_POSTED, THROTTLE_CMD, THROTTLE_EFFECTIVE, SPEED_CLAMP_ACTIVE]
    thr = f"median throttle_effective / throttle ≥ 0.35 above 0.90 of the posted limit; hard clamp on ≤ {100 * CLAMP_WARN_FRAC:.0f} % of moving frames or trimming ≤ {CLAMP_WARN_CUT_MPS:.2f} m/s away from a limit step (riding the limit is benign); arriving ≤ {CLAMP_ARRIVAL_WARN_MPS:.2f} m/s over the new limit at a posted-limit step-down"
    value = {"band": band, "clamp": clamp}
    if band is None:
        return _finding(fid, title, "SKIP", "throttle_effective carries no finite value (pre-2026-11-08 player)", value=value, threshold=thr, fields=fields, motivated_by=ref)
    if band["legacy_band"]:
        return _finding(fid, title, "WARN", band["summary"] + " — Unity's legacy speed-prevention band: fix the PLANT "
                        "(CarController.speedPreventionBandEnabled = false, player rebuild), never straight_throttle_cap or the outer loop; "
                        "the hold predicate reports posted-limit frames as v/limit on this recording",
                        value=value, threshold=thr, fields=fields, motivated_by=ref)
    if clamp["max_arrival_excess_mps"] > CLAMP_ARRIVAL_WARN_MPS:
        worst = max(clamp["arrivals"], key=lambda a: a["excess_mps"]); over = sum(1 for a in clamp["arrivals"] if a["excess_mps"] > CLAMP_ARRIVAL_WARN_MPS)
        return _finding(fid, title, "WARN", f"the car arrives {worst['excess_mps']:.2f} m/s over the posted limit at the {worst['limit_from_mps']:.2f} → "
                        f"{worst['limit_to_mps']:.2f} m/s step-down (frame {worst['frame']}; {over} of {clamp['step_downs']} step-down(s) over {CLAMP_ARRIVAL_WARN_MPS:.2f}) — more than "
                        "the brake removes between two frames, so the plant's hard clamp deleted it in one physics step: a velocity step no comfort metric "
                        "sees. The velocity profile's ramp is late for the brake's build-up (T-LONG-PROFILE-DECEL-ONSET) — never a throttle-cap or "
                        "outer-loop item; " + clamp["summary"],
                        value=value, threshold=thr, fields=fields, motivated_by=ref)
    if clamp["frac"] > CLAMP_WARN_FRAC and clamp["max_cut_steady_mps"] > CLAMP_WARN_CUT_MPS:
        return _finding(fid, title, "WARN", clamp["summary"] + " — the stack is not holding the posted limit: many short runs = the inner "
                        "accel loop chattering on the speed signal's noise peaks (T-LONG-INNER-LOOP-ARC-NOISE; hairpin straights 4.6–4.9 % on the "
                        "2026-11-08 player), a few long runs at segment boundaries = the odometer behind Unity's station; read §28b 'Posted limit' and 'Plant near limit'",
                        value=value, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "PASS", band["summary"] + "; " + clamp["summary"], value=value, threshold=thr, fields=fields, motivated_by=ref)


GRADE_HOLD_MIN_GRADE = 0.02           # a sustained grade: |rise/run| above this
GRADE_HOLD_WARN_DUTY = 0.05           # brake on a climb / throttle on a descent on more than this share of free-road graded frames
ROAD_GRADE = "vehicle/road_grade"


GRADE_HOLD_TARGET_RATE_MPS2 = 0.15    # a HOLD frame: the planner's target speed changes slower than this (m/s per s) …
GRADE_HOLD_SPEED_BAND_MPS = 0.5       # … and the car is within this of it — the plan asks for neither acceleration nor braking
TARGET_SPEED_FINAL = "control/target_speed_final"


def grade_speed_hold(f: h5py.File) -> Optional[Dict[str, Any]]:
    """Free-road speed HOLD on sustained grades: the share of climb frames with the brake applied and of descent frames with the throttle applied
    (moving > 3 m/s, ACC inactive, after the first 10 s, and the planner HOLDING its target: |d target/dt| < GRADE_HOLD_TARGET_RATE_MPS2, |v − target| <
    GRADE_HOLD_SPEED_BAND_MPS). Frames where the plan accelerates or brakes are not judged — hill_highway's 45 m descent follows an R100 arc and the
    profile ramps 10.85 → 12 m/s at up to 1.16 m/s² there, more than the 0.49 gravity supplies, so throttle on it is correct (the first version of this
    check counted it, 2026-11-20). None when fewer than 100 graded free-road hold frames."""
    v = _arr(f, SPEED); g = _arr(f, ROAD_GRADE); th = _arr(f, THROTTLE_CMD); br = _arr(f, BRAKE_CMD); t = _arr(f, UNITY_TIME)
    if v is None or g is None or th is None or br is None or t is None:
        return None
    n = min(len(v), len(g), len(th), len(br), len(t))
    v, g, th, br, t = v[:n], g[:n], th[:n], br[:n], t[:n] - t[0]
    acc = _arr(f, ACC_ACTIVE)
    free = (v > 3.0) & (t > 10.0) & (np.ones(n, bool) if acc is None else ~(np.asarray(acc[:n], dtype=float) > 0.5))
    tgt = _arr(f, TARGET_SPEED_FINAL)
    if tgt is not None and len(tgt) >= n:
        tgt = np.asarray(tgt[:n], dtype=float)
        k = 10
        tgt_s = np.convolve(np.nan_to_num(tgt, nan=0.0), np.ones(k) / k, mode="same")
        rate = np.abs(np.gradient(tgt_s, t)) if n > 2 else np.zeros(n)
        free &= (rate < GRADE_HOLD_TARGET_RATE_MPS2) & (np.abs(v - tgt) < GRADE_HOLD_SPEED_BAND_MPS)
    climb = free & (g > GRADE_HOLD_MIN_GRADE); desc = free & (g < -GRADE_HOLD_MIN_GRADE)
    if climb.sum() + desc.sum() < 100:
        return None
    out = {"climb_frames": int(climb.sum()), "descent_frames": int(desc.sum()),
           "climb_brake_duty": float(np.mean(br[climb] > 0.01)) if climb.any() else float("nan"),
           "descent_throttle_duty": float(np.mean(th[desc] > 0.01)) if desc.any() else float("nan")}
    graded = climb | desc
    mode = np.where(th > 0.01, 1, np.where(br > 0.01, -1, 0))[graded]
    nz = mode[mode != 0]
    dur = float(np.sum(np.diff(t)[graded[:-1]])) if graded[:-1].any() else 0.0
    out["throttle_brake_switches_per_s"] = float(np.sum(np.diff(nz) != 0) / dur) if dur > 0 and len(nz) > 1 else 0.0
    return out


def check_grade_speed_hold(f: h5py.File) -> Dict[str, Any]:
    """On a sustained grade the free-road speed hold uses ONE actuator: throttle up a climb, brake down a descent. The legacy speed planner added
    gravity to its acceleration REFERENCE while the controller added it again as feed-forward; on I-79's 3.5 % climb the car alternated throttle and
    brake at ~0.9 Hz and braked on 28 % of climb frames, scored LongitudinalComfort 100 / SpeedCompliance 100 (T-LONG-GRADE-HUNT, 2026-11-20).
    WARN above GRADE_HOLD_WARN_DUTY; SKIP with fewer than 100 graded free-road frames (every flat track)."""
    fid, title, ref = "grade_speed_hold", "Free-road speed hold on a grade uses one actuator (no throttle <-> brake hunting)", "T-LONG-GRADE-HUNT (2026-11-20)"
    fields = [SPEED, ROAD_GRADE, THROTTLE_CMD, BRAKE_CMD, ACC_ACTIVE, UNITY_TIME, TARGET_SPEED_FINAL]
    r = grade_speed_hold(f)
    if r is None:
        return _finding(fid, title, "SKIP", f"fewer than 100 free-road HOLD frames on a grade steeper than {100 * GRADE_HOLD_MIN_GRADE:.0f} %", fields=fields, motivated_by=ref)
    thr = (f"brake on ≤ {100 * GRADE_HOLD_WARN_DUTY:.0f} % of climb frames and throttle on ≤ {100 * GRADE_HOLD_WARN_DUTY:.0f} % of descent frames (|grade| > {100 * GRADE_HOLD_MIN_GRADE:.0f} %, "
           f"ACC inactive, target held: |d target/dt| < {GRADE_HOLD_TARGET_RATE_MPS2} m/s², |v − target| < {GRADE_HOLD_SPEED_BAND_MPS} m/s)")
    cb, dt_ = r["climb_brake_duty"], r["descent_throttle_duty"]
    detail = (f"climb {r['climb_frames']} fr: brake on {100 * cb:.0f} %; descent {r['descent_frames']} fr: throttle on {100 * dt_:.0f} %; "
              f"throttle <-> brake switches {r['throttle_brake_switches_per_s']:.2f} /s").replace("nan %", "n/a")
    bad = (np.isfinite(cb) and cb > GRADE_HOLD_WARN_DUTY) or (np.isfinite(dt_) and dt_ > GRADE_HOLD_WARN_DUTY)
    if bad:
        return _finding(fid, title, "WARN", detail + "  ← gravity counted twice (control.longitudinal.grade_reference_offset_enabled true?) or a loop "
                        "hunting on the grade load; never a deadband or jerk-limit tune", value=r, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "PASS", detail, value=r, threshold=thr, fields=fields, motivated_by=ref)


def check_wheel_slip_band(f: h5py.File) -> Dict[str, Any]:
    """The tyre integrates cleanly at every speed: |forward slip| median per 1 m/s bin on steady frames stays under 0.10. Unity's
    WheelCollider, stepped once per 33 ms physics step (GT-synced capture) against a stiff falling friction curve, limit-cycled in the
    5–9 m/s band (slip ±0.45, wheel speed ±3–6 m/s about the body, sign flipping every frame) on every recording to 2026-11-08; the
    stack read it as ±2 m/s² of acceleration (T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS; s_loop's SpeedCompliance ceiling and hairpin's
    0.975-of-limit hold). WARN, not FAIL: the PLANT is wrong — never the inner loop, the deadband or the outer loop. SKIP when the
    slip field is absent."""
    fid, title, ref = "wheel_slip_band", "Tyre integrates cleanly (no WheelCollider limit cycle by speed band)", "T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS (2026-11-08)"
    try:
        from tools.actuator_map import wheel_slip_by_speed, SLIP_LIMIT_CYCLE_MEDIAN
    except ImportError:  # pragma: no cover - import layout
        from actuator_map import wheel_slip_by_speed, SLIP_LIMIT_CYCLE_MEDIAN  # type: ignore
    v = _arr(f, SPEED)
    slip = f[WHEEL_FWD_SLIP][:] if WHEEL_FWD_SLIP in f else None
    if v is None or slip is None:
        return _skip(fid, title, [k for k, a in ((SPEED, v), (WHEEL_FWD_SLIP, slip)) if a is None], ref)
    res = wheel_slip_by_speed(v, slip, _arr(f, THROTTLE_CMD), _arr(f, BRAKE_CMD))
    sub = _arr(f, TYRE_SUBSTEPS)
    substeps = int(np.nanmax(sub)) if sub is not None and len(sub) else None
    fields = [SPEED, WHEEL_FWD_SLIP, THROTTLE_CMD, BRAKE_CMD] + ([TYRE_SUBSTEPS] if sub is not None else [])
    thr = f"|forward slip| median ≤ {SLIP_LIMIT_CYCLE_MEDIAN:.2f} in every 1 m/s bin with ≥ 60 steady frames"
    arm = f"tyre_substeps {substeps}" if substeps is not None else "tyre_substeps absent (pre-rebuild player)"
    value = {**(res or {}), "tyre_substeps": substeps}
    if res is None or not res["bins"]:
        return _finding(fid, title, "SKIP", (res or {}).get("summary", "no slip data") + f" [{arm}]", value=value, threshold=thr, fields=fields, motivated_by=ref)
    if res["limit_cycle"]:
        return _finding(fid, title, "WARN", res["summary"] + f" [{arm}] — a WheelCollider integration limit cycle: fix the PLANT "
                        "(CarController.wheelSubsteps*, player rebuild), never the inner accel loop, the deadband or the outer loop; every "
                        "hold / SpeedCompliance number in that speed band on this recording is the tyre's",
                        value=value, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "PASS", res["summary"] + f" [{arm}]", value=value, threshold=thr, fields=fields, motivated_by=ref)


def check_lane_index_contract(f: h5py.File) -> Dict[str, Any]:
    """Lane indices and lane-centre offsets agree (T-CAP-MULTILANE-HIGHWAY Phase 0, 2026-11-08). selected / ego lane indices lie in
    [0, lane_count) (2 until Phase 1 records lane_count); when the indices agree the two road-frame centre offsets agree (|Δ| < 0.01 m);
    when they differ the offsets differ by |Δindex| lane widths (± 0.1 m per lane); control/target_lane_index, when present, is integer-valued in
    the same range. A lane-index / offset sign or indexing error would move every LaneCompliance number — this names the writer on day one."""
    fid, title, ref = "lane_index_contract", "GT lane indices and lane-centre offsets agree (target lane in range)", "T-CAP-MULTILANE-HIGHWAY Phase 0 (2026-11-08)"
    si, ei, so, eo = _arr(f, GT_SEL_LANE_IDX), _arr(f, GT_EGO_LANE_IDX), _arr(f, GT_SEL_LANE_OFF), _arr(f, GT_EGO_LANE_OFF)
    if si is None or ei is None or so is None or eo is None:
        return _skip(fid, title, [k for k, a in ((GT_SEL_LANE_IDX, si), (GT_EGO_LANE_IDX, ei), (GT_SEL_LANE_OFF, so), (GT_EGO_LANE_OFF, eo)) if a is None], ref)
    n = min(len(si), len(ei), len(so), len(eo)); si, ei, so, eo = si[:n], ei[:n], so[:n], eo[:n]
    lane_count = int(np.nanmax(_arr(f, GT_LANE_COUNT))) if GT_LANE_COUNT in f else 2
    try:
        from tools.lane_compliance import lane_width_from_lines
    except ImportError:  # pragma: no cover
        from lane_compliance import lane_width_from_lines  # type: ignore
    width = lane_width_from_lines(_arr(f, GT_LEFT_LINE) if GT_LEFT_LINE in f else None, _arr(f, GT_RIGHT_LINE) if GT_RIGHT_LINE in f else None)
    fields = [GT_SEL_LANE_IDX, GT_EGO_LANE_IDX, GT_SEL_LANE_OFF, GT_EGO_LANE_OFF]
    problems = []
    for name, a in ((GT_SEL_LANE_IDX, si), (GT_EGO_LANE_IDX, ei)):
        bad = np.isfinite(a) & ((a < 0) | (a >= lane_count) | (np.abs(a - np.round(a)) > 1e-6))
        if bad.any():
            problems.append(f"{name} outside [0, {lane_count}) or non-integer on {int(bad.sum())} frames")
    same = np.isfinite(si) & np.isfinite(ei) & (np.round(si) == np.round(ei))
    d = np.abs(so - eo)
    if same.any() and np.nanmedian(d[same]) > 0.01:
        problems.append(f"indices agree but centre offsets differ by {float(np.nanmedian(d[same])):.3f} m (median)")
    diff = np.isfinite(si) & np.isfinite(ei) & (np.round(si) != np.round(ei))
    # |Δindex| lane widths apart (2026-11-15: L3b's second change took the car to lane 0, two lanes from the ego lane — 7.20 m is correct;
    # the rule assumed adjacent lanes because no scenario had entered lane 0 before)
    if diff.any():
        per_lane = d[diff] / np.abs(np.round(si[diff]) - np.round(ei[diff]))
        if abs(float(np.nanmedian(per_lane)) - width) > 0.1:
            problems.append(f"indices differ but centre offsets differ by {float(np.nanmedian(per_lane)):.2f} m per lane of index difference, not one lane width {width:.2f}")
    tgt = _arr(f, TARGET_LANE_IDX)
    if tgt is not None:
        fields.append(TARGET_LANE_IDX)
        bad = np.isfinite(tgt) & ((tgt < 0) | (tgt >= lane_count) | (np.abs(tgt - np.round(tgt)) > 1e-6))
        if bad.any():
            problems.append(f"{TARGET_LANE_IDX} outside [0, {lane_count}) or non-integer on {int(bad.sum())} frames")
    thr = f"indices in [0, {lane_count}); equal indices → equal offsets (< 0.01 m); different indices → offsets |Δindex| lane widths ({width:.2f} m) apart"
    value = {"lane_count": lane_count, "lane_width_m": width, "frames_same_lane": int(same.sum()), "frames_diff_lane": int(diff.sum()),
             "target_present": tgt is not None}
    if problems:
        return _finding(fid, title, "FAIL", "; ".join(problems) + " — fix the WRITER (GroundTruthReporter / AVBridge lane fields), never the consumer",
                        value=value, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "PASS", f"{int(same.sum())} frames same lane, {int(diff.sum())} different; offsets consistent; "
                    + ("target lane present and in range" if tgt is not None else "target lane not recorded yet (report-only LaneCompliance)"),
                    value=value, threshold=thr, fields=fields, motivated_by=ref)


SCENARIO_DIR = Path(__file__).resolve().parents[3] / "tracks" / "scenarios"


def _flatten(d: Any, prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            if str(k).startswith("_"):
                continue
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    else:
        out[prefix] = d
    return out


def scenario_config_header(track_id: Optional[str], scenario_dir: Path = SCENARIO_DIR) -> Optional[str]:
    """The overlay a scenario YAML names in its `# config:` header (the one `start_av_stack.sh` applies when no --config is given)."""
    if not track_id:
        return None
    p = scenario_dir / f"{track_id}.yml"
    if not p.is_file():
        return None
    for line in p.read_text().splitlines():
        if line.startswith("# config:"):
            return line.split(":", 1)[1].strip().split()[0] if line.split(":", 1)[1].strip() else None
    return None


def check_scenario_config_overlay(f: h5py.File) -> Dict[str, Any]:
    """A scenario recording must have run on the overlay its YAML names — otherwise every ACC / lane-change number is the base config's."""
    fid, title, ref = "scenario_config_overlay", "Scenario ran on the overlay its YAML names", "T-ACC-SCENARIO-OVERLAY-DROP (2026-11-15); T-ACC-H8-OVERLAY-DROP (2026-10-12)"
    tid = _track_id(f)
    if not tid or not (SCENARIO_DIR / f"{tid}.yml").is_file():
        return _finding(fid, title, "PASS", f"not a scenario track ({tid})", motivated_by=ref)
    expected = scenario_config_header(tid)
    if expected is None:
        return _finding(fid, title, "WARN", f"tracks/scenarios/{tid}.yml has no '# config:' header", motivated_by=ref)
    cfg = read_snapshot(f)
    if cfg is None:
        return _skip(fid, title, [SNAPSHOT], ref)
    overlay_path = SCENARIO_DIR.parents[1] / expected
    try:
        import yaml
        want_cfg = yaml.safe_load(overlay_path.read_text()) or {}
    except Exception as exc:
        return _finding(fid, title, "WARN", f"{expected} unreadable: {exc!r}", motivated_by=ref)
    got = str(cfg.get("config_overlay_path") or "").replace("\\", "/").rsplit("/", 1)[-1] or None
    # The scenario is defined by the overlay's CONTENT, not its file name: an A/B overlay that carries the same ACC block is a sample.
    mismatched = {}
    for key, want in _flatten(want_cfg).items():
        node: Any = cfg
        for part in key.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        same = (node == want) or (isinstance(node, (int, float)) and isinstance(want, (int, float))
                                  and not isinstance(node, bool) and abs(float(node) - float(want)) <= 1e-9 * max(1.0, abs(float(want))))
        if not same:
            mismatched[key] = {"scenario": want, "recording": node}
    value = {"expected_overlay": expected, "overlay": got, "mismatched": mismatched}
    if not mismatched:
        return _finding(fid, title, "PASS", f"all {len(_flatten(want_cfg))} keys of {expected} in effect (overlay {got})",
                        value=value, fields=[SNAPSHOT], motivated_by=ref)
    shown = ", ".join(f"{k} {v['recording']}≠{v['scenario']}" for k, v in list(mismatched.items())[:4])
    if got and got.startswith(EXPERIMENT_OVERLAY_PREFIX):
        return _finding(fid, title, "WARN", f"experiment overlay {got} changes {len(mismatched)} scenario key(s): {shown} — an A/B arm, not a sample",
                        value=value, fields=[SNAPSHOT], motivated_by=ref)
    head = "launched WITHOUT its overlay" if not got else f"overlay {got} does not carry"
    return _finding(fid, title, "FAIL", f"{head} {expected} — {len(mismatched)} scenario key(s) differ: {shown}; not a sample of this scenario",
                    value=value, threshold=expected, fields=[SNAPSHOT], motivated_by=ref)


def check_snapshot_arm_keys(f: h5py.File) -> Dict[str, Any]:
    """Every config key that defines an A/B arm must be in the runtime snapshot, or the arm cannot be asserted.
    A key whose switch did not exist when the recording was made is `predates`, not missing (T-LINT-SNAPSHOT-ARM-KEY-EPOCH)."""
    fid, title, ref = "snapshot_arm_keys", "Runtime snapshot carries every experiment-arm key", "4e8b490 (2026-10-18); feedback_uncommitted_config_in_recording_snapshot"
    if SNAPSHOT not in f:
        return _skip(fid, title, [SNAPSHOT], ref)
    try:
        raw = f[SNAPSHOT][0]
        cfg = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
    except Exception as exc:
        return _finding(fid, title, "FAIL", f"snapshot unreadable: {exc!r}", fields=[SNAPSHOT], motivated_by=ref)
    recorded = _recorded_at_utc(f)              # None = unknown age: nothing can be excused as older than its key
    present, missing, predates = {}, [], []
    for key, since in ARM_KEY_SINCE_UTC.items():
        node: Any = cfg
        for part in key.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        if node is not None:
            present[key] = node
        elif recorded is not None and recorded < since:
            predates.append(key)
        else:
            missing.append(key)
    sev = "PASS" if not missing else "WARN"
    if missing:
        detail = f"missing: {', '.join(missing)} — an A/B on these cannot assert its arm from the recording"
        detail += f"; {len(predates)} more introduced after this recording" if predates else ""
    elif predates:
        names = ", ".join(predates[:5]) + (f", … (+{len(predates) - 5})" if len(predates) > 5 else "")
        detail = f"all {len(present)} arm keys that existed at {recorded} present; {len(predates)} introduced later: {names}"
    else:
        detail = "all arm keys present"
    return _finding(fid, title, sev, detail, value={"present": present, "missing": missing, "predates": predates, "recorded_at_utc": recorded},
                    threshold="every ARM_KEYS switch that existed when the recording was made is in the snapshot",
                    fields=[SNAPSHOT], motivated_by=ref)


def _unexcited_straight_lateral_fields(f: h5py.File) -> Dict[str, Any]:
    """Constant zero steering cannot prove a dropout when no turn was needed.

    Require independent map/GT, received command, pose and lane-intent evidence.
    This only downgrades an unidentifiable zero to WARN; it never certifies the
    channel as populated or excuses a constant nonzero/curved/excited signal.
    """
    zero_fields = (GT_CURVATURE, CURVATURE_MAP_ABS, STEERING_CMD,
                   STEER_ACTUAL_DEG, STEER_INPUT, AT_CAR_CROSS_TRACK)
    names = zero_fields + (TARGET_LANE_IDX, GT_SEL_LANE_IDX,
                           "vehicle/car_heading_deg", "vehicle/road_heading_deg")
    arrays = {k: _arr(f, k) for k in names}
    n = _frame_count(f)
    if n < MIN_FRAMES or any(a is None or len(a) != n or not np.isfinite(a).all()
                             for a in arrays.values()):
        return {}
    if any(np.any(arrays[k] != 0) for k in zero_fields):
        return {}
    target, selected = arrays[TARGET_LANE_IDX], arrays[GT_SEL_LANE_IDX]
    if target[0] < 0 or np.any(target != target[0]) or np.any(selected != target):
        return {}
    if "control/lane_change_state" not in f:
        return {}
    state = np.asarray(f["control/lane_change_state"][:])
    if len(state) != n or any((x.decode() if isinstance(x, bytes) else str(x)) != "keep"
                              for x in state):
        return {}
    road, car = arrays["vehicle/road_heading_deg"], arrays["vehicle/car_heading_deg"]
    wrap = lambda a: (a + 180) % 360 - 180
    if np.max(np.abs(wrap(road - road[0]))) > 1e-4 or np.max(np.abs(wrap(car - road))) > 1e-4:
        return {}
    if "vehicle/position" not in f:
        return {}
    position = np.asarray(f["vehicle/position"][:], dtype=float)
    if position.shape != (n, 3) or not np.isfinite(position).all():
        return {}
    delta = position[:, [0, 2]] - position[0, [0, 2]]
    heading = np.deg2rad(road[0])
    lateral = delta @ np.array([np.cos(heading), -np.sin(heading)])
    travel = float(np.linalg.norm(delta[-1]))
    if travel <= 1 or np.max(np.abs(lateral)) > 1e-4:
        return {}
    return {"fields": [STEERING_CMD, STEER_ACTUAL_DEG, AT_CAR_CROSS_TRACK],
            "travel_m": travel, "lateral_motion_max_m": float(np.max(np.abs(lateral))),
            "evidence_fields": [*names, "vehicle/position", "control/lane_change_state"]}


def check_field_health(f: h5py.File) -> Dict[str, Any]:
    """All-NaN / zero-filled / wrong-length datasets and constant must-vary fields (recorder resize-list omissions)."""
    fid, title, ref = "field_health", "Recorded fields are populated (no zero-fill, no length drift, must-vary fields vary)", "feedback_recorder_six_location_resize_list (2026-10-18); acc_state_code idle label (2026-10-22)"
    n_frames = _frame_count(f)
    names: List[str] = []
    f.visititems(lambda n, o: names.append(n) if isinstance(o, h5py.Dataset) else None)
    all_nan, constant, zero, bad_len, idle_labels = [], 0, 0, [], []
    for name in names:
        d = f[name]
        if d.ndim != 1:
            continue
        if d.dtype.kind in "SOU":
            if any(h in name.split("/")[-1] for h in LABEL_NAME_HINTS) and len(d) >= MIN_FRAMES:
                try:
                    vals = np.unique(d[:])
                    if len(vals) == 1:
                        idle_labels.append(f"{name}={vals[0].decode() if isinstance(vals[0], bytes) else vals[0]}")
                except Exception:
                    pass
            continue
        if d.dtype.kind not in "fiub":
            continue
        a = np.asarray(d[:], dtype=float)
        if n_frames and len(a) != n_frames and not name.startswith(OWN_CADENCE_PREFIXES):
            bad_len.append(f"{name}[{len(a)}]")
        fin = a[np.isfinite(a)]
        if len(fin) == 0:
            all_nan.append(name)
        elif len(fin) >= MIN_FRAMES and fin.std() == 0:
            constant += 1
            if fin[0] == 0:
                zero += 1
    frozen = [k for k in MUST_VARY if k in f and (lambda a: a is not None and len(a) >= MIN_FRAMES and np.nanstd(a) == 0)(_arr(f, k))]
    straight = _unexcited_straight_lateral_fields(f) if frozen else {}
    unexcited = [k for k in frozen if k in straight.get("fields", [])]
    frozen = [k for k in frozen if k not in unexcited]
    problems = []
    if frozen:
        problems.append(f"must-vary fields constant: {', '.join(frozen)}")
    if bad_len:
        problems.append(f"length != {n_frames} frames: {', '.join(bad_len[:6])}" + (" …" if len(bad_len) > 6 else ""))
    if unexcited:
        problems.append(f"unexcited zero lateral fields on a corroborated straight: {', '.join(unexcited)} "
                        "— population cannot be proved without excitation")
    sev = "FAIL" if frozen else ("WARN" if bad_len or unexcited else "PASS")
    detail = (f"{len(names)} datasets; {constant} constant numeric ({zero} all-zero), {len(all_nan)} all-NaN, "
              f"{len(idle_labels)} constant string labels (idle values, not events)")
    if problems:
        detail += "; " + "; ".join(problems)
    return _finding(fid, title, sev, detail,
                    value={"n_datasets": len(names), "constant": constant, "all_zero": zero, "all_nan": all_nan[:40],
                           "frozen_must_vary": frozen, "unexcited_lateral": unexcited,
                           "straight_motion_evidence": straight, "length_mismatch": bad_len[:40], "constant_labels": idle_labels[:40]},
                    threshold="no constant excited must-vary field; unexcited straight zeros WARN; lengths equal outside own-cadence groups",
                    fields=list(MUST_VARY), motivated_by=ref)


def check_layer_arithmetic(summary: Optional[dict]) -> Dict[str, Any]:
    """Each layer's final score equals 100 - the listed deductions, and the overall base equals the weighted sum.
    The 2026-10-16 heading-penalty defect showed as 100 - 4.6 != 75.4 in the analyzer's printed list."""
    fid, title, ref = "layer_score_equals_deductions", "Layer scores equal 100 − listed deductions; overall = Σ weighted layers", "ebcc72c heading penalty (2026-10-16)"
    if not summary:
        return _finding(fid, title, "SKIP", "no scorer summary supplied (CLI: default on; API: ?score=1)", motivated_by=ref)
    bd = summary.get("layer_score_breakdown") or {}
    scores = summary.get("layer_scores") or {}
    weights = summary.get("layer_weights") or {}
    contrib = summary.get("layer_weighted_contributions") or {}
    problems, checked = [], 0
    for layer, info in bd.items():
        if not isinstance(info, dict):
            continue
        ded = sum(float(d.get("value", 0.0)) for d in info.get("deductions", []) if isinstance(d, dict))
        expect = max(0.0, 100.0 - ded)
        final = float(info.get("final_score", scores.get(layer, float("nan"))))
        checked += 1
        if abs(final - expect) > 0.01:
            problems.append(f"{layer}: final {final:.2f} vs 100-Σded {expect:.2f}")
        if layer in scores and abs(float(scores[layer]) - final) > 0.01:
            problems.append(f"{layer}: layer_scores {float(scores[layer]):.2f} != breakdown {final:.2f}")
    if weights and contrib:
        for layer, w in weights.items():
            if layer in scores and layer in contrib and abs(float(scores[layer]) * float(w) - float(contrib[layer])) > 0.01:
                problems.append(f"{layer}: weighted contribution mismatch")
        base = summary.get("overall_base_score")
        if base is not None and abs(float(base) - sum(float(x) for x in contrib.values())) > 0.01:
            problems.append(f"overall_base {float(base):.2f} != Σ contributions {sum(float(x) for x in contrib.values()):.2f}")
        if abs(sum(float(w) for w in weights.values()) - 1.0) > 1e-6:
            problems.append(f"layer weights sum to {sum(float(w) for w in weights.values()):.4f}")
    sev = "PASS" if not problems else "FAIL"
    return _finding(fid, title, sev, f"{checked} layers checked" + ("" if not problems else "; " + "; ".join(problems)),
                    value={"layers_checked": checked, "problems": problems}, threshold="|Δ| <= 0.01", motivated_by=ref)


def check_lmpc_solver_dispatch(f: h5py.File) -> Dict[str, Any]:
    """The LMPC's two-solver speed gate must not sit on the operating point (T-LMPC-ARC-OSCILLATION-GROWTH-R100, 2026-11-09).

    With `mpc_actuator_speed_gate_mps` > 0 the controller dispatches between a kinematic and an actuator-augmented QP by speed with
    hysteresis; a track whose profile speed sits inside the band runs whichever solver the entry transient left armed (hill R100 at
    8.86 m/s inside 8.5–9.5: kinematic grew on 5 of 8 arcs, actuator flat on 6 of 6). WARN when LMPC frames dwell inside the band
    (> 20 %) or the structure switches on an arc. SKIP with one solver (gate 0 or actuator off). Reads tools/lmpc_dispatch."""
    fid, title, ref = "lmpc_solver_dispatch", "LMPC solver speed gate is not on the operating point", "T-LMPC-ARC-OSCILLATION-GROWTH-R100 (2026-11-09)"
    try:
        from tools.lmpc_dispatch import solver_dispatch, DWELL_WARN_FRACTION
    except Exception as exc:  # pragma: no cover
        return _finding(fid, title, "SKIP", f"helper unavailable: {exc!r}", motivated_by=ref)
    if SPEED not in f or SNAPSHOT not in f:
        return _skip(fid, title, [k for k in (SPEED, SNAPSHOT) if k not in f], ref)
    d = solver_dispatch(f)
    fields = [SPEED, "control/regime", "control/curvature_map_abs", "control/mpc_actuator_model_active"]
    if not d["enabled"] or d["gate_mps"] <= 0.0:
        return _finding(fid, title, "SKIP", "one solver (actuator model " + ("ungated" if d["enabled"] else "off") + ") — no dispatch to check",
                        value={"source": d["source"], "gate_mps": d["gate_mps"]}, fields=fields, motivated_by=ref)
    if not d["lmpc_mask"].any():
        return _finding(fid, title, "SKIP", "no LINEAR_MPC frames", value={"source": d["source"]}, fields=fields, motivated_by=ref)
    lo, hi = d["gate_mps"] - d["hysteresis_mps"], d["gate_mps"] + d["hysteresis_mps"]
    value = {"source": d["source"], "gate_mps": d["gate_mps"], "band_mps": [lo, hi], "dwell_in_band_frac": round(d["dwell_in_band_frac"], 3),
             "switches": int(d["switches"].size), "switches_on_arc": [int(i) for i in d["switches_on_arc"]],
             "arc_speed_median_mps": None if not np.isfinite(d["arc_speed_median_mps"]) else round(d["arc_speed_median_mps"], 2),
             "actuator_frac": round(float(d["actuator_active"][d["lmpc_mask"]].mean()), 3)}
    thr = f"dwell <= {DWELL_WARN_FRACTION:.0%} of LMPC frames inside ({lo:.1f}, {hi:.1f}) m/s and no switch on an arc"
    problems = []
    if d["dwell_in_band_frac"] > DWELL_WARN_FRACTION:
        problems.append(f"{d['dwell_in_band_frac']:.0%} of LMPC frames sit inside the gate band {lo:.1f}–{hi:.1f} m/s"
                        + (f" (arc speed median {d['arc_speed_median_mps']:.2f})" if np.isfinite(d["arc_speed_median_mps"]) else ""))
    if d["switches_on_arc"].size:
        problems.append(f"{d['switches_on_arc'].size} solver switch(es) on an arc at frames {value['switches_on_arc'][:6]}")
    if problems:
        return _finding(fid, title, "WARN", "; ".join(problems) + f" — which QP drives the arc is the entry transient's choice ({d['source']}); "
                        "ungate (mpc_actuator_speed_gate_mps 0) or move the operating point, never tune q_lat around it",
                        value=value, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "PASS", f"gate {d['gate_mps']:.1f} m/s; {d['dwell_in_band_frac']:.0%} of LMPC frames in band, "
                    f"{d['switches'].size} switch(es), none on an arc ({d['source']})", value=value, threshold=thr, fields=fields, motivated_by=ref)


def check_lmpc_writer_references(f: h5py.File) -> Dict[str, Any]:
    """The two LMPC steering writers must steer to ONE reference (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3, 2026-11-10).

    The camera-frame writer's e_lat (`control/mpc_e_lat`) and the inter-frame writer's (`control/interframe_last_e_lat`, the at-car
    error) feed one actuator time-multiplexed; when they differ the car settles at −w_cam·gap, where w_cam is the camera command's
    hold fraction — a function of the cadence regime (hill R100: gap 0.157 m, −0.08 m inside asleep, 0 … −0.05 awake). WARN when the
    mean gap on LMPC arc frames where the inter-frame writer fired exceeds GAP_WARN_M; SKIP without LMPC frames, inter-frame sends or
    arc frames. Reads tools/lmpc_writers."""
    fid, title, ref = "lmpc_writer_reference_gap", "Both LMPC writers steer to one lateral reference", "T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3 (2026-11-10)"
    try:
        from tools.lmpc_writers import writer_gap_report, GAP_WARN_M, CAMERA_E_LAT, INTERFRAME_E_LAT, INTERFRAME_COUNT
    except Exception as exc:  # pragma: no cover
        return _finding(fid, title, "SKIP", f"helper unavailable: {exc!r}", motivated_by=ref)
    fields = [CAMERA_E_LAT, INTERFRAME_E_LAT, INTERFRAME_COUNT, "control/regime", "control/curvature_map_abs"]
    missing = [k for k in (CAMERA_E_LAT, INTERFRAME_COUNT) if k not in f]
    if missing:
        return _skip(fid, title, missing, ref)
    r = writer_gap_report(f)
    arms = r["arms"]
    value = {"verdict": r["verdict"], "camera_source": r.get("camera_source_main", ""), "reference_mode": arms["reference_mode"],
             "lookahead_cost": arms["lookahead_cost"], "lookahead_cost_source": arms["lookahead_cost_source"],
             "interframe_enabled": arms["interframe_enabled"], "n_lmpc": r.get("n_lmpc", 0), "n_lmpc_arc": r.get("n_lmpc_arc", 0),
             "interframe_fired_frac": None if not np.isfinite(r.get("interframe_fired_frac", float("nan"))) else round(r["interframe_fired_frac"], 3),
             "arc_gap_mean_m": None if not np.isfinite(r["arc_gap_mean"]) else round(r["arc_gap_mean"], 4),
             "identity_residual_std_m": None if not np.isfinite(r.get("identity_residual_std", float("nan"))) else round(r["identity_residual_std"], 4),
             "stretches": [{k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else (None if isinstance(v, float) else v))
                            for k, v in s.items() if k in ("t0_s", "t1_s", "speed_mps", "camera_e_lat_mean", "interframe_e_lat_mean",
                                                            "gap_mean", "at_car_mean", "implied_w_cam", "model_w_cam", "predicted_offset_model")}
                           for s in r["stretches"]]}
    thr = f"|mean camera − inter-frame e_lat| on LMPC arc frames <= {GAP_WARN_M:.2f} m"
    if r["verdict"] in ("no_lmpc", "no_interframe", "no_arc_frames"):
        why = {"no_lmpc": "no LINEAR_MPC frames", "no_interframe": "the inter-frame writer never fired (one writer)",
               "no_arc_frames": "no LMPC arc frames with an inter-frame send (straight-line run: the references differ only by the heading preview)"}[r["verdict"]]
        return _finding(fid, title, "SKIP", why, value=value, fields=fields, motivated_by=ref)
    if r["verdict"] == "two_references":
        worst = max(r["stretches"], key=lambda s: abs(s["gap_mean"]) if np.isfinite(s["gap_mean"]) else 0.0, default=None)
        detail = ""
        if worst is not None and np.isfinite(worst["gap_mean"]):
            detail = (f"; worst stretch {worst['t0_s']:.0f}–{worst['t1_s']:.0f} s: camera {worst['camera_e_lat_mean']:+.3f} vs inter-frame "
                      f"{worst['interframe_e_lat_mean']:+.3f} m, at-car offset {worst['at_car_mean']:+.3f} m (implied camera hold {worst['implied_w_cam']:.2f})")
        return _finding(fid, title, "WARN", f"the two LMPC writers steer to different references: mean gap {r['arc_gap_mean']:+.3f} m on LMPC arc frames "
                        f"(camera {r['camera_source_main']}, inter-frame at-car){detail} — the steady offset follows the cadence regime's hold "
                        "fraction; one reference for both writers (mpc_e_lat_reference_mode at_car_gt_legacy, cost OFF — measured 2026-11-10, "
                        "see tasks.md), never mpc_actuator_gain_ratio or q_lat", value=value, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "PASS", f"one reference: mean gap {r['arc_gap_mean']:+.3f} m on {r['n_lmpc_arc']} LMPC arc frames "
                    f"(camera {r['camera_source_main']}, inter-frame at-car, lookahead cost {'on' if arms['lookahead_cost'] else 'off'})",
                    value=value, threshold=thr, fields=fields, motivated_by=ref)


def check_lmpc_command_interface(f: h5py.File) -> Dict[str, Any]:
    """The LMPC's command reaches Unity in one unit system and its model matches the plant's steer-to-yaw gain
    (T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2, 2026-11-10).

    On LMPC arc stretches, three ratios must be 1: camera sent ÷ QP output (the interface — legacy 0.70 = control.lateral.max_steering),
    tan(wheel)/κ ÷ the model's DC wheelbase L_eff/g (legacy 3.54–3.67 vs 3.21), and the inter-frame ÷ camera command at the same state
    (legacy 0.77: the camera path fed the measured actuator state while the model expected g·cmd). WARN names the one(s) off; SKIP without
    LMPC arc frames. Reads tools/lmpc_plant_gain."""
    fid, title, ref = "lmpc_command_interface", "LMPC command interface and plant gain are one unit system", "T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2 (2026-11-10)"
    try:
        from tools.lmpc_plant_gain import arc_plant_gain, INTERFACE_BAND, LEFF_BAND, WRITER_BAND, WHEEL_DEG, UNITY_MAX_DEG, CAMERA_SENT, QP_OUTPUT
    except Exception as exc:  # pragma: no cover
        return _finding(fid, title, "SKIP", f"helper unavailable: {exc!r}", motivated_by=ref)
    fields = [QP_OUTPUT, CAMERA_SENT, "vehicle/steering_input", WHEEL_DEG, UNITY_MAX_DEG, "control/curvature_map_abs", "control/regime"]
    missing = [k for k in (WHEEL_DEG, UNITY_MAX_DEG, CAMERA_SENT) if k not in f]
    if missing:
        return _skip(fid, title, missing, ref)
    r = arc_plant_gain(f)
    if not r.get("present") or r["verdict"] in ("absent", "no_arc_frames"):
        return _finding(fid, title, "SKIP", "no LMPC arc frames (the three ratios are measured on arcs)", value={"verdict": r.get("verdict")}, fields=fields, motivated_by=ref)
    arms = r["arms"]
    value = {"verdict": r["verdict"], "output_units": arms["output_units"], "plant_gain_model": arms["plant_gain_model"],
             "model_dc_leff_m": round(arms["model_dc_leff_m"], 3), "actuator_gain_ratio": arms["actuator_gain_ratio"], "qp_source": r["qp_source"],
             "interface_ratio": None if not np.isfinite(r["interface_ratio"]) else round(r["interface_ratio"], 3),
             "implied_leff_m": None if not np.isfinite(r["implied_leff_m"]) else round(r["implied_leff_m"], 3),
             "leff_ratio": None if not np.isfinite(r["leff_ratio"]) else round(r["leff_ratio"], 3),
             "writer_cmd_ratio": None if not np.isfinite(r["writer_cmd_ratio"]) else round(r["writer_cmd_ratio"], 3),
             "plant_dc_gain": None if not np.isfinite(r["plant_dc_gain"]) else round(r["plant_dc_gain"], 3),
             "stretches": [{k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else (None if isinstance(v, float) else v))
                            for k, v in s.items() if k in ("t0_s", "t1_s", "kappa_map", "speed_mps", "wheel_deg", "implied_leff_m", "leff_ratio",
                                                            "interface_ratio", "writer_cmd_ratio", "heading_bias_deg", "at_car_mean")} for s in r["stretches"]]}
    thr = f"interface {INTERFACE_BAND}, L_eff ratio {LEFF_BAND}, writer ratio {WRITER_BAND}"
    if r["verdict"] == "model_matches_plant":
        return _finding(fid, title, "PASS", f"interface {r['interface_ratio']:.3f}, implied L_eff {r['implied_leff_m']:.2f} m vs model {arms['model_dc_leff_m']:.2f} "
                        f"(ratio {r['leff_ratio']:.2f}), writers {r['writer_cmd_ratio']:.2f} [{r['qp_source']}]", value=value, threshold=thr, fields=fields, motivated_by=ref)
    parts = []
    if "interface" in r["verdict"]:
        parts.append(f"the sent command is {r['interface_ratio']:.2f}× the QP output (control.lateral.max_steering applied to the LMPC; mpc_output_units {arms['output_units']})")
    if "plant_leff" in r["verdict"]:
        parts.append(f"the plant holds the arc with L_eff {r['implied_leff_m']:.2f} m while the model's DC wheelbase is {arms['model_dc_leff_m']:.2f} (ratio {r['leff_ratio']:.2f})")
    if "writer_split" in r["verdict"]:
        parts.append(f"the inter-frame writer commands {r['writer_cmd_ratio']:.2f}× the camera writer at the same state (actuator state fed in a unit the model does not expect)")
    return _finding(fid, title, "WARN", "; ".join(parts) + " — plant constants and the interface, never q_lat / mpc_actuator_gain_ratio as a knob",
                    value=value, threshold=thr, fields=fields, motivated_by=ref)


GT_CURVATURE_MAP_STRAIGHT_BAND = 0.004   # 2026-11-13: |κ_GT| on a frame the map calls straight (κ_map < 0.0005); hill's grade transitions read −0.018
GT_CURVATURE_ARC_BOUNDARY_S = 1.5        # a window this close to a map-κ step is the map's at-car sample lagging the GT by one sample, not an artefact


def gt_curvature_windows(f: h5py.File) -> Dict[str, Any]:
    """The windows `check_gt_curvature_vs_map` classifies, with frame indices, for the PhilViz consumers (issue / triage / layer-health flag).
    Returns {"horizontal": bool, "grade": [...], "arc_boundary": [...], "n_straight": int}; each window: t0, t1, kmin, kmax, odo, n, frames (a, b)."""
    need = ["ground_truth/path_curvature", "control/curvature_map_abs", "vehicle/unity_time"]
    if any(k not in f for k in need):
        return {"horizontal": False, "grade": [], "arc_boundary": [], "n_straight": 0, "n_frames": 0, "available": False}
    kgt = np.asarray(f["ground_truth/path_curvature"][:], dtype=float); kmap = np.asarray(f["control/curvature_map_abs"][:], dtype=float)
    ut = np.asarray(f["vehicle/unity_time"][:], dtype=float); t = ut - ut[0]
    v = np.asarray(f["vehicle/speed"][:], dtype=float) if "vehicle/speed" in f else None
    odo = np.concatenate([[0.0], np.cumsum(v[:-1] * np.diff(ut))]) if v is not None and len(v) == len(ut) else None   # no odometer field: integrate speed on unity_time
    grade = np.asarray(f["vehicle/road_grade"][:], dtype=float) if "vehicle/road_grade" in f else None
    arm = f["vehicle/path_curvature_horizontal_projection"][:] if "vehicle/path_curvature_horizontal_projection" in f else None
    horizontal = bool(arm is not None and len(arm) and int(np.nanmax(np.asarray(arm, dtype=float))) == 1)
    gen = "horizontal (plan-view, player ≥ 2026-11-13)" if horizontal else "legacy 3-D formula (pre-2026-11-13 player)"
    straight = (kmap < 0.0005) & (t > 5.0)
    bad = straight & (np.abs(kgt) > GT_CURVATURE_MAP_STRAIGHT_BAND)
    idx = np.where(bad)[0]
    n_straight = int(straight.sum())
    # map-κ step times (an arc boundary): any frame where κ_map changes by > 1e-4
    step_t = t[1:][np.abs(np.diff(kmap)) > 1e-4] if len(kmap) > 1 else np.array([])
    grade_w, boundary_w = [], []
    if len(idx):
        for r in np.split(idx, np.where(np.diff(idx) > 3)[0] + 1):
            a, b = int(r[0]), int(r[-1])
            near_step = bool(len(step_t)) and bool(np.any(np.abs(step_t - t[a]) <= GT_CURVATURE_ARC_BOUNDARY_S) or np.any(np.abs(step_t - t[b]) <= GT_CURVATURE_ARC_BOUNDARY_S))
            # An arc-boundary window is the GT's 3 m window straddling an arc start/end while the map's at-car κ has already stepped: |κ_GT| is bounded by
            # the adjacent arc's κ. The artefact exceeds it (hill: 0.0177 on a straight 19 m before an R100 arc; the 7.9 s window is 110 m from any arc),
            # so the bound — not the grade — separates the two: hill's second arc EXITS coincide with a grade transition (odo 319 / 555 m) and are boundaries.
            near_m = (t >= t[a] - GT_CURVATURE_ARC_BOUNDARY_S) & (t <= t[b] + GT_CURVATURE_ARC_BOUNDARY_S)
            arc_kappa_near = float(kmap[near_m].max()) if near_m.any() else 0.0
            bounded_by_arc = float(np.abs(kgt[r]).max()) <= 1.1 * arc_kappa_near + 1e-6
            grade_changes = bool(grade is not None and (np.abs(grade[max(0, a - 2):b + 3].max() - grade[max(0, a - 2):b + 3].min()) > 1e-4))
            w = {"t0": float(t[a]), "t1": float(t[b]), "kmin": float(kgt[r].min()), "kmax": float(kgt[r].max()), "odo": float(odo[a]) if odo is not None else None, "n": int(len(r)),
                 "frames": (a, b), "grade_changes": grade_changes, "near_map_step": near_step}
            (boundary_w if (near_step and bounded_by_arc) else grade_w).append(w)
    return {"horizontal": horizontal, "grade": grade_w, "arc_boundary": boundary_w, "n_straight": n_straight, "n_frames": int(len(idx)), "available": True}


def check_gt_curvature_vs_map(f: h5py.File) -> Dict[str, Any]:
    """`ground_truth/path_curvature` (Unity GetPathCurvature at the car) against `control/curvature_map_abs` on frames the MAP calls straight
    (T-GT-PATH-CURVATURE-GRADE-ARTEFACT, 2026-11-13). The legacy 3-D formula read a grade ramp's PITCH change as curvature: on hill_highway −0.004 … −0.018
    (an R56 right-hander, negative on the climb AND the descent) for ~1 s on every 5 m grade-transition straight, and the production steady-sideslip model
    scheduled +1.5–1.7° of false heading state on it (a +0.03 right steer, 0.12 m pre-arc drift). The rebuilt player (2026-11-13) measures the plan-view
    curvature and records `vehicle/path_curvature_horizontal_projection` = 1.
    Windows are classified: GRADE (the road grade changes inside the window — the artefact) vs ARC-BOUNDARY (within GT_CURVATURE_ARC_BOUNDARY_S of a map-κ
    step: the map's at-car κ is one sample behind the GT at an arc start — hairpin / s_loop / mixed show these; information, not a defect).
    Legacy player + grade windows → WARN (known, pre-rebuild); horizontal player + grade windows → FAIL (the writer regressed); none → PASS."""
    fid, title, ref = "gt_curvature_vs_map", "GT path curvature agrees with the map on straights", "T-GT-PATH-CURVATURE-GRADE-ARTEFACT (2026-11-13)"
    need = ["ground_truth/path_curvature", "control/curvature_map_abs", "vehicle/unity_time"]
    if any(k not in f for k in need):
        return _skip(fid, title, [k for k in need if k not in f], ref)
    W = gt_curvature_windows(f)
    horizontal, grade_w, boundary_w, n_straight, idx = W["horizontal"], W["grade"], W["arc_boundary"], W["n_straight"], range(W["n_frames"])
    gen = "horizontal (plan-view, player ≥ 2026-11-13)" if horizontal else "legacy 3-D formula (pre-2026-11-13 player)"
    def _desc(ws):
        return "; ".join(f"t {w['t0']:.1f}–{w['t1']:.1f} s κ_GT {w['kmin']:+.4f}…{w['kmax']:+.4f}" + (f" @ {w['odo']:.0f} m" if w["odo"] is not None else "") for w in ws[:5])
    value = {"generation": "horizontal" if horizontal else "legacy_3d", "n_frames": int(len(idx)), "n_grade_windows": len(grade_w), "n_arc_boundary_windows": len(boundary_w),
             "max_abs_kappa_gt_grade": float(max((abs(w["kmin"]) for w in grade_w), default=0.0) if grade_w else 0.0)}
    if not grade_w:
        return _finding(fid, title, "PASS", f"{gen}: {len(idx)} of {n_straight} map-straight frames with |κ_GT| > {GT_CURVATURE_MAP_STRAIGHT_BAND}"
                        + (f"; {len(boundary_w)} arc-boundary window(s) (map at-car κ one sample behind the GT — information): {_desc(boundary_w)}" if boundary_w else ""),
                        value=value, fields=need, motivated_by=ref)
    sev = "FAIL" if horizontal else "WARN"
    tail = ("  ← the plan-view player must read 0 on a grade ramp: the GT writer regressed" if horizontal
            else "  ← pre-rebuild 3-D curvature: every κ-scheduled term (slip model, lead, FF) inherits it; rebuild the player (T-GT-PATH-CURVATURE-GRADE-ARTEFACT)")
    return _finding(fid, title, sev, f"{gen}: {len(grade_w)} GRADE window(s) with |κ_GT| > {GT_CURVATURE_MAP_STRAIGHT_BAND} while the map reads 0: {_desc(grade_w)}"
                    + (f"; plus {len(boundary_w)} arc-boundary window(s) not counted" if boundary_w else "") + tail,
                    value=value, fields=need + ["vehicle/road_grade", "vehicle/path_curvature_horizontal_projection"], motivated_by=ref)


HEADING_LEAD_ARC_BAND_DEG = 0.10   # 2026-11-13 PM: course_yaw_lead's lead term on a SETTLED arc (ψ̇ = 0 by construction)


HEADING_LEAD_CONFLICT_DEG = 0.30     # 2026-11-13 evening (stage 1c): a lead term this large, OPPOSING the upcoming arc's turn in the 1.5 s before its κ step, fights the QP's pre-steer
HEADING_LEAD_CONFLICT_FRAMES = 5     # the at-car lead read ~15 such frames at −1.5…−2.9° before hill's C1; the extrapolated reference reads ≤ 2
HEADING_LEAD_PRESTEER_WINDOW_S = 1.5
HEADING_LEAD_KBAR_TOL_FRAC = 0.5     # κ̄ recorded vs κ̄ recomputed from the recording's own κ_ref (the QP's signed map + path κ at the car) over the next v·T: |Δ| ≤ this × max|κ| + 2e-4 — the writer samples the horizon from 1 m ahead and the window is 2.5–6 m, so a frame at a step may differ by a third of it; an at-car writer differs by the WHOLE step on 6 of 9 window frames before every step
HEADING_LEAD_KBAR_BAD_FRAC = 0.005   # FAIL when more than 0.5 % of LMPC frames break it (an at-car writer breaks ~6 of 9 frames before EVERY κ step)


def heading_lead_analysis(f: h5py.File) -> Dict[str, Any]:
    """Everything the course_yaw_lead consumers judge, computed once (lint `lmpc_heading_lead`, PhilViz issue / triage metric / layer-health flag,
    analyze §26). Returns: mode, reference (path_extrapolated | at_car | n/a), available, arc_bias_deg / arc_p95_deg / arc_frames (the lead on settled
    LMPC arcs — 0 by construction), entries (one per map-κ step: t_step, turn sign, conflict frames, worst term, frames (a, b) of the conflict window),
    conflict_frames (total), conflict_mask (per frame), manoeuvre_frames (opposing frames inside a lane-change window — counted apart, never a
    conflict), kbar (the κ̄ contract on the extrapolated arm: p99_abs_diff, tol, status pass|fail|n/a)."""
    out: Dict[str, Any] = {"available": False, "mode": "", "reference": "n/a", "entries": [], "conflict_frames": 0, "conflict_mask": None, "manoeuvre_frames": 0,
                           "arc_bias_deg": float("nan"), "arc_p95_deg": float("nan"), "run_p95_deg": float("nan"), "arc_frames": 0,
                           "kbar": {"status": "n/a", "p99_abs_diff": float("nan"), "tol": float("nan")}}
    cfg = read_snapshot(f) or {}
    mpc = ((cfg.get("trajectory") or {}).get("mpc") or {})
    out["mode"] = str(mpc.get("mpc_heading_error_source", "") or "")
    if out["mode"] != "course_yaw_lead":
        return out
    need = ["control/mpc_heading_lead_term_rad", "control/curvature_map_abs", "control/regime", "vehicle/unity_time", "vehicle/speed", GT_CURVATURE]
    if any(k not in f for k in need):
        return out
    has_kbar = "control/mpc_heading_lead_kappa_bar" in f
    out["reference"] = str(mpc.get("mpc_heading_lead_reference", "path_extrapolated" if has_kbar else "at_car") or "at_car")
    out["available"] = True
    term = np.degrees(np.asarray(f["control/mpc_heading_lead_term_rad"][:], dtype=float)); k = np.asarray(f["control/curvature_map_abs"][:], dtype=float)
    regime = np.asarray(f["control/regime"][:], dtype=float); ut = np.asarray(f["vehicle/unity_time"][:], dtype=float); t = ut - ut[0]
    v = np.asarray(f["vehicle/speed"][:], dtype=float); kgt = np.asarray(f[GT_CURVATURE][:], dtype=float)
    kpath = np.asarray(f["control/lane_change_curvature_ref"][:], dtype=float) if "control/lane_change_curvature_ref" in f else np.zeros_like(kgt)
    n = len(k)
    # (i) settled LMPC arcs: the lead averages 0 there (ψ̇ = 0 on a settled arc)
    i = 0; mask = np.zeros(n, dtype=bool)
    while i < n:
        j = i
        while j + 1 < n and abs(k[j + 1] - k[i]) < 1e-4:
            j += 1
        if t[j] - t[i] >= 4.0 and k[i] >= 0.002:
            mask |= (t >= t[i] + 1.5) & (t <= t[j] - 1.5) & (regime == 1)
        i = j + 1
    out["arc_frames"] = int(mask.sum())
    if mask.sum() >= 20:
        out["arc_bias_deg"] = float(np.nanmean(term[mask])); out["arc_p95_deg"] = float(np.nanpercentile(np.abs(term[mask]), 95))
    out["run_p95_deg"] = float(np.nanpercentile(np.abs(term[np.isfinite(term)]), 95)) if np.isfinite(term).any() else float("nan")
    # (ii) arc ENTRIES: in the pre-steer window before a map-κ step the lead must not oppose the turn (the at-car reference's signature). 2026-11-22: a
    # frame inside a lane-change manoeuvre window is counted apart — there the yaw rate is the change's own settle, not the QP's pre-steer (L3d: the
    # first change ends 2.2 s before the R500 entry and its heading decay read as 6 "conflict" frames on a path_extrapolated run)
    conflict = np.zeros(n, dtype=bool); entries = []; manoeuvre = np.zeros(n, dtype=bool)
    try:
        try:
            from tools.lane_change_analysis import window_mask as _lcwm
        except ImportError:  # pragma: no cover
            from lane_change_analysis import window_mask as _lcwm  # type: ignore
        _m = np.asarray(_lcwm(f, n), dtype=bool)[:n]; manoeuvre[:len(_m)] = _m
    except Exception:  # pragma: no cover
        pass
    steps = np.where((k[1:] >= 0.002) & (k[:-1] < 0.001))[0] + 1
    for s_ in steps:
        after = (t >= t[s_]) & (t <= t[s_] + 1.0)
        turn = float(np.sign(np.nanmean(kgt[after]))) if after.any() and np.isfinite(kgt[after]).any() else 0.0
        if turn == 0.0:
            continue
        w = (t >= t[s_] - HEADING_LEAD_PRESTEER_WINDOW_S) & (t < t[s_]) & (regime == 1)
        opposing = w & np.isfinite(term) & (term * turn < 0) & (np.abs(term) > HEADING_LEAD_CONFLICT_DEG)
        c = opposing & ~manoeuvre
        conflict |= c
        idx = np.where(w)[0]
        entries.append({"t_step": round(float(t[s_]), 2), "turn": "left" if turn > 0 else "right", "kappa": round(float(k[s_]), 4),
                        "conflict_frames": int(c.sum()), "worst_term_deg": round(float(term[c][np.argmax(np.abs(term[c]))]), 3) if c.any() else 0.0,
                        "frames": (int(idx[0]), int(idx[-1])) if len(idx) else (int(s_), int(s_)),
                        "manoeuvre_frames": int((opposing & manoeuvre).sum()), "lmpc": bool(regime[s_] == 1)})
    out["entries"] = entries; out["conflict_frames"] = int(conflict.sum()); out["conflict_mask"] = conflict
    out["manoeuvre_frames"] = int(sum(e["manoeuvre_frames"] for e in entries))
    # (iii) the κ̄ writer contract (extrapolated arm): the recorded κ̄ equals the mean of the recording's own κ (GT at car + lane-change path) over the next v·T
    if has_kbar and out["reference"] == "path_extrapolated" and "control/mpc_heading_lead_T_s" in f:
        kb = np.asarray(f["control/mpc_heading_lead_kappa_bar"][:], dtype=float); T = np.asarray(f["control/mpc_heading_lead_T_s"][:], dtype=float)
        dt = np.diff(ut, prepend=ut[0]); dt = np.where((dt > 0) & (dt < 1.0), dt, 0.0); s_odo = np.cumsum(v * dt)
        # the series the writer averages: the QP's signed κ_ref at the car (= the map on the stack's own odometer + the lane-change path, recorded +right →
        # negated); the GT κ at the car (+ path) only when that field is absent — the GT's chord ramps over ±1.5 m and its arc exits sit 3–4 m after the map's
        if "control/mpc_kappa_ref" in f:
            ksum = -np.asarray(f["control/mpc_kappa_ref"][:], dtype=float)
        else:
            ksum = kgt + kpath
        lm = (regime == 1) & (v > 5.0) & np.isfinite(kb) & np.isfinite(T) & np.isfinite(ksum)
        diffs = []
        for i_ in np.where(lm)[0]:
            ds = max(float(v[i_] * T[i_]), 0.05); j_ = i_
            while j_ + 1 < n and s_odo[j_ + 1] - s_odo[i_] <= ds:
                j_ += 1
            diffs.append(abs(float(np.mean(ksum[i_:j_ + 1])) - float(kb[i_])))
        if len(diffs) >= 20:
            tol = HEADING_LEAD_KBAR_TOL_FRAC * float(np.nanmax(np.abs(ksum[lm]))) + 2e-4
            p99 = float(np.percentile(diffs, 99)); bad = float(np.mean(np.asarray(diffs) > tol))
            out["kbar"] = {"status": "pass" if bad <= HEADING_LEAD_KBAR_BAD_FRAC else "fail", "p99_abs_diff": p99, "bad_frac": bad, "tol": tol, "n": len(diffs)}
    return out


def check_lmpc_heading_lead(f: h5py.File) -> Dict[str, Any]:
    """`mpc_heading_error_source: course_yaw_lead` (T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING, 2026-11-13): the LMPC heading state is the course error
    plus T(v)·LP(ψ̇). Three agreements (`heading_lead_analysis`): (i) on a SETTLED LMPC arc ψ̇ = 0 by construction → the recorded lead's MEAN must be
    ≈ 0 (WARN beyond HEADING_LEAD_ARC_BAND_DEG: the κ the helper read ≠ the car's yaw rate / v); (ii) stage 1c — in the 1.5 s before a map-κ step
    the lead must not OPPOSE the upcoming turn above HEADING_LEAD_CONFLICT_DEG on more than HEADING_LEAD_CONFLICT_FRAMES frames (the at-car
    reference read the QP's preview-driven pre-steer as a heading-error rate and fought it: hill entries 4×, lane-change path error 2× on the 11-13
    gate) → WARN; frames inside a lane-change manoeuvre window are reported, not judged (the change's settle is the lane-change gate's); (iii) on the `path_extrapolated` arm the recorded κ̄ must equal the recording's own κ averaged over the next v·T → FAIL (the writer
    stopped reading the horizon). SKIP unless the arm is course_yaw_lead and the fields are recorded."""
    fid, title, ref = "lmpc_heading_lead", "course_yaw_lead: the lead is ≈ 0 on settled arcs, does not fight the pre-steer, and reads κ̄ over the next v·T", "T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING (2026-11-13; stage 1c evening)"
    a = heading_lead_analysis(f)
    if a["mode"] != "course_yaw_lead":
        return _finding(fid, title, "SKIP", f"heading state {a['mode'] or 'unknown'} (the lead exists only in course_yaw_lead)", motivated_by=ref)
    if not a["available"]:
        return _finding(fid, title, "SKIP", "lead term / curvature / regime / speed fields absent", motivated_by=ref)
    fields = ["control/mpc_heading_lead_term_rad", "control/mpc_heading_lead_T_s", "control/mpc_heading_lead_kappa_bar", "control/curvature_map_abs", GT_CURVATURE]
    value = {"reference": a["reference"], "arc_bias_deg": a["arc_bias_deg"], "arc_p95_deg": a["arc_p95_deg"], "run_p95_deg": a["run_p95_deg"], "arc_frames": a["arc_frames"],
             "entries": a["entries"], "conflict_frames": a["conflict_frames"], "manoeuvre_frames": a["manoeuvre_frames"], "kbar": a["kbar"]}
    worst_entry = max(a["entries"], key=lambda e: e["conflict_frames"]) if a["entries"] else None
    parts = [f"reference {a['reference']}"]
    if a["arc_frames"] >= 20:
        parts.append(f"settled-arc lead mean {a['arc_bias_deg']:+.3f}° (band ±{HEADING_LEAD_ARC_BAND_DEG}°), |·| p95 {a['arc_p95_deg']:.3f}° on {a['arc_frames']} frames")
    else:
        parts.append("no settled LMPC arc ≥ 4 s")
    parts.append(f"entries {len(a['entries'])}: pre-steer conflict frames {a['conflict_frames']}" + (f" (worst @ {worst_entry['t_step']} s: {worst_entry['conflict_frames']} frames, term {worst_entry['worst_term_deg']:+.2f}° against a {worst_entry['turn']} turn)" if worst_entry and worst_entry["conflict_frames"] else ""))
    if a["manoeuvre_frames"]:
        parts.append(f"{a['manoeuvre_frames']} opposing frame(s) inside a lane-change window not judged (the change's own settle — read the lane-change gate)")
    kb = a["kbar"]
    if kb["status"] != "n/a":
        parts.append(f"κ̄ contract: {100 * kb.get('bad_frac', 0.0):.1f} % of {kb.get('n', 0)} LMPC frames beyond tol {kb['tol']:.5f} (p99 |Δ| {kb['p99_abs_diff']:.5f})")
    parts.append(f"whole run lead p95 {a['run_p95_deg']:.3f}°")
    if kb["status"] == "fail":
        return _finding(fid, title, "FAIL", "; ".join(parts) + "  ← the recorded κ̄ is not the mean path κ over the next v·T: the lead's writer stopped reading the horizon / path",
                        value=value, threshold=f"≤ {100 * HEADING_LEAD_KBAR_BAD_FRAC:.1f} % of LMPC frames with |κ̄_rec − κ̄_exp| > {HEADING_LEAD_KBAR_TOL_FRAC}·max|κ| + 2e-4", fields=fields, motivated_by=ref)
    if worst_entry is not None and worst_entry["conflict_frames"] > HEADING_LEAD_CONFLICT_FRAMES:
        return _finding(fid, title, "WARN", "; ".join(parts) + "  ← the lead opposes the upcoming turn during the QP's pre-steer "
                        + ("(the at-car reference's signature; set mpc_heading_lead_reference path_extrapolated)" if a["reference"] == "at_car"
                           else "(the reference is already path_extrapolated — not the at-car signature: find the yaw source in that window before touching the lead)"),
                        value=value, threshold=f"≤ {HEADING_LEAD_CONFLICT_FRAMES} frames with |term| > {HEADING_LEAD_CONFLICT_DEG}° against the turn in the {HEADING_LEAD_PRESTEER_WINDOW_S} s before a κ step", fields=fields, motivated_by=ref)
    if a["arc_frames"] >= 20 and abs(a["arc_bias_deg"]) > HEADING_LEAD_ARC_BAND_DEG:
        return _finding(fid, title, "WARN", "; ".join(parts) + "  ← ψ̇ ≠ 0 on average on a settled arc: the κ̄ the helper read ≠ the car's yaw rate / v",
                        value=value, threshold=f"|mean lead| ≤ {HEADING_LEAD_ARC_BAND_DEG}° on settled LMPC arcs", fields=fields, motivated_by=ref)
    if a["arc_frames"] < 20 and not a["entries"]:
        return _finding(fid, title, "SKIP", "; ".join(parts) + " — nothing to judge (no settled arc, no entry)", value=value, fields=fields, motivated_by=ref)
    return _finding(fid, title, "PASS", "; ".join(parts), value=value, fields=fields, motivated_by=ref)


MAP_ODOMETER_WARN_M = 1.0    # 2026-11-13 (T-MAP-ODOMETER-LEADS-GT): the stack's map station vs the ground truth's at a κ step; the legacy integrator read +2.6 / +2.8 / +5.2 m on hill
GT_STATION, GT_STATION_ARM_TRAFFIC, GT_STATION_ARM_EGO, TA_STATION = ("vehicle/gt_station_m", "vehicle/gt_station_projection_traffic", "vehicle/gt_station_projection_ego",
                                                                      "vehicle/traffic_actor_station_m")
GT_STATION_GAP_RESIDUAL_QUANTISED = 0.15   # × sample spacing. 2026-11-16: a gap's high-passed residual vs its integrated closing speed reads 0.38–0.42 × spacing on the
GT_STATION_GAP_RESIDUAL_CONTINUOUS = 0.08  # nearest-vertex station (two uniform ends: 1/√6 = 0.408) and 0.008–0.043 on the segment projection (L3d, both players)
GT_STATION_HEADING_HOLD_QUANTISED = 0.15   # share of constant-κ frames whose road heading did not turn (nearest vertex: 1 − v·dt/spacing; projection: ≈ 0)
GT_STATION_HEADING_HOLD_CONTINUOUS = 0.05
MAP_ODOMETER_FAIL_M = 3.0    # on the corrected arm a step this far off means the integrator regressed (the correction leaves ≤ 0.5 m)


def _sample_spacing(f: h5py.File) -> float:
    try:
        from tools.gt_station_replay import spacing_for_track
    except ImportError:  # pragma: no cover - import layout
        try:
            from gt_station_replay import spacing_for_track  # type: ignore
        except ImportError:
            return 1.0
    return spacing_for_track(_track_id(f))


def _plan_view_excess(f: h5py.File, station_3d_m: float) -> float:
    try:
        from tools.gt_station_replay import plan_view_excess_m
    except ImportError:  # pragma: no cover - import layout
        try:
            from gt_station_replay import plan_view_excess_m  # type: ignore
        except ImportError:
            return 0.0
    return plan_view_excess_m(_track_id(f), station_3d_m)


def map_odometer_offsets(f: h5py.File) -> Dict[str, Any]:
    """Per κ step of the stack's map (`control/curvature_map_abs`, the map κ at the car on the odometer's station, written on every frame): the odometer's
    station where the recorded GT κ crosses the step's half level (the plan-view chord ramps symmetric about the true station) minus the map step's station —
    positive = the odometer runs AHEAD of the truth (the legacy integrator on a left arc at e = +1.8 m). Returns {"available", "corrected" (arm), "steps": [{t_map, station_map, station_gt, offset_m, frames}], "max_abs_offset_m"} for the lint,
    the PhilViz issue / triage metric / layer-health flag and analyze §24."""
    out: Dict[str, Any] = {"available": False, "corrected": None, "steps": [], "max_abs_offset_m": float("nan")}
    need = ["control/curvature_map_abs", GT_CURVATURE, "control/velocity_profile_station_m", "vehicle/unity_time"]
    if any(k not in f for k in need):
        return out
    cfg = read_snapshot(f) or {}
    traj = (cfg.get("trajectory") or {})
    if "map_odometer_lane_offset_correction" in traj:
        out["corrected"] = bool(traj.get("map_odometer_lane_offset_correction"))
    elif "control/map_odometer_correction_m" in f:
        # the arm from the recorded correction itself (the 2026-11-13 19:47–20:15 gate runs predate the snapshot allow-list entry)
        _corr = np.asarray(f["control/map_odometer_correction_m"][:], dtype=float)
        out["corrected"] = bool(np.isfinite(_corr).any() and np.nanmax(np.abs(_corr)) > 0.01)
    else:
        out["corrected"] = None
    # the camera writer's map κ at the car (unsigned, written on every frame — Stanley's too) on the odometer's station, vs |GT κ|
    kref = np.abs(np.asarray(f["control/curvature_map_abs"][:], dtype=float)); kgt = np.abs(np.asarray(f[GT_CURVATURE][:], dtype=float))
    st = np.asarray(f["control/velocity_profile_station_m"][:], dtype=float); ut = np.asarray(f["vehicle/unity_time"][:], dtype=float); t = ut - ut[0]
    if not (np.isfinite(kref).any() and np.isfinite(st).any()):
        return out
    out["available"] = True
    n = len(t); edges = np.where(np.abs(np.diff(kref)) > 0.002)[0] + 1
    steps = []
    last_t = -10.0
    for e in edges:
        if t[e] - last_t < 0.5:            # one edge per step (a soft map ramp spans a few frames)
            continue
        last_t = t[e]
        k0, k1 = kref[e - 1], kref[e]; half = 0.5 * (k0 + k1); up = k1 > k0
        w = np.where((t > t[e] - 2.0) & (t < t[e] + 2.0))[0]
        if len(w) < 3:
            continue
        w = w[:-1]
        cross = [i for i in w if ((kgt[i] < half <= kgt[i + 1]) if up else (kgt[i] >= half > kgt[i + 1]))]
        if not cross:
            continue
        i = min(cross, key=lambda i_: abs(t[i_] - t[e]))
        # linear interpolation of the station at the exact half-level crossing
        frac = (half - kgt[i]) / (kgt[i + 1] - kgt[i]) if kgt[i + 1] != kgt[i] else 0.0
        s_gt = float(st[i] + frac * (st[i + 1] - st[i]))
        s_map = 0.5 * float(st[e - 1] + st[e])                       # the map edge lies between the two frames
        # offset = where the odometer says the car is when the car is truly at the map station − that station: + = the odometer runs AHEAD of the truth
        steps.append({"t_map": round(float(t[e]), 2), "station_map": round(s_map, 1), "station_gt": round(s_gt, 1), "offset_m": round(float(s_gt - s_map), 2),
                      "kappa_from": round(float(k0), 4), "kappa_to": round(float(k1), 4), "frames": (int(min(e, i)), int(max(e, i + 1)))})
    out["steps"] = steps
    if steps:
        out["max_abs_offset_m"] = float(max(abs(s_["offset_m"]) for s_ in steps))
    if GT_STATION in f and SPEED in f:
        # the GT station itself (players since 2026-11-16): odometer − station on every moving frame of the FIRST lap (both wrap, at different frames)
        gs = np.asarray(f[GT_STATION][:], dtype=float); v = np.asarray(f[SPEED][:], dtype=float); m_ = min(len(gs), len(st), len(v))
        wraps = np.flatnonzero((np.diff(gs[:m_]) < -10.0) | (np.diff(st[:m_]) < -10.0))
        lap = np.arange(m_) < (wraps[0] if len(wraps) else m_)
        ok = lap & (v[:m_] > 2.0) & (gs[:m_] >= 0.0) & np.isfinite(st[:m_])
        if ok.sum() >= 100:
            # Unity's station is the 3-D path length (TrackBuilder sums Vector3 steps); the map and the odometer are PLAN-VIEW (a YAML `length` is
            # horizontal). Compare like with like: each GT increment × 1/√(1 + grade²) (2026-11-21 — on I-79's 3.5 % climb the raw difference reached
            # −1.4 m over 4.4 km and WARNed every corridor run; flat tracks are unchanged, grade 0).
            gs_cmp = gs[:m_].copy(); start_excess = 0.0
            if "vehicle/road_grade" in f:
                gr = np.asarray(f["vehicle/road_grade"][:m_], dtype=float)
                if len(gr) == m_ and np.isfinite(gr).all() and np.abs(gr).max() > 0.0:
                    # the FIRST station is 3-D as well: a start deep into a graded track already carries the slope's excess (2026-11-25 — 0.95 m at
                    # 2971 m of I-79 km 37, 0.01 m at a file start, so only a moved start read it; a standing one WARNed). From the rebuilt centre-line.
                    j0 = int(np.argmax(gs[:m_] >= 0.0))
                    start_excess = _plan_view_excess(f, float(gs[j0]))
                    dgs = np.diff(gs[:m_]); dgs = np.where(lap[1:] & (dgs > -10.0), dgs, 0.0); dgs[:j0] = 0.0
                    gs_cmp = (gs[j0] - start_excess) + np.concatenate([[0.0], np.cumsum(dgs / np.sqrt(1.0 + gr[1:] ** 2))])
            d = st[:m_][ok] - gs_cmp[ok]
            # a nearest-vertex station is itself ± half a sample spacing from the truth: the bars widen by that much unless the ego arm is on
            ego_arm = GT_STATION_ARM_EGO in f and len(f[GT_STATION_ARM_EGO]) and float(np.median(f[GT_STATION_ARM_EGO][:])) >= 0.5
            # first_m = the difference on the first moving frame: an offset that is already there is the SEED's, one that grows is the increments'
            out["direct"] = {"frames": int(ok.sum()), "median_m": round(float(np.median(d)), 2), "p99_abs_m": round(float(np.percentile(np.abs(d), 99)), 2),
                             "first_m": round(float(d[0]), 2), "drift_m": round(float(d[-1] - d[0]), 2), "start_plan_view_excess_m": round(start_excess, 2),
                             "reference_quantisation_m": 0.0 if ego_arm else 0.5 * _sample_spacing(f)}
    return out


def check_map_odometer_vs_gt(f: h5py.File) -> Dict[str, Any]:
    """The stack's map station (the dead-reckoned odometer every map lookup uses) agrees with the ground truth's at every κ step
    (T-MAP-ODOMETER-LEADS-GT, 2026-11-13). The legacy integrator summed the CAR's path length while the map's stations are the centreline's, so a car
    1.8 m right of the centreline ran (1 + κ·e) = +1.8 % per metre of a left arc: hill +2.6 / +2.8 / +5.2 m at its κ steps, s_loop / hairpin ±3 m.
    Legacy arm (key absent / false): WARN above MAP_ODOMETER_WARN_M (known); corrected arm: WARN > 1 m, FAIL > MAP_ODOMETER_FAIL_M (the integrator regressed).
    SKIP without a locatable step (sweeping / highway: κ ≤ 0.0033)."""
    fid, title, ref = "map_odometer_vs_gt", "map odometer station = the ground truth's at every κ step (ds/(1 + κ·e))", "T-MAP-ODOMETER-LEADS-GT (2026-11-13)"
    r = map_odometer_offsets(f)
    if not r["available"]:
        return _finding(fid, title, "SKIP", "map κ / GT κ / station fields absent", motivated_by=ref)
    arm = {None: "legacy (key absent)", False: "legacy (false)", True: "corrected"}[r["corrected"]]
    direct = r.get("direct")
    direct_txt = (f"; odometer − recorded GT station on {direct['frames']} first-lap frames: median {direct['median_m']:+.2f} m, |Δ| p99 {direct['p99_abs_m']:.2f} m"
                  + (f" (the start station in plan view: −{direct['start_plan_view_excess_m']:.2f} m)" if direct.get("start_plan_view_excess_m", 0.0) >= 0.05 else "")
                  if direct else "")
    fields = ["control/velocity_profile_station_m", "control/curvature_map_abs", GT_CURVATURE, "control/track_odometer_raw_m", "control/map_odometer_correction_m"]
    # T-START-DISTANCE-ODOMETER-SEED (2026-11-23): a launch with `--start-distance 62` moved the car and not the stack's odometer — −52 m on the first frame, the
    # same −52 m 4.5 km later, reported as "the integrator regressed". An offset that is whole on the first moving frame names the seed.
    seed_txt = ""
    if direct and abs(direct["first_m"]) > MAP_ODOMETER_FAIL_M + direct["reference_quantisation_m"]:
        seed_txt = (f"  ← {direct['first_m']:+.1f} m on the first moving frame and {direct['drift_m']:+.1f} m more by the last: the odometer's SEED is the writer, "
                    "not its increments — the car did not start at the track YAML's start_distance (trajectory.map_odometer_seed_source: gt_station_first_frame)")
    if not r["steps"]:
        if not direct:
            return _finding(fid, title, "SKIP", "no κ step ≥ 0.002 with a locatable GT crossing (a straight or soft-arc track)", value=r, motivated_by=ref)
        # no κ step to read, but the player records the station: the same bars on the direct difference
        mx, q = direct["p99_abs_m"], direct["reference_quantisation_m"]
        sev = "FAIL" if (mx > MAP_ODOMETER_FAIL_M + q and r["corrected"] is True) else "WARN" if mx > MAP_ODOMETER_WARN_M + q else "PASS"
        return _finding(fid, title, sev, f"odometer {arm}; no κ step to locate" + direct_txt + (seed_txt if sev != "PASS" else ""), value=r,
                        threshold=f"|odometer − GT station| p99 ≤ {MAP_ODOMETER_WARN_M} m (FAIL > {MAP_ODOMETER_FAIL_M} m on the corrected arm), + {q:g} m for a nearest-vertex GT station",
                        fields=fields + [GT_STATION], motivated_by=ref)
    worst = max(r["steps"], key=lambda s_: abs(s_["offset_m"])); mx = r["max_abs_offset_m"]
    ladder = ", ".join(f"{s_['station_gt']:.0f} m {s_['offset_m']:+.1f}" for s_ in r["steps"])
    detail = f"odometer {arm}; map − GT at {len(r['steps'])} κ steps: {ladder}; max |Δ| {mx:.2f} m @ {worst['station_gt']:.0f} m" + direct_txt
    thr = f"|map − GT| ≤ {MAP_ODOMETER_WARN_M} m at every κ step (FAIL > {MAP_ODOMETER_FAIL_M} m on the corrected arm)"
    if mx > MAP_ODOMETER_FAIL_M and r["corrected"] is True:
        return _finding(fid, title, "FAIL", detail + (seed_txt or "  ← the corrected odometer is off by more than the legacy law explains: the integrator regressed"),
                        value=r, threshold=thr, fields=fields, motivated_by=ref)
    if mx > MAP_ODOMETER_WARN_M:
        why = ("  ← the legacy integrator sums the car's path length; (1 + κ·e) per centreline metre (set trajectory.map_odometer_lane_offset_correction true)" if r["corrected"] is not True
               else "  ← residual beyond the correction's 0.5 m")
        return _finding(fid, title, "WARN", detail + (seed_txt or why), value=r, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "PASS", detail, value=r, threshold=thr, fields=fields, motivated_by=ref)


ROLLBACK_WARN_M = 0.5                 # backward travel along the car's own axis: a stopped car settles ≤ 0.3 m in Unity
ROLLBACK_FAIL_M = 2.0


def standstill_rollback(f: h5py.File) -> Optional[Dict[str, Any]]:
    """The largest distance the car travelled BACKWARDS along its own axis (Δposition · forward from `vehicle/rotation`, accumulated, minus its running
    maximum). Exact — no speed field is needed, which matters because `vehicle/speed` is |v|. None without position / rotation."""
    if "vehicle/position" not in f or "vehicle/rotation" not in f:
        return None
    pos = np.asarray(f["vehicle/position"][:], dtype=float); rot = np.asarray(f["vehicle/rotation"][:], dtype=float)
    n = min(len(pos), len(rot))
    if n < 10 or pos.ndim != 2 or rot.ndim != 2 or rot.shape[1] != 4:
        return None
    x, y, z, w = rot[:n, 0], rot[:n, 1], rot[:n, 2], rot[:n, 3]
    fwd = np.column_stack([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)])
    d = np.diff(pos[:n], axis=0)
    step = np.sum(d * fwd[:-1], axis=1)
    step = np.where(np.linalg.norm(d, axis=1) < 5.0, step, 0.0)                 # a teleport is not travel
    s_ = np.concatenate([[0.0], np.cumsum(step)])
    back = np.maximum.accumulate(s_) - s_
    j = int(np.argmax(back))
    t = _arr(f, UNITY_TIME)
    return {"max_rollback_m": float(back[j]), "at_s": float(t[j] - t[0]) if t is not None and len(t) > j else float("nan"),
            "frames": int(n)}


def check_standstill_rollback(f: h5py.File) -> Dict[str, Any]:
    """A stopped car does not roll backwards. `vehicle/speed` is |velocity|, so the stack reads a backward roll as forward motion, and Unity holds a
    stopped car only while a brake is commanded (T-G2-ROLLBACK-UNSIGNED-SPEED, 2026-11-19 / 11-20: G2 rolled 9.7–10.0 m down its 5 % grade on 3 of 50
    runs, scored composite 100). FAIL above ROLLBACK_FAIL_M, WARN above ROLLBACK_WARN_M."""
    fid, title, ref = "standstill_rollback", "The car never travels backwards along its own axis", "T-G2-ROLLBACK-UNSIGNED-SPEED (2026-11-20)"
    fields = ["vehicle/position", "vehicle/rotation", UNITY_TIME]
    r = standstill_rollback(f)
    if r is None:
        return _skip(fid, title, [k for k in fields if k not in f], ref)
    thr = f"backward travel ≤ {ROLLBACK_WARN_M} m (FAIL > {ROLLBACK_FAIL_M} m)"
    detail = f"max backward travel {r['max_rollback_m']:.2f} m at t {r['at_s']:.1f} s"
    if r["max_rollback_m"] > ROLLBACK_FAIL_M:
        return _finding(fid, title, "FAIL", detail + "  ← the car rolled back: control.longitudinal.standstill_hold_enabled (a brake while stopped, and against "
                        "the signed speed) — the stack's |v| cannot see it", value=r, threshold=thr, fields=fields, motivated_by=ref)
    if r["max_rollback_m"] > ROLLBACK_WARN_M:
        return _finding(fid, title, "WARN", detail, value=r, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "PASS", detail, value=r, threshold=thr, fields=fields, motivated_by=ref)


STANDSTILL_CREEP_WARN_M = 0.05        # movement from the first-rest position while the lead stands: 0.002–0.003 m on the fix, 0.32–1.02 m before it
STANDSTILL_REST_SPEED_MPS = 0.05
STANDSTILL_LEAD_STOPPED_MPS = 0.05    # the player's target-speed field reads 0.000 on a standing lead
STANDSTILL_LEAD_STOPPED_BY_RATE_MPS = 0.3   # players before 2026-11-12: `speed − range rate` reads up to 0.36 m/s of noise on a standing pair
STANDSTILL_MIN_STAND_S = 3.0          # a stop-and-go lead (0 ↔ 8 m/s over 20 s) is under 0.3 m/s for 2.5 s per cycle: a zero-crossing, not a stand
STANDSTILL_LEAD_LOST_S = 0.5          # a shorter radar dropout does not end a stand
STANDSTILL_SETTLE_S = 5.0             # the launch: the car is at rest and the lead has not been started


def standstill_creep(f: h5py.File) -> Optional[Dict[str, Any]]:
    """Per STAND — from the frame the car first comes to rest behind a radar target that is standing, until that target moves or is lost — how far
    the car moved from that first-rest position (`vehicle/position`, never the radar gap: a standing gap reads ± 0.15 m). The target's speed is
    `vehicle/radar_fwd_target_speed_mps` where the player reports it (2026-11-12), else max(0, speed − range rate) — range rate is + closing — with
    that estimate's wider bar. One anchor per stand, so a lead that stops twice is judged twice and the travel between is not movement. None
    without position / speed / clock / radar."""
    need = ["vehicle/position", SPEED, UNITY_TIME, "vehicle/radar_fwd_detected"]
    if any(k not in f for k in need):
        return None
    pos = np.asarray(f["vehicle/position"][:], dtype=float); spd = _arr(f, SPEED); t = _arr(f, UNITY_TIME); det = _arr(f, "vehicle/radar_fwd_detected")
    tgt = _arr(f, "vehicle/radar_fwd_target_speed_mps"); rr = _arr(f, "vehicle/radar_fwd_range_rate_mps"); gap = _arr(f, "vehicle/radar_fwd_distance_m")
    if spd is None or t is None or det is None or pos.ndim != 2 or (tgt is None and rr is None):
        return None
    n = min(len(pos), len(spd), len(t), len(det), *(len(a) for a in (tgt, rr, gap) if a is not None))
    if n < 10:
        return None
    pos, spd, d, tt = pos[:n], spd[:n], det[:n] > 0.5, t[:n] - t[0]
    by_rate = np.maximum(0.0, spd - rr[:n]) if rr is not None else np.full(n, np.nan)
    reported = tgt is not None and bool(np.isfinite(tgt[:n]).any())
    vlead = np.where(np.isfinite(tgt[:n]), tgt[:n], by_rate) if reported else by_rate
    bar = STANDSTILL_LEAD_STOPPED_MPS if reported else STANDSTILL_LEAD_STOPPED_BY_RATE_MPS
    standing = d & (vlead < bar); rest = spd < STANDSTILL_REST_SPEED_MPS
    fwd = None
    if "vehicle/rotation" in f:
        rot = np.asarray(f["vehicle/rotation"][:], dtype=float)
        if rot.ndim == 2 and rot.shape[1] == 4 and len(rot) >= n:
            x, y, z, w = rot[:n, 0], rot[:n, 1], rot[:n, 2], rot[:n, 3]
            fwd = np.column_stack([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)])
    stands: List[Dict[str, Any]] = []
    i = int(np.searchsorted(tt, STANDSTILL_SETTLE_S, side="right"))
    while i < n:
        if not (rest[i] and standing[i]):
            i += 1
            continue
        judged: List[int] = []; lost_at = None; j = i
        while j < n:
            if d[j] and not standing[j]:
                break                                                             # the lead moves: the stand is over
            if d[j]:
                lost_at = None; judged.append(j)
            else:
                lost_at = tt[j] if lost_at is None else lost_at
                if tt[j] - lost_at >= STANDSTILL_LEAD_LOST_S:
                    break
            j += 1
        k = np.asarray(judged, dtype=int)
        if tt[k[-1]] - tt[i] >= STANDSTILL_MIN_STAND_S:
            moved = np.linalg.norm(pos[k] - pos[i], axis=1); m = int(np.argmax(moved))
            go = ~rest[k]; hops = int(np.count_nonzero(go & ~np.concatenate([[False], go[:-1]])))
            first_s = k[tt[k] <= tt[i] + 1.0]
            stands.append({"first_rest_s": float(tt[i]), "stand_s": float(tt[k[-1]] - tt[i]), "displacement_max_m": float(moved[m]),
                           "forward_m": float(np.dot(pos[k[m]] - pos[i], fwd[i])) if fwd is not None else None, "at_s": float(tt[k[m]]),
                           "hops": hops, "max_speed_mps": float(spd[k].max()),
                           "first_rest_gap_m": float(np.median(gap[first_s])) if gap is not None else None})
        i = j + 1
    worst = max(stands, key=lambda e: e["displacement_max_m"]) if stands else None
    return {"stands": len(stands), "stand_s": float(sum(e["stand_s"] for e in stands)), "hops": int(sum(e["hops"] for e in stands)),
            "displacement_max_m": worst["displacement_max_m"] if worst else None, "worst": worst, "per_stand": stands[:8],
            "lead_speed_source": "radar_fwd_target_speed_mps" if reported else "speed_minus_range_rate", "lead_stopped_below_mps": bar,
            "frames": int(n)}


def check_standstill_creep(f: h5py.File) -> Dict[str, Any]:
    """A car that has stopped behind a stopped lead stays where it stopped. Integrating IDM from v = 0 launched a standing car whenever the filtered
    radar gap read above the standing gap, and it braked again one hop closer (T-ACC-STANDSTILL-GAP-CREEP, 2026-11-29: C5 moved 0.62 m awake / 1.02 m
    asleep in 7 / 3 hops behind a parked lead, G2 0.32–0.42 m, every card green — the stop was being judged on the radar gap). WARN above
    STANDSTILL_CREEP_WARN_M; SKIP when the car never stands behind a standing target. `standstill_rollback` reads BACKWARD travel over the whole run
    and cannot see this."""
    fid, title, ref = "standstill_creep", "A car stopped behind a stopped lead stays where it stopped", "T-ACC-STANDSTILL-GAP-CREEP (2026-11-29)"
    fields = ["vehicle/position", SPEED, UNITY_TIME, "vehicle/radar_fwd_detected", "vehicle/radar_fwd_target_speed_mps"]
    r = standstill_creep(f)
    if r is None:
        return _skip(fid, title, [k for k in fields if k not in f] or ["vehicle/radar_fwd_range_rate_mps"], ref)
    thr = (f"≤ {STANDSTILL_CREEP_WARN_M} m from the first-rest position while the radar target is under {r['lead_stopped_below_mps']} m/s "
           f"({r['lead_speed_source']}; stands ≥ {STANDSTILL_MIN_STAND_S:.0f} s, t > {STANDSTILL_SETTLE_S:.0f} s)")
    if not r["stands"]:
        return _finding(fid, title, "SKIP", "the car never stands behind a stopped radar target", value=r, threshold=thr, fields=fields, motivated_by=ref)
    w = r["worst"]
    side = "" if w["forward_m"] is None else (" forward" if w["forward_m"] >= 0.0 else " backward")
    gap = "" if w["first_rest_gap_m"] is None else f", first-rest gap {w['first_rest_gap_m']:.2f} m"
    detail = (f"{r['stands']} stand(s), {r['stand_s']:.1f} s: moved {w['displacement_max_m']:.3f} m{side} from the position first at rest at t "
              f"{w['first_rest_s']:.1f} s, {w['hops']} hop(s), peak {w['max_speed_mps']:.2f} m/s{gap}")
    if w["displacement_max_m"] > STANDSTILL_CREEP_WARN_M:
        return _finding(fid, title, "WARN", detail + "  ← the car set off again behind a lead that had not moved: acc.standstill_launch_mode "
                        "(idm_admission = a standing car starts only when IDM at the launch speed would not brake). ONE hop from a first rest beyond "
                        "the admission gap is a closing-up, not the defect — read hops and the first-rest gap", value=r, threshold=thr, fields=fields,
                        motivated_by=ref)
    return _finding(fid, title, "PASS", detail, value=r, threshold=thr, fields=fields, motivated_by=ref)


# ── pose clock (T-LC-OVERHEAD-RULER-POSE-CLOCK, 2026-12-01) ────────────────────────────────────────────────────
def check_pose_clock_physics_step(f: h5py.File) -> Dict[str, Any]:
    """A recorded pose is on a clock the stamp can recover. `vehicle/unity_time` is the RENDER frame's Time.time; the pose is the car's rigidbody at
    the last 20 ms physics step, up to 20 ms older by an amount that changes every frame. A rate formed from the pose against the stamp
    differentiates that beat: a car exactly on its lane-change path read a median +0.07, up to +0.23 m/s² over the path's own lateral-accel p95 (205
    pool changes, 2026-12-01) and missed a preregistered bar on it (C1 awake return 1.045 → 0.833). PASS when the distance moved per frame is a whole
    number of physics steps AND the step index recovered from the stamp reproduces that number (`tools/pose_clock.py`: the scorer re-times the pose),
    or when the pose follows its stamp (a harness, an interpolated rigidbody: the stamp is the pose's clock). WARN when it is on NEITHER — then every
    pose-derived rate of the recording carries a beat nobody is correcting. SKIP without position / speed / clock or enough moving frames."""
    fid, title, ref = "pose_clock_physics_step", "A recorded pose is on a clock the stamp can recover", "T-LC-OVERHEAD-RULER-POSE-CLOCK (2026-12-01)"
    pc = _sf._pose_clock
    fields = [pc.F_POSITION, pc.F_SPEED, pc.F_TIME]
    missing = [k for k in fields if k not in f]
    if missing:
        return _skip(fid, title, missing, ref)
    thr = (f"whole-step residual p95 ≤ {pc.WHOLE_STEP_RESIDUAL_P95_MAX} steps and step count from the stamp = the distance moved on ≥ "
           f"{pc.STEP_AGREEMENT_MIN:.2f} of the intervals ({1000 * pc.PHYSICS_STEP_S:.0f} ms steps), or distance = speed × the stamp interval to p95 ≤ "
           f"{pc.FOLLOWS_STAMP_RESIDUAL_P95_MAX} steps")
    ev = pc.step_evidence(f[pc.F_TIME][:], f[pc.F_POSITION][:], f[pc.F_SPEED][:])
    if ev is None:
        return _finding(fid, title, "SKIP", f"fewer than {pc.MIN_MOVING_FRAMES} frames above {pc.MOVING_SPEED_MPS} m/s: the physics step cannot be read",
                        threshold=thr, fields=fields, motivated_by=ref)
    switch = str(getattr(pc._reg(), "POSE_RATE_TIME_BASE", "render_stamp"))      # the live registry — what the scorer reads
    if ev["on_physics_grid"]:
        left = ev["edge_frames_left_on_the_stamp_moving"]
        detail = (f"the pose advances in whole {1000 * ev['step_s']:.0f} ms physics steps on the stamp's grid: the step count from the stamp = the distance "
                  f"moved on {ev['agreement']:.4f} of {ev['agreement_intervals']} intervals (stamp alone, clear of a step edge: "
                  f"{ev['agreement_clear_of_edges']:.4f} of {ev['agreement_clear_of_edges_intervals']}), whole-step residual p95 "
                  f"{ev['whole_step_residual_p95']:.3f}; pose age median {ev['pose_age_ms_median']:.1f} ms, p95 {ev['pose_age_ms_p95']:.1f} ms; "
                  f"{ev['edge_frames_moved_a_step']} of {ev['edge_frames']} edge frames placed a step ahead by distance"
                  + (f", {left} moving edge frame(s) left on the stamp" if left else "")
                  + (" — lane-change rates: the car on the physics clock, the path on the stamp" if switch == "physics_step" else
                     f" — scoring_registry.POSE_RATE_TIME_BASE = {switch} (kill-switch): the scorer forms lane-change rates on the STAMP and they carry "
                     "the beat"))
        return _finding(fid, title, "PASS", detail, value=ev, threshold=thr, fields=fields, motivated_by=ref)
    if ev["follows_stamp"]:
        return _finding(fid, title, "PASS", f"the pose follows its stamp (distance per frame = speed × the stamp interval to p95 "
                        f"{ev['stamp_residual_p95']:.3f} steps; whole-step residual p95 {ev['whole_step_residual_p95']:.3f}): a harness or an interpolated "
                        "pose — rates are formed on the stamp", value=ev, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "WARN", f"the pose is on NEITHER clock: whole-step residual p95 {ev['whole_step_residual_p95']:.3f} steps, the step count from "
                    f"the stamp = the distance moved on {ev['agreement']:.3f} of {ev['agreement_intervals']} intervals, distance vs speed × the stamp "
                    f"interval p95 {ev['stamp_residual_p95']:.3f} steps — the scorer falls back to the stamp and every pose-derived rate of this recording "
                    "(lane-change lateral accel, the measured tracking overhead) carries the pose / stamp beat. Check the WRITER: the player's Fixed "
                    "Timestep (ProjectSettings/TimeManager.asset, 0.02), the car rigidbody's interpolation (CarPrefab m_Interpolate 0), and that "
                    "vehicle/unity_time is Time.time of the frame the pose was read in; then tools/pose_clock.py EDGE_AMBIGUOUS_S on a run past "
                    "≈ 2,000 s", value=ev, threshold=thr, fields=fields, motivated_by=ref)


def gt_station_quantisation(f: h5py.File) -> Dict[str, Any]:
    """The two station arms a recording carries and what its data says about each: `traffic` from every gap's residual against its integrated closing
    speed, `ego` from the road-heading holds on constant-κ stretches (and the recorded station's own holds). state ∈ quantised / continuous /
    None (nothing to read). Shared by the lint, analyze §29 and the lane-change gate."""
    try:
        from tools.gt_station_replay import heading_staircase, spacing_for_track, station_hold_frac, traffic_gaps
    except ImportError:  # pragma: no cover - import layout
        from gt_station_replay import heading_staircase, spacing_for_track, station_hold_frac, traffic_gaps  # type: ignore

    def arm(key):
        return int(np.median(np.asarray(f[key][:], dtype=float))) if key in f and len(f[key]) else None

    spacing = spacing_for_track(_track_id(f))
    out: Dict[str, Any] = {"spacing_m": spacing, "traffic": {"arm": arm(GT_STATION_ARM_TRAFFIC), "state": None}, "ego": {"arm": arm(GT_STATION_ARM_EGO), "state": None}}
    gaps = {k: g for k, g in (traffic_gaps(f["vehicle"], spacing) if "vehicle" in f and "vehicle/unity_time" in f else {}).items()
            if g["frames"] >= 100 and g["closing_dt_p95_m"] >= 0.05 * spacing}
    if gaps:
        worst = max(gaps, key=lambda k: gaps[k]["residual_std_m"]); ratio = gaps[worst]["residual_std_m"] / spacing
        tr = out["traffic"]
        tr.update({"series": len(gaps), "worst_series": worst, "residual_over_spacing": round(ratio, 3),
                   "step_spacing_frac": round(float(np.mean([g["step_spacing_frac"] for g in gaps.values()])), 3),
                   "idm_accel_step_p95_mps2": {k: round(g["idm_accel_step_p95_mps2"], 3) for k, g in gaps.items() if np.isfinite(g.get("idm_accel_step_p95_mps2", np.nan))}})
        tr["state"] = "quantised" if ratio > GT_STATION_GAP_RESIDUAL_QUANTISED else "continuous" if ratio < GT_STATION_GAP_RESIDUAL_CONTINUOUS else None
    need = ("vehicle/road_heading_deg", GT_CURVATURE, SPEED, "vehicle/unity_time")
    if all(k in f for k in need):
        h, k_, v, t_ = (np.asarray(f[k][:], dtype=float) for k in need); n = min(len(h), len(k_), len(v), len(t_))
        st = heading_staircase(h[:n], k_[:n], v[:n], t_[:n], spacing)
        eg = out["ego"]
        if st:
            eg.update({"arc_frames": st["frames"], "heading_hold_frac": round(st["step_zero_frac"], 3)})
            eg["state"] = ("quantised" if st["step_zero_frac"] > GT_STATION_HEADING_HOLD_QUANTISED
                           else "continuous" if st["step_zero_frac"] < GT_STATION_HEADING_HOLD_CONTINUOUS else None)
        if GT_STATION in f:
            hold = station_hold_frac(np.asarray(f[GT_STATION][:], dtype=float)[:n], v[:n], t_[:n], spacing)
            if hold is not None:
                eg["station_hold_frac"] = round(hold, 3)
                if eg["state"] is None:
                    eg["state"] = "quantised" if hold > GT_STATION_HEADING_HOLD_QUANTISED else "continuous" if hold < GT_STATION_HEADING_HOLD_CONTINUOUS else None
    return out


TRACK_ODOMETER_RAW, MAP_ODOMETER_CORRECTION, MAP_STATION, GT_LOOKAHEAD_DISTANCE = (
    "control/track_odometer_raw_m", "control/map_odometer_correction_m", "control/velocity_profile_station_m", "vehicle/ground_truth_lookahead_distance")


TRACK_END_GT_STATION_TOL_M = 0.05   # Unity sums the path in float32 and clamps the station at its last sample: "the last sample" is within this of the twin's length
TRACK_END_BACKSTOP_REASON = "gt_boundaries_corrupt"


def track_end_reach(f: h5py.File) -> Dict[str, Any]:
    """How far the run drove along a path that does not close. {"available", "reason"} or {"available": True, "closed", "end_gap_m", "path_length_m",
    "sample_spacing_m", "gt_lookahead_m", "station_max_m", "frames_lookahead_past_end", "frames_past_end", "stop_mode", "run_end_reason"}. `stop_mode` is the
    arm, `safety.track_end_stop_mode` in the snapshot — absent = a recording from before the switch, when only the legacy rule existed. The station is the stack's
    UNWRAPPED map odometer (raw − correction, recordings since 2026-11-13; before that the wrapped station, unwrapped at each drop of more than half the path).
    T-LINT-TRACK-END-ODOMETER-ONLY (2026-11-23): the odometer is the stack's BELIEF, and it is plan-view — it is judged against `path_length_plan_m` (it was
    judged against Unity's 3-D length, 1.0–1.9 m longer on an I-79 section). Where Unity's own station is recorded the same two counts are taken on it,
    against the 3-D `path_length_m`: "gt_station_recorded", "gt_station_max_m", "frames_lookahead_past_end_gt", "frames_past_end_gt" (the station is the
    path's last sample, or beyond)."""
    try:
        from tools.gt_station_replay import replay_for_track, track_yaml_for
    except ImportError:  # pragma: no cover - import layout
        try:
            from gt_station_replay import replay_for_track, track_yaml_for  # type: ignore
        except ImportError:
            return {"available": False, "reason": "gt_station_replay not importable"}
    yml = track_yaml_for(_track_id(f))
    if yml is None:
        return {"available": False, "reason": "no track YAML for this recording's track_id"}
    try:
        rep = replay_for_track(yml)
        gap = float(np.linalg.norm(np.asarray(rep.P[0], dtype=float) - np.asarray(rep.P[-1], dtype=float)))
    except Exception as exc:
        return {"available": False, "reason": f"track path not reproducible: {exc!r}"}
    pts = np.asarray(rep.P, dtype=float)
    plan_total = float(np.sum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 2])))) if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) > 1 else float(rep.total)
    out: Dict[str, Any] = {"available": True, "closed": bool(len(rep.P) > 2 and gap < 0.5 * rep.spacing), "end_gap_m": gap,
                           "path_length_m": float(rep.total), "path_length_plan_m": plan_total, "sample_spacing_m": float(rep.spacing)}
    if out["closed"]:
        return out
    raw, corr, st = _arr(f, TRACK_ODOMETER_RAW), _arr(f, MAP_ODOMETER_CORRECTION), _arr(f, MAP_STATION)
    if raw is not None and corr is not None and len(raw) and len(raw) == len(corr) and float(np.nanmax(np.abs(raw))) > 0.0:
        s = raw - corr
    elif st is not None and len(st):
        s = st + rep.total * np.concatenate([[0.0], np.cumsum(np.diff(st) < -0.5 * rep.total)])
    else:
        return {"available": False, "reason": f"fields absent: {TRACK_ODOMETER_RAW}, {MAP_STATION}"}
    ld = _arr(f, GT_LOOKAHEAD_DISTANCE)
    ld = ld[np.isfinite(ld) & (ld > 0.0)] if ld is not None else np.array([])
    look = float(np.median(ld)) if len(ld) else 0.0
    try:
        reason = (json.loads(f.attrs["metadata"]).get("recording_provenance") or {}).get("run_end_reason") if "metadata" in f.attrs else None
    except Exception:
        reason = None
    mode = ((read_snapshot(f) or {}).get("safety") or {}).get("track_end_stop_mode")
    out.update(gt_lookahead_m=look, gt_lookahead_recorded=bool(len(ld)), station_max_m=float(np.nanmax(s)), stop_mode=mode or "legacy_gt_corrupt (key absent)",
               frames_lookahead_past_end=int(np.sum(s + look > plan_total)), frames_past_end=int(np.sum(s >= plan_total)), run_end_reason=reason,
               gt_station_recorded=False, gt_station_max_m=None, frames_lookahead_past_end_gt=0, frames_past_end_gt=0)
    gs = _arr(f, GT_STATION)
    gs = gs[np.isfinite(gs) & (gs >= 0.0)] if gs is not None else np.array([])
    if len(gs):
        out.update(gt_station_recorded=True, gt_station_max_m=float(np.max(gs)), frames_lookahead_past_end_gt=int(np.sum(gs + look > rep.total)),
                   frames_past_end_gt=int(np.sum(gs >= rep.total - TRACK_END_GT_STATION_TOL_M)))
    return out


# ── start pose (T-UNITY-SPAWN-ON-ARC, 2026-11-22) ──────────────────────────────────────────────────────────────
SPAWN_IMPULSE, SPAWN_ARM = "vehicle/chassis_collision_impulse_max_ns", "vehicle/spawn_at_ride_height"
SPAWN_WINDOW_S = 1.0                  # the start pose's own collision is over inside the first recorded second
SPAWN_VEHICLE_MASS_KG = 1500.0        # CarPrefab's rigidbody; only turns the impulse into a Δv for the reader
SPAWN_IMPULSE_WARN_NS = 150.0         # Δv = J / m: 0.1 m/s
SPAWN_IMPULSE_FAIL_NS = 1500.0        # 1 m/s


def spawn_pose(f: h5py.File) -> Optional[Dict[str, Any]]:
    """What the start pose did to the car: the largest chassis collision impulse inside the first SPAWN_WINDOW_S of the recording (the field is a running
    maximum since the start), the arm, and the first frame's pose against the road. None on a pre-rebuild player (field absent or all NaN)."""
    imp, t = _arr(f, SPAWN_IMPULSE), _arr(f, UNITY_TIME)
    if imp is None or t is None or not len(imp) or not np.isfinite(imp).any():
        return None
    n = min(len(imp), len(t)); imp, t = imp[:n], t[:n]
    fin = np.isfinite(imp); win = fin & (t <= t[0] + SPAWN_WINDOW_S)
    arm = _arr(f, SPAWN_ARM)
    out: Dict[str, Any] = {"arm": int(np.median(arm)) if arm is not None and len(arm) else None,
                           "spawn_impulse_ns": float(np.max(imp[win])) if win.any() else float(imp[fin][0]),
                           "run_impulse_ns": float(np.max(imp[fin])), "run_impulse_at_s": float(t[fin][int(np.argmax(imp[fin]))] - t[0])}
    for name, key in (("heading_delta_deg", "vehicle/heading_delta_deg"), ("cross_track_m", AT_CAR_CROSS_TRACK),
                      ("clearance_m", "vehicle/chassis_ground_clearance_m"), ("wheels_grounded", "vehicle/wheel_grounded_count")):
        a = _arr(f, key)
        out[name] = float(a[0]) if a is not None and len(a) and np.isfinite(a[0]) else None
    return out


def check_spawn_pose(f: h5py.File) -> Dict[str, Any]:
    """The start pose leaves the chassis clear of the road. Until 2026-11-22 it wrote the rigidbody ORIGIN onto the road surface: the chassis box started
    0.50 m inside the road mesh and PhysX's ejection was a clean pop on some starts and a kick on others (16–168 kN·s on a first-segment arc: 1–89° off
    the road heading at the first frame, the car on end on a graded one) — T-UNITY-SPAWN-ON-ARC. Read from the player's own collision impulse, so a
    pre-rebuild recording is not judged. FAIL above SPAWN_IMPULSE_FAIL_NS, WARN above SPAWN_IMPULSE_WARN_NS."""
    fid, title, ref = "spawn_chassis_impulse", "The start pose does not collide the chassis with the road", "T-UNITY-SPAWN-ON-ARC (2026-11-22)"
    fields = [SPAWN_IMPULSE, SPAWN_ARM, UNITY_TIME]
    r = spawn_pose(f)
    if r is None:
        return _finding(fid, title, "SKIP", "pre-rebuild player: no chassis collision impulse recorded", fields=fields, motivated_by=ref)
    j = r["spawn_impulse_ns"]
    thr = f"chassis impulse in the first {SPAWN_WINDOW_S:.0f} s ≤ {SPAWN_IMPULSE_WARN_NS:.0f} N·s (FAIL > {SPAWN_IMPULSE_FAIL_NS:.0f})"
    fmt = lambda v, spec, unit: "n/a" if v is None else f"{v:{spec}}{unit}"  # noqa: E731
    detail = (f"arm {r['arm']} ({'ride height' if r['arm'] else 'legacy: origin on the road surface'}): chassis impulse {j:,.1f} N·s in the first "
              f"{SPAWN_WINDOW_S:.0f} s (Δv {j / SPAWN_VEHICLE_MASS_KG:.2f} m/s); first frame heading Δ {fmt(r['heading_delta_deg'], '+.2f', '°')}, "
              f"clearance {fmt(r['clearance_m'], '.3f', ' m')}, wheels grounded {fmt(r['wheels_grounded'], '.0f', '')}")
    if r["run_impulse_ns"] > max(j, SPAWN_IMPULSE_WARN_NS):
        detail += f"; a later chassis collision reached {r['run_impulse_ns']:,.1f} N·s at t {r['run_impulse_at_s']:.1f} s (not judged here)"
    if j > SPAWN_IMPULSE_FAIL_NS:
        hint = ("the ride-height placement still collided — read CarController.PlaceAtRideHeight against this start's grade" if r["arm"] else
                "the start pose embedded the chassis in the road mesh — launch with --spawn-at-ride-height true (GroundTruthReporter.spawnAtRideHeight)")
        return _finding(fid, title, "FAIL", f"{detail}  ← {hint}", value=r, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "WARN" if j > SPAWN_IMPULSE_WARN_NS else "PASS", detail, value=r, threshold=thr, fields=fields, motivated_by=ref)


ROLLING_ARM = "vehicle/ego_initial_speed_mps"
# |first recorded speed − declared|, in the brake's authority (CarController.brakeDecelMax, 5 m/s²): one 50 ms frame of it is 0.25 m/s, the
# 0.2 s from the kick to the first steering command is 1.0. Coasting loses 0.06 m/s² — a speed error says something BRAKED the car, not how
# long it rolled unsteered.
ROLLING_START_SPEED_WARN_MPS = 0.25
ROLLING_START_SPEED_FAIL_MPS = 1.0


def rolling_start(f: h5py.File) -> Dict[str, Any]:
    """The start a recording declares (snapshot `track.ego_initial_speed_mps`; absent = a standing start), the speed the player reports having
    applied (None = a player without the field), the first frame it reported it on, and the first recorded speed."""
    track = (read_snapshot(f) or {}).get("track") or {}
    try:
        declared = float(track.get("ego_initial_speed_mps") or 0.0)
    except (TypeError, ValueError):
        declared = 0.0
    arm, v = _arr(f, ROLLING_ARM), _arr(f, SPEED)
    have = arm is not None and len(arm) > 0
    on = np.flatnonzero(np.nan_to_num(arm) > 0.0) if have else np.array([], dtype=int)
    return {"declared_mps": declared if np.isfinite(declared) and declared > 0.0 else 0.0,
            "source": str(track.get("ego_initial_speed_source") or "track_yaml"),
            "applied_mps": (float(np.nanmax(arm)) if np.isfinite(arm).any() else 0.0) if have else None,
            "applied_from_frame": int(on[0]) if on.size else None,
            "first_speed_mps": float(v[0]) if v is not None and len(v) and np.isfinite(v[0]) else None}


def check_rolling_start_speed(f: h5py.File) -> Dict[str, Any]:
    """A recording that declares a rolling start began at that speed (T-CAP-ROLLING-START, 2026-11-25). The stack asks for the start once its
    models are loaded; Unity applies it once — velocity, wheel speed, brake release and the actors' start together — and reports the applied
    speed on every frame. Three ways the declaration and the drive can part: a player that never applied it (built before the field, or the
    handshake timed out: the stack seeded its speed filter for a car that started at rest), a start the snapshot does not declare, and a kick
    that landed after the recording began. A standing start (none declared, none applied) passes; a pre-rebuild standing recording is skipped."""
    fid, title, ref = "rolling_start_speed", "A declared rolling start was applied and the first frame is at that speed", "T-CAP-ROLLING-START (2026-11-25)"
    fields = [ROLLING_ARM, SPEED, SNAPSHOT]
    r = rolling_start(f)
    d, a, v0 = r["declared_mps"], r["applied_mps"], r["first_speed_mps"]
    thr = f"|first recorded speed − declared| ≤ {ROLLING_START_SPEED_WARN_MPS:.2f} m/s (FAIL > {ROLLING_START_SPEED_FAIL_MPS:.2f})"
    if d <= 0.0:
        if a is None:
            return _finding(fid, title, "SKIP", "a standing start on a player without the rolling-start field", fields=fields, motivated_by=ref)
        if a <= 0.0:
            return _finding(fid, title, "PASS", "a standing start: none declared, none applied", value=r, threshold=thr, fields=fields, motivated_by=ref)
        return _finding(fid, title, "FAIL", f"the player started the drive at {a:.2f} m/s and the snapshot declares a standing start  ← the stack sent "
                        "`rolling_start_speed_mps` without recording it: read AVStack._track_snapshot_dict", value=r, threshold=thr, fields=fields, motivated_by=ref)
    declared = f"declared {d:.2f} m/s ({r['source']})"
    if not a:
        why = ("the player has no rolling-start field (built before 2026-11-25) — rebuild it" if a is None else
               "the player never applied it — read the orchestrator log for the start handshake's timeout")
        return _finding(fid, title, "FAIL", f"{declared}, and the run started from rest" + ("" if v0 is None else f" (first speed {v0:.2f} m/s)") + f"  ← {why}",
                        value=r, threshold=thr, fields=fields, motivated_by=ref)
    if abs(a - d) > 1e-3:
        return _finding(fid, title, "FAIL", f"{declared}, the player applied {a:.2f} m/s  ← two values of one start speed: read "
                        "AVStack._request_rolling_start against the snapshot", value=r, threshold=thr, fields=fields, motivated_by=ref)
    if r["applied_from_frame"] != 0:
        return _finding(fid, title, "FAIL", f"{declared}, applied from frame {r['applied_from_frame']}: the recording began before the kick  ← the "
                        "handshake belongs before the loop (AVStack.run)", value=r, threshold=thr, fields=fields, motivated_by=ref)
    if v0 is None:
        return _skip(fid, title, [SPEED], ref)
    err = v0 - d
    detail = f"{declared}, applied {a:.2f} m/s from frame 0; first recorded speed {v0:.2f} m/s ({err:+.2f})"
    if abs(err) > ROLLING_START_SPEED_FAIL_MPS:
        return _finding(fid, title, "FAIL", f"{detail}  ← the car lost the start speed between the kick and the first frame: read "
                        "CarController.StartRolling (wheel speed, parking brake) and the kick → first-frame latency", value=r, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "WARN" if abs(err) > ROLLING_START_SPEED_WARN_MPS else "PASS", detail, value=r, threshold=thr, fields=fields, motivated_by=ref)


def check_track_end_reach(f: h5py.File) -> Dict[str, Any]:
    """Every ground-truth field of the run measures the road (T-SLOOP-OPEN-TRACK-END, 2026-11-18). On a path that does not close — Unity's
    `TrackPath.IsClosed`; the YAML `loop` flag does not close it, and hairpin_15, highway_65, highway_3lane, hill_highway and s_loop are open — the lane lines
    Unity evaluates a lookahead ahead of the car are extrapolated once car + lookahead passes the last sample (s_loop: 15.9–18.3 m "lines", under the stack's
    20 m sanity limit), and the at-car fields wrap once the car passes the end itself (s_loop at 0.12 g, 1 run in 10: cross-track 0.000 → −3.574 m at 452.2 m
    of 452.0, then an emergency stop). WARN = frames whose lookahead ground truth lies past the end; FAIL = frames at or past the end, where no at-car GT
    number is a measurement. SKIP on a closed path or without the track YAML.

    Judged on the WORSE of two stations since 2026-11-23 (T-LINT-TRACK-END-ODOMETER-ONLY): the stack's odometer and, where recorded, Unity's own station.
    The odometer alone passed eight I-79 runs that drove to the last two metres of their path — it had started 52 m behind the car
    (T-START-DISTANCE-ODOMETER-SEED) and printed "47.6–49.7 m short" beside `stop rule: geometry, run end: gt_boundaries_corrupt`. Under the geometry rule
    a run the corrupt-GT backstop ended AT the end of the path is a FAIL by itself: the stack did not know where the road ends, and the writer to fix is
    its station (lint `map_odometer_vs_gt`), not the stop rule."""
    fid, title, ref = "track_end_reach", "the run ends before the ground truth runs off an open track's end", "T-SLOOP-OPEN-TRACK-END (2026-11-18)"
    r = track_end_reach(f)
    if not r["available"]:
        return _finding(fid, title, "SKIP", r["reason"], motivated_by=ref)
    if r["closed"]:
        return _finding(fid, title, "SKIP", f"the path closes (end {r['end_gap_m']:.2f} m from its start): it has no end", value=r, motivated_by=ref)
    fields = [TRACK_ODOMETER_RAW, MAP_ODOMETER_CORRECTION, MAP_STATION, GT_LOOKAHEAD_DISTANCE, GT_STATION]
    thr = ("station + GT lookahead ≤ path length on every frame, on the stack's odometer and on Unity's station (FAIL: either at or past the end; FAIL: "
           f"stop rule geometry and the run ended on {TRACK_END_BACKSTOP_REASON} at the end)")
    odo_short = r["path_length_plan_m"] - r["station_max_m"]
    gt_short = r["path_length_m"] - r["gt_station_max_m"] if r["gt_station_recorded"] else None
    head = (f"open path, {r['path_length_plan_m']:.1f} m in plan view (end {r['end_gap_m']:.1f} m from its start); the run reached {r['station_max_m']:.1f} m "
            f"on the stack's odometer"
            + (f" and {r['gt_station_max_m']:.1f} of {r['path_length_m']:.1f} m on Unity's station" if r["gt_station_recorded"] else " (Unity's station not recorded)")
            + f", GT lookahead {r['gt_lookahead_m']:.2f} m" + ("" if r["gt_lookahead_recorded"] else " (not recorded — only the at-car fields are judged)")
            + f", stop rule: {r['stop_mode']}" + (f", run end: {r['run_end_reason']}" if r.get("run_end_reason") else ""))
    past, ahead = max(r["frames_past_end"], r["frames_past_end_gt"]), max(r["frames_lookahead_past_end"], r["frames_lookahead_past_end_gt"])
    behind = ""
    if gt_short is not None and odo_short - gt_short > MAP_ODOMETER_FAIL_M:
        behind = (f"; the stack's odometer ended {odo_short:.1f} m short of the end where Unity's station ended {gt_short:.1f} m short — the odometer is the "
                  "writer to fix (lint map_odometer_vs_gt: its seed, then its increments)")
    if past:
        return _finding(fid, title, "FAIL", f"{head} — {past} frame(s) at or past the end: the at-car ground truth there (cross-track, heading, "
                        "curvature, station) is the path's far side, not the road. Do not score this run; the stack must stop first "
                        f"(safety.track_end_stop_mode: geometry){behind}", value=r, threshold=thr, fields=fields, motivated_by=ref)
    if ahead and str(r["stop_mode"]) == "geometry" and r.get("run_end_reason") == TRACK_END_BACKSTOP_REASON:
        return _finding(fid, title, "FAIL", f"{head} — the geometry stop did not end this run: {ahead} frame(s) of lookahead ground truth lay past the last "
                        f"path sample and the corrupt-GT backstop ended it{behind}", value=r, threshold=thr, fields=fields, motivated_by=ref)
    if ahead:
        return _finding(fid, title, "WARN", f"{head} — {ahead} frame(s) whose lookahead ground truth (lane lines, lane centre) lies past "
                        f"the last path sample and is extrapolated; the at-car fields are still the road's{behind}", value=r, threshold=thr, fields=fields,
                        motivated_by=ref)
    margin = min(odo_short, gt_short if gt_short is not None else odo_short) - r["gt_lookahead_m"]
    return _finding(fid, title, "PASS", f"{head} — {margin:.1f} m short of the first extrapolated lookahead sample", value=r, threshold=thr, fields=fields,
                    motivated_by=ref)


def check_gt_station_quantisation(f: h5py.File) -> Dict[str, Any]:
    """The ground-truth station arm a recording carries agrees with its data (T-TRAFFIC-STATION-QUANTISED-1M, 2026-11-16).

    `GroundTruthReporter.FindClosestPointOnOval` returned the station of the NEAREST pre-sampled path vertex (1.0 m; 0.5 m on hairpin_15): every traffic gap
    moved in whole-spacing steps (L3d: step = spacing on 34–49 % of frames, the rest 0; a reactive follower's per-frame IDM |Δaccel| p95 0.35–0.53 m/s²) and
    the ego's road heading was a κ·spacing staircase on every arc (±κ·spacing/2 on the heading state of both lateral controllers). Two arms since the
    2026-11-16 player: `vehicle/gt_station_projection_traffic` (both ends of every gap) and `_ego` (everything else). Arm 1 + a staircase = FAIL (the
    projection is not reaching that consumer — fix GroundTruthReporter.FindTOnPath's caller); arm 0 / absent + a staircase = PASS, labelled legacy: the
    per-frame gap, actor-accel and heading-step numbers of that recording are the grid's, not the vehicles'. Arm 0 + continuous data = WARN (the label is
    not reaching the recording). SKIP without a moving gap or a constant-κ arc."""
    fid, title, ref = "gt_station_quantisation", "GT station arm agrees with the data (continuous ⇔ no sample-spacing staircase)", "T-TRAFFIC-STATION-QUANTISED-1M (2026-11-16)"
    r = gt_station_quantisation(f)
    tr, eg = r["traffic"], r["ego"]
    fields = [GT_STATION_ARM_TRAFFIC, GT_STATION_ARM_EGO, GT_STATION, TA_STATION, "vehicle/lane_traffic_leader_gap_m", "vehicle/lane_traffic_follower_gap_m",
              TA_GAP, "vehicle/road_heading_deg", GT_CURVATURE]
    if "residual_over_spacing" not in tr and "heading_hold_frac" not in eg and "station_hold_frac" not in eg:
        return _finding(fid, title, "SKIP", "no traffic gap with ≥ 100 closing frames and no constant-κ arc to read a staircase on", value=r, fields=fields, motivated_by=ref)
    label = {None: "absent (legacy player)", 0: "0 (nearest vertex)", 1: "1 (segment projection)"}
    parts, fails, warns = [], [], []
    if "residual_over_spacing" in tr:
        parts.append(f"traffic arm {label[tr['arm']]}: gap residual {tr['residual_over_spacing']:.2f} × the {r['spacing_m']:g} m spacing on {tr['worst_series']} "
                     f"(worst of {tr['series']}), step = spacing on {100 * tr['step_spacing_frac']:.0f} % of frames → {tr['state'] or 'indeterminate'}")
        if tr["arm"] == 1 and tr["state"] == "quantised":
            fails.append("the traffic arm is ON and the gaps are a staircase — TryGetRoadFrameMetricsAtWorldPosition is not on the projection")
        elif tr["arm"] != 1 and tr["state"] == "continuous":
            warns.append("the gaps are continuous but the traffic arm reads legacy — the arm is not reaching the recording")
        elif tr["arm"] != 1 and tr["state"] == "quantised":
            parts.append("legacy: per-frame gap steps and actor accel steps are the grid's — never tune IDM / MOBIL thresholds on them")
    if "heading_hold_frac" in eg or "station_hold_frac" in eg:
        hold = f"road heading held on {100 * eg['heading_hold_frac']:.0f} % of {eg['arc_frames']} constant-κ frames" if "heading_hold_frac" in eg else "no constant-κ arc"
        vert = f", station held on {100 * eg['station_hold_frac']:.0f} % of moving frames" if "station_hold_frac" in eg else ""
        parts.append(f"ego arm {label[eg['arm']]}: {hold}{vert} → {eg['state'] or 'indeterminate'}")
        if eg["arm"] == 1 and eg["state"] == "quantised":
            fails.append("the ego arm is ON and the road heading is a staircase — GetRoadFrameMetrics is not on the projection")
        elif eg["arm"] != 1 and eg["state"] == "continuous":
            warns.append("the ego station is continuous but the ego arm reads legacy — the arm is not reaching the recording")
    thr = (f"gap residual ÷ spacing > {GT_STATION_GAP_RESIDUAL_QUANTISED} = quantised, < {GT_STATION_GAP_RESIDUAL_CONTINUOUS} = continuous; heading held on > "
           f"{GT_STATION_HEADING_HOLD_QUANTISED:.0%} of constant-κ frames = quantised, < {GT_STATION_HEADING_HOLD_CONTINUOUS:.0%} = continuous; FAIL = arm 1 with a staircase")
    detail = "; ".join(parts)
    if fails:
        return _finding(fid, title, "FAIL", detail + "  ← " + "; ".join(fails), value=r, threshold=thr, fields=fields, motivated_by=ref)
    if warns:
        return _finding(fid, title, "WARN", detail + "  ← " + "; ".join(warns), value=r, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "PASS", detail, value=r, threshold=thr, fields=fields, motivated_by=ref)


def check_lmpc_heading_source(f: h5py.File) -> Dict[str, Any]:
    """The heading state the LMPC is driven on is the COURSE (velocity direction), not the body heading
    (T-GT-HEADING-IS-BODY-NOT-COURSE, 2026-11-10).

    The kinematic model row is ė = v·sin ψ, so ψ is the velocity direction by definition; on a steady arc the kinematic heading error
    is atan(ė/v) = 0 while Unity's body sits a sideslip β off its travel (mixed R200 +0.39°, sweeping R300 −0.27°, hill R100 +0.06°,
    sign of the turn). Fed as e_heading, β is a constant error the QP corrects through K_ψ: −(K_ψ/K_e)·β ≈ 0.05 m outside on mixed.
    On LMPC arc stretches: WARN when |mean(control/mpc_e_heading) − mean(travel − road)| > HEADING_SLIP_BAND_DEG (the travel direction
    from world positions is the course); PASS inside; SKIP without arcs. Reads tools/lmpc_plant_gain."""
    fid, title, ref = "lmpc_heading_source", "LMPC heading state is the course (velocity direction), not the body heading", "T-GT-HEADING-IS-BODY-NOT-COURSE (2026-11-10)"
    try:
        from tools.lmpc_plant_gain import arc_plant_gain, HEADING_SLIP_BAND_DEG, HEADING, POSITION, CAR_HEADING, ROAD_HEADING, COURSE_DELTA
    except Exception as exc:  # pragma: no cover
        return _finding(fid, title, "SKIP", f"helper unavailable: {exc!r}", motivated_by=ref)
    fields = [HEADING, POSITION, CAR_HEADING, ROAD_HEADING, COURSE_DELTA, "control/curvature_map_abs", "control/regime"]
    # T-LMPC-SLIP-MODEL-ON-REFERENCE-CURVATURE (2026-11-13): on a lane change the car drives the PATH's arcs; the steady-slip model must read
    # road κ + path κ. A window with |β_ss(κ_path, v)| > 0.2° while the model subtracted ~0° is the 11-12 gate's 0.19–0.35 m κ-proportional offset.
    try:
        try:
            from tools.lane_change_analysis import curvature_bias as _lccb
        except ImportError:  # pragma: no cover
            from lane_change_analysis import curvature_bias as _lccb  # type: ignore
        _cb = _lccb(f)
    except Exception:  # pragma: no cover
        _cb = {"status": "absent", "windows": []}
    if _cb.get("status") != "absent" and _cb.get("n_slip_unsubtracted", 0) > 0:
        w = max((w_ for w_ in _cb["windows"] if w_["slip_unsubtracted"]), key=lambda w_: w_["expected_beta_ss_p95_deg"])
        return _finding(fid, title, "WARN", f"path-arc sideslip unsubtracted on the lane change at t {w['t0_s']} s: β_ss(κ_path, v) {w['expected_beta_ss_p95_deg']:.2f}° "
                        f"(body slip {w['body_slip_p95_deg']}°) while the steady-slip model subtracted {w['slip_steady_subtracted_p95_deg']}° — it read the ROAD's κ "
                        f"(mpc_heading_slip_curvature_source {w['slip_curvature_source']}); through K_ψ/K_e this is a κ-proportional offset "
                        f"(e/κ {w['slope_m_per_inv_m']:+.1f} m per 1/m, peak {w['peak_abs_error_m']:.3f} m). Set mpc_heading_slip_curvature_source reference "
                        f"(T-LMPC-SLIP-MODEL-ON-REFERENCE-CURVATURE)",
                        value={"path_arc_windows": _cb["windows"], "slip_curvature_source": _cb.get("slip_curvature_source")},
                        threshold="β_ss(κ_road + κ_path, v) subtracted on every lane-change frame (|subtracted − expected| ≤ 0.2°)",
                        fields=fields + ["control/lane_change_curvature_ref", "control/mpc_heading_slip_steady_rad", "control/mpc_heading_slip_kappa_ref"], motivated_by=ref)
    missing = [k for k in (HEADING, POSITION, CAR_HEADING, ROAD_HEADING) if k not in f]
    if missing:
        return _skip(fid, title, missing, ref)
    r = arc_plant_gain(f)
    if r.get("arc_exit_verdict") == "memory":
        # T-LMPC-HEADING-SLIP-MEMORY-AT-ARC-EXIT (2026-11-11): the slow-slip filter's 3 s memory of a tight arc's steady slip, checked on the
        # exits the LMPC drove — before the arc-stretch verdict, which needs LMPC arcs (Stanley owns hairpin's / s_loop's).
        worst = max(r["arc_exits"], key=lambda e: e["error_deg"])
        return _finding(fid, title, "WARN", f"the LMPC's heading state is {worst['error_deg']:.2f}° off the body heading for 3 s after the arc exit at "
                        f"t {worst['t0_s']:.1f} s (the slip itself vanishes within 1 s): the slow-sideslip filter remembers the arc's steady slip — "
                        f"mpc_heading_slip_steady_model kappa_scheduled subtracts β_ss(κ, v) at once (T-LMPC-HEADING-SLIP-MEMORY-AT-ARC-EXIT)",
                        value={"arc_exit_verdict": "memory", "arc_exit_max_deg": r.get("arc_exit_max_deg"), "arc_exits": r.get("arc_exits"),
                               "heading_verdict": r.get("heading_verdict")}, threshold="|state − body| ≤ 1.0° in the 3 s after a tight-arc exit the LMPC drives",
                        fields=fields + ["control/mpc_heading_state_rad"], motivated_by=ref)
    if not r.get("present") or r.get("heading_verdict") in (None, "no_arc_frames", "unmeasured"):
        return _finding(fid, title, "SKIP", "no LMPC arc frames with a measurable course (the body slip is an arc quantity)",
                        value={"heading_verdict": r.get("heading_verdict"), "arc_exit_verdict": r.get("arc_exit_verdict"),
                               "arc_exits_truncated": r.get("arc_exits_truncated", [])}, fields=fields, motivated_by=ref)
    value = {"heading_verdict": r["heading_verdict"], "heading_source": r["heading_source"],
             "qp_heading_minus_course_deg": round(r["qp_heading_minus_course_deg"], 3) if np.isfinite(r["qp_heading_minus_course_deg"]) else None,
             "body_slip_deg": round(r["body_slip_deg"], 3) if np.isfinite(r["body_slip_deg"]) else None,
             "stretches": [{k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else (None if isinstance(v, float) else v))
                            for k, v in s.items() if k in ("t0_s", "t1_s", "kappa_map", "speed_mps", "heading_bias_deg", "travel_minus_road_deg",
                                                            "body_slip_deg", "course_delta_recorded_deg", "qp_heading_minus_course_deg", "at_car_mean")}
                           for s in r["stretches"]]}
    thr = f"|ψ_qp − (course − road)| ≤ {HEADING_SLIP_BAND_DEG}° on steady LMPC arcs; |state − body| ≤ 1.0° in the 3 s after a tight-arc exit the LMPC drives"
    value["arc_exit_verdict"] = r.get("arc_exit_verdict"); value["arc_exit_max_deg"] = r.get("arc_exit_max_deg")
    value["arc_exits"] = [{k_: (round(v_, 3) if isinstance(v_, float) else v_) for k_, v_ in e.items()} for e in r.get("arc_exits", [])]
    value["arc_exits_truncated"] = [{k_: (round(v_, 3) if isinstance(v_, float) else v_) for k_, v_ in e.items()} for e in r.get("arc_exits_truncated", [])]
    if r["heading_verdict"] == "qp_heading_is_course":
        return _finding(fid, title, "PASS", f"ψ fed to the QP is within {r['qp_heading_minus_course_deg']:+.3f}° of the course on the arcs "
                        f"(body slip {r['body_slip_deg']:+.2f}°; source {r['heading_source']}; arc exits {r.get('arc_exit_verdict')})", value=value, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "WARN", f"the LMPC's heading state carries the body slip: ψ_qp − course {r['qp_heading_minus_course_deg']:+.2f}° "
                    f"(body − travel {r['body_slip_deg']:+.2f}°; mpc_heading_error_source {r['heading_source']}) — the kinematic model's ψ is the "
                    f"velocity direction; through K_ψ this parks the car −(K_ψ/K_e)·β outside the arc. Fix the heading SOURCE, never q_heading",
                    value=value, threshold=thr, fields=fields, motivated_by=ref)



def check_signal_integrity_heading_source(f: h5py.File) -> Dict[str, Any]:
    """Independently audit evidence for every PP gate omitted by active-writer scoring."""
    fid='signal_integrity_heading_source'
    title="SignalIntegrity heading gate follows the fully selected heading writer"
    fields=['trajectory/diag_heading_zero_gate_active','control/pp_pipeline_bypass_active',
            'control/regime','control/regime_blend_weight','control/mpc_state_feedback_active',
            'control/mpc_gt_heading_error_rad','control/mpc_fallback_active']
    if fields[0] not in f:
        return _skip(fid,title,fields,'C29 active-heading source provenance')
    n=_sf.frame_count(f);flag,source=_sf.heading_suppression_flag(f,n)
    legacy=np.asarray(f[fields[0]][:n],dtype=float)
    if flag is None or legacy.ndim!=1 or len(flag)!=len(legacy) or len(legacy)!=n:
        return _finding(fid,title,'FAIL','Unaligned heading-gate population',fields=fields)
    dropped=(legacy>.5)&~(flag>.5)
    verified=np.ones(len(legacy),dtype=bool)
    if dropped.any():
        for key,expected in zip(fields[1:],[1.,1.,1.,1.,None,0.]):
            proof=np.zeros(len(legacy),dtype=bool)
            if key in f and f[key].ndim==1 and len(f[key])>=len(legacy):
                a=np.asarray(f[key][:len(legacy)],dtype=float);m=len(a)
                proof[:m]=np.isfinite(a)
                if expected is not None:proof[:m]&=a==expected
            verified&=proof
    bad=np.flatnonzero(dropped&~verified).tolist()
    return _finding(fid,title,'FAIL' if bad else 'PASS',
        'Every unused PP gate has complete direct LMPC ownership evidence' if not bad else 'Heading gate omitted without writer evidence',
        value=dict(source=source,unused_pp_flags=int(np.count_nonzero(dropped)),unproven_rows=bad),
        threshold='Exact fully selected LMPC, finite direct heading and no fallback; otherwise legacy gate',
        fields=fields)

def check_signal_integrity_rate_limit_source(f: h5py.File) -> Dict[str, Any]:
    """SignalIntegrity's rate-limiter saturation reads the ACTIVE writer's flag (T-METRIC-SI-RATE-LIMIT-BYPASSED-PIPELINE, 2026-11-13).
    The legacy source — trajectory/diag_ref_x_rate_limit_active, the trajectory layer's limiter on the PERCEPTION reference — saturates on
    a multi-lane road where the CV detector pairs dashed dividers (highway_3lane: 47 % of the run) while no LMPC command passes through it;
    the deduction read −20 on every 11-12 lane-change run. WARN-class and report-only for the writer: WARN when the legacy flag saturates
    > 30 % of the approach frames the PP pipeline did NOT own (the perception symptom, T-PERC-MULTILANE-CV-FALLBACK) — the scored flag is
    the active writer's and is reported beside it. PASS otherwise; SKIP without approach frames or without the flags. The legacy rate is also split by
    control/target_lane_index outside the lane-change windows (value legacy_ref_x_by_target_lane) — read it before comparing two runs' shares."""
    fid, title, ref = "signal_integrity_rate_limit_source", "SignalIntegrity rate-limiter saturation reads the active writer's limiter", "T-METRIC-SI-RATE-LIMIT-BYPASSED-PIPELINE (2026-11-13)"
    fields = ["trajectory/diag_ref_x_rate_limit_active", "control/mpc_rate_limiter_active", "control/pp_pipeline_bypass_active", "control/regime", "trajectory/reference_point_curvature",
              TARGET_LANE_IDX]
    if "trajectory/diag_ref_x_rate_limit_active" not in f and "control/mpc_rate_limiter_active" not in f:
        return _skip(fid, title, fields[:2], ref)
    n = _sf.frame_count(f)
    kc = None
    for key in ("trajectory/reference_point_curvature", "control/path_curvature_input", "ground_truth/path_curvature"):
        if key in f:
            kc = np.asarray(f[key][:n], dtype=float).reshape(-1); break
    if kc is None or len(kc) == 0:
        return _skip(fid, title, ["trajectory/reference_point_curvature"], ref)
    flag, source = _sf.rate_limit_saturation_flag(f, n)
    legacy = np.asarray(f["trajectory/diag_ref_x_rate_limit_active"][:n], dtype=float).reshape(-1) if "trajectory/diag_ref_x_rate_limit_active" in f else None
    byp = np.asarray(f["control/pp_pipeline_bypass_active"][:n], dtype=float).reshape(-1) if "control/pp_pipeline_bypass_active" in f else None
    m = min(len(kc), len(flag) if flag is not None else len(kc), len(legacy) if legacy is not None else len(kc), len(byp) if byp is not None else len(kc))
    approach = np.abs(kc[:m]) > 0.0005
    n_app = int(approach.sum())
    if n_app < 30:
        return _finding(fid, title, "SKIP", f"{n_app} approach frames (|κ_ref| > 0.0005) — the deduction needs 30", value={"n_approach": n_app, "source": source}, fields=fields, motivated_by=ref)
    scored_rate = float(np.mean(np.asarray(flag[:m]) > 0.5) * 0.0 + np.sum((np.asarray(flag[:m]) > 0.5) & approach) / n_app * 100.0) if flag is not None else float("nan")
    legacy_rate = float(np.sum((legacy[:m] > 0.5) & approach) / n_app * 100.0) if legacy is not None else float("nan")
    bypassed_legacy_rate = float("nan")
    if legacy is not None and byp is not None:
        bm = approach & (byp[:m] > 0.5)
        bypassed_legacy_rate = float(np.sum((legacy[:m] > 0.5) & bm) / max(int(bm.sum()), 1) * 100.0) if bm.any() else 0.0
    value = {"source": source, "scored_saturation_pct": round(scored_rate, 1) if np.isfinite(scored_rate) else None,
             "legacy_ref_x_saturation_pct": round(legacy_rate, 1) if np.isfinite(legacy_rate) else None,
             "legacy_ref_x_on_bypassed_frames_pct": round(bypassed_legacy_rate, 1) if np.isfinite(bypassed_legacy_rate) else None, "n_approach": n_app,
             "switch": _sf.registry_switches().get("signal_integrity_rate_limit_source")}
    # by target lane, outside a lane-change window. 2026-11-22: on the three-lane road the saturation is the MIDDLE lane's (asleep L set: 63 % of the lane-1
    # arc frames, 2 % in lane 0, 0 % in lane 2 — both lines beside the car are dashed there), so the whole-run share reads the time spent in lane 1
    by_lane: Dict[str, Any] = {}
    if legacy is not None and byp is not None and TARGET_LANE_IDX in f:
        tl = np.asarray(f[TARGET_LANE_IDX][:n], dtype=float).reshape(-1)
        if len(tl) >= m:
            tl = np.round(tl[:m]); outside = approach & (byp[:m] > 0.5) & np.isfinite(tl)
            try:
                try:
                    from tools.lane_change_analysis import window_mask as _lcwm
                except ImportError:  # pragma: no cover
                    from lane_change_analysis import window_mask as _lcwm  # type: ignore
                _w = np.zeros(m, dtype=bool); _wm = np.asarray(_lcwm(f, n), dtype=bool)[:m]; _w[:len(_wm)] = _wm; outside &= ~_w
            except Exception:  # pragma: no cover
                pass
            for lane in sorted({int(x) for x in tl[outside]}):
                mk = outside & (tl == lane)
                by_lane[str(lane)] = {"frames": int(mk.sum()), "legacy_ref_x_saturation_pct": round(float(np.mean(legacy[:m][mk] > 0.5) * 100.0), 1)}
    value["legacy_ref_x_by_target_lane"] = by_lane
    lanes = ("; by target lane outside a change: " + ", ".join(f"lane {k} {v['legacy_ref_x_saturation_pct']:.0f} % of {v['frames']}" for k, v in by_lane.items())) if len(by_lane) > 1 else ""
    thr = "scored flag = the active writer's; legacy perception-reference limiter ≤ 30 % on bypassed approach frames (else the perception reference is saturating — report-only)"
    if np.isfinite(bypassed_legacy_rate) and bypassed_legacy_rate > 30.0:
        return _finding(fid, title, "WARN", f"the trajectory layer's perception-reference rate limiter saturated on {bypassed_legacy_rate:.0f} % of the approach frames the "
                        f"LMPC/Stanley owned (scored flag [{source}]: {scored_rate:.0f} %) — a perception-reference symptom (T-PERC-MULTILANE-CV-FALLBACK), not a "
                        f"controller limiter; the legacy SignalIntegrity source would have deducted {min(20.0, max(0.0, (legacy_rate - 30.0) * 0.4)):.0f} for it{lanes}",
                        value=value, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "PASS", f"scored flag [{source}] saturates {scored_rate:.1f} % of {n_app} approach frames (legacy ref_x {legacy_rate:.1f} %){lanes}",
                    value=value, threshold=thr, fields=fields, motivated_by=ref)


def check_regime_transition_partner(f: h5py.File) -> Dict[str, Any]:
    """A regime crossfade blends from the OUTGOING controller's last command (T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE, 2026-11-11).
    WARN-class: inside a window (regime_blend_weight < 1) a partner further than 0.05 from BOTH parties (the command sent before the
    window and the incoming controller's own command) means a third controller's opinion entered the command — under the legacy `pp_pipeline` arm the Pure Pursuit pipeline's live command on the perception reference
    (highway_3lane launch: 0.70 while both parties read 0). Files without the partner fields use the PP pipeline's final command as the
    legacy partner estimate. SKIP without blend fields; PASS with no transitions."""
    fid, title, ref = "regime_transition_partner", "Regime crossfade blends from the outgoing controller's command", "T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE (2026-11-11)"
    try:
        from tools.regime_transitions import transition_windows, F_PARTNER, F_SOURCE, F_W, F_SENT, INJECTION_WARN_CMD
    except Exception as exc:  # pragma: no cover
        return _finding(fid, title, "SKIP", f"helper unavailable: {exc!r}", motivated_by=ref)
    fields = [F_W, F_SENT, F_PARTNER, F_SOURCE]
    r = transition_windows(f)
    thr = f"|partner − nearest party (outgoing or incoming command)| ≤ {INJECTION_WARN_CMD} inside every blend window"
    if r["status"] == "absent":
        return _finding(fid, title, "SKIP", "no regime blend fields", fields=fields, motivated_by=ref)
    if r["status"] == "no_transitions":
        return _finding(fid, title, "PASS", "no regime transition in this recording", value=r, threshold=thr, fields=fields, motivated_by=ref)
    if r["status"] == "legacy_fields":
        return _finding(fid, title, "SKIP", f"{r['n_windows']} window(s) but no partner field or PP command to estimate it", value=r, fields=fields, motivated_by=ref)
    est = " (partner estimated from the PP pipeline's final command: pre-11-11 file)" if r.get("partner_estimated") else ""
    if r["status"] == "ok":
        return _finding(fid, title, "PASS", f"{r['n_windows']} window(s), max |partner − nearest party| {r['max_injection']:.3f} (sources {r['source_counts']}){est}",
                        value=r, threshold=thr, fields=fields, motivated_by=ref)
    worst = max(r["windows"], key=lambda w: w["partner_max_dev"])
    return _finding(fid, title, "WARN", f"{r['n_windows']} window(s); at t {worst['t0_s']:.1f} s {worst['from_name']}→{worst['to_name']} the partner "
                    f"({worst['source']}) sat {worst['partner_max_dev']:.3f} from both parties (outgoing {worst['outgoing_cmd']:+.3f}) — a third controller's "
                    f"reference entered the crossfade (legacy pp_pipeline arm: PP live on the perception reference); control.regime.transition_blend_partner stanley_law{est}",
                    value=r, threshold=thr, fields=fields, motivated_by=ref)


def check_regime_handoff_lead(f: h5py.File) -> Dict[str, Any]:
    """A tight-curve hand-off arms within the hand-off horizon (T-REGIME-PREVIEW-HANDOFF-TOO-EARLY, 2026-11-11). WARN-class: a Stanley
    window more than 3 s before the next tight arc at the car (legacy guard: the NEXT curve's κ however far away — mixed 7 s), or Stanley
    holding a straight with at-car rms > 0.05 m (its straight-line oscillation at speed). PASS when every hand-off leads by ≤ 3 s; SKIP
    without a Stanley window."""
    fid, title, ref = "regime_handoff_lead", "Stanley hand-off arms within the hand-off horizon of the arc", "T-REGIME-PREVIEW-HANDOFF-TOO-EARLY (2026-11-11)"
    try:
        from tools.regime_transitions import transition_windows, F_W, F_REGIME, F_KAPPA, HANDOFF_LEAD_WARN_S, STRAIGHT_HOLD_RMS_WARN_M
    except Exception as exc:  # pragma: no cover
        return _finding(fid, title, "SKIP", f"helper unavailable: {exc!r}", motivated_by=ref)
    fields = [F_W, F_REGIME, F_KAPPA]
    r = transition_windows(f)
    thr = f"lead to the next tight arc ≤ {HANDOFF_LEAD_WARN_S} s and at-car rms on a Stanley-held straight ≤ {STRAIGHT_HOLD_RMS_WARN_M} m"
    if r["status"] in ("absent", "no_transitions") or r.get("handoff_status") in (None, "no_stanley_handoff"):
        return _finding(fid, title, "SKIP", "no Stanley hand-off into a tight arc in this recording", value=r, fields=fields, motivated_by=ref)
    if r["handoff_status"] == "ok":
        return _finding(fid, title, "PASS", f"max lead {r['max_lead_s']:.1f} s, max straight-hold rms {r['max_straight_hold_rms_m']:.3f} m",
                        value=r, threshold=thr, fields=fields, motivated_by=ref)
    worst = max((w for w in r["windows"] if "lead_s" in w), key=lambda w: (w.get("lead_s") if np.isfinite(w.get("lead_s", float("nan"))) else -1.0))
    return _finding(fid, title, "WARN", f"Stanley took over {worst['lead_s']:.1f} s before the arc (t {worst['t0_s']:.1f} s) and held the straight for "
                    f"{worst['straight_hold_s']:.1f} s at at-car rms {worst['straight_hold_rms_m']:.3f} m — the regime guard previewed beyond the hand-off horizon "
                    f"(control.regime.regime_preview_mode handoff_horizon) or Stanley oscillates on straights at this speed (T-STANLEY-ERROR-VS-SPEED)",
                    value=r, threshold=thr, fields=fields, motivated_by=ref)


def check_lane_reference_identity(f: h5py.File) -> Dict[str, Any]:
    """The LaneModel's reference equals Unity's selected-lane cross-track while the target lane is the selected lane
    (T-CAP-MULTILANE-HIGHWAY Phase 2, 2026-11-11). FAIL-class: a difference is a frame / sign / indexing defect in the new reference path
    (the same quantity computed twice from the same Unity state); SKIP without the Phase 2 fields or without lane_model frames."""
    fid, title, ref = "lane_reference_identity", "LaneModel reference equals Unity's selected-lane cross-track (target == selected)", "T-CAP-MULTILANE-HIGHWAY Phase 2 (2026-11-11)"
    try:
        from tools.lane_compliance import lane_reference_identity, F_REF_CT, F_REF_SOURCE, F_CT_SEL, F_TARGET, LANE_REFERENCE_IDENTITY_TOL_M
    except Exception as exc:  # pragma: no cover
        return _finding(fid, title, "SKIP", f"helper unavailable: {exc!r}", motivated_by=ref)
    fields = [F_REF_CT, F_REF_SOURCE, F_CT_SEL, F_TARGET]
    r = lane_reference_identity(f)
    thr = f"|lane_reference_cross_track − selected_lane_cross_track| ≤ {LANE_REFERENCE_IDENTITY_TOL_M} m on every lane_model frame with target == selected"
    if r["status"] == "absent":
        return _finding(fid, title, "SKIP", "no Phase 2 lane-reference fields (recording before 2026-11-11)", fields=fields, motivated_by=ref)
    if r["status"] == "no_lane_model_frames":
        return _finding(fid, title, "SKIP", f"the reference never came from the LaneModel (sources {r['source_counts']})", value=r, fields=fields, motivated_by=ref)
    if r["status"] == "ok":
        return _finding(fid, title, "PASS", f"{r['n_checked']} lane_model frames, max |Δ| {r['max_abs_diff_m']:.5f} m (sources {r['source_counts']})",
                        value=r, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "FAIL", f"{r['n_bad']} of {r['n_checked']} lane_model frames differ from Unity's selected-lane cross-track (max |Δ| "
                    f"{r['max_abs_diff_m']:.3f} m) — a frame / sign / lane-index defect in av_stack/lane_model.py or the GT lane fields; fix the WRITER",
                    value=r, threshold=thr, fields=fields, motivated_by=ref)


def check_target_lane_command_latency(f: h5py.File) -> Dict[str, Any]:
    """The ego's commit reaches Unity promptly (T-LANE-CHANGE-COMMIT-TRANSPORT, 2026-11-18): Unity's selected lane — and with it the GT
    selected-lane fields, the radar association and a scenario's `accel_on_ego_commit` trigger — follows the commanded target lane within
    a few frames. The bridge holds one latest command; while only the camera writer's carried the target lane, the inter-frame writer's
    overwrote it and the commit landed 0.07–0.82 s late, cadence-dependent. WARN names the transport arm; SKIP without a target change."""
    fid, title, ref = "target_lane_command_latency", "Commanded target lane reaches Unity's selected lane promptly", "T-LANE-CHANGE-COMMIT-TRANSPORT (2026-11-18)"
    try:
        from tools.lane_compliance import target_lane_command_latency, F_TARGET, F_SEL_IDX, TARGET_LANE_COMMAND_LATENCY_WARN_S as lim
    except Exception as exc:  # pragma: no cover
        return _finding(fid, title, "SKIP", f"helper unavailable: {exc!r}", motivated_by=ref)
    fields = [F_TARGET, F_SEL_IDX]
    r = target_lane_command_latency(f)
    if r["status"] == "absent":
        return _finding(fid, title, "SKIP", "no target-lane / selected-lane fields (recording before 2026-11-11)", fields=fields, motivated_by=ref)
    if r["status"] == "no_change":
        return _finding(fid, title, "SKIP", "the target lane never changed", fields=fields, motivated_by=ref)
    arm = None
    try:
        raw = f[SNAPSHOT][0]
        cfg = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
        arm = (((cfg.get("behavior") or {}).get("lane_change") or {}).get("target_lane_command_writers"))
    except Exception:
        pass
    r["writers_arm"] = arm
    thr = f"every target-lane change shows in Unity's selected lane within {lim} s"
    late = [x for x in r["latency_s"] if x > lim]
    head = f"{r['n_changes']} target-lane change(s): latency {r['latency_s']} s ({r['latency_frames']} frames), {r['unapplied']} never applied; writers arm {arm or 'absent (camera_only)'}"
    if not late and not r["unapplied"]:
        return _finding(fid, title, "PASS", head, value=r, threshold=thr, fields=fields, motivated_by=ref)
    why = ("  ← the inter-frame writer's command carries no target lane and overwrites the camera writer's (set behavior.lane_change."
           "target_lane_command_writers: all)" if arm != "all" else "  ← with BOTH writers carrying it: read the bridge / Unity command poll, not the planner")
    return _finding(fid, title, "WARN", head + why + "; a scenario's ego-commit trigger and the GT selected-lane fields are late by the same time",
                    value=r, threshold=thr, fields=fields, motivated_by=ref)


def check_lane_change_reference_replay(f: h5py.File) -> Dict[str, Any]:
    """The reference the controller was steered to during a lane change is the commanded path (T-CAP-MULTILANE-HIGHWAY Phase 3, 2026-11-12).
    FAIL-class: `lane_reference_cross_track_m` must equal road-frame offset − `lane_reference_offset_m` on every frame (1 mm), and on a
    committed change the recorded offset must follow the minimum-jerk path rebuilt from the commit frame (5 mm). A mismatch is a defect in
    the orchestrator's reference helpers / lane_change_reference.py — fix the WRITER; the scorer's lane-change substitution trusts this."""
    fid, title, ref = "lane_change_reference_replay", "Lane-change reference equals the commanded path (algebra 1 mm; minimum-jerk replay 5 mm)", "T-CAP-MULTILANE-HIGHWAY Phase 3 (2026-11-12)"
    try:
        from tools.lane_change_analysis import reference_replay, F_REF_OFF, F_REF_CT, F_RFO, F_DUR, F_REASON, ALGEBRA_TOL_M, PATH_TOL_M
    except Exception as exc:  # pragma: no cover
        return _finding(fid, title, "SKIP", f"helper unavailable: {exc!r}", motivated_by=ref)
    fields = [F_REF_OFF, F_REF_CT, F_RFO, F_DUR, F_REASON]
    r = reference_replay(f)
    thr = f"|ref_ct − (rfo − ref_offset)| ≤ {ALGEBRA_TOL_M} m every frame; |ref_offset − path| ≤ {PATH_TOL_M} m on committed paths"
    if r["status"] == "absent":
        return _finding(fid, title, "SKIP", "no Phase 3 lane-change reference fields (recording before 2026-11-12)", fields=fields, motivated_by=ref)
    if r["status"] == "no_frames":
        return _finding(fid, title, "SKIP", "no frames with a lane reference offset", value=r, fields=fields, motivated_by=ref)
    detail = (f"algebra on {r['n_checked']} frames max |Δ| {r['max_abs_diff_m']:.5f} m; {r['n_paths']} committed path(s) ({r['n_aborted']} aborted, skipped) "
              f"max |Δ| {r['path_max_abs_diff_m']:.4f} m")
    if r["status"] == "ok":
        return _finding(fid, title, "PASS", detail, value=r, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "FAIL", detail + f" — {r['n_bad']} algebra / {len(r.get('path_bad_frames', []))} path frames differ: the reference the controller "
                    "followed is not the commanded path; fix av_stack/orchestrator.py's reference helpers / lane_change_reference.py (the WRITER)",
                    value=r, threshold=thr, fields=fields, motivated_by=ref)


LANE_TRAFFIC_GAP_TOL_M = 2.0      # Phase 4 (2026-11-14): the GT table's own-lane leader (bumper gap) vs the radar's accepted lead — the same object seen by the truth and the sensor
LANE_TRAFFIC_SPEED_TOL_MPS = 1.0
LANE_TRAFFIC_GAP_TOL_FRAC = 0.03      # relative tolerance at range (the L3 run read 4–8 m at 180–220 m on the R500 corner: chord vs arc, lateral offset during the change)
LANE_TRAFFIC_BAD_FRAC = 0.05      # WARN above this fraction of accepted-lead frames


def lane_traffic_vs_radar(f: h5py.File) -> Dict[str, Any]:
    """Phase 4 (2026-11-14, T-CAP-MULTILANE-HIGHWAY): on frames where the forward radar holds an ACCEPTED lead, the GT lane table's leader in the radar's
    target lane must be the same object: |table gap − range offset − radar gap| ≤ 2 m and |speeds| ≤ 1 m/s. Returns {available, n_frames, bad_frac,
    worst_gap_diff_m, worst_speed_diff_mps, frames (bad frame indices), table_present}."""
    out: Dict[str, Any] = {"available": False, "table_present": False, "n_frames": 0, "bad_frac": float("nan"), "worst_gap_diff_m": float("nan"),
                           "worst_speed_diff_mps": float("nan"), "frames": []}
    need = ["vehicle/lane_traffic_leader_gap_m", "vehicle/lane_traffic_leader_speed_mps", "vehicle/radar_fwd_detected", "vehicle/radar_fwd_distance_m",
            "vehicle/radar_fwd_target_lane_index", "vehicle/radar_fwd_target_speed_mps"]
    if any(k not in f for k in need):
        return out
    lg = np.asarray(f["vehicle/lane_traffic_leader_gap_m"][:], dtype=float); ls = np.asarray(f["vehicle/lane_traffic_leader_speed_mps"][:], dtype=float)
    out["table_present"] = bool(np.any(lg >= 0.0))
    if not out["table_present"]:
        return out
    det = np.asarray(f["vehicle/radar_fwd_detected"][:], dtype=float) > 0.5; rg = np.asarray(f["vehicle/radar_fwd_distance_m"][:], dtype=float)
    lane = np.asarray(f["vehicle/radar_fwd_target_lane_index"][:], dtype=float); rs = np.asarray(f["vehicle/radar_fwd_target_speed_mps"][:], dtype=float)
    # the radar's lane INDEX is −1 on every player to date (the candidate is authored by metre offset); derive it from the recorded lane offset like
    # LaneTraffic.from_radar_candidate does: round(offset / w + (N − 1)/2)
    if "vehicle/radar_fwd_target_lane_offset_m" in f:
        _lo = np.asarray(f["vehicle/radar_fwd_target_lane_offset_m"][:], dtype=float)
        _n = float(np.nanmedian(np.asarray(f["ground_truth/lane_count"][:], dtype=float))) if "ground_truth/lane_count" in f else float(lg.shape[1])
        _w = float(np.nanmedian(np.asarray(f["ground_truth/lane_width_m"][:], dtype=float))) if "ground_truth/lane_width_m" in f else 3.6
        _derived = np.clip(np.round(_lo / max(_w, 0.1) + (max(_n, 1.0) - 1.0) * 0.5), 0, max(_n, 1.0) - 1)
        lane = np.where(lane < 0, _derived, lane)
    cfg = read_snapshot(f) or {}
    off = float(((cfg.get("acc") or {}).get("radar_range_offset_m", 4.43)) or 4.43)
    n = min(len(lg), len(det)); idx = [i for i in range(n) if det[i] and 0 <= int(lane[i]) < lg.shape[1] and lg[i, int(lane[i])] >= 0.0 and rg[i] > 0.5]
    out["available"] = True; out["n_frames"] = len(idx)
    if not idx:
        return out
    gd = np.array([abs(max(0.0, lg[i, int(lane[i])] - off) - rg[i]) for i in idx]); sd = np.array([abs(ls[i, int(lane[i])] - rs[i]) if np.isfinite(rs[i]) else 0.0 for i in idx])
    rng = np.array([rg[i] for i in idx])
    bad = (gd > np.maximum(LANE_TRAFFIC_GAP_TOL_M, LANE_TRAFFIC_GAP_TOL_FRAC * rng)) | (sd > LANE_TRAFFIC_SPEED_TOL_MPS)   # the radar's Euclidean range vs the table's arc gap: 3 % at 200 m
    out["bad_frac"] = float(np.mean(bad)); out["worst_gap_diff_m"] = float(gd.max()); out["worst_speed_diff_mps"] = float(sd.max())
    out["frames"] = [int(idx[k]) for k in np.where(bad)[0]]
    return out


def check_lane_traffic_vs_radar(f: h5py.File) -> Dict[str, Any]:
    """The ground-truth per-lane traffic table (Unity, Phase 4, 2026-11-14 — the behaviour layer's MOBIL view) agrees with the forward radar's accepted
    lead about the SAME object: own-lane leader bumper gap within 2 m and speed within 1 m/s on every accepted-lead frame. WARN above 5 % of those
    frames (a lane-index, offset or arc-wrap defect in one writer — the ACC and the planner would then see different traffic). SKIP without the table
    (pre-rebuild player, single-lane road) or without an accepted lead."""
    fid, title, ref = "lane_traffic_vs_radar", "GT lane-traffic table agrees with the forward radar's accepted lead (same object, gap ± 2 m, speed ± 1 m/s)", "T-CAP-MULTILANE-HIGHWAY Phase 4 (2026-11-14)"
    r = lane_traffic_vs_radar(f)
    fields = ["vehicle/lane_traffic_leader_gap_m", "vehicle/lane_traffic_leader_speed_mps", "vehicle/radar_fwd_distance_m", "vehicle/radar_fwd_target_lane_index"]
    if not r["table_present"]:
        return _finding(fid, title, "SKIP", "no GT lane-traffic table (player before the 2026-11-14 rebuild, or no same-direction actor)", fields=fields, motivated_by=ref)
    if not r["n_frames"]:
        return _finding(fid, title, "SKIP", "table present but the radar accepted no lead", value=r, fields=fields, motivated_by=ref)
    detail = (f"{r['n_frames']} accepted-lead frames: {100 * r['bad_frac']:.1f} % beyond tolerance; worst gap diff {r['worst_gap_diff_m']:.2f} m, worst speed diff "
              f"{r['worst_speed_diff_mps']:.2f} m/s")
    thr = f"≤ {100 * LANE_TRAFFIC_BAD_FRAC:.0f} % of accepted-lead frames with |Δgap| > max({LANE_TRAFFIC_GAP_TOL_M} m, {100 * LANE_TRAFFIC_GAP_TOL_FRAC:.0f} % of range) or |Δv| > {LANE_TRAFFIC_SPEED_TOL_MPS} m/s"
    val = {k: v for k, v in r.items() if k != "frames"}; val["n_bad"] = len(r["frames"])
    if r["bad_frac"] > LANE_TRAFFIC_BAD_FRAC:
        return _finding(fid, title, "WARN", detail + "  ← the truth and the sensor disagree about the lead: a lane-index / offset / arc-wrap defect in one writer", value=val, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "PASS", detail, value=val, threshold=thr, fields=fields, motivated_by=ref)


_OUTRAN_REMEDY = {   # 2026-11-26: whose item an outrun design speed is (tools/lane_change_analysis.outran_cause)
    "sizing_input": "the car was commanded above it: read the free-flow speed at the commit (behavior.lane_change.free_flow_speed_source)",
    "speed_overshoot": "the car was above its own speed target: a speed-loop item (lint speed_hold_authority, T-LONG-LAUNCH-OVERSHOOT), not a sizing input",
    "unattributed": "no commanded target recorded: read the free-flow speed at the commit (behavior.lane_change.free_flow_speed_source) and the speed hold",
}


def check_lane_change_decision_contract(f: h5py.File) -> Dict[str, Any]:
    """Every committed lane change satisfied MOBIL's own rules as recorded (T-CAP-MULTILANE-HIGHWAY Phase 3, 2026-11-12): incentive above
    Δa_th, safety margin ≥ 0, a road that permits changes, a duration within max_duration_s, the LMPC regime on the frame before. WARN-class:
    a violation is a behaviour-layer defect (behavior/lane_change.py), never a controller or scorer item."""
    fid, title, ref = "lane_change_decision_contract", "Every committed lane change met MOBIL's incentive / safety / permission / budget / regime rules", "T-CAP-MULTILANE-HIGHWAY Phase 3 (2026-11-12)"
    try:
        from tools.lane_change_analysis import decision_contract, F_REASON, F_INC, F_MARGIN, F_DUR, F_PERMITTED, F_REGIME
    except Exception as exc:  # pragma: no cover
        return _finding(fid, title, "SKIP", f"helper unavailable: {exc!r}", motivated_by=ref)
    fields = [F_REASON, F_INC, F_MARGIN, F_DUR, F_PERMITTED, F_REGIME]
    r = decision_contract(f)
    if r["status"] == "absent":
        return _finding(fid, title, "SKIP", "no Phase 3 decision fields (recording before 2026-11-12)", fields=fields, motivated_by=ref)
    val = {k: v for k, v in r.items() if k != "events"}
    thr = f"incentive > {r.get('threshold_mps2', 0.3):.2f} m/s², margin ≥ 0, permitted, in-lane time (in-lane fraction × path length ÷ commit speed) ≤ {r.get('max_duration_s', 6.0):.1f} s, regime 1 before the commit; car accel p95 ≤ a_rem and ρ_measured ≤ ρ_planner + 0.10; car max speed ≤ 1.05 × the path's design speed (length ÷ duration)"
    # 2026-11-13 (T-LANE-CHANGE-OVERHEAD-REIDENTIFY): the budget rule — the planner reserves ρ for the tracking loop; the car must stay inside a_rem
    try:
        try:
            from tools.lane_change_analysis import tracking_overhead as _lcto
        except ImportError:  # pragma: no cover
            from lane_change_analysis import tracking_overhead as _lcto  # type: ignore
        _to = _lcto(f)
    except Exception:  # pragma: no cover
        _to = {"status": "absent", "changes": []}
    val["tracking_overhead"] = {k: v for k, v in _to.items() if k != "changes"}; val["tracking_overhead_changes"] = _to.get("changes", [])
    if _to.get("status") in ("over_budget", "under_reserved"):
        worst = max(_to["changes"], key=lambda c: (c["car_over_budget"], c["rho_measured"] or 0.0))
        return _finding(fid, title, "WARN", f"lane change at t {worst['t0_s']} s: car accel p95 {worst['car_p95']:.2f} vs the path's {worst['path_p95']:.2f} → ρ_measured "
                        f"{(worst['rho_measured'] if worst['rho_measured'] is not None else float('nan')):+.2f} against the planner's ρ {worst['rho_planner']:.2f} (a_rem {worst['a_rem']:.2f}) — "
                        + ("the CAR EXCEEDED the budget the path was sized for: the reserve failed" if worst["car_over_budget"] else "under-reserved by more than the identification scatter")
                        # 2026-11-26 (T-LC-DESIGN-SPEED-RAMPING): a_rem assumes the path is driven at its design speed — name the sizing input when it was not
                        + (f"; the car drove the path at {worst['speed_over_design']:.2f} × its design speed ({worst['v_max_mps']:.1f} vs {worst['design_speed_mps']:.1f} m/s), so the PATH "
                           "asked for more than it was sized for — " + _OUTRAN_REMEDY.get(worst.get("outran_cause"), _OUTRAN_REMEDY["unattributed"]) + ", do NOT re-identify ρ on this run"
                           if worst.get("outran_design_speed") else
                           "; re-identify behavior.lane_change.tracking_overhead_ratio on ≥ 5 runs per cadence regime (T-LANE-CHANGE-OVERHEAD-REIDENTIFY)"),
                        value=val, threshold=thr, fields=fields + ["vehicle/road_frame_lateral_offset", "control/lane_reference_cross_track_m", "control/lane_change_duration_s"], motivated_by=ref)
    # 2026-11-26 (T-LC-DESIGN-SPEED-RAMPING): inside the budget this time, but on a path sized for a speed the car exceeded — the 11-25 21:36 corridor
    # probe committed at 4.0 m/s on a path sized for 6.8 and drove it at 9.2. Pool replay 11-26: 173 of 175 changes read ≤ 1.002, the two others are 11-12.
    # A car above its OWN target is the speed loop's item (the fixed 14:44 corridor return: 12.72 on a 12.0 target and a 12.0 design speed): reported, not a WARN here.
    _outran = [c for c in _to.get("changes", []) if c.get("outran_design_speed") and c.get("outran_cause") != "speed_overshoot"]
    if _outran:
        worst = max(_outran, key=lambda c: c["speed_over_design"])
        return _finding(fid, title, "WARN", f"lane change at t {worst['t0_s']} s: driven at {worst['speed_over_design']:.2f} × the path's design speed ({worst['v_max_mps']:.1f} vs "
                        f"{worst['design_speed_mps']:.1f} m/s; {worst['length_m']:.1f} m in {worst['duration_s']:.2f} s) — a path in distance asks for accel ∝ v²: path p95 "
                        f"{worst['path_p95']:.2f} against the {worst['a_rem'] / (1.0 + worst['rho_planner']):.2f} it was sized for. "
                        + (f"The commanded target reached {worst['target_max_mps']:.1f} m/s, {worst['target_over_design']:.2f} × the design speed: the free-flow speed at the commit was "
                           "below what the car was told to drive (behavior.lane_change.free_flow_speed_source) — a sizing input, not ρ and not a controller item"
                           if worst.get("outran_cause") == "sizing_input" else
                           "No commanded target (control/target_speed_final) in this recording: a sizing input (behavior.lane_change.free_flow_speed_source) or the car "
                           "above its own target — not ρ"),
                        value=val, threshold=thr, fields=fields + ["vehicle/speed", "control/lane_change_length_m", "control/lane_change_duration_s"], motivated_by=ref)
    if r["status"] == "ok":
        _rho_txt = (f"; measured overhead ρ {_to['max_rho_measured']:+.2f} vs planner {_to['rho_planner']:.2f}, car p95 {_to['max_car_p95']:.2f} ≤ budget" if _to.get("changes") else "")
        _over = [c for c in _to.get("changes", []) if c.get("outran_cause") == "speed_overshoot"]
        if _over:
            _w = max(_over, key=lambda c: c["speed_over_design"])
            _rho_txt += (f"; change at t {_w['t0_s']} s driven at {_w['speed_over_design']:.2f} × its design speed on a target of {_w['target_over_design']:.2f} × — the car above "
                         "its own speed target (speed loop, lint speed_hold_authority), reported here, not a sizing input")
        return _finding(fid, title, "PASS", f"behaviour {'ON' if r['enabled'] else 'OFF'}: {r['n_commits']} commit(s), {r['n_aborts']} abort(s), no violation" + _rho_txt,
                        value=val, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "WARN", f"{len(r['violations'])} violation(s): " + "; ".join(v["what"] for v in r["violations"][:4]) +
                    " — a behaviour-layer defect (behavior/lane_change.py), not a controller or scorer item", value=val, threshold=thr, fields=fields, motivated_by=ref)


PERCEPTION_VS_GT_CENTRE_TOL_M = 0.15      # median (perceived − GT) lane centre on straight frames; single-lane recordings read ≤ 0.02
PERCEPTION_VS_GT_WIDTH_TOL_M = 0.30       # median (perceived − GT) lane width; the 3-lane track reads +3.4 (a 7.0 m pair against a 3.6 m lane)
PERCEPTION_VS_GT_STRAIGHT_KAPPA = 0.002   # |κ_GT| below this is "straight" — the arcs carry a 0.26–0.35 m bias that is filed, not judged here
PERCEPTION_VS_GT_MIN_FRAMES = 50


def perception_lines_vs_gt(f: h5py.File) -> Optional[Dict[str, Any]]:
    """Median (perceived − GT) lane centre and width on straight frames outside lane-change windows; None when a pair is absent."""
    pl, pr, gl, gr = _arr(f, PERC_LEFT_LINE), _arr(f, PERC_RIGHT_LINE), _arr(f, GT_LEFT_LINE), _arr(f, GT_RIGHT_LINE)
    if pl is None or pr is None or gl is None or gr is None:
        return None
    n = min(len(pl), len(pr), len(gl), len(gr))
    c, w, gc, gw = (pl[:n] + pr[:n]) / 2.0, pr[:n] - pl[:n], (gl[:n] + gr[:n]) / 2.0, gr[:n] - gl[:n]
    with np.errstate(invalid="ignore"):
        ok = (np.isfinite(c) & np.isfinite(w) & (w > 2.0) & (w < 10.0) & (np.abs(c) < 5.0)
              & np.isfinite(gc) & np.isfinite(gw) & (gw > 2.0) & (gw < 10.0) & (np.abs(gc) < 5.0))
        kappa = _arr(f, GT_CURVATURE)
        if kappa is not None and len(kappa) >= n:
            ok &= np.abs(kappa[:n]) < PERCEPTION_VS_GT_STRAIGHT_KAPPA
    try:
        try:
            from tools.lane_change_analysis import window_mask as _lcwm
        except ImportError:  # pragma: no cover
            from lane_change_analysis import window_mask as _lcwm  # type: ignore
        ok &= ~np.asarray(_lcwm(f, n), dtype=bool)[:n]
    except Exception:  # pragma: no cover
        pass
    lanes = _arr(f, GT_LANE_COUNT)
    out = {"frames": int(ok.sum()), "lane_count": int(np.nanmax(lanes)) if lanes is not None and np.isfinite(lanes).any() else 2}
    if out["frames"] >= PERCEPTION_VS_GT_MIN_FRAMES:
        out.update(centre_offset_m=float(np.median(c[ok] - gc[ok])), width_offset_m=float(np.median(w[ok] - gw[ok])),
                   perceived_width_m=float(np.median(w[ok])), gt_width_m=float(np.median(gw[ok])))
        grade = _arr(f, "vehicle/road_grade")
        if grade is not None and len(grade) >= n and np.nanstd(grade[:n][ok]) > 1e-4 and np.std(w[ok]) > 1e-6:
            out["width_vs_grade_r"] = float(np.corrcoef(grade[:n][ok], w[ok])[0, 1])
    return out


LOOKAHEAD_ROW_UNITY = "vehicle/camera_lookahead_screen_y"
LOOKAHEAD_ROW_WARN_INVALID_FRAC = 0.01      # Unity's row -1 or above the horizon on more than 1 % of moving frames
LOOKAHEAD_ROW_WARN_P95_PX = 3.0             # |Unity − camera model| p95 on the valid frames (flat ground: ~1.2 px, the two defects cancel)


def lookahead_row_vs_camera_model(f: h5py.File) -> Optional[Dict[str, Any]]:
    """Unity's reported lookahead row against the camera model's row of the road point D ahead (perception/lookahead_row.py), and which one
    the stack consumed (snapshot perception.lookahead_row_source). None when the recording lacks the camera fields."""
    need = [LOOKAHEAD_ROW_UNITY, "vehicle/camera_field_of_view", "vehicle/camera_pos_y", "vehicle/rotation", SPEED]
    if any(k not in f for k in need):
        return None
    try:
        from perception.lookahead_row import lookahead_row_px
    except ImportError:  # pragma: no cover - import layout
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from perception.lookahead_row import lookahead_row_px
    snap = read_snapshot(f) or {}
    pcfg = snap.get("perception") or {}
    source = str(pcfg.get("lookahead_row_source", "unity_reported"))
    ride = float(pcfg.get("vehicle_ride_height_m", 0.797))
    H = float((snap.get("trajectory") or {}).get("image_height", 480) or 480)
    row = np.asarray(f[LOOKAHEAD_ROW_UNITY][:], dtype=float); fov = np.asarray(f["vehicle/camera_field_of_view"][:], dtype=float)
    mount = np.asarray(f["vehicle/camera_pos_y"][:], dtype=float); q = np.asarray(f["vehicle/rotation"][:], dtype=float)
    v = np.asarray(f[SPEED][:], dtype=float)
    grade = np.asarray(f["vehicle/road_grade"][:], dtype=float) if "vehicle/road_grade" in f else np.zeros(len(v))
    dist = (np.asarray(f["vehicle/ground_truth_lookahead_distance"][:], dtype=float) if "vehicle/ground_truth_lookahead_distance" in f
            else np.full(len(v), 6.0))
    n = min(len(row), len(fov), len(mount), len(q), len(v), len(grade), len(dist))
    if n < 50:
        return None
    pitch_up = np.arcsin(np.clip(2.0 * (q[:n, 1] * q[:n, 2] - q[:n, 3] * q[:n, 0]), -1.0, 1.0))
    model = np.array([lookahead_row_px(dist[i], H, fov[i], mount[i] + ride, pitch_up[i] - np.arctan(grade[i])) or np.nan for i in range(n)])
    moving = v[:n] > 1.0
    invalid = moving & ((row[:n] <= 0.0) | (row[:n] < 0.5 * H))
    ok = moving & ~invalid & np.isfinite(model)
    if moving.sum() < 50:
        return None
    d = row[:n][ok] - model[ok]
    return {"source": source, "moving_frames": int(moving.sum()), "unity_invalid_frac": round(float(invalid.sum() / moving.sum()), 4),
            "unity_minus_model_median_px": round(float(np.median(d)), 2) if d.size else None,
            "unity_minus_model_p95_abs_px": round(float(np.percentile(np.abs(d), 95)), 2) if d.size else None,
            "model_row_median_px": round(float(np.nanmedian(model[moving])), 2)}


def check_lookahead_row_vs_camera_model(f: h5py.File) -> Dict[str, Any]:
    """The lane lines are measured at the row of the road point D ahead. Unity's cameraLookaheadScreenY assumes a world-horizontal ground at
    carY − 0.5: on a grade it picks a road 5.15–6.92 m away (hill_highway width +0.64 m) and on rolling terrain it is −1 on 39 % of frames, where
    the old fallback row sees the road 4.4 m away (I-79 km 37: width +1.46 m) — T-PERC-LANE-WIDTH-ON-GRADE (2026-11-17 / 11-21). WARN when the
    stack CONSUMED a defective Unity row; PASS when it used the camera model or Unity's row agrees with it."""
    fid, title, ref = "lookahead_row_vs_camera_model", "Lane lines measured at the row of the road point D ahead", "T-PERC-LANE-WIDTH-ON-GRADE (2026-11-21)"
    fields = [LOOKAHEAD_ROW_UNITY, "vehicle/camera_field_of_view", "vehicle/camera_pos_y", "vehicle/rotation", SPEED]
    r = lookahead_row_vs_camera_model(f)
    if r is None:
        return _skip(fid, title, [k for k in fields if k not in f], ref)
    thr = f"Unity row invalid ≤ {100 * LOOKAHEAD_ROW_WARN_INVALID_FRAC:.0f} % of moving frames and |Unity − model| p95 ≤ {LOOKAHEAD_ROW_WARN_P95_PX} px, or source camera_model"
    detail = (f"source {r['source']}; Unity's row invalid on {100 * r['unity_invalid_frac']:.1f} % of {r['moving_frames']} moving frames, "
              f"Unity − model p95 {r['unity_minus_model_p95_abs_px']} px (median {r['unity_minus_model_median_px']}), model row {r['model_row_median_px']} px")
    defective = r["unity_invalid_frac"] > LOOKAHEAD_ROW_WARN_INVALID_FRAC or (r["unity_minus_model_p95_abs_px"] or 0.0) > LOOKAHEAD_ROW_WARN_P95_PX
    if defective and r["source"] != "camera_model":
        return _finding(fid, title, "WARN", detail + "  ← the perceived lane lines were measured at a row whose road is not D ahead (perceived width scales with "
                        "it); arm perception.lookahead_row_source: camera_model", value=r, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "PASS", detail + ("  (Unity's row is recorded, not consumed)" if r["source"] == "camera_model" else ""),
                    value=r, threshold=thr, fields=fields, motivated_by=ref)


def check_perception_lines_vs_gt_lane(f: h5py.File) -> Dict[str, Any]:
    """The perceived lane pair is the GT lane, in the same frame at the same lookahead (T-METRIC-PERCEPTION-STABILITY-FRAME, 2026-11-17).

    Under the accuracy-aware ruler (2026-12-05), a mismatched pair WARNs on every road: no report-only or width-scale exemption.
    The labels described below are legacy behavior, retained only when accuracy scoring is killed.
    The Perception stability score reads (perception − GT lane lines) since 2026-11-17 (`scoring_registry.PERCEPTION_STABILITY_REFERENCE`); it takes the
    variance about each stretch's own mean, so a constant offset between the two pairs is NOT charged — this check is where that offset is read. On
    straight frames outside lane-change windows the median centre offset is within 0.15 m and the width offset within 0.30 m (single-lane recordings:
    ≤ 0.02 m). A CENTRE offset on a road of ≤ 2 lanes = WARN: the detector, or the frame / lookahead of one of the two pairs. A WIDTH offset with the
    centre aligned = PASS, labelled width-scale: the pair is the GT lane read at the wrong scale — on a grade the perceived width follows the road
    grade (hill_highway r = 0.98; g2 stopped on the 5 % grade reads 4.25 m against 3.60), symmetric about the centre (T-PERC-LANE-WIDTH-ON-GRADE).
    On a multi-lane road the Perception layer is report-only (T-PERC-MULTILANE-CV-FALLBACK: a 7.0 m pair against a 3.6 m lane) — PASS, labelled
    not-the-GT-lane: no perception accuracy number of that recording describes the ego lane. SKIP without both pairs or 50 straight frames."""
    fid, title, ref = "perception_lines_vs_gt_lane", "Perceived lane pair is the GT lane (same frame, same lookahead)", "T-METRIC-PERCEPTION-STABILITY-FRAME (2026-11-17)"
    fields = [PERC_LEFT_LINE, PERC_RIGHT_LINE, GT_LEFT_LINE, GT_RIGHT_LINE, GT_CURVATURE, GT_LANE_COUNT]
    r = perception_lines_vs_gt(f)
    if r is None:
        return _skip(fid, title, [k for k in fields[:4] if k not in f], ref)
    if "centre_offset_m" not in r:
        return _finding(fid, title, "SKIP", f"{r['frames']} straight frames with both pairs valid outside lane-change windows (need {PERCEPTION_VS_GT_MIN_FRAMES})",
                        value=r, fields=fields, motivated_by=ref)
    thr = {"centre_m": PERCEPTION_VS_GT_CENTRE_TOL_M, "width_m": PERCEPTION_VS_GT_WIDTH_TOL_M}
    detail = (f"median perceived − GT on {r['frames']} straight frames: centre {r['centre_offset_m']:+.3f} m, width {r['width_offset_m']:+.3f} m "
              f"(perceived {r['perceived_width_m']:.2f} m vs GT {r['gt_width_m']:.2f} m)")
    if abs(r["centre_offset_m"]) <= PERCEPTION_VS_GT_CENTRE_TOL_M and abs(r["width_offset_m"]) <= PERCEPTION_VS_GT_WIDTH_TOL_M:
        return _finding(fid, title, "PASS", detail, value=r, threshold=thr, fields=fields, motivated_by=ref)
    if _sf.registry_switches()["perception_accuracy_scoring"]:
        return _finding(fid, title, "WARN", detail + " — the perceived pair is not the GT lane within the diagnostic tolerances; "
                        "accuracy is scored on all roads (no report-only exemption). Check detector, frame and lookahead before attributing the error.",
                        value=r, threshold=thr, fields=fields, motivated_by=ref)
    if r["lane_count"] > 2:
        return _finding(fid, title, "PASS", detail + f" — labelled not-the-GT-lane: on this {r['lane_count']}-lane road the Perception layer is report-only "
                        "(T-PERC-MULTILANE-CV-FALLBACK); the stability score does not charge the offset, and no perception accuracy number of this "
                        "recording describes the ego lane", value=r, threshold=thr, fields=fields, motivated_by=ref)
    if abs(r["centre_offset_m"]) <= PERCEPTION_VS_GT_CENTRE_TOL_M:
        grade = f" (width vs road grade r = {r['width_vs_grade_r']:+.2f})" if "width_vs_grade_r" in r else ""
        return _finding(fid, title, "PASS", detail + f" — labelled width-scale: the centre agrees and the width does not{grade}; the lane-width numbers of "
                        "this recording are the projection's scale, not the road's (T-PERC-LANE-WIDTH-ON-GRADE)", value=r, threshold=thr, fields=fields, motivated_by=ref)
    return _finding(fid, title, "WARN", detail + " — the perceived pair is not the GT lane: check the detector, then the frame and lookahead of both pairs "
                    "(vehicle/ground_truth_lookahead_distance) before reading any Perception number", value=r, threshold=thr, fields=fields, motivated_by=ref)


def check_driver_response_observation(f: h5py.File) -> Dict[str, Any]:
    """Current packet, native body epoch, identity, preference units and signs agree."""
    from driver_response_contract import parse_observation
    fid, title = "driver_response_observation", "Current driver response observation agrees with native traffic"
    fields = ["vehicle/traffic_driver_response_observation_json", "vehicle/unity_frame_count",
              "vehicle/traffic_actor_speed_mps", "vehicle/traffic_actor_desired_speed_mps", "vehicle/traffic_actor_count"]
    if any(k not in f for k in fields):
        return _skip(fid, title, [k for k in fields if k not in f], "C24 current public observation")
    packets = f[fields[0]].asstr()[:]
    if not any(packets):
        return _finding(fid,title,"SKIP","No experimental response observations",fields=fields)
    if not all(len(f[k]) == len(packets) for k in fields):
        return _finding(fid,title,"FAIL","Observation/native row counts disagree",fields=fields)
    failures=[]
    for i, raw in enumerate(packets):
        try:
            if not raw:
                raise ValueError("Missing packet in an active response recording")
            count=int(f[fields[4]][i])
            if count < 0 or count > f[fields[2]].shape[1] or count > f[fields[3]].shape[1]:
                raise ValueError("Complete native actor count required")
            speeds=f[fields[2]][i,:count]
            desired=f[fields[3]][i,:count]
            p=parse_observation(raw,expected_frame=int(f[fields[1]][i]),actor_count=count)
            if len(desired)!=len(speeds) or not all(
                math.isclose(a["effectiveDesiredMps"],float(v),rel_tol=1e-6,abs_tol=2e-6)
                for a,v in zip(p["actors"],desired)
            ):
                raise ValueError("Current preference/native actor row mismatch")
        except (ValueError,TypeError,KeyError) as e:
            failures.append({"row":i,"reason":str(e)})
    return _finding(fid,title,"FAIL" if failures else "PASS",
        f"{len(failures)} invalid current observations of {len(packets)}; private audit traits are excluded",
        value={"rows":len(packets),"failures":failures[:20]},fields=fields)


def check_physical_purpose_return(f: h5py.File) -> Dict[str, Any]:
    """A purpose label earns no return credit without native execution/settling."""
    from tools.physical_returns import analyze_returns
    fid,title='physical_purpose_return','Source-bound purpose return physically completes with ordinary comfort'
    fields=['control/route_intent_json','control/lane_feedback_json','vehicle/position','vehicle/rotation',
            'vehicle/native_body_motion_json','vehicle/physics_clock_json','vehicle/ego_applied_indication_json']
    result=analyze_returns(f)
    return _finding(fid,title,result['status'],
        f"{len(result['accepted'])} physical purpose return(s), {len(result['declined'])} verified continuation(s); ordinary comfort required",
        value=result,fields=fields)


def check_response_activation_source(f: h5py.File) -> Dict[str, Any]:
    """Initial signed relative role agrees with actual source/application clocks."""
    from tools.response_activation_validation import audit_activation_sources
    fid,title='response_activation_source','Initial response role and original signal application source agree'
    fields=['meta/source_config_json','meta/runtime_config_json','vehicle/physics_clock_json',
        'vehicle/ego_applied_indication_json','vehicle/control_client_events_json',
        'vehicle/command_trace_events_json','vehicle/traffic_actor_station_m','vehicle/traffic_actor_speed_mps']
    result=audit_activation_sources(f)
    return _finding(fid,title,result['status'],
        f"{result['checked']} initial-role source audit(s); no model, physical-maneuver or release credit",
        value=result,fields=fields)


def check_return_experiment_source(f: h5py.File) -> Dict[str, Any]:
    """Current cancellation causes agree with original sources and prior paths."""
    from tools.return_experiment_validation import audit_return_sources
    fid,title='return_experiment_source','Development cancellation request source agreement'
    fields=['meta/source_config_json','meta/runtime_config_json','control/route_intent_json',
            'control/lane_feedback_json','vehicle/control_client_events_json','vehicle/command_trace_events_json']
    result=audit_return_sources(f)
    return _finding(fid,title,result['status'],
        f"{result['checked']} source-bound requests; no physical-return or scoring credit",
        value=result,fields=fields)


def check_measured_return_source(f: h5py.File) -> Dict[str, Any]:
    """Public return artifact agrees with the original camera/native source row."""
    import hashlib
    fid, title = 'measured_return_source', 'Measured return source clock, covariance and signed lateral speed agree'
    fields=['control/route_intent_json','control/lane_feedback_json',
            'vehicle/unity_frame_count','vehicle/physics_clock_json']
    if fields[0] not in f:
        return _skip(fid,title,[fields[0]],'C30 measured return source')
    references=[];failures=[];unavailable=0;checked=0
    for row,raw in enumerate(f[fields[0]].asstr()[:]):
        try:
            reference=json.loads(raw).get('coordination_prediction') or {}
            marker=reference.get('return_source_support_present')
        except (ValueError,TypeError,AttributeError):continue  # owned by route-intent lint
        if marker is None:continue
        if marker is not True:
            failures.append({'row':row,'reason':'Invalid measured-return artifact marker'});continue
        references.append((row,reference))
    if not references and not failures:
        return _finding(fid,title,'SKIP','No measured return source artifacts',fields=fields)
    missing=[k for k in fields[1:] if k not in f]
    if missing:
        return _finding(fid,title,'FAIL','Measured return artifacts lack source fields',value=missing,fields=fields)
    from dataclasses import asdict
    from physics_clock_contract import parse_physics_clock
    from tools.coordinated_prediction_validation import completed_artifact
    for row,reference in references:
        try:
            prediction=completed_artifact(reference,f.filename)
            support=prediction['return_source_support']
            if any(support.get(k) is not False for k in ('command_authority','qualified_for_admission','future_lateral_dynamics_qualified')):
                raise ValueError('Measured source cannot claim future or command authority')
            if support.get('state')=='unavailable':unavailable+=1;continue
            if support.get('schema')!='measured_return_source_v1' or support.get('state')!='current_source_observed':
                raise ValueError('Unknown measured return source')
            frame=prediction['source_recording_frame'];source=support['source']
            if type(frame) is not int or not 0<=frame<=row:raise ValueError('Noncausal source row')
            camera=json.loads(f[fields[1]][frame]);native=int(f[fields[2]][frame])
            clock=parse_physics_clock(f[fields[3]][frame].decode(),expected_kind='vehicle',expected_unity_frame_count=native)
            if clock.clock is None or source['native_clock']!=asdict(clock.clock):raise ValueError('Native source clock differs')
            if (source['time_s']!=prediction['source_time_s'] or source['time_s']!=camera['input_physics_time_s']
                    or source['unity_frame_count']!=prediction['source_unity_frame_count'] or source['unity_frame_count']!=native
                    or source['image_time_s']!=camera['observation_time_s'] or source['image_frame_id']!=camera['observation_frame_id']
                    or source['mean']!=camera['mean'] or source['covariance']!=camera['covariance']
                    or source['path']!=prediction['path']):raise ValueError('Camera/path source identity differs')
            if any(value!=camera['state'].get(key) for key,value in source['measured_state'].items()):
                raise ValueError('Measured state differs from recorded camera source')
            fingerprint=hashlib.sha256(json.dumps(source,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
            if fingerprint!=support['source_sha256']:raise ValueError('Measured source fingerprint differs')
            speed=float(camera['own_horizontal_speed_mps']);course=float(camera['state']['course_heading_reference_right_rad'])
            value=support['current_lateral_speed_right_mps'];expected=speed*math.sin(course)
            if type(value) not in (int,float) or not math.isfinite(value) or not math.isclose(value,expected,rel_tol=0,abs_tol=1e-12):
                raise ValueError('Signed sideways speed differs from current camera course')
            checked+=1
        except (ValueError,TypeError,KeyError,IndexError,OSError) as e:failures.append({'row':row,'reason':str(e)})
    severity='FAIL' if failures else 'WARN' if unavailable else 'PASS'
    return _finding(fid,title,severity,f'{checked} measured sources agree; {unavailable} unavailable; {len(failures)} broken agreements',
        value={'checked':checked,'unavailable':unavailable,'failures':failures[:20]},fields=fields)



CHECKS: List[Callable[[h5py.File], Dict[str, Any]]] = [
    check_measured_return_source, check_response_activation_source, check_return_experiment_source, check_physical_purpose_return,
    check_driver_response_observation,
    check_clock, check_selected_camera_capture_clock, check_direct_physics_clock, check_command_application_clock, check_camera_lane_feedback, check_route_intent, check_curvature_sign_pair, check_curvature_vs_steering, check_at_car_pair,
    check_steer_gain_by_speed, check_brake_gain_by_speed, check_accel_tracking_measurement, check_speed_hold_authority, check_reference_velocity_vs_target, check_stale_speed_hold_binding, check_traffic_actor_reaction,
    check_posted_limit_in_target, check_throttle_band, check_grade_speed_hold, check_wheel_slip_band, check_lane_index_contract, check_lane_reference_identity, check_lmpc_heading_lead, check_gt_curvature_vs_map, check_map_odometer_vs_gt, check_standstill_rollback, check_standstill_creep, check_pose_clock_physics_step, check_spawn_pose, check_rolling_start_speed, check_track_end_reach, check_gt_station_quantisation, check_lane_traffic_vs_radar, check_lane_change_reference_replay, check_target_lane_command_latency, check_lane_change_decision_contract, check_regime_transition_partner, check_regime_handoff_lead, check_lmpc_solver_dispatch, check_lmpc_writer_references, check_lmpc_command_interface, check_lmpc_heading_source, check_signal_integrity_heading_source, check_signal_integrity_rate_limit_source, check_snapshot_arm_keys, check_scenario_config_overlay, check_perception_lines_vs_gt_lane, check_lookahead_row_vs_camera_model, check_field_health,
]


# ── report ─────────────────────────────────────────────────────────────────────────────────────────────────────
def summary_counts(report: Dict[str, Any]) -> Dict[str, Any]:
    c = {"PASS": 0, "WARN": 0, "FAIL": 0, "SKIP": 0}
    for fnd in report.get("findings", []):
        c[fnd["severity"]] = c.get(fnd["severity"], 0) + 1
    return {**c, "fail_ids": [x["id"] for x in report.get("findings", []) if x["severity"] == "FAIL"],
            "warn_ids": [x["id"] for x in report.get("findings", []) if x["severity"] == "WARN"]}


def lint(f: h5py.File, summary: Optional[dict] = None, recording: str = "") -> Dict[str, Any]:
    findings = []
    for chk in CHECKS:
        try:
            findings.append(chk(f))
        except Exception as exc:  # a broken check must report, never hide (feedback_diagnostic_backend_swallowed_exceptions)
            findings.append(_finding(chk.__name__, chk.__doc__.splitlines()[0] if chk.__doc__ else chk.__name__, "FAIL",
                                     f"check raised {exc!r}"))
    findings.append(check_layer_arithmetic(summary))
    try:
        frames = _sf.labels(_sf.resolve(f))
    except Exception as exc:
        frames = {"error": str(exc)}
    rep = {"schema_version": SCHEMA_VERSION, "recording": recording, "track_id": _track_id(f), "n_frames": _frame_count(f),
           "experiment_arm": experiment_arm(f), "scoring_frames": frames, "findings": findings}
    rep["summary"] = summary_counts(rep)
    return rep


_CACHE: "OrderedDict[tuple, Dict[str, Any]]" = OrderedDict()
_CACHE_MAX = 8
_LOCK = threading.Lock()


def lint_path(path, summary: Optional[dict] = None) -> Dict[str, Any]:
    p = Path(path)
    st = p.stat()
    key = (str(p), st.st_mtime_ns, st.st_size, summary is not None)
    with _LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    with h5py.File(p, "r") as f:
        rep = lint(f, summary=summary, recording=p.name)
    with _LOCK:
        _CACHE[key] = rep
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return rep


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()


def format_text(report: Dict[str, Any]) -> str:
    s = report["summary"]
    lines = [f"RECORDING INVARIANTS — {report.get('recording') or ''}  track={report.get('track_id')}  frames={report.get('n_frames')}"
             + (f"  EXPERIMENT={report['experiment_arm']} (not a track sample)" if report.get("experiment_arm") else ""),
             f"  {s['FAIL']} FAIL · {s['WARN']} WARN · {s['PASS']} PASS · {s['SKIP']} SKIP   ({report['schema_version']})"]
    sf_ = report.get("scoring_frames") or {}
    if isinstance(sf_, dict) and "lateral_error" in sf_:
        lines.append(f"  scorer frames: lat={sf_['lateral_error'].get('frame')} clock={sf_.get('time_base', {}).get('mode')} "
                     f"ool={sf_.get('out_of_lane', {}).get('frame')} hdg={sf_.get('heading', {}).get('source')}")
        cad = (sf_.get("time_base") or {}).get("cadence")
        if cad:
            lines.append(f"  cadence: {_sf.format_cadence(cad)}")
    order = {"FAIL": 0, "WARN": 1, "PASS": 2, "SKIP": 3}
    for fnd in sorted(report["findings"], key=lambda x: order[x["severity"]]):
        lines.append(f"  [{fnd['severity']:4s}] {fnd['id']}: {fnd['detail']}")
        if fnd["severity"] in ("FAIL", "WARN") and fnd.get("motivated_by"):
            lines.append(f"         ↳ precedent: {fnd['motivated_by']}")
    return "\n".join(lines)
