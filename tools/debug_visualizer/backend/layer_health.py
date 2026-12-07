"""
Layer health scoring for PhilViz Phase 3.

Computes per-frame health scores (0.0–1.0) for each stack layer
(Perception, Trajectory, Control) based on HDF5 signal quality.

Scoring is intentionally simple: weighted linear combination of
normalized signals, clamped to [0, 1]. No ML required.
"""

from __future__ import annotations
import json
from typing import Optional
from pathlib import Path
import sys
import numpy as np
import h5py
import yaml

# Add tools/ to path for scoring_registry imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# ── Thresholds ────────────────────────────────────────────────────────────────
# Imported from scoring_registry — single source of truth.
# Re-exported here so triage_engine.py and blame_tracer.py need zero changes.
from scoring_registry import (  # noqa: E402
    OSCILLATION_AMPLITUDE_GROWTH_THRESHOLD_MPS,
    PERCEPTION_CONF_FLOOR,
    TRAJ_REF_ERROR_MAX_M,
    CTRL_LATERAL_ERROR_MAX,
    CTRL_JERK_GATE,
    LOOKAHEAD_MIN_M,
    LOOKAHEAD_MAX_M,
    CTRL_JERK_ALERT,
    LOOKAHEAD_CONCERN_M,
    BENIGN_STALE_REASONS,
    MPC_SOLVE_TIME_BUDGET_MS,
    MPC_SOLVE_TIME_ALERT_MS,
    NMPC_SOLVE_TIME_BUDGET_MS,
    NMPC_SOLVE_TIME_ALERT_MS,
    ACC_TTC_CRITICAL_S,
    ACC_TTC_COMFORTABLE_S,
    ACC_TTC_MIN_GATE_S,
    ACC_NEAR_MISS_GAP_M,
    ACC_GAP_RMSE_GATE_M,
    TIRE_EKF_INNOVATION_DIVERGENCE,
    TIRE_SLIP_ANGLE_SATURATION_RAD,
    PROFILE_REVERSAL_URGENCY_HIGH,
)

# PhilViz follows the scorer's frame/clock switches (T-PHILVIZ-FRAME-PARITY, 2026-11-03). The module is imported
# three ways across the tree (package-relative, `backend.*`, bare module from server.py's sys.path), hence the fallbacks.
try:
    from .scoring_frames import resolve as resolve_scoring_frames, labels as scoring_frame_labels, left_boundary_cross_mask, oscillation_growth as scored_oscillation_growth, oscillation_growth_frame_mask  # noqa: E402
except ImportError:
    try:
        from backend.scoring_frames import resolve as resolve_scoring_frames, labels as scoring_frame_labels, left_boundary_cross_mask, oscillation_growth as scored_oscillation_growth, oscillation_growth_frame_mask  # noqa: E402
    except ImportError:
        from scoring_frames import resolve as resolve_scoring_frames, labels as scoring_frame_labels, left_boundary_cross_mask, oscillation_growth as scored_oscillation_growth, oscillation_growth_frame_mask  # noqa: E402


class LayerHealthAnalyzer:
    def __init__(self, recording_path: Path) -> None:
        self.path = recording_path
        self.longitudinal_max_accel, self.longitudinal_max_decel = self._load_longitudinal_limits()
        self._speed_owner_mode: Optional[str] = None   # read once per file in compute()
        self._frames: Optional[dict] = None            # scorer frame/clock resolution, set in compute()
        self._osc_growth_mask: Optional[np.ndarray] = None   # frames inside a GROWING stationary stretch (scorer's metric)
        self._lmpc_in_band_mask: Optional[np.ndarray] = None  # LMPC frames inside the two-solver speed gate's hysteresis band
        self._lmpc_writer_gap_mask: Optional[np.ndarray] = None  # LMPC arc frames inside a stretch where the two writers' references differ
        self._lmpc_model_gain_mask: Optional[np.ndarray] = None  # LMPC arc frames where interface / plant L_eff / writer command ratio is off

    def compute(self) -> dict:
        """
        Load all needed HDF5 arrays once, compute per-frame scores,
        return JSON-ready dict.
        """
        with h5py.File(self.path, 'r') as f:
            n_frames = self._frame_count(f)
            from tools.camera_lane_feedback import analyze_camera_lane_feedback
            self._camera_feedback = analyze_camera_lane_feedback(f)
            self._camera_unavailable = set(self._camera_feedback.get('unavailable_frames', [])) | set(self._camera_feedback.get('physics_unavailable_frames', []))
            self._camera_degraded = set(self._camera_feedback.get('degraded_frames', []))
            self._camera_errors = set(self._camera_feedback.get('contract_error_frames', []))
            if any('row' not in e for e in self._camera_feedback.get('failures', [])):
                self._camera_errors = set(range(n_frames))
            self._speed_owner_mode = self._read_speed_owner_mode(f)
            # Lateral error and dt come from the scorer's frame/clock, not the raw lookahead field / recorded clock.
            self._frames = resolve_scoring_frames(f, n_frames)
            # Oscillation growth is a run-level quantity (T-METRIC-OSC-GROWTH-END-WINDOW): compute the scorer's stretch
            # table once and flag the frames inside a growing stretch; the score itself is not moved per frame.
            try:
                self._osc_growth_mask = oscillation_growth_frame_mask(scored_oscillation_growth(f, self._frames), n_frames)
                try:
                    from tools.lmpc_dispatch import solver_dispatch as _solver_dispatch
                    _disp = _solver_dispatch(f)
                    self._lmpc_in_band_mask = np.asarray(_disp["in_band"], dtype=bool) if _disp["n_frames"] == n_frames else None
                except Exception:
                    self._lmpc_in_band_mask = None
                try:
                    from tools.lmpc_writers import writer_gap_report as _writer_gap_report, GAP_WARN_M as _GAP_WARN
                    _wr = _writer_gap_report(f)
                    _wm = np.zeros(n_frames, dtype=bool)
                    for _s in _wr.get("stretches", []):
                        if _s["gap_mean"] == _s["gap_mean"] and abs(_s["gap_mean"]) > _GAP_WARN:
                            _wm[int(_s["frame_start"]):int(_s["frame_end"]) + 1] = True
                    self._lmpc_writer_gap_mask = _wm if _wm.any() else None
                except Exception:
                    self._lmpc_writer_gap_mask = None
                try:
                    from tools.lmpc_plant_gain import arc_plant_gain as _arc_plant_gain, INTERFACE_BAND as _IB, LEFF_BAND as _LB, WRITER_BAND as _WB
                    _pgr = _arc_plant_gain(f)
                    _gm = np.zeros(n_frames, dtype=bool)
                    for _s in _pgr.get("stretches", []):
                        _off = ((_s["interface_ratio"] == _s["interface_ratio"] and not (_IB[0] <= _s["interface_ratio"] <= _IB[1]))
                                or (_s["leff_ratio"] == _s["leff_ratio"] and not (_LB[0] <= _s["leff_ratio"] <= _LB[1]))
                                or (_s["writer_cmd_ratio"] == _s["writer_cmd_ratio"] and not (_WB[0] <= _s["writer_cmd_ratio"] <= _WB[1])))
                        if _off:
                            _gm[int(_s["frame_start"]):int(_s["frame_end"]) + 1] = True
                    self._lmpc_model_gain_mask = _gm if _gm.any() else None
                    # Heading state carries the body slip (T-GT-HEADING-IS-BODY-NOT-COURSE, 2026-11-10) — same report.
                    from tools.lmpc_plant_gain import HEADING_SLIP_BAND_DEG as _HSB
                    _hm = np.zeros(n_frames, dtype=bool)
                    for _s in _pgr.get("stretches", []):
                        _d = _s.get("qp_heading_minus_course_deg", float("nan"))
                        if _d == _d and abs(_d) > _HSB:
                            _hm[int(_s["frame_start"]):int(_s["frame_end"]) + 1] = True
                    self._lmpc_heading_slip_mask = _hm if _hm.any() else None
                except Exception:
                    self._lmpc_model_gain_mask = None
                    self._lmpc_heading_slip_mask = None
            except Exception:
                self._osc_growth_mask = None
            has_acc = "vehicle/acc_active" in f
            frames = []
            for i in range(n_frames):
                pf = self._score_perception(f, i)
                tf = self._score_trajectory(f, i)
                cf = self._score_control(f, i)
                frame_data = {
                    "frame_idx":         i,
                    "timestamp":         self._scalar(f, "vehicle/timestamp", i,
                                                      default=float(i) / 20.0),
                    "perception_score":  round(pf["score"], 3),
                    "perception_flags":  pf["flags"],
                    "trajectory_score":  round(tf["score"], 3),
                    "trajectory_flags":  tf["flags"],
                    "control_score":     round(cf["score"], 3),
                    "control_flags":     cf["flags"],
                }
                if has_acc:
                    af = self._score_acc(f, i)
                    frame_data["acc_score"] = round(af["score"], 3) if af["score"] is not None else None
                    frame_data["acc_flags"] = af["flags"]
                frames.append(frame_data)

        layers = ["perception", "trajectory", "control"]
        if has_acc:
            layers.append("acc")
        summary = self._summarize(frames)
        return {
            "frame_count": n_frames,
            "layers": layers,
            "frames": frames,
            "summary": summary,
            "scoring_frames": scoring_frame_labels(self._frames) if self._frames is not None else None,
            "camera_feedback": {k:self._camera_feedback.get(k) for k in ('requested','status','source_counts','moving_available_pct')},
        }

    # ── Per-layer scorers ─────────────────────────────────────────────────────

    def _score_perception(self, f: h5py.File, i: int) -> dict:
        score = 1.0
        flags = []

        # Stale frame (weight 0.30) — hard cap
        # Recorded as perception/using_stale_data (boolean int)
        stale = bool(self._scalar(f, "perception/using_stale_data", i, default=0))
        if stale:
            score -= 0.30
            flags.append("stale")

        # Detection confidence (weight 0.35)
        conf = self._scalar(f, "perception/confidence", i, default=0.5)
        conf_norm = max(0.0, min(1.0,
                        (conf - PERCEPTION_CONF_FLOOR) / (1.0 - PERCEPTION_CONF_FLOOR)))
        score -= 0.35 * (1.0 - conf_norm)
        if conf < PERCEPTION_CONF_FLOOR + 0.1:
            flags.append("low_confidence")

        # Num lanes detected (weight 0.20): 2=ideal, 1=partial, 0=failed
        n_lanes = int(self._scalar(f, "perception/num_lanes_detected", i, default=2))
        lane_score = {2: 1.0, 1: 0.5, 0: 0.0}.get(n_lanes, 0.5)
        score -= 0.20 * (1.0 - lane_score)
        if n_lanes == 1:
            flags.append("single_lane")
        elif n_lanes == 0:
            flags.append("no_lanes")

        # Perception clamp events (weight 0.15) — recorded as count, treat >0 as fired
        clamp = self._scalar(f, "perception/perception_clamp_events", i, default=0)
        if clamp > 0:
            score -= 0.15
            flags.append("gate_fired")

        # Blind perception (weight 0.35) — no lane detection at all
        blind = int(self._scalar(f, "perception/blind_active", i, default=0))
        if blind:
            score -= 0.35
            flags.append("blind")

        return {"score": max(0.0, min(1.0, score)), "flags": flags}

    def _score_trajectory(self, f: h5py.File, i: int) -> dict:
        score = 1.0
        flags = []

        # Near-band lateral error (weight 0.40)
        # diag_postclip_abs_mean_0_8m = mean absolute x deviation in 0-8m band
        ref_err = self._scalar(f, "trajectory/diag_postclip_abs_mean_0_8m", i, default=0.0)
        ref_norm = max(0.0, min(1.0, ref_err / TRAJ_REF_ERROR_MAX_M))
        score -= 0.40 * ref_norm
        if ref_err > 0.3:
            flags.append("ref_error_high")

        # Ref rate limit active (weight 0.25) — diag_ref_x_rate_limit_active
        clamped = bool(self._scalar(f, "trajectory/diag_ref_x_rate_limit_active", i,
                                    default=0))
        if clamped:
            score -= 0.25
            flags.append("ref_rate_clamped")

        # Lookahead validity (weight 0.20) — PP lookahead lives in control/pp_lookahead_distance
        lookahead = self._scalar(f, "control/pp_lookahead_distance", i, default=10.0)
        if lookahead < LOOKAHEAD_MIN_M or lookahead > LOOKAHEAD_MAX_M:
            score -= 0.20
            flags.append("lookahead_out_of_range")

        # Curve anticipation active — informational only (no score impact)
        curv_active = bool(self._scalar(f, "control/curve_anticipation_active", i,
                                        default=0))
        if curv_active:
            flags.append("curve_anticipation")

        return {"score": max(0.0, min(1.0, score)), "flags": flags}

    def _score_control(self, f: h5py.File, i: int) -> dict:
        score = 1.0
        flags = []
        # Operator health only; the official scoring ruler is unchanged.
        if i in getattr(self, '_camera_errors', set()):
            flags.append('camera_feedback_contract_error')
            score = 0.0
        elif i in getattr(self, '_camera_unavailable', set()):
            flags.append('camera_steering_unavailable')
            score = .5
        elif i in getattr(self, '_camera_degraded', set()):
            flags.append('camera_feedback_propagated')
            score = .8

        # Lateral error (weight 0.40) — the SCORED frame (at the car when the recording carries it), not ref_x.
        lat_err = abs(self._scored_lateral_error(f, i))
        lat_norm = max(0.0, min(1.0, lat_err / CTRL_LATERAL_ERROR_MAX))
        score -= 0.40 * lat_norm
        if lat_err > 0.4:
            flags.append("lateral_error_high")

        # Longitudinal jerk (weight 0.30) from command-domain acceleration derivative.
        jerk = self._commanded_jerk_at(f, i)
        jerk_norm = max(0.0, min(1.0, jerk / CTRL_JERK_GATE))
        score -= 0.30 * jerk_norm
        if jerk > CTRL_JERK_ALERT:
            flags.append("jerk_spike")

        jerk_cap_active = bool(self._scalar(f, "control/longitudinal_jerk_capped", i, default=0.0) > 0.5)
        if jerk_cap_active:
            flags.append("jerk_cap_active")

        # Plant step response: a small brake request delivered at the friction limit. Flag only — it is the actuator's
        # doing, not the controller's (T-ACC-BRAKE-ACTUATOR-SATURATION, 2026-11-04).
        if self._brake_step_at(f, i):
            flags.append("brake_step_response")

        # Plant near the posted limit (T-UNITY-SPEED-PREVENTION-BAND, 2026-11-08). Flags only — the actuator's doing.
        _teff = self._scalar(f, "vehicle/throttle_effective", i, default=float("nan"))
        _plim_b = self._scalar(f, "vehicle/speed_limit", i, default=0.0)
        _thr_b = self._scalar(f, "control/throttle", i, default=0.0)
        _v_b = self._scalar(f, "vehicle/speed", i, default=0.0)
        if (_teff == _teff and _plim_b > 0.1 and _v_b > 1.0 and _v_b / _plim_b > 0.90 and _thr_b > 0.02 and _teff < 0.5 * _thr_b):
            flags.append("throttle_attenuated_near_limit")
        if self._scalar(f, "vehicle/speed_clamp_active", i, default=0.0) > 0.5:
            flags.append("speed_clamp_active")
        # Outside the target lane (T-CAP-MULTILANE-HIGHWAY Phase 0, 2026-11-08): |cross-track to the target-lane centre| > half-width −
        # ego half-width. Target = control/target_lane_index when present, else the configured ego lane. Flag only.
        try:
            _ct = self._scalar(f, "ground_truth/selected_lane_cross_track_road_frame_at_car", i, default=float("nan"))
            if _ct == _ct:
                _sel_off = self._scalar(f, "ground_truth/selected_lane_center_offset_road_frame", i, default=0.0)
                _ego_i = self._scalar(f, "ground_truth/ego_lane_index", i, default=1.0)
                _tgt_i = self._scalar(f, "control/target_lane_index", i, default=_ego_i) if "control/target_lane_index" in f else _ego_i
                _lw = getattr(self, "_lane_width_m", None)
                if _lw is None:
                    try:
                        from tools.lane_compliance import lane_width_from_lines
                    except ImportError:  # pragma: no cover
                        from lane_compliance import lane_width_from_lines  # type: ignore
                    _lw = lane_width_from_lines(f["ground_truth/left_lane_line_x"][:] if "ground_truth/left_lane_line_x" in f else None,
                                                f["ground_truth/right_lane_line_x"][:] if "ground_truth/right_lane_line_x" in f else None)
                    self._lane_width_m = _lw
                _n_lanes = getattr(self, "_lane_count_n", None)
                if _n_lanes is None:
                    try:
                        _lc_arr = f["ground_truth/lane_count"][:] if "ground_truth/lane_count" in f else None
                        _n_lanes = int(np.nanmax(_lc_arr)) if _lc_arr is not None and len(_lc_arr) and np.nanmax(_lc_arr) > 0 else 2
                    except Exception:
                        _n_lanes = 2
                    self._lane_count_n = _n_lanes
                _tgt_off = (round(_tgt_i) - (_n_lanes - 1) * 0.5) * _lw   # N lanes (Phase 3, 2026-11-12); N = 2 gives the legacy (i − 0.5)·w
                if abs(_ct + (_sel_off - _tgt_off)) > _lw / 2.0 - 0.9 and self._scalar(f, "vehicle/speed", i, default=0.0) > 1.0:
                    flags.append("outside_target_lane")
        except Exception:
            pass
        # LaneModel reference ≠ Unity's selected-lane cross-track on this frame (T-CAP-MULTILANE-HIGHWAY Phase 2; flag only).
        try:
            _lrm = getattr(self, "_lane_reference_bad_mask", None)
            if _lrm is None and "control/lane_reference_cross_track_m" in f:
                try:
                    from tools.lane_compliance import lane_reference_identity as _lri
                except ImportError:  # pragma: no cover
                    from lane_compliance import lane_reference_identity as _lri  # type: ignore
                _ri = _lri(f)
                _lrm = np.zeros(len(f["control/lane_reference_cross_track_m"]), dtype=bool)
                for _fr in _ri.get("bad_frames", []):
                    if _fr < len(_lrm):
                        _lrm[_fr] = True
                self._lane_reference_bad_mask = _lrm
            if _lrm is not None and i < len(_lrm) and bool(_lrm[i]):
                flags.append("lane_reference_mismatch")
        except Exception:
            pass
        # Phase 3 (2026-11-12): a lane change in flight, and a reference that left the commanded path on this frame.
        try:
            if "control/lane_change_state" in f:
                _lcs = f["control/lane_change_state"][i]
                _lcs = _lcs.decode() if isinstance(_lcs, bytes) else str(_lcs)
                if _lcs in ("changing", "abort"):
                    flags.append("lane_change_active")
            _lcm = getattr(self, "_lane_change_replay_bad_mask", None)
            if _lcm is None and "control/lane_reference_offset_m" in f:
                try:
                    from tools.lane_change_analysis import reference_replay as _lcrr
                except ImportError:  # pragma: no cover
                    from lane_change_analysis import reference_replay as _lcrr  # type: ignore
                _rr = _lcrr(f)
                _lcm = np.zeros(len(f["control/lane_reference_offset_m"]), dtype=bool)
                for _fr in _rr.get("bad_frames", []):
                    if _fr < len(_lcm):
                        _lcm[_fr] = True
                self._lane_change_replay_bad_mask = _lcm
            if _lcm is not None and i < len(_lcm) and bool(_lcm[i]):
                flags.append("lane_change_reference_mismatch")
            # 2026-11-13: frames of a manoeuvre whose tracking error is proportional to the path's curvature (T-LMPC-SLIP-MODEL-ON-REFERENCE-CURVATURE).
            _cbm = getattr(self, "_lane_change_curvature_bias_mask", None)
            if _cbm is None and "control/lane_change_curvature_ref" in f:
                try:
                    from tools.lane_change_analysis import curvature_bias as _lccb
                except ImportError:  # pragma: no cover
                    from lane_change_analysis import curvature_bias as _lccb  # type: ignore
                _cb = _lccb(f)
                _cbm = np.zeros(len(f["control/lane_change_curvature_ref"]), dtype=bool)
                for _w in _cb.get("windows", []):
                    if _w.get("bias"):
                        _cbm[_w["frames"][0]:_w["frames"][1] + 1] = True
                self._lane_change_curvature_bias_mask = _cbm
            if _cbm is not None and i < len(_cbm) and bool(_cbm[i]):
                flags.append("lane_change_curvature_bias")
            # 2026-12-02 (T-LC-IN-TIME-BRAKING-LEAD): frames of a failed change the in-time guard had predicted to fit.
            _pmm = getattr(self, "_lane_change_prediction_miss_mask", None)
            if _pmm is None and "control/lane_change_in_lane_predicted_s" in f:
                try:
                    from tools.lane_change_analysis import in_time_prediction_misses as _lcpm
                except ImportError:  # pragma: no cover
                    from lane_change_analysis import in_time_prediction_misses as _lcpm  # type: ignore
                _pmm = np.zeros(len(f["control/lane_change_in_lane_predicted_s"]), dtype=bool)
                for _m in _lcpm(f).get("misses", []):
                    _pmm[_m["frame"]:_m["end_frame"] + 1] = True
                self._lane_change_prediction_miss_mask = _pmm
            if _pmm is not None and i < len(_pmm) and bool(_pmm[i]):
                flags.append("lane_change_prediction_missed")
            # 2026-11-14 (Phase 4): frames where the GT lane-traffic table and the radar disagree about the accepted lead.
            _ltm = getattr(self, "_lane_traffic_disagree_mask", None)
            if _ltm is None:
                _ltm = np.zeros(len(f["vehicle/unity_time"]) if "vehicle/unity_time" in f else 0, dtype=bool)
                try:
                    from backend.invariant_lint import lane_traffic_vs_radar as _ltvr
                except ImportError:  # pragma: no cover
                    from tools.debug_visualizer.backend.invariant_lint import lane_traffic_vs_radar as _ltvr  # type: ignore
                for _i in _ltvr(f).get("frames") or []:
                    if _i < len(_ltm):
                        _ltm[_i] = True
                self._lane_traffic_disagree_mask = _ltm
            if i < len(_ltm) and bool(_ltm[i]):
                flags.append("lane_traffic_disagree")
            # 2026-11-13 (T-LANE-CHANGE-OVERHEAD-REIDENTIFY): frames of a lane change whose car accel exceeded the sized budget or whose overhead exceeds the reserve.
            _tom = getattr(self, "_lane_change_over_budget_mask", None)
            if _tom is None:
                _tom = np.zeros(len(f["vehicle/unity_time"]) if "vehicle/unity_time" in f else 0, dtype=bool)
                if "control/lane_change_state" in f:
                    try:
                        from tools.lane_change_analysis import tracking_overhead as _lcto
                    except ImportError:  # pragma: no cover
                        from lane_change_analysis import tracking_overhead as _lcto  # type: ignore
                    for _c in _lcto(f).get("changes", []):
                        if _c["car_over_budget"] or _c["under_reserved"]:
                            _tom[_c["frames"][0]:_c["frames"][1] + 1] = True
                self._lane_change_over_budget_mask = _tom
            if i < len(_tom) and bool(_tom[i]):
                flags.append("lane_change_over_budget")
            # 2026-11-14 (T-LANE-CHANGE-ABORT-REACHABLE-SET): an abort decision that contradicts the recorded reachable set (from the decision frame to the window end).
            _arm = getattr(self, "_lane_change_abort_unreachable_mask", None)
            if _arm is None:
                _arm = np.zeros(len(f["vehicle/unity_time"]) if "vehicle/unity_time" in f else 0, dtype=bool)
                if "control/lane_change_abort_clearance_m" in f:
                    try:
                        from tools.lane_change_analysis import decision_contract as _lcdc, manoeuvre_windows as _lcmw
                    except ImportError:  # pragma: no cover
                        from lane_change_analysis import decision_contract as _lcdc, manoeuvre_windows as _lcmw  # type: ignore
                    _ends = dict(_lcmw(f))
                    for _v in _lcdc(f).get("violations", []):
                        if "reachable" in _v["what"] or "abort point" in _v["what"]:
                            _a = int(_v["frame"]); _b = max([e for s_, e in _ends.items() if s_ <= _a] or [_a])
                            _arm[_a:_b + 1] = True
                self._lane_change_abort_unreachable_mask = _arm
            if i < len(_arm) and bool(_arm[i]):
                flags.append("lane_change_abort_unreachable")
            # 2026-11-13 (T-MAP-ODOMETER-LEADS-GT): the κ-step windows where the map odometer is > 1 m off the ground truth.
            _mom = getattr(self, "_map_odometer_mask", None)
            if _mom is None:
                try:
                    from backend.invariant_lint import map_odometer_offsets as _moo, MAP_ODOMETER_WARN_M as _mo_warn
                except ImportError:  # pragma: no cover
                    from tools.debug_visualizer.backend.invariant_lint import map_odometer_offsets as _moo, MAP_ODOMETER_WARN_M as _mo_warn  # type: ignore
                _mom = np.zeros(len(f["vehicle/unity_time"]) if "vehicle/unity_time" in f else 0, dtype=bool)
                for _s in _moo(f).get("steps") or []:
                    if abs(float(_s["offset_m"])) > _mo_warn:
                        _mom[_s["frames"][0]:_s["frames"][1] + 1] = True
                self._map_odometer_mask = _mom
            if i < len(_mom) and bool(_mom[i]):
                flags.append("map_odometer_misaligned")
            # 2026-11-13 evening (stage 1c): frames where the course lead opposes the upcoming turn during the QP's pre-steer.
            _hlm = getattr(self, "_heading_lead_conflict_mask", None)
            if _hlm is None:
                try:
                    from backend.invariant_lint import heading_lead_analysis as _hla
                except ImportError:  # pragma: no cover
                    from tools.debug_visualizer.backend.invariant_lint import heading_lead_analysis as _hla  # type: ignore
                _cm = _hla(f).get("conflict_mask")
                _hlm = np.asarray(_cm, dtype=bool) if _cm is not None else np.zeros(0, dtype=bool)
                self._heading_lead_conflict_mask = _hlm
            if i < len(_hlm) and bool(_hlm[i]):
                flags.append("lmpc_lead_presteer_conflict")
            # 2026-11-13 (T-GT-PATH-CURVATURE-GRADE-ARTEFACT): frames of a grade window where the GT κ disagrees with the map.
            _gcm = getattr(self, "_gt_curvature_artefact_mask", None)
            if _gcm is None and "ground_truth/path_curvature" in f:
                try:
                    from backend.invariant_lint import gt_curvature_windows as _gtcw
                except ImportError:  # pragma: no cover
                    from tools.debug_visualizer.backend.invariant_lint import gt_curvature_windows as _gtcw  # type: ignore
                _gcm = np.zeros(len(f["ground_truth/path_curvature"]), dtype=bool)
                for _w in _gtcw(f).get("grade", []):
                    _gcm[_w["frames"][0]:_w["frames"][1] + 1] = True
                self._gt_curvature_artefact_mask = _gcm
            if _gcm is not None and i < len(_gcm) and bool(_gcm[i]):
                flags.append("gt_curvature_artefact")
        except Exception:
            pass
        # Regime crossfade partner (T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE, 2026-11-11): frames inside a window whose partner ≠ outgoing.
        try:
            _rtm = getattr(self, "_regime_injection_mask", None)
            if _rtm is None:
                from tools.regime_transitions import transition_windows as _rtw, INJECTION_WARN_CMD as _rt_thr
                _rt = _rtw(f)
                _rtm = np.zeros(self._n_frames(f) if hasattr(self, "_n_frames") else len(f["control/steering"]), dtype=bool)
                if _rt.get("status") == "injection":
                    for _wd in _rt["windows"]:
                        if _wd.get("partner_max_dev", 0.0) > _rt_thr:
                            _rtm[_wd["start"]:_wd["end"] + 1] = True
                self._regime_injection_mask = _rtm
            if i < len(_rtm) and bool(_rtm[i]):
                flags.append("regime_transition_injection")
        except Exception:
            pass
        # Hand-off horizon (T-REGIME-PREVIEW-HANDOFF-TOO-EARLY, 2026-11-11): Stanley holding a straight after an early hand-off.
        try:
            _hem = getattr(self, "_regime_early_handoff_mask", None)
            if _hem is None:
                from tools.regime_transitions import transition_windows as _rtw2, TIGHT_KAPPA as _tk, STRAIGHT_KAPPA as _sk
                _rt2 = _rtw2(f)
                _nf = len(f["control/steering"])
                _hem = np.zeros(_nf, dtype=bool)
                if _rt2.get("handoff_status") == "early" and "control/curvature_map_abs" in f and "control/regime" in f:
                    _kap = np.asarray(f["control/curvature_map_abs"][:_nf], dtype=float); _rg = np.asarray(f["control/regime"][:_nf], dtype=float)
                    for _wd in _rt2["windows"]:
                        if "lead_s" in _wd and ((_wd["lead_s"] == _wd["lead_s"] and _wd["lead_s"] > 3.0) or _wd.get("straight_hold_rms_m", 0.0) > 0.05):
                            _j = _wd["end"] + 1
                            while _j < _nf and _rg[_j] == -1 and _kap[_j] < _tk:
                                if _kap[_j] < _sk:
                                    _hem[_j] = True
                                _j += 1
                self._regime_early_handoff_mask = _hem
            if i < len(_hem) and bool(_hem[i]):
                flags.append("regime_handoff_too_early")
        except Exception:
            pass
        # Tyre limit cycle (T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS, 2026-11-08): |forward slip| > 0.3 at steady pedals. Flag only — the plant's.
        try:
            if "vehicle/wheel_forward_slip" in f:
                _row = f["vehicle/wheel_forward_slip"][i]
                _slip = float(np.mean(np.abs(_row))) if np.ndim(_row) else float(abs(_row))
                if (_slip > 0.3 and self._scalar(f, "vehicle/speed", i, default=0.0) > 1.0
                        and self._scalar(f, "control/throttle", i, default=0.0) < 0.15
                        and self._scalar(f, "control/brake", i, default=0.0) < 0.1):
                    flags.append("tyre_limit_cycle")
        except Exception:
            pass

        # Throttle while IDM asks to brake (T-ACC-G2-APPROACH-AUTHORITY-UNMASKED, 2026-11-04): the accel-tracking inner loop
        # pushing back against a braking demand. Flag only — the triage pattern names the cause.
        if (self._scalar(f, "vehicle/acc_active", i, default=0.0) > 0.5
                and self._scalar(f, "vehicle/acc_idm_accel_mps2", i, default=0.0) < -0.5
                and self._scalar(f, "control/throttle", i, default=0.0) > 0.02):
            flags.append("throttle_into_lead")

        # Speed-hold dead zone (T-LONG-ARC-SPEED-SHORTFALL, 2026-11-07): planner-owned frame > 0.1 m/s off target with the
        # accel command inside the 0.05 m/s² deadband — the outer speed loop has no authority. Flag only; the triage
        # pattern names the cause (speed_loop_mode).
        _owner = self._string(f, "control/speed_owner_binding", i)
        _tgt = self._scalar(f, "control/target_speed_final", i, default=float("nan"))
        _plim = self._scalar(f, "vehicle/speed_limit", i, default=float("nan"))
        # Posted limit not bound by the owner chain (T-LONG-POSTED-LIMIT-NOT-IN-TARGET, 2026-11-08). Flag only.
        if (_plim == _plim and _plim > 0.1 and _tgt == _tgt and _tgt > _plim + 0.10
                and self._scalar(f, "vehicle/speed", i, default=0.0) > 1.0
                and self._scalar(f, "vehicle/acc_active", i, default=0.0) < 0.5):
            flags.append("posted_limit_unbound")
        if _plim == _plim and _plim > 0.1 and _tgt == _tgt and _plim < _tgt:
            _tgt = _plim                      # the hold target is min(target, posted limit) — the scorer's quantity
        if (_owner in ("profile", "planner", "target_limit")        # posted_limit frames are plant-held (Unity speedPrevention band), not judged
                and self._scalar(f, "vehicle/acc_active", i, default=0.0) < 0.5
                and _tgt == _tgt and _tgt > 0.1
                and abs(self._scalar(f, "vehicle/speed", i, default=0.0) - _tgt) > 0.10
                and abs(self._scalar(f, "control/longitudinal_accel_cmd_raw", i, default=0.0)) < 0.05):
            flags.append("speed_hold_dead_zone")

        # Inside a stationary stretch whose oscillation envelope is growing (the Control 'Oscillation Growth' deduction).
        if self._osc_growth_mask is not None and i < len(self._osc_growth_mask) and bool(self._osc_growth_mask[i]):
            flags.append("oscillation_growth_stretch")
        # LMPC frame inside the two-solver speed gate's hysteresis band (flag only — T-LMPC-ARC-OSCILLATION-GROWTH-R100).
        if self._lmpc_in_band_mask is not None and i < len(self._lmpc_in_band_mask) and bool(self._lmpc_in_band_mask[i]):
            flags.append("lmpc_gate_band")
        # LMPC arc frame inside a stretch where the camera and inter-frame writers steer to different references (flag only —
        # T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3).
        if self._lmpc_writer_gap_mask is not None and i < len(self._lmpc_writer_gap_mask) and bool(self._lmpc_writer_gap_mask[i]):
            flags.append("lmpc_writer_gap")
        # LMPC arc frame where the command interface, the plant L_eff or the writers' command ratio is off (flag only — items 1–2).
        if self._lmpc_model_gain_mask is not None and i < len(self._lmpc_model_gain_mask) and bool(self._lmpc_model_gain_mask[i]):
            flags.append("lmpc_model_gain_mismatch")
        # LMPC arc frame where the ψ fed to the QP differs from the course by more than the body-slip band (flag only — T-GT-HEADING-IS-BODY-NOT-COURSE).
        _hsm = getattr(self, "_lmpc_heading_slip_mask", None)
        if _hsm is not None and i < len(_hsm) and bool(_hsm[i]):
            flags.append("lmpc_heading_body_slip")
        # LMPC frame in the 3 s after a tight-arc exit while the heading state remembers the arc's slip (T-LMPC-HEADING-SLIP-MEMORY-AT-ARC-EXIT).
        try:
            _aem = getattr(self, "_lmpc_arc_exit_mask", None)
            if _aem is None:
                from tools.lmpc_plant_gain import arc_exit_state_errors as _aese2, ARC_EXIT_STATE_ERROR_WARN_DEG as _aew2
                _ae2 = _aese2(f); _aem = np.zeros(len(f["control/steering"]), dtype=bool)
                for _e in _ae2.get("exits", []):
                    if _e["error_deg"] > _aew2:
                        _aem[_e["frame_start"]:_e["frame_end"] + 1] = True
                self._lmpc_arc_exit_mask = _aem
            if i < len(_aem) and bool(_aem[i]):
                flags.append("lmpc_heading_arc_exit_memory")
        except Exception:
            pass

        # Steering jerk limiter active (weight 0.10)
        steer_jerk_active = bool(self._scalar(f, "control/steering_jerk_limited_active",
                                              i, default=0))
        if steer_jerk_active:
            score -= 0.10
            flags.append("steer_jerk_limited")

        # Longitudinal accel cap — flag only.
        accel_cap_active = bool(self._scalar(f, "control/longitudinal_accel_capped", i, default=0.0) > 0.5)
        if accel_cap_active:
            flags.append("accel_high")

        # MPC penalties (only when regime field exists)
        if "control/regime" in f:
            regime_val = self._scalar(f, "control/regime", i, default=0.0)
            if regime_val >= 0.5:  # MPC active
                if self._scalar(f, "control/mpc_feasible", i, default=1.0) < 0.5:
                    score -= 0.40
                    flags.append("mpc_infeasible")
                solve_ms = self._scalar(f, "control/mpc_solve_time_ms", i, default=0.0)
                if solve_ms > MPC_SOLVE_TIME_ALERT_MS:
                    score -= 0.30
                    flags.append("mpc_solve_slow")
                elif solve_ms > MPC_SOLVE_TIME_BUDGET_MS:
                    score -= 0.15
                    flags.append("mpc_solve_marginal")
                if self._scalar(f, "control/mpc_fallback_active", i, default=0.0) > 0.5:
                    score -= 0.50
                    flags.append("mpc_fallback")
                # Lateral accel budget exceeded — MPC active beyond linear tire region
                a_lat = self._scalar(f, "control/regime_lateral_accel_mps2", i, default=0.0)
                a_thr = self._scalar(f, "control/regime_lateral_accel_threshold_mps2", i, default=999.0)
                if a_lat > a_thr:
                    score -= 0.25
                    flags.append("regime_budget_exceeded")

                # MPC reference divergence (informational — no score penalty)
                if "control/mpc_e_lat_reference_divergence_m" in f:
                    ref_div = abs(self._scalar(f, "control/mpc_e_lat_reference_divergence_m", i, default=0.0))
                    if ref_div > 0.15:
                        flags.append("mpc_reference_divergence_high")

                # Frenet-frame reference status (informational, no penalty —
                # Frenet is a healing mechanism, not a quality signal)
                if "control/mpc_e_lat_reference_source" in f:
                    try:
                        raw = f["control/mpc_e_lat_reference_source"][i]
                        src = (raw.decode("utf-8", errors="ignore")
                               if isinstance(raw, (bytes, bytearray)) else str(raw))
                        if src == "frenet_linearized":
                            flags.append("control_mpc_reference_is_frenet")
                        elif src.endswith("_shadow_frenet"):
                            flags.append("control_mpc_reference_frenet_shadowed")
                    except Exception:
                        pass

            if regime_val >= 1.5:  # NMPC active
                if self._scalar(f, "control/nmpc_feasible", i, default=1.0) < 0.5:
                    score -= 0.40
                    flags.append("nmpc_infeasible")
                nmpc_solve_ms = self._scalar(f, "control/nmpc_solve_time_ms", i, default=0.0)
                if nmpc_solve_ms > NMPC_SOLVE_TIME_ALERT_MS:
                    score -= 0.30
                    flags.append("nmpc_solve_slow")
                elif nmpc_solve_ms > NMPC_SOLVE_TIME_BUDGET_MS:
                    score -= 0.15
                    flags.append("nmpc_solve_marginal")
                if self._scalar(f, "control/nmpc_fallback_active", i, default=0.0) > 0.5:
                    score -= 0.50
                    flags.append("nmpc_fallback")

        # Inter-frame extrapolation flag (informational — no score penalty)
        if "control/interframe_active" in f:
            if_active = self._scalar(f, "control/interframe_active", i, default=0.0)
            if if_active > 0.5:
                flags.append("interframe_active")

        # Lateral-error recovery term active (informational — no score penalty).
        # The term is a healing mechanism that fires when |e_lat| > lo threshold;
        # its presence is not a failure mode, it's the system smoothly pushing
        # back toward the lane. Flag surfaces the activity to inspectors.
        # See project_recovery_mode_post_limiter.md.
        if "control/lateral_error_recovery_smoothstep_weight" in f:
            rec_w = self._scalar(
                f, "control/lateral_error_recovery_smoothstep_weight", i, default=0.0
            )
            if rec_w > 0.01:
                flags.append("recovery_term_active")
            if rec_w >= 0.999:
                flags.append("recovery_term_saturated")

        # Grade compensation flag (informational — no score penalty)
        if "vehicle/road_grade" in f:
            road_grade_val = abs(self._scalar(f, "vehicle/road_grade", i, default=0.0))
            grade_comp_val = self._scalar(f, "control/grade_compensation_active", i, default=0.0)
            if road_grade_val > 0.02 and grade_comp_val < 0.5:
                flags.append("grade_compensation_missing")

        # Tire estimation health (dynamic bicycle model)
        if "control/mpc_dynamic_model_active" in f:
            dyn_active = self._scalar(f, "control/mpc_dynamic_model_active", i, default=0)
            if dyn_active > 0.5:
                ekf_innov = abs(self._scalar(f, "control/mpc_tire_ekf_innovation", i, default=0.0))
                if ekf_innov > TIRE_EKF_INNOVATION_DIVERGENCE:
                    score -= 0.15
                    flags.append("tire_ekf_diverging")
                slip_f = abs(self._scalar(f, "control/mpc_tire_slip_angle_front", i, default=0.0))
                if slip_f > TIRE_SLIP_ANGLE_SATURATION_RAD:
                    score -= 0.10
                    flags.append("tire_front_saturated")
                slip_r = abs(self._scalar(f, "control/mpc_tire_slip_angle_rear", i, default=0.0))
                if slip_r > TIRE_SLIP_ANGLE_SATURATION_RAD:
                    score -= 0.10
                    flags.append("tire_rear_saturated")

                # IMU yaw rate signal health (when dynamic model active)
                imu_raw = abs(self._scalar(f, "control/mpc_imu_yaw_rate_raw", i, default=0.0))
                if imu_raw < 1e-6:
                    score -= 0.20
                    flags.append("imu_signal_missing")

                # Unity geometry override health
                geo_active = self._scalar(f, "control/mpc_unity_geometry_active", i, default=0)
                if not geo_active:
                    score -= 0.10
                    flags.append("geometry_override_missing")

        # PP floor formula curvature mismatch (informational, 0 pts deduction)
        if "control/pp_curve_local_floor_active" in f:
            floor_active = self._scalar(f, "control/pp_curve_local_floor_active", i, default=0.0)
            kappa_abs = self._scalar(f, "control/curvature_primary_abs", i, default=0.0)
            if floor_active > 0.5 and abs(kappa_abs) < 0.002:
                flags.append("pp_floor_formula_mismatch")

        # Steering profile reversal urgency
        _rev_urg = self._scalar(f, "control/pp_profile_reversal_urgency", i, default=0.0)
        if _rev_urg > PROFILE_REVERSAL_URGENCY_HIGH:
            score -= 0.05
            flags.append("profile_reversal_high_urgency")

        # Velocity profile tracking (weight 0.15 when active)
        if "control/velocity_profile_speed_mps" in f:
            vp_speed = self._scalar(f, "control/velocity_profile_speed_mps", i, default=-1.0)
            vp_active = self._scalar(f, "control/velocity_profile_active", i, default=0.0)
            if vp_active > 0.5 and vp_speed > 0:
                flags.append("velocity_profile_active")
                vehicle_speed = self._scalar(f, "vehicle/speed", i, default=0.0)
                overshoot = vehicle_speed - vp_speed
                if overshoot > 1.5:
                    score -= 0.15
                    flags.append("velocity_profile_overspeed")
                elif overshoot > 0.5:
                    flags.append("velocity_profile_margin_low")

        # Speed owner drift (T-SPEED-OWNER-CONSOLIDATION P2): in unified_profile a retired limiter must never bind
        if self._speed_owner_mode == "unified_profile":
            _owner = self._string(f, "control/speed_owner_binding", i)
            if _owner in ("comfort", "preview", "horizon", "curve_cap", "guardrail"):
                score -= 0.10
                flags.append("non_owner_limiter_binding")

        return {"score": max(0.0, min(1.0, score)), "flags": flags}

    def _score_acc(self, f: h5py.File, i: int) -> dict:
        """
        Per-frame ACC health: score ∈ [0.0, 1.0], or None when acc_active=0.

        Weights:
          TTC margin  50%:  0.0 if TTC < 1.5s (critical), 1.0 if TTC ≥ 4.0s, linear between
          Gap margin  30%:  0.0 if gap < 2.0m (near-miss), 1.0 if gap ≥ desired_gap, linear
          Detection   20%:  1.0 if detected, 0.5 if not (dropout ≠ critical)

        Only scored when acc_active > 0.5. Returns score=None otherwise.
        """
        acc_active = self._scalar(f, "vehicle/acc_active", i, default=0.0)
        if acc_active < 0.5:
            return {"score": None, "flags": []}

        flags = []
        score = 1.0

        # TTC component (50% weight)
        ttc = self._scalar(f, "vehicle/acc_ttc_s", i, default=999.0)
        if ttc < ACC_TTC_CRITICAL_S:
            ttc_score = 0.0
            flags.append("acc_ttc_critical")
        elif ttc >= ACC_TTC_COMFORTABLE_S:
            ttc_score = 1.0
        else:
            # Linear: 1.5→0.0, 4.0→1.0
            ttc_score = (ttc - ACC_TTC_CRITICAL_S) / (ACC_TTC_COMFORTABLE_S - ACC_TTC_CRITICAL_S)

        # Gap component (30% weight)
        gap = self._scalar(f, "vehicle/radar_fwd_distance_m", i, default=999.0)
        target_gap = self._scalar(f, "vehicle/acc_target_gap_m", i, default=5.0)
        if gap <= 0.0:
            gap_score = 0.0
            flags.append("acc_collision")
        elif gap < ACC_NEAR_MISS_GAP_M:
            gap_score = 0.0
            flags.append("acc_near_miss")
        elif gap >= target_gap:
            gap_score = 1.0
        else:
            # Linear: near_miss_gap→0.0, target_gap→1.0
            gap_score = (gap - ACC_NEAR_MISS_GAP_M) / max(target_gap - ACC_NEAR_MISS_GAP_M, 0.1)
            gap_score = max(0.0, min(1.0, gap_score))

        # Detection component (20% weight)
        detected = self._scalar(f, "vehicle/radar_fwd_detected", i, default=1.0)
        det_score = 1.0 if detected > 0.5 else 0.5

        score = 0.5 * ttc_score + 0.3 * gap_score + 0.2 * det_score
        return {"score": max(0.0, min(1.0, score)), "flags": flags}

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _read_speed_owner_mode(self, f: h5py.File) -> Optional[str]:
        """trajectory.speed_owner_mode from the recording's own snapshot (None when the snapshot predates the key)."""
        try:
            if "meta/runtime_config_json" in f:
                return (json.loads(f["meta/runtime_config_json"][0]).get("trajectory", {}) or {}).get("speed_owner_mode")
        except Exception:
            return None
        return None

    def _string(self, f: h5py.File, path: str, i: int, default: str = "") -> str:
        if path not in f:
            return default
        try:
            v = f[path][i]
            return v.decode() if isinstance(v, bytes) else str(v)
        except (IndexError, ValueError):
            return default

    def _scalar(self, f: h5py.File, path: str, i: int, default: float = 0.0) -> float:
        """Safely read scalar at index i from an HDF5 dataset."""
        if path not in f:
            return default
        try:
            val = float(f[path][i])
            if not np.isfinite(val):
                return default
            return val
        except (IndexError, ValueError):
            return default

    def _load_longitudinal_limits(self) -> tuple[float, float]:
        config_path = Path(__file__).resolve().parents[3] / "config" / "av_stack_config.yaml"
        max_accel = 2.5
        max_decel = 3.0
        if not config_path.exists():
            return max_accel, max_decel
        try:
            with config_path.open("r") as f:
                cfg = yaml.safe_load(f) or {}
            long_cfg = ((cfg.get("control") or {}).get("longitudinal") or {})
            max_accel = float(long_cfg.get("max_accel", max_accel))
            max_decel = float(long_cfg.get("max_decel", max_decel))
        except Exception:
            pass
        return max_accel, max_decel

    def _commanded_jerk_at(self, f: h5py.File, i: int) -> float:
        if i <= 0:
            return 0.0
        throttle_now = self._scalar(f, "control/throttle", i, default=0.0)
        throttle_prev = self._scalar(f, "control/throttle", i - 1, default=0.0)
        brake_now = self._scalar(f, "control/brake", i, default=0.0)
        brake_prev = self._scalar(f, "control/brake", i - 1, default=0.0)
        accel_now = (throttle_now * self.longitudinal_max_accel) - (brake_now * self.longitudinal_max_decel)
        accel_prev = (throttle_prev * self.longitudinal_max_accel) - (brake_prev * self.longitudinal_max_decel)

        dt = self._scored_dt(i)
        if dt is not None:
            pass
        elif "control/timestamps" in f:
            try:
                dt = float(f["control/timestamps"][i]) - float(f["control/timestamps"][i - 1])
            except (IndexError, ValueError, TypeError):
                dt = None
        elif "control/timestamp" in f:
            try:
                dt = float(f["control/timestamp"][i]) - float(f["control/timestamp"][i - 1])
            except (IndexError, ValueError, TypeError):
                dt = None
        if dt is None or not np.isfinite(dt) or dt <= 1e-6:
            dt = 1.0 / 30.0
        jerk = (accel_now - accel_prev) / dt
        if not np.isfinite(jerk):
            return 0.0
        return abs(float(jerk))

    def _brake_step_at(self, f: h5py.File, i: int, window: int = 5) -> bool:
        """0 < brake ≤ 0.10 with throttle off sustained over `window` frames whose speed slope is ≤ −2 m/s² while moving
        (> 1 m/s): under the proportional contract (−5·b) that is impossible, so it is the plant's step response. The
        window matters — single-frame speed differences on the loop clock are ±2.5 m/s² noisy (tools/actuator_map.py)."""
        if "vehicle/speed" not in f or i + window >= len(f["vehicle/speed"]):
            return False
        positive = 0
        for k in range(i, i + window):
            brake = self._scalar(f, "control/brake", k, default=0.0)
            if brake > 0.10 or self._scalar(f, "control/throttle", k, default=0.0) > 0.01:
                return False
            positive += brake > 0.0
        if positive < 2:                      # the controller interleaves 0 with its small requests
            return False
        v0 = self._scalar(f, "vehicle/speed", i, default=0.0)
        v1 = self._scalar(f, "vehicle/speed", i + window, default=v0)
        dt = 0.0
        for k in range(i + 1, i + window + 1):
            dt += self._scored_dt(k) or (1.0 / 30.0)
        return v0 > 1.0 and dt > 1e-3 and (v1 - v0) / dt <= -2.0

    def _scored_lateral_error(self, f: h5py.File, i: int) -> float:
        """Lateral error at frame i in the scorer's frame (ref_x sign); falls back to the raw lookahead field."""
        fr = getattr(self, "_frames", None)
        series = fr.get("lateral_error") if fr else None
        if series is not None and i < len(series):
            v = float(series[i])
            return v if np.isfinite(v) else 0.0
        return self._scalar(f, "control/lateral_error", i, default=0.0)

    def _scored_dt(self, i: int) -> Optional[float]:
        """dt between frames i-1 and i on the scorer's clock; None when the recording has no resolvable clock."""
        fr = getattr(self, "_frames", None)
        ts = fr.get("timestamps") if fr else None
        if ts is None or i <= 0 or i >= len(ts):
            return None
        dt = float(ts[i]) - float(ts[i - 1])
        return dt if np.isfinite(dt) and dt > 1e-6 else None

    def _frame_count(self, f: h5py.File) -> int:
        """Infer frame count from the first available dataset."""
        for key in ("vehicle/timestamp", "control/steering", "perception/confidence"):
            if key in f:
                return len(f[key])
        raise ValueError(
            "Cannot determine frame count — no known dataset found in HDF5."
        )

    def _summarize(self, frames: list) -> dict:
        """Aggregate per-layer stats across all frames."""
        summary = {}
        for layer in ("perception", "trajectory", "control"):
            scores = [fr[f"{layer}_score"] for fr in frames]
            if not scores:
                summary[layer] = {}
                continue
            arr = np.array(scores)
            summary[layer] = {
                "mean_score":    round(float(arr.mean()), 3),
                "min_score":     round(float(arr.min()), 3),
                "pct_green":     round(float((arr >= 0.8).mean()), 3),
                "pct_yellow":    round(float(((arr >= 0.5) & (arr < 0.8)).mean()), 3),
                "pct_red":       round(float((arr < 0.5).mean()), 3),
                "pct_unhealthy": round(float((arr < 0.8).mean()), 3),
            }
        return summary
