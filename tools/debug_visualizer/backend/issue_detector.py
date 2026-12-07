"""
Issue Detection Module

Automatically detects problematic frames in recordings:
- Extreme polynomial coefficients
- High lateral error
- Perception failures
- Emergency stops
- Heading jumps
"""

import logging
import numpy as np

# Speed limiters retired in trajectory.speed_owner_mode == unified_profile (T-SPEED-OWNER-CONSOLIDATION P2)
RETIRED_SPEED_LIMITERS = ('comfort', 'preview', 'horizon', 'curve_cap', 'guardrail')
logger = logging.getLogger(__name__)
import h5py
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional
import math

# Add tools/ to path for scoring_registry imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scoring_registry import (  # noqa: E402
    OUT_OF_LANE_THRESHOLD_M,
    CATASTROPHIC_ERROR_M,
    MPC_SOLVE_TIME_BUDGET_MS,
    NMPC_SOLVE_TIME_BUDGET_MS,
    ACC_TTC_CRITICAL_S,
    ACC_TTC_WARNING_S,
    ACC_NEAR_MISS_GAP_M,
    ACC_JERK_P95_GATE_MPS3,
    ACC_MIN_ACTIVE_FRAME_RATE,
    TIRE_SLIP_ANGLE_SATURATION_RAD,
    TIRE_EKF_INNOVATION_DIVERGENCE,
    TIRE_CF_BOUNDS_MIN, TIRE_CF_BOUNDS_MAX,
    TIRE_CR_BOUNDS_MIN, TIRE_CR_BOUNDS_MAX,
    TIRE_UNDERSTEER_GRADIENT_MAX,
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


def safe_float(value, default=0.0):
    """Convert value to float, handling NaN and inf."""
    if value is None:
        return default
    if isinstance(value, (np.floating, np.integer)):
        value = float(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return default
    return float(value)


def _finite_percentile(values, pct, default=0.0):
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float(default)
    return float(np.percentile(arr, pct))


def _mode_value(values):
    cleaned = [str(v) for v in values if str(v).strip().lower() not in {"", "nan", "none"}]
    if not cleaned:
        return "N/A"
    counts = {}
    for value in cleaned:
        counts[value] = counts.get(value, 0) + 1
    return max(counts.items(), key=lambda item: item[1])[0]


def _agent_debug_log(hypothesis_id: str, location: str, message: str, data: Dict):
    # region agent log
    try:
        repo_root = Path(__file__).resolve().parents[3]
        log_path = repo_root / ".cursor" / "debug.log"
        payload = {
            "runId": "instability-v1",
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data,
            "timestamp": int(time.time() * 1000),
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
    except Exception:
        pass
    # endregion


def build_causal_timeline(issues: List[Dict], failure_frame: Optional[int] = None) -> List[Dict]:
    """Build a phase-ordered causal event timeline from detected issues."""
    phase_by_type = {
        "extreme_coefficients": "perception",
        "perception_instability": "perception",
        "perception_failure": "perception",
        "perception_blind": "perception",
        "perception_lane_jitter": "perception",
        "right_lane_low_visibility": "perception",
        "right_lane_edge_contact": "perception",
        "negative_control_correlation": "trajectory",
        "steering_limiter_dominant": "control",
        "straight_sign_mismatch": "control",
        "trajectory_suppressed_curve_entry": "trajectory",
        "highway_mild_curve_underactivation": "trajectory",
        "highway_preactivation_curve_authority_missing": "trajectory",
        "local_curve_reference_shadow_insufficient": "trajectory",
        "wrong_target_distractor_reference_divergence": "trajectory",
        "wrong_target_straight_reference_drift": "trajectory",
        "ego_lane_contract_invalid": "trajectory",
        "high_speed_mild_curve_active_authority_insufficient": "trajectory",
        "active_mild_curve_preserve_speed_gated": "trajectory",
        "curve_sustain_collapse_rearm_cycle": "trajectory",
        "mpc_gt_cross_track_semantic_mismatch": "control",
        "mpc_gt_cross_track_vehicle_frame_semantic_mismatch": "control",
        "mpc_gt_cross_track_absolute_coordinate_mismatch": "control",
        "mpc_curvature_bias_cancellation": "control",
        "mpc_reference_misaligned": "control",
        "tire_saturation": "control",
        "tire_ekf_divergence": "control",
        "tire_stiffness_at_bounds": "control",
        "tire_understeer_anomaly": "control",
        "steering_profile_reversal_slow": "control",
        "speed_exceeded_feasible": "control",
        "mpc_infeasible": "control",
        "mpc_solve_slow": "control",
        "mpc_fallback": "control",
        "regime_budget_exceeded": "control",
        "velocity_profile_overspeed": "control",
        "velocity_profile_underspeed": "trajectory",
        "non_owner_limiter_binding": "trajectory",
        "high_lateral_error": "downstream",
        "out_of_lane": "downstream",
        "emergency_stop": "downstream",
        "heading_jump": "downstream",
    }
    phase_order = {"perception": 0, "trajectory": 1, "control": 2, "downstream": 3}
    severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}

    timeline: List[Dict] = []
    for issue in issues:
        issue_type = str(issue.get("type", "unknown"))
        phase = phase_by_type.get(issue_type, "downstream")
        frame = int(issue.get("frame", 0))
        item = {
            "phase": phase,
            "frame": frame,
            "type": issue_type,
            "severity": str(issue.get("severity", "medium")),
            "description": str(issue.get("description", "")),
        }
        if "issue_id" in issue:
            item["issue_id"] = str(issue["issue_id"])
        if "end_frame" in issue:
            item["end_frame"] = int(issue["end_frame"])
        if "duration" in issue:
            item["duration"] = int(issue["duration"])
        timeline.append(item)

    timeline.sort(
        key=lambda x: (
            int(x.get("frame", 0)),
            phase_order.get(str(x.get("phase", "downstream")), 99),
            severity_order.get(str(x.get("severity", "low")), 99),
        )
    )

    # Compact contiguous same-type events into transition-style entries
    # (keep first on-transition frame and extend duration/end frame).
    compacted: List[Dict] = []
    for item in timeline:
        frame = int(item.get("frame", 0))
        end_frame = int(item.get("end_frame", frame))
        if compacted:
            prev = compacted[-1]
            prev_frame = int(prev.get("frame", 0))
            prev_end = int(prev.get("end_frame", prev_frame))
            same_bucket = (
                str(prev.get("type")) == str(item.get("type"))
                and str(prev.get("phase")) == str(item.get("phase"))
                and str(prev.get("severity")) == str(item.get("severity"))
            )
            if same_bucket and frame <= (prev_end + 1):
                new_end = max(prev_end, end_frame)
                prev["end_frame"] = new_end
                prev["duration"] = int(new_end - prev_frame + 1)
                prev["transition_first_frame"] = int(prev_frame)
                continue

        if end_frame > frame:
            item = dict(item)
            item["duration"] = int(end_frame - frame + 1)
            item["transition_first_frame"] = int(frame)
        compacted.append(item)

    timeline = compacted

    if failure_frame is not None:
        timeline.append(
            {
                "phase": "downstream",
                "frame": int(failure_frame),
                "type": "failure_frame",
                "severity": "critical",
                "description": "Final failure frame reached (analyze-to-failure cutoff).",
            }
        )
        timeline.sort(
            key=lambda x: (
                int(x.get("frame", 0)),
                phase_order.get(str(x.get("phase", "downstream")), 99),
                severity_order.get(str(x.get("severity", "low")), 99),
            )
        )

    return timeline


def _append_sign_mismatch_issue(
    issues: List[Dict],
    start_frame: int,
    end_frame: int,
    total_error: np.ndarray,
    steering: np.ndarray,
    before: Optional[np.ndarray],
    feedback: Optional[np.ndarray],
    stale_ctrl: Optional[np.ndarray],
    stale_perc: Optional[np.ndarray],
    num_lanes: Optional[np.ndarray],
    override: Optional[np.ndarray],
) -> None:
    """Append a straight sign mismatch issue with a classified root cause."""
    err_slice = total_error[start_frame:end_frame + 1]
    steer_slice = steering[start_frame:end_frame + 1]
    before_slice = before[start_frame:end_frame + 1] if before is not None else None
    fb_slice = feedback[start_frame:end_frame + 1] if feedback is not None else None
    stale_rate = 0.0
    if stale_ctrl is not None:
        stale_rate = max(stale_rate, safe_float(float((stale_ctrl[start_frame:end_frame + 1] > 0).mean()) * 100.0))
    if stale_perc is not None:
        stale_rate = max(stale_rate, safe_float(float((stale_perc[start_frame:end_frame + 1] > 0).mean()) * 100.0))
    lanes_min = None
    if num_lanes is not None and num_lanes.size > 0:
        lanes_min = int(num_lanes[start_frame:end_frame + 1].min())
    override_rate = 0.0
    if override is not None:
        override_rate = safe_float(float((override[start_frame:end_frame + 1] > 0).mean()) * 100.0)

    root_cause = "unknown"
    if stale_rate > 0.0 or (lanes_min is not None and lanes_min < 2):
        root_cause = "perception_stale_or_missing"
    elif (
        fb_slice is not None and before_slice is not None
        and np.sign(np.mean(err_slice)) == np.sign(np.mean(fb_slice))
        and np.sign(np.mean(before_slice)) != np.sign(np.mean(err_slice))
    ):
        root_cause = "rate_or_jerk_limit"
    elif (
        before_slice is not None
        and np.sign(np.mean(before_slice)) == np.sign(np.mean(err_slice))
        and np.sign(np.mean(steer_slice)) != np.sign(np.mean(err_slice))
    ):
        root_cause = "smoothing"
    elif (
        fb_slice is not None
        and np.sign(np.mean(fb_slice)) != np.sign(np.mean(err_slice))
    ):
        root_cause = "error_computation_or_sign"

    duration = end_frame - start_frame + 1
    severity = "high" if duration >= 10 else "medium"
    issues.append({
        "frame": int(start_frame),
        "type": "straight_sign_mismatch",
        "severity": severity,
        "description": (
            f"Straight sign mismatch for {duration} frames "
            f"(root_cause={root_cause}, stale={stale_rate:.1f}%, "
            f"lanes_min={lanes_min}, override={override_rate:.1f}%)."
        ),
        "duration": int(duration),
        "root_cause": root_cause,
        "stale_rate_percent": safe_float(stale_rate),
        "lanes_min": lanes_min,
        "override_rate_percent": safe_float(override_rate),
        "end_frame": int(end_frame),
    })


def detect_issues(recording_path: Path, analyze_to_failure: bool = False) -> Dict:
    """
    Detect all issues in a recording.
    
    Args:
        recording_path: Path to HDF5 recording file
        analyze_to_failure: If True, only analyze up to the point where car went out of lane and stayed out
        
    Returns:
        Dictionary with list of issues and summary statistics
    """
    issues = []
    
    try:
        # region agent log
        _agent_debug_log(
            "H0",
            "issue_detector.py:detect_issues:entry",
            "Detect issues entry",
            {
                "recording": str(recording_path),
                "analyze_to_failure": bool(analyze_to_failure),
            },
        )
        # endregion
        with h5py.File(recording_path, 'r') as f:
            # Check data availability
            has_perception = "perception/left_lane_line_x" in f
            has_control = "control/lateral_error" in f
            has_vehicle = "vehicle_state/heading" in f or "vehicle/heading" in f
            has_ground_truth = "ground_truth/lane_center_x" in f
            
            # Get frame count
            if has_perception:
                num_frames = len(f["perception/left_lane_line_x"])
            elif has_control:
                num_frames = len(f["control/lateral_error"])
            else:
                return {"error": "No data found in recording"}

            from tools.camera_lane_feedback import analyze_camera_lane_feedback
            _camera_feedback = analyze_camera_lane_feedback(f)
            if _camera_feedback.get('requested'):
                for _kind, _rows, _severity, _description in (
                    ('camera_feedback_contract_error', _camera_feedback.get('contract_error_frames', []), 'high', 'Camera steering source, clocks or uncertainty record is inconsistent'),
                    ('camera_steering_unavailable', sorted(set(_camera_feedback.get('unavailable_frames', [])) | set(_camera_feedback.get('physics_unavailable_frames', []))), 'medium', 'Camera command unavailable at input or actual physics use; inspect priming and explicit stop trace'),
                    ('camera_feedback_propagated', _camera_feedback.get('degraded_frames', []), 'medium', 'Camera state propagated from the last accepted observation')):
                    if _rows:
                        issues.append(dict(frame=int(_rows[0]),end_frame=int(_rows[-1]),type=_kind,severity=_severity,
                            description=_description,duration=len(_rows)))
                if any('row' not in e for e in _camera_feedback.get('failures', [])):
                    issues.append(dict(frame=0,end_frame=max(0,num_frames-1),type='camera_feedback_contract_error',severity='high',
                        description='Recording-level camera command provenance failed; inspect the command trace',duration=num_frames))

            # Scorer frame/clock resolution (T-PHILVIZ-FRAME-PARITY): `scored["lateral_error"]` is the car's lane
            # error in the scored frame (at_car when recorded); `scored["out_of_lane_mask"]` is the scorer's GT
            # out-of-lane test. Detectors about the CONTROLLER'S INPUT (reference geometry, MPC GT contract,
            # mpc_e_lat alignment) keep reading control/lateral_error on purpose.
            scored = resolve_scoring_frames(f, num_frames)
            scored_lat = (
                np.asarray(scored["lateral_error"], dtype=np.float64)[:num_frames]
                if scored.get("lateral_error") is not None else None
            )
            scored_frame_label = (
                "at-car frame" if scored.get("lateral_error_frame") == "at_car" else "lookahead ref_x frame"
            )
            
            # Detect failure point if requested
            failure_frame = None
            if analyze_to_failure:
                # Use same logic as summary_analyzer
                if has_ground_truth:
                    gt_center = np.array(f["ground_truth/lane_center_x"][:])
                    gt_lateral_error = -gt_center
                    error_data = gt_lateral_error
                    error_source = "ground_truth"
                elif has_control:
                    error_data = scored_lat if scored_lat is not None else np.array(f["control/lateral_error"][:])
                    error_source = "control_at_car" if scored.get("lateral_error_frame") == "at_car" else "perception"
                else:
                    error_data = None
                
                if error_data is not None:
                    out_of_lane_threshold = OUT_OF_LANE_THRESHOLD_M
                    catastrophic_threshold = CATASTROPHIC_ERROR_M
                    min_consecutive_out = 10
                    
                    error_abs = np.abs(error_data)
                    out_of_lane = error_abs > out_of_lane_threshold
                    catastrophic = error_abs > catastrophic_threshold
                    
                    # Find catastrophic failures
                    catastrophic_frames = np.where(catastrophic)[0]
                    if len(catastrophic_frames) > 0:
                        # Find last recovery before catastrophic failure
                        last_catastrophic = catastrophic_frames[-1]
                        recovery_before = np.where(error_abs[:last_catastrophic] < 0.5)[0]
                        if len(recovery_before) > 0:
                            last_recovery = recovery_before[-1]
                            # Find first frame after recovery where error exceeded threshold and stayed out
                            after_recovery = error_abs[last_recovery+1:]
                            consecutive_out = 0
                            for i, err in enumerate(after_recovery):
                                if err > out_of_lane_threshold:
                                    consecutive_out += 1
                                    if consecutive_out >= min_consecutive_out:
                                        failure_frame = last_recovery + 1 + i - min_consecutive_out + 1
                                        break
                                else:
                                    consecutive_out = 0
                    
                    if failure_frame is not None:
                        num_frames = failure_frame
            
            # 1. DETECT EXTREME POLYNOMIAL COEFFICIENTS
            if has_perception:
                left_coeffs = f["perception/left_lane_line_coeffs"][:] if "perception/left_lane_line_coeffs" in f else None
                right_coeffs = f["perception/right_lane_line_coeffs"][:] if "perception/right_lane_line_coeffs" in f else None
                
                # Get image dimensions (assume standard if not available)
                image_width = 640  # Default
                image_height = 480  # Default
                if "camera/image_width" in f:
                    image_width = int(f["camera/image_width"][0])
                if "camera/image_height" in f:
                    image_height = int(f["camera/image_height"][0])
                
                min_reasonable_x = -image_width
                max_reasonable_x = image_width * 2.0
                
                for frame_idx in range(min(num_frames, len(left_coeffs) if left_coeffs is not None else 0)):
                    if left_coeffs is not None and len(left_coeffs) > frame_idx:
                        coeffs = left_coeffs[frame_idx]
                        if len(coeffs) >= 3:  # Polynomial coefficients
                            # Evaluate at top, middle, bottom
                            y_positions = [0, image_height // 2, image_height - 1]
                            for y in y_positions:
                                x_eval = coeffs[0] * y**2 + coeffs[1] * y + coeffs[2]
                                if x_eval < min_reasonable_x or x_eval > max_reasonable_x:
                                    issues.append({
                                        "frame": int(frame_idx),
                                        "type": "extreme_coefficients",
                                        "severity": "high",
                                        "lane": "left",
                                        "description": f"Extreme polynomial coefficients: x={x_eval:.1f}px at y={y} (expected -{image_width} to {image_width*2})",
                                        "x_value": float(x_eval),
                                        "y_position": int(y)
                                    })
                                    break  # Only report once per frame
                    
                    if right_coeffs is not None and len(right_coeffs) > frame_idx:
                        coeffs = right_coeffs[frame_idx]
                        if len(coeffs) >= 3:  # Polynomial coefficients
                            # Evaluate at top, middle, bottom
                            y_positions = [0, image_height // 2, image_height - 1]
                            for y in y_positions:
                                x_eval = coeffs[0] * y**2 + coeffs[1] * y + coeffs[2]
                                if x_eval < min_reasonable_x or x_eval > max_reasonable_x:
                                    issues.append({
                                        "frame": int(frame_idx),
                                        "type": "extreme_coefficients",
                                        "severity": "high",
                                        "lane": "right",
                                        "description": f"Extreme polynomial coefficients: x={x_eval:.1f}px at y={y} (expected -{image_width} to {image_width*2})",
                                        "x_value": float(x_eval),
                                        "y_position": int(y)
                                    })
                                    break  # Only report once per frame
            
            # 2. DETECT PERCEPTION INSTABILITY (from stale_reason)
            # This catches cases where perception changed (lane polygon moved, width changed)
            # but didn't trigger extreme_coefficients or invalid_width
            # This is the issue type for frame 77 (lane polygon moved, causing control error)
            if has_perception and "perception/stale_reason" in f:
                stale_reasons = f["perception/stale_reason"][:num_frames]
                if len(stale_reasons) > 0:
                    # Decode bytes if needed
                    stale_reasons_list = [s.decode('utf-8') if isinstance(s, bytes) else s for s in stale_reasons]
                    left_lane_series = (
                        np.array(f["perception/left_lane_line_x"][:num_frames], dtype=float)
                        if "perception/left_lane_line_x" in f
                        else None
                    )
                    right_lane_series = (
                        np.array(f["perception/right_lane_line_x"][:num_frames], dtype=float)
                        if "perception/right_lane_line_x" in f
                        else None
                    )
                    num_lanes_series = (
                        np.array(f["perception/num_lanes_detected"][:num_frames], dtype=float)
                        if "perception/num_lanes_detected" in f
                        else None
                    )
                    perception_ts = (
                        np.array(f["perception/timestamps"][:num_frames], dtype=float)
                        if "perception/timestamps" in f
                        else None
                    )
                    fit_points_right = (
                        f["perception/fit_points_right"][:num_frames]
                        if "perception/fit_points_right" in f
                        else None
                    )
                    fit_points_left = (
                        f["perception/fit_points_left"][:num_frames]
                        if "perception/fit_points_left" in f
                        else None
                    )
                    detection_method_series = (
                        f["perception/detection_method"][:num_frames]
                        if "perception/detection_method" in f
                        else None
                    )
                    actual_left_series = (
                        np.array(f["perception/actual_detected_left_lane_x"][:num_frames], dtype=float)
                        if "perception/actual_detected_left_lane_x" in f
                        else None
                    )
                    actual_right_series = (
                        np.array(f["perception/actual_detected_right_lane_x"][:num_frames], dtype=float)
                        if "perception/actual_detected_right_lane_x" in f
                        else None
                    )
                    instability_width_series = (
                        np.array(f["perception/instability_width_change"][:num_frames], dtype=float)
                        if "perception/instability_width_change" in f
                        else None
                    )
                    instability_center_series = (
                        np.array(f["perception/instability_center_shift"][:num_frames], dtype=float)
                        if "perception/instability_center_shift" in f
                        else None
                    )
                    heading_delta_deg = (
                        np.array(f["vehicle/heading_delta_deg"][:num_frames], dtype=float)
                        if "vehicle/heading_delta_deg" in f
                        else None
                    )
                    road_lateral_offset = (
                        np.array(f["vehicle/road_frame_lateral_offset"][:num_frames], dtype=float)
                        if "vehicle/road_frame_lateral_offset" in f
                        else None
                    )
                    steering_cmd = (
                        np.array(f["control/steering"][:num_frames], dtype=float)
                        if "control/steering" in f
                        else None
                    )
                    control_curvature = (
                        np.array(f["control/path_curvature_input"][:num_frames], dtype=float)
                        if "control/path_curvature_input" in f
                        else None
                    )

                    # Group contiguous instability frames into one event so we don't
                    # flood the issues list with one entry per frame.
                    min_event_len = 1
                    current = 0
                    event_start = None
                    reason_counts: Dict[str, int] = {}
                    instability_windows: List[Dict[str, object]] = []
                    for frame_idx, reason in enumerate(stale_reasons_list):
                        is_instability = bool(reason and 'instability' in str(reason).lower())
                        if is_instability:
                            if current == 0:
                                event_start = frame_idx
                                reason_counts = {}
                            current += 1
                            reason_key = str(reason).strip()
                            reason_counts[reason_key] = reason_counts.get(reason_key, 0) + 1
                        else:
                            if current >= min_event_len and event_start is not None:
                                dominant_reason = max(reason_counts, key=reason_counts.get) if reason_counts else "instability"
                                severity = "high" if current >= 10 else "medium"
                                end_idx = int(frame_idx - 1)
                                window = {"start": int(event_start), "end": end_idx, "duration": int(current)}
                                instability_windows.append(window)
                                issues.append({
                                    "frame": int(event_start),
                                    "type": "perception_instability",
                                    "severity": severity,
                                    "description": (
                                        f"Perception instability period: {current} frames "
                                        f"(dominant reason: {dominant_reason})."
                                    ),
                                    "duration": int(current),
                                    "end_frame": end_idx,
                                    "dominant_stale_reason": dominant_reason,
                                    "stale_reasons": reason_counts,
                                })
                            current = 0
                            event_start = None
                            reason_counts = {}
                    if current >= min_event_len and event_start is not None:
                        dominant_reason = max(reason_counts, key=reason_counts.get) if reason_counts else "instability"
                        severity = "high" if current >= 10 else "medium"
                        end_idx = int(len(stale_reasons_list) - 1)
                        window = {"start": int(event_start), "end": end_idx, "duration": int(current)}
                        instability_windows.append(window)
                        issues.append({
                            "frame": int(event_start),
                            "type": "perception_instability",
                            "severity": severity,
                            "description": (
                                f"Perception instability period: {current} frames "
                                f"(dominant reason: {dominant_reason})."
                            ),
                            "duration": int(current),
                            "end_frame": end_idx,
                            "dominant_stale_reason": dominant_reason,
                            "stale_reasons": reason_counts,
                        })

                    def _parse_points(raw) -> list:
                        try:
                            s = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray, np.bytes_)) else str(raw)
                            return json.loads(s)
                        except Exception:
                            return []

                    instability_diagnostics = []
                    for w in instability_windows[:4]:
                        s = int(w["start"])
                        e = int(w["end"])
                        diag = {"start": s, "end": e, "duration": int(w["duration"])}

                        if left_lane_series is not None and right_lane_series is not None:
                            sl = left_lane_series[s:e + 1]
                            sr = right_lane_series[s:e + 1]
                            sw = sr - sl
                            if sl.size > 0:
                                diag["left_x_start"] = safe_float(sl[0], None)
                                diag["left_x_end"] = safe_float(sl[-1], None)
                                diag["left_dx_peak"] = safe_float(np.max(np.abs(np.diff(sl))) if sl.size > 1 else 0.0)
                                diag["right_x_start"] = safe_float(sr[0], None)
                                diag["right_x_end"] = safe_float(sr[-1], None)
                                diag["right_dx_peak"] = safe_float(np.max(np.abs(np.diff(sr))) if sr.size > 1 else 0.0)
                                diag["lane_width_start"] = safe_float(sw[0], None)
                                diag["lane_width_end"] = safe_float(sw[-1], None)
                                diag["lane_width_shift_abs"] = safe_float(abs(sw[-1] - sw[0]), None)
                                diag["lane_width_jitter_p95"] = safe_float(
                                    np.percentile(np.abs(np.diff(sw)), 95) if sw.size > 1 else 0.0
                                )

                        if num_lanes_series is not None:
                            sn = num_lanes_series[s:e + 1]
                            if sn.size > 0:
                                diag["num_lanes_min"] = safe_float(np.min(sn), None)
                                diag["num_lanes_max"] = safe_float(np.max(sn), None)
                                diag["num_lanes_lt2_frames"] = int(np.sum(sn < 2))

                        if perception_ts is not None:
                            st = perception_ts[s:e + 1]
                            if st.size > 1:
                                dts = np.diff(st)
                                diag["timestamp_repeat_frames"] = int(np.sum(np.isclose(dts, 0.0, atol=1e-9)))
                                diag["timestamp_dt_p95_ms"] = safe_float(np.percentile(dts * 1000.0, 95), None)

                        if fit_points_right is not None:
                            edge_margin = 12
                            image_width = int(f["camera/image_width"][0]) if "camera/image_width" in f else 640
                            edge_hits = 0
                            right_max_x = []
                            left_min_x = []
                            for i in range(s, e + 1):
                                pts = _parse_points(fit_points_right[i])
                                xs = [p[0] for p in pts if isinstance(p, (list, tuple)) and len(p) >= 2]
                                if xs and max(xs) > (image_width - edge_margin):
                                    edge_hits += 1
                                if xs:
                                    right_max_x.append(float(max(xs)))
                                if fit_points_left is not None:
                                    left_pts = _parse_points(fit_points_left[i])
                                    left_xs = [p[0] for p in left_pts if isinstance(p, (list, tuple)) and len(p) >= 2]
                                    if left_xs:
                                        left_min_x.append(float(min(left_xs)))
                            diag["right_edge_contact_frames"] = int(edge_hits)
                            diag["right_edge_contact_rate_pct"] = safe_float(
                                (edge_hits / max(1, (e - s + 1))) * 100.0, None
                            )
                            if right_max_x:
                                diag["right_fit_max_x_shift_px"] = safe_float(
                                    max(right_max_x) - min(right_max_x), None
                                )
                            if left_min_x:
                                diag["left_fit_min_x_shift_px"] = safe_float(
                                    max(left_min_x) - min(left_min_x), None
                                )

                        if detection_method_series is not None:
                            methods = []
                            for i in range(s, e + 1):
                                m = detection_method_series[i]
                                methods.append(
                                    m.decode("utf-8") if isinstance(m, (bytes, bytearray, np.bytes_)) else str(m)
                                )
                            counts: Dict[str, int] = {}
                            for m in methods:
                                key = m.strip().lower()
                                counts[key] = counts.get(key, 0) + 1
                            diag["detection_method_counts"] = counts

                        if actual_left_series is not None and actual_right_series is not None:
                            al = actual_left_series[s:e + 1]
                            ar = actual_right_series[s:e + 1]
                            if al.size > 1 and ar.size > 1:
                                diag["actual_left_dx_peak"] = safe_float(np.max(np.abs(np.diff(al))), None)
                                diag["actual_right_dx_peak"] = safe_float(np.max(np.abs(np.diff(ar))), None)
                                diag["actual_lane_width_shift_abs"] = safe_float(
                                    abs((ar[-1] - al[-1]) - (ar[0] - al[0])), None
                                )

                        if instability_width_series is not None:
                            iw = instability_width_series[s:e + 1]
                            if iw.size > 0:
                                diag["instability_width_change_max"] = safe_float(np.max(iw), None)
                                diag["instability_width_change_start"] = safe_float(iw[0], None)

                        if instability_center_series is not None:
                            ic = instability_center_series[s:e + 1]
                            if ic.size > 0:
                                diag["instability_center_shift_max"] = safe_float(np.max(ic), None)
                                diag["instability_center_shift_start"] = safe_float(ic[0], None)

                        if heading_delta_deg is not None:
                            hd = heading_delta_deg[s:e + 1]
                            if hd.size > 0:
                                diag["heading_delta_abs_p95_deg"] = safe_float(
                                    np.percentile(np.abs(hd), 95), None
                                )
                                diag["heading_delta_peak_deg"] = safe_float(np.max(np.abs(hd)), None)

                        if road_lateral_offset is not None:
                            ro = road_lateral_offset[s:e + 1]
                            if ro.size > 0:
                                diag["road_lateral_offset_shift_abs"] = safe_float(abs(ro[-1] - ro[0]), None)

                        if steering_cmd is not None:
                            st = steering_cmd[s:e + 1]
                            if st.size > 0:
                                diag["steering_abs_p95"] = safe_float(np.percentile(np.abs(st), 95), None)

                        if control_curvature is not None:
                            cc = control_curvature[s:e + 1]
                            if cc.size > 0:
                                diag["path_curvature_abs_p95"] = safe_float(np.percentile(np.abs(cc), 95), None)

                        instability_diagnostics.append(diag)

                    # region agent log
                    _agent_debug_log(
                        "H1",
                        "issue_detector.py:perception_instability:windows",
                        "Instability windows diagnostics",
                        {
                            "recording": str(recording_path),
                            "window_count": int(len(instability_windows)),
                            "windows": instability_diagnostics,
                        },
                    )
                    # endregion

            # 2.6 DETECT RIGHT-LANE LOW VISIBILITY (lane exits FOV)
            if has_perception and "perception/fit_points_right" in f:
                right_raw = f["perception/fit_points_right"][:num_frames]
                num_lanes = (
                    np.array(f["perception/num_lanes_detected"][:num_frames])
                    if "perception/num_lanes_detected" in f else None
                )
                image_width = int(f["camera/image_width"][0]) if "camera/image_width" in f else 640
                edge_margin = 12
                min_points = 6

                def parse_points(raw) -> list:
                    try:
                        s = raw.decode('utf-8') if isinstance(raw, (bytes, bytearray, np.bytes_)) else str(raw)
                        return json.loads(s)
                    except Exception:
                        return []

                low_flags = []
                edge_flags = []
                for idx in range(len(right_raw)):
                    pts = parse_points(right_raw[idx])
                    xs = [p[0] for p in pts if isinstance(p, (list, tuple)) and len(p) >= 2]
                    low = False
                    edge_contact = False
                    if num_lanes is not None and num_lanes[idx] < 2:
                        low = True
                    if len(xs) < min_points:
                        low = True
                    elif xs and max(xs) > (image_width - edge_margin):
                        edge_contact = True
                    low_flags.append(low)
                    edge_flags.append(edge_contact)

                min_event_len = 3
                current = 0
                event_start = None
                for idx, flag in enumerate(low_flags):
                    if flag:
                        if current == 0:
                            event_start = idx
                        current += 1
                    else:
                        if current >= min_event_len and event_start is not None:
                            severity = "high" if current >= 10 else "medium"
                            issues.append({
                                "frame": int(event_start),
                                "type": "right_lane_low_visibility",
                                "severity": severity,
                                "description": f"Right lane low visibility for {current} frames (likely exiting FOV on right turn).",
                                "duration": int(current),
                                "end_frame": int(idx - 1),
                            })
                        current = 0
                        event_start = None
                if current >= min_event_len and event_start is not None:
                    severity = "high" if current >= 10 else "medium"
                    issues.append({
                        "frame": int(event_start),
                        "type": "right_lane_low_visibility",
                        "severity": severity,
                        "description": f"Right lane low visibility for {current} frames (likely exiting FOV on right turn).",
                        "duration": int(current),
                        "end_frame": int(len(low_flags) - 1),
                    })

                # Track right-lane edge contact separately from true low-visibility.
                edge_current = 0
                edge_start = None
                for idx, flag in enumerate(edge_flags):
                    if flag:
                        if edge_current == 0:
                            edge_start = idx
                        edge_current += 1
                    else:
                        if edge_current >= min_event_len and edge_start is not None:
                            issues.append({
                                "frame": int(edge_start),
                                "type": "right_lane_edge_contact",
                                "severity": "low",
                                "description": f"Right lane touches image edge for {edge_current} frames (FOV boundary contact).",
                                "duration": int(edge_current),
                                "end_frame": int(idx - 1),
                            })
                        edge_current = 0
                        edge_start = None
                if edge_current >= min_event_len and edge_start is not None:
                    issues.append({
                        "frame": int(edge_start),
                        "type": "right_lane_edge_contact",
                        "severity": "low",
                        "description": f"Right lane touches image edge for {edge_current} frames (FOV boundary contact).",
                        "duration": int(edge_current),
                        "end_frame": int(len(edge_flags) - 1),
                    })
            
            # 2.5 DETECT LANE-LINE JITTER (large frame-to-frame shifts)
            if has_perception and "perception/left_lane_line_x" in f and "perception/right_lane_line_x" in f:
                left = np.array(f["perception/left_lane_line_x"][:num_frames])
                right = np.array(f["perception/right_lane_line_x"][:num_frames])
                if left.size > 1 and right.size > 1:
                    jitter = np.maximum(np.abs(np.diff(left)), np.abs(np.diff(right)))
                    jitter_threshold = 0.8  # meters per frame
                    min_event_len = 3
                    current = 0
                    event_start = None
                    max_jitter = 0.0
                    for idx, value in enumerate(jitter):
                        if value > jitter_threshold:
                            if current == 0:
                                event_start = idx + 1  # jitter is between idx and idx+1
                                max_jitter = value
                            else:
                                max_jitter = max(max_jitter, value)
                            current += 1
                        else:
                            if current >= min_event_len and event_start is not None:
                                severity = "high" if max_jitter > 1.5 or current >= 10 else "medium"
                                issues.append({
                                    "frame": int(event_start),
                                    "type": "perception_lane_jitter",
                                    "severity": severity,
                                    "description": (
                                        f"Lane-line jitter detected for {current} frames "
                                        f"(max_dX={max_jitter:.2f}m)."
                                    ),
                                    "duration": int(current),
                                    "max_jitter": safe_float(max_jitter)
                                })
                            current = 0
                            event_start = None
                            max_jitter = 0.0
                    if current >= min_event_len and event_start is not None:
                        severity = "high" if max_jitter > 1.5 or current >= 10 else "medium"
                        issues.append({
                            "frame": int(event_start),
                            "type": "perception_lane_jitter",
                            "severity": severity,
                            "description": (
                                f"Lane-line jitter detected for {current} frames "
                                f"(max_dX={max_jitter:.2f}m)."
                            ),
                            "duration": int(current),
                            "max_jitter": safe_float(max_jitter)
                        })
            
            # 3. DETECT HIGH LATERAL ERROR — in the SCORED frame (at the car when the recording carries it).
            # Before 2026-11-03 this read control/lateral_error (ref_x at the lookahead): 2–5× the true error on
            # gentle curves, under-reported on tight ones, so it flagged frames the scorer did not and vice versa.
            if has_control:
                lateral_error = scored_lat if scored_lat is not None else np.array(f["control/lateral_error"][:num_frames])
                lateral_error_abs = np.abs(lateral_error)
                ool_mask_scored = scored.get("out_of_lane_mask")
                
                high_error_threshold = 0.5  # meters
                for frame_idx in range(len(lateral_error_abs)):
                    if lateral_error_abs[frame_idx] > high_error_threshold:
                        # Only report if it's a peak (not just part of a continuous high error)
                        is_peak = True
                        if frame_idx > 0 and lateral_error_abs[frame_idx - 1] > high_error_threshold * 0.8:
                            is_peak = False
                        if frame_idx < len(lateral_error_abs) - 1 and lateral_error_abs[frame_idx + 1] > high_error_threshold * 0.8:
                            is_peak = False
                        
                        if is_peak:
                            # Check if this is actually a perception issue (high error but car might be in lane)
                            # If we have ground truth, verify if car is actually out of lane
                            is_actual_out_of_lane = False
                            if ool_mask_scored is not None and frame_idx < len(ool_mask_scored):
                                # The scorer's GT out-of-lane test (OUT_OF_LANE_GT_FRAME) — at_car when recorded.
                                is_actual_out_of_lane = bool(ool_mask_scored[frame_idx])
                            
                            # Only report if it's a significant error (>0.8m) OR if car is actually out of lane
                            # This filters out false positives from perception errors
                            if lateral_error_abs[frame_idx] > 0.8 or is_actual_out_of_lane:
                                issues.append({
                                    "frame": int(frame_idx),
                                    "type": "high_lateral_error",
                                    "severity": "medium" if lateral_error_abs[frame_idx] < 1.0 else "high",
                                    "description": f"High lateral error: {lateral_error_abs[frame_idx]:.3f}m ({scored_frame_label}{' - car out of lane' if is_actual_out_of_lane else ' - car inside the lane'})",
                                    "lateral_error_frame": scored.get("lateral_error_frame"),
                                    "error_value": float(lateral_error_abs[frame_idx])
                                })

            # 3.5 DETECT MILD-CURVE UNDER-ACTIVATION (reference-geometry issue)
            if (
                "control/lateral_error" in f
                and "trajectory/reference_point_curvature" in f
                and "vehicle/road_frame_lane_center_offset" in f
                and "control/pp_lookahead_distance" in f
                and "control/curve_intent_state" in f
                and "control/curve_local_state" in f
            ):
                lat_err = np.abs(np.array(f["control/lateral_error"][:num_frames], dtype=np.float64))
                ref_curv = np.abs(np.array(f["trajectory/reference_point_curvature"][:num_frames], dtype=np.float64))
                lane_offset = np.abs(np.array(f["vehicle/road_frame_lane_center_offset"][:num_frames], dtype=np.float64))
                pp_lookahead = np.array(f["control/pp_lookahead_distance"][:num_frames], dtype=np.float64)
                ref_lookahead = (
                    np.array(f["control/reference_lookahead_target"][:num_frames], dtype=np.float64)
                    if "control/reference_lookahead_target" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                curve_intent_state = [
                    s.decode("utf-8", errors="ignore").strip().upper() if isinstance(s, (bytes, bytearray, np.bytes_)) else str(s).strip().upper()
                    for s in f["control/curve_intent_state"][:num_frames]
                ]
                curve_local_state = [
                    s.decode("utf-8", errors="ignore").strip().upper() if isinstance(s, (bytes, bytearray, np.bytes_)) else str(s).strip().upper()
                    for s in f["control/curve_local_state"][:num_frames]
                ]
                sync_fallback = (
                    np.array(f["control/sync_packet_fallback_active"][:num_frames], dtype=np.float64)
                    if "control/sync_packet_fallback_active" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                perception_conf = (
                    np.array(f["perception/confidence"][:num_frames], dtype=np.float64)
                    if "perception/confidence" in f
                    else np.full(num_frames, 1.0, dtype=np.float64)
                )
                num_lanes = (
                    np.array(f["perception/num_lanes_detected"][:num_frames], dtype=np.float64)
                    if "perception/num_lanes_detected" in f
                    else np.full(num_frames, 2.0, dtype=np.float64)
                )

                mild_curve = (ref_curv >= 0.0015) & (ref_curv <= 0.0035)
                high_error = lat_err >= 0.5
                small_lane_offset = lane_offset <= 0.12
                recognizer_inactive = np.array(
                    [
                        (curve_intent_state[i] not in {"ENTRY", "COMMIT"})
                        and (curve_local_state[i] not in {"ENTRY", "COMMIT"})
                        for i in range(num_frames)
                    ],
                    dtype=bool,
                )
                long_lookahead = (pp_lookahead >= 8.0) | (ref_lookahead >= 12.0)
                good_perception = (perception_conf >= 0.5) & (num_lanes >= 2.0)
                clean_transport = sync_fallback <= 0.5
                underactivated = (
                    high_error
                    & mild_curve
                    & recognizer_inactive
                    & long_lookahead
                    & small_lane_offset
                    & good_perception
                    & clean_transport
                )

                min_event_len = 5
                event_start = None
                run_len = 0
                for frame_idx, active in enumerate(underactivated):
                    if active:
                        if run_len == 0:
                            event_start = frame_idx
                        run_len += 1
                    else:
                        if run_len >= min_event_len and event_start is not None:
                            event_end = frame_idx - 1
                            idx = slice(event_start, frame_idx)
                            issues.append({
                                "issue_id": "highway_mild_curve_underactivation",
                                "frame": int(event_start),
                                "end_frame": int(event_end),
                                "type": "highway_mild_curve_underactivation",
                                "severity": "high" if run_len >= 10 else "medium",
                                "description": (
                                    f"Mild curve under-activation for {run_len} frames: "
                                    f"curve present (|κ| p50={_finite_percentile(ref_curv[idx], 50):.4f}), "
                                    f"recognizer stayed STRAIGHT, lookahead stayed long "
                                    f"(PP p50={_finite_percentile(pp_lookahead[idx], 50):.2f}m, "
                                    f"ref p50={_finite_percentile(ref_lookahead[idx], 50, default=np.nan):.2f}m), "
                                    f"lane offset stayed small (p95={_finite_percentile(lane_offset[idx], 95):.3f}m)."
                                ),
                                "duration": int(run_len),
                                "deep_link_target": "summary-section-highway-mild-curve",
                                "focus_id": "diag-focus-highway-mild-curve",
                                "curve_intent_state_mode": "STRAIGHT",
                                "curve_local_state_mode": "STRAIGHT",
                                "reference_point_curvature_p50": _finite_percentile(ref_curv[idx], 50),
                                "pp_lookahead_distance_p50_m": _finite_percentile(pp_lookahead[idx], 50),
                                "reference_lookahead_target_p50_m": _finite_percentile(ref_lookahead[idx], 50, default=np.nan),
                                "lane_center_offset_abs_p95_m": _finite_percentile(lane_offset[idx], 95),
                            })
                        event_start = None
                        run_len = 0
                if run_len >= min_event_len and event_start is not None:
                    event_end = int(num_frames - 1)
                    idx = slice(event_start, num_frames)
                    issues.append({
                        "issue_id": "highway_mild_curve_underactivation",
                        "frame": int(event_start),
                        "end_frame": event_end,
                        "type": "highway_mild_curve_underactivation",
                        "severity": "high" if run_len >= 10 else "medium",
                        "description": (
                            f"Mild curve under-activation for {run_len} frames: "
                            f"curve present (|κ| p50={_finite_percentile(ref_curv[idx], 50):.4f}), "
                            f"recognizer stayed STRAIGHT, lookahead stayed long "
                            f"(PP p50={_finite_percentile(pp_lookahead[idx], 50):.2f}m, "
                            f"ref p50={_finite_percentile(ref_lookahead[idx], 50, default=np.nan):.2f}m), "
                            f"lane offset stayed small (p95={_finite_percentile(lane_offset[idx], 95):.3f}m)."
                        ),
                        "duration": int(run_len),
                        "deep_link_target": "summary-section-highway-mild-curve",
                        "focus_id": "diag-focus-highway-mild-curve",
                        "curve_intent_state_mode": "STRAIGHT",
                        "curve_local_state_mode": "STRAIGHT",
                        "reference_point_curvature_p50": _finite_percentile(ref_curv[idx], 50),
                        "pp_lookahead_distance_p50_m": _finite_percentile(pp_lookahead[idx], 50),
                        "reference_lookahead_target_p50_m": _finite_percentile(ref_lookahead[idx], 50, default=np.nan),
                        "lane_center_offset_abs_p95_m": _finite_percentile(lane_offset[idx], 95),
                    })

                preactivation_weight = (
                    np.array(
                        f["control/curve_preactivation_authority_weight"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/curve_preactivation_authority_weight" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                preactivation_active = (
                    np.array(
                        f["control/curve_preactivation_authority_active"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/curve_preactivation_authority_active" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                preactivation_blocker = (
                    np.array(
                        [
                            s.decode("utf-8", errors="ignore") if isinstance(s, (bytes, np.bytes_)) else str(s)
                            for s in f["control/curve_preactivation_blocker_mode"][:num_frames]
                        ],
                        dtype=object,
                    )
                    if "control/curve_preactivation_blocker_mode" in f
                    else np.array([""] * num_frames, dtype=object)
                )
                preactivation_preview_weight = (
                    np.array(
                        f["control/curve_preactivation_preview_weight"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/curve_preactivation_preview_weight" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                preactivation_speed_weight = (
                    np.array(
                        f["control/curve_preactivation_speed_weight"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/curve_preactivation_speed_weight" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                preactivation_curvature_weight = (
                    np.array(
                        f["control/curve_preactivation_curvature_weight"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/curve_preactivation_curvature_weight" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                preactivation_distance_weight = (
                    np.array(
                        f["control/curve_preactivation_distance_weight"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/curve_preactivation_distance_weight" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                preactivation_lookahead_target = (
                    np.array(
                        f["control/curve_preactivation_lookahead_target"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/curve_preactivation_lookahead_target" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                preactivation_speed_cap_target = (
                    np.array(
                        f["control/curve_preactivation_speed_cap_target"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/curve_preactivation_speed_cap_target" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                preactivation_missing = (
                    high_error
                    & mild_curve
                    & small_lane_offset
                    & good_perception
                    & clean_transport
                    & (preactivation_weight >= 0.35)
                    & (preactivation_active <= 0.5)
                    & np.array(
                        [
                            (curve_local_state[i] not in {"ENTRY", "COMMIT"})
                            or (str(preactivation_blocker[i]).strip().lower() == "local_not_ready")
                            for i in range(num_frames)
                        ],
                        dtype=bool,
                    )
                )

                event_start = None
                run_len = 0
                for frame_idx, active in enumerate(preactivation_missing):
                    if active:
                        if run_len == 0:
                            event_start = frame_idx
                        run_len += 1
                    else:
                        if run_len >= min_event_len and event_start is not None:
                            event_end = frame_idx - 1
                            idx = slice(event_start, frame_idx)
                            issues.append({
                                "issue_id": "highway_preactivation_curve_authority_missing",
                                "frame": int(event_start),
                                "end_frame": int(event_end),
                                "type": "highway_preactivation_curve_authority_missing",
                                "severity": "high" if run_len >= 10 else "medium",
                                "description": (
                                    f"High-speed mild curve needed earlier authority for {run_len} frames: "
                                    f"weight p50={_finite_percentile(preactivation_weight[idx], 50):.3f}, "
                                    f"blocker={_mode_value(preactivation_blocker[idx])}, "
                                    f"preview/speed/curvature/distance p50="
                                    f"{_finite_percentile(preactivation_preview_weight[idx], 50):.3f}/"
                                    f"{_finite_percentile(preactivation_speed_weight[idx], 50):.3f}/"
                                    f"{_finite_percentile(preactivation_curvature_weight[idx], 50):.3f}/"
                                    f"{_finite_percentile(preactivation_distance_weight[idx], 50):.3f}, "
                                    f"lookahead target p50={_finite_percentile(preactivation_lookahead_target[idx], 50, default=np.nan):.2f}m, "
                                    f"speed-cap target p50={_finite_percentile(preactivation_speed_cap_target[idx], 50, default=np.nan):.2f}m/s."
                                ),
                                "duration": int(run_len),
                                "deep_link_target": "summary-section-highway-mild-curve",
                                "focus_id": "diag-focus-highway-mild-curve",
                                "curve_preactivation_blocker_mode": _mode_value(preactivation_blocker[idx]),
                            })
                        event_start = None
                        run_len = 0
                if run_len >= min_event_len and event_start is not None:
                    event_end = int(num_frames - 1)
                    idx = slice(event_start, num_frames)
                    issues.append({
                        "issue_id": "highway_preactivation_curve_authority_missing",
                        "frame": int(event_start),
                        "end_frame": int(event_end),
                        "type": "highway_preactivation_curve_authority_missing",
                        "severity": "high" if run_len >= 10 else "medium",
                        "description": (
                            f"High-speed mild curve needed earlier authority for {run_len} frames: "
                            f"weight p50={_finite_percentile(preactivation_weight[idx], 50):.3f}, "
                            f"blocker={_mode_value(preactivation_blocker[idx])}, "
                            f"preview/speed/curvature/distance p50="
                            f"{_finite_percentile(preactivation_preview_weight[idx], 50):.3f}/"
                            f"{_finite_percentile(preactivation_speed_weight[idx], 50):.3f}/"
                            f"{_finite_percentile(preactivation_curvature_weight[idx], 50):.3f}/"
                            f"{_finite_percentile(preactivation_distance_weight[idx], 50):.3f}, "
                            f"lookahead target p50={_finite_percentile(preactivation_lookahead_target[idx], 50, default=np.nan):.2f}m, "
                            f"speed-cap target p50={_finite_percentile(preactivation_speed_cap_target[idx], 50, default=np.nan):.2f}m/s."
                        ),
                        "duration": int(run_len),
                        "deep_link_target": "summary-section-highway-mild-curve",
                        "focus_id": "diag-focus-highway-mild-curve",
                        "curve_preactivation_blocker_mode": _mode_value(preactivation_blocker[idx]),
                    })

                local_curve_reference_active = (
                    np.array(
                        f["control/local_curve_reference_active"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/local_curve_reference_active" in f
                    else np.ones(num_frames, dtype=np.float64)
                )
                local_curve_reference_shadow_only = (
                    np.array(
                        f["control/local_curve_reference_shadow_only"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/local_curve_reference_shadow_only" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                local_curve_reference_raw_delta = (
                    np.array(
                        f["control/local_curve_reference_raw_delta_m"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/local_curve_reference_raw_delta_m" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                local_curve_reference_capped_delta = (
                    np.array(
                        f["control/local_curve_reference_capped_delta_m"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/local_curve_reference_capped_delta_m" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                local_curve_reference_cap_ratio = np.divide(
                    local_curve_reference_capped_delta,
                    local_curve_reference_raw_delta,
                    out=np.full(num_frames, np.nan, dtype=np.float64),
                    where=np.abs(local_curve_reference_raw_delta) > 1e-6,
                )
                local_curve_reference_shadow_promotion_reason = (
                    np.array(
                        [
                            s.decode("utf-8", errors="ignore") if isinstance(s, (bytes, np.bytes_)) else str(s)
                            for s in f["control/local_curve_reference_shadow_promotion_reason"][:num_frames]
                        ],
                        dtype=object,
                    )
                    if "control/local_curve_reference_shadow_promotion_reason" in f
                    else np.array([""] * num_frames, dtype=object)
                )
                local_curve_reference_guarded_bounded_active = (
                    np.array(
                        f["control/local_curve_reference_guarded_bounded_active"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/local_curve_reference_guarded_bounded_active" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                local_curve_reference_guarded_bounded_reason = (
                    np.array(
                        [
                            s.decode("utf-8", errors="ignore") if isinstance(s, (bytes, np.bytes_)) else str(s)
                            for s in f["control/local_curve_reference_guarded_bounded_reason"][:num_frames]
                        ],
                        dtype=object,
                    )
                    if "control/local_curve_reference_guarded_bounded_reason" in f
                    else np.array([""] * num_frames, dtype=object)
                )
                local_curve_reference_blend_weight = (
                    np.array(
                        f["control/local_curve_reference_blend_weight"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/local_curve_reference_blend_weight" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                radar_candidate_present = (
                    np.array(
                        f["vehicle/radar_fwd_candidate_present"][:num_frames],
                        dtype=np.float64,
                    )
                    if "vehicle/radar_fwd_candidate_present" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                radar_reject_reason = (
                    np.array(
                        [
                            s.decode("utf-8", errors="ignore") if isinstance(s, (bytes, np.bytes_)) else str(s)
                            for s in f["vehicle/radar_fwd_reject_reason"][:num_frames]
                        ],
                        dtype=object,
                    )
                    if "vehicle/radar_fwd_reject_reason" in f
                    else np.array([""] * num_frames, dtype=object)
                )
                reference_point_x = (
                    np.array(
                        f["trajectory/reference_point_x"][:num_frames],
                        dtype=np.float64,
                    )
                    if "trajectory/reference_point_x" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                reference_distractor_guard_active = (
                    np.array(
                        f["control/reference_distractor_guard_active"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/reference_distractor_guard_active" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                reference_distractor_guard_center_error_m = (
                    np.array(
                        f["control/reference_distractor_guard_center_error_m"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/reference_distractor_guard_center_error_m" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                reference_distractor_guard_expected_center_x_m = (
                    np.array(
                        f["control/reference_distractor_guard_expected_center_x_m"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/reference_distractor_guard_expected_center_x_m" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                reference_distractor_guard_trigger_weight = (
                    np.array(
                        f["control/reference_distractor_guard_trigger_weight"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/reference_distractor_guard_trigger_weight" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                gt_center_at_car = (
                    np.array(
                        f["ground_truth/lane_center_x_at_car"][:num_frames],
                        dtype=np.float64,
                    )
                    if "ground_truth/lane_center_x_at_car" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                gt_selected_lane_index = (
                    np.array(
                        f["ground_truth/selected_lane_index"][:num_frames],
                        dtype=np.int32,
                    )
                    if "ground_truth/selected_lane_index" in f
                    else np.zeros(num_frames, dtype=np.int32)
                )
                gt_ego_lane_index = (
                    np.array(
                        f["ground_truth/ego_lane_index"][:num_frames],
                        dtype=np.int32,
                    )
                    if "ground_truth/ego_lane_index" in f
                    else np.zeros(num_frames, dtype=np.int32)
                )
                gt_lane_selection_source = (
                    np.array(
                        [
                            s.decode("utf-8", errors="ignore") if isinstance(s, (bytes, np.bytes_)) else str(s)
                            for s in f["ground_truth/lane_selection_source"][:num_frames]
                        ],
                        dtype=object,
                    )
                    if "ground_truth/lane_selection_source" in f
                    else np.array([""] * num_frames, dtype=object)
                )
                gt_lane_selection_matches_ego = (
                    np.array(
                        f["ground_truth/lane_selection_matches_ego"][:num_frames],
                        dtype=np.float64,
                    )
                    if "ground_truth/lane_selection_matches_ego" in f
                    else np.ones(num_frames, dtype=np.float64)
                )
                gt_selected_lane_cross_track_road_frame_at_car = (
                    np.array(
                        f["ground_truth/selected_lane_cross_track_road_frame_at_car"][:num_frames],
                        dtype=np.float64,
                    )
                    if "ground_truth/selected_lane_cross_track_road_frame_at_car" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                gt_ego_lane_cross_track_road_frame_at_car = (
                    np.array(
                        f["ground_truth/ego_lane_cross_track_road_frame_at_car"][:num_frames],
                        dtype=np.float64,
                    )
                    if "ground_truth/ego_lane_cross_track_road_frame_at_car" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                active_curve_preserve_weight = (
                    np.array(
                        f["control/mpc_kappa_active_curve_preserve_weight"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/mpc_kappa_active_curve_preserve_weight" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                active_mild_curve_authority_weight = (
                    np.array(
                        f["control/mpc_kappa_active_mild_curve_authority_weight"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/mpc_kappa_active_mild_curve_authority_weight" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                active_mild_curve_authority_ratio = (
                    np.array(
                        f["control/mpc_kappa_active_mild_curve_authority_ratio"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/mpc_kappa_active_mild_curve_authority_ratio" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                active_mild_curve_authority_reason = (
                    np.array(
                        [
                            s.decode("utf-8", errors="ignore") if isinstance(s, (bytes, np.bytes_)) else str(s)
                            for s in f["control/mpc_kappa_active_mild_curve_authority_reason"][:num_frames]
                        ],
                        dtype=object,
                    )
                    if "control/mpc_kappa_active_mild_curve_authority_reason" in f
                    else np.array([""] * num_frames, dtype=object)
                )
                curve_cap_speed = (
                    np.array(
                        f["control/speed_governor_curve_cap_speed"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/speed_governor_curve_cap_speed" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                curve_cap_reason = (
                    np.array(
                        [
                            s.decode("utf-8", errors="ignore") if isinstance(s, (bytes, np.bytes_)) else str(s)
                            for s in f["control/speed_governor_curve_cap_reason"][:num_frames]
                        ],
                        dtype=object,
                    )
                    if "control/speed_governor_curve_cap_reason" in f
                    else np.array([""] * num_frames, dtype=object)
                )
                speed_arr = (
                    np.array(f["vehicle/speed"][:num_frames], dtype=np.float64)
                    if "vehicle/speed" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                local_active = np.array(
                    [curve_local_state[i] in {"ENTRY", "COMMIT"} for i in range(num_frames)],
                    dtype=bool,
                )
                active_state_failure = (
                    high_error
                    & mild_curve
                    & local_active
                    & (local_curve_reference_active > 0.5)
                    & small_lane_offset
                    & good_perception
                    & clean_transport
                )
                active_shadow_insufficient = (
                    active_state_failure
                    & (local_curve_reference_shadow_only > 0.5)
                    & np.isfinite(local_curve_reference_raw_delta)
                    & (local_curve_reference_raw_delta >= 0.25)
                    & np.isfinite(local_curve_reference_cap_ratio)
                    & (local_curve_reference_cap_ratio <= 0.10)
                )
                wrong_target_distractor_reference_divergence = (
                    high_error
                    & (radar_candidate_present > 0.5)
                    & np.array(
                        [
                            radar_reject_reason[i] in {"wrong_lane", "opposite_direction"}
                            for i in range(num_frames)
                        ],
                        dtype=bool,
                    )
                    & good_perception
                    & clean_transport
                    & np.isfinite(local_curve_reference_raw_delta)
                    & (local_curve_reference_raw_delta >= 0.75)
                    & (
                        (
                            (local_curve_reference_active > 0.5)
                            & np.isfinite(local_curve_reference_blend_weight)
                            & (local_curve_reference_blend_weight <= 0.40)
                        )
                        | (~local_active)
                    )
                )
                wrong_target_straight_reference_drift = (
                    high_error
                    & small_lane_offset
                    & np.array(
                        [curve_local_state[i] in {"STRAIGHT", "REARM"} for i in range(num_frames)],
                        dtype=bool,
                    )
                    & (radar_candidate_present > 0.5)
                    & np.array(
                        [
                            radar_reject_reason[i] in {"wrong_lane", "opposite_direction"}
                            for i in range(num_frames)
                        ],
                        dtype=bool,
                    )
                    & good_perception
                    & clean_transport
                    & (reference_distractor_guard_active > 0.5)
                    & np.isfinite(reference_distractor_guard_center_error_m)
                    & (np.abs(ref_curv) <= 7.5e-4)
                    & (reference_distractor_guard_center_error_m >= 0.50)
                )
                ego_lane_contract_invalid = (
                    (radar_candidate_present > 0.5)
                    & np.array(
                        [
                            radar_reject_reason[i] in {"wrong_lane", "opposite_direction"}
                            for i in range(num_frames)
                        ],
                        dtype=bool,
                    )
                    & clean_transport
                    & (
                        (gt_selected_lane_index != gt_ego_lane_index)
                        | (gt_lane_selection_matches_ego <= 0.5)
                        | (
                            np.isfinite(gt_selected_lane_cross_track_road_frame_at_car)
                            & np.isfinite(gt_ego_lane_cross_track_road_frame_at_car)
                            & (
                                np.abs(
                                    gt_selected_lane_cross_track_road_frame_at_car
                                    - gt_ego_lane_cross_track_road_frame_at_car
                                )
                                >= 0.20
                            )
                        )
                    )
                )
                active_preserve_low = (
                    active_state_failure
                    & (~active_shadow_insufficient)
                    & np.isfinite(active_curve_preserve_weight)
                    & (active_curve_preserve_weight <= 0.25)
                )
                active_curve_cap_ineffective = (
                    active_state_failure
                    & (~active_shadow_insufficient)
                    & (
                        (~np.isfinite(curve_cap_speed))
                        | (~np.isfinite(speed_arr))
                        | (curve_cap_speed <= 0.0)
                        | (curve_cap_speed >= (speed_arr - 0.20))
                    )
                )
                active_state_issue = active_state_failure & (~active_shadow_insufficient) & (
                    active_preserve_low | active_curve_cap_ineffective
                )
                active_mild_curve_preserve_speed_gated = (
                    active_state_failure
                    & (~active_shadow_insufficient)
                    & np.isfinite(active_mild_curve_authority_weight)
                    & (active_mild_curve_authority_weight <= 0.05)
                    & np.array(
                        [
                            str(active_mild_curve_authority_reason[i] or "").strip().lower()
                            == "speed_below_on"
                            for i in range(num_frames)
                        ],
                        dtype=bool,
                    )
                )

                event_start = None
                run_len = 0
                for frame_idx, active in enumerate(active_shadow_insufficient):
                    if active:
                        if run_len == 0:
                            event_start = frame_idx
                        run_len += 1
                    else:
                        if run_len >= min_event_len and event_start is not None:
                            event_end = frame_idx - 1
                            idx = slice(event_start, frame_idx)
                            issues.append({
                                "issue_id": "local_curve_reference_shadow_insufficient",
                                "frame": int(event_start),
                                "end_frame": int(event_end),
                                "type": "local_curve_reference_shadow_insufficient",
                                "severity": "high" if run_len >= 10 else "medium",
                                "description": (
                                    f"Local curve reference stays shadow-only for {run_len} frames while planner/local-arc "
                                    f"delta is materially large: raw_delta p50={_finite_percentile(local_curve_reference_raw_delta[idx], 50):.3f}m, "
                                    f"applied_delta p50={_finite_percentile(local_curve_reference_capped_delta[idx], 50):.3f}m, "
                                    f"cap_ratio p50={_finite_percentile(local_curve_reference_cap_ratio[idx], 50):.3f}, "
                                    f"promotion={_mode_value(local_curve_reference_shadow_promotion_reason[idx])}."
                                ),
                                "duration": int(run_len),
                                "deep_link_target": "summary-section-highway-mild-curve",
                                "focus_id": "diag-focus-highway-mild-curve",
                                "root_cause": "shadow_only_local_arc",
                            })
                        event_start = None
                        run_len = 0
                if run_len >= min_event_len and event_start is not None:
                    event_end = int(num_frames - 1)
                    idx = slice(event_start, num_frames)
                    issues.append({
                        "issue_id": "local_curve_reference_shadow_insufficient",
                        "frame": int(event_start),
                        "end_frame": int(event_end),
                        "type": "local_curve_reference_shadow_insufficient",
                        "severity": "high" if run_len >= 10 else "medium",
                        "description": (
                            f"Local curve reference stays shadow-only for {run_len} frames while planner/local-arc "
                            f"delta is materially large: raw_delta p50={_finite_percentile(local_curve_reference_raw_delta[idx], 50):.3f}m, "
                            f"applied_delta p50={_finite_percentile(local_curve_reference_capped_delta[idx], 50):.3f}m, "
                            f"cap_ratio p50={_finite_percentile(local_curve_reference_cap_ratio[idx], 50):.3f}, "
                            f"promotion={_mode_value(local_curve_reference_shadow_promotion_reason[idx])}."
                        ),
                        "duration": int(run_len),
                        "deep_link_target": "summary-section-highway-mild-curve",
                        "focus_id": "diag-focus-highway-mild-curve",
                        "root_cause": "shadow_only_local_arc",
                    })

                event_start = None
                run_len = 0
                for frame_idx, active in enumerate(wrong_target_distractor_reference_divergence):
                    if active:
                        if run_len == 0:
                            event_start = frame_idx
                        run_len += 1
                    else:
                        if run_len >= min_event_len and event_start is not None:
                            event_end = frame_idx - 1
                            idx = slice(event_start, frame_idx)
                            issues.append({
                                "issue_id": "wrong_target_distractor_reference_divergence",
                                "frame": int(event_start),
                                "end_frame": int(event_end),
                                "type": "wrong_target_distractor_reference_divergence",
                                "severity": "high" if run_len >= 10 else "medium",
                                "description": (
                                    f"Rejected wrong-target distractor correlates with sustained planner/local-arc divergence "
                                    f"for {run_len} frames: reject={_mode_value(radar_reject_reason[idx])}, "
                                    f"raw_delta p50={_finite_percentile(local_curve_reference_raw_delta[idx], 50):.3f}m, "
                                    f"blend_wt p50={_finite_percentile(local_curve_reference_blend_weight[idx], 50):.3f}, "
                                    f"applied_delta p50={_finite_percentile(local_curve_reference_capped_delta[idx], 50):.3f}m, "
                                    f"guard_active_rate={float(np.mean(local_curve_reference_guarded_bounded_active[idx] > 0.5) * 100.0):.1f}%, "
                                    f"guard_reason={_mode_value(local_curve_reference_guarded_bounded_reason[idx])}."
                                ),
                                "duration": int(run_len),
                                "deep_link_target": "summary-section-highway-mild-curve",
                                "focus_id": "diag-focus-highway-mild-curve",
                                "root_cause": "wrong_target_distractor_reference_divergence",
                            })
                        event_start = None
                        run_len = 0
                if run_len >= min_event_len and event_start is not None:
                    event_end = int(num_frames - 1)
                    idx = slice(event_start, num_frames)
                    issues.append({
                        "issue_id": "wrong_target_distractor_reference_divergence",
                        "frame": int(event_start),
                        "end_frame": int(event_end),
                        "type": "wrong_target_distractor_reference_divergence",
                        "severity": "high" if run_len >= 10 else "medium",
                        "description": (
                            f"Rejected wrong-target distractor correlates with sustained planner/local-arc divergence "
                            f"for {run_len} frames: reject={_mode_value(radar_reject_reason[idx])}, "
                            f"raw_delta p50={_finite_percentile(local_curve_reference_raw_delta[idx], 50):.3f}m, "
                            f"blend_wt p50={_finite_percentile(local_curve_reference_blend_weight[idx], 50):.3f}, "
                            f"applied_delta p50={_finite_percentile(local_curve_reference_capped_delta[idx], 50):.3f}m, "
                            f"guard_active_rate={float(np.mean(local_curve_reference_guarded_bounded_active[idx] > 0.5) * 100.0):.1f}%, "
                            f"guard_reason={_mode_value(local_curve_reference_guarded_bounded_reason[idx])}."
                        ),
                        "duration": int(run_len),
                        "deep_link_target": "summary-section-highway-mild-curve",
                        "focus_id": "diag-focus-highway-mild-curve",
                        "root_cause": "wrong_target_distractor_reference_divergence",
                    })

                event_start = None
                run_len = 0
                for frame_idx, active in enumerate(wrong_target_straight_reference_drift):
                    if active:
                        if run_len == 0:
                            event_start = frame_idx
                        run_len += 1
                    else:
                        if run_len >= min_event_len and event_start is not None:
                            event_end = frame_idx - 1
                            idx = slice(event_start, frame_idx)
                            issues.append({
                                "issue_id": "wrong_target_straight_reference_drift",
                                "frame": int(event_start),
                                "end_frame": int(event_end),
                                "type": "wrong_target_straight_reference_drift",
                                "severity": "high" if run_len >= 10 else "medium",
                                "description": (
                                    f"Rejected wrong-target actor correlates with sustained straight-road lane_positions center error "
                                    f"for {run_len} frames: reject={_mode_value(radar_reject_reason[idx])}, "
                                    f"center_err p50={_finite_percentile(reference_distractor_guard_center_error_m[idx], 50):.3f}m, "
                                    f"expected_center p50={_finite_percentile(reference_distractor_guard_expected_center_x_m[idx], 50):.3f}m, "
                                    f"trigger_wt p50={_finite_percentile(reference_distractor_guard_trigger_weight[idx], 50):.3f}."
                                ),
                                "duration": int(run_len),
                                "deep_link_target": "summary-section-wrong-target-contract",
                                "focus_id": "summary-section-wrong-target-contract",
                                "root_cause": "wrong_target_straight_reference_drift",
                            })
                        event_start = None
                        run_len = 0
                if run_len >= min_event_len and event_start is not None:
                    event_end = int(num_frames - 1)
                    idx = slice(event_start, num_frames)
                    issues.append({
                        "issue_id": "wrong_target_straight_reference_drift",
                        "frame": int(event_start),
                        "end_frame": int(event_end),
                        "type": "wrong_target_straight_reference_drift",
                        "severity": "high" if run_len >= 10 else "medium",
                        "description": (
                            f"Rejected wrong-target actor correlates with sustained straight-road lane_positions center error "
                            f"for {run_len} frames: reject={_mode_value(radar_reject_reason[idx])}, "
                            f"center_err p50={_finite_percentile(reference_distractor_guard_center_error_m[idx], 50):.3f}m, "
                            f"expected_center p50={_finite_percentile(reference_distractor_guard_expected_center_x_m[idx], 50):.3f}m, "
                            f"trigger_wt p50={_finite_percentile(reference_distractor_guard_trigger_weight[idx], 50):.3f}."
                        ),
                        "duration": int(run_len),
                        "deep_link_target": "summary-section-wrong-target-contract",
                        "focus_id": "summary-section-wrong-target-contract",
                        "root_cause": "wrong_target_straight_reference_drift",
                    })

                event_start = None
                run_len = 0
                for frame_idx, active in enumerate(ego_lane_contract_invalid):
                    if active:
                        if run_len == 0:
                            event_start = frame_idx
                        run_len += 1
                    else:
                        if run_len >= min_event_len and event_start is not None:
                            event_end = frame_idx - 1
                            idx = slice(event_start, frame_idx)
                            issues.append({
                                "issue_id": "ego_lane_contract_invalid",
                                "frame": int(event_start),
                                "end_frame": int(event_end),
                                "type": "ego_lane_contract_invalid",
                                "severity": "high" if run_len >= 10 else "medium",
                                "description": (
                                    f"Selected-lane GT diverges from explicit ego-lane contract for {run_len} frames: "
                                    f"selected_lane={_mode_value(gt_selected_lane_index[idx])}, "
                                    f"ego_lane={_mode_value(gt_ego_lane_index[idx])}, "
                                    f"selection_source={_mode_value(gt_lane_selection_source[idx])}, "
                                    f"|selected-ego cross-track| p50="
                                    f"{_finite_percentile(np.abs(gt_selected_lane_cross_track_road_frame_at_car[idx] - gt_ego_lane_cross_track_road_frame_at_car[idx]), 50):.3f}m."
                                ),
                                "duration": int(run_len),
                                "deep_link_target": "summary-section-wrong-target-contract",
                                "focus_id": "summary-section-wrong-target-contract",
                                "root_cause": "ego_lane_contract_invalid",
                            })
                        event_start = None
                        run_len = 0
                if run_len >= min_event_len and event_start is not None:
                    event_end = int(num_frames - 1)
                    idx = slice(event_start, num_frames)
                    issues.append({
                        "issue_id": "ego_lane_contract_invalid",
                        "frame": int(event_start),
                        "end_frame": int(event_end),
                        "type": "ego_lane_contract_invalid",
                        "severity": "high" if run_len >= 10 else "medium",
                        "description": (
                            f"Selected-lane GT diverges from explicit ego-lane contract for {run_len} frames: "
                            f"selected_lane={_mode_value(gt_selected_lane_index[idx])}, "
                            f"ego_lane={_mode_value(gt_ego_lane_index[idx])}, "
                            f"selection_source={_mode_value(gt_lane_selection_source[idx])}, "
                            f"|selected-ego cross-track| p50="
                            f"{_finite_percentile(np.abs(gt_selected_lane_cross_track_road_frame_at_car[idx] - gt_ego_lane_cross_track_road_frame_at_car[idx]), 50):.3f}m."
                        ),
                        "duration": int(run_len),
                        "deep_link_target": "summary-section-wrong-target-contract",
                        "focus_id": "summary-section-wrong-target-contract",
                        "root_cause": "ego_lane_contract_invalid",
                    })

                event_start = None
                run_len = 0
                for frame_idx, active in enumerate(active_state_issue):
                    if active:
                        if run_len == 0:
                            event_start = frame_idx
                        run_len += 1
                    else:
                        if run_len >= min_event_len and event_start is not None:
                            event_end = frame_idx - 1
                            idx = slice(event_start, frame_idx)
                            cap_frames = int(np.sum(active_curve_cap_ineffective[idx]))
                            preserve_frames = int(np.sum(active_preserve_low[idx]))
                            if cap_frames >= preserve_frames and cap_frames > 0:
                                root_cause = "curve_cap_ineffective"
                            elif preserve_frames > 0:
                                root_cause = "active_preserve_underweighted"
                            else:
                                root_cause = "active_curve_authority_insufficient"
                            issues.append({
                                "issue_id": "high_speed_mild_curve_active_authority_insufficient",
                                "frame": int(event_start),
                                "end_frame": int(event_end),
                                "type": "high_speed_mild_curve_active_authority_insufficient",
                                "severity": "high" if run_len >= 10 else "medium",
                                "description": (
                                    f"High-speed mild curve is already locally active for {run_len} frames, "
                                    f"but active authority is still insufficient: root={root_cause}, "
                                    f"local_state={_mode_value(np.asarray(curve_local_state[idx], dtype=object))}, "
                                    f"curve_cap_reason={_mode_value(curve_cap_reason[idx])}, "
                                    f"preserve_wt p50={_finite_percentile(active_curve_preserve_weight[idx], 50):.3f}, "
                                    f"cap_speed p50={_finite_percentile(curve_cap_speed[idx], 50, default=np.nan):.2f}m/s, "
                                    f"speed p50={_finite_percentile(speed_arr[idx], 50, default=np.nan):.2f}m/s."
                                ),
                                "duration": int(run_len),
                                "deep_link_target": "summary-section-highway-mild-curve",
                                "focus_id": "diag-focus-highway-mild-curve",
                                "root_cause": root_cause,
                                "curve_local_state_mode": _mode_value(
                                    np.asarray(curve_local_state[idx], dtype=object)
                                ),
                                "speed_governor_curve_cap_reason_mode": _mode_value(curve_cap_reason[idx]),
                                "mpc_kappa_active_curve_preserve_weight_p50": _finite_percentile(
                                    active_curve_preserve_weight[idx], 50
                                ),
                                "speed_governor_curve_cap_speed_p50_mps": _finite_percentile(
                                    curve_cap_speed[idx], 50, default=np.nan
                                ),
                                "vehicle_speed_p50_mps": _finite_percentile(
                                    speed_arr[idx], 50, default=np.nan
                                ),
                            })
                        event_start = None
                        run_len = 0
                if run_len >= min_event_len and event_start is not None:
                    event_end = int(num_frames - 1)
                    idx = slice(event_start, num_frames)
                    cap_frames = int(np.sum(active_curve_cap_ineffective[idx]))
                    preserve_frames = int(np.sum(active_preserve_low[idx]))
                    if cap_frames >= preserve_frames and cap_frames > 0:
                        root_cause = "curve_cap_ineffective"
                    elif preserve_frames > 0:
                        root_cause = "active_preserve_underweighted"
                    else:
                        root_cause = "active_curve_authority_insufficient"
                    issues.append({
                        "issue_id": "high_speed_mild_curve_active_authority_insufficient",
                        "frame": int(event_start),
                        "end_frame": int(event_end),
                        "type": "high_speed_mild_curve_active_authority_insufficient",
                        "severity": "high" if run_len >= 10 else "medium",
                        "description": (
                            f"High-speed mild curve is already locally active for {run_len} frames, "
                            f"but active authority is still insufficient: root={root_cause}, "
                            f"local_state={_mode_value(np.asarray(curve_local_state[idx], dtype=object))}, "
                            f"curve_cap_reason={_mode_value(curve_cap_reason[idx])}, "
                            f"preserve_wt p50={_finite_percentile(active_curve_preserve_weight[idx], 50):.3f}, "
                            f"cap_speed p50={_finite_percentile(curve_cap_speed[idx], 50, default=np.nan):.2f}m/s, "
                            f"speed p50={_finite_percentile(speed_arr[idx], 50, default=np.nan):.2f}m/s."
                        ),
                        "duration": int(run_len),
                        "deep_link_target": "summary-section-highway-mild-curve",
                        "focus_id": "diag-focus-highway-mild-curve",
                        "root_cause": root_cause,
                        "curve_local_state_mode": _mode_value(
                            np.asarray(curve_local_state[idx], dtype=object)
                        ),
                        "speed_governor_curve_cap_reason_mode": _mode_value(curve_cap_reason[idx]),
                        "mpc_kappa_active_curve_preserve_weight_p50": _finite_percentile(
                            active_curve_preserve_weight[idx], 50
                        ),
                        "speed_governor_curve_cap_speed_p50_mps": _finite_percentile(
                            curve_cap_speed[idx], 50, default=np.nan
                        ),
                        "vehicle_speed_p50_mps": _finite_percentile(
                            speed_arr[idx], 50, default=np.nan
                        ),
                    })

                event_start = None
                run_len = 0
                for frame_idx, active in enumerate(active_mild_curve_preserve_speed_gated):
                    if active:
                        if run_len == 0:
                            event_start = frame_idx
                        run_len += 1
                    else:
                        if run_len >= min_event_len and event_start is not None:
                            event_end = frame_idx - 1
                            idx = slice(event_start, frame_idx)
                            issues.append({
                                "issue_id": "active_mild_curve_preserve_speed_gated",
                                "frame": int(event_start),
                                "end_frame": int(event_end),
                                "type": "active_mild_curve_preserve_speed_gated",
                                "severity": "high" if run_len >= 10 else "medium",
                                "description": (
                                    f"Active mild-curve authority stays speed-gated for {run_len} frames while the "
                                    f"curve is already locally active: speed p50={_finite_percentile(speed_arr[idx], 50, default=np.nan):.2f}m/s, "
                                    f"authority_wt p50={_finite_percentile(active_mild_curve_authority_weight[idx], 50):.3f}, "
                                    f"authority_ratio p50={_finite_percentile(active_mild_curve_authority_ratio[idx], 50):.3f}, "
                                    f"state={_mode_value(np.asarray(curve_local_state[idx], dtype=object))}."
                                ),
                                "duration": int(run_len),
                                "deep_link_target": "summary-section-highway-mild-curve",
                                "focus_id": "diag-focus-highway-mild-curve",
                                "root_cause": "active_mild_curve_preserve_speed_gated",
                            })
                        event_start = None
                        run_len = 0
                if run_len >= min_event_len and event_start is not None:
                    event_end = int(num_frames - 1)
                    idx = slice(event_start, num_frames)
                    issues.append({
                        "issue_id": "active_mild_curve_preserve_speed_gated",
                        "frame": int(event_start),
                        "end_frame": int(event_end),
                        "type": "active_mild_curve_preserve_speed_gated",
                        "severity": "high" if run_len >= 10 else "medium",
                        "description": (
                            f"Active mild-curve authority stays speed-gated for {run_len} frames while the "
                            f"curve is already locally active: speed p50={_finite_percentile(speed_arr[idx], 50, default=np.nan):.2f}m/s, "
                            f"authority_wt p50={_finite_percentile(active_mild_curve_authority_weight[idx], 50):.3f}, "
                            f"authority_ratio p50={_finite_percentile(active_mild_curve_authority_ratio[idx], 50):.3f}, "
                            f"state={_mode_value(np.asarray(curve_local_state[idx], dtype=object))}."
                        ),
                        "duration": int(run_len),
                        "deep_link_target": "summary-section-highway-mild-curve",
                        "focus_id": "diag-focus-highway-mild-curve",
                        "root_cause": "active_mild_curve_preserve_speed_gated",
                    })

                curve_blocker = (
                    np.array(
                        [
                            s.decode("utf-8", errors="ignore") if isinstance(s, (bytes, np.bytes_)) else str(s)
                            for s in f["control/curve_activation_blocker_mode"][:num_frames]
                        ],
                        dtype=object,
                    )
                    if "control/curve_activation_blocker_mode" in f
                    else np.array([""] * num_frames, dtype=object)
                )
                arm_phase_deficit = (
                    np.array(f["control/curve_local_arm_phase_deficit"][:num_frames], dtype=np.float64)
                    if "control/curve_local_arm_phase_deficit" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                sustain_phase_raw = (
                    np.array(f["control/curve_local_sustain_phase_raw"][:num_frames], dtype=np.float64)
                    if "control/curve_local_sustain_phase_raw" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                mpc_feasible = (
                    np.array(f["control/mpc_feasible"][:num_frames], dtype=np.float64)
                    if "control/mpc_feasible" in f
                    else np.ones(num_frames, dtype=np.float64)
                )
                mpc_fallback = (
                    np.array(f["control/mpc_fallback_active"][:num_frames], dtype=np.float64)
                    if "control/mpc_fallback_active" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                mpc_kappa_ref = (
                    np.array(f["control/mpc_kappa_ref"][:num_frames], dtype=np.float64)
                    if "control/mpc_kappa_ref" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                if "control/mpc_kappa_bias_correction" in f:
                    mpc_kappa_bias = np.array(
                        f["control/mpc_kappa_bias_correction"][:num_frames], dtype=np.float64
                    )
                else:
                    mpc_kappa_bias = mpc_kappa_ref - np.array(
                        f["trajectory/reference_point_curvature"][:num_frames], dtype=np.float64
                    )

                local_entry = np.array(
                    [curve_local_state[i] == "ENTRY" for i in range(num_frames)], dtype=bool
                )
                local_rearm = np.array(
                    [curve_local_state[i] == "REARM" for i in range(num_frames)], dtype=bool
                )
                blocker_state_hold = np.array(
                    [str(curve_blocker[i]).strip().lower() == "state_hold" for i in range(num_frames)],
                    dtype=bool,
                )
                arm_ready = np.isfinite(arm_phase_deficit) & (arm_phase_deficit <= 0.01)
                sustain_collapse = (
                    high_error
                    & mild_curve
                    & good_perception
                    & clean_transport
                    & (local_entry | local_rearm)
                    & arm_ready
                    & np.isfinite(sustain_phase_raw)
                    & (sustain_phase_raw <= 0.12)
                )
                state_change = np.zeros(num_frames, dtype=np.int8)
                for i in range(1, num_frames):
                    state_change[i] = int(curve_local_state[i] != curve_local_state[i - 1])
                transition_density = np.convolve(state_change, np.ones(5, dtype=np.int8), mode="same")
                rearm_presence = np.convolve(local_rearm.astype(np.int8), np.ones(5, dtype=np.int8), mode="same")
                cycle_mask = sustain_collapse & (transition_density >= 2) & (rearm_presence >= 1)

                event_start = None
                run_len = 0
                for frame_idx, active in enumerate(cycle_mask):
                    if active:
                        if run_len == 0:
                            event_start = frame_idx
                        run_len += 1
                    else:
                        if run_len >= min_event_len and event_start is not None:
                            event_end = frame_idx - 1
                            idx = slice(event_start, frame_idx)
                            issues.append({
                                "issue_id": "curve_sustain_collapse_rearm_cycle",
                                "frame": int(event_start),
                                "end_frame": int(event_end),
                                "type": "curve_sustain_collapse_rearm_cycle",
                                "severity": "high" if run_len >= 10 else "medium",
                                "description": (
                                    f"ENTRY/REARM cycling for {run_len} frames: arming stayed ready "
                                    f"(arm deficit p95={_finite_percentile(arm_phase_deficit[idx], 95):.3f}) but "
                                    f"sustain stayed weak (sustain p50={_finite_percentile(sustain_phase_raw[idx], 50):.3f}); "
                                    f"REARM frames kept long lookahead alive."
                                ),
                                "duration": int(run_len),
                                "deep_link_target": "summary-section-highway-mild-curve",
                                "focus_id": "diag-focus-highway-mild-curve",
                                "curve_local_state_mode": "ENTRY_REARM_CYCLE",
                                "curve_activation_blocker_mode": "state_hold",
                                "curve_local_sustain_phase_raw_p50": _finite_percentile(sustain_phase_raw[idx], 50),
                                "curve_local_arm_phase_deficit_p95": _finite_percentile(arm_phase_deficit[idx], 95),
                            })
                        event_start = None
                        run_len = 0
                if run_len >= min_event_len and event_start is not None:
                    event_end = int(num_frames - 1)
                    idx = slice(event_start, num_frames)
                    issues.append({
                        "issue_id": "curve_sustain_collapse_rearm_cycle",
                        "frame": int(event_start),
                        "end_frame": event_end,
                        "type": "curve_sustain_collapse_rearm_cycle",
                        "severity": "high" if run_len >= 10 else "medium",
                        "description": (
                            f"ENTRY/REARM cycling for {run_len} frames: arming stayed ready "
                            f"(arm deficit p95={_finite_percentile(arm_phase_deficit[idx], 95):.3f}) but "
                            f"sustain stayed weak (sustain p50={_finite_percentile(sustain_phase_raw[idx], 50):.3f}); "
                            f"REARM frames kept long lookahead alive."
                        ),
                        "duration": int(run_len),
                        "deep_link_target": "summary-section-highway-mild-curve",
                        "focus_id": "diag-focus-highway-mild-curve",
                        "curve_local_state_mode": "ENTRY_REARM_CYCLE",
                        "curve_activation_blocker_mode": "state_hold",
                        "curve_local_sustain_phase_raw_p50": _finite_percentile(sustain_phase_raw[idx], 50),
                        "curve_local_arm_phase_deficit_p95": _finite_percentile(arm_phase_deficit[idx], 95),
                    })

                ref_curv_safe = np.maximum(np.abs(ref_curv), 1e-6)
                kappa_ratio = np.divide(
                    np.abs(mpc_kappa_ref),
                    ref_curv_safe,
                    out=np.zeros_like(ref_curv_safe),
                    where=np.isfinite(np.abs(mpc_kappa_ref)),
                )
                bias_cancel = (
                    high_error
                    & mild_curve
                    & good_perception
                    & clean_transport
                    & (mpc_feasible > 0.5)
                    & (mpc_fallback <= 0.5)
                    & np.isfinite(kappa_ratio)
                    & (kappa_ratio <= 0.50)
                    & np.isfinite(mpc_kappa_bias)
                    & (np.abs(mpc_kappa_bias) >= 0.5 * np.abs(ref_curv))
                )

                event_start = None
                run_len = 0
                for frame_idx, active in enumerate(bias_cancel):
                    if active:
                        if run_len == 0:
                            event_start = frame_idx
                        run_len += 1
                    else:
                        if run_len >= min_event_len and event_start is not None:
                            event_end = frame_idx - 1
                            idx = slice(event_start, frame_idx)
                            issues.append({
                                "issue_id": "mpc_curvature_bias_cancellation",
                                "frame": int(event_start),
                                "end_frame": int(event_end),
                                "type": "mpc_curvature_bias_cancellation",
                                "severity": "high" if run_len >= 10 else "medium",
                                "description": (
                                    f"MPC curvature bias cancellation for {run_len} frames: "
                                    f"|kappa_mpc|/|kappa_ref| p50={_finite_percentile(kappa_ratio[idx], 50):.3f}, "
                                    f"bias p50={_finite_percentile(mpc_kappa_bias[idx], 50):.4f} 1/m."
                                ),
                                "duration": int(run_len),
                                "deep_link_target": "summary-section-highway-mild-curve",
                                "focus_id": "diag-focus-highway-mild-curve",
                                "mpc_kappa_ratio_p50": _finite_percentile(kappa_ratio[idx], 50),
                                "mpc_kappa_bias_correction_p50": _finite_percentile(mpc_kappa_bias[idx], 50),
                            })
                        event_start = None
                        run_len = 0
                if run_len >= min_event_len and event_start is not None:
                    event_end = int(num_frames - 1)
                    idx = slice(event_start, num_frames)
                    issues.append({
                        "issue_id": "mpc_curvature_bias_cancellation",
                        "frame": int(event_start),
                        "end_frame": event_end,
                        "type": "mpc_curvature_bias_cancellation",
                        "severity": "high" if run_len >= 10 else "medium",
                        "description": (
                            f"MPC curvature bias cancellation for {run_len} frames: "
                            f"|kappa_mpc|/|kappa_ref| p50={_finite_percentile(kappa_ratio[idx], 50):.3f}, "
                            f"bias p50={_finite_percentile(mpc_kappa_bias[idx], 50):.4f} 1/m."
                        ),
                        "duration": int(run_len),
                        "deep_link_target": "summary-section-highway-mild-curve",
                        "focus_id": "diag-focus-highway-mild-curve",
                        "mpc_kappa_ratio_p50": _finite_percentile(kappa_ratio[idx], 50),
                        "mpc_kappa_bias_correction_p50": _finite_percentile(mpc_kappa_bias[idx], 50),
                    })

                mpc_gt_cross_track = (
                    np.array(f["control/mpc_gt_cross_track_m"][:num_frames], dtype=np.float64)
                    if "control/mpc_gt_cross_track_m" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                mpc_gt_cross_track_at_car = (
                    np.array(f["control/mpc_gt_cross_track_at_car_m"][:num_frames], dtype=np.float64)
                    if "control/mpc_gt_cross_track_at_car_m" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                mpc_gt_cross_track_road_frame = (
                    np.array(
                        f["control/mpc_gt_cross_track_road_frame_at_car_m"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/mpc_gt_cross_track_road_frame_at_car_m" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                mpc_gt_cross_track_vehicle_frame = (
                    np.array(
                        f["control/mpc_gt_cross_track_vehicle_frame_at_car_m"][:num_frames],
                        dtype=np.float64,
                    )
                    if "control/mpc_gt_cross_track_vehicle_frame_at_car_m" in f
                    else mpc_gt_cross_track_at_car.copy()
                )
                mpc_gt_cross_track_lookahead = (
                    np.array(f["control/mpc_gt_cross_track_lookahead_m"][:num_frames], dtype=np.float64)
                    if "control/mpc_gt_cross_track_lookahead_m" in f
                    else np.full(num_frames, np.nan, dtype=np.float64)
                )
                mpc_gt_cross_track_control_source = (
                    np.array(
                        [
                            s.decode("utf-8", errors="ignore") if isinstance(s, (bytes, np.bytes_)) else str(s)
                            for s in f["control/mpc_gt_cross_track_control_source_code"][:num_frames]
                        ],
                        dtype=object,
                    )
                    if "control/mpc_gt_cross_track_control_source_code" in f
                    else np.array([""] * num_frames, dtype=object)
                )
            if has_control and "control/lateral_error" in f:
                lateral_error = np.array(f["control/lateral_error"][:], dtype=np.float64)
                num_frames_local = len(lateral_error)
                gt_at_car = (
                    np.array(f["control/mpc_gt_cross_track_at_car_m"][:num_frames_local], dtype=np.float64)
                    if "control/mpc_gt_cross_track_at_car_m" in f
                    else None
                )
                gt_road_frame = (
                    np.array(
                        f["control/mpc_gt_cross_track_road_frame_at_car_m"][:num_frames_local],
                        dtype=np.float64,
                    )
                    if "control/mpc_gt_cross_track_road_frame_at_car_m" in f
                    else None
                )
                gt_vehicle_frame = (
                    np.array(
                        f["control/mpc_gt_cross_track_vehicle_frame_at_car_m"][:num_frames_local],
                        dtype=np.float64,
                    )
                    if "control/mpc_gt_cross_track_vehicle_frame_at_car_m" in f
                    else gt_at_car
                )
                gt_lookahead = (
                    np.array(
                        f["control/mpc_gt_cross_track_lookahead_m"][:num_frames_local],
                        dtype=np.float64,
                    )
                    if "control/mpc_gt_cross_track_lookahead_m" in f
                    else None
                )
                control_source_codes = (
                    np.array(
                        [
                            s.decode("utf-8", errors="ignore") if isinstance(s, (bytes, np.bytes_)) else str(s)
                            for s in f["control/mpc_gt_cross_track_control_source_code"][:num_frames_local]
                        ],
                        dtype=object,
                    )
                    if "control/mpc_gt_cross_track_control_source_code" in f
                    else np.array([""] * num_frames_local, dtype=object)
                )
                if gt_at_car is not None and gt_lookahead is not None:
                    num_frames_local = min(
                        num_frames_local,
                        len(gt_at_car),
                        len(gt_road_frame) if gt_road_frame is not None else num_frames_local,
                        len(gt_vehicle_frame) if gt_vehicle_frame is not None else num_frames_local,
                        len(gt_lookahead),
                        len(control_source_codes),
                    )
                    lat_err = np.abs(lateral_error[:num_frames_local])
                    gt_at_car = np.abs(gt_at_car[:num_frames_local])
                    gt_road_frame = (
                        np.abs(gt_road_frame[:num_frames_local])
                        if gt_road_frame is not None
                        else np.full(num_frames_local, np.nan, dtype=np.float64)
                    )
                    gt_vehicle_frame = (
                        np.abs(gt_vehicle_frame[:num_frames_local])
                        if gt_vehicle_frame is not None
                        else gt_at_car.copy()
                    )
                    gt_lookahead = np.abs(gt_lookahead[:num_frames_local])
                    control_source_codes = control_source_codes[:num_frames_local]

                    sync_fallback = (
                        np.array(
                            f["control/sync_packet_fallback_active"][:num_frames_local],
                            dtype=np.float64,
                        )
                        if "control/sync_packet_fallback_active" in f
                        else np.zeros(num_frames_local, dtype=np.float64)
                    )
                    confidence = (
                        np.array(f["perception/confidence"][:num_frames_local], dtype=np.float64)
                        if "perception/confidence" in f
                        else np.ones(num_frames_local, dtype=np.float64)
                    )
                    num_lanes = (
                        np.array(
                            f["perception/num_lanes_detected"][:num_frames_local], dtype=np.float64
                        )
                        if "perception/num_lanes_detected" in f
                        else np.full(num_frames_local, 2.0, dtype=np.float64)
                    )
                    curve_local_state = (
                        np.array(
                            [
                                s.decode("utf-8", errors="ignore") if isinstance(s, (bytes, np.bytes_)) else str(s)
                                for s in f["control/curve_local_state"][:num_frames_local]
                            ],
                            dtype=object,
                        )
                        if "control/curve_local_state" in f
                        else np.array([""] * num_frames_local, dtype=object)
                    )
                    road_center_offset = (
                        np.abs(
                            np.array(
                                f["vehicle/road_frame_lane_center_offset"][:num_frames_local],
                                dtype=np.float64,
                            )
                        )
                        if "vehicle/road_frame_lane_center_offset" in f
                        else np.full(num_frames_local, np.nan, dtype=np.float64)
                    )
                    high_error = lat_err >= 0.50
                    clean_transport = sync_fallback <= 0.5
                    good_perception = (confidence > 0.50) & (num_lanes > 1.5)
                    semantic_mismatch = (
                        high_error
                        & clean_transport
                        & good_perception
                        & (gt_at_car <= 0.12)
                        & (gt_lookahead >= 0.50)
                    )
                    vehicle_frame_semantic_mismatch = (
                        high_error
                        & clean_transport
                        & good_perception
                        & np.array([code == "vehicle_frame_at_car" for code in control_source_codes], dtype=bool)
                        & (gt_vehicle_frame >= 0.50)
                        & (gt_road_frame <= 0.12)
                        & (np.abs(gt_vehicle_frame - gt_road_frame) >= 0.35)
                    )
                    absolute_coordinate_mismatch = (
                        high_error
                        & clean_transport
                        & good_perception
                        & (gt_at_car >= 1.0)
                        & (road_center_offset <= 0.12)
                        & np.array(
                            [code != "road_frame_at_car" for code in control_source_codes],
                            dtype=bool,
                        )
                    )

                    def _append_gt_issue_runs(mask: np.ndarray, issue_id: str, build_issue) -> None:
                        min_event_len = 5
                        event_start = None
                        run_len = 0
                        for frame_idx, active in enumerate(mask):
                            if active:
                                if run_len == 0:
                                    event_start = frame_idx
                                run_len += 1
                            else:
                                if run_len >= min_event_len and event_start is not None:
                                    event_end = frame_idx - 1
                                    idx = slice(event_start, frame_idx)
                                    issues.append(build_issue(event_start, event_end, idx, run_len))
                                event_start = None
                                run_len = 0
                        if run_len >= min_event_len and event_start is not None:
                            event_end = int(num_frames_local - 1)
                            idx = slice(event_start, num_frames_local)
                            issues.append(build_issue(event_start, event_end, idx, run_len))

                    _append_gt_issue_runs(
                        semantic_mismatch,
                        "mpc_gt_cross_track_semantic_mismatch",
                        lambda event_start, event_end, idx, run_len: {
                            "issue_id": "mpc_gt_cross_track_semantic_mismatch",
                            "frame": int(event_start),
                            "end_frame": int(event_end),
                            "type": "mpc_gt_cross_track_semantic_mismatch",
                            "severity": "high" if run_len >= 10 else "medium",
                            "description": (
                                f"MPC GT semantic mismatch for {run_len} frames: "
                                f"at-car GT p95={_finite_percentile(gt_at_car[idx], 95):.3f}m, "
                                f"lookahead GT p50={_finite_percentile(gt_lookahead[idx], 50):.3f}m, "
                                f"lateral error p50={_finite_percentile(lat_err[idx], 50):.3f}m."
                            ),
                            "duration": int(run_len),
                            "deep_link_target": "summary-section-mpc-gt-cross-track",
                            "focus_id": "diag-focus-mpc-gt-cross-track",
                            "curve_local_state_mode": _mode_value(
                                [curve_local_state[i] for i in range(event_start, event_end + 1)]
                            ),
                            "mpc_gt_cross_track_at_car_p95_m": _finite_percentile(gt_at_car[idx], 95),
                            "mpc_gt_cross_track_lookahead_p50_m": _finite_percentile(gt_lookahead[idx], 50),
                            "lateral_error_p50_m": _finite_percentile(lat_err[idx], 50),
                        },
                    )
                    _append_gt_issue_runs(
                        vehicle_frame_semantic_mismatch,
                        "mpc_gt_cross_track_vehicle_frame_semantic_mismatch",
                        lambda event_start, event_end, idx, run_len: {
                            "issue_id": "mpc_gt_cross_track_vehicle_frame_semantic_mismatch",
                            "frame": int(event_start),
                            "end_frame": int(event_end),
                            "type": "mpc_gt_cross_track_vehicle_frame_semantic_mismatch",
                            "severity": "high" if run_len >= 10 else "medium",
                            "description": (
                                f"MPC control is using vehicle-frame GT cross-track for {run_len} frames: "
                                f"vehicle-frame GT p50={_finite_percentile(gt_vehicle_frame[idx], 50):.3f}m, "
                                f"road-frame GT p95={_finite_percentile(gt_road_frame[idx], 95):.3f}m, "
                                f"lateral error p50={_finite_percentile(lat_err[idx], 50):.3f}m."
                            ),
                            "duration": int(run_len),
                            "deep_link_target": "summary-section-mpc-gt-cross-track",
                            "focus_id": "diag-focus-mpc-gt-cross-track",
                            "curve_local_state_mode": _mode_value(
                                [curve_local_state[i] for i in range(event_start, event_end + 1)]
                            ),
                            "mpc_gt_cross_track_vehicle_frame_p50_m": _finite_percentile(gt_vehicle_frame[idx], 50),
                            "mpc_gt_cross_track_road_frame_p95_m": _finite_percentile(gt_road_frame[idx], 95),
                            "lateral_error_p50_m": _finite_percentile(lat_err[idx], 50),
                        },
                    )
                    _append_gt_issue_runs(
                        absolute_coordinate_mismatch,
                        "mpc_gt_cross_track_absolute_coordinate_mismatch",
                        lambda event_start, event_end, idx, run_len: {
                            "issue_id": "mpc_gt_cross_track_absolute_coordinate_mismatch",
                            "frame": int(event_start),
                            "end_frame": int(event_end),
                            "type": "mpc_gt_cross_track_absolute_coordinate_mismatch",
                            "severity": "high" if run_len >= 10 else "medium",
                            "description": (
                                f"MPC GT at-car cross-track looks like an absolute coordinate for {run_len} frames: "
                                f"at-car GT p50={_finite_percentile(gt_at_car[idx], 50):.3f}m, "
                                f"road-offset p95={_finite_percentile(road_center_offset[idx], 95):.3f}m, "
                                f"lateral error p50={_finite_percentile(lat_err[idx], 50):.3f}m."
                            ),
                            "duration": int(run_len),
                            "deep_link_target": "summary-section-mpc-gt-cross-track",
                            "focus_id": "diag-focus-mpc-gt-cross-track",
                            "curve_local_state_mode": _mode_value(
                                [curve_local_state[i] for i in range(event_start, event_end + 1)]
                            ),
                            "mpc_gt_cross_track_at_car_p50_m": _finite_percentile(gt_at_car[idx], 50),
                            "road_frame_lane_center_offset_p95_m": _finite_percentile(
                                road_center_offset[idx], 95
                            ),
                            "lateral_error_p50_m": _finite_percentile(lat_err[idx], 50),
                        },
                    )

            # 4. DETECT PERCEPTION FAILURES (<2 lanes detected)
            consecutive_failures = 0
            failure_start = None
            if has_perception and "perception/num_lanes_detected" in f:
                num_lanes = np.array(f["perception/num_lanes_detected"][:num_frames])
                
                # Find consecutive frames with <2 lanes
                for frame_idx in range(len(num_lanes)):
                    if num_lanes[frame_idx] < 2:
                        if failure_start is None:
                            failure_start = frame_idx
                        consecutive_failures += 1
                    else:
                        if consecutive_failures >= 5:  # Report if 5+ consecutive frames
                            issues.append({
                                "frame": int(failure_start),
                                "type": "perception_failure",
                                "severity": "high",
                                "description": f"Perception failure: <2 lanes detected for {consecutive_failures} frames (starting at frame {failure_start})",
                                "duration": int(consecutive_failures)
                            })
            
            # 4.5 DETECT STRAIGHT SIGN MISMATCH EVENTS (steering vs error)
            if has_control and "control/steering" in f:
                steering = np.array(f["control/steering"][:num_frames])
                total_error = None
                if "control/total_error_scaled" in f:
                    total_error = np.array(f["control/total_error_scaled"][:num_frames])
                elif "control/total_error" in f:
                    total_error = np.array(f["control/total_error"][:num_frames])
                is_straight = np.array(f["control/is_straight"][:num_frames]) if "control/is_straight" in f else None
                before = (
                    np.array(f["control/steering_before_limits"][:num_frames])
                    if "control/steering_before_limits" in f else None
                )
                feedback = (
                    np.array(f["control/feedback_steering"][:num_frames])
                    if "control/feedback_steering" in f else None
                )
                stale_ctrl = (
                    np.array(f["control/using_stale_perception"][:num_frames])
                    if "control/using_stale_perception" in f else None
                )
                stale_perc = (
                    np.array(f["perception/using_stale_data"][:num_frames])
                    if "perception/using_stale_data" in f else None
                )
                override = (
                    np.array(f["control/straight_sign_flip_override_active"][:num_frames])
                    if "control/straight_sign_flip_override_active" in f else None
                )
                if total_error is not None and is_straight is not None:
                    valid = (
                        (is_straight > 0)
                        & (np.abs(total_error) >= 0.02)
                        & (np.abs(steering) >= 0.02)
                    )
                    mismatch = valid & (np.sign(total_error) != np.sign(steering))
                    min_event_len = 3
                    current = 0
                    event_start = None
                    for idx, flag in enumerate(mismatch):
                        if flag:
                            if current == 0:
                                event_start = idx
                            current += 1
                        else:
                            if current >= min_event_len and event_start is not None:
                                _append_sign_mismatch_issue(
                                    issues=issues,
                                    start_frame=event_start,
                                    end_frame=idx - 1,
                                    total_error=total_error,
                                    steering=steering,
                                    before=before,
                                    feedback=feedback,
                                    stale_ctrl=stale_ctrl,
                                    stale_perc=stale_perc,
                                    num_lanes=num_lanes if has_perception else None,
                                    override=override,
                                )
                            current = 0
                            event_start = None
                    if current >= min_event_len and event_start is not None:
                        _append_sign_mismatch_issue(
                            issues=issues,
                            start_frame=event_start,
                            end_frame=len(mismatch) - 1,
                            total_error=total_error,
                            steering=steering,
                            before=before,
                            feedback=feedback,
                            stale_ctrl=stale_ctrl,
                            stale_perc=stale_perc,
                            num_lanes=num_lanes if has_perception else None,
                            override=override,
                        )
                        consecutive_failures = 0
                        failure_start = None
                
                # Check if failure extends to end
                if consecutive_failures >= 5:
                    issues.append({
                        "frame": int(failure_start),
                        "type": "perception_failure",
                        "severity": "high",
                        "description": f"Perception failure: <2 lanes detected for {consecutive_failures} frames (starting at frame {failure_start})",
                        "duration": int(consecutive_failures)
                    })
            
            # 4b. DETECT BLIND PERCEPTION (zero lane positions for N+ consecutive frames)
            if "perception/blind_active" in f:
                blind = np.array(f["perception/blind_active"][:num_frames])
                blind_start = None
                for fi in range(len(blind)):
                    if blind[fi]:
                        if blind_start is None:
                            blind_start = fi
                    else:
                        if blind_start is not None:
                            duration = fi - blind_start
                            issues.append({
                                "frame": int(blind_start),
                                "type": "perception_blind",
                                "severity": "critical",
                                "description": f"Blind perception: no lane detection for {duration} frames (starting at frame {blind_start})",
                                "duration": int(duration),
                            })
                            blind_start = None
                if blind_start is not None:
                    duration = len(blind) - blind_start
                    issues.append({
                        "frame": int(blind_start),
                        "type": "perception_blind",
                        "severity": "critical",
                        "description": f"Blind perception: no lane detection for {duration} frames (to end of recording)",
                        "duration": int(duration),
                    })

            # 5. DETECT NEGATIVE STEERING/REFERENCE CORRELATION WINDOWS
            if "trajectory/reference_point_x" in f and has_control:
                ref_x = np.array(f["trajectory/reference_point_x"][:num_frames])
                steering = np.array(f["control/steering"][:num_frames])
                is_straight = np.array(f["control/is_straight"][:num_frames]).astype(bool) if "control/is_straight" in f else None
                curvature = None
                if "ground_truth/path_curvature" in f:
                    curvature = np.array(f["ground_truth/path_curvature"][:num_frames])
                elif "control/path_curvature_input" in f:
                    curvature = np.array(f["control/path_curvature_input"][:num_frames])
                window_size = 60  # ~2 seconds at 30 FPS
                min_std = 1e-4
                last_issue_frame = None
                for start in range(0, len(ref_x) - window_size + 1):
                    end = start + window_size
                    window_ref = ref_x[start:end]
                    window_steer = steering[start:end]
                    if is_straight is not None:
                        straight_ratio = float(np.mean(is_straight[start:end]))
                        if straight_ratio < 0.6:
                            continue
                    if curvature is not None:
                        if float(np.mean(np.abs(curvature[start:end]))) >= 0.01:
                            continue
                    if np.std(window_ref) < min_std or np.std(window_steer) < min_std:
                        continue
                    corr = safe_float(np.corrcoef(window_ref, window_steer)[0, 1])
                    if corr < -0.3:
                        # Avoid spamming; enforce a cooldown
                        issue_frame = end - 1
                        if last_issue_frame is None or issue_frame - last_issue_frame >= window_size // 2:
                            severity = "high" if corr < -0.6 else "medium"
                            issues.append({
                                "frame": int(issue_frame),
                                "type": "negative_control_correlation",
                                "severity": severity,
                                "description": (
                                    f"Negative steering vs reference correlation over {window_size} frames "
                                    f"(corr={corr:.3f})."
                                ),
                                "correlation": float(corr),
                                "window_frames": int(window_size),
                            })
                            last_issue_frame = issue_frame

            # 5.5 DETECT DOMINANT STEERING LIMITER ROOT CAUSE
            if has_control:
                rate_delta = (
                    np.abs(np.array(f["control/steering_rate_limited_delta"][:num_frames]))
                    if "control/steering_rate_limited_delta" in f
                    else None
                )
                jerk_delta = (
                    np.abs(np.array(f["control/steering_jerk_limited_delta"][:num_frames]))
                    if "control/steering_jerk_limited_delta" in f
                    else None
                )
                hard_delta = (
                    np.abs(np.array(f["control/steering_hard_clip_delta"][:num_frames]))
                    if "control/steering_hard_clip_delta" in f
                    else None
                )
                smooth_delta = (
                    np.abs(np.array(f["control/steering_smoothing_delta"][:num_frames]))
                    if "control/steering_smoothing_delta" in f
                    else None
                )
                stage_arrays = []
                stage_names = []
                if rate_delta is not None:
                    stage_arrays.append(rate_delta)
                    stage_names.append("rate_limit")
                if jerk_delta is not None:
                    stage_arrays.append(jerk_delta)
                    stage_names.append("jerk_limit")
                if hard_delta is not None:
                    stage_arrays.append(hard_delta)
                    stage_names.append("hard_clip")
                if smooth_delta is not None:
                    stage_arrays.append(smooth_delta)
                    stage_names.append("smoothing")

                if stage_arrays:
                    stacked = np.vstack(stage_arrays)
                    max_vals = np.max(stacked, axis=0)
                    max_idx = np.argmax(stacked, axis=0)
                    threshold = 1e-4
                    limited = max_vals > threshold
                    limited_count = int(np.sum(limited))
                    if limited_count > 0:
                        counts = {name: 0 for name in stage_names}
                        for i in np.where(limited)[0]:
                            counts[stage_names[int(max_idx[i])]] += 1
                        dominant_stage = max(counts, key=counts.get)
                        dominant_pct = 100.0 * counts[dominant_stage] / max(1, limited_count)
                        severity = "high" if dominant_stage in ("jerk_limit", "hard_clip") else "medium"
                        if dominant_pct >= 35.0:
                            peak_idx = int(np.argmax(max_vals))
                            issues.append({
                                "frame": peak_idx,
                                "type": "steering_limiter_dominant",
                                "severity": severity,
                                "description": (
                                    f"Steering limiter root cause: {dominant_stage} dominates "
                                    f"({dominant_pct:.1f}% of limited frames)."
                                ),
                                "dominant_stage": dominant_stage,
                                "dominant_pct": float(dominant_pct),
                                "limited_frames": limited_count,
                            })
            
            # 6. DETECT SUSTAINED OUT-OF-LANE EVENTS
            # CRITICAL: Use ground truth lane boundaries if available (most accurate)
            # Only use perception-based error as fallback - perception can be wrong!
            centerline_cross_start_frame = None
            if scored.get("out_of_lane_source") == "ground_truth_boundaries":
                # The scorer's GT out-of-lane test (drive_summary_core.gt_out_of_lane_mask, OUT_OF_LANE_GT_FRAME).
                # 'at_car': |road-frame cross-track of the car| beyond the half-width from the line spacing.
                # 'lookahead' (legacy): car at x=0 not between the lane-line fields — which sit at the LOOKAHEAD and
                # flagged a CENTRED car on tight curves (1.17 m inside on hairpin_15).
                out_of_lane_distances = np.asarray(scored["out_of_lane_excess_m"], dtype=np.float64)[:num_frames]
                ool_frame_label = scored.get("out_of_lane_frame") or "lookahead"

                # Detect centerline crossing onset (crossing left lane boundary) to help
                # users ignore downstream diagnostics after entering unsupported state.
                cross_flags = np.asarray(left_boundary_cross_mask(scored), dtype=bool)[:num_frames]
                min_cross_frames = 1
                run = 0
                for i, crossed in enumerate(cross_flags):
                    if crossed:
                        run += 1
                        if run >= min_cross_frames:
                            centerline_cross_start_frame = i - (min_cross_frames - 1)
                            break
                    else:
                        run = 0
                if centerline_cross_start_frame is not None:
                    issues.append({
                        "frame": int(centerline_cross_start_frame),
                        "type": "centerline_cross",
                        "severity": "high",
                        "description": (
                            f"Centerline crossed at frame {centerline_cross_start_frame} "
                            f"(left boundary exceeded for >= {min_cross_frames} frame, {ool_frame_label} frame)."
                        ),
                        "out_of_lane_frame": ool_frame_label,
                    })
                
                lateral_error_abs = out_of_lane_distances
                error_source = f"ground_truth_boundaries_{ool_frame_label}"
            elif has_ground_truth:
                # Fallback: Use ground truth center if boundaries not available
                gt_center = np.array(f["ground_truth/lane_center_x"][:num_frames])
                lateral_error_data = -gt_center  # Negative because center_x is position, error is offset
                lateral_error_abs = np.abs(lateral_error_data)
                error_source = "ground_truth"
            elif has_control:
                # Last resort: the scored lateral error (at_car when recorded, else the perception-based ref_x).
                lateral_error_data = scored_lat if scored_lat is not None else np.array(f["control/lateral_error"][:num_frames])
                lateral_error_abs = np.abs(lateral_error_data)
                error_source = "control_at_car" if scored.get("lateral_error_frame") == "at_car" else "perception"
            else:
                lateral_error_abs = None
                error_source = None
            
            if lateral_error_abs is not None:
                # Detect sustained out-of-lane events (>0.5m for 10+ consecutive frames)
                out_of_lane_threshold = 0.5
                catastrophic_threshold = 2.0
                min_consecutive = 10
                
                # First, identify the "final failure" (the one that led to catastrophic failure)
                # This matches the summary analyzer's logic
                final_failure_frame = None
                catastrophic_frame = None
                for i, error in enumerate(lateral_error_abs):
                    if error > catastrophic_threshold:
                        catastrophic_frame = i
                        break
                
                if catastrophic_frame is not None:
                    # Find last recovery before catastrophic failure
                    last_recovery_frame = None
                    for i in range(catastrophic_frame - 1, -1, -1):
                        if lateral_error_abs[i] < out_of_lane_threshold:
                            last_recovery_frame = i
                            break
                    
                    # Find when error first exceeded threshold after that recovery
                    if last_recovery_frame is not None:
                        consecutive_out_frames = 0
                        for i in range(last_recovery_frame + 1, len(lateral_error_abs)):
                            if lateral_error_abs[i] > out_of_lane_threshold:
                                consecutive_out_frames += 1
                                if consecutive_out_frames >= min_consecutive and final_failure_frame is None:
                                    final_failure_frame = i - (min_consecutive - 1)
                                    break
                            else:
                                consecutive_out_frames = 0
                
                # Now detect ALL sustained out-of-lane events (including recoverable ones)
                consecutive_out = 0
                event_start = None
                for frame_idx in range(len(lateral_error_abs)):
                    if lateral_error_abs[frame_idx] > out_of_lane_threshold:
                        if event_start is None:
                            event_start = frame_idx
                        consecutive_out += 1
                    else:
                        if consecutive_out >= min_consecutive:
                            # Report sustained out-of-lane event
                            max_error = np.max(lateral_error_abs[event_start:event_start + consecutive_out])
                            is_final_failure = (final_failure_frame is not None and 
                                              event_start == final_failure_frame)
                            
                            # Only report if it's the final failure OR if it's a significant event (>0.7m)
                            # This reduces noise from minor boundary crossings (<0.7m)
                            # Require substantial error to avoid false positives from minor deviations
                            if is_final_failure or max_error > 0.7:
                                issues.append({
                                    "frame": int(event_start),
                                    "type": "out_of_lane",
                                    "severity": "critical" if is_final_failure or max_error > 1.5 else "high",
                                    "description": f"{'Final failure: ' if is_final_failure else 'Sustained out-of-lane: '}{consecutive_out} frames (max error: {max_error:.3f}m, source: {error_source})",
                                    "duration": int(consecutive_out),
                                    "max_error": float(max_error),
                                    "is_final_failure": is_final_failure
                                })
                        consecutive_out = 0
                        event_start = None
                
                # Check if event extends to end (this is likely the final failure)
                if consecutive_out >= min_consecutive:
                    max_error = np.max(lateral_error_abs[event_start:event_start + consecutive_out])
                    is_final_failure = (final_failure_frame is not None and 
                                      event_start == final_failure_frame) or max_error > catastrophic_threshold
                    # Only report if it's the final failure OR if max_error is substantial (>0.7m)
                    if is_final_failure or max_error > 0.7:
                        issues.append({
                            "frame": int(event_start),
                            "type": "out_of_lane",
                            "severity": "critical",
                            "description": f"{'Final failure: ' if is_final_failure else 'Sustained out-of-lane: '}{consecutive_out} frames to end (max error: {max_error:.3f}m, source: {error_source})",
                            "duration": int(consecutive_out),
                            "max_error": float(max_error),
                            "is_final_failure": is_final_failure
                        })
            
            # 7. DETECT EMERGENCY STOPS
            if has_control and "control/emergency_stop" in f:
                emergency_stops = np.array(f["control/emergency_stop"][:num_frames]).astype(bool)
                if emergency_stops.size > 0:
                    # Transition pattern: report only OFF->ON boundaries and duration.
                    rising = list(np.where((~emergency_stops[:-1]) & emergency_stops[1:])[0] + 1)
                    if emergency_stops[0]:
                        rising = [0] + rising
                    for start_idx in rising:
                        end_idx = start_idx
                        while end_idx + 1 < emergency_stops.size and emergency_stops[end_idx + 1]:
                            end_idx += 1
                        issues.append(
                            {
                                "frame": int(start_idx),
                                "type": "emergency_stop",
                                "severity": "critical",
                                "description": (
                                    f"Emergency stop transitioned ON at frame {int(start_idx)}"
                                ),
                                "end_frame": int(end_idx),
                                "duration": int(end_idx - start_idx + 1),
                            }
                        )
            
            # 7.5 DETECT TRAJECTORY SUPPRESSED CURVE ENTRY
            failure_frame_emergency = None
            if "control/emergency_stop" in f:
                em_stop = np.array(f["control/emergency_stop"][:num_frames], dtype=np.float64)
                if em_stop.size > 0:
                    fail_idx = np.where(em_stop > 0.5)[0]
                    if len(fail_idx) > 0:
                        failure_frame_emergency = int(fail_idx[0])

            if failure_frame_emergency is not None and failure_frame_emergency >= 30:
                heading_zero_gate = (
                    np.array(f["trajectory/diag_heading_zero_gate_active"][:num_frames])
                    if "trajectory/diag_heading_zero_gate_active" in f
                    else None
                )
                curvature = (
                    np.array(f["trajectory/reference_point_curvature"][:num_frames])
                    if "trajectory/reference_point_curvature" in f
                    else None
                )
                rate_limit_active = (
                    np.array(f["trajectory/diag_ref_x_rate_limit_active"][:num_frames])
                    if "trajectory/diag_ref_x_rate_limit_active" in f
                    else None
                )

                pre_fail_start = max(0, failure_frame_emergency - 30)
                pre_fail_end = failure_frame_emergency - 1

                if heading_zero_gate is not None and heading_zero_gate.size > 0 and curvature is not None and curvature.size > 0:
                    n_align = min(len(heading_zero_gate), len(curvature))
                    hzg = heading_zero_gate[:n_align]
                    curv = curvature[:n_align]
                    gate_active = (hzg > 0.5) if np.issubdtype(hzg.dtype, np.floating) else (hzg.astype(bool))
                    in_curve = np.abs(curv) > 0.0005  # matches scoring approach_threshold
                    overlap = gate_active & in_curve
                    pre_fail_overlap = overlap[pre_fail_start : pre_fail_end + 1]
                    if np.any(pre_fail_overlap):
                        start_idx = int(np.where(overlap)[0][0])
                        end_idx = int(np.where(overlap)[0][-1])
                        issues.append({
                            "issue_id": "trajectory_suppressed_curve_entry",
                            "type": "trajectory_suppressed_curve_entry",
                            "frame": int(start_idx),
                            "end_frame": int(end_idx),
                            "severity": "critical",
                            "description": (
                                "Heading-zero gate active during curve (curvature>0.0005) "
                                "in 30 frames before failure."
                            ),
                            "deep_link_target": "diag-section-signal-chain",
                            "focus_id": "diag-focus-signal-suppression",
                        })
                    else:
                        overlap_anywhere = np.where(overlap)[0]
                        if len(overlap_anywhere) > 0:
                            start_idx = int(overlap_anywhere[0])
                            end_idx = int(overlap_anywhere[-1])
                            issues.append({
                                "issue_id": "trajectory_suppressed_curve_entry",
                                "type": "trajectory_suppressed_curve_entry",
                                "frame": int(start_idx),
                                "end_frame": int(end_idx),
                                "severity": "warning",
                                "description": (
                                    "Heading-zero gate active during curve (transient, "
                                    "not in pre-failure window)."
                                ),
                                "deep_link_target": "diag-section-signal-chain",
                                "focus_id": "diag-focus-signal-suppression",
                            })

                if rate_limit_active is not None and rate_limit_active.size > 0:
                    rate_bool = (rate_limit_active > 0.5) if rate_limit_active.dtype == np.float64 else rate_limit_active.astype(bool)
                    run = 0
                    run_start = None
                    rate_limit_emitted_critical = False
                    for i in range(rate_bool.size):
                        if rate_bool[i]:
                            if run == 0:
                                run_start = i
                            run += 1
                        else:
                            if run >= 10 and run_start is not None:
                                in_pre_fail = run_start <= pre_fail_end and (run_start + run - 1) >= pre_fail_start
                                if in_pre_fail and not rate_limit_emitted_critical:
                                    issues.append({
                                        "issue_id": "trajectory_suppressed_curve_entry",
                                        "type": "trajectory_suppressed_curve_entry",
                                        "frame": int(run_start),
                                        "end_frame": int(run_start + run - 1),
                                        "severity": "critical",
                                        "description": (
                                            f"Ref-x rate limit active for {run} consecutive frames "
                                            "during curve approach (30 frames before failure)."
                                        ),
                                        "deep_link_target": "diag-section-signal-chain",
                                        "focus_id": "diag-focus-signal-suppression",
                                    })
                                    rate_limit_emitted_critical = True
                                elif not in_pre_fail:
                                    issues.append({
                                        "issue_id": "trajectory_suppressed_curve_entry",
                                        "type": "trajectory_suppressed_curve_entry",
                                        "frame": int(run_start),
                                        "end_frame": int(run_start + run - 1),
                                        "severity": "warning",
                                        "description": (
                                            f"Ref-x rate limit active for {run} consecutive frames "
                                            "(transient, not in pre-failure window)."
                                        ),
                                        "deep_link_target": "diag-section-signal-chain",
                                        "focus_id": "diag-focus-signal-suppression",
                                    })
                            run = 0
                            run_start = None
                    if run >= 10 and run_start is not None:
                        in_pre_fail = run_start <= pre_fail_end and (run_start + run - 1) >= pre_fail_start
                        if in_pre_fail and not rate_limit_emitted_critical:
                            issues.append({
                                "issue_id": "trajectory_suppressed_curve_entry",
                                "type": "trajectory_suppressed_curve_entry",
                                "frame": int(run_start),
                                "end_frame": int(run_start + run - 1),
                                "severity": "critical",
                                "description": (
                                    f"Ref-x rate limit active for {run} consecutive frames "
                                    "during curve approach (30 frames before failure)."
                                ),
                                "deep_link_target": "diag-section-signal-chain",
                                "focus_id": "diag-focus-signal-suppression",
                            })
                        elif not in_pre_fail:
                            issues.append({
                                "issue_id": "trajectory_suppressed_curve_entry",
                                "type": "trajectory_suppressed_curve_entry",
                                "frame": int(run_start),
                                "end_frame": int(run_start + run - 1),
                                "severity": "warning",
                                "description": (
                                    f"Ref-x rate limit active for {run} consecutive frames "
                                    "(transient, not in pre-failure window)."
                                ),
                                "deep_link_target": "diag-section-signal-chain",
                                "focus_id": "diag-focus-signal-suppression",
                            })

            # 7.6 DETECT SPEED EXCEEDED FEASIBLE
            if "vehicle/speed" in f and "trajectory/reference_point_curvature" in f:
                speed_arr = np.array(f["vehicle/speed"][:num_frames], dtype=np.float64)
                curv_arr = np.array(f["trajectory/reference_point_curvature"][:num_frames], dtype=np.float64)
                if speed_arr.size > 0 and curv_arr.size > 0:
                    n = min(len(speed_arr), len(curv_arr))
                    speed_arr = speed_arr[:n]
                    curv_arr = curv_arr[:n]
                    curv_abs = np.abs(curv_arr)
                    curv_abs_safe = np.where(curv_abs < 1e-9, 1e-9, curv_abs)
                    v_max_feasible = np.sqrt(2.45 / curv_abs_safe)
                    overspeed = (speed_arr > v_max_feasible) & (curv_abs > 0.003)
                    overspeed_frames = np.where(overspeed)[0]
                    if len(overspeed_frames) > 0:
                        ratios = np.where(
                            v_max_feasible > 1e-9,
                            speed_arr / np.maximum(v_max_feasible, 1e-9),
                            0.0,
                        )
                        max_ratio = float(np.max(ratios[overspeed]))
                        start_frame = int(overspeed_frames[0])
                        end_frame = int(overspeed_frames[-1])
                        is_pre_failure = False
                        if failure_frame_emergency is not None:
                            pre_start = max(0, failure_frame_emergency - 30)
                            pre_end = failure_frame_emergency - 1
                            is_pre_failure = np.any((overspeed_frames >= pre_start) & (overspeed_frames <= pre_end))
                        severity = "critical" if is_pre_failure else "warning"
                        issues.append({
                            "issue_id": "speed_exceeded_feasible",
                            "type": "speed_exceeded_feasible",
                            "frame": int(start_frame),
                            "end_frame": int(end_frame),
                            "severity": severity,
                            "description": (
                                f"Speed exceeded feasible limit for curvature "
                                f"(max ratio {max_ratio:.2f}x, 0.25g)."
                            ),
                            "deep_link_target": "diag-section-speed-curvature",
                        })

            # 7. DETECT HEADING JUMPS (0° → 180° or similar large jumps)
            if has_vehicle:
                if "vehicle_state/heading" in f:
                    heading = np.array(f["vehicle_state/heading"][:num_frames])
                elif "vehicle/heading" in f:
                    heading = np.array(f["vehicle/heading"][:num_frames])
                else:
                    heading = None
                
                if heading is not None:
                    # Convert to degrees
                    heading_deg = np.degrees(heading)
                    
                    for frame_idx in range(1, len(heading_deg)):
                        # Check for large jumps (>90 degrees)
                        heading_diff = abs(heading_deg[frame_idx] - heading_deg[frame_idx - 1])
                        # Handle wrap-around (e.g., 179° to -179° = 2° change, not 358°)
                        if heading_diff > 180:
                            heading_diff = 360 - heading_diff
                        
                        if heading_diff > 90:  # Large jump threshold
                            issues.append({
                                "frame": int(frame_idx),
                                "type": "heading_jump",
                                "severity": "high",
                                "description": f"Heading jump: {heading_deg[frame_idx-1]:.1f}° → {heading_deg[frame_idx]:.1f}° (change: {heading_diff:.1f}°)",
                                "previous_heading": float(heading_deg[frame_idx - 1]),
                                "current_heading": float(heading_deg[frame_idx]),
                                "jump_magnitude": float(heading_diff)
                            })
            
            # 8. DETECT MPC ISSUES
            if 'control/regime' in f:
                regime = np.array(f['control/regime'][:num_frames])
                mpc_mask = regime >= 0.5

                if 'control/mpc_feasible' in f:
                    feasible = np.array(f['control/mpc_feasible'][:num_frames])
                    infeas_frames = np.where(mpc_mask & (feasible < 0.5))[0]
                    if len(infeas_frames) > 0:
                        issues.append({
                            "frame": int(infeas_frames[0]),
                            "type": "mpc_infeasible",
                            "severity": "warning",
                            "description": (
                                f"MPC QP infeasible on {len(infeas_frames)} frame(s). "
                                f"First at frame {int(infeas_frames[0])}."
                            ),
                            "frames": [int(x) for x in infeas_frames[:20]],
                            "first_frame": int(infeas_frames[0]),
                        })

                if 'control/mpc_solve_time_ms' in f:
                    solve = np.array(f['control/mpc_solve_time_ms'][:num_frames])
                    slow_frames = np.where(mpc_mask & (solve > MPC_SOLVE_TIME_BUDGET_MS))[0]
                    if len(slow_frames) > 0:
                        issues.append({
                            "frame": int(slow_frames[0]),
                            "type": "mpc_solve_slow",
                            "severity": "info",
                            "description": (
                                f"MPC solve time > {MPC_SOLVE_TIME_BUDGET_MS:.0f}ms on {len(slow_frames)} frame(s). "
                                f"Max: {float(np.max(solve[slow_frames])):.1f}ms."
                            ),
                            "frames": [int(x) for x in slow_frames[:20]],
                            "first_frame": int(slow_frames[0]),
                        })

                if 'control/mpc_fallback_active' in f:
                    fallback = np.array(f['control/mpc_fallback_active'][:num_frames])
                    fallback_frames = np.where(fallback > 0.5)[0]
                    if len(fallback_frames) > 0:
                        issues.append({
                            "frame": int(fallback_frames[0]),
                            "type": "mpc_fallback",
                            "severity": "high",
                            "description": (
                                f"MPC fallback to PP active on {len(fallback_frames)} frame(s). "
                                f"First at frame {int(fallback_frames[0])}."
                            ),
                            "frames": [int(x) for x in fallback_frames[:20]],
                            "first_frame": int(fallback_frames[0]),
                        })

                # Lateral accel budget exceeded (MPC active beyond linear tire region)
                if 'control/regime_lateral_accel_mps2' in f and 'control/regime_lateral_accel_threshold_mps2' in f:
                    a_lat = np.array(f['control/regime_lateral_accel_mps2'][:num_frames])
                    a_thr = np.array(f['control/regime_lateral_accel_threshold_mps2'][:num_frames])
                    exceeded_frames = np.where(mpc_mask & (a_lat > a_thr))[0]
                    if len(exceeded_frames) > 0:
                        issues.append({
                            "frame": int(exceeded_frames[0]),
                            "type": "regime_budget_exceeded",
                            "severity": "warning",
                            "description": (
                                f"MPC active beyond lateral accel budget on {len(exceeded_frames)} frame(s). "
                                f"Max a_lat: {float(np.max(a_lat[exceeded_frames])):.2f} m/s². "
                                f"First at frame {int(exceeded_frames[0])}."
                            ),
                            "frames": [int(x) for x in exceeded_frames[:20]],
                            "first_frame": int(exceeded_frames[0]),
                        })

                # MPC reference alignment — weak correlation between mpc_e_lat and -lateral_error
                if 'control/mpc_e_lat' in f and 'control/lateral_error' in f and np.sum(mpc_mask) > 30:
                    _mpc_el = np.array(f['control/mpc_e_lat'][:num_frames], dtype=float)
                    _lat_err = np.array(f['control/lateral_error'][:num_frames], dtype=float)
                    _el_m = _mpc_el[mpc_mask]
                    _le_m = _lat_err[mpc_mask]
                    if np.std(_el_m) > 1e-9 and np.std(_le_m) > 1e-9:
                        _corr = float(np.corrcoef(_el_m, -_le_m)[0, 1])
                        if _corr < 0.90:
                            issues.append({
                                "frame": int(np.where(mpc_mask)[0][0]),
                                "type": "mpc_reference_misaligned",
                                "severity": "warning",
                                "description": (
                                    f"MPC reference misaligned: correlation(mpc_e_lat, -lateral_error) = {_corr:.3f} "
                                    f"(expect > 0.90). MPC may be optimizing a different reference than what gets scored."
                                ),
                                "correlation": _corr,
                            })

                # NMPC-specific issues (regime == 2)
                nmpc_mask = regime >= 1.5

                if 'control/nmpc_feasible' in f:
                    nmpc_feasible = np.array(f['control/nmpc_feasible'][:num_frames])
                    nmpc_infeas = np.where(nmpc_mask & (nmpc_feasible < 0.5))[0]
                    if len(nmpc_infeas) > 0:
                        issues.append({
                            "frame": int(nmpc_infeas[0]),
                            "type": "nmpc_infeasible",
                            "severity": "warning",
                            "description": (
                                f"NMPC SLSQP infeasible on {len(nmpc_infeas)} frame(s). "
                                f"First at frame {int(nmpc_infeas[0])}."
                            ),
                            "frames": [int(x) for x in nmpc_infeas[:20]],
                            "first_frame": int(nmpc_infeas[0]),
                        })

                if 'control/nmpc_solve_time_ms' in f:
                    nmpc_solve = np.array(f['control/nmpc_solve_time_ms'][:num_frames])
                    nmpc_slow = np.where(nmpc_mask & (nmpc_solve > NMPC_SOLVE_TIME_BUDGET_MS))[0]
                    if len(nmpc_slow) > 0:
                        issues.append({
                            "frame": int(nmpc_slow[0]),
                            "type": "nmpc_solve_slow",
                            "severity": "info",
                            "description": (
                                f"NMPC solve time > {NMPC_SOLVE_TIME_BUDGET_MS:.0f}ms on {len(nmpc_slow)} frame(s). "
                                f"Max: {float(np.max(nmpc_solve[nmpc_slow])):.1f}ms."
                            ),
                            "frames": [int(x) for x in nmpc_slow[:20]],
                            "first_frame": int(nmpc_slow[0]),
                        })

                if 'control/nmpc_fallback_active' in f:
                    nmpc_fallback = np.array(f['control/nmpc_fallback_active'][:num_frames])
                    nmpc_fb_frames = np.where(nmpc_fallback > 0.5)[0]
                    if len(nmpc_fb_frames) > 0:
                        issues.append({
                            "frame": int(nmpc_fb_frames[0]),
                            "type": "nmpc_fallback",
                            "severity": "high",
                            "description": (
                                f"NMPC fallback to LMPC active on {len(nmpc_fb_frames)} frame(s). "
                                f"First at frame {int(nmpc_fb_frames[0])}."
                            ),
                            "frames": [int(x) for x in nmpc_fb_frames[:20]],
                            "first_frame": int(nmpc_fb_frames[0]),
                        })

            # Grade issues (guarded on field existence)
            if 'vehicle/road_grade' in f:
                road_grade = np.array(f['vehicle/road_grade'][:num_frames])
                speed = np.array(f['vehicle/speed'][:num_frames]) if 'vehicle/speed' in f else None
                speed_limit = np.array(f['vehicle/speed_limit'][:num_frames]) if 'vehicle/speed_limit' in f else None
                pitch_rad = np.array(f['vehicle/pitch_rad'][:num_frames]) if 'vehicle/pitch_rad' in f else None
                grade_comp = (
                    np.array(f['control/grade_compensation_active'][:num_frames])
                    if 'control/grade_compensation_active' in f else None
                )

                # Grade overspeed: speed > target + margin on downhill
                if speed is not None and speed_limit is not None:
                    downhill_overspeed = np.where(
                        (road_grade < -0.02) & (speed > speed_limit + 1.0)
                    )[0]
                    if len(downhill_overspeed) > 0:
                        issues.append({
                            "frame": int(downhill_overspeed[0]),
                            "type": "grade_overspeed",
                            "severity": "high",
                            "description": (
                                f"Downhill overspeed on {len(downhill_overspeed)} frame(s). "
                                f"First at frame {int(downhill_overspeed[0])}."
                            ),
                            "frames": [int(x) for x in downhill_overspeed[:20]],
                            "first_frame": int(downhill_overspeed[0]),
                        })

                # Grade compensation inactive on graded terrain
                if grade_comp is not None:
                    comp_missing = np.where(
                        (np.abs(road_grade) > 0.02) & (grade_comp < 0.5)
                    )[0]
                    if len(comp_missing) > 0:
                        issues.append({
                            "frame": int(comp_missing[0]),
                            "type": "grade_compensation_inactive",
                            "severity": "medium",
                            "description": (
                                f"Grade compensation inactive on {len(comp_missing)} graded frame(s). "
                                f"First at frame {int(comp_missing[0])}."
                            ),
                            "frames": [int(x) for x in comp_missing[:20]],
                            "first_frame": int(comp_missing[0]),
                        })

                # Pitch discontinuity (upstream issue)
                if pitch_rad is not None and len(pitch_rad) > 1:
                    pitch_diff = np.abs(np.diff(pitch_rad))
                    pitch_jumps = np.where(pitch_diff > 0.02)[0]
                    if len(pitch_jumps) > 0:
                        issues.append({
                            "frame": int(pitch_jumps[0]),
                            "type": "grade_pitch_discontinuity",
                            "severity": "info",
                            "description": (
                                f"Pitch discontinuity (>0.02 rad) on {len(pitch_jumps)} frame(s). "
                                f"Max jump: {float(np.max(pitch_diff)):.4f} rad."
                            ),
                            "frames": [int(x) for x in pitch_jumps[:20]],
                            "first_frame": int(pitch_jumps[0]),
                        })

                # Pitch signal dead (Step 3B): pitch_rad ~0 while road_grade has signal
                if pitch_rad is not None and len(road_grade) > 10:
                    pitch_var = float(np.var(pitch_rad))
                    grade_var = float(np.var(road_grade))
                    if pitch_var < 1e-6 and grade_var > 1e-4:
                        issues.append({
                            "frame": 0,
                            "type": "grade_pitch_signal_dead",
                            "severity": "info",
                            "description": (
                                f"Pitch telemetry dead (var={pitch_var:.2e}) while road_grade "
                                f"has signal (var={grade_var:.2e}). roadGrade is authoritative."
                            ),
                            "frames": [0],
                            "first_frame": 0,
                        })

                # Grade throttle saturated (Step 3C)
                if 'control/throttle' in f:
                    ctrl_throttle = np.array(f['control/throttle'][:num_frames])
                    sat_frames = np.where(
                        (ctrl_throttle >= 0.95) & (np.abs(road_grade) > 0.02)
                    )[0]
                    for fr in sat_frames[:20]:  # cap to 20 issues
                        issues.append({
                            "frame": int(fr),
                            "type": "grade_throttle_saturated",
                            "severity": "medium",
                            "message": f"Throttle saturated ({ctrl_throttle[fr]:.2f}) on {abs(road_grade[fr])*100:.1f}% grade",
                        })

                # Grade accel budget starved (Step 3C)
                if 'control/effective_max_accel' in f:
                    eff_accel = np.array(f['control/effective_max_accel'][:num_frames])
                    gravity_load = 9.81 * np.abs(np.sin(road_grade))
                    base_max_accel = 1.2  # default from config
                    budget_ratio = (eff_accel - gravity_load) / max(base_max_accel, 0.1)
                    starved_frames = np.where(
                        (budget_ratio < 0.5) & (np.abs(road_grade) > 0.02)
                    )[0]
                    for fr in starved_frames[:20]:
                        issues.append({
                            "frame": int(fr),
                            "type": "grade_accel_budget_starved",
                            "severity": "medium",
                            "message": f"Accel budget ratio {budget_ratio[fr]:.2f} on {abs(road_grade[fr])*100:.1f}% grade",
                        })

                # Grade planner false cap (Step 3C)
                if 'control/speed_governor_active_limiter_code' in f and 'control/curvature_preview_abs' in f:
                    lim_code = np.array(f['control/speed_governor_active_limiter_code'][:num_frames])
                    curv_prev = np.array(f['control/curvature_preview_abs'][:num_frames])
                    false_cap_frames = np.where(
                        (lim_code == 5) & (curv_prev < 0.003) & (speed < speed_limit - 1.0)
                    )[0]
                    for fr in false_cap_frames[:20]:
                        issues.append({
                            "frame": int(fr),
                            "type": "grade_planner_false_cap",
                            "severity": "medium",
                            "message": f"Speed planner cap active (code=5) on straight (κ={curv_prev[fr]:.4f})",
                        })

            # 8. WHEEL SLIP DIVERGENCE (Step 3D)
            if "vehicle/wheel_sideways_slip" in f:
                ws_slip = np.array(f["vehicle/wheel_sideways_slip"][:num_frames])
                if ws_slip.ndim == 2 and ws_slip.shape[1] == 4:
                    # Flag frames where any wheel has sideways slip > 0.1 on a straight
                    max_slip = np.max(np.abs(ws_slip), axis=1)
                    is_straight_for_slip = True  # default
                    if "control/curvature_primary_abs" in f:
                        curv_abs = np.array(f["control/curvature_primary_abs"][:num_frames])
                        curv_abs = curv_abs[:len(max_slip)]
                        is_straight_for_slip = curv_abs < 0.005
                    slip_divergence = np.where(
                        (max_slip > 0.1) & (is_straight_for_slip if isinstance(is_straight_for_slip, np.ndarray) else True)
                    )[0]
                    for fr in slip_divergence[:30]:
                        issues.append({
                            "frame": int(fr),
                            "type": "wheel_slip_divergence",
                            "severity": "high",
                            "message": (
                                f"Wheel sideways slip {max_slip[fr]:.3f} on straight "
                                f"(FL={ws_slip[fr,0]:.3f} FR={ws_slip[fr,1]:.3f} "
                                f"RL={ws_slip[fr,2]:.3f} RR={ws_slip[fr,3]:.3f})"
                            ),
                        })

            # 9. MPC STEERING DIVERGENCE (Step 3D)
            # When MPC is active (regime >= 0.5), flag frames where MPC steering
            # diverges significantly from PP steering — indicates MPC hunting.
            if "control/regime" in f and "control/steering" in f:
                regime = np.array(f["control/regime"][:num_frames])
                final_steer = np.array(f["control/steering"][:num_frames])
                pp_steer = None
                if "control/steering_post_hard_clip" in f:
                    pp_steer = np.array(f["control/steering_post_hard_clip"][:num_frames])
                if pp_steer is not None:
                    mpc_active = regime >= 0.5
                    steer_div = np.abs(final_steer - pp_steer)
                    # Flag when MPC diverges > 0.05 rad from PP on MPC-active frames
                    mpc_divergent = np.where(mpc_active & (steer_div > 0.05))[0]
                    for fr in mpc_divergent[:30]:
                        issues.append({
                            "frame": int(fr),
                            "type": "mpc_steering_divergence",
                            "severity": "medium",
                            "message": (
                                f"MPC steering diverges from PP by {steer_div[fr]:.3f} rad "
                                f"(MPC={final_steer[fr]:.3f}, PP={pp_steer[fr]:.3f})"
                            ),
                        })
                    # Also detect MPC oscillation: sign changes in MPC steering
                    if np.sum(mpc_active) > 10:
                        mpc_frames = np.where(mpc_active)[0]
                        mpc_steer_vals = final_steer[mpc_frames]
                        sign_changes = np.sum(np.diff(np.sign(mpc_steer_vals)) != 0)
                        osc_rate = sign_changes / len(mpc_frames) if len(mpc_frames) > 0 else 0
                        if osc_rate > 0.3:  # > 30% of frames have sign change = hunting
                            # Report damping mechanism state for diagnosis
                            _r_eff_key = "control/mpc_r_steer_rate_effective"
                            _r_eff_info = ""
                            if _r_eff_key in f:
                                _r_eff = np.array(f[_r_eff_key][:num_frames])
                                _r_mpc = _r_eff[mpc_frames]
                                _r_mean = float(np.mean(_r_mpc)) if len(_r_mpc) > 0 else 0.0
                                _r_max = float(np.max(_r_mpc)) if len(_r_mpc) > 0 else 0.0
                                _sched_active = _r_max > _r_mean * 1.01  # scheduling varies r_eff
                                _r_eff_info = (
                                    f" | r_steer_rate_eff mean={_r_mean:.1f} max={_r_max:.1f}"
                                    f" sched={'ON' if _sched_active else 'OFF/flat'}"
                                )
                            issues.append({
                                "frame": int(mpc_frames[0]),
                                "type": "mpc_oscillation",
                                "severity": "high",
                                "message": (
                                    f"MPC steering oscillation detected: {sign_changes} sign changes "
                                    f"in {len(mpc_frames)} MPC frames ({osc_rate:.1%} rate)"
                                    f"{_r_eff_info}"
                                ),
                            })

            # 9b. LATERAL OSCILLATION GROWTH on a stationary operating point (T-METRIC-OSC-GROWTH-END-WINDOW, 2026-11-09).
            # The scorer's quantity: one issue per GROWING stretch (constant curvature_map_abs and speed over the stretch,
            # demeaned at-car envelope rising monotonically). The known signature is the 0.5 Hz LMPC limit cycle on a
            # constant-radius arc; launch ramps, arc exits and bursts that recover never produce one.
            try:
                _osc = scored_oscillation_growth(f, scored)
                for _st in _osc.get("oscillation_stretches") or []:
                    if not _st.get("growing"):
                        continue
                    _k = _st.get("kappa") or 0.0
                    _r = f"R{1.0 / _k:.0f}" if _k > 1e-4 else "straight"
                    _v = _st.get("speed_mps")
                    issues.append({
                        "frame": int(_st["frame_start"]),
                        "type": "lateral_oscillation_growth",
                        "severity": "high",
                        "message": (
                            f"Lateral oscillation growing on a stationary stretch {_st['t0_s']:.0f}–{_st['t1_s']:.0f} s "
                            f"(kappa {_k:.4f} {_r}, {_v:.1f} m/s): " if _v is not None else
                            f"Lateral oscillation growing on a stationary stretch {_st['t0_s']:.0f}–{_st['t1_s']:.0f} s "
                            f"(kappa {_k:.4f} {_r}): "
                        ) + (
                            f"demeaned at-car envelope {_st['rms_start_m']:.3f} → {_st['rms_end_m']:.3f} m over "
                            f"{_st['n_windows']} windows, slope {_st['slope_mps'] * 1000:.1f} mm/s, rho {_st['rho']:.2f}, "
                            f"{_st['zero_crossing_rate_hz'] / 2.0:.2f} Hz — Control 'Oscillation Growth' deduction"
                        ),
                    })
            except Exception as _oexc:
                logger.warning("lateral_oscillation_growth detector failed: %r", _oexc)

            # 9c. LMPC SOLVER SWITCH ON AN ARC (T-LMPC-ARC-OSCILLATION-GROWTH-R100, 2026-11-09). The two-solver speed gate
            # (kinematic / actuator-augmented QP, hysteresis) flipped the QP structure while the car was on an arc: on the
            # 11-08 hill runs this is why some R100 arcs ran the kinematic solver (grew) and others the actuator one (flat).
            try:
                from tools.lmpc_dispatch import solver_dispatch as _solver_dispatch, ARC_KAPPA_MIN as _ARC_K
                _disp = _solver_dispatch(f)
                for _fi in _disp.get("switches_on_arc", []):
                    _fi = int(_fi)
                    _to = "actuator-augmented" if bool(_disp["actuator_active"][_fi]) else "kinematic"
                    issues.append({
                        "frame": _fi,
                        "type": "lmpc_solver_switch_on_arc",
                        "severity": "medium",
                        "message": (
                            f"LMPC QP structure switched to the {_to} solver on an arc (|kappa_map| >= {_ARC_K}) — speed gate "
                            f"{_disp['gate_mps']:.1f} ± {_disp['hysteresis_mps']:.1f} m/s crossed; which solver drives this arc is the entry "
                            f"transient's choice ({_disp['source']}). Not a tuning item: ungate or move the operating point."
                        ),
                    })
            except Exception as _dexc:
                logger.warning("lmpc_solver_switch_on_arc detector failed: %r", _dexc)

            # 9d. LMPC WRITER REFERENCE GAP (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3, 2026-11-10). The camera-frame and the
            # inter-frame LMPC writers steered to different references (lookahead field vs at-car error) into one actuator; the
            # car settles at −w_cam·gap, a function of the cadence regime. One issue per LMPC arc stretch whose mean gap > 0.03 m.
            try:
                from tools.lmpc_writers import writer_gap_report as _writer_gap_report, GAP_WARN_M as _GAP_WARN
                _wr = _writer_gap_report(f)
                for _s in _wr.get("stretches", []):
                    if not (_s["gap_mean"] == _s["gap_mean"]) or abs(_s["gap_mean"]) <= _GAP_WARN:
                        continue
                    issues.append({
                        "frame": int(_s["frame_start"]),
                        "type": "lmpc_writer_reference_gap",
                        "severity": "medium",
                        "message": (
                            f"LMPC writers disagree on the lateral reference over {_s['t0_s']:.0f}–{_s['t1_s']:.0f} s "
                            f"({_s['speed_mps']:.1f} m/s): camera {_s['camera_source']} e_lat {_s['camera_e_lat_mean']:+.3f} vs inter-frame "
                            f"at-car {_s['interframe_e_lat_mean']:+.3f} m (gap {_s['gap_mean']:+.3f}); the car sits at {_s['at_car_mean']:+.3f} m "
                            f"= −(camera hold {_s['implied_w_cam']:.2f}) × gap — the steady offset follows the cadence regime. One reference "
                            f"for both writers (mpc_e_lat_reference_mode at_car_gt_legacy, cost off; measured 2026-11-10, see tasks.md), not a gain."
                        ),
                    })
            except Exception as _wexc:
                logger.warning("lmpc_writer_reference_gap detector failed: %r", _wexc)

            # 9e. LMPC MODEL ≠ PLANT GAIN (T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2, 2026-11-10): the command interface scaled the QP
            # output (×0.7), the model's steer-to-yaw wheelbase was 2.5 m against the plant's 3.6, and the two writers commanded 0.77 apart.
            try:
                from tools.lmpc_plant_gain import arc_plant_gain as _arc_plant_gain, INTERFACE_BAND as _IB, LEFF_BAND as _LB, WRITER_BAND as _WB
                _pgr = _arc_plant_gain(f)
                for _s in _pgr.get("stretches", []):
                    _bad = []
                    if _s["interface_ratio"] == _s["interface_ratio"] and not (_IB[0] <= _s["interface_ratio"] <= _IB[1]):
                        _bad.append(f"interface {_s['interface_ratio']:.2f}")
                    if _s["leff_ratio"] == _s["leff_ratio"] and not (_LB[0] <= _s["leff_ratio"] <= _LB[1]):
                        _bad.append(f"L_eff {_s['implied_leff_m']:.2f} m vs model {_s['model_dc_leff_m']:.2f}")
                    if _s["writer_cmd_ratio"] == _s["writer_cmd_ratio"] and not (_WB[0] <= _s["writer_cmd_ratio"] <= _WB[1]):
                        _bad.append(f"writers {_s['writer_cmd_ratio']:.2f}")
                    if not _bad:
                        continue
                    issues.append({
                        "frame": int(_s["frame_start"]),
                        "type": "lmpc_model_gain_mismatch",
                        "severity": "medium",
                        "message": (
                            f"LMPC model ≠ plant over {_s['t0_s']:.0f}–{_s['t1_s']:.0f} s ({_s['speed_mps']:.1f} m/s, κ {_s['kappa_map']:.4f}): "
                            + ", ".join(_bad)
                            + f"; the car sits at {_s['at_car_mean']:+.3f} m. Plant constants and the command interface (mpc_output_units, "
                            f"mpc_plant_leff_m, mpc_actuator_gain_ratio, mpc_ff_decomposition_actuator_consistent), not a gain."
                        ),
                    })
            except Exception as _pgexc:
                logger.warning("lmpc_model_gain_mismatch detector failed: %r", _pgexc)

            # 9f. LMPC HEADING STATE CARRIES THE BODY SLIP (T-GT-HEADING-IS-BODY-NOT-COURSE, 2026-11-10): the kinematic model's ψ is the
            # course; the body heading sits a sideslip β off the travel direction on arcs and the QP corrects β as a constant error.
            try:
                from tools.lmpc_plant_gain import arc_plant_gain as _arc_plant_gain2, HEADING_SLIP_BAND_DEG as _HSB
                _pgr2 = _arc_plant_gain2(f)
                for _s in _pgr2.get("stretches", []):
                    _d = _s.get("qp_heading_minus_course_deg", float("nan"))
                    if not (_d == _d) or abs(_d) <= _HSB:
                        continue
                    issues.append({
                        "frame": int(_s["frame_start"]),
                        "type": "lmpc_heading_body_slip",
                        "severity": "medium",
                        "message": (
                            f"LMPC heading state carries the body slip over {_s['t0_s']:.0f}–{_s['t1_s']:.0f} s ({_s['speed_mps']:.1f} m/s, κ {_s['kappa_map']:.4f}): "
                            f"ψ_qp {_s['heading_bias_deg']:+.2f}° vs course − road {_s['travel_minus_road_deg']:+.3f}° (body − travel {_s['body_slip_deg']:+.2f}°); "
                            f"the car sits at {_s['at_car_mean']:+.3f} m. The kinematic model's ψ is the velocity direction — mpc_heading_error_source "
                            f"({_pgr2.get('heading_source')}), never q_heading."
                        ),
                    })
            except Exception as _pgexc2:
                logger.warning("lmpc_heading_body_slip detector failed: %r", _pgexc2)

            # 9g. LMPC HEADING STATE REMEMBERS A TIGHT ARC'S SLIP AFTER THE EXIT (T-LMPC-HEADING-SLIP-MEMORY-AT-ARC-EXIT, 2026-11-11).
            try:
                from tools.lmpc_plant_gain import arc_exit_state_errors as _aese, ARC_EXIT_STATE_ERROR_WARN_DEG as _aew
                _ae = _aese(f)
                for _e in _ae.get("exits", []):
                    if _e["error_deg"] <= _aew:
                        continue
                    issues.append({
                        "frame": int(_e["frame_start"]), "type": "lmpc_heading_arc_exit_memory", "severity": "medium",
                        "description": (f"LMPC heading state {_e['error_deg']:.2f}° off the body heading for 3 s after the arc exit at {_e['t0_s']:.1f} s "
                                        f"(max {_e['max_error_deg']:.2f}°) — the slow-sideslip filter remembers the arc's steady slip; "
                                        f"mpc_heading_slip_steady_model kappa_scheduled, never q_heading (T-LMPC-HEADING-SLIP-MEMORY-AT-ARC-EXIT)."),
                        "fields": {"error_deg": float(_e["error_deg"]), "state_source": _ae.get("state_source")},
                        "root_cause": "lmpc_heading_slip_memory",
                    })
            except Exception as _aeexc:
                logger.warning("lmpc_heading_arc_exit_memory detector failed: %r", _aeexc)

            # 10. GT BOUNDARY SANITY (Step 3D)
            # Unity GroundTruthReporter can produce corrupt boundary values (5000+ m).
            # Flag frames where GT boundaries are implausible.
            for gt_key in ("vehicle/gt_left_boundary", "vehicle/gt_right_boundary",
                           "vehicle/groundTruthLeftBoundary", "vehicle/groundTruthRightBoundary"):
                if gt_key in f:
                    gt_vals = np.array(f[gt_key][:num_frames])
                    corrupt = np.where(np.abs(gt_vals) > 50.0)[0]
                    for fr in corrupt[:10]:
                        issues.append({
                            "frame": int(fr),
                            "type": "gt_boundary_corrupt",
                            "severity": "critical",
                            "message": (
                                f"GT boundary '{gt_key.split('/')[-1]}' = {gt_vals[fr]:.1f}m "
                                f"(|value| > 50m — likely corrupt)"
                            ),
                        })

            # ── Section 11: CURVE LATE TURN-IN / LOOKAHEAD FLOOR RESCUE (Step 4) ──
            la_arr = np.array(f["control/pp_lookahead_distance"][:num_frames]) \
                if "control/pp_lookahead_distance" in f else None
            kappa_arr = np.array(f["control/curvature_primary_abs"][:num_frames]) \
                if "control/curvature_primary_abs" in f else None
            if la_arr is not None and kappa_arr is not None:
                min_len = min(len(la_arr), len(kappa_arr), num_frames)
                la_arr = la_arr[:min_len]
                kappa_arr = kappa_arr[:min_len]
                in_curve = kappa_arr > 0.005
                if len(la_arr) > 1:
                    la_diff = np.diff(la_arr)
                    # Floor rescue: lookahead drops >2m in one frame while in a curve
                    rescue_frames = np.where((la_diff < -2.0) & in_curve[1:])[0]
                    if len(rescue_frames) >= 2:
                        for fr in rescue_frames[:20]:
                            issues.append({
                                "frame": int(fr),
                                "type": "curve_late_turn_in",
                                "severity": "medium",
                                "message": (
                                    f"Lookahead floor rescue at curve onset: "
                                    f"Δlookahead={la_diff[fr]:.1f}m, "
                                    f"κ={kappa_arr[fr+1]:.4f}. "
                                    f"COMMIT phase firing late — raise "
                                    f"curve_local_commit_distance_ready_m or "
                                    f"enable curve_auto_derive."
                                ),
                            })

            # ── Section 11b: FLOOR-CURVATURE MISMATCH (physics PP floor) ──
            floor_active_key = "control/pp_curve_local_floor_active"
            if floor_active_key in f and "control/curvature_primary_abs" in f:
                _floor_active = np.array(f[floor_active_key][:num_frames], dtype=np.float64)
                _kappa_abs = np.array(f["control/curvature_primary_abs"][:num_frames], dtype=np.float64)
                min_len = min(len(_floor_active), len(_kappa_abs), num_frames)
                _floor_active = _floor_active[:min_len]
                _kappa_abs = _kappa_abs[:min_len]
                mismatch_mask = (_floor_active > 0.5) & (np.abs(_kappa_abs) < 0.002)
                mismatch_frames = np.where(mismatch_mask)[0]
                if len(mismatch_frames) >= 2:
                    for fr in mismatch_frames[:20]:
                        issues.append({
                            "frame": int(fr),
                            "type": "floor_curvature_mismatch",
                            "severity": "low",
                            "message": (
                                f"Floor formula curvature mismatch: floor binding "
                                f"but κ={_kappa_abs[fr]:.4f} (nearly straight) — "
                                f"curvature preview may be lagging"
                            ),
                        })

            # ── Section 12: TIRE ESTIMATION FAILURE MODES (dynamic bicycle MPC) ──
            if "control/mpc_dynamic_model_active" in f:
                dyn_active = np.array(f["control/mpc_dynamic_model_active"][:num_frames], dtype=np.float64)
                dyn_mask = dyn_active > 0.5

                # 12a. tire_saturation: slip angle exceeds linear range
                slip_front = (
                    np.array(f["control/mpc_tire_slip_angle_front"][:num_frames], dtype=np.float64)
                    if "control/mpc_tire_slip_angle_front" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                slip_rear = (
                    np.array(f["control/mpc_tire_slip_angle_rear"][:num_frames], dtype=np.float64)
                    if "control/mpc_tire_slip_angle_rear" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                tire_sat_mask = dyn_mask & (
                    (np.abs(slip_front) > TIRE_SLIP_ANGLE_SATURATION_RAD)
                    | (np.abs(slip_rear) > TIRE_SLIP_ANGLE_SATURATION_RAD)
                )
                min_event_len = 5
                event_start = None
                run_len = 0
                for frame_idx in range(num_frames):
                    if tire_sat_mask[frame_idx]:
                        if run_len == 0:
                            event_start = frame_idx
                        run_len += 1
                    else:
                        if run_len >= min_event_len and event_start is not None:
                            event_end = frame_idx - 1
                            issues.append({
                                "issue_id": "tire_saturation",
                                "frame": int(event_start),
                                "end_frame": int(event_end),
                                "type": "tire_saturation",
                                "severity": "high" if run_len >= 20 else "medium",
                                "description": (
                                    f"Tire saturation for {run_len} frames: "
                                    f"|slip_f| p95={_finite_percentile(np.abs(slip_front[event_start:frame_idx]), 95):.4f} rad, "
                                    f"|slip_r| p95={_finite_percentile(np.abs(slip_rear[event_start:frame_idx]), 95):.4f} rad "
                                    f"(threshold={TIRE_SLIP_ANGLE_SATURATION_RAD:.3f} rad)."
                                ),
                                "duration": int(run_len),
                            })
                        event_start = None
                        run_len = 0
                if run_len >= min_event_len and event_start is not None:
                    event_end = int(num_frames - 1)
                    issues.append({
                        "issue_id": "tire_saturation",
                        "frame": int(event_start),
                        "end_frame": event_end,
                        "type": "tire_saturation",
                        "severity": "high" if run_len >= 20 else "medium",
                        "description": (
                            f"Tire saturation for {run_len} frames: "
                            f"|slip_f| p95={_finite_percentile(np.abs(slip_front[event_start:num_frames]), 95):.4f} rad, "
                            f"|slip_r| p95={_finite_percentile(np.abs(slip_rear[event_start:num_frames]), 95):.4f} rad "
                            f"(threshold={TIRE_SLIP_ANGLE_SATURATION_RAD:.3f} rad)."
                        ),
                        "duration": int(run_len),
                    })

                # 12b. tire_ekf_divergence: EKF innovation exceeds threshold
                ekf_innov = (
                    np.array(f["control/mpc_tire_ekf_innovation"][:num_frames], dtype=np.float64)
                    if "control/mpc_tire_ekf_innovation" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                ekf_div_mask = dyn_mask & (np.abs(ekf_innov) > TIRE_EKF_INNOVATION_DIVERGENCE)
                min_event_len = 10
                event_start = None
                run_len = 0
                for frame_idx in range(num_frames):
                    if ekf_div_mask[frame_idx]:
                        if run_len == 0:
                            event_start = frame_idx
                        run_len += 1
                    else:
                        if run_len >= min_event_len and event_start is not None:
                            event_end = frame_idx - 1
                            issues.append({
                                "issue_id": "tire_ekf_divergence",
                                "frame": int(event_start),
                                "end_frame": int(event_end),
                                "type": "tire_ekf_divergence",
                                "severity": "high",
                                "description": (
                                    f"EKF tire estimation diverging for {run_len} frames: "
                                    f"|innovation| p95={_finite_percentile(np.abs(ekf_innov[event_start:frame_idx]), 95):.4f} rad/s "
                                    f"(threshold={TIRE_EKF_INNOVATION_DIVERGENCE:.3f} rad/s)."
                                ),
                                "duration": int(run_len),
                            })
                        event_start = None
                        run_len = 0
                if run_len >= min_event_len and event_start is not None:
                    event_end = int(num_frames - 1)
                    issues.append({
                        "issue_id": "tire_ekf_divergence",
                        "frame": int(event_start),
                        "end_frame": event_end,
                        "type": "tire_ekf_divergence",
                        "severity": "high",
                        "description": (
                            f"EKF tire estimation diverging for {run_len} frames: "
                            f"|innovation| p95={_finite_percentile(np.abs(ekf_innov[event_start:num_frames]), 95):.4f} rad/s "
                            f"(threshold={TIRE_EKF_INNOVATION_DIVERGENCE:.3f} rad/s)."
                        ),
                        "duration": int(run_len),
                    })

                # 12c. tire_stiffness_at_bounds: C_f or C_r railed at safety clamp
                tire_cf = (
                    np.array(f["control/mpc_tire_cf"][:num_frames], dtype=np.float64)
                    if "control/mpc_tire_cf" in f
                    else np.full(num_frames, 40000.0, dtype=np.float64)
                )
                tire_cr = (
                    np.array(f["control/mpc_tire_cr"][:num_frames], dtype=np.float64)
                    if "control/mpc_tire_cr" in f
                    else np.full(num_frames, 40000.0, dtype=np.float64)
                )
                stiffness_bounds_mask = dyn_mask & (
                    (tire_cf <= TIRE_CF_BOUNDS_MIN + 1)
                    | (tire_cf >= TIRE_CF_BOUNDS_MAX - 1)
                    | (tire_cr <= TIRE_CR_BOUNDS_MIN + 1)
                    | (tire_cr >= TIRE_CR_BOUNDS_MAX - 1)
                )
                min_event_len = 50
                event_start = None
                run_len = 0
                for frame_idx in range(num_frames):
                    if stiffness_bounds_mask[frame_idx]:
                        if run_len == 0:
                            event_start = frame_idx
                        run_len += 1
                    else:
                        if run_len >= min_event_len and event_start is not None:
                            event_end = frame_idx - 1
                            issues.append({
                                "issue_id": "tire_stiffness_at_bounds",
                                "frame": int(event_start),
                                "end_frame": int(event_end),
                                "type": "tire_stiffness_at_bounds",
                                "severity": "medium",
                                "description": (
                                    f"Tire stiffness at safety bounds for {run_len} frames: "
                                    f"C_f range=[{tire_cf[event_start:frame_idx].min():.0f}, {tire_cf[event_start:frame_idx].max():.0f}] N/rad, "
                                    f"C_r range=[{tire_cr[event_start:frame_idx].min():.0f}, {tire_cr[event_start:frame_idx].max():.0f}] N/rad "
                                    f"(bounds=[{TIRE_CF_BOUNDS_MIN:.0f}, {TIRE_CF_BOUNDS_MAX:.0f}])."
                                ),
                                "duration": int(run_len),
                            })
                        event_start = None
                        run_len = 0
                if run_len >= min_event_len and event_start is not None:
                    event_end = int(num_frames - 1)
                    issues.append({
                        "issue_id": "tire_stiffness_at_bounds",
                        "frame": int(event_start),
                        "end_frame": event_end,
                        "type": "tire_stiffness_at_bounds",
                        "severity": "medium",
                        "description": (
                            f"Tire stiffness at safety bounds for {run_len} frames: "
                            f"C_f range=[{tire_cf[event_start:num_frames].min():.0f}, {tire_cf[event_start:num_frames].max():.0f}] N/rad, "
                            f"C_r range=[{tire_cr[event_start:num_frames].min():.0f}, {tire_cr[event_start:num_frames].max():.0f}] N/rad "
                            f"(bounds=[{TIRE_CF_BOUNDS_MIN:.0f}, {TIRE_CF_BOUNDS_MAX:.0f}])."
                        ),
                        "duration": int(run_len),
                    })

                # 12d. tire_understeer_anomaly: understeer gradient exceeds threshold
                understeer_grad = (
                    np.array(f["control/mpc_tire_understeer_gradient"][:num_frames], dtype=np.float64)
                    if "control/mpc_tire_understeer_gradient" in f
                    else np.zeros(num_frames, dtype=np.float64)
                )
                us_anomaly_mask = dyn_mask & (understeer_grad > TIRE_UNDERSTEER_GRADIENT_MAX)
                min_event_len = 30
                event_start = None
                run_len = 0
                for frame_idx in range(num_frames):
                    if us_anomaly_mask[frame_idx]:
                        if run_len == 0:
                            event_start = frame_idx
                        run_len += 1
                    else:
                        if run_len >= min_event_len and event_start is not None:
                            event_end = frame_idx - 1
                            issues.append({
                                "issue_id": "tire_understeer_anomaly",
                                "frame": int(event_start),
                                "end_frame": int(event_end),
                                "type": "tire_understeer_anomaly",
                                "severity": "medium",
                                "description": (
                                    f"Anomalous understeer gradient for {run_len} frames: "
                                    f"K_us p95={_finite_percentile(understeer_grad[event_start:frame_idx], 95):.5f} rad/(m/s²) "
                                    f"(threshold={TIRE_UNDERSTEER_GRADIENT_MAX:.3f})."
                                ),
                                "duration": int(run_len),
                            })
                        event_start = None
                        run_len = 0
                if run_len >= min_event_len and event_start is not None:
                    event_end = int(num_frames - 1)
                    issues.append({
                        "issue_id": "tire_understeer_anomaly",
                        "frame": int(event_start),
                        "end_frame": event_end,
                        "type": "tire_understeer_anomaly",
                        "severity": "medium",
                        "description": (
                            f"Anomalous understeer gradient for {run_len} frames: "
                            f"K_us p95={_finite_percentile(understeer_grad[event_start:num_frames], 95):.5f} rad/(m/s²) "
                            f"(threshold={TIRE_UNDERSTEER_GRADIENT_MAX:.3f})."
                        ),
                        "duration": int(run_len),
                    })

            # Steering profile reversal tracking
            if "control/pp_profile_reversal_urgency" in f:
                _rev_urgency = f["control/pp_profile_reversal_urgency"]
                _rev_detected = f["control/pp_profile_reversal_detected"]
                for frame_idx in range(num_frames):
                    if (float(_rev_detected[frame_idx]) > 0.5
                            and float(_rev_urgency[frame_idx]) > 0.8):
                        issues.append({
                            "frame": int(frame_idx),
                            "type": "steering_profile_reversal_slow",
                            "severity": "medium",
                            "description": (
                                f"Steering profile reversal urgency "
                                f"{float(_rev_urgency[frame_idx]):.2f} > 0.8"
                            ),
                            "urgency": float(_rev_urgency[frame_idx]),
                        })

            # 10. ACC ISSUES (guarded on acc_active field presence and min activity)
            if 'vehicle/acc_active' in f:
                acc_active_raw = np.array(f['vehicle/acc_active'][:num_frames], dtype=float)
                acc_active_pct = float(np.mean(acc_active_raw > 0.5))
                if acc_active_pct >= ACC_MIN_ACTIVE_FRAME_RATE:
                    acc_mask = acc_active_raw > 0.5

                    dist_arr_raw = (
                        np.array(f['vehicle/radar_fwd_distance_m'][:num_frames], dtype=float)
                        if 'vehicle/radar_fwd_distance_m' in f
                        else None
                    )
                    detected_arr_raw = (
                        np.array(f['vehicle/radar_fwd_detected'][:num_frames], dtype=float)
                        if 'vehicle/radar_fwd_detected' in f
                        else None
                    )
                    ttc_arr_raw = (
                        np.array(f['vehicle/acc_ttc_s'][:num_frames], dtype=float)
                        if 'vehicle/acc_ttc_s' in f
                        else None
                    )
                    gap_error_arr_raw = (
                        np.array(f['vehicle/acc_gap_error_m'][:num_frames], dtype=float)
                        if 'vehicle/acc_gap_error_m' in f
                        else None
                    )

                    # acc_collision: distance < 0
                    if dist_arr_raw is not None:
                        collision_frames = np.where(dist_arr_raw < 0.0)[0]
                        for fr in collision_frames[:20]:
                            issues.append({
                                "frame": int(fr),
                                "type": "acc_collision",
                                "severity": "critical",
                                "description": (
                                    f"ACC collision: radar_fwd_distance_m={dist_arr_raw[fr]:.3f}m < 0."
                                ),
                                "fields": {"radar_fwd_distance_m": float(dist_arr_raw[fr])},
                            })

                    # acc_ttc_critical: TTC < 1.5s while ACC active
                    if ttc_arr_raw is not None:
                        ttc_critical_frames = np.where(
                            acc_mask & (ttc_arr_raw < ACC_TTC_CRITICAL_S) & np.isfinite(ttc_arr_raw)
                        )[0]
                        for fr in ttc_critical_frames[:20]:
                            issues.append({
                                "frame": int(fr),
                                "type": "acc_ttc_critical",
                                "severity": "critical",
                                "description": (
                                    f"ACC TTC critical: {ttc_arr_raw[fr]:.2f}s < {ACC_TTC_CRITICAL_S}s "
                                    f"(e-stop threshold). Distance={dist_arr_raw[fr]:.1f}m "
                                    f"if available."
                                    if dist_arr_raw is not None else
                                    f"ACC TTC critical: {ttc_arr_raw[fr]:.2f}s < {ACC_TTC_CRITICAL_S}s."
                                ),
                                "fields": {
                                    "acc_ttc_s": float(ttc_arr_raw[fr]),
                                    "acc_active": float(acc_active_raw[fr]),
                                },
                            })

                    # acc_near_miss: 0 < distance < 2.0m while ACC active
                    if dist_arr_raw is not None:
                        near_miss_frames = np.where(
                            acc_mask & (dist_arr_raw > 0.0) & (dist_arr_raw < ACC_NEAR_MISS_GAP_M)
                        )[0]
                        for fr in near_miss_frames[:20]:
                            issues.append({
                                "frame": int(fr),
                                "type": "acc_near_miss",
                                "severity": "warning",
                                "description": (
                                    f"ACC near-miss: gap={dist_arr_raw[fr]:.2f}m < "
                                    f"{ACC_NEAR_MISS_GAP_M}m (minimum gap)."
                                ),
                                "fields": {"radar_fwd_distance_m": float(dist_arr_raw[fr])},
                            })

                    # acc_ttc_warning_zone: 1.5 <= TTC < 2.5s
                    if ttc_arr_raw is not None:
                        ttc_warn_frames = np.where(
                            acc_mask
                            & (ttc_arr_raw >= ACC_TTC_CRITICAL_S)
                            & (ttc_arr_raw < ACC_TTC_WARNING_S)
                            & np.isfinite(ttc_arr_raw)
                        )[0]
                        for fr in ttc_warn_frames[:30]:
                            issues.append({
                                "frame": int(fr),
                                "type": "acc_ttc_warning_zone",
                                "severity": "warning",
                                "description": (
                                    f"ACC TTC warning zone: {ttc_arr_raw[fr]:.2f}s "
                                    f"(threshold: {ACC_TTC_CRITICAL_S}–{ACC_TTC_WARNING_S}s)."
                                ),
                                "fields": {"acc_ttc_s": float(ttc_arr_raw[fr])},
                            })

                    # acc_detection_loss_sustained: ≥ 10 consecutive no-detect frames
                    if detected_arr_raw is not None:
                        no_detect = detected_arr_raw < 0.5
                        run_len_d = 0
                        for fi, nd in enumerate(no_detect):
                            if nd:
                                run_len_d += 1
                                if run_len_d == 10:
                                    issues.append({
                                        "frame": int(fi - 9),
                                        "type": "acc_detection_loss_sustained",
                                        "severity": "warning",
                                        "description": (
                                            "ACC sustained detection loss: ≥10 consecutive "
                                            "no-detect frames starting here."
                                        ),
                                        "fields": {"radar_fwd_detected": 0.0},
                                    })
                            else:
                                run_len_d = 0

                    # acc_jerk_spike: |jerk| in ACC-active frame > 2 × gate (8.0 m/s³)
                    if gap_error_arr_raw is not None and 'vehicle/speed' in f:
                        spd_arr = np.array(f['vehicle/speed'][:num_frames], dtype=float)
                        jerk_gate_2x = ACC_JERK_P95_GATE_MPS3 * 2.0
                        dt_nom = 1.0 / 30.0
                        if len(spd_arr) > 2:
                            acc_arr = np.diff(spd_arr) / dt_nom
                            jerk_arr = np.abs(np.diff(acc_arr) / dt_nom)
                            jerk_frame_idx = np.arange(2, num_frames)[:len(jerk_arr)]
                            for ji, fr in enumerate(jerk_frame_idx):
                                if acc_mask[fr] and ji < len(jerk_arr) and jerk_arr[ji] > jerk_gate_2x:
                                    issues.append({
                                        "frame": int(fr),
                                        "type": "acc_jerk_spike",
                                        "severity": "warning",
                                        "description": (
                                            f"ACC jerk spike: {jerk_arr[ji]:.1f} m/s³ > "
                                            f"{jerk_gate_2x:.1f} m/s³ (2× gate)."
                                        ),
                                        "fields": {"jerk_mps3": float(jerk_arr[ji])},
                                    })

            # ── Brake actuator step response (T-ACC-BRAKE-ACTUATOR-SATURATION, 2026-11-04) ─────────────────
            # A small brake request (≤ 0.10, throttle off) followed by ≤ −2 m/s² is the PLANT's step response, not a
            # controller event; one issue per onset so a 50-dip run reads as 50 issues, not 500.
            if 'vehicle/speed' in f and ('vehicle/brake_torque' in f or 'control/brake' in f):
                try:
                    from tools.actuator_map import brake_input_arrays, step_frames_mask
                except ImportError:  # pragma: no cover
                    from actuator_map import brake_input_arrays, step_frames_mask  # type: ignore
                try:
                    _tkey = next((k for k in ('vehicle/unity_time', 'vehicle/timestamps', 'vehicle/timestamp') if k in f), None)
                    if _tkey is not None:
                        _spd = np.array(f['vehicle/speed'][:num_frames], dtype=float)
                        _tm = np.array(f[_tkey][:num_frames], dtype=float)
                        _brk, _bsrc = brake_input_arrays(f, num_frames)
                        _thr = np.array(f['control/throttle'][:num_frames], dtype=float) if 'control/throttle' in f else None
                        _mask = step_frames_mask(_spd, _tm, _brk, _thr)
                        _onsets = np.where(_mask[1:] & ~_mask[:-1])[0] + 1
                        if _mask.size and _mask[0]:
                            _onsets = np.concatenate(([0], _onsets))
                        _acc = np.full(len(_spd), np.nan)
                        _dt = np.diff(_tm[:len(_spd)]); _good = _dt > 1e-3
                        _acc[:-1][_good] = np.diff(_spd)[_good] / _dt[_good]
                        for _fr in _onsets:
                            _fr = int(_fr)
                            issues.append({
                                "frame": _fr,
                                "type": "plant_actuator_nonlinearity",
                                "severity": "warning",
                                "description": (
                                    f"Brake {float(_brk[_fr]):.3f} delivered {float(_acc[_fr]):.1f} m/s² at "
                                    f"{float(_spd[_fr]):.1f} m/s — plant step response (contract −5·b = "
                                    f"{-5.0 * float(_brk[_fr]):.2f}). T-ACC-BRAKE-ACTUATOR-SATURATION; fix the plant, not the controller."
                                ),
                                "fields": {"brake_input": float(_brk[_fr]), "measured_accel_mps2": float(_acc[_fr]),
                                           "speed_mps": float(_spd[_fr]), "brake_source": _bsrc},
                                "root_cause": "brake_actuator_step_response",
                            })
                except Exception as _bexc:  # report, never hide (feedback_diagnostic_backend_swallowed_exceptions)
                    logger.warning("plant_actuator_nonlinearity detector failed: %r", _bexc)

            # ── Inner-loop measurement mismatch / throttle into a decelerating lead ───────────────────────
            # (T-ACC-G2-APPROACH-AUTHORITY-UNMASKED, 2026-11-04). The accel-tracking PID read ≈ 4.6× the true acceleration and
            # pushed back against its own braking; the visible symptom is throttle while IDM asks to brake.
            if 'vehicle/speed' in f and 'vehicle/acc_idm_accel_mps2' in f and 'vehicle/acc_active' in f:
                try:
                    from tools.longitudinal_delivery import mismatch_runs, throttle_into_lead_onsets, smoothed_accel
                except ImportError:  # pragma: no cover
                    from longitudinal_delivery import mismatch_runs, throttle_into_lead_onsets, smoothed_accel  # type: ignore
                try:
                    _tkey = next((k for k in ('vehicle/unity_time', 'vehicle/timestamps', 'vehicle/timestamp') if k in f), None)
                    if _tkey is not None:
                        _spd = np.array(f['vehicle/speed'][:num_frames], dtype=float)
                        _tm = np.array(f[_tkey][:num_frames], dtype=float)
                        _idm = np.array(f['vehicle/acc_idm_accel_mps2'][:num_frames], dtype=float)
                        _act = np.array(f['vehicle/acc_active'][:num_frames], dtype=float)
                        _thr = np.array(f['control/throttle'][:num_frames], dtype=float) if 'control/throttle' in f else None
                        _pm = (np.array(f['control/longitudinal_accel_tracking_measured_mps2'][:num_frames], dtype=float)
                               if 'control/longitudinal_accel_tracking_measured_mps2' in f else None)
                        _runs = mismatch_runs(_pm, _spd, _tm) if _pm is not None else []
                        _acc = smoothed_accel(_spd, _tm)
                        for _s0, _e0 in _runs:
                            _sel = slice(_s0, _e0 + 1)
                            _ratio = float(np.median(_pm[_sel] / _acc[_sel]))
                            issues.append({
                                "frame": int(_s0), "end_frame": int(_e0),
                                "type": "inner_loop_measurement_mismatch",
                                "severity": "warning",
                                "description": (f"Accel-tracking PID measured {_ratio:.1f}× the true acceleration for {_e0 - _s0 + 1} frames "
                                                f"(cross-filter formula ≈ 4.6×). The inner loop fights its own braking — "
                                                f"accel_tracking_measured_accel_source, not the gains. T-ACC-G2-APPROACH-AUTHORITY-UNMASKED."),
                                "fields": {"ratio_p50": _ratio, "frames": int(_e0 - _s0 + 1)},
                                "root_cause": "accel_tracking_cross_filter_measurement",
                            })
                        if _thr is not None:
                            for _fr in throttle_into_lead_onsets(_thr, _idm, _act):
                                _fr = int(_fr)
                                issues.append({
                                    "frame": _fr,
                                    "type": "throttle_into_decelerating_lead",
                                    "severity": "warning",
                                    "description": (f"Throttle {float(_thr[_fr]):.2f} while IDM asks {float(_idm[_fr]):.2f} m/s² at "
                                                    f"{float(_spd[_fr]):.1f} m/s — the stack accelerates toward a braking lead."),
                                    "fields": {"throttle": float(_thr[_fr]), "idm_accel_mps2": float(_idm[_fr]), "speed_mps": float(_spd[_fr])},
                                    "root_cause": "accel_tracking_push_back" if _runs else "unexplained",
                                })
                except Exception as _lexc:  # report, never hide
                    logger.warning("inner_loop_measurement detector failed: %r", _lexc)

            # ── Speed-hold shortfall (T-LONG-ARC-SPEED-SHORTFALL, 2026-11-07) ──────────────────────────────────
            # On planner-owned steady frames the car should hold target_speed_final. Until 11-07 the planner never
            # re-closed on the car and the controller's speed bias sat under its deadband; the visible symptom is a
            # sustained |v − target| > 0.1 m/s with the command inside the deadband. One issue per run of ≥ 3 s.
            if 'control/target_speed_final' in f and 'control/speed_owner_binding' in f and 'control/longitudinal_accel_cmd_raw' in f:
                try:
                    from tools.longitudinal_delivery import HOLD_JUDGED_OWNERS, HOLD_ERR_MIN_MPS, HOLD_DEADBAND_MPS2, HOLD_STEADY_TARGET_RATE
                except ImportError:  # pragma: no cover
                    from longitudinal_delivery import HOLD_JUDGED_OWNERS, HOLD_ERR_MIN_MPS, HOLD_DEADBAND_MPS2, HOLD_STEADY_TARGET_RATE  # type: ignore
                try:
                    _spd = np.array(f['vehicle/speed'][:num_frames], dtype=float)
                    _tgt = np.array(f['control/target_speed_final'][:num_frames], dtype=float)
                    _cmd = np.array(f['control/longitudinal_accel_cmd_raw'][:num_frames], dtype=float)
                    _own = np.array([o.decode() if isinstance(o, (bytes, np.bytes_)) else str(o) for o in f['control/speed_owner_binding'][:num_frames]])
                    _accact = np.array(f['vehicle/acc_active'][:num_frames], dtype=float) if 'vehicle/acc_active' in f else np.zeros(len(_spd))
                    _n = min(len(_spd), len(_tgt), len(_cmd), len(_own), len(_accact))
                    # Hold target is min(target, posted limit) — the scorer's quantity (T-LONG-POSTED-LIMIT-NOT-IN-TARGET, 2026-11-08)
                    if 'vehicle/speed_limit' in f:
                        _plim = np.array(f['vehicle/speed_limit'][:num_frames], dtype=float)
                        _nl = min(_n, len(_plim))
                        _usel = np.isfinite(_plim[:_nl]) & (_plim[:_nl] > 0.1) & (_plim[:_nl] < _tgt[:_nl])
                        _tgt = _tgt.copy(); _tgt[:_nl] = np.where(_usel, _plim[:_nl], _tgt[:_nl])
                    _steady = (np.isin(_own[:_n], HOLD_JUDGED_OWNERS) & (_spd[:_n] > 1.0) & (_accact[:_n] < 0.5)   # posted_limit frames: plant-held, not judged
                               & (np.abs(np.gradient(np.nan_to_num(_tgt[:_n]))) < HOLD_STEADY_TARGET_RATE))
                    _err = _spd[:_n] - _tgt[:_n]
                    _bad = _steady & (np.abs(_err) > HOLD_ERR_MIN_MPS) & (np.abs(_cmd[:_n]) < HOLD_DEADBAND_MPS2)
                    _tk = next((k for k in ('vehicle/unity_time', 'vehicle/timestamps') if k in f), None)
                    _tt = np.array(f[_tk][:_n], dtype=float) if _tk else np.arange(_n) * 0.05
                    _run_min_frames = 60
                    _i = 0
                    while _i < _n:
                        if _bad[_i]:
                            _j = _i
                            while _j + 1 < _n and _bad[_j + 1]:
                                _j += 1
                            if _j - _i + 1 >= _run_min_frames:
                                _sel = slice(_i, _j + 1)
                                _me = float(np.median(_err[_sel]))
                                issues.append({
                                    "frame": int(_i), "end_frame": int(_j),
                                    "type": "speed_hold_shortfall",
                                    "severity": "warning",
                                    "description": (f"Car held {_me:+.2f} m/s off the planner's target for {_tt[_j] - _tt[_i]:.1f} s "
                                                    f"(owner {_own[_i]}) with the accel command inside the {HOLD_DEADBAND_MPS2:.2f} m/s² deadband — "
                                                    f"the outer speed loop has no authority (speed_loop_mode). T-LONG-ARC-SPEED-SHORTFALL."),
                                    "fields": {"err_median_mps": _me, "frames": int(_j - _i + 1), "owner": str(_own[_i])},
                                    "root_cause": "outer_speed_loop_inactive",
                                })
                            _i = _j + 1
                        else:
                            _i += 1
                except Exception as _hexc:  # report, never hide
                    logger.warning("speed_hold_shortfall detector failed: %r", _hexc)

            # ── Posted limit not in the owner chain (T-LONG-POSTED-LIMIT-NOT-IN-TARGET, 2026-11-08) ──────────────────
            # target_speed_final above vehicle/speed_limit for ≥ 3 s while planner-owned: the stack commands the config target
            # and Unity's CarController clamp holds the car at the posted limit (hairpin straights: 12.0 vs 6.71).
            if 'control/target_speed_final' in f and 'vehicle/speed_limit' in f:
                try:
                    from tools.longitudinal_delivery import POSTED_LIMIT_UNBOUND_TOL_MPS as _PL_TOL
                except ImportError:  # pragma: no cover
                    from longitudinal_delivery import POSTED_LIMIT_UNBOUND_TOL_MPS as _PL_TOL  # type: ignore
                try:
                    _spd = np.array(f['vehicle/speed'][:num_frames], dtype=float)
                    _tgt = np.array(f['control/target_speed_final'][:num_frames], dtype=float)
                    _plim = np.array(f['vehicle/speed_limit'][:num_frames], dtype=float)
                    _accact = np.array(f['vehicle/acc_active'][:num_frames], dtype=float) if 'vehicle/acc_active' in f else np.zeros(len(_spd))
                    _n = min(len(_spd), len(_tgt), len(_plim), len(_accact))
                    _bad = ((_spd[:_n] > 1.0) & (_accact[:_n] < 0.5) & np.isfinite(_plim[:_n]) & (_plim[:_n] > 0.1)
                            & (_tgt[:_n] > _plim[:_n] + _PL_TOL))
                    _tk = next((k for k in ('vehicle/unity_time', 'vehicle/timestamps') if k in f), None)
                    _tt = np.array(f[_tk][:_n], dtype=float) if _tk else np.arange(_n) * 0.05
                    _i = 0
                    while _i < _n:
                        if _bad[_i]:
                            _j = _i
                            while _j + 1 < _n and _bad[_j + 1]:
                                _j += 1
                            if _tt[_j] - _tt[_i] >= 3.0:
                                _sel = slice(_i, _j + 1)
                                issues.append({
                                    "frame": int(_i), "end_frame": int(_j),
                                    "type": "posted_limit_unbound",
                                    "severity": "warning",
                                    "description": (f"target_speed_final {float(np.median(_tgt[_sel])):.1f} m/s sat above the posted limit "
                                                    f"{float(np.median(_plim[_sel])):.2f} m/s for {_tt[_j] - _tt[_i]:.1f} s — the owner chain did not bind "
                                                    f"the posted limit; Unity's clamp held the car (speed {float(np.median(_spd[_sel])):.2f}). "
                                                    f"T-LONG-POSTED-LIMIT-NOT-IN-TARGET."),
                                    "fields": {"target_median_mps": float(np.median(_tgt[_sel])), "posted_limit_mps": float(np.median(_plim[_sel])),
                                               "speed_median_mps": float(np.median(_spd[_sel])), "frames": int(_j - _i + 1)},
                                    "root_cause": "posted_limit_not_in_owner_chain",
                                })
                            _i = _j + 1
                        else:
                            _i += 1
                except Exception as _plexc:  # report, never hide
                    logger.warning("posted_limit_unbound detector failed: %r", _plexc)

            # ── Unity speed-prevention band attenuating the throttle near the posted limit (T-UNITY-SPEED-PREVENTION-BAND) ──
            # Plant, not controller: throttle_effective < 0.5 × throttle for ≥ 2 s while v/limit > 0.90. Absent field = legacy player (silent).
            if 'vehicle/throttle_effective' in f and 'vehicle/speed_limit' in f and 'control/throttle' in f:
                try:
                    _spd = np.array(f['vehicle/speed'][:num_frames], dtype=float)
                    _plim = np.array(f['vehicle/speed_limit'][:num_frames], dtype=float)
                    _thr = np.array(f['control/throttle'][:num_frames], dtype=float)
                    _eff = np.array(f['vehicle/throttle_effective'][:num_frames], dtype=float)
                    _n = min(len(_spd), len(_plim), len(_thr), len(_eff))
                    _bad = (np.isfinite(_eff[:_n]) & (_plim[:_n] > 0.1) & (_spd[:_n] > 1.0) & (_spd[:_n] / np.where(_plim[:_n] > 0.1, _plim[:_n], np.nan) > 0.90)
                            & (_thr[:_n] > 0.02) & (_eff[:_n] < 0.5 * _thr[:_n]))
                    _tk = next((k for k in ('vehicle/unity_time', 'vehicle/timestamps') if k in f), None)
                    _tt = np.array(f[_tk][:_n], dtype=float) if _tk else np.arange(_n) * 0.05
                    _i = 0
                    while _i < _n:
                        if _bad[_i]:
                            _j = _i
                            while _j + 1 < _n and _bad[_j + 1]:
                                _j += 1
                            if _tt[_j] - _tt[_i] >= 2.0:
                                _sel = slice(_i, _j + 1)
                                issues.append({
                                    "frame": int(_i), "end_frame": int(_j),
                                    "type": "throttle_attenuated_near_limit",
                                    "severity": "warning",
                                    "description": (f"Unity applied {100 * float(np.median(_eff[_sel] / _thr[_sel])):.0f} % of the commanded throttle for "
                                                    f"{_tt[_j] - _tt[_i]:.1f} s at {float(np.median(_spd[_sel] / _plim[_sel])):.3f} of the posted limit — the plant's "
                                                    f"speed-prevention band, not the controller. T-UNITY-SPEED-PREVENTION-BAND."),
                                    "fields": {"delivery_median": float(np.median(_eff[_sel] / _thr[_sel])), "v_ratio_median": float(np.median(_spd[_sel] / _plim[_sel])),
                                               "frames": int(_j - _i + 1)},
                                    "root_cause": "unity_speed_prevention_band",
                                })
                            _i = _j + 1
                        else:
                            _i += 1
                except Exception as _tbexc:  # report, never hide
                    logger.warning("throttle_attenuated_near_limit detector failed: %r", _tbexc)

            # ── Tyre limit cycle (T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS, 2026-11-08): |forward slip| > 0.3 for ≥ 2 s at steady throttle ──
            if 'vehicle/wheel_forward_slip' in f:
                try:
                    _spd = np.array(f['vehicle/speed'][:num_frames], dtype=float)
                    _fs = np.array(f['vehicle/wheel_forward_slip'][:num_frames], dtype=float)
                    _fs1 = np.abs(_fs).mean(axis=1) if _fs.ndim == 2 else np.abs(_fs)
                    _thr = np.array(f['control/throttle'][:num_frames], dtype=float) if 'control/throttle' in f else np.zeros(len(_spd))
                    _brk = np.array(f['control/brake'][:num_frames], dtype=float) if 'control/brake' in f else np.zeros(len(_spd))
                    _n = min(len(_spd), len(_fs1), len(_thr), len(_brk))
                    _bad = (_spd[:_n] > 1.0) & (_thr[:_n] < 0.15) & (_brk[:_n] < 0.1) & (_fs1[:_n] > 0.3)
                    _tk = next((k for k in ('vehicle/unity_time', 'vehicle/timestamps') if k in f), None)
                    _tt = np.array(f[_tk][:_n], dtype=float) if _tk else np.arange(_n) * 0.05
                    _i = 0
                    while _i < _n:
                        if _bad[_i]:
                            _j = _i
                            while _j + 1 < _n and (_bad[_j + 1] or (_j + 2 < _n and _bad[_j + 2])):   # tolerate single clean frames inside a cycle
                                _j += 1
                            if _tt[_j] - _tt[_i] >= 2.0:
                                _sel = slice(_i, _j + 1)
                                issues.append({
                                    "frame": int(_i), "end_frame": int(_j),
                                    "type": "tyre_limit_cycle",
                                    "severity": "warning",
                                    "description": (f"WheelCollider forward slip {float(np.median(_fs1[_sel])):.2f} for {_tt[_j] - _tt[_i]:.1f} s at "
                                                    f"{float(np.median(_spd[_sel])):.1f} m/s with steady pedals — the tyre integration limit-cycles "
                                                    f"(plant, not controller). T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS."),
                                    "fields": {"slip_median": float(np.median(_fs1[_sel])), "speed_median": float(np.median(_spd[_sel])), "frames": int(_j - _i + 1)},
                                    "root_cause": "wheelcollider_substep_instability",
                                })
                            _i = _j + 1
                        else:
                            _i += 1
                except Exception as _tyexc:  # report, never hide
                    logger.warning("tyre_limit_cycle detector failed: %r", _tyexc)

            # ── LaneCompliance (T-CAP-MULTILANE-HIGHWAY Phase 0, 2026-11-08): unintended crossings + failed lane changes ────────
            # Reads control/target_lane_index when present, else the configured ego lane — live on today's recordings like the OOL frames.
            if 'ground_truth/selected_lane_cross_track_road_frame_at_car' in f and 'ground_truth/ego_lane_index' in f:
                try:
                    try:
                        from tools.lane_compliance import compute_lane_compliance as _clc
                    except ImportError:  # pragma: no cover
                        from lane_compliance import compute_lane_compliance as _clc  # type: ignore
                    _lane = _clc(f.filename)
                    if isinstance(_lane, dict) and _lane.get("status") == "ok":
                        for _x in _lane.get("unintended_crossings", []):
                            issues.append({
                                "frame": int(_x["frame"]), "end_frame": int(_x["end_frame"]),
                                "type": "unintended_lane_crossing", "severity": "warning",
                                "description": (f"Car left its target lane ({_lane['target_source']}) with no lane-change intent for "
                                                f"{_x['end_frame'] - _x['frame'] + 1} frames (max {_x['max_excess_m']:.2f} m past the in-lane band). "
                                                f"LaneCompliance (T-CAP-MULTILANE-HIGHWAY Phase 0)."),
                                "fields": {"max_excess_m": float(_x["max_excess_m"]), "target_source": _lane["target_source"]},
                                "root_cause": "lateral_tracking_excursion" if not _lane.get("scored") else "unintended_lane_departure",
                            })
                        for _c in _lane.get("lane_changes", []):
                            if _c["outcome"] in ("failed", "aborted", "superseded"):
                                issues.append({
                                    "frame": int(_c["frame"]), "type": "lane_change_failed", "severity": "warning",
                                    "description": (f"Lane change {_c['from']} → {_c['to']} at {_c['t_s']:.1f}s {_c['outcome']} "
                                                    f"(T_max {6.0:.0f} s, hold 2 s). LaneCompliance."),
                                    "fields": {"from": _c["from"], "to": _c["to"], "outcome": _c["outcome"]},
                                    "root_cause": "lane_change_not_completed",
                                })
                        # 2026-12-02 (T-LC-IN-TIME-BRAKING-LEAD): a failed change the in-time guard had predicted to fit — the prediction's miss, never the scorer's
                        try:
                            try:
                                from tools.lane_change_analysis import in_time_prediction_misses as _ipm
                            except ImportError:  # pragma: no cover
                                from lane_change_analysis import in_time_prediction_misses as _ipm  # type: ignore
                            _pm = _ipm(f)
                            for _m in _pm.get("misses", []):
                                issues.append({
                                    "frame": int(_m["frame"]), "end_frame": int(_m["end_frame"]), "type": "lane_change_in_time_prediction_missed", "severity": "warning",
                                    "description": (f"Lane change {_m['from']} → {_m['to']} at {_m['t_s']:.1f}s was predicted in lane after {_m['predicted_s']:.2f} s "
                                                    f"(rule {_pm['rule']}, bar {_pm['bar_s']:.2f} s) and was {_m['outcome']}"
                                                    + (f" after {_m['completion_s']:.2f} s" if _m.get("completion_s") is not None else "")
                                                    + ". The guard's model missed — re-identify behavior.lane_change.in_time_margin_s (T-LC-IN-TIME-BRAKING-LEAD)."),
                                    "fields": {"predicted_s": float(_m["predicted_s"]), "completion_s": _m.get("completion_s"), "bar_s": float(_pm["bar_s"]), "rule": _pm["rule"]},
                                    "root_cause": "lane_change_prediction_bias",
                                })
                        except Exception as _pmexc:  # report, never hide
                            logger.warning("lane_change in-time prediction detector failed: %r", _pmexc)
                except Exception as _lcexc:  # report, never hide
                    logger.warning("lane_compliance detector failed: %r", _lcexc)
                # Phase 2 (2026-11-11): the LaneModel reference must equal Unity's selected-lane cross-track while target == selected.
                try:
                    try:
                        from tools.lane_compliance import lane_reference_identity as _lri
                    except ImportError:  # pragma: no cover
                        from lane_compliance import lane_reference_identity as _lri  # type: ignore
                    _ri = _lri(f)
                    if _ri.get("status") == "mismatch":
                        for _fr in _ri["bad_frames"][:20]:
                            issues.append({
                                "frame": int(_fr), "type": "lane_reference_mismatch", "severity": "high",
                                "description": (f"LaneModel reference differs from Unity's selected-lane cross-track (max |Δ| {_ri['max_abs_diff_m']:.3f} m over "
                                                f"{_ri['n_bad']} frames) — a frame / sign / lane-index defect in av_stack/lane_model.py (T-CAP-MULTILANE-HIGHWAY Phase 2)."),
                                "fields": {"max_abs_diff_m": float(_ri["max_abs_diff_m"]), "n_bad": int(_ri["n_bad"])},
                                "root_cause": "lane_reference_identity_broken",
                            })
                except Exception as _lriexc:
                    logger.warning("lane_reference_identity detector failed: %r", _lriexc)
                # Phase 3 (2026-11-12): the behaviour layer — a commit that broke MOBIL's own rules, and a reference that left the commanded path.
                try:
                    try:
                        from tools.lane_change_analysis import decision_contract as _lcdc, reference_replay as _lcrr
                    except ImportError:  # pragma: no cover
                        from lane_change_analysis import decision_contract as _lcdc, reference_replay as _lcrr  # type: ignore
                    _dc = _lcdc(f)
                    for _v in _dc.get("violations", [])[:20]:
                        issues.append({
                            "frame": int(_v["frame"]), "type": "lane_change_unsafe_commit", "severity": "high",
                            "description": (f"Lane change committed against MOBIL's own rules: {_v['what']} — a behaviour-layer defect "
                                            f"(behavior/lane_change.py; T-CAP-MULTILANE-HIGHWAY Phase 3), never a controller item."),
                            "fields": {"what": _v["what"]}, "root_cause": "lane_change_decision_contract_broken",
                        })
                    _rr = _lcrr(f)
                    if _rr.get("status") == "mismatch":
                        for _fr in _rr.get("bad_frames", [])[:20]:
                            issues.append({
                                "frame": int(_fr), "type": "lane_change_reference_mismatch", "severity": "high",
                                "description": (f"The controller's reference left the commanded lane-change path (algebra max |Δ| {_rr['max_abs_diff_m']:.3f} m, "
                                                f"path max |Δ| {_rr['path_max_abs_diff_m']:.3f} m) — a reference-helper defect in the orchestrator / "
                                                f"lane_change_reference.py (T-CAP-MULTILANE-HIGHWAY Phase 3); the scorer's lane-change substitution trusts this path."),
                                "fields": {"max_abs_diff_m": float(_rr["max_abs_diff_m"]), "path_max_abs_diff_m": float(_rr["path_max_abs_diff_m"])},
                                "root_cause": "lane_change_reference_replay_broken",
                            })
                    # 2026-11-13 (T-MAP-ODOMETER-LEADS-GT): the map odometer's station vs the ground truth's at each κ step.
                    try:
                        from backend.invariant_lint import map_odometer_offsets as _moo, MAP_ODOMETER_WARN_M as _mo_warn
                    except ImportError:  # pragma: no cover
                        from tools.debug_visualizer.backend.invariant_lint import map_odometer_offsets as _moo, MAP_ODOMETER_WARN_M as _mo_warn  # type: ignore
                    _mo = _moo(f)
                    for _s in (_mo.get("steps") or []):
                        if abs(float(_s["offset_m"])) > _mo_warn:
                            issues.append({
                                "frame": int(_s["frames"][0]), "end_frame": int(_s["frames"][1]), "type": "map_odometer_misaligned",
                                "severity": "high" if _mo.get("corrected") is True else "medium",
                                "description": (f"At the κ step near station {_s['station_gt']:.0f} m the stack's map odometer is {_s['offset_m']:+.1f} m {'ahead of' if _s['offset_m'] > 0 else 'behind'} the ground truth: "
                                                f"{'the CORRECTED integrator regressed' if _mo.get('corrected') is True else 'the legacy integrator sums the car\'s path length while the map stations are the centreline\'s — (1 + κ·e) per metre at e = +1.8 m'}; "
                                                f"every preview-based term (LMPC FF / horizon, brake and hand-off stations, the course lead's κ̄) reads the map that far off. T-MAP-ODOMETER-LEADS-GT."),
                                "fields": {"offset_m": float(_s["offset_m"]), "station_gt_m": float(_s["station_gt"]), "kappa_to": float(_s["kappa_to"]), "corrected": _mo.get("corrected")},
                                "root_cause": "map_odometer_integrator_regressed" if _mo.get("corrected") is True else "map_odometer_car_path_length",
                            })
                    # 2026-11-13 evening (stage 1c): the course lead opposing the upcoming turn during the QP's pre-steer — the at-car reference's signature.
                    try:
                        from backend.invariant_lint import heading_lead_analysis as _hla
                    except ImportError:  # pragma: no cover
                        from tools.debug_visualizer.backend.invariant_lint import heading_lead_analysis as _hla  # type: ignore
                    _ha = _hla(f)
                    for _e in (_ha.get("entries") or []):
                        if int(_e.get("conflict_frames", 0)) > 0:
                            issues.append({
                                "frame": int(_e["frames"][0]), "end_frame": int(_e["frames"][1]), "type": "lmpc_heading_lead_opposes_presteer",
                                "severity": "high" if int(_e["conflict_frames"]) > 5 else "low",
                                "description": (f"In the 1.5 s before the {_e['turn']} arc at t {_e['t_step']} s the course_yaw_lead term reads {_e['worst_term_deg']:+.2f}° AGAINST the turn on "
                                                f"{_e['conflict_frames']} frames: the lead compares the yaw rate with the reference curvature {'AT THE CAR' if _ha.get('reference') == 'at_car' else 'T ahead'} "
                                                f"while the QP pre-steers on its κ(s) horizon, so the pre-steer reads as a heading-error rate and the QP fights it (hill entries 4×, lane-change "
                                                f"path error 2× on the 11-13 gate). mpc_heading_lead_reference {_ha.get('reference')} (path_extrapolated = κ̄ over the next v·T). "
                                                f"T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING stage 1c."),
                                "fields": {"conflict_frames": int(_e["conflict_frames"]), "worst_term_deg": float(_e["worst_term_deg"]), "turn": _e["turn"], "reference": _ha.get("reference")},
                                "root_cause": "lmpc_heading_lead_reference_at_car" if _ha.get("reference") == "at_car" else "lmpc_heading_lead_fights_preview",
                            })
                    # 2026-11-13 (T-GT-PATH-CURVATURE-GRADE-ARTEFACT): Unity's GT path curvature read a grade ramp's pitch change as curvature (legacy 3-D player).
                    try:
                        from backend.invariant_lint import gt_curvature_windows as _gtcw
                    except ImportError:  # pragma: no cover
                        from tools.debug_visualizer.backend.invariant_lint import gt_curvature_windows as _gtcw  # type: ignore
                    _gw = _gtcw(f)
                    for _w in _gw.get("grade", []):
                        issues.append({
                            "frame": int(_w["frames"][0]), "end_frame": int(_w["frames"][1]), "type": "gt_curvature_grade_artefact",
                            "severity": "high" if _gw.get("horizontal") else "medium",
                            "description": (f"ground_truth/path_curvature reads {_w['kmin']:+.4f}…{_w['kmax']:+.4f} at t {_w['t0']:.1f}–{_w['t1']:.1f} s while the map reads 0 and the road grade "
                                            f"changes — the {'plan-view player REGRESSED' if _gw.get('horizontal') else 'legacy 3-D formula reading the grade ramp as an R56 right-hander'}; every "
                                            f"κ-scheduled term (steady-sideslip model: +1.5–1.7° of heading state at 12 m/s, a +0.03 right steer, 0.12 m pre-arc drift) inherits it. "
                                            f"T-GT-PATH-CURVATURE-GRADE-ARTEFACT."),
                            "fields": {"kappa_gt_min": float(_w["kmin"]), "kappa_gt_max": float(_w["kmax"]), "odo_m": _w.get("odo"), "player": "horizontal" if _gw.get("horizontal") else "legacy_3d"},
                            "root_cause": "gt_path_curvature_3d_formula" if not _gw.get("horizontal") else "gt_path_curvature_writer_regressed",
                        })
                    # 2026-11-14 (Phase 4): the GT lane-traffic table vs the radar's accepted lead.
                    try:
                        from backend.invariant_lint import lane_traffic_vs_radar as _ltvr, LANE_TRAFFIC_BAD_FRAC as _lt_bad
                    except ImportError:  # pragma: no cover
                        from tools.debug_visualizer.backend.invariant_lint import lane_traffic_vs_radar as _ltvr, LANE_TRAFFIC_BAD_FRAC as _lt_bad  # type: ignore
                    _lt = _ltvr(f)
                    if _lt.get("available") and _lt.get("frames") and _lt.get("bad_frac", 0.0) > _lt_bad:
                        issues.append({
                            "frame": int(_lt["frames"][0]), "end_frame": int(_lt["frames"][-1]), "type": "lane_traffic_radar_disagree", "severity": "medium",
                            "description": (f"The ground-truth lane-traffic table and the forward radar disagree about the accepted lead on {100 * _lt['bad_frac']:.0f} % of lead frames "
                                            f"(worst gap diff {_lt['worst_gap_diff_m']:.1f} m, speed diff {_lt['worst_speed_diff_mps']:.1f} m/s): the planner (table) and the ACC (radar) see "
                                            f"different traffic — a lane-index / offset / arc-wrap defect in one writer. T-CAP-MULTILANE-HIGHWAY Phase 4."),
                            "fields": {"bad_frac": float(_lt["bad_frac"]), "worst_gap_diff_m": float(_lt["worst_gap_diff_m"]), "worst_speed_diff_mps": float(_lt["worst_speed_diff_mps"])},
                            "root_cause": "lane_traffic_table_vs_radar_writer",
                        })
                    # 2026-11-13 (T-LANE-CHANGE-OVERHEAD-REIDENTIFY): the car's lateral accel vs the budget the path was sized for.
                    try:
                        from tools.lane_change_analysis import tracking_overhead as _lcto
                    except ImportError:  # pragma: no cover
                        from lane_change_analysis import tracking_overhead as _lcto  # type: ignore
                    for _c in _lcto(f).get("changes", []):
                        if _c["car_over_budget"] or _c["under_reserved"]:
                            issues.append({
                                "frame": int(_c["frames"][0]), "end_frame": int(_c["frames"][1]), "type": "lane_change_budget_exceeded" if _c["car_over_budget"] else "lane_change_reserve_under_identified",
                                "severity": "medium" if _c["car_over_budget"] else "low",
                                "description": (f"Lane change at t {_c['t0_s']} s: car lateral accel p95 {_c['car_p95']:.2f} m/s² vs the path's {_c['path_p95']:.2f} → tracking overhead ρ "
                                                f"{(_c['rho_measured'] if _c['rho_measured'] is not None else float('nan')):+.2f} against the planner's reserve ρ {_c['rho_planner']:.2f} (a_rem {_c['a_rem']:.2f}). "
                                                + ("The car exceeded the budget the path was sized for. " if _c["car_over_budget"] else "The reserve is under-identified by more than 0.10. ")
                                                + "Re-identify behavior.lane_change.tracking_overhead_ratio (T-LANE-CHANGE-OVERHEAD-REIDENTIFY)."),
                                "fields": {k: _c[k] for k in ("car_p95", "path_p95", "rho_measured", "rho_planner", "a_rem", "duration_s")},
                                "root_cause": "lane_change_tracking_overhead_reserve",
                            })
                    # 2026-11-14 (T-LANE-CHANGE-ABORT-REACHABLE-SET): abort decisions vs the recorded reachable set.
                    try:
                        from tools.lane_change_analysis import decision_contract as _lcdc
                    except ImportError:  # pragma: no cover
                        from lane_change_analysis import decision_contract as _lcdc  # type: ignore
                    for _v in _lcdc(f).get("violations", []):
                        if "reachable" in _v["what"] or "abort point" in _v["what"]:
                            issues.append({
                                "frame": int(_v["frame"]), "end_frame": int(_v["frame"]), "type": "lane_change_abort_unreachable",
                                "severity": "high" if "leaves the origin lane" in _v["what"] else "medium",
                                "description": (f"Lane-change abort decision contradicts the reachable set: {_v['what']}. The abort must be taken iff the two-phase return keeps the "
                                                "body on the origin side of the divider (behavior.lane_change.abort_decision reachable_set). T-LANE-CHANGE-ABORT-REACHABLE-SET."),
                                "fields": {"what": _v["what"]},
                                "root_cause": "lane_change_abort_decision_contract",
                            })
                    # 2026-11-13 (T-LMPC-SLIP-MODEL-ON-REFERENCE-CURVATURE): a tracking error PROPORTIONAL to the path's curvature inside a manoeuvre.
                    try:
                        from tools.lane_change_analysis import curvature_bias as _lccb
                    except ImportError:  # pragma: no cover
                        from lane_change_analysis import curvature_bias as _lccb  # type: ignore
                    _cb = _lccb(f)
                    for _w in _cb.get("windows", []):
                        if not _w.get("bias"):
                            continue
                        _rc = "lmpc_slip_unsubtracted_on_planner_path" if _w.get("slip_unsubtracted") else "lane_change_curvature_bias_controller"
                        issues.append({
                            "frame": int(_w["frames"][0]), "end_frame": int(_w["frames"][1]), "type": "lane_change_offset_tracks_curvature", "severity": "medium",
                            "description": (f"Lane change at t {_w['t0_s']} s: the car's error vs the commanded path is proportional to the path's curvature "
                                            f"(e/κ {_w['slope_m_per_inv_m']:+.1f} m per 1/m, corr {_w['corr']}, lag {_w['lag_s']} s; peak {_w['peak_abs_error_m']:.3f} m) — a steady "
                                            f"offset on each half-arc, not a lag. "
                                            + (f"The steady-sideslip model subtracted {_w['slip_steady_subtracted_p95_deg']}° while β_ss(κ_path, v) is {_w['expected_beta_ss_p95_deg']}°: "
                                               f"it read the ROAD's κ (mpc_heading_slip_curvature_source {_w['slip_curvature_source']}); through K_ψ/K_e that is the offset. "
                                               if _w.get("slip_unsubtracted") else "The slip model followed the path; the remaining bias is the loop's own κ response at this speed (T-LMPC-LOOP-GAIN-VS-SPEED). ")
                                            + "T-LMPC-SLIP-MODEL-ON-REFERENCE-CURVATURE."),
                            "fields": {k: _w[k] for k in ("slope_m_per_inv_m", "corr", "lag_s", "peak_abs_error_m", "expected_beta_ss_p95_deg", "slip_steady_subtracted_p95_deg", "speed_mps")},
                            "root_cause": _rc,
                        })
                except Exception as _lcexc2:
                    logger.warning("lane_change detectors failed: %r", _lcexc2)

            # Regime crossfade partner (T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE, 2026-11-11): a window whose partner is not the outgoing command.
            try:
                try:
                    from tools.regime_transitions import transition_windows as _rtw, INJECTION_WARN_CMD as _rt_thr
                except ImportError:  # pragma: no cover
                    from regime_transitions import transition_windows as _rtw, INJECTION_WARN_CMD as _rt_thr  # type: ignore
                _rt = _rtw(f)
                if _rt.get("status") == "injection":
                    for _wd in _rt["windows"]:
                        if _wd.get("partner_max_dev", 0.0) > _rt_thr:
                            issues.append({
                                "frame": int(_wd["start"]), "type": "regime_transition_injection", "severity": "high",
                                "description": (f"Regime crossfade {_wd['from_name']}→{_wd['to_name']} blended from {_wd['source']} at {_wd['partner_mean']:+.3f} while the "
                                                f"outgoing command was {_wd['outgoing_cmd']:+.3f} ({_wd['partner_max_dev']:.3f} from the nearest party) — a third controller's reference "
                                                f"entered the hand-off (legacy pp_pipeline: PP live on the perception reference). Fix the partner, never a gain."),
                                "fields": {"from": _wd["from"], "to": _wd["to"], "partner_max_dev": float(_wd["partner_max_dev"]), "n_frames": int(_wd["n"])},
                                "root_cause": "regime_blend_partner_mismatch",
                            })
                if _rt.get("handoff_status") == "early":
                    for _wd in _rt["windows"]:
                        if "lead_s" in _wd and ((_wd["lead_s"] == _wd["lead_s"] and _wd["lead_s"] > 3.0) or _wd.get("straight_hold_rms_m", 0.0) > 0.05):
                            issues.append({
                                "frame": int(_wd["start"]), "type": "regime_handoff_too_early", "severity": "medium",
                                "description": (f"Stanley took over {_wd['lead_s']:.1f} s before the tight arc and held the straight for {_wd['straight_hold_s']:.1f} s "
                                                f"at at-car rms {_wd['straight_hold_rms_m']:.3f} m — the regime guard previewed beyond the hand-off horizon "
                                                f"(T-REGIME-PREVIEW-HANDOFF-TOO-EARLY) or Stanley oscillates on straights at this speed."),
                                "fields": {"lead_s": float(_wd["lead_s"]), "straight_hold_s": float(_wd["straight_hold_s"]), "straight_hold_rms_m": float(_wd["straight_hold_rms_m"])},
                                "root_cause": "regime_handoff_too_early",
                            })
            except Exception as _rtexc:
                logger.warning("regime_transition detector failed: %r", _rtexc)

            # ── Inter-frame extrapolation issues ────────────────────────────────
            if 'control/interframe_active' in f:
                if_active_raw = np.array(f['control/interframe_active'][:num_frames], dtype=float)
                if_updates_raw = np.array(f['control/interframe_updates_this_cycle'][:num_frames], dtype=float) if 'control/interframe_updates_this_cycle' in f else None
                if_e_lat_raw = np.array(f['control/interframe_last_e_lat'][:num_frames], dtype=float) if 'control/interframe_last_e_lat' in f else None
                mpc_e_lat_raw = np.array(f['control/mpc_e_lat'][:num_frames], dtype=float) if 'control/mpc_e_lat' in f else None

                if_mask = if_active_raw > 0.5
                if np.any(if_mask):
                    # Stale GT: inter-frame at max for many consecutive cycles
                    if if_updates_raw is not None:
                        at_max = if_mask & (if_updates_raw >= 3.0)
                        # Find runs of 10+ consecutive at-max frames
                        run_len, run_count = 0, 0
                        for fi in range(len(at_max)):
                            if at_max[fi]:
                                run_len += 1
                                if run_len == 10:
                                    issues.append({
                                        "frame": int(fi - 9),
                                        "type": "interframe_camera_bottleneck",
                                        "severity": "warning",
                                        "description": (
                                            f"Inter-frame at max updates for 10+ consecutive "
                                            f"frames starting at frame {fi - 9}. Camera pipeline stuck."
                                        ),
                                        "fields": {},
                                        "end_frame": int(fi),
                                    })
                                    run_count += 1
                            else:
                                run_len = 0

                    # e_lat divergence: inter-frame e_lat vs next camera e_lat
                    if if_e_lat_raw is not None and mpc_e_lat_raw is not None:
                        divergence = np.abs(if_e_lat_raw[:-1] - mpc_e_lat_raw[1:])
                        div_frames = np.where(if_mask[:-1] & (divergence > 0.2))[0]
                        for fr in div_frames[:20]:
                            issues.append({
                                "frame": int(fr),
                                "type": "interframe_e_lat_divergence",
                                "severity": "warning",
                                "description": (
                                    f"Inter-frame e_lat diverges {divergence[fr]:.3f}m from "
                                    f"next camera frame (threshold 0.2m). "
                                    f"if_e_lat={if_e_lat_raw[fr]:.3f}, "
                                    f"next_mpc_e_lat={mpc_e_lat_raw[fr+1]:.3f}"
                                ),
                                "fields": {
                                    "interframe_e_lat": float(if_e_lat_raw[fr]),
                                    "next_mpc_e_lat": float(mpc_e_lat_raw[fr + 1]),
                                    "divergence_m": float(divergence[fr]),
                                },
                            })

                    # IMU yaw rate missing (zero signal during MPC)
                    imu_raw = None
                    if "control/mpc_imu_yaw_rate_raw" in f:
                        imu_raw = np.array(f["control/mpc_imu_yaw_rate_raw"][:num_frames], dtype=float)
                    if imu_raw is not None and mpc_e_lat_raw is not None:
                        mpc_active = np.abs(mpc_e_lat_raw) > 0  # proxy: MPC active when e_lat nonzero
                        imu_missing = mpc_active & (np.abs(imu_raw) < 1e-6)
                        missing_runs = 0
                        for fr in range(num_frames):
                            if imu_missing[fr]:
                                missing_runs += 1
                                if missing_runs == 10:
                                    issues.append({
                                        "frame": int(fr - 9),
                                        "type": "imu_yaw_rate_missing",
                                        "severity": "high",
                                        "description": (
                                            f"IMU yaw rate signal zero for 10+ consecutive MPC frames "
                                            f"starting at frame {fr - 9}. EKF measurement degraded."
                                        ),
                                        "fields": {"run_length": missing_runs},
                                    })
                            else:
                                missing_runs = 0

                    # IMU yaw rate spike
                    if imu_raw is not None:
                        spike_frames = np.where(np.abs(imu_raw) > 1.0)[0]
                        spike_run = 0
                        for fr in spike_frames:
                            spike_run += 1
                            if spike_run >= 3:
                                issues.append({
                                    "frame": int(fr),
                                    "type": "imu_yaw_rate_spike",
                                    "severity": "medium",
                                    "description": (
                                        f"IMU yaw rate spike: {imu_raw[fr]:.3f} rad/s "
                                        f"(threshold 1.0 rad/s)"
                                    ),
                                    "fields": {
                                        "imu_yaw_rate": float(imu_raw[fr]),
                                    },
                                })
                                spike_run = 0

                    # Geometry override missing (dynamic model active without Unity params)
                    geo_active_raw = None
                    if "control/mpc_unity_geometry_active" in f:
                        geo_active_raw = np.array(f["control/mpc_unity_geometry_active"][:num_frames], dtype=float)
                    dyn_active_raw = None
                    if "control/mpc_dynamic_model_active" in f:
                        dyn_active_raw = np.array(f["control/mpc_dynamic_model_active"][:num_frames], dtype=float)
                    if (dyn_active_raw is not None and geo_active_raw is not None
                            and np.any(dyn_active_raw > 0.5) and not np.any(geo_active_raw > 0.5)):
                        issues.append({
                            "frame": 0,
                            "type": "geometry_override_missing",
                            "severity": "high",
                            "description": (
                                "Dynamic model active but Unity geometry override never applied. "
                                "MPC using fallback l_f=l_r=1.125m (symmetric, zero understeer)."
                            ),
                            "fields": {},
                        })

            # 12. DETECT VELOCITY PROFILE VIOLATIONS
            if 'control/velocity_profile_speed_mps' in f and has_vehicle:
                vp_speed = np.array(f['control/velocity_profile_speed_mps'][:num_frames])
                vp_active = None
                if 'control/velocity_profile_active' in f:
                    vp_active = np.array(f['control/velocity_profile_active'][:num_frames])
                # Only check where profile is valid (>0)
                vp_valid = vp_speed > 0
                if vp_active is not None:
                    vp_valid = vp_valid & (vp_active > 0.5)
                if np.any(vp_valid):
                    overspeed = vp_valid & (speed_arr > vp_speed + 1.0)
                    overspeed_count = int(np.sum(overspeed))
                    if overspeed_count >= 5:
                        overspeed_frames_idx = np.where(overspeed)[0]
                        max_excess = float(np.max(speed_arr[overspeed] - vp_speed[overspeed]))
                        issues.append({
                            "frame": int(overspeed_frames_idx[0]),
                            "end_frame": int(overspeed_frames_idx[-1]),
                            "type": "velocity_profile_overspeed",
                            "severity": "high" if max_excess > 2.0 else "medium",
                            "description": (
                                f"Vehicle exceeds velocity profile by >{max_excess:.1f} m/s "
                                f"on {overspeed_count} frame(s)."
                            ),
                            "duration": overspeed_count,
                            "max_excess_mps": max_excess,
                        })
                    # Underspeed on straights (profile ≈ v_max but vehicle much slower)
                    vp_high = vp_valid & (vp_speed > 10.0)  # on straights, profile ≈ v_max
                    underspeed = vp_high & (speed_arr < vp_speed - 3.0)
                    underspeed_count = int(np.sum(underspeed))
                    if underspeed_count >= 10:
                        underspeed_frames_idx = np.where(underspeed)[0]
                        max_deficit = float(np.max(vp_speed[underspeed] - speed_arr[underspeed]))
                        issues.append({
                            "frame": int(underspeed_frames_idx[0]),
                            "end_frame": int(underspeed_frames_idx[-1]),
                            "type": "velocity_profile_underspeed",
                            "severity": "medium",
                            "description": (
                                f"Vehicle {max_deficit:.1f} m/s below profile target on straight "
                                f"({underspeed_count} frames). Possible premature braking."
                            ),
                            "duration": underspeed_count,
                            "max_deficit_mps": max_deficit,
                        })

            # 12b. SPEED OWNER DRIFT (T-SPEED-OWNER-CONSOLIDATION P2, 2026-10-18)
            # In trajectory.speed_owner_mode == unified_profile the velocity profile (plus the posted limit,
            # the planner ramp, ACC and the feasibility backstop) is the ONLY speed owner; the comfort governor,
            # curve preview, horizon guardrail, curve cap and the flat curve-intent guardrail are retired proxies.
            # Any frame where one of them still binds means a retired limiter leaked back into the chain.
            # Mode is read from the recording's own snapshot (legacy_chain recordings bind those limiters by design).
            if 'control/speed_owner_binding' in f and has_vehicle:
                try:
                    _owner_mode = None
                    if 'meta/runtime_config_json' in f:
                        _snap = json.loads(f['meta/runtime_config_json'][0])
                        _owner_mode = (_snap.get('trajectory', {}) or {}).get('speed_owner_mode')
                    _ob_ds = f['control/speed_owner_binding']
                    if _owner_mode == 'unified_profile' and _ob_ds.shape[0] >= num_frames and num_frames > 0:
                        _ob = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in _ob_ds[:num_frames]])
                        _v = np.array(f['vehicle/speed'][:num_frames], dtype=np.float64)
                        _retired = np.isin(_ob, RETIRED_SPEED_LIMITERS) & (_v > 1.0)
                        _cnt = int(np.sum(_retired))
                        if _cnt >= 3:
                            _idx = np.where(_retired)[0]
                            _names, _n = np.unique(_ob[_retired], return_counts=True)
                            issues.append({
                                "frame": int(_idx[0]),
                                "end_frame": int(_idx[-1]),
                                "type": "non_owner_limiter_binding",
                                "severity": "high" if _cnt > 0.05 * num_frames else "medium",
                                "description": (
                                    f"unified_profile mode but a retired speed limiter owns the target on {_cnt} moving frame(s): "
                                    + ", ".join(f"{a}={int(b)}" for a, b in zip(_names, _n))
                                    + ". The profile must be the only curve-speed owner (control/speed_governor.py compute_target_speed)."
                                ),
                                "duration": _cnt,
                                "retired_limiters": {str(a): int(b) for a, b in zip(_names, _n)},
                            })
                except Exception as _exc:  # diagnostics never break the detector
                    logger.debug("speed owner drift check skipped: %s", _exc)

            # === Lateral-error recovery term diagnostics ===
            # Design ref: project_recovery_mode_post_limiter.md
            # Two failure modes on the proportional recovery term:
            #  (1) saturation  — smoothstep_weight == 1.0 for >=3 frames means
            #      the car is in true off-road territory (|e_lat| > hi threshold).
            #      This is a safety signal, not a controller bug, but worth
            #      surfacing so operators know the healing mechanism is pinned.
            #  (2) thrashing   — weight crosses {0,1} boundaries >=4 times/sec
            #      indicates input signal is pathologically noisy or LPF tau is
            #      too short. If this fires, the LPF isn't absorbing transients.
            if "control/lateral_error_recovery_smoothstep_weight" in f:
                try:
                    weight_arr = np.array(
                        f["control/lateral_error_recovery_smoothstep_weight"][:num_frames],
                        dtype=np.float64,
                    )
                    # Saturation runs
                    saturated_mask = weight_arr >= 0.999
                    run_start = None
                    for i, sat in enumerate(saturated_mask):
                        if sat and run_start is None:
                            run_start = i
                        elif not sat and run_start is not None:
                            run_len = i - run_start
                            if run_len >= 3:
                                issues.append({
                                    "frame": int(run_start),
                                    "end_frame": int(i - 1),
                                    "type": "recovery_term_saturated",
                                    "severity": "high" if run_len >= 10 else "medium",
                                    "description": (
                                        f"Recovery term saturated (weight=1.0) for {run_len} frames "
                                        f"— |e_lat| exceeds hi threshold. Car is in off-road regime; "
                                        f"upstream planner/safety should intervene."
                                    ),
                                    "duration": int(run_len),
                                })
                            run_start = None
                    if run_start is not None:
                        run_len = len(saturated_mask) - run_start
                        if run_len >= 3:
                            issues.append({
                                "frame": int(run_start),
                                "end_frame": int(len(saturated_mask) - 1),
                                "type": "recovery_term_saturated",
                                "severity": "high" if run_len >= 10 else "medium",
                                "description": (
                                    f"Recovery term saturated (weight=1.0) for {run_len} frames "
                                    f"— |e_lat| exceeds hi threshold."
                                ),
                                "duration": int(run_len),
                            })

                    # Thrashing: count boundary crossings of {0, 1} in 1-sec windows
                    active_mask = weight_arr > 0.01
                    # transitions 0<->nonzero and saturated<->not
                    low_edge = np.diff(active_mask.astype(np.int8))
                    # Assume ~30 Hz; 1-sec = 30 frames
                    win = 30
                    if len(low_edge) >= win:
                        # Count |edges| in a sliding sum of length win
                        abs_edges = np.abs(low_edge)
                        window_counts = np.convolve(abs_edges, np.ones(win, dtype=np.int32), mode="valid")
                        thrash_idxs = np.where(window_counts >= 4)[0]
                        if len(thrash_idxs) > 0:
                            issues.append({
                                "frame": int(thrash_idxs[0]),
                                "end_frame": int(thrash_idxs[-1] + win),
                                "type": "recovery_term_thrashing",
                                "severity": "medium",
                                "description": (
                                    f"Recovery term weight thrashing: >=4 boundary crossings "
                                    f"in a 1-second window (starts at frame {int(thrash_idxs[0])}). "
                                    f"LPF tau may be too short, or e_lat signal is pathologically noisy."
                                ),
                                "duration": int(len(thrash_idxs)),
                            })
                except Exception:
                    # Dataset present but unreadable — don't crash the whole detector.
                    pass

            # === Frenet-frame MPC reference diagnostics ===
            # Design ref: project_frenet_mpc_reference.md (Phase E of
            # greedy-swimming-naur.md). Two failure modes on the Frenet reference:
            #  (1) high shadow delta — |d_frenet - lookahead_offset| > 0.5 m for
            #      >= 3 consecutive frames. Expected during shadow on curves;
            #      concerning if it persists AFTER activation (suggests heading
            #      noise the horizon is amplifying).
            #  (2) legacy override — reference source reverts to a *_legacy or
            #      fallback_pp value when frenet_linearized was the intended
            #      default. Catches silent fallback due to missing GT fields.
            if "control/mpc_e_lat_shadow_delta_m" in f:
                try:
                    sd = np.array(
                        f["control/mpc_e_lat_shadow_delta_m"][:num_frames],
                        dtype=np.float64,
                    )
                    shadow_mode = None
                    if "control/mpc_e_lat_frenet_shadow_mode" in f:
                        shadow_mode = np.array(
                            f["control/mpc_e_lat_frenet_shadow_mode"][:num_frames],
                            dtype=np.int8,
                        )
                    high_mask = np.isfinite(sd) & (np.abs(sd) > 0.5)
                    run_start = None
                    for i, hi in enumerate(high_mask):
                        if hi and run_start is None:
                            run_start = i
                        elif not hi and run_start is not None:
                            run_len = i - run_start
                            if run_len >= 3:
                                in_shadow = (
                                    shadow_mode is not None
                                    and int(shadow_mode[run_start]) == 1
                                )
                                issues.append({
                                    "frame": int(run_start),
                                    "end_frame": int(i - 1),
                                    "type": "mpc_frenet_shadow_high_delta",
                                    "severity": "low" if in_shadow else "medium",
                                    "description": (
                                        f"Frenet shadow delta >0.5 m for {run_len} frames "
                                        f"({'shadow mode — informational' if in_shadow else 'ACTIVE — heading leak amplifying'})."
                                    ),
                                    "duration": int(run_len),
                                })
                            run_start = None
                    if run_start is not None:
                        run_len = len(high_mask) - run_start
                        if run_len >= 3:
                            in_shadow = (
                                shadow_mode is not None
                                and int(shadow_mode[run_start]) == 1
                            )
                            issues.append({
                                "frame": int(run_start),
                                "end_frame": int(len(high_mask) - 1),
                                "type": "mpc_frenet_shadow_high_delta",
                                "severity": "low" if in_shadow else "medium",
                                "description": (
                                    f"Frenet shadow delta >0.5 m for {run_len} frames "
                                    f"({'shadow' if in_shadow else 'ACTIVE'})."
                                ),
                                "duration": int(run_len),
                            })
                except Exception:
                    pass

            if "control/mpc_e_lat_reference_source" in f:
                try:
                    src = f["control/mpc_e_lat_reference_source"][:num_frames]
                    src_str = np.array([
                        (s.decode("utf-8", errors="ignore") if isinstance(s, (bytes, bytearray)) else str(s))
                        for s in src
                    ])
                    # Legacy/fallback override while regime implicates MPC
                    legacy_mask = np.array([
                        (v.endswith("_legacy") or v == "fallback_pp")
                        for v in src_str
                    ])
                    legacy_count = int(np.sum(legacy_mask))
                    if legacy_count >= 5:
                        first_idx = int(np.where(legacy_mask)[0][0])
                        issues.append({
                            "frame": first_idx,
                            "end_frame": int(np.where(legacy_mask)[0][-1]),
                            "type": "mpc_frenet_legacy_override",
                            "severity": "medium",
                            "description": (
                                f"MPC reference fell back to legacy/fallback on {legacy_count} frames "
                                f"when frenet_linearized was configured. Check GT lookahead / Ld availability."
                            ),
                            "duration": legacy_count,
                        })
                except Exception:
                    pass

            # Sort issues by frame number
            issues.sort(key=lambda x: x["frame"])
            for idx, issue in enumerate(issues):
                if "issue_id" not in issue:
                    issue["issue_id"] = f"{issue.get('type', 'issue')}:{int(issue.get('frame', 0))}:{idx}"
            first_out_of_lane = next(
                (int(i["frame"]) for i in issues if i.get("type") == "out_of_lane"),
                None,
            )
            
            # Count by type
            issue_counts = {}
            for issue in issues:
                issue_type = issue["type"]
                issue_counts[issue_type] = issue_counts.get(issue_type, 0) + 1
            
            return {
                "issues": issues,
                "causal_timeline": build_causal_timeline(issues, failure_frame=failure_frame),
                "summary": {
                    "total_issues": len(issues),
                    "road_departure_start_frame": first_out_of_lane,
                    "centerline_cross_start_frame": (
                        int(centerline_cross_start_frame)
                        if centerline_cross_start_frame is not None
                        else None
                    ),
                    "by_type": issue_counts,
                    "by_severity": {
                        "critical": len([i for i in issues if i["severity"] == "critical"]),
                        "high": len([i for i in issues if i["severity"] == "high"]),
                        "medium": len([i for i in issues if i["severity"] == "medium"]),
                        "low": len([i for i in issues if i["severity"] == "low"])
                    }
                },
                "analyze_to_failure": analyze_to_failure,
                "failure_frame": int(failure_frame) if failure_frame is not None else None
            }
            
    except Exception as e:
        import traceback
        return {"error": str(e), "traceback": traceback.format_exc()}
