from pathlib import Path
import json

import h5py
import numpy as np

from tools.debug_visualizer.backend.issue_detector import detect_issues


def test_detects_straight_sign_mismatch_issue(tmp_path: Path) -> None:
    recording_path = tmp_path / "issue_sign_mismatch.h5"
    n_frames = 12
    timestamps = np.linspace(0.0, 1.1, n_frames)

    steering = np.zeros(n_frames, dtype=np.float32)
    total_error_scaled = np.zeros(n_frames, dtype=np.float32)
    is_straight = np.ones(n_frames, dtype=np.int8)
    steering_before_limits = np.zeros(n_frames, dtype=np.float32)
    feedback_steering = np.zeros(n_frames, dtype=np.float32)
    num_lanes = np.full(n_frames, 2, dtype=np.int8)

    # Create a sustained mismatch (5 frames)
    total_error_scaled[4:9] = 0.1
    steering[4:9] = -0.1
    steering_before_limits[4:9] = -0.1
    feedback_steering[4:9] = 0.2

    with h5py.File(recording_path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=timestamps)
        f.create_dataset("control/steering", data=steering)
        f.create_dataset("control/lateral_error", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/total_error_scaled", data=total_error_scaled)
        f.create_dataset("control/is_straight", data=is_straight)
        f.create_dataset("control/steering_before_limits", data=steering_before_limits)
        f.create_dataset("control/feedback_steering", data=feedback_steering)
        f.create_dataset("perception/num_lanes_detected", data=num_lanes)
        f.create_dataset("perception/left_lane_line_x", data=np.zeros(n_frames, dtype=np.float32))

    issues_data = detect_issues(recording_path)
    issues = issues_data.get("issues", [])
    mismatch_issues = [i for i in issues if i.get("type") == "straight_sign_mismatch"]

    assert len(mismatch_issues) == 1
    assert mismatch_issues[0]["root_cause"] == "rate_or_jerk_limit"


def test_detects_right_lane_low_visibility(tmp_path: Path) -> None:
    recording_path = tmp_path / "issue_right_lane_visibility.h5"
    n_frames = 8
    timestamps = np.linspace(0.0, 0.7, n_frames)

    right_pts = [
        [[520.0, 200.0]] * 8,
        [[530.0, 200.0]] * 8,
        [[635.0, 200.0]] * 3,  # low visibility (few points near edge)
        [[636.0, 200.0]] * 3,
        [[637.0, 200.0]] * 3,
        [[520.0, 200.0]] * 8,
        [[520.0, 200.0]] * 8,
        [[520.0, 200.0]] * 8,
    ]

    with h5py.File(recording_path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=timestamps)
        f.create_dataset("control/steering", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("perception/num_lanes_detected", data=np.full(n_frames, 2, dtype=np.int8))
        f.create_dataset("perception/left_lane_line_x", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("perception/right_lane_line_x", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset(
            "perception/fit_points_right",
            data=np.array([json.dumps(p).encode("utf-8") for p in right_pts], dtype="S1000"),
        )

    issues_data = detect_issues(recording_path)
    issues = issues_data.get("issues", [])
    visibility_issues = [i for i in issues if i.get("type") == "right_lane_low_visibility"]

    assert len(visibility_issues) == 1


def test_detects_highway_mild_curve_underactivation(tmp_path: Path) -> None:
    recording_path = tmp_path / "issue_mild_curve_underactivation.h5"
    n_frames = 20
    timestamps = np.linspace(0.0, 1.9, n_frames)
    lateral_error = np.zeros(n_frames, dtype=np.float32)
    lateral_error[6:14] = 0.82
    ref_curvature = np.zeros(n_frames, dtype=np.float32)
    ref_curvature[6:14] = 0.002

    with h5py.File(recording_path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=timestamps)
        f.create_dataset("control/steering", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=lateral_error)
        f.create_dataset("control/pp_lookahead_distance", data=np.full(n_frames, 9.5, dtype=np.float32))
        f.create_dataset("control/reference_lookahead_target", data=np.full(n_frames, 14.5, dtype=np.float32))
        f.create_dataset(
            "control/curve_intent_state",
            data=np.array([b"STRAIGHT"] * n_frames, dtype="S16"),
        )
        f.create_dataset(
            "control/curve_local_state",
            data=np.array([b"STRAIGHT"] * n_frames, dtype="S16"),
        )
        f.create_dataset("control/sync_packet_fallback_active", data=np.zeros(n_frames, dtype=np.int8))
        f.create_dataset("trajectory/reference_point_curvature", data=ref_curvature)
        f.create_dataset("vehicle/road_frame_lane_center_offset", data=np.full(n_frames, 0.03, dtype=np.float32))
        f.create_dataset("perception/confidence", data=np.ones(n_frames, dtype=np.float32))
        f.create_dataset("perception/num_lanes_detected", data=np.full(n_frames, 2, dtype=np.int8))
        f.create_dataset("perception/left_lane_line_x", data=np.zeros(n_frames, dtype=np.float32))

    issues_data = detect_issues(recording_path)
    issues = issues_data.get("issues", [])
    mild_curve_issues = [
        i for i in issues if i.get("type") == "highway_mild_curve_underactivation"
    ]

    assert len(mild_curve_issues) == 1
    assert mild_curve_issues[0]["deep_link_target"] == "summary-section-highway-mild-curve"


def test_detects_highway_preactivation_curve_authority_missing(tmp_path: Path) -> None:
    recording_path = tmp_path / "issue_preactivation_missing.h5"
    n_frames = 20
    timestamps = np.linspace(0.0, 1.9, n_frames)
    lateral_error = np.zeros(n_frames, dtype=np.float32)
    lateral_error[6:14] = 0.82
    ref_curvature = np.zeros(n_frames, dtype=np.float32)
    ref_curvature[6:14] = 0.002
    pre_weight = np.zeros(n_frames, dtype=np.float32)
    pre_weight[6:14] = 0.62
    pre_active = np.zeros(n_frames, dtype=np.int8)

    with h5py.File(recording_path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=timestamps)
        f.create_dataset("control/steering", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=lateral_error)
        f.create_dataset("control/pp_lookahead_distance", data=np.full(n_frames, 11.0, dtype=np.float32))
        f.create_dataset("control/reference_lookahead_target", data=np.full(n_frames, 16.0, dtype=np.float32))
        f.create_dataset(
            "control/curve_intent_state",
            data=np.array([b"STRAIGHT"] * n_frames, dtype="S16"),
        )
        f.create_dataset(
            "control/curve_local_state",
            data=np.array([b"STRAIGHT"] * n_frames, dtype="S16"),
        )
        f.create_dataset(
            "control/curve_preactivation_authority_weight",
            data=pre_weight,
        )
        f.create_dataset(
            "control/curve_preactivation_authority_active",
            data=pre_active,
        )
        f.create_dataset(
            "control/curve_preactivation_blocker_mode",
            data=np.array([b"local_not_ready"] * n_frames, dtype="S32"),
        )
        f.create_dataset("control/sync_packet_fallback_active", data=np.zeros(n_frames, dtype=np.int8))
        f.create_dataset("trajectory/reference_point_curvature", data=ref_curvature)
        f.create_dataset("vehicle/road_frame_lane_center_offset", data=np.full(n_frames, 0.03, dtype=np.float32))
        f.create_dataset("perception/confidence", data=np.ones(n_frames, dtype=np.float32))
        f.create_dataset("perception/num_lanes_detected", data=np.full(n_frames, 2, dtype=np.int8))
        f.create_dataset("perception/left_lane_line_x", data=np.zeros(n_frames, dtype=np.float32))

    issues = detect_issues(recording_path).get("issues", [])
    preactivation_issues = [
        i for i in issues if i.get("type") == "highway_preactivation_curve_authority_missing"
    ]

    assert len(preactivation_issues) == 1
    assert preactivation_issues[0]["deep_link_target"] == "summary-section-highway-mild-curve"


def test_detects_curve_sustain_collapse_rearm_cycle(tmp_path: Path) -> None:
    recording_path = tmp_path / "issue_rearm_cycle.h5"
    n_frames = 20
    timestamps = np.linspace(0.0, 1.9, n_frames)
    lateral_error = np.zeros(n_frames, dtype=np.float32)
    lateral_error[5:15] = 0.82
    ref_curvature = np.zeros(n_frames, dtype=np.float32)
    ref_curvature[5:15] = 0.002
    states = np.array([b"STRAIGHT"] * n_frames, dtype="S16")
    blockers = np.array([b"none"] * n_frames, dtype="S32")
    for idx in range(5, 15):
        states[idx] = b"ENTRY" if idx % 2 == 0 else b"REARM"
        blockers[idx] = b"state_hold" if idx % 2 == 1 else b"none"

    with h5py.File(recording_path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=timestamps)
        f.create_dataset("control/steering", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=lateral_error)
        f.create_dataset("control/pp_lookahead_distance", data=np.full(n_frames, 9.5, dtype=np.float32))
        f.create_dataset("control/reference_lookahead_target", data=np.full(n_frames, 14.0, dtype=np.float32))
        f.create_dataset("control/curve_local_state", data=states)
        f.create_dataset("control/curve_intent_state", data=np.array([b"ENTRY"] * n_frames, dtype="S16"))
        f.create_dataset("control/curve_activation_blocker_mode", data=blockers)
        f.create_dataset("control/curve_local_arm_phase_deficit", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/curve_local_sustain_phase_raw", data=np.full(n_frames, 0.05, dtype=np.float32))
        f.create_dataset("control/sync_packet_fallback_active", data=np.zeros(n_frames, dtype=np.int8))
        f.create_dataset("trajectory/reference_point_curvature", data=ref_curvature)
        f.create_dataset("vehicle/road_frame_lane_center_offset", data=np.full(n_frames, 0.03, dtype=np.float32))
        f.create_dataset("perception/confidence", data=np.ones(n_frames, dtype=np.float32))
        f.create_dataset("perception/num_lanes_detected", data=np.full(n_frames, 2, dtype=np.int8))
        f.create_dataset("perception/left_lane_line_x", data=np.zeros(n_frames, dtype=np.float32))

    issues = detect_issues(recording_path).get("issues", [])
    rearm_issues = [i for i in issues if i.get("type") == "curve_sustain_collapse_rearm_cycle"]
    assert len(rearm_issues) == 1
    assert rearm_issues[0]["deep_link_target"] == "summary-section-highway-mild-curve"


def test_detects_high_speed_mild_curve_active_authority_insufficient(tmp_path: Path) -> None:
    recording_path = tmp_path / "issue_active_authority_insufficient.h5"
    n_frames = 20
    timestamps = np.linspace(0.0, 1.9, n_frames)
    lateral_error = np.zeros(n_frames, dtype=np.float32)
    lateral_error[5:15] = 0.82
    ref_curvature = np.zeros(n_frames, dtype=np.float32)
    ref_curvature[5:15] = 0.002
    preserve_weight = np.zeros(n_frames, dtype=np.float32)
    preserve_weight[5:15] = 0.10
    curve_cap_speed = np.full(n_frames, 14.45, dtype=np.float32)
    vehicle_speed = np.full(n_frames, 14.50, dtype=np.float32)

    with h5py.File(recording_path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=timestamps)
        f.create_dataset("vehicle/speed", data=vehicle_speed)
        f.create_dataset("control/steering", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=lateral_error)
        f.create_dataset("control/pp_lookahead_distance", data=np.full(n_frames, 8.0, dtype=np.float32))
        f.create_dataset("control/reference_lookahead_target", data=np.full(n_frames, 10.0, dtype=np.float32))
        f.create_dataset("control/curve_local_state", data=np.array([b"ENTRY"] * n_frames, dtype="S16"))
        f.create_dataset("control/curve_intent_state", data=np.array([b"ENTRY"] * n_frames, dtype="S16"))
        f.create_dataset("control/local_curve_reference_active", data=np.ones(n_frames, dtype=np.int8))
        f.create_dataset(
            "control/mpc_kappa_active_curve_preserve_weight",
            data=preserve_weight,
        )
        f.create_dataset(
            "control/speed_governor_curve_cap_speed",
            data=curve_cap_speed,
        )
        f.create_dataset(
            "control/speed_governor_curve_cap_reason",
            data=np.array([b"commit"] * n_frames, dtype="S32"),
        )
        f.create_dataset("control/sync_packet_fallback_active", data=np.zeros(n_frames, dtype=np.int8))
        f.create_dataset("trajectory/reference_point_curvature", data=ref_curvature)
        f.create_dataset("vehicle/road_frame_lane_center_offset", data=np.full(n_frames, 0.03, dtype=np.float32))
        f.create_dataset("perception/confidence", data=np.ones(n_frames, dtype=np.float32))
        f.create_dataset("perception/num_lanes_detected", data=np.full(n_frames, 2, dtype=np.int8))
        f.create_dataset("perception/left_lane_line_x", data=np.zeros(n_frames, dtype=np.float32))

    issues = detect_issues(recording_path).get("issues", [])
    active_issues = [
        i for i in issues if i.get("type") == "high_speed_mild_curve_active_authority_insufficient"
    ]
    assert len(active_issues) == 1
    assert active_issues[0]["deep_link_target"] == "summary-section-highway-mild-curve"
    assert active_issues[0]["root_cause"] == "curve_cap_ineffective"


def test_detects_local_curve_reference_shadow_insufficient(tmp_path: Path) -> None:
    recording_path = tmp_path / "issue_local_curve_reference_shadow_insufficient.h5"
    n_frames = 20
    timestamps = np.linspace(0.0, 1.9, n_frames)
    lateral_error = np.zeros(n_frames, dtype=np.float32)
    lateral_error[5:15] = 0.95
    ref_curvature = np.zeros(n_frames, dtype=np.float32)
    ref_curvature[5:15] = 0.002
    raw_delta = np.zeros(n_frames, dtype=np.float32)
    raw_delta[5:15] = 0.90
    capped_delta = np.zeros(n_frames, dtype=np.float32)
    capped_delta[5:15] = 0.03

    with h5py.File(recording_path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=timestamps)
        f.create_dataset("vehicle/speed", data=np.full(n_frames, 14.5, dtype=np.float32))
        f.create_dataset("control/steering", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=lateral_error)
        f.create_dataset("control/pp_lookahead_distance", data=np.full(n_frames, 6.5, dtype=np.float32))
        f.create_dataset("control/reference_lookahead_target", data=np.full(n_frames, 10.0, dtype=np.float32))
        f.create_dataset("control/curve_local_state", data=np.array([b"ENTRY"] * n_frames, dtype="S16"))
        f.create_dataset("control/curve_intent_state", data=np.array([b"ENTRY"] * n_frames, dtype="S16"))
        f.create_dataset("control/local_curve_reference_active", data=np.ones(n_frames, dtype=np.int8))
        f.create_dataset("control/local_curve_reference_shadow_only", data=np.ones(n_frames, dtype=np.int8))
        f.create_dataset("control/local_curve_reference_raw_delta_m", data=raw_delta)
        f.create_dataset("control/local_curve_reference_capped_delta_m", data=capped_delta)
        f.create_dataset(
            "control/local_curve_reference_shadow_promotion_reason",
            data=np.array([b""] * n_frames, dtype="S32"),
        )
        f.create_dataset("control/sync_packet_fallback_active", data=np.zeros(n_frames, dtype=np.int8))
        f.create_dataset("trajectory/reference_point_curvature", data=ref_curvature)
        f.create_dataset("vehicle/road_frame_lane_center_offset", data=np.full(n_frames, 0.03, dtype=np.float32))
        f.create_dataset("perception/confidence", data=np.ones(n_frames, dtype=np.float32))
        f.create_dataset("perception/num_lanes_detected", data=np.full(n_frames, 2, dtype=np.int8))
        f.create_dataset("perception/left_lane_line_x", data=np.zeros(n_frames, dtype=np.float32))

    issues = detect_issues(recording_path).get("issues", [])
    shadow_issues = [
        i for i in issues if i.get("type") == "local_curve_reference_shadow_insufficient"
    ]
    assert len(shadow_issues) == 1
    assert shadow_issues[0]["root_cause"] == "shadow_only_local_arc"
    assert shadow_issues[0]["deep_link_target"] == "summary-section-highway-mild-curve"


def test_detects_wrong_target_distractor_reference_divergence(tmp_path: Path) -> None:
    recording_path = tmp_path / "issue_wrong_target_distractor_divergence.h5"
    n_frames = 20
    timestamps = np.linspace(0.0, 1.9, n_frames)
    lateral_error = np.zeros(n_frames, dtype=np.float32)
    lateral_error[5:15] = 0.88
    ref_curvature = np.zeros(n_frames, dtype=np.float32)
    ref_curvature[5:15] = 0.002
    raw_delta = np.zeros(n_frames, dtype=np.float32)
    raw_delta[5:15] = 1.30
    capped_delta = np.zeros(n_frames, dtype=np.float32)
    capped_delta[5:15] = 0.45

    with h5py.File(recording_path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=timestamps)
        f.create_dataset("vehicle/speed", data=np.full(n_frames, 14.4, dtype=np.float32))
        f.create_dataset(
            "vehicle/radar_fwd_candidate_present",
            data=np.ones(n_frames, dtype=np.float32),
        )
        f.create_dataset(
            "vehicle/radar_fwd_reject_reason",
            data=np.array([b"opposite_direction"] * n_frames, dtype="S32"),
        )
        f.create_dataset("control/steering", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=lateral_error)
        f.create_dataset("control/pp_lookahead_distance", data=np.full(n_frames, 7.0, dtype=np.float32))
        f.create_dataset("control/reference_lookahead_target", data=np.full(n_frames, 10.0, dtype=np.float32))
        f.create_dataset("control/curve_local_state", data=np.array([b"ENTRY"] * n_frames, dtype="S16"))
        f.create_dataset("control/curve_intent_state", data=np.array([b"ENTRY"] * n_frames, dtype="S16"))
        f.create_dataset("control/local_curve_reference_active", data=np.ones(n_frames, dtype=np.int8))
        f.create_dataset(
            "control/local_curve_reference_guarded_bounded_active",
            data=np.ones(n_frames, dtype=np.int8),
        )
        f.create_dataset(
            "control/local_curve_reference_guarded_bounded_reason",
            data=np.array([b"distractor_opposite_direction"] * n_frames, dtype="S40"),
        )
        f.create_dataset("control/local_curve_reference_raw_delta_m", data=raw_delta)
        f.create_dataset("control/local_curve_reference_capped_delta_m", data=capped_delta)
        f.create_dataset(
            "control/local_curve_reference_blend_weight",
            data=np.full(n_frames, 0.35, dtype=np.float32),
        )
        f.create_dataset("control/sync_packet_fallback_active", data=np.zeros(n_frames, dtype=np.int8))
        f.create_dataset("trajectory/reference_point_curvature", data=ref_curvature)
        f.create_dataset("vehicle/road_frame_lane_center_offset", data=np.full(n_frames, 0.03, dtype=np.float32))
        f.create_dataset("perception/confidence", data=np.ones(n_frames, dtype=np.float32))
        f.create_dataset("perception/num_lanes_detected", data=np.full(n_frames, 2, dtype=np.int8))
        f.create_dataset("perception/left_lane_line_x", data=np.zeros(n_frames, dtype=np.float32))

    issues = detect_issues(recording_path).get("issues", [])
    distractor_issues = [
        i for i in issues if i.get("type") == "wrong_target_distractor_reference_divergence"
    ]
    assert len(distractor_issues) == 1
    assert distractor_issues[0]["root_cause"] == "wrong_target_distractor_reference_divergence"
    assert distractor_issues[0]["deep_link_target"] == "summary-section-highway-mild-curve"


def test_detects_mpc_curvature_bias_cancellation(tmp_path: Path) -> None:
    recording_path = tmp_path / "issue_mpc_bias_cancel.h5"
    n_frames = 20
    timestamps = np.linspace(0.0, 1.9, n_frames)
    lateral_error = np.zeros(n_frames, dtype=np.float32)
    lateral_error[5:15] = 0.80
    ref_curvature = np.zeros(n_frames, dtype=np.float32)
    ref_curvature[5:15] = 0.002
    mpc_kappa = np.zeros(n_frames, dtype=np.float32)
    mpc_kappa[5:15] = 0.0004
    bias = np.zeros(n_frames, dtype=np.float32)
    bias[5:15] = -0.0016

    with h5py.File(recording_path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=timestamps)
        f.create_dataset("control/steering", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=lateral_error)
        f.create_dataset("control/pp_lookahead_distance", data=np.full(n_frames, 7.0, dtype=np.float32))
        f.create_dataset("control/reference_lookahead_target", data=np.full(n_frames, 10.0, dtype=np.float32))
        f.create_dataset("control/curve_local_state", data=np.array([b"ENTRY"] * n_frames, dtype="S16"))
        f.create_dataset("control/curve_intent_state", data=np.array([b"ENTRY"] * n_frames, dtype="S16"))
        f.create_dataset("control/sync_packet_fallback_active", data=np.zeros(n_frames, dtype=np.int8))
        f.create_dataset("control/mpc_feasible", data=np.ones(n_frames, dtype=np.int8))
        f.create_dataset("control/mpc_fallback_active", data=np.zeros(n_frames, dtype=np.int8))
        f.create_dataset("control/mpc_kappa_ref", data=mpc_kappa)
        f.create_dataset("control/mpc_kappa_bias_correction", data=bias)
        f.create_dataset("trajectory/reference_point_curvature", data=ref_curvature)
        f.create_dataset("vehicle/road_frame_lane_center_offset", data=np.full(n_frames, 0.04, dtype=np.float32))
        f.create_dataset("perception/confidence", data=np.ones(n_frames, dtype=np.float32))
        f.create_dataset("perception/num_lanes_detected", data=np.full(n_frames, 2, dtype=np.int8))
        f.create_dataset("perception/left_lane_line_x", data=np.zeros(n_frames, dtype=np.float32))

    issues = detect_issues(recording_path).get("issues", [])
    bias_issues = [i for i in issues if i.get("type") == "mpc_curvature_bias_cancellation"]
    assert len(bias_issues) == 1
    assert bias_issues[0]["deep_link_target"] == "summary-section-highway-mild-curve"


def test_detects_mpc_gt_cross_track_semantic_mismatch(tmp_path: Path) -> None:
    recording_path = tmp_path / "issue_mpc_gt_semantic_mismatch.h5"
    n_frames = 20
    timestamps = np.linspace(0.0, 1.9, n_frames)
    lateral_error = np.zeros(n_frames, dtype=np.float32)
    lateral_error[5:15] = 0.82
    gt_used = np.zeros(n_frames, dtype=np.float32)
    gt_used[5:15] = 0.86
    gt_at_car = np.zeros(n_frames, dtype=np.float32)
    gt_lookahead = np.zeros(n_frames, dtype=np.float32)
    gt_lookahead[5:15] = 0.86

    with h5py.File(recording_path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=timestamps)
        f.create_dataset("control/steering", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=lateral_error)
        f.create_dataset("control/pp_lookahead_distance", data=np.full(n_frames, 9.0, dtype=np.float32))
        f.create_dataset("control/reference_lookahead_target", data=np.full(n_frames, 14.0, dtype=np.float32))
        f.create_dataset("control/mpc_gt_cross_track_m", data=gt_used)
        f.create_dataset("control/mpc_gt_cross_track_at_car_m", data=gt_at_car)
        f.create_dataset("control/mpc_gt_cross_track_lookahead_m", data=gt_lookahead)
        f.create_dataset("trajectory/reference_point_curvature", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/curve_intent_state", data=np.array([b"STRAIGHT"] * n_frames, dtype="S16"))
        f.create_dataset("control/curve_local_state", data=np.array([b"STRAIGHT"] * n_frames, dtype="S16"))
        f.create_dataset("control/sync_packet_fallback_active", data=np.zeros(n_frames, dtype=np.int8))
        f.create_dataset("perception/confidence", data=np.ones(n_frames, dtype=np.float32))
        f.create_dataset("perception/num_lanes_detected", data=np.full(n_frames, 2, dtype=np.int8))
        f.create_dataset("perception/left_lane_line_x", data=np.zeros(n_frames, dtype=np.float32))

    issues = detect_issues(recording_path).get("issues", [])
    semantic_issues = [
        i for i in issues if i.get("type") == "mpc_gt_cross_track_semantic_mismatch"
    ]
    assert len(semantic_issues) == 1
    assert semantic_issues[0]["deep_link_target"] == "summary-section-mpc-gt-cross-track"


def test_detects_mpc_gt_cross_track_absolute_coordinate_mismatch(tmp_path: Path) -> None:
    recording_path = tmp_path / "issue_mpc_gt_absolute_mismatch.h5"
    n_frames = 20
    timestamps = np.linspace(0.0, 1.9, n_frames)
    lateral_error = np.zeros(n_frames, dtype=np.float32)
    lateral_error[5:15] = 0.82
    gt_at_car = np.zeros(n_frames, dtype=np.float32)
    gt_at_car[5:15] = 12.0
    gt_lookahead = np.zeros(n_frames, dtype=np.float32)
    gt_lookahead[5:15] = 0.92
    road_offset = np.zeros(n_frames, dtype=np.float32)
    road_offset[5:15] = 0.03

    with h5py.File(recording_path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=timestamps)
        f.create_dataset("vehicle/road_frame_lane_center_offset", data=road_offset)
        f.create_dataset("control/steering", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=lateral_error)
        f.create_dataset("control/mpc_gt_cross_track_m", data=gt_at_car)
        f.create_dataset("control/mpc_gt_cross_track_at_car_m", data=gt_at_car)
        f.create_dataset("control/mpc_gt_cross_track_lookahead_m", data=gt_lookahead)
        f.create_dataset("trajectory/reference_point_curvature", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/curve_intent_state", data=np.array([b"STRAIGHT"] * n_frames, dtype="S16"))
        f.create_dataset("control/curve_local_state", data=np.array([b"STRAIGHT"] * n_frames, dtype="S16"))
        f.create_dataset("control/sync_packet_fallback_active", data=np.zeros(n_frames, dtype=np.int8))
        f.create_dataset("perception/confidence", data=np.ones(n_frames, dtype=np.float32))
        f.create_dataset("perception/num_lanes_detected", data=np.full(n_frames, 2, dtype=np.int8))
        f.create_dataset("perception/left_lane_line_x", data=np.zeros(n_frames, dtype=np.float32))

    issues = detect_issues(recording_path).get("issues", [])
    absolute_issues = [
        i for i in issues if i.get("type") == "mpc_gt_cross_track_absolute_coordinate_mismatch"
    ]
    assert len(absolute_issues) == 1
    assert absolute_issues[0]["deep_link_target"] == "summary-section-mpc-gt-cross-track"


def test_does_not_flag_absolute_coordinate_mismatch_for_road_frame_control_source(tmp_path: Path) -> None:
    recording_path = tmp_path / "issue_mpc_gt_absolute_mismatch_road_frame_ok.h5"
    n_frames = 20
    timestamps = np.linspace(0.0, 1.9, n_frames)
    lateral_error = np.zeros(n_frames, dtype=np.float32)
    lateral_error[5:15] = 0.82
    gt_at_car = np.zeros(n_frames, dtype=np.float32)
    gt_at_car[5:15] = 1.20
    gt_lookahead = np.zeros(n_frames, dtype=np.float32)
    gt_lookahead[5:15] = 1.10
    road_offset = np.zeros(n_frames, dtype=np.float32)
    road_offset[5:15] = 0.03

    with h5py.File(recording_path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=timestamps)
        f.create_dataset("vehicle/road_frame_lane_center_offset", data=road_offset)
        f.create_dataset("control/steering", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=lateral_error)
        f.create_dataset("control/mpc_gt_cross_track_m", data=gt_at_car)
        f.create_dataset("control/mpc_gt_cross_track_at_car_m", data=gt_at_car)
        f.create_dataset("control/mpc_gt_cross_track_lookahead_m", data=gt_lookahead)
        f.create_dataset(
            "control/mpc_gt_cross_track_control_source_code",
            data=np.array([b"road_frame_at_car"] * n_frames, dtype="S32"),
        )
        f.create_dataset("trajectory/reference_point_curvature", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/curve_intent_state", data=np.array([b"ENTRY"] * n_frames, dtype="S16"))
        f.create_dataset("control/curve_local_state", data=np.array([b"ENTRY"] * n_frames, dtype="S16"))
        f.create_dataset("control/sync_packet_fallback_active", data=np.zeros(n_frames, dtype=np.int8))
        f.create_dataset("perception/confidence", data=np.ones(n_frames, dtype=np.float32))
        f.create_dataset("perception/num_lanes_detected", data=np.full(n_frames, 2, dtype=np.int8))
        f.create_dataset("perception/left_lane_line_x", data=np.zeros(n_frames, dtype=np.float32))

    issues = detect_issues(recording_path).get("issues", [])
    absolute_issues = [
        i for i in issues if i.get("type") == "mpc_gt_cross_track_absolute_coordinate_mismatch"
    ]
    assert absolute_issues == []


def test_detects_mpc_gt_cross_track_vehicle_frame_semantic_mismatch(tmp_path: Path) -> None:
    recording_path = tmp_path / "issue_mpc_gt_vehicle_frame_semantic_mismatch.h5"
    n_frames = 20
    timestamps = np.linspace(0.0, 1.9, n_frames)
    lateral_error = np.zeros(n_frames, dtype=np.float32)
    lateral_error[5:15] = 0.82
    gt_vehicle = np.zeros(n_frames, dtype=np.float32)
    gt_vehicle[5:15] = 0.92
    gt_road = np.zeros(n_frames, dtype=np.float32)
    gt_road[5:15] = 0.03
    gt_lookahead = np.zeros(n_frames, dtype=np.float32)
    gt_lookahead[5:15] = 1.05

    with h5py.File(recording_path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=timestamps)
        f.create_dataset("control/steering", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=lateral_error)
        f.create_dataset("control/mpc_gt_cross_track_m", data=gt_vehicle)
        f.create_dataset("control/mpc_gt_cross_track_at_car_m", data=gt_vehicle)
        f.create_dataset("control/mpc_gt_cross_track_vehicle_frame_at_car_m", data=gt_vehicle)
        f.create_dataset("control/mpc_gt_cross_track_road_frame_at_car_m", data=gt_road)
        f.create_dataset("control/mpc_gt_cross_track_lookahead_m", data=gt_lookahead)
        f.create_dataset(
            "control/mpc_gt_cross_track_control_source_code",
            data=np.array([b"vehicle_frame_at_car"] * n_frames, dtype="S32"),
        )
        f.create_dataset("trajectory/reference_point_curvature", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/curve_intent_state", data=np.array([b"ENTRY"] * n_frames, dtype="S16"))
        f.create_dataset("control/curve_local_state", data=np.array([b"ENTRY"] * n_frames, dtype="S16"))
        f.create_dataset("control/sync_packet_fallback_active", data=np.zeros(n_frames, dtype=np.int8))
        f.create_dataset("perception/confidence", data=np.ones(n_frames, dtype=np.float32))
        f.create_dataset("perception/num_lanes_detected", data=np.full(n_frames, 2, dtype=np.int8))
        f.create_dataset("perception/left_lane_line_x", data=np.zeros(n_frames, dtype=np.float32))

    issues = detect_issues(recording_path).get("issues", [])
    semantic_issues = [
        i for i in issues if i.get("type") == "mpc_gt_cross_track_vehicle_frame_semantic_mismatch"
    ]
    assert len(semantic_issues) == 1
    assert semantic_issues[0]["deep_link_target"] == "summary-section-mpc-gt-cross-track"


def test_detects_wrong_target_straight_reference_drift(tmp_path: Path) -> None:
    recording_path = tmp_path / "issue_wrong_target_straight_reference_drift.h5"
    n_frames = 20
    timestamps = np.linspace(0.0, 1.9, n_frames)
    lateral_error = np.zeros(n_frames, dtype=np.float32)
    lateral_error[5:15] = 0.82

    with h5py.File(recording_path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=timestamps)
        f.create_dataset("control/steering", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=lateral_error)
        f.create_dataset("control/pp_lookahead_distance", data=np.full(n_frames, 12.0, dtype=np.float32))
        f.create_dataset(
            "control/reference_lookahead_target",
            data=np.full(n_frames, 16.0, dtype=np.float32),
        )
        f.create_dataset("trajectory/reference_point_curvature", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset(
            "control/reference_distractor_guard_active",
            data=np.concatenate(
                [
                    np.zeros(5, dtype=np.int8),
                    np.ones(10, dtype=np.int8),
                    np.zeros(5, dtype=np.int8),
                ]
            ),
        )
        f.create_dataset(
            "control/reference_distractor_guard_center_error_m",
            data=np.concatenate(
                [
                    np.zeros(5, dtype=np.float32),
                    np.full(10, 0.82, dtype=np.float32),
                    np.zeros(5, dtype=np.float32),
                ]
            ),
        )
        f.create_dataset(
            "control/reference_distractor_guard_expected_center_x_m",
            data=np.concatenate(
                [
                    np.zeros(5, dtype=np.float32),
                    np.full(10, 0.10, dtype=np.float32),
                    np.zeros(5, dtype=np.float32),
                ]
            ),
        )
        f.create_dataset(
            "control/reference_distractor_guard_trigger_weight",
            data=np.concatenate(
                [
                    np.zeros(5, dtype=np.float32),
                    np.full(10, 0.88, dtype=np.float32),
                    np.zeros(5, dtype=np.float32),
                ]
            ),
        )
        f.create_dataset("vehicle/road_frame_lane_center_offset", data=np.full(n_frames, 0.03, dtype=np.float32))
        f.create_dataset("vehicle/radar_fwd_candidate_present", data=np.ones(n_frames, dtype=np.int8))
        f.create_dataset(
            "vehicle/radar_fwd_reject_reason",
            data=np.array([b"wrong_lane"] * n_frames, dtype="S32"),
        )
        f.create_dataset(
            "control/curve_local_state",
            data=np.array([b"STRAIGHT"] * n_frames, dtype="S16"),
        )
        f.create_dataset(
            "control/curve_intent_state",
            data=np.array([b"STRAIGHT"] * n_frames, dtype="S16"),
        )
        f.create_dataset("control/sync_packet_fallback_active", data=np.zeros(n_frames, dtype=np.int8))
        f.create_dataset("perception/confidence", data=np.ones(n_frames, dtype=np.float32))
        f.create_dataset("perception/num_lanes_detected", data=np.full(n_frames, 2, dtype=np.int8))
        f.create_dataset("perception/left_lane_line_x", data=np.zeros(n_frames, dtype=np.float32))

    issues = detect_issues(recording_path).get("issues", [])
    drift_issues = [i for i in issues if i.get("type") == "wrong_target_straight_reference_drift"]
    assert len(drift_issues) == 1
    assert drift_issues[0]["deep_link_target"] == "summary-section-wrong-target-contract"


def test_detects_ego_lane_contract_invalid(tmp_path: Path) -> None:
    recording_path = tmp_path / "issue_ego_lane_contract_invalid.h5"
    n_frames = 20
    timestamps = np.linspace(0.0, 1.9, n_frames)

    with h5py.File(recording_path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=timestamps)
        f.create_dataset("control/steering", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=np.full(n_frames, 0.2, dtype=np.float32))
        f.create_dataset("control/pp_lookahead_distance", data=np.full(n_frames, 12.0, dtype=np.float32))
        f.create_dataset("control/curve_local_state", data=np.array([b"STRAIGHT"] * n_frames, dtype="S16"))
        f.create_dataset("control/curve_intent_state", data=np.array([b"STRAIGHT"] * n_frames, dtype="S16"))
        f.create_dataset("control/sync_packet_fallback_active", data=np.zeros(n_frames, dtype=np.int8))
        f.create_dataset("trajectory/reference_point_curvature", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("vehicle/road_frame_lane_center_offset", data=np.zeros(n_frames, dtype=np.float32))
        f.create_dataset("vehicle/radar_fwd_candidate_present", data=np.ones(n_frames, dtype=np.int8))
        f.create_dataset(
            "vehicle/radar_fwd_reject_reason",
            data=np.array([b"wrong_lane"] * n_frames, dtype="S32"),
        )
        f.create_dataset("ground_truth/selected_lane_index", data=np.ones(n_frames, dtype=np.int8))
        f.create_dataset("ground_truth/ego_lane_index", data=np.zeros(n_frames, dtype=np.int8))
        f.create_dataset("ground_truth/lane_selection_matches_ego", data=np.zeros(n_frames, dtype=np.int8))
        f.create_dataset(
            "ground_truth/lane_selection_source",
            data=np.array([b"selected_lane_override"] * n_frames, dtype="S32"),
        )
        f.create_dataset(
            "ground_truth/selected_lane_cross_track_road_frame_at_car",
            data=np.full(n_frames, 0.55, dtype=np.float32),
        )
        f.create_dataset(
            "ground_truth/ego_lane_cross_track_road_frame_at_car",
            data=np.full(n_frames, 0.05, dtype=np.float32),
        )
        f.create_dataset("perception/confidence", data=np.ones(n_frames, dtype=np.float32))
        f.create_dataset("perception/num_lanes_detected", data=np.full(n_frames, 2, dtype=np.int8))

    issues = detect_issues(recording_path).get("issues", [])
    ego_lane_issues = [i for i in issues if i.get("type") == "ego_lane_contract_invalid"]
    assert len(ego_lane_issues) == 1
    assert ego_lane_issues[0]["root_cause"] == "ego_lane_contract_invalid"


def test_detects_plant_actuator_nonlinearity_once_per_brake_onset(tmp_path: Path) -> None:
    """T-ACC-BRAKE-ACTUATOR-SATURATION (2026-11-04): small brake requests delivered at the friction limit are the
    plant's step response — one issue per onset, none on a proportional plant."""
    def write(path: Path, step_plant: bool) -> None:
        n = 300; dt = 0.05
        t = np.arange(n) * dt
        brake = np.zeros(n, dtype=np.float32); throttle = np.full(n, 0.10, dtype=np.float32)
        for k in range(0, n, 60):
            brake[k + 20:k + 30] = 0.03
            throttle[k + 20:k + 30] = 0.0
        v = np.empty(n, dtype=np.float32); v[0] = 5.0
        for i in range(1, n):
            b = brake[i - 1]
            a = 7.0 * throttle[i - 1] + ((-4.5 if b > 0 else 0.0) if step_plant else -5.0 * b)
            v[i] = max(0.0, v[i - 1] + a * dt)
        with h5py.File(path, "w") as f:
            f.create_dataset("vehicle/timestamps", data=t)
            f.create_dataset("vehicle/unity_time", data=t)
            f.create_dataset("vehicle/speed", data=v)
            f.create_dataset("vehicle/brake_torque", data=brake * 5000.0)
            f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("control/lateral_error", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("control/throttle", data=throttle)
            f.create_dataset("control/brake", data=brake)
            f.create_dataset("perception/confidence", data=np.ones(n, dtype=np.float32))
            f.create_dataset("perception/num_lanes_detected", data=np.full(n, 2, dtype=np.int8))
            f.create_dataset("perception/left_lane_line_x", data=np.zeros(n, dtype=np.float32))

    step = tmp_path / "step.h5"; write(step, True)
    hits = [i for i in detect_issues(step).get("issues", []) if i.get("type") == "plant_actuator_nonlinearity"]
    assert len(hits) == 5, [h["frame"] for h in hits]                     # 5 onsets in 300 frames
    assert hits[0]["root_cause"] == "brake_actuator_step_response"
    assert hits[0]["fields"]["brake_source"] == "vehicle/brake_torque/5000"
    assert hits[0]["fields"]["measured_accel_mps2"] < -2.0

    prop = tmp_path / "prop.h5"; write(prop, False)
    assert not [i for i in detect_issues(prop).get("issues", []) if i.get("type") == "plant_actuator_nonlinearity"]


def test_detects_inner_loop_mismatch_and_throttle_into_decelerating_lead(tmp_path: Path) -> None:
    """T-ACC-G2-APPROACH-AUTHORITY-UNMASKED (2026-11-04): one issue per run where the accel-tracking PID's recorded
    acceleration is > 2.5× the truth, one per onset of throttle while IDM asks ≥ 1 m/s² of braking; the latter is attributed
    to the push-back only when the mismatch is present."""
    def write(path: Path, ratio: float) -> None:
        n = 300; dt = 0.05
        t = np.arange(n) * dt
        a = np.zeros(n); a[100:160] = -2.0
        v = (10.0 + np.cumsum(a) * dt).astype(np.float32)
        idm = np.full(n, 0.5, dtype=np.float32); idm[20:40] = -1.5; idm[100:170] = -3.0; idm[200:220] = -1.5
        throttle = np.zeros(n, dtype=np.float32); throttle[20:40] = 0.08; throttle[200:220] = 0.08
        with h5py.File(path, "w") as f:
            f.create_dataset("vehicle/timestamps", data=t)
            f.create_dataset("vehicle/unity_time", data=t)
            f.create_dataset("vehicle/speed", data=v)
            f.create_dataset("vehicle/acc_active", data=np.ones(n, dtype=np.float32))
            f.create_dataset("vehicle/acc_idm_accel_mps2", data=idm)
            f.create_dataset("control/longitudinal_accel_tracking_measured_mps2", data=(np.gradient(v.astype(float), t) * ratio).astype(np.float32))
            f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("control/lateral_error", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("control/throttle", data=throttle)
            f.create_dataset("control/brake", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("perception/confidence", data=np.ones(n, dtype=np.float32))
            f.create_dataset("perception/num_lanes_detected", data=np.full(n, 2, dtype=np.int8))
            f.create_dataset("perception/left_lane_line_x", data=np.zeros(n, dtype=np.float32))

    bad = tmp_path / "bad.h5"; write(bad, 4.6)
    issues = detect_issues(bad).get("issues", [])
    mism = [i for i in issues if i.get("type") == "inner_loop_measurement_mismatch"]
    assert len(mism) == 1 and 95 <= mism[0]["frame"] <= 105 and mism[0]["root_cause"] == "accel_tracking_cross_filter_measurement", mism
    assert 4.0 <= mism[0]["fields"]["ratio_p50"] <= 5.2
    thr = [i for i in issues if i.get("type") == "throttle_into_decelerating_lead"]
    assert [i["frame"] for i in thr] == [20, 200] and all(i["root_cause"] == "accel_tracking_push_back" for i in thr), thr

    good = tmp_path / "good.h5"; write(good, 1.0)
    issues = detect_issues(good).get("issues", [])
    assert not [i for i in issues if i.get("type") == "inner_loop_measurement_mismatch"]
    thr = [i for i in issues if i.get("type") == "throttle_into_decelerating_lead"]
    assert [i["frame"] for i in thr] == [20, 200] and all(i["root_cause"] == "unexplained" for i in thr), thr


def test_detects_speed_hold_shortfall_on_planner_owned_steady_frames(tmp_path: Path) -> None:
    """T-LONG-ARC-SPEED-SHORTFALL (2026-11-07): one issue per run (≥ 60 frames) where a planner-owned frame sits > 0.1 m/s
    off target_speed_final with the accel command inside the 0.05 m/s² deadband; ACC-owned frames are not counted."""
    def write(path: Path, err: float, acc: bool, cmd: float) -> None:
        n = 400; dt = 0.05
        t = np.arange(n) * dt
        v = (5.60 + err + 0.01 * np.sin(t)).astype(np.float32)
        with h5py.File(path, "w") as f:
            f.create_dataset("vehicle/timestamps", data=t)
            f.create_dataset("vehicle/unity_time", data=t)
            f.create_dataset("vehicle/speed", data=v)
            f.create_dataset("vehicle/acc_active", data=np.full(n, 1.0 if acc else 0.0, dtype=np.float32))
            f.create_dataset("control/target_speed_final", data=np.full(n, 5.60, dtype=np.float32))
            f.create_dataset("control/speed_owner_binding", data=np.array([b"profile"] * n))
            f.create_dataset("control/longitudinal_accel_cmd_raw", data=np.full(n, cmd, dtype=np.float32))
            f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("control/lateral_error", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("control/throttle", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("control/brake", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("perception/confidence", data=np.ones(n, dtype=np.float32))
            f.create_dataset("perception/num_lanes_detected", data=np.full(n, 2, dtype=np.int8))
            f.create_dataset("perception/left_lane_line_x", data=np.zeros(n, dtype=np.float32))

    bad = tmp_path / "hold_bad.h5"; write(bad, err=-0.13, acc=False, cmd=0.0)
    issues = [i for i in detect_issues(bad).get("issues", []) if i.get("type") == "speed_hold_shortfall"]
    assert len(issues) == 1 and issues[0]["root_cause"] == "outer_speed_loop_inactive", issues
    assert abs(issues[0]["fields"]["err_median_mps"] + 0.13) < 0.02 and issues[0]["fields"]["frames"] >= 300

    pushing = tmp_path / "hold_pushing.h5"; write(pushing, err=-0.13, acc=False, cmd=0.12)   # the outer loop IS acting
    assert not [i for i in detect_issues(pushing).get("issues", []) if i.get("type") == "speed_hold_shortfall"]
    acc = tmp_path / "hold_acc.h5"; write(acc, err=-0.13, acc=True, cmd=0.0)                 # ACC owns the speed
    assert not [i for i in detect_issues(acc).get("issues", []) if i.get("type") == "speed_hold_shortfall"]


def test_detects_posted_limit_unbound_and_measures_hold_against_the_limit(tmp_path: Path) -> None:
    """T-LONG-POSTED-LIMIT-NOT-IN-TARGET (2026-11-08): a legacy hairpin straight (target 12.0, posted 6.706, car 6.63 on Unity's clamp)
    is one `posted_limit_unbound` run; the speed_hold_shortfall detector measures against min(target, limit) so the 5.4 m/s "error"
    does not become a hold issue, and a run whose target equals the posted limit is silent."""
    def write(path: Path, target: float, limit: float) -> None:
        n = 400; dt = 0.05
        t = np.arange(n) * dt
        v = (6.63 + 0.01 * np.sin(t)).astype(np.float32)
        with h5py.File(path, "w") as f:
            f.create_dataset("vehicle/timestamps", data=t)
            f.create_dataset("vehicle/unity_time", data=t)
            f.create_dataset("vehicle/speed", data=v)
            f.create_dataset("vehicle/speed_limit", data=np.full(n, limit, dtype=np.float32))
            f.create_dataset("vehicle/acc_active", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("control/target_speed_final", data=np.full(n, target, dtype=np.float32))
            f.create_dataset("control/speed_owner_binding", data=np.array([b"target_limit"] * n))
            f.create_dataset("control/longitudinal_accel_cmd_raw", data=np.full(n, 0.54, dtype=np.float32))
            f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("control/lateral_error", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("control/throttle", data=np.full(n, 0.45, dtype=np.float32))
            f.create_dataset("control/brake", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("perception/confidence", data=np.ones(n, dtype=np.float32))
            f.create_dataset("perception/num_lanes_detected", data=np.full(n, 2, dtype=np.int8))
            f.create_dataset("perception/left_lane_line_x", data=np.zeros(n, dtype=np.float32))

    legacy = tmp_path / "posted_legacy.h5"; write(legacy, target=12.0, limit=6.706)
    issues = detect_issues(legacy).get("issues", [])
    unbound = [i for i in issues if i.get("type") == "posted_limit_unbound"]
    assert len(unbound) == 1 and unbound[0]["root_cause"] == "posted_limit_not_in_owner_chain", unbound
    assert abs(unbound[0]["fields"]["posted_limit_mps"] - 6.706) < 0.01 and unbound[0]["fields"]["target_median_mps"] == 12.0
    assert not [i for i in issues if i.get("type") == "speed_hold_shortfall"]       # the command is outside the deadband anyway
    bound = tmp_path / "posted_bound.h5"; write(bound, target=6.706, limit=6.706)
    assert not [i for i in detect_issues(bound).get("issues", []) if i.get("type") == "posted_limit_unbound"]


def test_detects_throttle_attenuated_near_limit_only_on_the_legacy_plant(tmp_path: Path) -> None:
    """T-UNITY-SPEED-PREVENTION-BAND (2026-11-08): throttle_effective < 0.5 × command for ≥ 2 s above 0.90 of the posted limit."""
    def write(path: Path, delivery: float | None) -> None:
        n = 400; dt = 0.05; t = np.arange(n) * dt; limit = 6.706
        v = (0.975 * limit + 0.005 * np.sin(t)).astype(np.float32)
        with h5py.File(path, "w") as f:
            f.create_dataset("vehicle/timestamps", data=t); f.create_dataset("vehicle/unity_time", data=t)
            f.create_dataset("vehicle/speed", data=v)
            f.create_dataset("vehicle/speed_limit", data=np.full(n, limit, dtype=np.float32))
            f.create_dataset("vehicle/acc_active", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("control/target_speed_final", data=np.full(n, limit, dtype=np.float32))
            f.create_dataset("control/speed_owner_binding", data=np.array([b"posted_limit"] * n))
            f.create_dataset("control/longitudinal_accel_cmd_raw", data=np.full(n, 0.05, dtype=np.float32))
            f.create_dataset("control/throttle", data=np.full(n, 0.04, dtype=np.float32))
            if delivery is not None:
                f.create_dataset("vehicle/throttle_effective", data=np.full(n, 0.04 * delivery, dtype=np.float32))
            f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("control/lateral_error", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("control/brake", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("perception/confidence", data=np.ones(n, dtype=np.float32))
            f.create_dataset("perception/num_lanes_detected", data=np.full(n, 2, dtype=np.int8))
            f.create_dataset("perception/left_lane_line_x", data=np.zeros(n, dtype=np.float32))
    legacy = tmp_path / "band_legacy.h5"; write(legacy, 0.15)
    issues = [i for i in detect_issues(legacy).get("issues", []) if i.get("type") == "throttle_attenuated_near_limit"]
    assert len(issues) == 1 and issues[0]["root_cause"] == "unity_speed_prevention_band" and issues[0]["fields"]["delivery_median"] < 0.2, issues
    new = tmp_path / "band_new.h5"; write(new, 1.0)
    assert not [i for i in detect_issues(new).get("issues", []) if i.get("type") == "throttle_attenuated_near_limit"]
    absent = tmp_path / "band_absent.h5"; write(absent, None)
    assert not [i for i in detect_issues(absent).get("issues", []) if i.get("type") == "throttle_attenuated_near_limit"]


def test_detects_the_tyre_limit_cycle_only_at_steady_pedals(tmp_path: Path) -> None:
    """T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS (2026-11-08): |forward slip| > 0.3 for ≥ 2 s with throttle < 0.15 and brake < 0.1."""
    def write(path: Path, slip: float, throttle: float) -> None:
        n = 400; t = np.arange(n) * 0.035
        with h5py.File(path, "w") as f:
            f.create_dataset("vehicle/timestamps", data=t); f.create_dataset("vehicle/unity_time", data=t)
            f.create_dataset("vehicle/speed", data=np.full(n, 6.4, dtype=np.float32))
            sl = (slip * np.where(np.arange(n) % 2 == 0, 1.0, -1.0))[:, None] * np.ones((n, 4))
            f.create_dataset("vehicle/wheel_forward_slip", data=sl.astype(np.float32))
            f.create_dataset("control/throttle", data=np.full(n, throttle, dtype=np.float32))
            f.create_dataset("control/brake", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("control/lateral_error", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("perception/confidence", data=np.ones(n, dtype=np.float32))
            f.create_dataset("perception/num_lanes_detected", data=np.full(n, 2, dtype=np.int8))
            f.create_dataset("perception/left_lane_line_x", data=np.zeros(n, dtype=np.float32))
    bad = tmp_path / "tyre_bad.h5"; write(bad, 0.45, 0.04)
    issues = [i for i in detect_issues(bad).get("issues", []) if i.get("type") == "tyre_limit_cycle"]
    assert len(issues) == 1 and issues[0]["root_cause"] == "wheelcollider_substep_instability" and issues[0]["fields"]["slip_median"] > 0.4, issues
    good = tmp_path / "tyre_good.h5"; write(good, 0.004, 0.04)
    assert not [i for i in detect_issues(good).get("issues", []) if i.get("type") == "tyre_limit_cycle"]
    launch = tmp_path / "tyre_launch.h5"; write(launch, 0.45, 0.6)
    assert not [i for i in detect_issues(launch).get("issues", []) if i.get("type") == "tyre_limit_cycle"]


def test_detects_unintended_lane_crossing_and_failed_lane_change(tmp_path: Path) -> None:
    """LaneCompliance (T-CAP-MULTILANE-HIGHWAY Phase 0, 2026-11-08): an excursion without intent and a change that never completes."""
    n = 1400; dt = 0.035; t = np.arange(n) * dt
    ct = np.zeros(n); ct[700:712] = 1.2
    target = np.ones(n, dtype=np.int32); target[1000:] = 0            # intent at 35 s, car never moves → failed
    p = tmp_path / "lane.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("vehicle/unity_time", data=t); f.create_dataset("vehicle/timestamps", data=t)
        f.create_dataset("vehicle/speed", data=np.full(n, 10.0, dtype=np.float32))
        f.create_dataset("ground_truth/selected_lane_index", data=np.ones(n, dtype=np.int32))
        f.create_dataset("ground_truth/ego_lane_index", data=np.ones(n, dtype=np.int32))
        f.create_dataset("ground_truth/selected_lane_center_offset_road_frame", data=np.full(n, 1.8, dtype=np.float32))
        f.create_dataset("ground_truth/ego_lane_center_offset_road_frame", data=np.full(n, 1.8, dtype=np.float32))
        f.create_dataset("ground_truth/selected_lane_cross_track_road_frame_at_car", data=ct.astype(np.float32))
        f.create_dataset("ground_truth/left_lane_line_x", data=np.full(n, -1.8, dtype=np.float32))
        f.create_dataset("ground_truth/right_lane_line_x", data=np.full(n, 1.8, dtype=np.float32))
        f.create_dataset("control/target_lane_index", data=target)
        f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/throttle", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/brake", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("perception/confidence", data=np.ones(n, dtype=np.float32))
        f.create_dataset("perception/num_lanes_detected", data=np.full(n, 2, dtype=np.int8))
        f.create_dataset("perception/left_lane_line_x", data=np.zeros(n, dtype=np.float32))
    issues = detect_issues(p).get("issues", [])
    cross = [i for i in issues if i.get("type") == "unintended_lane_crossing"]
    assert len(cross) == 1 and cross[0]["frame"] == 700 and cross[0]["root_cause"] == "unintended_lane_departure", cross
    failed = [i for i in issues if i.get("type") == "lane_change_failed"]
    assert len(failed) == 1 and failed[0]["fields"]["outcome"] == "failed", failed
