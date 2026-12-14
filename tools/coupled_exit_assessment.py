"""Causal, offline counterfactual of an observed yield proposal and shared path."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import math

import h5py
import numpy as np
import yaml

from av_stack.lane_change_reference import LaneChangePath
from av_stack.lane_model import lane_center_offset
from behavior.lane_change import (
    LaneChangeConfig,
    change_duration_s,
    predict_in_lane_time_s,
    LaneTraffic,
    PREDICT_DT_S,
)
from behavior.maneuver_assessment import AssessmentActor, assess, finite, unavailable
from behavior.matching_reference import matching_reference
from physics_clock_contract import parse_physics_clock
from tools.exit_execution import runtime_config, recorded_network


def not_applicable(reason):
    result = unavailable(reason)
    result["profile_result"] = "not_applicable"
    return result


def assess_snapshot(
    *,
    now,
    row,
    feedback,
    positions,
    speeds,
    desired_speeds,
    reactions,
    cfg,
    network,
    actor_lanes,
    clock_verified
):
    """All dynamic inputs belong to exactly one original native frame."""
    if not row.get("requested"):
        return not_applicable("no_requested_maneuver")
    y = row.get("yield_plan") or {}
    if y.get("cap_mps") is None:
        return not_applicable("no_active_yield_reference")
    if (
        not clock_verified
        or not row.get("source_available")
        or not feedback.get("local_candidate_eligible")
        or any(
            v is None or abs(finite(v) - now) > 1e-6
            for v in (row.get("time_s"), feedback.get("time_s"), y.get("time_s"))
        )
    ):
        return unavailable("current_native_camera_route_epoch_mismatch")
    coverage = row.get("traffic") or {}
    if (
        coverage.get("source") != "gt_lane_table"
        or not all(coverage.get(k) for k in ("fresh", "front", "side", "rear"))
        or abs(finite(coverage.get("observed_time_s")) - now) > 1e-6
    ):
        return unavailable("current_complete_traffic_required")
    if row["state"] not in ("approach", "prepare_exit"):
        return not_applicable("counterfactual_requires_uncommitted_approach")
    speed = row.get("decision_diagnostics", {}).get("speed_plan", {})
    if speed.get("final_owner") != "exit_yield":
        return unavailable("unclipped_internal_reference_state_not_recorded")
    free_flow = finite(speed.get("design_free_flow_mps"), 0)
    if free_flow <= 0:
        return unavailable("exact_free_flow_input_missing")
    lc = LaneChangeConfig.from_config(cfg)
    count = len(actor_lanes)
    arrays = (positions, speeds, desired_speeds, reactions)
    if any(len(values) != count for values in arrays) or any(
        type(lane) is not int for lane in actor_lanes
    ):
        return unavailable("complete_actor_identity_arrays_required")
    for values in arrays:
        for value in values:
            finite(value, 0)
    if any(v != 1 for v in reactions):
        return unavailable("unmodeled_actor_reaction")
    pair = y.get("pair")
    try:
        index = int(pair[0].removeprefix("traffic/"))
        if pair[0] != "traffic/" + str(index) or not 0 <= index < count:
            raise ValueError()
    except (TypeError, ValueError, IndexError, AttributeError):
        return unavailable("selected_current_actor_missing")
    mean = np.asarray(feedback.get("mean"), float)
    covariance = np.asarray(feedback.get("covariance"), float)
    if (
        mean.shape != (4,)
        or covariance.shape != (4, 4)
        or not np.isfinite(mean).all()
        or not np.isfinite(covariance).all()
        or not np.allclose(covariance, covariance.T, atol=1e-12)
        or np.linalg.eigvalsh(covariance).min() < -1e-12
    ):
        return unavailable("current_camera_covariance_required")
    road_id = feedback.get("road_id")
    if road_id != network.topology.root_road_id or road_id != row.get("road_id"):
        return unavailable("common_root_road_frame_required")
    section = network.topology.roads[road_id].section(float(mean[0]))
    layout = section.layout(float(mean[0]))
    lanes = list(layout)
    physical = feedback.get("physical_lane_index")
    connection = network.topology.connections[cfg["behavior"]["route_intent"]["connection_id"]]
    goal = lanes.index(connection.from_lane)
    if type(physical) is not int or not 0 <= physical < len(lanes):
        return unavailable("current_physical_lane_required")
    if abs(goal - physical) != 1 or feedback.get("target_lane_index") != physical:
        return not_applicable("adjacent_from_rest_counterfactual_only")
    if actor_lanes[index] != goal:
        return unavailable("selected_actor_outside_target_lane")
    width = layout[lanes[physical]][1]
    if any(not math.isclose(v[1], width) for v in layout.values()):
        return unavailable("uniform_lane_frame_required")
    design = max(finite(speed.get("current_mps"), 0), free_flow)
    duration, _ = change_duration_s(lc, width, design, ((0.0, 0.0), (1e6, 0.0)))
    if not math.isfinite(duration) or duration > lc.max_duration_s:
        return unavailable("production_path_budget_unavailable")
    station = float(mean[0])
    path = LaneChangePath.minimum_jerk(
        station,
        lane_center_offset(physical, len(lanes), width),
        lane_center_offset(goal, len(lanes), width),
        duration * design,
        physical,
        goal,
        design_speed_mps=design,
        t0=now,
    )
    road = network.topology.roads[road_id]
    if path.u0 + path.length_m > road.length_m:
        return unavailable("path_exceeds_recorded_road")
    sections = [
        s for s in road.sections if s.start_m <= path.u0 + path.length_m and s.end_m >= station
    ]
    if any(
        s.layout(max(station, s.start_m)) != layout
        or s.layout(min(path.u0 + path.length_m, s.end_m)) != layout
        for s in sections
    ):
        return unavailable("changing_lane_layout_not_supported")
    footprint_margin = math.hypot(4.43, lc.car_width_m) / 2 + 3 * math.sqrt(
        max(0, float(covariance[0, 0]))
    )
    segments = [
        s
        for s in network.curves[road_id].segments
        if s.start_m <= path.u0 + path.length_m + footprint_margin
        and s.end_m >= station - footprint_margin
    ]
    straight = bool(segments) and all(s.curvature_right_per_m == 0 for s in segments)
    crossed = section.crossed_boundaries((lanes[physical], lanes[goal]))
    permitted = bool(
        cfg["track"].get("lane_change_permitted")
        and set(crossed) <= section.crossable
        and not network.topology.crossing_blocked(
            road_id,
            crossed,
            max(0, station - footprint_margin),
            station + path.length_m + footprint_margin,
        )
    )
    lon = cfg["control"]["longitudinal"]
    match = max(lc.min_speed_ratio * free_flow, min(free_flow, float(speeds[index])))
    ramp = matching_reference(
        lc,
        cap_mps=y["cap_mps"],
        cap_accel_mps2=y.get("cap_accel_mps2"),
        match_mps=match,
        reference_accel_mps2=lon["speed_loop_max_mps2"],
        reference_jerk_mps3=lon["max_jerk"],
    )
    actors = tuple(
        AssessmentActor(
            "traffic/" + str(i),
            lane,
            float(positions[i]),
            float(speeds[i]),
            float(desired_speeds[i]),
            1.0,
            0.0,
        )
        for i, lane in enumerate(actor_lanes)
    )
    lateral = abs(float(mean[1]) - path.y0) + sum(
        finite(feedback.get(k), 0)
        for k in (
            "position_bound_3sigma_m",
            "heading_displacement_bound_3sigma_m",
            "delivery_reserve_m",
        )
    )
    result = assess(
        ramp=ramp,
        path=path,
        actors=actors,
        cfg=lc,
        lane_count=len(lanes),
        lane_width_m=width,
        station_bound_m=3 * math.sqrt(max(0, float(covariance[0, 0]))),
        lateral_bound_m=lateral,
        deadline_station_m=connection.decision_station_m,
        crossing_permitted=permitted,
        source_verified=True,
        reference_accel_limit_mps2=lon["speed_loop_max_mps2"],
        reference_jerk_limit_mps3=lon["max_jerk"],
        free_flow_mps=free_flow,
        straight_road=straight,
    )
    # A comparison using the existing model with zero lead acceleration. The
    # historical owner's filtered acceleration is not reconstructed or guessed.
    traffic = LaneTraffic()
    for a in actors:
        delta = a.station_m - station
        traffic.add(a.lane, max(0, abs(delta) - 4.465), a.speed_mps, ahead=delta >= 0)
    model_time = predict_in_lane_time_s(
        lc, width, path.length_m, speed["current_mps"], free_flow, traffic.leader(physical)
    )
    result["comparison"] = dict(
        idm_model_zero_lead_acceleration_time_s=model_time if math.isfinite(model_time) else None,
        actual_recorded_owner_prediction_s=row.get("decision_diagnostics", {})
        .get("timing", {})
        .get("predicted_in_lane_s"),
        idm_comparison_lead_acceleration_assumed_zero=True,
        existing_idm_model_is_actual_ramp=False,
        actual_ego_speed_mps=speed["current_mps"],
        reference_initial_speed_mps=ramp.knots[0].speed_mps,
        initial_speed_tracking_error_mps=speed["current_mps"] - ramp.knots[0].speed_mps,
        observed_navigation_state=row["state"],
        observed_current_proposal_gap=y.get("target_gap_currently_safe"),
    )
    result["checks"]["stronger_future_longitudinal_constraints"] = dict(
        status="not_evaluated", reason="future_acc_stop_and_speed_caps_not_known"
    )
    result["counterfactual"] = dict(
        action="commit_adjacent_path_now_then_match_current_selected_actor",
        source_time_s=now,
        selected_pair=pair,
        match_mps=match,
        path=asdict(path),
        speed_ramp_knots=[
            asdict(k)
            for k in ramp.knots
            if k.time_s
            <= (result.get("metrics", {}).get("completion_time_s") or ramp.knots[-1].time_s)
            + PREDICT_DT_S
        ],
        assumptions=[
            "Ideal tracking of the proposed reference, not predicted actual vehicle motion.",
            "Actor velocities and selected matching speed frozen at this frame.",
            "Current camera/actor bounds only; future process growth remains unknown.",
            "No qualification of an earlier closed-loop maneuver or lost opportunity.",
        ],
    )
    return result


def analyze(recording, *, frames, output):
    path = Path(recording)
    out = Path(output)
    if out.exists():
        raise ValueError("Output must be new")
    if (
        not frames
        or len(set(frames)) != len(frames)
        or any(type(i) is not int or i < 0 for i in frames)
    ):
        raise ValueError("Explicit unique original frame indices required")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    results = []
    with h5py.File(path, "r") as f:
        cfg = runtime_config(f)
        network = recorded_network(f)
        # Static lanes only; no actor speed profiles or future schedules read.
        source = yaml.safe_load(cfg["track"]["connected_source_yaml"])
        declarations = [a for a in source.get("traffic_actors", []) if a.get("enabled", True)]
        if source.get("lead_vehicle", {}).get("enabled", False):
            declarations.insert(0, source["lead_vehicle"])
        lanes = tuple(a.get("lane") for a in declarations)
        for index in frames:
            if index >= len(f["vehicle/physics_clock_json"]):
                raise ValueError("Frame outside original recording")
            parsed = parse_physics_clock(
                f["vehicle/physics_clock_json"][index].decode(),
                expected_kind="vehicle",
                expected_unity_frame_count=int(f["vehicle/unity_frame_count"][index]),
            )
            now = (
                parsed.clock.physics_time_s
                if parsed.clock is not None and parsed.clock.pose_clock_supported
                else None
            )
            if now is None:
                result = unavailable("direct_native_clock_required")
            else:
                try:
                    result = assess_snapshot(
                        now=now,
                        row=json.loads(f["control/route_intent_json"][index]),
                        feedback=json.loads(f["control/lane_feedback_json"][index]),
                        positions=f["vehicle/traffic_actor_station_m"][index].tolist(),
                        speeds=f["vehicle/traffic_actor_speed_mps"][index].tolist(),
                        desired_speeds=f["vehicle/traffic_actor_desired_speed_mps"][index].tolist(),
                        reactions=f["vehicle/traffic_actor_reaction"][index].tolist(),
                        cfg=cfg,
                        network=network,
                        actor_lanes=lanes,
                        clock_verified=True,
                    )
                except (ValueError, TypeError, KeyError, IndexError) as error:
                    result = unavailable(
                        "recorded_input_unavailable:" + type(error).__name__ + ":" + str(error)
                    )
            results.append(dict(frame=index, source_time_s=now, assessment=result))
    after = hashlib.sha256(path.read_bytes()).hexdigest()
    if before != after:
        raise ValueError("Recording changed during read-only analysis")
    report = dict(
        schema_version="coupled_exit_counterfactual_v1",
        evidence_scope="historical_offline_reference_counterfactual",
        source_recording=str(path.resolve()),
        source_sha256=before,
        changes_commands=False,
        whole_maneuver_feasibility="not_evaluated",
        qualifies_earlier_maneuver=False,
        analysis_source_sha256={
            str(p.relative_to(Path(__file__).resolve().parents[1])): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in (
                Path(__file__),
                Path(__file__).resolve().parents[1] / "behavior/maneuver_assessment.py",
                Path(__file__).resolve().parents[1] / "behavior/matching_reference.py",
            )
        },
        results=results,
    )
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
