"""Read-only coordinated timing replay from original native/JSON artifacts.

Never unpickle recording inputs. The frozen producer receipt identifies the
model; native source values, exact pre-control parity, path geometry and the
common interval assessment are checked independently of the runtime's pass flag.
Physical execution and future-error grading remain separate required gates.
"""
from dataclasses import replace
import json
import math

import numpy as np

from av_stack.lane_change_reference import LaneChangePath
from av_stack.lane_model import lane_center_offset
from behavior.coordinated_assessment import assess
from behavior.coordination_evidence import verify_qualification
from behavior.lane_change import LaneChangeConfig, change_duration_s
from tools.coordinated_prediction_validation import completed_artifact, modeled_actor_row


def replay_commit(f, event, rows):
    frame = event["frame"]
    row = rows[frame]
    decision = row.get("coordination_decision")
    if not decision or decision.get("result") == "unavailable":
        return None
    if decision.get("result") != "pass":
        raise ValueError("Blocked coordinated candidate committed")
    cfg = json.loads(f["meta/runtime_config_json"][0])
    if cfg["behavior"]["route_intent"].get("coordination_mode") != "enabled":
        raise ValueError("Coordinated timing requires explicit enabled mode")
    references = [
        r["coordination_prediction"]
        for r in rows
        if r.get("coordination_prediction", {}).get("state") == "shadow"
        and r["coordination_prediction"].get("source_recording_frame") == frame
        and r["coordination_prediction"].get("role") == "executed_commit"
    ]
    if len(references) != 1:
        raise ValueError("Exactly one original commit snapshot required")
    reference = references[0]
    prediction = completed_artifact(reference, f.filename)
    # Offline readers preserve a historical producer's source identity. Runtime
    # startup uses the stricter current-source check; no old receipt enables it.
    model_configuration = prediction["model_configuration"]
    qualification = verify_qualification(
        prediction["model_qualification_packet"].encode(),
        model_configuration,
        require_current_sources=False,
    )
    if prediction["model_identity"] != qualification.identity:
        raise ValueError("Producer model differs from qualified receipt")
    if qualification.receipt_sha256 != decision["model_qualification_sha256"]:
        raise ValueError("Decision and model qualification differ")
    feedback = json.loads(f["control/lane_feedback_json"][frame])
    state = feedback["state"]
    first = prediction["trace"][0]
    if (
        prediction["source_recording_frame"] != frame
        or prediction["source_unity_frame_count"] != int(f["vehicle/unity_frame_count"][frame])
        or prediction["source_time_s"] != state["time_s"]
        or decision["time_s"] != state["time_s"]
        or first["station_m"] != feedback["mean"][0]
        or np.float32(first["speed_mps"]) != np.float32(f["vehicle/speed"][frame])
    ):
        raise ValueError("Coordinated source differs from original native/estimated state")
    native_actor_values = modeled_actor_row(
        f["vehicle/traffic_actor_station_m"][frame],
        f["vehicle/traffic_actor_speed_mps"][frame],
        len(first["actors"]),
        f["vehicle/traffic_actor_count"][frame] if "vehicle/traffic_actor_count" in f else None,
    )
    for (key, field), native in zip(
        [
            ("station_m", "vehicle/traffic_actor_station_m"),
            ("speed_mps", "vehicle/traffic_actor_speed_mps"),
        ],
        native_actor_values,
    ):
        if not np.array_equal(
            np.asarray([a[key] for a in first["actors"]], np.float32),
            np.asarray(native, np.float32),
        ):
            raise ValueError("Coordinated actor source differs from original native state")
    for key, value in prediction["first_control"].items():
        expected = decision["first_control"][key]
        if isinstance(value, (int, float)) and type(value) is not bool:
            equal = type(expected) in (int, float) and math.isclose(
                value, expected, rel_tol=0.0, abs_tol=1e-9
            )
        else:
            equal = value == expected
        if not equal:
            raise ValueError("Admission preview differs from actual first control: " + key)
    for key in ("throttle", "brake"):
        if abs(first[key] - float(f["control/" + key][frame])) > 1e-6:
            raise ValueError("First predicted command differs from actual sent command")
    path = LaneChangePath(**prediction["path"])
    if (
        prediction["path"] != decision["path"]
        or path.from_lane != event["from"]
        or path.to_lane != event["to"]
    ):
        raise ValueError("Admitted and executed path differ")
    from tools.exit_execution import recorded_network

    network = recorded_network(f)
    connection = network.topology.connections[cfg["behavior"]["route_intent"]["connection_id"]]
    layout = list(
        network.topology.roads[connection.from_road].section(path.u0).layout(path.u0).values()
    )
    count = len(layout)
    width = layout[path.from_lane][1]
    # Native GroundTruthReporter divides float road width by integer lane
    # count. For an odd count this can differ from directly rounding width.
    # Reproduce that producer arithmetic exactly; do not add a tolerance.
    if int(f["ground_truth/lane_count"][frame]) != count or np.float32(
        event.get("lane_width_m")
    ) != np.float32(np.float32(count * width) / np.float32(count)):
        raise ValueError("Recorded lane frame differs from source geometry")
    complete_model_config = dict(model_configuration)
    complete_model_config["behavior"] = dict(lane_change=complete_model_config.pop("lane_change"))
    lane_cfg = LaneChangeConfig.from_config(complete_model_config)
    design = max(first["speed_mps"], path.design_speed_mps, 0.5)
    duration, _ = change_duration_s(lane_cfg, width, design, None)
    if (
        not math.isclose(path.length_m, duration * design, abs_tol=1e-5)
        or not math.isclose(path.length_m, event["length_m"], abs_tol=1e-4)
        or path.u0 != first["station_m"]
        or path.slope0 != 0
        or path.curv0 != 0
        or path.y0 != lane_center_offset(path.from_lane, count, width)
        or path.y1 != lane_center_offset(path.to_lane, count, width)
    ):
        raise ValueError("Coordinated path is not the production from-rest candidate")
    if any(
        s.curvature_right_per_m != 0
        for s in network.curves[connection.from_road].segments
        if s.start_m <= path.u0 + path.length_m and s.end_m >= path.u0
    ):
        raise ValueError("Coordinated replay is outside straight-road domain")
    covariance = feedback["covariance"]
    envelope = qualification.envelope(3 * math.sqrt(covariance[0][0]))
    arguments = dict(
        envelope=envelope,
        cfg=lane_cfg,
        lane_count=count,
        lane_width_m=width,
        lateral_bound_m=3 * math.sqrt(covariance[1][1]) + lane_cfg.abort_tracking_margin_m,
        deadline_station_m=connection.decision_station_m,
        crossing_permitted=True,
        source_verified=True,
        free_flow_mps=prediction["source_free_flow_mps"],
        straight_road=True,
    )
    primary = assess(prediction=prediction, path=path, **arguments)
    hold = prediction["recovery_forecast"]
    hold_path = LaneChangePath(**hold["path"])
    expected_hold = replace(path, y1=path.y0, to_lane=path.from_lane)
    if hold_path != expected_hold:
        raise ValueError("Recovery is not the same-source origin hold")
    recovery = assess(
        prediction=hold, path=hold_path, recovery=True, existing_acc_hold=True, **arguments
    )
    if any(p["result"] != "conditional_pass" for p in (primary, recovery)):
        raise ValueError("Complete coordinated crossing/hold does not replay")
    time = primary["metrics"]["target_lane_time_s"]
    if abs(time - decision["primary"]["metrics"]["target_lane_time_s"]) > 1e-8:
        raise ValueError("Recorded model time differs from common-timeline replay")
    return time
