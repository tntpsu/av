"""Independent native clock/registry/camera checks and advisory replay."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import yaml

from av_stack.native_merge_shadow import NativeCameraMergeShadow, native_view, xyz
from physics_clock_contract import parse_physics_clock
from perception.lane_state import wrap_angle
from tools.camera_lane_feedback import analyze_camera_lane_feedback
from tools.exit_execution import recorded_network, runtime_config
from tools.merge_shadow_validation import decode


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def analyze_native_merge(recording, observations, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    packets = [decode(line) for line in Path(observations).read_text().splitlines() if line.strip()]
    failures = []
    source_errors = []
    native_moving = 0
    native_valid = 0
    lookup = {}
    last = None
    identities = None
    with h5py.File(recording, "r") as f:
        cfg = runtime_config(f)
        network = recorded_network(f)
        route = cfg["behavior"]["route_intent"]
        raw = cfg["track"].get("connected_source_yaml") or Path(route["track_path"]).read_text()
        track = yaml.safe_load(raw)
        expected = sum(a.get("enabled", True) is not False for a in track.get("traffic_actors", []))
        if (track.get("lead_vehicle") or {}).get("enabled", False):
            expected += 1
        runtime = NativeCameraMergeShadow(
            network,
            cfg,
            track_sha256=route["track_sha256"],
            expected_actors=expected,
            posted_limit_mps=track["speed_limit"],
        )
        for packet in packets:
            try:
                frame = packet["unity_frame_count"]
                epoch = decode(packet["physics_clock_json"])["physics_time_s"]
                identity = (packet["batch_id"], frame, epoch)
                if last is not None and not (
                    identity[0] == last[0] + 1 and frame > last[1] and epoch >= last[2]
                ):
                    raise ValueError("Native original sequence is conflicting/reversed")
                last = identity
                key = (frame, epoch)
                if key in lookup:
                    raise ValueError("Duplicate native frame/epoch")
                lookup[key] = packet
                moving = float(packet["own_scalar_horizontal_speed_mps"]) > 2
                if not moving:
                    continue
                native_moving += 1
                clock, bodies = native_view(
                    packet, network, track_sha256=route["track_sha256"], expected_actors=expected
                )
                current = tuple((b["id"], b["native_id"]) for b in bodies)
                if identities is not None and current != identities:
                    raise ValueError("Persistent native body identity changed")
                identities = current
                native_valid += 1
            except (ValueError, KeyError, TypeError) as error:
                source_errors.append(str(error))
        if not packets or native_moving < 100:
            failures.append("insufficient_native_observation_evidence")
        if source_errors or native_valid != native_moving:
            failures.append("native_source_contract")
        camera = analyze_camera_lane_feedback(f)
        if camera["failures"] or (camera.get("moving_available_pct") or 0) < 99:
            failures.append("camera_command_source_or_availability")
        speeds = f["vehicle/speed"][:]
        frames = f["vehicle/unity_frame_count"][:]
        payloads = f["control/lane_feedback_json"][:]
        rows = []
        matched = 0
        moving_rows = 0
        ready = 0
        errors = []
        covered = []
        course_covered = []
        world_alignment = []
        images = {
            int(fid): (rawclock, int(frame))
            for fid, rawclock, frame in zip(
                f["camera/frame_ids"][:],
                f["camera/physics_clock_json"][:],
                f["camera/capture_unity_frame_count"][:],
            )
        }
        table_gap_errors = []
        for i, (speed, frame, rawfeedback) in enumerate(zip(speeds, frames, payloads)):
            moving = bool(speed > 2)
            if moving:
                moving_rows += 1
            parsed = parse_physics_clock(
                f["vehicle/physics_clock_json"][i].decode(),
                expected_kind="vehicle",
                expected_unity_frame_count=int(frame),
            ).clock
            if parsed is None:
                if moving:
                    failures.append("recorded_body_clock")
                continue
            packet = lookup.get((int(frame), parsed.physics_time_s))
            if packet is None:
                rows.append(dict(row=i, state="unavailable", reason="no_exact_native_frame_epoch"))
                continue
            if moving:
                matched += 1
            feedback = decode(rawfeedback)
            result = runtime.observe(packet, feedback)
            rows.append(dict(row=i, result=result))
            if moving and not result["native_source_valid"]:
                failures.append("matched_native_source_invalid")
            if result["advisory"].get("gap_clear"):
                ready += 1
            if not moving or not feedback.get("local_candidate_eligible"):
                continue
            try:
                _, bodies = native_view(
                    packet, network, track_sha256=route["track_sha256"], expected_actors=expected
                )
                world = xyz(packet["own"]["position"])
                saved = f["vehicle/position"][i]
                difference = float(np.linalg.norm(world - saved))
                world_alignment.append(difference)
                if difference > 2 * bodies[0]["position_quantization_m"]:
                    raise ValueError("Native world/body recording mismatch")
                mean = np.array(feedback["mean"])
                p = np.array(feedback["covariance"])
                yaw = packet["own"]["heading_world_right_rad"]
                velocity = xyz(packet["own"]["velocity"])
                left = float(np.dot(velocity, [-np.cos(yaw), 0, np.sin(yaw)]))
                error = np.array(
                    [
                        mean[0] - bodies[0]["station_m"],
                        mean[1] - bodies[0]["lateral_m"],
                        wrap_angle(mean[2] - yaw),
                        mean[3] - left,
                    ]
                )
                errors.append(error.tolist())
                covered.append((abs(error) <= 3 * np.sqrt(np.diag(p))).tolist())
                course = np.arctan2(velocity[0], velocity[2])
                state = feedback["state"]
                course_covered.append(
                    abs(wrap_angle(state["course_heading_world_right_rad"] - course))
                    <= 3 * state["course_heading_sigma_rad"]
                )
                image_id = feedback["observation_frame_id"]
                rawimage, image_frame = images[image_id]
                image = parse_physics_clock(
                    rawimage.decode(),
                    expected_kind="camera",
                    expected_frame_id=image_id,
                    expected_unity_frame_count=image_frame,
                ).clock
                if image is None or image.physics_time_s != feedback["observation_time_s"]:
                    raise ValueError("Original camera image identity/epoch mismatch")
                # Presence and ordering corroborate the independent world list.
                for lane in range(
                    len(network.topology.roads[network.topology.root_road_id].sections[0].lanes)
                ):
                    for side, path in ((1, "leader"), (-1, "follower")):
                        candidates = [
                            side * (b["station_m"] - bodies[0]["station_m"])
                            for b in bodies[1:]
                            if b["lane"] == lane
                            and side * (b["station_m"] - bodies[0]["station_m"]) >= 0
                        ]
                        saved_gap = float(f[f"vehicle/lane_traffic_{path}_gap_m"][i][lane])
                        if bool(candidates) != (saved_gap >= 0):
                            raise ValueError(
                                "Native lane-table presence differs from full world registry"
                            )
                        if candidates:
                            table_gap_errors.append(abs(min(candidates) - saved_gap))
            except (ValueError, KeyError, TypeError, IndexError) as error:
                failures.append("independent_binding:" + str(error))
        availability = 100 * matched / max(1, moving_rows)
        if availability < 99:
            failures.append("exact_native_join_availability")
        empirical = (100 * np.mean(covered, axis=0)).tolist() if covered else [0.0] * 4
        course_pct = float(100 * np.mean(course_covered)) if course_covered else 0.0
        max_lateral = max((abs(e[1]) for e in errors), default=float("inf"))
        if min(empirical) < 99.7 or course_pct < 99.7 or max_lateral > 0.10:
            failures.append("camera_empirical_uncertainty_or_accuracy")
        if not ready:
            failures.append("no_useful_native_camera_gap_advice")
        report = dict(
            schema_version="native_camera_merge_shadow_report_v1",
            status="PASS" if not failures else "NOT_MET",
            failures=sorted(set(failures)),
            native_source_errors=source_errors[:20],
            expected_actors=expected,
            native_packets=len(packets),
            native_moving=native_moving,
            native_valid=native_valid,
            recorded_moving=moving_rows,
            exact_native_join_pct=availability,
            camera_moving_command_available_pct=camera.get("moving_available_pct"),
            camera_source_failures=camera["failures"][:20],
            positive_advice_rows=ready,
            empirical_coordinate_3sigma_pct=empirical,
            empirical_course_3sigma_pct=course_pct,
            maximum_lateral_error_m=max_lateral,
            maximum_native_world_alignment_m=max(world_alignment, default=None),
            maximum_lane_table_gap_diagnostic_m=max(table_gap_errors, default=None),
            advice_states=dict(
                Counter(
                    r.get("result", {}).get("advisory", {}).get("state", r.get("state"))
                    for r in rows
                )
            ),
            unavailable_reasons=dict(
                Counter(
                    r.get("result", {}).get("advisory", {}).get("reason", r.get("reason"))
                    for r in rows
                    if r.get("result", {}).get("advisory", {}).get("state") == "unavailable"
                    or r.get("state") == "unavailable"
                )
            ),
            recording_sha256=sha(recording),
            native_observations_sha256=sha(observations),
            command_authority=False,
            physical_merge_qualified=False,
            evidence_scope="targeted_native_mainline_source_and_camera_uncertainty_shadow",
            limitations=[
                "No physical ramp/merge execution",
                "Future tracking/process uncertainty and uncertain holding unqualified",
                "Traffic is native simulator assistance; camera own-state retains "
                "ideal scalar localization/speed/gravity assistance",
            ],
        )
    (output / "advice.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows)
    )
    if not np.isfinite(report["maximum_lateral_error_m"]):
        report["maximum_lateral_error_m"] = None
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
