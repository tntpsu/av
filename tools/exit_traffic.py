"""Recorded density and interaction evidence for registered reactive traffic levels."""
from pathlib import Path
import hashlib
import json
import math

import h5py
import numpy as np
import yaml

from data.traffic_actors import ACTOR_FIELDS
from tools.exit_execution import analyze_exit_execution, recorded_network, runtime_config

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "tracks/exits/traffic_levels.json"
MODEL_SHA = "0f248764299ab5b65d5db8b0acb3d07d88929d67bba312ac2cce3af1a641c261"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def grade_density(times, own_station, own_speed, actors, lanes, settings, *, ego_response=False):
    """Pure recorded-input check; no simulator rerun or inferred missing cars."""
    t, own, speed = map(lambda x: np.asarray(x, dtype=float), (times, own_station, own_speed))
    count = settings["actor_count"]
    if t.ndim != 1 or len(t) < 2 or own.shape != t.shape or speed.shape != t.shape:
        raise ValueError("Aligned original own-state rows required")
    if not all(np.isfinite(a).all() for a in (t, own, speed)) or np.any(np.diff(t) < 0):
        raise ValueError("Finite monotonic original physics clock required")
    a = {name: np.asarray(actors[name], dtype=float) for name in ACTOR_FIELDS}
    if any(x.shape != (len(t), count) or not np.isfinite(x).all() for x in a.values()):
        raise ValueError("Complete aligned actor arrays required")
    lanes = np.asarray(lanes)
    if lanes.shape != (count,) or not np.isin(lanes, [0, 1, 2]).all():
        raise ValueError("Every configured actor needs its lane identity")
    stop = np.flatnonzero(own >= settings.get("preparation_end_station_m", 700))
    prefix = np.arange(len(t)) < (stop[0] if len(stop) else len(t))
    mask = prefix & (speed > 2)
    weights = np.r_[np.diff(t), 0.0] * mask
    duration = float(weights.sum())
    failures = []
    if duration < settings["minimum_moving_preparation_s"]:
        failures.append("insufficient_moving_preparation")
    station = a["traffic_actor_station_m"]
    velocity = a["traffic_actor_speed_mps"]
    reaction = a["traffic_actor_reaction"]
    desired = a["traffic_actor_desired_speed_mps"]
    kind = a["traffic_actor_leader_kind"]
    accel = a["traffic_actor_idm_accel_mps2"]
    if np.any(station[mask] < 0) or np.any(velocity[mask] < 0) or np.any(desired[mask] < 0):
        failures.append("missing_native_actor_state")
    if not np.isin(kind[mask], [0, 1, 2]).all():
        failures.append("invalid_native_leader_identity")
    # Existing traffic station projection can use the 1m sampled path. Count
    # only actors definitely inside the radius under that conservative bound.
    delta = station - own[:, None]
    near = abs(delta) + 1.0 <= settings["nearby_radius_m"]
    nearby = near.sum(axis=1)
    enough = nearby >= settings["minimum_nearby_cars"]
    frame_fraction = float(np.mean(enough[mask])) if mask.any() else 0.0
    time_fraction = float(np.dot(weights, enough) / duration) if duration else 0.0
    if min(frame_fraction, time_fraction) < settings["minimum_nearby_fraction"]:
        failures.append("traffic_not_sufficiently_nearby")
    lane_presence = [np.any(near[:, lanes == i], axis=1) for i in range(3)]
    all_lanes_fraction = float(np.mean(np.all(lane_presence, axis=0)[mask])) if mask.any() else 0.0
    if all_lanes_fraction < settings["minimum_nearby_fraction"]:
        failures.append("nearby_traffic_not_in_all_lanes")
    duration_by_actor = np.sum(
        weights[:, None]
        * (
            (kind == 1)
            & (reaction == 1)
            & (desired - velocity >= settings["speed_response_mps"])
            & (accel < -settings["minimum_response_decel_mps2"])
        ),
        axis=0,
    )
    responding = int(np.count_nonzero(duration_by_actor >= settings["minimum_response_duration_s"]))
    if responding < settings["minimum_responding_actors"]:
        failures.append("reactive_actor_interaction_not_exercised")
    if settings.get("require_idm", True) and not np.all(reaction[mask] == 1):
        failures.append("configured_reactive_actors_not_recorded")
    ego_seconds = float(np.dot(weights, np.any((kind == 2) & (reaction == 1), axis=1)))
    if ego_response and ego_seconds < settings["minimum_response_duration_s"]:
        failures.append("follower_response_to_ego_not_exercised")
    ego_led = (kind == 2) & mask[:, None] & (reaction == 1)
    ego_min_accel = float(np.min(accel[ego_led])) if ego_led.any() else None
    if ego_min_accel is not None and ego_min_accel < -3.0 - 1e-3:
        failures.append("ego_forced_actor_hard_braking")
    minimum_pair_gap = math.inf
    for lane in range(3):
        ordered = np.sort(station[mask][:, lanes == lane], axis=1)
        if ordered.size and ordered.shape[1] > 1:
            minimum_pair_gap = min(
                minimum_pair_gap, float(np.min(np.diff(ordered, axis=1) - 4.5 - 2.0))
            )
    if minimum_pair_gap <= 0:
        failures.append("actor_body_overlap_under_station_bound")
    return dict(
        status="PASS" if not failures else "NOT_MET",
        failures=failures,
        actor_count=count,
        moving_preparation_s=duration,
        moving_preparation_frames=int(mask.sum()),
        nearby_radius_m=settings["nearby_radius_m"],
        minimum_required_nearby=settings["minimum_nearby_cars"],
        nearby_frame_fraction=frame_fraction,
        nearby_time_fraction=time_fraction,
        nearby_all_lanes_fraction=all_lanes_fraction,
        nearby_count_percentiles=np.percentile(nearby[mask], [0, 50, 95, 100]).tolist()
        if mask.any()
        else [],
        responding_actors=responding,
        follower_ego_response_s=ego_seconds,
        minimum_ego_led_accel_mps2=ego_min_accel,
        minimum_actor_pair_gap_bound_m=None if math.isinf(minimum_pair_gap) else minimum_pair_gap,
        actor_station_bound_m=1.0,
        evidence_scope="native_root_preparation_only",
    )


def analyze(recording, *, case_id, surface_path, regime, output, registry_path=REGISTRY):
    from tools.drive_summary_core import analyze_recording_summary
    from tools.debug_visualizer.backend.invariant_lint import lint_path
    from tools.camera_clock import direct_physics_clock
    from tools.command_clock import analyze_command_clock
    from tools.cadence_pattern import recording_cadence
    from tools.lane_change_analysis import tracking_overhead, decision_contract

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    registry_path = Path(registry_path)
    registry = json.loads(registry_path.read_text())
    case = next(c for c in registry["cases"] if c["id"] == case_id)
    failures = []
    summary = analyze_recording_summary(Path(recording), analyze_to_failure=False)
    lint = lint_path(Path(recording), summary=summary)
    cadence = recording_cadence(Path(recording))
    with h5py.File(recording, "r") as f:
        cfg = runtime_config(f)
        route = cfg["behavior"]["route_intent"]
        network = recorded_network(f)
        expected_track = ROOT / case["track"]
        if route["track_sha256"] != sha(expected_track) or route["requested"] != case["requested"]:
            raise ValueError("Recording differs from registered track/request")
        track = yaml.safe_load(cfg["track"]["connected_source_yaml"])
        actors = list(track.get("traffic_actors", []))
        if (track.get("lead_vehicle") or {}).get("enabled"):
            actors.insert(0, track["lead_vehicle"])
        expected = len(actors)
        physical = analyze_exit_execution(f, case=case["physical_case"], surface_path=surface_path)
        failures += physical["failures"]
        clock = {}
        for stream, field in [
            ("camera", "camera/frame_ids"),
            ("vehicle", "vehicle/unity_frame_count"),
        ]:
            d = direct_physics_clock(f, stream)
            keys = (
                "metadata_valid_frames",
                "monotonic_valid_frames",
                "pose_supported_frames",
                "observed_valid_frames",
            )
            clock[stream] = {k: d.get(k) for k in ("supported", "reason", "frames", *keys)}
            if not d["supported"] or any(d.get(k, 0) != len(f[field]) for k in keys):
                failures.append(stream + "_direct_physics_clock")
        commands = analyze_command_clock(f)
        if not commands["pass_metadata_gate"]:
            failures.append("command_clock_contract")
        overhead = tracking_overhead(f)
        decisions = decision_contract(f)
        if decisions.get("violations"):
            failures.append("lane_change_decision_contract")
        if overhead["status"] not in ("ok", "absent") or (
            overhead["changes"]
            and (
                not math.isfinite(overhead["max_rho_measured"])
                or overhead["max_rho_measured"] > overhead["rho_planner"] + 1e-9
            )
        ):
            failures.append("tracking_reserve_exceeded")
        metadata = json.loads(f.attrs["metadata"])
        if (
            metadata.get("segmentation_checkpoint_loaded") is not True
            or metadata.get("segmentation_checkpoint_sha256") != MODEL_SHA
            or metadata.get("segmentation_checkpoint_architecture") != "segnet_rgb_refine_v1"
        ):
            failures.append("frozen_loaded_model")
        if "vehicle/traffic_actor_count" not in f:
            raise ValueError("Complete actor-count recording schema required")
        root = network.curves[network.topology.root_road_id]
        frame = root.frame(0)
        own = (f["vehicle/position"][:] - frame.point) @ frame.tangent
        times = np.array(
            [json.loads(v)["physics_time_s"] for v in f["vehicle/physics_clock_json"][:]]
        )
        cutoff = np.flatnonzero(own >= registry["preparation_end_station_m"])
        stop = int(cutoff[0]) if len(cutoff) else len(own)
        counts = f["vehicle/traffic_actor_count"][:stop]
        if not np.all(counts == expected):
            raise ValueError("Missing, changing or incomplete native actor registry")
        arrays = {}
        for name in ACTOR_FIELDS:
            a = f["vehicle/" + name][:]
            if a.shape[1] < expected or np.any(a[:stop, expected:] != -1):
                raise ValueError("Truncated or extra actor diagnostic columns")
            arrays[name] = a[:, :expected]
        settings = dict(registry["levels"].get(case["level"], {}))
        if case["level"] == "light":
            settings.update(
                actor_count=3,
                nearby_radius_m=75,
                minimum_nearby_cars=0,
                minimum_nearby_fraction=0,
                minimum_moving_preparation_s=10,
                minimum_responding_actors=0,
                minimum_response_duration_s=0.5,
                speed_response_mps=0.25,
                minimum_response_decel_mps2=0.05,
                require_idm=False,
            )
        if expected != settings["actor_count"]:
            raise ValueError("Declared actor count differs from registered level")
        if case["id"] in ("moderate_exit", "heavy_exit"):
            required_changes = 2 if case["id"] == "moderate_exit" else 1
            if decisions.get("n_commits", 0) < required_changes:
                failures.append("required_exit_preparation_not_exercised")
        # All compared actors are on the first straight root segment. Their
        # native colliders are 2.0m x4.5m; preserve the source station bound.
        from scipy.spatial.transform import Rotation

        rotations = Rotation.from_quat(f["vehicle/rotation"][:])
        forward, right = rotations.apply([0, 0, 1]), rotations.apply([1, 0, 0])
        ego_width = cfg["safety"]["car_width"]
        ego_length = cfg["acc"].get("radar_range_offset_m", 4.43)
        longitudinal = 0.5 * (
            ego_length * abs(forward @ frame.tangent) + ego_width * abs(right @ frame.tangent)
        )
        lateral = 0.5 * (
            ego_length * abs(forward @ frame.right) + ego_width * abs(right @ frame.right)
        )
        own_d = (f["vehicle/position"][:] - frame.point) @ frame.right
        layout = list(root.road.section(0).layout(0).values())
        centers = np.array([layout[a["lane"]][0] for a in actors])
        overlap = abs(own_d[:stop, None] - centers) <= lateral[:stop, None] + 1.0
        gap_bound = (
            abs(arrays["traffic_actor_station_m"][:stop] - own[:stop, None])
            - longitudinal[:stop, None]
            - 2.25
            - 1.0
        )
        minimum_ego_gap = float(np.min(gap_bound[overlap])) if overlap.any() else None
        if minimum_ego_gap is not None and minimum_ego_gap <= 0:
            failures.append("ego_actor_footprint_not_separated_under_bound")
        settings["preparation_end_station_m"] = registry["preparation_end_station_m"]
        density = grade_density(
            times,
            own,
            f["vehicle/speed"][:],
            arrays,
            [a["lane"] for a in actors],
            settings,
            ego_response=case["require_ego_response"],
        )
        density["minimum_ego_actor_gap_bound_m"] = minimum_ego_gap
        failures += density["failures"]
        collisions = int(np.count_nonzero(f["vehicle/lead_collision_detected"][:] > 0.5))
        if collisions or summary["executive_summary"]["emergency_stops"]:
            failures.append("collision_or_emergency_stop")
    if lint["summary"]["FAIL"]:
        failures.append("recording_lint:" + str(lint["summary"]["fail_ids"]))
    if any(not math.isfinite(v) or v < 95 for v in summary["layer_scores"].values()):
        failures.append("scored_layer_below95")
    quality = summary["perception_quality"]
    if (
        quality["lane_pair_delivery_rate"] < 99
        or quality["lane_accuracy"]["status"] != "measured"
        or (quality["lane_accuracy"].get("coverage_pct") or 0) < 95
    ):
        failures.append("perception_delivery_or_measured_coverage")
    if cadence["render_state"] != ("vsync-locked" if regime == "awake" else "free-running"):
        failures.append("display_regime")
    report = dict(
        schema_version="exit_traffic_development_v1",
        status="PASS" if not failures else "NOT_MET",
        failures=sorted(set(failures)),
        case=case,
        regime=regime,
        density=density,
        physical={k: v for k, v in physical.items() if k != "independent_grades"},
        layers=summary["layer_scores"],
        clocks=clock,
        command_summary=commands["summary"],
        tracking_overhead=overhead,
        decision=decisions,
        collisions=collisions,
        registry_sha256=sha(registry_path),
        recording_sha256=sha(recording),
        surface_sha256=sha(surface_path),
        evidence_scope="targeted_development",
        assistance=registry["assistance"],
        full_original_matrix_requalified=False,
    )
    for name, value in [
        ("report", report),
        ("summary", summary),
        ("lint", lint),
        ("cadence", cadence),
        ("command-clock", commands),
        ("physical", physical),
    ]:
        (output / (name + ".json")).write_text(
            json.dumps(clean(value), indent=2, allow_nan=False) + "\n"
        )
    return report
