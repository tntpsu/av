"""Read-only native-world/camera join for an adjacent-lane gap planning primitive."""
from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from av_stack.merge_shadow import number, digest
from behavior.lane_change import LaneChangeConfig
from behavior.merge_planner import (
    MergeActor,
    MergeGapPlanner,
    MergeObservation,
    MergeTrafficSnapshot,
    MergeWindow,
)
from behavior.route_intent import TrafficCoverage
from perception.lane_state import ObserverSettings
from perception.merge_uncertainty import camera_envelope
from physics_clock_contract import parse_physics_clock
from trajectory.velocity_profiler import VelocityProfiler, VelocityProfilerConfig


def xyz(value):
    if not isinstance(value, dict) or set(value) != {"x", "y", "z"}:
        raise ValueError("Explicit native three-vector required")
    return np.array([number(value[k], k) for k in ("x", "y", "z")])


def quantization(position, extent):
    return float(
        4 * abs(np.spacing(np.float32(max(1.0, max(abs(position))))))
        + 32 * np.finfo(np.float32).eps * max(1.0, float(np.linalg.norm(extent)))
    )


def native_view(packet, network, *, track_sha256, expected_actors):
    if (
        not isinstance(packet, dict)
        or packet.get("schema_version") != "native_world_observations_v1"
        or packet.get("track_sha256") != track_sha256
        or packet.get("map_sha256") != network.source_sha256
        or packet.get("root_road_id") != network.topology.root_road_id
    ):
        raise ValueError("Native world source/schema differs")
    if (
        packet.get("registry_complete") is not True
        or packet.get("epochs_match") is not True
        or packet.get("command_authority") is not False
        or packet.get("physical_merge_qualified") is not False
    ):
        raise ValueError("Native registry/epoch/authority contract unavailable")
    if (
        type(packet.get("batch_id")) is not int
        or packet["batch_id"] < 0
        or type(packet.get("unity_frame_count")) is not int
    ):
        raise ValueError("Explicit native batch/frame identity required")
    clock = parse_physics_clock(
        packet.get("physics_clock_json"),
        expected_kind="vehicle",
        expected_unity_frame_count=packet["unity_frame_count"],
    ).clock
    if clock is None or not clock.pose_clock_supported:
        raise ValueError("Supported native body clock required")
    actors = packet.get("actors")
    if any(
        type(packet.get(key)) is not int for key in ("expected_actor_count", "observed_actor_count")
    ):
        raise ValueError("Explicit native actor counts required")
    if (
        not isinstance(actors, list)
        or len(actors) != expected_actors
        or packet.get("expected_actor_count") != expected_actors
        or packet.get("observed_actor_count") != expected_actors
    ):
        raise ValueError("Complete expected actor registry required")
    ids, native_ids, projections = set(), set(), []
    root = network.topology.root_road_id
    curve = network.curves[root]
    for index, body in enumerate([packet.get("own"), *actors]):
        if (
            not isinstance(body, dict)
            or body.get("valid") is not True
            or body.get("root_path_bound") is not True
            or body.get("road_id") != root
            or body.get("state_physics_time_s") != clock.physics_time_s
        ):
            raise ValueError("Body lacks its original supported native epoch/path")
        name, native_id = body.get("id"), body.get("native_instance_id")
        if (
            not isinstance(name, str)
            or name in ids
            or type(native_id) is not int
            or native_id == 0
            or native_id in native_ids
        ):
            raise ValueError("Missing/duplicate native body identity")
        ids.add(name)
        native_ids.add(native_id)
        if index == 0 and name != "ego":
            raise ValueError("Wrong own body identity")
        position, velocity = xyz(body.get("position")), xyz(body.get("velocity"))
        size, center, scale = (
            xyz(body.get("box_size_local")),
            xyz(body.get("box_center_local")),
            xyz(body.get("lossy_scale")),
        )
        if np.any(size <= 0) or np.any(scale <= 0):
            raise ValueError("Positive actual collider geometry required")
        bounds = (abs(center) + size / 2) * scale
        corners = body.get("world_corners")
        if not isinstance(corners, list) or len(corners) != 8:
            raise ValueError("Every native body corner required")
        corners = np.array([xyz(v) for v in corners])
        quaternion = body.get("rotation")
        if not isinstance(quaternion, dict) or set(quaternion) != {"x", "y", "z", "w"}:
            raise ValueError("Original native collider rotation required")
        quaternion = np.array(
            [number(quaternion[k], "native quaternion") for k in ("x", "y", "z", "w")]
        )
        if abs(np.linalg.norm(quaternion) - 1) > 32 * np.finfo(np.float32).eps:
            raise ValueError("Unsupported native rotation norm")
        local = (
            np.array(
                [
                    center + np.array([x, y, z]) * size / 2
                    for x in (-1, 1)
                    for y in (-1, 1)
                    for z in (-1, 1)
                ]
            )
            * scale
        )
        reconstructed = Rotation.from_quat(quaternion).apply(local) + position
        q = quantization(position, bounds)
        if np.max(np.linalg.norm(reconstructed - corners, axis=1)) > q:
            raise ValueError("Native collider corners disagree with original body geometry")
        ground = position.copy()
        ground[1] = curve.frame(0).point[1]
        s, d = curve.project(ground, (0, curve.road.length_m))
        f = curve.frame(s)
        projected = []
        for corner in corners:
            flat = corner.copy()
            flat[1] = ground[1]
            projected.append(curve.project(flat, (0, curve.road.length_m)))
        q = quantization(position, bounds)
        lane = body.get("lane_index")
        if index:
            layout = list(curve.road.section(s).layout(s).values())
            if type(lane) is not int or not 0 <= lane < len(layout):
                raise ValueError("Native actor has no declared lane")
            lane_center, width = layout[lane]
            if any(abs(offset - lane_center) + q > width / 2 for _, offset in projected):
                raise ValueError("Native actor body leaves/straddles its declared lane")
        station_speed = float(np.dot(velocity, f.tangent))
        lateral_speed = float(np.dot(velocity, f.right))
        profile_speed = number(body.get("profile_speed_mps", 0), "actor profile speed", 0)
        vq = abs(station_speed - profile_speed) + 2 * q / clock.fixed_delta_time_s if index else 0.0
        projections.append(
            dict(
                id=name,
                native_id=native_id,
                lane=lane,
                station_m=s,
                lateral_m=d,
                speed_mps=station_speed,
                lateral_speed_mps=lateral_speed,
                minimum_station_m=min(p[0] for p in projected),
                maximum_station_m=max(p[0] for p in projected),
                minimum_lateral_m=min(p[1] for p in projected),
                maximum_lateral_m=max(p[1] for p in projected),
                position_quantization_m=q,
                speed_quantization_mps=vq,
                body_bounds_m=bounds.tolist(),
                gravity_up_body=xyz(body.get("gravity_up_body")).tolist(),
            )
        )
    # Actor IDs name LeadVehicle components, while native_instance_id identifies
    # their collider GameObjects. Both identities must remain unique/stable.
    try:
        component_ids = sorted(
            int(body["id"].split(":")[1]) for body in actors if body["id"].startswith("actor:")
        )
    except (ValueError, IndexError):
        raise ValueError("Invalid native actor component identity")
    if (
        not isinstance(packet.get("scene_actor_ids"), list)
        or any(type(v) is not int for v in packet["scene_actor_ids"])
        or len(component_ids) != expected_actors
        or packet.get("scene_actor_ids") != component_ids
    ):
        raise ValueError("Omitted or conflicting scene actor identity")
    return clock, projections


class NativeCameraMergeShadow:
    def __init__(
        self, network, config, *, track_sha256, expected_actors, posted_limit_mps, end_m=650.0
    ):
        self.network, self.config, self.track_sha256, self.expected_actors = (
            network,
            config,
            track_sha256,
            expected_actors,
        )
        self.settings = ObserverSettings(**config["perception"]["lane_feedback"]["observer"])
        self.lane = LaneChangeConfig.from_config(config)
        vp = config["trajectory"]["velocity_profiler"]
        ceiling = min(
            config["trajectory"]["target_speed"], number(posted_limit_mps, "loaded posted limit", 0)
        )
        self.owner = VelocityProfiler(
            VelocityProfilerConfig(
                a_lat_max_mps2=self.lane.lateral_accel_budget_mps2,
                a_lon_accel_mps2=vp["a_lon_accel_mps2"],
                a_lon_brake_mps2=vp["a_lon_brake_mps2"],
                v_max_mps=ceiling,
                min_speed_mps=config["trajectory"]["speed_governor"]["comfort_governor_min_speed"],
                sample_spacing_m=1.0,
                posted_limit_ceiling=vp["posted_limit_ceiling"],
            )
        )
        self.end_m = end_m
        root = network.curves[network.topology.root_road_id]
        if root.segments[0].curvature_right_per_m != 0 or root.segments[0].end_m < end_m + 5:
            raise ValueError("Explicit supported straight native planning corridor required")
        self.profile = self.owner.build_profile(
            [], end_m + 20, False, limits=[dict(start_m=0, end_m=end_m + 20, v_limit_mps=ceiling)]
        )

    def observe(self, packet, feedback):
        out = dict(
            schema_version="native_camera_merge_advisory_v1",
            command_authority=False,
            physical_merge_qualified=False,
            native_source_valid=False,
            assistance=[
                "native simulator traffic/body geometry",
                "simulated scalar horizontal speed/gravity",
                "camera joint state with assisted scalar GNSS/map station",
            ],
            forecast_future_tracking_qualified=False,
        )
        try:
            clock, bodies = native_view(
                packet,
                self.network,
                track_sha256=self.track_sha256,
                expected_actors=self.expected_actors,
            )
            out.update(
                native_source_valid=True,
                unity_frame_count=clock.unity_frame_count,
                physics_time_s=clock.physics_time_s,
                native_input_sha256=digest(packet),
            )
            envelope = camera_envelope(
                feedback,
                self.network,
                speed_mps=packet.get("own_scalar_horizontal_speed_mps"),
                body_bounds_m=bodies[0]["body_bounds_m"],
                gravity_up_body=bodies[0]["gravity_up_body"],
                max_age_s=self.settings.max_unobserved_s,
                map_margin_m=self.settings.calibration_map_margin_m,
                forecast_speed_ceiling_mps=self.owner.config.v_max_mps,
            )
            if envelope.time_s != clock.physics_time_s:
                raise ValueError("Camera/native input epochs differ")
            out["camera_envelope"] = envelope.as_record()
            root = self.network.topology.root_road_id
            curve = self.network.curves[root]
            section = curve.road.section(envelope.mean[0])
            source = envelope.source_lane
            target = source + 1 if source + 1 < len(section.lanes) else source - 1
            if target < 0:
                raise ValueError("No adjacent native lane")
            boundary = section.boundaries[max(source, target)]
            permitted = (
                boundary in section.crossable
                and not self.network.topology.crossing_blocked(
                    root,
                    [boundary],
                    envelope.mean[0] - envelope.footprint_radius_m,
                    self.end_m + envelope.footprint_radius_m,
                )
            )
            width = list(section.layout(envelope.mean[0]).values())[source][1]
            frame_id = f"native:{self.network.source_sha256}:{root}"
            window = MergeWindow(
                "native_adjacent_gap",
                frame_id,
                root,
                source,
                target,
                len(section.lanes),
                width,
                300.0,
                self.end_m,
                self.end_m - 5,
                permitted,
            )
            ego_length = float(self.config["acc"].get("radar_range_offset_m", 4.43))
            planner = MergeGapPlanner(
                window,
                self.profile,
                self.owner,
                self.lane,
                profile_frame_id=frame_id,
                max_input_age_s=self.settings.max_unobserved_s,
                ego_length_m=ego_length,
            )
            observation = MergeObservation(
                clock.physics_time_s,
                clock.physics_time_s,
                envelope.mean[0],
                envelope.speed_mps,
                self.owner.lookup_speed(self.profile, envelope.mean[0]),
                frame_id,
                True,
                envelope.station_uncertainty_m,
                envelope.speed_uncertainty_mps,
                max(0.0, envelope.footprint_radius_m - ego_length / 2),
                envelope.uncertainty_model,
            )
            actors = []
            source_clear = True
            for body in bodies[1:]:
                if body["lane"] == source:
                    source_clear = False
                if body["lane"] != target:
                    continue
                if body["speed_mps"] < 0:
                    raise ValueError("Oncoming target traffic unsupported")
                # All actors are retained/validated above; only this lane is the
                # proposed insertion target. Any lateral forecast leaving it is unknown.
                actors.append(
                    MergeActor(
                        body["id"],
                        body["station_m"],
                        body["speed_mps"],
                        2
                        * max(
                            body["maximum_station_m"] - body["station_m"],
                            body["station_m"] - body["minimum_station_m"],
                        ),
                        body["position_quantization_m"],
                        body["speed_quantization_mps"],
                    )
                )
            traffic = MergeTrafficSnapshot(
                frame_id,
                root,
                target,
                TrafficCoverage("gt_lane_table", clock.physics_time_s, True, True, True),
                tuple(actors),
                source_lane_clear=source_clear,
            )
            result = planner.evaluate(observation, traffic)
            if result.gap_clear:
                horizon = result.forecast_horizon_s
                for body in bodies[1:]:
                    # Current corners establish the whole body support. Future
                    # support must hold for every lane: an ignored actor cannot
                    # drift into the target under the same CV forecast.
                    actor_section = curve.road.section(body["station_m"])
                    lane_center, actor_width = list(
                        actor_section.layout(body["station_m"]).values()
                    )[body["lane"]]
                    lateral_extent = max(
                        abs(body["minimum_lateral_m"] - lane_center),
                        abs(body["maximum_lateral_m"] - lane_center),
                    )
                    if (
                        lateral_extent
                        + abs(body["lateral_speed_mps"]) * horizon
                        + body["position_quantization_m"]
                        > actor_width / 2
                    ):
                        raise ValueError("Native lateral forecast leaves target support")
                    final_station = (
                        body["maximum_station_m"]
                        + body["position_quantization_m"]
                        + (body["speed_mps"] + body["speed_quantization_mps"]) * horizon
                    )
                    if (
                        final_station > curve.segments[0].end_m
                        or final_station > actor_section.end_m
                        or actor_section.layout(body["minimum_station_m"])
                        != actor_section.layout(final_station)
                    ):
                        raise ValueError("Native forecast leaves straight uniform map support")
            out.update(
                estimated_source_lane=source,
                target_lane=target,
                observation=asdict(observation),
                actors=[asdict(a) for a in actors],
                advisory=result.as_record(),
            )
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
            out["advisory"] = dict(
                state="unavailable",
                reason=str(error),
                gap_clear=False,
                command_authority=False,
                physical_merge_qualified=False,
                safe_hold_feasible=False,
            )
        return out
