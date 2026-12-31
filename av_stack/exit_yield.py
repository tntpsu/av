"""Bind route speed proposals to complete, current native traffic observations."""
import math

from behavior.exit_yield import ExitYieldPlanner, YieldActor, YieldObservation
from physics_clock_contract import parse_physics_clock


class ExitYieldRuntime:
    def __init__(self, route):
        self.route = route
        lon = route.config["control"]["longitudinal"]
        self.planner = ExitYieldPlanner(
            route.lane_cfg,
            reference_accel_mps2=lon["speed_loop_max_mps2"],
            reference_jerk_mps3=lon["max_jerk"],
            max_epoch_gap_s=route.settings.max_unobserved_s,
        )
        # This initial adapter supports explicit fixed root-road actor lanes.
        # Identity is native actor order, bound to the already hashed track.
        actors = [a for a in route.track.get("traffic_actors", []) if a.get("enabled", True)]
        lead = route.track.get("lead_vehicle", {})
        if lead.get("enabled", False):
            actors.insert(0, lead)
        self.lanes = tuple(a.get("lane") for a in actors)
        expected = route.lane_cfg.idm
        self.unsupported_model_lanes = set()
        for actor, lane in zip(actors, self.lanes):
            profile = actor.get("speed_profile", {})
            maximum = actor.get("idm_max_accel_mps2", -1.0)
            if maximum <= 0:
                maximum = profile.get("accel_mps2", 0.0)
                if maximum <= 0:
                    maximum = 2.0
            pairs = [
                (actor.get("idm_time_headway_s", 1.5), expected.time_headway_s),
                (actor.get("idm_min_gap_m", 2.0), expected.min_gap_m),
                (actor.get("idm_comfortable_decel_mps2", 3.0), expected.comfortable_decel_mps2),
                (maximum, expected.max_accel_mps2),
            ]
            if actor.get("gap_response_mode", "off") != "off" or actor.get("travel_direction", "same") != "same" or any(
                not math.isclose(float(a), float(b)) for a, b in pairs
            ):
                self.unsupported_model_lanes.add(lane)
        if any(
            type(lane) is not int or not 0 <= lane < route.estimator.map.lanes
            for lane in self.lanes
        ):
            raise ValueError("Yield preparation requires explicit fixed actor lanes")
        self.last = dict(state="idle", reason="initial", cap_mps=None)
        self.current_observation = None

    def unavailable(self, reason):
        self.planner.reset()
        self.current_observation = None
        self.last = dict(
            schema_version="exit_yield_v1",
            state="unavailable",
            reason=reason,
            cap_mps=None,
            lane_change_authority=False,
            speed_constraint_only=True,
        )
        return self.last

    def step(self, owner, raw, normal_target, free_flow):
        r = self.route
        physical = int(owner._lane_model.physical_lane_index)
        if self.unsupported_model_lanes.intersection((physical, r.required_lane)):
            return self.unavailable("unmodeled_native_actor_dynamics")
        snap = owner._camera_lane_snapshot
        row = r._route_row(owner, raw)
        r.last_intent = row
        if not snap.get("local_candidate_eligible") or not row.get("source_available"):
            return self.unavailable("camera_or_route_unavailable")
        now = float(snap["state"]["time_s"])
        clock = parse_physics_clock(
            raw.get("physicsClockJson"),
            expected_kind="vehicle",
            expected_unity_frame_count=raw.get("unityFrameCount"),
        )
        coverage = row.get("traffic", {})
        if (
            clock.clock is None
            or not clock.clock.pose_clock_supported
            or abs(clock.clock.physics_time_s - now) > 1e-6
            or not all(coverage.get(k) for k in ("fresh", "front", "side", "rear"))
        ):
            return self.unavailable("current_complete_root_traffic_required")
        keys = (
            "trafficActorStationM",
            "trafficActorSpeedMps",
            "trafficActorDesiredSpeedMps",
            "trafficActorReaction",
        )
        arrays = [raw.get(k) for k in keys]
        if not all(
            isinstance(a, list)
            and len(a) == len(self.lanes)
            and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in a)
            for a in arrays
        ) or not all(v in (0, 1) for v in arrays[-1]):
            return self.unavailable("missing_or_invalid_actor_identity_state")
        covariance = snap.get("covariance")
        try:
            variance = float(covariance[0][0])
            if not math.isfinite(variance) or variance < 0:
                raise ValueError("Invalid station covariance")
        except (TypeError, ValueError, IndexError):
            return self.unavailable("station_uncertainty_unavailable")
        actors = tuple(
            YieldActor(
                "traffic/" + str(i),
                lane,
                arrays[0][i],
                arrays[1][i],
                arrays[2][i],
                bool(arrays[3][i]),
            )
            for i, lane in enumerate(self.lanes)
        )
        decision = getattr(owner, "_lane_change_decision", None)
        state = getattr(decision, "state", "")
        changing = state == "changing"
        preparation = row.get("preparation") or {}
        distance = preparation.get("lane_sequence_distance_m")
        # Once crossing, the ordinary route monitor can report zero changes.
        # The existing path/abort owner still handles completion.
        if distance is None and state in ('changing','abort'):
            distance = 0.0
        if distance is None:
            return self.unavailable("route_lane_budget_unavailable")
        obs = YieldObservation(
            now,
            float(snap["mean"][0]),
            float(raw["speed"]),
            float(free_flow),
            physical,
            r.required_lane,
            r.connection.decision_station_m - float(snap["mean"][0]),
            float(distance),
            actors,
            1.0 + 3 * math.sqrt(variance),
            requested=bool(row.get("requested")),
            supported=bool(owner._lane_model.lane_change_permitted),
            changing=changing,
            desired_speed_schema=raw.get("gtLaneDesiredSpeedSchema", 0),
            finished=bool(
                r.committed
                or r.missed
                or r.aborted
                or state == "abort"
                or physical == r.required_lane
                and not changing
            ),
        )
        self.current_observation = obs
        self.last = self.planner.step(obs, normal_target)
        return self.last
