"""Development gap/reachability loop with production route, IDM, ACC and speed owners.

The path is followed ideally here: this is not a lateral/Unity qualification.
Native physics and camera feedback must subsequently certify the same scene.
"""
import math

from av_stack.road_network import RoadNetwork
from av_stack.lane_model import lane_center_offset
from behavior.exit_yield import ExitYieldPlanner, YieldActor, YieldObservation
from behavior.lane_change import (
    LaneChangeConfig,
    LaneChangePlanner,
    LaneChangeObservation,
    LaneTraffic,
)
from behavior.route_intent import PassiveRouteIntent, RouteObservation, TrafficCoverage
from control.radar_sensor import ForwardRadarSensor
from tests.acc_closedloop_harness import (
    build_acc_controller,
    build_longitudinal_controller,
    PointMassPlant,
)
from tests.lane_change_harness import Actor, ActorProfile, ACTOR_IDM
from control.acc_controller import idm_acceleration


def run(track, cfg, *, enabled=True, requested=True, duration=80.0, dt=0.05, request_station=0.0,
        collect_traffic=False):
    network = RoadNetwork.from_track(track)
    lc_cfg = LaneChangeConfig.from_config(cfg)
    lc = LaneChangePlanner(lc_cfg)
    route = PassiveRouteIntent(network.topology, "exit_1", lc_cfg, max_input_age_s=0.2)
    connection = network.topology.connections["exit_1"]
    lon_cfg = cfg["control"]["longitudinal"]
    yielding = ExitYieldPlanner(
        lc_cfg,
        reference_accel_mps2=lon_cfg["speed_loop_max_mps2"],
        reference_jerk_mps3=lon_cfg["max_jerk"],
    )
    acc = build_acc_controller(cfg)
    lon = build_longitudinal_controller(cfg)
    sensor = ForwardRadarSensor(
        gap_alpha=cfg["acc"]["gap_alpha"],
        rate_alpha=cfg["acc"]["rate_alpha"],
        range_offset_m=cfg["acc"]["radar_range_offset_m"],
    )
    plant = PointMassPlant()
    actors = []
    start = float(track["start_distance"])
    for a in track["traffic_actors"]:
        p = a["speed_profile"]
        profile = ActorProfile(
            float(p["speed_mps"]),
            float(p.get("accel_at_time_s", math.inf)),
            float(p.get("accel_mps2", 0.0)),
            p.get("accel_to_speed_mps"),
        )
        gap = float(a["start_distance_m"]) - start
        actors.append(Actor(a["lane"], gap, profile, gap, gap, a.get("reaction", "scripted")))
    v = 0.0
    station = start
    target = physical = int(track["ego_lane"])
    path = None
    preparing = False
    rows = []
    v0 = float(cfg["trajectory"]["target_speed"])
    for k in range(round(duration / dt)):
        t = k * dt
        tr = LaneTraffic()
        current_actors = []
        for i, a in enumerate(actors):
            av = a.v if math.isfinite(a.v) else a.profile.speed_at(t)
            tr.add(
                a.lane,
                math.copysign(max(0.0, abs(a.station) - 4.465), a.station),
                av,
                ahead=a.station >= 0,
                desired_speed_mps=(a.profile.speed_at(t)
                                   if all(x.reaction == "idm" for x in actors) else None),
            )
            current_actors.append(
                YieldActor(
                    "traffic/" + str(i),
                    a.lane,
                    station + a.station,
                    av,
                    a.profile.speed_at(t),
                    a.reaction == "idm",
                )
            )
        row = route.step(
            RouteObservation(
                time_s=t,
                road_id="main",
                lane_id="main/lane/" + str(physical),
                station_m=station,
                speed_mps=v,
                design_speed_mps=v0,
                lane_feedback_source="camera_lane_map_context",
                position_source="assisted_gnss_map_station",
                kappa_horizon=((0.0, 0.0), (1000.0, 0.0)),
                traffic=TrafficCoverage("gt_lane_table", t, True, True, True, "unknown"),
                execution_state="committed" if preparing else None,
                execution_connection_id="exit_1" if preparing else None,
            )
        )
        active = requested and station >= request_station
        permit = active and row["state"] in ("prepare_exit", "exit_selected")
        d = lc.step(
            LaneChangeObservation(
                t=t,
                station_m=station - start,
                speed_mps=v,
                free_flow_speed_mps=v0,
                lane_count=3,
                lane_width_m=3.6,
                physical_lane=physical,
                current_target=target,
                traffic=tr,
                permitted=permit,
                mandatory_target_lane=2 if permit else physical,
                kappa_horizon=((0.0, 0.0), (1000.0, 0.0)),
            )
        )
        preparing = d.reason == "committed" or preparing and d.state == "changing"
        target, path = d.target_lane, d.path
        lead = min(
            (a for a in actors if a.station > 0 and a.lane in (physical, target)),
            key=lambda a: a.station,
            default=None,
        )
        detected = lead is not None and lead.station < cfg["acc"]["detection_range_m"]
        av = (lead.v if math.isfinite(lead.v) else lead.profile.speed_at(t)) if lead else v
        reading = sensor.read_frame(
            dict(
                radar_fwd_detected=detected,
                radar_fwd_distance_m=lead.station if detected else 0.0,
                radar_fwd_range_rate_mps=v - av if detected else 0.0,
                radar_fwd_snr=1.0,
            )
        )
        ao = acc.compute_target_speed(ego_speed=v, free_flow_target=v0, reading=reading, dt=1 / 30)
        normal = min(v0, ao.target_speed) if ao.acc_active else v0
        if ao.request_estop:
            normal = 0.0
        prep = row.get("preparation") or {}
        proposal = yielding.step(
            YieldObservation(
                t,
                station,
                v,
                v0,
                physical,
                2,
                connection.decision_station_m - station,
                prep.get("lane_sequence_distance_m", 0.0),
                tuple(current_actors),
                1.01,
                desired_speed_schema=1 if all(a.reactive for a in current_actors) else 0,
                requested=active and enabled,
                changing=d.state == "changing",
                finished=row["state"] == "missed_exit" or physical == 2 and d.state != "changing",
            ),
            normal,
        )
        cap = proposal["cap_mps"]
        final = min(normal, cap) if cap is not None else normal
        idm_routed = ao.acc_active and ao.idm_accel_mps2 < 0
        accel = ao.idm_accel_mps2 if idm_routed else 0.0
        if cap is not None and cap < normal and proposal["cap_accel_mps2"] < accel:
            accel = proposal["cap_accel_mps2"]
            idm_routed = False
        throttle, brake = lon.compute_control(
            current_speed=v,
            reference_velocity=final,
            reference_accel=accel,
            reference_accel_is_idm=idm_routed,
            dt=dt,
            acc_state_code=ao.state.value,
            current_curvature=0.0,
            grade_rad=0.0,
        )
        rfo = path.offset(station - start) if path else lane_center_offset(target, 3, 3.6)
        physical = max(0, min(2, round(rfo / 3.6 + 1)))
        rows.append(
            dict(
                t=t,
                station=station,
                speed=v,
                normal=normal,
                final=final,
                physical=physical,
                target=target,
                route=row["state"],
                lc_state=d.state,
                lc_reason=d.reason,
                yield_plan=proposal,
                actors=[(station + a.station, a.v) for a in actors],
            )
        )
        vn = plant.step(v, throttle, brake, 0.0, dt)
        if collect_traffic:
            rows[-1]['traffic'] = []
        for a in actors:
            a.prev_station = a.station
            av = a.v if math.isfinite(a.v) else a.profile.speed_at(t)
            ahead = [
                (
                    o.station - a.station - 4.5,
                    av - (o.v if math.isfinite(o.v) else o.profile.speed_at(t)),
                )
                for o in actors
                if o is not a and o.lane == a.lane and o.station > a.station
            ]
            ego_lead = None
            if a.station < 0 and abs(rfo - lane_center_offset(a.lane, 3, 3.6)) < 2.75:
                ego_lead = (-a.station - 4.465, av - v)
                ahead.append(ego_lead)
            leader = min(ahead, default=(1e9, 0.0))
            gap, dv = leader
            demand = idm_acceleration(ACTOR_IDM, av, max(0.1, a.profile.speed_at(t)), gap, dv)
            if collect_traffic:
                # Match the current tick's pre-integration state to its actual
                # leader and IDM demand. Never pass these diagnostics to control.
                if a.reaction != "idm":
                    raise ValueError("Traffic diagnostics require IDM actors")
                kind = 0 if not ahead else (2 if leader is ego_lead else 1)
                rows[-1]['traffic'].append(dict(reaction=1, speed_mps=av, desired_speed_mps=a.profile.speed_at(t),
                    idm_accel_mps2=demand, leader_gap_m=gap if ahead else -1., leader_kind=kind,
                    station_m=station + a.station))
            a.v = max(0.0, av + demand * dt) if a.reaction == "idm" else a.profile.speed_at(t)

            a.station += (a.v - 0.5 * (v + vn)) * dt
        station += 0.5 * (v + vn) * dt
        v = vn
    return rows
