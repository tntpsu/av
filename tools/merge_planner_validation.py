"""Headless planning studies; these do not qualify a physical vehicle or camera."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from av_stack.config import load_config
from behavior.lane_change import LaneChangeConfig, LaneChangeObservation, LaneChangePlanner
from behavior.merge_planner import (
    MergeActor,
    MergeExecutionReceipt,
    MergeGapPlanner,
    MergeObservation,
    MergeTrafficSnapshot,
    MergeWindow,
    SpeedProposal,
)
from behavior.route_intent import TrafficCoverage
from control.acc_controller import idm_acceleration
from perception.lane_state import ObserverSettings
from tests.acc_closedloop_harness import FRAME_DT_AWAKE_S, FRAME_DT_PATTERN_ASLEEP
from trajectory.velocity_profiler import VelocityProfiler, VelocityProfilerConfig


ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_planner(contract, case):
    config = load_config(str(ROOT / contract["config"]))
    lane = LaneChangeConfig.from_config(config)
    settings = config["trajectory"]["velocity_profiler"]
    ceiling = min(config["trajectory"]["target_speed"], contract["posted_limit_mps"])
    owner = VelocityProfiler(
        VelocityProfilerConfig(
            a_lat_max_mps2=lane.lateral_accel_budget_mps2,
            a_lon_accel_mps2=settings["a_lon_accel_mps2"],
            a_lon_brake_mps2=settings["a_lon_brake_mps2"],
            v_max_mps=ceiling,
            min_speed_mps=config["trajectory"]["speed_governor"]["comfort_governor_min_speed"],
            sample_spacing_m=1.0,
            posted_limit_ceiling=settings["posted_limit_ceiling"],
        )
    )
    geometry = dict(contract["geometry"], permitted=case.get("permitted", True))
    window = MergeWindow(**geometry)
    profile = owner.build_profile(
        [],
        window.end_m + 100,
        False,
        limits=[
            dict(start_m=0.0, end_m=window.end_m + 100, v_limit_mps=contract["posted_limit_mps"])
        ],
    )
    planner = MergeGapPlanner(
        window,
        profile,
        owner,
        lane,
        profile_frame_id=window.frame_id,
        max_input_age_s=ObserverSettings(
            **config["perception"]["lane_feedback"]["observer"]
        ).max_unobserved_s,
        ego_length_m=float(config["acc"].get("radar_range_offset_m", 4.43)),
    )
    return planner, lane, profile, owner, config


def advance_profile(proposal: SpeedProposal | None, station, speed, dt):
    if proposal is None:
        return station, speed
    terminal = proposal.terminal_station_m
    stations, speeds = proposal.stations_m, proposal.speeds_mps
    if station >= terminal - 1e-8:
        return terminal, 0.0
    remaining = dt
    while remaining > 1e-10 and station < terminal - 1e-8:
        i = max(
            0, min(len(stations) - 2, int(np.searchsorted(stations, station, side="right")) - 1)
        )
        distance = stations[i + 1] - stations[i]
        acceleration = (speeds[i + 1] ** 2 - speeds[i] ** 2) / (2 * distance)
        boundary = min(stations[i + 1], terminal)
        next_speed = math.sqrt(max(0.0, speed * speed + 2 * acceleration * (boundary - station)))
        to_boundary = 2 * (boundary - station) / max(speed + next_speed, 1e-12)
        step = min(remaining, to_boundary)
        station += speed * step + 0.5 * acceleration * step * step
        speed = max(0.0, speed + acceleration * step)
        remaining -= step
        if step >= to_boundary - 1e-10:
            station, speed = boundary, next_speed
    if station >= terminal - 1e-8 and speeds[-1] <= 1e-8:
        return terminal, 0.0
    return station, speed


def independent_gap_check(plan, observation, snapshot, lane):
    """Dense forward integration independent of the planner's analytic extrema."""
    station, speed, elapsed = observation.station_m, observation.speed_mps, 0.0
    end = plan.entry_station_m + plan.lane_change_length_m
    source_age = observation.time_s - snapshot.coverage.observed_time_s
    minimum_gap, minimum_margin = math.inf, math.inf
    samples = 0
    while station <= end + 1e-8 and elapsed < 120:
        if station >= plan.entry_station_m - 1e-8:
            samples += 1
            for actor in snapshot.actors:
                delta = actor.station_m + actor.speed_mps * (source_age + elapsed) - station
                gap = abs(delta) - (4.43 + actor.length_m) / 2
                minimum_gap = min(minimum_gap, gap)
                if gap <= 0:
                    return dict(pass_gap=False, reason="independent_body_overlap", samples=samples)
                if delta >= 0:
                    demand = idm_acceleration(
                        lane.idm,
                        speed,
                        observation.free_flow_speed_mps,
                        gap,
                        speed - actor.speed_mps,
                    )
                else:
                    demand = idm_acceleration(
                        lane.idm,
                        actor.speed_mps,
                        observation.free_flow_speed_mps,
                        gap,
                        actor.speed_mps - speed,
                    )
                minimum_margin = min(minimum_margin, demand + lane.b_safe_mps2)
        previous = station
        station, speed = advance_profile(plan.speed_proposal, station, speed, 0.002)
        elapsed += 0.002
        if station <= previous + 1e-10:
            break
        if station > end:
            break
    return dict(
        pass_gap=bool(samples > 0 and minimum_margin >= -1e-5),
        samples=samples,
        minimum_gap_m=None if math.isinf(minimum_gap) else minimum_gap,
        minimum_margin_mps2=None if math.isinf(minimum_margin) else minimum_margin,
    )


def run_case(contract, case, pattern_name):
    planner, lane, base, owner, config = build_planner(contract, case)
    executor = LaneChangePlanner(deepcopy(lane))
    pattern = (FRAME_DT_AWAKE_S,) if pattern_name == "awake_pattern" else FRAME_DT_PATTERN_ASLEEP
    actors = deepcopy(case["actors"])
    if case.get("stopped_queue"):
        queue = case["stopped_queue"]
        actors += [
            dict(id=f"queue-{i}", station_m=float(s), speed_mps=0.0)
            for i, s in enumerate(
                np.arange(queue["first_m"], queue["last_m"] + 0.01, queue["spacing_m"])
            )
        ]
    station, speed, time, target = (
        float(case["station_m"]),
        float(case["speed_mps"]),
        0.0,
        planner.window.source_lane,
    )
    commit_time = None
    trace, checks, failures, checked = [], [], [], set()
    first_ready = None
    previous_slot = None
    for step in range(10000):
        if time > case["duration_s"] + 1e-8:
            break
        dt = pattern[step % len(pattern)]
        obs = MergeObservation(
            time, time, station, speed, owner.lookup_speed(base, station), planner.window.frame_id
        )
        coverage = TrafficCoverage("gt_lane_table", time, True, True, case.get("rear", True))
        snapshot = MergeTrafficSnapshot(
            planner.window.frame_id,
            planner.window.target_road_id,
            planner.window.target_lane,
            coverage,
            tuple(MergeActor(a["id"], a["station_m"], a["speed_mps"]) for a in actors),
            source_lane_clear=contract.get("source_lane_clear", False),
        )
        active = executor.state in ("changing", "abort")
        proposal = None if active else planner.evaluate(obs, snapshot)
        if proposal is not None and proposal.gap_clear:
            if first_ready is None and proposal.state == "ready":
                first_ready = time
            key = (proposal.speed_constraint_mps, proposal.slot)
            if proposal.state == "ready" or key not in checked:
                check = independent_gap_check(proposal, obs, snapshot, lane)
                checks.append(dict(time_s=time, **check))
                checked.add(key)
                if not check["pass_gap"]:
                    failures.append("independent_gap_check")
        decision = None
        try:
            current_traffic = planner.lane_traffic(obs, snapshot)
        except ValueError:
            current_traffic = None
        if current_traffic is not None:
            if (
                proposal is not None
                and proposal.state == "ready"
                and previous_slot != proposal.slot
            ):
                if executor.state == "prepare":
                    executor.reset()
                previous_slot = proposal.slot
            physical = planner.window.source_lane
            if executor.path is not None:
                lateral = executor.path.offset(station)
                physical = int(
                    round(
                        lateral / planner.window.lane_width_m + (planner.window.lane_count - 1) / 2
                    )
                )
            decision = executor.step(
                LaneChangeObservation(
                    time,
                    station,
                    speed,
                    obs.free_flow_speed_mps,
                    planner.window.lane_count,
                    planner.window.lane_width_m,
                    physical,
                    target,
                    current_traffic,
                    permitted=bool(proposal is not None and proposal.state == "ready"),
                    mandatory_target_lane=planner.window.target_lane,
                )
            )
            target = decision.target_lane
            if decision.reason == "committed":
                commit_time = time
                if first_ready is None or time - first_ready < lane.confirm_s - 1e-8:
                    failures.append("confirmation_bypassed")
            if decision.state in ("changing", "abort", "cooldown"):
                proposal = planner.evaluate(
                    obs,
                    snapshot,
                    execution=MergeExecutionReceipt(planner.window.connection_id, time, decision),
                )
        if proposal is None:
            proposal = planner.evaluate(obs, snapshot)
        record = proposal.as_record()
        record.update(
            station_m=station,
            own_speed_mps=speed,
            ready_proposal_before_executor=bool(
                not active
                and proposal.state == "ready"
                or decision is not None
                and decision.reason == "committed"
            ),
            lane_change_reason=decision.reason if decision else None,
            lane_change_state=decision.state if decision else None,
        )
        trace.append(record)
        if proposal.command_authority or proposal.physical_merge_qualified:
            failures.append("unearned_authority")
        if proposal.speed_proposal is not None:
            samples = np.array(proposal.speed_proposal.stations_m)
            speeds = np.array(proposal.speed_proposal.speeds_mps)
            allowed = np.interp(samples, base.stations_m, base.speeds_mps)
            if np.any(speeds > allowed + 1e-8):
                failures.append("speed_profile_ceiling_exceeded")
        if decision is not None and decision.state == "cooldown":
            break
        station, speed = advance_profile(proposal.speed_proposal, station, speed, dt)
        for actor in actors:
            acceleration = 0.0
            if (
                commit_time is not None
                and "accel_after_commit_s" in actor
                and time >= commit_time + actor["accel_after_commit_s"]
            ):
                acceleration = actor["accel_mps2"]
            new_speed = min(
                actor.get("maximum_speed_mps", math.inf), actor["speed_mps"] + acceleration * dt
            )
            actor["station_m"] += 0.5 * (actor["speed_mps"] + new_speed) * dt
            actor["speed_mps"] = new_speed
        time += dt
    else:
        failures.append("harness_iteration_limit")
    expect = case["expect"]
    initial = trace[0]
    reasons = [r["lane_change_reason"] for r in trace]
    if initial["state"] != expect["initial"]:
        failures.append("initial_state")
    if "initial_clear" in expect and initial["gap_clear"] != expect["initial_clear"]:
        failures.append("initial_gap_clear")
    committed = "committed" in reasons
    aborted = any(r and r.startswith("aborted_") for r in reasons)
    if "commit" in expect and committed != expect["commit"]:
        failures.append("expected_commit")
    if "abort" in expect and aborted != expect["abort"]:
        failures.append("expected_abort")
    if expect.get("never_ready") and any(r["gap_clear"] or r["state"] == "ready" for r in trace):
        failures.append("unsafe_readiness")
    if expect.get("past_abort_point") and "committed_past_abort_point" not in reasons:
        failures.append("expected_past_abort_point")
    if (
        "initial_speed_ceiling_mps" in expect
        and abs(initial["speed_constraint_mps"] - expect["initial_speed_ceiling_mps"]) > 1e-8
    ):
        failures.append("expected_speed_match")
    for row in trace:
        if row["state"] == "abort" and row["lane_change_reason"].startswith("aborted_"):
            if row["abort_clearance_m"] is None or row["abort_clearance_m"] < 0:
                failures.append("unreachable_abort_claim")
    return dict(
        case=case["id"],
        primary=case["primary"],
        pattern=pattern_name,
        status="FAIL" if failures else "PASS",
        failures=sorted(set(failures)),
        frames=len(trace),
        committed_in_harness=committed,
        aborted_in_harness=aborted,
        commit_time_s=commit_time,
        independent_gap_checks=checks,
        initial_decision=initial,
        trace=trace,
    )


def run_pack(cases_path, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    contract = json.loads(Path(cases_path).read_text())
    if contract["schema_version"] != "merge_planner_development_cases_v1":
        raise ValueError("Unknown case contract")
    rows = []
    sources = [
        ROOT / "behavior/merge_planner.py",
        ROOT / "behavior/lane_change.py",
        ROOT / "behavior/route_intent.py",
        ROOT / "control/acc_controller.py",
        ROOT / "trajectory/velocity_profiler.py",
        Path(__file__),
        ROOT / "tools/analyze/analyze_merge_planner.py",
        Path(cases_path),
        ROOT / "config/av_stack_config.yaml",
        ROOT / contract["config"],
    ]
    hashes = {
        str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): sha(p) for p in sources
    }
    for pattern in ("awake_pattern", "asleep_pattern"):
        for case in contract["cases"]:
            result = run_case(contract, case, pattern)
            rows.append(result)
            (output / (pattern + "_" + case["id"] + ".json")).write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n"
            )
            print(pattern, case["id"], result["status"], result["failures"], flush=True)
    assert all(
        sha(p) == hashes[str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)]
        for p in sources
    )
    passed = all(r["status"] == "PASS" for r in rows)
    report = dict(
        schema_version="merge_planner_development_report_v1",
        status="PASS" if passed else "NOT_MET",
        created_at=datetime.now(timezone.utc).isoformat(),
        evidence_scope="headless_advisory_planning_only",
        physical_merge_qualified=False,
        command_authority=False,
        simulation_assistance="gt_lane_table",
        prediction_model="constant_velocity_traffic_profile_ego",
        lateral_model="ideal_reference_harness_only",
        primary_cells=sum(r["primary"] for r in rows),
        primary_passes=sum(r["primary"] and r["status"] == "PASS" for r in rows),
        all_cells=len(rows),
        all_passes=sum(r["status"] == "PASS" for r in rows),
        source_sha256=hashes,
        time_step_patterns=dict(
            awake_pattern=[FRAME_DT_AWAKE_S], asleep_pattern=list(FRAME_DT_PATTERN_ASLEEP)
        ),
        cases=[{k: v for k, v in r.items() if k != "trace"} for r in rows],
        limitations=[
            "Offline time-step patterns do not qualify actual display regimes",
            "Constant-velocity traffic prediction is reassessed; "
            "actor acceleration needs the existing abort owner",
            "Live traffic projection, real sensors, camera/command delivery "
            "and physical merge grading remain unimplemented",
            "A past-abort-point outcome explicitly leaves a hazard for the external safety owner; "
            "it is not a collision-avoidance proof",
        ],
    )
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
