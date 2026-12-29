"""Re-simulate a cataloged actor response from a declared development world."""
import argparse
from bisect import bisect_left
import hashlib
import json
import math
from pathlib import Path
import sys

import yaml

from behavior.actor_motion_kernel import IDENTITY
from behavior.response_observation import decode_indication
from tools.response_independent_feasibility import simulate
from tools.sim_event_catalog import VERSION, digest, publish_json, replay
from tools.sim_event_sources import checked_json, open_episode


ROOT = Path(__file__).resolve().parents[1]
RESPONDER = 20  # The nominal component simulator supports this native spawn slot.
HORIZON_S = 8.0
MIN_RESPONSE_MPS = .25  # Existing nominal component response-opportunity criterion.


def experiment_inputs(h, source, case_dir):
    """Use primitive configuration only. The recorded outcome is scored separately."""
    case = checked_json(case_dir / "validation-case.json", source["case_sha256"])
    if (case.get("partition") != "development" or case.get("id") != source["case_id"]
            or case.get("track_sha256") != source["world_sha256"]
            or "activation_experiment_sha256" not in case):
        raise ValueError("A registered development signal experiment is required")
    activation = checked_json(case_dir / "activation.json", case["activation_experiment_sha256"])
    scope = checked_json(case_dir / "departure.json", case["departure_experiment_sha256"])
    cfg = json.loads(h["meta/runtime_config_json"][0])
    world_text = cfg["track"]["connected_source_yaml"]
    if hashlib.sha256(world_text.encode()).hexdigest() != source["world_sha256"]:
        raise ValueError("Embedded world differs from the registered scenario")
    if (activation["case_id"] != source["case_id"] or scope["case_id"] != source["case_id"]
            or activation["departure_manifest_sha256"] != case["departure_experiment_sha256"]
            or (activation["start_time_s"], activation["end_time_s"]) != (60, 100)
            or (scope["signal_start_time_s"], scope["signal_end_time_s"]) != (60, 330)
            or activation["initial_relative_role"] not in (-1, 1)):
        raise ValueError("Signal selection differs from the component simulator")
    world = yaml.safe_load(world_text)
    validate_world(world, case["truth_branch"], scope)
    spec = {"mode": case["truth_branch"], "role": activation["initial_relative_role"],
            "responder": world["traffic_actors"][RESPONDER]["start_distance_m"],
            "limit": world["speed_limit"]}
    return world, scope, spec, {k: case[k] for k in (
        "track_sha256", "activation_experiment_sha256", "departure_experiment_sha256")}


def validate_world(world, mode, scope):
    # simulate() specializes its lanes, standing ego, first moving actor speeds,
    # preference law, road shape and physics step. Reject silent substitutions.
    actors = world["traffic_actors"]
    if (world["lanes"] != 3 or world["lane_width_m"] != 3.6 or world["ego_lane"] != 1
            or world["ego_initial_speed_mps"] != 0 or world["start_distance"] != 1000
            or world["loop"] is not False or world["lead_vehicle"]["enabled"] is not False
            or world["segments"] != [{"type": "straight", "length": 8000.0}]
            or len(actors) != 24 or mode not in ("close", "open")
            or not math.isclose(scope["physics_step_s"], .02, rel_tol=0, abs_tol=1e-8)):
        raise ValueError("World outside the supported straight fixed-lane simulator")
    for i, actor in enumerate(actors):
        expected = dict(enabled=True, lane=i // 8, reaction="idm", travel_direction="same",
                        speed_profile={"type": "constant", "speed_mps": 9.0},
                        gap_response_mode=mode if i == RESPONDER else "off",
                        gap_response_delta_speed_mps=1.5, gap_response_delay_s=.75,
                        gap_response_rate_mps2=1.0, gap_response_jerk_mps3=2.0, gap_response_range_m=75.0,
                        idm_max_accel_mps2=2.0, idm_comfortable_decel_mps2=3.0,
                        idm_min_gap_m=2.0, idm_time_headway_s=1.5)
        if any(actor.get(k) != value for k, value in expected.items()) or scope["actor_lanes"][i] != actor["lane"]:
            raise ValueError(f"Actor {i} differs from the supported component model")


def measured_response(h, event, trace):
    onsets = [r for r in event["triggers"] if r["kind"] == "actor_response_started"]
    if len(onsets) != 1 or onsets[0]["actor_id"] != RESPONDER:
        raise ValueError("Select one response-onset event for the registered actor")
    onset = onsets[0]
    start = trace[onset["row"] - event["first_row"]]
    signal = decode_indication(h["vehicle/ego_applied_indication_json"][start["row"]],
                               time_s=start["physics_s"], unity_frame=start["vehicle_frame"], lane_count=3)
    if (signal.target_lane != 2 or len(signal.events) != 1 or signal.events[0].seq != 1
            or signal.dropped_before_seq != 0 or signal.episode_start_s != signal.events[0].time_s):
        raise ValueError("Expected the original accepted signal for the response actor's lane")
    target = start["physics_s"] + HORIZON_S
    times = [s["physics_s"] for s in trace]
    i = bisect_left(times, target)
    if i == len(trace) or i == 0 or times[i] - times[i-1] > .25:
        raise ValueError("Missing continuous eight-second recorded response")

    def actor(row):
        return next(a for a in row["actors"] if a["actor_id"] == RESPONDER)

    before = actor(start)
    weight = (target - times[i-1]) / (times[i] - times[i-1])
    v0, v1 = actor(trace[i-1])["speed_mps"], actor(trace[i])["speed_mps"]
    return {"event_id": event["id"], "trace_sha256": event["trace_sha256"], "actor_id": RESPONDER,
            "role": before["role"], "first_observed_physics_s": start["physics_s"],
            "applied_signal_physics_s": signal.episode_start_s,
            "speed_change_8s_mps": v0 + weight * (v1-v0) - before["speed_mps"],
            "source_rows": [start["row"], trace[i-1]["row"], trace[i]["row"]]}


def arm_result(result):
    signal_time = result["activation_time_s"]
    roles = result["observed_component_roles"]
    # Signal eligibility alone is insufficient. Check that the responding actor
    # actually entered a non-idle phase in a state produced by this simulation.
    samples = []
    for sample in result["diagnostic_samples"]:
        actor = next(a for a in sample["actors"] if a["id"] == f"traffic/{RESPONDER}")
        samples.append({"time_s": sample["time_s"], "phase": sample["response_phase"],
                        "ego_speed_mps": sample["ego_speed"], "ego_station_m": sample["ego_station"],
                        "actor_speed_mps": actor["v"], "actor_station_m": actor["s"]})
    active = (signal_time is not None and roles in ([1], [-1])
              and any(s["time_s"] >= signal_time and s["phase"] > 0 for s in samples))
    return {"policy": result["spec"]["mode"], "signal_start_s": signal_time,
            "actor_id": RESPONDER, "actor_response_observed": active, "roles_during_signal": roles,
            "speed_change_8s_mps": result["responder_speed_change_8s"], "samples": samples,
            "estop_control_frames": result["estop_control_frames"],
            "minimum_reported_body_gap_m": result["minimum_actual_body_gap_m"],
            "simulation_result_sha256": digest(result)}


def paired_runs(world, scope, spec):
    baseline = spec["mode"]
    modes = [baseline, baseline, "open" if baseline == "close" else "close", "off"]
    results = []
    for mode in modes:
        # simulate constructs all controller and actor state anew for every arm.
        result = simulate(dict(spec, mode=mode), world=world, scope=scope)
        results.append(arm_result(result))
    return results


def compare(arms, measured, role):
    original, repeat, alternative, off = arms
    delta = original["speed_change_8s_mps"]
    observed_delta = measured["speed_change_8s_mps"]
    # Time alignment and speed residual are reported without a Unity fidelity threshold.
    sign = role if original["policy"] == "open" else -role
    semantic = (original["actor_response_observed"] and original["actor_id"] == measured["actor_id"]
                and original["roles_during_signal"] == [role] == [measured["role"]]
                and delta is not None and min(sign * delta, sign * observed_delta) >= MIN_RESPONSE_MPS)
    signal_times = [a["signal_start_s"] for a in arms]
    same_signal = signal_times[0] is not None and len(set(signal_times)) == 1
    opposite = (alternative["actor_response_observed"] and alternative["roles_during_signal"] == [role]
                and alternative["speed_change_8s_mps"] is not None
                and -sign * alternative["speed_change_8s_mps"] >= MIN_RESPONSE_MPS)
    inactive = (off["roles_during_signal"] == [0] and not off["actor_response_observed"]
                and all(s["phase"] == 0 for s in off["samples"]))
    checks = {"repeat_outputs_identical": original == repeat, "recorded_response_recurred": semantic,
              "same_signal_opportunity": same_signal, "alternative_reversed_speed_response": opposite,
              "off_ignored_signal": inactive}
    return {"status": "OBSERVED" if all(checks.values()) else "NOT_REPRODUCED", "checks": checks,
            "simulated_minus_recorded_signal_s": (
                signal_times[0] - measured["applied_signal_physics_s"] if signal_times[0] is not None else None),
            "recorded_signal_to_first_observation_s": measured["first_observed_physics_s"] - measured["applied_signal_physics_s"],
            "eight_second_speed_change_error_mps": delta - observed_delta if delta is not None else None}


def source_identity():
    paths = {ROOT / "config/av_stack_config.yaml", Path(__file__).resolve()}
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename and Path(filename).is_absolute():
            p = Path(filename).resolve()
            if p.is_relative_to(ROOT) and p.suffix == ".py":
                paths.add(p)
    files = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    return {"files": files, "actor_kernel": IDENTITY, "python": sys.version}


def run(catalog_path, event_id, case_dir, captures):
    catalog = json.loads(catalog_path.read_text())
    cases = [case for case, entry in catalog["episodes"].items() if any(
        e["id"] == event_id for e in entry["events"])]
    if catalog["schema"] != VERSION or len(cases) != 1:
        raise ValueError("Select a unique event from a supported development catalog")
    case = cases[0]
    with open_episode(captures, case) as (h, _, source):
        event, trace = replay(h, source, catalog["episodes"][case], event_id)
        measured = measured_response(h, event, trace)
        world, scope, spec, assets = experiment_inputs(h, source, case_dir)
    arms = paired_runs(world, scope, spec)
    return {"schema": "development_state_response_experiment_v1", "source": source, "spec": spec,
            "experiment": "fixed-lane state simulation, geometry-selected indication, no random inputs",
            "scope": "actor longitudinal response only", "training_eligible": False, "qualification_credit": False,
            "registered_inputs": assets,
            "code": source_identity(), "recorded": measured, "arms": arms,
            "comparison": compare(arms, measured, spec["role"])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("event_id")
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--captures", type=Path, default=Path("/Volumes/KINGSTON/AV/captures"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new result filename")
    report = run(args.catalog, args.event_id, args.case_dir, args.captures)
    publish_json(args.output, report)
    print(json.dumps(report["comparison"], indent=2))
    return 0 if report["comparison"]["status"] == "OBSERVED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
