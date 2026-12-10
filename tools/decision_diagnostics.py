"""Read recorded exit diagnostics, or reconstruct observed legacy decisions.

Reconstruction never steps a planner or supplies future scenario profiles. It
leaves unrecorded free-flow inputs and timer snapshots unknown.
"""
from pathlib import Path
from types import SimpleNamespace
import gzip
import hashlib
import json
import math

import h5py
import numpy as np

from av_stack.exit_diagnostics import describe, unavailable
from behavior.lane_change import LaneChangeConfig, LaneChangeObservation, LaneTraffic
from route_execution_contract import validate_decision_diagnostics
from tools.camera_clock import direct_physics_clock
from tools.exit_execution import runtime_config, recorded_network


def decode(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def reconstruct(*, row, feedback, decision, time_s, speed, cfg, network, speed_context):
    """Recorded facts only; absent inputs are not reconstructed from raw truth."""
    if not feedback.get("local_candidate_eligible") or not row.get("source_available"):
        return unavailable("recorded_camera_or_route_unavailable", time_s)
    physical = feedback.get("physical_lane_index")
    target = feedback.get("target_lane_index")
    road = network.topology.roads.get(feedback.get("road_id"))
    station = (feedback.get("mean") or [None])[0]
    if road is None or type(physical) is not int or type(target) is not int or station is None:
        return unavailable("recorded_lane_context_unavailable", time_s)
    layout = road.section(float(station)).layout(float(station))
    lanes = len(layout)
    if not 0 <= physical < lanes or not 0 <= target < lanes:
        return unavailable("recorded_lane_index_outside_layout", time_s)
    width = list(layout.values())[physical][1]
    connection = network.topology.connections[cfg["behavior"]["route_intent"]["connection_id"]]
    goal = list(network.topology.roads[connection.from_road].sections[0].layout(0.0)).index(
        connection.from_lane
    )
    road_permission = bool(
        feedback.get("road_id") == network.topology.root_road_id
        and lanes > 1
        and cfg["track"].get("lane_change_permitted", False)
    )
    active = bool(row.get("requested") and row["state"] in ("prepare_exit", "exit_selected"))
    covered = all(row.get("traffic", {}).get(k) for k in ("fresh", "front", "side", "rear"))
    # No legacy field stores the exact free-flow design input at this call.
    # This observer does not recalculate a feasibility result from a guessed v0.
    obs = LaneChangeObservation(
        t=time_s,
        station_m=float(station),
        speed_mps=float(speed),
        free_flow_speed_mps=math.nan,
        lane_count=lanes,
        lane_width_m=width,
        physical_lane=physical,
        current_target=target,
        traffic=LaneTraffic(),
        permitted=bool(active and covered and road_permission),
        mandatory_target_lane=goal if active else target,
    )
    result = describe(
        row=row,
        decision=decision,
        observation=obs,
        cfg=LaneChangeConfig.from_config(cfg),
        goal_lane=goal,
        road_permitted=road_permission,
        speed_context=speed_context,
        yield_plan=row.get("yield_plan"),
    )
    result["reconstruction_limits"] = [
        "No recorded confirmation/dwell snapshots.",
        "No exact recorded lane-change free-flow input.",
        "Road permission/lane request inferred from recorded exit layout and route phase.",
        "No earlier closed-loop outcome or complete future-profile assessment.",
    ]
    return result


def summarize(times, diagnostics, *, max_observation_gap_s):
    t = np.asarray(times, float)
    if (
        t.ndim != 1
        or len(t) != len(diagnostics)
        or len(t) < 2
        or not np.isfinite(t).all()
        or np.any(np.diff(t) < 0)
    ):
        raise ValueError("Aligned finite original monotonic epochs required")
    dt = np.r_[np.diff(t), 0.0]
    weights = np.where(dt <= max_observation_gap_s + 1e-9, dt, 0.0)
    gates = {}
    events = []
    last = None
    overlap = 0.0
    unevaluated = 0.0
    for i, d in enumerate(diagnostics):
        validate_decision_diagnostics(d)
        if d.get("time_s") is not None and abs(d["time_s"] - t[i]) > 1e-6:
            raise ValueError("Diagnostic source epoch differs from native body")
        for name, check in d["checks"].items():
            totals = gates.setdefault(
                name, {s: 0.0 for s in ("pass", "fail", "not_evaluated", "not_applicable")}
            )
            totals[check["status"]] += float(weights[i])
        nav = d["checks"].get("navigation_admission", {})
        current = d.get("proposal_current_gap", {}).get("status")
        if (
            nav.get("status") == "fail"
            and nav.get("reason") == "outside_derived_preparation_distance"
            and current == "pass"
        ):
            overlap += float(weights[i])
        if d["future_profile_alignment"]["status"] == "not_evaluated":
            unevaluated += float(weights[i])
        key = (
            d["outcome"],
            d["reason"],
            current,
            d.get("optional_speed_proposal", {}).get("state"),
        )
        if key != last:
            events.append(
                dict(
                    frame=i,
                    recording_relative_s=float(t[i] - t[0]),
                    outcome=d["outcome"],
                    actual_reason=d["reason"],
                    proposal_gap_status=current,
                    proposal_state=d.get("optional_speed_proposal", {}).get("state"),
                    blockers=d["blockers"],
                    future_profile_alignment="not_evaluated",
                )
            )
        last = key
    return dict(
        frames=len(t),
        duration_s=float(t[-1] - t[0]),
        gate_seconds=gates,
        unobserved_interval_s=float(dt[dt > max_observation_gap_s + 1e-9].sum()),
        proposal_gap_pass_navigation_wait_s=overlap,
        overlap_interpretation="Co-occurrence includes speed matching; not proven excess delay.",
        whole_profile_not_assessed_s=unevaluated,
        excess_complete_maneuver_delay_s=None,
        earlier_closed_loop_outcome="unqualified",
        events=events,
    )


def analyze(recording, *, mode, output):
    if mode not in ("recorded", "reconstruct"):
        raise ValueError("Choose recorded or reconstruct explicitly")
    path = Path(recording)
    out = Path(output)
    if out.exists():
        raise ValueError("Output must be new")
    with h5py.File(path, "r") as f:
        clock = direct_physics_clock(f, "vehicle")
        if not clock["supported"] or not all(
            np.all(clock[k])
            for k in ("metadata_valid", "monotonic_valid", "pose_supported", "observed_valid")
        ):
            raise ValueError("Complete original native body epochs required")
        times = clock["timestamps"]
        rows = [json.loads(v) for v in f["control/route_intent_json"][:]]
        if len(rows) != len(times):
            raise ValueError("Route rows are not body-aligned")
        cfg = runtime_config(f)
        if cfg.get("behavior", {}).get("route_intent", {}).get("mode") != "exit":
            raise ValueError("Recorded explicit exit context required")
        diagnostics = []
        if mode == "recorded":
            for row in rows:
                if "decision_diagnostics" not in row:
                    raise ValueError(
                        "Missing recorded diagnostics; reconstruct legacy data explicitly"
                    )
                diagnostics.append(row["decision_diagnostics"])
        else:
            network = recorded_network(f)
            feedback = [json.loads(v) for v in f["control/lane_feedback_json"][:]]
            if len(feedback) != len(times):
                raise ValueError("Feedback is not body-aligned")
            for i, row in enumerate(rows):
                decision = SimpleNamespace(
                    reason=decode(f["control/lane_change_reason"][i]),
                    state=decode(f["control/lane_change_state"][i]),
                    candidate_lane=None,
                    in_lane_predicted_s=float(f["control/lane_change_in_lane_predicted_s"][i]),
                )
                speed_context = dict(
                    final_longitudinal_owner_code=decode(
                        f["control/final_longitudinal_owner_code"][i]
                    ),
                    final_longitudinal_target_mps=float(f["control/target_speed_final"][i]),
                )
                diagnostics.append(
                    reconstruct(
                        row=row,
                        feedback=feedback[i],
                        decision=decision,
                        time_s=float(times[i]),
                        speed=float(f["vehicle/speed"][i]),
                        cfg=cfg,
                        network=network,
                        speed_context=speed_context,
                    )
                )
        gap = cfg["perception"]["lane_feedback"]["observer"]["max_unobserved_s"]
        summary = summarize(times, diagnostics, max_observation_gap_s=float(gap))
    out.mkdir(parents=True)
    with path.open("rb") as f:
        source_hash = hashlib.file_digest(f, "sha256").hexdigest()
    report = dict(
        schema_version="exit_decision_diagnostics_report_v1",
        status="OBSERVED",
        mode=mode,
        source_recording=str(path.resolve()),
        source_sha256=source_hash,
        evidence_scope="fresh_recorded_observer"
        if mode == "recorded"
        else "historical_reconstruction_only",
        changes_commands=False,
        qualifies_new_driving_behavior=False,
        analysis_source_sha256={
            str(p.relative_to(Path(__file__).resolve().parents[1])): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in (
                Path(__file__),
                Path(__file__).resolve().parents[1] / "av_stack/exit_diagnostics.py",
                Path(__file__).resolve().parents[1] / "route_execution_contract.py",
            )
        },
        **summary
    )
    lines = "".join(
        json.dumps(dict(frame=i, diagnostics=d), allow_nan=False, separators=(",", ":")) + "\n"
        for i, d in enumerate(diagnostics)
    )
    (out / "diagnostics.jsonl.gz").write_bytes(gzip.compress(lines.encode(), mtime=0))
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
