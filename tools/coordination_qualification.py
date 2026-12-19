"""Qualify a prospectively frozen model policy on independent native holdouts.

No HDF or source is edited. Failed attempts remain failures. A passing receipt
qualifies the bounded prediction model, not coordinated driving or release.
"""
from dataclasses import asdict
from datetime import datetime
import json
import math
from pathlib import Path

from behavior.coordinated_assessment import ErrorEnvelope
from behavior.coordination_evidence import (
    digest,
    file_sha,
    model_identity,
    model_config,
    verify_qualification,
)
from tools.coordinated_prediction_validation import analyze


def grade_errors(errors, policy):
    violations = []
    for index, row in enumerate(errors):
        bounds = policy.at(row["horizon_s"])
        observed = (
            abs(row["station_error_m"]),
            abs(row["speed_error_mps"]),
            row["max_actor_station_error_m"],
            row["max_actor_speed_error_mps"],
        )
        for field, actual, bound in zip(
            ("ego_station", "ego_speed", "actor_station", "actor_speed"), observed, bounds
        ):
            if not 0 <= actual <= bound + 1e-8:
                violations.append(
                    dict(
                        index=index,
                        source_frame=row["source_frame"],
                        horizon_s=row["horizon_s"],
                        field=field,
                        absolute_error=actual,
                        bound=bound,
                    )
                )
    return violations


def select_source_domain(report, errors, domain, policy):
    """Select only original current-source inputs that runtime can authorize.

    Every eligible forecast's future observations remain judged, including
    future slowing/stopping or a large prediction error. Future outcomes never
    decide whether a source is selected. The complete observer report is kept.
    """

    def supported(p):
        values = [
            p.get(k)
            for k in (
                "source_speed_mps",
                "source_free_flow_mps",
                "source_max_actor_desired_mps",
                "source_station_bound_m",
            )
        ]
        if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
            return False
        speed, free, actor, bound = values
        return (
            domain["minimum_speed_mps"] <= speed <= domain["maximum_speed_mps"]
            and 0 < free <= domain["maximum_speed_mps"]
            and 0 <= actor <= domain["maximum_actor_desired_mps"]
            and 0 <= bound <= policy.own_station_m
        )

    sources = {p["frame"] for p in report["forecasts"] if supported(p)}
    return [e for e in errors if e["source_frame"] in sources], sources


def driver_source_failures(report, source_frames, required_schema=None):
    """Judge source parity without dropping observations or changing errors."""
    if required_schema is None:
        return []  # Original archived contracts remain unchanged.
    if type(required_schema) is not int or required_schema != 1:
        raise ValueError("Unsupported prospective driver source requirement")
    return [
        p["frame"] for p in report["forecasts"]
        if p["frame"] in source_frames and p["scored_points"] > 0 and any(
            type(p.get(k)) is not int or p[k] != required_schema
            for k in ("source_desired_speed_schema", "native_desired_speed_schema")
        )
    ]


def ordinary_gap_coverage(report, source_frames, rows):
    """Count actual qualified source epochs exercising optional-cap refusal."""
    samples = {}
    for forecast in report["forecasts"]:
        frame = forecast["frame"]
        if frame not in source_frames or forecast["scored_points"] <= 0:
            continue
        if not 0 <= frame < len(rows):
            raise ValueError("Original ordinary-gap source row missing")
        proposal = rows[frame].get("yield_plan") or {}
        if (proposal.get("reason") == "ordinary_motion_opens_gap"
                and proposal.get("cap_mps") is None
                and proposal.get("lane_change_authority") is False):
            samples[frame] = forecast["source_time_s"]
    span = max(samples.values()) - min(samples.values()) if samples else 0.0
    return dict(pass_coverage=len(samples) >= 2 and span >= 0.5,
                qualified_source_frames=sorted(samples), span_s=span)


def qualify(plan_path, output):
    plan_path, output = Path(plan_path).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Qualification output must be new")
    plan = json.loads(plan_path.read_text())
    contract = plan["motion_error_contract"]
    if (
        contract["partition"] != "independent_holdout"
        or digest(contract["policy"]) != contract["prospective_policy_sha256"]
    ):
        raise ValueError("Frozen independent policy required before acquisition")
    for path, expected in plan["source_sha256"].items():
        if file_sha(path) != expected:
            raise ValueError("Frozen holdout source drift: " + path)
    policy = ErrorEnvelope(**contract["policy"])
    if model_identity(contract["model_configuration"]) != contract["model_identity"]:
        raise ValueError("Prospective model constructor configuration/source differs")
    output.mkdir(parents=True)
    cells = []
    failures = []
    config = None
    for cell in plan["cells"]:
        directory = plan_path.parent / cell["id"]
        receipt = json.loads((directory / "receipt.json").read_text())
        if (
            receipt["cell"] != cell
            or receipt["acquisition_valid"] is not True
            or datetime.fromisoformat(receipt["started_at"])
            <= datetime.fromisoformat(plan["created_at"])
        ):
            raise ValueError("Holdout acquisition does not match prospective contract")
        recording = receipt["recordings"][0]
        if len(receipt["recordings"]) != 1 or file_sha(recording["path"]) != recording["sha256"]:
            raise ValueError("Original holdout recording changed")
        config = contract["model_configuration"]
        physical = json.loads((directory / "assessment/report.json").read_text())
        physical_pass = physical["status"] == "PASS" and not physical["failures"]
        report = analyze(recording["path"], output / cell["id"])
        observed_errors = json.loads((output / cell["id"] / "errors.json").read_text())
        errors, eligible_sources = select_source_domain(
            report, observed_errors, contract["domain"], policy
        )
        violations = grade_errors(errors, policy)
        (output / cell["id"] / "envelope-violations.json").write_text(
            json.dumps(violations, indent=2) + "\n"
        )
        roles = sorted(
            {
                p["role"]
                for p in report["forecasts"]
                if p["scored_points"] > 0 and p["frame"] in eligible_sources
            }
        )
        maximum_horizon = max((e["horizon_s"] for e in errors), default=0.0)
        cell_fail = []
        ordinary = None
        if cell["case"]["id"] == contract.get("ordinary_gap_control_case_id"):
            import h5py
            with h5py.File(recording["path"], "r") as original:
                rows = [json.loads(x) for x in original["control/route_intent_json"][:]]
            ordinary = ordinary_gap_coverage(report, eligible_sources, rows)
            if not ordinary["pass_coverage"]:
                cell_fail.append("ordinary_gap_control_not_exercised")
        driver_failures = driver_source_failures(
            report, eligible_sources, contract.get("required_driver_desired_speed_schema")
        )
        if driver_failures:
            cell_fail.append("current_future_driver_source_parity")
        if report.get("truth_basis") != "native_body_position_in_source_bound_straight_root_chart":
            cell_fail.append("native_body_truth_frame")
        contexts = report.get("producer_model_contexts", [])
        if (
            not contexts
            or report.get("missing_model_context_forecasts")
            or any(
                c["identity"] != contract["model_identity"]
                or digest(model_config(c["configuration"]))
                != contract["model_identity"]["config_sha256"]
                for c in contexts
            )
        ):
            cell_fail.append("source_model_identity")
        if not physical_pass:
            cell_fail.append("physical_source_contract")
        if violations:
            cell_fail.append("future_error_envelope")
        if len(errors) < contract["minimum_future_points_per_cell"]:
            cell_fail.append("future_observation_count")
        if maximum_horizon < contract["minimum_horizon_s"]:
            cell_fail.append("future_horizon_coverage")
        first_error = report["first_command_absolute_error"].get("maximum_abs")
        if first_error is None or first_error > 1e-6:
            cell_fail.append("first_command_parity")
        entry = dict(
            id=cell["id"],
            regime=cell["regime"],
            status="NOT_MET" if cell_fail else "PASS",
            failures=cell_fail,
            recording_sha256=recording["sha256"],
            physical_source_pass=physical_pass,
            envelope_violations=len(violations),
            scored_future_points=len(errors),
            observed_future_points=len(observed_errors),
            outside_current_source_domain_points=len(observed_errors) - len(errors),
            qualified_source_frames=sorted(eligible_sources),
            driver_source_mismatch_frames=driver_failures,
            ordinary_gap_coverage=ordinary,
            scored_roles=roles,
            maximum_scored_horizon_s=maximum_horizon,
            physical_report_sha256=file_sha(directory / "assessment/report.json"),
            model_report_sha256=file_sha(output / cell["id"] / "report.json"),
        )
        cells.append(entry)
        failures.extend(cell["id"] + ":" + reason for reason in cell_fail)
    value = dict(
        schema_version="exit_motion_holdout_qualification_v1",
        status="NOT_MET" if failures else "PASS",
        partition="independent_holdout",
        driving_release_complete=False,
        model_identity=contract["model_identity"],
        policy=asdict(policy),
        prospective_policy_sha256=contract["prospective_policy_sha256"],
        prospective_plan_sha256=file_sha(plan_path),
        prospective_cell_ids=[c["id"] for c in plan["cells"]],
        development_recording_sha256=contract["development_recording_sha256"],
        domain=contract["domain"],
        cells=cells,
        failures=failures,
        dependence=(
            "Each drive is one correlated trajectory; forecast/sample counts "
            "are not independent trials."
        ),
    )
    if not failures:
        # Exercise exactly the loader used by the runtime, including partition,
        # complete phase/display coverage and current executable/config pins.
        verify_qualification(json.dumps(value).encode(), config)
    (output / "qualification.json").write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    return value
