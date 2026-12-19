"""Qualify a prospectively frozen model policy on independent native holdouts.

No HDF or source is edited. Failed attempts remain failures. A passing receipt
qualifies the bounded prediction model, not coordinated driving or release.
"""
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

from behavior.coordinated_assessment import ErrorEnvelope
from behavior.coordination_evidence import digest, file_sha, model_identity, verify_qualification
from tools.coordinated_prediction_validation import analyze
from tools.exit_execution import runtime_config
import h5py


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
        with h5py.File(recording["path"], "r") as f:
            cfg = runtime_config(f)
        if model_identity(cfg) != contract["model_identity"]:
            raise ValueError("Holdout model/configuration differs from prospective source")
        config = cfg
        physical = json.loads((directory / "assessment/report.json").read_text())
        physical_pass = physical["status"] == "PASS" and not physical["failures"]
        report = analyze(recording["path"], output / cell["id"])
        errors = json.loads((output / cell["id"] / "errors.json").read_text())
        violations = grade_errors(errors, policy)
        (output / cell["id"] / "envelope-violations.json").write_text(
            json.dumps(violations, indent=2) + "\n"
        )
        roles = sorted({p["role"] for p in report["forecasts"] if p["scored_points"] > 0})
        maximum_horizon = max((e["horizon_s"] for e in errors), default=0.0)
        cell_fail = []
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
