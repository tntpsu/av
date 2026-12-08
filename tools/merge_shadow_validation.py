"""Recomputable world-input shadow artifacts, distinct from native recordings."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

from av_stack.merge_shadow import MergeWorldShadow, digest, encoded, number
from av_stack.road_network import RoadNetwork
from tools.merge_planner_validation import build_planner

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "av_stack/merge_shadow.py",
    "av_stack/road_network.py",
    "av_stack/road_topology.py",
    "av_stack/track_geometry.py",
    "av_stack/config.py",
    "av_stack/lane_model.py",
    "av_stack/lane_change_reference.py",
    "control/acc_controller.py",
    "perception/lane_state.py",
    "tests/acc_closedloop_harness.py",
    "behavior/merge_planner.py",
    "behavior/lane_change.py",
    "behavior/route_intent.py",
    "trajectory/velocity_profiler.py",
    "physics_clock_contract.py",
    "tools/merge_planner_validation.py",
    "tools/merge_shadow_validation.py",
    "tools/analyze/analyze_merge_shadow.py",
    "config/av_stack_config.yaml",
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def decode(raw):
    if isinstance(raw, bytes):
        raw = raw.decode()

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON field")
            result[key] = value
        return result

    def constant(value):
        raise ValueError("Non-finite JSON constant: " + value)

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def build_shadow(contract):
    if contract["schema_version"] != "merge_world_shadow_contract_v1":
        raise ValueError("Unknown world-shadow contract")
    network = RoadNetwork.from_track(contract["track"])
    geometry = deepcopy(contract["geometry"])
    if type(geometry.get("permitted")) is not bool:
        raise ValueError("Explicit advisory corridor permission required")
    geometry["frame_id"] = f'merge:{network.source_sha256}:{geometry["connection_id"]}'
    planner, *_ = build_planner(
        dict(
            config=contract["config"],
            posted_limit_mps=contract["posted_limit_mps"],
            geometry=geometry,
        ),
        {"permitted": geometry["permitted"]},
    )
    return MergeWorldShadow(
        network,
        planner,
        source_window=contract["source_window"],
        target_window=contract["target_window"],
    )


def sources(contract):
    return {path: sha(ROOT / path) for path in (*SOURCES, contract["config"])}


def versions():
    return dict(python=sys.version, numpy=np.__version__, h5py=h5py.__version__)


def write_trace(contract, inputs, path):
    """Exclusive creation; original packets and every recomputable result retained."""
    inputs = decode(encoded(inputs))
    if not isinstance(inputs, list) or not inputs or len(inputs) > 100_000:
        raise ValueError("Explicit bounded shadow rows required")
    for item in inputs:
        if not isinstance(item, dict) or set(item) != {"now_s", "packet"}:
            raise ValueError("Explicit shadow input row required")
        number(item["now_s"], "decision timestamp", 0)
    runtime = build_shadow(contract)
    pins = sources(contract)
    rows = [runtime.observe(item["packet"], item["now_s"]) for item in inputs]
    string = h5py.string_dtype("utf-8")
    with h5py.File(path, "x") as trace:
        trace.attrs.update(
            schema_version="merge_world_shadow_trace_v1",
            contract_json=encoded(contract),
            contract_sha256=digest(contract),
            source_sha256_json=encoded(pins),
            runtime_versions_json=encoded(versions()),
            command_authority=False,
            physical_merge_qualified=False,
            acquisition_qualified=False,
        )
        trace.create_dataset(
            "input/row_json", data=[encoded(item) for item in inputs], dtype=string
        )
        trace.create_dataset("output/row_json", data=[encoded(item) for item in rows], dtype=string)
        trace.create_dataset("decision_time_s", data=[item["now_s"] for item in inputs])
    if pins != sources(contract):
        raise ValueError("Source changed during shadow recording")
    return rows


def verify_trace(path):
    with h5py.File(path, "r") as trace:
        if trace.attrs["schema_version"] != "merge_world_shadow_trace_v1":
            raise ValueError("Wrong trace schema")
        for key in ("command_authority", "physical_merge_qualified", "acquisition_qualified"):
            if not isinstance(trace.attrs[key], (bool, np.bool_)) or bool(trace.attrs[key]):
                raise ValueError("Shadow artifact claims unqualified authority")
        if decode(trace.attrs["runtime_versions_json"]) != versions():
            raise ValueError("Shadow runtime versions differ")
        contract = decode(trace.attrs["contract_json"])
        if digest(contract) != trace.attrs["contract_sha256"]:
            raise ValueError("Shadow contract hash differs")
        if decode(trace.attrs["source_sha256_json"]) != sources(contract):
            raise ValueError("Shadow implementation/config differs")
        inputs, outputs, times = (
            trace["input/row_json"][:],
            trace["output/row_json"][:],
            trace["decision_time_s"][:],
        )
        if not len(inputs) or len(inputs) != len(outputs) or len(inputs) != len(times):
            raise ValueError("Shadow row alignment differs")
        runtime = build_shadow(contract)
        for index, (raw, saved, time) in enumerate(zip(inputs, outputs, times)):
            item = decode(raw)
            if (
                set(item) != {"now_s", "packet"}
                or type(item["now_s"]) not in (int, float)
                or not np.isfinite(time)
                or item["now_s"] != time
            ):
                raise ValueError("Shadow decision timestamp differs")
            if encoded(runtime.observe(item["packet"], float(time))) != encoded(decode(saved)):
                raise ValueError(f"Shadow replay differs at row {index}")
    return dict(
        status="PASS",
        rows=len(inputs),
        command_authority=False,
        physical_merge_qualified=False,
        acquisition_qualified=False,
    )


def run_acceptance(contract_path, output):
    contract = decode(Path(contract_path).read_text())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    pins = sources(contract)
    results = []
    for index, case in enumerate(contract["cases"]):
        path = output / f"case_{index:03}.h5"
        rows = write_trace(contract, [case["input"]], path)
        verification = verify_trace(path)
        observed = rows[0]["advisory"]
        expected = case["expect"]
        passed = all(observed.get(key) == value for key, value in expected.items())
        results.append(
            dict(
                id=case["id"],
                status="PASS" if passed else "FAIL",
                expected=expected,
                advisory=observed,
                trace_sha256=sha(path),
                replay=verification,
            )
        )
    stream_path = output / "ordered_stream.h5"
    write_trace(contract, contract["ordered_stream"], stream_path)
    stream = verify_trace(stream_path)
    if pins != sources(contract):
        raise ValueError("Source changed during acceptance")
    report = dict(
        schema_version="merge_world_shadow_acceptance_v1",
        created_at=datetime.now(timezone.utc).isoformat(),
        status="PASS" if all(r["status"] == "PASS" for r in results) else "NOT_MET",
        source_sha256=pins,
        contract_sha256=sha(contract_path),
        cases=results,
        passed=sum(r["status"] == "PASS" for r in results),
        total=len(results),
        ordered_stream=stream,
        command_authority=False,
        physical_merge_qualified=False,
        acquisition_qualified=False,
        limitations=[
            "Synthetic ground-plane world inputs, not native acquisition or admitted camera state",
            "Straight uniform adjacent corridors and declared zero uncertainty only",
            "Occupied source interval refuses advice; "
            "production front-traffic ownership remains a later gate",
            "Native producer, runtime/PhilViz binding, uncertain-input forecasts "
            "and physical qualification pending",
        ],
    )
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
