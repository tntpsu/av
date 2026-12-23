"""Independent JSON/native replay, including corrupt source and timing negatives."""
from dataclasses import asdict
from hashlib import sha256
import json
import pickle
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from av_stack.exit_coordination import calculate_snapshot
from behavior.coordinated_assessment import ErrorEnvelope
from behavior.coordination_evidence import digest, model_identity, verify_qualification
from tests.test_coordinated_admission import setup
from tests import test_coordinated_admission as admission_helpers
from tools.coordination_replay import replay_commit

scene = admission_helpers.scene


@pytest.fixture
def recording(scene, tmp_path):
    r, o, b, g, obs, planner, reference, fv = setup(scene)
    runtime = r.coordination_runtime
    cfg = r.config
    cfg["behavior"]["route_intent"].update(
        coordination_mode="enabled", coordination_qualification="synthetic-unit-receipt.json"
    )
    policy = asdict(ErrorEnvelope(12, 0.1, 0.2, 0, 0.6, 0, 1, 0.05, 0, 0.15, 0.01))
    packet = dict(
        schema_version="exit_motion_holdout_qualification_v1",
        status="PASS",
        partition="independent_holdout",
        driving_release_complete=False,
        model_identity=model_identity(cfg),
        policy=policy,
        prospective_policy_sha256=digest(policy),
        prospective_cell_ids=["awake", "asleep"],
        development_recording_sha256=["c" * 64],
        domain=dict(
            road="straight_root",
            traffic="source_bound_fixed_lane_current_desired_idm",
            startup="standing_camera_priming",
            minimum_speed_mps=6.0,
            maximum_speed_mps=13.0,
            maximum_actor_desired_mps=15.0,
        ),
        cells=[
            dict(
                id=mode,
                regime=mode,
                status="PASS",
                envelope_violations=0,
                physical_source_pass=True,
                scored_future_points=1000,
                recording_sha256=letter * 64,
                scored_roles=["executed_keep", "executed_commit", "executed_continuation"],
            )
            for mode, letter in [("awake", "a"), ("asleep", "b")]
        ],
    )
    runtime.qualification_packet = json.dumps(packet)
    runtime.qualification = verify_qualification(runtime.qualification_packet.encode(), cfg)
    admitted = runtime.admission(o, obs, g, b, reference, fv, True)
    assert runtime.assessment["result"] == "pass", runtime.assessment
    from av_stack.lane_change_reference import LaneChangePath

    path = LaneChangePath(**runtime.assessment["path"])
    job = runtime.snapshot(
        o,
        admitted,
        SimpleNamespace(state="changing", reason="committed", path=path),
        g,
        b,
        runtime.preview_first_control(o, g, b, reference, fv),
    )
    prediction = calculate_snapshot(pickle.dumps(job))
    raw = json.dumps(prediction).encode()
    directory = tmp_path / "source.coordination"
    directory.mkdir()
    (directory / "commit.json").write_bytes(raw)
    # The reader must never unpickle even a hash-matching input artifact.
    (directory / "commit.pickle").write_bytes(b"deliberately not a pickle")
    ref = dict(
        state="shadow",
        delivery_kind="bounded_background_snapshot",
        source_time_s=obs.t,
        recorded_time_s=10.2,
        source_recording_frame=0,
        source_unity_frame_count=300,
        role="executed_commit",
        command_authority=False,
        qualified_for_admission=False,
        artifact_relative_path="source.coordination/commit.json",
        artifact_sha256=sha256(raw).hexdigest(),
        input_relative_path="source.coordination/commit.pickle",
        input_sha256=sha256(b"deliberately not a pickle").hexdigest(),
    )
    rows = [
        dict(r.last_intent, coordination_decision=runtime.assessment),
        dict(coordination_prediction=ref),
    ]
    cfg["track"] = dict(route_topology=r.snapshot(), connected_source_yaml=r.track_yaml_source)
    filename = tmp_path / "source.h5"
    with h5py.File(filename, "w") as f:
        for key, value in {
            "meta/runtime_config_json": [json.dumps(cfg)],
            "control/lane_feedback_json": [
                json.dumps(dict(o._camera_lane_snapshot, road_id="main"))
            ],
            "vehicle/unity_frame_count": [300],
            "vehicle/speed": [12.0],
            "vehicle/traffic_actor_station_m": [b["trafficActorStationM"]],
            "vehicle/traffic_actor_speed_mps": [b["trafficActorSpeedMps"]],
            "ground_truth/lane_count": [3],
            "control/throttle": [prediction["trace"][0]["throttle"]],
            "control/brake": [prediction["trace"][0]["brake"]],
        }.items():
            f.create_dataset(key, data=value)
    event = dict(
        frame=0, **{"from": 1, "to": 2}, length_m=path.length_m, lane_width_m=float(np.float32(np.float32(10.8) / np.float32(3)))
    )
    try:
        yield filename, event, rows, directory
    finally:
        r.close()


def test_original_source_and_prediction_replay_without_unpickling(recording):
    filename, event, rows, _ = recording
    with h5py.File(filename, "r") as f:
        result = replay_commit(f, event, rows)
    assert result == rows[0]["coordination_decision"]["primary"]["metrics"]["target_lane_time_s"]
    assert result <= 5.5


@pytest.mark.parametrize(
    "fault", ["hash", "preview", "time", "native_actor", "native_frame", "actual_command", "path"]
)
def test_telemetry_flags_cannot_cover_missing_or_inconsistent_evidence(recording, fault):
    filename, event, rows, directory = recording
    if fault == "hash":
        (directory / "commit.pickle").write_bytes(b"changed")
    elif fault == "preview":
        rows[0]["coordination_decision"]["first_control"]["final_target_mps"] += 0.1
    elif fault == "time":
        rows[0]["coordination_decision"]["primary"]["metrics"]["target_lane_time_s"] += 0.2
    elif fault == "path":
        rows[0]["coordination_decision"]["path"]["length_m"] += 0.1
    else:
        with h5py.File(filename, "r+") as f:
            if fault == "native_actor":
                f["vehicle/traffic_actor_station_m"][0, 0] += 1.0
            elif fault == "native_frame":
                f["vehicle/unity_frame_count"][0] = 301
            else:
                f["control/throttle"][0] += 0.01
    with h5py.File(filename, "r") as f:
        with pytest.raises(ValueError):
            replay_commit(f, event, rows)


@pytest.mark.parametrize("direction", [-1., 1.])
def test_even_one_native_width_ulp_of_corruption_is_rejected(recording, direction):
    filename, event, rows, _ = recording
    expected = np.float32(np.float32(10.8) / np.float32(3))
    assert expected != np.float32(3.6)
    event["lane_width_m"] = float(np.nextafter(expected, np.float32(direction * np.inf)))
    with h5py.File(filename, "r") as f:
        with pytest.raises(ValueError, match="lane frame"):
            replay_commit(f, event, rows)
