"""Future observations grade an executed forecast; they cannot create one."""
import hashlib
import json

import h5py
import numpy as np
import pytest

from tests.test_physics_clock import snapshot
from tools.coordinated_prediction_validation import analyze
from tests import test_exit_runtime as exit_helpers
from av_stack.road_network import RoadNetwork
import yaml
from copy import deepcopy

assets = exit_helpers.assets


def recording(path, role):
    times = [10.0, 10.1, 10.2]
    points = [
        dict(
            time_s=t,
            station_m=100 + 8 * t + 0.5,
            speed_mps=8.0,
            actors=[dict(id="traffic/0", station_m=150 + 7 * t, speed_mps=7.0)],
        )
        for t in (0.0, 0.1, 0.2)
    ]
    forecast = dict(
        state="shadow",
        source_time_s=10.0,
        role=role,
        command_authority=False,
        qualified_for_admission=False,
        trace=points,
    )
    rows = [
        dict(state="prepare_exit", coordination_prediction=forecast),
        dict(state="prepare_exit"),
        dict(state="prepare_exit"),
    ]
    with h5py.File(path, "w") as f:
        f["vehicle/unity_frame_count"] = [300, 301, 302]
        f["vehicle/physics_clock_json"] = [
            snapshot("vehicle", -1, 300 + i, t) for i, t in enumerate(times)
        ]
        f["vehicle/gt_station_projection_ego"] = [1] * 3
        f["vehicle/gt_station_m"] = [100 + 8 * (t - 10) for t in times]
        f["vehicle/speed"] = [8.0] * 3
        f["vehicle/traffic_actor_station_m"] = [[150 + 7 * (t - 10)] for t in times]
        f["vehicle/traffic_actor_speed_mps"] = [[7.0]] * 3
        f["control/route_intent_json"] = [json.dumps(r) for r in rows]
        f["control/lane_feedback_json"] = [
            json.dumps(dict(road_id="main", local_candidate_eligible=True))
        ] * 3


def test_counterfactual_is_never_scored_as_executed(tmp_path):
    p = tmp_path / "source.h5"
    recording(p, "counterfactual_commit_now")
    r = analyze(p, tmp_path / "out")
    assert r["scored_future_points"] == 0
    assert r["forecasts"][0]["reason"] == "hypothetical_path_not_executed"
    assert r["qualified_for_admission"] is False


def test_native_future_values_are_used_only_for_error_statistics(tmp_path):
    p = tmp_path / "source.h5"
    recording(p, "executed_commit")
    before = hashlib.sha256(p.read_bytes()).hexdigest()
    r = analyze(p, tmp_path / "out")
    assert r["scored_future_points"] == 2
    assert r["horizon_bands"]["to_1s"]["station_error_m"]["maximum_abs"] == pytest.approx(0.5)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == before == r["source_sha256"]
    assert r["qualified_for_admission"] is False and r["status"] == "OBSERVED"
    with pytest.raises(ValueError):
        analyze(p, tmp_path / "out")


def test_source_bound_body_pose_is_the_station_truth_on_the_physics_clock(tmp_path, assets):
    p = tmp_path / "body.h5"
    recording(p, "executed_commit")
    cfg = deepcopy(assets[0])
    source = assets[1].read_text()
    network = RoadNetwork.from_track(yaml.safe_load(source))
    root = network.curves["main"]
    cfg["track"] = dict(route_topology=network.topology.snapshot(), connected_source_yaml=source)
    with h5py.File(p, "r+") as f:
        f["meta/runtime_config_json"] = [json.dumps(cfg)]
        f["vehicle/position"] = np.array(
            [root.world_point(100 + 8 * t, 0.0) for t in (0.0, 0.1, 0.2)]
        )
        f["vehicle/gt_station_m"][:] += 0.2
    report = analyze(p, tmp_path / "out")
    assert report["truth_basis"] == "native_body_position_in_source_bound_straight_root_chart"
    assert report["horizon_bands"]["to_1s"]["station_error_m"]["maximum_abs"] == pytest.approx(
        0.5, abs=1e-5
    )


def test_keep_prediction_is_censored_at_observed_commit_without_changing_input(tmp_path):
    p = tmp_path / "source.h5"
    recording(p, "executed_keep")
    with h5py.File(p, "r+") as f:
        rows = [json.loads(x) for x in f["control/route_intent_json"][:]]
        rows[-1].update(lane_change_reason="committed", maneuver_authorized=True)
        f["control/route_intent_json"][:] = [json.dumps(x) for x in rows]
    r = analyze(p, tmp_path / "out")
    assert r["scored_future_points"] == 1
    assert r["forecasts"][0]["outside_domain_points"] == 1


@pytest.mark.parametrize("fault", [None, "count", "extra", "missing"])
def test_minimum_recorder_width_does_not_create_an_extra_actor(tmp_path, fault):
    p = tmp_path / "padded.h5"
    recording(p, "executed_commit")
    with h5py.File(p, "r+") as f:
        for field in ("station_m", "speed_mps"):
            key = "vehicle/traffic_actor_" + field
            values = np.pad(f[key][:], ((0, 0), (0, 3)), constant_values=-1.0)
            if fault == "extra":
                values[:, 1] = 2.0
            if fault == "missing":
                values[:, 0] = -1.0
            del f[key]
            f[key] = values
        f["vehicle/traffic_actor_count"] = [1, 2 if fault == "count" else 1, 1]
    if fault:
        with pytest.raises(ValueError):
            analyze(p, tmp_path / "out")
    else:
        report = analyze(p, tmp_path / "out")
        assert report["scored_future_points"] == 2
        assert report["horizon_bands"]["to_1s"]["max_actor_station_error_m"]["maximum_abs"] < 1e-8


@pytest.mark.parametrize("fault", [None, "hash", "source_frame", "authority"])
def test_delayed_completion_is_graded_at_its_original_frame(tmp_path, fault):
    path = tmp_path / "source.h5"
    recording(path, "executed_commit")
    directory = path.with_suffix(".coordination")
    directory.mkdir()
    with h5py.File(path, "r+") as f:
        rows = [json.loads(x) for x in f["control/route_intent_json"][:]]
        prediction = rows[0].pop("coordination_prediction")
        prediction.update(source_recording_frame=0, source_unity_frame_count=300)
        raw = json.dumps(prediction).encode()
        (directory / "one.json").write_bytes(raw)
        (directory / "one.pickle").write_bytes(b"frozen-test-snapshot")
        reference = dict(
            state="shadow",
            delivery_kind="bounded_background_snapshot",
            source_time_s=10.0,
            recorded_time_s=10.2,
            source_recording_frame=0,
            source_unity_frame_count=300,
            role="executed_commit",
            command_authority=False,
            qualified_for_admission=False,
            artifact_relative_path="source.coordination/one.json",
            artifact_sha256=hashlib.sha256(raw).hexdigest(),
            input_relative_path="source.coordination/one.pickle",
            input_sha256=hashlib.sha256(b"frozen-test-snapshot").hexdigest(),
        )
        if fault == "hash":
            reference["artifact_sha256"] = "0" * 64
        elif fault == "source_frame":
            reference["source_recording_frame"] = 1
        elif fault == "authority":
            reference["qualified_for_admission"] = True
        rows[2]["coordination_prediction"] = reference
        f["control/route_intent_json"][:] = [json.dumps(x) for x in rows]
        feedback = [json.loads(x) for x in f["control/lane_feedback_json"][:]]
        feedback[0]["mean"] = [100.5, 0.0]
        f["control/lane_feedback_json"][:] = [json.dumps(x) for x in feedback]
    if fault:
        with pytest.raises(ValueError):
            analyze(path, tmp_path / "out")
    else:
        report = analyze(path, tmp_path / "out")
        assert report["forecasts"][0]["frame"] == 0
        assert report["scored_future_points"] == 2


def test_driver_source_tags_are_read_from_the_original_native_epoch(tmp_path):
    p = tmp_path / "source.h5"
    recording(p, "executed_keep")
    with h5py.File(p, "r+") as f:
        f["vehicle/lane_traffic_desired_speed_schema"] = [1, 0, 0]
        rows = [json.loads(x) for x in f["control/route_intent_json"][:]]
        rows[0]["coordination_prediction"]["source_desired_speed_schema"] = 1
        f["control/route_intent_json"][:] = [json.dumps(x) for x in rows]
    r = analyze(p, tmp_path / "out")
    forecast = r["forecasts"][0]
    assert forecast["source_desired_speed_schema"] == forecast["native_desired_speed_schema"] == 1
    assert forecast["frame"] == 0 and forecast["scored_points"] == 2
