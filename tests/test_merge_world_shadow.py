"""Independent world projection, refusal, source-age and replay contracts."""
from copy import deepcopy
import json
import math
from pathlib import Path

import h5py
import numpy as np
import pytest

from av_stack.merge_shadow import encoded, project_body
from av_stack.road_network import RoadNetwork
from tests.test_route_topology import track as legacy_track
from tools.merge_shadow_validation import (
    build_shadow,
    decode,
    run_acceptance,
    verify_trace,
    write_trace,
)

FIXTURE = Path(__file__).parent / "fixtures/o4_merge_world_shadow.json"
CONTRACT = json.loads(FIXTURE.read_text())


def sample(case=0):
    return deepcopy(CONTRACT["cases"][case]["input"])


@pytest.mark.parametrize("case", CONTRACT["cases"], ids=lambda case: case["id"])
def test_fixed_world_input_acceptance(case):
    runtime = build_shadow(CONTRACT)
    row = runtime.observe(case["input"]["packet"], case["input"]["now_s"])
    assert all(row["advisory"].get(k) == v for k, v in case["expect"].items())
    assert not row["command_authority"] and not row["physical_merge_qualified"]
    assert not row["acquisition_qualified"]
    encoded(row)


def test_common_coordinates_do_not_claim_source_body_is_on_the_target_road():
    item = sample()
    row = build_shadow(CONTRACT).observe(item["packet"], item["now_s"])
    own = row["own_projection"]
    assert own["declared"]["road_id"] == "ramp"
    assert "road_id" not in own["common"] and "lane_id" not in own["common"]
    assert own["common"]["frame_road_id"] == "main"
    assert own["common"]["station_m"] == pytest.approx(220)
    assert own["common"]["lateral_m"] == pytest.approx(3.6)
    assert own["declared"]["station_m"] == pytest.approx(220 - 202.2238170271267)
    assert own["common"]["station_speed_mps"] == pytest.approx(12)


def test_a_known_empty_gap_at_the_window_is_ready_in_shadow_only():
    item = sample(2)
    item["packet"]["actors"] = []
    row = build_shadow(CONTRACT).observe(item["packet"], item["now_s"])
    assert row["advisory"]["state"] == "ready" and row["advisory"]["gap_clear"]
    assert not row["advisory"]["command_authority"] and not row["acquisition_qualified"]


@pytest.mark.parametrize("degrees", [-71, 37, 145])
def test_rigid_world_transform_preserves_projection_and_useful_advice(degrees):
    contract, item = deepcopy(CONTRACT), sample()
    theta = math.radians(degrees)
    c, s = math.cos(theta), math.sin(theta)
    contract["track"].update(start_x=17, start_z=-25, start_heading_deg=degrees)
    item["packet"]["map_sha256"] = RoadNetwork.from_track(contract["track"]).source_sha256
    for body in [item["packet"]["own"], *item["packet"]["actors"]]:
        x, y, z = body["position_m"]
        body["position_m"] = [17 + c * x + s * z, y, -25 - s * x + c * z]
        x, y, z = body["velocity_mps"]
        body["velocity_mps"] = [c * x + s * z, y, -s * x + c * z]
        body["heading_rad"] += theta
    row = build_shadow(contract).observe(item["packet"], item["now_s"])
    assert row["advisory"]["state"] == "approach", row["advisory"]
    own = row["own_projection"]["common"]
    assert own["station_m"] == pytest.approx(220, abs=1e-9)
    assert own["lateral_m"] == pytest.approx(3.6, abs=1e-9)
    assert own["station_speed_mps"] == pytest.approx(12)
    assert row["advisory"]["speed_constraint_mps"] == 12


def test_curved_frenet_velocity_matches_independent_world_finite_differences():
    network = RoadNetwork.from_track(legacy_track())
    curve = network.curves["main"]
    station, lateral = 1100.0, 0.2
    frame = curve.frame(station)
    velocity = frame.tangent * (1 + frame.curvature_left_per_m * lateral) * 12 + frame.right * 0.05
    body = sample()["packet"]["own"]
    body.update(
        road_id="main",
        lane_id="main/lane/1",
        position_m=curve.world_point(station, lateral).tolist(),
        velocity_mps=velocity.tolist(),
        heading_rad=frame.heading_right_rad,
    )
    projected = project_body(network, body, "main", (1005, 1200))
    h = 1e-4
    plus = curve.project(np.array(body["position_m"]) + velocity * h, (1005, 1200))
    minus = curve.project(np.array(body["position_m"]) - velocity * h, (1005, 1200))
    assert projected.station_speed_mps == pytest.approx((plus[0] - minus[0]) / (2 * h), abs=1e-7)
    assert projected.lateral_speed_mps == pytest.approx((plus[1] - minus[1]) / (2 * h), abs=1e-7)
    assert projected.station_speed_mps == pytest.approx(12)


def test_overlapping_old_contract_ramp_cannot_become_an_adjacent_corridor():
    contract = deepcopy(CONTRACT)
    contract["track"] = legacy_track()
    contract["geometry"].update(
        connection_id="merge_1", target_road_id="main", start_m=320, end_m=400, hold_m=395
    )
    with pytest.raises(ValueError, match="distinct adjacent"):
        build_shadow(contract)


@pytest.mark.parametrize(
    "field,value",
    [
        ("length_m", 0),
        ("length_m", True),
        ("width_m", 0),
        ("position_m", [0, 0]),
        ("position_m", [3.6, 1, 220]),
        ("velocity_mps", [0, 1, 12]),
        ("id", ""),
        ("lane_id", "main/l0"),
        ("position_uncertainty_m", -0.01),
        ("speed_uncertainty_mps", 0.01),
        ("heading_uncertainty_rad", 0.01),
    ],
)
def test_invalid_own_geometry_or_uncertainty_has_no_holding_claim(field, value):
    item = sample()
    item["packet"]["own"][field] = value
    result = build_shadow(CONTRACT).observe(item["packet"], item["now_s"])["advisory"]
    assert result["state"] == "unavailable" and not result["gap_clear"]
    assert not result["safe_hold_feasible"]


def test_original_epoch_is_not_refreshed_by_reuse():
    runtime = build_shadow(CONTRACT)
    item = sample()
    first = runtime.observe(item["packet"], 10.05)
    assert first["advisory"]["state"] == "approach"
    assert first["observed_time_s"] == 10 and first["input_age_s"] == pytest.approx(0.05)
    assert first["advisory"]["traffic_age_s"] == pytest.approx(0.05)
    assert runtime.observe(item["packet"], 10.3)["advisory"]["state"] == "unavailable"


def test_conflicting_world_epoch_or_reused_batch_identity_is_unavailable():
    runtime = build_shadow(CONTRACT)
    item = sample()
    assert runtime.observe(item["packet"], 10)["advisory"]["gap_clear"]
    changed = deepcopy(item["packet"])
    changed["actors"][0]["position_m"][2] += 1
    assert runtime.observe(changed, 10)["advisory"]["state"] == "unavailable"
    later = deepcopy(CONTRACT["ordered_stream"][1])
    later["packet"]["batch_id"] = 0
    assert runtime.observe(later["packet"], later["now_s"])["advisory"]["state"] == "unavailable"


def test_future_forecast_must_stay_in_declared_straight_map_support():
    item = sample()
    item["packet"]["actors"][0]["position_m"][2] = 980
    row = build_shadow(CONTRACT).observe(item["packet"], 10)
    assert row["advisory"]["state"] == "unavailable"
    assert "map support" in row["advisory"]["reason"]


def test_input_data_and_shared_planner_are_not_command_channels():
    item = sample()
    before = deepcopy(item)
    runtime = build_shadow(CONTRACT)
    row = runtime.observe(item["packet"], 10)
    assert item == before and not row["advisory"]["command_authority"]
    item["packet"]["command_authority"] = True
    assert runtime.observe(item["packet"], 10)["advisory"]["state"] == "unavailable"


def test_shadow_trace_replays_every_original_input(tmp_path):
    path = tmp_path / "shadow.h5"
    rows = write_trace(CONTRACT, CONTRACT["ordered_stream"], path)
    assert all(row["advisory"]["state"] == "approach" for row in rows)
    assert verify_trace(path)["rows"] == 4
    with pytest.raises(FileExistsError):
        write_trace(CONTRACT, CONTRACT["ordered_stream"], path)


@pytest.mark.parametrize(
    "tamper", ["input", "output", "timestamp", "contract", "source", "authority", "alignment"]
)
def test_shadow_tampering_is_detected(tmp_path, tamper):
    path = tmp_path / "tampered.h5"
    write_trace(CONTRACT, CONTRACT["ordered_stream"], path)
    with h5py.File(path, "r+") as trace:
        if tamper == "input":
            row = decode(trace["input/row_json"][0])
            row["packet"]["own"]["position_m"][2] += 1
            trace["input/row_json"][0] = encoded(row)
        elif tamper == "output":
            row = decode(trace["output/row_json"][0])
            row["advisory"]["gap_clear"] = False
            trace["output/row_json"][0] = encoded(row)
        elif tamper == "timestamp":
            trace["decision_time_s"][0] = 10.01
        elif tamper == "contract":
            trace.attrs["contract_sha256"] = "0" * 64
        elif tamper == "source":
            trace.attrs["source_sha256_json"] = "{}"
        elif tamper == "authority":
            trace.attrs["command_authority"] = True
        else:
            del trace["decision_time_s"]
            trace.create_dataset("decision_time_s", data=[10.0])
    with pytest.raises(ValueError):
        verify_trace(path)


def test_duplicate_json_fields_are_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        decode('{"now_s":10,"now_s":11}')


@pytest.mark.parametrize("change", ["own_identity", "actor_dimensions"])
def test_persistent_body_identity_cannot_change_silently(change):
    runtime = build_shadow(CONTRACT)
    item = sample()
    assert runtime.observe(item["packet"], 10)["advisory"]["gap_clear"]
    packet = deepcopy(item["packet"])
    packet["batch_id"] += 1
    packet["unity_frame_count"] += 1
    clock = json.loads(packet["physics_clock_json"])
    clock.update(physics_time_s=10.05, simulation_time_s=10.07, unity_frame_count=501)
    packet["physics_clock_json"] = json.dumps(clock)
    if change == "own_identity":
        packet["own"]["id"] = "other_ego"
    else:
        packet["actors"][0]["length_m"] = 5.0
    row = runtime.observe(packet, 10.05)
    assert row["advisory"]["state"] == "unavailable"
    assert "identity" in row["advisory"]["reason"]


@pytest.mark.parametrize("window", [(0, 270), (0, 100)])
def test_a_bend_or_short_ramp_interval_cannot_be_approximated_as_supported(window):
    contract = deepcopy(CONTRACT)
    contract["source_window"] = window
    with pytest.raises(ValueError):
        build_shadow(contract)


def test_nearest_gap_arrays_cannot_substitute_for_world_observations():
    row = build_shadow(CONTRACT).observe(dict(gtLaneLeaderGapM=[-1], gtLaneFollowerGapM=[-1]), 10)
    assert row["advisory"]["state"] == "unavailable"


@pytest.mark.parametrize(
    "road,boundary,start,end",
    [
        ("main", "main/b1", 330, 350),
        ("ramp", "ramp/b0", 125, 150),
        ("main", "main/b1", 441, 442),
    ],
)
def test_mapped_no_cross_areas_include_the_full_body_envelope(road, boundary, start, end):
    contract = deepcopy(CONTRACT)
    contract["track"]["route_topology"]["no_cross_areas"] = [
        dict(id="blocked", road=road, start_m=start, end_m=end, boundary_ids=[boundary])
    ]
    with pytest.raises(ValueError, match="no-cross"):
        build_shadow(contract)


def test_missing_permission_is_not_implicitly_granted():
    contract = deepcopy(CONTRACT)
    del contract["geometry"]["permitted"]
    with pytest.raises(ValueError, match="permission"):
        build_shadow(contract)


def test_explicit_denied_permission_prevents_a_clear_empty_gap():
    contract = deepcopy(CONTRACT)
    contract["geometry"]["permitted"] = False
    runtime = build_shadow(contract)
    item = sample()
    row = runtime.observe(item["packet"], 10)
    assert row["advisory"]["state"] == "wait" and not row["advisory"]["gap_clear"]


@pytest.mark.parametrize(
    "inputs", [[], [{"now_s": True, "packet": {}}], [{"now_s": "10", "packet": {}}]]
)
def test_untyped_recording_times_are_refused_before_creation(tmp_path, inputs):
    path = tmp_path / "invalid.h5"
    with pytest.raises(ValueError):
        write_trace(CONTRACT, inputs, path)
    assert not path.exists()


def test_fixed_pack_writes_separate_replayable_evidence(tmp_path):
    report = run_acceptance(FIXTURE, tmp_path / "pack")
    assert report["status"] == "PASS" and report["passed"] == 16
    assert report["ordered_stream"]["rows"] == 4
