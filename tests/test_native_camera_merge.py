"""Camera covariance, native source binding and conservative forecast controls."""
from copy import deepcopy
import itertools
import json
import math

import numpy as np
import pytest

from av_stack.config import load_config
from av_stack.native_merge_shadow import NativeCameraMergeShadow, native_view
from av_stack.road_network import RoadNetwork
from perception.merge_uncertainty import camera_envelope
from tests.test_merge_planner import make_planner, own, traffic
from tests.test_route_topology import track
from behavior.merge_planner import MergeActor


def native_case():
    network = RoadNetwork.from_track(track())

    def vec(v):
        return dict(zip(("x", "y", "z"), map(float, v)))

    def body(name, native_id, lane, s, v):
        x = (lane - 1) * 3.6 if lane >= 0 else 0.0
        position = [x, 0.3, s]
        size = [1.9, 1.5, 4.43]
        center = [0.0, 0.75, 0.0]
        corners = [
            vec(np.array(position) + center + np.array(sign) * np.array(size) / 2)
            for sign in itertools.product((-1, 1), repeat=3)
        ]
        return dict(
            id=name,
            native_instance_id=native_id,
            road_id="main",
            lane_index=lane,
            valid=True,
            root_path_bound=True,
            state_physics_time_s=10.0,
            position=vec(position),
            velocity=vec([0.0, 0.0, v]),
            gravity_up_body=vec([0.0, 1.0, 0.0]),
            box_center_local=vec(center),
            box_size_local=vec(size),
            lossy_scale=vec([1.0, 1.0, 1.0]),
            world_corners=corners,
            heading_world_right_rad=0.0,
            profile_speed_mps=v,
            rotation=dict(x=0, y=0, z=0, w=1),
        )

    clock = dict(
        schema="unity_physics_clock_v1",
        source_kind="vehicle",
        source_frame_id=-1,
        unity_frame_count=500,
        simulation_time_s=10.01,
        physics_time_s=10.0,
        fixed_delta_time_s=0.02,
        in_fixed_step=False,
        interpolation_mode=0,
        direct_body_attachment=True,
        ground_truth_mode=False,
        body_is_kinematic=False,
        pose_clock_supported=True,
    )
    packet = dict(
        schema_version="native_world_observations_v1",
        track_sha256="a" * 64,
        map_sha256=network.source_sha256,
        root_road_id="main",
        physics_clock_json=json.dumps(clock),
        batch_id=0,
        unity_frame_count=500,
        expected_actor_count=3,
        observed_actor_count=3,
        registry_complete=True,
        epochs_match=True,
        command_authority=False,
        physical_merge_qualified=False,
        scene_actor_ids=[101, 102, 103],
        own_scalar_horizontal_speed_mps=12.0,
        own=body("ego", 10, -1, 350, 12),
        actors=[
            body("actor:101", 11, 2, 600, 12),
            body("actor:102", 12, 2, 100, 12),
            body("actor:103", 13, 0, 800, 9),
        ],
    )
    feedback = dict(
        schema_version="camera_lane_estimate_v1",
        effective_source="camera_lane_map_context",
        local_candidate_eligible=True,
        input_physics_time_s=10.0,
        observation_time_s=9.95,
        observation_frame_id=42,
        observation_chart_road_id="main",
        road_id="main",
        mean=[350.0, 0.0, 0.0, 0.0],
        covariance=np.diag([1e-6, 1e-4, 1e-6, 1e-4]).tolist(),
        position_bound_3sigma_m=0.03,
        heading_displacement_bound_3sigma_m=0.05,
        clearance_with_delivery_3sigma_m=0.15,
        delivery_uncertainty_m=0.035,
        state=dict(
            time_s=10.0,
            observation_time_s=9.95,
            observation_frame_id=42,
            course_observable=True,
            capture_alignment_verified=True,
            clearance_budget_met=True,
            road_offset_right_m=0.0,
            lateral_velocity_body_left_mps=0.0,
        ),
    )
    config = load_config("config/acc_highway.yaml")
    runtime = NativeCameraMergeShadow(
        network, config, track_sha256="a" * 64, expected_actors=3, posted_limit_mps=15
    )
    return network, packet, feedback, runtime


def envelope(feedback, network):
    return camera_envelope(
        feedback,
        network,
        speed_mps=12.0,
        body_bounds_m=[0.95, 1.5, 2.215],
        gravity_up_body=[0, 1, 0],
        max_age_s=0.2,
        map_margin_m=0.02,
    )


def test_native_camera_positive_preserves_nonzero_full_covariance_and_has_no_authority():
    _, packet, feedback, runtime = native_case()
    row = runtime.observe(packet, feedback)
    assert row["native_source_valid"] and row["advisory"]["gap_clear"], row
    assert row["advisory"]["state"] == "ready"
    assert row["observation"]["station_uncertainty_m"] > 0.0029
    assert (
        row["observation"]["speed_uncertainty_mps"] > 0
        and row["observation"]["footprint_extra_m"] > 0
    )
    assert np.array_equal(row["camera_envelope"]["covariance"], feedback["covariance"])
    assert row["camera_envelope"]["observation_frame_id"] == 42
    assert not row["command_authority"] and not row["physical_merge_qualified"]
    assert not row["advisory"]["safe_hold_feasible"]


def test_covariance_contour_is_contained_by_the_independent_course_speed_bounds():
    network, _, feedback, _ = native_case()
    p = np.array(feedback["covariance"])
    p[2, 3] = p[3, 2] = 0.5e-5
    feedback["covariance"] = p.tolist()
    result = envelope(feedback, network)
    rng = np.random.default_rng(54)
    for _ in range(500):
        direction = rng.normal(size=4)
        direction /= np.linalg.norm(direction)
        delta = 3 * np.linalg.cholesky(p) @ direction
        actual = 12 * math.cos(delta[2] - math.asin(delta[3] / 12))
        assert abs(actual - result.speed_mps) <= result.speed_uncertainty_mps + 1e-12
        assert abs(delta[0]) <= result.station_uncertainty_m + 1e-12
    assert result.covariance[2][3] == p[2, 3]


@pytest.mark.parametrize(
    "change",
    [
        "stale",
        "future",
        "wrong_image",
        "wrong_clock",
        "wrong_source",
        "non_psd",
        "mean_boolean",
        "reported_bound",
        "straddling",
    ],
)
def test_bad_camera_sources_never_become_advice(change):
    _, packet, feedback, runtime = native_case()
    if change == "stale":
        feedback["observation_time_s"] = 9.0
    elif change == "future":
        feedback["observation_time_s"] = 10.01
    elif change == "wrong_image":
        feedback["state"]["observation_frame_id"] = 43
    elif change == "wrong_clock":
        feedback["input_physics_time_s"] = 10.02
    elif change == "wrong_source":
        feedback["effective_source"] = "lane_model"
    elif change == "non_psd":
        feedback["covariance"][2][2] = -1
    elif change == "mean_boolean":
        feedback["mean"][0] = True
    elif change == "reported_bound":
        feedback["position_bound_3sigma_m"] = 0.001
    else:
        feedback["mean"][1] = 1.7
        feedback["state"]["road_offset_right_m"] = 1.7
    row = runtime.observe(packet, feedback)
    assert not row["advisory"]["gap_clear"] and row["advisory"]["state"] == "unavailable"


@pytest.mark.parametrize(
    "change",
    [
        "omitted",
        "extra_scene",
        "wrong_map",
        "stale_actor",
        "corner_missing",
        "duplicate_id",
        "missing_rear",
        "bad_own_clock",
    ],
)
def test_native_capture_contract_requires_the_complete_original_registry(change):
    network, packet, _, _ = native_case()
    if change == "omitted":
        packet["actors"].pop()
    elif change == "extra_scene":
        packet["scene_actor_ids"].append(104)
    elif change == "wrong_map":
        packet["map_sha256"] = "b" * 64
    elif change == "stale_actor":
        packet["actors"][0]["state_physics_time_s"] = 9.98
    elif change == "corner_missing":
        packet["actors"][0]["world_corners"].pop()
    elif change == "duplicate_id":
        packet["actors"][1]["id"] = packet["actors"][0]["id"]
    elif change == "missing_rear":
        packet["registry_complete"] = False
    else:
        clock = json.loads(packet["physics_clock_json"])
        clock["pose_clock_supported"] = False
        packet["physics_clock_json"] = json.dumps(clock)
    with pytest.raises(ValueError):
        native_view(packet, network, track_sha256="a" * 64, expected_actors=3)


def test_truth_pose_changes_cannot_repair_or_replace_the_camera_mean():
    _, packet, feedback, runtime = native_case()
    baseline = runtime.observe(packet, feedback)
    shifted = deepcopy(packet)
    shifted["own"]["position"]["z"] += 100
    for corner in shifted["own"]["world_corners"]:
        corner["z"] += 100
    changed = runtime.observe(shifted, feedback)
    assert (
        changed["advisory"] == baseline["advisory"]
        and changed["observation"] == baseline["observation"]
    )


def test_offset_actor_collider_is_enclosed_about_its_forecast_origin():
    _, packet, feedback, runtime = native_case()
    actor = packet["actors"][0]
    actor["box_center_local"]["z"] += 1.0
    for corner in actor["world_corners"]:
        corner["z"] += 1.0
    result = runtime.observe(packet, feedback)
    assert result["advisory"]["gap_clear"], result
    planned = next(a for a in result["actors"] if a["id"] == actor["id"])
    for corner in actor["world_corners"]:
        assert abs(corner["z"] - planned["station_m"]) <= planned["length_m"] / 2


def test_an_actor_in_another_lane_cannot_drift_into_the_proposed_gap():
    _, packet, feedback, runtime = native_case()
    assert runtime.observe(packet, feedback)["advisory"]["gap_clear"]
    packet["actors"][2]["velocity"]["x"] = 2.0
    result = runtime.observe(packet, feedback)
    assert not result["advisory"]["gap_clear"]
    assert "lateral forecast" in result["advisory"]["reason"]


@pytest.mark.parametrize("bound", [0.1, 1.0, 5.0, 20.0, 100.0])
def test_own_uncertainty_can_only_reduce_a_fixed_candidate_gap(bound):
    planner, *_ = make_planner()
    snapshot = traffic(MergeActor("front", 140, 12))
    exact = planner.evaluate(own(), snapshot)
    planner, *_ = make_planner()
    uncertain = own(
        station_uncertainty_m=bound, uncertainty_model="camera_current_3sigma_ideal_profile"
    )
    result = planner.evaluate(uncertain, snapshot)
    if result.gap_clear:
        assert result.minimum_gap_m <= exact.minimum_gap_m
    if bound == 100:
        assert not result.gap_clear and not result.safe_hold_feasible


def test_large_speed_error_refuses_a_nominally_safe_following_gap():
    planner, *_ = make_planner()
    snapshot = traffic(MergeActor("rear", 50, 12))
    assert planner.evaluate(own(), snapshot).gap_clear
    planner, *_ = make_planner()
    result = planner.evaluate(
        own(speed_uncertainty_mps=5, uncertainty_model="camera_current_3sigma_ideal_profile"),
        snapshot,
    )
    assert not result.gap_clear and result.reason == "uncertain_hold_unqualified"


@pytest.mark.parametrize(
    "changes",
    [
        {"station_uncertainty_m": -1},
        {"speed_uncertainty_mps": math.nan},
        {"footprint_extra_m": True},
        {"station_uncertainty_m": 1},
        {"uncertainty_model": "unknown"},
    ],
)
def test_untyped_or_unmodeled_uncertainty_fails_closed(changes):
    planner, *_ = make_planner()
    result = planner.evaluate(own(**changes), traffic())
    assert result.state == "unavailable" and not result.safe_hold_feasible
