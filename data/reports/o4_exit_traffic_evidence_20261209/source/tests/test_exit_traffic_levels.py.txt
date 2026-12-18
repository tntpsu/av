"""A dense label needs nearby reactive traffic, not a large configured list."""
import json

import numpy as np
import pytest
import yaml

from tools.exit_traffic import ROOT, REGISTRY, grade_density


def evidence(level="moderate"):
    registry = json.loads(REGISTRY.read_text())
    settings = registry["levels"][level]
    n = settings["actor_count"]
    per_lane = n // 3
    offsets = np.array([-80, -40, 40, 80] if n == 12 else [-100, -75, -50, -25, 25, 50, 75, 100])
    t = np.arange(0, 20, 0.05)
    own = 300 + 9 * t
    shape = (len(t), n)
    actors = dict(
        traffic_actor_station_m=own[:, None] + np.tile(offsets, 3),
        traffic_actor_reaction=np.ones(shape),
        traffic_actor_speed_mps=np.full(shape, 9.0),
        traffic_actor_desired_speed_mps=np.full(shape, 12.0),
        traffic_actor_idm_accel_mps2=np.full(shape, -0.2),
        traffic_actor_leader_gap_m=np.full(shape, 30.0),
        traffic_actor_leader_kind=np.ones(shape),
    )
    return t, own, np.full(len(t), 9.0), actors, np.repeat(np.arange(3), per_lane), settings


@pytest.mark.parametrize("level", ["moderate", "heavy"])
def test_nearby_interacting_traffic_meets_its_level(level):
    result = grade_density(*evidence(level))
    assert result["status"] == "PASS", result
    assert result["responding_actors"] == result["actor_count"]


def test_many_distant_cars_cannot_be_called_heavy_traffic():
    args = list(evidence("heavy"))
    args[3]["traffic_actor_station_m"] += 500
    result = grade_density(*args)
    assert "traffic_not_sufficiently_nearby" in result["failures"]


def test_decorative_reaction_flags_without_an_actual_response_do_not_pass():
    args = list(evidence())
    args[3]["traffic_actor_speed_mps"][:] = 12
    args[3]["traffic_actor_idm_accel_mps2"][:] = 0
    assert "reactive_actor_interaction_not_exercised" in grade_density(*args)["failures"]


def test_positive_insertion_needs_a_follower_to_react_to_ego():
    args = list(evidence())
    assert (
        "follower_response_to_ego_not_exercised"
        in grade_density(*args, ego_response=True)["failures"]
    )
    args[3]["traffic_actor_leader_kind"][:, 0] = 2
    assert grade_density(*args, ego_response=True)["status"] == "PASS"


def test_forcing_a_follower_to_brake_hard_fails_even_with_dense_traffic():
    args = list(evidence())
    args[3]["traffic_actor_leader_kind"][:, 0] = 2
    args[3]["traffic_actor_idm_accel_mps2"][:, 0] = -4
    assert "ego_forced_actor_hard_braking" in grade_density(*args)["failures"]


def test_cars_in_only_two_lanes_cannot_pass_the_three_lane_coverage_claim():
    args = list(evidence())
    args[4][args[4] == 2] = 1
    assert "nearby_traffic_not_in_all_lanes" in grade_density(*args)["failures"]


def test_duplicate_actor_stations_in_one_lane_fail_body_separation():
    args = list(evidence())
    args[3]["traffic_actor_station_m"][:, 1] = args[3]["traffic_actor_station_m"][:, 0]
    assert "actor_body_overlap_under_station_bound" in grade_density(*args)["failures"]


@pytest.mark.parametrize("kind", ["truncated", "nan", "backward_clock", "missing"])
def test_incomplete_or_conflicting_input_is_unavailable(kind):
    args = list(evidence())
    if kind == "truncated":
        args[3]["traffic_actor_speed_mps"] = args[3]["traffic_actor_speed_mps"][:, :4]
    elif kind == "nan":
        args[3]["traffic_actor_station_m"][20, 6] = np.nan
    elif kind == "backward_clock":
        args[0][20] = -1
    else:
        del args[3]["traffic_actor_leader_kind"]
    with pytest.raises((ValueError, KeyError)):
        grade_density(*args)


def test_post_handoff_chart_coordinates_cannot_supply_preparation_density():
    args = list(evidence())
    args[1][200:] = 800 + np.arange(len(args[1]) - 200)
    args[3]["traffic_actor_station_m"][:200] += 500
    assert "traffic_not_sufficiently_nearby" in grade_density(*args)["failures"]


def test_registered_scenes_use_real_rolling_gaps_and_existing_reactive_defaults():
    registry = json.loads(REGISTRY.read_text())
    for case in registry["cases"]:
        if case["level"] == "light":
            continue
        track = yaml.safe_load((ROOT / case["track"]).read_text())
        actors = track["traffic_actors"]
        assert len(actors) == registry["levels"][case["level"]]["actor_count"]
        assert track["ego_initial_speed_mps"] == 0
        assert all(a["speed_profile"]["speed_mps"] == 0 for a in actors)
        assert all(a["speed_profile"]["accel_mps2"] == 2 for a in actors)
        assert {a["lane"] for a in actors} == {0, 1, 2}
        assert all(a["reaction"] == "idm" and "idm" not in a for a in actors)
        own_lane = track["ego_lane"]
        assert min(abs(a["start_distance_m"] - 300) for a in actors if a["lane"] == own_lane) >= 25
        for lane in range(3):
            s = sorted(a["start_distance_m"] for a in actors if a["lane"] == lane)
            assert min(np.diff(s)) >= 25
