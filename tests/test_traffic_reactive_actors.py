"""T-TRAFFIC-REACTIVE-ACTORS (2026-11-15): traffic actors follow with the production IDM, their scripted profile being the DESIRED speed.

Unity (TrackWaypointFollower.IdmAcceleration, AVBridge.UpdateReactiveTrafficLeaders) and the lane-change harness (_actor_idm_step) are twins; this file
pins their parameters and formula to the production IDM and the base acc block, and checks the closed-loop claim on the harness: a reactive aggressive
follower survives a late commit-past that a blind one rear-ends, and the planner's decision does not depend on the reaction.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from control.acc_controller import idm_acceleration  # noqa: E402
from tests import lane_change_harness as H  # noqa: E402

CS = REPO / "unity" / "AVSimulation" / "Assets" / "Scripts"


def _cs_default(name: str) -> float:
    m = re.search(rf"public float {name} = (-?[0-9.]+)f;", (CS / "TrackConfig.cs").read_text())
    assert m, name
    return float(m.group(1))


def test_actor_idm_defaults_are_the_base_acc_block():
    acc = yaml.safe_load((REPO / "config" / "av_stack_config.yaml").read_text())["acc"]
    assert _cs_default("idmTimeHeadwayS") == acc["target_gap_time_headway_s"] == H.ACTOR_IDM.time_headway_s
    assert _cs_default("idmMinGapM") == acc["min_gap_s0_m"] == H.ACTOR_IDM.min_gap_m
    assert _cs_default("idmComfortableDecelMps2") == acc["idm_comfortable_decel_mps2"] == H.ACTOR_IDM.comfortable_decel_mps2
    assert acc["idm_max_accel_mps2"] == H.ACTOR_IDM.max_accel_mps2 and "2.0f" in (CS / "LeadVehicle.cs").read_text()


def _cs_idm(v, v0, gap, dv, T, s0, a, b):
    """A line-by-line transcription of TrackWaypointFollower.IdmAcceleration (C#)."""
    v0 = max(v0, 1e-6)
    s_star = s0 + max(0.0, v * T + v * dv / (2.0 * math.sqrt(a * b)))
    g = max(gap, 1e-3)
    acc = a * (1.0 - (v / v0) ** 4 - (s_star / g) ** 2)
    return min(max(acc, -4.0 * b), a)


@pytest.mark.parametrize("v,v0,gap,dv", [(10, 25, 1e6, 0), (16, 25, 40, 3), (20, 25, 15, 6), (5, 10, 3, 2), (0, 15, 8, -1), (25, 25, 200, -5)])
def test_csharp_formula_is_the_production_idm(v, v0, gap, dv):
    p = SimpleNamespace(max_accel_mps2=8.0, comfortable_decel_mps2=3.0, min_gap_m=2.0, time_headway_s=1.5)
    assert abs(_cs_idm(v, v0, gap, dv, 1.5, 2.0, 8.0, 3.0) - idm_acceleration(p, v, v0, gap, dv)) < 1e-9
    src = (CS / "TrackWaypointFollower.cs").read_text()
    for frag in ("v * T + v * dv / (2.0f * Mathf.Sqrt(a * b))", "Mathf.Pow(v / v0, 4)", "Mathf.Clamp(acc, -4.0f * b, a)"):
        assert frag in src, frag


@pytest.mark.parametrize("late_s", [15.0, 15.5])
def test_reactive_aggressive_follower_survives_the_commit_past_a_blind_one_rear_ends(late_s):
    blind = H.run_l3_abort(follower_accel_at_s=late_s, follower_v_end=25.0, duration_s=40.0)
    idm = H.run_l3_abort(follower_accel_at_s=late_s, follower_v_end=25.0, follower_reaction="idm", duration_s=40.0)
    for tr in (blind, idm):
        assert (tr.col("reason") == "committed_past_abort_point").any() and not tr.aborts()
    assert int(blind.col("collided").max()) == 1 and int(idm.col("collided").max()) == 0
    rear = idm.col("rear_gap"); rear = rear[np.isfinite(rear)]
    fol = [a for a in idm.actors if a.lane == 1][0]
    assert rear.min() >= 10.0 and fol.min_idm_accel >= -3.0            # the follower holds back without an emergency stop


def test_the_decision_does_not_depend_on_the_reaction():
    """MOBIL judges the follower at the decision frame: same decision, same progress."""
    a = H.run_l3_abort(follower_accel_at_s=15.0, follower_v_end=25.0, duration_s=40.0)
    b = H.run_l3_abort(follower_accel_at_s=15.0, follower_v_end=25.0, follower_reaction="idm", duration_s=40.0)
    ia = int(np.argmax(a.col("reason") == "committed_past_abort_point")); ib = int(np.argmax(b.col("reason") == "committed_past_abort_point"))
    assert ia == ib and abs(a.col("progress")[ia] - b.col("progress")[ib]) < 1e-9


def _rec(path, reaction, v, v0, acc, kind):
    import h5py
    with h5py.File(path, "w") as f:
        for k, a in (("reaction", reaction), ("speed_mps", v), ("desired_speed_mps", v0), ("idm_accel_mps2", acc), ("leader_kind", kind), ("leader_gap_m", np.full_like(v, -1.0))):
            f.create_dataset(f"vehicle/traffic_actor_{k}", data=np.asarray(a, dtype=np.float32))


def _pad(col, n=50):
    return np.tile(np.array(col + [-1.0] * (4 - len(col)), dtype=np.float32), (n, 1))


class TestLint:
    def _check(self, tmp_path, **kw):
        sys.path.insert(0, str(REPO / "tools" / "debug_visualizer"))
        import h5py
        from backend import invariant_lint as il
        _rec(tmp_path / "r.h5", **kw)
        with h5py.File(tmp_path / "r.h5", "r") as f:
            return il.check_traffic_actor_reaction(f)

    def test_scripted_actors_follow_their_profile(self, tmp_path):
        assert self._check(tmp_path, reaction=_pad([0, 0]), v=_pad([10, 10]), v0=_pad([10, 10]), acc=_pad([0, 0]), kind=_pad([0, 0]))["severity"] == "PASS"

    def test_a_scripted_actor_off_its_profile_fails(self, tmp_path):
        assert self._check(tmp_path, reaction=_pad([0]), v=_pad([9.0]), v0=_pad([10]), acc=_pad([0]), kind=_pad([0]))["severity"] == "FAIL"

    def test_reactive_actor_braking_past_b_warns(self, tmp_path):
        r = self._check(tmp_path, reaction=_pad([0, 1]), v=_pad([10, 18]), v0=_pad([10, 25]), acc=_pad([0, -4.2]), kind=_pad([0, 2]))
        assert r["severity"] == "WARN" and r["value"]["idm_ego_led_frames"] == 50

    def test_reactive_actor_above_v0_on_free_road_fails(self, tmp_path):
        assert self._check(tmp_path, reaction=_pad([1]), v=_pad([26.0]), v0=_pad([25]), acc=_pad([0.0]), kind=_pad([0]))["severity"] == "FAIL"
