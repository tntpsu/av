"""T-TRAFFIC-REACTIVE-ACTORS (2026-11-15): traffic actors follow with the production IDM, their scripted profile being the DESIRED speed.

Unity (TrackWaypointFollower.IdmAcceleration, AVBridge.UpdateReactiveTrafficLeaders) and the lane-change harness (_actor_idm_step) are twins; this file
pins their parameters and formula to the production IDM and the base acc block, and checks the closed-loop claim on the harness: a reactive aggressive
follower survives a late commit-past that a blind one rear-ends, and a reactive follower moves the planner's commit-past LATER (MOBIL reads the
actor's actual speed from the lane table, as in Unity). 2026-11-16 (L3d, T-TRAFFIC-DENSE-FOLLOWERS): a second reactive follower behind the first
does not enter the decision (the table holds the nearest follower per lane), follows the first without contact, and its spawn transient is
attributed to the scenario — not to the ego — by the gate's before/after-commit split and the lint's leader-kind split.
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


def test_an_actors_first_idm_step_takes_only_the_profile_speed():
    """L3d run 1 (recording_20261116_103050): F2's first step read its actor leader's CurrentSpeed as 0 (the leader had not stepped yet) and braked at
    8·(34.7 / 45.57)² = 4.64 m/s² for one step — the leader's speed is defined only after its own first step, so an actor's first step applies no IDM."""
    p = SimpleNamespace(max_accel_mps2=8.0, comfortable_decel_mps2=3.0, min_gap_m=2.0, time_headway_s=1.5)
    assert abs(idm_acceleration(p, 12.0, 12.0, 45.57, 12.0 - 0.0) + 4.638) < 5e-3      # the recorded artefact: leader speed 0
    assert abs(idm_acceleration(p, 12.0, 12.0, 45.57, 12.0 - 10.0) + 1.94) < 1e-2      # the true first step
    src = (CS / "TrackWaypointFollower.cs").read_text()
    assert "if (!_idmInitialised) { _idmSpeed = speed; _idmInitialised = true; IdmAccel = 0.0f; }" in src
    init, call = src.index("if (!_idmInitialised)"), src.index("IdmAccel = IdmAcceleration(")
    assert src[init:call].count("else") == 1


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


def _first(tr, reason):
    hit = tr.col("reason") == reason
    assert hit.any(), reason
    return int(np.argmax(hit))


def test_a_reactive_follower_moves_the_commit_past_later():
    """MOBIL reads the follower's ACTUAL speed from the lane table (Unity: TrackWaypointFollower.CurrentSpeed). A scripted follower is at its profile
    speed the frame it starts accelerating; a reactive one gets there under the IDM, so the planner judges it unsafe later and commits past at a higher
    progress. Until 2026-11-16 the harness fed MOBIL the profile for both and pinned "same frame, same progress" — Unity's L3b → L3c had already moved
    +1.3 s / +0.13 (0.42 → 0.555–0.572); the harness now reads +0.8 s / +0.10 at the same follower accel."""
    kw = dict(follower_accel_at_s=15.0, follower_accel=8.0, follower_v_end=25.0, duration_s=20.0)
    a = H.run_l3_abort(**kw); b = H.run_l3_abort(follower_reaction="idm", **kw)
    ia, ib = _first(a, "committed_past_abort_point"), _first(b, "committed_past_abort_point")
    assert _first(a, "committed") == _first(b, "committed")                      # the COMMIT is the same decision: the follower has not moved yet
    dt = float(b.col("t")[ib] - a.col("t")[ia]); dp = float(b.col("progress")[ib] - a.col("progress")[ia])
    assert 0.4 <= dt <= 1.6 and 0.05 <= dp <= 0.20, (dt, dp)


L3D = dict(duration_s=44.0)   # past the first change (≈ 36.5 s); the harness's later return swing is not this scenario's subject


def _l3d_followers(tr):
    return [a for a in tr.actors if a.lane == 1]


def test_l3d_second_follower_does_not_enter_the_decision():
    """The lane table holds the NEAREST follower per lane: with and without F2 the ego commits, and commits past, on the same frame at the same progress."""
    one = H.run_l3d_two_followers(second_follower=False, **L3D); two = H.run_l3d_two_followers(**L3D)
    for reason in ("committed", "committed_past_abort_point"):
        i, j = _first(one, reason), _first(two, reason)
        assert i == j and abs(float(one.col("progress")[i] - two.col("progress")[j])) < 1e-9, reason
    assert not one.aborts() and not two.aborts() and int(two.col("collided").max()) == 0


def test_l3d_chain_follows_without_contact_and_within_b():
    """F2 follows F1 with the IDM (leader kind 1). After the ego's commit neither brakes past b and F2 never closes inside s0; the spawn transient
    (F2 placed 45.6 m behind F1, above its 23.6 m equilibrium, closing at 2 m/s) stays within b too (harness −1.96 m/s²)."""
    tr = H.run_l3d_two_followers(**L3D); f1, f2 = _l3d_followers(tr)
    b = H.ACTOR_IDM.comfortable_decel_mps2
    assert f2.min_actor_led_gap >= 15.0 and f1.min_actor_led_gap == float("inf")     # F1 never follows an actor; F2's closest approach (harness 24.4 m)
    assert -b <= f2.min_idm_accel_after_commit < 0.0 and -b <= f1.min_idm_accel_after_commit < 0.0
    assert -b <= f2.min_idm_accel_before_commit <= -0.5 and f1.min_idm_accel_before_commit > -1e-6   # F2 settles behind F1; F1 is on free road
    assert f2.min_idm_accel_after_commit > f1.min_idm_accel_after_commit            # the braking DECAYS down the chain (F1 −0.43, F2 −0.18)


def _gate():
    sys.path.insert(0, str(REPO / "tools" / "analyze"))
    import lane_change_scenario_gate as g
    return g


def _reactive_facts(tr, tmp_path):
    """The gate's own reader on a harness recording — the code path a Unity recording takes."""
    import h5py
    g = _gate(); p = tmp_path / "l3d.h5"; tr.write_h5(p)
    with h5py.File(p, "r") as f:
        return g.reactive_actor_facts(f, len(tr.col("t")), _first(tr, "committed"))


def test_l3d_gate_facts_on_a_harness_recording(tmp_path):
    tr = H.run_l3d_two_followers(**L3D); f1, f2 = _l3d_followers(tr)
    F = _reactive_facts(tr, tmp_path)
    assert [a["actor"] for a in F["reactive_actors"]] == [1, 2]                      # slot 0 is the scripted lead
    assert F["reactive_min_accel_after_commit_mps2"] == pytest.approx(min(f1.min_idm_accel_after_commit, f2.min_idm_accel_after_commit), abs=2e-3)
    assert F["reactive_min_accel_before_commit_mps2"] == pytest.approx(f2.min_idm_accel_before_commit, abs=2e-3)
    assert F["reactive_min_actor_led_gap_m"] == pytest.approx(f2.min_actor_led_gap, abs=0.02) and F["reactive_actors"][0]["actor_led_frames"] == 0


def test_l3d_spawn_below_equilibrium_is_the_scenarios_not_the_egos(tmp_path):
    """The attribution reproducer. F2 spawned 25 m behind F1 at a 2 m/s closing speed brakes past b in its first seconds — before the ego has committed
    anything. The 11-15 check (min over all frames and actors) read that as "the ego forced a hard brake on a road user"; the split reads it as the
    scenario's spawn (WARN `spawn_settled`) and passes `follower_brakes_within_b` on what the ego actually caused."""
    g = _gate(); b = g.REACTIVE_DECEL_MAX_MPS2
    tr = H.run_l3d_two_followers(f2_bumper_gap_m=25.0, **L3D); f1, f2 = _l3d_followers(tr)
    assert min(f1.min_idm_accel, f2.min_idm_accel) < -b                                # the whole-run minimum the 11-15 check read
    F = _reactive_facts(tr, tmp_path)
    assert F["reactive_min_accel_before_commit_mps2"] < -b <= F["reactive_min_accel_after_commit_mps2"]
    base = dict(scenario="highway_3lane_l3d_two_reactive_followers", lane_compliance={"changes": [(0, 1, 1, "success")], "n_failed": 0}, aborts=[],
                commit_past=[{"t_s": 34.35, "progress": 0.42, "clearance_m": -1.0}], min_follower_gap_after_commit_past_m=25.0, config={})
    checks = {c["name"]: c for c in g.expect_l3d({**base, **F, "reactive_min_accel_mps2": round(min(f1.min_idm_accel, f2.min_idm_accel), 3)})}
    assert checks["follower_brakes_within_b"]["ok"] and checks["chain_no_contact"]["ok"]
    assert not checks["spawn_settled"]["ok"] and checks["spawn_settled"]["severity"] == "WARN"
    legacy = {c["name"]: c for c in g.expect_l3c({**base, "reactive_min_accel_mps2": round(min(f1.min_idm_accel, f2.min_idm_accel), 3)})}
    assert not legacy["follower_brakes_within_b"]["ok"]                                # facts without the split: the 11-15 reading, kept as the fallback


def _rec(path, reaction, v, v0, acc, kind, gap=None):
    import h5py
    with h5py.File(path, "w") as f:
        for k, a in (("reaction", reaction), ("speed_mps", v), ("desired_speed_mps", v0), ("idm_accel_mps2", acc), ("leader_kind", kind),
                     ("leader_gap_m", np.full_like(v, -1.0) if gap is None else gap)):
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

    def test_ego_led_hard_brake_names_the_ego(self, tmp_path):
        r = self._check(tmp_path, reaction=_pad([0, 1]), v=_pad([10, 18]), v0=_pad([10, 25]), acc=_pad([0, -4.2]), kind=_pad([0, 2]))
        assert "behind the EGO" in r["detail"] and "another ACTOR" not in r["detail"] and r["value"]["idm_min_accel_ego_led_mps2"] == pytest.approx(-4.2, abs=1e-3)

    def test_actor_led_hard_brake_is_not_charged_to_the_ego(self, tmp_path):
        """L3d's spawn: a reactive actor braking past b behind ANOTHER ACTOR — still a WARN, but the message names the scenario / the chain."""
        r = self._check(tmp_path, reaction=_pad([0, 1, 1]), v=_pad([10, 10, 12]), v0=_pad([10, 10, 12]), acc=_pad([0, 0, -4.2]), kind=_pad([0, 0, 1]), gap=_pad([-1, -1, 12.0]))
        assert r["severity"] == "WARN" and "another ACTOR" in r["detail"] and "behind the EGO" not in r["detail"]
        assert r["value"]["idm_min_accel_actor_led_mps2"] == pytest.approx(-4.2, abs=1e-3) and r["value"]["idm_min_actor_led_gap_m"] == 12.0

    def test_actor_to_actor_contact_warns(self, tmp_path):
        """Unity raises no actor-to-actor contact event: an actor-behind-actor bumper gap of 0 is the only evidence."""
        r = self._check(tmp_path, reaction=_pad([0, 1, 1]), v=_pad([10, 10, 10]), v0=_pad([10, 10, 12]), acc=_pad([0, 0, -1.0]), kind=_pad([0, 0, 1]), gap=_pad([-1, -1, 0.0]))
        assert r["severity"] == "WARN" and "TOUCHED" in r["detail"]

    def test_a_chain_within_b_and_apart_passes(self, tmp_path):
        r = self._check(tmp_path, reaction=_pad([0, 1, 1]), v=_pad([10, 10, 10]), v0=_pad([10, 10, 12]), acc=_pad([0, -0.4, -0.2]), kind=_pad([0, 2, 1]), gap=_pad([-1, 30.0, 24.0]))
        assert r["severity"] == "PASS" and r["value"]["idm_min_actor_led_gap_m"] == 24.0
