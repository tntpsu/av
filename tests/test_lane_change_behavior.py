"""The lane-change behaviour layer (T-CAP-MULTILANE-HIGHWAY Phase 3, 2026-11-12): behavior/lane_change.py, closed through
tests/lane_change_harness.py and graded by the REAL LaneCompliance scorer and the real lint checks.

MOBIL's terms against the production IDM, the time hysteresis (confirm / dwell), the road's permission, the budget feasibility, the regime
gate, the abort rule; then the closed-loop scenarios: L1 scripted change left/right mirror (the executor alone), L2 pass a slow lead (MOBIL
decides; the ACC keeps the old lead until the divider), L3 abort on an accelerating adjacent follower, L4 stay when unsafe (negative
control). The harness is direction-only (straight road, no sideslip); Unity certifies."""
from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from av_stack.lane_change_reference import G_MPS2, duration_from_budget
from behavior.lane_change import (LaneChangeConfig, LaneChangeObservation, LaneChangePlanner, LaneTraffic, Neighbour, change_duration_s,
                                  free_flow_speed, mobil_terms)
from control.acc_controller import ACCParams, idm_acceleration
import tests.lane_change_harness as H

REPO = Path(__file__).resolve().parents[1]


def _cfg(**over) -> LaneChangeConfig:
    base = dict(enabled=True, politeness=0.3, incentive_threshold_mps2=0.3, confirm_s=1.0, min_dwell_s=5.0, max_duration_s=6.0,
                abort_progress_max=0.5, lateral_accel_budget_g=0.10, idm=ACCParams(min_gap_m=2.0, time_headway_s=1.5, max_accel_mps2=2.0, comfortable_decel_mps2=3.0))
    base.update(over)
    return LaneChangeConfig(**base)


def _obs(t, traffic, *, station=None, v=12.0, v0=15.0, physical=2, target=2, permitted=True, lmpc=True, kappa=None, lanes=3):
    return LaneChangeObservation(t=t, station_m=(v * t if station is None else station), speed_mps=v, free_flow_speed_mps=v0, lane_count=lanes,
                                 lane_width_m=3.6, physical_lane=physical, current_target=target, traffic=traffic, permitted=permitted,
                                 regime_is_lmpc=lmpc, kappa_horizon=kappa)


class TestMobilTerms:
    def test_idm_is_the_production_formula(self):
        p = ACCParams()
        from control.acc_controller import ACCController
        c = ACCController(p)
        for v, v0, gap, dv in ((10.0, 12.0, 30.0, 0.0), (5.0, 8.8, 15.3, -0.2), (12.0, 15.0, 1e9, 0.0)):
            assert idm_acceleration(p, v, v0, gap, dv) == c._idm(v, v0, gap, dv)

    def test_slow_lead_ahead_gives_the_phase_0_incentive(self):
        """H7's geometry (lead 10 m/s, gap 31, ego 10, v0 14.5) on the ACC highway overlay's IDM (T 2.5 s, b 2.5): the recorded a_IDM
        following was 0.00 and a_free 1.53 → incentive +1.54 (Phase 0)."""
        cfg = _cfg(idm=ACCParams(min_gap_m=2.0, time_headway_s=2.5, max_accel_mps2=2.0, comfortable_decel_mps2=2.5))
        tr = LaneTraffic(); tr.add(2, 31.0, 10.0)
        m = mobil_terms(cfg, 10.0, 14.5, 2, 1, tr)
        assert m.safe and 1.3 < m.incentive_mps2 < 1.8 and m.delta_a_new_follower == 0.0 and m.delta_a_old_follower == 0.0
        assert m.incentive_mps2 == pytest.approx(idm_acceleration(cfg.idm, 10.0, 14.5, 1e6, 0.0) - idm_acceleration(cfg.idm, 10.0, 14.5, 31.0, 0.0))

    def test_no_traffic_means_no_incentive_and_mirror_symmetry(self):
        cfg = _cfg()
        empty = LaneTraffic()
        assert mobil_terms(cfg, 12.0, 15.0, 2, 1, empty).incentive_mps2 == pytest.approx(0.0)
        tr = LaneTraffic(); tr.add(1, 31.0, 10.0)
        left = mobil_terms(cfg, 10.0, 14.5, 1, 0, tr); right = mobil_terms(cfg, 10.0, 14.5, 1, 2, tr)
        assert left.incentive_mps2 == pytest.approx(right.incentive_mps2) and left.safe and right.safe

    def test_close_follower_in_the_target_lane_is_unsafe(self):
        cfg = _cfg()
        tr = LaneTraffic(); tr.add(2, 31.0, 10.0); tr.add(1, -8.0, 12.0)        # follower 8 m behind, 2 m/s faster
        m = mobil_terms(cfg, 10.0, 14.5, 2, 1, tr)
        assert not m.safe and m.unsafe_reason == "unsafe_follower" and m.a_new_follower_after < -cfg.b_safe_mps2

    def test_politeness_weighs_the_followers(self):
        tr = LaneTraffic(); tr.add(2, 31.0, 10.0); tr.add(1, -40.0, 14.0)
        selfish = mobil_terms(_cfg(politeness=0.0), 10.0, 14.5, 2, 1, tr)
        polite = mobil_terms(_cfg(politeness=1.0), 10.0, 14.5, 2, 1, tr)
        assert selfish.delta_a_new_follower < 0.0 and polite.incentive_mps2 < selfish.incentive_mps2

    def test_alongside_actor_is_a_zero_gap_and_unsafe(self):
        """H9: the adjacent-lane actor at arc −2.9 m (centre to centre) is alongside — gap 0 — and must never be a change target."""
        vsd = {"radar_fwd_candidate_present": 1.0, "radar_fwd_target_lane_index": 0, "radar_fwd_target_arc_distance_m": -2.9,
               "radar_fwd_target_speed_mps": 12.0, "speed": 12.0}
        tr = LaneTraffic.from_radar_candidate(vsd, lane_count=2, lane_width_m=3.6, range_offset_m=4.43)
        assert tr.follower(0) == Neighbour(0.0, 12.0) and tr.leader(0) is None
        m = mobil_terms(_cfg(), 12.0, 15.0, 1, 0, tr)
        assert not m.safe

    def test_radar_candidate_view_places_the_actor_by_lane_and_side(self):
        vsd = {"radar_fwd_candidate_present": 1.0, "radar_fwd_target_lane_index": -1, "radar_fwd_target_lane_offset_m": -3.6,
               "radar_fwd_target_arc_distance_m": 44.4, "radar_fwd_target_speed_mps": float("nan"), "radar_fwd_detected": 1.0,
               "radar_fwd_range_rate_mps": 3.0, "speed": 13.0}
        tr = LaneTraffic.from_radar_candidate(vsd, lane_count=3, lane_width_m=3.6, range_offset_m=4.43)
        assert tr.leader(0) == Neighbour(pytest.approx(44.4 - 4.43, abs=1e-6), 10.0)   # lane from the offset (−3.6 = lane 0 of 3), speed from the range rate
        assert LaneTraffic.from_radar_candidate({"radar_fwd_candidate_present": 0.0}, lane_count=3, lane_width_m=3.6, range_offset_m=4.43).leaders == {}


class TestFeasibility:
    def test_duration_from_the_budget_and_the_road(self):
        cfg = _cfg()
        T, a_rem = change_duration_s(cfg, 3.6, 12.0, None)
        assert T == pytest.approx(duration_from_budget(3.6, 0.10 * G_MPS2)) and a_rem == pytest.approx(0.10 * G_MPS2)
        T_arc, a_arc = change_duration_s(cfg, 3.6, 12.0, [(d, 0.002) for d in range(0, 80, 2)])      # R500 ahead
        assert T_arc > T and a_arc == pytest.approx(0.10 * G_MPS2 - 0.002 * 144.0)
        T_tight, _ = change_duration_s(cfg, 3.6, 12.0, [(d, 0.008) for d in range(0, 80, 2)])        # R125 at 12 m/s eats the budget
        assert not math.isfinite(T_tight) or T_tight > cfg.max_duration_s

    def test_tracking_overhead_ratio_sizes_the_path_for_the_car(self):
        """T-LANE-CHANGE-TRACKING-OVERHEAD-RESERVE (2026-11-13): the budget is the CAR's; the path gets a_rem / (1 + ρ). ρ 0.47 (the 11-13 gate's
        measured overhead) → a 0.67 m/s² path, 5.57 s and 81 m at 14.5 m/s (was 4.60 s / 66.7 m); ρ 0 = the legacy sizing. On an R500 arc at 14.5 the
        remaining budget 0.56 → path 0.38 → 7.4 s > max_duration: infeasible, correctly — the car cannot change lanes there within 6 s on budget."""
        legacy, rho = _cfg(), _cfg(tracking_overhead_ratio=0.47)
        T0, a0 = change_duration_s(legacy, 3.6, 14.5, None); T1, a1 = change_duration_s(rho, 3.6, 14.5, None)
        assert a0 == pytest.approx(a1) == pytest.approx(0.10 * G_MPS2)                                 # the remaining budget is the car's either way
        assert T0 == pytest.approx(4.60, abs=0.02) and T1 == pytest.approx(5.57, abs=0.03) and T1 == pytest.approx(T0 * math.sqrt(1.47), rel=1e-6)
        assert rho.path_accel_budget_mps2(a1) == pytest.approx(0.981 / 1.47, abs=0.005) and T1 < rho.max_duration_s
        T_arc, _ = change_duration_s(rho, 3.6, 14.5, [(d, 0.002) for d in range(0, 120, 2)])
        T_arc_legacy, _ = change_duration_s(legacy, 3.6, 14.5, [(d, 0.002) for d in range(0, 120, 2)])
        assert 6.0 < T_arc_legacy < 6.2 and T_arc > rho.max_duration_s                                  # R500 at 14.5: infeasible either way (6.1 / 7.4 s)
        assert T_arc == pytest.approx(T_arc_legacy * math.sqrt(1.47), rel=1e-6)
        assert LaneChangeConfig.from_config({"behavior": {"lane_change": {"tracking_overhead_ratio": -1.0}}}).tracking_overhead_ratio == 0.0

    def test_config_round_trip_and_the_scorer_pin(self):
        cfg_yaml = yaml.safe_load(open(REPO / "config/av_stack_config.yaml"))
        c = LaneChangeConfig.from_config(cfg_yaml)
        from tools.scoring_registry import LANE_CHANGE_T_MAX_S
        assert c.enabled is True and c.max_duration_s == LANE_CHANGE_T_MAX_S   # PROMOTED 2026-11-13 12:30 and c.idm.time_headway_s == cfg_yaml["acc"]["target_gap_time_headway_s"]
        assert c.lateral_accel_budget_g == cfg_yaml["trajectory"]["lateral_accel_budget_g"] and c.b_safe_mps2 == cfg_yaml["acc"]["idm_comfortable_decel_mps2"]
        ov = yaml.safe_load(open(REPO / "config/exp_ab_lane_change_on.yaml"))
        assert ov["behavior"]["lane_change"]["enabled"] is True
        assert c.tracking_overhead_ratio == pytest.approx(0.50)                                       # 2026-11-18: re-identified on six L scenarios, fixed commit transport (asleep max 0.497, awake max 0.472 → ceil 0.05)
        assert yaml.safe_load(open(REPO / "config/exp_ab_lane_change_overhead_ratio_0_35_acc_highway.yaml"))["behavior"]["lane_change"]["tracking_overhead_ratio"] == 0.35   # the 11-13 value (kill-switch, full L overlay)
        assert yaml.safe_load(open(REPO / "config/exp_ab_lane_change_overhead_ratio_0_47.yaml"))["behavior"]["lane_change"]["tracking_overhead_ratio"] == 0.47   # the body-heading loop's value (kill-switch)
        assert yaml.safe_load(open(REPO / "config/exp_ab_lane_change_overhead_ratio_0.yaml"))["behavior"]["lane_change"]["tracking_overhead_ratio"] == 0.0
        assert yaml.safe_load(open(REPO / "config/exp_ab_lane_change_off.yaml"))["behavior"]["lane_change"]["enabled"] is False
        assert yaml.safe_load(open(REPO / "tracks/highway_3lane.yml"))["lane_change_permitted"] is True
        assert "lane_change_permitted" not in yaml.safe_load(open(REPO / "tracks/highway_65.yml"))


class TestPlannerStateMachine:
    def _slow_lead(self):
        tr = LaneTraffic(); tr.add(2, 31.0, 10.0); return tr

    def test_disabled_planner_keeps_the_current_target_and_no_path(self):
        p = LaneChangePlanner(_cfg(enabled=False))
        d = p.step(_obs(0.0, self._slow_lead(), v=10.0, v0=14.5))
        assert d.state == "keep" and d.reason == "disabled" and d.target_lane == 2 and d.path is None

    def test_commit_needs_the_incentive_to_hold_for_confirm_s(self):
        p = LaneChangePlanner(_cfg())
        tr = self._slow_lead()
        d0 = p.step(_obs(0.0, tr, v=10.0, v0=14.5)); d5 = p.step(_obs(0.5, tr, v=10.0, v0=14.5)); d1 = p.step(_obs(1.0, tr, v=10.0, v0=14.5))
        assert d0.state == "prepare" and d0.reason == "confirming" and d5.reason == "confirming" and d0.target_lane == 2
        assert d1.state == "changing" and d1.reason == "committed" and d1.target_lane == 1 and d1.path is not None
        # the path is sized for the FREE-FLOW speed (14.5), not the commit speed (10): lateral accel scales with v² and the car speeds up after the pass
        assert d1.path.from_lane == 2 and d1.path.to_lane == 1 and d1.path.length_m == pytest.approx(14.5 * duration_from_budget(3.6, 0.10 * G_MPS2))
        assert d1.path.design_speed_mps == pytest.approx(14.5)
        assert d1.path.offset(d1.path.u0) == pytest.approx(3.6) and d1.path.offset(d1.path.u0 + d1.path.length_m) == pytest.approx(0.0)

    def test_an_interrupted_incentive_restarts_the_confirmation(self):
        p = LaneChangePlanner(_cfg())
        tr = self._slow_lead()
        p.step(_obs(0.0, tr, v=10.0, v0=14.5)); p.step(_obs(0.6, LaneTraffic(), v=10.0, v0=14.5))     # lead gone → no incentive
        d = p.step(_obs(1.2, tr, v=10.0, v0=14.5))
        assert d.reason == "confirming" and d.target_lane == 2

    def test_not_permitted_and_regime_and_budget_block_the_commit(self):
        tr = self._slow_lead()
        p = LaneChangePlanner(_cfg()); d = p.step(_obs(0.0, tr, v=10.0, v0=14.5, permitted=False))
        assert d.reason == "not_permitted" and d.target_lane == 2 and d.incentive_mps2 == 0.0
        p = LaneChangePlanner(_cfg()); d = p.step(_obs(0.0, tr, v=10.0, v0=14.5, lmpc=False))
        assert d.reason == "regime_not_lmpc" and d.incentive_mps2 > 0.3
        p = LaneChangePlanner(_cfg()); d = p.step(_obs(0.0, tr, v=10.0, v0=14.5, kappa=[(dd, 0.02) for dd in range(0, 60, 2)]))
        assert d.reason == "infeasible_budget"

    def test_launch_speed_blocks_the_commit(self):
        """Unity 2026-11-12 run 1: a 0.34 m/s² transient at 4.5 m/s during the launch committed a change; both IDM accelerations sit at a_max there."""
        p = LaneChangePlanner(_cfg())
        d = p.step(_obs(0.0, self._slow_lead(), v=4.5, v0=15.0))
        assert d.reason == "below_min_speed" and d.target_lane == 2
        assert LaneChangePlanner(_cfg()).step(_obs(0.0, self._slow_lead(), v=10.0, v0=14.5)).reason == "confirming"   # above the floor the terms decide

    def test_unsafe_follower_blocks_and_is_reported(self):
        tr = self._slow_lead(); tr.add(1, -8.0, 12.0)
        d = LaneChangePlanner(_cfg()).step(_obs(0.0, tr, v=10.0, v0=14.5))
        assert d.reason == "unsafe_follower" and d.safety_margin_mps2 < 0.0 and d.target_lane == 2

    def test_abort_while_on_the_origin_side_then_cooldown(self):
        p = LaneChangePlanner(_cfg())
        tr = self._slow_lead()
        for t in (0.0, 0.5, 1.0):
            d = p.step(_obs(t, tr, v=10.0, v0=14.5))
        assert d.state == "changing"
        u_commit = d.path.u0
        # 1 s later (10 m, progress ≈ 0.22) a fast follower appears close behind in the target lane → abort, target back to 2
        tr2 = self._slow_lead(); tr2.add(1, -6.0, 14.0)
        d = p.step(_obs(2.0, tr2, v=10.0, v0=14.5, station=u_commit + 10.0, physical=2, target=1))
        assert d.state == "abort" and d.reason == "aborted_follower" and d.target_lane == 2 and d.path.to_lane == 2
        assert d.path.offset(u_commit + 10.0) == pytest.approx(p.last.path.offset(u_commit + 10.0))
        # the abort path runs out → cooldown → keep
        u_end = d.path.u0 + d.path.length_m + 0.1
        d2 = p.step(_obs(5.0, tr2, v=10.0, v0=14.5, station=u_end, target=2))
        assert d2.state == "cooldown"
        d3 = p.step(_obs(11.0, LaneTraffic(), v=10.0, v0=14.5, station=u_end + 60.0, target=2))
        assert d3.state == "keep" and d3.reason == "no_incentive"

    def test_past_the_abort_point_the_change_is_committed(self):
        p = LaneChangePlanner(_cfg())
        tr = self._slow_lead()
        for t in (0.0, 0.5, 1.0):
            d = p.step(_obs(t, tr, v=10.0, v0=14.5))
        u_commit = d.path.u0; L = d.path.length_m
        tr2 = self._slow_lead(); tr2.add(1, -6.0, 14.0)
        d = p.step(_obs(4.0, tr2, v=10.0, v0=14.5, station=u_commit + 0.6 * L, physical=1, target=1))
        assert d.state == "changing" and d.reason == "committed_past_abort_point" and d.target_lane == 1


# ── closed loop ──────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def harness():
    import tests.lane_change_harness as H
    return H


@pytest.fixture(scope="module")
def l2(harness, tmp_path_factory):
    tr = harness.run_l2_pass_slow_lead(duration_s=45.0)
    p = tmp_path_factory.mktemp("lc") / "l2.h5"
    s, sc = harness.score(tr, p)
    return tr, p, s, sc


class TestClosedLoop:
    def test_l1_scripted_change_is_tracked_and_mirror_symmetric(self, harness, tmp_path):
        r = harness.run_l1_scripted(to_lane=1, origin_lane=2, request_at_s=12.0, duration_s=28.0)
        l = harness.run_l1_scripted(to_lane=1, origin_lane=0, request_at_s=12.0, duration_s=28.0)
        assert r.max_abs_tracking_error() < 0.25 and l.max_abs_tracking_error() < 0.25           # the LMPC lags the geometric path by < 0.25 m
        assert abs(r.col("rfo")[-1]) < 0.02 and abs(l.col("rfo")[-1]) < 0.02                      # both end on the middle lane's centre
        d_r = r.col("rfo") - 3.6; d_l = l.col("rfo") + 3.6
        assert np.max(np.abs(d_r + d_l)) < 1e-3                                                   # exact mirror
        s, sc = harness.score(r, tmp_path / "l1.h5")
        assert s["n_changes"] == 1 and s["n_success"] == 1 and s["lateral_accel_p95_mps2"] < 1.5

    def test_l2_mobil_passes_the_slow_lead(self, l2):
        tr, p, s, sc = l2
        t = tr.col("t")
        assert len(tr.commits()) == 1 and tr.aborts() == [] and tr.final_target() == 1
        i = tr.commits()[0]
        assert 12.0 <= t[i] <= 16.0 and tr.col("incentive")[i] > 0.3 and tr.col("safety_margin" if False else "margin")[i] >= 0.0
        assert tr.max_abs_tracking_error() < 0.25 and int(tr.col("collided").max()) == 0
        assert s["n_changes"] == 1 and s["n_success"] == 1 and s["n_failed"] == 0 and s["n_aborted"] == 0
        assert s["lateral_accel_p95_mps2"] < 1.5 and s["n_unintended_crossings"] == 0
        assert s["lane_changes"][0]["from"] == 2 and s["lane_changes"][0]["to"] == 1

    def test_l2_acc_keeps_the_old_lead_until_the_divider_then_releases(self, l2):
        """Unity's association rule (a lead in the physical OR the target lane): the ACC owns the speed until the car crosses the divider."""
        tr, p, s, sc = l2
        i = tr.commits()[0]; ph = tr.col("physical"); own = tr.col("owner"); v = tr.col("speed")
        cross = next(k for k in range(i, len(ph)) if ph[k] != ph[i])
        assert np.all(own[i:cross] == "acc")
        assert np.all(own[cross + 10:cross + 60] == "speed_governor")
        assert v[-1] > 14.0                                                                   # free flow again after the pass

    def test_l2_recording_passes_the_lint_checks_and_the_replay_is_exact(self, l2):
        tr, p, s, sc = l2
        from tools.lane_change_analysis import decision_contract, reference_replay, scored_at_car_series, manoeuvre_windows
        from tools.debug_visualizer.backend import invariant_lint as il
        with h5py.File(p, "r") as f:
            rr = reference_replay(f); dc = decision_contract(f)
            assert rr["status"] == "ok" and rr["n_paths"] == 1 and rr["path_max_abs_diff_m"] < 1e-4 and rr["max_abs_diff_m"] < 1e-5
            assert dc["status"] == "ok" and dc["n_commits"] == 1 and dc["enabled"] is True
            wins = manoeuvre_windows(f)
            raw = np.asarray(f["ground_truth/selected_lane_cross_track_road_frame_at_car"][:], dtype=float)
            scored, info = scored_at_car_series(f, raw)
            assert len(wins) == 1 and info["substituted_frames"] > 50
            a, b = wins[0]
            assert np.allclose(scored[a:b + 1], f["control/lane_reference_cross_track_m"][a:b + 1], atol=1e-6)
            assert np.array_equal(scored[:a], raw[:a]) and np.array_equal(scored[b + 1:], raw[b + 1:])
            fr = il.check_lane_change_reference_replay(f); fc = il.check_lane_change_decision_contract(f)
        assert fr["severity"] == "PASS" and fc["severity"] == "PASS"

    def test_l3_aborts_when_the_target_lane_follower_accelerates(self, harness, tmp_path):
        tr = harness.run_l3_abort()
        t = tr.col("t")
        assert len(tr.aborts()) >= 1 and int(tr.col("collided").max()) == 0
        a = tr.aborts()[0]; c = tr.commits()[0]
        assert c < a and tr.col("progress")[a - 1] < 0.5                                       # aborted on the origin side
        assert tr.col("target")[a] == 2
        back = next(k for k in range(a, len(t)) if tr.col("state")[k] == "cooldown")
        assert abs(tr.col("rfo")[back] - 3.6) < 0.5                                           # back on the origin lane when the abort path ends
        s, sc = harness.score(tr, tmp_path / "l3.h5")
        assert s["n_aborted"] + s.get("n_aborted_justified", 0) == 1 and s.get("n_aborted_justified", 0) == 1   # 2026-11-14: a planner abort for a failing safety term is JUSTIFIED — scored as correct behaviour
        from tools.lane_change_analysis import reference_replay
        with h5py.File(tmp_path / "l3.h5", "r") as f:
            rr = reference_replay(f)
        assert rr["status"] == "ok" and rr["n_aborted"] == 1 and rr["max_abs_diff_m"] < 1e-5

    def test_l4_never_changes_behind_an_unsafe_follower(self, harness, tmp_path):
        tr = harness.run_l4_stay_when_unsafe()
        t = tr.col("t"); reasons = set(tr.col("reason")[t >= 12.0])
        assert tr.commits() == [] and tr.final_target() == 2 and reasons <= {"no_incentive", "unsafe_follower", "confirming"}
        assert np.nanmin(tr.col("margin")[t >= 12.0]) < 0.0                                  # the follower would have had to brake harder than b
        assert np.nanmax(tr.col("incentive")[t >= 12.0]) < 0.3                               # … and the politeness term already says no
        s, sc = harness.score(tr, tmp_path / "l4.h5")
        assert s["n_changes"] == 0 and s["time_in_target_lane_frac"] > 0.99


class TestTrackingOverheadReserve:
    """T-LANE-CHANGE-TRACKING-OVERHEAD-RESERVE (2026-11-13) / T-LANE-CHANGE-OVERHEAD-REIDENTIFY (evening): on the harness (11-08 plant, steady slip) the
    production ρ — 0.47 on the body-heading loop, 0.35 since the course lead (ten L2 runs: asleep max 0.30, awake max 0.27) — sizes the L2 change at
    5.2–5.5 s with a 0.58–0.72 m/s² path and the car within 0.1 of it; the scorer passes it. The Unity prediction is car ≈ 0.91 on the worst recorded
    run (the harness lacks the course lead's residual transient — here the overhead is ≈ 0)."""

    def test_l2_change_is_longer_gentler_and_still_succeeds(self, tmp_path):
        import tests.lane_change_harness as H
        from tools.lane_compliance import lateral_rates
        cfg = H._harness_cfg(behavior_overrides={"enabled": True})
        assert cfg["behavior"]["lane_change"]["tracking_overhead_ratio"] == pytest.approx(0.50)
        tr = H.run_l2_pass_slow_lead(gap0=120.0, duration_s=45.0, cfg=cfg, body_slip=True)
        st = tr.col("state").astype(str); ch = np.where(st == "changing")[0]; w = slice(ch[0], ch[-1] + 1)
        e = tr.col("e_ref").astype(float)[w]; t = tr.col("t").astype(float)[w]; rfo = tr.col("rfo").astype(float)[w]
        from av_stack.lane_change_reference import duration_from_budget
        a_budget = float(cfg["trajectory"]["lateral_accel_budget_g"]) * 9.81 / 1.50                  # the PATH's share of the car's budget
        kdot = (float(cfg["trajectory"]["lateral_accel_budget_g"]) / 0.10) ** 1.5                    # peak κ̇ of the quintic ∝ T⁻³ ∝ a^1.5
        assert float(np.nanmax(tr.col("duration").astype(float)[w])) == pytest.approx(duration_from_budget(3.6, a_budget), abs=0.05)   # 5.64 s at 0.10 g, 5.15 at 0.12
        a_path = lateral_rates(t, rfo - e)["accel_p95"]; a_car = lateral_rates(t, rfo)["accel_p95"]
        assert 0.85 * a_budget <= a_path <= a_budget and a_car <= a_path + 0.1                         # p95 / budget 0.90 at 0.10 g, 0.88 at 0.12
        assert float(np.abs(e).max()) < 0.06 * kdot                                                   # 0.047 m at 0.10 g, 0.062 at 0.12 — the error tracks κ̇
        s, _ = H.score(tr, tmp_path / "l2_rho.h5")
        assert s["n_changes"] == 1 and s["n_success"] == 1 and s["n_failed"] == 0 and s["lateral_accel_p95_mps2"] < 0.8
        cfg0 = H._harness_cfg(behavior_overrides={"enabled": True, "tracking_overhead_ratio": 0.0})
        tr0 = H.run_l2_pass_slow_lead(gap0=120.0, duration_s=45.0, cfg=cfg0, body_slip=True)
        d0 = tr0.col("duration").astype(float)                                                          # the legacy sizing on the kill-switch arm
        assert float(np.nanmax(d0[np.isfinite(d0)])) == pytest.approx(duration_from_budget(3.6, a_budget * 1.50), abs=0.05)   # 4.60 s at 0.10 g


class TestPathArcSideslipReproducer:
    """T-LMPC-SLIP-MODEL-ON-REFERENCE-CURVATURE (2026-11-13). The 11-12 Unity gate's lane changes ran 0.19–0.35 m off the commanded path with
    the error PROPORTIONAL to the path's curvature (e/κ 41–54 m per 1/m, corr 0.9, lag 0.05 s) — not a lag. The kinematic harness without
    sideslip shows 0.14 m / 20 m per 1/m at the same speed (the loop's own κ response: T-LMPC-LOOP-GAIN-VS-SPEED); adding Unity's measured
    body sideslip (1.35 × the bicycle fit at 14.5 m/s) and forming the heading state with the ORCHESTRATOR's helper reproduces the gate
    under `road_gt` (0.33 m, 37 m per 1/m) and the `reference` source removes the modelled part. These are mechanism tests, kept like the
    ACC harness's TestG2Mechanism: the reproducer must keep reproducing.

    2026-11-13 (T-LMPC-LOOP-GAIN-VS-SPEED Phase 0): the harness plant now carries the 11-08 tyre's wheelbase (L_eff 3.6 constant; the shipped
    v² law read 4.9 m at 14.5 m/s and produced the 20 m per 1/m "floor" by a plant/model mismatch Unity does not have). On the right plant the
    no-slip floor is 0.046 m / 8 m per 1/m (the loop's actuator-lag response with the reference fixed at the car — T-LANE-CHANGE-REFERENCE-
    PREVIEW) and the road_gt reproducer 0.20 / 26. The harness's slip is the STEADY bicycle slip (κ_car·(a − b·v²)); Unity's remaining
    0.16–0.23 m is half the slip TRANSIENT the heading state carries (−K_ψ/K_e × (β − β_ss − LP), R² 0.6 → 0.87 on every gate run —
    T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING), which this plant cannot produce. The harness ranks mechanisms; it does not measure Unity's number."""

    def _run(self, source: str, body_slip: bool, slip_scale: float):
        import tests.lane_change_harness as H
        # the 11-12 gate's path (ρ 0: the whole budget to the path, κ_peak 0.0043) — the mechanism was measured on it; the base's ρ 0.47 (2026-11-13) halves the slip bias
        cfg = H._harness_cfg(behavior_overrides={"enabled": True, "tracking_overhead_ratio": 0.0}); cfg["trajectory"]["mpc"]["mpc_heading_slip_curvature_source"] = source; cfg["trajectory"]["mpc"]["mpc_heading_error_source"] = "body_minus_slow_slip"   # the reproducer runs on the heading state it was measured against (the base is course_yaw_lead since 2026-11-13 evening)
        tr = H.run_l2_pass_slow_lead(gap0=120.0, duration_s=45.0, cfg=cfg, body_slip=body_slip, slip_scale=slip_scale)
        st = tr.col("state").astype(str); ch = np.where(st == "changing")[0]; assert len(ch) > 50
        w = slice(ch[0], ch[-1] + 1); e = tr.col("e_ref").astype(float)[w]; k = tr.col("kappa_ref").astype(float)[w]
        m = np.abs(k) > 0.002
        return tr, float(np.abs(e).max()), float(np.polyfit(k[m], e[m], 1)[0]), float(np.corrcoef(e, k)[0, 1])

    def test_unity_slip_reproducer_under_road_gt(self):
        tr, peak, slope, corr = self._run("road_gt", True, H.UNITY_SLIP_SCALE_2026_11_13)
        assert peak >= 0.13 and slope >= 19.0 and corr > 0.6, (peak, slope, corr)          # corrected driver (warm start committed, 2026-11-13 PM): 0.152 / 21.4 / 0.83 → 0.9×; Unity 11-12: 0.26–0.35, 41–54 (its transient slip on top)
        assert np.nanmax(np.abs(tr.col("slip_steady_rad").astype(float))) == 0.0            # the road's κ is 0 → nothing subtracted
        ch = np.where(tr.col("state").astype(str) == "changing")[0]
        assert np.nanpercentile(np.abs(tr.col("body_slip_deg").astype(float)[ch[0]:ch[-1] + 1]), 95) > 0.8   # the slip the body carried on the change (Unity 1.16°)

    def test_reference_source_removes_the_modelled_slip_bias(self):
        _, peak_rg, slope_rg, _ = self._run("road_gt", True, 1.0)
        tr, peak_ref, slope_ref, _ = self._run("reference", True, 1.0)
        _, peak_floor, slope_floor, _ = self._run("road_gt", False, 1.0)                    # the loop's own κ response, no slip
        assert peak_ref < 0.7 * peak_rg and slope_ref < 0.7 * slope_rg, (peak_rg, peak_ref, slope_rg, slope_ref)
        assert peak_ref <= peak_floor + 0.02 and slope_ref <= slope_floor + 2.0              # an exactly modelled slip leaves only the floor
        ss = tr.col("slip_steady_rad").astype(float); assert np.degrees(np.nanpercentile(np.abs(ss), 95)) > 0.3   # β_ss(κ_path, v) subtracted (p95 ≈ 0.39° at 13.6 m/s)

    def test_measured_unity_slip_leaves_the_unmodelled_residual(self):
        """At 1.35× the fit the model removes ~75 % of the slip share; the rest is T-LMPC-SLIP-MODEL-REFIT-HIGH-SPEED (filed, not tuned here)."""
        _, peak_rg, _, _ = self._run("road_gt", True, H.UNITY_SLIP_SCALE_2026_11_13)
        _, peak_ref, slope_ref, _ = self._run("reference", True, H.UNITY_SLIP_SCALE_2026_11_13)
        assert peak_ref < 0.7 * peak_rg and peak_ref < 0.22 and slope_ref < 27.0, (peak_rg, peak_ref, slope_ref)

    def test_no_slip_trace_is_unchanged_by_the_switch(self):
        """Without a slip model the harness never calls the orchestrator helper, so the switch cannot act; the helper-level identity is bit-exact in
        tests/test_lmpc_heading_source.py — here a tolerance absorbs OSQP's run-to-run solver noise under a loaded full suite (the known BLAS flake)."""
        a, *_ = self._run("road_gt", False, 1.0); b, *_ = self._run("reference", False, 1.0)
        assert np.allclose(a.col("e_ref").astype(float), b.col("e_ref").astype(float), atol=2e-3)
        assert np.allclose(a.col("steering").astype(float), b.col("steering").astype(float), atol=2e-3)


class TestPhase4TrafficViewAndKeepRight:
    """T-CAP-MULTILANE-HIGHWAY Phase 4 (2026-11-14): Unity's ground-truth per-lane traffic table becomes MOBIL's view (a leader AND a follower per lane —
    the Phase-3 single radar candidate could never show a follower, so the safety term was vacuous in Unity), and the asymmetric keep-right bias
    (Treiber's Δa_bias) makes the car return to the right lane into free road after a pass."""

    def test_gt_lane_table_builds_leaders_and_followers_with_bumper_gaps(self):
        vsd = {"gtLaneLeaderGapM": [-1.0, 54.43, 24.43], "gtLaneLeaderSpeedMps": [-1.0, 10.0, 10.0],
               "gtLaneFollowerGapM": [-1.0, 16.43, -1.0], "gtLaneFollowerSpeedMps": [-1.0, 15.0, -1.0]}
        tr = LaneTraffic.from_gt_lane_table(vsd, range_offset_m=4.43)
        assert tr.leader(0) is None and tr.follower(0) is None and tr.follower(2) is None
        assert tr.leader(1).gap_m == pytest.approx(50.0) and tr.leader(1).speed_mps == 10.0
        assert tr.leader(2).gap_m == pytest.approx(20.0) and tr.follower(1).gap_m == pytest.approx(12.0) and tr.follower(1).speed_mps == 15.0
        assert LaneTraffic.from_gt_lane_table({}, range_offset_m=4.43).leaders == {}                     # pre-rebuild player: empty view
        assert LaneTraffic.from_gt_lane_table({"gtLaneLeaderGapM": [1.0], "gtLaneLeaderSpeedMps": [9.0]}, range_offset_m=4.43).leader(0).gap_m == 0.0   # alongside clips at 0

    def test_follower_in_the_target_lane_makes_the_change_unsafe(self):
        import tests.lane_change_harness as H
        cfg = LaneChangeConfig.from_config(H._harness_cfg(behavior_overrides={"enabled": True}))         # the scenarios' IDM: acc_highway.yaml (T 2.5 s, s0 2 m)
        tr = LaneTraffic(); tr.add(2, 30.0, 10.0, ahead=True); tr.add(1, 12.0, 10.0, ahead=False)          # L4: slow lead ahead, lane-1 follower 12 m back at the ego's speed
        t = mobil_terms(cfg, 10.0, 15.0, 2, 1, tr)
        assert not t.safe and t.unsafe_reason == "unsafe_follower" and t.a_new_follower_after < -cfg.b_safe_mps2   # IDM s* = 2 + 25 m vs a 12 m gap
        tr2 = LaneTraffic(); tr2.add(2, 30.0, 10.0, ahead=True)                                             # the Phase-3 view of the same scene: no follower
        assert mobil_terms(cfg, 10.0, 15.0, 2, 1, tr2).safe

    def test_keep_right_bias_is_asymmetric_and_bounded(self):
        base = {"behavior": {"lane_change": {"enabled": True, "keep_right_bias_mps2": 0.5}}, "acc": {}, "trajectory": {}}
        cfg = LaneChangeConfig.from_config(base); sym = LaneChangeConfig.from_config({"behavior": {"lane_change": {"enabled": True, "keep_right_bias_mps2": 0.0}}, "acc": {}, "trajectory": {}})
        free = LaneTraffic()
        right = mobil_terms(cfg, 15.0, 15.0, 1, 2, free); left = mobil_terms(cfg, 15.0, 15.0, 1, 0, free)
        assert right.incentive_mps2 == pytest.approx(0.5) and left.incentive_mps2 == pytest.approx(-0.5)   # free road: the bias alone
        assert right.incentive_mps2 > cfg.incentive_threshold_mps2 > left.incentive_mps2                   # a free right lane is taken, a free left lane is not
        assert mobil_terms(sym, 15.0, 15.0, 1, 2, free).incentive_mps2 == pytest.approx(0.0)              # symmetric at 0
        slow_right = LaneTraffic(); slow_right.add(2, 30.0, 10.0, ahead=True)                               # a slow lead in the right lane
        assert mobil_terms(cfg, 15.0, 15.0, 1, 2, slow_right).incentive_mps2 < cfg.incentive_threshold_mps2   # never re-joins it (−1.5 + 0.5 < 0.3)
        assert LaneChangeConfig().keep_right_bias_mps2 == 0.0 and cfg.traffic_source == "gt_lane_table"
        import yaml
        y = yaml.safe_load(open(REPO / "config/av_stack_config.yaml"))["behavior"]["lane_change"]
        assert y["keep_right_bias_mps2"] == 0.5 and y["traffic_source"] == "gt_lane_table"
        assert yaml.safe_load(open(REPO / "config/exp_ab_lane_change_no_keep_right.yaml"))["behavior"]["lane_change"]["keep_right_bias_mps2"] == 0.0
        assert yaml.safe_load(open(REPO / "config/exp_ab_lane_change_traffic_radar.yaml"))["behavior"]["lane_change"]["traffic_source"] == "radar_candidate"

    def test_harness_l5_passes_then_returns_right(self, tmp_path):
        """L5 on the harness: with the bias the car changes 2 → 1 behind the slow lead, passes, and returns 1 → 2 once the lead is a safe follower."""
        import tests.lane_change_harness as H
        cfg = H._harness_cfg(behavior_overrides={"enabled": True, "keep_right_bias_mps2": 0.5})   # the production bias (the harness default is symmetric)
        tr = H.run_l2_pass_slow_lead(gap0=120.0, duration_s=70.0, cfg=cfg, plant="dynamic")
        s, _ = H.score(tr, tmp_path / "l5.h5")
        assert s["n_changes"] == 2 and s["n_success"] == 2 and s["n_failed"] == 0, s
        reasons = tr.col("reason").astype(str).tolist()
        first = reasons.index("committed"); second = len(reasons) - 1 - reasons[::-1].index("committed")
        assert second > first and "unsafe_follower" not in reasons[second:]                                # the return commits only when the passed lead is safe
        cfg0 = H._harness_cfg(behavior_overrides={"enabled": True, "keep_right_bias_mps2": 0.0})
        s0, _ = H.score(H.run_l2_pass_slow_lead(gap0=120.0, duration_s=70.0, cfg=cfg0, plant="dynamic"), tmp_path / "l2_sym.h5")
        assert s0["n_changes"] == 1                                                                        # symmetric MOBIL: the pass only (L2)


class TestAbortPathSizing:
    """T-LANE-CHANGE-ABORT-PATH-SIZING (2026-11-14): the abort's return path used to be sized like a FULL change (80 m): a matched-state reversal
    that long carried the car ~1 m INTO the lane it had aborted from for 2.5 s (Unity L3 1.03 m at 15 m/s — the body over the divider; harness 0.78).
    `budget` sizes it to the SHORTEST matched-state quintic within the path budget a_rem/(1+ρ) — the bound the change itself is designed to."""

    def test_budget_return_is_shorter_and_within_the_path_budget(self):
        from behavior.lane_change import abort_path_length_m, change_duration_s
        from av_stack.lane_change_reference import LaneChangePath
        cfg = _cfg(tracking_overhead_ratio=0.35, abort_path_sizing="budget")       # the production reserve (ρ 0.35 → a_path 0.73 m/s², T 5.34 s); the one-quintic arm
        v = 15.0; dur, a_rem = change_duration_s(cfg, 3.6, v, None)
        full = dur * v
        path = LaneChangePath.minimum_jerk(0.0, 3.6, 0.0, full, 2, 1, design_speed_mps=v)
        u = 0.18 * full                                                           # the Unity abort point (progress 0.18 on both 11-14 runs)
        a_path = cfg.path_accel_budget_mps2(a_rem)
        L_budget = abort_path_length_m(cfg, path, u, 3.6, v, full, a_rem)
        cfg_legacy = _cfg(tracking_overhead_ratio=0.35, abort_path_sizing="full_change")
        L_legacy = abort_path_length_m(cfg_legacy, path, u, 3.6, v, full, a_rem)
        assert L_legacy == pytest.approx(full) and L_budget < 0.8 * full
        ret = path.reversed_from(u, 3.6, L_budget, 2)
        assert ret.peak_lateral_accel(v) <= a_path * 1.001 and ret.peak_lateral_accel(v) > 0.9 * a_path   # the shortest WITHIN the bound, not far under it
        # the excursion of the reference itself: the physics of arresting the outgoing slope within the budget, well under half a lane
        ys = [ret.offset(u + k * L_budget / 200) for k in range(201)]
        assert 0.1 < (ret.y0 - min(ys)) < 0.6
        # with NO reserve (ρ 0, a 4.6 s change) the outgoing slope at the abort is steeper and the shortest return within the budget is close to the
        # full length — the single quintic spends its budget arresting the slope; a two-phase profile would be the next step if Unity needs it
        cfg0 = _cfg(abort_path_sizing="budget"); dur0, a0 = change_duration_s(cfg0, 3.6, v, None); full0 = dur0 * v
        p0 = LaneChangePath.minimum_jerk(0.0, 3.6, 0.0, full0, 2, 1, design_speed_mps=v)
        assert 0.9 * full0 < abort_path_length_m(cfg0, p0, 0.22 * full0, 3.6, v, full0, a0) <= full0
        # monotone: every shorter length exceeds the budget
        assert path.reversed_from(u, 3.6, 0.7 * L_budget, 2).peak_lateral_accel(v) > a_path

    def test_harness_l3_excursion_halves_with_the_budget_return(self, harness):
        import numpy as np
        out = {}
        for sizing in ("budget", "full_change"):
            tr = harness.run_l3_abort(behavior_overrides={"abort_path_sizing": sizing})
            a = tr.aborts()[0]; st = tr.col("state"); rfo = tr.col("rfo"); L = tr.col("length")
            end = a + 1
            while end < len(st) and st[end] == "abort":
                end += 1
            out[sizing] = (float(rfo[a - 1] - rfo[a:end].min()), float(L[a]), int(tr.col("collided").max()), float(abs(rfo[end - 1] - 3.6)))
        assert out["full_change"][0] > 0.7 and out["budget"][0] < 0.6 and out["budget"][1] < 0.8 * out["full_change"][1]
        assert out["budget"][2] == 0 and out["budget"][3] < 0.05                 # back on the origin lane when the abort path ends

    def test_two_phase_return_is_continuous_and_arrests_first(self):
        """The default: ARREST (current offset / slope / slope rate → rest within the budget) then a from-rest RETURN; continuous at the join."""
        from behavior.lane_change import change_duration_s
        from av_stack.lane_change_reference import LaneChangePath, arrest_then_return, TwoPhaseReturnPath
        cfg = _cfg(tracking_overhead_ratio=0.35)
        v = 15.0; dur, a_rem = change_duration_s(cfg, 3.6, v, None); full = dur * v
        path = LaneChangePath.minimum_jerk(0.0, 3.6, 0.0, full, 2, 1, design_speed_mps=v)
        u = 0.19 * full; a_path = cfg.path_accel_budget_mps2(a_rem)
        ret = arrest_then_return(path, u, 3.6, 2, a_path, v)
        assert isinstance(ret, TwoPhaseReturnPath) and ret.from_lane == 1 and ret.to_lane == 2 and ret.u0 == pytest.approx(u)
        # continuity at the abort point and at the turnaround (offset, slope, slope rate)
        for f_ in ("offset", "slope", "slope_rate"):
            assert getattr(ret, f_)(u + 1e-9) == pytest.approx(getattr(path, f_)(u), abs=1e-6)
        uj = ret.back.u0
        assert ret.arrest.offset(uj) == pytest.approx(ret.back.offset(uj), abs=1e-9) and abs(ret.arrest.slope(uj - 1e-6)) < 1e-4 and abs(ret.slope_rate(uj - 1e-6)) < 1e-5
        # the arrest is at the budget (or the car's current accel if it aborted at the peak), the return at the budget, and the excursion is the arrest's
        bound = max(a_path, abs(path.slope_rate(u)) * v * v * 1.02)
        assert ret.arrest.peak_lateral_accel(v) <= bound * 1.001 and ret.back.peak_lateral_accel(v) <= a_path * 1.001
        ys = [ret.offset(u + k * ret.length_m / 400) for k in range(401)]
        exc = path.offset(u) - min(ys)
        assert 0.1 < exc < 0.5 and min(ys) == pytest.approx(ret.turnaround_offset, abs=1e-4)      # the arrest ends at rest at the turnaround
        # progress monotone 0 → 1, finished after the whole length, idle outside
        pr = [ret.progress(u + k * ret.length_m / 50) for k in range(51)]
        assert pr[0] == 0.0 and pr[-1] == pytest.approx(1.0) and all(b >= a for a, b in zip(pr, pr[1:])) and ret.finished(u + ret.length_m) and not ret.active(u - 0.1)
        assert ret.curvature(u + 2.0) == pytest.approx(-ret.slope_rate(u + 2.0) / (1 + ret.slope(u + 2.0) ** 2) ** 1.5)
        # shorter and far less excursion than the single quintic within the same budget
        from behavior.lane_change import abort_path_length_m
        cfg_b = _cfg(tracking_overhead_ratio=0.35, abort_path_sizing="budget")
        Lb = abort_path_length_m(cfg_b, path, u, 3.6, v, full, a_rem); one = path.reversed_from(u, 3.6, Lb, 2)
        exc_one = one.y0 - min(one.offset(u + k * Lb / 400) for k in range(401))
        assert exc < 0.7 * exc_one

    def test_harness_l3_two_phase_excursion(self, harness):
        import numpy as np
        out = {}
        for sizing in ("two_phase", "budget", "full_change"):
            tr = harness.run_l3_abort(behavior_overrides={"abort_path_sizing": sizing})
            a = tr.aborts()[0]; st = tr.col("state"); rfo = tr.col("rfo")
            end = a + 1
            while end < len(st) and st[end] == "abort":
                end += 1
            out[sizing] = (float(rfo[a - 1] - rfo[a:end].min()), int(tr.col("collided").max()), float(abs(rfo[end - 1] - 3.6)))
        assert out["two_phase"][0] < 0.35 < out["budget"][0] < out["full_change"][0]
        assert out["two_phase"][1] == 0 and out["two_phase"][2] < 0.05



class TestAbortReachableSet:
    """T-LANE-CHANGE-ABORT-REACHABLE-SET (2026-11-14): the abort is a reachability decision — abort iff the two-phase return (arrest at the evasive
    budget abort_lateral_accel_budget_mps2, return at the planned budget) keeps the car's BODY on the origin side of the divider. Phase 0 on the
    12.6 m/s L3 path (excursion incl. the distance already travelled): progress 0.18 / 0.21 → 0.27 / 0.42 m at 1.5 m/s² vs 0.45 / 0.70 at the comfort
    budget; the body stays in lane up to progress ≈ 0.27 (0.25 → 0.67, 0.30 → 1.04 = crosses). The legacy rule (progress < 0.5 alone) aborted there."""

    V = 12.6

    def _path(self, cfg):
        from behavior.lane_change import change_duration_s
        from av_stack.lane_change_reference import LaneChangePath
        dur, a_rem = change_duration_s(cfg, 3.6, self.V, None)
        L = dur * self.V
        return LaneChangePath.minimum_jerk(0.0, 3.6, 0.0, L, 2, 1, design_speed_mps=self.V), L, a_rem

    @pytest.mark.parametrize("prog, comfort_total, evasive_total", [(0.18, 0.45, 0.27), (0.21, 0.70, 0.42)])
    def test_the_evasive_arrest_shortens_the_turnaround_by_the_phase0_table(self, prog, comfort_total, evasive_total):
        from behavior.lane_change import abort_reachable
        cfg_e = _cfg(tracking_overhead_ratio=0.35, abort_lateral_accel_budget_mps2=1.5)
        cfg_c = _cfg(tracking_overhead_ratio=0.35, abort_lateral_accel_budget_mps2=0.0)
        path, L, a_rem = self._path(cfg_e)
        u = prog * L
        _, ce, ye, _ = abort_reachable(cfg_e, path, u, 3.6, 2, 3.6, self.V, a_rem)
        _, cc, yc, _ = abort_reachable(cfg_c, path, u, 3.6, 2, 3.6, self.V, a_rem)
        assert 3.6 - ye == pytest.approx(evasive_total, abs=0.03) and 3.6 - yc == pytest.approx(comfort_total, abs=0.03)
        half_clear = 3.6 / 2 - 1.9 / 2
        assert ce == pytest.approx(half_clear - (3.6 - ye), abs=1e-9) and ce > cc

    @pytest.mark.parametrize("prog, reachable", [(0.10, True), (0.18, True), (0.21, True), (0.25, True), (0.30, False), (0.40, False)])
    def test_the_point_of_no_return_is_derived_not_a_fraction(self, prog, reachable):
        from behavior.lane_change import abort_reachable
        cfg = _cfg(tracking_overhead_ratio=0.35, abort_lateral_accel_budget_mps2=1.5)
        path, L, a_rem = self._path(cfg)
        ok, c, _, _ = abort_reachable(cfg, path, prog * L, 3.6, 2, 3.6, self.V, a_rem)
        assert ok is reachable and (c >= 0) is reachable

    def test_mirror_symmetric(self):
        from behavior.lane_change import abort_reachable, change_duration_s
        from av_stack.lane_change_reference import LaneChangePath
        cfg = _cfg(tracking_overhead_ratio=0.35, abort_lateral_accel_budget_mps2=1.5)
        dur, a_rem = change_duration_s(cfg, 3.6, self.V, None); L = dur * self.V
        left = LaneChangePath.minimum_jerk(0.0, 3.6, 0.0, L, 2, 1, design_speed_mps=self.V)        # lane 2 (+3.6) → lane 1 (0)
        right = LaneChangePath.minimum_jerk(0.0, 0.0, 3.6, L, 1, 2, design_speed_mps=self.V)       # lane 1 (0) → lane 2 (+3.6)
        for prog in (0.15, 0.21, 0.3):
            a = abort_reachable(cfg, left, prog * L, 3.6, 2, 3.6, self.V, a_rem)
            b = abort_reachable(cfg, right, prog * L, 0.0, 1, 3.6, self.V, a_rem)
            assert a[0] == b[0] and a[1] == pytest.approx(b[1], abs=1e-9) and (3.6 - a[2]) == pytest.approx(b[2] - 0.0, abs=1e-9)

    def test_planner_commits_past_an_unreachable_abort_and_aborts_a_reachable_one(self):
        """Unsafe at progress 0.15 → abort (clearance ≥ 0 recorded); unsafe at progress 0.35 → committed_past_abort_point (clearance < 0); the legacy
        progress rule aborts at 0.35."""
        def run(prog, rule):
            p = LaneChangePlanner(_cfg(tracking_overhead_ratio=0.35, abort_decision=rule))
            tr = LaneTraffic(); tr.add(2, 31.0, 10.0)
            for t in (0.0, 0.5, 1.0):
                d = p.step(_obs(t, tr, v=self.V, v0=15.0))
            assert d.state == "changing"
            u0, L = d.path.u0, d.path.length_m
            tr2 = LaneTraffic(); tr2.add(2, 31.0, 10.0); tr2.add(1, -6.0, 15.0)    # a fast follower appears close behind in the target lane
            return p.step(_obs(2.0, tr2, v=self.V, v0=15.0, station=u0 + prog * L, physical=2, target=1))
        d = run(0.15, "reachable_set")
        assert d.reason == "aborted_follower" and d.abort_clearance_m >= 0 and d.target_lane == 2
        d = run(0.35, "reachable_set")
        assert d.reason == "committed_past_abort_point" and d.abort_clearance_m < 0 and d.target_lane == 1
        d = run(0.35, "progress")
        assert d.reason == "aborted_follower" and d.abort_clearance_m < 0                  # the legacy rule aborts into a divider crossing
        rec = d.as_record()
        assert rec["lane_change_abort_clearance_m"] == d.abort_clearance_m and "lane_change_abort_turnaround_m" in rec

    def test_the_progress_ceiling_still_binds(self):
        from behavior.lane_change import abort_reachable
        cfg = _cfg(tracking_overhead_ratio=0.35, abort_progress_max=0.1)
        p = LaneChangePlanner(cfg)
        tr = LaneTraffic(); tr.add(2, 31.0, 10.0)
        for t in (0.0, 0.5, 1.0):
            d = p.step(_obs(t, tr, v=self.V, v0=15.0))
        tr2 = LaneTraffic(); tr2.add(2, 31.0, 10.0); tr2.add(1, -6.0, 15.0)
        d = p.step(_obs(2.0, tr2, v=self.V, v0=15.0, station=d.path.u0 + 0.15 * d.path.length_m, physical=2, target=1))
        assert d.reason == "committed_past_abort_point" and d.abort_clearance_m >= 0     # reachable, but past the ceiling

    def test_the_evasive_budget_is_the_scored_comfort_limit_and_the_widths_agree(self):
        import yaml
        from tools import scoring_registry as reg
        cfg = yaml.safe_load(open(REPO / "config" / "av_stack_config.yaml"))
        lc = cfg["behavior"]["lane_change"]
        assert float(lc["abort_lateral_accel_budget_mps2"]) == reg.LANE_CHANGE_LATERAL_ACCEL_P95_MAX
        assert lc["abort_decision"] == "reachable_set"
        assert abs(float(cfg["safety"]["car_width"]) / 2 - reg.EGO_HALF_WIDTH_M) <= 0.05
        assert LaneChangeConfig.from_config(cfg).car_width_m == float(cfg["safety"]["car_width"])

    def test_harness_l3_evasive_arrest_both_plants(self, harness):
        import numpy as np
        for plant in ("kinematic", "dynamic"):
            tr = harness.run_l3_abort(plant=plant)
            a = tr.aborts()[0]; c = tr.commits()[0]; st = tr.col("state"); rfo = tr.col("rfo")
            end = a + 1
            while end < len(st) and st[end] == "abort":
                end += 1
            exc = float(rfo[c] - rfo[a:end].min())
            assert exc < 0.40 and int(tr.col("collided").max()) == 0 and abs(float(rfo[end - 1]) - 3.6) < 0.06
            assert np.nanmax(tr.col("abort_clearance")[a:a + 1]) >= 0.0
            assert float(np.max(np.abs(tr.col("kappa_ref")[a:end]))) <= 1.5 / tr.col("speed")[a] ** 2 * 1.05

    def test_harness_late_follower_commits_past_and_completes_the_change(self, harness, tmp_path):
        import numpy as np
        # The follower reacts 1.5 s later (abort no longer reachable) and accelerates only to 16 m/s — the scenario L3b follower. Unity's actors do
        # not react to the ego, so a blind 25 m/s follower would rear-end any completed change (next test); the scenario is bounded by what
        # MOBIL's premise (a follower that brakes at ≤ b) and the ego can survive.
        tr = harness.run_l3_abort(follower_accel_at_s=15.0, follower_v_end=16.0)
        r = tr.col("reason")
        rear = tr.col("rear_gap"); rear = rear[np.isfinite(rear)]
        assert not tr.aborts() and (r == "committed_past_abort_point").any() and int(tr.col("collided").max()) == 0
        assert rear.size and rear.min() > 5.0
        cp = int(np.where(r == "committed_past_abort_point")[0][0])
        assert tr.col("abort_clearance")[cp] < 0
        s, sc = harness.score(tr, tmp_path / "l3_late.h5")
        assert s["lane_changes"][0]["outcome"] == "success" and sc["score"] >= 95.0


    def test_harness_counts_a_rear_contact(self, harness):
        """2026-11-15: the harness's collision rule only saw actors AHEAD; a blind 25 m/s follower closing on a completed change now registers."""
        tr = harness.run_l3_abort(follower_accel_at_s=15.0)
        assert (tr.col("reason") == "committed_past_abort_point").any() and int(tr.col("collided").max()) == 1

    def test_the_reachable_set_is_the_cars_the_identified_tracking_margin_moves_the_point_of_no_return(self):
        """Gate N (2026-11-14, 5 L3 runs): the car overshoots the planned turnaround by 0.10–0.14 m → abort_tracking_margin_m 0.15; at progress 0.25 the
        reference's clearance is ≈ +0.23 m (reachable) and the car's ≈ +0.08 (still reachable); at 0.27 the car's is negative."""
        from behavior.lane_change import abort_reachable
        cfg0 = _cfg(tracking_overhead_ratio=0.35, abort_tracking_margin_m=0.0)
        cfg = _cfg(tracking_overhead_ratio=0.35, abort_tracking_margin_m=0.15)
        path, L, a_rem = self._path(cfg)
        flips = []
        for prog in [0.20 + 0.005 * k for k in range(20)]:
            a = abort_reachable(cfg0, path, prog * L, 3.6, 2, 3.6, self.V, a_rem)[0]
            b = abort_reachable(cfg, path, prog * L, 3.6, 2, 3.6, self.V, a_rem)[0]
            flips.append((prog, a, b))
        last_ref = max(p for p, a, _ in flips if a); last_car = max(p for p, _, b in flips if b)
        assert last_car < last_ref and 0.22 <= last_car <= 0.27
        # every gate-N abort (planned clearance ≥ 0.198 m) stays an abort under the margin
        assert all(c - 0.15 >= 0 for c in (0.513, 0.198, 0.513, 0.430, 0.544))


# ── T-LC-DESIGN-SPEED-RAMPING (2026-11-26): the free-flow speed behind a lead ───────────────────────────────────────────────────────────
CRUISE_MPS = 12.0


def _first_change(tr, cfg):
    """The first `changing` window of a trace: the commit speed, the path's design speed (length ÷ its straight-road duration), the fastest the
    car drove on it, and the path's / the car's lateral acceleration p95 on the scorer's grid beside the path's share of the budget."""
    from tools.lane_compliance import lateral_rates
    ch = np.where(tr.col("state").astype(str) == "changing")[0]
    if ch.size == 0:
        return None
    r = np.split(ch, np.where(np.diff(ch) > 1)[0] + 1)[0]; w = slice(r[0], r[-1] + 1)
    t = tr.col("t").astype(float)[w]; v = tr.col("speed").astype(float)[w]
    e = tr.col("e_ref").astype(float)[w]; rfo = tr.col("rfo").astype(float)[w]
    return dict(i0=int(r[0]), v_commit=float(v[0]), v_max=float(v.max()), free_flow=float(tr.col("free_flow").astype(float)[r[0]]),
                length=float(tr.col("length").astype(float)[w][0]),
                design_speed=float(tr.col("length").astype(float)[w][0] / tr.col("duration").astype(float)[w][0]),
                a_path=float(lateral_rates(t, rfo - e)["accel_p95"]), a_car=float(lateral_rates(t, rfo)["accel_p95"]),
                a_path_budget=float(cfg["trajectory"]["lateral_accel_budget_g"]) * G_MPS2
                / (1.0 + float(cfg["behavior"]["lane_change"]["tracking_overhead_ratio"])))


class TestFreeFlowSpeedBehindALead:
    """The planner's free-flow speed v0 does three jobs: it sizes the path (length = v0 × the budget duration), it gates the commit (no change
    below `min_speed_ratio` · v0) and it is MOBIL's desired speed. Until 2026-11-26 the orchestrator handed it the speed governor's output, which
    behind a lead is neither free-flow nor settled — the governor reads a velocity profile REBUILT AROUND THE LEAD and ramps up from its launch
    floor. Corridor stop-and-go probe, 2026-11-25 21:36 (standing start 15.6 m behind a `stop_go` lead, left lane free, cruise 12 m/s): Unity
    committed at 4.0 m/s on a 35 m path sized for 6.8 m/s and drove it out at 9.2 m/s — car lateral accel p95 1.39 against a 1.18 budget. The
    harness reproduces the decision (3.8 m/s, 36 m, 7.0 m/s) and under-reads the consequence: its car gains speed at about half Unity's rate.
    Fixed behind `behavior.lane_change.free_flow_speed_source`: v0 is the lead-free target under the BASE profile (`free_flow_profile`); the
    `legacy` fixture below runs the controller the diagnosis was measured on — BOTH lane-change kill-switches of 2026-11-26 in their legacy
    position (`governor_reference`, and the 0.58 in-lane constant that timed its commit) — so it stays on record as measured."""

    LEGACY = {"free_flow_speed_source": "governor_reference", "in_lane_fraction_source": "legacy_constant", "in_time_prediction": "commit_speed"}
    GUARD_2026_11_26 = {"in_time_prediction": "commit_speed"}      # the in-time guard these records were measured on (T-LC-IN-TIME-BRAKING-LEAD has its own class)

    # Dated numeric reproductions retain their original profile producer.
    @pytest.fixture(scope="class")
    def cfg(self):
        return H._harness_cfg(behavior_overrides={"enabled": True})

    @pytest.fixture(scope="class")
    def launch(self):
        return H.run_corridor_launch_behind_stop_go_lead(cruise_mps=CRUISE_MPS, behavior_overrides=self.GUARD_2026_11_26, legacy_profile_lead_speed=True)

    @pytest.fixture(scope="class")
    def legacy(self):
        return H.run_corridor_launch_behind_stop_go_lead(cruise_mps=CRUISE_MPS, behavior_overrides=self.LEGACY, legacy_profile_lead_speed=True)

    # ── the mechanism, on the kill-switch position ─────────────────────────────────────────────────────────────────────────────────────
    def test_the_governor_reference_is_lead_limited_and_ramping_while_the_acc_follows(self, legacy, cfg):
        gov = legacy.col("gov_target").astype(float); prof = legacy.col("profile_speed").astype(float)
        i0 = legacy.commits()[0]
        assert gov[0] == pytest.approx(float(cfg["trajectory"]["speed_planner"]["launch_speed_floor"]))   # the planner's ramp starts at its launch floor
        assert (legacy.col("owner").astype(str)[:i0] == "acc").all()               # the ACC owns the target on every frame up to the commit
        assert prof[0] == pytest.approx(CRUISE_MPS)                                # the base profile on a straight road: cruise
        assert np.nanmax(prof[1:i0]) < CRUISE_MPS - 3.0                            # … rebuilt around the lead from the first ACC frame on
        assert gov[:i0].max() < CRUISE_MPS - 3.0                                   # so the governor's reference never nears cruise before the commit
        np.testing.assert_array_equal(legacy.col("free_flow").astype(float), gov)  # and that reference IS what the legacy planner is handed

    def test_the_governor_reference_commits_at_launch_speed_on_a_path_the_car_outruns(self, legacy, cfg):
        c = _first_change(legacy, cfg)
        assert c is not None and not legacy.aborts()
        assert c["v_commit"] < 0.5 * CRUISE_MPS                                    # 3.8 m/s: the guard is v ≥ min_speed_ratio · v0, and v0 read 7.0
        assert c["free_flow"] < 0.65 * CRUISE_MPS
        assert c["design_speed"] == pytest.approx(c["free_flow"], rel=0.01)        # the path is sized for the reference it was handed: 36 m, not 62
        assert c["v_max"] > 1.15 * c["design_speed"]                               # driven out at 8.7 m/s, 1.24 × the design speed (Unity 9.16 / 6.81)
        assert c["a_path"] > c["a_path_budget"]                                    # so the PATH asks for more than its share of the budget (0.84 vs 0.785)

    # ── the fix, on the production position ────────────────────────────────────────────────────────────────────────────────────────────
    def test_a_change_behind_a_lead_is_sized_for_the_free_flow_speed(self, launch, cfg):
        c = _first_change(launch, cfg)
        assert c is not None, "the lead is still passed"
        assert c["v_commit"] >= float(cfg["behavior"]["lane_change"]["min_speed_ratio"]) * CRUISE_MPS   # 7.1 m/s at 12.5 s (legacy: 3.8 at 6.3 s)
        assert c["design_speed"] == pytest.approx(CRUISE_MPS, rel=0.01)            # 62 m
        assert c["v_max"] <= 1.02 * c["design_speed"]                              # a path in distance is only as gentle as the speed it is driven at
        assert c["a_path"] <= c["a_path_budget"]                                   # 0.30 against 0.785

    def test_the_free_flow_speed_is_the_base_profile_on_every_frame(self, launch, legacy):
        np.testing.assert_allclose(launch.col("free_flow").astype(float), CRUISE_MPS)   # no ramp, no lead, from frame 0
        i0 = legacy.commits()[0]                                                        # the frames the legacy planner sized its change on
        assert launch.col("gov_target").astype(float)[:i0].max() < CRUISE_MPS - 3.0     # … where the governor's own reference is lead-limited (7.4)

    def test_the_speed_chain_itself_is_untouched(self, launch, legacy):
        """Both switches act inside the lane-change planner only: until the legacy arm commits, both arms drive the same car on the same
        governor reference and the same lead-rebuilt profile (the ACC's free-flow target and the speed loop read the governor, as before)."""
        i0 = legacy.commits()[0]
        for k in ("gov_target", "profile_speed", "speed"):
            np.testing.assert_array_equal(launch.col(k).astype(float)[:i0], legacy.col(k).astype(float)[:i0])

    def test_the_fixed_change_stays_inside_the_lateral_budget(self, launch, tmp_path):
        s, _ = H.score(launch, tmp_path / "launch_fixed.h5")
        assert (s["n_changes"], s["n_aborted"]) == (1, 0) and s["lateral_accel_p95_mps2"] < 0.12 * G_MPS2   # 0.30 m/s²: the sizing defect is gone

    # ── what neither fix covers: T-LC-IN-TIME-BRAKING-LEAD (open) ──────────────────────────────────────────────────────────────────────
    def test_the_in_time_guard_assumes_the_commit_speed_and_the_acc_follows_the_braking_lead(self, launch, cfg):
        """The in-time guard predicts the in-lane time at the COMMIT speed. The stop-and-go lead peaks at 10 s; with the corrected in-lane
        fraction the planner waits for 6.7 m/s and commits at 12.5 s (7.1 m/s: 0.649 × 61.8 m ÷ 7.1 = 5.65 s ≤ 6) — as the lead starts to
        brake. During a change the ACC keeps the lead of the PHYSICAL lane, so the car follows it down to 4.6 m/s until its centre crosses the
        line 4.75 s after the commit, and only then accelerates. With the 0.58 constant the same run committed at 11.2 s (6.5 m/s, the lead at
        its peak, the car still gaining) and was in lane after 5.7 s: the two errors cancelled in that one phase of the lead's cycle."""
        from behavior.lane_change import in_lane_path_fraction
        c = _first_change(launch, cfg); lc = LaneChangeConfig.from_config(cfg)
        assert c["v_commit"] == pytest.approx(7.1, abs=0.1) and c["length"] == pytest.approx(61.8, abs=0.3)
        assert in_lane_path_fraction(lc, 3.6) * c["length"] / c["v_commit"] == pytest.approx(5.65, abs=0.1)      # admitted: ≤ max_duration_s
        t = launch.col("t").astype(float); v = launch.col("speed").astype(float); phys = launch.col("physical").astype(float)
        i0 = c["i0"]; i1 = i0 + int(np.argmax(phys[i0:] != phys[i0]))                                             # the centre crosses the line
        assert t[i1] - t[i0] == pytest.approx(4.75, abs=0.2)
        assert (launch.col("owner").astype(str)[i0:i1] == "acc").all()                                            # the ACC holds the origin-lane lead until then
        assert v[i0:i1].min() < 0.7 * c["v_commit"] and v[i0:i0 + 20].max() > c["v_commit"]                       # still gaining at the commit; 4.6 m/s later

    # the braking-lead reproducer of 11-26 (strict xfail until 2026-12-02) lives on in TestLeadAwareInTimeGuard, passing on the new guard

    def test_the_lint_names_the_sizing_input_on_the_legacy_run_and_passes_the_fixed_one(self, launch, legacy, tmp_path):
        """`tracking_overhead` judges the car against a_rem, which assumes the path is driven at its design speed (length ÷ duration). The legacy
        harness run is INSIDE that budget (its car gains speed at half Unity's rate) and still drove the path at 1.24 × its design speed: the lint
        says so and names the free-flow speed, not ρ. Pool replay 2026-11-26: every change since 11-13 reads ≤ 1.002."""
        import h5py
        from tools.lane_change_analysis import tracking_overhead
        from tools.debug_visualizer.backend import invariant_lint as il
        out = {}
        for name, tr in (("fixed", launch), ("legacy", legacy)):
            p = tmp_path / f"{name}.h5"; H.score(tr, p)
            with h5py.File(p, "r") as f:
                out[name] = (tracking_overhead(f)["changes"][0], il.check_lane_change_decision_contract(f))
        c, lint = out["legacy"]
        assert c["outran_design_speed"] and not c["car_over_budget"] and c["speed_over_design"] > 1.15
        assert c["outran_cause"] == "sizing_input" and c["target_over_design"] > 1.15            # the car was TOLD to drive faster than the path's design speed
        assert c["design_speed_mps"] == pytest.approx(7.0, abs=0.05) and c["length_m"] == pytest.approx(36.0, abs=0.1)
        assert lint["severity"] == "WARN" and "design speed" in lint["detail"] and "free_flow_speed_source" in lint["detail"]
        c, lint = out["fixed"]
        assert not c["outran_design_speed"] and c["speed_over_design"] < 1.0 and c["design_speed_mps"] == pytest.approx(CRUISE_MPS, abs=0.05)
        assert c["outran_cause"] is None and c["target_over_design"] <= 1.0 + 1e-6 and lint["severity"] == "PASS"

    def test_an_overrun_is_attributed_to_the_larger_share(self):
        """The overrun of a path's design speed splits into what the car was told (target ÷ design − 1) and what it added above its own target;
        the rows are Unity's 2026-11-25 / 11-26 corridor changes (car, target → cause) and the two boundaries a single threshold would misread."""
        from tools.lane_change_analysis import outran_cause
        for car, target, cause in ((1.347, 1.354, "sizing_input"),       # legacy 21:36 pass: commanded 9.2 on a path sized for 6.8
                                   (1.112, 1.261, "sizing_input"),       # legacy 14:53 pass: still below a target already above the design speed
                                   (1.088, 1.064, "sizing_input"),       # legacy 14:53 return: design 11.3 under a 12.0 target
                                   (1.060, 1.000, "speed_overshoot"),    # fixed 14:44 return: 12.72 on a 12.0 target and a 12.0 design speed
                                   (1.051, 1.049, "sizing_input"),       # the target carries nearly all of it, though under the tolerance itself
                                   (1.200, 1.051, "speed_overshoot"),    # the car's own overshoot is three times the sizing share
                                   (1.050, 1.300, None), (0.995, 1.000, None), (float("nan"), 1.2, None)):   # not outrun: nothing to attribute
            assert outran_cause(car, target) == cause, (car, target)
        assert outran_cause(1.2, float("nan")) == "unattributed"

    def test_the_lint_warns_on_a_sizing_input_and_not_on_a_car_above_its_own_target(self, launch, tmp_path):
        """The fixed run's recording with the change window rewritten three ways. Car 6 % above a target that equals the design speed (Unity's fixed
        14:44 return) is the speed loop's item: reported in the PASS line, no sizing WARN. The same car under a target 8 % above the design speed is
        a sizing input. With no commanded target in the recording the overrun still warns, and says the cause is not known."""
        import h5py
        from tools.lane_change_analysis import tracking_overhead
        from tools.debug_visualizer.backend import invariant_lint as il
        p = tmp_path / "overrun.h5"; H.score(launch, p)

        def read(target_ratio):
            with h5py.File(p, "r+") as f:
                c0 = tracking_overhead(f)["changes"][0]; i, j = c0["frames"]; vd = c0["design_speed_mps"]
                f["vehicle/speed"][i:j + 1] = 1.06 * vd
                if target_ratio is None:
                    del f["control/target_speed_final"]
                else:
                    f["control/target_speed_final"][i:j + 1] = target_ratio * vd
            with h5py.File(p, "r") as f:
                return tracking_overhead(f)["changes"][0], il.check_lane_change_decision_contract(f)

        c, lint = read(1.00)
        assert (c["outran_design_speed"], c["outran_cause"], c["car_over_budget"]) == (True, "speed_overshoot", False)
        assert lint["severity"] == "PASS" and "above its own speed target" in lint["detail"] and "free_flow_speed_source" not in lint["detail"]
        c, lint = read(1.08)
        assert c["outran_cause"] == "sizing_input" and c["target_over_design"] == pytest.approx(1.08, abs=0.005)
        assert lint["severity"] == "WARN" and "free_flow_speed_source" in lint["detail"] and "1.08 × the design speed" in lint["detail"]
        c, lint = read(None)
        assert c["outran_cause"] == "unattributed" and c["target_over_design"] is None
        assert lint["severity"] == "WARN" and "No commanded target" in lint["detail"]

    def test_a_lead_that_holds_the_car_under_half_the_free_flow_speed_is_not_passed(self):
        """The consequence of `min_speed_ratio` read against the true free-flow speed: behind a stop-and-go lead that peaks at 6 m/s the car
        never reaches 0.5 × 12 m/s, and the planner waits (the legacy arm passes it at 3.4 m/s, on a path sized for 6.6 m/s). A low-speed
        pass in a jam is a different manoeuvre sizing — not built (T-LC-DESIGN-SPEED-RAMPING, open decision)."""
        tr = H.run_corridor_launch_behind_stop_go_lead(top_speed=6.0, cruise_mps=CRUISE_MPS, duration_s=60.0)
        assert not tr.commits() and tr.col("speed").astype(float).max() < 0.5 * CRUISE_MPS
        assert set(tr.col("reason").astype(str)) == {"below_min_speed"}
        assert H.run_corridor_launch_behind_stop_go_lead(top_speed=6.0, cruise_mps=CRUISE_MPS, duration_s=60.0, behavior_overrides=self.LEGACY).commits()


class TestFreeFlowSpeedSource:
    def test_selection_rule(self):
        new, old = _cfg(), _cfg(free_flow_speed_source="governor_reference")
        assert new.free_flow_speed_source == "free_flow_profile"                    # the dataclass default is the fixed position
        assert free_flow_speed(new, 6.9, 12.0) == 12.0 and free_flow_speed(old, 6.9, 12.0) == 6.9
        assert free_flow_speed(new, 6.9, None) == 6.9                               # no profile owns the speed: the governor's reference stands in
        assert free_flow_speed(new, None, None) is None and free_flow_speed(old, None, 12.0) is None

    def test_from_config_reads_the_switch(self):
        base = {"behavior": {"lane_change": {"enabled": True}}}
        assert LaneChangeConfig.from_config(base).free_flow_speed_source == "free_flow_profile"
        base["behavior"]["lane_change"]["free_flow_speed_source"] = "governor_reference"
        assert LaneChangeConfig.from_config(base).free_flow_speed_source == "governor_reference"

    def test_production_config_and_its_kill_switch(self):
        import yaml
        cfg = yaml.safe_load((REPO / "config" / "av_stack_config.yaml").read_text())
        assert cfg["behavior"]["lane_change"]["free_flow_speed_source"] == "free_flow_profile"
        kill = yaml.safe_load((REPO / "config" / "exp_ab_lane_change_free_flow_governor_reference.yaml").read_text())
        assert kill == {"behavior": {"lane_change": {"free_flow_speed_source": "governor_reference"}}}

    def test_the_orchestrator_emits_the_free_flow_target_and_the_planner_reads_it_through_the_one_rule(self):
        """No offline test drives `_pf_run_speed_governor`; this pins the two wiring sites (the Unity confirmation reads the result:
        `control/lane_change_length_m` ÷ `control/lane_change_duration_s` at a commit behind a lead = the cruise target)."""
        import inspect
        import av_stack.orchestrator as orch
        src = inspect.getsource(orch)
        assert "self._velocity_profiler.lookup_speed(self._velocity_profile_base, self._track_odometer_m)" in src   # the BASE profile, never the lead-rebuilt one
        assert "'free_flow_target_speed_mps': free_flow_target," in src
        assert ("v0 = free_flow_speed(planner.cfg, gov.get('governor_target_speed_mps', gov.get('adjusted_target_speed')),\n"
                "                             gov.get('free_flow_target_speed_mps'))") in src


# ── T-LC-IN-LANE-FRACTION (2026-11-26): the in-time feasibility guard against the scorer's in-lane point ────────────────────────────────
def _min_jerk_progress(tau: float) -> float:
    return 10.0 * tau ** 3 - 15.0 * tau ** 4 + 6.0 * tau ** 5


class TestInLaneFractionSource:
    def test_selection_rule(self):
        from av_stack.lane_change_reference import in_lane_fraction
        from behavior.lane_change import IN_LANE_FRACTION_LEGACY, in_lane_path_fraction
        new, old = _cfg(), _cfg(in_lane_fraction_source="legacy_constant")
        assert new.in_lane_fraction_source == "lane_geometry"                       # the dataclass default is the fixed position
        assert in_lane_path_fraction(new, 3.6) == pytest.approx(in_lane_fraction(3.6, new.car_width_m)) == pytest.approx(0.6494, abs=2e-4)
        assert in_lane_path_fraction(new, 3.0) > in_lane_path_fraction(new, 3.6)    # a narrower lane: the same body is inside later
        assert in_lane_path_fraction(old, 3.6) == in_lane_path_fraction(old, 3.0) == IN_LANE_FRACTION_LEGACY == 0.58

    def test_the_planner_is_never_more_optimistic_than_the_scorer(self):
        """The scorer counts the car in the target lane within half lane − `EGO_HALF_WIDTH_M` of its centre (0.9 m → τ 0.6406 on a 3.6 m lane);
        the planner's body is `safety.car_width` (1.9 m → τ 0.6494). The planner's point is the later one, about 0.1 s at 6.7 m/s."""
        from av_stack.lane_change_reference import in_lane_fraction
        from behavior.lane_change import in_lane_path_fraction
        from tools.scoring_registry import EGO_HALF_WIDTH_M
        cfg_yaml = yaml.safe_load(open(REPO / "config/av_stack_config.yaml"))
        c = LaneChangeConfig.from_config(cfg_yaml)
        assert c.car_width_m == cfg_yaml["safety"]["car_width"] >= 2.0 * EGO_HALF_WIDTH_M
        scorer = in_lane_fraction(3.6, 2.0 * EGO_HALF_WIDTH_M)
        assert scorer == pytest.approx(0.6406, abs=2e-4) and _min_jerk_progress(scorer) == pytest.approx(0.75, abs=1e-9)
        assert scorer <= in_lane_path_fraction(c, 3.6) < scorer + 0.02

    def test_from_config_reads_the_switch(self):
        base = {"behavior": {"lane_change": {"enabled": True}}}
        assert LaneChangeConfig.from_config(base).in_lane_fraction_source == "lane_geometry"
        base["behavior"]["lane_change"]["in_lane_fraction_source"] = "legacy_constant"
        assert LaneChangeConfig.from_config(base).in_lane_fraction_source == "legacy_constant"

    def test_production_config_and_its_kill_switch(self):
        cfg = yaml.safe_load((REPO / "config" / "av_stack_config.yaml").read_text())
        assert cfg["behavior"]["lane_change"]["in_lane_fraction_source"] == "lane_geometry"
        kill = yaml.safe_load((REPO / "config" / "exp_ab_lane_change_in_lane_fraction_legacy.yaml").read_text())
        assert kill == {"behavior": {"lane_change": {"in_lane_fraction_source": "legacy_constant"}}}

    def test_the_guard_binds_at_the_speed_the_geometry_gives(self):
        """Planner level, production sizing (0.12 g, ρ 0.50, free-flow 12 m/s): the path is 61.8 m, so the guard admits a commit from
        0.6494 × 61.8 ÷ 6 = 6.69 m/s. The 0.58 constant put that at 5.97 m/s — under `min_speed_ratio`'s 6.0, so it never decided anything."""
        from behavior.lane_change import in_lane_path_fraction
        def last(v, **over):
            p = LaneChangePlanner(_cfg(lateral_accel_budget_g=0.12, tracking_overhead_ratio=0.50, **over))
            tr = LaneTraffic(); tr.add(2, 20.0, v)
            return [p.step(_obs(0.1 * k, tr, v=v, v0=CRUISE_MPS)) for k in range(12)][-1]
        c = _cfg(lateral_accel_budget_g=0.12, tracking_overhead_ratio=0.50)
        L = CRUISE_MPS * duration_from_budget(3.6, 0.12 * G_MPS2 / 1.5)
        assert L == pytest.approx(61.77, abs=0.02) and in_lane_path_fraction(c, 3.6) * L / c.max_duration_s == pytest.approx(6.685, abs=0.005)
        slow, quick = last(6.65), last(6.72)
        assert slow.state == "keep" and slow.reason == "infeasible_budget" and slow.path is None
        assert quick.state == "changing" and quick.path.length_m == pytest.approx(L)
        assert last(6.3, in_lane_fraction_source="legacy_constant").state == "changing"                # the kill-switch: admitted, as on 2026-11-25


class TestInLaneTimeGuard:
    """The planner refuses a change it cannot finish in time: `fraction × path length ÷ speed ≤ max_duration_s`, the fraction being the point
    of the path where the car counts as IN the target lane. The scorer's rule for that point: |cross-track to the target centre| ≤ half lane −
    half body (0.9 m of 3.6, 75 % of the offset done) inside `LANE_CHANGE_T_MAX_S`. The constant was written 0.58 with the comment "progress
    0.75"; 0.58 is 64.75 % of the offset — the 75 % point is τ = 0.6406. While the path was sized for the governor's reference, length ÷ speed
    was the budget duration (≈ 5.2 s) and the guard never bound; sized for cruise (same day) it decides every commit behind a slow lead and
    admits changes the scorer fails. Unity 14:44: committed at 6.57 m/s on 62.5 m, in lane after 6.14 s (the guard's reading: 5.52 s).
    Fixed behind `behavior.lane_change.in_lane_fraction_source`: the fraction is derived from the lane and the body width (`lane_geometry`,
    `av_stack.lane_change_reference.in_lane_fraction`); the `legacy` fixture runs the kill-switch position (`legacy_constant`) so the diagnosis
    stays on record. These records were measured on the COMMIT-SPEED in-time guard of 2026-11-26 (pinned below); the lead-aware guard that
    replaced it as the default on 2026-12-02 (T-LC-IN-TIME-BRAKING-LEAD) has its own class, `TestLeadAwareInTimeGuard`."""

    GUARD_2026_11_26 = {"in_time_prediction": "commit_speed"}
    LEGACY = {"in_lane_fraction_source": "legacy_constant", **GUARD_2026_11_26}

    @pytest.fixture(scope="class")
    def slow(self):
        return H.run_corridor_pass_behind_constant_lead(lead_speed=6.3, cruise_mps=CRUISE_MPS, behavior_overrides=self.GUARD_2026_11_26)

    @pytest.fixture(scope="class")
    def legacy(self):
        return H.run_corridor_pass_behind_constant_lead(lead_speed=6.3, cruise_mps=CRUISE_MPS, behavior_overrides=self.LEGACY)

    # ── the mechanism, on the kill-switch position ─────────────────────────────────────────────────────────────────────────────────────
    def test_the_constant_is_not_the_point_its_comment_names(self):
        from behavior.lane_change import IN_LANE_FRACTION_LEGACY
        assert _min_jerk_progress(IN_LANE_FRACTION_LEGACY) == pytest.approx(0.6475, abs=5e-4)   # 1.27 m of the 3.6 still to go, not 0.9
        assert _min_jerk_progress(0.6406) == pytest.approx(0.75, abs=2e-4)

    def test_the_constant_reads_a_commit_as_in_time_that_the_true_point_puts_past_the_deadline(self, legacy):
        from behavior.lane_change import IN_LANE_FRACTION_LEGACY
        cfg = H._harness_cfg(behavior_overrides={"enabled": True})
        c = _first_change(legacy, cfg); tmax = float(cfg["behavior"]["lane_change"]["max_duration_s"])
        assert c is not None and c["design_speed"] == pytest.approx(CRUISE_MPS, rel=0.01) and c["length"] == pytest.approx(61.8, abs=0.3)
        assert c["v_commit"] == pytest.approx(6.39, abs=0.05)
        assert IN_LANE_FRACTION_LEGACY * c["length"] / c["v_commit"] < tmax < 0.6406 * c["length"] / c["v_commit"]   # 5.61 s admitted; 6.20 s true

    def test_the_constant_admits_a_change_the_scorer_fails(self, legacy, tmp_path):
        s, sc = H.score(legacy, tmp_path / "slow_lead_legacy.h5")
        assert (s["n_changes"], s["n_success"], s["n_failed"]) == (1, 0, 1) and sc["score"] < 70.0                # 66.7
        assert s["lane_changes"][0]["completion_s"] == pytest.approx(6.15, abs=0.1)

    # ── the fix, on the production position ────────────────────────────────────────────────────────────────────────────────────────────
    def test_a_lead_too_slow_to_be_passed_in_time_is_followed(self, slow, tmp_path):
        released = slow.col("t").astype(float) >= 13.0                                       # the harness holds the planner until 12 s
        assert not slow.commits() and set(slow.col("reason").astype(str)[released]) == {"infeasible_budget"}
        s, sc = H.score(slow, tmp_path / "slow_lead.h5")
        assert s["n_changes"] == 0 and sc["score"] == pytest.approx(100.0)                   # following a slow lead costs nothing on LaneCompliance

    @pytest.mark.parametrize("lead_speed, completion_s", [(6.7, 5.8), (7.2, 5.4)])           # 6.7: the slowest constant lead the COMMIT-SPEED guard admits
    def test_a_change_the_planner_commits_to_is_in_lane_in_time_on_the_scorers_ruler(self, lead_speed, completion_s, tmp_path):
        tr = H.run_corridor_pass_behind_constant_lead(lead_speed=lead_speed, cruise_mps=CRUISE_MPS, behavior_overrides=self.GUARD_2026_11_26)
        s, sc = H.score(tr, tmp_path / "lead.h5")
        assert (s["n_changes"], s["n_success"], s["n_failed"]) == (1, 1, 0) and sc["score"] == pytest.approx(100.0)
        assert s["lane_changes"][0]["completion_s"] == pytest.approx(completion_s, abs=0.1)

    def test_the_tool_replays_the_rule_the_recording_was_made_with(self, legacy, tmp_path):
        """`decision_contract` mirrors the planner's guard with the fraction the recording's own config snapshot names: a snapshot without the
        key predates the switch (the constant). The legacy run is consistent under its own rule and a violation under the geometry rule —
        the check has teeth — and the lint reports that as a behaviour-layer WARN."""
        import json
        from tools.lane_change_analysis import decision_contract, in_lane_fraction_of
        from tools.debug_visualizer.backend import invariant_lint as il
        p = tmp_path / "legacy.h5"; H.score(legacy, p)
        def read(source):
            with h5py.File(p, "r+") as f:
                raw = f["meta/runtime_config_json"][0]; snap = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
                snap["behavior"]["lane_change"].pop("in_lane_fraction_source", None)
                if source is not None:
                    snap["behavior"]["lane_change"]["in_lane_fraction_source"] = source
                f["meta/runtime_config_json"][0] = json.dumps(snap)
            with h5py.File(p, "r") as f:
                r = decision_contract(f)
                return r, in_lane_fraction_of(f), il.check_lane_change_decision_contract(f)
        for source in ("legacy_constant", None):
            r, (frac, src), lint = read(source)
            ev = next(e for e in r["events"] if e["kind"] == "commit")
            assert src == r["in_lane_fraction_source"] == "legacy_constant" and frac == 0.58
            assert r["violations"] == [] and ev["in_lane_time_s"] == pytest.approx(5.61, abs=0.05) and lint["severity"] == "PASS"
        r, (frac, src), lint = read("lane_geometry")
        ev = next(e for e in r["events"] if e["kind"] == "commit")
        assert src == "lane_geometry" and frac == pytest.approx(0.6494, abs=2e-4) and ev["in_lane_time_s"] == pytest.approx(6.28, abs=0.05)
        assert len(r["violations"]) == 1 and "in-lane time" in r["violations"][0]["what"] and "max_duration_s" in r["violations"][0]["what"]
        assert lint["severity"] == "WARN" and "in-lane time" in lint["detail"]


class TestCorridorAbortAcceleratingFollower:
    """C4 (2026-11-29, O2), scenario `i79_nb_km37_c4_abort_accelerating_follower`: L3's premise on the corridor's two lanes and the corridor
    overlay. The ego (lane 1) commits 1 → 0 behind a constant 8 m/s lead while the lane-0 car is far enough behind; that car accelerates half
    a second after the commit and the planner aborts on the origin side, then passes and returns. Unity's probes of 2026-11-27 (awake 18:09 /
    asleep 18:13, follower 44.0 m behind at the commit): abort 1.15 / 1.16 s after the commit at progress 0.172 / 0.175, planned body
    clearance 0.585 / 0.581 m, excursion 0.373 / 0.374 m, car 0.108 / 0.105 m beyond the planned turnaround, then a pass and a return, both
    successes. The twin places the follower 40 m behind at the commit. It ranks; Unity certifies.

    The twin exposed a harness defect, pinned by the last test: the lateral controller's speed limit was read from
    `control.longitudinal.max_speed` (12.0 on the corridor overlay) where the orchestrator passes `safety.max_speed` (14.0). That number is
    the LMPC's hard `v ≤ v_max` row, so once the car settled 0.01 m/s above its 12 m/s target the QP was infeasible on every frame, the
    Pure Pursuit fallback took over and steered out of the lane (0.40 of steering on 2 mm of error). Both keys are 17.0 on the highway
    overlay, so L1–L5 never showed it; Unity holds `solved` on every frame above 12.0 m/s."""

    @pytest.fixture(scope="class")
    def c4(self):
        return H.run_corridor_abort_accelerating_follower()

    def test_the_commit_is_the_pass_out_of_the_right_lane(self, c4):
        k = c4.commits()[0]
        assert (c4.lanes, c4.origin_lane) == (2, 1) and (int(c4.col("physical")[k]), int(c4.col("target")[k])) == (1, 0)
        assert float(c4.col("speed")[k]) == pytest.approx(10.39, abs=0.1) and float(c4.col("radar_gap")[k]) == pytest.approx(52.8, abs=1.0)

    def test_the_planner_aborts_on_the_origin_side_and_the_body_stays_in_the_lane(self, c4):
        t = c4.col("t").astype(float); rfo = c4.col("rfo").astype(float); k = c4.commits()[0]
        assert len(c4.aborts()) == 1 and int(c4.col("collided").max()) == 0
        a = c4.aborts()[0]
        assert str(c4.col("reason")[a]) == "aborted_follower" and int(c4.col("target")[a]) == 1
        assert t[a] - t[k] == pytest.approx(1.15, abs=0.1) and float(c4.col("progress")[a - 1]) == pytest.approx(0.184, abs=0.02)   # < 0.5
        assert float(c4.col("abort_clearance")[a]) == pytest.approx(0.51, abs=0.03)                # the planned body clearance to the divider
        window = (t >= t[k]) & (t <= t[a] + 6.0)
        assert 1.8 - rfo[window].min() == pytest.approx(0.47, abs=0.03)                            # the scorer's bar is 0.9: half lane − half body
        assert abs(rfo[np.searchsorted(t, t[a] + 6.0)] - 1.8) < 0.05                               # back on the origin centre within 6 s
        margin = float(c4.behavior_cfg.get("abort_tracking_margin_m", 0.20))
        assert np.abs(c4.col("e_ref").astype(float)[c4.col("state").astype(str) == "abort"]).max() < margin   # 0.13 m; Unity 0.108 / 0.105

    def test_the_pass_and_the_return_follow_and_the_scorer_grades_the_abort_justified(self, c4, tmp_path):
        s, sc = H.score(c4, tmp_path / "c4.h5")
        assert [(c["from"], c["to"], c["outcome"]) for c in s["lane_changes"]] == [(1, 0, "aborted_justified"), (1, 0, "success"), (0, 1, "success")]
        assert (s["n_failed"], s["n_aborted"]) == (0, 0) and sc["score"] == pytest.approx(100.0)
        from tools.lane_change_analysis import reference_replay
        with h5py.File(tmp_path / "c4.h5", "r") as f:
            rr = reference_replay(f)
        assert rr["status"] == "ok" and rr["n_aborted"] == 1 and rr["max_abs_diff_m"] < 1e-5

    def test_the_lmpc_keeps_its_solver_once_the_car_settles_on_the_target_speed(self, c4):
        cfg = H._harness_cfg(overlay="config/acc_corridor.yaml")
        assert cfg["safety"]["max_speed"] > cfg["trajectory"]["target_speed"] == cfg["control"]["longitudinal"]["max_speed"]   # the two keys differ here
        between = np.isin(c4.col("state").astype(str), ("keep", "prepare", "cooldown"))
        assert float(c4.col("speed").astype(float).max()) > float(cfg["trajectory"]["target_speed"])   # the condition is exercised
        assert not c4.col("lmpc_fallback").any() and set(c4.col("regime").astype(int)) == {H.LMPC}
        assert np.abs(c4.col("e_ref").astype(float)[between]).max() < 0.05                         # 0.02 m; 3.6 m on the old limit


class TestLeadAwareInTimeGuard:
    """T-LC-IN-TIME-BRAKING-LEAD (2026-12-02): `behavior.lane_change.in_time_prediction: idm_following` — the in-time guard predicts the in-lane time of the car
    DRIVEN by the production IDM behind the lead it is leaving (that lead extrapolated at its filtered deceleration, held if accelerating) against
    max_duration_s − in_time_margin_s, instead of holding the commit speed. Behind a stop-and-go lead the commit-speed rule admitted exactly the commits
    that landed on the lead's braking phase (55-cell harness grid 12-01: the production lead's four admitted commits all late, 6.15–13.85 s) and refused
    the three that succeed — the commit speed is the lead's speed lagged, so it first clears the floor as the lead brakes. PROMOTED 2026-12-02 on the Unity A/B
    (both regimes; tasks.md); the fixtures here name their arm explicitly so the record does not move with the default."""

    NEW = {"in_time_prediction": "idm_following"}
    OLD = {"in_time_prediction": "commit_speed"}

    # Dated numeric reproductions retain their original profile producer.
    @pytest.fixture(scope="class")
    def guarded(self):
        return H.run_corridor_launch_behind_stop_go_lead(cruise_mps=CRUISE_MPS, behavior_overrides=self.NEW, legacy_profile_lead_speed=True)

    @pytest.fixture(scope="class")
    def legacy_guard(self):
        return H.run_corridor_launch_behind_stop_go_lead(cruise_mps=CRUISE_MPS, behavior_overrides=self.OLD, legacy_profile_lead_speed=True)

    @pytest.fixture(scope="class")
    def fast_lead(self):
        """A 10 m/s stop-and-go lead with the planner released at 14 s — the release the legacy guard turns into a braking-phase commit."""
        return {arm: H.run_corridor_launch_behind_stop_go_lead(top_speed=10.0, cruise_mps=CRUISE_MPS, planner_start_s=14.0, duration_s=45.0,
                                                                behavior_overrides={"in_time_prediction": arm}, legacy_profile_lead_speed=True) for arm in ("idm_following", "commit_speed")}

    @staticmethod
    def _first(tr):
        t = tr.col("t").astype(float); v = tr.col("speed").astype(float); st = tr.col("state").astype(str); pred = tr.col("in_lane_predicted").astype(float)
        i0 = int(np.flatnonzero(st == "changing")[0]); L = float(tr.col("length").astype(float)[i0])
        s_rel = np.concatenate(([0.0], np.cumsum(0.5 * (v[i0 + 1:] + v[i0:-1]) * np.diff(t[i0:])))); hit = np.flatnonzero(s_rel >= 0.649 * L)
        return dict(i0=i0, t=float(t[i0]), v=float(v[i0]), lead_v=float(tr.actors[0].profile.speed_at(t[i0])), predicted=float(pred[i0]),
                    in_lane_s=float(t[i0 + hit[0]] - t[i0]) if hit.size else float("inf"), L=L)

    # ── the reproducer of 11-26, passing ───────────────────────────────────────────────────────────────────────────────────────────────
    def test_a_change_committed_behind_a_lead_that_then_brakes_is_in_lane_in_time(self, guarded, tmp_path):
        """The 11-26 strict xfail. The guard admits the commit EARLIER — at 11.2 s / 6.5 m/s, while the lead still runs near its 8 m/s peak — because the
        prediction follows the lead rather than the ego's own slower speed, and the change is in lane after 5.8 s against a 5.45 s prediction."""
        c = self._first(guarded)
        assert len(guarded.commits()) == 1 and c["t"] == pytest.approx(11.2, abs=0.3) and c["v"] == pytest.approx(6.49, abs=0.3)
        assert c["lead_v"] > 7.5 and 5.0 <= c["predicted"] <= 5.5 and c["in_lane_s"] <= 6.0
        s, sc = H.score(guarded, tmp_path / "launch_guarded.h5")
        assert (s["n_changes"], s["n_success"], s["n_failed"], s["n_aborted"]) == (1, 1, 0, 0) and sc["score"] == pytest.approx(100.0)

    def test_the_commit_speed_rule_commits_on_the_braking_phase_and_fails(self, legacy_guard, tmp_path):
        """The record the fix is measured against: the legacy guard refuses 10.2–11.45 s (the ego under 6.7 m/s) and admits 12.5 s / 7.1 m/s as the lead
        brakes; the recorded prediction there is the commit-speed number (5.65 s), the car is in lane after 6.55 s — scored `failed`."""
        c = self._first(legacy_guard); reason = legacy_guard.col("reason").astype(str); t = legacy_guard.col("t").astype(float)
        assert c["t"] == pytest.approx(12.5, abs=0.2) and c["v"] == pytest.approx(7.09, abs=0.2) and c["lead_v"] < 7.0
        assert c["predicted"] == pytest.approx(5.65, abs=0.1) and c["in_lane_s"] > 6.0
        inf = np.flatnonzero(reason == "infeasible_budget"); assert inf.size > 0 and t[inf].min() > 10.0 and t[inf].max() < c["t"]
        s, _ = H.score(legacy_guard, tmp_path / "launch_legacy_guard.h5")
        assert (s["n_changes"], s["n_success"], s["n_failed"]) == (1, 0, 1)

    def test_the_guard_waits_out_a_braking_lead_and_commits_on_its_next_peak(self, fast_lead, tmp_path):
        """Released at 14 s behind the 10 m/s lead, the legacy guard commits at 15.0 s with the lead at 5 m/s and braking (predicted 4.74 s at the commit
        speed; in lane after 8.6 s, failed). The new guard refuses that whole phase — every refused frame's recorded prediction is above the bar — and
        commits on the next peak (30.5 s, lead ≈ 9.9 m/s), in lane after 4.8 s against a 4.6 s prediction."""
        old, new = fast_lead["commit_speed"], fast_lead["idm_following"]
        co = self._first(old); assert co["t"] == pytest.approx(15.0, abs=0.2) and co["lead_v"] < 5.5 and co["in_lane_s"] > 8.0
        cn = self._first(new); assert cn["t"] == pytest.approx(30.5, abs=0.6) and cn["lead_v"] > 9.5 and cn["in_lane_s"] <= 5.5 and cn["predicted"] <= 5.5
        reason = new.col("reason").astype(str); pred = new.col("in_lane_predicted").astype(float); t = new.col("t").astype(float)
        refused = np.flatnonzero(reason == "infeasible_budget")
        assert refused.size >= 40 and t[refused].min() >= 14.0 and t[refused].max() <= 18.0 and np.nanmin(pred[refused]) > 5.5
        so, _ = H.score(old, tmp_path / "fast_old.h5"); sn, scn = H.score(new, tmp_path / "fast_new.h5")
        assert (so["n_success"], so["n_failed"]) == (0, 1) and (sn["n_success"], sn["n_failed"]) == (1, 0) and scn["score"] == pytest.approx(100.0)

    # ── the prediction on the 55-cell grid (tests/fixtures/lane_change_in_time_grid.json) ────────────────────────────────────────────────
    def test_the_prediction_classifies_the_grid_cells(self):
        """Planner-sized commits behind three stop-and-go leads with the guard disabled, the truth being the time the car needed to cover the in-lane
        distance. With the production margin the rule admits no cell that was late, and the cells it refuses although they made it sit on the bar."""
        import json
        from behavior.lane_change import LaneChangeConfig, Neighbour, predict_in_lane_time_s
        fx = json.loads((Path(__file__).parent / "fixtures" / "lane_change_in_time_grid.json").read_text())
        cfg = LaneChangeConfig.from_config(H._harness_cfg(behavior_overrides={"enabled": True, **self.NEW}))
        bar = cfg.max_duration_s - cfg.in_time_margin_s
        admitted_fail, refused_ok, bias = [], [], []
        for c in fx["cells"]:
            p = predict_in_lane_time_s(cfg, fx["lane_width_m"], c["L"], c["v_c"], fx["free_flow_mps"], Neighbour(c["gap"], c["lead_v"]), c["lead_a"])
            ok = c["t_in"] <= cfg.max_duration_s
            if p <= bar and not ok: admitted_fail.append(c)
            if p > bar and ok: refused_ok.append(c)
            if p <= bar: bias.append(c["t_in"] - p)
        assert len(fx["cells"]) == 55 and sum(c["t_in"] <= cfg.max_duration_s for c in fx["cells"]) == 18
        assert admitted_fail == [] and len(refused_ok) <= 3 and all(c["t_in"] >= 5.85 for c in refused_ok)
        assert min(bias) >= -0.05 and max(bias) <= cfg.in_time_margin_s + 0.15      # the margin's ruler: truth − prediction, +0.30 median / +0.60 max on the grid

    def test_the_lead_acceleration_estimator_follows_a_stop_and_go_lead_through_uneven_frames(self):
        from behavior.lane_change import LaneTraffic, LeadAccelerationEstimator
        est = LeadAccelerationEstimator(tau_s=0.5); t = 0.0; errs = []; dts = (0.034, 0.070)
        for k in range(int(20.0 / 0.052)):
            t += dts[k % 2]
            tr = LaneTraffic(); tr.add(1, 20.0, 8.0 * 0.5 * (1.0 - math.cos(2.0 * math.pi * t / 20.0)), ahead=True)
            est.update(t, tr)
            if t > 2.0:
                errs.append(est.accel(1) - 8.0 * math.pi / 20.0 * math.sin(2.0 * math.pi * t / 20.0))
        assert max(abs(e) for e in errs) < 0.25 and abs(float(np.mean(errs))) < 0.05            # a 0.5 s lag on a 20 s sinusoid, no bias
        assert est.accel(0) == 0.0                                                                 # a lane without a leader
        tr = LaneTraffic(); tr.add(1, 60.0, 3.0, ahead=True); est.update(t + 0.05, tr)            # a different car (the gap jumps 40 m): the estimate restarts
        assert est.accel(1) == 0.0

    def test_commit_speed_is_the_legacy_rule(self, legacy_guard, guarded):
        """The kill-switch arm is the 11-26 guard bit for bit: the recorded prediction on every evaluated frame equals fraction × length ÷ speed; the base
        config (no override) is the promoted `idm_following` arm, and the two arms decide differently on this scenario."""
        from behavior.lane_change import LaneChangeConfig, in_lane_path_fraction
        cfg = LaneChangeConfig.from_config(H._harness_cfg(behavior_overrides={"enabled": True, **self.OLD}))
        reason = legacy_guard.col("reason").astype(str); pred = legacy_guard.col("in_lane_predicted").astype(float); v = legacy_guard.col("speed").astype(float)
        dur = legacy_guard.col("duration").astype(float); free = legacy_guard.col("free_flow").astype(float)
        k = np.flatnonzero(np.isin(reason, ("confirming", "committed", "infeasible_budget")) & np.isfinite(dur))
        assert k.size > 10
        expect = in_lane_path_fraction(cfg, 3.6) * dur[k] * np.maximum(v[k], free[k]) / np.maximum(v[k], 0.5)
        np.testing.assert_allclose(pred[k], expect, rtol=1e-6, atol=1e-6)
        default = H.run_corridor_launch_behind_stop_go_lead(cruise_mps=CRUISE_MPS, legacy_profile_lead_speed=True)          # the base config: idm_following since the promotion of 2026-12-02
        assert default.col("reason").astype(str).tolist() == guarded.col("reason").astype(str).tolist() != reason.tolist()

    @pytest.mark.parametrize("lead_speed, passed, completion_s", [(6.7, False, None), (7.2, False, None), (7.4, True, 5.35), (8.0, True, 4.95)])
    def test_the_slowest_constant_lead_passed_moves_from_6_7_to_7_3_mps(self, lead_speed, passed, completion_s, tmp_path):
        """The margin's whole cost on a CONSTANT lead, where the prediction is exact (completion within 0.05 s of it): the commit-speed guard passed any lead
        from 6.69 m/s (40.1 m in 6.0 s); the lead-aware default admits from ≈ 7.3 m/s (40.1 m in 5.5 s). 6.7 and 7.2 m/s leads are followed — an ODD change,
        recorded for the user (2026-12-02)."""
        tr = H.run_corridor_pass_behind_constant_lead(lead_speed=lead_speed, cruise_mps=CRUISE_MPS)      # the base config: idm_following
        s, sc = H.score(tr, tmp_path / "constant_lead.h5"); pred = tr.col("in_lane_predicted").astype(float); reason = tr.col("reason").astype(str)
        if not passed:
            assert s["n_changes"] == 0 and np.nanmin(pred[reason == "infeasible_budget"]) > 5.5 and sc["score"] == pytest.approx(100.0)
        else:
            c = self._first(tr)
            assert (s["n_changes"], s["n_success"], s["n_failed"]) == (1, 1, 0) and sc["score"] == pytest.approx(100.0)
            assert s["lane_changes"][0]["completion_s"] == pytest.approx(completion_s, abs=0.1) and abs(c["in_lane_s"] - c["predicted"]) <= 0.1

    def test_the_recorded_prediction_replays_from_the_leader_table(self, guarded, legacy_guard, tmp_path):
        """`decision_contract` replays the guard's rule from the recording's own per-lane leader table through the planner's function: the recorded
        prediction and its replay agree, the commit sits inside the bar, and the legacy arm's contract is untouched."""
        from tools.lane_change_analysis import decision_contract
        guarded.write_h5(tmp_path / "guarded.h5"); legacy_guard.write_h5(tmp_path / "legacy.h5")
        with h5py.File(tmp_path / "guarded.h5", "r") as f:
            dc = decision_contract(f)
        ev = [e for e in dc["events"] if e["kind"] == "commit"][0]
        assert dc["in_time_prediction"] == "idm_following" and dc["in_time_margin_s"] == pytest.approx(0.5)
        assert ev["in_lane_predicted_s"] == pytest.approx(5.45, abs=0.1) and abs(ev["in_lane_predicted_replay_s"] - ev["in_lane_predicted_s"]) <= 0.10
        assert dc["violations"] == []
        with h5py.File(tmp_path / "legacy.h5", "r") as f:
            dl = decision_contract(f)
        el = [e for e in dl["events"] if e["kind"] == "commit"][0]
        assert dl["in_time_prediction"] == "commit_speed" and el["in_lane_time_s"] == pytest.approx(el["in_lane_predicted_s"], abs=0.05) and dl["violations"] == []

