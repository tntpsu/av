"""tools/analyze/lane_change_scenario_gate.py — the nightly ACC sweep's verdict for the lane-change scenarios (T-NIGHTLY-LANE-CHANGE-SCENARIO, 2026-11-14).

The expectation tables are pure functions of a facts dict (`evaluate`), tested here on synthetic facts shaped like `gather`'s output; the
recording reader is exercised once on a real lane-change recording when one is on disk (skipped otherwise — recordings cycle nightly)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
_spec = importlib.util.spec_from_file_location("lane_change_scenario_gate", REPO / "tools" / "analyze" / "lane_change_scenario_gate.py")
G = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(G)  # type: ignore[union-attr]


def _facts(scenario: str, **over) -> dict:
    """A PASSing L5 run's facts (two successes, keep-right return after the dwell), overridable per test."""
    F = {
        "recording": "r.h5", "scenario": scenario, "n_frames": 1900, "duration_s": 90.0, "overall": 96.9, "experiment_arm": "",
        "layers": {"Perception": 71.0, "Trajectory": 99.3, "Control": 99.9, "LongitudinalComfort": 100.0, "Safety": 100.0, "SignalIntegrity": 100.0,
                   "SpeedCompliance": 100.0, "LaneCompliance": 100.0},
        "lane_compliance": {"score": 100.0, "changes": [(32.3, 2, 1, "success", 3.9), (56.0, 1, 2, "success", 4.7)], "n_success": 2, "n_failed": 0,
                            "n_aborted": 0, "n_aborted_justified": 0, "abort_returns": [], "lateral_accel_p95": 0.67, "n_unintended_crossings": 0,
                            "time_in_target_frac": 1.0},
        "reasons": {"committed": 2, "changing": 400, "cooldown": 300, "no_incentive": 900, "confirming": 60},
        "events": [{"frame": 700, "kind": "commit", "reason": "committed", "t_s": 32.3, "from": 2, "to": 1, "incentive_mps2": 1.1, "safety_margin_mps2": 3.9,
                    "duration_s": 5.3, "min_gap_m": 40.0, "target_lane_follower_gap_m": None},
                   {"frame": 1200, "kind": "commit", "reason": "committed", "t_s": 56.0, "from": 1, "to": 2, "incentive_mps2": 0.4, "safety_margin_mps2": 2.5,
                    "duration_s": 5.3, "min_gap_m": None, "target_lane_follower_gap_m": 37.0}],
        "tracking_overhead": {"status": "ok", "rho_planner": 0.35, "changes": [
            {"car_p95": 0.62, "path_p95": 0.55, "rho_measured": 0.13, "a_rem": 0.98, "peak_abs_error_m": 0.07, "car_over_budget": False, "under_reserved": False},
            {"car_p95": 0.67, "path_p95": 0.58, "rho_measured": 0.16, "a_rem": 0.98, "peak_abs_error_m": 0.06, "car_over_budget": False, "under_reserved": False}]},
        "decision_contract": {"status": "ok", "violations": []}, "config": {"enabled": True, "min_dwell_s": 5.0, "abort_progress_max": 0.5},
        "aborts": [], "collisions": 0, "ttc_min_s": 20.2, "acc_active_frac": 0.6, "min_gap_in_manoeuvre_m": 32.6, "target_switches": 2,
        "lint": {"fail": [], "warn": []},
    }
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(F.get(k), dict):
            F[k] = {**F[k], **v}
        else:
            F[k] = v
    return F


def _failed(R):
    return {c["name"] for c in R["checks"] if not c["ok"] and c["severity"] == "FAIL"}


class TestTables:
    def test_every_registry_scenario_has_a_table(self):
        reg_rows = [ln for ln in (REPO / ".claude" / "docs" / "scenario_registry.md").read_text().splitlines()
                    if ("highway_3lane_l" in ln or "_c1_pass_and_return" in ln) and ln.startswith("|")]
        ids = {ln.split("|")[1].strip().strip("`") for ln in reg_rows}
        assert ids == set(G.EXPECTATIONS) == set(G.SHORT_ID)

    def test_every_scenario_whose_header_names_this_tool_has_a_table(self):
        """2026-11-27: the registry filter above knows the scenarios it was written for. The scenario FILE says who judges it (`# Verdict:`), so a
        lane-change scenario added on a new road without a table — or a table left behind by a deleted scenario — fails here, whatever its name."""
        judged = {y.stem for y in (REPO / "tracks" / "scenarios").glob("*.yml")
                  if any(ln.startswith("# Verdict:") and "lane_change_scenario_gate.py" in ln for ln in y.read_text().splitlines()[:40])}
        assert judged == set(G.EXPECTATIONS)

    def test_not_a_lane_change_scenario(self):
        assert G.evaluate(_facts("highway_h2_steady"))["verdict"] == "NOT_A_LANE_CHANGE_SCENARIO"


class TestL5:
    def test_pass_and_return_passes(self):
        R = G.evaluate(_facts("highway_3lane_l5_pass_and_return"))
        assert R["verdict"] == "PASS" and R["note"].startswith("(lane: L5: 2 success, LC 100, coll 0, TTC 20.2, lint F0 W0, car p95 0.67, lateral 96.9")

    def test_return_before_the_dwell_or_unsafe_fails(self):
        F = _facts("highway_3lane_l5_pass_and_return", lane_compliance={"changes": [(32.3, 2, 1, "success", 3.9), (37.0, 1, 2, "success", 4.7)]})
        assert "return_after_dwell" in _failed(G.evaluate(F))
        F = _facts("highway_3lane_l5_pass_and_return")
        F["events"][1]["safety_margin_mps2"] = -0.4
        assert "return_commit_safe" in _failed(G.evaluate(F))

    def test_one_change_only_fails_and_the_promotion_bar_only_warns(self):
        F = _facts("highway_3lane_l5_pass_and_return", lane_compliance={"changes": [(32.3, 2, 1, "success", 3.9)], "n_success": 1})
        assert "two_changes_pass_then_return" in _failed(G.evaluate(F))
        F = _facts("highway_3lane_l5_pass_and_return")
        F["tracking_overhead"]["changes"][0]["car_p95"] = 0.97          # over the 0.95 header bar, under the planner's a_rem 0.98
        R = G.evaluate(F)
        assert R["verdict"] == "WARN" and not _failed(R)
        F["tracking_overhead"]["changes"][0]["car_over_budget"] = True   # over the planner's own budget: the reserve failed
        assert "car_within_budget" in _failed(G.evaluate(F))


C1 = "i79_nb_km37_c1_pass_and_return"


def _c1(**over) -> dict:
    """A PASSing C1 run's facts: the corridor has two lanes, ego lane 1 — the pass is 1 → 0, the return 0 → 1; a_rem as the planner sized it at 0.12 g."""
    base = dict(
        lane_compliance={"changes": [(36.2, 1, 0, "success", 4.0), (61.4, 0, 1, "success", 3.5)], "lateral_accel_p95": 0.79},
        events=[{"frame": 780, "kind": "commit", "reason": "committed", "t_s": 36.2, "from": 1, "to": 0, "incentive_mps2": 0.39, "safety_margin_mps2": 3.3,
                 "duration_s": 5.45, "min_gap_m": 45.3, "target_lane_follower_gap_m": None},
                {"frame": 1320, "kind": "commit", "reason": "committed", "t_s": 61.4, "from": 0, "to": 1, "incentive_mps2": 0.36, "safety_margin_mps2": 2.5,
                 "duration_s": 5.54, "min_gap_m": None, "target_lane_follower_gap_m": 35.0}],
        tracking_overhead={"rho_planner": 0.5, "changes": [
            {"car_p95": 0.67, "path_p95": 0.58, "rho_measured": 0.15, "a_rem": 1.05, "peak_abs_error_m": 0.05, "car_over_budget": False, "under_reserved": False},
            {"car_p95": 0.81, "path_p95": 0.66, "rho_measured": 0.22, "a_rem": 1.01, "peak_abs_error_m": 0.09, "car_over_budget": False, "under_reserved": False}]},
        overall=99.4, ttc_min_s=20.0)
    return _facts(C1, **{**base, **over})


class TestC1:
    """2026-11-27 (O2): pass and return on a real two-lane road — L5's table in the corridor's lane indices, the promotion bar read against a_rem."""

    def test_pass_and_return_passes(self):
        R = G.evaluate(_c1())
        assert R["verdict"] == "PASS" and R["note"].startswith("(lane: C1: 2 success, LC 100, coll 0, TTC 20.0, lint F0 W0, car p95 0.81, lateral 99.4")

    def test_the_highway_lane_indices_are_not_the_corridors(self):
        """L5's facts (2 → 1 then 1 → 2) are a different road: on the corridor they are neither the pass nor a return into lane 1."""
        assert {"two_changes_pass_then_return", "return_commit_safe"} <= _failed(G.evaluate(_facts(C1)))
        assert {"two_changes_pass_then_return", "return_commit_safe"} <= _failed(G.evaluate(_facts("highway_3lane_l5_pass_and_return", **{
            k: _c1()[k] for k in ("lane_compliance", "events", "tracking_overhead")})))

    def test_return_before_the_dwell_or_unsafe_fails(self):
        F = _c1(lane_compliance={"changes": [(36.2, 1, 0, "success", 4.0), (42.0, 0, 1, "success", 3.5)]})
        assert "return_after_dwell" in _failed(G.evaluate(F))
        F = _c1()
        F["events"][1]["safety_margin_mps2"] = -0.4
        assert "return_commit_safe" in _failed(G.evaluate(F))

    def test_one_change_only_fails(self):
        F = _c1(lane_compliance={"changes": [(36.2, 1, 0, "success", 4.0)], "n_success": 1})
        assert "two_changes_pass_then_return" in _failed(G.evaluate(F))

    def test_the_promotion_bar_is_a_fraction_of_a_rem(self):
        """0.97 m/s² is over L5's 0.95 constant and under 0.968 × a_rem 1.05 = 1.017: no WARN here. 1.03 is over the bar and under the FAIL (a_rem + 0.05)."""
        F = _c1()
        F["tracking_overhead"]["changes"][0]["car_p95"] = 0.97
        assert G.evaluate(F)["verdict"] == "PASS"
        F["tracking_overhead"]["changes"][0]["car_p95"] = 1.03
        R = G.evaluate(F)
        assert R["verdict"] == "WARN" and not _failed(R) and [c["name"] for c in R["checks"] if not c["ok"]] == ["accel_p95_promotion_bar"]
        F["tracking_overhead"]["changes"][0]["car_over_budget"] = True   # over the planner's own budget: the universal FAIL, unchanged
        assert "car_within_budget" in _failed(G.evaluate(F))

    def test_the_bar_sits_below_the_fail_at_any_budget(self):
        """Why a fraction of a_rem and not of the budget: the WARN must come before the FAIL (a_rem + 0.05) whatever the planner sized."""
        assert G.CORRIDOR_ACCEL_P95_WARN_FRACTION == pytest.approx(0.968, abs=5e-4)
        for a_rem in (0.5, 0.98, 1.05, 1.5):
            assert G.CORRIDOR_ACCEL_P95_WARN_FRACTION * a_rem < a_rem + 0.05


class TestL2:
    def test_first_change_is_the_pass(self):
        assert G.evaluate(_facts("highway_3lane_l2_pass_slow_lead"))["verdict"] == "PASS"
        F = _facts("highway_3lane_l2_pass_slow_lead", lane_compliance={"changes": [(32.3, 2, 1, "failed", None)], "n_success": 0, "n_failed": 1})
        assert {"first_change_is_the_pass", "no_failed_or_unjustified_abort"} <= _failed(G.evaluate(F))

    def test_gap_and_accel_gates(self):
        F = _facts("highway_3lane_l2_pass_slow_lead", min_gap_in_manoeuvre_m=6.0, lane_compliance={"lateral_accel_p95": 1.6})
        assert {"min_gap_in_manoeuvre", "lateral_accel_p95"} <= _failed(G.evaluate(F))


class TestL4:
    def test_stay_passes_only_when_the_follower_was_judged(self):
        F = _facts("highway_3lane_l4_stay_when_unsafe", lane_compliance={"changes": [], "n_success": 0}, events=[], target_switches=0,
                   tracking_overhead={"status": "absent", "changes": [], "rho_planner": 0.35})
        F["reasons"] = {"unsafe_follower": 1011, "unsafe_leader": 200, "no_incentive": 600}
        R = G.evaluate(F)
        assert R["verdict"] == "PASS" and "L4: 0 success" in R["note"]
        F["reasons"] = {"no_incentive": 1800}                              # the table never saw the actor: a vacuous "stay"
        assert "follower_observed_and_judged" in _failed(G.evaluate(F))
        F = _facts("highway_3lane_l4_stay_when_unsafe"); F["reasons"] = {"unsafe_follower": 500, "committed": 1}
        assert {"zero_changes", "committed_never"} <= _failed(G.evaluate(F))


class TestL3:
    def _l3(self, **over):
        base = _facts("highway_3lane_l3_abort_accelerating_follower",
                      lane_compliance={"changes": [(35.7, 2, 1, "aborted_justified", None), (49.6, 2, 1, "success", 5.5), (71.2, 1, 2, "success", 4.7)],
                                       "n_success": 2, "n_aborted_justified": 1, "abort_returns": [36.9]},
                      aborts=[{"t_s": 36.9, "reason": "aborted_follower", "margin_mps2": -0.03, "progress_at_abort": 0.18, "commit_t_s": 35.7,
                               "excursion_m": 0.55, "offset_from_origin_at_return_s_m": 0.01, "abort_path_length_m": 57.0, "abort_path_end_s": 41.0}],
                      reasons={"committed": 3, "aborted_follower": 1, "aborting": 140, "changing": 350, "unsafe_follower": 96, "no_incentive": 700})
        for k, v in over.items():
            base[k] = v
        return base

    def test_justified_abort_then_legitimate_pass_and_return_passes(self):
        assert G.evaluate(self._l3())["verdict"] == "PASS"

    def test_the_whole_abort_excursion_is_judged(self):
        F = self._l3(); F["aborts"][0]["excursion_m"] = 1.03              # the 11-14 legacy return: the body over the divider
        R = G.evaluate(F)
        assert "abort_excursion" in _failed(R) and "whole abort" in [c for c in R["checks"] if c["name"] == "abort_excursion"][0]["detail"]

    def test_a_car_exactly_back_on_the_origin_position_passes(self):
        F = self._l3(); F["aborts"][0]["offset_from_origin_at_return_s_m"] = 0.0   # 2026-11-18 `174750`: 0.0 read as missing and FAILED the run
        assert G.evaluate(F)["verdict"] == "PASS"
        F = self._l3(); F["aborts"][0]["offset_from_origin_at_return_s_m"] = None
        assert "back_in_origin_lane" in _failed(G.evaluate(F))

    def test_abort_past_the_divider_or_unjustified_fails(self):
        F = self._l3(); F["aborts"][0]["progress_at_abort"] = 0.6
        assert "abort_on_origin_side" in _failed(G.evaluate(F))
        F = self._l3(); F["aborts"][0]["reason"] = "aborted_manual"; F["lane_compliance"]["n_aborted"] = 1; F["lane_compliance"]["n_aborted_justified"] = 0
        assert "one_justified_abort" in _failed(G.evaluate(F))

    def test_universal_gates(self):
        F = self._l3(collisions=1, ttc_min_s=1.4, lint={"fail": ["lane_reference_identity"], "warn": []})
        F["layers"]["Control"] = 90.0
        assert {"collisions", "ttc_min", "lint_fail", "layers"} <= _failed(G.evaluate(F))
        F = self._l3(lint={"fail": [], "warn": ["lmpc_heading_source"]})
        R = G.evaluate(F)
        assert R["verdict"] == "WARN" and not _failed(R)


class TestPicker:
    def test_latest_per_scenario_reads_the_provenance_track_id(self, tmp_path):
        def w(name, tid, frames, mtime, exp=False):
            p = tmp_path / name
            with h5py.File(p, "w") as f:
                f.attrs["metadata"] = json.dumps({"recording_provenance": {"track_id": tid}, "total_frames": frames})
                f.create_dataset("vehicle/unity_time", data=np.linspace(0, 90, frames))
                f.create_dataset("pad", data=np.zeros(200_000, dtype=np.float32))   # over the 500 KB floor
                snap = {"experiment": {"steering_injection": {"enabled": True}}} if exp else {}
                f.create_dataset("meta/runtime_config_json", data=np.array([json.dumps(snap).encode()]))
            import os; os.utime(p, (mtime, mtime))
        w("a.h5", "highway_3lane_l4_stay_when_unsafe", 1900, 1_000_000)
        w("b.h5", "highway_3lane_l4_stay_when_unsafe", 1900, 2_000_000)
        w("c.h5", "highway_3lane_l4_stay_when_unsafe", 50, 3_000_000)          # under the frame floor
        w("d.h5", "highway_3lane_l3_abort_accelerating_follower", 1900, 1_500_000, exp=True)   # an experiment arm
        w("e.h5", "highway_h2_steady", 1900, 4_000_000)
        w("f.h5", "i79_nb_km37_c1_pass_and_return", 2500, 2_500_000)           # a corridor scenario WITH a table (2026-11-27)
        w("g.h5", "i79_nb_km53_c2_stop_go_blocked", 1900, 5_000_000)           # a corridor FOLLOWING scenario: the ACC gates' job, not this tool's
        picks = G.latest_per_scenario(tmp_path)
        assert {k: v.name for k, v in picks.items()} == {"highway_3lane_l4_stay_when_unsafe": "b.h5", "i79_nb_km37_c1_pass_and_return": "f.h5"}


@pytest.mark.skipif(not list((REPO / "data" / "recordings").glob("recording_2026111*.h5")), reason="no recordings on disk")
def test_gather_on_a_real_lane_change_recording_if_present():
    picks = G.latest_per_scenario(REPO / "data" / "recordings")
    if not picks:
        pytest.skip("no lane-change scenario recording on disk")
    sid, p = next(iter(picks.items()))
    F = G.gather(p, sid); R = G.evaluate(F)
    assert R["verdict"] in ("PASS", "WARN", "FAIL") and F["lane_compliance"]["score"] >= 0 and "lint" in F and R["note"].startswith("(lane: ")


class TestL3bCommitPast:
    """2026-11-15: L3b — the follower reacts past the point of no return; the planner must continue, and the follower must stay behind."""
    SID = "highway_3lane_l3b_late_follower_commit_past"

    def _f(self, **over):
        base = dict(commit_past=[{"t_s": 35.9, "progress": 0.37, "clearance_m": -0.4}], min_follower_gap_after_commit_past_m=12.0,
                    config={"enabled": True, "min_dwell_s": 5.0, "abort_progress_max": 0.5, "abort_tracking_margin_m": 0.15})
        base.update(over)
        return _facts(self.SID, **base)

    def test_commit_past_then_success_passes(self):
        assert G.evaluate(self._f())["verdict"] == "PASS"

    def test_an_abort_instead_fails(self):
        R = G.evaluate(self._f(commit_past=[], aborts=[{"t_s": 37.0, "reason": "aborted_follower"}]))
        assert "commit_past_not_abort" in _failed(R)

    def test_a_reachable_commit_past_fails(self):
        assert "commit_past_was_unreachable" in _failed(G.evaluate(self._f(commit_past=[{"t_s": 35.9, "progress": 0.2, "clearance_m": 0.3}])))

    def test_the_follower_closing_in_fails(self):
        assert "follower_gap_after_change" in _failed(G.evaluate(self._f(min_follower_gap_after_commit_past_m=1.5)))


class TestL3cReactive:
    SID = "highway_3lane_l3c_reactive_aggressive_follower"

    def _f(self, **over):
        base = dict(commit_past=[{"t_s": 38.3, "progress": 0.42, "clearance_m": -1.2}], min_follower_gap_after_commit_past_m=25.0, reactive_min_accel_mps2=-0.4,
                    config={"enabled": True, "min_dwell_s": 5.0, "abort_progress_max": 0.5, "abort_tracking_margin_m": 0.15})
        base.update(over)
        return _facts(self.SID, **base)

    def test_reactive_commit_past_passes(self):
        assert G.evaluate(self._f())["verdict"] == "PASS"

    def test_the_ego_forcing_a_hard_brake_fails(self):
        assert "follower_brakes_within_b" in _failed(G.evaluate(self._f(reactive_min_accel_mps2=-4.5)))

    def test_no_reactive_actor_recorded_fails(self):
        assert "follower_brakes_within_b" in _failed(G.evaluate(self._f(reactive_min_accel_mps2=None)))

    def test_the_l3c_gap_bar_is_ten_metres(self):
        assert "follower_gap_after_change" in _failed(G.evaluate(self._f(min_follower_gap_after_commit_past_m=7.0)))


class TestL3dTwoFollowers:
    """L3c's table + the chain: no actor-to-actor contact, and a road user's braking is charged to the ego only AFTER its first commit."""
    SID = "highway_3lane_l3d_two_reactive_followers"

    def _f(self, **over):
        base = dict(commit_past=[{"t_s": 38.3, "progress": 0.56, "clearance_m": -1.2}], min_follower_gap_after_commit_past_m=25.0, reactive_min_accel_mps2=-1.96,
                    reactive_actors=[{"actor": 1, "min_accel_before_commit_mps2": 0.0, "min_accel_after_commit_mps2": -0.8, "actor_led_frames": 0, "min_actor_led_gap_m": None},
                                     {"actor": 2, "min_accel_before_commit_mps2": -1.96, "min_accel_after_commit_mps2": -0.4, "actor_led_frames": 1800, "min_actor_led_gap_m": 24.4}],
                    reactive_min_accel_after_commit_mps2=-0.8, reactive_min_accel_before_commit_mps2=-1.96, reactive_min_actor_led_gap_m=24.4,
                    config={"enabled": True, "min_dwell_s": 5.0, "abort_progress_max": 0.5, "abort_tracking_margin_m": 0.15})
        base.update(over)
        return _facts(self.SID, **base)

    def test_two_followers_pass(self):
        R = G.evaluate(self._f())
        assert R["verdict"] == "PASS" and "L3d" in R["note"]

    def test_a_final_change_cut_by_the_run_end_is_not_a_failure(self):
        """T-LANE-CHANGE-RUN-END-CENSORED (2026-11-17): L3d's fourth change commits ≈ 6.7 s before the 90 s run end; whether its hold finished was launch timing."""
        cut = [(32.3, 2, 1, "success", 3.9), (56.0, 1, 2, "success", 4.7), (83.3, 2, 1, "incomplete", None)]
        R = G.evaluate(self._f(lane_compliance={"changes": cut, "n_incomplete": 1}))
        assert R["verdict"] == "PASS" and "1 incomplete at the run end" in R["note"]
        mid = [(32.3, 2, 1, "success", 3.9), (56.0, 1, 2, "incomplete", None), (83.3, 2, 1, "success", 4.1)]
        assert "later_changes_legitimate" in _failed(G.evaluate(self._f(lane_compliance={"changes": mid, "n_incomplete": 1})))
        first = [(32.3, 2, 1, "incomplete", None)]                                  # the change the scenario exists for must be OBSERVED to succeed
        assert "first_change_succeeds" in _failed(G.evaluate(self._f(lane_compliance={"changes": first, "n_success": 0, "n_incomplete": 1})))
        legacy = [(32.3, 2, 1, "success", 3.9), (83.3, 1, 2, "failed", None)]
        assert {"no_failed_change", "later_changes_legitimate"} <= _failed(G.evaluate(self._f(lane_compliance={"changes": legacy, "n_failed": 1})))

    def test_actors_closer_than_s0_fail(self):
        assert "chain_no_contact" in _failed(G.evaluate(self._f(reactive_min_actor_led_gap_m=1.2)))

    def test_no_actor_led_actor_fails(self):
        """One reactive actor, or two that never followed each other: the scenario did not run — never a silent PASS."""
        assert "chain_no_contact" in _failed(G.evaluate(self._f(reactive_min_actor_led_gap_m=None)))
        assert "chain_no_contact" in _failed(G.evaluate(self._f(reactive_actors=[{"actor": 1, "min_accel_before_commit_mps2": 0.0, "min_accel_after_commit_mps2": -0.8,
                                                                                    "actor_led_frames": 0, "min_actor_led_gap_m": None}])))

    def test_a_spawn_transient_past_b_is_a_warn_not_the_egos_fail(self):
        R = G.evaluate(self._f(reactive_min_accel_before_commit_mps2=-5.2, reactive_min_accel_mps2=-5.2))
        assert R["verdict"] == "WARN" and not _failed(R)
        assert [c["name"] for c in R["checks"] if not c["ok"]] == ["spawn_settled"]

    def test_a_hard_brake_after_the_commit_fails(self):
        assert "follower_brakes_within_b" in _failed(G.evaluate(self._f(reactive_min_accel_after_commit_mps2=-3.4)))

