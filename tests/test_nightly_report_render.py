"""Tests for tools/nightly/report_render.py — the nightly email renderer.

Synthetic report texts mirror the structures the PROMPTs contract (GATE line,
table rows, `Changes from Night-N:` block, per-failure `Root cause:` / `Action:`
lines). A smoke test also renders whatever real reports are on disk.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tools.nightly import report_render as rr  # noqa: E402

ACC = """ACC SCENARIO SWEEP — 2026-09-24 (Night 43)
══════════════════════════════════════════════════════════════════════════════
Generated: 2026-09-24T04:20 EDT
Mode: --quick + 3 fresh /e2e runs (H3, H6, H8)
Scoring frame: bumper-gap (offset 4.43m); lead_collision_detected; post-09-22 scorer
══════════════════════════════════════════════════════════════════════════════

Scenario                              Base          Rec age  Verdict  Score    Sub-scores
─────────────────────────────────────────────────────────────────────────────────────────
A1  (autobahn_a1_steady)              autobahn_30   0.99d     FAIL     n/a      ACC <5% (DETECTION_LOSS 95.9%)
H6  (highway_h6_close_gap)            highway_65    fresh     PASS     99.9     S100 T100 B100
G2  (hill_g2_stop_on_grade)           hill_highway  1.15d     PASS     94.7     S100 T93 B84
L4  (highway_3lane_l4_stay_when_unsafe) highway_3lane 0.5d     PASS     n/a      (lane: L4: 0 success, LC 100, coll 0, TTC 20.3, lint F0 W0, lateral 97.2, min layer Traj 99.8)
L3b (highway_3lane_l3b_late_follower_commit_past) highway_3lane 0.1d     PASS     n/a      (lane: L3b: 2 success, LC 100, coll 0)
L3d (highway_3lane_l3d_two_reactive_followers) highway_3lane fresh     WARN     n/a      (lane: L3d: 4 success, LC 100, coll 0)
─────────────────────────────────────────────────────────────────────────────────────────
GATE: FAIL
pass=3  fail=1  warn=0  skip=0  amb=0  total=4

Changes from Night-42 (2026-09-23):
  H8: PASS→FAIL  Fresh run: detection 86%→61.8%
  H3: SKIP→PASS  7d boundary expired

FAILURES (1)
────────────────────────────────────────────────────────────────────────────
A1 — autobahn_a1_steady [recording_20260923_040935.h5, 0.99d]
  Recording: fresh Sep 23 (post-09-22 build)
  Detection rate: 4% [FAIL ≥95%]
  Root cause: Lead at 20 m/s vs ego 12 m/s → lead exits radar range immediately.
    Ego can never match lead speed → permanent DETECTION_LOSS.
  Action: Human — lower A1 lead speed ≤ 12 m/s in scenario YAML, OR accept
    this is a future scenario pending NMPC/high-speed work.
  11th consecutive FAIL.

2026-09-24 ACC_SWEEP gate=FAIL pass=2 fail=1 warn=0 skip=0 amb=0 total=3
"""

SWEEP = """CROSS-TRACK SWEEP — 2026-09-24 (night 118)
═══════════════════════════════════════════════════════════════
⚠  FROZEN RECORDINGS — newest recording is 2026-08-15 (39 days old).

Track            Baseline    Now     Delta    Traj    Util   Gate
──────────────── ────────── ────── ──────── ─────── ────── ─────────────
s_loop           99.1        99.0    -0.1    96.4    0.49   PASS
hill_highway     97.6        97.6     0.0    91.5    0.55   FAIL (Traj<95, worst)
═══════════════════════════════════════════════════════════════
GATE: FAIL

Regressions (> 2 pts drop): none
New e-stops: none
Flags (> 1 pt drop): none

Standing failures (PP curve-tracking ceiling, unchanged since night 1):
  hill_highway: Trajectory 91.5 (floor worst) — apex cutting C2

Next action: schedule fresh daytime Unity lateral sweep before any diagnosis.
Do NOT tune — FAIL is architectural (PP→LMPC transition).
"""

NIGHTLY = """NIGHTLY TEST REPORT — 2026-09-24
==================================
Total: 2350
Passed: 2345
Fixed: 0
Real breaks (unfixed): 1
Flaky: 1

## REAL BREAKS (need human review)
  [REAL_BREAK] tests/test_x.py::test_y
    — something changed in the scorer

## FLAKY
  [FLAKY] tests/test_mpc_controller.py::test_lateral_error_correction
    — xdist _last_steering state contamination
"""


class TestAccSweep:
    def test_parses_gate_rows_changes_and_actions(self):
        r = rr.parse_acc_sweep(ACC, "2026-09-24")
        assert r.gate == "FAIL"
        assert dict(r.kpis)["FAIL"] == "1" and dict(r.kpis)["Night"] == "43"
        assert [row[0] for row in r.rows] == ["A1 autobahn_a1_steady", "H6 highway_h6_close_gap", "G2 hill_g2_stop_on_grade", "L4 highway_3lane_l4_stay_when_unsafe", "L3b highway_3lane_l3b_late_follower_commit_past", "L3d highway_3lane_l3d_two_reactive_followers"]
        assert r.rows[2][r.verdict_col] == "PASS"
        assert r.changes[0].startswith("H8: PASS→FAIL")
        assert len(r.cards) == 1
        assert r.cards[0].root_cause.startswith("Lead at 20 m/s") and "permanent DETECTION_LOSS" in r.cards[0].root_cause
        assert r.next_steps and r.next_steps[0].startswith("A1: Human — lower A1 lead speed")
        assert any(n.startswith("Scoring:") for n in r.notes)

    def test_the_count_tiles_count_the_table_rows_not_the_reports_own_line(self):
        # 2026-11-23: the agent's line read pass=18 warn=3 over a table of 19 PASS + 2 WARN, and the mail's subject (counted by the
        # wrapper from the heartbeat) said 19 / 2 over a body that said 18 / 3. This fixture's own line is not its table either.
        r = rr.parse_acc_sweep(ACC, "2026-09-24")
        k = dict(r.kpis)
        assert (k["PASS"], k["FAIL"], k["WARN"], k["SKIP"], k["AMB"]) == ("4", "1", "1", "0", "0")
        assert any(n.startswith("Counts above are the table's 6 rows") and "pass=3 fail=1 warn=0" in n for n in r.notes)
        assert "Counts above are the table" in rr.render_html(r, "subject", "", {})

    @pytest.mark.parametrize("title", ["ACC SCENARIO SWEEP — Night 93 (2026-11-23)", "ACC SCENARIO SWEEP — Night-93 (2026-11-23)", "ACC SCENARIO SWEEP — 2026-08-15  (Night 93 post-blackout)"])
    def test_the_night_number_is_read_from_every_title_shape_written_so_far(self, title):
        r = rr.parse_acc_sweep(title + "\nGATE: PASS\n\nChanges from Night-92 (2026-11-22):\n  none\n", "2026-11-23")
        assert dict(r.kpis)["Night"] == "93"

    def test_a_count_line_that_agrees_with_the_table_adds_no_note(self):
        r = rr.parse_acc_sweep(ACC.replace("pass=3  fail=1  warn=0  skip=0  amb=0  total=4", "pass=4  fail=1  warn=1  skip=0  amb=0  total=6"), "2026-09-24")
        assert dict(r.kpis)["PASS"] == "4" and not any(n.startswith("Counts above") for n in r.notes)

    def test_skipped_and_ambiguous_rows_are_counted_under_their_short_keys(self):
        rows = "H2  (highway_h2_cut_in)  highway_65  8d  SKIPPED  n/a  stale\nH9  (highway_h9_cut_out)  highway_65  1d  AMBIGUOUS  n/a  two candidates\n"
        k = dict(rr.parse_acc_sweep("ACC SWEEP (Night 5)\n" + rows + "GATE: PASS\n", "2026-09-24").kpis)
        assert (k["PASS"], k["SKIP"], k["AMB"]) == ("0", "1", "1")

    def test_with_no_table_row_the_reports_own_count_line_is_shown(self):
        r = rr.parse_acc_sweep("ACC SWEEP (Night 5)\nGATE: PASS\npass=4 fail=0 warn=1 skip=0 amb=0 total=5\n", "2026-09-24")
        assert dict(r.kpis)["PASS"] == "4" and dict(r.kpis)["WARN"] == "1" and not r.notes
        assert "PASS" not in dict(rr.parse_acc_sweep("ACC SWEEP (Night 5)\nGATE: PASS\n", "2026-09-24").kpis)

    def test_render_html_has_badge_next_steps_first_and_table(self):
        r = rr.parse_acc_sweep(ACC, "2026-09-24")
        html = rr.render_html(r, "av acc-sweep 2026-09-24: gate=FAIL", "preflight dt_p95: 153ms (threshold ≤250ms)", {"Preflight": "153ms"})
        assert "GATE FAIL" in html
        assert html.index("Next steps") < html.index("Results")
        assert "hill_g2_stop_on_grade" in html and "Raw report" in html and "Log tail" in html
        assert "<script" not in html

    def test_render_text_is_readable(self):
        r = rr.parse_acc_sweep(ACC, "2026-09-24")
        txt = rr.render_text(r, "subject", "")
        assert txt.startswith("subject") and "NEXT STEPS" in txt and "GATE: FAIL" in txt


ACC_2026_11_24 = (Path(__file__).parent / "fixtures" / "acc_sweep_report_2026-11-24.txt").read_text(encoding="utf-8")

ACC_CARD_SHAPES = """ACC SCENARIO SWEEP — Night 5 (2026-08-14)
A1  (autobahn_a1_steady)        autobahn_30    1d    FAIL    n/a    ACC <5%
L3d (highway_3lane_l3d_two_reactive_followers) highway_3lane 0.1d WARN n/a (lane: L3d: 4 success)
GATE: FAIL

FAILURES (1)

A1 (autobahn_a1_steady):
  ACC active only 3.9% of frames.
  Action: /e2e autobahn_a1_steady — check the lead spawn position.

Warnings:
  L3d — highway_3lane_l3d_two_reactive_followers [highway_3lane, 0.12d]
    Root cause: lint WARN only. The flagged car_within_budget FAIL of the night before does
      NOT reproduce on this sample.
    Action: none on car_within_budget.

  Every stale L scenario — carried forward, cap_reached
    Action: re-seed the oldest first.

Notes:
  H11 (3.01d) and A1/H3 (1.00-2.01d) carried forward stale, cap-constrained. The residual
    risk is low — but unconfirmed.
"""


class TestAccCardsOwnTheirActions:
    """The 2026-11-24 report as it was committed (`075845b`). Its "Warnings:" section is indented, as every report's
    has been since 2026-11-18, and the first card took every indented line after it: the mail's Next steps read "H8:"
    on four actions, three of them another card's."""

    def _parse(self):
        return rr.parse_acc_sweep(ACC_2026_11_24, "2026-11-24")

    def test_each_action_is_listed_under_the_scenarios_of_its_own_card(self):
        steps = self._parse().next_steps
        assert [s.split(":", 1)[0] for s in steps] == ["H8", "L2, L3, L3b, L4, L5", "L3c", "H11, A1, H3, H4, H5, H6, H7, A2, G1"]
        assert "`/diagnose highway_h8_curve_catchup`" in steps[0]
        assert steps[1].endswith("clears automatically on next re-seed; no diagnosis needed.")
        assert "none sweep-actionable" in steps[2]
        assert "H11 ranks first" in steps[3] and steps[3].endswith("catchup scenarios (A1/H4/H7/G1).")

    def test_there_is_one_card_per_warning_block_and_none_headed_by_prose(self):
        cards = self._parse().cards
        assert [c.title.split(" — ")[0] for c in cards] == ["H8", "L2, L3, L3b, L4, L5", "L3c", "H11, A1, H3, H4, H5, H6, H7, A2, G1"]
        assert not any("3.01d)" in c.title for c in cards)      # "H11 (3.01d) and A1/H3 … carried forward stale" is a sentence

    def test_a_card_holds_its_own_lines_only(self):
        h8, lint_only, l3c, stale = self._parse().cards
        assert "snapshot_arm_keys" not in " ".join(h8.lines) and "Tracking 87.7 < 90" in " ".join(h8.lines)
        assert lint_only.root_cause == "staleness artifact, not a defect."
        assert l3c.action.startswith("none sweep-actionable") and stale.action.startswith("re-seed via")

    def test_a_wrapped_root_cause_or_action_is_not_repeated_in_the_body(self):
        r = rr.parse_acc_sweep(ACC_2026_11_24, "2026-11-24")
        for card in r.cards:
            assert not [ln for ln in card.lines if ln in card.action or ln in card.root_cause], card.title
        assert r.cards[0].action.endswith("unbroken). Not sweep-actionable.") and len(r.cards[0].lines) == 4
        assert r.cards[3].lines == [] and r.cards[3].action.endswith("catchup scenarios (A1/H4/H7/G1).")

    def test_a_wrapped_head_is_one_title(self):
        _, _, l3c, stale = self._parse().cards
        assert l3c.title.endswith("[highway_3lane, 1.25d, same recording as Night-93]")
        assert "promotions, cap_reached" in stale.title and stale.title.endswith('"not tested" scope).')

    def test_a_card_is_coloured_by_its_rows_in_the_table(self):
        assert [c.verdict for c in self._parse().cards] == ["WARN", "WARN", "WARN", "PASS"]

    def test_the_rendered_mail_lists_four_owners(self):
        txt = rr.render_text(self._parse(), "subject", "")
        steps = txt[txt.index("NEXT STEPS"):txt.index("REPORT")]
        assert steps.count("H8:") == 1 and "  2. L2, L3, L3b, L4, L5: clears automatically" in steps


class TestAccCardShapes:
    def _parse(self):
        return rr.parse_acc_sweep(ACC_CARD_SHAPES, "2026-08-14")

    def test_a_head_at_column_zero_with_the_name_in_parentheses_is_a_card(self):
        r = self._parse()
        assert r.cards[0].title == "A1 — autobahn_a1_steady :" and r.cards[0].verdict == "FAIL"
        assert r.next_steps[0] == "A1: /e2e autobahn_a1_steady — check the lead spawn position."

    def test_a_verdict_word_in_a_cards_prose_does_not_outvote_its_row(self):
        l3d = self._parse().cards[1]
        assert "FAIL of the night before" in l3d.root_cause and l3d.verdict == "WARN"

    def test_a_block_whose_head_names_no_scenario_keeps_its_action_out_of_the_card_above(self):
        r = self._parse()
        assert [c.title.split(" — ")[0] for c in r.cards] == ["A1", "L3d"]
        assert r.cards[1].action == "none on car_within_budget." and "cap_reached" not in " ".join(r.cards[1].lines)
        assert r.next_steps[1:] == ["L3d: none on car_within_budget.", "re-seed the oldest first."]

    def test_a_sentence_that_opens_with_a_scenario_id_is_not_a_card(self):
        assert not any(c.title.startswith("H11") for c in self._parse().cards)


class TestAccChangesSection:
    """Contracted: one indented line per change, directly under the heading, ended by a blank line. Since 2026-11-23 the
    reports put a blank line after the heading and write paragraphs — and the mail's section had been empty since."""

    HEAD = "ACC SWEEP (Night 5)\nGATE: PASS\n\nChanges from Night-4 (2026-09-23):\n"
    WARNINGS = "Warnings:\n  H8 — highway_h8_curve_catchup [highway_65, 1d]\n    Action: diagnose.\n"

    def test_a_blank_line_after_the_heading_does_not_empty_the_section(self):
        r = rr.parse_acc_sweep(ACC_2026_11_24, "2026-11-24")
        assert r.changes[0].startswith("Whole-pool staleness event")
        assert r.changes[-1] == "with current data and nothing regresses underneath it."
        assert r.changes.count("") == 4      # five paragraphs stay five
        assert "Whole-pool staleness event" in rr.render_html(r, "subject", "", {}).split("Raw report")[0]

    def test_the_section_ends_at_the_next_line_at_column_zero(self):
        r = rr.parse_acc_sweep(ACC_2026_11_24, "2026-11-24")
        assert not any(c.startswith(("Failures:", "Warnings:", "Numeric Expected")) for c in r.changes)
        assert len(r.cards) == 4

    def test_the_contracted_shape_reads_as_before(self):
        r = rr.parse_acc_sweep(ACC, "2026-09-24")
        assert r.changes == ["H8: PASS→FAIL  Fresh run: detection 86%→61.8%", "H3: SKIP→PASS  7d boundary expired"]

    def test_an_empty_section_does_not_take_the_next_one(self):
        r = rr.parse_acc_sweep(self.HEAD + "\n" + self.WARNINGS, "2026-09-24")
        assert r.changes == [] and r.next_steps == ["H8: diagnose."]

    def test_a_long_section_keeps_its_opening_lines_in_the_mail(self):
        body = "".join(f"\n  change {k}: first line\n  change {k}: second line\n" for k in range(1, 31))
        r = rr.parse_acc_sweep(self.HEAD + body + "\n" + self.WARNINGS, "2026-09-24")
        assert len(r.changes) == 89
        section = rr.render_html(r, "subject", "", {}).split("Raw report")[0]
        assert "change 1: first line" in section and "change 30: second line" not in section
        assert "continues in the raw report below" in section

    def test_a_scenario_named_in_the_changes_prose_is_not_a_card(self):
        prose = ("\n  L3d — fresh sample tonight, snapshot_arm_keys clean,\n    which confirms the lint artifact was staleness only.\n"
                 "\n  H8 - unchanged.\n\n")
        r = rr.parse_acc_sweep(self.HEAD + prose + self.WARNINGS, "2026-09-24")
        assert [c.title.split(" — ")[0] for c in r.cards] == ["H8"] and r.next_steps == ["H8: diagnose."]
        assert r.changes[0].startswith("L3d — fresh sample") and r.changes[-1] == "H8 - unchanged."


class TestSweep:
    def test_parses_util_column_and_next_action(self):
        r = rr.parse_sweep(SWEEP, "2026-09-24")
        assert r.gate == "FAIL"
        assert r.columns == ["Track", "Baseline", "Now", "Delta", "Trajectory", "Util", "Gate"]
        assert r.rows[0][:6] == ["s_loop", "99.1", "99.0", "-0.1", "96.4", "0.49"]
        assert r.rows[1][-1].startswith("FAIL")
        assert any(n.startswith("⚠") for n in r.notes)
        assert any(s.startswith("Next action:") for s in r.next_steps)
        assert dict(r.kpis)["Regressions"] == "none"

    def test_table_without_util_column_still_parses(self):
        txt = SWEEP.replace("    Util   Gate", "    Gate").replace("   0.49   PASS", "   PASS").replace("   0.55   FAIL", "   FAIL")
        r = rr.parse_sweep(txt, "2026-09-24")
        assert "Util" not in r.columns and len(r.rows) == 2


class TestNightly:
    def test_real_break_becomes_next_step_and_gate_fail(self):
        r = rr.parse_nightly(NIGHTLY, "step6_done delivery=local_only", "2026-09-24")
        assert r.gate == "FAIL"
        assert dict(r.kpis)["Delivery"] == "local_only"
        assert any(row[0] == "FAIL" and "test_x.py" in row[1] for row in r.rows)
        assert any("REAL_BREAK" in s for s in r.next_steps)

    def test_clean_night_is_pass(self):
        r = rr.parse_nightly(NIGHTLY.replace("Real breaks (unfixed): 1", "Real breaks (unfixed): 0"), "", "d")
        assert r.gate == "PASS"


class TestRobustness:
    def test_missing_report_still_renders(self, tmp_path):
        text, html = rr.render("acc-sweep", "subj", "log tail here", reports_dir=tmp_path)
        assert "report file missing" in html and "log tail here" in html and "subj" in text

    def test_parse_error_is_reported_not_raised(self, monkeypatch, tmp_path):
        (tmp_path / "acc_sweep_report.txt").write_text("GATE: FAIL\n")
        monkeypatch.setattr(rr, "parse_acc_sweep", lambda *_a, **_k: (_ for _ in ()).throw(ValueError("boom")))
        r = rr.load_report("acc-sweep", tmp_path)
        assert "ValueError" in r.parse_error
        html = rr.render_html(r, "s", "", {})
        assert "Report parse failed" in html

    def test_meta_extracted_from_log_tail(self, tmp_path):
        (tmp_path / "sweep_report.txt").write_text(SWEEP)
        text, html = rr.render("sweep", "s", "--- claude -p (model=sonnet-5, budget=$10) ---\npreflight dt_p95: 153ms (threshold ≤250ms)", reports_dir=tmp_path)
        assert "sonnet-5" in html and "153ms" in html

    @pytest.mark.parametrize("job", ["nightly", "sweep", "acc-sweep", "process-health"])
    def test_real_reports_on_disk_render(self, job):
        if not rr.REPORTS.exists():
            pytest.skip("no data/reports")
        text, html = rr.render(job, f"smoke {job}", "")
        assert "<html" in html and len(text) > 20


class TestLaneChangeRows:
    def test_lane_change_scenario_row_parses_with_its_note(self):
        """2026-11-14 (T-NIGHTLY-LANE-CHANGE-SCENARIO): L2–L5 rows carry `n/a` in the Score column and the gate tool's note — the id regex accepts L."""
        r = rr.parse_acc_sweep(ACC, "2026-09-24")
        row = [x for x in r.rows if x[0].startswith("L4 ")]
        assert len(row) == 1 and row[0][1] == "highway_3lane" and row[0][3] == "PASS" and row[0][4] == "n/a" and row[0][5].startswith("(lane: L4:")


ACC_CORRIDOR = """ACC SCENARIO SWEEP — Night 98 (2026-11-28)
H5  (highway_h5_stop_and_go)          highway_65    1d        PASS     100.0    S100 T100 B100
C1  (i79_nb_km37_c1_pass_and_return)  i79_nb_km37_rolling fresh PASS   n/a      (lane: C1: 2 success, LC 100, coll 0, TTC 20.0, lint F0 W0)
C2  (i79_nb_km53_c2_stop_go_blocked)  i79_nb_km53_climb   fresh WARN   100.0    S100 T100 B100
C3  (i79_nb_km3_c3_hard_brake)        i79_nb_km3_steep_curve fresh PASS 100.0   S100 T100 B100
GATE: PASS
pass=3  fail=0  warn=1  skip=0  amb=0  total=4

Warnings:
  C2 — i79_nb_km53_c2_stop_go_blocked [i79_nb_km53_climb, fresh]
    Root cause: lint WARN only; the Expected: line holds.
    Action: re-run once; diagnose if the WARN repeats.
"""


class TestCorridorRows:
    """2026-11-27 (O2): C1–C3 are the corridor scenarios. With `[AGHL]` as the id class their three rows and the C2 card dropped out of the mail and
    the card's action lost its scenario, while the report's own `total=` still counted them — the id regex accepts C."""

    def test_corridor_rows_parse_beside_the_others(self):
        r = rr.parse_acc_sweep(ACC_CORRIDOR, "2026-11-28")
        assert [row[0] for row in r.rows] == ["H5 highway_h5_stop_and_go", "C1 i79_nb_km37_c1_pass_and_return", "C2 i79_nb_km53_c2_stop_go_blocked",
                                              "C3 i79_nb_km3_c3_hard_brake"]
        c1, c2 = r.rows[1], r.rows[2]
        assert c1[1] == "i79_nb_km37_rolling" and c1[3] == "PASS" and c1[4] == "n/a" and c1[5].startswith("(lane: C1:")
        assert c2[1] == "i79_nb_km53_climb" and c2[3] == "WARN" and c2[4] == "100.0"

    def test_a_corridor_card_owns_its_action(self):
        r = rr.parse_acc_sweep(ACC_CORRIDOR, "2026-11-28")
        assert [(c.title.split(" — ")[0], c.verdict) for c in r.cards] == [("C2", "WARN")]
        assert r.next_steps == ["C2: re-run once; diagnose if the WARN repeats."]


ACC_CORRIDOR_C45 = """ACC SCENARIO SWEEP — Night 99 (2026-11-30)
C3  (i79_nb_km3_c3_hard_brake)        i79_nb_km3_steep_curve 2d    PASS 100.0   S100 T100 B100
C4  (i79_nb_km37_c4_abort_accelerating_follower)  i79_nb_km37_rolling fresh PASS   n/a      (lane: C4: 2 success + 1 justified abort, LC 100, coll 0, TTC 19.8, lint F0 W0)
C5  (i79_nb_km3_c5_brake_to_stop)     i79_nb_km3_steep_curve fresh WARN 100.0   S100 T100 B100
GATE: PASS
pass=2  fail=0  warn=1  skip=0  amb=0  total=3

Warnings:
  C5 — i79_nb_km3_c5_brake_to_stop [i79_nb_km3_steep_curve, fresh]
    Root cause: lint WARN only; the Expected: line holds.
    Action: re-run once; diagnose if the WARN repeats.
"""


class TestCorridorAbortAndStopRows:
    """2026-11-29 (O2): C4 (the corridor abort, a lane-change row with the longest id in the report) and C5 (the corridor brake to a stop, a following
    row) join C1–C3. The id class already accepts them; this pins their rows, the lane note and a C5 card beside a row from the earlier family."""

    def test_c4_and_c5_rows_parse(self):
        r = rr.parse_acc_sweep(ACC_CORRIDOR_C45, "2026-11-30")
        assert [row[0] for row in r.rows] == ["C3 i79_nb_km3_c3_hard_brake", "C4 i79_nb_km37_c4_abort_accelerating_follower", "C5 i79_nb_km3_c5_brake_to_stop"]
        c4, c5 = r.rows[1], r.rows[2]
        assert c4[1] == "i79_nb_km37_rolling" and c4[3] == "PASS" and c4[4] == "n/a" and c4[5].startswith("(lane: C4: 2 success + 1 justified abort")
        assert c5[1] == "i79_nb_km3_steep_curve" and c5[3] == "WARN" and c5[4] == "100.0"

    def test_a_c5_card_owns_its_action(self):
        r = rr.parse_acc_sweep(ACC_CORRIDOR_C45, "2026-11-30")
        assert [(c.title.split(" — ")[0], c.verdict) for c in r.cards] == [("C5", "WARN")]
        assert r.next_steps == ["C5: re-run once; diagnose if the WARN repeats."]


ACC_CORRIDOR_C6 = """ACC SCENARIO SWEEP — Night 101 (2026-12-01)
C5  (i79_nb_km3_c5_brake_to_stop)     i79_nb_km3_steep_curve 1d    PASS 100.0   S100 T100 B100
C6  (i79_nb_km37_c6_steady_follow_blocked)  i79_nb_km37_rolling fresh PASS 100.0   S100 T100 B100
C7  (i79_nb_km53_c7_stop_go_free_lane)     i79_nb_km53_climb   fresh PASS n/a     (TTC 3.1s, det 100%, 0 lane changes, lint F0 W0)
GATE: PASS
pass=3  fail=0  warn=0  skip=0  amb=0  total=3
"""


class TestCorridorSteadyFollowRow:
    """2026-11-30 (O2): C6 (steady following on the km 37 rolling section, passing lane occupied) joins C1–C5 — a following row on the road
    C1 and C4 use, so the base column repeats under a different id."""

    def test_the_c6_row_parses(self):
        r = rr.parse_acc_sweep(ACC_CORRIDOR_C6, "2026-12-01")
        assert [row[0] for row in r.rows] == ["C5 i79_nb_km3_c5_brake_to_stop", "C6 i79_nb_km37_c6_steady_follow_blocked", "C7 i79_nb_km53_c7_stop_go_free_lane"]
        c7 = r.rows[2]; assert c7[1] == "i79_nb_km53_climb" and c7[3] == "PASS"          # 2026-12-02: C7, the free-lane stop-and-go, joins as a following row
        c6 = r.rows[1]
        assert c6[1] == "i79_nb_km37_rolling" and c6[3] == "PASS" and c6[4] == "100.0"
        assert not r.cards


class TestStaleReport:
    """2026-11-22: the acc-sweep died on the usage limit before its report and the mail showed GATE PASS from the 11-21 file.

    `stale_reason` is tri-state: a reason = the wrapper's run wrote no report; "" = the wrapper vouches that it did;
    None = nobody said, and a report whose header names only other dates is not shown as this date's result.
    """
    LAST_NIGHT = ACC.replace("GATE: FAIL", "GATE: PASS")       # the dangerous case: a previous PASS shown as tonight's

    def _render(self, tmp_path, date, stale_reason):
        (tmp_path / "acc_sweep_report.txt").write_text(self.LAST_NIGHT)
        return rr.render("acc-sweep", f"av acc-sweep {date}: subj", "the log tail", reports_dir=tmp_path, date=date, stale_reason=stale_reason)

    def test_a_reason_replaces_the_gate_and_labels_the_report_as_previous(self, tmp_path):
        text, html = self._render(tmp_path, "2026-09-25", "USAGE LIMIT")
        assert "GATE PASS" not in html and ">USAGE LIMIT</div>" in html
        assert "Next steps" not in html and "Results" not in html and "Raw report" not in html
        assert "NOT this run" in html and "hill_g2_stop_on_grade" in html          # the old report is still attached, labelled
        assert html.index("Log tail") < html.index("Previous report (written ")
        assert "This run did not write its report (USAGE LIMIT)" in html and "gate PASS" in html
        lines = text.splitlines()
        assert lines[2] == "RUN: USAGE LIMIT — the report was not written by this run"
        assert "NEXT STEPS" not in text
        assert text.index("PREVIOUS REPORT (written ") < text.index("GATE: PASS")   # the old gate line appears only inside the attachment

    def test_an_empty_reason_means_the_wrapper_vouches_for_the_report(self, tmp_path):
        text, html = self._render(tmp_path, "2026-09-25", "")                       # header says 09-24; the wrapper saw it written tonight
        assert "GATE PASS" in html and "Raw report" in html and "NOT this run" not in html
        assert text.splitlines()[2] == "GATE: PASS"

    def test_with_no_word_from_the_caller_a_report_dated_otherwise_is_stale(self, tmp_path):
        text, html = self._render(tmp_path, "2026-09-25", None)
        assert "GATE PASS" not in html and ">REPORT DATED 2026-09-24</div>" in html
        assert text.splitlines()[2].startswith("RUN: REPORT DATED 2026-09-24")

    def test_with_no_word_from_the_caller_a_report_of_the_same_date_is_shown(self, tmp_path):
        text, html = self._render(tmp_path, "2026-09-24", None)
        assert "GATE PASS" in html and "NOT this run" not in html

    def test_process_health_is_dated_by_its_file_name(self, tmp_path):
        (tmp_path / "process_health_2026-11-15.md").write_text("# Process Health Report — 2026-11-15\n\nSource: log (86 entries, a → b)\n")
        _, html = rr.render("process-health", "s", "", reports_dir=tmp_path, date="2026-11-22")
        assert ">REPORT DATED 2026-11-15</div>" in html and "GATE INFO" not in html
        _, html = rr.render("process-health", "s", "", reports_dir=tmp_path, date="2026-11-15")
        assert "GATE INFO" in html

    def test_a_reason_with_no_report_on_disk_still_renders(self, tmp_path):
        text, html = rr.render("sweep", "s", "the log tail", reports_dir=tmp_path, date="2026-11-22", stale_reason="BUDGET EXCEEDED")
        assert ">BUDGET EXCEEDED</div>" in html and "none on disk" in html and "the log tail" in html
        assert "report file missing" in text

    def test_the_mailer_passes_all_three_states_through(self, monkeypatch):
        from tools.nightly import notify
        seen = []
        monkeypatch.setattr(notify, "_render_report", lambda *a, **k: seen.append(k["stale_reason"]) or ("t", "h"))
        for argv_tail, expected in ((["--stale-report", "USAGE LIMIT"], "USAGE LIMIT"), (["--stale-report", ""], ""), ([], None)):
            monkeypatch.setattr(sys, "argv", ["notify.py", "subj", "--job", "acc-sweep", "--preview", "/dev/null", *argv_tail])
            monkeypatch.setattr(sys, "stdin", open("/dev/null"))
            assert notify.main() == 0                                               # --preview returns before any credential is read
            assert seen[-1] == expected

    def test_a_sent_mail_leaves_one_line_in_the_job_log(self, monkeypatch, capsys):
        from tools.nightly import notify
        sent = []

        class FakeSMTP:
            def __init__(self, host, port):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def starttls(self):
                pass

            def login(self, user, pw):
                pass

            def send_message(self, msg):
                sent.append(msg)

        monkeypatch.setattr(notify, "load_dotenv", lambda path: None)             # never the real credentials file
        monkeypatch.setattr(notify.smtplib, "SMTP", FakeSMTP)
        for key, value in (("SMTP_HOST", "smtp.example.invalid"), ("SMTP_PORT", "587"), ("SMTP_USER", "from@example.invalid"),
                           ("SMTP_PASS", "x"), ("EMAIL_TO", "to@example.invalid")):
            monkeypatch.setenv(key, value)
        monkeypatch.delenv("INSIGHTS_EMAIL", raising=False)
        monkeypatch.setattr(notify, "_render_report", lambda *a, **k: ("t", "<p>h</p>"))
        monkeypatch.setattr(sys, "argv", ["notify.py", "[AV acc-sweep] gate=PASS", "--job", "acc-sweep"])
        monkeypatch.setattr(sys, "stdin", open("/dev/null"))
        assert notify.main() == 0
        out = capsys.readouterr().out
        assert len(sent) == 1 and out.count("notify.py: sent") == 1 and "gate=PASS" in out
        assert "example.invalid" not in out                                       # the line names the subject, never an address
