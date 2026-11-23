# AV Stack — Outcome Roadmap

**Last updated:** 2026-11-22 18:45 (O0: night 1 of 7 on the written criteria; a different nightly job mailed a false `gate=PASS` the same night — fixed (`6b27933`) and flagged because the done-when does not name it; O3 unchanged, its L-set groundwork re-seeded). Previous: 2026-11-21 21:45 (the user said to go on: O3 is the active outcome; the corridor's nightly rotation and the first O0 night check are queued, neither started).

The user owns the OUTCOMES, their ORDER and each one's DONE WHEN. Claude decomposes an outcome into tasks (`docs/agent/tasks.md`), works them
autonomously, and reports at outcome boundaries. Every "done when" is written in gates the project already runs, so progress is checked
without asking. Read this file at the start of every session, before `tasks.md`.

## Operating model (confirmed 2026-11-21)

- **The user decides:** outcomes, order, done-criteria; anything that moves every baseline or the ODD (target speed, scoring weights, a new
  layer); anything outward-facing.
- **Claude decides and does:** the tasks under the active outcome — diagnose, fix behind a kill-switch, preregister criteria, A/B in BOTH
  cadence regimes, promote what passes, commit with honest confidence, keep `docs/agent/*.md` and this file current.
- **Guardrails (unchanged):** no tuning without a named defect; no track-specific fixes; every layer ≥ 95; both regimes; the nightly window
  (02:00–05:30) stays free of heavy work.
- **Report when:** an outcome's done-criteria pass; a decision is genuinely the user's; or ~1 working day on an outcome has not moved its
  done-criteria — escalate with what was learned instead of grinding. Every recommended step names the outcome it serves.

## Outcomes, in order

| # | Outcome | Done when | Status |
|---|---|---|---|
| **O0** | **Nightly results you can trust** | 7 consecutive nights: the test report is written; every REAL_BREAK also fails at normal CPU priority; the solve-timing tests run in their own pass | ACTIVE — all three mechanisms in place (2026-11-21 13:05): deadline out of simulated time, suite in the wrapper, timing tests alone (0 failures on last night's 8 files under nightly conditions, 2 / 2 reps). Counting nights: **1 / 7** — 2026-11-22: report written (`PASS (5437 tests)`), 0 REAL_BREAKs, timing tests in their own pass (4 passed + 1 xpass). NOT covered by this done-when: the same night the acc-sweep died on the usage limit and mailed `gate=PASS`, and process-health died 10 s in — fixed 2026-11-22 (`tools/nightly/run_guards.sh`, `6b27933`). Whether a night with a false mail from another job counts is the user's call |
| **O1** | **I-79 at 12 m/s, clean** (no traffic) | The 4 hardest stretches by the converter's `rank` (steepest grade, tightest curve, curve on a grade, longest descent) each pass 3 runs per cadence regime: every layer ≥ 95, 0 e-stops, 0 lint FAIL, `grade_speed_hold` / `standstill_rollback` PASS, climb / descent speed 12.00 ± 0.15 m/s, and no open defect filed against a corridor run | DONE-CRITERIA MET 2026-11-21 21:33 (Claude's reading; reported to the user) — gate run 20:30: 24 / 24 runs pass every measured criterion (4 stretches × 2 regimes × 3; overall 99.95–99.98, lowest layer 99.8, 0 e-stops, 0 lint FAIL / WARN, climb / descent 11.97–12.01). Last clause: the one item filed against a corridor run — `GROWING` on 3 runs at 0 points — was the scorer's (T-METRIC-OSC-GROWTH-AMPLITUDE) and is fixed; the 24 runs re-score identically with 0 `GROWING`. Not covered by the criteria: the stretches are not in the nightly sweep, so nothing keeps this true after today; lateral feedback is GT cross-track; every stretch starts on a 60 m level lead-in (O3) |
| **O3** | **Start anywhere** — on a curve, on a grade, or rolling (user's #4) | A section that starts on an arc or a grade spawns cleanly with no lead-in (no impulse, lint clean); a run starting at 12 m/s passes the same gates as one from rest; the corridor sections pass O1 without the 60 m lead-in | ACTIVE since 2026-11-21 21:45. Python half done (T-CAP-ROLLING-START); C# half open (T-UNITY-SPAWN-ON-ARC), spawn chain not yet read. Player builds work (last 2026-11-20 04:10) |
| **O2** | **Traffic on the real road** | On corridor sections, both regimes: following, hard brake and uphill stop-and-go pass the ACC gates; pass / abort / return pass `lane_change_scenario_gate.py` | Proven on synthetic `highway_3lane` only |
| **O5** | **Perception that holds on real roads** | Perception ≥ 95 on every track and scenario with no report-only exemption — the 3-lane L set, rolling terrain, arcs | Segmentation last trained 2026-04-04 on flat synthetic tracks. Open: T-PERC-SINGLE-LINE-FALLBACK (the 3-lane track sees one line on 100 % of frames — the L set's 77), T-PERC-MULTILANE-CV-FALLBACK, T-PERC-ROLLING-TERRAIN-WIDTH, T-PERC-ARC-CENTRE-BIAS, T-PERC-PAIRING-FLAT-HILL |
| **O4** | **Routing: take an exit, merge** | The car reaches the exit lane before the gore in N / N runs in traffic, both regimes; an on-ramp merge passes the lane-change gate | Not started (corridor stages 4–5: lane count varying along the road, mandatory change for an exit) |

**Why this order:** O1 before O3 — "clean before we roll to four" (user, 2026-11-20). O3 before O2 — traffic scenarios are cut from anywhere on
the corridor. O5 before O4 — exits and the 3–4-lane stretches near Pittsburgh depend on reading lanes.

## Later (user decision 2026-11-20: after the corridor works)

- **Speed above 12 m/s** — blocked by T-LMPC-1HZ-MODE-AT-18 (the 18 m/s margin probe leaves the road on R300 / R500).
- **Scenery** — a generated decoration layer (design rule in tasks.md T-CAP-REAL-CORRIDOR-I79). *Open decision for later:* scenery before the
  O5 retrain puts it in the training set; after means retraining twice.
- **City / suburbs with route-to-track.**

## Outcome log

- 2026-11-21 — roadmap restated as outcomes O0–O5 and confirmed. Done before it: corridor stage 1 + 1b (two I-79 sections, both regimes),
  T-LONG-GRADE-HUNT promoted, T-TEST-WALL-CLOCK-DEADLINE, T-NIGHTLY-SUITE-IN-WRAPPER.
- 2026-11-21 15:44 — O1: T-PERC-LANE-WIDTH-ON-GRADE promoted (km 37 Perception 95.1 → 100.0); T-PERC-SINGLE-LINE-FALLBACK filed under O5.
- 2026-11-21 20:30 — O1 gate: 24 / 24 pass every measured criterion in both regimes. Second look: lint `track_end_reach` could not find
  corridor track files (fixed, now PASS 24 / 24); 4 asleep runs had host hitches under the legacy bound (absorbed); 3 `GROWING` flags are the
  scorer's amplitude-blind growth test on a position-locked mm envelope (T-METRIC-OSC-GROWTH-AMPLITUDE, open).
- 2026-11-21 21:33 — O1 last clause: the growth label now needs a ≥ 10 mm last window (promoted on six preregistered criteria, whole pool, goldens
  zero delta). The 24 gate runs carry 0 `GROWING`, scores unchanged. The end-peak divergence rule was NOT promoted (window-grid phase;
  T-METRIC-OSC-GROWTH-END-ANCHOR, serves O0 and the later speed outcome). O1's done-criteria read as met; O3 is next in the confirmed order.
- 2026-11-21 21:45 — the user accepted the O1 report and said to continue: O3's Unity C# half (spawn on an arc or grade, rolling start), the
  corridor in the nightly one stretch per night, and the first counted O0 night (2026-11-22). None of the three has started; no C# was touched,
  so tonight's nightly runs on the validated 2026-11-20 player.
