Run ACC scenario sweep across `tracks/scenarios/*.yml` and verify each against the gate criteria embedded in its file header.

The user's request is: $ARGUMENTS

## Step 1 — Parse arguments

- No args → run all scenarios in `tracks/scenarios/`
- Scenario names → run only those (e.g., `H5 G2` or `highway_h5_stop_go hill_g2_stop_on_grade`)
- `--quick` (DEFAULT for nightly use) → analyze the latest matching recording per scenario; do NOT launch fresh Unity
- `--fresh` → launch fresh Unity for every scenario via `start_av_stack.sh --camera-stride 22 --track-yaml tracks/scenarios/<scenario>.yml`. Use during the day, never at 3-5am under launchd (no GUI session, Unity stability unvalidated for 14 launches)
- `--scenario-list` → just print the scenario list and exit

## Step 2 — Inventory scenarios

```bash
ls tracks/scenarios/*.yml
```

For each scenario, the YAML file's header (commented `# ...` lines at top) declares the gate criteria as a free-text `Expected:` line, e.g.:

```
# H5 — Stop-and-go (highway_65)
# ...
# Expected: TTC min ≥ 2.0s; 0 collisions; detection ≥ 95% over ACC-active frames.
# base: tracks/highway_65.yml
```

Parse the `Expected:` line and the `# base: tracks/<X>.yml` line from each scenario (a corridor scenario's base is `tracks/corridors/<X>.yml`).

**Lane-change scenarios (since 2026-11-14): L2 `highway_3lane_l2_pass_slow_lead`, L3 `_l3_abort_accelerating_follower`, L4 `_l4_stay_when_unsafe`,
L5 `_l5_pass_and_return`; since 2026-11-15/16 also L3b `_l3b_late_follower_commit_past`, L3c `_l3c_reactive_aggressive_follower` and L3d
`_l3d_two_reactive_followers`.** They are ACC scenarios (acc_highway overlay, a slow lead) whose `Expected:` lines name BEHAVIOUR facts — which lane
changes happened, with which recorded reason, whether an abort was the planner's own safety decision, the car's lateral accel against its budget,
LaneCompliance, the recording-contract lint. Their track_id is the YAML stem (distinct per scenario — no disambiguation needed). Their verdict is
`python3 tools/analyze/lane_change_scenario_gate.py <recording>` (Step 4); nothing about them is counted by hand.

**Corridor scenarios (since 2026-11-27, O2): C1 `i79_nb_km37_c1_pass_and_return`, C2 `i79_nb_km53_c2_stop_go_blocked`, C3
`i79_nb_km3_c3_hard_brake`; since 2026-11-29 C4 `i79_nb_km37_c4_abort_accelerating_follower` and C5 `i79_nb_km3_c5_brake_to_stop`; since 2026-11-30 C6
`i79_nb_km37_c6_steady_follow_blocked`; since 2026-12-02 C7 `i79_nb_km53_c7_stop_go_free_lane`.**
Traffic on the real-road corridors, on `config/acc_corridor.yaml` (the ACC block only — the base 12 m/s target).
**C1 is a lane-change scenario**: the gate tool judges it like L5, on a two-lane table (pass 1 → 0, return 0 → 1); it runs 120 s. **C2 and C3 are
FOLLOWING scenarios** judged on their `Expected:` line like H5 / H3 (90 s); their "0 lane changes" is the `changes N` count on the drive
summary's `Lane Compliance` line, and C2's "no rollback" is lint `standstill_rollback`. The gate tool has no table for C2 / C3 (exit 3).
**C4 is a lane-change scenario** (120 s): L3's premise on the corridor's two lanes — the gate tool's C4 table wants one justified abort and it
must be the PASS 1 → 0; the pass and the return that follow are legitimate. **C5 is a FOLLOWING scenario** (90 s): C3 with the lead braking
to a standstill; its `Expected:` line is the whole gate (the gate tool exits 3 on it). Card 3's `Near-Miss Events` and the gap minimum go in
the note, not the verdict — since 2026-11-29 the car stops once and stands (T-ACC-STANDSTILL-GAP-CREEP, fixed by `acc.standstill_launch_mode`),
so a creep toward the stopped lead is a regression to name. The hold is read by lint `standstill_creep` (2026-11-30; C5 and G2 — WARN above
0.05 m from the first-rest position, SKIP on H5 / C2): quote its detail line, never measure the stop by hand. Lint `standstill_rollback` is
not the hold criterion: it reads backward travel, and on that descent gravity pulls the car forward. **C6 is a FOLLOWING scenario** (120 s):
C1's 8 m/s lead with a second actor beside it in the passing lane — steady following across the km 37 descent, sag and climb; its `Expected:`
line is the whole gate (the gate tool exits 3 on it), and a lane change on it is a failure of the line's "0 lane changes". **C7 is C2 with the passing
lane FREE** (90 s): since the lead-aware in-time guard (2026-12-02) the car follows the 0↔8 m/s lead — "0 lane changes" is the guard's contract there, and a
`failed` change is the regression the scenario catches (`control/lane_change_reason` should read `infeasible_budget` / `below_min_speed`).

## Step 3 — Find the recording per scenario (--quick mode)

Disambiguation challenge: ACC scenarios share `track_id` with their base track in `recording_provenance` metadata, so `track_id=highway_65` could be H5 ACC or pure lateral highway_65. Use this hierarchy to disambiguate:

1. **Filename heuristic**: if recording filename contains the scenario short-name (e.g., `recording_*h5*.h5`), trust it
2. **ACC data presence**: if recording has populated `radar_*` / `lead_*` HDF5 fields (non-zero detection count or non-empty range timeseries), treat as an ACC run on that base track
3. **Recency**: if multiple ACC recordings exist for one base track, take the most recent
4. **Best-effort**: a recording cannot be confidently mapped to one *specific* scenario (e.g., H5 vs H6 both on highway_65). Note ambiguity in the report and evaluate against the universal ACC gates rather than the scenario-specific `Expected:` line

If no recording on the base track is younger than 7 days, mark scenario as `SKIPPED — no recent recording (run /e2e tracks/scenarios/<name>.yml to seed)` and move on.

### Steering field gotcha (2026-05-03 finding)

When verifying Δsteering criteria from a scenario's `Expected:` line, **do
NOT use `control/calculated_steering_angle_deg`** — it's all-zero on every
normal AV-stack recording. That field is populated *only* by
`tools/ground_truth_follower.py`, a special tool that drives along
ground-truth lane centers; the regular planner/controller pipeline never
writes it (recorder writes 0 when the ControlCommand attribute is None).

Use one of these instead, depending on what you want to measure:

| Field                                      | What it is                                      |
|--------------------------------------------|-------------------------------------------------|
| `control/steering`                         | Final commanded steering [-1, 1] (use this for Δsteering) |
| `control/steering_pre_rate_limit`          | Output of the controller before rate limiting   |
| `control/steering_post_rate_limit`         | After rate limiter                              |
| `control/steering_post_jerk_limit`         | After jerk limiter                              |
| `control/steering_post_smoothing`          | After smoothing (final stage)                   |
| `control/steering_rate_limited_active`     | Bool — was rate limit clipping?                 |
| `control/steering_jerk_limited_active`     | Bool — was jerk limit clipping?                 |

If a scenario's Δsteering criterion is "≤ 0.10" with no units, treat as
the normalized [-1, 1] form on `control/steering`. The 2026-05-03 A2 WARN
("calculated_steering_angle_deg reads 0.0000 throughout") was a false
warning caused by reading the wrong field; A2's actual Δsteering is
verifiable from `control/steering` instead.

## Step 4 — Evaluate each recording against `Expected:`

Universal ACC gates (apply to every scenario, hard fails):
- 0 collisions (`ACC_COLLISION_GATE` from `tools/scoring_registry.py`)
- TTC min ≥ 2.0s during ACC-active frames (`ACC_TTC_MIN_GATE_S`)
- No emergency e-stops that weren't expected per scenario header

Scenario-specific gates (parsed from `Expected:` line, scenario-by-scenario):
- Detection rate threshold (e.g., `≥ 95%`)
- Specific TTC bounds (e.g., `≥ 2.5s`)
- Comfort criteria (e.g., `accel_p95 ≤ 3.0 m/s²`)

Reject / free-flow scenarios (H9, H10, H11 — ACC must NOT engage) are gated on evidence, not on
absence: `vehicle/radar_fwd_candidate_present` fraction, the `vehicle/radar_fwd_reject_reason`
split over candidate frames, `vehicle/acc_active` edges = 0, and the lateral
`analyze_drive_overall.py` score with **every layer ≥ 95**. The numbers live in each file's
`Expected:` header. "acc never engaged" alone is not a PASS — a radar that never saw the car
produces the same line.

Use `tools/analyze/acc_pipeline_analysis.py --file <recording>` to extract the relevant metrics rather than rolling your own HDF5 reads.

**Lane-change scenarios (L2–L5, and C1 / C4 on the corridor):** run `python3 tools/analyze/lane_change_scenario_gate.py <recording>` and copy its `VERDICT:` (exit 0 PASS /
1 WARN / 2 FAIL) and its `note:` line. It applies each scenario's expectation table through the scorer's and the lint's own helpers and includes
the universal gates (collisions, TTC on ACC-active frames, lint FAIL, every layer ≥ 95 including Perception on the accuracy-aware ruler; its explicit legacy scoring kill-switch restores the historical exception).
`acc_pipeline_analysis.py` Card 1 (detection ≥ 95 %) and Card 2 (gap RMSE vs s*) are NOT gates on them: the lead starts 120 m out and is
PASSED, so whole-run detection reads ~60 % and the gap RMSE is meaningless by construction (the H8 lesson). Do not FAIL a lane-change scenario
on either; do not WARN it on a lint WARN the tool already folded into its verdict.

Append every scored recording to the suite ledger — `python3 tools/analyze/suite_history.py record <recording>` — and end the
sweep with `python3 tools/analyze/suite_history.py report --family acc` (Δ vs the previous 5 runs per scenario, same scorer).

## Step 5 — Per-scenario verdict

For each scenario, classify:

| Verdict | Meaning |
|---|---|
| **PASS** | All universal gates + all parsed `Expected:` gates met |
| **FAIL** | Any universal gate violated, OR any explicit `Expected:` criterion missed |
| **WARN** | Marginal (e.g., TTC_min between 2.0 and 2.5s); soft signal, not a gate failure |
| **SKIPPED** | No recent recording matched (--quick mode only) |
| **AMBIGUOUS** | Recording exists but can't be confidently mapped to this specific scenario |

## Step 6 — Output

For each scenario with a recording, run `python3 tools/analyze/acc_pipeline_analysis.py
--file <recording.h5>` and read **Card 5** for the composite ACC score
(0–100). Include it as a `Score` column alongside the existing `Verdict`.
The score is a continuous trend signal (Safety/Tracking/Behavior sub-layers,
weighted 50/30/20); the verdict is the binary pass-bar. **Both must appear** —
neither replaces the other. Score=`n/a` when ACC was inactive or fewer than
30 ACC-active frames — and for H9/H10/H11 the note column MUST then carry the
reject / free-flow evidence (see Step 4), e.g.
`(reject OK: cand 100%, wrong_lane 100%, engage 0; lateral 99.1, min layer Traj 97.1)`.

```
ACC SCENARIO SWEEP
══════════════════════════════════════════════════════════════════════════
Scenario              Base                Rec age  Verdict  Score   Sub
A1 (autobahn_a1)      autobahn            <age>    PASS/FAIL/...  n/a    (ACC inactive)
H5 (highway_h5)       highway_65          <age>    FAIL     62.5   S25 T100 B100
H6 (highway_h6)       highway_65          <age>    FAIL     n/a    (<30 ACC frames)
H9 (highway_h9)       highway_65          <age>    PASS     n/a    (reject OK: cand 100%, wrong_lane 100%, engage 0; lateral 99.1, min layer Traj 97.1)
H11 (highway_h11)     highway_65          <age>    PASS     n/a    (free-flow: no candidate, engage 0; lateral 99.0, min layer Traj 96.9)
L3 (highway_3lane_l3_abort_accelerating_follower) highway_3lane <age> PASS n/a (lane: L3: 2 success + 1 justified abort, LC 100, coll 0, TTC 20.1, lint F0 W0, car p95 0.45, lateral 96.6, min layer Traj 99.2)
L4 (highway_3lane_l4_stay_when_unsafe) highway_3lane <age> PASS n/a (lane: L4: 0 success, LC 100, coll 0, TTC 20.3, lint F0 W0, lateral 97.2, min layer Traj 99.8)
G2 (hill_g2)          hill_highway        <age>    FAIL     73.7   S60 T90 B83
... (all scenarios)
══════════════════════════════════════════════════════════════════════════
GATE: PASS / FAIL  (FAIL if any scenario FAILed; SKIPPED do not block)

Failures:    <list with one-line reason or "none">
Warnings:    <list or "none">
Skipped:     <count> — re-seed with: /e2e tracks/scenarios/<name>.yml
Ambiguous:   <count> — base-track recording can't be uniquely attributed

Score color bands:  ≥90 GREEN · 70-89 YELLOW · 40-69 ORANGE · <40 RED
The Behavior sub-score (B) catches longitudinal oscillation / jerk / bang-bang
behaviors that gate verdicts miss — a scenario can pass all gates but still
report Behavior=42 (rough ride). Surface this in the Failures/Warnings text
when the score is low even if the verdict is PASS.
```

## Known limitations (V1)

- **No per-scenario baselines.** ACC scenarios are evaluated against the `Expected:` line embedded in each file, NOT against `tests/fixtures/scoring_baselines.json`. That file's per-track scores are lateral-only.
- **Disambiguation is best-effort.** Until a `recording_provenance.scenario_id` field exists in the HDF5 schema, the playbook uses recency + ACC-data-presence + filename heuristics. Recordings flagged AMBIGUOUS are honest about not knowing.
- **`/scores` and `/sweep` collisions remain.** Both currently bucket by base `track_id`. Use `/acc-sweep` for ACC-aware results until those tools learn the `--scenarios` flag (deferred).

## References

- Scenario YAMLs: `tracks/scenarios/*.yml`
- ACC gates: `tools/scoring_registry.py` (ACC_COLLISION_GATE, ACC_TTC_*, ACC_NEAR_MISS_*)
- ACC analysis CLI: `tools/analyze/acc_pipeline_analysis.py`
- ACC PhilViz tab: `tools/debug_visualizer/backend/acc_pipeline.py`
- Lateral sibling: `/sweep` (lateral base tracks only — does NOT include scenarios)
