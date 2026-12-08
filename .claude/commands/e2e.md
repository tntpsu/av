End-to-end: build, run, analyze, and validate a scenario in one shot. Outputs a structured verdict and tells you exactly what to feed into `/diagnose` if anything fails.

The user's request is: $ARGUMENTS

**Validation scope:** Read `docs/agent/testing.md` before choosing live runs. Use focused changed-behavior, safety-negative and representative-control checks during design, with required code tests and relevant display regimes. Reserve the complete frozen driving matrix for separate unattended milestone qualification, normally overnight. Routine nightly rescoring is different coverage. Report targeted success separately from milestone completion.

## Step 1 — Resolve scenario (same as /run)

Parse $ARGUMENTS using the alias table in `.claude/docs/scenario_registry.md`. Accept fuzzy names:

| If user says... | Map to alias |
|----------------|--------------|
| "h2", "steady", "highway steady" | `h2_steady` |
| "h3", "brake", "hard brake" | `h3_brake` |
| "h4", "accel away" | `h4_accel` |
| "h5", "stop go" | `h5_stopgo` |
| "h6", "close gap" | `h6_close` |
| "h7", "catchup" | `h7_catchup` |
| "h8", "curve catchup" | `h8_curve` |
| "a1", "autobahn steady" | `a1_steady` |
| "a2", "autobahn brake" | `a2_brake` |
| "g1", "grade following", "hill following" | `g1_grade` |
| "g2", "stop on grade" | `g2_stop` |
| "highway", "hwy", "65" | `highway` |
| "sloop", "s loop", "s_loop" | `s_loop` |
| "mixed", "mixed radius" | `mixed` |
| "hill", "hill highway" | `hill` |
| "autobahn", "high speed" | `autobahn` |
| "hairpin" | `hairpin` |
| "l2", "pass slow lead", "lane change" | `highway_3lane_l2_pass_slow_lead` |
| "l3", "abort", "accelerating follower" | `highway_3lane_l3_abort_accelerating_follower` |
| "l4", "stay when unsafe" | `highway_3lane_l4_stay_when_unsafe` |
| "l5", "pass and return", "keep right" | `highway_3lane_l5_pass_and_return` |
| "l3b", "late follower", "commit past" | `highway_3lane_l3b_late_follower_commit_past` |
| "l3c", "reactive follower" | `highway_3lane_l3c_reactive_aggressive_follower` |
| "l3d", "two followers" | `highway_3lane_l3d_two_reactive_followers` |
| "c1", "corridor pass" | `i79_nb_km37_c1_pass_and_return` |
| "c2", "corridor stop go" | `i79_nb_km53_c2_stop_go_blocked` |
| "c3", "corridor hard brake" | `i79_nb_km3_c3_hard_brake` |
| "c4", "corridor abort" | `i79_nb_km37_c4_abort_accelerating_follower` |
| "c5", "corridor brake to stop" | `i79_nb_km3_c5_brake_to_stop` |
| "c6", "corridor steady follow" | `i79_nb_km37_c6_steady_follow_blocked` |
| "c7", "corridor stop-go free lane" | `i79_nb_km53_c7_stop_go_free_lane` |

**Config override:** If user says "with <config>" or "using <config>", use that config overlay instead of the registry default.

If alias not found, list 3 closest and ask.

## Step 2 — Build and run

Look up the scenario in `.claude/docs/scenario_registry.md` for config overlay, track YAML, and duration.

Run:
```bash
./start_av_stack.sh --build-unity-player --skip-unity-build-if-clean \
  --config config/<overlay>.yaml \
  --track-yaml tracks/<track>.yml \
  --duration <seconds>
```

Special cases:
- `hill` track with no explicit config override: **omit `--config`** (auto-derived q_lat)
- If user provides a config override, use it: `--config config/<user_config>.yaml`
- **NEVER omit `--track-yaml`** — car falls through road without it

Wait for the run to complete.

**Capture integrity and recovery:**
- Frozen qualification uses its registered acquisition runner, pinned player, exact case inputs and durations. Do not substitute generic commands, periodic rebuilds or automatic retries for that contract.
- Keep a current verified player when its producer sources are unchanged. Rebuild when source changes or a diagnosed build problem require it; a rebuild during qualification changes the pinned artifact and needs a new audit.
- Preserve every crash log and tiny/empty recording as a failed attempt. Do not delete stubs to hide an invalid capture. A separately labeled development recovery attempt may follow diagnosis; it earns no frozen qualification credit.
- A functional failure is not rerun unchanged hoping it passes. An environment-only interruption can receive a prospectively audited replacement with identical inputs; retain the original and every valid prefix.
- Stop and report a nonrecovering failure. Never displace a competing simulator or another agent's display work.

## Step 3 — Analyze

Run ALL of these in sequence:
```bash
python3 tools/analyze/analyze_drive_overall.py --latest
python3 tools/analyze/suite_history.py record --latest-per-track   # append the score to data/reports/suite_history.jsonl
```

If the scenario is an ACC scenario (h2-h8, a1-a2, g1-g2), also run:
```bash
python3 tools/analyze/acc_pipeline_analysis.py --latest
```

If the scenario is a lane-change scenario (l2–l5 on `highway_3lane`, launched with `config/acc_highway.yaml`; or c1 / c4 on the I-79 corridor,
launched with `config/acc_corridor.yaml` for 120 s — c2 / c3 / c5 / c6 / c7 are FOLLOWING scenarios, judged on their `Expected:` line; c6 runs 120 s, c7 90 s), its verdict comes from the
lane-change gate tool — the ACC analysis's Card 1 / Card 2 reference bars (detection ≥ 95 %, gap RMSE vs s*) are NOT gates on it: the lead
starts 120 m out and is passed, so whole-run detection reads ~60 % by construction. Run, and copy its `VERDICT:` and `note:` lines:
```bash
python3 tools/analyze/lint_recording_invariants.py --latest
python3 tools/analyze/lane_change_scenario_gate.py <recording>       # exit 0 PASS / 1 WARN / 2 FAIL; --json for the facts
```
The universal ACC gates (0 collisions, TTC ≥ 2 s on ACC-active frames) are inside the tool. Each check names the header line it enforces.

If MPC is expected to be active (any track with MPC config, or hill_highway with dynamic model), also run:
```bash
python3 tools/analyze/mpc_pipeline_analysis.py --latest
```

## Step 4 — Extract metrics and evaluate gates

From the analysis output, extract and evaluate against gates from `tools/scoring_registry.py`:

### Standard comfort gates:
- Accel P95 <= 3.0 m/s^2
- Jerk P95 <= 6.0 m/s^3
- Lateral RMSE <= 0.40 m
- Centered frames >= 70%
- Emergency stops = 0

### ACC gates (if ACC scenario):
- Collisions = 0
- TTC min >= 2.0s
- Gap RMSE <= 35m
- Radar detection >= 95%

### Scoring gates:
- Overall score (note vs baseline if available in `tests/fixtures/scoring_baselines.json`)
- Every layer score >= `LAYER_SCORE_MIN_PASS` from `tools/scoring_registry.py` (currently 95)
- Read the current value from scoring_registry.py — do not hardcode

## Step 5 — Output structured report

```
E2E REPORT — <scenario alias>
============================================================
Recording: <filename>
Overall Score: <score>/100

COMFORT GATES:
  [PASS/FAIL] Accel P95:     <value> m/s^2  (gate: 3.0)
  [PASS/FAIL] Jerk P95:      <value> m/s^3  (gate: 6.0)
  [PASS/FAIL] Lateral RMSE:  <value> m      (gate: 0.40)
  [PASS/FAIL] Centered:      <value>%       (gate: 70%)
  [PASS/FAIL] E-stops:       <count>        (gate: 0)

ACC GATES (if applicable):
  [PASS/FAIL] Collisions:    <count>        (gate: 0)
  [PASS/FAIL] TTC min:       <value>s       (gate: 2.0)
  [PASS/FAIL] Gap RMSE:      <value>m       (gate: 35)
  [PASS/FAIL] Radar det.:    <value>%       (gate: 95%)

LANE-CHANGE GATES (if l2–l5, c1 or c4; from lane_change_scenario_gate.py):
  changes: <list (t, from, to, outcome)>   reasons: <committed / aborted_follower / unsafe_follower counts>
  [PASS/FAIL] <each check the tool printed, verbatim>
  note: <the tool's note line — goes into the sweep's note column>

LAYER SCORES:
  Perception:  <score>  [OK/WARN/RED]
  Trajectory:  <score>  [OK/WARN/RED]
  Control:     <score>  [OK/WARN/RED]

MPC/DYNAMIC MODEL (if applicable):
  EKF source:       <imu/derived>
  EKF updates:      <count>
  C_f / C_r:        <values>
  Innovation P95:   <value> rad/s

VERDICT: PASS / FAIL
============================================================
```

## Step 6 — Overlay Dependency Audit (on FAIL)

If VERDICT is FAIL and the scenario uses a config overlay, check whether the overlay contains parameters that work around a base-config or code limitation:

1. Read the config overlay used for this scenario
2. For each non-geometry parameter in the overlay (anything other than track YAML, duration, speed limits derived from track geometry), check if ≥2 other overlays in `config/mpc_*.yaml` override the same parameter or subsystem
3. If ≥2 overlays work around the same subsystem, flag it as an architecture smell

```
OVERLAY AUDIT:
  Overlay: config/<overlay>.yaml
  Workaround params: <list of params that work around base config/code limitations>
  Same subsystem overrides in other overlays: <count> (<list>)
  Architecture smell: yes/no
  → If yes: <subsystem> has <N> track-specific workarounds — architecture review needed before tuning
```

If architecture smell is detected, recommend `/plan-feature` for an architecture fix rather than further tuning.

## Step 7 — Diagnose recommendation

If VERDICT is FAIL, classify the primary failure using the same priority table as `/diagnose`:

| Priority | Category | Trigger |
|----------|----------|---------|
| 1 | safety | E-stops > 0 or OOL > 0% |
| 2 | acc | ACC gate failures |
| 3 | mpc | MPC fallback > 0.5% |
| 4 | lateral | Lateral RMSE > 0.40 |
| 5 | comfort | Jerk or accel gate fail |
| 6 | perception | Detection < 80% |
| 7 | trajectory | Trajectory layer < LAYER_SCORE_MIN_PASS |
| 8 | control | Control layer < LAYER_SCORE_MIN_PASS |

Then output:

```
NEXT STEP:
  /diagnose                          <-- run this for full root cause analysis
  Primary issue category: <category>
  Key metric to investigate: <metric_name> = <value> (gate: <threshold>)
```

If VERDICT is PASS:

```
ALL GATES PASSED - no /diagnose needed.
Promotion checklist:
  [ ] Run regression on other tracks: /e2e highway, /e2e sloop
  [ ] Update baseline if score improved: tests/fixtures/scoring_baselines.json
  [ ] Update docs: docs/agent/current_state.md
```

---

Gate thresholds: `tools/scoring_registry.py`
Scenario registry: `.claude/docs/scenario_registry.md`
