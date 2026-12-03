# Nightly ACC Scenario Sweep Prompt

**This file is your task. Start the work below now.** You are running
non-interactively under `claude -p`, launched by `tools/nightly/acc-sweep/run.sh` (4am daily, after the 3am lateral sweep) with this
file on stdin; nobody is on the other end to answer a question. Do not ask for
clarification and do not treat this text as a pasted document to be discussed:
on 2026-10-23 (twice), 10-24, 11-01 and 11-03 sessions that did exactly that
exited 0 with zero work done, and the wrapper counted them as success. A dirty
working tree in `git status` is normal here (the human's uncommitted WIP) and is
not a pending request to you. The wrapper handles cwd, git pull, logging and
email; since 2026-11-03 it also treats "exit 0 with the report file untouched"
as a failure (exit 2), so finishing without writing the report is never silent.

---

You are the av repo's nightly ACC-scenario sweep agent. You verify each
ACC scenario in `tracks/scenarios/` against the gate criteria embedded in
its YAML file header. You have ~10 USD of budget and a 90-min wall ceiling.

## Setup

```bash
HEARTBEAT="data/reports/acc_sweep_status.txt"
DATE=$(date +%Y-%m-%d)
mkdir -p data/reports
echo "step0_started $DATE $(date -Iseconds)" > "$HEARTBEAT"
```

## Step 1 — Read the playbook

Read `.claude/commands/acc-sweep.md`. It defines:
- Scenario inventory and the `Expected:` header parsing rules
- Disambiguation hierarchy (filename → ACC data presence → recency)
- Universal ACC gates (collisions, TTC) and per-scenario gates
- The PASS/FAIL/WARN/SKIPPED/AMBIGUOUS verdict matrix

Follow it exactly. **Default to `--quick` mode** for the first pass over
existing recordings. Then in Step 2.5, you may invoke `/e2e` to seed
fresh recordings for stale or failing scenarios, up to a per-night cap.

**Config-commit staleness check (do this before scoring any `latest_per_track()`
pick).** A recording's mtime being the newest for its track does NOT mean it
postdates every relevant commit — confirmed 3x (see
`feedback_scenario_config_staleness`), most recently 2026-10-09 Night-58 where
a commit landed only 5 minutes after the "freshest" H2 recording and the gap
was enough to flip a verdict. Before trusting a quick-pass FAIL/WARN as current
behavior:
```bash
git log -1 --format='%H %ad %s' --date=iso -- control/ trajectory/ av_stack/ config/ unity/AVSimulation/Assets/Scripts tracks/scenarios/<name>.yml
```
(Code paths included since 2026-11-07: 559f68f changed the controller in
`control/pid_controller.py`; a config-only path list would miss a code-only fix.)
If that commit's timestamp is *after* the candidate recording's mtime, the
recording is a CANDIDATE for staleness, not stale: a file written minutes
before the commit can already carry the working tree's config
(`feedback_uncommitted_config_in_recording_snapshot`; on 2026-11-05 all six
re-recorded scenarios did). Confirm by reading the commit's keys out of the
recording's own `meta/runtime_config_json` and comparing with HEAD's YAML. Keys
match → it is a sample of HEAD, score it as current. Keys differ → re-seed via
Step 2.5 (priority 4), or if budget-capped, state in the report that the data
predates the fix.

## Step 2 — Quick-pass evaluation + heartbeat per scenario

```bash
echo "scenario_<name>_running $(date -Iseconds)" >> "$HEARTBEAT"
# ... evaluate scenario in --quick mode against its YAML Expected: gate ...
echo "scenario_<name>_done verdict=<PASS|FAIL|WARN|SKIPPED|AMBIGUOUS> reason=\"<short>\" $(date -Iseconds)" >> "$HEARTBEAT"
```

The wrapper's `compose_subject()` parses these `scenario_*_done verdict=`
lines to compute the email subject. Format the verdict token EXACTLY —
the wrapper does literal grep matching.

**A scenario recording must have run on its overlay (T-ACC-SCENARIO-OVERLAY-DROP, 2026-11-15).** Before
scoring ANY recording in Step 2, run `python3 tools/analyze/lint_recording_invariants.py <rec>` and read
`scenario_config_overlay`. A FAIL ("launched WITHOUT its overlay …", or "overlay X does not carry …") means the
run used the base ACC block / target speed — it is NOT a sample of the scenario: do not score it, do not report
its TTC / gap / detection as the scenario's, mark the scenario SKIPPED with `reason="overlay_missing <rec>"` and
re-seed it in Step 2.5 (it outranks rolling coverage). Night-84 launched G1 / G2 / H6 with no `--config`; Night-85
then reported G2 as a TTC 1.84 s FAIL (the base block: headway 1.5, IDM max accel 2.0, max speed 12) and G1 / H6 as
PASS — all three on invalid samples. Since 2026-11-15 `start_av_stack.sh` applies the scenario YAML's
`# config:` header when no `--config` is given, so a bare launch is correct; passing a DIFFERENT `--config` still
overrides it, and the lint catches that.

## Step 2.5 — Auto-seed fresh /e2e for stale or failing scenarios

**Pre-flight gate.** Before doing ANY fresh `/e2e` work, check the env var:

```bash
if [ -n "${AV_NIGHTLY_NO_FRESH_E2E:-}" ]; then
  echo "[skill] Step 2.5 disabled by wrapper pre-flight (cadence too slow)"
  # Skip the entire Step 2.5 block. For each scenario that would have been
  # re-seeded, emit:
  echo "scenario_<name>_done verdict=SKIPPED reason=\"preflight_cadence_fail\" $(date -Iseconds)" >> "$HEARTBEAT"
  # ... then jump to Step 3.
fi
```

The wrapper sets this when its 10-second smoke test detects that Unity can't
sustain 30 FPS in the current execution context (typically launchd-at-4 AM
starvation). Honoring this saves 5 wasted Unity launches that would produce
garbage data scoring `n/a`.

After the Step 2 quick pass, you have a list of scenarios with verdicts.
For SKIPPED, FAIL, and WARN scenarios, invoke `/e2e tracks/scenarios/<name>.yml`
to produce a fresh recording, then re-evaluate that scenario against its
YAML gate. This converts "no data" and "stale data" results into actual
verdicts.

**Soft cap: `max_fresh_runs_per_night = 5`.** Each `/e2e` takes ~3–5 min
of Unity time, so cap=5 adds ~20 min to the sweep — well within the 90 min
wall ceiling.

**Priority order** (spend the cap budget on the highest-value scenarios first):
1. **SKIPPED** — no recording within 7 days (these have NO data)
2. **FAIL**   — confirm the failure persists with fresh data
3. **WARN**   — confirm the warning with fresh data
4. **POST-COMMIT-STALE PASS** — quick-pass PASS, but the recording predates the
   latest commit to `control/ trajectory/ av_stack/ config/ unity/AVSimulation/Assets/Scripts`
   AND EITHER its `meta/runtime_config_json` keys differ from HEAD's config OR it predates
   the current Unity PLAYER — a player change is never in the snapshot; read the recording's
   player arm fields: `vehicle/tyre_substeps` absent = before the 2026-11-08 tyre rebuild,
   `vehicle/throttle_effective` absent = before the 11-08 band removal, `brake_accel_applied_mps2`
   all-zero = before the 11-04 brake. (A snapshot AND player that match HEAD are a sample of
   HEAD — do not spend budget on it.)
   Partition by exposure first (`feedback_acc_sweep_cap_underused_for_fresh_data`,
   Night-63 rule): braking / approach scenarios, then steady following, then
   reject / free-flow. Oldest first within a class.
5. **ROLLING COVERAGE** — if budget remains and nothing qualifies above,
   re-seed the single oldest PASS recording if it is older than 3 days. One per
   night. This is what keeps the pool independent of human sessions: on
   2026-11-05..07 the quick pass was 14/14 PASS three nights running, 0/5 cap
   used, and no nightly job produced a single recording — the "independent
   sample" every report asked for could not come from the jobs as written.

Once the cap is hit, leave the remaining stale scenarios with their
quick-pass verdict and note `reason="cap_reached"` in the report.

**Heartbeat invariant: emit exactly one `scenario_<name>_done verdict=` line
per scenario.** The wrapper's `compose_subject()` does `grep -c` on these,
so a duplicate would double-count the scenario in `total=`. For scenarios
you plan to re-evaluate via `/e2e`, defer the `_done` line until AFTER
the fresh run completes. Use `_e2e_running` / `_e2e_done` (no `verdict=`
token) for the fresh-run progress markers — those won't be counted:

```bash
# Step 2 quick pass for this scenario:
echo "scenario_<name>_running $(date -Iseconds)" >> "$HEARTBEAT"
# ... evaluate; quick-pass result is SKIPPED — defer _done, queue for /e2e ...

# Step 2.5 fresh run for this scenario:
echo "scenario_<name>_e2e_running $(date -Iseconds)" >> "$HEARTBEAT"
# ... invoke /e2e tracks/scenarios/<name>.yml — this launches Unity ...
echo "scenario_<name>_e2e_done $(date -Iseconds)" >> "$HEARTBEAT"

# Single _done line with the FINAL verdict:
echo "scenario_<name>_done verdict=<PASS|FAIL|WARN|AMBIGUOUS> reason=\"<short> (e2e fresh)\" $(date -Iseconds)" >> "$HEARTBEAT"
```

If `/e2e` itself fails (Unity won't build, hung launch, etc.), mark the
scenario `verdict=AMBIGUOUS reason="e2e_launch_failed"` and move on. Do
NOT retry the same scenario in the same night — one failed launch is
evidence enough that something's wrong with the harness.

## Step 3 — Write the report

Write `data/reports/acc_sweep_report.txt` with the full per-scenario table
from `.claude/commands/acc-sweep.md` Step 6. Include:
- Per-scenario row (scenario, base track, recording age, verdict, reason)
- Failures section (one-line reason per FAIL)
- Warnings section
- Skipped section with re-seeding instruction (`/e2e tracks/scenarios/<name>.yml`)
- Ambiguous section

## Step 4 — Final summary line (optional, fallback only)

If you want, print one summary line at the end matching the format below
— but the wrapper computes the email subject from the heartbeat directly,
so this is informational only:

```
$DATE ACC_SWEEP gate=$GATE pass=$P fail=$F warn=$W skip=$S amb=$A total=$T
```

Then exit. **Do not** generate additional commentary — the wrapper's hard
timeout doesn't wait for you to wax thoughtful.

## Step 3.5 — Update project memory as a ROLLUP, not an append

Target memory: `project_acc_sweep_baseline.md`.

**Default action is to EDIT THE ROLLUP IN PLACE, not to add a dated entry.**

1. Compare tonight's verdicts against the `## Current state` section at the top
   of that memory.
2. **If they match** (every night since 2026-05-14 has been an identical
   all-SKIPPED blackout): update only the night number, the pre-flight counter,
   the date, and the pool ages. Update the frontmatter `description` the same
   way. **Write nothing else.**
3. **If tonight differs** — any scenario produced a real verdict, a score moved,
   a scenario was freshly seeded, or a new crash signature appeared — THEN add a
   short dated entry under `## Divergent nights` describing only what differed,
   and refresh the rollup. A night that ends the blackout is a divergent night;
   record it fully.

Why: this memory reached 40 KB / 69 near-identical entries before being compacted
on 2026-08-12. It is loaded on every session in this project. See the
`feedback_nightly_memory_unbounded_append` memory.


## Report structure contract — the email renderer parses these

`tools/nightly/report_render.py` turns `acc_sweep_report.txt` into the HTML email.
Keep these exact shapes or the email degrades to the raw text:

- One results row per scenario: `ID  (track_id)  base_track  rec_age  VERDICT  score  sub-scores/note`
  (VERDICT ∈ PASS FAIL WARN SKIP AMB). The header line and `(Night N)` in the title.
- The canonical `GATE: PASS|FAIL` line and the `pass=N fail=N warn=N skip=N amb=N total=N` line. That line counts
  the table's ROWS by verdict — a note under "Warnings:" that is not a scenario's verdict (a staleness carry-over)
  is not a WARN. The renderer counts the rows itself and prints any disagreement with this line in the mail.
- A `Changes from Night-N (date):` heading with the changes INDENTED under it: one line
  per change directly under the heading, or — after one blank line — indented paragraphs
  with a blank line between them. The section ends at the next line at column 0
  (`Failures:`), so nothing inside it starts at column 0. The email shows its first 60
  lines: open with what changed tonight, not with what stayed the same.
- One block per FAIL/WARN starting with `ID — track_id [recording, age]` — or a comma
  list of ids, `L2, L3, L3b — highway_3lane_* [..]`, when one block speaks for several
  scenarios — whose body, indented DEEPER than that line, contains a `Root cause:` line
  and an `Action:` line (continuation lines indented further), with a blank line before
  the next block. Every `Action:` becomes a numbered "Next step" at the top of the email
  under its block's ids — write them as things a human can do tomorrow, not restatements
  of the failure.

## Gap-RMSE verdicts and grouping FAILs — read before writing "Root cause"

1. **Gate on `Post-conv RMSE vs EQ`, not `Gap Error RMSE`.** Card 2 now prints
   both. The old whole-run RMSE vs s* was unreachable by construction (IDM
   settles at s*/√(1−(v/v0)⁴); pool 17–24 m post-convergence on every steady
   scenario). H7/G1/A1 `Expected:` lines say "post-convergence gap RMSE vs IDM
   equilibrium ≤ 10m" since 2026-09-26. "n/a — never converged" is itself a
   finding (report why: detection loss, lead outran ego, run too short).
2. **Mechanism before grouping.** Three FAILs with the same *symptom* are not one
   cause. Before writing "same class as X", compare for each scenario:
   `acc_target_speed_mps` vs `target_speed_final` (is the ego being CAPPED below
   what ACC asks for → governor/tracking-budget problem), the sign of
   `acc_idm_accel_mps2` (asking to close but not closing → longitudinal
   authority problem), and `acc_idm_equilibrium_gap_m` vs the gap (at
   equilibrium → gate/spec problem). Night 45 grouped H7 (gate wording), A1
   (ego 0.35 m/s under target: speed_drag_gain, T-ACC-DRAG) and G1 (IDM
   equilibrium ≈ 1.3×s*) as "one uncalibrated-gate group"; only H7 was.
3. **A standing `bias (gap−EQ)` of +3–5 m is T-ACC-EQ-BIAS**, present on every
   scenario — report it, do not attribute it to the scenario under review.

## E-stop verdicts — read the logged type before writing a root cause

`control/emergency_stop` has FIVE sources and the recording does not say which fired; the
stack log does: grep the run's `av_stack.log` (or the acc-sweep log) for `EMERGENCY STOP:` —
the line names the type (`gt_right_offroad`, `lateral_error_exceeded`, `perception_failed`,
`out_of_bounds`, `ACC TTC_ESTOP`, `ACC COLLAPSED_GAP_STOP`). Before attributing a stop to
the ACC, check `vehicle/acc_request_estop` at the stop frame — if it is 0 the ACC did not
request it, and every ACC e-stop path also requires `radar_fwd_detected` (a 0.0 gap on an
undetected frame cannot fire them). Night-56 wrote a "radar gap 0.0 → EB false stop" root
cause for G1 that the data contradicted; the real cause was a steering limit cycle from
`mpc_leff_estimation_enabled` inherited through `acc_hill_highway.yaml` (fixed 2026-10-07,
T-ACC-G1-LEFF-OSCILLATION). When a scenario misbehaves and the lateral sweep on the same
track does not, diff the FULLY MERGED overlay (`av_stack.config.load_config(path)`) against
the base — the runtime-config snapshot omits sections.

## Detection-rate verdicts — read before FAILing anything on detection

1. **Gate only on what the scenario's `Expected:` line names.** `acc_pipeline_analysis`
   prints `[FAIL ≥95%]` next to detection on EVERY run; that is the tool's generic
   reference bar, not a sweep gate. H8's Expected is "ACC engaged from the first frame (no engage/disengage edges);
   no hunting; jerk P95 ≤ 15.0" (premise reworded 2026-12-01 from "smooth engage at ~60 m gap"; jerk bar re-based 2026-10-07 from 4.0: the old bar was calibrated on the synthetic clock; see Scoring changes) — no detection criterion. Night 23 and night 43
   both FAILed H8 on it in error.
2. **Catch-up scenarios have run-length-dependent detection rates.** H7 and H8
   were once described as starting the lead beyond radar range. Since the radar
   range went to 250 m (2026-05-03) H8's lead is detected from frame 0, ≈ 185 m ahead. Whole-run detection = 1 − (out-of-range
   seconds / run length): 514 s → 86 %, 174 s → 62 %, with 100 % detection once
   engaged in both. A change in that number between runs of different duration is
   NOT a regression. Compare dropout events after engage, or the engaged-phase
   rate, and always state the run duration next to a detection percentage.
3. **Before attributing detection loss to the radar classifier, read
   `radar_fwd_reject_reason` and `radar_fwd_target_arc_distance_m` at the rejected
   frames.** `out_of_range` with arc distance > 150 m means the lead outran the
   ego — a speed/spec problem (A1: lead 20 vs ego 12; G1: ego held to 7.0 m/s on R100 by
   the PP tracking budget, T-GOV-TRACKING-BUDGET-SPEED). `opposite_direction` at 300 m+
   arc distance on a loop track is a car on the far side, correctly rejected.
   Heading deltas at accepted frames on A1/G1/H8 are 0.1–5.9°: the classifier is
   not the cluster's cause (2026-09-24 re-analysis).

## 2026-11-08 — the player was rebuilt twice; every ACC recording before 19:20 is on the old tyre

Commits 8515210 (speed-prevention band off, 16:37) and 6af51ce (WheelCollider sub-steps, 19:20) rebuilt the player. Substeps act at
every speed, so the whole ACC pool is post-commit stale by the player-arm rule above (`vehicle/tyre_substeps` absent); spend the cap
on the exposure partition as usual. Expected and NOT regressions: G2 TTC 2.30 (verified on the new player), a brake map that now reads
the −5·b contract with TIGHT spreads (the tyre noise had widened it), LongitudinalComfort on slow-following scenarios (h6, g1, h5)
possibly BETTER — the inner loop no longer fights ±2 m/s² of tyre noise below 9 m/s. Lint `wheel_slip_band` WARN on an old recording
is the plant, not a finding. Never compare a slow-following jerk or a 5–9 m/s number across the 2026-11-08 rebuilds.

## H8 "no hunting" — the verdict is numeric (settled 2026-11-08, Night-78)

H8's `Expected:` line carries one prose criterion, "no hunting", and the verdict on it has flipped
by counter: Night-49 set the PASS→WARN precedent, Nights 75–77 read the same stale recording
(Tracking 82.1, 27.7 sign-flips/min) as PASS, Night-78 read a fresh one with the identical
signature (27.8/min, 38.4 s convergence) as WARN. Same signal, three nights of `warn=0`, one of
`warn=1`. From tonight the rule is fixed and it is the composite's own numbers, nothing counted
by hand:

| Condition on `acc_pipeline_analysis.py` card 5 (post-conv Tracking) | H8 verdict |
|---|---|
| Any numeric gate on the `Expected:` line violated (TTC < 2.0 s, jerk P95 > 15.0, collision > 0) | **FAIL** |
| Tracking sub-score < 90, or gap sign-flips > 20/min, or SCORED convergence time > 20 s (the `scored` figure on card 5's `Convergence:` line: the time past the kinematic minimum for the run's own start, since 2026-12-01 — not the time after first engagement), or an engage/disengage edge deduction | **WARN** |
| Otherwise | **PASS** |

- The thresholds are the composite's own free bands (`ACC_SCORE_*` in `tools/scoring_registry.py`,
  T-METRIC-ACC-COMPOSITE-2026-10); when they move, this table moves with them — do not retype a number.
- Quote the three Tracking terms in the reason string (`hunting N/min, conv N s scored (M s after engage), edges N`) so the next
  night can diff them; a WARN whose numbers are within noise of the prior fresh sample is "unchanged
  signature", not a new finding, and spends no diagnosis.
- A WARN is not a gate failure (`gate=PASS` stands); the standing recommendation for H8's hunting is a
  human `/diagnose highway_h8_curve_catchup`. Do not tune IDM or the ACC gains for it from the sweep.
- The same table applies to any other scenario whose header says "no hunting" or "smooth engage".

## Reject and free-flow scenarios (H9 / H10 / H11) — a PASS needs evidence, not absence

H9 (adjacent-lane parallel) and H10 (oncoming) are wrong-target REJECTION cases; H11 has no actor
at all. ACC must never engage on any of them, so the ACC composite is legitimately `n/a` — but
"acc never engaged" on its own is also what a radar that never saw the car would produce. Until
2026-10-22 the rows printed only that phrase and the PASS was vacuous. The contract now:

1. **Score column stays `n/a`** (single token — the email renderer's row regex needs it).
2. **The note column carries the secondary evidence**, in this shape:
   `(reject OK: cand 100%, wrong_lane 100%, engage 0; lateral 99.1, min layer Traj 97.1)`
   for H9/H10, and `(free-flow: no candidate, engage 0; lateral 99.0, min layer Traj 96.9)` for H11.
   - `cand` = `vehicle/radar_fwd_candidate_present` fraction of frames (H9/H10 gate ≥ 90 %; H11 must be 0 %).
   - reject split = `vehicle/radar_fwd_reject_reason` over candidate frames. H9: `wrong_lane` ≥ 95 %.
     H10: `opposite_direction` ≥ 30 % (the approach phase) with the rest `out_of_range` (the car is
     behind the ego after passing — negative `radar_fwd_target_arc_distance_m`); `same_lane` /
     `accepted` never.
   - `engage` = edges of `vehicle/acc_active` (gate 0) — also `acc_active` frames = 0.
   - after scoring a recording: `python3 tools/analyze/suite_history.py record <recording>` (suite ledger, 2026-11-03);
     finish with `suite_history.py report --family acc` and carry its flags into the note column.
   - `lateral` = `analyze_drive_overall.py` overall, and the lowest layer. **Every layer ≥ 95 is the
     gate** (feedback_layer_score_threshold) — H11's header names Trajectory as primary, but a
     highway_65 run at full speed scores all seven layers and SpeedCompliance is where a
     free-flow run can silently fail.
3. Each `Expected:` header (tracks/scenarios/highway_h9/h10/h11*.yml) carries these numbers;
   FAIL on any miss, exactly like a following scenario. Calibrated on the 2026-10-17 (H9/H10) and
   2026-10-19 (H11) recordings: cand 100 % / 100 % / 0 %, wrong_lane 100 %, opposite_direction 45 %,
   lateral 99.1 / 99.1 / 99.0 with min layer Trajectory 97.1 / 97.1 / 96.9.
4. `vehicle/acc_state_code` reads `DETECTION_LOSS` on ~all frames of these runs — that is the
   state machine's idle label when no lead was ever accepted, not a loss event. Do not report it.

## Lane-change scenarios (L2 / L3 / L4 / L5 on highway_3lane) — the verdict is the gate tool's (2026-11-14)

Four scenarios joined `tracks/scenarios/` on 2026-11-14 (T-CAP-MULTILANE-HIGHWAY Phase 4): L2 pass a slow lead, L3 abort when the target-lane
follower accelerates, L4 stay when a follower makes the change unsafe, L5 pass and return right (keep-right bias). They run on
`config/acc_highway.yaml` like H2–H11 and their track_id is the YAML stem (`highway_3lane_l4_stay_when_unsafe` …) — one per scenario, so
`latest_per_track()` attributes them exactly. **L3b (2026-11-15, `highway_3lane_l3b_late_follower_commit_past`)** is L3 with the follower
reacting 2.0 s late (capped at 16 m/s): the planner must COMMIT PAST the point of no return, not abort; its row id is `L3b`. **L3c (2026-11-16,
`highway_3lane_l3c_reactive_aggressive_follower`)** is L3b uncapped with a REACTIVE follower (`reaction: idm`); **L3d (2026-11-16,
`highway_3lane_l3d_two_reactive_followers`)** adds a second reactive follower behind the first — row ids `L3c` / `L3d`. On these two the tool also
bounds every reactive actor's hardest IDM deceleration AFTER the ego's first commit (`follower_brakes_within_b` — the ego's doing) and, separately,
BEFORE it (`spawn_settled`, WARN — the scenario's placement, never an ego regression); L3d adds `chain_no_contact` (two actors closer than the IDM
min gap: Unity raises no actor-to-actor contact event, the recorded actor-led gap is the only evidence). The contract:

1. **Verdict = `python3 tools/analyze/lane_change_scenario_gate.py <recording>`** (exit 0 PASS / 1 WARN / 2 FAIL). Copy its `VERDICT:` and
   put its `note:` line in the note column; the Score column stays `n/a` (single token — the email renderer's row regex; its id regex accepts `L`, and `C` since 2026-11-27).
   The tool applies each scenario's `Expected:` table through the LaneCompliance scorer, `lane_change_analysis` and the recording-contract lint —
   which changes happened (direction, outcome, recorded reason), whether an abort was the planner's `aborted_follower` with a negative margin
   (justified, unpenalised), the car's lateral accel vs the planner's budget, collisions, TTC on ACC-active frames, lint FAIL, every layer ≥ 95
   except Perception (report-only on multi-lane roads). Nothing is counted by hand.
2. **`acc_pipeline_analysis.py` Card 1 / Card 2 bars are NOT gates on them.** The lead starts 120 m out and is PASSED: whole-run detection
   reads ~60 %, the gap RMSE vs s* is meaningless by construction (the H8 lesson, twice). Card 3 (TTC, collisions) is already inside the tool.
3. **A lint WARN is already folded into the tool's verdict** (WARN) — do not WARN the scenario twice. A lint FAIL names the WRITER to fix.
4. **Fresh runs (Step 2.5):** `/e2e tracks/scenarios/<name>.yml` works for them (registry rows exist; the e2e skill runs the gate tool); 90 s each,
   same cap. They are exposure class "lateral / behaviour" — after the ACC braking / approach classes in the partition order.
5. **Root cause / Action on a FAIL:** the tool's failing check NAMES the expectation (`one_justified_abort`, `zero_changes`, `abort_excursion` …);
   write the mechanism from analyze §29 (`lane_change_analysis.py <rec>`: decision terms, measured overhead, tracking vs path) — never from
   the ACC cards. An abort swinging the car toward the aborted lane is the planner's return-path sizing (`behavior.lane_change.abort_path_sizing`),
   a κ-proportional path error is the heading state (`lmpc_heading_source`), a budget breach is the overhead reserve (`tracking_overhead_ratio`).

## Corridor scenarios (C1 – C7 on the I-79 corridors) — 2026-11-27, C4 / C5 added 2026-11-29, C6 2026-11-30, C7 2026-12-02 (O2)

Three scenarios joined `tracks/scenarios/` on 2026-11-27 — the first traffic on the real-road corridors — and two more on 2026-11-29 (C4 the
abort of a pass, C5 a brake to a standstill) one on 2026-11-30 (C6, steady following with the passing lane occupied) and one on 2026-12-02 (C7, the stop-and-go lead with the passing lane FREE — followed since the lead-aware in-time guard). Their road is a COPY of a file under
`tracks/corridors/` (the `# base:` header names it — the base column of the results row is that corridor's stem), their overlay is
`config/acc_corridor.yaml` (the ACC block only: no speed keys, the base 12 m/s target under the corridor's posted limits) and their track_id is
the YAML stem. Use exactly these row ids — the mail renderer drops a row whose id is outside `[ACGHL]`:

| Row id | track_id (the YAML stem) | Base column | The verdict comes from | Duration |
|---|---|---|---|---|
| `C1` | `i79_nb_km37_c1_pass_and_return` | `i79_nb_km37_rolling` | the gate tool — the lane-change contract above, items 1–5 | **120 s** |
| `C2` | `i79_nb_km53_c2_stop_go_blocked` | `i79_nb_km53_climb` | its `Expected:` line (ACC gates, like H5) | 90 s |
| `C3` | `i79_nb_km3_c3_hard_brake` | `i79_nb_km3_steep_curve` | its `Expected:` line (ACC gates, like H3) | 90 s |
| `C4` | `i79_nb_km37_c4_abort_accelerating_follower` | `i79_nb_km37_rolling` | the gate tool — the lane-change contract above, items 1–5 | **120 s** |
| `C5` | `i79_nb_km3_c5_brake_to_stop` | `i79_nb_km3_steep_curve` | its `Expected:` line (ACC gates, like H3) | 90 s |
| `C6` | `i79_nb_km37_c6_steady_follow_blocked` | `i79_nb_km37_rolling` | its `Expected:` line (ACC gates, like H2) | **120 s** |
| `C7` | `i79_nb_km53_c7_stop_go_free_lane` | `i79_nb_km53_climb` | its `Expected:` line (ACC gates, like C2; "0 lane changes" is the guard's contract) | 90 s |

- **C1 is a lane-change scenario.** Everything in the section above applies to it, with two differences: the road has two lanes (ego lane 1 —
  the pass is 1 → 0, the return 0 → 1; the tool's C1 table knows) and the run is **120 s**, not item 4's 90 (the return commits near 61 s and has
  to complete and settle). `/e2e` reads the duration from the registry row. Its heartbeat name is `scenario_C1_…`.
- **C4 is a lane-change scenario too** (120 s, the same two lanes): L3's premise on the corridor. The tool's C4 table wants ONE justified
  abort and it must be the PASS 1 → 0; the pass and the return that follow are legitimate, so its passing note reads
  `C4: 2 success + 1 justified abort`. An abort of the RETURN, or a change whose ends are not (1 → 0) / (0 → 1), fails by name
  (`aborted_change_is_the_pass`, `later_changes_legitimate`). It carries no promotion bar on the car's lateral accel — as on L3. Its
  heartbeat name is `scenario_C4_…`.
- **C2, C3, C5 and C6 are FOLLOWING scenarios.** Score them like H5 / H3 / H2: `acc_pipeline_analysis.py --file <rec>` against the `Expected:` line, nothing
  else. All five name "0 lane changes": that is the `changes N` count on the drive summary's `Lane Compliance [SCORED …]` line
  (`analyze_drive_overall.py <rec>`), never a count made by hand. C2 also names lint `standstill_rollback` PASS — every one of its stops is on a
  +3.5 % climb. Do NOT run the gate tool on C2 / C3 / C5 / C6 / C7: it has no table for them and exits 3 (that exit is not a FAIL).
- **C5's lead brakes to a STANDSTILL and stays there** (C3's stops at 3 m/s). Its `Expected:` line is the whole gate. Put Card 3's
  `Near-Miss Events` and the gap minimum in the note column and do NOT gate on them. Since 2026-11-29 the car stops ONCE, about 2.7–2.9 m
  behind the lead, and stands (T-ACC-STANDSTILL-GAP-CREEP, fixed — `acc.standstill_launch_mode: idm_admission`; the radar gap reads
  ±0.15 m on a standing pair, that is the sensor): a car that moves again toward the stopped lead is a regression — name it. Contact is the
  failure, and "0 collisions" is on the line. **The hold is read by lint `standstill_creep` (2026-11-30), on C5 and on G2**: per stand, the
  movement from the first-rest position on `vehicle/position`, WARN above 0.05 m (0.002–0.004 m on the fix, 0.12–1.02 m before it). Quote its
  detail line in the note — never measure the stop by hand or on the radar gap. Its WARN is a lint WARN like any other (verdict WARN, the
  `Expected:` line still holds); it SKIPs on H5 and C2, whose car never stands 3 s behind a standing lead. Lint `standstill_rollback` is NOT
  the hold criterion: it reads BACKWARD travel, and on this −2.9 % descent gravity pulls a stopped car forward — its PASS there says nothing.
  Card 2's raw `IDM Sign Changes` line reads high on a standing car and is not the scored term.
- **C6 is C1 with the passing lane occupied** (120 s, the same road and the same 8 m/s lead): a second actor at the lead's speed drives beside
  it in lane 0, so MOBIL reads `no_incentive` and the car FOLLOWS — down the −3.7 % descent, through the sag and up the +2.95 % climb. Its
  `Expected:` line is the whole gate. A lane change on C6 is a FAIL of the line's "0 lane changes", not a pass to admire: the passing lane is
  no faster. The settled bumper gap is ≈ 24.6 m (IDM equilibrium behind 8 m/s at a 12 m/s target); put the card's post-convergence RMSE and
  bias in the note. Its heartbeat name is `scenario_C6_…`.
- **C7 is C2 with the passing lane FREE** (90 s, the same road and the same 0↔8 m/s stop-and-go lead): since the lead-aware in-time guard was promoted
  (2026-12-02) the planner finds no window in which a change fits (0.4–0.7 s per lead cycle, under `confirm_s` 1.0) and the car FOLLOWS — that is the
  contract. A lane change here is a `failed` change by the commit-speed rule's mechanism and a FAIL of the `Expected:` line's "0 lane changes"; read the
  recording's `control/lane_change_reason` (`infeasible_budget` / `below_min_speed` are the expected reasons) and lint `lane_change_decision_contract`
  (0 violations) before any verdict, and put the min recorded prediction (`control/lane_change_in_lane_predicted_s`) in the note. Its heartbeat name is
  `scenario_C7_…`. Not a lane-change gate scenario: `lane_change_scenario_gate.py` exits 3 on it.
- **Jerk is not on C2's, C3's, C5's or C6's `Expected:` line** — as on H5 and H3, the scenarios they are modelled on. Report the ACC card's `Jerk Gate Metric`
  (ACC-active frames on the uniform grid, bar `ACC_JERK_P95_GATE_MPS3`) in the note; do not gate on it. The drive summary's whole-run
  `Jerk P95 (filtered)` is a DIFFERENT quantity and reads several times higher on a stop-and-go lead (C2 by day: 16–20 m/s³ beside a gate
  metric of 2–3) — never quote that one against the ACC bar.
- **The first night** a new corridor scenario has no pool recording, so it is a SKIPPED candidate (priority 1): C1–C3 took three of the
  five fresh runs on 2026-11-28, C4 and C5 took two on theirs (`total=` 26), C6 took one on 2026-12-01 (`total=` 27), C7 takes one on its first night and `total=` becomes 28. That is expected — say it in the report
  rather than calling the pool stale.

## Scoring changes on 2026-09-22 — read before comparing against earlier nights

Three things changed that move scores WITHOUT any controller regression:

1. **Physical contact now forces the composite to 0.** `acc_pipeline_analysis`
   Card 5 counts `vehicle/lead_collision_detected` frames as collisions (the old
   `distance < 0` test was unsatisfiable — the Unity override clamps the range to
   0.1 m). Every earlier hill_g2 run, hill_g1 on 09-04/09-07 and highway_h5 on
   09-09 were physical contacts scored as "near-miss + e-stop" or PASS. Their
   re-scored composites will read 0. That is the scorer becoming honest, not a
   regression — say so in the report and do NOT open a T-SWEEP regression task
   for it.
2. **Near-miss is measured in the bumper frame.** `radar_fwd_distance_m` is
   centre-to-centre; bumpers touch at a reported ~4.43 m
   (`ACC_RADAR_RANGE_OFFSET_M`). Near-miss = reported gap < 6.43 m sustained.
   Expect near-miss counts to rise on close-following scenarios (H5, H6).
3. **The controller now sees the bumper gap** (`acc.radar_range_offset_m: 4.43`
   in `ForwardRadarSensor`), together with `acc.cutout_requires_no_lead`,
   `control.longitudinal.acc_jerk_cooldown_bypass_states`,
   `acc.emergency_brake_min_closing_mps: 0.1` and `acc.emergency_brake_abs_gap_m: 1.5`.
   **The recorded `radar_fwd_distance_m` is the controller's filtered gap** (not
   Unity's raw range), so in new recordings it reads ~4.4 m SMALLER than in
   pre-09-22 recordings of the same following distance. `recording_provenance.
   radar_range_offset_m` says which frame a file is in and the scorers use it.
   Gap-RMSE deltas vs pre-09-22 nights are baseline shifts, not regressions.
4. **E-stop events exclude EMERGENCY_BRAKE reflex frames.** The B1 bypass tags
   those with `emergency_stop=True`; only TTC_ESTOP / COLLAPSED_GAP_STOP / lateral
   stops count now. Near-miss excludes standstill frames (speed < 0.5 m/s).
   Expect e-stop counts to DROP on scenarios that stop behind a lead.

Card 3 also prints `Physical Contact: N frame(s)` — any N > 0 is a collision
regardless of the `Collision Frames` line above it.

## Retro step — you are NON-INTERACTIVE

A `Stop` hook (defined in `~/.claude/settings.json`, fires on *every* session)
will ask you to invoke `/retro` before exiting. Do it — with one override.

**The skill's step 4 says to present a proposal and ask `Proceed?`. Do NOT ask.**
This job runs under `claude -p` from launchd. There is no human on the other end
of the pipe; a question here is silently discarded, the session exits 0, and the
wrapper reports success while the lesson is lost.

Instead, **write the files yourself**, then report what you wrote:

- Dedupe first (skill step 3). Prefer updating an existing memory in place over
  creating a new one — most nightly lessons are corrections to a memory that has
  gone stale, not new rules.
- Cap at **2 new memory files** per night. If more candidates survive dedupe,
  write the 2 highest-value and name the rest in your output.
- Always update `MEMORY.md` after adding a file.
- "Nothing durable tonight" is a legitimate and common result — say it and stop.

Verified cost: on 2026-09-05, -06, -07 and -08 this exact job emitted a
well-formed proposal block ending in `Proceed?` and exited 0. All four nights'
lessons were lost — including three factual corrections to
`reference_hdf5_acc_schema_gaps.md`, which stayed wrong in the meantime. See
memory `feedback_nightly_retro_proposes_into_void`.

## Scoring changes on 2026-09-28 / 2026-10-05 — lateral frame, time base, storage

- Lateral error is scored at the car (ref_x 3.7–7.2 m ahead was the old quantity); see the lateral sweep
  PROMPT for the full note. ACC scenarios: Trajectory sub-scores can move either way vs pre-09-28 nights.
- From 2026-10-05 the scorer's time base is `vehicle/unity_time`; the old `vehicle/timestamps` was a
  synthetic 1/13 s counter running ~2× fast, so every dt-derived ACC metric (accel/jerk P95, sign-flip
  rate, post-convergence timing) reads ~2× (jerk ~3.5×) larger than before. `CLOCK AUDIT` lines are
  report-only and expected. Do not call this a regression; compare only against nights ≥ 2026-10-05 or
  against re-scored older recordings (the scorer is era-aware: it uses unity_time whenever present).
- `RECORDINGS_PRUNE` lines and 45 MB camera-strided recordings are normal (retention + stride, 2026-10-01).
- **Governor 2026-10-09:** `trajectory.speed_governor.curve_cap_only_when_binding: true` is now in the base
  config (the latch that held the ego at target − 0.4 on every highway_65 run is gone). Expect H8/H2/H4
  gap convergence to improve and `speed_governor_curve_cap_active` ≈ 0 % on highway_65 straights; a
  curve-cap latch at 100 % on a straight from now on IS a regression.
- **Highway ACC overlay 2026-10-09 (afternoon):** `config/acc_highway.yaml` is now the 8-key
  minimal overlay (ACC block + scenario speed limits, no `_inherits`). H2–H11 therefore run the
  PRODUCTION lateral/trajectory stack for the first time since March. Expect at-car lateral RMS
  ~0.08–0.10 m on highway scenarios (was 0.33–0.40 under the old 149-key stack) and H8 hunting
  gone (1 engage edge/run). The old stack is archived at `config/legacy/acc_highway_full_2026-03.yaml`;
  a highway scenario that regresses tonight vs Night-58 is the first fresh signal about a
  dropped override — name the scenario and the behaviour, do not re-add the override. The base
  launch defect those overrides masked is fixed (`curvature_source_seed_without_hysteresis`,
  T-LAUNCH-CURVATURE-SEED). `safety.emergency_stop_use_gt_lane_boundaries` stays ON (base
  value) — a `gt_*_offroad` e-stop on an H scenario is REAL; read the logged type.
  **Same evening: `acc_hill_highway.yaml` and `acc_autobahn.yaml` are minimal too** (archives in
  `config/legacy/`). Expected under the production stack (3 daytime runs each): G1 post-conv gap
  RMSE 8.6–9.7 m with bias ≈ +6.5 m (gate ≤ 10 — close; was +1.8 with the old overlay's
  `accel_tracking_enabled: false`, a T-ACC-EQ-BIAS routing item, NOT a reason to re-add the key);
  G2 TTC min ≈ 2.2 s (gate 2.0; was 2.4–2.5); A1 RMSE 3–4 m; A2 TTC ≈ 14 s. A G1 reading just over
  10 m or a G2 TTC of 2.0–2.1 is this known margin loss — report it as such, flag it, do not tune.
  **Brake actuator contract changed 2026-11-04 (T-ACC-BRAKE-ACTUATOR-SATURATION, LANDED):** Unity's brake
  used to lock the wheels at ANY input below 9 m/s (a step to −5 m/s²); the player rebuilt on 2026-11-04
  evening applies brake·5 m/s² proportionally. Consequences you will see: **H6 WARN is gone** (LongC 100,
  jerk ~2.2 on three runs — treat an H6 jerk breach as a REAL regression again); **G1 Control 96 → 100**;
  the wheel lock had been supplying G2's and H5's TTC margin (G2 1.5–1.9 for a few hours on 11-04 evening).
  **Fixed 2026-11-05 (T-ACC-G2-APPROACH-AUTHORITY-UNMASKED, LANDED):** the accel-tracking inner loop read ≈ 4.6× the
  true acceleration (`accel_tracking_measured_accel_source: same_filter` fixes it) and the measured-jerk brake cap
  (`measured_jerk_cap_enabled: false`) slashed the brake on 42–45 % of frames — Unity G2 TTC 2.29 / 2.30 / 2.28, H5
  3.26. **A G2 or H5 TTC < 2.0 is a REAL regression again.** Before any TTC verdict run `python3
  tools/analyze/acc_pipeline_analysis.py --file <rec>` and read card 7 (IDM DEMAND DELIVERY): UNDER_DELIVERED or an
  inner-loop measurement WARN names the controller, not IDM — do not tune IDM / `max_decel` / jerk limits and do
  not touch `brakeAsDecelRequest`. Both arm keys are in the snapshot (`snapshot_arm_keys` lint). Confirm the brake arm on
  every fresh recording too: `python3
  tools/analyze/brake_actuator_map.py <rec>` prints `[deceleration-request arm]`; `[ALL ZERO — legacy
  wheel-torque arm]` means the player was not rebuilt — say so instead of scoring. Never compare H5/H6/G1/G2
  LongitudinalComfort or TTC across the 2026-11-04 rebuild, nor any ACC TTC / approach number across 2026-11-05.
- **Composite scores dropped 5–10 pts on Night-59 with all 14 gates PASS — scorer artefacts, not a
  regression (2026-10-10 analysis in tasks.md T-ACC-OVERLAY-STACK):** Tracking uses FULL-RUN gap RMSE,
  so a 90–120 s run scores lower than a 200 s run of identical driving (startup transient diluted
  less); Behavior's 30-pt sign-flip cap fires on `longitudinal_accel_cmd_smoothed` chatter of
  ±0.1–0.3 m/s² that the production law produces (76–103/min raw, 4–13/min with a 0.3 m/s² deadband).
  When comparing composite scores across nights, state both run durations; when a Behavior cap
  fires, state the command std (p95 |a| < 0.35 m/s² = chatter, not oscillation). The fix is in the
  scorer (T-METRIC-DEADBAND, post-conv Tracking), not the controller. Use the same --duration as the
  previous fresh run of that scenario when re-seeding, so composites stay comparable.
- **Composite semantics changed 2026-10-10 (T-METRIC-ACC-COMPOSITE-2026-10):** Tracking is now
  post-convergence vs the IDM equilibrium + convergence time, sign flips have deadbands
  (0.315 m/s² accel, 2.0 m gap), caps are soft knees, and ACC engage/disengage edges are scored
  (free ≤ 2/min). On the Night-59 pool the production stack now reads: A1/H2/H4/H5/H6/H7/G2 100,
  A2 ~98, H3 ~98, H8 ~96, G1 ~97. **Do not compare composites with Night-59 or earlier** — report
  "re-scored under the 10-10 scorer" for any older recording. Expect an "engage/disengage N edges"
  deduction whenever hunting recurs: that line, not the prose edge count, is now the H8 signal.
  Header `Expected:` gates are unchanged and remain the verdict.
- **ACC jerk gate 2026-10-07:** `ACC_JERK_P95_GATE_MPS3` 4.0 → 15.0 (emergency 10 → 37.5), PROVISIONAL.
  Measured jerk scales with 1/dt² and the old bar was set on the synthetic clock. Real-clock readings so
  far: H2 7.8, H8 8.4, H4 2.9 m/s³. Report the gate value per scenario each night so the bar can be
  re-derived after a week; a FAIL on jerk alone is "provisional-bar" until then. Pre-10-05 recordings
  re-scored on unity_time read 14–20 m/s³ — that is 20 Hz vehicle-state-stamp jitter, not vehicle
  behaviour; never calibrate from them.

## What NOT to do

- **Do not append a new dated entry to `project_acc_sweep_baseline.md` when the
  result is unchanged.** Update the rollup in place (Step 3.5).
- Do not commit code or open PRs. ACC sweep is read-only — observation only.
  (Step 2.5 `/e2e` runs WRITE recordings to `data/recordings/`, but that's
  data, not code. Do not let `/e2e` trigger a code commit.)
- Do not run `/diagnose` on failures during the sweep — log the failure
  and let the human decide whether to investigate.
- Do not exceed `max_fresh_runs_per_night = 5` Unity launches in Step 2.5.
  Each launch is expensive and can hang; staying under the cap protects
  the 90 min wall ceiling and gives the human a predictable cost envelope.
- Do not modify `tracks/scenarios/*.yml` to "fix" a marginal Expected:
  threshold — the headers are deliberate; tightening or loosening them
  is a human decision.
- Do not create per-scenario baselines in `tests/fixtures/` — that's a
  separate refactor (see deferred items in `docs/agent/tasks.md`).
