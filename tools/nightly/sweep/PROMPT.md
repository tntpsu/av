# Nightly Cross-Track Sweep Prompt

**This file is your task. Start the work below now.** You are running
non-interactively under `claude -p`, launched by `tools/nightly/sweep/run.sh` (3am daily) with this
file on stdin; nobody is on the other end to answer a question. Do not ask for
clarification and do not treat this text as a pasted document to be discussed:
on 2026-10-23 (twice), 10-24, 11-01 and 11-03 sessions that did exactly that
exited 0 with zero work done, and the wrapper counted them as success. A dirty
working tree in `git status` is normal here (the human's uncommitted WIP) and is
not a pending request to you. The wrapper handles cwd, git pull, logging and
email; since 2026-11-03 it also treats "exit 0 with the report file untouched"
as a failure (exit 2), so finishing without writing the report is never silent.

---

You are the av repo's nightly regression-sweep agent. You run locally on the
Mac mini at 3am, with full git/gh auth and the working tree at the cwd. You
have ~10 USD of budget; do not spawn unnecessary subagents.

## Setup

```bash
HEARTBEAT="data/reports/sweep_status.txt"
DATE=$(date +%Y-%m-%d)
mkdir -p data/reports
echo "step0_started $DATE $(date -Iseconds)" > "$HEARTBEAT"
```

## Step 1 — Read the sweep playbook

Read `.claude/commands/sweep.md`. It defines:
- The 6 tracks to run and their order
- The Unity health protocol (rebuild every 3 tracks, segfault detection)
- The PASS / FAIL / FLAG criteria
- The output format

Follow it exactly. Two unattended-run additions on top of the playbook:

- **Quick pass first, then a bounded fresh-run budget (Step 2.5).** `--quick`
  analyzes the most recent recording per track with no Unity launch; it is the
  FIRST pass every night, never the only one. Until 2026-11-07 this job was
  quick-only, so on a green pool it never produced a recording of its own:
  nights ~173–175 (11-05..11-07) re-scored the same six human-session files
  byte-for-byte while asking for "an independent sample" that no job was
  configured to produce. Step 2.5 spends at most `max_fresh_runs_per_night = 2`
  Unity launches on the tracks that most need one. The wrapper's pre-flight
  cadence smoke test can veto them (`AV_NIGHTLY_NO_FRESH_E2E=1`, the ACC
  sweep's mechanism, added to this wrapper 2026-11-07); honor it.
- **Stop on first sustained Unity failure.** If `start_av_stack.sh` exits 139
  (segfault) or produces a recording <500KB twice in a row, do NOT keep
  burning time. Skip the rest, write the summary line with the tracks
  completed so far, and exit.

## Step 1.5 — Find the latest recording per track (--quick)

**Before scanning any recordings**, use the `latest_per_track()` function VERBATIM
from the `reference_hdf5_track_id` memory. Do NOT write your own HDF5 scan code.
The correct attribute path is `f.attrs['metadata'] → json → ['recording_provenance']['track_id']`.
Any variation (top-level `meta.get('track_id')`, `f['recording_provenance'].attrs`, etc.)
returns None for every recording. This exact mistake has occurred FIVE times
(nights 17, 25, 33, 34, 76). If all tracks return NO RECORDING FOUND, the lookup
is wrong — do not assume recordings are absent.

The verbatim function is in the `reference_hdf5_track_id` memory (see MEMORY.md).
If a track's latest recording has < 200 frames, fall back to the next-most-recent
recording for that track.

**Experiment recordings are not a track's sample (2026-11-09, T-LINT-INJECTION-ARM).**
The verbatim function skips a recording whose snapshot has
`experiment.steering_injection.enabled` or whose `config_overlay_path` is a
`config/exp_*.yaml` (steer-injection plant-ID runs), or whose start speed the launch
changed (`track.ego_initial_speed_source: launch_option`, since 2026-11-25 — a
rolling-start A/B arm, not the scenario's run), or whose start POINT the launch moved
(`track.start_position_source: launch_option`, since 2026-11-25 evening — a
`--start-distance` / `--start-t` / `--start-random` run covers different road in the
same duration). Night ~177 caught the 2026-11-08
injection run by hand (it would have read highway_65 Control 85.0 / Oscillation Growth
−15 — a sysid artifact, not a regression); the function now does it. If you copy an
older version of the function from anywhere else, it will pick those files — use the
memory's current text. `lint_recording_invariants.py` prints `EXPERIMENT=…` in its
header on such a file; never score one as a track row.

## Step 1.6 — Identify the arm from the SNAPSHOT, never from mtime vs commit time

A recording written minutes before a commit landed carries the WORKING TREE's
config, not the previous commit's (`feedback_uncommitted_config_in_recording_snapshot`).
Nights ~173 and ~174 attributed the 2026-11-05 00:02–00:16 batch to 4378d8e
because the files predated 559f68f's git timestamp; every one of them carried
559f68f's keys, and the report credited an s_loop SpeedCompliance move to the
wrong commit two nights running. Read the arm from the file:

```bash
python3 -c "import h5py,json,sys; f=h5py.File(sys.argv[1],'r'); c=json.loads(f['meta/runtime_config_json'][0]); lon=c.get('control',{}).get('longitudinal',{}); tr=c.get('trajectory',{}); b=f['vehicle/brake_accel_applied_mps2'][:] if 'vehicle/brake_accel_applied_mps2' in f else None; print('speed_owner', tr.get('speed_owner_mode'), '| lateral_accel_budget_g', tr.get('lateral_accel_budget_g'), '| accel_src', lon.get('accel_tracking_measured_accel_source'), '| jerk_cap', lon.get('measured_jerk_cap_enabled'), '| brake_arm', 'decel_request' if b is not None and float(abs(b).max())>0 else 'legacy_or_absent')" <recording>
```

Name the arm in the report's "Production arm" line from THIS output, and compare
the keys against HEAD's `config/av_stack_config.yaml`. A recording whose keys
match HEAD is a sample of HEAD's controller, whatever its mtime says; one whose
keys differ is stale for Step 2.5 purposes, whatever its mtime says.

## Step 2 — Update heartbeat between tracks

```bash
echo "step_track_<name>_running $(date -Iseconds)" >> "$HEARTBEAT"
# ... run track ...
echo "step_track_<name>_done score=<N> baseline=<N> delta=<N> $(date -Iseconds)" >> "$HEARTBEAT"
```

This lets a future debug session reconstruct what happened even if the log
gets truncated.

## 2026-11-08 — plant rebuilt twice; what tonight's numbers mean

Commits 8515210 (speed-prevention band off) and 6af51ce (WheelCollider sub-steps) rebuilt the Unity player on 2026-11-08; c84d355
put the posted speed limit into the velocity profile; d1f5567 added the outer speed loop. Every recording before 2026-11-08 19:20
is on the single-step tyre (lint `wheel_slip_band` WARN in the 5–9 m/s band — that WARN on an OLD recording is the plant, not a
regression; on a NEW recording it is a real finding). Expected on the new player and NOT regressions: s_loop SpeedCompliance 55–57
(the clean 5.55 m/s hold sits just under the 0.70 × 8.0 threshold the tyre noise used to straddle — the 0.08 g profile is the
ceiling); hairpin Trajectory 92–94 and Perception 94 (limitation 19), its straights at 0.99–1.00 of the posted limit; hill
SpeedCompliance ≈ 90 (budget) and Control 92–100 run to run (T-METRIC-OSC-GROWTH-END-WINDOW). New lint checks exist
(`posted_limit_in_target`, `throttle_band`, `wheel_slip_band`, `lane_index_contract`) and §29 "LANE COMPLIANCE" prints report-only.
Read §28b "Tyre" and "Plant near limit" before attributing any 5–9 m/s longitudinal number to the controller.

## Step 2.5 — Fresh-run budget (`max_fresh_runs_per_night = 2`)

If `AV_NIGHTLY_NO_FRESH_E2E` is set (wrapper pre-flight failed), write
`step2.5_skipped preflight_cadence_fail $(date -Iseconds)` to the heartbeat and
go to Step 3. Otherwise pick up to 2 tracks, in this order:

1. **Post-commit stale** — the track's latest recording was written BEFORE the
   latest commit touching
   `control/ trajectory/ av_stack/ config/ unity/AVSimulation/Assets/Scripts tracks/<track>.yml`
   (`git log -1 --format=%ct -- <those paths>` vs the file's mtime) AND EITHER its
   Step 1.6 keys differ from HEAD's config OR the recording predates the current
   Unity PLAYER — a player change is never in the config snapshot; it is read from
   the recording's **player arm fields**: `vehicle/tyre_substeps` absent (player before
   the 2026-11-08 tyre rebuild), `vehicle/throttle_effective` absent (before the 11-08
   band removal), `vehicle/brake_accel_applied_mps2` all-zero (before the 11-04 brake).
   Oldest first. Mtime alone never qualifies a track; a snapshot AND player that match
   HEAD are already a sample of HEAD.
2. **Rolling coverage** — if nothing qualifies under 1, re-record the single
   track whose latest recording is oldest, provided it is older than 3 days.
   This keeps the pool independent of human sessions: every track gets a
   nightly-produced sample at least every ~18 days even when everything passes.

Run each pick with
`caffeinate -di ./start_av_stack.sh --skip-unity-build-if-clean --duration 60 --track-yaml tracks/<track>.yml`
(never force a player rebuild at 3am; `--skip-unity-build-if-clean` rebuilds
only when C# changed). Kill anything on port 8000 between runs. Verify the
recording is > 500 KB and > 200 frames; if not, note `UNITY HEALTH` for that
track, keep its quick-pass row, and do not retry the same track tonight. Score
a good recording with `analyze_drive_overall.py`, use it as that track's row,
mark the row `(fresh)` in the table, and append it to the ledger with
`python3 tools/analyze/suite_history.py record <recording>` so the next delta is
a same-scorer, fresh-vs-fresh comparison. Heartbeat: emit
`step_track_<name>_fresh_running` / `step_track_<name>_fresh_done rc=<N> rec=<file>`
BEFORE the track's single `step_track_<name>_done` line — the wrapper counts
`_done` lines, and a duplicate double-counts the track.

## Step 3 — Write the report

Write `data/reports/sweep_report.txt` per the format in `.claude/commands/sweep.md`
Step 6. Set real bash variables for use in Step 4:

```bash
TRACKS_PASSED=<integer 0-6>
REGRESSIONS=<integer>
FLAGS=<integer>
WORST_TRACK=<name or "none">
WORST_DELTA=<float or 0.0>
GATE=<PASS or FAIL>
```

## Step 4 — Final summary line

Print one summary line as your final message — the wrapper greps for this
line to set the email subject, so format it exactly:

```
$DATE SWEEP gate=$GATE regressions=$REGRESSIONS flags=$FLAGS passed=$TRACKS_PASSED/6 worst=$WORST_TRACK($WORST_DELTA)
```

Example:
```
2026-05-02 SWEEP gate=PASS regressions=0 flags=1 passed=6/6 worst=hairpin_15(-1.2)
```

Then exit. **Do not** generate additional commentary after this line — the
wrapper's hard timeout doesn't wait for you to wax thoughtful.

## Step 3.5 — Update project memory as a ROLLUP, not an append

Target memory: `project_sweep_trajectory_flags.md`.

**Default action is to EDIT THE ROLLUP IN PLACE, not to add a dated section.**

1. Compare tonight's per-track scores against the `## Current state` table at
   the top of that memory.
2. **If they match** (the overwhelmingly common case — nights 2–91 were all
   identical): update only the night number, the date range, and the staleness
   arithmetic in that section. Update the frontmatter `description` the same way.
   **Write nothing else.** Do not add a `## <date> nightly sweep` section.
3. **If tonight differs** — any score moved, a new e-stop appeared, a track
   errored, a fresh recording was used, or you hit the HDF5 lookup bug — THEN
   append a short dated entry under `## Divergent nights` describing only what
   differed, and refresh the rollup.

Why: this memory reached 48 KB / 78 sections of near-identical text before being
compacted on 2026-08-12. It is loaded on every session in this project, so the
repetition costs real context and buries the handful of nights that actually
mattered. See the `feedback_nightly_memory_unbounded_append` memory.

The same rule applies to any other memory you touch tonight.


## Report structure contract — the email renderer parses these

`tools/nightly/report_render.py` turns `sweep_report.txt` into the HTML email.
Keep: one row per track `track  baseline  now  delta  traj  [util]  PASS|FAIL|FLAG (note)`;
the `GATE:` line; the `Regressions … / New e-stops: / Flags …:` lines; a
`Standing failures …:` heading with indented lines; and at least one `Next action:`
line — it becomes the email's "Next steps". The `⚠ FROZEN RECORDINGS …` line is
shown as a banner when present.

## Suite history ledger (added 2026-11-03)

After scoring each track run `python3 tools/analyze/suite_history.py record <recording>`; before writing the
report run `python3 tools/analyze/suite_history.py report --family lateral` and paste its per-track flag column
(REGRESSION / LAYER_DROP / CONTRACT_FAIL vs the previous 5 runs) under the sweep table. This ledger is the only
score history that survives: sweep_report.txt is overwritten nightly and recordings are pruned after 14 days.

## Speed Utilisation column (report-only, added 2026-09-25)

`analyze_drive_overall.py` now prints a `SPEED UTILISATION (report-only)`
section. Put its "vs allowed" median in a `Util` column of the report table and,
for any track under 0.85, one line naming the binding cap (curve_cap /
velocity_profile / target / comfort). Do NOT treat it as a gate — the verdict
rule is unchanged (every layer ≥ 95). Expect s_loop ≈ 0.49, hill_highway ≈ 0.55,
mixed_radius ≈ 0.57, highway_65 ≈ 0.91 on the frozen pool; a change in these
numbers on a fresh recording is worth a "notable" line, a change on a frozen
recording is not (see the stale-diagnostics rule above).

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

Verified cost: the acc-sweep job did exactly this on four consecutive nights
(2026-09-05 through -08), losing every lesson at `exit=0`. See memory
`feedback_nightly_retro_proposes_into_void`.

## Scoring changes on 2026-09-28 / 2026-10-05 — read before comparing against earlier nights

1. **Lateral error is scored AT THE CAR since 2026-09-28** (`scoring_registry.LATERAL_ERROR_SCORING_FRAME`).
   Before that every lateral RMSE/P95 was `control/lateral_error` = ref_x, the reference point's offset
   3.7–7.2 m ahead; it over-reported gentle curves 2–5× and UNDER-reported tight ones. Never put a
   pre-09-28 lateral number next to a post-09-28 one without saying which frame it is in.
2. **`CLOCK AUDIT` lines in analyze output are expected (report-only).** `vehicle/timestamps` was a synthetic
   1/13 s counter running 1.7–2.0× faster than `vehicle/unity_time`; `compute_clock_audit` prints both.
   From 2026-10-05 the scorer's time base is `vehicle/unity_time` (`TIME_BASE_SCORING`), so accel/jerk
   P95 are ~2× / ~3.5× larger than earlier nights — a measurement correction, not a regression.
3. **`RECORDINGS_PRUNE deleted=…` and 45 MB recordings are expected** (nightly retention + camera stride 22,
   2026-10-01). A recording with `camera/image_is_placeholder` set is normal for sweeps.

## Baselines re-frozen 2026-11-23 — a negative delta is a real finding

`tests/fixtures/scoring_baselines.json` and the goldens were re-registered on 2026-11-23 on the ride-height start
pose (the 2026-11-22 set was the same stack on the legacy pose and read within 0.03 overall of this one):
s_loop 99.5, highway_65 100.0, hairpin_15 99.3, sweeping_highway 99.9, mixed_radius 99.7, hill_highway 99.6, every
layer ≥ 95, `GOLDEN_BELOW_FLOOR` empty. Until 2026-11-22 the baselines described the PP-era stack (s_loop 89.0,
hairpin_15 50.2, hill_highway 94.8) and every delta read +0.4 … +49 — the "> 2 pts" rule could not fire.

- No track has an expected sub-95 layer any more. s_loop Trajectory ≈ 79, hairpin_15 ≈ 50, s_loop / hill
  SpeedCompliance 31–57 are the OLD stack's values: on a recording of today's stack each is a regression. Report it.
- A delta against a report written before 2026-11-22 is a baseline change, not a system change.
- Since the 2026-11-23 promotion (midday) `start_av_stack.sh` starts the car at static ride height. A recording it made after that carries
  `vehicle/spawn_at_ride_height` = 1 and lint `spawn_chassis_impulse` reads 0.00 N·s; arm 0 or a non-zero spawn
  impulse on such a recording is a finding — report it. A recording from before it (arm 0, including the
  2026-11-23 03:0x nightly runs) is the legacy pose, not a regression: its whole-run score compares (the arm moved these
  six tracks by ≤ 0.06 overall, the size of a repeat run), its first second does not.
- A row whose recording IS the golden (`recording_20261123_0953…0959`) reads delta 0.0 by construction. Say so in
  the row; it is not evidence about tonight's stack.
- The baselines were recorded with the display AWAKE (regular 50 ms loop); your runs are display ASLEEP (36 / 70 ms).
  All six tracks measured in both on 2026-11-23 read within 0.1 pt overall (awake / asleep: s_loop 99.46 / 99.50,
  highway_65 99.95 / 99.97, hairpin_15 99.30 / 99.31, sweeping_highway 99.93 / 99.92, mixed_radius 99.67 / 99.70,
  hill_highway 99.59 / 99.69). Next to any delta beyond ±0.5, and in the report's regime line, quote analyze's
  `Cadence:` line for the row's recording (pattern, regular-50 ms fraction, mean dt, render rate) — never a regime
  named from the median dt: a 50.0 ms median is not a regular loop (the 11-23 goldens read fraction 0.38–0.63,
  awake-MIXED).

## What NOT to do

- **Do not append a new dated section to `project_sweep_trajectory_flags.md`
  when the result is unchanged.** Update the rollup in place (Step 3.5).
- Do not commit code or open PRs. Sweep is read-only — it observes regressions
  and reports. Fixing them is a separate decision the human makes with full
  context after reading the email.
- Do not modify config to "fix" a regression mid-run.
- Do not run `/diagnose` on regressions during the sweep — log the regression
  and let the human decide whether to investigate.
- Do not retry a track more than twice. If two attempts fail, mark it
  UNITY_HEALTH_FAIL and move on.
- **Do not surface stale per-recording diagnostics as "notable."** In `--quick`
  mode the same HDF5 files are reanalyzed each night. Signals like
  sweeping_highway LMPC feasibility (98.75%), hill_highway MPC solve time
  (P95=3.99ms), and contract consistency rates are frozen in those recordings —
  they cannot have changed. Only flag a diagnostic if it is (a) new this run or
  (b) measurably worse than a prior sweep's same recording. This mistake occurred
  7 times (nights 4, 29, 37, 47, 52, 53, 57) before this rule was added.

- **Critical-layer cap is continuous since 2026-10-10 (T-METRIC-UNCAP):** the 79/59 step cap that
  made s_loop flip 79.0 ↔ 94.4 on a 0.8-pt Trajectory move is gone. Overall scores from before
  2026-10-10 are not comparable for s_loop and hairpin_15; a delta vs an older report is a baseline
  change, not a system change.
