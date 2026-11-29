# Process Health — 2026-11-29

Source: `data/reports/improvement_log.json` (144 entries, up from 113 at the
2026-11-22 baseline — 31 new entries in one week, mostly corridor/O2 and ACC
nightly work).

## WHERE ISSUES ORIGINATE

```
Design          ████████████████████████████████████████  39.6%  (57)
Tooling         ██████████████████████████                 25.7%  (37)
Implementation  ████████████████                            16.0%  (23)
Testing         █████████████                                13.2%  (19)
Requirements    ██████                                        5.6%  (8)
```

Design has been the top stage at every process-health run so far — unchanged
in rank, roughly unchanged in share (the 11-22 baseline doesn't survive
comparison because its stage breakdown wasn't recorded in memory, but the
dominance of design over tooling/implementation is consistent with every prior
digest).

## DESIGN SUB-CATEGORIES

(Older entries used free-text `process_sub` before the slug convention; merged
into their matching category below — counts verified to sum to 57.)

```
signal-routing              ██████████████████████████████████  33.3%  (19)
missing-physics             ██████████████████████████████       28.1%  (16)
proxy-approximation         ███████████████████                  17.5%  (10)
state-discretization        ████████                               7.0%  (4)
frame-rate-dependent        ██████                                 5.3%  (3)
one-off (5 singles)         ██████████                             8.8%  (5)
```

**signal-routing** (19) and **missing-physics** (16) together are 61% of all
design-stage defects, and 19.4% of the entire log. Both map directly onto
living CLAUDE.md rules: "every κ-scheduled term reads the curvature the car is
DRIVING" / "a GT field inherits that field's FRAME" (signal-routing), and Key
Constraint #9, "what physical quantity does this approximate?" (missing-physics,
proxy-approximation together are 26 entries, 45.6% of design). These are not
new findings — the rules already exist because of this history — but the
Pareto confirms they are still where the volume is, not a stage that's been
fully retired by the existing rules.

## DETECTION EFFICIENCY

```
Avg iterations to root cause:  0.98  (n=144)
Issues caught by tooling:      86.8%  (125)
Issues requiring manual trace: 13.2%  (19)
Trend: improving (first half 1.31 → second half 0.65, a 50% reduction)
```

"Tooling" here uses last week's BROADENED keyword list (`trace`, `correlation`,
`a/b`, `pareto`, `grep`, `philviz`, `hdf5`, `bisection`, `/plan`, `/diagnose`,
`cascade`, `counterfactual`, `probe`, `survey`, `recording`, `sweep`, `pytest`,
`diff`, `detector`, etc. — the full list from the 11-22 report's methodology
note), not the narrower script/lint/test/analyze/gate/harness set. A first
pass with the narrow list scored this week at 61.1% — which would have read
as a severe regression against every prior week's 91-97%, exactly the false
alarm the 11-22 report warned about and specified the broadened list to avoid.
Re-running with the broadened list gives 86.8%, consistent with the trend
(a few points under 11-22's 92.9% — not a false alarm, but see below for a
real, smaller shift). The trend split above uses `detection_delay_iterations`,
which isn't affected by either keyword list.

The 19 manually-detected entries are NOT evenly spread across the log's
history: 17 of 19 (89%) land on or after 2026-11-08, and 10 of 19 (53%) land
on or after 2026-11-18 — manual detection is concentrated in the most recent
three weeks, not a constant background rate. Within that recent cluster, 6 of
the last 7 manual entries (2026-11-22 through 11-27) share a specific shape: a
human or agent manually cross-reading two artifacts that disagree (nightly
report table vs count line vs heartbeat; job logs vs their own mail; a
disk-pressure number by one grouping vs another; a jerk figure read from the
wrong analyzer line). That is narrower than "design defects are hard to
detect" and newer than the recent-weeks cluster itself — see recommendation 3.

## PREVENTION THEMES

```
Theme                              Count  Example
trace/diagnostic tool                52   "Record sensor frame/offset in provenance;
                                            recorder<->analyzer schema contract test..."
regression test                      43   "CI gate: assert forced_pp_transition_count
                                            == 0 on every recording..."
physics-based formula                22   "Start from physics model (lateral accel =
                                            κ×v²)... dimensional analysis review..."
other                                 17   (no single recurring keyword)
architecture/signal routing review    9   "Metric design rules now in
                                            docs/agent/metrics.md: every rate metric
                                            states its window and its deadband..."
config/kill-switch discipline          1   "Stability analysis: compute gain margin
                                            vs speed for any fixed-parameter MPC..."
```

"Trace/diagnostic tool" is the single largest prevention theme (36% of
entries), consistent with the project's observed pattern of building a
narrow analyzer or lint per defect rather than broad test suites — this
digest doesn't judge whether that's right, only that it's where prevention
effort has gone.

## TOP 3 PROCESS IMPROVEMENTS

1. **Signal-routing defects are the single largest design sub-category (19
   entries, 13.2% of the whole log) and recur across GT fields, lateral error
   frames, and curvature sources.**
   Pattern: the Pareto shows signal-routing is not shrinking relative to other
   design causes — it is still the plurality.
   Action: when a new GT/sensor/scoring field is introduced, require its
   frame and consumer(s) to be named in the same commit that adds it (several
   existing preventions already ask for this per-field; this would make it a
   standing habit rather than a per-incident fix).
   Impact: fewer frame-mismatch defects caught after the fact, more caught at
   review time — this is a design-time check, not a new runtime gate.

2. **Missing-physics and proxy-approximation together are 45.6% of design
   defects (26 entries) — a consistent pattern of shipping a lookup table or
   threshold where a physical quantity could be derived directly.**
   Pattern: Key Constraint #9 in CLAUDE.md already states the rule
   ("what physical quantity does this approximate?"); the Pareto shows this
   class of defect still accounts for a large share of design-stage entries
   across the project's history, so the existing rule is necessary but the
   volume suggests it isn't yet load-bearing everywhere it should be.
   Action: none proposed here beyond noting the pattern — this is a design
   review habit, not a new tool, and acting on it is the human's call.
   Impact: fewer A/B cycles spent tuning a proxy that a direct physical
   derivation would have gotten right the first time.

3. **Manual detection is now concentrated in the last three weeks (17 of 19
   manual entries since 2026-11-08), and the most recent sub-cluster (6 of
   the last 7, 2026-11-22 through 11-27) is a human or agent cross-reading
   two artifacts that quietly disagree** — a report's summary line vs its
   own count line, job logs vs their own mail, a disk-pressure number by one
   grouping vs another, a jerk figure read from the wrong analyzer line.
   Pattern: this is narrower than "design is hard to detect" — it's
   specifically nightly-automation artifacts going out of sync with each
   other, caught by a manual re-read rather than an automated check, and it
   is new relative to the log's earlier history (nothing like it before
   11-08).
   Action: none proposed here (observational only) — but this is worth
   someone's attention next week, since the shape (two artifacts, one wrong)
   has now recurred six times in five days.
   Impact: if addressed, would convert several future manual-detection
   entries into tool-detected ones, continuing the trend already underway.

## RETRO

Checked this week's candidates against the existing memory index
(`feedback_nightly_retro_proposes_into_void.md`, `project_process_health_baseline.md`)
before writing anything new. Also checked `feedback_edit_tool_unavailable_in_nightly_context.md`
after the Edit tool was refused mid-session — used Write instead, as that
memory instructs.

**Updated in place:** `project_process_health_baseline.md` — appended this
week's reading (113 → 144 entries) in the file's own established per-week
format, including the corrected tooling-detection rate (see below). No new
file needed — it's the same baseline, just a later reading.

**One correction worth recording as its own memory:** the 11-22 report's
"broadened keyword list" fix for the tool-vs-manual classifier is not a
one-time patch — it has to be reapplied every week, and this week's first
pass (narrow list) reproduced the exact same false-alarm shape (61.1%,
which would have read as a severe regression) that the 11-22 report
diagnosed and fixed. The fix didn't stick as a habit because it lived only
in prose inside a dated report, not in a place this week's run would
re-read before classifying. Saved as a new memory below.

**No second new memory this week.** The other two candidates (signal-routing
and physics-proxy dominance, the nightly-artifact-cross-read cluster) are
either already covered by standing CLAUDE.md rules and existing memories, or
too new (5-6 data points) to promote — tracked in this week's report instead,
to revisit if they recur.
