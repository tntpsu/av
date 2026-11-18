# Process Health Report — 2026-11-08

Source: `data/reports/improvement_log.json` (48 entries, 2026-03-22 → 2026-11-08)
Previous report: `process_health_2026-11-01.md` (36 entries)

## WHERE ISSUES ORIGINATE

```
Design           ███████████████████████                             47.9%  (23)
Tooling          █████████                                            18.8%  (9)
Implementation   ███████                                              14.6%  (7)
Requirements     █████                                                10.4%  (5)
Testing          ████                                                  8.3%  (4)
```

Design's share **dropped again**: 55.0% (10-18) → 52.8% (11-01) → 47.9% (this week) — the
second consecutive weekly decline. 12 new entries landed since last week (one backfilled at
2026-10-17, eleven dated 2026-11-03 through 2026-11-08); only 4 of the 12 are `design`, while
`tooling` nearly doubled (5 → 9) on a single-day batch of nightly/PhilViz infrastructure work
(2026-11-03). Too early to call this a reversal of the design-dominant pattern — it's one
infrastructure-heavy week (T-PHILVIZ-REBASE / T-PHILVIZ-INVARIANT-LINT), not evidence design
defects slowed.

## DESIGN SUB-CATEGORIES (23 entries)

```
missing-physics               ██████████                              21.7%  (5)
signal-routing                ████████                                17.4%  (4)
proxy-approximation            ████                                    8.7%  (2)
state-discretization            ████                                   8.7%  (2)
frame-rate-dependent-formula     ████                                   8.7%  (2)   ← NEW this week
(remaining 8 entries: pre-2026-04-10 freetext subs, one each)
```

**`missing-physics` overtakes `signal-routing` as the top design sub-category** (2 → 5, +3 this
week): 2026-10-17 (wheel-angle units), 2026-11-04 (WheelCollider brake lockup below 9 m/s),
2026-11-08 (velocity profile never re-closes the loop on arc speed). **These three are not
independent recurrences — they are sequential layers of one excavation.** Per CLAUDE.md's own
chain (T-ACC-BRAKE-ACTUATOR-SATURATION → T-ACC-G2-APPROACH-AUTHORITY-UNMASKED →
T-LONG-ARC-SPEED-SHORTFALL), each fix unmasked the next defect in the same longitudinal stack:
fixing the brake actuator map exposed the inner accel-tracking loop's ×4.6 measurement error,
and closing that loop exposed the planner never re-closing on speed. Counting this as "3rd
instance of missing-physics, escalate" would be the wrong read — it's one root-cause thread
being pulled, and the right question next week is whether a *fourth* longitudinal layer
surfaces (the s_loop arc-noise follow-up already named in CLAUDE.md,
T-LONG-INNER-LOOP-ARC-NOISE) or whether a missing-physics instance appears in an **unrelated**
subsystem — only the latter would confirm a cross-cutting pattern.

**New sub-category: `frame-rate-dependent-formula`** (2 instances, both 2026-11-03, one root
cause: the ACC jerk gate differentiated speed on the loop's own jittered dt instead of a
resampled uniform grid, so ~80% of the "signal" was frame-interval noise — T-METRIC-ACC-JERK-CADENCE-JITTER).
Both instances trace to the same commit and were fixed same-day. One data point, not yet a
theme — watch whether a third rate-metric (steering rate, lateral jerk) shows the same defect
before naming this a systemic class.

## DETECTION EFFICIENCY

```
Avg iterations to root cause: 1.4   (was 1.6 last week)
Tooling-assisted:              92%  (44/48, was 97% / 35/36 last week)
Manual trace:                   8%  (4/48)
Trend: improving (first half 2.12 → second half 0.71)
```

The headline average keeps falling, but the tooling-assisted share **dipped** 97% → 92% this
week — not a detection regression, but a shift in *what* needed manual tracing. All four manual
entries this week are process/meta-audits rather than control-logic defects: a human asking
"what happened overnight" to find two silent nightly-failure modes (2026-11-03), and a human
asking "how stale is PhilViz" to find four backends reading pre-09-28 scoring conventions
(2026-11-03). Nothing currently watches for "is this consumer still reading the convention the
producer switched away from N weeks ago" — that's a generalizable gap (same shape as the
2026-11-01 "absent scoring layer" miss), not a one-off.

## PREVENTION THEMES

| Theme | Count (this week) | Example |
|---|---|---|
| Convention-at-source / parity testing | 2 | `backend/scoring_frames.py` wraps the scorer's resolvers; `test_philviz_scoring_frames_parity.py` pins PhilViz numbers to the scorer's goldens |
| Resample before differentiating | 2 | ACC jerk now resampled onto median dt before the second difference (ACC_JERK_GRID kill-switch) |
| Characterize full input range before fitting/tuning | 1 | Brake actuator map must be sampled across its whole input range, not one operating point, before fitting a plant model |
| Artifacts over agent-reported success | 1 | Nightly wrapper now derives verdict from `auth_ok` + report-mtime, never from the agent's own exit code |
| Lint controller-internal derivatives against ground truth | 1 | Any rate the control loop acts on gets recorded and linted against a `unity_time`-derived reference |

"Convention-at-source" (first named 2026-10-18, confirmed 2026-11-01) now has its **third
venue**: orchestrator values (10-18), scoring-registry constants (11-01), and now PhilViz's
consumption of scorer conventions (11-03, via `scoring_frames.py`). It has moved from a design
rule to an actively-applied pattern with its own regression test — this is the clearest "process
improvement that stuck" in the log's history.

## STANDING ITEMS — STATUS CHECK

**Frame/sign/convention lint — CLOSE OUT, built via a different mechanism than proposed.**
First recommended 2026-10-16 as a static `# frame:` annotation lint in `scoring_registry.py`;
re-asked 10-18, escalated (not re-asked a 4th time) 11-01. `grep -c "# frame:"
tools/scoring_registry.py` is still 0 — the *literal* ask was never built. But
`tools/debug_visualizer/backend/invariant_lint.py` landed 2026-11-03
(T-PHILVIZ-INVARIANT-LINT) and does the same job by a different, arguably stronger mechanism:
runtime cross-field agreement checks on recordings (clock vs `unity_time`, curvature sign pairs,
curvature-vs-steering sign, at-car pair anti-correlation, snapshot arm keys) that directly
target the ten historical sign/frame/unit/clock defects this recommendation was written to
prevent. Recommend treating this standing item as **resolved** rather than continuing to track
the un-built literal version — a human should confirm this judgment, since "equivalent
protection via a different design" is a call this report shouldn't make unilaterally.

**`compute_clock_audit()` TTL — still breached, now 34 days old (started 2026-10-05).** The
promote-or-delete rule gives it 14 days; last week it was 27 days (already past), this week 34.
Still report-only — no reference in `scoring_registry.py`, `invariant_lint.py`, or any test file.
Unlike the frame-lint item, nothing shipped this week that substitutes for it. Flagging the
number again without re-litigating the recommendation (already made twice); if it crosses 6
weeks next report, that's a pattern of its own worth naming separately — a TTL rule that nothing
ever acts on is not a TTL rule.

## TOP 3 PROCESS IMPROVEMENTS

1. **Treat the longitudinal missing-physics chain as one tracked excavation, not three Pareto
   entries.** Pattern: three `design/missing-physics` entries landed in four weeks
   (10-17, 11-04, 11-08), each one unmasked by fixing the previous. Action: when the next
   longitudinal fix lands, check CLAUDE.md's existing chain (brake actuator → inner loop →
   outer speed loop → s_loop arc noise, named `T-LONG-INNER-LOOP-ARC-NOISE`) before logging it
   as a new independent Pareto instance; log a continuation note instead if it's the next link.
   Impact: keeps the Pareto from over-weighting one subsystem's layered discovery as a
   cross-cutting design problem.

2. **Decide the frame-lint recommendation's status explicitly.** Pattern: a 2026-10-16
   recommendation has sat open for 4 reports; this week a different tool
   (`invariant_lint.py`) appears to satisfy its intent. Action: a human confirms whether
   `invariant_lint.py`'s coverage is accepted as closing the recommendation, or whether the
   original `scoring_registry.py` annotation is still wanted for a different reason (e.g.
   static vs runtime checking). Impact: stops a resolved-in-spirit item from silently
   recurring in future reports, or surfaces a real gap if the two aren't actually equivalent.

3. **Add a "convention drift" check for secondary consumers.** Pattern: two of this week's four
   manual-detection entries were a human asking "is X still using the old convention" after a
   producer-side switch (lateral-error frame, scoring thresholds) — PhilViz was 4 switches
   behind before 11-03. Action: when `scoring_registry.py` or a similar single-source-of-truth
   module changes a convention, grep known consumer directories (PhilViz backends, nightly
   analysis scripts) for the literal old constant/field name as part of that same commit,
   following the pattern `T-PHILVIZ-SIGNAL-REGISTRY-GATE` already proposed for one case (ACC
   jerk, 2026-11-04 prevention note). Impact: converts a pattern that twice needed a human to
   ask "how stale is this consumer" into something the commit itself checks.

---
*Generated by the weekly process-health automation, following `.claude/commands/process-health.md`.*
