# Process Health Report — 2026-11-01

Source: `data/reports/improvement_log.json`, 36 entries, 2026-04-05 → 2026-10-18.
3 new entries since last week's report (33 → 36), all dated 2026-10-18 — the
speed-owner-consolidation / triage-NameError / snapshot-arm commit batch
(`4e8b490`, `5ffee19`, `ee9003e`).

## WHERE ISSUES ORIGINATE

```
Requirements    █████▌                13.9%  (5)
Design          █████████████████████ 52.8%  (19)
Implementation  ██████▌                16.7%  (6)
Testing         ██▎                     5.6%  (2)
Tooling         ████▍                  11.1%  (4)
```

Design's share **dropped** 55.0% → 52.8% — the first decrease since the
2026-09-22 freeze broke. Only 1 of the 3 new entries was `design`; the other
two were `testing` and `tooling`. With n=3 this is too small a sample to call
a reversal, but it breaks five straight weeks of design either holding flat
or rising.

## DESIGN SUB-CATEGORIES (n=19)

Note: `process_sub` is not slug-consistent at the point of writing — some
entries use `design/signal-routing`, older ones spell out the same theme in
prose (`"signal routing — at-car vs lookahead..."`). Normalized by theme below;
this inconsistency is itself the still-open "convention-at-source" finding
from the last two weekly reports.

```
signal-routing         ██████████  26%  (5)
proxy-approximation    ████████    21%  (4)
missing-physics        ████████    21%  (4)
state-discretization   ██████      16%  (3)
missing-state-machine  ██           5%  (1)
temporal-coupling       ██           5%  (1)
fixed-threshold        ██           5%  (1)
```

Signal-routing remains the top design sub-theme (unchanged from last week's
28%→26%, no new instance landed this week). No 4th state-discretization
instance arrived — second week running the wait-and-see call from 10-11 was
correct not to escalate it.

## DETECTION EFFICIENCY

```
Avg iterations to root cause: 1.6
Issues caught by tooling:     97% (35/36)
Issues requiring manual trace: 3% (1/36)
Trend: improving (first half 2.28 → second half 1.00)
```

Tooling-assisted detection keeps climbing (80% at 30 entries → 91% at 33 →
97% now) — all three new entries this week were tool/detector-caught at
`detection_delay_iterations = 0` or `1`. The one manual-labeled entry
(`manual - ran the new owner-drift detector on a real recording`) still
names the tool that surfaced it; it reads as manual only because a *human*
chose to run it, not because no tool was involved.

## PREVENTION THEMES

```
Theme                              Count  Example
Add regression/contract test         9    "Contract test: assert correlation(mpc_e_lat,
                                            -lateral_error) > 0.95 on any curve segment."
Use physics-based design rule        5    "Start from physics model (lateral accel = κ×v²)
                                            when designing regime boundaries."
Add trace/diagnostic tool             4    "a hysteresis/debounce gate must bypass on first
                                            selection (no prior state)"
Review signal routing/architecture    1    "Design review: any time a continuous signal is
                                            gated by a binary threshold, require justification"
Enforce naming/convention at source   1    "one plant in Unity's measured frame driven through
                                            the production VehicleController..."
Other / mechanism-specific            16   (not reducible to a cross-cutting theme)
```

Two new prevention patterns this week, both continuing existing themes rather
than introducing new ones:
- **"One owner per physical quantity, recorded per frame"** (speed-owner
  consolidation) — the same convention-at-source principle as last week's
  curvature-sign findings, applied to speed instead of steering.
- **"When adding a config key that defines an experiment arm, add it to the
  recorder snapshot in the same change"** — a sibling of the convention-at-
  source rule, but for *trace/recording* completeness rather than *value*
  correctness. This is a new, concrete, and narrow enough rule to encode as a
  test today (see recommendation 2).

## CARRIED-FORWARD ITEMS FROM LAST WEEK

**Frame lint — escalating, not re-asking a 5th time.** `grep -n "# frame:"
tools/scoring_registry.py` still returns 0 matches. This recommendation has
now been raised in 4 consecutive weekly reports (10-11, 10-16, 10-18, and
implicitly again this week) plus 2 individual fix prevention-notes, and the
2026-10-18 report explicitly said: *"If it's still unbuilt next week,
escalate directly rather than re-asking a 4th time in this log."* This is
that week. Escalated below as a standing item for the human to actively
accept or reject, not as a numbered recommendation to be silently carried
again.

**`compute_clock_audit()` TTL — past due, still report-only.** Added
2026-10-05, it was flagged on 10-18 as "13 days old, 1 day under the 2-week
TTL." It is now 27 days old. It has gained one consumer since
(`analyze_drive_overall.py:1308` reads `summary["clock_audit"]`), but that is
surfacing in a report, not promotion to a scoring gate or an explicit
decision to delete it. Under the TTL rule this metric is now two weeks
overdue for a promote-or-delete decision.

## TOP 3 PROCESS IMPROVEMENTS

1. **Build the scorer/safety frame lint (escalated, 5th ask).**
   Pattern: 43% of entries 10-16 and a confirmed 2nd-largest theme at 33
   entries were sign/frame/convention mismatches; this week added none only
   because no new signal-routing defect happened to land, not because the
   gap closed.
   Action: a static check over `tools/scoring_registry.py` (and ideally
   `av_stack.py`/`trajectory/inference.py`) requiring every GT-field read to
   carry a `# frame: <at_car|lookahead|...>` annotation, checked by a test
   that fails on any unannotated read.
   Impact: converts a repeatedly-manually-rediscovered defect class into a
   zero-iteration, tool-caught one — consistent with the trend already
   visible in the detection-efficiency numbers above.

2. **Add a recorder-allow-list completeness test for experiment/owner keys.**
   Pattern: this week's `tooling/missing-trace` entry — a budget A/B had no
   recorded arm because the snapshot allow-list wasn't extended when the new
   owner key was added to the governor.
   Action: a test that asserts every config key referenced by a
   `*_owner_mode` / `*_speed_owner` / similarly-tagged dispatch branch in
   `av_stack.py` or `trajectory/inference.py` appears in the recorder
   snapshot's allow-list.
   Impact: catches the next "A/B ran but didn't record which arm" class
   before a batch of runs is wasted — this one was only caught by a scorer
   ARM MISMATCH check that already existed; a static test would catch it at
   commit time instead of after a full run.

3. **Generalize the diagnostic-backend smoke test beyond the one detector that broke.**
   Pattern: `TriageEngine._extract_aggregate_metrics` raised `NameError` on
   every recording with new fields for six months (2026-04-19 → 2026-10-18)
   because the exception was swallowed and no test exercised the backend
   against a current-schema recording. This week's fix added synthetic-
   recording tests for the new owner-drift detector
   (`tests/test_speed_owner_diagnostics.py`, 6 tests) but not for
   `TriageEngine` itself or other diagnostic backends.
   Action: one synthetic-recording smoke test per diagnostic backend module
   (triage, drift detectors, trace tools) that runs full metric extraction
   against the current HDF5 field set; backends must log, not swallow,
   extraction exceptions.
   Impact: the exact prevention note this week's fix already wrote down —
   turning it into committed test coverage closes the gap instead of leaving
   it open for the next six-month silent failure.

2026-11-01 PROCESS_HEALTH stage=design(53%) entries=36 detection_avg=1.6 trend=improving
