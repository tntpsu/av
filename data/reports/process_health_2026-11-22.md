# Process-Health Digest — 2026-11-22

Source: `data/reports/improvement_log.json` — 113 entries (2026-03-22 → 2026-11-21).
27 new entries landed since the last report (2026-11-15, 86 entries) — the second-largest
one-week jump in the log's history (record remains 11-15's 38; prior to that, 11).

## Step 2 — Where issues originate

```
WHERE ISSUES ORIGINATE
════════════════════════════════════════════════════════════
Requirements    ██░░░░░░░░░░░░░░░░░░░░░░░░░░░░    7%  (8)
Design          ██████████████░░░░░░░░░░░░░░░░   45%  (51)
Implementation  █████░░░░░░░░░░░░░░░░░░░░░░░░░   17%  (19)
Testing         ████░░░░░░░░░░░░░░░░░░░░░░░░░░   12%  (13)
Tooling         ██████░░░░░░░░░░░░░░░░░░░░░░░░   19%  (22)
```

Design's share **dropped a third time this cycle** — 55.0% → 52.8% → 47.9% → 48.8% (rebound,
11-15) → **45.1%** (this week). Of this week's 27 new entries, only 8 (30%) were `design`;
`tooling` and `testing` were each 5 (19% apiece) and `implementation` 4 — a week weighted
toward infrastructure/coverage gaps rather than control-logic design defects. One data point;
the 48.8%→45.1% dip echoes the two earlier dips that both later rebounded, so this is a
fluctuation to watch, not yet a reversal of design's dominance.

## Step 3 — Design sub-categories (top stage, n=51)

```
DESIGN SUB-CATEGORIES
════════════════════════════════════════════════════════════
missing-physics            █████████░░░░░░░░░░░░░░░░░░░░░   29%  (15)
signal-routing              █████████░░░░░░░░░░░░░░░░░░░░░   29%  (15)
proxy-approximation         ███████░░░░░░░░░░░░░░░░░░░░░░░   22%  (11)
state-discretization        ███░░░░░░░░░░░░░░░░░░░░░░░░░░░   10%  (5)
frame-rate-dependent         ██░░░░░░░░░░░░░░░░░░░░░░░░░░░░    6%  (3)
wrong-frame                  █░░░░░░░░░░░░░░░░░░░░░░░░░░░░░    2%  (1)
missing-validity-condition   █░░░░░░░░░░░░░░░░░░░░░░░░░░░░░    2%  (1)
```
(Free-text entries from before the 2026-04-05 taxonomy were mapped into the matching bucket
by theme — e.g. "missing state machine — continuous FF on discrete phases" → state-discretization.)

**signal-routing catches up to missing-physics, now tied at 15 each.** Last week missing-physics
led alone at 12/42 (28.6%); this week it grew to 15 (+3) but signal-routing grew faster, +4 to
reach the same 15. Four of this week's eight new design entries were signal-routing, all landing
2026-11-18 → 11-21: the lane-change target carried to every steering writer (not just the camera
path), the launched `--track-yaml` resolved as the map rather than re-derived, grade counted once
at the controller's feed-forward (not twice), and the nightly wrapper owning the test-suite run
rather than the agent. Each is the same shape as the "two writers, one reference" /
"convention-at-source" pattern this log has named three times already
([[feedback_time_multiplexed_writers_one_reference]], [[feedback_config_kill_switch_pattern]]) —
not a new pattern, a continued recurrence of a named one.

## Step 4 — Detection efficiency

```
DETECTION EFFICIENCY
════════════════════════════════════════════════════════════
Avg iterations to root cause: 1.1   (first half 1.38 → second half 0.91)
Issues caught by tooling:     92.9%  (105/113)
Issues requiring manual trace: 7.1%  (8/113)
Trend: improving
```

This week alone (27 entries): avg 0.8 iterations, 78.3% tooling-assisted (lower than the
92.9% cumulative rate) — five of this week's eight manual-detection entries came from
Phase-0 offline checks and a QP-input bisection on the lane-change / LMPC work (11-12, 11-13),
plus a first-run-of-a-new-scenario-class catch and a licence-lapse launch failure. These are
legitimate manual catches (nothing automated watches for them yet), not a tooling regression —
consistent with the prior report's observation that manual entries increasingly cluster around
*process/meta* gaps rather than control-logic defects tools already instrument.

## Step 5 — Prevention themes

```
PREVENTION THEMES
════════════════════════════════════════════════════════════
Theme                              Count   Example
Add lint check                      36     "map_odometer_vs_gt compares the odometer
                                             with the GT station in plan view..."
Add CI gate / assertion             10     "assert forced_pp_transition_count == 0
                                             on every recording"
State size/window/frame explicitly   9     "a hysteresis/debounce gate must bypass
                                             on first selection (no prior state)"
Physics-based design rule            7     "Start from physics model (lateral accel
                                             = κ×v²) when designing regime boundaries"
Add regression test                  4     "Test all regime transition directions
                                             (A→B AND B→A) for steering discontinuity"
Architecture / code review           3     "any time a continuous signal is gated by
                                             a binary threshold, require justification"
```
36/113 (32%) of all prevention notes to date name a specific lint — still the single largest
remedy class, consistent with 2026-11-15's observation that lint-as-prevention had become
dominant. The remaining ~36% of entries carry a one-off prevention note with no repeating
theme (phase-gating specifics, one stability-margin check, one convention-at-source note) —
long tail, not force-fit into the table above.

## Standing items carried from last week

- **`compute_clock_audit()` TTL is now 48 days old (6.9 weeks)** — past the "6 weeks = pattern
  of its own" threshold the 2026-11-15 report flagged as one week away. Still report-only: no
  gate or test reads it (`grep -rn clock_audit tools/ tests/` shows only the compute + two
  report-surfacing call sites, unchanged since 11-08). This has now been flagged in five
  consecutive weekly reports without a promote-or-delete decision — the open question from
  11-01 ("escalate rather than keep re-asking") now applies a second time: continuing to
  re-flag it weekly is itself the thing to reconsider.
- **Frame lint** — closed out 2026-11-08 (superseded by `invariant_lint.py`'s runtime
  cross-field checks); nothing new this week reopens it.

## Watch item (not yet a theme)

- **`tooling/misleading-metric` hit twice in four days** (2026-11-18, 2026-11-21), both on the
  same Oscillation-Growth detector (signed-curvature stationarity fix, then the 10 mm amplitude
  floor). Per [[feedback_excavation_chain_not_independent_recurrence]]'s own test, two defects in
  the same named metric four days apart read as one excavation thread, not two independent
  recurrences of "misleading-metric" as a cross-cutting class — holding it at one data point
  for the cross-cutting question until a third instance lands in an unrelated metric.

## Top 3 process improvements

1. **Re-affirm grep-every-consumer on any reference/path/frame change.**
   Pattern: signal-routing is now tied for the single largest design sub-category (29%, 15/51),
   and contributed half of this week's new design entries — all four from the same family
   (a value computed once, read by multiple writers, one writer missing it).
   Action: when any reference, frame, or path value changes ownership (as in the four 11-18→11-21
   fixes), grep every reader of the old value before closing the fix, and name the full reader
   list in the commit/prevention note the way `target_lane_command_writers: all` did.
   Impact: this is the fastest-growing design sub-category; closing the gap at the review step
   is cheaper than catching the next writer gap after it ships.

2. **Decide `compute_clock_audit()` now — promote to a gate or delete it.**
   Pattern: 48 days report-only, 5 consecutive weekly flags, past the self-named 6-week
   escalation threshold with no consumer added since 11-08.
   Action: either wire it into a scoring gate / lint (it already computes the check; the gap is
   routing, not computation) or explicitly remove it and its call sites.
   Impact: stops a 6th consecutive re-flag of an item whose own threshold for escalation has
   already passed; converts a standing question into a closed decision either way.

3. **Watch, don't yet act on, the Oscillation-Growth detector's second defect.**
   Pattern: two `tooling/misleading-metric` entries on the same detector in four days.
   Action: no new tooling change this week — hold as a single-metric watch item per the
   excavation-chain test, and recheck after the next unrelated `misleading-metric` entry (if
   any) before calling it a cross-cutting class.
   Impact: avoids over-generalizing a fix cadence on one detector into a system-wide tooling
   gap that isn't yet supported by independent evidence.

---
*Generated by the weekly process-health agent. Observational only — no code or config changes
were made as part of this digest.*
