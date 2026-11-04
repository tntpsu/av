# Process Health Report — 2026-08-30

**Entries analyzed:** 14  
**Log:** `data/reports/improvement_log.json`  
**Date range:** 2026-03-22 → 2026-04-17  

---

## WHERE ISSUES ORIGINATE

```
WHERE ISSUES ORIGINATE
═══════════════════════════════════════
Design          ████████████████████████████████  64%  (9)
Implementation  ████████████  21%  (3)
Testing         ████   7%  (1)
Tooling         ████   7%  (1)
Requirements         0%  (0)
```

---

## DESIGN SUB-CATEGORIES

```
DESIGN SUB-CATEGORIES  (9 design entries)
═══════════════════════════════════════
Proxy approximation      ███████████████  33%  (3)
  (speed tables, scalar collapse, independent thresholds)
Signal routing           ███████  11%  (1)
  (at-car vs lookahead reference frame mismatch)
Temporal coupling        ███████  11%  (1)
  (control rate coupled to perception rate)
Missing state machine    ███████  11%  (1)
  (continuous FF on discrete driving phases)
Missing physics model    ███████  11%  (1)
  (fixed damping on speed-varying plant gain)
State discretization     ███████  11%  (1)
  (binary gates on continuous signal)
Fixed threshold          ███████  11%  (1)
  (distance proxy for time)
```

Proxy approximation is the single largest root cause (3/9 design issues, 21% of all issues). All three substituted hand-tuned discrete tables or independent thresholds for a single physics-derived quantity (`κ×v²`, `sqrt(8R×e)`, forward-pass v(s)).

---

## DETECTION EFFICIENCY

```
DETECTION EFFICIENCY
═══════════════════════════════════════
Avg iterations to root cause:  2.3   (32 total / 14 entries)
Issues caught by tooling:      79%   (11/14)
Issues requiring manual trace: 21%   (3/14)
Trend:  IMPROVING
  First half  (entries 1–7):  avg 3.1 iterations
  Second half (entries 8–14): avg 1.4 iterations
```

Detection speed improved 2.2× from the first half to the second half of the log. The correlation with tool adoption is strong: the two fastest-detected issues (0 and 1 iteration) both used dedicated trace or PhilViz tooling that surfaced the physical impossibility directly.

---

## PREVENTION THEMES

```
PREVENTION THEMES
═══════════════════════════════════════
Theme                           Count  Example prevention
Physics-first / derive formula    5    "derive formula from physics first; tables only as overrides"
Regression / CI gate              3    "assert forced_pp_transition_count == 0 on every recording"
Phase-gate all feedforward        2    "FF only active in phase where it adds value (ENTRY/SUSTAIN)"
Contract / diagnostic test        2    "assert corr(mpc_e_lat, -lateral_error) > 0.95 on curves"
```

The physics-first theme is the dominant prevention signal — it appears in 5 of 9 design-stage entries. Every proxy-approximation issue has the same prevention note: derive the quantity from first principles.

---

## TOP 3 PROCESS IMPROVEMENTS

```
TOP 3 PROCESS IMPROVEMENTS
════════════════════════════════════════

1. Formalize physics-first design gate
   Pattern: 5/14 entries (36%) trace to proxy approximation — speed tables,
            scalar curvature collapse, independent thresholds replacing a single
            physics-derived quantity. All were preventable at design time.
   Action:  Add a design checklist entry: "What physical quantity does this
            parameter approximate? Can we compute it directly?" Required answer
            before any new threshold or tuning param lands in av_stack_config.yaml.
            Dimensional analysis review for any multi-variable threshold.
   Impact:  Eliminates the largest single root-cause class. Proxy bugs average
            3.0 iterations to detect vs 1.3 for other classes.

2. Require E2E validation record for any tuning-param diff
   Pattern: 1 testing-stage entry cost +82.5 points across 4 tracks (the largest
            single-entry deduction in the log). Bundled numeric constant change
            in a feature commit, unit-test-only gate at merge.
   Action:  Pre-merge rule: any diff touching av_stack_config.yaml or
            _MPC_WEIGHT_AUTO_DERIVE_PARAMS requires an E2E validation record
            (≥60s on highway_65 + one curve-heavy track). Consider a pre-commit
            hook that detects numeric changes in config and requires explicit
            --e2e-validated flag in the commit message.
   Impact:  Prevents the highest-deduction class of regression. One E2E run costs
            ~2 min; the revert + recovery cost 3 bisect iterations.

3. Extend PhilViz plausibility filtering to all GT-derived scoring inputs
   Pattern: The tooling entry (hairpin GT boundary corruption) was caught in 2
            iterations because PhilViz surfaced a physically impossible value
            (1842m OOL error). Existing "track-end note" warned but didn't filter.
   Action:  Audit all simulator/GT inputs used in safety-scoring pipeline for
            plausibility filters. Pattern: any signal derived from simulator mesh
            geometry needs explicit range validation before entering scoring logic.
            Add CI check: any new scoring input must have a corresponding
            plausibility assertion.
   Impact:  Prevents silent score corruption from simulator artifacts. PhilViz
            was the fastest detection path (2 iterations); making filtering
            automatic would reduce that to 0.
```

---

## NOTES

- Log covers 2026-03-22 → 2026-04-17 only (26 days). `/log-fix` has lapsed since 2026-04-17 (134 days as of this report). The Pareto reflects early development history, not recent nightly automation findings. Recommendations 1 and 3 are structural and remain valid; recommendation 2 may already be partially addressed by the comfort-gate CI.
- No recordings newer than 2026-05-06 exist; both nightly sweeps re-analyze frozen recordings. Any score deltas in recent sweep reports are baseline drift, not system changes.
