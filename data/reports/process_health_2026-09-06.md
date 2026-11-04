# Process Health Report — 2026-09-06

**Source:** `data/reports/improvement_log.json`
**Entries analyzed:** 14 (2026-03-22 → 2026-04-17)
**Generated:** 2026-09-06 (weekly Sunday automation)

---

## WHERE ISSUES ORIGINATE

```
═══════════════════════════════════════════════════════════════
Design          ████████████████████████████████  64%  (9)
Implementation  ███████████████                   21%  (3)
Testing         █████                              7%  (1)
Tooling         █████                              7%  (1)
Requirements    ·                                  0%  (0)
═══════════════════════════════════════════════════════════════
```

---

## DESIGN SUB-CATEGORIES (top stage breakdown)

```
═══════════════════════════════════════════════════════════════
Proxy approximation        ████████████████████████  44%  (4)
Signal routing             ██████                    11%  (1)
Missing state machine      ██████                    11%  (1)
Temporal coupling          ██████                    11%  (1)
Missing physics model      ██████                    11%  (1)
State discretization       ██████                    11%  (1)
═══════════════════════════════════════════════════════════════
```

Proxy-approximation entries:
- Lateral accel budget: independent speed/curvature thresholds → unified κ×v²
- Physics-based PP floor: speed table → physics formula
- Time-based entry term: distance threshold → time-domain
- Pre-computed velocity profile: scalar reactive chain → spatial profile

---

## DETECTION EFFICIENCY

```
═══════════════════════════════════════════════════════════════
Avg iterations to root cause:   2.3
Issues caught by tooling:       100%  (14/14)
Issues requiring manual trace:    0%  (0/14)

First-half avg (entries 1–7):   3.1 iterations
Second-half avg (entries 8–14): 1.4 iterations
Trend: IMPROVING
═══════════════════════════════════════════════════════════════
```

Notable detection tools used:
- `analyze_oscillation_root_cause.py` (entries 5, 6)
- `mpc_pipeline_analysis` correlation diagnostic (entry 1)
- PhilViz `/api/recording/.../issues` triage endpoint (entry 14)
- Steering decomposition / jerk trace (entries 3, 4, 11)
- `/iterate` bisect skill (entry 13)

---

## PREVENTION THEMES

```
═══════════════════════════════════════════════════════════════
Theme                        Count  Example prevention
─────────────────────────────────────────────────────────────
Physics-first design           5    "Derive from physics first; use
                                     tables only as empirical override"
                                     (entries 2, 6, 9, 10, 12)

Regression / contract test     4    "Assert correlation(mpc_e_lat,
                                     -lateral_error) > 0.95 on curves"
                                     (entries 1, 4, 5, 7)

Phase-gating / scope guard     2    "FF should only be active in the
                                     driving phase where it adds value"
                                     (entries 3, 11)

Pre-merge E2E gate             1    "Any diff touching tuning keys
                                     requires E2E validation record"
                                     (entry 13)

Input plausibility filter      1    "Audit all GT inputs used in
                                     safety-scoring pipeline"
                                     (entry 14)
═══════════════════════════════════════════════════════════════
```

---

## TOP 3 PROCESS IMPROVEMENTS

```
════════════════════════════════════════════════════════════════

1. Physics-first design checklist (highest ROI)
   Pattern: 4/9 design failures (44%) are proxy-approximation —
            hand-tuned tables/thresholds that approximate a physics
            quantity and break at boundary cases.
   Action:  Before implementing any threshold or lookup table,
            require a one-line answer to: "What physical quantity
            does this approximate? Can we compute it directly?"
            Make this a design-review gate, not a retrospective.
   Impact:  Addresses the single largest failure sub-category.
            Each proxy fix has eliminated 3–17 pts of score
            deduction and removed entire parameter clusters.

2. Formalize the pre-merge E2E gate for tuning changes
   Pattern: The single highest-impact regression (+82.5 pts across
            4 tracks, entry 13) came from a bundled numeric change
            that explicitly deferred E2E validation and slipped
            through with only unit tests.
   Action:  Add a grep-based pre-commit check: any diff touching
            _MPC_WEIGHT_AUTO_DERIVE_PARAMS or av_stack_config.yaml
            numeric keys must include "e2e-validated" in the commit
            body, OR the commit must be tagged draft/no-e2e and
            blocked from the main branch until validated.
   Impact:  Prevents the highest-cost class of regression. The
            detection tool (/iterate bisect) already exists; the
            gap is the prevention gate, not the diagnostic.

3. Contract tests for signal routing (fast automated verification)
   Pattern: 2 of 3 implementation failures were signal-routing
            bugs (regime blend return path, term_time global leak).
            Both were caught only after E2E runs.
   Action:  For every new steering term, add a unit test that
            asserts the term is zero on segments where it should
            not be active (e.g., term_time == 0 on straight
            segments, blend delta <= threshold at both A→B and
            B→A transitions). These tests require no Unity.
   Impact:  Shifts detection from E2E (3+ iterations) to unit
            test (0 extra iterations). The tooling baseline already
            shows 100% tool detection — this extends it earlier.

════════════════════════════════════════════════════════════════
```

---

## Notes

- **Log coverage:** All 14 entries cluster 2026-03-22 → 2026-04-17.
  The last `/log-fix` call was 2026-04-17 (142 days before this report).
  If improvements have been made since then, the log is understating
  the design stage's share and overstating the detection average.
- **No entries in requirements stage** — consistent with a research
  system where requirements are implicit and the stack iterates on
  observed behavior rather than pre-specified contracts.
- **Score impact per entry** ranged from cosmetic (entry 12,
  architecture foundation) to +82.5 pts (entry 13 revert). Pareto
  by deduction-eliminated would further concentrate on design/proxy
  failures as the highest-ROI prevention target.
