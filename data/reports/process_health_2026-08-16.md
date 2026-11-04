# Process Health Report — 2026-08-16

**Log entries analysed:** 14  
**Date range:** 2026-03-22 → 2026-04-17  
**Note:** `/log-fix` has not been run since 2026-04-17 (122 days). All analysis below reflects the frozen 14-entry log.

---

## WHERE ISSUES ORIGINATE

```
Process Stage Pareto
═══════════════════════════════════════════════════
Design          ████████████████████████████  64%  (9)
Implementation  ████████████                 21%  (3)
Testing         ████                          7%  (1)
Tooling         ████                          7%  (1)
Requirements                                  0%  (0)
```

Design dominates at 64% — nearly 2 out of 3 bugs were baked in at the
architecture or formula level, not introduced during coding.

---

## DESIGN SUB-CATEGORIES

```
Design Sub-Category Breakdown (9 entries)
═══════════════════════════════════════════════════
Proxy approximation        ████████████  33%  (3)
  (speed table, scalar collapse, speed/κ thresholds
   standing in for physics-derived quantities)

Signal routing             ████          11%  (1)
  (at-car vs lookahead reference frame mismatch)

Missing state machine      ████          11%  (1)
  (continuous FF active on discrete driving phases)

Temporal coupling          ████          11%  (1)
  (control rate coupled to perception rate)

Missing physics model      ████          11%  (1)
  (fixed damping on speed-varying plant gain)

State discretization       ████          11%  (1)
  (binary gates on continuous signal)

Fixed distance threshold   ████          11%  (1)
  (distance proxy for time in speed-varying system)
```

"Proxy approximation" is the single largest sub-category: three separate
features used a hand-tuned lookup or scalar reduction where a physics formula
was directly computable.

---

## DETECTION EFFICIENCY

```
DETECTION EFFICIENCY
═══════════════════════════════════════════════════
Avg iterations to root cause:   2.3
Issues caught by tooling:       93%  (13/14 — named diagnostic tool in detection_method)
Issues requiring manual trace:   7%  (1/14)

First-half avg (entries 1–7, Mar–Apr-05):  3.1 iterations
Second-half avg (entries 8–14, Apr-06–17): 1.4 iterations

Trend: IMPROVING  (detection delay halved in the second half of the log)
```

The improvement correlates with the maturation of diagnostic tooling:
`analyze_oscillation_root_cause.py`, steering decomposition traces, and
PhilViz's `/api/recording/.../issues` endpoint each appeared in the second half.

---

## PREVENTION THEMES

```
PREVENTION THEMES
═══════════════════════════════════════════════════
Theme                          Count  Example prevention
─────────────────────────────────────────────────────────
Add CI / regression gate           4   "CI gate: assert forced_pp_transition_count == 0"
                                       "Pre-merge: E2E record required for tuning-key diffs"

Physics-first design rule          3   "Start from physics model (κ×v²); require dimensional
                                        analysis for multi-variable thresholds"
                                       "Derive formula from vehicle dynamics; use tables as
                                        overrides only"

Mandatory phase gating             3   "Phase-gate all FF terms by default"
                                       "Each steering term must have explicit phase gating"

Architecture review gate           3   "Assert control update rate ≥ min Hz in acceptance tests"
                                       "Architecture review vs industry standard before building
                                        reactive chain"

Input validation                   1   "Audit all sensor/GT inputs for plausibility filters
                                        before safety-critical scoring"
```

---

## TOP 3 PROCESS IMPROVEMENTS

```
TOP 3 PROCESS IMPROVEMENTS
════════════════════════════════════════════════════════════
1. Enforce physics-first design rule at PR review
   Pattern: 3/9 design bugs (33%) were proxy approximations where a
            physics formula was directly computable but a lookup table
            or heuristic was used instead. Combined deduction recovered:
            +15.3 pts (lateral accel budget), +0 pts (PP floor, but
            eliminated a 7-param tuning surface), velocity profile
            (architecture foundation).
   Action:  Add a checklist item to the PR template: "If this parameter
            depends on vehicle dynamics, show the dimensional analysis.
            Lookup tables require justification." Flag with label
            `proxy-risk` when reviewer sees a speed/distance threshold
            standing alone.
   Impact:  Would have caught the lateral accel budget proxy (~3 of the
            9 design bugs) at design-review time, before E2E cycles.

2. Gate tuning-file diffs behind a mandatory E2E record
   Pattern: The mpc_q_lat regression (entry 13, +82.5 pts recovered) was
            a 2-line numeric change bundled in a feature commit with the
            comment "validated" — but only unit-test validated. It took
            3 bisect runs to isolate. This is the single highest-impact
            recovered deduction in the log.
   Action:  Pre-commit or CI check: if git diff HEAD touches
            `_MPC_WEIGHT_AUTO_DERIVE_PARAMS` or any numeric constant in
            `config/av_stack_config.yaml`, block merge until a commit
            message contains `e2e-validated: <run-id>`. /log-fix should
            auto-populate this on the next run.
   Impact:  Prevents the class of "bundled numeric change with deferred
            E2E" from reaching main. One occurrence in 14 entries but it
            was the highest-cost bug: 4 tracks regressed, 82.5 pts lost.

3. Resume /log-fix — the log has been frozen for 122 days
   Pattern: All 14 entries are from 2026-03-22 to 2026-04-17. No new
            entries despite continued development (ceeba44, a705033,
            a0a7c9c and others since). The Pareto is thus stale: it
            reflects Stage 1 design-exploration bugs, not Stage 2
            infrastructure/robustness work. The trend metric ("improving")
            may not reflect current detection efficiency.
   Action:  Run /log-fix immediately after the next commit that fixes a
            real defect. Re-establish the habit: one /log-fix entry per
            bug fixed, not one per sprint.
   Impact:  Restores Pareto accuracy. Current 64% design / 21% impl
            split likely shifts toward tooling/infra as Stage 2 work
            surfaces different failure modes (ACC, sweep automation,
            Unity harness bugs).
```

---

*Report generated by weekly process-health agent. Observational only — no code
or config changes proposed. Acting on recommendations is the human's call.*
