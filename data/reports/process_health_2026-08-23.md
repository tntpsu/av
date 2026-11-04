# Process Health Report — 2026-08-23

**Entries analyzed:** 14  
**Date range:** 2026-03-22 → 2026-04-17  
**Note:** No `/log-fix` entries since 2026-04-17 (114+ days). All analysis reflects the frozen history; the signal is stale.

---

## WHERE ISSUES ORIGINATE

```
WHERE ISSUES ORIGINATE
═══════════════════════════════════════════════
Design          ████████████████████  64%  (9)
Implementation  ██████                21%  (3)
Testing         ██                     7%  (1)
Tooling         ██                     7%  (1)
Requirements    ·                      0%  (0)
```

---

## DESIGN SUB-CATEGORIES (top stage breakdown)

```
DESIGN SUB-CATEGORIES
═══════════════════════════════════════════════
Proxy approximation    ███████  33%  (3)
Signal routing         ███      11%  (1)
Missing state machine  ███      11%  (1)
Temporal coupling      ███      11%  (1)
Missing physics model  ███      11%  (1)
State discretization   ███      11%  (1)
Fixed threshold        ███      11%  (1)
```

Proxy approximation entries: lateral accel budget (speed×curvature proxies → κ×v²), PP lookahead floor (speed table → physics formula), velocity profile (scalar curvature → spatial profile). All three replaced multi-parameter heuristics with single physics-derived quantities.

---

## DETECTION EFFICIENCY

```
DETECTION EFFICIENCY
═══════════════════════════════════════════════
Avg iterations to root cause:  2.3
Issues caught by tooling:      93%  (13/14)
Issues requiring manual trace:  7%  ( 1/14)

First-half avg (entries 1–7):  3.1 iterations
Second-half avg (entries 8–14): 1.4 iterations
Trend: IMPROVING
```

The tool ecosystem (analyze_oscillation_root_cause.py, PhilViz triage API, steering decomposition traces, HDF5 inspection) caught 13 of 14 issues. The 1 manual catch (architecture analysis for velocity profile) was detected at 2 iterations — not a clear tooling gap.

Detection latency halved between the two halves: from 3.1 → 1.4 iterations. This is consistent with better diagnostic tools being built and embedded during Stage 1.

---

## PREVENTION THEMES

```
PREVENTION THEMES
═══════════════════════════════════════════════════════════════
Physics-first design rule     7   "Derive from physics (κ×v²); dimensional analysis required for multi-variable thresholds"
Add regression / gate test    3   "Contract test assert corr(mpc_e_lat, -lateral_error) > 0.95 on any curve segment"
Add CI/tooling gate           2   "CI gate: assert forced_pp_transition_count == 0 on every recording"
Design review pattern         2   "Binary gate on continuous signal requires rejection justification"
```

The dominant prevention theme — **physics-first design** — recurs across 7 entries spanning four different sub-categories (proxy approximation, fixed threshold, missing physics model, temporal coupling). This is a single root pattern: parameters were designed as heuristics first rather than asking "what physical quantity is this approximating?"

---

## TOP 3 PROCESS IMPROVEMENTS

```
TOP 3 PROCESS IMPROVEMENTS
════════════════════════════════════════════════════════════════

1. Institutionalize physics-first parameter review
   Pattern: 7/14 fixes (50%) replaced a proxy with a physics formula.
            All 3 proxy-approximation design sub-entries are the same failure mode.
   Action:  Add a lightweight design-review checklist for any new config parameter:
            (a) What physical quantity does this approximate?
            (b) Can we compute it directly (dimensional analysis)?
            (c) Does its value change with speed, curvature, or frequency independently?
            If any check fails, require formula derivation before tuning begins.
   Impact:  Would have prevented lateral accel regime, PP floor, velocity profile
            from needing rewrites (combined +30.9 pts and elimination of 29 heuristic params).

2. Add pre-merge E2E gate for any tuning-key change
   Pattern: The mpc_q_lat regression (testing/missing-coverage) cost 82.5 points
            and 3 E2E cycles to detect. The root cause was zero E2E barrier on
            numeric constant changes bundled into feature commits.
   Action:  Enforce: any commit diff touching av_stack_config.yaml tuning keys OR
            _MPC_WEIGHT_AUTO_DERIVE_PARAMS requires a completed E2E validation record
            (≥60s highway_65 + one curve track) before merge. A pre-commit hook
            grepping for numeric constant changes in config files and checking for
            an `[e2e-validated]` marker in the commit message would close this gap.
   Impact:  Prevents class of "bundled tuning regressions" that are invisible
            in unit tests but catastrophic in E2E (−40.5 pts in a single commit).

3. Expand nightly regression to cover frame-timing and GT-boundary invariants
   Pattern: 2 tooling fixes (bridge frame-drop, GT boundary corruption) were not
            caught until E2E — both had detectable signals in HDF5 fields that
            the nightly sweep ignores.
   Action:  Add to nightly sweep analysis:
            (a) assert frame_interval_ms P95 < 2× expected (catches FPS regression)
            (b) assert forced_pp_transition_count == 0 (catches teleport-guard fires)
            (c) assert |gt_left| < 100 and |gt_right| < 100 (catches mesh-seam corruption)
            These are 3 lines in drive_summary_core.py and would have surfaced
            both bugs within 1 nightly run rather than requiring manual bisection.
   Impact:  Reduces detection latency for infrastructure regressions from
            3 iterations (manual bisect) to 0 (nightly flag).
```

---

## LOG STALENESS WARNING

The improvement log has not been updated since **2026-04-17** (114+ days as of this report). The process-health signal is frozen at Stage 1 state. The Pareto reflects a design-heavy issue profile that may have shifted as Stage 2 work (infrastructure, robustness, speed expansion) introduced different failure modes. Run `/log-fix` after any fix commit to restore signal fidelity.
