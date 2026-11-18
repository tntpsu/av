# Process Health Report — 2026-11-15

Source: `data/reports/improvement_log.json` (86 entries, 2026-03-22 → 2026-11-14)
Previous report: `process_health_2026-11-08.md` (48 entries)

38 entries landed since last week — the single largest weekly jump in the log's history (previous
biggest was 12). 33 are dated after 2026-11-08; 5 more now carry a date on-or-before 2026-11-08 than
last week's report counted (53 vs 48), i.e. backfilled same-day or logged just after the report ran.
Nearly all of the growth is one thread: the LMPC loop re-base + lane-change Phases 3–4
(T-LMPC-LOOP-DESIGN-CORRECT-MODEL, T-CAP-MULTILANE-HIGHWAY) landed 11-10 through 11-14.

## WHERE ISSUES ORIGINATE

```
Design           ███████████████████████                             48.8%  (42)
Tooling          █████████                                            18.6%  (16)
Implementation   ████████                                             17.4%  (15)
Requirements     ████                                                  8.1%   (7)
Testing          ███                                                   7.0%   (6)
```

Design's share **rose back up** after two weeks of decline: 55.0% (10-18) → 52.8% (11-01) → 47.9%
(11-08) → 48.8% (this week). Last week's report called the 11-08 dip "one infrastructure-heavy
week, not evidence design defects slowed" and flagged it as too early to call a reversal. This
week settles it: 16 of the 33 new entries are `design` (48.5% of this week's batch alone), driven
almost entirely by the LMPC heading-state / plant-model excavation below. Design is still the
dominant stage, consistently, across 8 months of log history.

## DESIGN SUB-CATEGORIES (42 entries)

```
missing-physics                ██████████████                         28.6%  (12)
signal-routing                 █████████                               19.0%   (8)
proxy-approximation             ███████                                14.3%   (6)
state-discretization             ███                                    7.1%   (3)
frame-rate-dependent-formula       ██                                    4.8%   (2)
(remaining 11 entries: one each — 8 pre-2026-04-10 freetext subs, plus wrong-frame,
 missing-validity-condition, frame-rate-dependent-plant)
```

**`missing-physics` more than doubled this week (5 → 12) — and this is the finding that matters
most.** Last week's report left an explicit open question: are the three missing-physics entries
to date (10-12 actuator-lag, 11-04 brake actuator, 11-08 outer speed loop) "sequential layers of
one [longitudinal] excavation," or would a *fourth* instance surface somewhere unrelated and
confirm a genuine cross-cutting pattern? The report named the exact test: a new instance in the
**same** longitudinal stack (T-LONG-INNER-LOOP-ARC-NOISE, the already-named next link) would not
count; one in an unrelated subsystem would. This week landed 7 new `missing-physics` entries, and
**zero of them are longitudinal** — all 7 are in the lateral/LMPC stack: the plant's steer-to-yaw
wheelbase (11-10, 2.5 m model vs 3.6 m measured), the heading state read from body-minus-slip
instead of course (11-10), the steady-sideslip term scheduled on the wrong curvature (11-12), the
lane-change path sizing ignoring tracking overhead (11-13), the abort path reusing a full change's
length (11-14), and the course-lead damping term (11-13, two entries: filed, then promoted). The
longitudinal thread (T-LONG-INNER-LOOP-ARC-NOISE) did not resurface this week — the *lateral*
stack is where the pattern repeated instead. Per last week's own stated criterion, **this confirms
`missing-physics` as a cross-cutting design pattern, not a single subsystem's layered discovery.**
The common shape across both stacks: a controller or scorer term was built on a measured-but-wrong
proxy (cross-filtered speed, body heading, road-only curvature, a reused manoeuvre length) that
happened to produce a stable or plausible-looking result, and each fix replaced the proxy with an
explicitly derived physical quantity.

## DETECTION EFFICIENCY

```
Avg iterations to root cause: 1.2   (was 1.4 last week)
Tooling-assisted:              94%  (81/86, was 92% / 44/48 last week)
Manual trace:                   6%  (5/86)
Trend: improving (first half 1.47 → second half 1.02, n=43/43)
```

This week alone: avg iterations 1.0 (33 entries), tooling-assisted 97% (32/33). The one manual
entry (11-09) was a human reading per-window tables across 23 recordings to separate a genuinely
growing LMPC oscillation from scorer-window artifacts — not a gap in tooling, a case where the
existing tool (`analyze` §3 per-stretch lines) needed a human to read seven runs side-by-side
before the growth/non-growth call could be made. The headline trend keeps improving, consistent
with every week since late October; detection speed is not the bottleneck this project has.

## PREVENTION THEMES

| Theme | Count (this week) | Example |
|---|---|---|
| Lint as the shipped prevention mechanism | 16 / 33 | `gt_curvature_vs_map`, `map_odometer_vs_gt`, `lmpc_heading_source`, `lane_change_decision_contract`, `regime_handoff_lead`, `lmpc_command_interface` all landed or were extended this week |
| State the physical quantity explicitly instead of a proxy/contaminant | 7 / 33 | "model the steady part from the road and filter only the deviation" (κ-scheduled sideslip); "size every manoeuvre from its own physics... never by reusing another manoeuvre's length" (abort path) |
| Grep every consumer when a shared reference/convention changes | 3–4 / 33 | "grep every κ consumer in the orchestrator"; "grep every consumer of the lane-indexed GT fields" |
| Rank a damping/lead term on the dynamic plant before Unity | 2 / 33 | course-lead ζ ranked on `plant="dynamic"` before either Unity gate |
| A scorer term must name the manoeuvre class it judges | 2 / 33 | LaneCompliance comfort term and the oscillation-growth window both scored a justified abort as if it were steady-state driving |

**"Grep every consumer" — this is last week's own recommendation, already adopted.** Last week's
Top-3 item #3 proposed grepping consumer directories for a convention's old name whenever a
single-source-of-truth module changes it. This week's prevention notes use exactly that language
unprompted, three separate times, before any gate enforces it (`design/signal-routing`,
`design/wrong-frame`, `design/missing-validity-condition` entries, 11-11 through 11-13). That is
the second theme (after "convention-at-source," confirmed sticking in the 11-08 report) to move
from a written recommendation into practice inside the same log.

## STANDING ITEMS — STATUS CHECK

**Frame/sign/convention lint (static `# frame:` annotation) — still literally un-built; now more
clearly superseded.** `grep -c "# frame:" tools/scoring_registry.py` is still 0. Last week's report
recommended treating this as resolved-in-spirit by `invariant_lint.py`'s runtime checks, pending a
human confirmation that hasn't landed yet. This week reinforces that read: 7+ *new* purpose-built
runtime lints shipped (`gt_curvature_vs_map`, `map_odometer_vs_gt`, `lmpc_command_interface`,
`lmpc_heading_lead`, `regime_handoff_lead`, `lane_change_decision_contract`, extensions to
`lmpc_heading_source`) — the project's actual convention-drift mechanism is clearly "add a runtime
lint for this specific agreement," not a static annotation. Recommend closing this item out rather
than asking a 5th time; a human sign-off is still the only thing missing.

**`compute_clock_audit()` TTL — 41 days old (started 2026-10-05), the 4th consecutive week
flagged.** Last week it was 34 days; the promote-or-delete rule gives it 14. Still zero references
outside `drive_summary_core.py` where it's defined — no test, no lint, no `scoring_registry.py`
caller. Last week's report said "if it crosses 6 weeks next report, that's a pattern of its own
worth naming separately." At 41 days (5.9 weeks) it is one week from that mark. This is now the
longest-standing untouched recommendation in the report's own history — flagging it a 4th time
without a 5th repeat next week would itself be worth noting as a process-health finding about this
report's own effectiveness.

## TOP 3 PROCESS IMPROVEMENTS

1. **Treat `missing-physics` as a confirmed cross-cutting pattern and extend the check beyond
   control code.** Pattern: 12 entries total, now spanning two unrelated subsystems
   (longitudinal speed/brake chain, lateral LMPC/lane-change chain) — the cross-subsystem test
   proposed last week came back positive. Two of this week's `requirements/wrong-metric` entries
   (LaneCompliance comfort term, oscillation-growth window) show the same underlying shape one
   layer up: a scorer term built assuming one physical situation (steady driving) silently
   applied to another (an evasive manoeuvre). Action: when writing any new controller OR scorer
   term, name the physical quantity it represents and the regime it assumes BEFORE wiring it in —
   CLAUDE.md's constraint #9 already states this for config params; extend the same discipline
   explicitly to scorer/behavior terms, where it has now caused 2 of 7 `requirements` entries this
   year. Impact: catches the "right formula, wrong regime" class before a scored run exposes it.

2. **Build a lint registry/index.** Pattern: 16 of this week's 33 preventions (48%) point at a
   lint check as the fix, and the log now references 10+ distinctly-named ones
   (`gt_curvature_vs_map`, `map_odometer_vs_gt`, `lmpc_heading_source`, `lmpc_command_interface`,
   `lmpc_heading_lead`, `regime_handoff_lead`, `regime_transition_partner`,
   `lane_change_decision_contract`, `signal_integrity_rate_limit_source`, `field_health`, plus the
   older `snapshot_arm_keys` / `brake_gain_by_speed` / `steer_gain_by_speed`). Several of this
   week's own prevention notes assume this list is discoverable ("grep the lint for rules that
   read the old constant") without saying where to find it. Action: a single markdown table (lint
   name → what cross-field agreement it checks → where it's invoked) checked in next to
   `invariant_lint.py`. Impact: a future contributor can check "is there already a lint for this
   agreement" in seconds instead of writing an 11th overlapping one.

3. **Close or escalate `compute_clock_audit()` this week — it's the oldest open item in the
   report's history.** Pattern: 4 consecutive weekly flags, 41 days against a 14-day TTL, one week
   from the "6 weeks = pattern of its own" threshold this report named for itself last week.
   Action: either wire it into `scoring_registry.py`/a test this week, or delete it — no new
   diagnosis is needed, only the decision. Impact: stops an unenforced TTL rule from becoming
   evidence that this report's own recommendations don't get acted on.

---
*Generated by the weekly process-health automation, following `.claude/commands/process-health.md`.*
