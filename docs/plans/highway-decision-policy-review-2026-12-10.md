# Highway decision policy: efficient, effective and safe

Status: review completed at fafa9d6; the [observational diagnostics slice](exit-decision-diagnostics-2026-12-10.md) is now implemented and passes four targeted live cases. Driving rules and numeric limits remain unchanged. The [offline coupled reference assessment](coupled-exit-assessment-2026-12-10.md) is implemented as a further prerequisite. Actual tracking, future uncertainty/recovery and earlier admission remain unqualified. The validated driving branch 13526cb and its prior 24 attempts remain preserved.

## Goal and decision principle

The user's priority is a small, coherent set of justified rules that produces timely, predictable progress. Every hard rule must identify a hazard or current capability limit, its owner, supporting evidence and the condition that releases it. The number of conditions alone is not the measure: two independent hazards need two protections; several policies checking the same condition differently create avoidable hesitation.

Choose a useful, stable maneuver from the feasible choices. Safety, road legality as represented by the supported map, valid observations and vehicle capability define feasibility. Route progress, unnecessary delay, braking imposed on traffic, comfort inside the qualified limits and avoiding needless lane changes guide the choice. A missed exit is an acceptable fallback when the exit cannot be achieved within those limits.

## What the current evidence establishes

In the final awake yield drive, source time starts8seconds before the exported video's first frame:

| Video time | Recorded event | Interpretation |
| --- | --- | --- |
| 8.09s | Yielding starts at station400.23m; original target car alongside; current gap rejected | Actual initial blockage, not decorative traffic |
| About18.5s | The yield proposal's current-gap check passes | One current-state test; not full maneuver authorization |
| About23.1s | Proposal settles into matching the selected gap's speed | Longitudinal preparation continues |
| 29.80s | Route changes from approach to prepare_exit at542.51m | The fixed entry window had withheld lane-change permission |
| 30.87s | Existing one-second confirmation finishes; commitment at550.78m | Same selected car is23.22m ahead |

The entry window is157.77m before the700m decision station. This is evidence of a coordination restriction, not proof that a safe complete maneuver could start as soon as the instantaneous gap test first passes. Earlier timing needs a coupled speed/path prediction and a fresh closed-loop drive; a replay of the recorded later trajectory cannot establish that outcome.

Candidate1's two scripted-follower controls completed safe exits without exercising their registered post-commit abort. They remain NOT_MET for that contract. The current IDM-only proposal boundary also reflects the forecast model's limited assumptions. Safe avoidance, hazard-test coverage and model support are different questions; a preferred test sequence must not become a permanent driving rule.

## Rule audit

Keep current numeric limits during the first implementation slice. These dispositions are a review, not authorization to delete guards without replacement evidence.

| Existing rule and owner | Role | Disposition and reason |
| --- | --- | --- |
| Complete fresh front/side/rear observations, camera/map pose and covariance; ExitRouteRuntime and ExitYieldRuntime | Input validity and capability | Keep. Unknown traffic cannot become an empty gap. Consolidate repeated parsing behind one checked observation contract; recheck freshness at execution. |
| Current leader/follower braking tests; mobil_terms and ACC | Traffic feasibility | Keep. Current and target-lane actors both matter. A forecast used for gap search does not replace the fresh commitment check. |
| Road boundary permissions, gore and enough remaining road; topology, route and path owners | Road and physical feasibility | Keep. Compute the actual candidate's remaining requirements on one timeline. |
| Lateral acceleration, tracking reserve, control regime and measured uncertainty; path/controller/observer owners | Vehicle and estimator capability | Keep distinct protections with an explicit shared budget. Tracking error, estimation error and delivery uncertainty are different terms, not automatic duplicates. |
| Approach versus prepare_exit entry window; PassiveRouteIntent and prepare_lane | Navigation policy | Replace the lower-bound entry veto with opportunity-based admission. Route intent can be active early; urgency and traffic disruption should influence selection. Keep the last safe completion boundary. Increasing the window constant alone is another local patch. |
| Gap center and preference for a behind-gap; ExitYieldPlanner | Strategy and target preference | Treat center as a preference within a feasible region. Current lowering-only authority is a capability boundary; a future general planner can compare maintaining speed, yielding and bounded acceleration using the same safety owners. |
| One-second confirmation and five-second post-change dwell; LaneChangePlanner | Stability and anti-weaving | Retain initially, measure their contribution and evaluate together. They serve different purposes. Do not add another waiting timer on top. |
| Five-second dwell charged to every route lane move, including the last; _preparation | Conservative time accounting | Audit. The operational dwell prevents another change after completion; any separate settling reserve before the gore needs its own physical justification. Simply subtracting it also moves today's entry window later, so this must change with admission semantics. |
| Half-free-flow minimum speed plus maneuver-time prediction; LaneChangePlanner and ExitYieldPlanner | Current model/controller validity | Review for overlap, not blind removal. The speed floor originally protected the IDM/MOBIL launch model; the route's mandatory lane change bypasses the discretionary incentive test but still inherits this floor. Lower-speed capability needs a valid model and controller, not a smaller arbitrary number. |
| IDM-only, fixed lane and matching actor-dynamics restriction; ExitYieldRuntime | Temporary supported-model domain | Keep until the forecast's assumptions are replaced and qualified. It is not a universal traffic law or a real-world sensor property. Expand through observed-motion uncertainty and robust predictions; do not read future scenario profiles. |
| Fixed abort progress ceiling plus derived reachable return; LaneChangePlanner | Recovery envelope and legacy backstop | Audit overlap with complete safe recovery/continuation evaluation. A percentage alone is not a physical point of no return, while lateral reachability alone does not establish all traffic safety. Preserve the current validated behavior until a replacement covers both. |
| Latched exit abort/miss; ExitRouteRuntime | Scope and prevention of late retries | Keep the real deadline. Review whether a fully recovered early abort can support a new opportunity while enough road remains; do not turn this into repeated weaving or change the existing abort case's outcome retrospectively. |

Code owners: [route preparation](../../behavior/route_intent.py), [lane-change admission and abort](../../behavior/lane_change.py), [yield proposal](../../behavior/exit_yield.py), [source/model adapter](../../av_stack/exit_yield.py), [route execution](../../av_stack/exit_route.py), and [longitudinal resolution](../../av_stack/orchestrator.py).

## Coherent decision flow

1. Build one current observation with explicit epochs, identities, source availability, covariance and supported model assumptions.
2. Keep navigation intent active once requested. Describe useful candidate gaps/paths and candidate speed profiles using existing production owners.
3. Evaluate the same longitudinal profile and lateral path together: body clearance throughout overlap, front/rear effects, road boundary/deadline, control envelope and qualified recovery. The maneuver-time check must account for the speed cap we actually plan to execute; its current IDM-following prediction is not the yield cap's future speed profile.
4. Rank feasible choices for route progress and traffic flow, then smoothness and decision stability. Avoid creating a large set of unrelated weights or new hard vetoes. Continue in lane when it is the better feasible choice; accept a missed exit when necessary.
5. Start the existing confirmation when the selected complete candidate is ready. A later navigation label must not restart an already justified wait. Execution remains with the existing path/control owners, with fresh re-evaluation and abort/recovery protection.

Reuse existing trajectory generation, source contracts and longitudinal/lateral writers. This is not a proposal for a second steering controller, a new command writer or an immediate rewrite of the complete stack. Share assessment concepts with the separate on-ramp planning foundations as they mature; avoid separate definitions of the same gap or road budget.

## Implementation sequence

**First: explain decisions without changing commands.** Record evaluated blockers, unevaluated checks, selected candidate, planned speed profile, actual admission state, route urgency and contribution from confirmation/dwell. Use the existing route/decision record. A generic not_permitted result must distinguish the mapped boundary from a navigation entry-window policy. Do not mark an unevaluated check as passing or let diagnostics advance timers.

**Second: couple readiness and route intent.** Remove the entry-window veto only after a complete candidate uses consistent speed/path/time assumptions. Reuse existing gaps, controllers and numeric bars. Keep observation/domain rejection, deadline, control limits, current gap checks and confirmation intact for this first behavioral experiment.

**Third: simplify only where evidence supports it.** Review dwell accounting, minimum speed, gap midpoint, abort ceiling and early-abort latches one at a time, including their interactions. Give each retained restriction an explicit role; replace proven proxies with physical feasibility, and keep unsupported capabilities explicit. Do not remove all conservative guards at once.

**Fourth: broaden traffic prediction and capability.** Carry observed traffic motion and future uncertainty into the shared assessment, qualify lower-speed and additional traffic behaviors, and expand exit/on-ramp support. The present constant-speed search is advice, not a guarantee about future actors.

## Validation and end condition

The next implementation's end condition is a timely, stable, explainable choice among feasible maneuvers, with no wait caused only by a mismatched navigation phase. Earlier is useful when it improves the route/traffic outcome; the objective is not always to change lanes at the first passing gap sample.

Measure lost opportunities and admission delay from the first **complete, continuously feasible selected candidate**, after required confirmation, to the command. Report necessary speed matching, traffic changes, unavailable sources and better competing choices separately. An instantaneous gap pass is not that time origin. Also compare route completion, unnecessary deceleration, braking imposed on other traffic, repeated lane changes and existing comfort/score outcomes.

Use focused unit/replay/harness checks first, then selected fresh native cases: an opportunity before the old window, a current gap that becomes unsafe under the proposed acceleration, a genuinely blocked lane, a faster rear vehicle, an actual post-commit threat, a late unsafe-to-complete request, a multi-lane preparation and unaffected/no-request controls. Register exact cases and durations before capture; preserve relevant awake/asleep arms. A new lower-speed or recovery capability needs its own positive and negative evidence.

Separate safe avoidance from a deliberately exercised abort threat. Preserve the original candidate1 NOT_MET results and fixed case contracts; register an independent threat that still occurs after commitment. Test construction should not force an otherwise unnecessary maneuver or veto a beneficial avoidance strategy merely to reproduce a plot.

All existing source, collision, road, uncertainty, freshness, comfort, tracking and score bars stay in force. Required code checks still apply. Freeze the stable implementation and run full release qualification separately under the user's overnight preference. This review changes documentation only, so it needs source/link/value checks and no native driving rerun.

## References and limits of evidence

Project baseline: [targeted yield result](../../data/reports/o4_exit_yield_behind_2026_12_10.json), its retained candidate1 reports, [implementation plan](o4-yield-behind-exit-2026-12-10.md), and [validation policy](../agent/testing.md). Tested code13526cb; exact-head [CI run258](https://github.com/tntpsu/av/actions/runs/48600164477) passed. Broader original-road release qualification remains pending.

The original [MOBIL paper by Kesting, Treiber and Helbing](https://www.mtreiber.de/publications/MOBIL_TRB.pdf) separates safety from incentive and includes effects on neighboring traffic. That supports the distinction used in this review; its model assumptions do not qualify our implementation. The proposed architecture and dispositions above are engineering judgments from the code/evidence audit, not experimentally proven improvements yet.
