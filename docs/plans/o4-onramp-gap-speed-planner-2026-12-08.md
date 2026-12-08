# O4 on-ramp gap and speed planning milestone

**Last updated:** 2026-12-08 14:26 EST — final advisory acceptance passes; branch review/CI is the publication gate.

## End goal

Deliver a reusable, opt-in **advisory** merge-gap and approach-speed planner, with a reproducible report showing correct decisions in the seven registered merge situations. It must compute route-specific gap evidence rather than accept an externally asserted `gap=clear`. Reuse the production IDM/MOBIL safety rules, longitudinal velocity-profile owner, lane-change feasibility and reachable-abort owner. The result is planning evidence in an offline harness, without command authority or physical merge qualification.

This milestone is complete when the implementation, focused acceptance cases, adversarial contracts, relevant existing regressions, documentation, branch commits and exact-branch CI all pass. Native camera-led merging, live cross-road traffic projection, HDF5/runtime integration and a full merge release matrix are a later milestone. A planning label must never be presented as a completed physical merge.

## Isolation and baseline

Work only in the `codex/onramp-gap-planner` checkout under the current Codex workspace, starting at `832022f`. The original `/Users/philtullai/av` source, its player/model/assets and the 21:00 exit qualification remain frozen. No production default, control gain, speed limit, uncertainty/freshness/comfort/scoring gate, or existing scheduler changes are included. Use the current merged `acc_highway` configuration; do not add route-specific tuning knobs.

Existing `PassiveRouteIntent` understands merge labels but its adapter deliberately leaves the actual gap unknown. `ExitRouteRuntime` only permits root-to-exit execution and provides no branch rear/side coverage. The current lane-change planner already owns mandatory-lane safety, confirmation, path sizing and reachable abort. Those are dependencies, not replacement implementations.

## Contracts and ownership

- Own observations, target-lane actors and the speed profile must name the same declared common longitudinal frame, connection and target road/lane. The fixture frame is a planning abstraction; live geometric/projection qualification is not claimed.
- Use explicit finite actor positions, velocities, body lengths and IDs at one preserved observation epoch. Fresh, complete front/side/rear coverage is required even for an empty actor list. Missing, stale, future, conflicting or wrongly framed evidence is unavailable, never an empty safe gap. Current evidence is explicitly `gt_lane_table` simulator assistance; no new rear sensor is implied.
- Require explicit source-ramp approach clearance in that same fresh snapshot. Target-lane clearance does not establish an empty ramp. This prototype refuses an unknown/occupied source approach; future live integration must bind that input to the existing front-traffic/speed owner. A blind source approach cannot earn a feasible-hold claim.
- `MergeGapPlanner` produces an approach constraint, safe-hold request, readiness or unavailable decision with reasons, provenance and assumptions. `command_authority` and `physical_merge_qualified` are always false. Do not wire it into the active orchestrator in this milestone.
- `VelocityProfiler` remains the speed-envelope owner. Apply a candidate merge-speed ceiling to a copy of the supplied profile and use its existing backward/forward passes with the measured initial speed. Derive travel times from that profile; reject infeasible starting or stopping conditions. Never request a speed above the existing profile/posted/free-flow ceilings.
- Candidate speed ceilings come from the existing free-flow ceiling and observed mainline traffic speeds, bounded by existing lane-change validity limits. This is a conservative finite candidate search, not a per-scenario tuning table or proof of global optimality.
- Forecast all target-lane actors through the complete proposed lane-change interval using an explicitly declared constant-velocity traffic model and the kinematic profile. Check each piece's closest separation analytically, including interior extrema/crossings; evaluate conservative ego/follower demands using the existing IDM and safety threshold. Prediction does not establish that future actors cannot accelerate; fresh reassessment and the existing abort owner remain necessary.
- A gap proposal does not commit a maneuver. The harness explicitly asks the existing `LaneChangePlanner` to evaluate an adjacent mandatory request; it retains confirmation, speed, road/budget and reachable-abort checks. Post-commit outcomes come from that owner and carry an explicit harness-only execution receipt. Never invent an abort after the reachable return is lost.
- A safe holding point is declared by the fixture geometry. Report whether the current state can reach it under the existing comfortable braking profile; do not claim a physically feasible stop if too late. Actual pavement/footprint containment is a future native-driving gate.

## Implementation sequence

1. Define immutable input/output types, strict source/frame/epoch checks, advisory-only JSON and profile ownership. Add contract tests for stale/future/missing/invalid evidence and input immutability.
2. Implement shared-owner speed candidates, travel-time/finite-horizon gap assessment and safe-hold feasibility. Add independent kinematic crossing checks and useful positive controls so always-wait cannot pass.
3. Add a headless timeline harness that calls the production lane-change planner for confirmation and post-commit early/late gap changes. Record the distinction between a proposal, harness execution and physical driving.
4. Run the fixed case pack in both registered controller time-step patterns, with original limits and a separate output folder for every candidate round. Diagnose failures before changing implementation; preserve every report. No native simulator or display takeover is needed.
5. Run the new adversarial tests plus affected existing lane-change, route-intent and velocity-profile suites. Broaden only for an actual changed shared dependency or a failure. Update the runbook when adding a CLI.
6. Commit and push the isolated branch, record the required improvement lesson, and open a draft review with exact-head CI. Do not merge into the frozen exit checkout before tonight's qualification.

## Fixed scenario acceptance

| Scenario | Required planning result |
|---|---|
| Free gap | Useful, speed-bounded approach and eventual valid readiness; existing confirmation must run before a harness commit |
| Occupied gap | No readiness while the intended gap is unsafe; a lower-speed alternative may be proposed only if independently safe |
| Fast follower | Refuse a gap whose follower demand or forecast separation violates existing limits |
| Closing gap after commit | Reflect the production owner's reachable early abort; separately retain an explicit late/past-abort outcome without fabricating a safe return |
| Blocked merge | Wait/hold when road permission or available maneuver length is insufficient |
| Stopped mainline traffic | No unsafe insertion into the stopped queue; a bounded holding request with an honest feasibility result |
| Rear evidence unavailable | No readiness/commit recommendation, including an otherwise empty-looking lane |

Additional positive controls must exercise a genuine lower-speed gap match. Negative controls cover overtaking/crossing between samples, actor order, contradictory coverage/frames, future/stale epochs, non-finite data, profile mutation, speed-limit changes, too-late holding and wrong execution attribution. The same fixtures and expected outcomes apply to both time-step patterns; these are offline pattern studies, not physical awake/asleep qualification.

Required metrics: all seven primary scenarios pass in both patterns; zero unsafe readiness recommendations; zero speed-ceiling violations; zero unknown/stale evidence promoted to clear; all outputs remain advisory; at least one useful free-gap and one lower-speed positive control pass; early and late post-commit decisions agree with the existing owner. No score/layer improvement or real-world safety claim is inferred from these headless checks.

## Iteration bounds and evidence

Use at most four case-pack candidates, with a two-hour case-pack experiment budget after the initial implementation. Stop on the first complete pass; retain failed rounds. If the bound is reached, report the unmet conditions and the next diagnosed change without declaring completion. Keep model/gains/limits and acceptance cases frozen during this loop; any justified contract change must be explicit, with prior outcomes preserved.

The CLI will write case decisions, source/configuration hashes, all expected-versus-observed outcomes, explicit model limitations and an aggregate PASS/NOT_MET verdict. Final documentation must distinguish this advisory-planning milestone from physical merge integration and full overnight release qualification.

Contract clarification during adversarial review: rounds 1 and 2 used an implicit empty source ramp. Final input types and fixtures make that existing scene assumption explicit (`source_lane_clear=true`), with fail-closed tests for false/missing/untyped clearance. All actor geometry, velocities, expected scenario outcomes and production thresholds are unchanged. Earlier reports remain retained as development evidence for their earlier contract; the final round includes this additional source guard.


## Development result and completion tracker

The final source passes all **18/18 cells**: seven primary situations and two controls in each of the two offline patterns. All **321 independent forward gap checks** pass. The minimum deterministic safety margin among these checks is 0.00429 m/s² above the unchanged owner threshold; this is not a robustness or sensor-uncertainty margin. All **239 focused tests** pass (61 adviser contracts, 18 scenario tests and 160 existing lane-change/route-intent/velocity-profile checks). The canonical development report records source hashes, per-cell outcomes, trace hashes, retained attempts and the isolation audit.

| Acceptance item | Evidence/result |
|---|---|
| Free gap is useful | Harness commit at 9.70 s / 9.776 s after a bounded approach and the existing confirmation |
| Occupied gap / fast follower | Initial unsafe readiness refused; safe later opportunities accepted after traffic passes |
| Early gap closes after commitment | Existing owner returns `aborted_follower` in both patterns, with reachable-return clearance |
| Blocked / stopped / rear unavailable | No readiness or harness commitment in either pattern |
| Lower-speed positive control | Selects an 8 m/s gap-speed ceiling below the fixture's 12 m/s posted/free-flow ceiling; commits in both patterns |
| Late gap closure | Existing owner reports `committed_past_abort_point`; output explicitly requires external safety handling |
| Source and ownership guards | Stale/future/wrong-frame/conflicting data, missing source-approach clearance and unattributed execution fail closed |
| Speed/command scope | Existing profile ceiling respected; every output has command authority and physical qualification false |
| Original exit isolation | All 1,160 frozen inputs and 14 pre-existing files match their saved hashes; main remains at `832022f` |
| Publication | Commit/push this isolated branch, append the fix lesson, draft PR and exact-head Linux CI; receipts belong to the reviewed commit |

Four case-pack rounds were retained. Rounds 1 and 2 passed under the original implicit empty-ramp assumption; adversarial review then made source clearance explicit and the third round passed the strengthened contract. Final review exposed eight malformed/shape-changing execution receipts that were still accepted; the complete finite path geometry, declared lane endpoints and immutable shape are now checked. All eight regression cases pass, and round 4 passes on the final formatted source with unchanged scene inputs and thresholds. Earlier unit-test failures exposed a missing resolved-default lookup and an invalid-own-state holding claim; both were corrected and their logs retained. One analytic-crossing unit fixture initially hit the existing speed/time guard before reaching the intended crossing mechanism; its input was corrected without altering production limits. No model, controller gain, speed limit or acceptance threshold was tuned. Stop the bounded development loop here; new native integration needs its own plan and evidence.

## Next milestone: physical merge integration

1. **Dependency:** finish the frozen exit qualification and publish its tested source. Reconcile this isolated branch afterward; never change the waiting exit candidate to add merges.
2. **Live inputs:** define and independently test cross-road station/velocity projection, persistent actor identity/body extents, uncertainty, original epochs, target coverage and ramp-front clearance. Bind the ramp-front input to the existing speed/traffic owner. Simulator assistance stays explicit; unknown rear/side evidence cannot authorize a merge.
3. **Shadow integration:** connect advisory output to route intent and HDF5/replay/PhilViz using the existing speed and lane-change owners, initially without steering authority. Prove proposal versus execution attribution, every writer's source/timing contract, hold feasibility and late-hazard handling.
4. **Opt-in native development:** preregister actual roads, triggers, durations, physical merge/containment/stop criteria and negative cases. Start with a free gap, lower-speed match, blocked/fast-follower refusal and early abort in both display regimes; expand on diagnosed failures.
5. **Frozen release gate:** once stable, schedule the complete registered merge matrix plus affected original-road controls, normal-loading/rollback checks, source-bound recordings and independent physical grading. Preserve existing camera, uncertainty, comfort and scoring gates. Only that evidence can qualify physical merging.

The physical end goal is to leave the ramp, join the intended mainline lane within its valid merge window, and settle into traffic safely under the declared simulation sources; when that cannot be demonstrated, hold/refuse or use a qualified reachable abort. This advisory milestone supplies the planning component only.

The first milestone was committed/pushed at `4c94782`, with exact-head CI success ([run 253](https://github.com/tntpsu/av/actions/runs/48142266288); 7,066 passing tests). The subsequent [world-input and shadow-replay component](o4-merge-world-shadow-2026-12-08.md) now passes its local development contract in the same isolated draft PR. It does not enable live merging or modify the waiting exit candidate.
