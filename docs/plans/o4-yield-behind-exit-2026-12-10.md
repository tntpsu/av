# Yield behind traffic to reach a highway exit

Status: targeted design goal reached on candidate2; all12fresh final cells passed in both display regimes. Broader original-road release qualification and exact-final-head CI publication are separate. Base72d7188 on isolated codex/exit-yield-behind; PR7 and all prior evidence remain frozen.

## End goal and honest scope

One continuous drive must show actual traffic blocking the required right-lane merge, an intentional comfortable slowdown, the initially adjacent vehicle moving ahead, speed matching into the gap behind it, the existing lane-change planner accepting the measured gap, and physical exit completion. The same initial world and all actors persist. General density mostly to the left or an initially empty140m slot cannot satisfy this goal.

No model retraining, gain/speed-limit/scoring/source/uncertainty relaxation, actor removal, branch lane change, new rear sensor claim or arbitrary traffic guarantee. Traffic remains explicit root-road simulator assistance. Existing25m-platoon refusal remains a valid negative; its exact recovery has not been established.

## Owners and implementation

- New opt-in yield-behind planner owns a bounded route-speed proposal, never steering, target-lane selection, braking commands or lane-change authorization.
- It may plan during the route approach; waiting until the old preparation window can leave too little road for yielding.
- Use current source-bound native actor observations with stable configured actor order and original physics epochs; native root actor station uncertainty remains explicit. Do not read future scenario speed profiles to plan.
- Candidate gaps use observed traffic and existing IDM safety terms. Forecasts guide a receding speed proposal; only fresh measured gaps plus the existing confirmation, future in-lane/road budget and abort owners can commit a lane change.
- Current-lane front/ rear constraints and existing ACC/estop/curvature owners remain higher priority. Unknown/stale input clears the proposal. Duplicate native epochs do not advance planner state.
- Apply a lowering-only constraint through the existing final longitudinal resolver and shared speed target, retaining existing gains/acceleration/jerk owners. Keep free-flow speed and posted limits independent of the temporary route cap.
- Keep the matching speed through confirmation/change, then release with existing smoothing. Cancellation, missed/aborted exit, no request and unsupported branch state cannot leave a stale route cap.
- Record plan state, selected actor pair, original source epoch, proposed cap, current gaps, rejection/cancellation reason, and actual resolved owner in existing route JSON / target fields.

## Validation sequence

1. Deterministic source/geometry/planning tests: adjacent blockage, a reachable behind-gap, platoon too tight, fast own/target follower, stale/unknown/reversed/duplicate inputs, route deadline, no request, available gap, caps and safety ownership.
2. Closed-loop all-actor following harness, including production lane-change planner and acceleration/jerk bounds. Feature-off/on share the exact scenario; baseline must remain blocked and feature-on must deliberately yield then exit. Forecast alone is not completion evidence.
3. Before native acquisition, register source/model/private-player/asset/helper hashes, cases/outcomes/durations, both display regimes and a three-candidate development bound. Use a separate private player copy plus a verified nonlaunchable exact backup; explicit build skipping and clean native-tree/stamp preflight. Never launch an archived qualified app.
4. First targeted awake off/on yield case plus blocked and available-gap controls, followed by assessment. Then required awake/asleep positives, no-gap/rear-risk safety negatives, mainline/no-request and rollback controls. Native captures strictly sequential; no analysis/tests/encoding/GUI interaction alongside acquisition. Preserve every failure/interruption.
5. Existing whole-drive physical exit / collision / gore / source / clock / camera99% / empirical uncertainty99.7% / every-layer95 / comfort / tracking gates remain required. Additionally prove initial target-lane blockage and same-car passage caused by a recorded route cap, no hard braking forced on any follower, and successful existing-owner commitment behind that actor.
6. Required full Python, isolated timing and golden scoring/comfort checks; native tests only if native source changes. Broader original-road release qualification remains separate for the shared longitudinal writer change.
7. Publish accurate scoped results and uncut footage; update agent docs/master plan; explicit owned commits, preserved improvement-log prefix and exact-final-head CI. Do not merge or enable by default.

## Prospective cases to register before native driving

- yield_behind: same target-lane car initially overlaps the merge space, with an ordinary trailing gap reachable only by changing longitudinal position.
- yield_disabled comparator: identical initial world and profiles; no route speed proposal.
- no_gap: tight platoon or insufficient remaining road; safe mainline continuation.
- rear_risk/source_negative: no maneuver based on unsafe current-lane follower or unknown/stale surround knowledge.
- available_gap: unchanged original available-gap/light exit control.
- no_request: identical yield scene without exit intent; no unsolicited route slowdown.

The exact scenario timings and counts will be registered after the deterministic harness establishes construction and before acquisition. This document does not reclassify earlier12targeted passes as blocked-lane or yield-behind capability.


## Candidate1 findings and candidate2 boundary

Candidate1 preserved all12captures, source pins and952repository-source snapshots. Ten cases passed; both accelerating-follower controls failed their registered abort outcome. Early yielding moved behind the scripted car before it accelerated on commitment, so these drives safely exited and never exercised abort. These are NOT_MET controls, not passes or relabeled exits. The positive on/off comparisons in both display regimes did establish actual blockage, deliberate slowdown, same-actor passage and a physical exit.

Candidate2 narrows gap creation to fixed-lane current IDM traffic with source-bound dynamics matching the existing IDM forecast. Scripted/reverse/custom-dynamics traffic receives no yield proposal and retains existing lane-change/abort ownership. It uses the same12case tracks, timings, outcomes, player, model and gates; all12fresh captures are required again. No native failure is retried unchanged. The original-road release matrix remains separate.


## Final targeted result

Candidate2 passes every registered cell, including both actual post-commit aborts and both on/off blocked-lane comparisons. The same selected actor starts2.2–3.1m behind/alongside and is23.2–23.5m ahead when the existing lane-change owner commits. Ego deliberately slows from8.0to6.0m/s, then matches traffic and physically exits. Minimum native camera availability99.7361%, minimum layer98.9588, empirical3sigma100%, max lateral estimate error0.02043m. All24attempt recordings and source pins are retained; the two candidate1 negatives remain NOT_MET. Candidate1's13changed source files reconstruct byte-exactly from its base plus published patch.

Full Python7333passed/16skip/8xfail, isolated4passed plus one existing timingXPASS; no native source changes/builds. Same129native dependencies and44previous source-level tests;189private-player files and separate backup verified. The continuous86-second split-view demo uses one final-code source at normal speed with speed/maneuver labels. See data/reports/o4_exit_yield_behind_2026_12_10.json and its evidence bundle. Commit/push and exact-final-head CI are recorded separately in the publication receipt. This satisfies the bounded development goal; default enablement, arbitrary traffic and original-road release remain unqualified.


## User-directed policy review before further timing changes

The user asked to step back and keep the rules efficient, effective and safe. The next design work follows [the highway decision-policy review](highway-decision-policy-review-2026-12-10.md). It separates hard safety/input/vehicle limits from preferences and temporary model assumptions, audits duplicate timing budgets, and proposes one speed/path assessment before opportunity-based admission. The existing entry-window delay is a verified coordination issue; an earlier instantaneous gap pass is not proof that the full earlier maneuver would succeed. No runtime threshold, case outcome or acceptance bar changes in this documentation review. The original driving branch and final source13526cb remain preserved.
