# Next milestone — uncertain driver responses in a traffic exit

End goal: the ego signals a lawful intended change, observes how nearby traffic actually moves, adjusts speed to a safe opening and starts the complete exit path at its first qualified opportunity. An unknown or closing response can prevent departure or require the existing reachable recovery. Preserve the existing safety, confirmation, comfort, delivery and scoring contracts. This document is a design plan, not an executable qualification or permission to use the C24 world experiment for exit admission.

## 1. Finish the C24 world checkpoint

All eight matched full-duration world-mechanism arms PASS awake/asleep on runtime 1a400ed (CI 305). All original failed attempts remain retained. This checkpoint supplies development evidence only; new model/characterization/holdout work needs its own source-bound contracts. C24 keeps the ego in its lane and uses an explicitly recorded native signal probe. It grants no new prediction or exit authority. The frozen C23 traffic-exit baseline remains available.

## 2. Define a decision input that cannot reveal the answer

Use current actor identity, road-frame position, velocity and their source/uncertainty history, plus the ego's own actually applied indication. The new native preferred-speed, offset, phase/age and private mode traces are diagnostics for development and audit; do not let them become a mode oracle for planning. Keep the decoder's accepted decision fields explicit, and test that poisoning every excluded field leaves predictions and decisions unchanged.

Document the simulation priors separately: response bounds and the supported constant/settled-startup base-speed domain. Known simulator parameters are model/domain assumptions, not measured human-driver parameters. Current front/side/rear traffic remains ground-truth assistance; this step does not establish real object perception or rear sensing. The legacy fixed-preference model retains its existing explicit simulator assistance in its own domain.

Current observations must bind the same native body epoch, actor registry and actual indicator state. Reject missing/stale/ambiguous identities or unsupported traffic instead of substituting a favorable mode. Preserve camera uncertainty in the ego state and all original current traffic freshness checks.

## 3. Build conditional motion hypotheses

Start with one response-capable actor and the C24 fixed-lane/fixed-trait domain. Simulate open/hold/close alternatives using the native bounded preference law and unchanged IDM/kernel. Give every branch the same frozen current ego owners and actual first command, then evolve each branch's own future observations and controller state. Never share mutated owners between branches.

Represent uncertainty in onset, state and observed motion explicitly. A hypothesis can be eliminated only by already observed history under a qualified error bound, never by future fit. Keep all consistent alternatives when evidence is weak; avoid adding a fixed courtesy wait. The original gap confirmation still applies. More responsive actors, trait switches, unsupported scripts and uncertain lane identity remain unsupported until their state space and errors are qualified.

Unit/harness checks must cover both relative roles, startup, onset, cancellation/return, passing without role reversal, IDM following/emergency braking, and every supported uncertainty endpoint. Compare scalar/native behavior and first-command parity. Measure complete forecast latency before adding authority; preserve the C16 accepted-source/delivery staging and image publication path.

## 4. Qualify errors before new predictive authority

C24 recordings are development data, not an independent holdout for a model refined using them. First run read-only predictions, including unfavorable alternatives, and retain every future error. Keep the existing error policy unless a separate physical derivation and prospective contract justify a new domain; never enlarge bars to fit residuals.

Register new independent whole drives with source/player/configuration/helper hashes, both display regimes and complete family coverage. Bind the audited truth branch prospectively to the world case; score the same branch for every future point of a source trajectory. Never choose a best-fit mode per future point, prune errors or load archived controller pickles.

Include keep, full departure, continuation and recovery coverage. The current native no-lane-change guard is a C24 experiment boundary, not a permanent driving rule. Before controlled departure characterization, design an explicit non-authoritative calibration path with large analytically bounded clearances, legal road permission, existing control/safety owners and recorded experiment identity. It must not grant ordinary/mandatory planner departures through an unqualified new model. This avoids asking a predictor to qualify itself by authorizing its own test. Keep all original physical, camera, uncertainty, scoring, command and cadence gates; complete the source/trajectory contract before making that characterization matrix executable.

## 5. Integrate actual indication and robust admission

Add indication to the existing accepted-command contract. A stale, suppressed or rejected driving command must not create a fresh indication. Record application identity/epoch and actual rendered state; validate cancellation, expiry and road/chart handoff. Indication expresses intention without changing the selected lane or granting lane-change authority.

Replace the temporary experimental road restriction only with a complete source-bound qualification boundary. Both ordinary and mandatory new departures must reject unsupported response traffic. Preserve the existing owner during an active change/abort. Do not rely solely on an exit-specific runtime guard if ordinary MOBIL can also depart.

Use the union of all hypotheses consistent with current observations, plus their qualified residual bounds, for the complete departure/recovery assessment. Preserve existing road legality, full-path timing, body overlap, source freshness and confirmation. If the assessed source/first command is no longer current, it cannot authorize a departure. Keep perception, steering gains, safety limits and scoring bars unchanged.

Targeted integration set: opening, holding and closing response exits; a sufficiently large unknown-response gap; refusal when the worst consistent response blocks the path; post-commit recovery; no-request mainline and response-off parity. Match awake/asleep and disabled controls where the active contract requires them. Independently prove the actual cars stay present, the ego's slowdown creates the named opening and the commit occurs at the first complete qualified opportunity.

## 6. Finish B05, then B06

Remaining B05 capabilities are a genuine own-lane follower hazard, actual multi-step exit preparation, curved preparation and the separately frozen full highway matrix. The current136-cell draft is not executable until the two preparation families are fully bound. Routine nightlies do not cover that complete matrix. Protect existing01:30–05:30jobs and schedule a broad qualification separately only after a candidate is frozen.

B06 on-ramps follow the B05 gate. Capability planning should continue from observed behavior families—follow, yield, gap selection, signaling, departure, recovery, merge and route handoff—with explicit sensing/uncertainty prerequisites. Side/rear object sensing and tracking are a separate dependency before any claim of real traffic perception or physical deployment.
