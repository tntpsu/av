# B06 · On-ramp merging at current speeds

## End goal

Given a requested ramp connection, enter the mainline through the mapped merge window with the entire body inside the permitted pavement. Establish a supported target gap, match speed, confirm it through the maneuver, then stabilize in the receiving lane. If the gap disappears, retain a supported continuation, a reachable return or a controlled hold on legal pavement. Record an explicit unresolved outcome whenever none is available.

B05 coordinated exits remains first. Finish the current-speed response qualification and the requested exit and recovery evidence before considering physical B06 activation. Keep B12 higher speeds separate. This plan adds no drive, deadline change, lane permission, gain, speed limit or sensor claim.

## What already exists

The [earlier advisory planner](https://github.com/tntpsu/av/pull/6) at `60196100dc3ef20d9a633da1a45139ccf75bedc1` supplies the gap planner, speed profiles, existing lane-change owner, world-input replay and camera uncertainty work. Its branch is separate. Reconcile source and message contracts against the accepted B05 version before integrating anything. The [offline runner](../../tools/onramp_preparation.py) reads that exact Git object into temporary storage. It never checks out a different branch in a driving tree.

The awake-cadence advisory run on December 31 met 12 of 12 scenario expectations with 309 independent gap checks. These are deterministic planning checks, with idealized profile following and simulated traffic. The opening and closing decisions remain subject to the limitations below.

| Scenario | Required observation | December 31 advisory result |
|---|---|---|
| Free gap | Approach, confirm, commit in the window | Committed at 9.70 s |
| Occupied | Wait while alongside | Initially waited, committed at 6.45 s |
| Fast follower | Reject the initial closing gap | Initially waited, committed at 2.55 s |
| Early closure | After commitment, report a reachable abort with nonnegative margin | Follower abort observed |
| Crossing forbidden | No ready state or commit | Held |
| Stopped queue | No ready state or commit | Held |
| Missing rear observations | Remain unavailable, with no commit | External handling required |
| Slower gap | Honor the 8 m/s speed ceiling initially | Committed at 11.05 s |
| Late closure | Detect the point beyond reachable return | External handling required |
| Slower neighbor | Select the gap ahead and independently check relative order | 53.20 m ahead at commit |
| Faster neighbor | Select the gap behind and independently check relative order | 28.43 m behind at commit |
| Short lane | Reject a 32 m window, reach a stop inside the hold limit | Stopped at station 17.78 m, before the 127 m limit |

The measured distances describe these specific fixtures. Do not turn them into fixed merge thresholds. The short-lane fixture stops early. Evaluate progress and any following-traffic impact before treating that trajectory as desirable. The original fast follower and occupied cases check the initial refusal. Subsequent commitment does not by itself prove safe passing.

## Implementation order and exit criteria

1. **Record passive advice.** Feed an immutable B05 snapshot to a separate advisory adapter. Map source and target stations in the same chart, verify the legal crossing interval, and record observation time, camera uncertainty, coverage, simulated assistance, gap identities, candidate speeds and reason for refusal. Keep command output identical with advice on and off. Verify this by replaying the same inputs through both paths. Require recorded replay and the review UI to agree on each decision.
2. **Predict across the complete maneuver.** Track both the source and destination leaders and followers through approach, lane occupancy and recovery. Propagate observation age, process uncertainty, follower acceleration, lead braking and changes of identity through every retained response mode. Evaluate candidate speed profiles through the existing control owners. Require positive, fresh evidence for the chosen gap. A stale rear view or missing lateral support removes permission to start. Include adjacent-lane traffic, an overtaking truck, an accelerating rear car before commitment, unexpected braking, a cut-in and disappearing observations.
3. **Assign recovery ownership.** Before committing, prove a reachable source-lane hold or fallback using the actual remaining ramp, braking capability, rear traffic and existing tracking margins. Before the return point, compare monitored continuation and reachable return. After it, preserve the active owner and check a bounded continuation or emergency strategy. Resolve the two external-handling cases above with executable trajectories. An unavailable planner response or an external-handling flag alone fails this stage.
4. **Build the physical test world and independent grader.** Freeze connected geometry, merge start and end, hold point, source and target vehicle identities, observed crossings, command clock, comfort checks, support records and the expected disposition per case. Grade the swept vehicle body, gore exclusion, receiving-lane stability, impact and near-contact evidence, other-driver braking, return clearance and exit from the acceleration lane. Keep the nominal mapping, camera feedback and safety thresholds intact. Require dual evidence from native vehicle poses and controller logs.
5. **Opt in separately.** After B05, run a no-request control, then an open gap, a yield-behind case and an occupied refusal in isolated Unity development. Stop at the first unsupported safety or timing decision. Resolve the cause, replay its neighbors, and preregister separate unseen worlds and policy combinations for a later qualification. No exit result transfers to merge qualification.

## First development task after the exit milestone

Port the passive observation adapter into an isolated integration branch. Replay the 12 cases above and add pre-commit acceleration and observation dropout. The deliverable is a per-epoch trace with actor identities, gap choice, speed proposal, remaining road, support and explicit recovery owner. Prove command equivalence before asking for any driving authority.
