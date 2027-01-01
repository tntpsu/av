# Tracking through sensor interruptions

> **Vehicle scale correction, January 1.** This study used detached traffic meshes that measured about 1.15 × 1.00 m. Interpret its vehicle results only at that scale. See the [full-size comparison](surround-recovery-2027-01-01.md) for revised pass and outage measurements.

**January 1, 2027 · Offline experiment on two highways**

The new [identity observer](../../perception/visual_continuity.py) keeps a history label while a camera continues to see a car. That substantially reduced interruptions when radar missed a return. A missing side view during the pass remains the main obstacle. No change reached the planner, recorded driving stack or frozen B05 candidate.

## What changed

The [first study](rear-camera-fusion-2027-01-01.md) could report a common ID only with a fresh fused estimate. A clipped side view, a missed radar return or a wait for confirmation could exhaust the short interval in which both sensors saw the car. In 40 of 48 original missed camera-fault transitions the relevant side images were unavailable during the overlap.

The observer consumes the existing 10 Hz decisions in order. Its output contains a history label, an image link, an optional current radar ID and the evidence type. It emits no position, velocity, clearance or command. The original tracker still expires radar tracks at 500 ms, holds camera tracks at most 300 ms, and rejects images aged 100 ms or more.

* A fresh fused match anchors a label. For identity alone, a unique first radar return or a consistent partial flank image can also support the following complete match. A crop must contain the projected center on the clipped side. A cropped box never updates the bearing filter.
* One missed radar scan may pause a pending pair if a fresh, unambiguous image still agrees with its projection. The pause cannot confirm a link or refresh the previous measurement. A full match requires a new observed radar return and a fresh confirmed camera observation.
* During radar loss, a continuing unambiguous visual track can carry its label with the radar field empty. Missing or ambiguous images, a skipped decision or a different local ID break the visual chain. The original radar state expires. A later independently confirmed track may share the visual history while retaining its own new radar ID.
* The first pilot mistakenly required successive selected exposures to be within 100 ms. A 24 Hz front stream sampled at 10 Hz can exceed that interval while delivering fresh images throughout. The revised check requires increasing exposure times and a fresh image at every decision. The original age bound still applies.

## Paired results

The [review harness](../../tools/benchmarks/continuity_study.py) replays the same saved detector boxes, camera schedule and anonymous radar packets on the exit and three-lane maps. It verifies the original code, inputs, packet hashes and outcome counts. All 32 primary position-filter output files reproduced byte for byte. No holdout or qualification recording entered this study.

Each row compares the earlier fused reports with the new identity observer. A handoff requires a single verified identity across the rear and flank views, with an observed radar match in both views. A camera-only report cannot earn handoff credit. An interruption is a resumed report after at least one missing 10 Hz decision, across all visible actors. Observer interruptions include visual-only history. The comparison measures continuity of labels, not extra position measurements.

| Radar draws | Conditions | Handoffs | Interruptions | ID changes |
|---|---|---:|---:|---:|
| Ideal | Normal cameras | 10 → 10 of 10 | 12 → 12 | 2 → 2 |
| Original | Noisy radar | 82 → 89 of 100 | 1,359 → 208 | 19 → 20 |
| Original | Plus camera faults | 52 → 53 of 100 | 1,347 → 567 | 19 → 20 |
| Original | Plus 1 s radar outage | 0 → 7 of 100 | 1,333 → 552 | 237 → 74 |
| New | Noisy radar | 87 → 93 of 100 | 1,290 → 194 | 22 → 20 |
| New | Plus camera faults | 53 → 54 of 100 | 1,291 → 554 | 22 → 20 |
| New | Plus 1 s radar outage | 0 → 7 of 100 | 1,298 → 539 | 239 → 66 |

The original and new groups each repeat the same ten passing encounters with ten radar draws. Only radar randomness changed in the second group. These results do not establish performance on unseen roads or traffic layouts. The additional original-group ID change came from detecting a car in front 5.6 s after its last left-side report. The observer assigned a new label after the long gap.

With camera faults and a one-second radar outage, seven histories in each group retained a common label through a radar restart. **Zero of 100 kept the same physical radar track ID** in each group. Most passes still lacked sufficient overlap. The baseline position filter produced exactly the same results as before.

Across both roads, 124,041 accepted reports matched their reference actors, including 13,527 visual-only reports. No observed label moved to a different actor. The empty-road controls produced no reports. The grader uses one-to-one matches at 0.5 image overlap and within 2 m for radar positions. Visual-only reports have no independent range evidence. Cases with no match remain outside accepted-report counts.

## Evidence and next work

The original negative pilots remain local. The review output inventory hashes are `77a6206548a6892245a5c85b8cc96e351bffaa117901ee08ec7ee9f72e10c718` for the exit road and `8e453fba6b181857997e6ca817ad55f5441866ecd478ffdf72e5ffff0e609a5e` for the three-lane highway. The [runbook](../SCRIPT_RUNBOOK.md#paired-rear-cameras-and-offline-radar-fusion) describes reproduction.

Next, vary when each camera fails relative to the pass. Measure visibility overlap and recovery latency with different vehicles, lateral motion and turns. Keep simultaneous loss, visually identical adjacent cars, swaps and occlusion as explicit negatives. A new label is appropriate when identity cannot be established.
