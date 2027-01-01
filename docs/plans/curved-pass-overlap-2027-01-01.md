# Camera and radar coverage during curved overtakes

**January 1, 2027 · Offline design comparison on both highways**

On ten fresh radar noise patterns, the [previous three-car observer](three-car-order-2027-01-01.md) verified **88 of 140** changes in which car was ahead. Image processing and side-view matching raised that to **93** with identical radar packets. An experimental wider radar field raised it to **123**. Most of the gain depends on the simulated sensor geometry. The wider calibration remains opt-in and has no driving authority.

## Where coverage failed

On the hardest bend, a third vehicle pulls out from behind a pair and passes both. First the rear detector merged two small cars in one box. Later the pair passed out of rear radar coverage before the third car established its new position ahead. Cameras still saw the cars. Without two simultaneous measured positions the tracker could not verify their order. The original setup missed all 40 changes on this bend even though the positions became clear later in some runs.

Three approaches use identical camera footage, the same frozen RGB model and the original order grader.

* **Previous** uses the previous blocker observer with its early veto for merged boxes.
* **Software** rechecks small, wide rear detections at a second scale. The original and reflected crop must agree on two regions and the outside edges. Nearby cars on the flank can also corroborate an existing identity through two successive, unique matches between the image and the projected sedan footprint. Both decisions need measured radar and fresh image support. A clipped image supplies no bearing update. This step cannot seed another identity. The recheck changed 13 rear frames on the three-car layouts.
* **Wider radar** adds short-range coverage to the software version. The same three simulated mounts keep every original return. The front gains coverage out to ±75° within 40 m, while each rear corner reaches 20° from forward on its own side within 12 m. The original narrow forward beam and rear coverage remain. Each extra sector independently samples noise, missed detections and clutter after checking occlusion. The packet and the tracker must both select the new calibration.

The front-only pilot solved the hardest clean case but lost one identity on another bend as the car crossed the gap between fields of view. Overlapping the front and corner sectors removed that clean-case failure. These angles and ranges are research assumptions. They have no implication for real sensor range, calibration or the active simulator’s forward radar.

## Fresh noise on the same footage

Each road contributes seven physical changes, each repeated with ten simulated radar noise patterns. Every credited change requires two consecutive joint observations before and after, one stable identity per car and no wrong order. Separations under 1 m are ties. The test retains changes missed entirely. The classifier and observer receive no simulator identity, lane, order or world pose.

| Verified changes, draws 1210–1219 | Previous | Software | Wider radar |
|---|---:|---:|---:|
| Straight, both roads | 60/60 | 60/60 | 60/60 |
| Blocked pair overtakes a third car | 28/40 | 28/40 | 33/40 |
| Third car passes the blocked pair | 0/40 | 5/40 | 30/40 |
| Exit road, all layouts | 42/70 | 47/70 | 60/70 |
| Three-lane highway, all layouts | 46/70 | 46/70 | 63/70 |
| Both roads | 88/140 | 93/140 | 123/140 |
| Both roads with 400 ms side-camera interruptions | 88/140 | 92/140 | 121/140 |
| All cameras and radar absent from 3.2 to 5.2 seconds | 0/140 | 0/140 | 0/140 |

No wrong order was recorded in 7,000 comparable pair decisions with wider radar. Of the 17 missed changes, six lacked simultaneous evidence on one side of a reversal. Eleven more had observations on both sides but lost identity continuity. No wrong-car join, unverified join, reassignment of a label to another car or empty-road report was measured in the final comparisons. No old identity crossed the complete outage.

## Coverage and interruptions

| Noisy three-car replay | Previous | Software | Wider radar |
|---|---:|---:|---:|
| Joint camera and radar observations | 9,578 | 9,961 | 13,117 |
| Consecutive joint observations of the same physical car | 8,616 | 8,924 | 11,623 |
| Additional joint observations relative to previous | — | 385 | 3,545 |
| Previously supported observations lost | — | 2 | 6 |
| Rear-to-side handoffs | 142/160 | 144/160 | 147/160 |
| Hidden followers reconnected | 26/40 | 26/40 | 27/40 |
| Identity changes | 24 | 24 | 13 |
| Interruptions between reports, including camera-only reports | 306 | 382 | 615 |

An observation counts once per car at a 10 Hz decision. The 21,600 possible car samples include positions outside sensor range. More reports also exposed fragmentation. With wider radar, 222 of the 615 interruptions fell outside the previous first-to-last reporting window for that car. Inside those original windows, missing samples fell from 4,350 to 3,740, but interruptions rose from 306 to 393. Count an interruption between two successive reports separated by at least one absent decision. Retain the absent ticks, including during occlusion. The new observer still needs better continuity.

## Controls and next step

Replaying the original noise draws 1110–1119 reproduced every previous score, order decision and history link in the reference arm. The three approaches verified 84, 88 and 117 changes of 140 respectively. On clean radar the totals were 10, 11 and 14 of 14. On the earlier five-car layouts with draws 810–819, handoffs were 112, 113 and 126 of 140 and recovered hidden followers were 24, 24 and 26 of 40.

The next check should target the eleven identity failures with adequate positional support. Add varied car lengths, changes in speed while hidden and new curve geometry. Measure the extra processing cost before considering integration. Keep driving, planner inputs, model promotion and B05 qualification separate.

The [runbook](../SCRIPT_RUNBOOK.md#camera-and-radar-coverage-on-curves) describes reproduction. The example video uses a successful three-lane pass on the second bend from draw 1110. Fresh noise repeats the same Unity scenes. Generalization to new roads and traffic remains open.

| Local result inventory SHA-256 | Exit road | Three-lane highway |
|---|---|---|
| Original noise 1110–1119 | `41810f2a504dbd6c4437fdac3ccfc1fffc1516a9676cb7353bce869be8845125` | `e76a179d6d87c0e14012fa7b15b158398e17cbc47411d8d6c880d03d891f19c3` |
| Five cars 810–819 | `69c69db38c9b36114a60e14f7738cb40d2545e76273f3da0e84f2b4c274e8703` | `6561fe8ff2f19e211812f81ff763a43e734d03b17a0d3cdf194db5a80d376ba5` |
| Fresh noise 1210–1219 | `61c432e825aa87d458a65225975b67b2114037b67fe00dbbc13bebd28bd105b0` | `80bf2573644a10f4bfd687cc0939a44efbe3b24315fa39c19957a231e3f97db0` |
