# Tracking a returning vehicle through an interruption

**January 1, 2027 · Offline design evidence for P04**

On the [previous three-car recordings](curved-pass-overlap-2027-01-01.md), the revised observer kept the same identity after **606 of 615 interruptions**, up from **602**. All four improvements followed at least one second of missing reports. The observer still left the missing samples empty. The experimental wide radar geometry, four camera views and every measurement were the same in both arms. Neither observer supplies driving inputs.

## How the observer decides

The earlier observer sometimes discarded a clear side view because fusion confirmed it later. In other passes a noisy final speed estimate distorted the projection during a long interruption.

* A side view can establish separation by the existing deadline if every subsequent decision has a distinct, fresh box, increasing exposure time, the same measured radar track and no rival owner. A fused return is still required before assigning a label. The two-second total window is unchanged.
* A second projection can use the median of five consecutive measured pre-loss velocities, each within 1 m/s of that median. The returning speed must still agree with the last measured speed.
* For two cars changing speed together, integrate the blocking car's measured speeds and check that its positions agree. Check the follower's displacement starting from each endpoint speed. Require consistent speed changes and spacing. A changing gap alone cannot establish continuity.

The original pre-loss, blocker, age, spacing, split and motion checks still apply. The alternative projections keep the 2 m position and 2 m/s velocity limits. Only a confirmed new report can take an old label. No expired position, radar track or missing measurement is restored. The additional checks require both opt-in flags on `PassReacquisition`.

## Recorded camera replay

An interruption is one or more missing 100 ms decisions between two verified reports for the same physical car. Compare the last label before the gap with the first after it. Leading and trailing absences do not count as returns. The grader opens instance labels after inference. It checks the same image links, radar IDs and sources at every decision in the two arms.

| Same recorded images, earlier → revised | Hidden followers reconnected | Identity changes | Rear-to-side handoffs | Verified order changes |
|---|---:|---:|---:|---:|
| Three cars, noise 1210–1219 | 27 → 31 of 40 | 13 → 9 | 147 → 151 of 160 | 123 → 127 of 140 |
| Same noise, both side views missing for 400 ms | 25 → 29 of 40 | 15 → 11 | 145 → 149 of 160 | 121 → 125 of 140 |
| Three cars, new noise 1310–1319 | 25 → 28 of 40 | 16 → 13 | 144 → 147 of 160 | 119 → 122 of 140 |
| New noise, both side views missing for 400 ms | 24 → 27 of 40 | 17 → 14 | 142 → 145 of 160 | 118 → 121 of 140 |
| Five-car control, noise 810–819 | 26 → 30 of 40 | 15 → 11 | 126 → 130 of 140 | Outside this grader |

On the matched replay, 124 of 133 returns after at least one second of absence kept the earlier identity, up from 120. With new noise the corresponding count increased from 130 to 133 of 146. Overall continuity on new noise rose from 563 to 566 of 579 returns. The five-car control improved from 622 to 626 of 637. No previously retained return lost its identity in those comparisons.

Of the original eleven missed changes with enough measured positions, seven remain. Six others still lack two consecutive joint measurements on both sides of the reversal. The revised counts are 60/60 on the straight, 36/40 when the pair overtakes the third car and 31/40 when the third car overtakes the pair. Both observers emitted 14,189 reports in that comparison. Different noise draws repeat the same footage.

No measured wrong join, identity transferred to another vehicle, unverified report, incorrect order or empty-road report occurred in these replays. Neither observer linked identities across two seconds of complete sensor loss. The missing interval and the expected identity reset still count in the control.

## Mixed sizes and changing speeds

These are synthetic silhouettes and radar packets generated from the earlier Unity trajectories. The new cases have no fresh RGB or learned-detector evidence. The two bends on each of the exit and three-lane roads use three layouts and four speed profiles, giving **48 encounters**. Five radar noise draws per encounter (1510–1514) give **240 trials**. No lane planner, controller, model weights or qualification configuration changed.

* Use three sedans, a compact following a large car, and a large car following a compact. The third car stays a sedan. Length × width × height in metres is 4.43 × 1.80 × 1.50 for the sedan, 3.90 × 1.72 × 1.43 for the compact and 5.10 × 2.00 × 1.85 for the large car.
* Integrate a linear speed change from 3.3 to 4.8 s along the original follower's local tangent. Recompute relative velocities from the displaced paths. Keep the third car's path and the ego motion fixed. Check oriented footprints including ego at 60 Hz. Each encounter has 8–15 rear exposures with less than half the follower visible during the interval.
* Project cuboids into four calibrated views and depth-order them by centre range. The detector receives binary foreground only. It gets no owner, size, profile or per-car mask. The radar simulator uses body length and width with its existing axis-aligned occlusion approximation. These simplifications limit the comparison to this fixture.

| Speed profile | Reconnected, earlier → revised | Verified order changes, revised |
|---|---:|---:|
| Steady | 24 → 25 of 60 | 55/120 |
| Both gain 1.2 m/s | 7 → 10 of 60 | 30/120 |
| Both lose 1.2 m/s | 6 → 7 of 60 | 60/120 |
| Follower alone loses 1.65 m/s | 0 → 0 of 60 | 57/120 |
| All trials | 37 → 42 of 240 | 202/480 |

Handoffs increased from 511 to 516 of 720 and identity changes fell from 166 to 161. Both arms made 47,748 reports with 2,182 interruptions. The same identity survived 2,021 of those interruptions, up from 2,016. The gains were all on returns after at least one second of absence (325 to 330 of 485). Both verified 202 order changes. Only 282 of 480 changes had the joint measurements needed on both sides. The five extra reconnections did not establish the missing order evidence. The revised observer reconnected 18/80 sedan followers, 11/80 compact followers and 13/80 large followers.

### Diagnostic control

In the original one-draw pilot (1410), a compact following a taller vehicle could become one front-camera box after passing. The camera owner and radar target disagreed 12 times, and six additional reports reused a label on a different vehicle. The raw control still fails the error check. Rejecting every non-convex shape discarded useful rear and side evidence. A narrower check withholds a front component if its upper contour dips more than one pixel inside its convex hull. Rear and side views retain the existing blocker and separation checks.

In the matched pilot, the narrower check reduced reports from 9,983 to 9,530. It eliminated those measured errors at a cost of fewer jointly observed order changes (65 to 56 of 96). The five-draw comparison uses this same front check in both arms. Neither arm produced a measured wrong association or unverified report. A clean association count alone does not establish useful coverage.

### Next experiment

Start with a follower that slows while hidden. Measure how far its spacing can change before its identity is no longer distinguishable from a replacement car. Include a replacement of similar size, paired acceleration and an unseen cut-in as negative controls. Require independent evidence before reusing an identity. Check fresh RGB on different bends and measure compute cost before any integration.

See the [runbook](../SCRIPT_RUNBOOK.md#identity-continuity-and-mixed-vehicle-passes) for reproduction.

## Evidence inventories

Each entry is the SHA-256 digest of a local result directory's `hashes.json`. Each inventory covers the plan, aggregate scores and per-trial evidence. The failed control is deliberately retained.

| Comparison | Exit road | Three-lane highway |
|---|---|---|
| Three cars 1210–1219 | `709f2b8116916a7641c6d5caab834c5b4b3c8a32d35a0b7c48da955a904578eb` | `983be65e524f2a60a63ef6add6095c22d591a177d9c151fe74953b42472b446c` |
| Three cars 1310–1319 | `6382795429c19a5f10c18a9cd7184169428bde6a58d3c6d0f409d75cb08e647c` | `045322132d99630336255fac4c13887ff3695656ec1ff6b8e0d716249c81b67f` |
| Five cars 810–819 | `3620c4108cb14ce5d9d185a86877b2271cede9979008fb6b6258c52f2a371b16` | `8491718636062bd460ee6941d8b1ef099233649276296f2b268b6cbed1a778bd` |
| Varied 1510–1514 | `1ecbdb3230a7ecf7d43a576d460be7f6b69e721d57cb70e29c44fc6a63788c01` | `0bc5d6fceb4481c78d2d22124faa55a05e1c53b46bb0d407f01654f796eef980` |
| Raw front 1410, failed | `752cc4dc5c2466377620f6b0398c3cb2ae2a10b78415641619aaada32512167f` | `3425c857a845f69675fcd2a85b526a81c387a839a27a00b95f7dcf9f7895229c` |
| Filtered front 1410 | `cc2736123ba673ede6a27ac1e7d222fa09c3a9c5e5be49ef5f9eeb4a73236157` | `8b04209affebbf912ccc409f15b187a16772c5be19cb3a65ffd63323025e823e` |
