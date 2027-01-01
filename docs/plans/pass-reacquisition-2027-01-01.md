# Reacquiring a similar vehicle during a pass

> **Vehicle scale correction, January 1.** This study used detached traffic meshes that measured about 1.15 × 1.00 m. Interpret its vehicle results only at that scale. See the [full-size comparison](surround-recovery-2027-01-01.md) for revised pass and outage measurements.

**January 1, 2027 · Unity Edit Mode and offline sensor replay**

A wider flank view gave the observer more time to associate passing cars. Linking histories after a witnessed occlusion recovered additional identities. Both changes are experimental. The original radar track still expires, and the new label supplies no range, predicted motion, free space or permission to drive. The B05 candidate remains frozen.

## What the cameras saw

The [paired renderer](../../tools/benchmarks/MovingCameraCLI.cs) ran four 12-second scenes on each of the exit road and three-lane highway. Each set contains a straight pass, two curved passes with a moving blocker and an empty-road control. The curved encounters include a left bend, a right bend and transitions from straights into bends. Absolute heading changes ranged from 8.47° to 16.36°. The ego moved at 11 or 12 m/s. The cars shared a mesh and paint.

In the four occlusion scenes, a closer vehicle moved across the sightline to the following vehicle. We rendered that following vehicle alone at each rear exposure as a scoring control. At maximum occlusion just 6 of 51 target pixels remained in one scene. The other pair of scenes retained about 27% at minimum. The target was less than half visible for four to six exposures. This is partial optical occlusion. The radar emulator can lose the return entirely when its ray is blocked.

Both 320 × 240 flank cameras normally point 75° from forward with an 84.93° vertical field of view. The second calibration points 92° from forward with a 112° vertical field. The focal length and yaw used in projection change with the named rig. Front and rear boxes, detector weights, radar packets, timing, association thresholds and fault times were paired across views. The [RGB replay](../../tools/benchmarks/reacquisition_images.py) uses the existing distance model. Solo renders, instance labels, geometry and motion files do not enter inference.

With normal delivery, rear and side cameras simultaneously confirmed the same car at 51 decision samples, up from zero. Front and side overlap fell from 101 samples to 75. Overall camera coverage ahead remained 1,566 of 1,630 samples. Coverage behind rose from 1,792 to 1,836 of 1,970. The comparison uses the latest fresh image per camera at each 10 Hz decision, so exposures may be staggered.

## When a history may reconnect

The [new observer](../../perception/reacquisition.py) sits after [visual continuity](visual-continuity-2027-01-01.md). It preserves the new radar ID and the original sensor reports.

1. Require two earlier confirmed rear observations. During the original radar coast, require repeated evidence that a particular closer return could obscure the lost car. Mere loss of tracking provides no evidence of identity.
2. Search for at most two seconds from the last observed radar state. Reject radar histories that overlapped in time. Require unique matching in both directions, compatible velocity and forward and backward position agreement. Two consecutive new radar observations must support the match.
3. Require fresh, independent rear-camera confirmation. Allow at most 1.5 s while the new car and blocker continue to have separately observed radar tracks. A competing nearby car, ordering conflict or lost radar support cancels the proposal.
4. Withhold a merged box when it contains the predicted center of a recently lost image track or multiple projected radar centers. A prediction can veto an association. It cannot confirm one.

Development retained the failed comparisons. The first implementation rejected one merged box using visual history but missed another with a coasting radar target. The second projection check removed that unsupported report. A separate synthetic negative also showed how a previously tracked neighbor could inherit a history after approaching the same path. The non-overlapping lifetime check prevents that association. This negative is outside the highway counts.

## Paired handoff results

The [review harness](../../tools/benchmarks/reacquisition_study.py) counts a pass only when the rear and side views share one verified history across all qualifying observations. Both views need radar-supported evidence. The previous observer, each improvement separately and both together use the same 14 opportunities. The first row is a single clean replay. Each remaining row repeats those same encounters across ten further noise draws, numbered 410–419.

| Condition | Original | History only | Wider views only | Both | Both, same radar ID |
|---|---:|---:|---:|---:|---:|
| Ideal radar and normal delivery | 10/14 | 13/14 | 10/14 | 13/14 | 10/14 |
| Noisy radar | 88/140 | 105/140 | 100/140 | 119/140 | 100/140 |
| Noisy radar and shifted 400 ms flank loss | 78/140 | 93/140 | 99/140 | 118/140 | 99/140 |
| Noisy radar and combined camera faults | 63/140 | 80/140 | 70/140 | 89/140 | 70/140 |
| Combined faults plus 1 s radar loss | 2/140 | 2/140 | 20/140 | 20/140 | 17/140 |

The shifted loss begins between 4.5 and 8.1 s, moving by 400 ms per draw. The [combined fault schedule](moving-camera-study-2027-01-01.md#missing-and-late-inputs) includes missing and late cameras. The last row adds a radar interruption from 4.6 to 5.6 s. The timing of the actual pass varies. A handoff in that row can occur outside the outage. The earlier 310–319 draws produced 112, 111, 82 and 15 successful paired handoffs respectively out of 140 in each noisy condition.

**Recovery of the occluded follower is a narrower measure.** The revised observer linked three of four occluded followers on ideal radar. The fourth did not regain visual confirmation within the waiting period. With noisy radar it linked 19 of 40 on draws 410–419 and 12 of 40 on draws 310–319. It recorded no wrong-car or unverified links on these paired inputs. These repeated trials cover four scripted occlusions and do not establish reliability on new roads.

The observer sometimes withholds additional reports. With normal cameras and noisy radar, the later draws recorded 466 interruptions across all actors with both changes, versus 426 originally. A higher handoff count does not guarantee smoother tracking throughout a drive.

## Limits and next checks

The real RGB frames come from Unity's scripted graphics pass. The three radars are object-level emulations using ego-relative mesh centers, backward differences for motion and axis-aligned body bounds for occlusion. The filter retains a short-horizon local constant-velocity approximation on these shallow bends. Measured ego rotation compensation, oriented radar silhouettes and calibration uncertainty remain open. This comparison supplies no integrated driving or timing qualification.

Before changing defaults, evaluate front redundancy, turns with higher yaw rates, longer occlusions, side-by-side lookalikes that separate in different orders and independent dropouts through the actual passing interval. Retain the [runbook](../SCRIPT_RUNBOOK.md#curved-passes-and-reacquisition) and review files with each candidate.

## Local evidence inventory

SHA-256 digests of the final review inventories, including run plans, code hashes, geometry, per-draw traces and summaries.

| Draws | Exit road | Three-lane highway |
|---|---|---|
| 310–319 | `094e3e4a75be73ddd2783960610ba42f59e2737914d05331700bf704cfb6a06b` | `054cafa2ae3921ecf2fff8af8d84ab8da5c72bb67d42ef3b4ff88cb69c36dbf4` |
| 410–419 | `6c29355d233e6e4a8034d47986a0b55d6ea91da337f12e22fecba0856087ec15` | `2b17b93fa4342843be948e9722278a12d1a97053b48590e2e5e2baf9794d3c7a` |
