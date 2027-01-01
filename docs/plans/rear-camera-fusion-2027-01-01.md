# Distant rear traffic and cross-camera handoffs

> **Vehicle scale correction, January 1.** This study used detached traffic meshes that measured about 1.15 × 1.00 m. Interpret its vehicle results only at that scale. See the [full-size comparison](surround-recovery-2027-01-01.md) for revised pass and outage measurements.

**January 1, 2027 · Offline design study**

The larger rear image recovered most of the missed distant cars. A radar track also carried identity between rear and side cameras during passes. Camera faults interrupted many handoffs, and a one-second radar outage ended the original tracks. Keep both changes in the lab. The driving stack, timing limits, qualification and post-pass tasks remain unchanged.

## Paired rear images

The [Edit Mode fixture](../../tools/benchmarks/MovingCameraCLI.cs) rendered both rear views at the same exposure, using the original lens and pose. The front and side images were shared. The [paired review](../../tools/benchmarks/rear_camera_study.py) held the [distance model](distant-vehicle-study-2027-01-01.md) fixed at SHA-256 `dc3ed51e65846eb342c770a06b417661e0d07e290c2fe7e0fc0abe4120cf3537`. A car 50–63 m behind can occupy only four or five pixels across in the smaller image. The experiment increased the native render size and retained the six-pixel area requirement, temporal confirmation and 0.5 intersection-over-union check.

Each set includes four 12-second clips on each of the exit and three-lane maps, with one empty clip per road. The range set repeats the earlier motion fixtures. The new pass set exercises overtaking on both sides, opposite relative speeds and a following car emerging from occlusion. Both sets reuse the same vehicle mesh and daylight rendering. Counts are visible vehicle observations at least 40 m behind along the road, including scheduled images lost to faults.

| Set and delivery | 320 × 240, native labels | 320 × 240, common labels | 640 × 480, common labels | Distant observations withheld |
|---|---:|---:|---:|---:|
| Range, clean | 347/418 | 337/418 | 408/418 | 0 |
| Range, combined faults | 313/418 | 303/418 | 374/418 | 34 |
| Pass, clean | 582/1,042 | 553/1,042 | 1,024/1,042 | 0 |
| Pass, combined faults | 419/1,042 | 391/1,042 | 802/1,042 | 210 |

The common reference uses the 640 × 480 labels with the smaller detections scaled by two. On native labels the clean range clips went from ten interruptions and three ID changes to zero of either. Clean pass clips went from 41 interruptions and 21 changes to zero of either. The combined faults still caused 20 and 26 interruptions respectively at high resolution. Missing images never count as fresh evidence.

Across all rear distances, clean false confirmations changed from zero to two on range clips and from 16 to two on pass clips against native labels. Three of the four large-image errors were small pieces near or inside a larger vehicle box. The other was a partial detection of a tiny vehicle below the overlap threshold. None appeared in an empty clip. Median detector time on saved RGB using MPS increased from 1.56–1.58 ms to 5.35–5.42 ms per rear image across the four runs. The highest per-run 99th percentile reached 18.60 ms. These measurements exclude rendering, transfer, scheduling and controller contention. The standard lab calibration still selects 320 × 240.

## Anonymous radar and camera replay

The [study](../../tools/benchmarks/fusion_study.py) uses only the straight, constant-heading pass fixtures. The simulated ego traveled at 11 or 12 m/s. The renderer exported rigid camera poses and mesh centers and dimensions. The [existing emulator](../../training/surround_sensor.py) sampled one front and two rear-corner radars at 10 Hz from this geometry with backward differences for relative velocity. It withheld the first scan. These are synthetic object-level measurements. No new sensor feeds the driving stack.

The [estimator](../../perception/surround_fusion.py) receives strictly parsed anonymous radar packets and dated camera boxes. Images arrive after 20 ms and radar after 90 ms on simulated clocks. We project the radar state back to image exposure time. Association requires a confirmed, currently observed track in each modality, a plausible vertical projection and bearing, a unique pairing in both directions and consistent support over two decisions. The radar track number provides the common identity. A camera-only track can continue locally when the common ID is unavailable. No predicted or expired evidence confirms a match, grants command authority or declares free space.

A single bearing update refines the radar state and covariance for this decision. Only one bearing contributes even with overlapping views. The radar filter stays independent for subsequent updates and paired comparisons. Covariance calibration, rotating ego frames and persistent joint filtering remain open.

The first implementation discarded all cropped boxes and missed all ten transitions. During the pass the wheels fell below frame while the two horizontal edges remained visible. For bottom crops we now compare the predicted foot position with the image boundary. We still reject horizontal truncation. All figures below use the revised rule. These are development fixtures used to diagnose the fault.

| Conditions | Same ID across views | Verified links / accepted | ID changes across all views |
|---|---:|---:|---:|
| Ideal radar, normal cameras | 10/10 | 2,414/2,414 | 2 |
| Noisy radar, normal cameras | 82/100 | 20,987/20,987 | 19 |
| Noisy radar, camera faults | 52/100 | 15,862/15,862 | 19 |
| Both faults plus radar outage | 0/100 | 13,552/13,552 | 237 |

The last three rows each repeat the same ten passes with ten paired radar noise draws. These repeated measurements describe ten distinct scripted passes. The noisy arm includes range, bearing and Doppler errors, missed detections and clutter. [Camera faults](moving-camera-study-2027-01-01.md#missing-and-late-inputs) include delays and simultaneous loss. The radar outage removes all scans from 4.6 s through just before 5.6 s. The 500 ms track lifetime stays in force.

An opportunity is an actor visible in the rear and a flank camera during the clip. Credit requires a single matching radar ID across all verified links in both views. This allows gaps in visual support during the pass. Expiry and reacquisition with another ID fail this check even if the outage occurred before the actual crossing. ID changes count successive fused reports for an actor across any views, including front reacquisition after a blind region. No accepted link paired different labeled actors or lacked a reference. The grader uses independent one-to-one position matches within 2 m and image matches at 0.5 overlap. It scores missed opportunities separately. The 32 primary episode outputs reproduced byte for byte in a fresh process using only the saved packets and camera detections with render access blocked.

For the paired samples with normal cameras and noisy radar, per-road and per-draw 95th-percentile absolute lateral error fell from 0.47–0.59 m to 0.19–0.24 m. With ideal radar the camera introduced a small error, raising that percentile from below 1 mm to roughly 3.7 cm. These comparisons condition on accepted updates. They say nothing about coverage in blind regions.

## Next checks before integration

1. Test reacquisition and ambiguous passes with independent vehicle shapes, lateral motion, road pitch and turns. Keep expired identities separate and measure when a new identity becomes reliable.
2. Measure the larger camera in the full standalone pipeline under motion and recording load. Check the [existing compute and memory limits](surround-compute-budget-2026-12-31.md) before considering a change to defaults.
3. Compare coverage and uncertainty by sector including periods with only one sensor. Keep this work separate from the [native recording and fusion gates](surround-perception-tracking-2026-12-31.md).
