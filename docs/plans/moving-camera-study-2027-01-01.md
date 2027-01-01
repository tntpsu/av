# Moving traffic, lane fitting and four-camera vehicle tracks

> **Vehicle scale correction, January 1.** This study used detached traffic meshes that measured about 1.15 × 1.00 m. Interpret its vehicle results only at that scale. See the [full-size comparison](surround-recovery-2027-01-01.md) for revised pass and outage measurements.

**January 1, 2027 · Offline development only.** The new lane fitter reduced typical error on two sets of moving images. The worst error remained and one curve fit regressed. Keep it opt-in. The first RGB detector and independent per-camera tracks can be replayed without actor data. Keep their outputs disconnected from control and prediction. No change to the queued B05 qualification, sensor sources or thresholds.

## What was measured

The [graphics fixture](../../tools/benchmarks/MovingCameraCLI.cs) reuses the existing camera lab. It moves the rig and traffic along the road in a private Unity 6000.4.1f1 Editor copy, outside Play Mode. One pass saves RGB as JPEG quality 85. A separate depth-tested pass at the same pose saves lossless instance labels for two lane dividers and five other vehicles. The ego body is background. At 60 simulated ticks per second, the front camera delivers 640 × 480 at 24 Hz. Left, right and rear deliver 320 × 240 at 10 Hz each with staggered exposures.

Twelve 12-second clips total 7,776 images. On the heavy-exit map, four training clips use a 10 m/s ego, and four review clips use a 12 m/s ego with the passing direction reversed. They include overtaking, a braking lead changing lanes to reveal a more distant car, a curve and an empty road. The moving images are fixtures on the main road. No exit maneuver or closed-loop driving was tested. The training and first review clips share the map, families and asset. After model selection, a separate three-lane highway supplies four new clips at 11 m/s with accelerated passes, opposite curves, a transition and an empty control. The second review uses the same frozen weights and the same sedan mesh. New assets and lighting remain untested.

## Lane estimates

The [paired replay](../../tools/benchmarks/moving_lanes.py) computes one segmentation per clean front frame. It pairs the RANSAC random generator seed by scene and tick for the two decoders. Each fitted side is scored against its own visible divider at the same image rows, restricted to both fits' support. Motion-corrected jitter is the maximum change in signed error across rows and sides visible in two consecutive frames. This removes the measured paint motion. Label rasterization still contributes noise. No comparisons cross a clip boundary.

| Metric | Exit road, original → candidate | Second highway, original → candidate |
|---|---:|---:|
| Front frames with both sides | 1,152 → 1,152 | 1,152 → 1,152 |
| Visible rows within fit support | 199,609 → 199,069 | 203,825 → 203,482 |
| Mean absolute error, px | 1.855 → 1.832 | 1.847 → 1.838 |
| 95th percentile absolute error, px | 4.47 → 4.19 | 4.37 → 4.29 |
| Largest absolute error, px | 17.21 → 17.21 | 21.74 → 21.74 |
| Mean motion-corrected jitter, px | 2.99 → 2.89 | 3.18 → 3.13 |
| 95th percentile jitter, px | 7.73 → 7.64 | 7.98 → 7.97 |

There were 198,785 and 203,271 paired visible rows, with 1,148 comparable frame pairs on each road. On the exit road, 202 side fits changed coefficients or support. Of these, 133 improved mean error, 25 worsened and 44 tied. On the second highway, 71 improved, 32 worsened and 23 tied. In exit-road clip 6, tick 712, the right side's maximum error increased from 10.38 to 16.43 px. On the second highway, the worst error for both decoders occurred at row 254 in clip 4, tick 387. Investigate distant paint near convergence and the effect of RANSAC sampling before promotion.

## Missing and late inputs

The [fault replay](../../tools/benchmarks/moving_camera.py) preserves the full exposure schedule for scoring. It models normal publication at 10 ms and receipt at 20 ms. Late frames arrive after 180 ms, outside the existing 100 ms experimental image budget. The auxiliary arm removes right images from seconds 2–4 and rear images from 6–8, and delays left images from 4–6. The compound arm also removes front images from 3–3.5 seconds and at 5 seconds, delays front images from 8–8.2 seconds, and removes all cameras from 9–10 seconds. Intervals exclude their endpoints on the right.

* With auxiliary faults, all 2,304 front fits matched the clean candidate exactly.
* With combined faults, 296 front images were missing and 40 expired. No replacement fit was emitted in those slots. All 1,968 delivered front fits matched the clean candidate, including recovery frames.
* This is software fault injection on recorded images. It does not establish runtime queue behavior, the response of a vehicle without feedback, physical sensor availability or the driving command deadline.

## Surrounding vehicles

The [detector](../../perception/vehicle_mask.py) learns a binary vehicle mask from RGB at native resolution. It produces boxes from connected regions of at least six pixels, with a mask cutoff of 0.5. The first training trial produced 131 false boxes on the first empty-road control, including the ego hood. The revised [training recipe](../../tools/benchmarks/moving_vehicles.py) includes extra high-contrast background crops, larger patches and longer training. It uses 10,554 patches, seed 42706, 1,400 steps and 8,281 parameters. The first review influenced development. The second highway was withheld from training and model selection.

One [tracker](../../perception/image_tracks.py) per view associates detections using predicted image position and scale. A second unambiguous match confirms a track. Missing input never refreshes the last observation. Predicted tracks expire after 300 ms. Ambiguous matches abstain. A blank image, an expired track and a missing camera all leave free space unknown. IDs have meaning only within one view and clip. Velocity is in pixels per second. There is no physical range, metric velocity, calibrated covariance, cross-view handoff, radar fusion or authority over a lane change.

The [evaluator](../../tools/benchmarks/review_moving_vehicles.py) records tracks before joining them to instance masks. It matches visible boxes one to one at intersection over union of at least 0.5. Every visible vehicle in each exposure counts, even if truncated or tiny. A missing image remains in the recall denominator. Only confirmed tracks updated by the current exposure count as track detections. Metrics compare boxes at capture time. Each occurrence is a vehicle in one image, not a unique driver.

| Road and input | Visible | Confirmed matches | False positives | Misses | Precision | Recall | ID changes | Interruptions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit road, clean | 3,356 | 3,182 | 28 | 174 | 99.1% | 94.8% | 0 | 9 |
| Exit road, auxiliary faults | 3,356 | 3,035 | 26 | 321 | 99.2% | 90.4% | 3 | 12 |
| Exit road, combined faults | 3,356 | 2,573 | 26 | 783 | 99.0% | 76.7% | 27 | 54 |
| Second highway, clean | 3,267 | 2,949 | 154 | 318 | 95.0% | 90.3% | 5 | 76 |
| Second highway, auxiliary faults | 3,267 | 2,794 | 153 | 473 | 94.8% | 85.5% | 10 | 79 |
| Second highway, combined faults | 3,267 | 2,344 | 148 | 923 | 94.1% | 71.7% | 32 | 110 |

An ID change counts when the same visible vehicle next matches a different local track, including after expiry. An interruption counts when a match resumes after a gap. No ID was observed matching two different actors within a view. In the combined arm on the second highway, 589 of the 923 misses coincided with unavailable images.

| Second highway, clean | Raw detector precision / recall | Confirmed precision / recall | Confirmed misses |
|---|---:|---:|---:|
| Front | 92.9% / 90.9% | 94.6% / 90.4% | 227 |
| Left | 91.6% / 97.6% | 98.3% / 95.1% | 6 |
| Right | 86.5% / 97.5% | 100% / 93.7% | 5 |
| Rear | 92.9% / 89.7% | 95.5% / 88.6% | 80 |

The revised detector had zero false boxes on the first empty road and seven on the second. None became a confirmed track on either empty road. In traffic, 291 of 318 missed confirmations on the second highway had visible boxes less than 10 px along both axes. This is a descriptive breakdown and does not exclude any targets. Prioritize small vehicles and reacquisition before testing range or handoff.

Detector-only p99 on the second highway was 4.87 ms front and 1.62–1.64 ms on the three smaller views using MPS. The largest front call was 57.56 ms. The first development model previously took 266.41 ms on its first front image. The offline replay clocks do not depend on these runtimes. Recheck cold startup, queueing, memory and integrated timing before native driving experiments.

## Evidence and limits

The [runbook](../SCRIPT_RUNBOOK.md#moving-camera-fixtures-and-visual-track-replay) describes reproduction. Keep the cached images and labels, fitted weights, original failed trials and serialized outputs separate from qualification. The first smoke had a white startup road. The first development set exposed stray rear-view labels from other Editor geometry. Additional warmup and an isolated render layer fixed these in the accepted sets. The first transfer layout allowed a passing vehicle to catch the next one, so its acceleration was reduced before evaluation. The original failed GPU backward pass used a noncontiguous tensor. All completed trials use contiguous inputs.

| Local evidence | SHA-256 |
|---|---|
| Exit road RGB inventory | `b377a3d45d227cd51d7e8b72e121e8a49483d6b8b556e2c2bbb17f220dcae2e7` |
| Exit road labels | `bac52fe227438781323e6e1e2ac6497a961e9368b9f38b5d1014fa2d0192eac2` |
| Second highway RGB inventory | `ddd411b57dca94dd5286e2efda313bfead036ecddc4db62f4a738aa068d50e51` |
| Second highway labels | `80906cfb971c069cf87f49d46b3e540ca4e5118d326259409798522110f3c6a9` |
| Detector weights used on both roads | `a9c082cae11cda7c0af866c3f82f0aa674d5ffa11f28e30c825007ddc6fdaf39` |
| Exit road lane summary | `183e572da651829fbfec45f6eb019f4631a3a8ae6a9cc19f2cb6d5e4cbb6728a` |
| Exit road tracking summary | `2256c6705e13670d95d5fd8841be482415cb86bf432f3e936e32f08bb2f74374` |
| Second highway lane summary | `544a798e28eca9bcae5f95ba5e863569d92f8c326b5094fe5f63c871ecd8bc7d` |
| Second highway tracking summary | `477e40c6aa0ea1370d0efb453f1a2ab7c9023a5347a80a8abee5a3d9583e9859` |

The final offline replay reproduced every lane coefficient and support bound, every vehicle box and score, and all per-camera track histories across both review sets and all three delivery patterns. The targeted perception, camera, radar, bridge and recorder suite passed 372 tests. The results provide no qualification credit.
