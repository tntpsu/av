# Distant vehicle detection and track continuity

> **Vehicle scale correction, January 1.** This study used detached traffic meshes that measured about 1.15 × 1.00 m. Interpret its vehicle results only at that scale. See the [full-size comparison](surround-recovery-2027-01-01.md) for revised pass and outage measurements.

**January 1, 2027 · Offline development.** On eight new scripted clips across two highways, the revised camera system confirmed 3,677 of 3,766 visible distant vehicle observations with normal delivery. The previous system confirmed 2,180. Combined camera faults reduced the revised count to 3,129. The biggest remaining gap is distant rear traffic. Keep this candidate separate from planning and the frozen exit qualification.

## Changes

The [original study](moving-camera-study-2027-01-01.md) exposed two problems. A few pixels of box error could cause a distant match to fail. Vehicles in line with one another could also become one connected foreground region. A first revision added new small-object examples. On the original exit road it reduced missed small confirmations from 144 to 76. The remaining front misses often involved two neighboring vehicles touching in the image.

* [Training](../../tools/benchmarks/train_distant_vehicles.py) uses 35,138 native-resolution crops, including 2,991 with nearby instance boundaries. It samples small targets more often and weights pixels on both sides of their edges. The original training clips and eight new training clips supply images. Review clips are excluded. Training used seed 72917, 3,200 optimizer steps and the Mac GPU.
* The optional [two-output network](../../perception/vehicle_mask.py) learns RGB foreground and the contact region between two vehicles. A split requires two separate interiors of at least six pixels each. Only uniquely adjacent contact pixels can rejoin them. The original six-pixel minimum, foreground cutoff of 0.5 and scoring threshold of 0.5 intersection over union remain unchanged.
* The optional [motion fit](../../perception/image_tracks.py) estimates per-camera velocity in pixels per second from three to five matched exposures over at most 250 ms when each box fits within 12 × 12 pixels. It uses exposure times and preserves the measured box. No missing frame refreshes the timestamp. Ambiguous associations abstain, unconfirmed tracks still need a second match and the 300 ms expiration remains. A gap beyond expiry requires a new track.
* The detector receives RGB. Association receives only camera observations. The evaluator joins instance masks and road stations after saving track histories. Empty, stale and unavailable views never declare free space. No cross-camera identity, radar fusion, metric range estimator or driving commands are present.

## Validation

The [comparison](../../tools/benchmarks/distant_vehicle_study.py) freezes both checkpoints and the evaluation source before rendering two new review sets in Unity Edit Mode. Each road contributes four 12-second scripted scenes with accelerating or passing traffic, occlusion and reveal, highway curves, and an empty control. One front camera operates at 24 Hz and the two side cameras and rear at 10 Hz each. Each road supplies 2,592 scheduled images. The previous and revised systems receive identical RGB bytes and fault schedules. The new scenes share the original sedan asset and daylight appearance.

A distant observation has a visible label with at least 40 m of absolute separation along the road centerline. The [directional audit](../../tools/benchmarks/review_distant_tracks.py) uses signed station offsets from the scripted poses for scoring only. Each vehicle in each scheduled image is counted separately, including truncated instances and images withheld for fault injection. Fully invisible actors have no image label. These counts describe repeated observations in a small number of clips.

| Road | Delivery | Distant recall, previous → revised | Track interruptions, previous → revised | Local ID changes, previous → revised |
|---|---|---:|---:|---:|
| Exit road | Normal | 71.4% → 97.9% | 96 → 6 | 12 → 1 |
| Exit road | Side and rear faults | 71.2% → 97.0% | 95 → 12 | 16 → 7 |
| Exit road | Combined faults | 59.9% → 83.4% | 119 → 53 | 36 → 31 |
| Three-lane highway | Normal | 44.3% → 97.3% | 114 → 8 | 15 → 2 |
| Three-lane highway | Side and rear faults | 44.3% → 96.4% | 106 → 13 | 17 → 7 |
| Three-lane highway | Combined faults | 35.6% → 82.8% | 124 → 54 | 35 → 31 |

Distant recall uses fresh confirmed matches only. Interruptions and ID changes cover all distances within a single camera and clip. An interruption is a match that resumes after a gap. An ID change includes a new ID after expiration. No ID was observed switching between two labeled actors. The fault arms retain the [original loss and delay schedule](moving-camera-study-2027-01-01.md#missing-and-late-inputs), including simultaneous loss of all four views for one second. These are injected faults on saved imagery. The arrival clock is simulated.

| Both roads | Distant detections before confirmation | Distant confirmations | Distant slots lost to faults | Confirmed false positives at all distances |
|---|---:|---:|---:|---:|
| Normal | 2,212 → 3,703 | 2,180 → 3,677 | 0 | 415 → 5 |
| Side and rear faults | 2,205 → 3,669 | 2,175 → 3,643 | 34 | 394 → 5 |
| Combined faults | 1,842 → 3,177 | 1,797 → 3,129 | 526 | 346 → 5 |

Across the 3,766 distant observations, 3,348 were ahead and only 418 behind. With all cameras available, the candidate confirmed 3,330 ahead (99.5%) and 347 behind (83.0%). With combined faults, the counts were 2,816 and 313. Of 637 distant misses under those faults, 526 had no timely image and 111 had one. The five confirmed false positives were on the front view of the second road. Neither empty control produced a confirmed false positive.

The detector accounts for the observed reduction in interruptions. With the detector held fixed, changing the motion estimator did not change the match counts. It reduced mean one-step center prediction error from 0.208 to 0.190 px on the exit road and from 0.322 to 0.289 px on the three-lane highway in normal delivery. Under combined faults the respective changes were 0.211 to 0.191 px and 0.321 to 0.289 px. This comparison uses matched boxes smaller than 10 pixels along both axes and visible labels at the next scheduled exposure. Forecasts receive no detection credit.

## Original clips and timing

The original clips are development evidence since they guided the changes. Replaying the saved sets reproduced the archived baseline and selected detector boxes and scores exactly. With normal delivery, missed confirmations of small vehicles fell from 144 to 15 on the exit road and from 291 to 10 on the second road. Interruptions fell from 9 to 1 and 76 to 1. Under combined loss, interruptions fell from 54 to 46 and 110 to 44.

The candidate adds inference cost. On the two fresh sets the median front detector time increased from 4.78 to 5.45 ms and from 4.81 to 7.38 ms. Candidate p99 was 16.10 and 18.20 ms. The largest previous-model call on the first set was 103.24 ms. Sequential offline calls with model startup are descriptive only. Recheck cold start, latency under integrated load and rear coverage before considering a driving experiment. This study does not change the native integration hold or qualify a driving behavior.

The [runbook](../SCRIPT_RUNBOOK.md#distant-vehicle-detection-and-track-continuity) covers training and replay. The targeted suite passed 393 tests. Large inputs, model weights, all prior trials and detailed per-camera observations remain local.

| Evidence | SHA-256 |
|---|---|
| Baseline weights | `a9c082cae11cda7c0af866c3f82f0aa674d5ffa11f28e30c825007ddc6fdaf39` |
| Revised weights | `dc3ed51e65846eb342c770a06b417661e0d07e290c2fe7e0fc0abe4120cf3537` |
| Pre-render source and model pins | `95997755c37added1087e5dd105661fd8c76a94ab48bf42e860b542a498826e8` |
| Exit road summary | `34177bafa96decf79bf9cec0401efaeda7868abb1fae25663a03f175d15365a7` |
| Three-lane highway summary | `1dfc0d6eb698b351d83fab11c4f9cf66311b26228171cf631fa0c0837aa6d8b8` |
| Original exit summary | `27d502dba02dc52fb3f52f65405a95c0af3562049b3631d57885025a8c56563d` |
| Original highway summary | `2ef8cc58cb5ca4719bf05d7bad3a78bca50eb9987ad7fd96e9810cd3ffa5aa66` |
