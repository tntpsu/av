# Experimental lane fitting and standalone camera benchmark

**January 1, 2027. Stage 1.5 development only.** The camera path remains separate from the frozen B05 qualification. No production decoder, model weights, display configuration, feedback deadline, safety checks or schedules were changed in the qualifying build.

## A shared marking can change sides

In the static player, three groups of pixels near the horizon fell within the existing clustering distance. The groups collapsed to a single point. A two-pixel change in the next stripe moved the extrapolated right track by three pixels, just enough to switch which fit owned the shared point. This happened in both the original front-only and four-camera runs.

The optional `nearest_pair_unambiguous` decoder leaves a wide cluster unassigned when it spans two competing supported tracks and the winner is ambiguous at pixel resolution. For a projection from two measured centers, each center can be rounded by half a pixel. At a row separation of *d* beyond a baseline of *b*, projection plus new-center rounding gives a residual uncertainty of 1 + *d* / *b* pixels. If the competing distance intervals overlap at the best upper bound, neither line receives the sample. The original support minimum, association distance and gap limit remain in force. The decoder uses no temporal smoothing, fixed row exclusion, added delay, radar or map input. The default remains `nearest_pair` in the driving configuration.

The [regression cases](../../tests/test_perception_lane_assignment.py) exercise the original excursions and their neighbors, shifted and mirrored examples, dashed lines, single-line visibility, missing support, clear winners, forks and the previously recorded highway masks. The six local regression masks in `tests/fixtures/lane_shared_cluster.npz` came from standalone arms 2 and 3 at ticks 3250/3252/3255 and 1872/1875/1877 respectively. They contain segmentation outputs only.

## Stability and geometry

For each consecutive pair of front frames in one launch, take the largest horizontal shift of either fitted line, restricted to rows observed in both frames on that side. Do not compare across launches or extrapolate a dashed line. Missing lines and missing common support are reported separately. One pixel is a descriptive threshold only.

On the saved 11,520 static front frames, all 11,516 within-run pairs had two lines and comparable support. The original produced 128 changes over one pixel, with a maximum of 4.428 px. The candidate produced zero, with a maximum of 0.817 px. All original segmentation hashes and confidence values matched.

The new decoder discards some distant rows. To separate this effect from a real reduction in jitter, a second comparison used exactly the same image rows 268–353 on both sides in every frame for both decoders. In that common band, the worst shift fell from 3.335 px to 0.817 px. The count over one pixel again fell from 128 to zero.

A parallel diagnostic used the training partition of the existing round-eight geometry set, 1,180 development images from 14 tracks. Both fits used the same prediction and paired random seed per image. The first, broader experiment discarded every wide group spanning two plausible tracks. That changed 18 fits and reduced labeled support by 57 rows. The interval check limited changes to three of 2,360 fits with both lines present throughout. Across those three changed sides, 298 labeled rows became 297. On 290 common rows the mean absolute distance to the visible paint increased from 2.353 to 2.433 px. The 95th percentile decreased from 3.840 to 3.803 px and the worst distance from 6.432 to 5.291 px. One side improved on mean error and two worsened.

For that diagnostic the matched paint instance had the smallest baseline median residual among available instances with at least six labeled rows of common fit support. The selected instance stayed fixed for both decoders. This is a consistency check on development images. It cannot establish correct lane identity or improved generalization. The change remains opt-in pending independent labels and moving-scene checks.

## Workload

The [standalone laboratory](standalone-camera-memory-2027-01-01.md) rendered one fixed heavy-exit road and 24 parked vehicle meshes. One player build ran four times. Each launch lasted 120 seconds, with 10 seconds of warmup included in loss, freshness, recording and peak age. Steady timing and memory use the remaining 110 seconds. The display proxy ran at 1280 × 720 and 60 ticks/s. The front image ran at 640 × 480 and 24 Hz. Three 320 × 240 views each ran at 10 Hz, staggered two ticks apart.

Unity performed rendering, asynchronous readback and worker JPEG compression. A local relay forwarded the actual JPEG bytes from the append-only journal through the bridge camera POST and FIFO raw RGB GET over loopback. The recorder and bridge used separate processes. A dedicated worker ran front lane segmentation and fitting. In the four-camera arm, another worker ran the same model on the auxiliary images to measure inference cost. The extra views have no validated lane interpretation. The side views returned no pair in this scene. Vehicle detection and radar fusion remain later milestones.

Age starts at the Unity render request and ends after inference and, for the front, submission to the actual recorder. Disk flush is asynchronous and is checked separately. The isolated HDF5 writer recorded every front RGB frame and fit with explicitly marked stationary placeholder state. The JPEG journals retain every exposure from all views. No actuator, live vehicle state, trajectory, feedback expiration test or moving-traffic behavior ran here. The 100 ms image diagnostic is independent of the driving command deadline.

The report pairs physical footprints from the player, bridge, observer and isolated recorder to within 300 ms. It uses cumulative CPU ticks over the interval, including repeated counter samples only once. GPU readings are whole-host samples about four times per second. They cannot attribute individual stalls or establish reserve under real driving load.

## Measured results

| Order | Views | Front p99 (ms) | Worst any image (ms) | Render work p99 (ms) | Four processes, median MiB | Host CPU | GPU median / peak |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Front | 20.87 | 56.31 | 3.75 | 1159.3 | 19.0% | 32% / 64% |
| 2 | Four | 27.56 | 42.63 | 5.34 | 1200.9 | 33.2% | 32% / 100% |
| 3 | Four | 28.05 | 35.07 | 5.13 | 1237.3 | 21.4% | 50% / 100% |
| 4 | Front | 21.39 | 34.38 | 3.94 | 1159.9 | 19.4% | 37% / 61% |

All 18,720 scheduled exposures arrived, decoded and completed inference within the 100 ms image budget. The slowest took 56.31 ms. All 11,520 front results contained both lines. Full HDF readback verified the front image bytes, timestamps, frame IDs, confidence and fitted coefficients. The recorder queue peaked at 1 pending batch. The four HDF files used 1000.9 MiB. No memory warnings or additional swap-out pages were observed.

The front p99 changes were +6.69, +6.66 ms, averaging +6.67 ms. The paired median footprint changes were +41.60, +77.44 MiB, averaging +59.52 MiB. Host utilization varied. In the two four-camera arms the GPU reached 100% in 9 of 862 samples. No image expired, including those near GPU peaks. Render work exceeded a full 16.67 ms tick 0 times across the timed portions. These two pairs cannot guarantee tail latency or thermal headroom.

### Timing by stage

Each value is the 99th percentile in milliseconds. Stage percentiles are separate observations and should not be summed.

| Run | Unity to worker | JPEG | POST and decode | GET and RGB | Mask | Fit and checks | Record submission |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.783 | 0.499 | 2.507 | 1.212 | 9.867 | 2.064 | 0.081 |
| 2 | 3.986 | 0.471 | 2.707 | 1.694 | 16.959 | 2.578 | 0.099 |
| 3 | 4.104 | 0.432 | 2.603 | 1.716 | 17.081 | 2.376 | 0.096 |
| 4 | 3.945 | 0.514 | 2.537 | 1.304 | 10.108 | 2.132 | 0.084 |

On these new frames, replaying the two decoders on the same masks produced 152 changes over one pixel with the original and 0 with the candidate. Maxima were 4.428 and 0.817 px. All 11,516 consecutive frame pairs had common support. Replayed candidate fits matched the live fits exactly.

**Stage 2 remains on hold.** Repeated Unity launches still produce slightly different images. Exact reference agreement and the strict aggregate frame check remain false. The timing numbers describe this workload only. Validate the decoder against independent labeled moving scenes and test missing or late auxiliary views before proposing an integrated driving experiment. Keep the existing qualification unchanged.

## Reproduction and receipts

Use the [camera benchmark commands](../SCRIPT_RUNBOOK.md#standalone-perception-and-recorder-benchmark) with new output directories. Large journals and HDF files stay local. The compact audit in this checkout retains the original result hashes and per-camera timing distributions.

| Evidence | SHA-256 |
|---|---|
| Saved replay | `0b3d21badc94a13df67e24f4fd6d27eea3245cc7b121144a0c4baddb01992d5e` |
| Geometry comparison | `a68d5c9a746197971127f311daf5abde7b8d579fe4367ddec6ec0b3406a91abb` |
| Unity build | `6c88b31a4fef07ef2f98fc7e37448422a2a9ecce9205d050675a20151b98edc5` |
| Smoke | `f3f8e3a0095dcbe57b4ec68bbac584ef9a6a13833c15bc94cfea92d05ac898ff` |
| Run plan | `1e964cb69ae2942aa8e0e15747294ad05406d1a0f042109e895b311f19f37135` |
| Raw comparison | `6da2a16a06a8fe250a78f464c6ffaf226b9ad4a9f041412763d78083be81121f` |
| Four-process audit | `f4a80644f30bbe87d9ed870ba02dd3cd0bc484cf12203d400b7b918ca4fd9fc5` |
| Fresh fixed-input replay | `63280cce97bd49f805d753ba32ad3ace477243dcab4a9bfd821e12c0953f22a1` |
