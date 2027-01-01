# Standalone camera memory comparison

**January 1, 2027 · Stage 1.5 design measurement**

## Question

How much memory do three staggered views add to the candidate front camera in a warmed standalone macOS simulator? The [editor study](surround-readiness-2027-01-01.md) recorded a host pressure warning in both trials. Replaying its packet journal through the model alone stayed at normal pressure. The standalone comparison tests the combined workload without a Unity editor in memory.

## What stays fixed

The [reproduction steps](../SCRIPT_RUNBOOK.md#standalone-camera-memory-comparison) build a separate Apple Silicon player in a disposable project. The editor takes the road, light, prefab optics and parked traffic from the same static exit rig used in the earlier work. It bakes the visible geometry into a new scene with 155 mesh renderers and 24 surrounding vehicles. The build excludes driving scripts from that scene. The standalone player uses Metal in graphics batch mode and manually renders a 1280 × 720 display proxy with a one-pixel readback. It does not control the desktop monitor.

- Both arms render a 640 × 480 front view at 24 Hz, with the same native worker, codec, JPEG quality, journal writer and separate MPS lane observer. Each front view runs through decoding, segmentation, the lane fit and confidence checks.
- The second arm creates three additional 320 × 240 cameras, renders one view every other tick and decodes each image. Each camera runs at 10 Hz. The front-only arm creates none of the additional cameras, render textures or readback destinations. The native codec's bounded pool is shared design overhead in both arms.
- The application, worker binary, model and monitoring inputs are checked between launches. Each process starts from scratch. A separate calibration requires two timely, matching lane results before the first exposure. Every exposure, including warmup, counts for age, loss and decoding.
- The order is front, four views, four views, front. Each run lasts 120 seconds. The first ten seconds are warmup. Memory deltas use the remaining 110 seconds. Compare the first pair and the reverse pair separately, then average the two differences. These two pairs support an engineering estimate only.
- Sample physical footprint about four times per second. Match each player sample with the nearest observer sample within 300 ms. Compute the combined peak from those sums. The host pressure and cumulative swap-out checks include startup and shutdown. Compilation runs separately.

## Limitations

The measurement covers rendering, GPU readback, camera compression, private packet recording, decoding and the existing front lane model. It does not include the driving bridge, full vehicle recorder, live feedback, dynamic traffic response, a surround vehicle detector or sensor fusion. Image age uses the 100 ms experiment diagnostic. The vehicle's 200 ms command deadline is unchanged. No part of this study counts as exit qualification.


## Measurements

The four-camera layout added **10.33 MiB (1.29%)** to combined median physical footprint. The comparable deltas were +10.21 MiB in the first pair and +10.45 MiB in reverse. Values below are MiB for memory and milliseconds for times. Front p99 measures image age through the lane result. Peak refers to the maximum observed in the measurement interval.

| Launch | Player median | Observer median | Combined median | Combined peak | Main thread p99 | Front p99 | Late / all images |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 · Front | 447.74 | 350.97 | 799.15 | 801.61 | 3.89 | 19.05 | 0 / 2,880 |
| 2 · Four | 457.60 | 351.45 | 809.36 | 820.10 | 4.54 | 17.56 | 0 / 6,480 |
| 3 · Four | 456.85 | 350.82 | 807.93 | 812.36 | 4.08 | 17.31 | 0 / 6,480 |
| 4 · Front | 447.94 | 349.14 | 797.48 | 800.44 | 4.01 | 19.70 | 0 / 2,880 |

The means of the two combined medians were 798.31 and 808.65 MiB. The median player contribution rose by 9.38 MiB and the observer by 1.08 MiB. The median of the time-aligned sum can differ from the sum of component medians. The paired peak increase averaged 15.20 MiB. Recording throughput rose from about 455 to 629 kB/s. A full driving recorder would have additional costs.

The player footprint changed by less than 0.4 MiB between the first and last fifth of each measured interval. The observer increased between 3.0 and 18.3 MiB. It retains per-image diagnostic rows for the journal audit. These short runs cannot establish long-term stability. A bounded streaming observer and a longer soak would test that risk.

## Checks and decision

- **Host memory.** All four player launches stayed at normal pressure. No additional swap-out pages were observed. Building the app separately peaked at 3,210 MiB in the editor with a pressure warning. The editor exited before any player comparison.
- **Frame delivery.** Every one of 18,720 images was decoded, including warmup. No lost, expired or replaced packets. All 11,520 front results had two lane lines. The maximum image age was 39.64 ms. The runs do not establish a speedup for the lane model.
- **Image agreement remains open.** The first front-only smoke caught an incorrect image filename key in the audit. The second smoke pair failed the bitwise reference check. Both attempts were retained. Independent standalone renders of the same static geometry had slightly different pixel values, even in the front-only control. The largest reference mean absolute error per channel was 0.0312 levels on the front and under 0.063 across all views on a 0–255 scale. Each launch passed the identical-image startup calibration. Live JPEGs and masks varied. Even the first baseline had 2,852 distinct front JPEGs and 2,026 distinct mask hashes in 2,880 exposures.
- **Interpretation.** Before the four-launch run we separated descriptive memory statistics from exact parity. For mismatching images the audit requires a mean absolute difference below 0.25 in every reference channel, the same build, geometry, model and duration, and retains the failed exact result. This is a scene-comparability screen only. The stricter aggregate check remains false. No driving gate changed.
- **Next.** Keep the small staggered layout for development. Isolate render variation with repeatable image inputs, then measure sustained player use with the real transport and vehicle recorder in an isolated shadow configuration. Stage 2 remains on hold.

## Local evidence

The saved process logs, original smoke attempts, observations, packet journals and per-arm results remain outside the checkout. Recomputing from the raw inputs reproduced the comparison exactly.

| Receipt | SHA-256 |
|---|---|
| Standalone build | `6c88b31a4fef07ef2f98fc7e37448422a2a9ecce9205d050675a20151b98edc5` |
| Measurement plan | `2f7ca2ed5a4a0160a30650b68f56a79882e30a3cb5e8996fc4fb4521c7e7c742` |
| Four-launch comparison | `e39da51fe68eecd2e54b5df3497ef71c56c41c2d3895f6e0fbf933c545008194` |
