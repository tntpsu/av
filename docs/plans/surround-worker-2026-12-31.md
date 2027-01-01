# Stage 1.5 · Camera processing off the main thread

**Scope.** An isolated development path for the [compute budget](surround-compute-budget-2026-12-31.md). Neither the driving player nor the protected capture and follow-up configurations load this code. Camera inference confers no command authority. Stage 2 remains on hold.

## What changed

A C# producer copies the completed RGBA readback to reusable staging storage. A native worker immediately takes ownership of a copy, converts bottom-up RGBA to a top-down JPEG using libjpeg-turbo, 4:2:0 at quality 85, and exposes it to a dedicated transfer thread. The producer never waits for a JPEG, a model output or a journal write. It still pays for render, GPU readback, memory copies and synchronization.

Each view has one pending slot and one completed slot. The worker handles the front camera first and then the oldest pending side or rear frame. A newer exposure replaces a queued older one. The native counters cover both kinds of replacement, expired frames, codec failures and retrievals. Reject malformed sizes, unknown views, duplicate or backward sequences, and future clocks. A 100 ms diagnostic age limit exercises stale-frame handling in this experiment. The observer flags results that finish too late. The existing vehicle feedback deadline and tracking rules remain unchanged.

The front model uses the checked-in segmentation checkpoint `0f248764299ab5b65d5db8b0acb3d07d88929d67bba312ac2cce3af1a641c261`, the base 256 × 512 network input, nearest-pair assignment and configured RANSAC. The bridge JPEG decoder, segmentation, mask conversion, lane fit and confidence run in the Python process. No fallback is allowed. The three auxiliary views stop at decoded RGB. We have no trained surround vehicle detector or fused camera and radar tracker yet.

## Paired producer replay

The measured C# process used Unity's Mono runtime with the seven saved static reference images available. The selected layouts used the front and three small auxiliary images. The Python process consumed framed packets through a local pipe, ran the front model on Apple MPS and wrote an unbuffered, length-delimited image journal. Each run verified the journal against the frame IDs, timestamps and JPEG digests. This comparison holds the encoder and quality fixed to isolate scheduling. Its timer starts at the available RGBA image and excludes rendering. A fresh C# process starts each trial. Rows report the worse of two nearest-rank p99s for eight seconds each, with reverse ordering in the second pass.

| Layout | JPEG placement | Producer p99 on active ticks | Front lane result p99 | Slowest lane result |
|---|---|---:|---:|---:|
| Front | Synchronous | 2.69 ms | 22.44 ms | 22.75 ms |
| Front | Worker | 0.41 ms | 22.75 ms | 24.53 ms |
| Front and three staggered | Synchronous | 2.59 ms | 22.55 ms | 23.09 ms |
| Front and three staggered | Worker | 0.44 ms | 21.28 ms | 21.75 ms |

All 2,496 timed frames arrived. All 1,536 front frames used segmentation and returned two fitted lines. Across worker modes, JPEG digests matched for each view and front segmentation masks matched exactly for the repeated scene. The four-camera worker reduced producer p99 by 83%. A separate shorter Python-producer experiment saw occasional slower model results with the worker. A lower producer time alone cannot establish a lower latency to a usable lane estimate.

An independent test replayed 29,920 degraded synthetic radar packets through packet parsing, association and tracking. Its p99 was 0.28 ms with a maximum of 8.67 ms. It used no camera matches. Adding that timing to the camera measurement would conflate unrelated worlds and clocks.

## Private Unity measurement with concurrent front inference

Unity 6000.4.1f1, Apple M4 Pro, Metal, quality 0. Same seven reference frame digests, same scene and display proxy, same scheduling and two-pass protocol as the initial screen. No Play Mode, physics, HTTP bridge, commands or qualifying recordings. The driver and model run in separate processes. The transfer thread writes a bounded experiment journal and the live observer polls it every 0.5 ms. This gives measured local transfer and decode times. Production transport, traffic simulation, tracking handoff, HDF5 contention and actuator feedback still require a separate test.

Each trial included one second of warmup and eight timed seconds. The producer time is measured from the start of the render through the final handoff. The front result clock starts immediately before the first draw in that tick and ends after mask conversion, lane fitting and diagnostics. It includes scheduling delays in the pipeline, and excludes the wait for the next controller tick. All p99 columns use the worse repetition. Front and auxiliary coverage is counted per requested frame.

| Additional 10 Hz views | Producer p99 | Producer maximum | Front ready p99 | Front maximum | Timed frames decoded |
|---|---:|---:|---:|---:|---:|
| None | 5.33 ms | 6.32 ms | 22.24 ms | 23.41 ms | 384 / 384 |
| Right 320 × 240 | 2.95 ms | 7.14 ms | 20.79 ms | 20.94 ms | 544 / 544 |
| Flanks 320 × 240 | 3.78 ms | 5.65 ms | 19.31 ms | 20.91 ms | 704 / 704 |
| Three 320 × 240 staggered | 2.86 ms | 3.93 ms | 18.04 ms | 19.50 ms | 864 / 864 |
| Three 320 × 240 concurrent | 4.50 ms | 7.68 ms | 24.12 ms | 24.83 ms | 864 / 864 |
| Three 640 × 480 staggered | 3.75 ms | 5.51 ms | 19.21 ms | 19.63 ms | 864 / 864 |

- Every one of 5,760 timed ticks met the 8.33 ms producer screen and the 16.67 ms full-frame bound, including start delay for the latter. All 4,224 timed images were fresh under the 100 ms diagnostic and all 2,304 front model calls returned both lines. All timed front mask digests matched the paired worker replay. A repeated fixed image provides a latency and parity check only. The low baseline sample size and changing host load preclude ranking small differences between layouts.
- For the small staggered triple, the worse per-pass front p99s included 0.72 ms JPEG, 1.21 ms decode, 9.53 ms mask inference including preprocessing and GPU readback, and 2.52 ms of lane fit and checks. Percentiles belong to different frames and do not sum to an end-to-end percentile.
- **Two startup misses.** All 4,752 native packets arrived, including 528 warmup packets. The first front result took 155.96 ms, of which 134.50 ms was detection. The next front image was already 122.71 ms old and was skipped. Both exceeded the replay age criterion. No native replacements, encoder errors or expirations occurred. This is distinct from an integrated command expiration.
- **Memory still needs a budget.** The host reported pressure level 2 and 70,972 additional swap-out pages, about 1.08 GiB at 16 KiB per page. The editor alone used about 3.14 GiB during the small staggered trials. Swap is host-wide. The evidence cannot assign it to a particular process. Compare a warmed player with and without the worker and with equivalent recording. Check fixed buffers, torch allocations and sustained pressure before claiming capacity.
- **Decision.** The small staggered layout cleared the initial timed screen. Retain it as the first candidate for further testing. The replay controls isolate the threading change. Comparing directly to the earlier Unity JPEG timings also changes codec, workload, import state and transfer, so it cannot isolate causality. Resolve cold readiness and memory first. Require real transport, recorder and current-speed integrated shadow evidence with the existing gates before any driving change. The original 200 ms command deadline and qualification remain unchanged.

## Evidence

The [runbook](../SCRIPT_RUNBOOK.md#camera-worker-and-perception-measurements) gives the entry points. Experiment folders and raw journals stay local. The source, measured library and checkpoint hashes in the respective receipts must agree. The private editor ran with the host initially ineligible for the scheduled campaign. A watchdog monitored display changes, capture state, the nightly lock and memory pressure throughout. No changes were made to the registered profile or launcher.

| Receipt or raw evidence | SHA-256 |
|---|---|
| Paired C# summary | `01898c0f9dc5f588d89b4c444216733bb88aae48e1905fa893381849cb4b285e` |
| Unity producer audit | `5f00629f048f67b9f1fa8000fdb1096769dfd3182ebc64865d1eb895fce28321` |
| Live observer summary | `1a2c5b730862d0514ab7a17507fd5b39e84090e3dc44689b81810c95ca312bd7` |
| Native packets | `2136718ae87fcdbdfadbfb7c6cbccd590eaf97d63e148cc0d5e44bab3d61f903` |
| Observations | `4b80742d6773a9ae0d6edffa41b6c8c9cf5fd540b70de21dbdc2c526cfa3703a` |
| Raw Unity ticks | `88b9c43fa56b42edf7ee1cc4c6d255618c31c29a43d8656373b27af6cf736659` |
