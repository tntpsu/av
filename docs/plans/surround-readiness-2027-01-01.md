# Camera startup and memory checks

**Scope.** Stage 1.5 development, separate from the registered exit player. Follow the [worker runbook](../SCRIPT_RUNBOOK.md#camera-worker-and-perception-measurements). A passing static screen does not establish integrated driving readiness.

## Evidence behind the change

The [previous worker run](surround-worker-2026-12-31.md) delivered the timed images but missed the age target on the first two startup exposures. The first model call took 134.50 ms. Its result arrived at 155.96 ms. The next front image was already 122.71 ms old. Host swap-out traffic grew by 70,972 pages during the run. That counter includes all processes on the Mac. It cannot identify a leak or assign all the swap traffic to this benchmark.

## Startup sequence

1. Import a disposable Unity project with automatic playback excluded. Exit the import process. Preserve its log, memory samples and exit codes. Reopen the warmed project in a fresh editor process. Load the segmentation model only after the importer exits.
2. Render calibration views, then pause before the first packet. Ask the separate observer to start using a fresh per-run token. The observer uses the exact native codec and decoder, segmentation checkpoint, mask extraction and lane fit on a calibration copy of the generated front view. It does not add calibration results to the measurement stream.
3. Retain every attempt, including the cold call. Require two consecutive valid, identical mask digests, both lane lines, finite confidence and less than 100 ms each. Limit calibration to six attempts. This fixed-scene consistency check only applies to a repeated calibration image. No fallback can signal readiness. Fail on timeout, wrong token, observer failure or a packet stream that has already started.
4. Start the original frame sequence. Include all warmup frames in the freshness check, preserve their separate counts and verify the journal and mask identity. The observer cannot issue commands. The 100 ms image-age diagnostic and 200 ms vehicle feedback deadline retain separate meanings.

## Memory accounting

The native observer starts after import, once the editor has prepared the capture rig. Metadata hashing now uses 256 KiB chunks and the observer writes JSON incrementally. The managed replay avoids retaining an extra Python copy of all seven raw reference frames. The frame rates, resolution, codec quality, traffic layout and driving thresholds are unchanged.

Use separate import, editor and observer process samples. Report peak physical footprint for each PID. Do not add peaks recorded at different times. Count the host-wide swap counter once across all phases, including the restart gap. A clean memory screen requires normal pressure throughout and no additional swap-out traffic. Missing or discontinuous monitoring is an invalid measurement. A pressure warning or swap activity holds the screen and calls for an isolated repeat under comparable load. A single clean run does not establish long-duration memory behavior.

## Results on January 1

The overnight scheduler had already completed two cases and was waiting for its next eligible window. Both private editor runs ended with the registered display and scheduler state unchanged. They used the identical worker binary, segmentation checkpoint, track, seven distinct reference images, six static layouts in both orders and eight timed seconds plus one warmup second per block. The second run also released unused setup assets before starting the observer and used seven persistent readback buffers totaling 5.57 MiB. Each buffer remains reserved through GPU completion and the synchronous handoff to worker-owned storage.

| Metric | Original worker | Separate import and startup check | Also reuse readbacks and release setup assets |
|---|---:|---:|---:|
| Front image age at first result, ms | 155.96 | 16.58 | 17.37 |
| Late images including warmup | 2 | 0 | 0 |
| Peak Unity capture process, MiB | 3,218.8 | 2,473.9 | 2,380.1 |
| Peak separate importer, MiB | Combined | 3,426.5 | 3,259.6 |
| Peak separate lane observer, MiB | Unmeasured | 351.9 | 353.7 |
| Additional host swap-out pages | 70,972 | 0 | 0 |
| Maximum host pressure | Warning | Warning | Warning |
| Worst repeat p99 for staggered rig on main thread, ms | 2.86 | 2.95 | 3.06 |
| Worst repeat p99 for staggered front result, ms | 18.04 | 18.39 | 18.96 |

**Startup cleared this static test.** The first calibration series took 136.11, 10.48 and 9.74 ms. The second took 132.86, 10.51 and 10.11 ms. Cold initialization remains visible and happens before any measured exposure. Per run, all 528 warmup and 4,224 timed images decoded below 100 ms. Peak age across all images was 34.95 and 26.25 ms respectively. All 2,592 front results per run had both lines and matched the calibration and previous mask. Auxiliary images stop at decode. No packets were dropped, replaced or expired. A separate short C# replay using the same codec and GPU model delivered all 54 warmup and 312 timed images in serial and worker comparisons.

**Memory remains open.** With pooled readbacks the capture editor peaked 839 MiB lower than the original worker run. The importer still peaked higher than that original process, but exited before the model loaded. No swap-out counter increased during either new run. The first editor recorded 233 warning samples of 465 starting about 58 seconds after launch. The second recorded 112 of 462 starting about 89 seconds after launch, after both high-resolution blocks. The warning persisted during the return to the front baseline. This shared-host signal and two sequential runs cannot establish a leak, a causal effect size or long-duration capacity.

**Layout choice.** Keep the small staggered triple as the experimental candidate. With pooled buffers the concurrent small triple reached 11.45 ms main-thread p99, exceeding the 8.33 ms reserve target. All six layouts remained within 16.67 ms maximum measured main-thread work. These are paced editor blocks. They exclude the real vehicle transport, recorder, surround vehicle detection, fusion and command feedback.

## Isolating the remaining memory warning

As a separate control, replay the second journal at the original pickup intervals with Unity closed. Shift the clock once, keep all measured worker delays and verify all original packet identities, times and JPEG bytes after replay. The calibration still exercises the real codec and front model. The replay does no new rendering, producer work or vehicle control.

All 4,752 packets matched, all masks agreed and there were zero stale results. The Python process peaked at 361.6 MiB over 419 samples, with zero warning samples and no new swap-out pages. The observer alone did not reproduce the warning. It does not follow that Unity alone caused it. Available memory, the editor and graphics workload all differ between these measurements.

**Decision.** Keep Stage 2 on hold. Next compare a warmed standalone development player against the same player with the staggered worker enabled, holding traffic, recording and front camera settings fixed. Measure shared pressure and per-process footprint over a sustained interval, including return to the baseline. Require normal pressure, no swap increase and the [integrated shadow checks](surround-compute-budget-2026-12-31.md) before promotion. Do this separately from registered qualification.

## Reproducibility

The [runbook](../SCRIPT_RUNBOOK.md#camera-worker-and-perception-measurements) covers acquisition, replay and the monitor. Both Unity runs were independently re-audited, including all 31 input hashes per run. Raw journals and receipts stay local. The first run used the pinned pre-pooling acquisition source. The second used the pooled source in this change.

| Local receipt | SHA-256 |
|---|---|
| First Unity audit | `49cef8a89cd4faa7e7ca5319791db76893b08af351df519d3311a20e90ad00bb` |
| First readiness | `c621df21c6ba513db4f30f8a0903ad1df1ba8a02d2ac1ce2f33123bde18a453e` |
| Pooled Unity audit | `7d5d33e2e6a06dcfc3928da3135109881b45a1359e3cd854fb0c7a347a8947c8` |
| Pooled readiness | `54932ab0f04b7a7e5d1fa79572d9954550abce1dc122f24a45de452087f5d92e` |
| Short C# replay summary | `dfac618d5a5fb2f27f9746fed0913036a1ec9527be19b29576630662fa8bf277` |
| Observer-only control | `a0117c2362be025577fb58338b48a33a7b09a7e0faace7205488d753ebfbf26c` |
| Observer-only memory samples | `793c5a8a274860e9bc3d7f9b0fce8f91350c73e3ff3ba600ad6843258a6b1d76` |
