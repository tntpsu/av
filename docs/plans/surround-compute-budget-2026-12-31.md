# Stage 1.5 · Surround camera compute budget

**Purpose.** Determine what the existing Mac can sustain before adding cameras to the driving player. This milestone sits between the radar prototype and Stage 2. It cannot give a vehicle permission to maneuver. The registered B05 qualification, camera feedback path and scheduled two-hop run remain unchanged.

**Follow-up.** See the [native worker and camera-to-lane measurements](surround-worker-2026-12-31.md) for the next experiment. The initial screen and its predeclared criteria below remain the reference.

## Entry measurements and decision rule

The two C37 development drives on December 31 used one front perception path. Average whole-host CPU load was 28.2% and 28.5%. GPU utilization reached 96% and 73%. The 99th percentiles of image-to-command time were 116.14 and 117.61 ms. The maxima were 162.47 and 155.54 ms, with zero expirations. The tightest observed margin to the 200 ms deadline was 37.53 ms. That margin is a historical observation. It is unavailable as a guaranteed per-camera allocation.

1. **Render and readback screen.** Use a private Unity Editor copy in graphics batch mode without a player, traffic control, HTTP or qualification input. Time a 1280 × 720 offscreen display proxy every 60 Hz tick plus the prefab's 640 × 480 front render at a nominal 24 Hz (near the observed 23 rows/s). Add right, then left, then rear at 10 Hz each. Start at 320 × 240, compare simultaneous requests and evenly staggered requests, and include a 640 × 480 stress arm. Repeat in reverse order. Use the same fixed highway view and actor geometry. Include a fenced GPU readback to measure completed work. Report every overrun, including the baseline. This deliberately differs from the live double-buffered asynchronous pipeline.
2. **Provisional selection.** A 60 Hz frame lasts 16.67 ms. Reserve half for other work in this initial screen. Advance the lowest-cost full-coverage configuration to a separate instrumented prototype only if both repetitions complete every requested view, p99 fenced work stays within 8.33 ms, and no measured tick exceeds 16.67 ms. If none passes, measure the failed condition, reduce concurrent work or change scheduling and repeat with an independent run. These are engineering screening criteria, independent of the registered driving gates. Quality and coverage still need their own evidence.
3. **Processing and transfer.** Measure CPU image conditioning on the actual readback format. Bound pending work per sensor to the latest exposure, count overwrites, and reject stale frames. Profile detection, transfer, tracking, recorder queue and storage separately when a vehicle detector is available. Test single and batched inference, including competition with lane inference. Do not infer a detector budget from lane segmentation time. Log camera age through receipt, fusion and each affected command. Never delay steering to wait for auxiliary work.
4. **Integrated shadow gate before Stage 2 capture.** Use an isolated, disabled-by-default candidate outside protected windows. Compare interleaved, matched baseline and added-view runs with the front image path, command rate, controller, recorder and scene fixed. Include opening, rear threat, sustained rendering, thermal load and sensor failure. Require the original 200 ms feedback bound with zero expired commands or sampled fallback, all original render, availability, source, uncertainty and motion gates, and complete command journals. Preserve every failure. Compare latency tails per stage and check queue depths, frame ages, drops, resident memory, swap activity, GPU peaks and storage reserve. Hold if regression or headroom is unresolved. A static render pass alone never authorizes a driving change.

Keep source hashes, workload, raw samples, failed attempts, derived results and acquisition status. No live qualification, retraining, new schedule or permanent player setting belongs to this screen.

## December 31 measurements

**Hold Stage 2.** Both staggered triples cleared the render and readback screen. The concurrent triple missed. With texture upload and JPEG included, even the front baseline exceeded the reserve. The next experiment should isolate how long the main thread waits for processing. No change to the front camera, driving speed, player settings or feedback thresholds follows from these data.

### Workload and accounting

Source `56331ad798ab42b874f8f75b4616426bbd0de4a3` plus the isolated [probe](../../tools/benchmarks/SurroundBudgetCLI.cs). Unity 6000.4.1f1, Metal, Apple M4 Pro, quality index 0 and front vertical field of view 84.93°. Both matrices used the same warmed private project, separate editor processes, a 300 m station on the heavy exit approach, and 24 stationary car visuals. Auxiliary yaw angles were +75°, −75° and 180°. The seven reference frames matched byte for byte between matrices. The editor CPU clock was converted using the acquisition Mac's 125/3 ns per Mach tick and checked against a 100 ms process CPU interval. This clock scale was recorded on the same Mac after the paired trials. The reusable launcher records it at acquisition. This fixed view tests cost. Occlusions, camera calibration and useful detection range remain open.

Each row contains two eight-second repetitions in opposite order, 480 timed ticks each, with a separate second of warmup before each. Every tick includes a display proxy with a one-pixel fence. Each repetition captured 192 front frames and 80 of each requested additional view. The three staggered sensors use ticks 0, 2 and 4 in six. The flank pair uses 0 and 3. The concurrent triple uses tick 0. The front sensor uses 0 and 2 in five. A new time origin each second lets the editor retire readbacks between blocks. This design measures paced blocks, with no continuous throughput claim.

Every scheduled view completed across 11,520 timed ticks. For each workload, p99 uses nearest rank separately per repetition. Mean, peak and counts pool both repetitions. Over half and over full count tick work above 8.333… and 16.666… ms respectively. Late counts include start delay plus work above one frame. CPU is the monitored editor's user and system time as a fraction of one core, averaged over timed sample intervals. Values include all its threads. These measurements exclude traffic simulation, the actual display, networking, inference, planning and recording.

### Render through completed readback

| Added views at 10 Hz each | Mean ms | p99 A / B ms | Peak ms | Over half | Over full | Late | CPU cores |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 3.48 | 5.94 / 5.78 | 10.08 | 1 | 0 | 0 | 0.284 |
| Right 320 × 240 | 3.56 | 5.84 / 6.47 | 12.15 | 1 | 0 | 0 | 0.292 |
| Flanks 320 × 240 | 3.71 | 6.58 / 6.30 | 7.06 | 0 | 0 | 0 | 0.310 |
| Three 320 × 240 staggered | 3.83 | 7.69 / 7.56 | 8.38 | 2 | 0 | 0 | 0.323 |
| Three 320 × 240 concurrent | 3.71 | 8.87 / 9.17 | 10.35 | 23 | 0 | 0 | 0.316 |
| Three 640 × 480 staggered | 3.61 | 7.79 / 7.34 | 8.81 | 2 | 0 | 0 | 0.314 |

### Render, readback, texture upload and synchronous JPEG

Repeated the same sequence with the [camera capture](../../unity/AVSimulation/Assets/Scripts/CameraCapture.cs) operations `LoadRawTextureData`, `Apply` and `EncodeToJPG(85)` after completion. This stresses serial execution. Encoded rates use the static images, excluding packet overhead.

| Added views at 10 Hz each | Mean ms | p99 A / B ms | Peak ms | Over half | Over full | Late | CPU cores | JPEG kB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| None | 4.48 | 10.67 / 11.12 | 20.19 | 210 | 3 | 3 | 0.349 | 432 |
| Right 320 × 240 | 3.98 | 10.70 / 11.19 | 17.34 | 113 | 1 | 1 | 0.318 | 487 |
| Flanks 320 × 240 | 4.29 | 11.57 / 11.44 | 12.04 | 116 | 0 | 0 | 0.353 | 539 |
| Three 320 × 240 staggered | 4.42 | 12.24 / 12.17 | 13.22 | 95 | 0 | 0 | 0.370 | 604 |
| Three 320 × 240 concurrent | 4.21 | 14.91 / 14.85 | 16.62 | 86 | 0 | 7 | 0.349 | 604 |
| Three 640 × 480 staggered | 4.73 | 10.22 / 11.52 | 23.20 | 129 | 1 | 1 | 0.374 | 894 |

Front-only upload and encoding cost 4.27 ms on average when scheduled in the baseline. Within the small staggered trial, a single auxiliary frame without a simultaneous front exposure cost 1.05–1.07 ms of upload and encoding. In the concurrent trial, processing all four images together averaged 6.03 ms for this step alone. Total frame times vary by run. Lower means in some heavier workloads and the baseline spikes make small cost differences unreliable.

### Limits and next decision

- The editor peaked around 2.51 GiB of physical footprint during timed work. No increase in host swap-out counters occurred during either process. Memory pressure reached level 2 during the JPEG test. Host CPU averages by configuration ranged from 9.2% to 20.5%. Sampled GPU load read zero on 732 of 739 samples despite successful rendering. Treat this counter as inconclusive for these short bursts. Recover GPU timings in the integrated prototype.
- The small staggered triple is the first scheduling candidate for further development. It moved the same estimated 604 kB/s as the concurrent layout, with lower worst-repeat p99 and zero late ticks. Raw auxiliary RGBA alone would require 9.216 MB/s at 320 × 240 and 36.864 MB/s at 640 × 480. Check actual traffic, frame age, transport and storage before selecting a format. Do not assume small images resolve distant vehicles.
- Next compare serial processing with a bounded handoff to an independent worker, first with the unchanged front workload and then the small staggered triple. Preserve timestamps, count overwrites and measure time to a usable result as well as thread time. Repeat the budget test under stable memory pressure. Profile detector, tracking and recorder work before integrated validation. Speed targets and qualification remain separate.
- Early pilot attempts exposed an incorrect heading, domain reloads and automatic editor playback. The final matrices excluded the autoplay script in a disposable copy, verified road-relative heading and returned to Unity between blocks. Only the two completed eight-second-per-arm matrices count here. One isolated pilot entered Play Mode automatically and aborted before timing. A separate one-second-per-layout check of the reusable launcher then reproduced all seven frame hashes in a fresh project. See the [runbook](../SCRIPT_RUNBOOK.md#surround-camera-compute-budget) and [offline auditor](../../tools/benchmarks/surround_budget.py).

| Local evidence | SHA-256 |
|---|---|
| Render ticks | `beb18d787129c5920b4158f445e36abbda1ed9146ded4fff0dc77aabce32d6bd` |
| Render host | `642229ffec4721395ca49d56b79adb96bf604da8d0cce8100d643bea330d3069` |
| JPEG ticks | `c11de3ddbb2d079bbe40f72ea233e5e6fd5b40a7765f2474b76d0690f41831b9` |
| JPEG host | `e2380debceab32abe259e7acf399c49843bbb3a7fbf67f0bb7f5a0699c4aaf6c` |
