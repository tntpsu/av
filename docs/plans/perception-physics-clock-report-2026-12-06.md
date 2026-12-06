# Direct physics clocks and native motion shadow — 2026-12-06

The image and vehicle physics epochs are now directly recorded, validated and used by an offline research observer. **Runtime steering is still `lane_model`.** No camera-led control, model retraining or exit-ramp implementation is claimed. CNN weights, configuration, control laws and scoring thresholds are unchanged; source-isolation proof removes one recording keyword from the orchestrator AST and two metadata-only CarController lines to recover the exact baseline.

## Clock contract and first-attempt evidence

`PhysicsClockTrace.cs` snapshots double simulation/physics times, the actual fixed step, image identity, Unity frame and explicit pose-mode flags. The camera snapshot is taken before Render and carried unchanged through GPU readback, pending upload, multipart decoding, raw/JSON/packet selection and HDF flushes. Vehicle state has an independent snapshot. Interpolated/detached/kinematic/GT-motion/FixedUpdate-callback poses remain unavailable; missing historical metadata is never reconstructed by flooring a float render time.

Unity documents the last fixed-update timestamp and frame-time semantics in [fixedTimeAsDouble](https://docs.unity3d.com/6000.4/Documentation/ScriptReference/Time-fixedTimeAsDouble.html), [timeAsDouble](https://docs.unity3d.com/6000.4/Documentation/ScriptReference/Time-timeAsDouble.html) and [inFixedTimeStep](https://docs.unity3d.com/6000.4/Documentation/ScriptReference/Time-inFixedTimeStep.html). Supported pose mode is our explicit inference from callback phase, direct body attachment and interpolation settings; this does not certify every sensor or the physics integrator.

The original campaign stopped after its first highway-awake cell: baseline driving passed, but all 1,306 camera clock strings were empty. The Form handler omitted the decoder argument. That failed recording/verdict is retained unchanged. A real multipart-ASGI regression exercises the previously missed boundary; the corrected revision was frozen into a new campaign with identical gates.

All six corrected first attempts PASS; 7,728 selected images and their vehicle rows have matching, monotonic supported physics epochs, pose age no more than the actual fixed step + 1 microsecond, minimum scored layer 96.9337, lane delivery >= 99%, measured lane accuracy coverage >= 95%, no collision/e-stop/lint FAIL and no physical wake in any asleep cell. Every WARN remains in the canonical JSON. These ages describe pose phase, **not capture-to-command age**.

| Road | Display | Image/vehicle direct epochs | Minimum scored layer |
|---|---|---:|---:|
| highway_65 | awake | 1303 / 1303 | 99.8378 |
| hairpin_15 | awake | 1302 / 1302 | 96.9337 |
| hill_highway | awake | 1324 / 1324 | 98.3884 |
| highway_65 | asleep | 1262 / 1262 | 99.8717 |
| hairpin_15 | asleep | 1263 / 1263 | 97.0199 |
| hill_highway | asleep | 1274 / 1274 | 98.6942 |

## Native observer development replay

Only after all live Unity runs stopped, the pinned offline adapter evaluated every speed > 2 m/s, lane-change-state=`keep` frame. A causal own-sensor anchor must be available by the processing row and no later than the image physics epoch. Static map context uses explicit plan-view/surface conversion. Current priors, geometry bounds and controller lead/noise settings are unchanged. Repeated physics-pose images are counted and not fused as independent new observations.

The estimator reads boundary pixels, held own speed/gyro/wheel, yaw-free gravity and assisted map context. Global position/body/course are first used afterward by the grader. Exact recorded physics matches and sparse interpolation are labeled separately, with bracket spans; no edge is censored merely because a guessed 20 ms grid is ambiguous. Sparse truth, sensor holding, world-up gyro projection and map-aligned station propagation still limit interpretation.

| Road | Display | States / eligible | Position abs p95 (m) | Body / course abs p95 (deg) | Provisional budget states |
|---|---|---:|---:|---:|---:|
| highway_65 | awake | 1274 / 1274 | 0.0126 | 0.1124 / 0.2195 | 17 |
| hairpin_15 | awake | 1274 / 1274 | 0.0304 | 0.4199 / 0.5598 | 289 |
| hill_highway | awake | 1295 / 1295 | 0.0200 | 0.1292 / 0.3799 | 15 |
| highway_65 | asleep | 1235 / 1235 | 0.0119 | 0.1110 / 0.2098 | 18 |
| hairpin_15 | asleep | 1236 / 1236 | 0.0367 | 0.4605 / 0.6471 | 256 |
| hill_highway | asleep | 1247 / 1247 | 0.0189 | 0.1268 / 0.3916 | 16 |

Only 611 of 7,561 states (8.08%) meet the unchanged provisional 0.30 m clearance-uncertainty budget. This is an open uncertainty gate, despite small development errors and 100% development 3-sigma coverage. The prior was neither reduced nor relabeled as calibrated.

At 100 ms, per-drive prediction position abs p95 was 1.43–3.83 cm and course abs p95 0.147–0.712 degrees, with unsupported truth brackets retained as censored. These use the same development grader limitations.

The canonical shadow JSON retains 20/50/100 ms prediction summaries, unavailable denominators, all source/input hashes and full-artifact hashes. Provisional 3-sigma coverage and clearance-budget counts are development measurements, not independent covariance calibration. No values were tuned to these errors. Five geometry poison/positive-image cases and causal/future-sample/grader-boundary controls pass.

## Gates still open and order

Next establish generic command identity and Unity input-application epoch across every writer, then bound motion/sensor-hold uncertainty against independent evidence and maintain origin/target/boundary identity through maneuver/abort/return. Only afterward wire the shared opt-in reference into LMPC camera/inter-frame, Stanley, PP/NMPC and live blend/confidence/stale/behavior consumers, with source-poison proofs, paired closed-loop comparisons and full 39 × 2 qualification. The default remains assisted until those gates pass. O4 follows with varying lane topology, route-required lane selection before the gore, exit traffic and on-ramp merge qualification in both regimes.

Validation: 101 focused tests; full 6,684 passed / 16 skipped / 8 xfailed (99.03 s); isolated 4 passed + existing 1 XPASS (4.29 s); Unity build succeeded. Current-head hosted CI must be checked after push. The preceding CI repair was independently green on `1971a7f` (run 241); it does not qualify this new commit.

Canonical evidence: `data/reports/perception_physics_clock_validation_2026-12-06.json` and `data/reports/perception_physics_motion_shadow_2026-12-06.json`. Scratch recordings stay outside the production pool/history. Full local artifacts are under `perception-physics-clock-corrected-20261206` in the active Codex workspace; original failed campaign is its sibling.
