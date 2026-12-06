# Direct capture clocks and causal lane geometry

**Status:** capture provenance passes all four prospective cells; causal geometry replay is development evidence. Steering remains on the validated map/Unity-assisted baseline. CNN, decoder, fit settings, speeds and scoring are unchanged. This does not qualify camera-led control.

## Capture provenance gate

The first attempts at highway_65 and hairpin_15 each passed awake and asleep: 5,163/5,163 stored images carry valid, monotonic simulation capture times with matching selected/source frame IDs. The minimum scored layer was 96.923 (rounded); zero collisions, emergency stops or lint FAILs. Both asleep cases have no physical display-on event. Hairpin retains its throttle-band and map-odometer WARNs. No retry or rebucketing occurred. Full camera and normal default model 0f248... were verified; scratch captures were not published to production history.

| Track | Display | Images | Capture minus vehicle time: min / median / max (ms) |
|---|---|---:|---:|
| highway_65 | awake | 1,306 | −155.57 / −33.33 / −16.65 |
| hairpin_15 | awake | 1,309 | −66.70 / −33.33 / −16.66 |
| highway_65 | asleep | 1,280 | −130.21 / −50.50 / −16.66 |
| hairpin_15 | asleep | 1,268 | −67.68 / −50.58 / −16.66 |

Negative values mean that the selected image is older than the vehicle state. These are **not** capture-to-command ages. The previous replay's vehicle-time proxy cannot be relabeled as a verified capture epoch.

Prospective gate: [capture validation plan](perception-capture-clock-validation-2026-12-06.md). Canonical result: `data/reports/perception_capture_clock_validation_2026-12-06.json`, including source-plan, raw-recording and display/power artifact hashes. The original detailed verdict/logs remain under the capture-clock workspace. Tested runtime commit is `6416e15`.

## Causal geometry adapter

`perception/capture_context.py` accepts typed sensor anchors and static map points. `tools/analyze/analyze_capture_lane_geometry.py` is an offline consumer. Historical geometry/motion producers and evidence remain unchanged.

For each selected image the adapter:

1. Requires direct image-bound metadata and stored-image availability; historical missing fields and invalid identities have no fallback.
2. Selects the latest sensor sample at or before capture time, restricted to rows already available by the recording row. It uses the declared planner map station, scalar speed, planned lane and yaw-free simulated gravity. No global yaw, perfect lane offset, GT course or synthetic world-velocity vector enters the estimate.
3. Advances the map anchor with horizontal scalar speed under an explicit map-aligned-motion assumption, holds gravity, and records sensor age. The existing 0.2 s research hold cap is unchanged. The remaining physics phase uncertainty is up to 20 ms; fixed ride height and ideal gravity remain assistance.
4. Converts cumulative plan-view station to cumulative 3D surface station from the same static map samples before sampling paint geometry. A synthetic graded/changing-heading path verifies the conversion and roundtrip. RoadMarkings' surface distance is never silently treated as the planner's horizontal distance.
5. Fits the unchanged raw-point geometry model and retains every failed/unavailable row. Grader pose/heading truth is consumed only after every estimate is complete.

The map localization is still privileged simulation assistance. Station propagation does not use measured course or lane-offset correction. This is a declared approximation for lane-keeping development, not a sensor-derived localization result or maneuver-association solution.

## Four-source replay

All **5,049/5,049** moving/keep attempts returned geometry estimates, with no optimizer failure or lane-keeping bound hit. No inference retraining or setting change was selected against these results.

| Track | Display | Attempts | Graded / physics-edge censored | Lateral error abs p95 | World body-heading error abs p95 |
|---|---|---:|---:|---:|---:|
| highway_65 | awake | 1,276 | 1,114 / 162 | 1.96 cm | 0.213° |
| hairpin_15 | awake | 1,279 | 1,084 / 195 | 3.31 cm | 0.409° |
| highway_65 | asleep | 1,253 | 1,120 / 133 | 1.83 cm | 0.207° |
| hairpin_15 | asleep | 1,241 | 1,097 / 144 | 3.17 cm | 0.405° |

Truth grading uses the existing `tools/pose_clock.py` physics-step evidence. Capture epochs within 1 ms of a physics-step edge are explicitly ambiguous: **634/5,049** are retained as censored, not passed. The other **4,415** grades interpolate supported sparse pose brackets at the inferred capture physics epoch. Per-frame brackets and pose/body spans remain recorded. These interpolated development grades do not establish exact capture-pose accuracy or meet a full feedback-coverage gate. The report separates global body yaw from a road-frame tangent; course and command-time prediction are not graded by this geometry-only replay.

Canonical development result: `data/reports/perception_capture_geometry_development_2026-12-06.json`. It pins the prospective policy, source hashes, recording hashes and four full per-frame workspace reports. This is a development cohort, not a held-out controller qualification matrix.

## Diagnostics and verification

The new PhilViz invariant `selected_camera_capture_clock` uses the same strict reader. It FAILs contradictory valid claims, source-ID mismatches, clock resets or partial contracts; explicitly unknown metadata WARNs; historical recordings with no direct fields SKIP. It verifies capture provenance and makes no sensor-alignment or command-age claim. The collection's original strict 100% metadata gate remains unchanged.

New mechanism checks: 21 passed. Five source-poison/positive-control scenes show that forbidden truth changes do not affect the candidate, while a known 0.2 m displacement in image evidence changes the fitted offset by 0.2 m. Tests also cover causal availability, yaw-free gravity, grade distance conversion, stale/future anchors, explicit unsupported clocks, and physics-edge grading. An initial import collection error and six synthetic fixture errors are preserved in the workspace; they are not successful test attempts. The fixtures were corrected before replay; no candidate thresholds were relaxed. The first complete regression also exposed a stale MCAP-export assertion expecting 44 diagnostics after adding the 45th. Its replacement checks registry completeness, unique IDs and explicit export of the clock diagnostic; it passed before the final complete rerun. The original failed suite log remains preserved.

Full non-timing regression: 6601 passed, 17 skipped, 8 xfailed, 151179 warnings in 160.27s (0:02:40). Isolated solve-timing pass: 4 passed, 6626 deselected, 1 xpassed, 174 warnings in 4.69s. All changed files pass `git diff --check`; no scoring ruler or baseline was re-frozen.

## Next gate

The motion observer still uses its historical proxy-time replay. Move it onto the direct capture clock and causal sensor history; establish the exact capture-pose/sensor epoch and capture-to-command age rather than guessing offsets. Calibrate uncertainty with coverage and clearance consequences, preserve body/course separation and the identified lead, then qualify persistent origin/target/boundary association. Only then activate and test the shared reference adapter across every steering writer. No CNN retraining is indicated by this increment, and no closed-loop camera-feedback promotion occurred.
