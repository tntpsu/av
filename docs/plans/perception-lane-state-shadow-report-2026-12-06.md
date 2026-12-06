# Lane-state motion observer: research shadow result

**Later follow-up:** [direct capture clocks and causal geometry](perception-capture-alignment-report-2026-12-06.md) now have separate fresh evidence. This historical motion replay retains its unverified proxy-time contract and numbers; it has not been silently retimed or requalified.

**Updated:** 2026-12-06. **Status:** offline/shadow implementation and development replay complete; live feedback qualification NOT MET. The validated map/Unity controller, CNN weights, speeds and scorer remain unchanged. No Unity drive or steering promotion was performed for this packet.

Phase0 checkpoint `e5a83b5` and its required fix-log commit `4ac9423` are pushed and verified on GitHub. The motion implementation is committed as `f234ea3`, included in the current authorized push. This work follows [the master plan](perception-led-lane-feedback-master-plan-2026-12-05.md) and [the Phase0 source/geometry audit](perception-lane-feedback-phase0-audit-2026-12-06.md).

## What is implemented

`perception/lane_state.py` introduces typed image observations, motion samples and state/results. A three-state observer estimates road-relative lateral offset, global body heading and body lateral velocity. It reports body heading and direction of travel separately, observation frame/time/age, uncertainty, source assistance and freshness. Every result is explicitly `qualified_for_control: false`.

Prediction combines the existing identified neutral bicycle constants with measured simulated yaw rate and the car's own actual wheel angle. Global body heading is propagated from the gyro; camera lane pose updates position and body heading. Course is body heading minus estimated sideslip, rather than a relabeled body angle or a raw difference of two noisy positions. The observer reuses `control/sideslip_plant.py`; it does not retune controller gains or replace the existing identified course/yaw lead.

The wheel angle is a declared extension of the Phase0 sensor whitelist: an **own-actuator encoder proxy**, read from `vehicle/wheel_steer_angle_actual`, whose producer negates the average WheelCollider angle to make it positive left. The gyro input is positive right. Scalar speed is a 3D magnitude in `CarController`; the adapter projects it horizontally using map grade. These are explicit simulator sensor proxies, not proof of real hardware noise or sensor coverage. No rear/side sensing is added.

The observer accepts no vehicle-state dictionary, car/world velocity or road-heading truth. The replay adapter reads only its permitted inputs before estimation. Body pose, sideslip and lane truth are read afterward by the grader. Five adapter poison cases confirm forbidden truth fields do not affect motion/image inputs, and future-truth grading cannot change a prediction.

The uncertainty model uses declared research priors. Continuous process noise is discretized with a Van Loan covariance calculation, avoiding a covariance that changes merely because the numerical integrator uses more substeps. Measurement covariance uses provisional 0.05 m position and 0.01 rad body-heading uncertainty. These values are not fitted to the replay's errors and are not calibrated sensor confidence.

## Lifecycle and timing behavior

- Initial absence produces no estimate. Only a camera observation can initialize the lane state; there is no truth seed.
- Repeated frame IDs never count as new observations, shrink covariance or refresh measurement age. Old frames/times cannot rewind the state.
- Command-time prediction is nonmutating. Asking for a later prediction does not consume a future camera frame or prevent an earlier real observation from updating the filter.
- Missing images may propagate the state within the research horizon. Expired observations become unavailable; a fresh reacquisition starts with uncertain course. The current 0.2 s cap is a **research cutoff**, not a derived live-driving age limit.
- Unqualified boundary-association changes explicitly reset availability. Pass/abort/return association is not implemented or credited by the keep-phase study.
- Body orientation is held in a global map frame so a sampled map-tangent change is not itself a physical yaw jump. Prediction uses mapped curvature with the established +left sign and road offset +right.
- Below 2 m/s, course is explicitly marked unobservable. Startup/crawl controller blending and standstill behavior remain unqualified; this observer is not connected to those writers.

## Corrected grading and remaining time-source limits

The replay exposed a second misleading historical field: `vehicle/velocity` is synthesized as `[0,0,speed]` by `av_stack/orchestrator.py:11636`. It is not recorded world velocity. The first course-error calculation using it is INVALID and remains preserved. The corrected grader uses world body yaw from recorded rotation minus the explicit `vehicle/body_slip_deg`. A unit test prohibits fallback to the placeholder velocity.

Camera timestamps are `Time.unscaledTime` in the normal capture path; vehicle `unity_time` is simulation time. Their origins differ. Camera capture metadata carries its own simulation time in the bridge, but the original `CameraFrame` recorder contract does not preserve it directly.

The old `sync_front_vehicle_time_delta_ms` is front-minus-vehicle time for an assembled **shadow packet**. A coherent shadow packet does not by itself prove the controller consumed that exact camera component. Therefore this replay keeps the Phase0 observation-time proxy and marks `capture_alignment_verified: false`. It neither invents an epoch offset nor claims measured command age. The next collection needs direct capture-time/frame provenance bound to the selected image.

The cached geometry also retains the original map-station lookup domain. `RoadMarkings` uses cumulative 3D road distance while the planner odometer is plan-view station. This must be explicitly converted/audited before claiming common-frame live localization or prediction. The present adapter keeps the same declared frame as its pinned geometry cache; it does not silently change the historical comparison.

## Development replay results

The fixed observer runs on all 14,124 moving/keep frames from the same ten frozen-model geometry development drives. It produces 14,124 shadow states from 14,123 observed camera poses and one explicitly propagated missing-observation interval. No image innovations were rejected. Nothing here establishes final-test reliability or maneuver performance.

| Road / display | Position abs p95 | Body-heading abs p95 | Course abs p95 | Position abs p95 at 100 ms prediction |
|---|---:|---:|---:|---:|
| hairpin awake | 0.0190 m | 0.4009 deg | 0.5636 deg | 0.0204 m |
| hairpin asleep | 0.0229 m | 0.5249 deg | 0.6419 deg | 0.0234 m |
| hill awake | 0.0205 m | 0.1202 deg | 0.4121 deg | 0.0264 m |
| hill asleep | 0.0197 m | 0.1312 deg | 0.3904 deg | 0.0253 m |
| highway awake | 0.0129 m | 0.1138 deg | 0.2156 deg | 0.0147 m |
| highway asleep | 0.0134 m | 0.1140 deg | 0.2278 deg | 0.0155 m |
| mixed radius awake | 0.0192 m | 0.2057 deg | 0.3278 deg | 0.0208 m |
| mixed radius asleep | 0.0185 m | 0.2039 deg | 0.3528 deg | 0.0211 m |
| L2 stable stretches awake | 0.0139 m | 0.0743 deg | 0.2605 deg | 0.0169 m |
| L2 stable stretches asleep | 0.0149 m | 0.0837 deg | 0.2739 deg | 0.0171 m |

Predictions at 20, 50 and 100 ms use only state and held motion/map inputs available at the prediction's origin. Future truth is used solely for grading, after predictions have been generated. Unsupported end/gap/maneuver intervals remain explicitly censored. These are **proxy-time development measurements**, not live capture-to-command results. Better future than current-frame errors cannot be interpreted as proof of controller preview while alignment remains unverified.

The machine-readable report `data/reports/perception_lane_state_shadow_2026-12-06.json` preserves each drive's full-result path/hash, source hashes, current and predicted errors, coverage, censored intervals and unavailable reasons. Full per-frame results remain local. CNN weights remain 0f248..., and no consumed segmentation cohort was reused to tune weights.

## Why this cannot be promoted yet

Only 727/14,124 states satisfy the proposed 0.30 m combined research uncertainty envelope with the deliberately provisional noise model. This is about 5.15%, not a passing result. The nominal tracking errors and conservative uncertainty bounds answer different questions. Do not lower the noise merely to make the envelope pass, remove the margin or treat `fresh` as calibrated confidence.

The next gate must resolve:

1. Direct selected-camera capture time/frame provenance, and the command epoch/age contract.
2. Explicit plan-view/3D map-station conversion and a continuous common reference frame.
3. Measurement/process uncertainty calibration and independently checked coverage, followed by a prospective freeze of the clearance/age policy on fresh evidence.
4. Persistent own-lane/boundary association through changes, abort and return; every lateral writer, fallback and startup path must consume the same estimate/reference.

Until those pass, production steering remains on `lane_model`. Maps still provide planning/localization assistance and Unity still supplies surrounding traffic. This is not sensor-only autonomy.

## Verification and preservation

The focused suite passes 60 checks, including 27 observer tests, 10 replay/provenance tests and the existing 23 geometry/source tests. Synthetic cases verify independent steady-bicycle body/course separation in both turn directions, 100 ms arc prediction, angle wrapping, frame changes, duplicates, stale recovery, outliers, covariance discretization, unknown clocks and JSON round-trips. Invalid synthetic fixture construction and an initial NumPy-scalar serialization stop are preserved; neither is credited as a completed cohort.

The v2 replay's course metric is invalid because it used the placeholder velocity; v3 corrects grading only with identical states. The final v4 replay adds independently graded prediction horizons and source/coverage summaries. No failed result was relabeled as a final acceptance pass. Complete regression: **6562 passed, 17 skipped, 8 xfailed** in 121.21 s. Separate timing: **4 passed + 1 XPASS** in 4.23 s. Existing skips/expected failures remain unchanged. Source/runtime hashes and full-result hashes were checked; the machine-readable report contains verification logs and pins.

Reproduce one drive with the pinned full-frame geometry result:

```bash
PYTHONDONTWRITEBYTECODE=1 venv/bin/python tools/analyze/analyze_lane_state.py /absolute/path/to/recording-geometry-full.json --json /absolute/path/to/shadow-motion.json
```

This command refuses mismatched recording/map/geometry-producer hashes. Its exit status reports whether analysis produced states; it is not a driving qualification verdict. No configuration flag or default is changed by running it.
