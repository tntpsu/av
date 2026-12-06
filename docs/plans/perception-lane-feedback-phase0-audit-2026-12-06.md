# Camera-led lane feedback: Phase 0 audit and offline geometry evidence

**Updated:** 2026-12-06. **Status:** source audit and first offline geometry proof completed; temporal/course estimation, uncertainty calibration and maneuver association remain prerequisites for control integration. No runtime/default/model/config/scorer change. Baseline runtime: `f192052` / validated release `c7f5164`.

Canonical sequence: [master plan](perception-led-lane-feedback-master-plan-2026-12-05.md). This packet advances Phase 0 and establishes an offline Phase 1 prototype. It is not a camera-led driving qualification.

## Findings that determine the implementation

1. The present detector can support an independent metric lane-state fit with map context. The useful input is the **observed paint points**, before the robust quadratic approximation and before GT-depth conversion/completion. They already exist in `last_segmentation_debug` and recordings. Retraining is not required for this geometry step.
2. A current recording's `control/mpc_gt_heading_error_rad` is the **active MPC course/yaw-lead state**, despite its historical name. It is not necessarily body heading. Body heading truth is `vehicle/heading_delta_deg`. The corrected diagnostic separates them.
3. The map's sampled tangent and Unity's heading reference are different frames. Their difference reaches approximately 0.94 degrees at p95 on hairpin. Both heading comparisons must remain visible; a low error in one frame cannot silently replace the other's contract. The reference adapter must define a coherent, continuous path frame for every controller.
4. Replacing only `_lane_reference_cross_track` leaves heading, behavioral lane identity, fallback, gating and blend paths truth-fed. One shared estimate/reference contract is required.
5. The current controller's course state and explicit identified yaw lead are load-bearing. This prototype estimates **body** heading. It cannot be plugged into the current course input under the same label. The next design must estimate course/sideslip and command-time state, preserving the identified lead and plant model.

## Source graph and consumer ledger

The active graph is image → segmentation → paint candidates/points → polynomial/scalar gating → trajectory/reference. Independently, Unity state → `LaneModel` → at-car error and maneuver path; Unity body/course heading → controller heading; map station → curvature/feedforward/dispatch. Camera LMPC and inter-frame LMPC then write steering, with Stanley and a live blend partner sharing some reference fields. PP is a separate fallback pipeline. Safety may stop the run.

Line references below describe the frozen baseline, not future edited line numbers.

| Consumer / source location | Current dependency | Candidate obligation |
|---|---|---|
| `perception/inference.py:277,321,413` | RGB model, image-space clustering, nearest pair; stochastic RANSAC quadratic fit | Reuse raw selected paint points with observation/support status; pixel coverage is not metric uncertainty |
| `av_stack/orchestrator.py:5508,5676` | Segmentation debug points captured before geometric gating | Supply immutable, timestamped camera evidence to a typed estimator |
| `av_stack/orchestrator.py:5978–6087,6161` | GT lookahead distance, quaternion pitch, road grade, camera mount/FOV convert image fits at one depth | No GT lookahead in the independent estimate; use static extrinsics, permitted gravity and map surface geometry |
| `av_stack/orchestrator.py:6171,7317–7365` | Stale/jump guards, previous lane geometry; one-edge width from truth-built `LaneModel` | Gate the effective estimated state; infer an edge only from permitted map width and label it inferred |
| `av_stack/orchestrator.py:3211,3551` | Reference distractor/input guards inspect GT selected/ego center values | Replace or exclude these truth branches in the camera mode; they cannot silently protect or modify its reference |
| `av_stack/orchestrator.py:5177`; `av_stack/lane_model.py:61` | Unity road-frame lateral offset; target and physical/ego lane indices | Estimated road-relative position and persistent boundary identity; map lane count/width only as priors |
| `av_stack/orchestrator.py:5221` | Inter-frame writer fetches new truth offset/heading; camera curvature cached | Predict the same camera estimate to command time; never refresh lateral state from Unity truth |
| `av_stack/orchestrator.py:5001` | `headingDeltaDeg`, `courseDeltaDeg`, yaw rate, path heading, signed curvature horizon, identified `SideslipLead.T(v)` | Estimated body/course state; permitted gyro/speed and map curvature; retain explicit lead and low-speed blend semantics |
| `control/pid_controller.py:6545,6863` | LMPC and NMPC select `lmpc_heading_error_rad`; GT at-car/lookahead fallbacks | One source contract in both regimes; fail explicitly on absent estimated input rather than consume a GT sibling field |
| `control/pid_controller.py:6728` | Solver failure returns the PP command computed earlier | PP must use the same estimated reference; a camera-source MPC with a truth/old-reference fallback is not qualified |
| `control/pid_controller.py:7389,7456` | Stanley uses body tangent and source-aware cross-track; crossfade partner is live Stanley | Shared estimated body/path state for startup, crawl, tight curves and both transition directions |
| `av_stack/orchestrator.py:8946–9007` | Behavior constructs another `LaneModel`; physical lane and path origin come from truth | Estimate own lane identity and anchors through pass, abort, return; retained Unity traffic is a separate assistance flag |
| `av_stack/lane_change_reference.py` | Distance-based path offset, tangent and curvature | Preserve one coherent path and its signs; replace its measured anchor, not its physical sizing law |
| `av_stack/orchestrator.py:2328–2357` | Map odometer uses position and GT lateral-offset arc-length correction; first-station seed may be GT | Retained localization assistance must be declared; lateral feedback may not read its offset correction as a hidden measurement |
| `av_stack/orchestrator.py:5718`; map helpers | Map/GT/lane curvature arbitration; map preview | Keep mapped curvature, route, speed planning and FF; explicitly define candidate behavior if map context is unavailable |
| `trajectory/inference.py:1637,1649`; orchestrator `7793` | Confidence derate and stale hold each use `lane_reference_source != lane_model` as a proxy | Both policies must bind to actual estimate quality/source; test low-confidence and stale cases while ACC/passing, not just nominal no-side-effect runs |
| Recorder `4792,4801,11519–11536` | Raw fit-point JSON already recorded; mask datasets may contain empty entries | Preserve observed points and provenance; existence of a mask dataset does not establish saved masks |
| Orchestrator recording around `13390`, data format/recorder, PhilViz/lint/CLI | Current lane source labels include truncated `lane_change_prof` | Add estimate/writer/time/assistance contract at all six recorder locations; exact string round-trip; historical missing fields unsupported |
| Safety boundary helper near orchestrator `179` | GT road-frame boundary monitor can stop a run | Keep explicitly declared evaluator/protection role; any intervention disqualifies an unassisted pass; never silently repair steering |

Existing control overlays, speed/comfort limits and model weights remain intact. The audit justifies no per-track workaround deletion or parameter tuning.

## Estimator input contract and assistance ledger

The experimental `perception/lane_geometry.py` accepts typed `LaneEvidence`, `Calibration`, `MapContext` and a unit gravity direction in body coordinates. It accepts no vehicle-state dictionary or HDF5 handle. Its output is explicitly `qualified_for_control: false`.

**Allowed measurement inputs:** raw pixel coordinates/support rows, frame ID/capture time; calibrated image size/FOV and fixed camera mount; gravity direction only, with global yaw removed. Later prediction may use speed and gyro under a declared sensor contract.

**Allowed map context:** road mesh/boundary geometry, lane width/count, declared station, planned lane identity. This offline adapter explicitly retains the recorded baseline's GT-assisted map station and planned target. That does not qualify sensor-derived localization or maneuver association. The template's global road yaw is map geometry; the car's yaw relative to it is fitted from the image.

**Forbidden estimator inputs:** Unity road-frame/selected/ego lane offsets or physical-lane index, `headingDeltaDeg`, `courseDeltaDeg`, GT lookahead distance/selected lane centers, car world pose, live camera world pose/forward and fiducials. The recording quaternion is reduced to `R.T @ world_up` solely as a **perfect simulated gravity sensor**, not a heading input. Absolute yaw changes leave it unchanged. These sensor assumptions require explicit labeling and later noise qualification.

The offline grader reads body/world pose and lane/heading truth **after** the estimate is final. Map and Unity frame errors are separate columns. Poison tests verify the adapter never reads forbidden fields; a legacy lane-model positive control responds to a poisoned truth offset. Five synthetic grade/roll/curve cases also verify that admissible pixel perturbations change heading/position while global-yaw poisoning leaves the gravity-based estimate unchanged.

Calibration: `CarPrefab.prefab:334–335` fixes a zero-rotation camera at local `(0,1.2,0)`. `AVBridge.cs:1645` reports local mount Y as `cameraPosY`; it is not road height. The existing configured ride height is 0.797 m. The projection uses that ride height plus the rotated mount, the mapped 3D paint surface and gravity. It never uses the label helper's dynamic truth camera pose. Reusing `RoadMarkings` is limited to its audited **pure stored-map** geometry; `Camera.from_recording` and label/fiducial generation are not estimator inputs.

## Geometry evidence and limits

The fixed prototype fits lateral position and body heading by projecting the declared mapped boundary pair and matching raw image points over rows 0.60–0.75 of image height. It uses the same geometry/settings on every source: 40 m map horizon, 0.25 m samples, robust 2 px loss, bounded lane-keeping initialization. Six observed points per boundary and at least 20 px depth span are required. Unprojectable/crossed/degenerate geometry fails explicitly. Bounds and optimizer diagnostics are retained, not used to discard errors.

The earlier polynomial experiment is preserved. It had p95 position errors of 0.187–0.194 m on hairpin and 0.111–0.127 m on mixed-radius samples. Using the original observations removes this approximation without changing the CNN, decoder or production behavior. These are development comparisons, not a frozen final acceptance cohort.

The full recorded-point audit evaluates **every moving >2 m/s, `keep` frame** in ten existing drives: 14,124 attempts, 14,123 estimates and one unavailable frame. No automatic retry, completion or missing-frame denominator reduction. Maneuver intervals are deliberately outside this first geometry scope; their qualification remains undone.

| Road / display | Attempts / unavailable | Position abs p95 vs Unity road offset | Body-heading abs p95 in declared map frame |
|---|---:|---:|---:|
| hairpin awake | 1286 / 0 | 0.0274 m | 0.4305 deg |
| hairpin asleep | 1245 / 0 | 0.0348 m | 0.6459 deg |
| hill awake | 1920 / 0 | 0.0297 m | 0.2308 deg |
| hill asleep | 1880 / 1 | 0.0290 m | 0.2365 deg |
| highway awake | 1280 / 0 | 0.0191 m | 0.2100 deg |
| highway asleep | 1236 / 0 | 0.0193 m | 0.2103 deg |
| mixed radius awake | 1272 / 0 | 0.0261 m | 0.2944 deg |
| mixed radius asleep | 1252 / 0 | 0.0281 m | 0.3050 deg |
| L2 stable stretches awake | 1387 / 0 | 0.0230 m | 0.1890 deg |
| L2 stable stretches asleep | 1366 / 0 | 0.0222 m | 0.1922 deg |

Unavailable: hill-asleep recording `recording_20261205_192517.h5`, row156, insufficient observed points. Largest position error is 0.1101 m on hairpin asleep; largest map-frame heading error is 1.687 degrees there. Per-drive p95 fitting+input-preparation time is about 4.4–5.8 ms on an otherwise idle offline run. This excludes CNN inference and does not certify live loop timing.

Hairpin heading p95 **against Unity's different tangent** is still 1.106/1.152 degrees; corresponding map/Unity tangent difference is 0.938 degrees p95. Neither column is deleted or declared equivalent. Map-frame accuracy establishes image-pose feasibility, while the adapter must still reconcile the controller reference frame.

Machine-readable summary: `data/reports/perception_lane_geometry_phase0_2026-12-06.json`; complete per-frame results remain in the workspace paths and hashes it records. Raw HDF5 sources are unchanged and hashed. Five worst position and heading rows per drive are retained in the summary. The ten originally selected L2/hairpin mechanism frames can be recovered by their row IDs from these full results.

## Original worst-frame mechanism check

The existing lookahead error remains a separate metric. The new at-car cross-track is compared with the same at-car reference, with +right signs. No column converts the lookahead error directly into an at-car error.

| Case / row | Existing lookahead error (m) | Legacy at-car cross-track (m) | Camera at-car cross-track (m) | Camera at-car error (m) | Map-frame heading error (deg) |
|---|---:|---:|---:|---:|---:|
| L2 / 1136 | 0.0336 | -0.0065 | -0.0361 | -0.0296 | +0.148 |
| L2 / 1141 | 0.0305 | -0.0061 | -0.0234 | -0.0173 | +0.013 |
| L2 / 1097 | 0.0302 | -0.0064 | -0.0194 | -0.0129 | +0.040 |
| L2 / 1165 | 0.0302 | -0.0036 | -0.0153 | -0.0117 | +0.027 |
| L2 / 1130 | 0.0302 | -0.0069 | -0.0269 | -0.0200 | +0.059 |
| hairpin / 1124 | 0.4739 | -0.1194 | -0.1026 | +0.0168 | -0.295 |
| hairpin / 1120 | 0.4702 | -0.1217 | -0.1015 | +0.0203 | -0.129 |
| hairpin / 1123 | 0.4672 | -0.1199 | -0.1167 | +0.0032 | +0.038 |
| hairpin / 1121 | 0.4591 | -0.1213 | -0.1108 | +0.0105 | -0.167 |
| hairpin / 1117 | 0.4529 | -0.1240 | -0.1244 | -0.0004 | -0.079 |

The raw-point fit greatly reduces the hairpin geometry error seen in the polynomial experiment; the model bytes are unchanged. These frames support the multi-depth projection design, not a whole-drive control verdict.

## Corrected dynamic-role measurement

`analyze_mpc_term_roles.py` no longer assumes 13 FPS or shifts a rounded number of frames for a physical lead time. It uses the scorer's clock selector and the existing evidence-based pose-clock resolver. Derivatives use physical seconds; leads interpolate within contiguous valid segments; FFT uses one contiguous segment, resampled, detrended and windowed. Missing/unverified clocks fail; gaps and inactive phases are not concatenated.

The tool records body and active MPC heading separately, labels PP lookahead as a proxy and reports zero-lag controls. It no longer claims that high correlation proves damping/preview, that algebraic curvature self-correlation proves FF coverage, or that its result authorizes a config flip. Historical April files/reports remain untouched.

Current eight-drive results: highway/hill/mixed body-term derivative correlations are approximately −0.047 to +0.050, while zero-lag heading correlations are about 0.986–0.996. Hairpin's short active-MPC straight phases have correlations around −0.95; its tight-curve Stanley phases are **excluded** by the inactive-MPC mask, so those results do not identify Stanley dynamics. No damping substitution follows from these correlations. Retain the identified plant, separate heading state cost, map FF and explicit course/yaw lead.

## Prospective budget and remaining activation gates

Before a future candidate is evaluated live, use **body clearance**, not the detector's lookahead free band, as the budget. A 3.6 m lane and configured 1.9 m car leave 0.85 m center clearance. Reserving the existing ±0.50 m centered-control band leaves 0.35 m for estimation, projection and prediction error. The scorer's 0.9 m half-width differs from the configured 0.95 m; use the conservative configured body here without changing either historical scorer or runtime config.

Proposed allocation for the fresh shadow/control gate is 0.10 m at-car position error, 0.10 m heading-induced displacement over the response/prediction horizon, 0.05 m age/propagation growth, 0.05 m calibration/map uncertainty and 0.05 m reserve. The heading displacement must use speed and the **larger of the identified sideslip lead T(v) and 0.25 s actuator response**, plus actual state age. Express heading acceptance through that displacement, not a road-specific degree threshold. The allocations are engineering design limits for future evaluation, not a PASS assigned to this development cohort.

The prototype's per-frame `capture_time_s` is the recording's `vehicle/unity_time` observation stamp. Camera/state alignment is **unverified**; it cannot yet be used as a qualified capture-to-command age. Preserve this clock-domain limitation in the next state contract.

**Not yet frozen/qualified:** the uncertainty estimator and calibration sensitivity bounds; the capture/command-clock mapping; the maximum age derived from the propagation budget under the supported motion envelope; the motion/course observer and its phase behavior; a continuous common map/path tangent; and maneuver boundary association. Without those, summing nominal errors or choosing a convenient millisecond limit would be a false safety argument. This packet therefore does not authorize feedback activation.

Next implement and audit a timestamped shadow state/observer accepting only the whitelisted inputs. Estimate body/course separately, preserve identified lead/slip behavior, advance to command time and expose uncertainty/age/assistance. Define fresh/degraded/unavailable transitions from the clearance budget; no GT fallback may count as camera-led success. Then freeze the source/fallback/uncertainty acceptance packet, verify all writers and recorder/diagnostic consumers, and run the master plan's fresh paired live progression. Keep current weights, speeds, scoring and default source unchanged until that qualification.

## Next shadow-state contract and motion conventions

The next implementation is an offline/shadow observer, not a controller switch. Keep four typed inputs separate: timestamped paint evidence; static calibration/gravity; an explicitly assisted map anchor; and timestamped speed/gyro. Its output needs body orientation, direction of travel, lateral position, uncertainty, capture/command age, boundary association and assistance provenance. Map frame changes must cancel when converting the fitted relative heading into an estimated global body orientation; they must not appear as physical yaw jumps.

With horizontal road cross-track d positive right, map curvature kappa positive left, course error psi_c positive right, and gyro r_right positive right, the planar conventions are:

- d_dot = v_horizontal * sin(psi_c).
- s_dot = v_horizontal * cos(psi_c) / (1 + kappa * d).
- psi_body_dot = r_right + kappa * s_dot, before subtracting an active lane-change path tangent.
- The legacy slip convention is beta = body_heading - course_heading, so estimated course = estimated body - estimated beta. Preserve the existing low-speed blend and the explicit identified T(v) lead; neither raw body nor a noisy finite difference is an interchangeable substitute.

These equations define signs and input meaning, not a selected filter. The observer must identify its noise/uncertainty model and demonstrate phase behavior on irregular capture clocks and dropouts. Scalar vehicle speed must be audited as horizontal versus 3D speed before applying these planar equations on hills. Perfect global velocity/course and road-heading truth are excluded from the candidate observer. They remain grader-only values.

Fresh observations may update state; missing observations may propagate it only while the derived clearance/uncertainty budget holds. Initial absence/reset/teleport must be unavailable, not a truth-seeded estimate. A degraded/unavailable state must request the defined speed/stop protection and expose the interval. An explicit legacy rollback switches every writer together and records assistance; those frames cannot earn camera-feedback credit. The current runtime implements none of these proposed new transitions yet.

## Verification and preserved attempts

Focused geometry/source/clock/comfort verification: 87 tests passed before full regression. Five independent synthetic projection cases cover grade, roll, curve, lateral and heading signs. Five adapter poison cases plus legacy positive controls and image perturbations pass. Missing points, crossed lines, insufficient depth, invalid gravity/calibration and unprojectable map geometry fail closed.

Preserved workspace attempts include the pre-heading-audit dynamic output, the polynomial probe, an empty-cohort harness result caused by mixed byte/string comparison (INVALID, never acceptance), and the initial raw-point replay with noncanonical RANSAC settings (development only). The final full recorded-point cohort reads the original stored points directly, avoiding stochastic polynomial refits and replay-setting ambiguity. Full regression: **6525 passed, 17 skipped, 8 xfailed** in 162.60 s. Isolated timing: **4 passed + 1 XPASS** in 4.16 s. The existing XPASS/skips/expected failures remain explicit. Both CLI/default-source smoke checks and protected-baseline hash checks passed. Receipt: `data/reports/perception_lane_feedback_phase0_checks_2026-12-06.json`. A slow serial broad run was interrupted (exit 143) and preserved as incomplete; the normal parallel run completed successfully on the same source.

No live Unity drives were run for this packet. No runtime steering, model weights, default config, scorer, production recordings or score-history rows were changed. Phase0 checkpoint `e5a83b5` and required fix log `4ac9423` were pushed and verified. The subsequent motion-shadow implementation is documented in `perception-lane-state-shadow-report-2026-12-06.md`; live feedback remains unqualified.
