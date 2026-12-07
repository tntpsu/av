# Perception-led lane feedback — implementation master plan

**Prepared:** 2026-12-05. **Status:** Completed for the registered simulation ODD: camera-led lateral feedback passed all39cases in both display states and both normal-default loading probes. Maps/localization and simulated traffic assistance remain explicit. **Original planning baseline:** c7f5164 (runtime/model/evidence) and9519287 (fix log), both pushed before this work. Final source/configuration manifests and all release gates are recorded in perception-lane-feedback-integration-report-2026-12-06.md and data/reports/perception_lane_feedback_release_2026-12-06.json.

**Change level:** architecture — changes estimator/reference/controller input contracts. Detector weights, speeds and scoring remain frozen through this integration experiment.

## Intended result and scope

Make the observed lane's position and heading the primary lateral-feedback inputs on the existing simulated roads. Keep stored maps for route intent, lane topology/width priors, road geometry, curvature feedforward and speed preview. The planner continues to produce a trajectory; controllers follow that trajectory using the estimated lane state. Raw image coordinates never become steering commands directly.

This is the user-authorized integration step between completed O5 **detector** validation and O4 exits/merges. O5's registered detector criteria stay recorded as met. The user owns outcome order and done-criteria; this proposed insertion does not silently redefine either.

Two assistance boundaries must remain separate:

1. **First deliverable: camera-led lateral feedback with map context.** Remove perfect Unity lane-offset/road-heading feedback from the candidate's lateral state. Existing map-station/localization support and Unity traffic inputs may remain, but each is explicitly labeled. Passing this deliverable establishes camera-led lane control with assisted planning/localization, not an entirely sensor-derived AV.
2. **Later deliverable: estimated localization and surrounding traffic.** Replace remaining privileged pose/station and rear/side traffic feeds with defined sensor estimates and their uncertainty. The present front lane-paint CNN does not detect rear vehicles. This needs its own sensor/input contract and validation; it must not be claimed complete by the first deliverable.

Maps can remain valuable in both. Simulator truth remains available to the evaluator and the explicit legacy baseline. A candidate command that secretly uses lane-position/heading truth cannot count as a camera-led pass.

## Why this order and industry context

Waymo describes live camera/lidar/radar fusion with HD maps as prior context; Autoware separates sensing, perception, localization, planning and control, with planning using estimated state and map information. These support retaining maps while replacing privileged state feedback. They do not establish that our monocular model, controller or sensor coverage is equivalent to a production system. Architectures vary: Wayve describes a different approach without dependence on HD maps.

Primary references, checked 2026-12-05:

- [Waymo: sensors, maps as priors, independent trajectory validation](https://waymo.com/blog/2026/08/10ailessons/).
- [Autoware: perception/localization/map/planning responsibilities](https://autowarefoundation.github.io/AWSIM-Labs/main/Introduction/Autoware/).
- [Wayve: its mapless/end-to-end approach](https://wayve.ai/technology/).

For this repository, first qualifying the existing lane-control loop with the changed input isolates the effect before variable lane counts, exit urgency and merge negotiation add more variables. This is a project recommendation, not a claim that every company uses camera lane-center feedback directly.

## Verified baseline and the actual gap

- Frozen model: `segnet_rgb_refine_v1`, SHA256 `0f248764299ab5b65d5db8b0acb3d07d88929d67bba312ac2cce3af1a641c261`. Master config SHA256 `ef016cefadbaf1b0d952380b7d7eb6a5761c01cb92d45c3c7da4932c81c56ba2`.
- Detector release: 39 registered cases in each display state; minimum Perception 99.6802 and minimum scored layer 96.8959; zero collision/e-stop/lint FAIL. Full suite: 6,490 passed, 17 skipped, 8 xfailed; separate timing: 4 passed + 1 XPASS. Two normal-default probes also passed. Earlier misses and the display-wake invalid attempt remain preserved.
- `trajectory.lane_reference_source: lane_model` selects `LaneModel.from_vehicle_state`, built from Unity road-frame lateral offset. Both camera and inter-frame LMPC paths call `_lane_reference_cross_track`. Lane changes subtract a planned path offset from that same privileged state.
- Additional heading dependencies exist: Stanley uses `gt_path_tangent`; LMPC uses `course_yaw_lead` with `path_extrapolated` lead; `mpc_e_lat_reference_mode` is `at_car_gt_legacy`. Changing only one lateral-error helper would leave other truth-fed paths active.
- The latest default asleep L2 capture reports segmentation on all 1,911 frames and recorded lane-reference labels `lane_model` on 1,651 frames / `lane_change_prof` on 260. The latter is a truncated historical string label, not evidence that the camera supplied the path.

### Numerical frame check, before any controller design

`data/reports/perception_reference_baseline_2026-12-05.json` preserves the five worst eligible same-lookahead errors on each of two frozen-model awake drives. Eligible means moving above 2 m/s, finite ordered plausible lane pairs, and recorded lane-change state `keep`. This is a planning diagnostic, not a replacement scoring ruler.

| Case | Eligible frames | Same-lookahead center absolute error p95 | Example |
|---|---:|---:|---|
| L2 | 1,387 | 0.0230 m | Frame 1136: perceived center +0.0422 m; GT at the same lookahead +0.0087 m; controller at-car cross-track −0.00646 m |
| hairpin_15 | 1,286 | 0.4076 m | Frame 1124: perceived center −1.6830 m; GT at the same lookahead −1.2091 m; controller at-car cross-track −0.1194 m |

These quantities have different origins and potentially opposite error conventions. Neither their direct substitution nor a subtraction between their columns is a valid at-car estimator. A high whole-drive detector score does not prove accurate instantaneous at-car position/heading under control.

The first design gate is therefore geometry, timing and source identification—not a default switch or another training round. Keep weights, input size, decoder, speeds and scoring frozen through this integration experiment. The consumed final segmentation test cohort remains unavailable for tuning.

## Phase 0 — Complete the source and mechanism audit

**Deliverables:** a source graph, consumer table, input whitelist/forbidden-field list, five-frame mechanism table, uncertainty budget, and prospective acceptance packet. Offline diagnostic prototypes may establish the geometry; production steering remains unchanged.

Audit these active paths in source and recorded commands:

- `av_stack/orchestrator.py`: perception processing, camera-model conversion, `_lane_reference_cross_track`, `_run_interframe_update`, `_lmpc_heading_error_rad`, `_pf_plan_trajectory`, `_pf_compute_steering`, startup, cached references and regime crossfades.
- `control/pid_controller.py`: ordinary `compute_steering`, `compute_interframe_steering`, LMPC dispatch, Stanley heading/feedback, PP fallback and blend partners. Also inspect `control/mpc_controller.py` cost/state semantics.
- `trajectory/inference.py`: reference generation, lane-change trajectory anchoring and all confidence/staleness consumers; behavior's lane association and origin/target identity.
- Camera intrinsics/mount extrinsics, road-plane assumptions, capture/pose timestamps, velocity/body/course heading and slip compensation. Separate static calibration, simulated vehicle-sensor telemetry, map context and privileged truth. Read nested helpers, not only their public argument names.

Specifically inventory `groundTruth*LaneCenter*`, `roadFrameLateralOffset`, selected-lane cross-track, road/desired heading, GT course, GT lookahead distance/screen row, global pose/station, lane-index/width fields and traffic tables. A map-width prior is different from a perfect car-to-lane measurement. Record every retained planning/localization/traffic truth dependency in the assistance ledger.

Audit `perception_confidence_speed_scaling`, `stale_speed_hold_mode`, `using_stale_data`, model fallbacks, one-edge completion and their siblings. Confidence may encode pixel coverage rather than calibrated state uncertainty. Gate behavior on the **effective reference source and observed quality**, not a mode-name proxy or an uncalibrated confidence number. Enumerate tests as consumers too.

### Phase 0.5 — Geometry and dynamic-role gate

1. Pin at-car/vehicle/road/camera frames, signs, units and capture-versus-command time. Road cross-track is +right; curvature is +left. Explicitly derive and test heading conversions. Camera lane-center position relative to the car and car error relative to a lane are not the same signed quantity.
2. Produce a metric lane-state estimate from calibrated multi-depth image evidence, with explicit road-surface/attitude assumptions. Evaluate the five saved frames and full stable stretches on straight, arc, grade and rolling sources. Never use Unity's selected lane or GT lookahead distance to make an allegedly independent estimate.
3. Verify the proposed replacement reaches every active writer. Source-poison tests must show that changing forbidden lane/heading truth fields cannot change the candidate reference, while an admissible image-derived lane perturbation does change it. The legacy baseline should respond to its truth fields as a positive control. For this source-substitution capability, agreement on clean nominal frames is desirable; a “3 of 5 values must differ” rule would be inappropriate. Use at least five source-poison/positive-control cases instead.
4. Re-run the existing term-role analysis on the current baseline before removing or moving any projection, heading lead or slip term. Inspect derivative correlation, nontrivial preview evidence and frequency/cost effects. Preserve intentional curvature feedforward and correctly separated state costs.
5. Prior investigation: April H2's `Ld*sin(heading)` bundle was later shown to add hidden heading P-gain and cross-coupling. Its derivative correlation was about 0.061; the earlier “removed damping” explanation was corrected. Do not reintroduce that bundle or propose a damping substitute based on the superseded explanation. Current architecture must be measured again rather than inheriting old numerical conclusions.
6. Freeze physically justified at-car position/heading/age uncertainty tolerances **before** live candidate evaluation. Do not copy a lookahead-median free band into an at-car p95 gate, or select a bar from candidate performance. Include the body-clearance budget, pixel/calibration uncertainty and motion over latency. Until this packet is complete, detailed controller wiring is not ready for activation.

## Phase 1 — Typed, observable lane-state estimation in shadow

Start from raw image-space boundary fits/masks and independently audited calibration. Existing lookahead lane-position scalars may already contain GT-depth or completion assistance; they are diagnostic inputs until those dependencies are removed.

Create one vehicle-frame lane-state contract (proposed `perception/lane_state.py`), with capture time/frame ID, at-car lane-center/error and tangent, visible/estimated boundary identities, metric width, uncertainty/quality, effective source and assistance reasons. It accepts camera evidence, calibration and explicitly permitted sensor/map inputs; it does not accept the undifferentiated Unity vehicle-state dictionary.

Use calibrated projection over multiple depths and a time-aware state estimate. Preserve image/map prior distinctions. One visible boundary plus a map/static width may support an inferred counterpart, but must be recorded as inference, not two observed boundaries. Derive missing-edge width from permitted map/config context, not a truth-built `LaneModel` carrying car offset.

Advance estimates to command time with measured/simulated vehicle-observable speed/yaw information and bounded uncertainty. Age uses the verified simulation/capture clocks, not an assumed frame rate. Count invalid geometry, discontinuities, missed images, delay and uncertainty growth explicitly. Do not invent per-track tuning to make hairpin or hills pass.

Run in shadow alongside the unchanged baseline. Report at-car error, heading error, bias, p95/tail, width, age and source coverage per road regime; keep lookahead detector metrics separate. A shadow pass does not establish closed-loop stability.

## Phase 2 — One shared reference adapter for all lateral writers

Introduce a single opt-in mode, provisionally `trajectory.lane_reference_source: camera_lane_map_context`; leave `lane_model` as the default until promotion. Unknown modes fail explicitly. The adapter supplies the at-car reference and coherent heading/path state to LMPC, inter-frame LMPC, Stanley, PP fallback and regime blend partners. Both writers consume the same timestamped estimate and prediction policy.

Keep stored-map route/topology, lane-width priors, curvature/speed preview and identified plant/feedforward behavior. For the first milestone, any retained GT-derived map localization/station remains declared assistance. It cannot be described as sensor-derived localization. Removing that assistance is a separately designed follow-up.

Lane changes require persistent **origin/target/boundary association**: nearest visible ego-lane lines can change when the car crosses a divider. Anchor the planned geometric change/abort path to an estimated lane frame and maintain identity through pass, abort and return. Do not read the perfect physical-lane index as a hidden association solution. Qualify lane keeping first, then changes, before claiming the full 39-case candidate matrix.

Fresh, degraded/propagated, unavailable and explicit legacy-assisted states need defined transitions. Loss of camera state must not silently use GT lane position under a camera label. Conservative slowdown/stop or explicit rollback is permitted as protection, but assistance/unavailability is counted and cannot earn an unassisted lane-feedback pass. Freeze the policy in Phase 0; use existing verified safety/comfort limits rather than independent post-hoc clamps.

## Phase 3 — Provenance, diagnostics and reader compatibility

Planned areas, subject to the Phase 0 source graph:

| Area | Planned files / responsibility |
|---|---|
| Estimate and projection | `perception/lane_state.py` (new), `perception/inference.py`, `perception/lookahead_row.py`; reuse pure calibration math only after auditing its inputs |
| Shared control/reference | `av_stack/orchestrator.py`, `control/pid_controller.py`, `control/mpc_controller.py`, `trajectory/inference.py`, `av_stack/lane_model.py`, `av_stack/lane_change_reference.py` |
| Config and rollback | `config/av_stack_config.yaml`; one candidate overlay, no new per-track behavior overrides |
| Recorded contract | `data/formats/data_format.py`, all six create/init/append/resize-write/construction locations in `data/recorder.py` and orchestrator |
| Failure visibility | PhilViz `issue_detector.py`, `triage_engine.py`, `layer_health.py`, invariant lint and the MPC pipeline CLI |
| Acceptance and regression | Source-isolation, frame/sign/projection, state age, every-writer and closed-loop harness tests; existing scoring/comfort/golden suites |
| Handoff | Agent architecture/current state/tasks/roadmap, ODD, root README, script runbook; replace bounded CLAUDE guidance only when an actual setting changes |

Record requested/effective source, assistance flags/reason, source frame/time, command time/age, position/heading estimates and uncertainties, boundary observation/inference status, association state and writer. Use sufficient string capacity; the existing truncated `lane_change_prof` label is a reason to test exact source round-trips. Missing new fields in historical recordings remain explicitly unsupported; do not rewrite old files or excuse the snapshot-introduction gap.

Diagnostics must expose truth leakage, stale/predicted-only control, inconsistent writer sources, missing measurements, lane-identity jumps, unexpected map-assistance fallback and active heading/frame mismatches. UI/CLI must distinguish a healthy detector from a healthy steering reference. Preserve the existing scoring ruler; source/coverage qualification is an additional explicit contract.

## Phase 4 — Tests and evidence gates before feedback activation

- Synthetic calibrated left/right lane geometry on flat, grade, roll and curves; center/heading signs, camera mount offset, arbitrary input size, missing/occluded boundaries and plausible width priors.
- Forbidden-truth poisoning and allowed-input positive controls; fallback/source labels must describe actual values. Audit nested helpers and lane-change anchors.
- Shared writer parity: camera/inter-frame, LMPC, Stanley, PP and crossfade startup/crawl/solver-failure paths; source switch disabled preserves the baseline behavior.
- Body/course/slip and heading-lead roles; no hidden lookahead-heading cost multiplier or duplicated curvature correction.
- State lifecycle: capture-to-command age, irregular dt, delays/dropouts, reset/teleport, unavailable estimates, lane-identity transitions, abort/return and boundary reacquisition.
- Recorder six-location completeness and exact metadata/source round-trip; old/new reader handling and inspector/triage/health/CLI agreement.
- Exercise confidence and stale policies where they actually bind, including ACC-active frames and the passing lane. A run in which a flag never activates proves no side effect, not that its failure path works.
- Appropriate focused tests, then the existing full non-timing suite and separate timing pass **before** confirmation drives after a behavior-default change. Re-score goldens if any scoring logic changes; preserve comparison boundaries and do not silently re-freeze baselines.

## Phase 5 — Preregistered closed-loop progression

1. Non-verdict launch/source/timing preflight, current speeds and full camera, scratch-only captures. Confirm real recorded cadence and model/config/source identity.
2. Controlled lane-keeping probes on straight, S-curve, tight curve, grade and rolling terrain. Then pass/abort/return source-association probes. Stop on the first failed/invalid qualifying attempt, preserve it and diagnose before a new prospective round.
3. At least five paired A/B comparisons **per display regime**, covering straight, tight curvature, grade, ordinary lane change and follower-triggered abort. A is the committed map/Unity-assisted baseline, B the frozen candidate. Freeze exact starts, canonical scenario overlays, speeds, model bytes and resolved config differences. An explicit candidate `--config` must merge the scenario's ACC/speed overlay rather than accidentally replace it.
4. Only after those gates pass, all 39 current registered cases in each display regime, including the five full I-79 sections. Credit qualified B cells with exact identity/duration/cadence proof; retain failures, warnings and every assistance interval. No speed or scenery expansion.
5. Existing guardrails remain: every finite scored layer >=95, measured lane accuracy/coverage, lane-pair delivery, scenario/lane-change/ACC gates, zero collision/e-stop/lint FAIL and full-duration/natural-road-end proof. Add the preregistered at-car/heading/age/source gates from Phase 0. The first milestone requires zero privileged lane-position/road-heading feedback; retained planning-localization and traffic assistance remains separately visible.
6. Promote only the exact validated implementation/config behind its rollback. Verify normal-default loading and effective source in both regimes; publish only qualified recordings, update consumers' per-track freshness and history, preserve the prior checkpoint/config and archive the complete evidence.

Do not run training, inference replays, encoding or heavy tests beside live Unity drives. Screen-off runs retain system display-event evidence and recorded cadence classification; any physical wake invalidates the intended screen-off case. Keep 02:00–05:30 free and stop starting cases by 01:30.

### Cross-track impact and tuning discipline

With the new mode OFF, every track retains the committed baseline. With it ON, the reference source changes on every supported track; improvement or degradation is **unmeasured**, not presumed.

| Root track | Candidate exposure / required evidence |
|---|---|
| `highway_65` | Straight/gentle curve, ACC stability and input delay |
| `s_loop` | Curvature reversal, dispatch/crossfade, control reference continuity |
| `hairpin_15` | Tight-curve geometry, Stanley heading, projection/association tails |
| `sweeping_highway` | Long arcs, bias and camera/map disagreement |
| `mixed_radius` | Repeated curve transitions and controller-source consistency |
| `hill_highway` | Grade/road-plane projection, stop/start and map station alignment |
| `highway_3lane` | Lane identity, one-edge completion and L-scenario pass/abort/return |
| `oval` | Exploratory at existing approved speeds; no fresh qualification claim |
| `circle` | Exploratory at existing approved speeds; no fresh qualification claim |
| `autobahn_30` | Historical high-speed results do not authorize speed expansion; current-speed exploration only if preregistered |

All registered scenario/corridor YAMLs are covered by the 39-case matrix. Other road families do not acquire validation credit by analogy. No new per-track overrides or deletion of unrelated validated overlays is justified. Phase 0 inventories existing proxy/overlay consumers; retire a workaround only when its dependency is actually removed and verified. The architectural simplification sought here is one coherent estimated-reference/source contract replacing the shared truth-feedback bypass. Do not invent an overlay-removal claim to meet a numerical cleanup quota.

## Readiness, risks and next action

**Ready now:** Phase0 checkpoint and fix log are pushed (`e5a83b5`, `4ac9423`); the detector stays frozen. The [motion-shadow packet](perception-lane-state-shadow-report-2026-12-06.md) now documents body/course estimation and 20/50/100 ms predictions on 14,124 development frames. It preserves input/source limitations and does not qualify steering.

**Still required before core control integration/activation:** timestamped body/course estimation with the identified lead preserved, a continuous shared path frame, calibrated uncertainty/age bounds and the exact source/fallback acceptance packet; maneuver boundary association then needs its own proof. The source audit, corrected dynamic-role measurement and initial at-car geometry proof now exist. Preserve known H2 corrected findings, recent single-line-width recovery and source-aware speed/stale behavior.

The main risks are coordinate/heading confusion, hidden GT paths through helpers, camera/inter-frame disagreement, state delay, lane identity during a maneuver, and treating pixel coverage as state confidence. Each has an explicit audit/test/diagnostic phase above. Rear/side sensing and full sensor-derived localization remain separate capability gaps.

**Latest progress:** [direct selected-camera clocks and causal geometry](perception-capture-alignment-report-2026-12-06.md) pass four first-attempt awake/asleep instrumentation cells. Explicit plan-view/3D station conversion is implemented and tested. The new 5,049-frame geometry replay remains development evidence; 634 physics-edge ambiguities remain ungraded. Historical proxy-time motion reports are unchanged.

**Next task:** move motion replay onto native capture epochs, record/verify exact capture-pose/sensor and command epochs, and calibrate uncertainty/coverage. Freeze the age/source policy, qualify maneuver association, then wire and test the shared reference adapter. No estimated-steering activation or CNN retraining occurred.


### Direct physics epoch checkpoint — 2026-12-06

See `perception-physics-clock-report-2026-12-06.md`. The diagnosed first upload-handoff miss is preserved; a separately frozen corrected six-cell campaign passes both regimes. Only 611 of 7,561 states meet the unchanged provisional 0.30 m clearance budget; uncertainty calibration remains open. Native motion replay uses explicit physics epochs and records every unavailable/duplicate image, exact versus sparse-interpolated grade and provisional uncertainty. No priors, neural weights, steering default, speed or score thresholds moved. Command-application identity/age, held-sensor bounds, independent covariance calibration, maneuver association and every-writer candidate qualification remain. User reconfirmed order: finish perception-led feedback, then O4 exits/merges.


### Command application clock checkpoint — 2026-12-06

See `perception-command-clock-report-2026-12-06.md`. First source-frozen phase-aware six-cell qualification passes both writers in both display states, with no model/config/control-law/scoring changes. Prior failed launch and mixed-callback checker miss remain preserved. Per-command and sampled held pose/render-image ages are measured, not inferred from host clocks. The input/actuation temporal role and remaining delivery uncertainty must remain explicit when replacing feedback. Continue uncertainty calibration and association before shared controller wiring; this is not a camera steering promotion.


### Independent observer and shared-runtime checkpoint — 2026-12-06

**Shared camera feedback integration — 2026-12-06 17:08:** Eight independent observer shadow cells PASS (12,583 moving states, 100% empirical position/body/course three-sigma coverage per cell). The opt-in `camera_lane_map_context` now supplies a sanitized shared state to every lateral writer/controller, behavior, confidence and stale policy; maps/localization and rear traffic remain explicit assistance. Raw truth stays separate for grading/protection. Frozen NN weights, speed targets, controller laws/gains and score thresholds are unchanged. Full regression6,829pass/16skip/8xfail; isolated4pass+existingXPASS; all golden checks pass. The first awake highway camera-steering preflight has excellent physical accuracy (position max5.6mm; all layers>=99.84), but actual moving camera authority95.56% misses99% and priming target−1 fails the lane-index contract. Both misses are preserved. Camera-only faster native command polling and static startup target intent are corrected, with66focused checks passing; fresh native build/preflight and both-regime qualification remain. No default switch or production-camera qualification. Evidence: `docs/plans/perception-lane-feedback-integration-report-2026-12-06.md`.


### Final release

**Camera-led lane feedback released — 2026-12-07 08:04 EST:** `camera_lane_map_context` is the normal lateral-feedback default. All 39 registered cases in each display regime pass (78 unique cells), five matched baseline/camera pairs per regime pass, and both normal-default loading probes pass. Minimum actual moving camera-command availability 99.1786%; minimum layer 96.0037; minimum empirical position/body/course three-sigma coverage 100.0000%; maximum lane-position estimation error 0.05526 m. Measured maneuver tracking overhead is at most 0.1950, within the unchanged 0.50 reserve. The frozen refined CNN, speeds, controller laws/gains, scoring bars and 200 ms native freshness deadline are unchanged. Maps still provide route geometry and assisted GNSS/map-station localization; own sensors are simulated, and rear traffic remains `gt_lane_table`. Raw truth stays separate for grading/protection; unavailable camera state requests a stop and never a truth-steering fallback. Eighty byte-identical qualified recordings are published; failed and interrupted attempts remain uncredited. Rollback: `config/exp_ab_lane_reference_lane_model.yaml`. See `docs/plans/perception-lane-feedback-integration-report-2026-12-06.md` and `data/reports/perception_lane_feedback_release_2026-12-06.json`. O4 topology/route intent, then exits and merges, is next; implementation plan: `docs/plans/o4-exits-onramps-master-plan-2026-12-06.md`.
