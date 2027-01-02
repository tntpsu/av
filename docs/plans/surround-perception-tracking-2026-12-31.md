# Surrounding vehicle perception and tracking

**December 31, 2026 · Offline development plan**

## Goal and scope

For B03 lane changes, B05 exits and B06 merges, estimate where nearby vehicles are, how they are moving and how reliable each observation is. Feed the same estimates to prediction, gap evaluation and recovery. Demonstrate a complete unseen highway encounter using only available measurements for surrounding vehicles. A driver emerging from behind a blocker, an alongside car and an accelerating rear car must remain distinguishable from a clear lane. If the evidence cannot support the maneuver, preserve the existing refusal, hold and recovery owners.

This is a parallel research effort. The [behavior roadmap](../agent/capability_roadmap.md) still governs B05 and B06 releases. B08 cut-ins, B09 degraded inputs and B12 higher speeds require distinct evidence. No new track, model or decision enters the frozen exit qualification or its conditional two-hop follow-up. Do not train v3 during the first stage.

### January 1 update

[Moving-traffic lane fitting and RGB tracking](moving-camera-study-2027-01-01.md) now has a four-view offline prototype. The experiment uses scripted Edit Mode geometry and synthetic camera loss. The native driving path, scene assistance, integrated timing requirements and promotion gates remain unchanged.

The [distant-vehicle follow-up](distant-vehicle-study-2027-01-01.md) improves separation of overlapping boxes and estimates motion from several exposures. Fresh range tests show weaker rear coverage. Keep the work offline pending broader assets, rear-view coverage and integrated timing evidence.

The [rear-camera and handoff study](rear-camera-fusion-2027-01-01.md) compares paired native rear resolutions and starts camera and simulated radar association on straight passing fixtures. Sensor outages still interrupt identity. Native recording, timing and fusion promotion checks remain open.

The [visual continuity experiment](visual-continuity-2027-01-01.md) keeps labels during some radar interruptions using fresh images. Handoffs remain limited by missing side views. Continue with shifted outages and ambiguous crossings before using history for prediction.

The [curved passing study](pass-reacquisition-2027-01-01.md) tests wider side views and reconnecting visual history after a witnessed occlusion. Rear overlap improved, while front overlap fell. Retain the baseline until broader geometry, dropout and runtime checks are available.

The [full-size vehicle and outage study](surround-recovery-2027-01-01.md) corrects the detached car mesh from 1.15 × 1.00 m to 4.43 × 1.80 m. On the revised geometry, the 480 × 240 side views increase both front and rear overlap. A separate restart option confirms more returning vehicles within 300 ms after complete loss. The larger cars block each other for longer, so the old identity and distance figures do not transfer. Test sustained recovery, varied sizes and compute cost before integration.

The [full-size passing follow-up](full-size-pass-history-2027-01-01.md) uses evidence from the nearby blocker to reconnect a returning follower’s history. On new layouts, 18 of 40 hidden followers regained their earlier labels and 106 of 140 passes kept one identity. Blocker evidence accounted for 12 of the 22 misses. Preserve the distinction between history and fresh observed state.

The [three-car study](three-car-order-2027-01-01.md) improved recovery to 24 of 40 on those passes. When three similar cars changed order, 84 of 140 changes were verified on new noisy replays. The main limitation was observing both cars together when a third car overtakes a blocked pair on a bend.

The [curved-pass coverage study](curved-pass-overlap-2027-01-01.md) verified 88 of 140 order changes with the previous observer on fresh noise, 93 with software alone and 123 with wider simulated radar. Eleven of the remaining misses had enough measured positions but unstable identities.

The [identity continuity replay](identity-and-varied-passes-2027-01-01.md) kept the same identity after 606 of 615 interruptions and verified 127 of 140 changes using the same simulated wide radar. New noise gave 122 of 140. On synthetic mixed-size passes, the revised observer reconnected 42 of 240 hidden followers. None of the 60 followers slowing independently regained their original label.

The [independent slowing comparison](independent-slowing-2027-01-01.md) recovered 11 of 120 braking followers and kept 40 of 40 observed replacement histories distinct in synthetic replay. The remaining 109 misses and fresh RGB validation are open. Only the new offline benchmark can request this association.

### Current boundary

* The camera estimates lanes. The existing [forward radar](../../control/radar_sensor.py) serves longitudinal following. Its single selected lead cannot provide multi-object rear coverage.
* [Response observation](../../behavior/response_observation.py) reads native vehicle stations, speeds and registered actor order. Other lane decisions use the simulator lane table. These remain explicitly simulator-assisted until a separate source change passes review.
* [V2](b05-traffic-forecast-v2-2026-12-31.md) consumes complete simulated histories. In 2,444 fast-closing windows, the rear car exceeded its five-second upper estimate 444 times. Of those, 426 involved slowing and accelerating again. This is a prediction issue even with ideal observations. Measure tracking error and forecast error separately.
* Start with the existing T-SENSOR-REAR-CORNER-RADAR-MODEL task. Use continuous synthetic positions for the first experiment. Verify continuous, time-aligned actor poses before using native scenes. Quantized lane-table station is unsuitable as sensor calibration truth.

## Measurement and ownership rules

1. Only the sensor simulator and a separate evaluator can use scene truth. Send the estimator a closed set of timestamped, sensor-local measurements with calibration. Disallow native actor IDs, scene index, true lane and geometry, future trajectory, desired speeds, profiles, hidden modes, truth-derived ordering and perfect visibility masks. Generate track IDs locally. Detector and tracker must run from a saved measurement stream without the truth file.
2. Keep capture, publication, receipt and decision times distinct. Process by measurement time and project forward to the consumer's time. Expose age since the last supporting observation, source, covariance, track lifecycle, ambiguity and missing coverage. Reject impossible clocks, duplicate frames, unsupported calibration and nonfinite data. A predicted state cannot refresh evidence.
3. A point estimate, empty scan or missing track never certifies free space. Occluded and unobserved space remains unknown. Represent both evidence for occupied space and evidence for visible space before proposing any lane decision. Grow uncertainty during gaps. Preserve unresolved threats across expiry for the behavior layer to handle. Never substitute hidden simulator state for a lost detection.
4. Keep units explicit. The first experiment is ego-relative, meters forward and right, seconds for dynamics and integer milliseconds for time. Relative velocity is signed in that frame. Radar reports center range, bearing relative to boresight and signed radial range rate. Bumper clearance, body extent, lane occupancy, map station, ego motion and measurement uncertainty require explicit conversion before planner use.
5. Never use a qualifying drive to design, train or tune. Split by world, traffic family, map and recording before generating variants. Keep counterfactuals, repeated frames and noise realizations grouped. Store manifests, seeds, calibration, code and output hashes. Report missed objects, unmatched tracks, stale time and failures alongside errors on successful matches. Raw frames belong in a bounded development store under the existing storage guard.

## Stages and exit checks

| Stage | Deliverable | Evidence required to advance |
|---|---|---|
| 1. Offline radar | A front and two rear-corner object-level radar emulators, anonymous packets, multi-object tracking and an independent truth comparison on straight roads. | Deterministic packet replay, order independence, no identity or lane leakage, valid uncertainty, a hidden follower revealed after a pass, a visible control, ambiguous associations, dropouts, clutter and time faults. Publish errors and failure counts by scenario. This establishes an instrumented baseline only. |
| 1.5. Compute budget and performance | [Profile zero through three additional cameras](surround-compute-budget-2026-12-31.md) in isolation. Protect the current driving path and measure render, readback, transport, inference, tracking and recording separately. | Complete the staged budget review, including matched integrated timing checks before Stage 2 capture. Hold if the camera deadline, coverage or capacity is unresolved. |
| 2. Native sensor recording | Add disabled-by-default, output-only Unity sensor publishers on an isolated branch. Record exposures, sensor poses, calibration versions, sequence and availability separately from labels. Include rear and flank camera views plus front imagery. | Verify native continuous positions against physical poses, projection and clocks through curves, pitch and stalls. Check each camera's visibility and actual blind regions. Check rendering, transport, recorder latency, dropped frames and disk budget against the existing baseline. Replay a new L3d occluded pair and L4 control. No commands from the new path. |
| 3. Camera detections | Generate visible 2D boxes, masks and occlusion labels from development scenes. Train or evaluate a vehicle detector on RGB only. Project measured boxes with calibration and uncertainty. | Hold out entire roads, lighting, vehicle assets and traffic seeds. Report precision, recall, false positives and depth uncertainty by range, visible fraction, near-side overlap and camera. Include glare, shadows, truncation and unseen vehicles. Check that label buffers, actor order and render metadata cannot enter inference. |
| 4. Surround fusion | Add measured ego translation and yaw, asynchronous updates, covariance propagation, shared-error accounting, camera/radar association, vehicle extents and probability across lane boundaries. Keep track lineage through sensor handoffs and ambiguity. | Compare radar-only, camera-only and fused results on the same retained packets. Exercise opposite sides, alongside passes, adjacent lanes, cut-ins, lane straddling, delayed frames, partial outages, ghosts, reacquisition and split/merge events. Report identity switches, fragmentation, duplicate tracks, visibility time, range/rate/lateral tails and empirical interval coverage by condition. |
| 5. Prediction readiness | Build causal 2 s histories at 10 Hz with explicit missingness, age, source and uncertainty. Compare the existing math, v1 and v2 with paired perfect and estimated inputs where supported. Preserve unavailable windows in the denominator. | Isolate error due to sensing, association and prediction. Test steady traffic and fast rear slowdown/reacceleration separately. Freeze evaluation targets from development data and the planner's required prediction bounds before reserving independent worlds. Only then fit v3 on estimated histories with separate future truth labels. No filling missing histories from truth. |
| 6. Shadow decisions | Build sensor-derived front, side and rear coverage, uncertain vehicle footprints, and gap intervals. Run independent shadow decisions alongside the unchanged incumbent. | Review every optimistic disagreement, missed threat, ambiguous opening, stale commitment and recovery conflict. Include blocked, opening, no-request, abort and already-committed controls. Ground truth remains evaluation-only for this path. Record earliest actionable time, missed opportunities, necessary refusal, comfort, timing and failure reasons. |
| 7. Separate integration and qualification | Propose a versioned sensor-only input contract, explicit health policy, feature switch and rollback. Keep one command owner and the original safety gates. | First show the new path makes identical outputs with truth telemetry removed or permuted after sensor generation. Require zero unsupported clear decisions in the registered negative controls, calibrated conditional bounds, current-source checks, unchanged default behavior and independent review of remaining gaps. Run targeted native drives, exact-source CI and a separately frozen full qualification before any default change. |

### Initial experiment design

Use new development seeds with the prior simulator's actor dynamics. Include fixed-lane passes on both sides, hard or repeated braking, fast closing, late acceleration and steady speed. Add explicit front, blind-sector, occlusion/reveal, empty-scene and sensor-loss fixtures. Check known center geometry analytically. Compare a clean observation stream with degraded measurements of the same scenes and identical capture times. Use the same tracker and calibration in both. Distinguish sensor visibility limits from measurement loss and from tracker failures. Measure current-state error at delivery time and record the cost of waiting for confirmation.

The first rig is a design assumption. Parameter values and matching tolerances are diagnostic, independent of the planner. The initial road frame is straight and nonrotating. Center-ray occlusion by rectangular bodies is an approximation. Object-level radar returns cannot establish pixel detection, radar hardware quality, lane-level coverage or maneuver safety. Treat limited forward and flank visibility as a measured gap for the camera stage.


## Stage 1 implementation and results

**Status on December 31** — Offline radar baseline implemented and checked. [Stage 1.5 timing trials](surround-compute-budget-2026-12-31.md) are underway. Hold native sensor recording until the processing and integrated budgets are demonstrated. No active sensor, camera detector, planner input or v3 training change. Follow the [runbook](../SCRIPT_RUNBOOK.md#surrounding-vehicle-radar-development) to generate new development scenes, inspect the replay or reproduce tracking from packets alone.

### First implementation

| Component | Responsibility |
|---|---|
| [Packet contract](../../perception/surround_radar.py) | Enforce the known calibration, time order, available sensor set and physical measurement domain. Unknown fields including truth annotations fail parsing. |
| [Radar simulator](../../training/surround_sensor.py) | Render anonymous range, angle and radial speed from continuous body geometry. Test center-ray occlusion before adding effects. Sort by measurement so simulator array order cannot identify an actor. |
| [Tracker](../../perception/surround_tracking.py) | Use a relative planar constant-velocity extended Kalman filter, radial Doppler update, gated one-to-one matching per radar and separate tentative, observed and coasting states. Update at exposure and propagate to decision time. |
| [Replay](../../perception/surround_replay.py) | Read packets with no scene input. Reset local identity and clock per episode. Publish uncertainty, age, last sensors and unknown free space. |
| [Study](../../training/surround_study.py), [metrics](../../training/surround_metrics.py) and [review](../../training/surround_review.py) | Render paired streams. Join truth after estimation. Inspect the hidden follower, visible follower, forward approach, blind sector, outage, reacceleration and empty-road controls. |

The synthetic front radar sits 2.2 m forward with 60 m range and ±5° field of view. Rear mounts sit 2.2 m back and 0.9 m to each side, with ±115° boresights, 70° half-angle and 90 m range. Both arms sample synchronously at 10 Hz. Clean measurements retain visibility limits. The degraded arm adds independent Gaussian standard deviations of 0.25 m, 0.8° and 0.25 m/s, an 8% miss probability per visible return, a 2.5% chance of an extra hit per radar per scan and 100 ms receipt delay. These are test parameters without hardware calibration.

A candidate needs support from a second distinct capture within 250 ms. Two simultaneous sensor hits count as one exposure. The estimator rejects scans over 250 ms old. Confirmed tracks can coast for at most 500 ms since their last observation. Competing similar associations between peers can stay unresolved. A predicted position never refreshes age. No observed or expired track issues a clearance. Packet replay supports a synchronous rig and ordered delivery only.

### Development correction

In 40 synthetic worlds with four driver variants each, tentative echoes competed for subsequent observations of established cars. We gave established tracks first consideration inside the original association gate. We kept the initial run, then repeated both arms with identical packet and truth hashes. On the degraded arm consecutive ID changes went from 11 to 0 and unmatched confirmed track samples from 94 to 0. The same 35,417 object samples matched in each run. This does not establish identity through longer gaps or closely spaced crossing vehicles.

### Fresh development check

Seed `2026123104` produced 60 new worlds across delayed acceleration, fast acceleration, fast deceleration, longer release between brake pulses and repeated braking. Four variants per world yielded 240 episodes per arm. The 14 extra scripted controls are scored separately. Each arm had 28,800 dynamic decision frames and 86,400 individual car samples. Static geometry classified 51,646 as visible at capture. Of the remainder, 15,193 exceeded forward range, 14,891 were in front outside angular coverage, 3,853 were outside rear coverage and 817 were occluded.

Matching uses a one-to-one center error limit of 2 m at decision time. Tentative tracks do not count. Coasting tracks can match but are reported separately. Values below are descriptive for this synthetic mix. Repeated samples and driver variants share worlds.

| Dynamic measure | Clean | Degraded |
|---|---:|---:|
| Visible samples with a newly updated confirmed match | 50,973 / 51,646 | 46,535 / 51,646 |
| Visible samples matched including coasting | 50,973 / 51,646 | 50,629 / 51,646 |
| All matched samples including brief tracking beyond view | 52,361 | 51,653 |
| Unmatched confirmed track samples | 0 | 1 |
| Consecutive identity changes | 0 | 0 |
| Reacquisitions after gaps | 49 | 56 |
| Matched 95th percentile absolute longitudinal error | 0.020 m | 0.186 m |
| Matched 95th percentile absolute lateral error | 0.003 m | 0.602 m |
| Matched 95th percentile absolute relative forward speed error | 0.021 m/s | 0.496 m/s |
| Matched longitudinal residual within two estimated standard deviations | 52,345 / 52,361 | 50,906 / 51,653 |

The unmatched track at 4.6 s in zero-based episode 43 was coasting at 500 ms age during braking. Its center was about 2.02 m from the car. Keep it as a miss. Small conditional errors cannot compensate for absent coverage. Zero consecutive ID changes excludes gaps. The overall uncertainty count is not proof of calibrated tails.

For both arms we copied just the scan streams to a separate directory and replayed them in fresh processes without supplying labels. Both compressed outputs matched byte for byte. The [targeted tests](../../tests/test_surround_tracking.py) cover clocks, false hits, ambiguous association, occlusion, side-by-side targets, outages and expiry, local identity, reproducibility, uncertainty and evidence tampering.

### Consequence for v3

The current prediction interface needs two seconds of the target, its leader and its follower at 10 Hz. We checked 21 samples at each of four anchor times per episode. The evaluator used truth matches only to count whether stable IDs existed. This is an optimistic diagnostic because real inference must also identify which car fills each role.

| Continuous support across 960 anchors | Clean | Degraded |
|---|---:|---:|
| Target with fresh updates | 532 | 98 |
| Target including coasting | 548 | 547 |
| All three with fresh updates | 56 | 0 |
| All three including coasting | 61 | 57 |

The first 240 anchors include startup before confirmation. Even after excluding them, at most 57 of 720 degraded windows supported all three vehicles with coasting. This rig cannot support the existing complete-history assumption. Do not use oracle filling or discard difficult windows to claim readiness.

### Next work in order

1. Resolve the camera compute budget in Stage 1.5. Review the [isolated worker measurements](surround-worker-2026-12-31.md), then resolve memory pressure and the remaining sensor and transport costs before testing a separate shadow path. Preserve the existing timing limits.
2. Map the forward flank gaps using fixed calibration targets, curves and overlapping traffic. Record front and flank camera views on an isolated native development source. Prioritize the adjacent-ahead zone and retain direct rear and occlusion controls. Add measured frame age and a sensor-off control for every stream.
3. Compare camera-only and radar-plus-camera recall by sector on the same new episodes. Include lateral movement, near-parallel cars, close-range overlap, a second follower and full sensor loss. Preserve ambiguity and track age at the predictor interface.
4. Design a variable-neighbor input with observation masks, elapsed time and separate coasting flags. Measure support through the same full denominator, including cold start. Revisit v3 only after the prediction-readiness checks above.

The retained fresh plan SHA-256 is `dab9f2c920ff695d76cf984cd2e6cff6e88bc58ce26a9c130299e1817e983a15`. The metrics SHA-256 is `b0e66f2bd3e28562ea49c25b9a9d19e0e64b766e65e69d3d78e90b6eb9a7a150`. The local completion receipt includes both packet streams, tracks and labels.
