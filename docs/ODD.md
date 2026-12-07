# Operational Design Domain (ODD)

**Camera-led lane feedback released — 2026-12-07 08:04 EST:** `camera_lane_map_context` is the normal lateral-feedback default. All 39 registered cases in each display regime pass (78 unique cells), five matched baseline/camera pairs per regime pass, and both normal-default loading probes pass. Minimum actual moving camera-command availability 99.1786%; minimum layer 96.0037; minimum empirical position/body/course three-sigma coverage 100.0000%; maximum lane-position estimation error 0.05526 m. Measured maneuver tracking overhead is at most 0.1950, within the unchanged 0.50 reserve. The frozen refined CNN, speeds, controller laws/gains, scoring bars and 200 ms native freshness deadline are unchanged. Maps still provide route geometry and assisted GNSS/map-station localization; own sensors are simulated, and rear traffic remains `gt_lane_table`. Raw truth stays separate for grading/protection; unavailable camera state requests a stop and never a truth-steering fallback. Eighty byte-identical qualified recordings are published; failed and interrupted attempts remain uncredited. Rollback: `config/exp_ab_lane_reference_lane_model.yaml`. See `docs/plans/perception-lane-feedback-integration-report-2026-12-06.md` and `data/reports/perception_lane_feedback_release_2026-12-06.json`. O4 topology/route intent, then exits and merges, is next; implementation plan: `docs/plans/o4-exits-onramps-master-plan-2026-12-06.md`.


Defines where, when, and how this AV system is designed to operate.

---

## System Capabilities

- **Primary function:** Camera-led lateral feedback with mapped planning/localization and simulated rear-traffic assistance for lane keeping and registered traffic maneuvers on synthetic tracks and open I-79 corridor sections. The car is scored against the selected lane at the car (`ground_truth/selected_lane_cross_track_road_frame_at_car`).
- **Speed is scored (2026-10-11):** the `SpeedCompliance` layer grades utilisation of the allowed speed; the unified velocity profile is the ONLY curve-speed owner (`trajectory.speed_owner_mode: unified_profile` since 2026-10-18; `lateral_accel_budget_g` 0.08 → 0.10 on 2026-11-11 → **0.12 on 2026-11-19**)
- **Speed governed:** today's target is 12.0 m/s on every road (15 m/s on the highway ACC scenarios), curve-capped by the 0.12 g velocity profile; 25 m/s was validated once on autobahn_30 under the NMPC (2026-03, disabled since) and is historical, not current
- **Single scripted traffic actor supported for Step 5 ACC validation**
- **ACC lead following supported for one same-lane lead actor on validated highway scenarios**
- **Single-actor wrong-target rejection supported for:**
  - adjacent-lane same-direction actor
  - oncoming straight actor
- **Lane change (LANDED 2026-11-12, PROMOTED 2026-11-13 12:30 — `behavior.lane_change.enabled: true`; the path sized for the car's lateral budget with the identified tracking-overhead ratio — 0.47 at 12:30, 0.50 that evening; on the corrected pose-clock ruler of 2026-12-01 it reads 0.16–0.27, T-LC-OVERHEAD-RATIO-ON-CORRECTED-RULER open, the user's):** MOBIL on the production IDM decides the target lane on roads whose track YAML permits it (`lane_change_permitted: true`, only `highway_3lane`); executed as a geometric reference path (distance-travelled quintic) that every lateral writer tracks; one adjacent-lane change behind one scripted lead (harness L1–L4; Unity scenario `highway_3lane_l2_pass_slow_lead`)
- **Lane-change timing guard is lead-aware (PROMOTED 2026-12-02 01:15 — `behavior.lane_change.in_time_prediction: idm_following`, kill `commit_speed`):** before a commit the planner predicts the in-lane time of the car DRIVEN by the production IDM behind the lead it is leaving, that lead's filtered braking extrapolated, against `max_duration_s` less an identified 0.5 s margin (T-LC-IN-TIME-BRAKING-LEAD). In the ODD this means: a 0–8 m/s stop-and-go lead beside a free lane is FOLLOWED, not passed (Unity A/B round 1, both cadence regimes — the fitting window lasts 0.4–0.7 s per cycle, under the 1 s confirmation; the commit-speed rule committed on the braking phase and failed 4 of 4), and the slowest CONSTANT lead the car passes is ≈ 7.3 m/s (was ≈ 6.7). See `project_multilane_highway.md`.
- **Mixed traffic on the validated roads (O2, 2026-11-25 → 12-01):** a lead plus a second actor — a follower in the target lane (L3, L3b–d, C4), a blocked passing lane (C2, C6, L4), reactive IDM actors (`reaction: idm`) — through Unity's ground-truth per-lane traffic table (`traffic_source: gt_lane_table`, Phase 4 2026-11-14) on highway_3lane and the I-79 corridor sections; the O2 corridor traffic gate read 12 / 12 cells on 2026-12-01 (for the user to confirm, `docs/agent/roadmap.md`). Not tested: dense or oncoming traffic, a change on a tight arc, a lead braking in the TARGET lane.
- **No intersections, no pedestrians**
- **Simulation only** — Unity 6.4 (6000.4.1f1, URP 17.4; upgraded 2021.3 LTS → 6000.3 → 6000.4; see `project_unity6_shader_crash.md`)

**Capability roadmap (2026-11-03, user decision; Phase 0 — the LaneCompliance scoring layer — done 2026-11-08, absent from scores until the behaviour layer records `control/target_lane_index`):** lateral tracking is no longer the gap on any validated track (see Validated
Tracks); the next capability tier is **multi-lane highway with lane change** (needs multi-lane ground truth + a lane-selection /
lane-change scoring layer designed BEFORE the behaviour code), then **object avoidance** (needs the same behaviour layer plus a
second actor). Intersections and pedestrians stay out of the ODD; mixed traffic entered it with the I-79 corridor outcome (O2, 2026-11-25 → 12-01). Gated on two weeks of nightly suite-history
(`tools/analyze/suite_history.py`) so a base-ODD regression is visible without reading runs.

---

## Track Constraints

| Parameter | Limit | Source |
|---|---|---|
| Max grade | ±10% (GRADE_MAX_SAFE_PCT) | `tools/scoring_registry.py` |
| Min curve radius | R ≥ 10m (κ ≤ 0.10) | `tests/test_track_coverage.py` |
| Max curve radius | R ≤ 1000m (κ ≥ 0.001) | `tests/test_track_coverage.py` |
| Speed range | 0–25 m/s | `config/av_stack_config.yaml` (target_speed) |
| Road width | 7.2m standard | Track YAML default |
| Track type | Closed loop only | Elevation/heading must close |

---

## Sensor Assumptions

- **Single forward camera** — Unity renders at 60 FPS; the Python pipeline runs at ~21.6 Hz (the '13 FPS' figure was a synthetic capture counter, fixed 2026-10-05)
- **Lane detection:** the refined segmentation CNN is active on every frame (`segnet_best.pt`, SHA256 `0f248764…`, format `segnet_rgb_refine_v1`, promoted 2026-12-05). All 39 registered cases pass in each display state. Steering now consumes the shared camera-derived body/course/lane state with static map context; unavailable feedback requests a stop. The qualified default and all retained assistance are pinned in `data/reports/perception_lane_feedback_release_2026-12-06.json`. Training workflow and consumed-test restrictions: `training/TRAINING_GUIDE.md`; validation: `data/reports/o5_perception_model_promotion_2026-12-05.json`.
- **CV pipeline** only via the `--use-cv` flag, or when the segmentation checkpoint is missing
- **Simulated forward radar/lead telemetry** for Step 5 ACC scenarios
- **Lead association is producer-side and single-target only**
- **No LIDAR. Assisted GNSS/map station:** simulated global planar position and a first-frame map-station seed support localization; this is not validated noisy physical GPS. Scalar speed, gyro, own wheel and yaw-free gravity are simulated own-sensor inputs.
- **Static map geometry** provides grade, curvature and lane topology for planning; raw ground truth is retained separately for independent grading/protection.
- **Pitch/roll telemetry** reflects chassis orientation, not road surface (Unity WheelCollider suspension keeps chassis level)

---

## Control Modes

**Current (2026-11-03).** LMPC is the default lateral controller; classical Stanley owns tight curves; Pure Pursuit is the
solver-failure fallback only. Every curvature is signed +left (2026-10-17). Measurement conventions: lateral error scored AT THE CAR
(2026-09-28), every rate on `vehicle/unity_time` or a verified recorded clock (2026-10-05), out-of-lane and heading in the at-car
frame (2026-10-15); `tools/analyze/lint_recording_invariants.py` checks a recording's sign/frame/clock/gain contracts before any
number is quoted (2026-11-03).

| Mode | Speed Range | Curvature | Activation (2026-11-03) |
|---|---|---|---|
| Linear MPC (LMPC) | ≤ 20 m/s | map κ < 0.015 | **Default lateral controller.** 2DOF decomposition; `mpc_curvature_sign -1.0`, inter-frame writer on the signed map curvature; speed-gated actuator-lag model; plant-gain model `kinematic` (understeer model landed 10-21, kill-switched OFF — T-LMPC-LOOP-DESIGN-CORRECT-MODEL) |
| Stanley (tight curve) | ≤ 20 m/s | map κ ≥ 0.015 (R ≤ 67 m) | **PROMOTED 2026-10-16** (`control.regime.stanley_tight_curve_routing`): source-aware sign, radians, `gt_path_tangent` heading, map-horizon FF with 0.35 s preview, steer command normalised by Unity's per-frame `maxSteerAtSpeedDeg` (2026-10-17). s_loop Traj 82→96, hairpin 49→97.5 |
| Stanley (low speed) | v < 2 m/s | Any | Launch / crawl |
| Pure Pursuit (PP) | Any | Any | **Fallback only** when the LMPC solver fails; PP recovery term retained |
| Nonlinear MPC (NMPC) | **DISABLED** | — | Kinematic model can't compete; needs dynamic bicycle + sysid tire params (`project_nmpc_sloop_tuning.md`) |
| Speed owner | — | — | `unified_profile` velocity profile is the only curve-speed owner (2026-10-18), at 0.12 g since 2026-11-19 (0.10 g 11-11, 0.08 g before); comfort governor / curve preview / horizon guardrail / curve cap / 7 m/s guardrail retired (`legacy_chain` kill-switch). Speed-margin probes above 0.12 g passed (hill 0.15 g = 12.0 m/s on R100, s_loop 0.17 g = its posted 8.04 m/s, hairpin 0.15 g); no step beyond 0.12 g is certified |
| Lane-change planner (behaviour) | v ≥ 0.5·v0 | roads with `lane_change_permitted` | MOBIL on the production IDM (PROMOTED 2026-11-13); path in distance travelled sized for the car's budget; abort = reachable set (2026-11-14); in-time guard predicts the car behind its lead (`in_time_prediction: idm_following`, PROMOTED 2026-12-02, kill `commit_speed`) |

<details><summary>Historical control-mode table (Stage 2, superseded 2026-10-16)</summary>

| Mode | Speed Range | Curvature | Activation |
|---|---|---|---|
| Stanley | v < 4.5 m/s | Any | Low-speed fallback (parking, hairpin entry) |
| Pure Pursuit (PP) | Any | Any | Primary controller (Stage 2); PP recovery term handles perturbation |
| Linear MPC (LMPC) | v > 4.0 m/s | κ < 0.020 (R > 50m) | Straights and gentle curves on ACC scenarios |
| Nonlinear MPC (NMPC) | **DISABLED** | — | Kinematic model can't compete with PP; needs dynamic bicycle + sysid tire params (see `project_nmpc_sloop_tuning.md`) |
| Regime switching | — | Hysteresis bands | PP↔LMPC: 30-frame hold, 15-frame blend. Lateral-accel budget `κ×v²` unified selector (threshold 1.5) |

</details>

**Step 4 change (2026-03-17):** LMPC is now the primary lateral controller above ~4 m/s. Curvature guard (`mpc_max_curvature=0.020`) prevents MPC on R≤50m curves. Per-track overlays raise `mpc_min_speed_mps` where needed.

**Step 5 change (2026-03-23):** NMPC added as high-speed regime (scipy SLSQP, analytical adjoint gradient, 10–14ms solve). Validated at 25 m/s on autobahn_30 (97.5/100). `lmpc_nmpc_blend_frames=30` and `lmpc_nmpc_min_hold_frames=40` reduce regime chatter at the LMPC↔NMPC boundary.

**Stage 2 update (2026-04-09):** Regime inversion — PP is now primary for curves (not MPC). See `project_mpc_primary.md` for the reversal rationale. NMPC disabled pending dynamic bicycle model implementation.

**PP recovery term (2026-04-18):** Continuous smoothstep lateral-error correction upstream of rate/jerk limiters replaces orchestrator post-limiter multipliers. Hairpin_15 Control 80→100, jerk 30.08→18.0. See `project_pp_recovery_term.md`.

**Decomposed MPC reference (2026-04-20):** H2 regression resolved — `mpc_e_lat_reference_mode: at_car_gt_legacy` + `mpc_ff_decomposition_enabled: true` separate the bundled `lookahead_offset = d + Ld·sin(e_h) + Ld²·κ/2` into independently-tunable cost terms. H2 restored 79 → 99.4 with ACC active. Frenet shadow telemetry retained for diagnostics. See `project_h2_damping_on_straights.md` and plan `.claude/plans/decomposed-mpc-reference.md`.

**q_lat auto-derived from track curvature (Step 4+5):** Both `mpc_q_lat` (LMPC) and `nmpc_q_lat` (NMPC) are automatically scaled via centripetal acceleration formula `q_lat = base × (v²×κ / v_ref²×κ_ref)`. No per-track manual override needed.

### Grade Compensation

- **Feedforward** in both PP and MPC longitudinal paths
- **Source:** `roadGrade` from GroundTruthReporter (NOT pitch telemetry)
- **EMA smoothing:** `grade_ema_alpha` (default 0.3, hill tracks use 0.15)
- **MPC clamp:** `grade_clamp_rad = 0.15` (~8.5°)
- **FF gain:** `grade_ff_gain` (default 1.0, Unity physics calibrated at 1.8)
  - Unity WheelCollider applies rolling resistance + tire friction that scales with slope
  - Simple `g·sin(θ)` only models the gravity component
  - Gain of 1.8 compensates for the additional Unity physics forces

---

## Environmental Constraints

- **Dry road** — no wet/icy conditions modeled
- **Daylight** — no night/low-light scenarios
- **No weather effects** — no rain, fog, glare
- **Traffic limited to the registered scripted/reactive lead, follower and blocked-lane scenarios**; rear/side traffic state comes from Unity, with no sensor-based rear/side perception claim
- **No intersections or urban traffic interactions**
- **Simulation only** — Unity 6.4 (6000.4.1f1); no real-world deployment validation

---

## Known Limitations

1. **Pitch telemetry is dead on slopes** — Unity WheelCollider suspension keeps chassis level. Use `roadGrade` (from GroundTruthReporter) as the authoritative grade source.
2. **Grade FF gain calibrated to Unity physics** — The 1.8× gain compensates for Unity-specific rolling resistance. Real-world deployment would need re-calibration.
3. **No banking support** — Road superelevation is not modeled. Lateral dynamics assume flat cross-section.
4. **Curvature preview requires map data** — Lane polynomial curvature amplifies noise quadratically at distance. Map curvature via `_map_curvature_at_distance()` is exact.
5. **Segmentation model requires training** — Default model must be trained on track-specific data. Untrained model falls back to CV pipeline.
6. **Wrong-target traffic coverage is still single-actor** — adjacent-lane and oncoming reject scenarios are supported in isolation, but not with a simultaneous lead vehicle.
7. **Mixed traffic is not yet in the ODD** — *RESOLVED 2026-11-14 → 12-01*: Unity's per-lane traffic table (`gtLaneLeaderGapM` / `gtLaneFollowerGapM` and speeds, `traffic_source: gt_lane_table`) gives MOBIL a leader and a follower per lane; the O2 corridor traffic gate read 12 / 12 cells on 2026-12-01. Historical: multi-actor association/ranking was planned work.
8. **Wrong-target reject scenarios are contract checks, not clean trajectory-quality references** — current free-flow highway reject runs can expose an unrelated high-speed mild-curve lateral weakness.
9. **ACC stop-scenario brake authority** — *RESOLVED 2026-09-22* (four stacked causes: cutout hand-off, jerk-cooldown pin, radar range offset, standstill EB latch — `project_acc_g2_cutout_and_cooldown_mechanism.md`; G2 now 99.3). Historical text: *substantially superseded 2026-08-12.* Fresh runs put H5 at **93.9 GREEN** (TTC min 3.06 s, 0 e-stops, 0 near-miss), up from a 97-day-stale 62.5 ORANGE. G2 remains the one real gate violation at **TTC min 1.52–1.55 s** against a 2.0 s gate (5-run median score 73.1, identical under both reference modes). Do **not** tune `idm_comfortable_decel` — see `project_acc_brake_authority_findings.md`.
10. **s_loop PP ceiling** — *superseded 2026-10-16:* Stanley owns κ ≥ 0.015 and s_loop's at-car RMSE is 0.067 m (Trajectory 96.7). Historical: 0.111 m RMSE floor was kinematic model-plant mismatch on PP; LMPC cannot improve curves here. 2DOF / preview weighting implemented but DISABLED (no RMSE gain). See `project_rmse_structural.md`.
11. **NMPC disabled** — Kinematic bicycle model cannot compete with PP on validated tracks. Re-enabling requires dynamic bicycle model with sysid tire params. See `project_nmpc_sloop_tuning.md`.
12. **Unity 6 + macOS 26 shader crash** — `WarmupAllShaders` crashes on Mac Mini + macOS 26. Disabled in `ShaderPrewarmer.cs`; async shader compilation replaces it.
14. **Path weave sits in the motion-sickness band** — the lateral path oscillates at **~0.24 Hz** (4.1 s period), inside ISO 2631-1's motion-sickness band (0.1–0.5 Hz) and *below* the ride-comfort band our accel/jerk P95 gates address. Under the promoted `lookahead` reference the weave is 1.41 m peak-to-peak (MSDV 5.86); under the superseded `at_car` it was 3.32 m and reached the lane edge (MSDV 8.35, ISO "uncomfortable"). Amplitude-only gates cannot see this. Measure with `tools/analyze/analyze_ride_comfort.py`.
15. **Longitudinal speed hunting is also in-band** — dominant frequency ~0.157 Hz (6.4 s), peak-to-peak ~1.1 m/s. Small in amplitude (a_w RMS 0.153 m/s², ISO "not uncomfortable") but not currently gated.
16. **Distractor-guard off-road failure does not reproduce** — the systemic guard → lane-suppression → off-road failure (H9 historically pitch ±83°, roll ±172°, 12–14 m off lane) shows **no crash signature on any of 14 scenarios** as of 2026-08-12: max |pitch| 5.1°, max |roll| 6.4°. Treat as likely fixed; verify before re-opening.

17. **ACC LongitudinalComfort was unreliable on brake / stop-go scenarios** — *RESOLVED 2026-11-03 the same day* (uniform differentiation grid, gate 6.0 = the comfort convention; h3/a2/g1 read 100 again, h5 97.8, h6 93.9 — h6's 7.2 m/s³ close-gap braking is the one honest breach left). Historical text: the "ACC Following Jerk P95 (filtered)" gate value is a second difference of EMA'd speed divided by the jittery per-frame dt twice; ~80 % of it is cadence jitter (uniform-dt recompute 12–17 → 1.4–3.5 m/s³), so the layer flips 100 ↔ 92 ↔ 85 on noise around the 15.0 gate on h3/h5/h6/a2/g1/g2. The per-scenario sweep gates (PASS 13/0/1) are the truthful ACC verdict until T-METRIC-ACC-JERK-CADENCE-JITTER lands.
18. **Stanley routing arm is not in the runtime snapshot** — *RESOLVED 2026-11-03* (`control.regime` block added to the snapshot; verified on recording_20261103_232521, lint 0 WARN). Historical: `control.regime.stanley_tight_curve_routing` is absent from `meta/runtime_config_json`, so an A/B on the promoted routing cannot assert its arm from the recording (T-SNAPSHOT-STANLEY-ARM-KEY; found by the invariant lint on every 2026-11-03 recording).
19. **hairpin_15 tight-curve residue** — Trajectory 93.8 / Perception 94.0 after the Stanley promotion (overall 49 → 97.7); instability, not tracking.
20. **mixed_radius Control oscillation-growth deduction** — Control 94.5 (from 97.6 over the previous five runs); partly a scorer run-end window artefact (T-METRIC-OSC-GROWTH-END-WINDOW open), partly real.
21. **Speed compliance by design — RESOLVED by the budget steps** (hill_highway SpeedCompliance 89.9 → 100 at 0.10 g on 2026-11-11; s_loop 86.6 → 99.6–99.7 at 0.12 g on 2026-11-19, both cadence regimes). History: at 0.08 g hill read 90.3 and s_loop 53.9, and the step was held on hill's LMPC speed margin (T-LMPC-LOOP-DESIGN-CORRECT-MODEL) until the 11-10 loop re-base. **2026-11-08:** s_loop's R40 profile speed (5.60 m/s) is exactly 0.70 × its 8.0 m/s limit, the layer's under-utilised threshold; until the WheelCollider tyre limit cycle was fixed (limitation 22) the car's ±0.2 m/s noise straddled it (SpeedCompliance 53–60), and with the clean hold at 5.55 it sits just under (55–57). Only the budget moves this layer.
22. **Unity plant guards fixed 2026-11-04/08** — three plant-side defects the controller had been fighting: the WheelCollider brake locked at any input below 9 m/s (brake is a deceleration request since 11-04); a speed-prevention band attenuated throttle ×0.15 above 90 % of the posted limit (off since 11-08); and the WheelCollider tyre, stepped once per 33 ms GT-sync physics step, limit-cycled in the 5–9 m/s band with forward slip ±0.45 (sub-stepped 8× since 11-08). Each is recorded as an arm (`vehicle/brake_accel_applied_mps2`, `vehicle/throttle_effective`, `vehicle/tyre_substeps`) and linted (`brake_gain_by_speed`, `throttle_band`, `wheel_slip_band`). Never compare low-speed longitudinal numbers across those three rebuild dates.
23. **Lane change sensing is one actor** — *RESOLVED 2026-11-14 (Phase 4, `traffic_source: gt_lane_table`; the radar candidate is the kill-switch `radar_candidate`, which cannot see a follower)*. Historical: Unity reports one forward-radar candidate (lane, signed arc distance, speed); MOBIL's per-lane leader / follower view is that one actor, so a second car in the target lane is unseen (the harness models N actors; L3 / L4 run there only). Vision lane assignment is corrected on the validated L2/C1 cases (§27); traffic sensing still uses the GT per-lane table. The LaneCompliance lateral-accel term reads a one-lane-width step on an ABORTED change (its own reference reverts). The free-flow speed used by MOBIL is the planner's target; the ACC overlay's 2.5 s headway makes a leader ~100 m ahead at the same speed worth ≈ 0.3 m/s² — an eager second change on an empty left lane is MOBIL's answer at Δa_th 0.3 (no keep-right bias yet).
24. **A 0–8 m/s stop-and-go lead beside a free lane is followed, not passed** (2026-12-02, `in_time_prediction: idm_following`): on Unity the window in which a change fits lasts 0.4–0.7 s per lead cycle, under `confirm_s` 1.0, so the lead-aware guard never commits; the commit-speed rule committed on the braking phase and the change was scored failed (in lane after 6.55–7.58 s). The slowest CONSTANT lead the car passes moves from ≈ 6.7 to ≈ 7.3 m/s — the 0.5 s margin's cost; `min_speed_ratio` 0.5 keeps the other fitting window (the lead's acceleration phase, ego 5.3–5.8 m/s) closed. Accepted by the user 2026-12-02 as the ODD. See `project_multilane_highway.md`.
25. **The in-time margin is Unity-validated only on closing-speed commits** — 0.5 s identified on the lane-change harness (truth − prediction median +0.30 / max +0.60 s); on Unity (C1, C4, L2–L5) the prediction is conservative by 0.10–0.20 s, but no braking-lead commit has occurred on Unity (the guard refused them all), so that case has no Unity sample. No in-flight abort exists for a lead that brakes harder than its extrapolation (Phase 2, not built).
26. **The curve-speed cap lags behind a lead** (T-ACC-CURVE-OWNER-WITH-LEAD-UNTESTED, harness 2026-12-01): on ACC-owned frames the deceleration into a curve is IDM's free-road term, which fades near v0 — the following car enters an R40 cap 7–9 % fast (0.138–0.142 g vs the 0.12 g budget) where the free car is at its cap. No road at today's speeds binds a curve behind a lead, so no Unity scenario; strict-xfail reproducer `tests/test_acc_closedloop.py::TestCurveCapWithLead`; the fix (the binding owner delivers its own deceleration) is the user's to schedule.

13. **Unity segfault ceiling (partially refuted 2026-04-20)** — Historical observation of segfaults after ~36 consecutive launch/kill cycles. Empirical 7-cycle sweep with zero segfaults suggests the ceiling was caused by synchronous `WarmupAllShaders` (fixed in `ShaderPrewarmer.cs`, see `project_unity6_shader_crash.md` and `project_unity_cycle_ceiling_lifted.md`). Rebuild-every-3 ritual may be unnecessary; full 36+ cycle validation still pending.

### Scoring threshold update (Stage 2)

All layers must be ≥95 to pass (not 60/80). See `feedback_layer_score_threshold.md`. This is stricter than the comfort-gate baseline and reflects the "all-layers-≥95 goal" tracked on the six lateral base tracks and 15 ACC scenarios (suite history: `data/reports/suite_history.jsonl`).

---

27. **Ego-lane perception corrected; broader O5 coverage remains** (2026-12-05): `nearest_pair` + `lane_model` were promoted after the
16-cell round-3 A/B (L2, C1, s_loop, highway_65; both cadence regimes; all preregistered criteria met). Perception is 97.5–100 on B;
all other layers stay within 0.31 of A. One extra awake mask capture each on hairpin_15 and hill_highway gives Perception 100 and every layer ≥ 95.
These are not a both-regime gate on the other traffic scenarios, dense/abort cases, or every real-road geometry. The one-line completion uses
the lane model's width and the existing GT lookahead depth; at that historical checkpoint lateral steering still followed the map lane model (superseded by the qualified camera-feedback release above). This is not vision-only driving.
Full rollback: `config/exp_ab_perception_ego_lane_decoder_legacy.yaml`. The accuracy-aware scorer includes Perception in lane-change gates with
no report-only exemption. Hairpin/hill speed-profile warnings and the hairpin map-odometer warning also occur in the registered goldens and remain open.

**2026-12-05 width-recovery follow-up:** current default `nearest_pair` / `lane_model_width` completes one observed boundary with the valid physical lane width, rather than reusing a potentially multi-lane historical fit. Five fresh paired cells pass; production L3/L3b/L3c/L3d/L4/L5/C4 × both regimes: 14/14 quality passes (Perception 96.89–99.20, every layer >=95, no collision/e-stop/lint FAIL). Behavior WARN cells: none. Prior `lane_model` mode remains in `config/exp_ab_perception_single_line_completion_history.yaml`. This is map-supported completion, not a vision-only or new-checkpoint result; model left-edge omission and broader following/geometry coverage remain. `data/reports/o5_remaining_coverage_2026-12-05.json` preserves all attempts and source proof.

**2026-12-05 broader follow-up:** all 39 registered awake cases pass on unchanged production settings/April weights; the five full sections each have Perception 100 and no warning/safety event. Fourteen asleep cases pass; 25 await user idle-display time. The separate trained candidate misses its offline paint-accuracy target and is not active. These results retain map/GT-supported steering/completion and the existing speeds. Reports: `data/reports/o5_broader_coverage_2026-12-05.json`, `data/reports/o5_geometry_training_2026-12-05.json`.

## Validated Tracks

**2026-12-05 perception validation:** fresh round-3 A/B, 16 cells, source settings and cadence verified from each recording; 0 collisions/e-stops,
lint 0 FAIL on every B cell; every B layer ≥ 95; pair delivery and valid-pair accuracy coverage 100%. Report: `data/reports/o5_decoder_validation_2026-12-05.json`.

| Case | Regimes | B Perception | Scope |
|---|---|---|---|
| L2 three-lane pass/return | asleep / awake-mixed | 97.86 / 97.93 | two successful changes, LaneCompliance 100 |
| C1 corridor pass/return | asleep / awake-mixed | 97.54 / 99.01 | two successful changes, LaneCompliance 100 |
| s_loop / highway_65 | asleep / awake-mixed | 100 / 100 | identity criteria met vs A |
| hairpin_15 / hill_highway | awake-mixed only | 100 / 100 | one diagnostic mask recording each; every layer ≥ 95; existing warnings as §27 |

**Historical measurements, 2026-11-03** (superseded by later stack/scorer epochs; fresh batch, commit ee9003eb; LMPC default + Stanley κ ≥ 0.015; unified_profile @ 0.08 g; scored at the
car on the real clock). Rule: every layer ≥ 95. Safety 100, 0 e-stops, 0 out-of-lane on all six.

| Track | Grade Range | Min Radius | Overall | Lowest layer | Rule | Why | Config |
|---|---|---|---|---|---|---|---|
| highway_65 | Flat | R800 | 99.8 | Trajectory 99.2 | ✅ PASS | — | `mpc_highway.yaml` |
| sweeping_highway | Flat | R300+ | 99.4 | Trajectory 97.6 | ✅ PASS | — | `mpc_highway.yaml` |
| hill_highway | ±5 % (straights only) | R100 | 98.8 | SpeedCompliance 90.3 | ❌ by design | 0.08 g budget (limitation 21) | base config |
| mixed_radius | Flat | R40–R200 | 98.3 | Control 94.5 | ❌ | oscillation growth (limitation 20) | `mpc_mixed.yaml` |
| hairpin_15 | Flat | R15 | 97.7 | Trajectory 93.8, Perception 94.0 | ❌ | tight-curve residue (limitation 19) | `mpc_hairpin.yaml` |
| s_loop | Flat | R40 | 95.0 | SpeedCompliance 53.9 | ❌ by design | 0.08 g budget (limitation 21) | `mpc_sloop.yaml` |
| highway_3lane | Flat, 3 lanes | R500 | 97.4 | Perception 77.0 | ❌ | 2026-11-11 PM: launch 0.000 m after the crossfade-partner fix (was 1.06 m); only the CV perception pairing on dashed dividers remains (T-PERC-MULTILANE-CV-FALLBACK, report-only) | — |
| autobahn_30 | Flat | R600 | 97.5 (Apr, NMPC baseline; NMPC disabled) | — | — | not in the nightly sweep; autobahn ACC scenarios A1/A2 run at 25 m/s | `mpc_autobahn.yaml` |

At-car lateral RMSE 0.016 m (highway_65) … 0.125 m (hairpin_15). Trend and per-run deltas: `python3 tools/analyze/suite_history.py
report --family lateral` (ledger since 2026-11-03, backfilled to April).

**Speed-limit utilisation (scored since 2026-10-11 as the SpeedCompliance layer, 8 %).** Median speed vs allowed on the 11-03 batch:
highway_65 / sweeping_highway / mixed_radius / hairpin_15 **1.00**, hill_highway **0.90**, s_loop **0.54**. The binding constraint is the
unified velocity profile at `lateral_accel_budget_g: 0.08` (the old `a_lat_tracking_budget_g 0.05` governor chain was retired
2026-10-18). Since then the budget stepped to 0.10 g (2026-11-11: hill 1.00) and 0.12 g (2026-11-19: s_loop SpeedCompliance 99.6–99.7).

<details><summary>Superseded 2026-08-13/15 table (lookahead_gt_legacy era, utilisation unscored)</summary>

Scores re-measured 2026-08-13/15 on fresh recordings under
`mpc_e_lat_reference_mode: lookahead_gt_legacy` (promoted 2026-08-15, ce5e7f8).
Everything before that date was measured under the superseded `at_car` setting.

| Track | Grade Range | Min Radius | Speed Target | Score | Trajectory | Config |
|---|---|---|---|---|---|---|
| s_loop | Flat | R40 | 12 m/s | 99.0 | 96.3 ✅ | `mpc_sloop.yaml` |
| highway_65 | Flat | R800 | 15 m/s | 99.5 | 98.0 ✅ | `mpc_highway.yaml` |
| hairpin_15 | Flat | R15 | 4 m/s (capped) | 98.5 | 95.0 ✅ | `mpc_hairpin.yaml` |
| mixed_radius | Flat | R40–R200 | 12 m/s | 98.7 | 95.4 ✅ | `mpc_mixed.yaml` |
| sweeping_highway | Flat | R300+ | 15 m/s | 98.3 | 93.9 ❌ | `mpc_highway.yaml` |
| hill_highway | ±5% (straights only) | R100 | 12 m/s | 97.6 | 91.2 ❌ | base config |
| autobahn_30 | Flat | R600 | 25 m/s | 97.5 (Apr, NMPC baseline; NMPC disabled) | — | `mpc_autobahn.yaml` |

**Speed-limit utilisation (measured 2026-08-14).** The stack drives well under
declared limits, and this is unscored — see `docs/agent/metrics.md` §7.

| Track | Declared limit | Mean speed | % of limit |
|---|---|---|---|
| highway_65 / sweeping_highway | 29.1 m/s (65 mph) | 10.1 | **35%** |
| mixed_radius | 17.9 m/s (40 mph) | 8.9 | 50% |
| hill_highway | 13.4 m/s (30 mph) | 7.2 | 54% |
| s_loop | 11.2 m/s (25 mph) | 4.2 | 38% |
| hairpin_15 | 6.7 m/s (15 mph) | 4.4 | 66% (peaks at the limit) |

The binding constraint is `a_lat_tracking_budget_g: 0.05` — the velocity
profiler plans against controller capability, not tire limits.

</details>

### ACC Scenarios

**Status 2026-11-03** (nightly `/acc-sweep` Night-73, 11-01..11-03 recordings, production stack): per-scenario `Expected:` gates **PASS 13 / FAIL 0 / WARN 0 / SKIP 1**; backlog fully cleared (ACC sweep baseline memory). Under the all-layers-≥95 rule 8 of 15 pass — every failure is LongitudinalComfort on a brake / stop-go scenario via the jitter-dominated jerk metric (limitation 17), so the gate table is the verdict to trust. Newest per scenario: H2 99.6, H4 99.6, H7 99.8, H8 99.6, H9/H10 99.0 (reject by evidence: candidate %, reject split, 0 engage edges), H11 99.0, A1 99.7, A2 99.5, G2 99.3, H3 99.0, H5 98.8, H6 98.7, G1 97.7; `hill_g1_grade_following_v2` is a stale 10-07 recording with a pre-fix curvature-sign contract FAIL. Resolved since August: G2 TTC (2026-09-22, four stacked causes), G1 e-stops (RLS L_eff inherited from the hill overlay, 2026-10-07), launch freeze (curvature seed, 2026-10-09), overlay stacks (`acc_highway.yaml` is the 8-key minimal overlay, 2026-10-09).

<details><summary>Superseded 2026-08-12 table (kept for audit)</summary>

**Re-validated 2026-08-12 (all 14 scenarios, first full sweep since 2026-05-06).**
Zero crash signatures; max |pitch| 5.1°, max |roll| 6.4°, max lateral offset 1.76 m.

| Scenario | Status | Score (2026-08-12) | Notes |
|---|---|---|---|
| H5 (stop-go) | **PASS** | **93.9 GREEN** | Was 62.5 ORANGE on 97-day-stale data. TTC min 3.06 s, 0 e-stops, 0 near-miss |
| H6 (close-gap) | **PASS** | 93.9 GREEN | detection 100%, ACC active 99.7% |
| H7 (straight catch-up) | PASS (score) | 91.2 GREEN | FAILs its YAML `Expected` gap RMSE ≤ 0.5 m — threshold looks copy-pasted from steady-follow and cannot hold during a catch-up transient |
| H2 / H3 / H4 | PASS | 85.6–87.4 | detection 77–84%, below the 95% gate |
| H8 (curve catch-up) | WARN | 79.0 | **first ever seeded**; detection 40.3% (64.4% under lookahead) |
| H9 / H10 (reject) | **PASS** | n/a by design | ACC correctly stays disengaged — "n/a" is the right answer, not a FAIL |
| H11 (free-flow mild curve) | FAIL | 79.0 | Trajectory 73.6; the mild-curve lateral weakness, same signature as sweeping_highway |
| A1 (autobahn steady) | FAIL | n/a | structural: ACC 3.9% active, speed mismatch 12 vs 20 m/s |
| A2 (autobahn hard brake) | PASS | 79.0 | |
| G1 (grade following) | FAIL | 83.3 | detection **21.1%** — the weakest sensor result in the suite |
| G2 (stop-on-grade) | FAIL | 73.1 | **TTC min 1.52 s < 2.0 s gate** — the one genuine gate violation left |

</details>

<details><summary>Superseded April 2026 table (kept for audit)</summary>

| Scenario | Status | Score | Notes |
|---|---|---|---|
| H2 (steady lead-follow) | **PASS** | 99.4 | Restored from 79.0 via decomposed-MPC fix (61cc446) + ACC activation (92391bb) |
| H6 (close-gap approach) | **PASS** | 97.5 | Min gap 12m, min TTC 7.67s; no collisions |
| A1 (autobahn steady) | **PASS** | 99.6 | Lead mostly beyond 60m `detection_range_m` (12.4% detection rate — expected) |
| G1 (grade following) | **PASS** | 96.2 | Traj 86 from pre-existing grade residual (not ACC-related) |
| H5 (stop-go sinusoidal) | **BLOCKED** | 59.0 | Harness bimodal failure reproduced twice (curve-cap=100%, target pinned 2.09 m/s, bridge 34s stale); ACC never engages to exercise brake authority. Deferred pending third-hit escalation — see `project_h5_harness_deferred.md` |
| G2 (stop-on-grade) | **PASS (Safety)** | 79.0 | 885 → **2 e-stops** after `acc-idm-accel-plumbing` plan landed 2026-04-21 (390f057). Score capped at 79 by pre-existing SignalIntegrity heading-suppression −25 (T-HEAD-SUPPR) and residual 2 Safety e-stops from late-transitioning ACC state machine (T-ACC-STATE-LATE). Pre-emergency IDM min-gate landed 2026-04-22 shadow-mode (533cd40, plan `greedy-swimming-naur.md`); active-mode validation pending Phase G2. Expected 2 → 0 e-stops on activation. |

</details>

---

## Revision History

| Date | Change |
|---|---|
| 2026-03-16 | Initial ODD document. Step 3B: grade E2E fixes. |
| 2026-03-17 | Step 4: MPC as primary controller (curvature guard, new regime table). q_lat auto-derive. hill_highway validated at 89.6/100. |
| 2026-03-23 | Step 5: NMPC added (scipy SLSQP, analytical adjoint, v > 21 m/s). Speed ceiling raised to 25 m/s. autobahn_30 validated at 97.5/100. `lmpc_nmpc_blend_frames/min_hold_frames` added to regime selector. |
| 2026-03-27 | Step 5 ACC scope updated: single-actor wrong-target rejection supported for adjacent-lane same-direction and oncoming straight validation. Mixed traffic remains outside the current ODD. |
| 2026-04-05 | Commit 7e3caf0 landed lookahead-projection `e_lat(0)` — caused H2 regression 98.1→79.0 (documented for traceability). |
| 2026-04-09 | Stage 2: regime inversion — PP is now primary for curves, MPC is secondary. NMPC disabled pending dynamic bicycle model. See `project_mpc_primary.md`. |
| 2026-04-18 | PP recovery term landed (hairpin_15 Control 80→100, jerk 30.08→18.0). Orchestrator post-limiter multipliers retired. Unity version upgrade: 2021.3 → 6000.3 LTS. Scoring threshold tightened to all-layers-≥95. |
| 2026-04-19 | Frenet MPC reference shadow-mode telemetry landed; active mode FAILED validation (H2 79→59 oscillation runaway). Shadow retained for diagnostic use; activation deferred pending MPC retuning. |
| 2026-04-20 | Decomposed-MPC reference landed (61cc446): H2 restored 79→99.4. ACC capability flag flipped to `enabled: true` (92391bb) and 6 scenarios re-validated — H2/H6/A1/G1 PASS, H5/G2 FAIL on stop-collision brake-authority (separate investigation). |
| 2026-04-21 | ACC emergency brake authority landed (plan `acc-idm-accel-plumbing.md`, commits A/B/C/C.1/D through 390f057). Peels comfort limiters (decel/jerk clip, cooldown scale, accel EMA) off brake path on `EMERGENCY_BRAKE`/`TTC_ESTOP`/`COLLAPSED_GAP_STOP`. G2 e-stops 885 → 2 (99.8% reduction). H5 validation blocked on harness bimodal failure; two-hit tripwire set. Follow-ups filed: T-HEAD-SUPPR, T-ACC-STATE-LATE, T-ACC-UNIFY, T-B1-HDF5-PLUMBING, T-H5-HARNESS. |
| 2026-04-22 | ACC pre-emergency IDM min-gate landed shadow-mode (commit 533cd40, plan `greedy-swimming-naur.md`). Routes `acc_idm_accel_mps2` as pre-limiter `min(speed_p, idm)` clip during `ACC_ACTIVE`/`CUTOUT` states — covers the 10–15 frame window before state flips to EMERGENCY_BRAKE. Phase 0.5 confirmed G2 onsets show ≥10 consecutive would-gate frames each (max Δ +5.24 m/s²); H2 cruise no-op (max Δ +0.13 m/s²). Default mode `shadow` (telemetry-only); active-mode Phase G2 validation pending. Expected G2: 2 → 0 e-stops. |
| 2026-08-15 | Re-measured all tracks + 14 ACC scenarios on fresh recordings; promoted `lookahead_gt_legacy`; added ISO 2631-1 ride-comfort limitations (§14–16); recorded speed-limit utilisation; superseded stale ACC brake-authority and distractor-guard entries. See `docs/agent/metrics.md`. |
| 2026-11-03 | Re-measured six lateral tracks + 15 ACC scenarios on the 11-03 batch under the current stack: LMPC default with Stanley on κ ≥ 0.015 (promoted 10-16) and the steer-command interface (10-17); unified_profile speed owner at 0.08 g (10-18); SpeedCompliance scored (10-11); measurement conventions at-car / unity_time / at-car OOL+heading (09-28, 10-05, 10-15); LMPC understeer model landed OFF (10-21). 2 of 6 lateral tracks pass the all-layers rule, four fail for named reasons (limitations 19–21); ACC gates PASS 13/0/1, LongitudinalComfort layer unreliable on brake scenarios (limitation 17). Validation infrastructure: recording contract lint and suite-history ledger. Capability roadmap: multi-lane highway + lane change next. Fixed stale sensor and control-mode claims. |
| 2026-11-03 (late) | ACC following-jerk metric moved to a uniform differentiation grid with the comfort-convention gate (6.0 m/s³); LongitudinalComfort trustworthy again — 13/15 ACC scenarios pass the layer rule (limitation 17 resolved; h6 close-gap 93.9 is a real breach). Stanley routing arm added to the runtime snapshot (limitation 18 resolved). |
| 2026-11-08 | Longitudinal correction run: outer PI speed loop (closed_pi) closes the planner–controller cascade; posted speed limit enters the owner chain as a per-station profile ceiling; three Unity plant guards removed or fixed (speed-prevention band off, WheelCollider tyre sub-stepped 8× — the 5–9 m/s speed noise every low-speed track carried was a tyre limit cycle); plant actions recorded as arms and linted. ACC equilibrium bias closed live (+0.3 m). Scores unchanged within noise; s_loop / hill SpeedCompliance remain budget-bound (limitation 21). |
| 2026-11-11 | Lanes are first-class (track YAML `lanes` / `lane_width_m` / `ego_lane`, Unity N-lane dividers and ground truth, `LaneModel` owning the controller's reference — PROMOTED after an exact Unity identity A/B); first three-lane track `highway_3lane` driven (in-ODD geometry, OUT of ODD at launch: the CV perception mis-pairs dashed white dividers and the low-speed writer follows it); lane change itself still out (Phase 3–4). Speed budget 0.10 g (11-11) and the LMPC re-base (11-10) are in force. |
| 2026-11-11 (PM) | Regime hand-offs crossfade from the outgoing controller's command (bumpless transfer); the Pure Pursuit pipeline's perception reference no longer enters an LMPC↔Stanley transition. highway_3lane launches straight (97.4); multi-lane roads are in-ODD for the lateral stack with perception report-only. Known: mixed's early Stanley hand-off on the preview curvature (limitation filed). |
| 2026-11-12 | Regime hand-off horizon (Stanley armed v·1.6 s before a tight arc, the LMPC keeps the straights) and the κ-scheduled steady-sideslip heading state (bicycle form identified on this player) promoted together: hairpin Trajectory 93.4, s_loop 96.5, mixed 97.9 with its straight-line Stanley oscillation gone; promoted LMPC arcs unchanged in both cadence regimes. |
| 2026-11-12 (PM) | Lane change landed kill-switched (T-CAP-MULTILANE-HIGHWAY Phase 3): MOBIL on the production IDM + a geometric reference path, roads opt in by `lane_change_permitted`; Unity follows the target lane and the radar accepts both lanes' leads during a change; scorer reads the car vs the commanded path inside a manoeuvre; harness L1–L4 pass; Unity gate on highway_3lane_l2_pass_slow_lead: 4/4 changes succeed in both cadence regimes, 0 collisions, lint clean, two-lane tracks and H9 unaffected — stays OFF (lateral accel p95 1.46–1.68 vs 1.5, LMPC lags the moving path; path preview next). Limitation 23. Found: OSQP 'solved inaccurate' counted as an LMPC failure (status now recorded; legacy classification kept). |
| 2026-11-13 | The lane-change gate's failure re-diagnosed: not a missing path preview but the steady-sideslip heading model scheduled on the road's κ while the car drives the planner's path (κ-proportional offset 0.19–0.35 m); `mpc_heading_slip_curvature_source: reference` landed kill-switched with a harness reproducer, Unity re-gate the same morning. SignalIntegrity's rate-limiter deduction now reads the active writer's limiter (it had read the bypassed perception-reference limiter: −20 phantom on multi-lane runs). |
| 2026-11-13 (AM) | Re-gate (7 Unity runs): 5/5 lane changes succeed with SignalIntegrity 100 and the slip model following the path (peak error 0.16–0.23 m, accel p95 1.26–1.53 vs 1.64–1.68 / 1.46); `mpc_heading_slip_curvature_source: reference` promoted (identity-exact on two-lane roads); the lane change stays OFF — one run 0.03 over the comfort gate; the bicycle sideslip fit under-predicts by 22–29 % at 14.5 m/s (refit filed). |
| 2026-11-13 (10:00) | Steady-sideslip constants re-identified in β/κ space (a 1.714 m, b 0.02239 s², 17 settled road arcs 3.6–15.0 m/s incl. the ACC scenarios' 15 m/s arcs; the 11-11 β-space fit under-read every LMPC arc 12–28 %). The lane change stays OFF: the refit moves its worst frames 0.5–1 cm; the remaining 0.16–0.23 m is the loop's κ response at 14.5 m/s (e = 20κ + 9κ̇ → T-LMPC-LOOP-GAIN-VS-SPEED). Lean Unity gate 9 runs PASS (hill arcs −0.020/−0.015, highway_65 steady-slip p95 0.173° as predicted, L2 1/1 + 1/1 at accel p95 1.31/1.35, hairpin within the awake-regime scatter of the old pair). |
| 2026-11-13 (11:30) | Lane-change residual error diagnosed, not fixed: no loop-gain defect (the QP's steady command is the feedforward at every speed); the 0.16–0.23 m is half the sideslip TRANSIENT the heading state carries (−K_ψ/K_e; load-bearing damping → an explicit-damping redesign is filed) and half the loop's actuator-lag response (a reference preview is filed). The lateral harness plant's v² wheelbase law was the old tyre's (41 % off at 15 m/s) — re-identified to 3.6 m constant; its lane-change "reproduction" of Unity was a coincidence. Lane change stays OFF. |
| 2026-11-13 (12:30) | **Lane change PROMOTED** (`behavior.lane_change.enabled: true`) on roads that permit it (highway_3lane): the path is sized for the car's lateral budget with the identified tracking-overhead ratio 0.47 (5.58 s / 84 m at 15 m/s instead of 4.60 s); Unity 7 runs: 5/5 changes at lateral accel p95 0.82–0.95 (gate 1.5), peak path error 0.10–0.13 m, SignalIntegrity 100, LaneCompliance 100, 0 collisions, two-lane controls identical. Multi-lane highway with lane change is now IN the ODD (one radar candidate, limitation 23). |
| 2026-11-19 | **Lateral budget 0.10 → 0.12 g PROMOTED** (T-SPEED-BUDGET-0-12-CERTIFY): hill R100 9.90 → 10.85 m/s, s_loop R40 6.26 → 6.86, hairpin R20 4.43 → 4.85; the lane-change path shortens with it (T 5.64 → 5.15 s at ρ 0.50). Unity at 66135a2, both cadence regimes: s_loop 99.48 / 99.49 (SpeedCompliance 99.7 / 99.6 — the layer no longer fails), hill 99.62 / 99.70; margin probes above the step (hill 0.15 g, s_loop 0.17 g, hairpin 0.15 g) every layer ≥ 95, no growing stretch; 80 L runs 0 FAIL, 0 collisions, ρ max 0.40. The abort margin re-identified at the new budget, `abort_tracking_margin_m` 0.15 → 0.20 (L3 overshoot max 0.171 m). Not tested at 0.12 g this round: highway_65 / sweeping / mixed_radius (target-bound; 11-17 runs only), G2 / H8 / H11 / A1 / A2 (target-bound or no arcs). Kill-switch `config/exp_ab_budget_0_10.yaml`. |
| 2026-11-20 | Gravity counted once (throttle feed-forward at gain 1.0, no reference offset) and a stopped car held on the brake (signed speed); grade / standstill lints. ACC G1 / G2 TTC and standstill duty not comparable across it. |
| 2026-11-21 → 23 | Lane lines measured at the camera-model row of the road point D ahead (`perception.lookahead_row_source: camera_model`); map odometer seeded from Unity's first station; goldens + baselines re-registered and the ride-height spawn made the launcher default (11-23). |
| 2026-11-25 → 30 | **Traffic on the real road (O2):** I-79 corridor traffic scenarios C1–C6 (pass-and-return, stop-and-go blocked, hard brake, abort on an accelerating follower, brake to stop, steady following); the lane change sized for the free-flow profile speed with the geometric in-lane fraction (11-26); standstill launch admission (11-29); the lane-change abort margin re-identified at 0.12 g (0.20 m). |
| 2026-12-01 | Lane-change pose rates timed on the physics step (`POSE_RATE_TIME_BASE: physics_step`; the identified reserve ρ 0.50 reads 0.16–0.27 on it — open); the O2 corridor traffic gate round 2 read 12 / 12 cells (for the user to confirm); ACC convergence time scored past the start's kinematic minimum (`ACC_SCORE_CONV_TIME_ORIGIN`, H8's standing WARN removed at the ruler). |
| 2026-12-02 | **Lead-aware lane-change timing guard PROMOTED** (`in_time_prediction: idm_following`, kill `commit_speed`) on a preregistered Unity A/B in both cadence regimes: a 0–8 m/s stop-and-go lead beside a free lane is followed, not passed (the commit-speed rule failed 4 of 4 at 6.55–7.05 s); C1 / C4 / L2 / L3 / L5 unchanged and clean; the slowest constant lead passed moves 6.7 → ≈ 7.3 m/s. Curve-cap lag behind a lead reproduced on the ACC harness (strict xfail). |
| 2026-12-05 | Ego-lane decoder and single-line completion promoted after round 3 (16 cells, both regimes), with individual/full rollback overlays. Perception now scores delivered lanes and absolute accuracy against GT; missing accuracy is not a gate pass. Hairpin/hill diagnostics clean for perception; remaining scenario coverage is O5, §27. |
