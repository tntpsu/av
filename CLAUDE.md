# AV Stack — Claude Code Instructions

## Project Overview

Autonomous vehicle pipeline running inside a **Unity 6.4** (6000.4.1f1, URP 17.4) simulation.
Handles perception, trajectory planning, and vehicle control for lane-keeping.
Research/development system — not production safety-critical.

**Stage:** Stage 2 — Robustness, Infrastructure & Speed Expansion (active)
**Current milestone:** S2-M1 complete — automated comfort-gate CI

---

## Agent Protocol

Before starting any work session, read the agent docs:
0. `docs/agent/roadmap.md` — the user's OUTCOMES, their order and done-criteria; work the active one
1. `docs/agent/README.md` — project overview
2. `docs/agent/current_state.md` — active work and known issues
3. `docs/agent/tasks.md` — task list and priorities
4. `docs/agent/architecture.md` — component details (read before touching any layer)

Also read `docs/agent/performance.md` before any cadence/FPS/latency work — it
holds the measured per-stage baseline and the reproduction command
(`tools/analyze/cadence_breakdown.py`). Do not re-derive it by hand.

**These docs are not self-validating — check three clocks first.** Run alongside
the reads above:

```bash
git log -1 --date=short --pretty='%h %ad %s'   # clock 2: last real commit
ls -lt data/reports/*.txt | head -3            # clock 3a: automation output
ls -lt data/recordings/*.h5 | head -3          # clock 3b: automation INPUT
```

**Clock 3b is not sufficient on its own — freshness is PER-TRACK.** A globally
fresh pool can still be frozen for the consumer you care about. On 2026-09-07
the newest recording was that same morning and 28 had landed in 8 nights, yet
all six *lateral* base tracks were still frozen at 2026-08-15: every one of
those 28 was an ACC scenario. The ACC sweep had unfrozen and the lateral sweep
had not. Group by `track_id` and check the tracks the consumer in question
actually reads — use the `latest_per_track()` function from
`tools/nightly/sweep/PROMPT.md` verbatim. Report freshness per consumer
("ACC live since Aug-31, lateral frozen at Aug-15"), never as one global verdict.

Compare against the `**Last updated:**` line in `current_state.md` / `tasks.md`.
If they disagree, the artifacts win — but "the artifacts" means their *measured
data* (mtimes, scores, recording ages), not the narrative notes inside generated
reports. That prose is agent-written and can carry stale claims: on 2026-08-30
`process_health_*.md` asserted "no recordings newer than 2026-05-06" when the
newest was 2026-08-15. Verify any freshness claim against the filesystem before
repeating it. Critically: if the
newest recording *for a given track* is more than a few days old, that sweep is
re-analyzing frozen recordings — its scores in `data/reports/sweep_report.txt`
or `acc_sweep_report.txt` are historical, and a nightly "delta" is a baseline
change, not a system change. Say so explicitly rather than reporting it as live.

After completing work, update the relevant `docs/agent/*.md` files — including
their `**Last updated:**` line. That line holds the current entry plus ONE
`Previous:` — drop the older one when you add yours.
Read it with `sed -n 3p <file> | cut -c1-300`.

**CLAUDE.md budget: ≤ 45 KB (`wc -c CLAUDE.md`).** This file is loaded into every session, every subagent
and every nightly job. A bullet under "Active Control Configuration" holds the current setting, its
kill-switch and the read-X-before-Y rule — about five lines. Gate numbers, dated narrative, mechanism and
refuted hypotheses go in `docs/agent/architecture.md` (the topic's section). When a setting is promoted,
REPLACE its bullet; never append the gate report to it. A new not-comparable date is one row in "Comparison
boundaries".

**Testing-policy scope:** the user-level `CLAUDE.md` makes `TESTS.md` +
`/coverage-matrix` a ship gate across projects. **That gate does not apply
here.** This repo predates it and uses the two protocols below (comfort-gate
regression + scoring regression) as its coverage contract instead. Do not block
work on a missing `TESTS.md`.

---

## Critical Files — Handle With Care

| File | Lines | Notes |
|---|---|---|
| `av_stack.py` | 5,420 | Main orchestrator — DO NOT edit without reading relevant sections first. Lane gating logic has wide blast radius. |
| `config/av_stack_config.yaml` | ~17 KB | 100+ tuning params. All changes require A/B batch testing (≥5 runs). |
| `control/pid_controller.py` | 3,901 | Active controller. Pure Pursuit is the active lateral mode. |
| `trajectory/inference.py` | 1,143 | Rule-based planner. EMA smoothing and speed planning are curvature-sensitive. |
| `perception/inference.py` | 489 | Lane detection — the segmentation CNN on every frame (see Perception below). |
| `bridge/server.py` | — | FastAPI Unity↔Python bridge. |
| `data/recorder.py` | — | Async HDF5 recording. |
| `tools/scoring_registry.py` | ~60 | Single source of truth for 25+ scoring thresholds. Update here, not in consumers. |
| `av_stack/lane_model.py` | ~110 | The reference lane as a Python object (T-CAP-MULTILANE-HIGHWAY Phase 2). Both LMPC writers read `_lane_reference_cross_track`; a lane change is this reference moving. |
| `behavior/lane_change.py` | ~330 | The behaviour layer (Phase 3): MOBIL on the production IDM decides the target lane; kill-switched by `behavior.lane_change.enabled`. |
| `av_stack/lane_change_reference.py` | ~190 | The lane-change reference PATH in distance travelled — offset, heading AND curvature to every lateral writer. Never parameterise it in time. |

---

## Active Control Configuration

Each bullet is the CURRENT setting, its kill-switch, and what to read before touching it — nothing else.
Gate numbers, dated narrative and refuted hypotheses are in `docs/agent/architecture.md`: the topic's own
section, or **Appendix A.1** (the bullets as they stood on 2026-11-16, verbatim — find one with
`grep -n '^- \*\*<title>' docs/agent/architecture.md`). Read that entry before changing a setting or
re-opening a hypothesis: most of the obvious levers were tried and refuted there.

### Lateral dispatch

- **Mode:** LMPC default; **Stanley on tight curves** (map κ ≥ 0.015, all speeds ≤ 20 m/s,
  `control.regime.stanley_tight_curve_routing`); Pure Pursuit is the solver-failure fallback only; low-speed
  Stanley < 2 m/s. PID pipeline bypassed in PP mode (S1-M35).
- **Stanley law:** `control.lateral.stanley_*` — source-aware sign, `gt_path_tangent` heading, `map_horizon` FF
  with 0.35 s lag-preview, `radians_speed_map` command interface fed by Unity's per-frame `maxSteerAtSpeedDeg`
  (the 0.78 gain belongs to the legacy `radians` mode only).
- **Curvature sign:** every curvature is signed **+left** since 2026-10-17 (Unity `GetPathCurvature`,
  `reference_point['curvature']` via `trajectory.reference_curvature_sign_source: gt_map`,
  `curvature_horizon_signed`).
- **Regime crossfade partner:** `control.regime.transition_blend_partner: stanley_law` (kill `pp_pipeline`,
  `config/exp_ab_blend_partner_pp.yaml`). The partner must be a party to the switch and LIVE — a frozen or
  replayed outgoing command was rejected on the harness. Lint `regime_transition_partner`, analyze §25,
  `tools/regime_transitions.py`.
- **Regime hand-off horizon:** `control.regime.regime_preview_mode: handoff_horizon` — max map κ within
  v·`stanley_handoff_preview_s` (1.6 s) (kill `curve_entry_preview`, `config/exp_ab_regime_preview_legacy.yaml`).
  A hand-off horizon is a TIME at the current speed, and a hand-off exposes the INCOMING controller's state —
  certify the exit side like the entry. Lint `regime_handoff_lead`.
- **The cadence regime is an arm:** display AWAKE = vsync-locked, regular 50 ms loop; display ASLEEP (every
  nightly) = alternating 36 / 70 ms at the same mean rate, and the LMPC behaves differently in each. State the
  regime with any lateral Control / oscillation number, never compare a nightly with a daytime run without it,
  and certify every lateral fix and every budget step in BOTH. Verify "awake" from the recording (median dt
  0.050 s), not from the launch flag; launch with `caffeinate -d -u`.

### LMPC (keys under `trajectory.mpc.`)

- **Solver structure:** `mpc_actuator_speed_gate_mps: 0.0` — ONE actuator-augmented QP at every speed (kill
  `9.0` = two-solver dispatch, `config/exp_ab_lmpc_gate_9.yaml`). Recorded `control/mpc_actuator_model_active`,
  `control/mpc_q_lat_effective`; lint `lmpc_solver_dispatch`. A speed threshold between two controller
  structures must be re-checked against every track's profile speed whenever a speed owner moves.
- **Command interface + plant model:** `mpc_output_units: speed_map` (kill `normalized_legacy`);
  `mpc_plant_gain_model: measured_leff` with `mpc_plant_leff_m: 3.6` (kill `kinematic`; **never enable
  `understeer_gain`** — it failed its oracle gate, journal #70); `mpc_actuator_gain_ratio: 1.0` is the plant's
  DC gain, NOT a tuning knob; `mpc_ff_decomposition_actuator_consistent: true`;
  `mpc_actuator_state_source: command`. Legacy set: `config/exp_ab_lmpc_legacy_interface.yaml`. Never
  re-identify an "actuator gain" without tracing QP → sent → Unity input → wheel in ONE unit
  (`tools/lmpc_plant_gain.py`). In a 2DOF MPC the steady state is the model's, not the feedforward's.
- **One reference, two writers:** `mpc_e_lat_reference_mode: at_car_gt_legacy`; `mpc_lookahead_cost_enabled`
  stays off (the preview as a cost collapses the QP's gain on e_car). `mpc_interframe_curvature_source:
  map_signed` (kill `gt_current`); `mpc_curvature_sign: -1.0` inside `MPCController` (kill `1.0`). The
  orchestrator writes steering from TWO paths per camera cycle — a switch on a controller input belongs in
  `MPCParams`, never at one call site (`tools/lmpc_writers.py`).
- **Heading state:** `mpc_heading_error_source: course_yaw_lead` with `mpc_heading_lead_reference:
  path_extrapolated` — the course error plus an explicit lead whose reference rate is v·κ̄ over the next v·T;
  one helper, `_lmpc_heading_error_rad`, for both writers. Kill `body_minus_slow_slip`
  (`config/exp_ab_heading_body_minus_slow_slip.yaml`); `at_car` = the rejected stage-1b lead; `body` =
  `config/exp_ab_lmpc_heading_body.yaml`. **Never feed the raw `course`** (unstable, journal #74); never lower
  `q_heading` or `mpc_heading_slip_filter_tau_s` (3.0) to fix an arc offset; the yaw-rate-innovation lead is
  refuted. Stanley and the scorer keep the body heading.
- **Steady-sideslip model:** `mpc_heading_slip_steady_model: kappa_scheduled`, β_ss = κ·(1.714 − 0.02239·v²)
  (kill `none`, `config/exp_ab_heading_slip_legacy.yaml`; the 11-12 constants
  `config/exp_ab_heading_slip_2026_11_12.yaml`), scheduled on `mpc_heading_slip_curvature_source: reference` =
  road κ + lane-change path κ (kill `road_gt`, `config/exp_ab_slip_curvature_road_gt.yaml`). Re-identify with
  `tools/lmpc_heading_slip_model.py fit --space ratio`.
- **OSQP status:** `mpc_solver_accept_inaccurate: false` (the legacy classification; arm
  `config/exp_ab_lmpc_accept_inaccurate.yaml`); `control/mpc_solver_status` is recorded.
- **Before attributing a lateral steady offset or an arc offset to a weight,** read analyze §3 (`ref_gap=`,
  `solver=`), §26 "LMPC plant gain" / "LMPC heading state", and lints `lmpc_command_interface`,
  `lmpc_writer_reference_gap`, `lmpc_heading_source`, `lmpc_heading_lead`. The weights are unchanged by design
  (`tools/lmpc_gain_hold.py` STOP).

### Map and ground-truth inputs

- **Map odometer = the plan-view CENTRELINE station (Unity's is 3-D):** `trajectory.map_odometer_lane_offset_correction: true`
  (kill `config/exp_ab_map_odometer_legacy.yaml`). Every map lookup indexes it (κ horizon, FF, hand-off horizon, profile and ACC lead
  stations, course lead κ̄). Fields `control/track_odometer_raw_m`, `map_odometer_correction_m`; lint `map_odometer_vs_gt` (WARN > 1 m,
  FAIL > 3 m). Teleport bound `map_odometer_teleport_bound: kinematic` (kill `config/exp_ab_odometer_teleport_fixed.yaml`). Seed
  `map_odometer_seed_source: gt_station_first_frame` (kill `track_yaml`): a moved start is seeded from Unity's first station.
- **GT path curvature is PLAN-VIEW:** `GroundTruthReporter.pathCurvatureHorizontalProjection` true (kill
  `false`); arm `vehicle/path_curvature_horizontal_projection` (absent / 0 = legacy player). Read lint
  `gt_curvature_vs_map` before any κ-scheduled verdict; only hill_highway / hill_g1 / hill_g2 have grade.
  Offline reproduction: `tools/gt_path_curvature_replay.py`.
- **End of an open track:** `safety.track_end_stop_mode: geometry` (kill `legacy_gt_corrupt`,
  `config/exp_ab_track_end_stop_legacy.yaml`) — a path that does not close ends the run on the odometer before the
  lookahead GT is extrapolated (s_loop 442.95 m; `loop: true` in a YAML is not evidence the path closes). Read lint
  `track_end_reach` before any e-stop or Safety drop in a run's last seconds, and after any speed increase.

### Lanes and lane change

- **Lane model:** `trajectory.lane_reference_source: lane_model` (`av_stack/lane_model.py`; kill
  `unity_selected`, `config/exp_ab_lane_reference_unity_selected.yaml`). Lanes are first-class in the track YAML
  (`lanes` / `lane_width_m` / `ego_lane`, actor `lane: i`; default 2 × 3.6, ego right). On a multi-lane track
  read the Perception layer as report-only (T-PERC-MULTILANE-CV-FALLBACK). Lint `lane_reference_identity`;
  offline identity `tools/lane_model_replay.py`.
- **Lane change:** `behavior.lane_change.enabled: true` (kill `config/exp_ab_lane_change_off.yaml`) — MOBIL on
  the production IDM decides the TARGET lane, only where the track YAML says `lane_change_permitted: true`. The
  change is a PATH in DISTANCE TRAVELLED (`av_stack/lane_change_reference.py`) to every lateral writer, sized
  from `trajectory.lateral_accel_budget_g` alone ÷ (1 + `tracking_overhead_ratio` 0.50) at
  `free_flow_speed_source: free_flow_profile` (lead-free SETTLED speed; kill `governor_reference`);
  `in_lane_fraction_source: lane_geometry` (kill `legacy_constant`). **Re-identify ρ after any lateral-loop
  change** (`tools/lane_change_analysis.tracking_overhead`: max over runs, worse regime, up to 0.05; quote its
  window). Kills `config/exp_ab_lane_change_overhead_ratio_0.yaml` / `_0_47.yaml` / `_0_35_acc_highway.yaml`.
  EVERY writer sends the target lane: `target_lane_command_writers: all` (kill `camera_only`,
  `config/exp_ab_target_lane_command_camera_only.yaml`); lint `target_lane_command_latency`.
- **Lane change in traffic:** `traffic_source: gt_lane_table` (kill `radar_candidate`, which cannot see a
  follower); `keep_right_bias_mps2: 0.5`. The abort is a reachability decision: `abort_decision: reachable_set`,
  `abort_path_sizing: two_phase`, `abort_lateral_accel_budget_mps2: 1.5` (pinned to
  `LANE_CHANGE_LATERAL_ACCEL_P95_MAX`), `abort_tracking_margin_m: 0.20` (identified at
  0.12 g; kill `config/exp_ab_lane_change_abort_margin_0_15_acc_highway.yaml`); kills
  `config/exp_ab_lane_change_abort_{progress_rule,full_change,budget_quintic,comfort_arrest}.yaml`. Traffic
  actors are `reaction: idm` (the scripted profile is the DESIRED speed) or `scripted` (default — every ACC
  lead stays scripted by design).
- **Lane-change verdicts:** the L scenarios (`tracks/scenarios/highway_3lane_l*.yml`; L2–L5 run in the ACC
  sweep) are judged ONLY by `tools/analyze/lane_change_scenario_gate.py` — the ACC cards' detection / gap-RMSE
  bars are not gates on a lead that is passed by design. Read analyze §29 and lints
  `lane_change_reference_replay`, `lane_change_decision_contract`, `lane_traffic_vs_radar`,
  `traffic_actor_reaction` first. Every traffic gap is quantised to the 1 m path sample spacing
  (T-TRAFFIC-STATION-QUANTISED-1M, open) — never tune IDM or MOBIL thresholds on a per-frame actor accel. A
  road user's braking is charged to the ego only AFTER its first commit. Not tested: a change on a corner by
  design, dense traffic, oncoming traffic. Harness: `tests/lane_change_harness.py`.

### Longitudinal

- **Target speed:** 12.0 m/s.
- **Speed owner:** `trajectory.speed_owner_mode: unified_profile` at `lateral_accel_budget_g: 0.12` — the
  velocity profile is the ONLY curve-speed owner (kills `legacy_chain`; `config/exp_ab_budget_0_10.yaml` = 0.10 g with its 0.15 m abort
  margin, `_0_08.yaml`). A budget step is certified in BOTH cadence regimes with a speed-margin probe above it, and the lane-change abort
  margin is re-identified at it. Read `control/speed_owner_binding` (the owner per frame) before touching any speed chain.
- **Posted limit:** `trajectory.velocity_profiler.posted_limit_ceiling: true` (kill `false`). Unity's at-car
  limit is a labelled BACKSTOP: a run where it binds, or where `target_speed_final` sits above
  `vehicle/speed_limit`, is a chain defect (lint `posted_limit_in_target`) — never a throttle-cap or outer-loop
  tuning item.
- **Outer speed loop:** `control.longitudinal.speed_loop_mode: closed_pi` on planner-owned frames; IDM-owned
  frames bypass it (kill `legacy_bias`). The planner is a reference shaper: do not re-enable its
  `speed_error_gain` or lower `sync_speed_threshold` (two closing loops on one error). Read analyze §28b "Speed
  hold" / lint `speed_hold_authority` before any speed-utilisation verdict.
- **Stale speed hold:** `trajectory.speed_governor.stale_speed_hold_mode: reference_aware` — off under the lane model (kill
  `config/exp_ab_stale_speed_hold_always.yaml`). Read lint `stale_speed_hold_binding` first; it masks ACC frames.
- **Inner accel loop:** `control.longitudinal.accel_tracking_measured_accel_source: same_filter` (kill
  `cross_filter_legacy`); `measured_jerk_cap_enabled: false`. Read `acc_pipeline_analysis.py` card 7 (IDM demand
  delivery) before any TTC verdict.
- **Grade + standstill:** gravity is counted ONCE, as the throttle feed-forward (`grade_reference_offset_enabled: false`,
  `grade_ff_gain: 1.0`; kill `config/exp_ab_grade_legacy*.yaml`). A stopped car is held with the brake (`standstill_hold_enabled`, signed speed)
  and behind a lead launches only when IDM at 0.6 m/s does not brake (`acc.standstill_launch_mode: idm_admission`; kill
  `config/exp_ab_standstill_launch_legacy*.yaml`). Read lints `grade_speed_hold` / `standstill_rollback` / `standstill_creep` before a verdict;
  `vehicle/speed` is |v|; judge a stop on `vehicle/position` (a standing radar gap reads ±0.15 m).

### Unity plant arms

Check the plant before the controller on any longitudinal number. Each arm is in every recording; numbers do
not compare across its rebuild (dates in "Comparison boundaries").

- **Brake = a deceleration request:** `CarController.brakeAsDecelRequest` (`false` = the legacy WheelCollider
  path), `brakeDecelMax` 5.0 m/s². Arm `vehicle/brake_accel_applied_mps2` (all-zero = legacy player). Read
  `tools/analyze/brake_actuator_map.py <rec>` / lint `brake_gain_by_speed`.
- **Throttle band off:** `CarController.speedPreventionBandEnabled` false — the hard velocity clamp is the only
  plant-side limit (`vehicle/speed_clamp_active`). Arm `vehicle/throttle_effective` (absent = legacy
  player). Read analyze §28b "Plant near limit" / lint `throttle_band` before blaming the outer loop or
  `straight_throttle_cap`.
- **Tyre sub-steps:** `CarController.wheelSubsteps*` (8 below 10 m/s, 4 above; 0 = legacy). Arm
  `vehicle/tyre_substeps` (absent = legacy tyre). Read analyze §28b "Tyre" / lint `wheel_slip_band` before any
  longitudinal verdict in the 5–9 m/s band; do not tune the inner PID or the outer loop around speed-signal noise.

### Perception

- **Lookahead row:** `perception.lookahead_row_source: camera_model` (kill `config/exp_ab_lookahead_row_unity_reported.yaml`) — lane lines
  measured at the camera-model row of the road point D ahead (`perception/lookahead_row.py`). Read lint `lookahead_row_vs_camera_model` and
  `tools/analyze/lookahead_row_replay.py` before a width verdict. 3-lane frames use the single-line fallback (T-PERC-SINGLE-LINE-FALLBACK).
- The segmentation CNN is the active path on EVERY frame (`perception/detection_method`, metadata
  `segmentation_enabled`; checkpoint `segnet_best.pt`; hood rows masked in code). The CV pipeline runs
  only with `--use-cv` or when the checkpoint is missing — read the field before attributing anything to "the CV
  fallback". Needs retraining (multi-lane pairing, tight-arc bias): `./tools/segmentation/train_pipeline.sh`; see
  `training/TRAINING_GUIDE.md`.

---

## Key Constraints

1. **Always use A/B batch testing (≥5 runs)** to validate config changes — use `run_ab_batch.py`
2. **Read before editing** — never modify source code without reading the relevant file first
3. **Do not modify `av_stack.py`** without understanding the lane gating logic in context
4. **Do not commit** unless explicitly asked
5. **Config changes only** — prefer YAML tuning over code changes when possible
6. **Run comfort gate tests** when touching the analysis pipeline — see Testing Protocol below
7. **Log fixes after commits** — run `/log-fix` after any commit that fixes an issue (feeds `/process-health` Pareto)
8. **Scenario overlays are the ACC block plus the scenario's speed keys — nothing else.** A base-behaviour workaround never goes in an overlay: the March-2026 `acc_*.yaml` stacks (149/79/53 non-ACC keys) hid a base launch defect for seven months and made every scenario measure a different controller from the sweep (T-ACC-OVERLAY-STACK; archives in `config/legacy/`). If a scenario needs a base change, change the base behind a kill-switch and A/B it.
9. **Physics-first design** — before adding any config parameter, ask: "What physical quantity does this approximate? Can we compute it directly?" Prefer `sqrt(8R×e_target)` over speed lookup tables.

---

## Workflow Commands

```bash
# Run AV stack (60s on s_loop track — builds player automatically)
./start_av_stack.sh --duration 60 --track-yaml tracks/s_loop.yml

# Ground truth baseline
./start_ground_truth.sh --track-yaml tracks/s_loop.yml --duration 60

# Analyze latest recording (primary summary)
python tools/analyze/analyze_drive_overall.py --latest

# Frame inspector / PhilViz (port 5001)
python tools/debug_visualizer/server.py

# A/B config comparison (minimum 5 runs each)
python tools/analyze/run_ab_batch.py --config-a A.yaml --config-b B.yaml --runs 5

# Full test suite
pytest tests/ -v
```

---

## Diagnostic Cycle

```
1. Run: ./start_av_stack.sh --duration 60 --track-yaml tracks/s_loop.yml
2. Analyze: python tools/analyze/analyze_drive_overall.py --latest
3. Inspect frames: python tools/debug_visualizer/server.py
4. Layer isolation: python tools/analyze/counterfactual_layer_swap.py
5. A/B test config change: python tools/analyze/run_ab_batch.py --runs 5
6. Update config, repeat
```

---

## Architecture Summary

```
Unity (C#)
  Camera frame (30 FPS) ──► FastAPI Bridge (bridge/server.py)
  Vehicle state ──────────►        │ HTTP
                                    ▼
                            av_stack.py (orchestrator)
                                    │
             ┌──────────────────────┼────────────────────┐
             ▼                      ▼                     ▼
        Perception            Trajectory              Control
    perception/               trajectory/           control/
    inference.py              inference.py       pid_controller.py
                                    │
                            HDF5 Recorder (async)
                            data/recorder.py → data/recordings/*.h5
```

Per frame: Unity → bridge → perception → EMA gating → trajectory → lateral dispatch → rate/jerk limit → safety clip → Unity → HDF5.

---

## Comfort Gates (S1-M39)

| Metric | Target |
|---|---|
| Accel P95 | ≤ 3.0 m/s² |
| Jerk P95 | ≤ 6.0 m/s³ |
| Lateral RMSE (at the car) | ≤ 0.40 m |
| Centered frames | ≥ 70% |
| Emergency stops | 0 |
| Speed vs allowed (median, SpeedCompliance layer) | ≥ 0.85 of min(limit, target); ≤ 10 % of eligible time under 0.70 |

### Scoring switches (`tools/scoring_registry.py`)

How each was found, with the numbers, is in `docs/agent/architecture.md` Appendix A.2. When a deduction appears
on a run whose at-car error is small, check the FRAME, grid and window of the field the detector reads first.

| Switch = value (kill-switch) | What it means when you read a number |
|---|---|
| `LATERAL_ERROR_SCORING_FRAME = "at_car"` (`"lookahead"`) | Lateral metrics are Unity's road-frame cross-track of the car (`ground_truth/selected_lane_cross_track_road_frame_at_car`, +right). `control/lateral_error` is ref_x, 3.7–7.2 m AHEAD: 2–5× the true error on gentle curves, under-reporting on tight ones. Say which frame with any lateral RMSE; the curvature-adjusted floor is lookahead-only. |
| `TIME_BASE_SCORING = "unity_time"` (`"recorded"`) | Every rate differentiates against `vehicle/unity_time`. Pre-10-05 `vehicle/timestamps` is a synthetic counter 1.9–2.0× fast — never derive a rate from it. The loop runs ≈ 21.6 Hz, not 13. |
| `OVERALL_CRITICAL_CAP_MODE = "continuous"`, `ACC_SCORE_*` | Continuous critical-layer cap; the ACC composite scores post-convergence tracking vs the IDM equilibrium, with deadbands (0.315 m/s², 2.0 m). Header `Expected:` gates are unchanged. |
| `OUT_OF_LANE_GT_FRAME = "at_car"` (`"lookahead"`) | The GT lane-line fields are computed at the LOOKAHEAD (~½·Ld²·κ inside on a tight curve); the scorer tests the car's cross-track against the half-width. |
| `TRAJECTORY_HEADING_SOURCE = "gt_path_tangent"` (`"controller_heading_error"`) | The heading penalty scores `vehicle/heading_delta_deg`, not PP's pursuit angle. |
| `ACC_JERK_GRID = "uniform"` (`"recorded"`) | Each ACC-active run is resampled to its median dt before differentiating; gate `ACC_JERK_P95_GATE_MPS3 = 6.0`, emergency 15.0. Ask what grid any rate was measured on. |
| `OSCILLATION_GROWTH_WINDOWS = "stationary"` (`"legacy_straight"`), `OSCILLATION_GROWTH_EXCLUDE_MANOEUVRES = True`, `OSCILLATION_STATIONARY_KAPPA_SIGN = "signed"` (`"abs"`), `OSCILLATION_GROWTH_AMPLITUDE_FLOOR_M = 0.010` (`0.0`) | Control "Oscillation Growth" = the slope of the demeaned at-car error envelope within stretches of constant SIGNED map κ and speed (Spearman ρ ≥ 0.7 and a last window ≥ 10 mm; arcs count; lane-change windows excluded; a +R → −R reversal ends a stretch). Read analyze §3's per-stretch lines before attributing a Control delta; "NOT MEASURABLE" (s_loop) is not a pass. |
| `LATERAL_ERROR_LANE_CHANGE_MODE = "planner_reference"` (`"lane_centre"`) | Inside a manoeuvre window the at-car error and the out-of-lane mask read the car vs the commanded path. |
| `SIGNAL_INTEGRITY_RATE_LIMIT_SOURCE = "active_writer"` (`"trajectory_ref_x"`) | The rate-limiter deduction reads the limiter of the writer that owned the frame. |
| `PERCEPTION_STABILITY_REFERENCE = "gt_residual"` (`"vehicle_frame"`) | Perception "instability" is the variance of (perceived − GT) lane centre / width about each between-manoeuvre stretch's mean — detector error, not road geometry. A constant offset is reported (`perception_centre_bias_m`), not scored; read lint `perception_lines_vs_gt_lane` first. |
| `LANE_TIME_IN_TARGET_EXCLUDES_MANOEUVRE`, `LANE_CHANGE_ABORT_SCORING`, `LANE_CHANGE_ABORT_WINDOW_SCORING = "safety"`, `LANE_CHANGE_RUN_END_CENSORING = "incomplete"` (`"failed"`) | A successful change's frames leave time-in-target; a justified abort is unpenalised and judged on safety (the body stays in the origin lane), not comfort. A change still reachable when the recording stops is `incomplete` — unscored; the gate accepts it only as the LAST change. |
| `POSE_RATE_TIME_BASE = "physics_step"` (`"render_stamp"`) | A lane-change rate of the car's POSE is timed on the 20 ms physics step the pose was computed on (`tools/pose_clock.py`); the path stays on the stamp. Lint `pose_clock_physics_step`. |

**Layers:** eight. SpeedCompliance (8 %) scores utilisation against min(limit, target);
LaneCompliance (8 %) scores time in the TARGET lane, change success / abort,
lateral accel during a change and unintended crossings against `control/target_lane_index`. Lateral jerk is
report-only. Definitions: `docs/agent/metrics.md` §7b.

### Comparison boundaries — never compare these numbers across the date

| Boundary | What changed | Not comparable across it |
|---|---|---|
| 2026-09-22 | radar range offset 4.43 m | `radar_fwd_distance_m` (centre-to-centre before) |
| 2026-09-28 | lateral error scored at the car | lateral RMSE, Trajectory layer |
| 2026-10-05 | real time base | accel, jerk, steering jerk, cadence |
| 2026-10-10 / 11 | continuous cap, ACC composite, SpeedCompliance layer | overall score, ACC composite |
| 2026-10-17 | curvature signed +left | the sign of `reference_point['curvature']` and GT κ |
| 2026-11-03 | ACC jerk on a uniform grid | ACC LongitudinalComfort, ACC jerk |
| 2026-11-04 | brake = deceleration request (player) | ACC LongitudinalComfort / jerk on h6, g1, h5; s_loop curve-entry braking |
| 2026-11-05 | inner accel loop `same_filter` | ACC TTC, approach braking, G1 EQ bias, longitudinal tracking |
| 2026-11-08 | throttle band off (player) | any v/limit > 0.90 number (hairpin straights, hill's 30 mph straights) |
| 2026-11-08 evening | tyre sub-steps (player) | 5–9 m/s speed hold, SpeedCompliance (s_loop, hill), low-speed LongitudinalComfort |
| 2026-11-09 | oscillation growth on stationary windows | Control oscillation-growth numbers |
| 2026-11-11 | LaneCompliance layer active (overall ≈ 0.92·old + 8) | overall score |
| 2026-11-13 15:27 | plan-view GT curvature (player) | hill / g1 / g2 pre-arc numbers, κ-scheduled heading-state numbers |
| 2026-11-17 | Perception stability scored vs the GT lane lines | Perception layer and overall on hairpin_15, s_loop, hill_g1 and the L scenarios |
| 2026-11-18 | traffic actors drawn as typed cars (launcher default; arm `vehicle/traffic_vehicle_typed_visuals`) | camera-dependent numbers on traffic scenarios (Perception on ACC / L) |
| 2026-11-18 19:00 | lane-change commit carried by both steering writers | commit-keyed timing on L scenarios (L3 follower trigger, GT selected-lane lag), awake L3 verdicts |
| 2026-11-20 evening | gravity counted once at gain 1.0 + standstill hold | longitudinal numbers on grades (hill, G1, G2, corridors), G1 / G2 TTC, standstill throttle / brake duty |
| 2026-11-21 evening | lane lines measured at the camera-model row | Perception layer and perceived width on graded / rolling tracks (corridors, hill, G1 / G2) |
| 2026-11-22 / 23 | goldens + baselines re-registered; 11-23 ride-height start (launcher default; arm `vehicle/spawn_at_ride_height`) | sweep delta vs baseline; the `emergency_stops` ledger metric; the first second |
| 2026-11-29 night | standstill launch admission | standing gap and Safety on C5 / G2 |
| 2026-12-01 | lane-change rates on the physics clock | `car p95`, LaneCompliance accel, ρ measured |

### Reading a recording

- **Lint first.** Run `python3 tools/analyze/lint_recording_invariants.py <rec>` (or read the `contracts:` header
  badge / `/api/recording/<f>/invariants`) BEFORE quoting any lateral, jerk or sign-dependent number. A FAIL
  names the writer to fix — never the consumer. A new signed field, frame, clock or unit convention gets its
  agreement check in `tools/debug_visualizer/backend/invariant_lint.py` in the same commit
  (`tests/test_philviz_invariant_lint.py`).
- **PhilViz follows the same switches** through `tools/debug_visualizer/backend/scoring_frames.py`; a new frame
  or clock switch in `scoring_registry` must be routed through it in the same commit
  (`tests/test_philviz_scoring_frames_parity.py`). Quote the frame (`/api/recording/<f>/scoring-frames`) with any
  lateral number taken from PhilViz.
- **An EXPERIMENT recording is not a track's sample** (lint header `EXPERIMENT=…`: steer injection, or a
  `config/exp_*.yaml` overlay); every freshest-per-track picker rejects it.

---

## Testing Protocol — Comfort Gate Regression

`tests/test_comfort_gate_replay.py` — 36 tests, two tiers, no Unity required.

**Run Tier 1 (synthetic, ~0.3 s) when you touch:**
- `tools/drive_summary_core.py` — metric computation
- `tools/analyze/run_gate_and_triage.py` — gate evaluation / validity logic
- `data/recorder.py` — HDF5 field names or schema

```bash
pytest tests/test_comfort_gate_replay.py -v -k "Synthetic or Boundary"
```

**Run the full suite (includes golden recording regression, ~0.5 s) when:**
- Merging any branch that touches the analysis pipeline
- Promoting a config change to a new milestone
- Registering new golden recordings after live validation runs

```bash
pytest tests/test_comfort_gate_replay.py -v
```

**To register new golden recordings** after a milestone validation:
1. Update `tests/fixtures/golden_recordings.json` with the new filenames and scores
2. Update `BASELINE_SCORES` in `tests/conftest.py`
3. Update `tests/fixtures/scoring_baselines.json` with new metric values
4. Re-run the full suite to confirm green

---

## Testing Protocol — Scoring Regression (T-033)

`tests/test_scoring_regression.py` — 30 tests (5 per track), no Unity required.
Catches silent scoring drift from changes to the scoring pipeline or config.

**Run when you touch:**
- `tools/drive_summary_core.py` — scoring formula, layer weights, penalty computation
- `config/av_stack_config.yaml` or any `config/mpc_*.yaml` — tuning parameters
- `control/pid_controller.py` or `trajectory/inference.py` — control/trajectory logic
- `tests/conftest.py` — baseline scores or tolerances

```bash
pytest tests/test_scoring_regression.py -v
```

**What it checks (per golden recording):**
1. Overall score within `±SCORE_TOLERANCES[track]` of frozen baseline
2. Every layer score (Perception, Trajectory, Control) ≥ 60 (not red)
3. Trajectory layer ≥ 80 (not yellow — prevents cap regressions)
4. Comfort gates: accel P95 ≤ 3.0, jerk P95 ≤ 6.0, e-stops = 0
5. Key metric deltas within frozen tolerances (adj RMSE ±0.03, accel ±0.5, jerk ±1.0)

> **The 60 / 80 above are drift-detection floors, NOT the pass bar.** They exist
> so this suite fires when scoring silently collapses. The bar for calling a run
> *good* — used by `/e2e`, `/sweep`, and `/validate` verdicts — is **every layer
> ≥ 95**. A run with Trajectory 94.6 passes this regression suite and is still a
> FAIL. Don't quote 60/80 as evidence a run is healthy.

**Baselines file:** `tests/fixtures/scoring_baselines.json` — frozen per-track metrics.
**Known floor breaches:** none — `GOLDEN_BELOW_FLOOR` (`tests/conftest.py`) is EMPTY (goldens AWAKE,
99.3–100). An entry is a strict xfail; never add one to make a regression green. The 10-05 set =
WITNESSES (`tests/test_golden_witnesses.py`).
**Report artifact:** `data/reports/gates/latest_scoring_regression.json` — written after test run.

**To update baselines** after a scoring formula change:
1. Run `pytest tests/test_scoring_regression.py -v` — note actual values in output
2. Update `tests/fixtures/scoring_baselines.json` with new metric values
3. Update `BASELINE_SCORES` in `tests/conftest.py` if overall scores changed
4. Re-run to confirm green

**Config change detector** (informational, runs in CI on PRs):
```bash
python tools/ci/check_config_regression.py --base origin/main
python tools/ci/check_config_regression.py --base HEAD~1  # local check
python tools/ci/check_config_regression.py --critical-only  # scoring-critical params only
```

---

## Testing Protocol — ACC Closed-Loop (2026-09-22)

`tests/test_acc_closedloop.py` — no Unity, seconds. Closes the longitudinal loop (radar → ACC → owner-resolver →
LongitudinalController → safety clip → point-mass plant) with the **production controllers built from the real
merged YAML**. Harness: `tests/acc_closedloop_harness.py`.

**The plant is identified, not assumed** — on the 2026-11-08 sub-stepped player in the real time base, with both
cadence patterns (`FRAME_DT_PATTERN_ASLEEP`, `FRAME_DT_AWAKE_S`); constants and anchors in architecture.md
Appendix A.3. Older plants survive as `PointMassPlant.legacy_constants()` / `measured_map_plant_2026_11_04()`:
a reproducer runs on the plant it was measured against, never on today's. **Re-identify after ANY Unity plant
change.**

**Run when you touch:** `control/acc_controller.py`, the longitudinal path in `control/pid_controller.py`,
`_pf_resolve_longitudinal_target` or the ACC routing in `av_stack/orchestrator.py`, or any `acc:` /
`control.longitudinal:` YAML key.

```bash
pytest tests/test_acc_closedloop.py -v
```

**Reading the result:** `TestG2StopOnGrade` runs the production config and must pass. `TestG2Mechanism` /
`TestFlatGroundJerkCooldownPin` deliberately run with the two 2026-09-22 kill-switches in their legacy position
(`cutout_requires_no_lead=False`, `acc_jerk_cooldown_bypass_states=()`) so the diagnosis stays on record — they
must also pass. `TestFixFlags::test_legacy_flags_reproduce_the_failure` is the rollback proof.

**Pattern for the next ACC failure:** add a `run_<scenario>()` to the harness, land a strict-xfail reproducer,
fix behind a config flag, remove the marker, keep the mechanism tests. A 90 s Unity A/B is confirmation, not
investigation.

**Radar frame:** Unity's radar range is centre-to-centre — bumpers touch at ~4.43 m. `ForwardRadarSensor`
subtracts `acc.radar_range_offset_m` (4.43); keep it equal to `scoring_registry.ACC_RADAR_RANGE_OFFSET_M`. The
recorded `radar_fwd_distance_m` is the sensor's FILTERED gap after that offset, and
`recording_provenance.radar_range_offset_m` says which frame a file is in. Collisions come from
`vehicle/lead_collision_detected` (the `distance < 0` line is structurally 0); e-stop events exclude
EMERGENCY_BRAKE reflex frames.

## Testing Protocol — Lateral Sign Contract (2026-10-11)

`tests/test_lateral_sign_contract.py` — no Unity, seconds. One kinematic plant in **Unity's measured frame**
(negative command = left, orchestrator +κ = left, ground-truth fields as the orchestrator fills them) driven
through the production `VehicleController.compute_control` and `compute_interframe_steering`. The older
`test_closedloop_stability.py` plant is written in the solver's own convention and cannot see a disagreement
with the orchestrator — a minus sign has been blamed four times.

**Run when you touch:** any lateral dispatch in `control/pid_controller.py`, `MPCController.compute_steering`,
the orchestrator's `_pf_compute_steering` / `_run_interframe_update`, or any `trajectory.mpc.*` sign / FF key.

**Reading the result** (history in architecture.md Appendix A.4):
- A strict xfail in this file is an open defect, not noise. It carries none as of 2026-11-16.
- `TestInterframePathSharesTheCurvatureSign` guards the two-writer rule: the orchestrator writes steering from
  TWO paths per camera cycle.
- `TestHarnessCalibration` pins the plant to Unity's numbers. If a Unity A/B disagrees with the harness
  ranking, diff the plant before touching config.
- **The plant is a GENERATION:** `_plant_for(cfg)` selects the DC gain AND the steer-to-yaw wheelbase law
  together (legacy interface → 0.8 and `2.5·(1 + 0.0046v²)`; the fixed set → 1.0 and L_eff 3.6). Re-identify
  the harness plant after any tyre / mass / interface change.
- **A harness driver must do what the orchestrator does around the controller** — e.g. commit the sent command
  (`update_last_steering_norm`), or the QP anchors its rate penalty on the wrong value every frame.
- **The dynamic plant** (`run_closed_loop(..., plant="dynamic")`, a bicycle with sideslip) is the only harness
  that shows the course state's instability and the lane-change slip transient. It reads about half Unity's
  magnitude: it ranks, it does not measure.

## Fragile Areas

Each rule below cost at least one multi-day wrong turn; the incident behind it is in architecture.md Appendix A.5.

- **A derivative is formed from ONE filter's consecutive values.** Record any controller-internal rate and lint
  it against the unity_time-derived truth (`check_accel_tracking_measurement` is the template). Comfort limits
  belong on the COMMAND — measured-jerk / measured-accel caps on the loop clock are noise-driven.
- **A lane change is a reference PATH in distance travelled — offset, heading AND curvature to every lateral
  writer.** Never an offset alone, never a function of time. During a change the ACC accepts the lead in the
  physical OR the target lane, and MOBIL's free-flow speed is the planner's target, never the ACC output.
- **A harness that agrees with Unity's NUMBER may do so by a different MECHANISM.** Check a reproducer's steady
  constant-κ offset against Unity's settled arc at the SAME speed before reading any arm sweep on it.
- **Identify a per-unit gain in the per-unit quantity.** Regress what the consumer multiplies by (β/κ, not β)
  and read residuals as RATIOS per operating point. Transient manoeuvres validate an identification; they
  never feed it.
- **Every κ-scheduled term reads the curvature the car is DRIVING** — the one reference, road + planner path.
  An error ∝ κ with no lag is a heading-state bias; ∝ κ̇ is a lag (analyze §29 "tracking vs path"). Read the
  WRITER of any scorer flag before believing it.
- **A GT field a κ-scheduled term consumes inherits that field's FRAME, and the term multiplies the field's
  artefacts by its gain.** Lint every GT input against the map (`gt_curvature_vs_map`) and reproduce an
  artefact offline from the track geometry before touching C#. "Verified" on tracks without the feature
  (grade) is not verified.
- **A dead-reckoned station is projected onto the reference it indexes, and a preview term inherits the map's
  alignment error.** Replay an integrator from its recorded inputs against known stations before promoting
  anything that previews along the map (lint `map_odometer_vs_gt`).
- **A lead on a controller state extrapolates the REFERENCE too, and must have derivative content.** Test a
  damping term's ζ on the dynamic plant before any Unity run.
- **An evasive manoeuvre is sized to its own envelope and judged on safety; a point of no return is DERIVED from
  the reachable set, never a progress fraction.** Tabulate the reachable outcome against budget × trigger point
  before tuning a manoeuvre's shape.
- **A scenario's configuration lives in the scenario file.** Every `tracks/scenarios/*.yml` names its overlay in
  a `# config:` header that `start_av_stack.sh` applies when no `--config` is given. Never score a recording
  that FAILs lint `scenario_config_overlay`. When a verdict flips between nights with no relevant commit, diff
  `meta/runtime_config_json` against the last good night first.
- **A regime crossfade blends between the two parties of the switch, LIVE** — never from a third controller,
  never a held or replayed command. On a new road, sensor or lane condition, read `tools/regime_transitions.py`
  on the first recording.
- **A harness steps simulated time — no controller decision in it may read the wall clock.** The one such decision is
  `control/solve_deadline.missed`; `tests/conftest.py` replaces it (opt out: `@pytest.mark.wall_clock_deadline`). A verdict that flips
  with CPU priority or load is the clock, not BLAS — reproduce it with `taskpolicy -b` before calling it a break.
- **`MPCController` attributes set in `__init__` must be guarded in `reset()` / `compute_steering()`** with
  `getattr(self, '_x', default)` — several unit tests build the controller via `MPCController.__new__(...)`.
  After editing `__init__` / `reset` / `compute_steering`, run the FULL MPC + leff suite
  (`pytest tests/test_mpc_*.py tests/test_leff_estimation.py`), not a targeted subset.
- **`av_stack.py` lane gating** — `clamp_lane_center_and_width()`, `apply_lane_ema_gating()`, `blend_lane_pair_with_previous()` are deeply interdependent
- **Curvature measurement** — errors cascade to speed planning AND steering
- **Perception stale fallback** — multi-condition blending logic; can fail silently
- **Temporal sync** — camera frames and vehicle state have different timestamps
- **Parameter surface** — 100+ config params; untested combos can produce unstable behavior

---

## Tech Stack

| Layer | Tools |
|---|---|
| Simulation | Unity 6.4 (C#) |
| Core stack | Python 3 |
| ML / Vision | PyTorch ≥ 2.0, OpenCV ≥ 4.8, scikit-learn |
| API bridge | FastAPI + uvicorn (async) |
| Data storage | HDF5 via h5py |
| Numerics | NumPy, SciPy, Pandas |
| Testing | pytest |
| Visualization | PhilViz (Flask, port 5001), Matplotlib |
| Config | YAML (`config/av_stack_config.yaml`) |
