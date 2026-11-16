# AV Stack — Agent Memory: Architecture

**Last updated:** 2026-11-16 (Traffic actors — actor-behind-actor following, the first-step rule, braking attribution before / after the ego's commit, the nearest-per-lane table, station quantisation as a known limitation; T-TRAFFIC-DENSE-FOLLOWERS). Previous: 2026-11-08 (LaneCompliance — the eighth layer before the behaviour, T-CAP-MULTILANE-HIGHWAY Phase 0)

---

## System Architecture Overview

```
Unity (C#)
  Camera frame (30 FPS) ──────► FastAPI Bridge (bridge/server.py)
  Vehicle state ─────────────►        │
  Ground truth signals ───────►        │ HTTP
                                        ▼
                                av_stack/ (orchestrator package)
                                av_stack/orchestrator.py
                                        │
             ┌──────────────────────────┼───────────────────────┐
             ▼                          ▼                        ▼
        Perception                 Trajectory                Control
     perception/                  trajectory/             control/
     inference.py                 inference.py         pid_controller.py
                                       │                        │
                                  Track YAML            control/
                                  (HD map)           mpc_controller.py
                                       │            control/regime_selector.py
                                       ▼
                               HDF5 Recorder (async thread)
                               data/recorder.py → data/recordings/*.h5
```

---

## Core Architectural Philosophy: Map + Perception

**The system uses both map geometry and real-time perception as complementary signals. This is intentional and correct.**

### Why maps are the right architecture

Track YAML files are HD maps — pre-built road geometry definitions, not requiring the car to drive the road first. This mirrors how production AV stacks work:

- **Waymo / Cruise / Mobileye:** HD map pre-built from survey vehicles, downloaded before every drive
- **This system:** Track YAML pre-built from simulation geometry, loaded at startup via `--track-yaml`

The map and perception serve different, non-overlapping roles:

| Signal source | Provides | Does NOT provide |
|---|---|---|
| **Map (track YAML)** | Curvature (exact), arc-distance to curves, speed cap geometry, MPC feedforward κ | Real-time vehicle position, lane center lateral offset |
| **Perception (segmentation)** | Lateral error, heading error, lane center position | Road geometry, future curvature, curve locations |

### Why perception alone cannot provide reliable curvature

Curvature estimation from camera images requires differentiating lane position twice over distance — a second-derivative operation that amplifies noise quadratically. At R15 (κ=0.067), this produces a 91.2% curvature undercall (P50 ratio 0.52) that no amount of model training eliminates. This is a fundamental geometric signal quality limit, not a training shortcoming.

**Corollary:** parameters that depend on curvature (speed cap, MPC feedforward, curve scheduler arming) should use map curvature as their primary source. Perception curvature is suitable only as a fallback when no map is loaded.

**Source selection has memory (`_select_primary_curvature`):** switching between map / GT /
lane_context needs `curvature_source_switch_on_frames` consecutive frames. The *first*
selection of a run must not wait for that — with `curvature_source_seed_without_hysteresis`
(base `true`, 2026-10-09) frame 0 adopts the desired source outright. Before, every run spent
two frames on the stationary car's perception curvature, which seeded the distance-based
curvature EMA (`_smooth_path_curvature`, 12 m window) and held the speed governor at 3 m/s
for ~12 s whenever that seed was large (T-LAUNCH-CURVATURE-SEED). Any new consumer of
`curvature_primary_abs` with its own state should likewise not trust frames where
`curvature_selection_reason == "hysteresis_hold"`.

### What the map enables

- **Arc-distance curve scheduler:** arms turn-entry COMMIT phase at an exact geometry distance before the curve (10m normal, 12m tight), independent of sensor noise
- **Curvature preview for MPC:** `_map_curvature_at_distance()` samples signed κ from track profile at 1m intervals ahead — eliminates polynomial noise that caused oscillation in Phase 2.6
- **Speed cap geometry:** `v_max = √(g_cap × 9.8 / κ_map)` is exact at every point on the track
- **Track mismatch detection:** `map_health_ok` flag catches config/runtime mismatches

### Track YAML as map — practical workflow

The YAML is generated once from the simulation's known road geometry (not from driving). For new tracks:
1. Define geometry in `tracks/<name>.yml` (segments: straight/arc with radius, angle, direction, speed_limit)
2. Run with `--track-yaml tracks/<name>.yml` — the orchestrator auto-derives the track name and loads the profile
3. `reference_lookahead_entry_track_name` in overlay configs is explicit but redundant (auto-derived from `--track-yaml`)

---

## Components

### 1. Bridge — `bridge/server.py`
- FastAPI async server; Unity speaks HTTP to it
- Endpoints: `POST /api/camera_frame`, `POST /api/vehicle_state`; returns `control_command`
- Maintains queues for front-center and top-down cameras
- Tracks telemetry: frame drops, decode latency, Unity time gaps
- CORS enabled; slow-request logging at 50ms threshold

### 2. Orchestrator — `av_stack/` package (~5,724 lines total)

**`av_stack.py` is gone — replaced by the `av_stack/` package (S2-M3, 2026-02-24).**
`av_stack/__init__.py` re-exports all public names; 30+ consumers required no changes.

| Module | Contents |
|---|---|
| `av_stack/orchestrator.py` | `AVStack` class + 13 `_pf_*` sub-methods |
| `av_stack/lane_gating.py` | 9 EMA/jump/outlier lane gating functions |
| `av_stack/config.py` | `ControlConfig`, `TrajectoryConfig`, `SafetyConfig`, `load_config` |
| `av_stack/speed_helpers.py` | 8 speed/slew helper functions |

**`_pf_*` sub-method decomposition:**
- `_pf_validate_frame` — duplicate check, teleport guard, control_dt
- `_pf_run_perception` — lane detection, debug viz, segmentation mask
- `_pf_compute_lane_geometry` — speed/curvature/curve-phase/lookahead/speed-limits
- `_pf_apply_lane_gating` — jump detection, EMA/alpha-beta gating, instability validation
- `_pf_score_perception_health` — health scoring, stale fallback
- `_pf_build_perception_output` — PerceptionOutput dataclass construction
- `_pf_run_speed_governor` — path curvature, speed governor, horizon guardrail
- `_pf_plan_trajectory` — trajectory planning, reference point, oracle, vehicle-frame override
- `_pf_compute_steering` — controller.compute_control, speed prevention, launch ramp
- `_pf_apply_safety` — emergency stop latch, lateral error bounds, out-of-bounds
- `_pf_send_control` — bridge send + trajectory visualization
- `_pf_record` — HDF5 data recording
- `_pf_update_frame_state` — teleport countdown, position tracking, periodic logging

**Map integration in orchestrator:**
- `_load_reference_entry_track_profile()` — loads track YAML at startup, extracts curve list + total length
- `_map_curvature_at_distance()` — samples exact signed curvature at any arc distance ahead
- `_map_health_snapshot()` — validates map/runtime track match, lookup success rate, odometer jump rate
- Map odometer updated each frame from vehicle position; loop closure handled automatically

### 3. Perception — `perception/inference.py` (489 lines)
**Primary (active):** Segmentation CNN (PyTorch, 320×640 input) — `detection_method = "segmentation"` 100% of frames in validated runs. CLAUDE.md note "CV fallback active" is outdated.
**Fallback:** CV pipeline (color masking → edges → Hough → RANSAC polynomial) — only with `--use-cv` flag.

Output: lane polynomial coefficients + confidence score. Used for **lateral position** only. Curvature from lane polynomials is unreliable (see philosophy section above) — map curvature is the primary source.

### 4. Trajectory — `trajectory/inference.py` (1,143 lines)
Rule-based planner (no ML). Per-frame pipeline:
1. Lane coefficients → reference point (lane center midpoint)
2. EMA smoothing (α ≤ 0.85, reduced on curves)
3. Jump clamping (0.5m/frame), rate limiting (3× on sharp turns)
4. Heading zero gate (suppress on straights, κ < 0.012 rad⁻¹)
5. Speed planning: `v_max = √(a_lat / |κ_map|)` at configurable g-limit
6. Output: (ref_x, ref_y, heading, target_speed)

Supporting modules:
- `trajectory/velocity_profiler.py` — **pre-computed velocity profile** over full reference path.
  3-pass algorithm (curvature-limited → backward braking → forward accel) from track YAML geometry.
  Acts as additive speed ceiling alongside preview/curve_cap (does NOT replace them — they have
  side effects on curve intent, lookahead, feedforward). Uses `a_lat_tracking_budget_g: 0.05`
  (controller tracking capability, not tire limit). Lookup by odometer each frame.
  Supports ACC dynamic recomputation via `rebuild_with_constraint()`.
- `trajectory/speed_planner.py` — jerk-limited speed profile, cap-tracking, dip-frame fixes
- `control/speed_governor.py` — curve-aware speed cap, cap-tracking, hard ceiling

### 5. Control — `control/pid_controller.py` (3,901 lines)

> **Lateral-error frame (2026-09-28):** the scorer grades the car's at-car road-frame
> cross-track (`ground_truth/selected_lane_cross_track_road_frame_at_car`). The controller's
> `lateral_error` (ref_x) is the reference point's offset 3.7–7.2 m ahead — a control signal,
> not the product metric. See T-METRIC-LATERAL-ERROR-FRAME in tasks.md.

**Active lateral mode: Pure Pursuit (default)**

Steering pipeline:
```
Map feedforward — legacy: δ_ff = L(2.5)·κ_map·gain, normalised by a FIXED 30° and
  multiplied by max_steering (0.7) → ≈30 % of the steering the plant needs at 10 m/s.
  T-PP-PLANT-MODEL (`pp_map_ff_plant_model_enabled`, kill-switch, A/B pending):
  δ_ff = κ·(L + K_us·v²) normalised by Unity's speed-dependent max steer
  (Lerp 30°→16° over 0–12 m/s); max_steering is a clip only. Sysid 2026-04: K_us 0.012.
  → PP geometric computation
  → Rate limit (pp_max_steering_rate: 0.4)
  → Jerk limit (pp_max_steering_jerk: 18.0)
  → Sign flip check
  → Hard clip (max_steering: 0.7)
  → Drift correction (pp_feedback_gain: 0.10)
  → Stale decay (pp_stale_decay: 0.98)
```

**MPC lateral mode (active when regime selector triggers):**
- `control/mpc_controller.py` — Linear MPC, OSQP QP solver, 3 classes: `MPCParams`, `MPCSolver`, `MPCController`
- `control/regime_selector.py` — PP↔MPC hysteresis: upshift at 11 m/s, downshift at 9.5 m/s
- MPC uses GT lane center (`groundTruthLaneCenterX`) for e_lat — not perception polynomials
- Enabled via `control.regime.enabled: true` in overlay configs (`mpc_sloop.yaml`, `mpc_highway.yaml`, `mpc_mixed.yaml`)

**Phase 2.8 MPC pipeline fixes (2026-03-12):**
- 2.8.1: Recovery mode suppression (skip ×1.2/×1.5 scaling when MPC active)
- 2.8.2: Steering feedback fix (`update_last_steering_norm` after all post-hoc modifications)
- 2.8.3: MPC-aware rate limiter (`mpc_max_steering_rate_per_frame: 0.15 rad/frame`)
- 2.8.4: Delay compensation (linear extrapolation: `predicted_e_lat = raw_e_lat + v × raw_e_heading × delay_frames × dt`)
- 10 new HDF5 diagnostic fields for MPC pipeline health

**MPC config key path (critical pitfall):**
Always use `self._full_config.get('trajectory', {}).get('mpc', {}).get('mpc_*', default)`. Top-level access silently returns default — caused a systematic 2pt regression in Phase 2.7.

**Longitudinal control:**
- Speed PID: kp=0.25, ki=0.02, kd=0.01
- Throttle rate limit: 0.04/frame; brake: 0.05/frame
- Jerk cap: 1.0–4.0 m/s³ (distance-to-target based)
- Cap-tracking: corrects under-speed during curve exits (`cap_tracking_enabled: true`)

**ACC emergency brake authority (landed 2026-04-21, plan `acc-idm-accel-plumbing.md`):**
When ACC declares an emergency state, the longitudinal stack peels comfort limiters off the brake path so IDM's -12 m/s² demand reaches the actuator instead of being attenuated to nominal comfort levels:
- **Commit C** — decel/jerk widening inside the controller for `TTC_ESTOP`/`COLLAPSED_GAP_STOP` (bypasses `effective_max_decel` / `dynamic_max_jerk` clips)
- **Commit C.1** — skips the `jerk_cooldown_scale × 0.4` multiplier on the same emergency frames
- **Commit D (B1)** — orchestrator-layer short-circuit on `EMERGENCY_BRAKE`: replaces `control_command` with `{steering: preserved, throttle: 0.0, brake: 1.0, emergency_stop: True, b1_bypass_active: True}`, bypassing the accel-target EMA entirely. Gated by `acc_idm_accel_routing_b1_hard_brake_bypass: true`.

**ACC pre-emergency min-gate (landed 2026-04-22 shadow-mode, plan `greedy-swimming-naur.md`):**
The 3 mechanisms above handle the *post-transition* EMERGENCY_BRAKE / TTC_ESTOP / COLLAPSED_GAP_STOP states. They leave a 10–15 frame window *before* the state flip where IDM already demands hard brake but `longitudinal_accel_cmd_raw` is still driven by the speed-P-loop (which can be producing *positive* accel). Phase 0.5 of greedy-swimming-naur confirmed this on G2: both e-stop onsets (f371, f427) were preceded by ≥10 consecutive frames where `idm_accel_mps2 < accel_cmd_raw` in ACC_ACTIVE / CUTOUT states (max Δ +5.24 m/s²).

- **Pre-limiter min-gate** — inside `LongitudinalController.compute_control` at line ~5378, right after `accel_cmd_raw = (throttle * max_accel) - (brake * max_decel)`:
  ```
  if state ∈ {ACC_ACTIVE, CUTOUT} and idm_accel_mps2 < min_negative:
      accel_cmd_raw = min(accel_cmd_raw, idm_accel_mps2)
      throttle, brake back-propagated from accel_cmd_raw
  ```
  Default mode is `shadow` (telemetry-only); `active` applies the clip. Dead-band (`-0.25 m/s²`) suppresses cruise-state IDM noise (H2 verified Δ max +0.13 m/s², no-op). Only reduces authority — smell-7 safe.

Telemetry: `control/longitudinal_acc_idm_floor_active` (int8, 1 = gate fired this frame) and `control/longitudinal_acc_idm_floor_candidate_mps2` (float32, IDM value that would-have-clipped). Populated in shadow AND active modes.

Routing authority during ACC states (post-landing):
```
ACC_ACTIVE / CUTOUT         : {speed_P, IDM} → min-gate → limiter → actuator
EMERGENCY_BRAKE             : {any} → B1 (Commit D) → brake=1.0
TTC_ESTOP / COLLAPSED_GAP_STOP : {any} → C/C.1 (widened decel/jerk) → limiter → actuator
```

Two paradigms currently coexist (D short-circuits at the orchestrator; C/C.1 widen inside the controller; floor clips inside the controller but upstream of C/C.1). Unification is filed as T-ACC-UNIFY — refactor deferred until H5 harness recovery validates the full chain end-to-end. G2 validation (2026-04-21, `recording_20260421_230013.h5`) showed 885 → 2 e-stops with Commit D; the remaining 2 are the target of the pre-emergency min-gate (activation pending Phase G2).

### 6. Curve Phase Scheduler (trajectory-owned)

Controls lookahead contraction as the car approaches curves. Three phases:
- **FAR:** normal lookahead table, map-curvature preview only
- **ENTRY:** begins contracting lookahead at `curve_local_phase_distance_start_m` (10m normal, 12m tight) before curve
- **COMMIT:** aggressive error-severity-scaled contraction fires from `curve_local_commit_distance_ready_m` (8m)

**Mode:** `phase_active` (base default as of 2026-03-13, promoted from overlays)

**Why commit_distance_ready_m is track-specific (NOT in base):** 8.0m works on s_loop and mixed_radius because their approach straights are long enough that 8m is a small fraction of the approach. On hairpin (80m straights, back-to-back R20+R15 arcs with no gap between), 8m COMMIT + 10m ENTRY arm covers most of the short straight — the scheduler stays latched through the straight, producing the same premature-latch oscillation that Workstream C1 fixed on s_loop. Empirically validated 2026-03-13: promoting commit=8.0 to base caused hairpin to regress from 79→59/100 with an e-stop. Reverted to base=3.0; sloop and mixed_radius overlays retain 8.0 as track-specific overrides.

**Arc-distance gate:** `_reference_entry_track_profile` is auto-loaded from `--track-yaml`. When loaded, ENTRY/COMMIT fire at exact geometry-derived distances rather than perception-derived curvature estimates. This is the single most impactful robustness improvement for turn scheduling — eliminates the 16+ frame late turn-in observed on tracks without a loaded profile.

### 7. Configuration System

**Base:** `config/av_stack_config.yaml` — all defaults; all tracks inherit this

**Track overlays** (merge on top of base at runtime via `--config`):

| Overlay | Track | Key overrides |
|---|---|---|
| `config/mpc_sloop.yaml` | s_loop | MPC enabled, s_loop-specific MPC weights, map FF off |
| `config/mpc_highway.yaml` | highway_65 | MPC enabled, 15 m/s speed settings, r_steer_rate=2.0 |
| `config/mpc_mixed.yaml` | mixed_radius | MPC enabled, q_lat=0.5, r_steer_rate=2.0, g_cap=0.20 (keeps R40 in PP) |

**Overlays should only contain genuinely track-specific parameters:**
- Speed targets / max speed
- MPC weights (q_lat, r_steer_rate) tuned for the track's operating-point curvature range
- g-cap overrides for specific radius constraints (e.g., mixed_radius R40)

**Scheduling geometry (phase_distance, commit_distance, lookahead tables, scheduler mode) belongs in base** — these were validated identically across s_loop and mixed_radius and promoted to base on 2026-03-13.

**Config loading pitfall — HDF5 new field registration (6 locations required):**
(1) create_dataset, (2) list init, (3) per-frame append, (4) resize loop, (5) write, (6) ControlCommandData construction in orchestrator.py. Missing any location produces silent zeros.

### 8. Recorder — `data/recorder.py`
- Async threaded HDF5 writes (30-frame buffer)
- 250+ telemetry fields: camera images (gzip), timestamps, vehicle state, perception, trajectory, control, ground truth, MPC pipeline diagnostics
- Stall detection on write thread

### 9. Analysis Tools — `tools/analyze/`

| Tool | Purpose |
|---|---|
| `analyze_drive_overall.py --latest` | Primary 26-section summary report (includes curvature histogram §24, per-regime error breakdown §25, model-plant comparison §26) |
| `analyze_regime_boundaries.py [track] --all` | Physics-based regime boundary analysis: computes PP/LMPC/NMPC expected error from first principles, derives optimal controller at each (κ,v) operating point, suggests regime config thresholds |
| `analyze_convergence.py [--metric X] [--track Y]` | Experiment convergence detector: reads experiment journal, flags spinning-wheels patterns (repeated failures with same root cause), recommends escalation from tuning to architecture |
| `run_ab_batch.py` | A/B config comparison (≥5 runs each) |
| `mpc_pipeline_analysis.py --latest` | Phase 2.8 MPC pipeline health (regime, fix status, state quality, worst frames) |
| `counterfactual_layer_swap.py` | Layer isolation (perception/trajectory/control attribution) |
| `replay_perception_locked.py` | Replay with frozen perception — isolates trajectory/control |

### 10. PhilViz — `tools/debug_visualizer/`
- Flask server (port 5001), debug=False — **must restart after any backend edit**
- Tabs: Summary, Diagnostics, Triage, Issues, Layers, Compare, Chain, Gates, **MPC Pipeline** (added 2026-03-13)
- MPC Pipeline tab: regime distribution, 2.8.1-2.8.4 fix status, state quality cards, severe frame inspector
- `backend/mpc_pipeline.py` — returns `has_mpc: false` for PP-only recordings (safe for all tracks)
- **Frame/clock parity (2026-11-03, T-PHILVIZ-FRAME-PARITY):** `backend/scoring_frames.py` wraps the scorer's own
  resolvers (`select_lateral_error_frame`, `select_time_base`, `gt_out_of_lane_mask`, `scored_heading_rmse` from
  `tools/drive_summary_core.py`) so every PhilViz backend reads the SAME lateral frame, clock, out-of-lane frame and
  heading source as the scorer; a `scoring_registry` kill-switch flips both. Consumers: `layer_health` (Control lateral
  term + jerk dt), `triage_engine` (`lateral_rmse_m`/`lateral_p95`, grade oscillation, commanded-jerk dt; interframe
  duration is now a span, not the last stamp), `diagnostics` (control_analysis RMSE/hotspots, time axis, command
  profiles), `issue_detector` (`high_lateral_error`, `out_of_lane`, `centerline_cross`, failure frame), `server.py`
  (`/api/recording/<f>/scoring-frames`, `/meta.scoring_frames`, derived chart signals `derived/scoring_time_s` ·
  `derived/lateral_error_scored_m` · `derived/lateral_error_at_car_m`, default chart x axis, `derived/distance_m`
  integrated on the scored clock, frame endpoint `control.lateral_error_scored` + `lateral_error_frame`). Deliberately
  still on `control/lateral_error`: the reference-geometry under-activation detectors, the MPC GT cross-track contract
  and the mpc_e_lat alignment check — there the lookahead quantity IS the subject. Before the change PhilViz's triage
  reported hill_highway golden lateral RMSE 0.195 m vs the scorer's 0.035 m (hairpin 0.176 vs 0.579). Parity test:
  `tests/test_philviz_scoring_frames_parity.py` (27 tests: six goldens + synthetic frame/clock disagreement). Header
  badge `lat: at_car · clock: recorded_verified · ool: at_car · hdg: gt_path_tangent` turns amber on a legacy-frame file.
- **Recording contract lint (2026-11-03, T-PHILVIZ-INVARIANT-LINT).** `tools/debug_visualizer/backend/invariant_lint.py` evaluates
  cross-field agreements per recording — the class of check that found ten of the 22 fixes logged 2026-09-23..10-18 (sign ×4,
  frame ×3, units ×2, clock ×1) and that no single-signal threshold detector can see: recorded clock vs `vehicle/unity_time`
  (span ratio within 5 %), `ground_truth/path_curvature` vs `trajectory/reference_point_curvature` sign, curvature vs
  `control/steering` sign (a field that never changes sign while its partner does is named UNSIGNED), the two at-car lateral
  fields' declared anti-correlation (`lane_center_x_at_car` +right of car vs `selected_lane_cross_track_road_frame_at_car`
  +right of centre), actual/commanded steer gain per 2 m/s bin against Unity's recorded `max_steer_angle_deg_at_speed`
  (Lerp fallback before 2026-10-17), the snapshot's experiment-arm keys, field health (zero-filled / wrong-length /
  constant must-vary datasets; constant string labels reported as idle values) and, with the scorer summary, layer score ==
  100 − Σ listed deductions. Surfaces: `/api/recording/<f>/invariants`, `/meta.invariants` → header badge `contracts: …`,
  triage pattern `measurement_contract_violation` (severity `measurement`, sorted first), CLI
  `tools/analyze/lint_recording_invariants.py` (exit 2/1/0), `/diagnose` Step 0. Verified on day one: the 2026-10-05
  goldens FAIL `curvature_sign_vs_steering` with "ground_truth/path_curvature … UNSIGNED" on hairpin/mixed/s_loop/sweeping
  (the 9d482b1 defect); all 20 fresh tracks pass; every current recording WARNs that
  `control.regime.stanley_tight_curve_routing` is not in the snapshot (T-SNAPSHOT-STANLEY-ARM-KEY). Blind spot: two fields
  that are both unsigned on a one-direction track agree perfectly — only the steering check sees that, and only where the
  car steers both ways. Test: `tests/test_philviz_invariant_lint.py`. A new sign/frame/clock/unit convention must add a row
  here in the same commit as the writer.
- **Known stale surfaces** (filed 2026-11-03 as T-PHILVIZ-DECISION-STRIP / T-PHILVIZ-API-SCHEMA-CLI /
  T-PHILVIZ-SIGNAL-REGISTRY-GATE): the Control tab still shows the retired Speed Governor rows and a Pure Pursuit
  section with no Stanley, speed-owner or radar card; detectors key on `speed_governor_active_limiter_code`; the ~30
  JSON routes have no schema or CLI entry; nothing reads `stanley_*`, `mpc_leff_*`, `radar_fwd_track_*`.

---

## Data Flow (per frame, normal mode)

```
1. Unity captures camera frame (30 FPS)
2. Unity POSTs frame + vehicle_state + GT signals to FastAPI bridge
3. Orchestrator fetches latest frame and state
4. _pf_run_perception: image → lane polynomial coefficients (segmentation CNN)
5. _pf_compute_lane_geometry: map curvature lookup + curve-phase scheduler update
6. _pf_apply_lane_gating: EMA smoothing, jump clamping, outlier rejection
7. _pf_run_speed_governor: velocity profile lookup + v_max from map κ, cap-tracking
8. _pf_plan_trajectory: ref point (smoothed) + lookahead (phase-contracted)
9. _pf_compute_steering: PP or MPC → steering + throttle/brake
10. _pf_apply_safety: rate/jerk limit, emergency stop latch, lateral bounds
11. _pf_send_control: bridge returns command to Unity
12. _pf_record: HDF5 async write (250+ fields)
```

**Key signal sources per step:**
- Step 5 curvature: **map primary**, perception fallback
- Step 8 lookahead: phase-contracted via arc-distance gate (map-driven)
- Step 9 MPC e_lat: `groundTruthLaneCenterX` (GT lane center) — not perception polynomial

**Step 9 PP `steering_before_limits` — four additive terms (all upstream of rate/jerk limiter):**
1. Geometric pure-pursuit base term from lookahead
2. Feedback term (smoothed lateral error)
3. Map feed-forward term (phase-gated `atan(L × κ)`, `pid_controller.py:2615`)
4. Lateral-error recovery term (continuous smoothstep on `max(|lookahead|, |gt_at_car|)` ∈ [1.0, 2.0] m, `pid_controller.py:2618` — replaces orchestrator post-limiter 1.2×/1.5× multiplier deleted 2026-04-18)

Step 10 orchestrator safety **no longer modifies** `control_command['steering']`. It still reduces `throttle` (0.5× / 0.8×) when lateral error is high and engages the emergency-stop latch on true off-road conditions. All steering authority is governed by the controller (PP or MPC) + rate/jerk limiters inside `control/pid_controller.py`.

---

## Coordinate System

- Unity world space: X-right, Y-up, Z-forward
- Camera image: 480×640 pixels (H×W)
- Perception output: polynomial coefficients in pixel space
- Trajectory ref point: meters in vehicle-relative frame
- Control: normalized steering [-1, 1], throttle/brake [0, 1]
- GT lane center error: `groundTruthLaneCenterX` — vehicle-vs-lane in camera frame (+right = car right of center)

---

## Test Suite

**Current: 735 passing, ~10 skipped** (as of 2026-03-13)

Key test files:
- `tests/test_comfort_gate_replay.py` — 32 tests, two tiers (synthetic + golden recordings), all 5 tracks
- `tests/test_mpc_controller.py` — 14 tests: correctness, constraints, performance, fallback
- `tests/test_regime_selector.py` — 11 tests: hysteresis, blend ramp
- `tests/test_control.py` (79 KB) — comprehensive PP mode coverage
- `tests/test_config_integration.py` — config loading, overlay merging, field validation

Golden recordings (all 5 registered in `tests/fixtures/golden_recordings.json`):

| Track | Score | Notes |
|---|---|---|
| s_loop | 95.6 | PP only (4–7 m/s, below MPC threshold) |
| highway_65 | 96.2 | MPC active ~80% of frames |
| hairpin_15 | 79.0 | PP only; empirical R15 ceiling; gate set at 75 |
| sweeping_highway | 93.5 | MPC active ~75–77% |
| mixed_radius | 93.9 | PP↔MPC hybrid; q_lat=0.5 + r_steer_rate=2.0 |

---

## Known Pitfalls

1. **`--track-yaml` is mandatory.** Without it the vehicle falls through the road (315,000N impulse crash).
2. **MPC q_lat operating-point sensitivity:** q_lat=10.0 (base) works on highway (κ≈0.003) but causes hunting on moderate curves (κ=0.007). Highway and mixed_radius overlays use q_lat=0.5. s_loop MPC never activates so q_lat is irrelevant for s_loop.
**Actuator-lag model, UNGATED since 2026-11-09 (T-LATERAL-LMPC-SPEED-MARGIN 2026-10-12 → T-LMPC-ARC-OSCILLATION-GROWTH-R100).** In the
LINEAR_MPC regime the controller runs the actuator-augmented QP (4-state: adds the first-order steering actuator, tau 0.25 s) on every frame
(`mpc_actuator_speed_gate_mps: 0`). It fixes the high-speed loop margin (the 0.4–0.5 Hz mode crosses unity gain between 9.8 and 11.6 m/s).
History: because the augmented feedforward carried a curvature-scaled steady offset on hill's then-6.6 m/s R100 arcs, 2026-10-12 gated it by
speed (actuator above 9.0 m/s, kinematic below, hysteresis 0.5, two solvers, `MPCController.compute_steering` dispatch) — and the 0.08 g budget
promoted the same day moved hill's arcs to 8.86 m/s, INSIDE the band. Which solver drove an arc then depended on whether the entry braking
touched 8.5 m/s: on the seven 2026-11-08 hill runs (14 arc stretches) the kinematic solver at the κ-scheduled q_lat 1.9 grew a 0.5 Hz
oscillation on 5 of 8 stretches (the Control "Oscillation Growth" band 92–100), the actuator solver on 0 of 6 while holding −0.08 m inside
(the two-writer / lookahead-reference offset, T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3). The QP structure is fixed per solver (no per-frame
rebuild). `mpc_curvature_sign: -1.0` (2026-10-11) feeds the solver its own curvature convention in both the camera-frame and inter-frame
writers. Kill-switches: `mpc_actuator_model_enabled`, `mpc_actuator_speed_gate_mps: 9.0` (the legacy two-solver dispatch, bit-exact;
A/B overlay `config/exp_ab_lmpc_gate_9.yaml`). Per-frame state is recorded: `control/mpc_actuator_model_active`, `control/mpc_q_lat_effective`
(`tools/lmpc_dispatch.py` reconstructs both from speed on older files). A speed-thresholded switch between two controller STRUCTURES must be
re-checked against every track's profile speed whenever a speed owner moves them (lint `lmpc_solver_dispatch`).

3. **Regime mask in analysis scripts:** `mpc_mask = regime >= 0.5` (not `>= 1.5`). Regime encoding: 0=PP, 1=LINEAR_MPC, 2=NONLINEAR_MPC. Using `>= 1.5` silently drops all current MPC frames.
4. **Curvature undercall is fundamental, not a training bug.** Camera lane polynomials see κ≈0.52× actual on R15. This is geometric — second-derivative amplification of noise. Map curvature is the correct source; do not attempt to fix via retraining.
5. **Scoring cap mechanism:** `critical_cap=79.0` fires when Safety or Trajectory layer score is 60–79.9 (yellow). Cadence has zero weight in scoring. Score of exactly 79 is almost always a Trajectory-yellow cap, not cadence.
6. **Smith predictor ring buffer:** abandoned in Phase 2.8.4 — PP steering values at PP→MPC transitions corrupted predictions. Current implementation uses simple linear extrapolation. Ring buffer code kept for diagnostics only.
7. **PhilViz requires manual restart** after editing any backend file. Flask runs `debug=False` — no auto-reload.

---

## CI / Testing Infrastructure (T-033)

### Test Layers

| Layer | File | Tests | What it catches |
|---|---|---|---|
| Comfort gate pass/fail | `test_comfort_gate_replay.py` | 32 | Gate threshold violations (accel, jerk, lateral, e-stops) |
| Scoring regression | `test_scoring_regression.py` | 25 | Silent scoring drift from pipeline/config changes |
| Full suite | `pytest tests/ -v` | 774+ | All code-level regressions |

### Scoring Regression Pipeline

```
Golden HDF5 recordings (5 tracks, on-disk)
        │
        ▼
test_scoring_regression.py
  ├── Re-scores each via analyze_recording_summary()
  ├── Compares against tests/fixtures/scoring_baselines.json (frozen metrics)
  ├── Asserts: score tolerance, layer health, comfort gates, metric deltas
  └── Writes: data/reports/gates/latest_scoring_regression.json
        │
        ▼
conftest.py gate bundle writer
  ├── Reads latest_scoring_regression.json
  └── Embeds regression_deltas into gate_report.json
        │
        ▼
PhilViz Gates tab
  └── Renders color-coded regression delta table (green/yellow/red)
```

### Config Change Detector

`tools/ci/check_config_regression.py` — runs in CI on PRs (informational, not blocking).

Monitors: `config/av_stack_config.yaml`, `config/mpc_*.yaml`
Classifies params as scoring-critical (lateral control, speed governor, comfort, regime, curve scheduling) vs. other.

### CI Workflow (`.github/workflows/tests.yml`)

Steps in order:
1. Runbook sync check
2. `pytest tests/ -v` — full suite
3. `pytest tests/test_scoring_regression.py -v` — scoring regression (blocking)
4. Config change report (PR-only, informational)
5. Coverage report

### When to update baselines

After any intentional scoring formula change or new golden recording registration:
1. Update `tests/fixtures/scoring_baselines.json` with new metric values
2. Update `BASELINE_SCORES` in `tests/conftest.py` if overall scores changed
3. Run full suite to confirm green

## PP Lookahead Signal Chain

The PP lookahead distance passes through 10+ mechanisms. When diagnosing lateral error or late turn-in, trace this chain to find the tightest constraint:

```
Map geometry ─► preview_κ (exact, lag-free)
                    │
Distance/Time ─► local_gate_weight (smoothstep, lag-free, 0→1)
                    │
                    ▼
           ┌── entry_weight (= local_gate_weight in proportional mode)
           │
           ▼
  Ld_target = lerp(Ld_straight_table, Ld_entry_table, entry_weight)
           │
           ▼ severity_scale (0.8-1.0, based on entry_severity × local_gate_weight)
           │
           ▼ tight_curve_scale (0.5-1.0, smoothstep on path κ > 0.01)
           │
           ▼ min floor (reference_lookahead_min = 2.5m)
           │
           ▼ global slew (shorten: -0.35m/frame, lengthen: +0.20m/frame)
           │
           ▼ entry shorten guard (-0.20m/frame, gated by lgw ≥ 0.2 + distance)
           │
           ▼ [controller] PP floor: max(sqrt(8R×e_target), k×speed, 2.0m) — physics-based, gated by ENTRY
           │
           ▼ [controller] floor slew (-0.15m/frame)
           │
           ▼ Final Ld → PP geometric steering: δ = arctan(2L·sin(α) / Ld)

  Phase state machine (STRAIGHT→ENTRY→COMMIT):
    - Still runs for diagnostics, scoring, late turn-in detection
    - Still gates PP floor (safety backstop)
    - Still gates regime selection (PP vs MPC)
    - Does NOT gate lookahead blend, FF, or shorten guard (proportional mode)

  Key parameters:
    Entry table:  reference_lookahead_speed_table_entry (7-10m)
    Commit table: reference_lookahead_speed_table_commit (4-7.5m)
    PP floor:     physics formula: max(sqrt(8R×e_target), k×v, Ld_min) — e_target=0.04, k=0.4, Ld_min=2.0
    Slew rates:   reference_lookahead_slew_rate_shorten_m_per_frame (0.35)
    Time arm:     curve_local_phase_time_start_s (1.2s)
```

**Diagnostic checklist for late turn-in:**
1. Check `entryOnP50` — if < 0.45, the EMA hasn't crossed threshold (but this no longer gates lookahead in proportional mode)
2. Check `ppLdMin` — if > 6m, the lookahead isn't contracting enough (entry table too conservative or slew limiting)
3. Check `floorRescueMax` — if > 1.0m, the PP floor is doing heavy lifting (planner-side contraction insufficient)
4. Check `preLdStepMin` — if large negative, lookahead is collapsing abruptly (slew or guard issue)
5. Check `entrySevP50` — if < 0.3, severity scaling isn't applying (curvature too gentle for severity threshold)

## Stanley tight-curve controller (2026-10-15, tight-curve research)

**Why:** every optimization-MPC variant (kinematic, dynamic/expm) tracks a tight arc but fails the reversals/exits
and leaves the lane on s_loop (R40) and hairpin_15 (R15); Pure Pursuit survives the transitions but apex-cuts
(at-car RMSE 0.37 / 0.97 m). Classical Stanley — geometric, with an explicit heading term — is the transition-robust
law that also tracks. It was already in the codebase as a <2 m/s parking controller, inhibited on curves.

**Law (control/pid_controller.py, `compute_stanley_from_errors`):** `δ = w·ψ_e + atan(k·e / max(v_soft, v)) − atan(L·κ_ff)`,
then normalized by 30° like PP (`stanley_output_units: radians`) and CLIPPED to ±max_steering. Inputs, each a
kill-switched defect fix found 2026-10-15 (legacy defaults are bit-exact with the old parking path):
- `e` = `gt_cross_track_m`, the CAR's road-frame offset (+right). The call site assumed the lane-centre convention
  (its exact negative, corr −1.000) → `stanley_cross_track_source_aware: true` negates the `road_frame_at_car` source.
- `ψ_e` = `−headingDeltaDeg` (`stanley_heading_source: gt_path_tangent`). The legacy source, PP's `heading_error`,
  is the pursuit angle to the lookahead point and CONTAINS cross-track (corr +0.59/+0.82 with the offset): the two
  terms fought (corr −0.5…−0.83) → 0.4 Hz weave; but it also carried the anticipation, so it can only be dropped
  together with the next two items (Smell 7 lesson, journal #53).
- `κ_ff` from the **map horizon** (`stanley_ff_curvature_source: map_horizon`), interpolated `v·τ` ahead
  (`stanley_ff_preview_tau_s: 0.35` = actuator τ 0.25 s + 2 frames; the S-reversal excursion sat exactly one lag
  ahead). The horizon is signed **+left** (track-profile `direction_sign`); `reference_point['curvature']` is **UNSIGNED**
  (Unity's GT curvature field has no sign, so the orchestrator's sign fallback resolves to +1; corrected 2026-10-17) — the
  legacy source therefore steered LEFT on every curve, wrong on every right-hand one (journal #54, #60). `stanley_ff_plant_gain: 0.78` divides the FF by the measured steering delivery ratio (closed-loop sysid 2026-10-11); it looked harmful only while the FF was inverted. The lag-preview is neutral at s_loop speed.
- `VehicleController(full_config=…)` now resolves all `stanley_*` law keys from `control.lateral` (they were
  constructor defaults on that path → harness A/B arms were bit-identical).

**Routing (control/regime_selector.py):** `stanley_tight_curve_routing: true` makes Stanley take exactly the slot PP
held — the LMPC curvature ceiling (`map κ ≥ mpc_max_map_curvature`, preview-fed) while `v ≤ stanley_tight_curve_max_speed_mps`
(9.0). Low-speed Stanley (<2 m/s, curve-inhibited), LMPC default and NMPC guards are untouched.

**Results (at-car frame, 2026-10-15):** s_loop Traj 81.9 → 95.4, Control 100, RMSE 0.37 → 0.082 m; hairpin overall
49.3 → 92.4 (scorer frame fixed), RMSE 0.97 → 0.089 m, Control 100, OOL 0 both. Tests:
`tests/test_stanley_tight_curve_contract.py`, `tests/test_regime_selector_stanley_tight.py`.
**Resolved 2026-10-17:** every curvature is signed +left at the source (Unity `GetPathCurvature` axis fix; orchestrator
`reference_curvature_sign_source: gt_map`; inter-frame writer `mpc_interframe_curvature_source: map_signed`), so both LMPC
writers and all `reference_point['curvature']` consumers share one convention (T-LATERAL-DUAL-CURVATURE-SIGN). **Harness limit:** `tests/test_lateral_sign_contract.py`'s plant is invalid at R15 for every controller
(PP diverges 49 m) and emits both curvature fields from one path — Unity is the verdict on tight curves.

## Steer-command interface (2026-10-17, T-STANLEY-FF-SPEED-MAP)

Unity applies a normalized command as `desiredSteerAngle = steerInput × Lerp(30°, 16°, v / 12 m/s)` (CarController.cs),
then a 0.25 s actuator filter and a 90°/s rate limit. Every controller here computes a wheel angle in radians and used to
normalize it by a **fixed 30°**, so the delivered angle was the command × r(v) = 1 − 0.467·min(v/12, 1) — 0.875 at
3.2 m/s, 0.79 at 5.3, 0.55 at 11.6 (verified from recordings: steering_angle_actual / steering_input matches the Lerp
within 1° from 2–10 m/s; above 10 m/s the measured ratio also carries actuator dynamics).

`control/steer_interface.py` is the actuator-interface layer: `resolve_max_steer_rad(v, plant_deg)` prefers Unity's
per-frame `maxSteerAtSpeedDeg` (CarController → bridge model `VehicleState.maxSteerAtSpeedDeg` → orchestrator
`current_state['max_steer_angle_deg_at_speed']` → recorded as `vehicle/max_steer_angle_deg_at_speed`), falling back to the
documented mirror `unity_max_steer_rad(v)`; `steer_rad_to_normalized(delta, max_steer)` converts the law's radians.
Stanley uses it under `stanley_output_units: radians_speed_map` (the fixed-30° `radians` mode and `normalized_legacy`
remain kill-switch positions); in that mode `stanley_ff_plant_gain` is ignored — the map replaces the constant that could
only be right at one speed (0.78 fit s_loop's 5.3 m/s, over-steered hairpin's 3.4 m/s). The normalization actually used
is recorded per frame as `control/stanley_max_steer_rad_used` so an A/B arm can be asserted from the recording.
**Rule for any new Unity field:** four hops — C# state struct, bridge Pydantic model (undeclared fields are dropped by
`model_dump()`), orchestrator state dict, recorder (6-location pattern) — and a static check on a recording.
Follow-ups: T-STEER-INTERFACE-PP-LMPC (PP's `np.radians(30.0)` at two sites; the LMPC actuator ratio),
T-STANLEY-ENTRY-SATURATION (23 % of hairpin entry frames at the 0.7 clip, untouched by the interface).

## LMPC plant gain model (2026-10-21, T-LMPC-UNDERSTEER-FF — landed kill-switched OFF)

`trajectory.mpc.mpc_plant_gain_model: kinematic | understeer_gain` (`control/mpc_controller.py`, MPCParams → MPCSolver).
In the 2DOF decomposition (`mpc_ff_decomposition_enabled: true`) the QP's steady state is where the MODEL predicts zero
heading drift, so the steady curve offset is dictated by the heading row's steer gain, not by the feedforward:
`mpc_feedforward_wheelbase_m 3.65` is an inert proxy. `kinematic` (production, bit-exact legacy) uses `v/L` with L = 2.5 m
and no actuator gain below the 9 m/s actuator gate, over-stating the plant gain by (1 + K_us·v²/L)/g ≈ 1.7–2.1 at 8.7–12 m/s;
the P-loop supplies the difference as a standing offset that grows with lateral acceleration (hill R100 +0.03 m at 8.7 m/s →
+0.07 m at 10.7 m/s, journal #69). `understeer_gain` puts `L_eff(v) = L + K_us·v²` into the model rows, the delay
forward-simulation and both feedforward paths, with `K_us = m/L·(lr/Cf − lf/Cr)` derived from `mpc_vehicle_*` and
`mpc_tire_cf/cr_nominal` (0.0100 rad/(m/s²)) — never a fitted constant; `mpc_plant_gain_actuator_ratio_in_model` adds the
0.78 actuator gain to the kinematic rows too. Result fields `model_leff_m` / `model_steer_gain_scale` are solver outputs
(recorder plumbing is Phase C, not landed). **Why OFF:** the Phase 0.5 margin gate failed — `tools/analyze/
lmpc_closed_loop_oracle.py` shows the corrected model raises the loop gain ×1.6–2.1 at the recorded rate limits
(0.044–0.08) and today's `q_lat` / `r_steer` were tuned around the wrong model (journal #70). Enable only after
T-LMPC-LOOP-DESIGN-CORRECT-MODEL re-derives the weights for the correct model and passes the oracle gate. **2026-11-09:** that
straight-line oracle drives `MPCSolver` directly (so its "production" row has always been the actuator solver, and its κ path was never
exercised); `tools/lmpc_loop_oracle.py` closes the loop through the production controller with BOTH writers on an arc, and on the 11-08
plant it does NOT reproduce the recordings (sensitivity 2.6–3.7× vs 1.4–1.7×; R100 steady offsets depend on the inter-frame hold fraction,
which drifts in Unity) — the two-writer loop's margin and steady state are certified in Unity, in both cadence regimes, until an oracle
passes `--acceptance`. **Item 3 measured 2026-11-10 (not promoted):** the two LMPC writers steer to two references — the camera writer's
`mpc_e_lat` is Unity's lookahead field, which on every LMPC frame equals **e_car + Ld·sin ψ − ½Ld²κ_mpc** (Ld = `vehicle/ground_truth_lookahead_distance`
6.0 m; residual ≤ 0.03 m), the inter-frame writer's is e_car — so they differ by a constant 0.157 m on hill R100 and the car settles at
−w_cam·gap, w_cam the camera command's hold fraction (asleep 34/70 ms ≈ 0.5 → −0.08 m inside; awake regular 50 ms 0 … 0.3, phase-locked →
0 … −0.05; camera-only arm −0.163 in both regimes). `mpc_actuator_gain_ratio` 0.78 is wheel ÷ camera command and bundles that dilution (the
actuator's DC gain is 1.0: wheel/desired 1.03–1.07). One at-car reference for both writers (`mpc_e_lat_reference_mode: at_car_gt_legacy`,
overlay `config/exp_ab_at_car_no_preview.yaml`) makes the gap 0.000 and leaves the MODEL's load: hill +0.015…+0.021 asleep (Traj 98.8) /
+0.03…+0.075 awake, mixed R200 −0.10, sweeping R300 +0.06, Control 100 — production stays on the legacy reference (missed its ±0.03 gate
awake); the preview as an explicit COST (`mpc_lookahead_cost_enabled`, one Ld held by `MPCController._preview_Ld`, the inter-frame call
passes `None` and inherits it) is rejected: the QP trades e for ψ and its DC gain on e_car collapses (hill +0.08…+0.16 outside). Measure
with `tools/lmpc_writers.py` (lint `lmpc_writer_reference_gap`, analyze §3 `ref_gap=` / §26); fields `control/mpc_preview_ld_m`,
`control/interframe_steering_sent`; the snapshot's control section carries `interframe_extrapolation` since 2026-11-10. **Items 1–3 PROMOTED
2026-11-10 21:30 — the LMPC command interface and plant model.** The QP's normalised command is in units of `_max_steer_at_speed(v)` (the Unity Lerp
30°→16°) and Unity's input in units of the SAME `maxSteerAtSpeedDeg`; both writers nevertheless multiplied it by `control.lateral.max_steering` 0.7
(`mpc_output_units: normalized_legacy`) — `mpc_actuator_gain_ratio` 0.78 was that 0.7 × the plant's 1.02 DC gain. `speed_map` sends the QP command
as-is (clipped to ±max_steering) through ONE helper pair (`VehicleController._mpc_norm_to_command` / `_command_to_mpc_norm`) used by the camera
frame, the inter-frame writer, the warm start and the delay compensation. The plant's steer-to-yaw wheelbase is tan(wheel)/κ = 3.54–3.67 m on every
arc (sysid yaw 3.2–3.8): `mpc_plant_gain_model: measured_leff` + `mpc_plant_leff_m 3.6` puts it into the heading row AND the feedforward (the inert
`mpc_feedforward_wheelbase_m` 3.65 is retired to 0). The 2DOF decomposition added δ_ff to the solution for every layout but substituted it into the
dynamics only on the kinematic rows; the actuator rows now carry α·g·δ_ff[k] (`mpc_ff_decomposition_actuator_consistent`) — without it the
actuator QP's zero-error command was 1.58× its model's need. The actuator model runs on the controller's own last command for both writers
(`mpc_actuator_state_source: command`); the measured wheel angle is ~100 ms + τ stale and, read as the current state, made the camera writer
over-correct. Weights are unchanged at the design gain (`tools/lmpc_gain_hold.py`: no single state-weight scale holds both of today's Unity-domain
gains). Unity's road heading is the centred tangent at the car's station (`GroundTruthReporter.roadHeadingCenteredTangent`; the legacy chord sat half
a sample behind — hill 0.2°). Unity, 18 runs in both regimes: hill arcs −0.006…−0.012 m (Traj 99.1–99.2), mixed −0.064 (the body heading's steady sideslip — resolved the same night, next paragraph), sweeping +0.042, Control 100 everywhere. Measure with
`tools/lmpc_plant_gain.py` (lint `lmpc_command_interface`, analyze §3 `leff=` / §26); fields `control/mpc_steering_normalized`, `control/mpc_command_scale`,
`vehicle/road_heading_centered_tangent`. Tests:
`tests/test_mpc_plant_gain_model.py` (K_us derivation, L_eff, steady state per mode, legacy bit-exact, `__new__` guards).
Memory: `feedback_mpc_steady_state_is_the_model`.

**LMPC heading state — body minus its slow sideslip (PROMOTED 2026-11-10 23:30, T-GT-HEADING-IS-BODY-NOT-COURSE).** The kinematic model
row is ė = v·sin ψ: ψ is the COURSE (velocity direction). Both writers were driven on Unity's `headingDeltaDeg` (BODY − road tangent), and the
WheelCollider car holds a steady sideslip β on arcs (body − travel: mixed R200 +0.39°, sweeping R300 −0.27°, hill R100 +0.06°, sign of the turn)
that the QP corrected through K_ψ as a constant error — −(K_ψ/K_e)·β = 0.05 m outside on mixed, the residual after the model fixes. The travel
direction from world positions equals the GT road tangent to −0.002° on every arc (the "lane-station" hypothesis is refuted; one `TrackPath`
serves search and tangent). Unity reports the rigidbody's planar course (`GroundTruthReporter.lastCourseDeltaDeg` / `lastBodySlipDeg` →
`vehicle/course_delta_deg` / `vehicle/body_slip_deg`, NaN on a pre-rebuild player). ONE orchestrator helper, `_lmpc_heading_error_rad`, resolves
`trajectory.mpc.mpc_heading_error_source` for BOTH writers (camera: `reference_point['lmpc_heading_error_rad']`; inter-frame: `_run_interframe_update`);
Stanley and the scorer keep the body heading. `body_minus_slow_slip` = body − LP(body − course, `mpc_heading_slip_filter_tau_s` 3.0 s), blended to
body below 3 m/s, one filter state advanced on `unityTime`. The pure `course` is a recorded NEGATIVE result (journal #74): β's FAST part is the yaw
lead that damps the loop (β leads steering by 7 frames, corr(β, ė) +0.64 on the stable arm) and removing it made mixed and H2 unstable (57 / 49);
τ 3 s passes 11 % of β at 0.5 Hz and settles 3.2 s after arc entry. Unity 10 runs both regimes: mixed −0.001…−0.002 (Traj 97.4–97.8), sweeping
−0.002 (99.5), hill −0.007…−0.011 (99.0–99.1), H2 99.9, Control 100, lint 0 FAIL 0 WARN. `body` = kill-switch (overlay
`config/exp_ab_lmpc_heading_body.yaml`). Measure with `tools/lmpc_plant_gain.py` (`travel_minus_road_deg`, `body_slip_deg`,
`qp_heading_minus_course_deg`; lint `lmpc_heading_source`, analyze §26 "LMPC heading state" / §3 `slip=`). Tests `tests/test_lmpc_heading_source.py`.
Memory: `feedback_verify_metric_frame_before_tuning` #19 — a bias correction must be a LOW-PASSED estimate that keeps the fast part.

## Lane model — the reference lane is a Python object (2026-11-11, T-CAP-MULTILANE-HIGHWAY Phases 1–2)

Until 2026-11-11 "which lane" lived in Unity: `GroundTruthReporter.currentLane` (a fixed field, the right lane), `startInRightLane`, and the
scenario actor's `lane_offset_m` in metres; the Python stack consumed one derived number, `groundTruthSelectedLaneCrossTrackRoadFrameAtCar`.
Now the track YAML carries `lanes` / `lane_width_m` / `ego_lane` (defaults = the legacy 2 × road_width/2, ego right) and actors are placed by
`lane: i` (TrackLoader derives (i − (N−1)/2)·w); Unity reports `groundTruthLaneCount` / `groundTruthLaneWidthM` / `radar_fwd_target_lane_index`
and `GetLaneCenterOffsetForLane(i)` is the general form. `av_stack/lane_model.py::LaneModel` is the planner's lane object (count, width, ego,
TARGET, `cross_track_to(i)` = road-frame offset − centre offset, +right); the orchestrator builds it every frame
(`_lane_reference_cross_track`, ONE helper for the camera and inter-frame LMPC writers) and records `control/target_lane_index` (= ego lane until
the behaviour layer, Phase 3), `control/lane_reference_source`, `control/lane_reference_cross_track_m`. `trajectory.lane_reference_source`:
`lane_model` steers to the model's target-lane cross-track (the one place a lane change, Phase 4, moves the reference); `unity_selected` steers
to Unity's field (legacy). Identity: while target == selected the two are the same arithmetic on the same Unity state — `tools/lane_model_replay.py`
reads 0.000000 m on every golden, lint `lane_reference_identity` (FAIL-class) checks it per recording, analyze §29 prints it, PhilViz issue /
triage / flag `lane_reference_*`. **PROMOTED 2026-11-11 13:30:** the base is `lane_model`; `unity_selected` is the kill-switch
(`config/exp_ab_lane_reference_unity_selected.yaml`). Unity identity A/B on the rebuilt player (11 runs, asleep regime): 0 bad frames and max |Δ|
0.000 m on highway / mixed / hill / s_loop / hairpin / sweeping / H2 / H9, H9 `wrong_lane` 100 %, same-player controls (highway, hill) within
run-to-run scatter — the promotion rests on the identity, not on layer deltas smaller than that scatter. `ControlCommand.target_lane_index` reaches Unity so the radar's same-lane association can follow
the target lane from Phase 3. Scoring: LaneCompliance (Phase 0) activates the moment `control/target_lane_index` is recorded — the first such
recordings are the 2026-11-11 nightly's; never compare an overall score across that night. Tests: `tests/test_lane_model.py`,
`test_lane_model_replay.py`, `test_lane_reference_hand_off.py`, `test_track_coverage.py::TestLaneLayout`.

**N-lane geometry in Unity (2026-11-11 daytime).** `RoadGenerator.CreateLaneLines` draws N − 1 white dashed dividers at (k − N/2)·w for N ≠ 2
(two lanes keep the legacy yellow centre line). `GroundTruthReporter.GetSelectedLaneLineOffsets()` is the one definition of "the lane lines": the
SELECTED lane's centre ∓ w/2 from the road centre (+right) — both lane-line computations (at the car and at the lookahead) read it, and
`GetLaneCenterAtCar / AtLookahead(i)` place lane i at (i − selected) widths from that pair's midpoint; `GetLaneCenterPosition(…, laneCount)` and the
start pose use (i − (N−1)/2)·w. For N = 2 every one of these evaluates to the legacy floats bit for bit (centre(1) = 0.5·3.6f, ∓ 0.5·3.6f → 0 and
3.6f), which the identity A/B above proves on the recordings. `currentLane` starts as the configured ego lane. `tracks/highway_3lane.yml` is the
worked example (10.8 m carriageway, `lanes: 3`, `lane_width_m: 3.6`, `ego_lane: 2`; recording 125107: lane_count 3 × 3.60, line spacing 3.600, target
lane 2, sub-millimetre from 25 s). **Known launch defect on multi-lane roads:** the CV perception fallback pairs the left divider with a line beyond
the right edge (one 7 m lane) and the low-speed lateral writer (regime −1 below ~2.3 s, blended with the PP pipeline) follows that perception
reference while the LMPC follows the lane model — 1.06 m at 4 s, recovered by 15 s; two writers, two references (T-LAUNCH-LOW-SPEED-WRITER-
PERCEPTION-REFERENCE). The two-lane tracks never showed it because perception and GT agree there. Perception is report-only on multi-lane tracks
until the segmentation retraining (T-PERC-MULTILANE-CV-FALLBACK).

## Behaviour layer — the lane-change decision and its reference PATH (2026-11-12, T-CAP-MULTILANE-HIGHWAY Phase 3; landed kill-switched)

**Sizing (2026-11-13, T-LANE-CHANGE-TRACKING-OVERHEAD-RESERVE — PROMOTED with `behavior.lane_change.enabled: true`):** the lateral budget is the CAR's allowance.
The road's κ·v² comes off it first; what remains is split between the path and the tracking controller's IDENTIFIED overhead: a_path = a_rem / (1 + ρ),
`tracking_overhead_ratio` ρ 0.47 (seven 11-13 gate runs at 14.5 m/s: car − path = +0.37…+0.55 over a 0.93–0.94 path; the overhead is the heading state's
sideslip transient through K_ψ and scales with the path's curvature). Straight-road change 3.6 m at 0.10 g: 5.57 s / 81 m at 14.5 (4.60 s with ρ 0 = the
legacy sizing, overlay exp_ab_lane_change_overhead_ratio_0.yaml). Unity gate: 5/5 changes at accel p95 0.82–0.95 (was 1.26–1.53), peak path error
0.10–0.13 m. Re-identify ρ after any lateral-loop change (T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING should bring it toward 0.1). On an arc the
remaining budget shrinks and a change may be infeasible within max_duration_s — the physics, not a defect. **Stage 2 — ρ RE-IDENTIFIED 2026-11-13 ~21:20 on the promoted course-lead loop (T-LANE-CHANGE-OVERHEAD-REIDENTIFY): `tracking_overhead_ratio` 0.47 → 0.35.** ONE definition (`tools/lane_change_analysis.tracking_overhead`): car accel p95 ÷ path accel p95 − 1 over the `changing` frames on the 10 Hz grid; ten L2 runs, five per cadence regime — asleep 0.27 / 0.30 / 0.24 / 0.09 / 0.15, awake 0.13 / 0.13 / 0.19 / 0.12 / 0.27; the constant = the max of the worse regime rounded UP to 0.05 (the 12:30 median had under-reserved one run: car 0.968 vs the 0.95 bar). T 5.57 → 5.34 s / 84 → 80 m at 15 m/s; predicted car p95 on the worst recorded run 0.91. Lint `lane_change_decision_contract` now WARNs when the car exceeds the a_rem the path was sized for or ρ_measured > ρ_planner + 0.10; analyze §29 prints the measured overhead per change. The window definition moves ρ by ±0.1 (the gate scripts' path-arc window read 0.07–0.38 on the same runs) — quote it with the number. Kill-switch `config/exp_ab_lane_change_overhead_ratio_0_47.yaml`. **Unity gate 2026-11-13 21:23–21:36 (ρ 0.35, base config): PASS — PROMOTED.** L2 ×3 asleep + ×2 awake: 5/5 changes succeed in 5.35 s (predicted 5.34), car accel p95 0.897 / 0.822 / 0.829 / 0.889 / 0.793 ≤ 0.95 (path p95 0.69–0.70; ρ_measured +0.29 / +0.19 / +0.19 / +0.28 / +0.14 — inside the identification's max 0.30), peak path error 0.065–0.081 (≤ 0.13), SI 100, LaneCompliance 100, Trajectory 99.1–99.4, 0 collisions, lint 0 FAIL (the two known L2 WARNs only); highway_65 99.97 identity, lint clean. One awake run read 0.28 — the regime split seen on the first four runs was scatter; the max-of-all-runs rule covers it.

`behavior/lane_change.py::LaneChangePlanner` decides the TARGET lane once per camera frame (`_pf_plan_lane_change`, after the trajectory, before
the steering stage) with MOBIL on the production IDM: `control.acc_controller.idm_acceleration` is ONE car-following model for the ACC and for
MOBIL's Δa terms (incentive = Δa_ego + p·(Δa_new_follower + Δa_old_follower) > Δa_th; safety: the new follower and the ego behind its new leader
never below −b, b = `acc.idm_comfortable_decel_mps2`). The utility is continuous; the commit is hysteretic in time (`confirm_s`, `min_dwell_s`);
an unsafe change aborts while the reference is still on the origin side (`abort_progress_max`); **the abort's return is TWO quintics (2026-11-14, T-LANE-CHANGE-ABORT-PATH-SIZING, `abort_path_sizing: two_phase`): ARREST — from the current offset / slope / slope rate to rest at the turnaround, the shortest within the path budget a_rem/(1+ρ) — then a from-rest minimum-jerk RETURN at the same budget (`lane_change_reference.arrest_then_return`, `TwoPhaseReturnPath`, the LaneChangePath interface for every consumer). The matched-state reversal sized like a FULL change (80 m, `full_change`) carried the car ~1 m INTO the aborted lane for 2.5 s (Unity L3 1.03 m: the body over the divider); one quintic bounded by the budget (`budget`) still read 0.83–0.99 m — a single quintic from a moving state to the far target spends its budget on the end constraints. **The decision is a reachability test (2026-11-14, T-LANE-CHANGE-ABORT-REACHABLE-SET):** the ARREST is designed to an evasive allowance (`abort_lateral_accel_budget_mps2` 1.5 = the scored comfort limit), the RETURN to the planned budget; `abort_reachable` evaluates that return at every unsafe `changing` frame and the planner aborts iff the body clearance to the divider ≥ 0 (and progress < `abort_progress_max`, a ceiling), else commits past (`control/lane_change_abort_clearance_m`). The LaneCompliance scorer judges a justified abort on the body staying in the origin lane, not on comfort. Physics: an abort arrests ẏ (ẏ²/2a) and comes back; harness 0.78 → 0.49 → 0.32 m, Unity gate L (13:07 asleep / 13:10 awake): abort at progress 0.206 / 0.178, return 63 / 51 m ending 5.2 / 4.1 s after the abort, excursion over the whole abort **0.84 / 0.60 m** (legacy 1.01 / 1.03; one bounded quintic 0.83 / 0.99), LaneCompliance 100, lint 0/0, 0 collisions, car p95 0.47 / 0.42 within the budget, the later pass + return unchanged; Control 97.0 on the awake run = the "Oscillation Growth" window reading the abort swing inside a stationary 16–44 s straight stretch (asleep −0.7, a scorer-window item: T-METRIC-OSC-GROWTH-LANE-CHANGE-WINDOW). The excursion follows the abort PROGRESS: reversing the lateral acceleration at the min-jerk peak under the comfort budget costs ≈ 0.7 m (0.67 m/s × the flip time) before the velocity is braked (ẏ²/2a ≈ 0.3) — the comfort budget's floor there is ≈ 1 m and the margin to 0.9 is physics, not tuning; the abort decision belongs to the REACHABLE SET under an evasive budget (T-LANE-CHANGE-ABORT-REACHABLE-SET, P1), not to `abort_progress_max` 0.5 (where the floor exceeds a lane);** the ROAD decides whether
changes are allowed (`lane_change_permitted` in the track YAML — only `highway_3lane`; every two-lane two-way track and every ACC scenario is
unaffected by construction); the regime must be the LMPC at the commit (Stanley has no path-curvature input). Traffic = Unity's ONE radar candidate
as a per-lane leader / follower view (`LaneTraffic.from_radar_candidate`: lane index, signed arc distance, the actor's road speed
`radar_fwd_target_speed_mps`); the free-flow speed is the PLANNER's `governor_target_speed_mps`, never the ACC output (Phase 0: that makes every
incentive 0). Config `behavior.lane_change.*` (`enabled: false` = kill-switch; arm `config/exp_ab_lane_change_on.yaml`); snapshot sections
`behavior` and `track`; lint ARM key `behavior.lane_change.enabled`.

**Executor — a path, not an offset (`av_stack/lane_change_reference.py`).** The reference moves along a quintic in DISTANCE TRAVELLED u (minimum
jerk from rest), and every lateral writer reads three quantities from it: `_lane_reference_cross_track` subtracts y(u) (source
`lane_change_profile` while active), `_lmpc_heading_error_rad` and the camera writer's `gt_heading_error_rad` subtract atan(dy/du) (+right), the
steering stage's `apply_to_reference` adds −y″/(1+y′²)^{3/2} (+left) to the at-car curvature and the signed horizon and the inter-frame writer adds
it to its κ — ONE path for the camera writer, the inter-frame writer and Stanley (the crossfade partner); module-level helpers keyed on the station
`_lane_change_u` (integrated on Unity time per camera frame, extrapolated by speed for a fresher state). Length = v_commit × √(5.77·w / a_rem),
a_rem = `lateral_accel_budget_g`·g − max|κ_map|·v² over the reach — the ONE lateral comfort owner; 4.60 s at 0.10 g on a straight; a slower car
takes longer at v² less acceleration. **Negative result (harness, same day):** the first build parameterised the path in TIME; its heading
reference atan(ẏ/v) grew as the car braked behind the lead it was about to pass, and the LMPC's QP stopped converging on every braking change
(153/280 solves inaccurate, 4 m off the path; with the heading frozen at the commit speed the same loop tracked within 0.32 m). A geometric path
has no speed coupling — 800/800 solves, 0.09–0.19 m peak lag.

**Unity (player rebuild required).** The received `target_lane_index` sets `GroundTruthReporter.currentLane` (every selected-lane GT field and the
OOL frame follow the decision); the radar's same-lane scale is one lane width (== roadWidth/2 bit for bit on two lanes) and during a change a lead in
the car's PHYSICAL lane or in the target lane is same-lane — the ACC keeps the old lead until the car crosses the divider and picks up the new
lane's lead at once (harness L2: ACC-owned 47/47 frames to the divider, free flow after); `radar_fwd_target_lane_index` is populated on every
candidate (Phase 1 set it only on the fallback branch — it read −1 on every frame), `radar_fwd_target_speed_mps` is new, `groundTruthLaneChangePermitted`
carries the road's rule.

**Scoring, lint, consumers.** `scoring_registry.LATERAL_ERROR_LANE_CHANGE_MODE: planner_reference` — inside a manoeuvre window (target change →
T_MAX + HOLD + 1 s) the Trajectory layer's at-car error and the OOL mask read the car vs the COMMANDED path (`control/lane_reference_cross_track_m`),
not vs the new lane's centre; identity without target changes (`lane_centre` = kill-switch; `tools/lane_change_analysis.py::scored_at_car_series`,
routed through `scoring_frames`). Lint `lane_change_reference_replay` (FAIL: ref_ct ≡ rfo − offset to 1 mm; the recorded offset follows the
minimum-jerk path rebuilt from the commit frame's station and length to 5 mm) and `lane_change_decision_contract` (WARN: a commit against MOBIL's own
rules). Recorded: `control/lane_change_state|reason|incentive_mps2|safety_margin_mps2|progress|duration_s|length_m|station_m`,
`lane_reference_offset_m`, `lane_change_curvature_ref`, `mpc_solver_status`; analyze §29 "Lane change" lines; PhilViz issues
`lane_change_unsafe_commit` / `lane_change_reference_mismatch`, triage `lane_change_incentive_without_safety` / `lane_change_profile_replay_broken`,
flags `lane_change_active` / `lane_change_reference_mismatch`; MCAP `/decisions.lane_change_state`. **Harness** `tests/lane_change_harness.py`
(ACC point-mass plant + sign-contract lateral plant + production controllers + N scripted actors, graded by the REAL LaneCompliance scorer):
L1 scripted change left/right exact mirror (0.19 m lag), L2 pass a slow lead (commit incentive +1.6, success in 2.95 s, lateral accel p95 1.16,
no collision, replay exact), L3 abort on an accelerating follower (back on the origin lane, retry after the cooldown), L4 stay when unsafe.
**Nightly coverage (2026-11-14, T-NIGHTLY-LANE-CHANGE-SCENARIO):** L2 / L3 / L4 / L5 are in `tracks/scenarios/` and the ACC sweep inventories them; their
verdict is `tools/analyze/lane_change_scenario_gate.py` (one expectation table per scenario on the scorer's and the lint's own helpers; the ACC cards'
detection / gap bars are not gates on a passed lead). The email renderer accepts `L` ids; `/e2e` and `/run` resolve l2–l5.
**Found on the way:** OSQP's status string is `solved inaccurate` (a space) — the LMPC's accept list spelled it with an underscore, so every
inaccurate solve has counted toward `mpc_max_consecutive_failures` and the PP fallback (T-LMPC-OSQP-INACCURATE-STATUS; landed `mpc_solver_accept_inaccurate:
false` = legacy, arm `config/exp_ab_lmpc_accept_inaccurate.yaml`, status recorded). **Unity gate 2026-11-12 (10 runs):** every change succeeded (4 scored, 2.6–2.8 s, both regimes), 0 collisions, lint clean, the
ACC held the lead to the divider, controls identical (highway_3lane ON 97.45 / OFF 97.44, H9 `not_permitted`, highway_65 identity) — stays OFF: the car's
lateral accel p95 read 1.46–1.68 vs the 1.5 gate (path design peak 0.98) with a rate-limiter saturation deduction, because the LMPC tracks e = 0 + κ_ff
and meets the moving reference late (0.19–0.35 m) — a path PREVIEW over the QP horizon was filed as the fix (T-LANE-CHANGE-PATH-PREVIEW) — **REFUTED 2026-11-13:** the camera writer already previews the path's κ (`mpc_kappa_preview_used` 1.0); the error is a κ-PROPORTIONAL OFFSET (corr(e, κ_path) 0.9, e/κ 41–54 m per 1/m, lag 0.05 s): the steady-sideslip model was scheduled on the ROAD's κ (0 on the straight) while the body slipped 1.0° ∝ κ_path, and through K_ψ/K_e (10.8 m/rad at 14.5 m/s) that is the offset — `mpc_heading_slip_curvature_source: reference` schedules it on road + path κ (see "LMPC heading state"); the SignalIntegrity deduction read the trajectory layer's perception-reference limiter on LMPC-owned frames (`SIGNAL_INTEGRITY_RATE_LIMIT_SOURCE: active_writer`). Found and fixed at the
gate: the GT lane-boundary e-stop read Unity's selected-lane cross-track (= the target lane after the commit) and latched a stop 0.9 s into the first
change — it now reads the car vs the commanded path; a 0.34 m/s² launch-transient commit at 4.5 m/s → `min_speed_ratio` 0.5; the path is sized for the
free-flow speed (v² scaling); the L2 lead starts 120 m out so the decision falls inside the scorer's window.

## Traffic actors — scripted or reactive (2026-11-16, T-TRAFFIC-REACTIVE-ACTORS)

```
track YAML actor ──► LeadVehicle.Initialise ──► SpeedProfiler (profile → v0(t))
                                              └► TrackWaypointFollower.FixedUpdate
                                                   scripted: v = v0(t)                          (every ACC lead)
                                                   idm:      v += IDM(v, v0, gap, Δv)·dt         (reaction: idm)
AVBridge.FixedUpdate ─► UpdateReactiveTrafficLeaders: per reactive actor, nearest same-direction vehicle ahead in its lane on the GT road frame
                        (actors; the ego once |e_ego − c_lane| < w/2 + 0.95) → SetLeader(bumper gap = arc Δ − 4.43, speed, kind)
AVBridge.PopulateTrafficActorState ─► vehicle/traffic_actor_{reaction,speed_mps,desired_speed_mps,idm_accel_mps2,leader_gap_m,leader_kind}
```
IDM = `control/acc_controller.idm_acceleration` (C# port pinned by test), parameters = the base `acc` IDM block (T 1.5, s0 2.0, b 3.0; a = the profile's
accel when it accelerates, else 2.0). Twin: `tests/lane_change_harness.py` `Actor(reaction="idm")`. MOBIL's safety term models the new follower as exactly
this driver; testing it against blind actors made every commit-past a rear-end.

**Dense traffic (2026-11-16, T-TRAFFIC-DENSE-FOLLOWERS — L3d, two reactive followers):**
- **First step:** an IDM actor's first `FixedUpdate` only takes the profile speed (`IdmAccel = 0`). Its leader's `CurrentSpeed` is 0 until the leader has stepped once; reading it
  braked a follower-behind-an-actor one physics step at the IDM's interaction rate (−4.64 m/s² on L3d run 1). Player rebuilt 2026-11-16 10:33.
- **Actor contact has no Unity event** (actors carry a trigger collider and no Rigidbody). The evidence of two actors touching is an actor-led
  (`leader_kind == 1`) `leader_gap_m` at 0; the gate FAILs `chain_no_contact` below the IDM min gap (2.0 m), the lint WARNs at 0.
- **Whose braking is it:** a reactive actor's hardest IDM accel is read BEFORE and AFTER the ego's first commit. After-commit past b = the ego forced it (gate FAIL
  `follower_brakes_within_b`); before-commit past b = the scenario's placement (gate WARN `spawn_settled`). The lint splits the same WARN by `leader_kind`.
- **What MOBIL sees:** the lane table holds the NEAREST actor ahead / behind per lane. A second follower is hidden behind the first for as long as the first is behind the ego,
  and becomes the lane's follower the frame the first has passed — on L3d the return to lane 1 waits ≈ 8 s for it (`unsafe_follower` → `unsafe_leader` alongside → `no_incentive`).
  The table is ground truth: unlimited range, no occlusion, no latency (T-SENSOR-REAR-CORNER-RADAR-MODEL).
- **Known limitation — station quantised to the path sample spacing (1 m):** `GroundTruthReporter.FindClosestPointOnOval` returns the nearest pre-sampled point, so every
  gap in the lane table, the reactive IDM and the lead metrics moves in 1 m steps (`leader_gap_m` 45.57 ⇄ 44.57; an actor alongside flips follower ⇄ leader frame to frame).
  Per-frame actor accel carries ≈ 0.3–0.5 m/s² of it. Not fixed (T-TRAFFIC-STATION-QUANTISED-1M); quote follower decel numbers with that caveat.

## Regime transition — the crossfade partner is the live Stanley law (2026-11-11, T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE)

`VehicleController.compute_control` runs the Pure Pursuit pipeline first (its reference is the trajectory's reference point — the perception
lane centre at the lookahead), then the regime selector picks LMPC / Stanley / NMPC / PP and, while `regime_blend_weight` w < 1, the command is
`(1 − w)·partner + w·incoming`. Until 2026-11-11 the partner was PP's live command in every branch (only the PP-return path used the previous
command), so every LMPC↔Stanley hand-off carried PP's opinion; on two-lane roads perception agrees with the ground truth and the injection was
≤ 0.004, on `highway_3lane` the CV fallback mis-paired the dashed dividers (one 7 m "lane", reference point +3.1 m), PP sat at its 0.70 clip and
the two launch windows (LMPC→Stanley at 0.8 s, Stanley→LMPC at 2.3 s) crossfaded from it: 1.06 m at 4 s, heading 11°, recovered by 15 s.
**Now** (`control.regime.transition_blend_partner: stanley_law`): the partner is the LIVE GT-based Stanley law evaluated on this frame's state
(`_stanley_command()`, the same method the Stanley regime runs — cross-track at the car, path-tangent heading, map-horizon FF, Unity's max
steer at speed). In a Stanley→X window that is the outgoing controller itself (true bumpless transfer); in an X→Stanley window it is the
incoming one and the window collapses to Stanley at once — which is what the legacy PP partner amounted to whenever perception agreed with the
ground truth. Every blend site (LMPC, Stanley, NMPC, PP-return) and the inter-frame writer in `compute_interframe_steering` use it; without a
GT cross-track the partner falls back to the previous frame's command (`previous_cmd`). `pp_pipeline` is the kill-switch (legacy arithmetic
bit for bit; overlay `config/exp_ab_blend_partner_pp.yaml`). **Two variants were rejected on the harness** (LMPC→Stanley hand-off mid-correction
from a 0.5 m offset, `TestCrossTrackSignInTheClosedLoop`): the outgoing command frozen for the window overshot to 0.79 m and the previous command
replayed (the 2.9.1 recursive form) to 0.64 m, against 0.50 for legacy PP and for stanley_law — a replayed command cannot see the state turning;
the partner must be live and read the trusted reference. Recorded per frame: `control/regime_blend_partner_cmd`, `control/regime_blend_partner_source`,
`control/regime_blend_incoming_cmd`; `tools/regime_transitions.py` lists every window (outgoing / partner / incoming / sent — on pre-field files
the partner is estimated from the PP pipeline's final command); lint `regime_transition_partner` WARNs when |partner − outgoing| > 0.05 inside a
window; analyze §25 prints the windows; PhilViz issue `regime_transition_injection`, triage `regime_blend_partner_mismatch`, layer-health flag.
Harness: `run_launch()` in `tests/test_lateral_sign_contract.py` (speed ramp through both windows with a perception offset on the reference
point only) — legacy 1.14 m at 4.5 s, stanley_law 0.000, agreeing perception identical. **Mixed's known defect** (filed, not the partner): the
regime guard uses max(at-car, preview) curvature and the preview reads the R60 arc ~100 m early, so Stanley takes over at 46.4 s on a 12 m/s
straight and oscillates ±0.15–0.2 m until the arc at 54 s on every arm (T-REGIME-PREVIEW-HANDOFF-TOO-EARLY).

## Regime hand-off horizon (2026-11-11, PROMOTED 2026-11-12 with the κ-scheduled heading state, T-REGIME-PREVIEW-HANDOFF-TOO-EARLY)

The tight-curve guard (`compute_control` ~6488) feeds the regime selector `max(curvature_map_abs, preview)`. The legacy preview
(`regime_preview_mode: curve_entry_preview`) is the reference entry preview's curvature — `get_curve_context`'s `max(kappa_abs)` over the track
profile it is handed, i.e. the NEXT curve's κ however far away (mixed: the R60's 0.0167 from 79 m). Stanley therefore owns every straight that
precedes a tight arc (s_loop and hairpin: 99 % of the lap) and oscillates on them at speed (at-car rms hairpin 6.4 m/s 0.012, s_loop 9.3 m/s
0.04, mixed 11.6 m/s 0.10). `handoff_horizon` (`_regime_preview_curvature`) previews the max map κ within d = v·`stanley_handoff_preview_s`
read from the orchestrator's 50 m / 1 m map horizon (`curvature_horizon_signed` / `_distances`); 1.6 s = stanley_min_hold_frames 15 +
stanley_blend_frames 10 at the 50 ms camera period + Stanley's 0.35 s FF preview, so the switch completes as the arc begins (harness: legacy
hands off 4.3 s before the arc, horizon 0.8 s; Unity mixed 6.5 → 0.7 s). Recorded: `control/regime_preview_curvature_abs` /
`regime_preview_distance_m`; `tools/regime_transitions.py` reports each Stanley window's `lead_s` to the next tight arc and the straight it
held (`straight_hold_s`, rms); lint `regime_handoff_lead` (WARN > 3 s or rms > 0.05), PhilViz issue / triage / flag `regime_handoff_too_early`.
**Unity verdict (8 runs):** mixed straight rms 0.10 → 0.03, Trajectory 97.5 → 97.7, arc entry unchanged; highway / hill unchanged; **hairpin
Trajectory 92.7 → 90.4, s_loop exits 0.06 → 0.09 / 0.13 m** — the LMPC now takes the straight after each tight arc and
`mpc_heading_error_source: body_minus_slow_slip`'s 3 s filter carries the arc's sideslip (hairpin R15 at 4 m/s: +5–6°, gone within 1 s of
the exit) into the straight as a 1.5–2.5° heading-state error for ~4 s; the LMPC under-corrects (−0.02…−0.09 vs the live Stanley partner's
−0.3) and drifts to 0.25 m where Stanley had held 0.10. **PROMOTED 2026-11-12 14:10** once the κ-scheduled heading state (next paragraph) removed the exit memory: hairpin 93.4 ×2 (its 120 m straight 0.098 → 0.02 m
rms), s_loop 96.5 ×2, mixed 97.9 with Stanley taking over 0.6 s before the R60 and the straight 0.10 → 0.05 m rms. `curve_entry_preview` = kill-switch
(`config/exp_ab_regime_preview_legacy.yaml`).
Rule: a hand-off horizon is a TIME at the current speed (not a distance, not "the next curve"), and a hand-off exposes the INCOMING
controller's state at that point — certify the exit side as carefully as the entry.
**The fix for the exit (T-LMPC-HEADING-SLIP-MEMORY-AT-ARC-EXIT, PROMOTED 2026-11-12 14:10 — `mpc_heading_slip_steady_model: kappa_scheduled`, `none` = kill-switch `config/exp_ab_heading_slip_legacy.yaml`):** the heading
state becomes body − w·(β_ss + LP(β − β_ss)) with β_ss = κ_GT·(a − b·v²), the bicycle steady sideslip identified on ten settled arcs of the
11-11 recordings (a 1.647 m, b 0.02034 s², rms 0.22°, sign change at 9.0 m/s; `tools/lmpc_heading_slip_model.py`) — **re-identified 2026-11-13 in
y = β/κ space (T-LMPC-SLIP-MODEL-REFIT-HIGH-SPEED): a 1.714 m, b 0.02239 s² on 17 settled road arcs 3.6–15.0 m/s incl. the ACC scenarios' 49-s 15.0 m/s arcs (y rms
0.070 m, the 15 m/s arcs within 1 %). The 11-11 regression in β let the hairpin's ±5° rows set both constants and under-read every LMPC-driven arc 12–28 % in the
ratio; the old pair is the kill-switch `config/exp_ab_heading_slip_2026_11_12.yaml`. Lane-change windows are validation data (κ_car/κ_path 1.26, β lags κ_path
0.2 s), never identification data.** **The slip TRANSIENT the state still carries (β − β_ss − LP, p95 0.5–0.66° on a lane change) is corrected through
K_ψ like the steady slip was: on the 11-13 gate runs its coefficient on the path error is −10.4…−12.2 m/rad = −K_ψ/K_e (R² 0.6 → 0.87), ≈ half of the
0.16–0.23 m. It is also the loop's damping (corr with ė +0.47–0.65 on changes and on normal driving; journal #74) — T-LMPC-COURSE-STATE-WITH-EXPLICIT-
DAMPING must replace it with an explicit term, never subtract it. The rest of the lane-change error is the loop's actuator-lag response with the
reference fixed at the car (harness on the right plant 8 m per 1/m; T-LANE-CHANGE-REFERENCE-PREVIEW). The QP's zero-error command equals the
feedforward at every speed (`tools/lmpc_gain_hold.py gains`); K_e's fall with speed is the κv² fade by design (T-LMPC-LOOP-GAIN-VS-SPEED refuted 11-13).** **The QP's states are Frenet errors and its κ(s) horizon IS the path preview (a planar path is its κ(s)); an offset/heading
reference over the horizon would double-count it — T-LANE-CHANGE-REFERENCE-PREVIEW refuted 11-13. The harness residual is the
unmodelled 0.1 s pipeline delay plus the rate-penalty comfort trade — 3 m per 1/m / 0.025 m on the corrected harness driver (the 8 m per 1/m and the
"harmful delay compensator" measured 11-13 noon were the driver's uncommitted warm start: `run_closed_loop` never called `update_last_steering_norm`
and the camera writer's fallback stored `steering / max_steering` in speed_map — fixed 14:00).** **Ground-truth curvature contract (2026-11-13, T-GT-PATH-CURVATURE-GRADE-ARTEFACT):** `ground_truth/path_curvature` and the road heading are PLAN-VIEW quantities — Unity's
`GetPathCurvature` projects the two path directions at s ∓ 1.5 m onto XZ before `−SignedAngle(prev, next, up)` (`pathCurvatureHorizontalProjection`, arm
`vehicle/path_curvature_horizontal_projection`; false / absent = the legacy 3-D `Vector3.Angle`, which read hill's grade ramps as −0.0177). Player generations and their arms: 11-04
brake-as-decel (`vehicle/brake_accel_applied_mps2`), 11-08 throttle band off (`vehicle/throttle_effective`) + tyre sub-steps (`vehicle/tyre_substeps`), 11-10 centred road
tangent (`vehicle/road_heading_centered_tangent`), 11-13 plan-view curvature. Offline identity: `tools/gt_path_curvature_replay.py` (TrackBuilder + GetPathCurvature in Python).
Every κ-scheduled consumer (slip model κ_ref, any lead or FF) reads this field; lint `gt_curvature_vs_map` classifies disagreements with the map as GRADE (artefact) or
arc-boundary (the map's at-car κ one sample behind the GT; information).

**Map station contract (2026-11-13 evening, T-MAP-ODOMETER-LEADS-GT):** `_track_odometer_m` is the CENTRELINE arc-length station of the car — the index of every map lookup
(`_map_curvature_at_distance`, `_map_curvature_horizon_signed` → the LMPC κ(s) horizon / FF and the inter-frame `map_signed` κ, Stanley's `map_horizon` FF, the regime hand-off
horizon, the velocity profile / posted-limit stations, the ACC lead station, the course lead's κ̄). `_update_track_odometer` dead-reckons it from |Δposition| (x, z) and, since
tonight, divides each increment by (1 + κ_map(s)·e_right) with e_right = `roadFrameLateralOffset` — the Frenet denominator: a car e metres right of the centreline travels
(R + e)/R per centreline metre. Before that the station was the car's own path length: +1.8 % per metre of a left arc in the right lane (hill +2.6 / +2.8 / +5.2 m ahead of the GT
at its κ steps; s_loop / hairpin / mixed ±3 m with the arc's sign), so every preview-based term pre-steered / braked / handed off 3–6 m early and the stage-1c course lead read
+1.3° of false heading state at hill's second entry. `map_odometer_lane_offset_correction: false` = legacy; `control/track_odometer_raw_m` keeps the legacy station,
`control/map_odometer_correction_m` the cumulative difference; lint `map_odometer_vs_gt` locates the car at each GT κ half-crossing and reports odometer − truth per step.

**Traffic view of the behaviour layer (Phase 4, 2026-11-14):** Unity owns N traffic actors (`traffic_actors:` in the track YAML; `lead_vehicle:` stays actor 0;
profiles constant / hard_brake / accel_away / stop_go / `accel_at_time` / `accel_on_ego_commit` — the last reacts to the planner's target lane switching to the
actor's lane). The forward radar — the ACC's sensor — picks its CANDIDATE per frame among them (`AVBridge.SelectForwardRadarCandidate`: a collided actor, else
the nearest ahead in the ego's physical or target lane, else the nearest ahead) and the association / hold / collision-override code is unchanged. The
behaviour layer reads the ground-truth per-lane TABLE (`AVBridge.PopulateLaneTrafficTable`: nearest same-direction actor ahead and behind per lane, arc gap
centre-to-centre wrapped on the loop, speed; −1 = none) through `LaneTraffic.from_gt_lane_table` (bumper gaps with the radar's 4.43 m offset) —
`behavior.lane_change.traffic_source: gt_lane_table`; `radar_candidate` = Phase 3's single forward candidate (no follower ever visible). MOBIL is asymmetric
since Phase 4 (`keep_right_bias_mps2` 0.5: + toward the right-most lane, − toward the left; bounded by Δa_th and the pass incentive). Lint
`lane_traffic_vs_radar` holds the table and the radar to the same object; fields `vehicle/lane_traffic_{leader,follower}_{gap_m,speed_mps}` (n, 4).

**`course_yaw_lead` (LANDED 2026-11-13 PM, kill-switched — stage 1b):** the heading state = the COURSE error (+ the < 3 m/s body blend) + an EXPLICIT lead
T(v)·LP(ψ̇), ψ̇ = r_IMU − v·κ_ref (κ_ref = road κ + lane-change path κ), τ_f 0.10 s; T(v) = the identified plant's sideslip lead (`control/sideslip_plant.py::SideslipLead`,
0.23 / 0.40 / 0.70 s at 9.9 / 12 / 14.5). It writes explicitly the lead the body heading's sideslip transient used to provide by accident (journal #74), so the
QP no longer corrects that transient through K_ψ: on the dynamic plant ζ 0.04–0.08 → 0.29–0.44, arcs identical (ψ̇ = 0 there: the DC gains are untouched),
lane-change overhead 0.31 → 0.14 at the cost of a larger path error on the κ ramp (0.056 → 0.105 m). Fields `control/mpc_heading_lead_term_rad` / `_T_s`;
lint `lmpc_heading_lead` (mean lead on settled arcs ±0.1°). **Unity 2026-11-13: NOT promoted** — identical on H2 / sweeping / highway, hill entries 4× worse and the
lane-change path error 2× because the lead reads the heading-error rate against the at-car reference the QP's preview is not steering toward, and because
Unity's `ground_truth/path_curvature` carries a −0.018 artefact on hill's grade transitions (lint `gt_curvature_vs_map`; T-GT-PATH-CURVATURE-GRADE-ARTEFACT —
the production slip model read that field until the 15:27 rebuild). **Stage 1c (2026-11-13 evening, `mpc_heading_lead_reference`):** the lead extrapolates
the heading error T ahead, so its reference must be the path T ahead — ψ̇ = r − v·κ̄, κ̄ = the mean path curvature over the next v·T metres from the orchestrator's
1 m map horizon (`_map_curvature_preview_horizon_signed`, built per camera frame; the inter-frame writer reuses it) plus the lane-change path's κ(u) sampled over
the same window (`path_extrapolated`, the default; `at_car` = the 1b form). Recorded as `control/mpc_heading_lead_kappa_bar`; lint `lmpc_heading_lead` checks the
mean lead on settled arcs, the pre-steer CONFLICT before each κ step (the at-car signature: the lead opposing the upcoming turn by > 0.3° on > 5 frames) and the κ̄
writer contract (the recorded κ̄ = the recording's own κ averaged over the next v·T). The filed yaw-rate-INNOVATION lead (r − v·tan δ_wheel/L_eff) was tested first
and REFUTED on the dynamic plant: in closed loop the yaw rate is mostly the commanded rate, so the innovation is the plant's yaw lag −τ_r·ṙ — a yaw-acceleration
term with no phase lead (ζ −0.17 / −0.40 at 12 / 14.5 m/s with either sign). Dynamic plant with the extrapolated reference: ζ 0.44 / 0.36 / 0.29 (= 1b), settled
arcs 0, every LMPC κ-step entry below both 1b and body_minus_slow_slip, lane-change overhead −0.02 with the path error held (0.064 vs 0.056 / 0.105). **Unity gate 2026-11-13 18:13–18:31 (11 runs, both regimes, plan-view player): NOT PROMOTED (STOP rule: an entry peak above the control's).** hill C1 entry peak 0.113–0.162 → 0.037 / 0.062 / 0.037 / 0.109 (better on 4/4) but C2 0.030–0.045 → 0.076 / 0.038 / 0.106 / 0.053 (worse on 3/4); arcs −0.016…−0.023 (control −0.010…−0.015), pre-arc ≤ 0.005, Trajectory 98.4–98.7 (control 98.6–98.8), Control 100; H2 / sweeping / highway identical with every LMPC entry smaller (H2 0.058 → 0.024–0.038, sweeping 0.052 → 0.037, highway 0.030 → 0.020, mixed R200 0.122 → 0.046; Trajectory mixed 98.2); L2 peak path error 0.10–0.13 → 0.065 / 0.069 with car accel p95 0.72–0.81 (control 0.82–0.95), ρ_Unity +0.07 awake / +0.38 asleep, SI 100, lint `lmpc_heading_lead` PASS on 11/11 (0 pre-steer conflict frames, κ̄ contract pass, settled-arc lead +0.02–0.03°). **Mechanism of the C2 regression (frame table 39.5–41.5 s):** the lead extrapolates along the MAP horizon, and the stack's dead-reckoned odometer leads the GT by ≈ 1 % of distance on hill — the map's κ steps sit 0.8 m early at C1 (odo 162), 2.8–3.1 m at the first exit (318), 3.3–3.9 m at C2 (394), 5.0–5.8 m at the second exit (551), identically on the control runs (mixed: −1.2 m at 196, +1.7 at 510) — so at C2 κ̄ reads 0.0100 for 0.3 s before the real arc, the lead adds +1.0…+1.3° of heading state, the QP pre-steers 3 m early and the car overshoots INSIDE (−0.10 m at 40.7 s; the control, whose FF is on the same early map but has no lead, −0.038). The lead is right wherever its reference is aligned (C1, the planner's own lane-change path, H2 / sweeping / highway) and wrong exactly where the map is off. NEW: T-MAP-ODOMETER-LEADS-GT (the FF already lives with it). That evening the odometer WAS corrected (T-MAP-ODOMETER-LEADS-GT, the Frenet denominator) and the re-gate passed: **Unity gate 2 (2026-11-13 19:53–20:04, the stage-1c re-gate ON THE CORRECTED ODOMETER, 7 runs): PASS — PROMOTED ~20:30 (`mpc_heading_error_source: course_yaw_lead`, `mpc_heading_lead_reference: path_extrapolated`; `body_minus_slow_slip` = kill-switch overlay config/exp_ab_heading_body_minus_slow_slip.yaml).** hill ×4 (both regimes): C1 entry peak 0.061 / 0.093 / 0.054 / 0.069, C2 0.086 / 0.089 / 0.058 / 0.093 (body_minus_slow_slip on the same station 0.139–0.143 / 0.118–0.123; the 15:27 legacy-odometer control 0.113–0.162 / 0.030–0.045), arcs −0.015…−0.022, pre-arc ≤ 0.006, Trajectory 98.7–98.8 (vs 98.2–98.3 / 98.6–98.8), Control 100, lint PASS (0 pre-steer conflict frames, κ̄ contract pass, settled-arc lead +0.035°); L2 asleep / awake: peak path error 0.062 / 0.068 (control 0.10–0.13), car accel p95 0.82 / 0.70 (control 0.82–0.95), ρ_Unity +0.15 / +0.09 (control 0.35–0.45), 1/1 changes, SI 100, LaneCompliance 100; H2 awake 99.96, Control 100. First base-config run 20:08 (hill asleep): 99.72, Trajectory 98.8, C1 0.068, C2 0.072, every arm asserted from the snapshot, lint PASS. Stage 2 (re-identify `tracking_overhead_ratio`: the planner still reserves ρ 0.47 for a loop that now adds 0.09–0.15) filed. **Harness plant generations (tests/test_lateral_sign_contract.py):**
kinematic 10-11 (legacy interface: gain 0.8, v² wheelbase law — the calibration pins), kinematic 11-08 (gain 1.0, L_eff 3.6 constant — the production default),
and DYNAMIC 11-13 (`DynamicBicyclePlant`: a neutral 2-DOF bicycle with sideslip, l_r 1.714 / C_r 35.1 k / C_f 31.9 kN/rad / Iz_eff 4000 — `tools/sideslip_plant_fit.py`;
`plant="dynamic"`), the only one that can show journal #74's course instability and the lane-change transient-slip overhead (at ≈ half Unity's magnitude). The steady part follows a κ
step at once, only the deviation keeps the 3 s filter (the fast part — the yaw lead — unchanged: corr(fast, ė) mixed +0.61 → +0.62, hill
+0.88 → +0.86). Replay: hairpin exit 2.84° → 0.44°, s_loop 0.45/0.80 → 0.03/0.11°, promoted arcs within 0.06°. Re-seeding the filter on the
step reads 2.43° (the slip has not moved yet on that frame). Recorded `control/mpc_heading_state_rad` / `_slip_steady_rad` / `_slip_lp_rad`;
`lmpc_plant_gain.arc_exit_state_errors` + lint `lmpc_heading_source` (WARN > 1° in the 3 s after an LMPC-driven exit).
Unity 11-12 (13 runs, both regimes): the promoted arcs held (hill −0.013…−0.016, mixed +0.003, sweeping −0.003, highway 0.000; Control 100, no
GROWING), the recorded exit state on hairpin 0.40° (legacy control 2.90°), s_loop exits 0.02 / 0.12°.

**The curvature β_ss is scheduled on is the REFERENCE curvature (2026-11-13, T-LMPC-SLIP-MODEL-ON-REFERENCE-CURVATURE; `trajectory.mpc.mpc_heading_slip_curvature_source: reference`, `road_gt` = kill-switch, bit-exact when no planner path is active):** κ_GT is the ROAD's curvature; a lane change is an S of ±0.005 on a straight road, so under `road_gt` nothing was subtracted during the 11-12 gate's changes while the body slipped 1.0° ∝ κ_path (1.35 × the fit at 14.5 m/s — the fit's arcs were ≤ 12 m/s, T-LMPC-SLIP-MODEL-REFIT-HIGH-SPEED) and the QP parked the car −(K_ψ/K_e)·β = 0.19–0.35 m off the path on each half-arc (e/κ 41–54 m per 1/m, corr 0.9). `reference` adds the lane-change path's κ (`_lane_change_path_curvature`, the same helper the writers' feedforward reads) to κ_GT inside `_lmpc_heading_error_rad` — one helper, both writers; recorded as `control/mpc_heading_slip_kappa_ref`. The harness reproduces the mechanism (`tests/lane_change_harness.py body_slip`: 0.33 m under road_gt, 0.15–0.20 under reference) because the heading state there is formed by the orchestrator's own helper. Rule: every κ-scheduled term (FF, slip, preview) reads the curvature the car is DRIVING — the one reference, road + planner path (`feedback_time_multiplexed_writers_one_reference`, instance 4). **PROMOTED 2026-11-13 06:40 after the Unity re-gate (7 runs, no rebuild):** on the lane change the model subtracted 0.70° following the path on every run, peak error 0.26–0.35 → 0.16–0.23 m, e/κ 41–54 → 19–24 m per 1/m, lateral accel p95 asleep 1.64–1.68 → 1.26 / 1.49 / 1.53 and awake 1.46 → 1.33 / 1.39, SignalIntegrity 100 everywhere; highway_65 bit-exact (slip κ ≡ GT κ). The lane change itself stays OFF (one asleep run 1.53 vs the 1.5 gate): the body slip is 1.22–1.29 × the bicycle fit at 14.5 m/s (`lmpc_heading_slip_model.py replay --source reference`, T-LMPC-SLIP-MODEL-REFIT-HIGH-SPEED).

## Longitudinal actuator contract — Unity brake is a deceleration request (2026-11-04, T-ACC-BRAKE-ACTUATOR-SATURATION)

**Contract.** `brakeInput ∈ [0, 1]` from the longitudinal controller is a deceleration request: Unity applies
`brakeInput · brakeDecelMax` (5.0 m/s², the measured tyre friction limit) against the velocity with
`ForceMode.Acceleration` — the same mass-independent convention `motorForce` already used for throttle — clamped so one
fixed step cannot reverse the car. Gravity acts separately, so on a grade `a = −5·b − g·sin θ`: exactly the harness plant
(`tests/acc_closedloop_harness.py::PointMassPlant`, k_brake 4.5 ≈ the identified 4.5–4.8). Wheel brake torque is used only
to hold the car at standstill (`brakeHoldSpeed` 0.3 m/s, incl. the startup parking brake). `staleCommandBrake` is 1.0 (it
was 0.3, which delivered −5 through the lock below; the stale-command safety stop is unchanged in effect).
Fields: `CarController.cs` `brakeAsDecelRequest` (kill-switch; `false` = legacy wheel-torque path, bit-exact),
`brakeDecelMax`, `brakeHoldSpeed`. The arm is visible in every recording: `vehicle/brake_accel_applied_mps2` (≤ 0, what
the request applied this FixedUpdate; all-zero on a legacy player). Four hops like any Unity field: C# `VehicleState`
struct → `bridge/server.py` model (`brakeAccelAppliedMps2`, Optional) → orchestrator state dict → recorder (6 locations).

**What it replaced (three mechanisms on one input).** (1) `WheelCollider.brakeTorque = brakeInput · 3000 Nm` per wheel —
measured across 23 recordings (2026-10-10 .. 11-03): below ~9 m/s ANY input above 0.005 reached −3.8 m/s² one frame after
onset and −4.6 by frame 3, the same as brake 1.0; coast decel was +0.1 (no drag), so the whole range was a step. Above
9 m/s the response was graded (brake 0.02 → −0.6). (2) `rb.linearDamping = 5·min(b, 0.2)` — only in the `!wheelPathReady`
fallback, inert in production, left as is. (3) the "braking backstop" (brake > 0.3 → direct velocity reduction at b·5 m/s²)
— now gated behind `!brakeAsDecelRequest`; under the request it would double the deceleration.

**Why it mattered.** `LongitudinalController` emits `brake = |a| / max_decel` (2.4) and an overspeed floor of 0.03; the
harness plant assumed 4.5 m/s² per unit; so the smallest requests landed 20–80× too hard. Close following of a slow lead
limit-cycled (highway_h6_close_gap 3.3 ↔ 6.3 m/s every 3 s, jerk P95 7.2 m/s³; hill_g1 the same shape) and s_loop's
curve-entry braking at 6 m/s got a free −3.5 from a 0.01 request. The harness followed h6 at jerk 0.19 on its proportional
plant — a false negative until `MeasuredBrakeMapPlant` (legacy table) reproduced the cycle offline (2.5 s period, brake
p95 0.05, 0.4 dips/s). Scorer / PhilViz: hotspot attribution `plant_actuator_nonlinearity`, issue type of the same name,
triage `brake_actuator_saturation`, layer-health flag `brake_step_response`, lint `brake_gain_by_speed` (WARN on a step
response), `tools/analyze/brake_actuator_map.py` (`--all-tracks`) and `acc_pipeline_analysis.py` card 6 — all on
`tools/actuator_map.py` (one predicate: 5-frame window of small requests, throttle off, slope ≤ −2 m/s²; single-frame
speed differences on the loop clock are ±2.5 m/s² noisy).

**A/B 2026-11-04 (player rebuilt, arm asserted from the new field on every recording).** h6 ×3: brake ≤ 0.05 at 1–9 m/s
delivers p50 −0.10 … −0.13 (applied −0.14 / measured −0.14), speed 5.00 ± 0.06, **0 dips** (was ~50), ACC jerk P95 2.1–2.3
(was 7.2), LongitudinalComfort 100 (was 93.9), TTC ≥ 13 s, detection 100 %, 0 collisions. Regression set (g1, s_loop, h3,
a2, g2, h5, hill, mixed, hairpin, highway_65, sweeping): see `docs/agent/tasks.md` T-ACC-BRAKE-ACTUATOR-SATURATION.
Follow-ups: T-LONG-BRAKE-GAIN-CONTRACT (the controller's `max_decel` 2.4 vs the plant's 5.0 — a ×2.1 linear over-delivery,
to be A/B'd on its own), T-ACC-HARNESS-REAL-DT (re-identify both anchors at the real frame period now that the brake is
linear), the hairpin low-speed exception (−0.8 at brake 0.02, 4 m/s, on the legacy player — unexplained).

## Longitudinal actuator contract, throttle side — no soft governor near the posted limit (2026-11-08, T-UNITY-SPEED-PREVENTION-BAND)

**Defect.** `CarController.cs` carried a second, hidden speed controller: above `speedPreventionThreshold` 0.90 of the posted
`speedLimit` the throttle input was multiplied by `speedPreventionThrottleFactor` 0.15, above `speedPreventionCutoff` 0.98 it
was cut to 0, and a hard velocity clamp after the physics step capped the car at the limit. Written for a stack that never
bound the posted limit, it became the binding element the moment the stack did (c84d355): on hairpin_15's 15 mph straights
the car limit-cycled between 0.95 and 1.00 of the limit on throttle ≈ 0 (median 0.972–0.977) while the outer speed loop
asked +0.13 m/s² and its integral wound to the clip; on hill it attenuated 12 % of frames (30 mph straights at 12.2 m/s).
The harness plant never modelled the band, so every harness prediction near a posted limit was off by it.

**Contract (player rebuilt 2026-11-08).** The wheels get the commanded throttle (the per-second slew is the only difference)
up to the hard velocity clamp, which is the one plant-side limit and is recorded when it fires. `speedPreventionBandEnabled`
(false) restores the legacy band bit-exact. Harness: `PointMassPlant(speed_clamp_mps=, prevention_band=)` reproduces both
plants (legacy 0.978 vs clamp-only 0.999 at the hairpin limit; `TestSpeedClampPlant`).

**Audit signals (per frame, from Unity):** `vehicle/throttle_effective` (what the wheels got — absent on a pre-rebuild
player, the arm key), `vehicle/speed_clamp_active`, `vehicle/speed_clamp_cut_mps`. `tools/actuator_map.throttle_band_response`
/ `clamp_events`; lint `throttle_band` (WARN on a legacy band — delivery < 0.5 of the command above 0.90 of the limit — or on
the clamp firing on > 1 % of moving frames; SKIP on a pre-rebuild player); analyze §28b "Plant near limit"; issue
`throttle_attenuated_near_limit` → triage `unity_speed_prevention_band` (comfort); layer flags `throttle_attenuated_near_limit`,
`speed_clamp_active`. `speed_hold_authority` judges posted-limit-owned frames on the new plant and reports them as v/limit on a
legacy one. Rule: a plant-side nonlinearity is found by recording what the actuator DID beside what the controller ASKED —
the brake (11-04) and the throttle (11-08) were both invisible until that pair existed. The clamp firing anywhere but a
posted-limit step the odometer has not reached yet is a chain defect (T-ODOMETER-STATION-OFFSET).

## Longitudinal actuator contract, tyre — WheelCollider sub-steps end the 5–9 m/s limit cycle (2026-11-08, T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS)

**Defect.** In GT-synced capture `CameraCapture` forces the physics step to 1/30 s (not the project's 0.02). A WheelCollider
stepped once per 33 ms against a 20 kg wheel and a stiff, falling forward-friction curve (extremum 1.0 at slip 0.4 →
asymptote 0.5 at 0.8) over-corrects every step in the 5–9 m/s band: `vehicle/wheel_forward_slip` sits at ±0.45 with its sign
flipping on ~45–50 % of consecutive frames, wheel speed is bimodal at ±3–6 m/s about the body, contact force / height / pitch
are flat — the wheels spin up and lock down against a body that barely moves. The body's acceleration reads ±2 m/s² (std
2.0–2.3) on every s_loop / hairpin recording since at least 11-03, under every brake / inner / outer arm and on coasting frames;
at 4 m/s and 12 m/s the same tyre is clean (0.3 / 0.07). The inner accel loop, honest, braked and throttled on 30–36 % of
frames fighting it; the outer loop's ±0.1 m/s² could not win. s_loop's SpeedCompliance ceiling and hairpin's 0.975-of-limit
hold after the band removal were this one defect; three controller-side investigations (T-LONG-INNER-LOOP-ARC-NOISE, the
hairpin hold shortfall, T-UNITY-SPEED-PREVENTION-BAND's non-result) circled it.

**Contract (player rebuilt 2026-11-08 evening).** `CarController.wheelSubstepsBelowThreshold` 8 / `wheelSubstepsAboveThreshold`
4 / `wheelSubstepSpeedThreshold` 10 m/s → `WheelCollider.ConfigureVehicleSubsteps` at wheel creation; the tyre integrates
sub-stepped inside each physics step; friction curve, masses and forces unchanged. 0 = legacy single step (kill-switch).
Arm per frame: `vehicle/tyre_substeps` (absent / 0 on a legacy player). Audit: `tools/actuator_map.wheel_slip_by_speed`
(|slip| median per 1 m/s bin on steady pedals, sign-flip fraction; `limit_cycle` above 0.10), lint `wheel_slip_band` (WARN
names the plant; `speed_hold_authority` appends a tyre note when it fires), analyze §28b "Tyre", `brake_actuator_map.py`
(the plant-map tool now prints the slip table), issue `tyre_limit_cycle` → triage `wheelcollider_substep_instability`
(comfort), layer flag `tyre_limit_cycle`. Rule: before any longitudinal verdict in the 5–9 m/s band (s_loop R40, hairpin
straights, hill R100, mixed's 18 mph arcs) read the slip table; a hold / comfort / SpeedCompliance number on a legacy-tyre
recording in that band is the plant's. The harness `PointMassPlant` has no tyre and cannot show this.

## Longitudinal inner loop — one acceleration estimate; measured-jerk cap retired (2026-11-04, T-ACC-G2-APPROACH-AUTHORITY-UNMASKED)

The longitudinal path is two-layer: an upper law (the velocity profile on lateral tracks, IDM when a lead is followed — routed as
`reference_accel` by orchestrator.py ~L8740) emits a desired acceleration, and `LongitudinalController.compute_control`'s
**accel-tracking PID** (`accel_pid_kp/ki/kd` 0.5/0.02/0.02, `accel_tracking_enabled`) corrects the request by
`kp·(reference_accel − measured_accel)` before the grade feed-forward, the ±(max_decel + |g sin θ|) clamp, the 0.86 target EMA and
the command-side jerk limiter (`max_jerk_min/max`, per second). `brake = |a| / effective_max_decel` is the inverse actuator model.

**Measurement contract.** `measured_accel_for_pid` is a difference quotient of ONE filter's consecutive values — the
`speed_smoothing_alpha` (0.3) EMA of speed, lag 0.43 frame (`accel_tracking_measured_accel_source: same_filter`). From 25a8226
(2026-02-10) to 2026-11-04 it was `(this frame's 0.3-EMA speed − LAST frame's 0.8-EMA jerk-filter speed) / dt`: two differently
lagged copies of the same signal, equal to a·(lag_slow + 1 − lag_fast) ≈ **4.6·a** at any frame rate (measured 3.98 on the G2
approach, 2.96 in free flow). With kp 0.5 the loop pushed back +1.9 m/s² against its own braking (IDM −5.1, PID saw −8.8), delivered
≈ 45 % of any reference, and — with the +0.88 grade FF — went POSITIVE while the lead was still braking (throttle toward a
decelerating lead). The defect ran on every track from 2026-10-09, when T-ACC-OVERLAY-STACK removed the ACC overlays'
`accel_tracking_enabled: false`; the wheel lock (T-ACC-BRAKE-ACTUATOR-SATURATION) hid it on G2 until the brake became
proportional (Unity TTC 2.10 → 1.56). The harness production-config strict xfail of 2026-09-22 had said so all along; its reason
blamed the plant (T-ACC-HARNESS-ACCEL-TRACKING-PLANT) — the plant was innocent. `cross_filter_legacy` keeps the old formula bit-exact
as the kill-switch. The value the loop compared against is recorded every frame as
`control/longitudinal_accel_tracking_measured_mps2`; `invariant_lint.check_accel_tracking_measurement` WARNs when its p50 ratio to the
unity_time-derived acceleration leaves 0.5–1.6 over |a| > 1 m/s² (stops read 0.96–1.08, steady following 0.75–0.80; legacy ≈ 4.6).

**Measured-jerk cap retired (`measured_jerk_cap_enabled: false`).** The post-hoc scaling of brake/throttle by `max_jerk / |measured
jerk|` (max_jerk 0.7) read a second difference of speed on the loop clock — |jerk| p50 9 m/s³, p95 50+ — and fired on 42–45 % of
frames; the overspeed floor (`overspeed_brake_max` 0.18 → `accel_cmd_raw` −0.432, the −0.43 of the 2026-04 probe) caught the slashed
brake and the 0.05/frame brake rate limit averaged a 0.96 ↔ 0.18 chattering command down to 0.2–0.4. Only visible at Unity's real
50 ms frame (the harness's 77 ms base has 2.4× less jerk noise): with the inner loop fixed alone Unity G2 gave 1.57 / 2.03 / 2.29;
with the cap retired 2.29 / 2.30 / 2.28. Comfort authority is the command-side limiter; `true` restores the cap and the jerk cooldown
it armed (both legacy mechanisms stay pinned by `TestFlatGroundJerkCooldownPin` with `LEGACY_LON`).

**Why TTC moved the way it did.** A stop ending at gap s0 under deceleration a has TTC_min = √(2·s0/a): LATE, HARD braking lowers
TTC; EARLY, gentle braking raises it. Delivering IDM's early demand (−0.6 … −2 while the lead brakes) is what restored the margin —
peak deceleration went DOWN (3.1 → 2.6 m/s² in the harness) while TTC went up. Raising `max_decel` (3.5 / 5.0) gives TTC 1.5 and
e-stops. **Detection:** `acc_pipeline_analysis.py` card 7 (delivered/IDM while IDM ≤ −1 m/s² — legacy 0.51, fixed 0.85–0.89;
UNDER_DELIVERED is the first thing to read on any TTC verdict), the lint check above, issue types `inner_loop_measurement_mismatch` /
`throttle_into_decelerating_lead`, triage pattern `accel_tracking_measurement_mismatch`, layer flag `throttle_into_lead`; the harness
runs these scenarios with `UNITY_NOISE` at `dt=0.05` (`TestMeasuredJerkCap`). Follow-ups: T-LONG-GRADE-FF-RECAL (1.8 vs physical
1.0 under the deceleration-request plant), the measured-ACCEL cap (not load-bearing, still noise-driven), T-ACC-EQ-BIAS re-measure.

## Longitudinal outer speed loop — the cascade's missing layer (2026-11-07, T-LONG-ARC-SPEED-SHORTFALL)

Until 2026-11-07 the longitudinal cascade had an inner loop and no outer loop. `trajectory/speed_planner.py::SpeedPlanner.step`
integrates its OWN virtual speed (`_last_speed = planned_speed`) and resyncs to the car only when they differ by
`sync_speed_threshold` (50 m/s in production; `sync_under_target` false; its `speed_error_gain` 0.0): once the virtual speed
reaches `desired_speed` it hands the controller `planned_accel = 0` wherever the car is. The controller's speed-error path was
`speed_error_gain_under 0.12` (`_over 0.08`) × `accel_tracking_error_scale 0.35` = **0.042 m/s² per m/s**, summed into a
command that passes `continuous_accel_deadband 0.05` — no authority until the error exceeds 1.2 m/s, no integral action.
The accel-tracking PID (correct since 559f68f) then held `a = 0`: the car parked where the entry braking ended. Measured
on the 11-07 recordings (`analyze_drive_overall.py` §28b "Speed hold"): s_loop R40 arcs **−0.08 m/s** under the 5.60 profile
(= 0.70 × the 8.0 limit — the SpeedCompliance threshold, hence the 66 → 60 "give-back" when the inner loop started tracking
the profile), hairpin R13 −0.15, hill +0.18, highway free-flow −0.25 under the 12.0 target; 40–87 % of the off-target frames
had the command inside the deadband. The same loop was the ACC equilibrium bias (T-ACC-EQ-BIAS: with IDM's positive accel
not routed the controller receives the ACC target SPEED and never reached it) and the "production law tops out at 7.9 m/s
against drag" strict xfail that had blamed the harness plant.

**Law (`LongitudinalController.compute_control`, `speed_loop_mode: closed_pi`):** on planner-owned frames
(`reference_accel_is_idm` false — the orchestrator passes `_route_idm_to_ctrl`) `a_speed = e_v / speed_loop_tau_s +
speed_loop_ki · ∫e_v`, clamped to ±`speed_loop_max_mps2`, integral clamped to ±`speed_loop_integral_limit_mps2`, held at
|e_v| > 1.0 (the planner's jerk-limited ramp owns large errors), held while the command sits on the accel/decel clamp
(anti-windup), reset at standstill and on IDM ownership. `reference_accel_eff = planned_accel + a_speed` is BOTH the base
of `desired_accel` and the reference the accel-tracking PID compares against — the outer loop sets the inner loop's
reference (a cascade), so the inner loop delivers the correction instead of cancelling the acceleration it causes (the
first implementation added `a_speed` in parallel and the inner PID fought it: harness steady error −0.06…−0.09 vs
−0.02…−0.04 in cascade). The deadband stays as a command-side comfort constant; the legacy bias keys are untouched
behind the kill-switch and are retired by T-LONG-SPEED-PROXY-RETIRE. Harness (`tests/acc_closedloop_harness.py::
run_profile_hold`, constant drag 0.05–0.3 m/s², Unity-like speed noise): legacy −0.16…−0.19 m/s from either side,
closed_pi −0.02…−0.04, settled within 5 s, speed std 0.017; G2 / H5 TTC and H6 following unchanged (IDM-owned frames
bypass it). Telemetry: `control/longitudinal_speed_loop_accel_mps2` (NaN in legacy mode / on IDM frames) and
`control/reference_accel_mps2` now carries the planner accel the controller received (was NaN outside ACC).
Contract: `invariant_lint.check_speed_hold_authority` (WARN), `tools/longitudinal_delivery.speed_hold_authority`.
The planner stays a reference shaper: feedback lives in the controller; do not re-enable the planner's dormant
`speed_error_gain` or lower `sync_speed_threshold` to "help" (two closing loops on one error = the proxy stack again).

## LaneCompliance — the yardstick for lane change, built before the behaviour (2026-11-08, T-CAP-MULTILANE-HIGHWAY Phase 0)

The eighth scoring layer exists before any lane-change code. Its reference is one integer per frame, `control/target_lane_index`,
which the behaviour layer (Phase 3, MOBIL on the production IDM) will write; the trajectory layer (Phase 4) will move the reference
lane centre to `lane_model.center_offset(target_lane_index)` along a time-parameterised profile; the controllers never learn about
lanes. Until the field exists the layer is ABSENT (seven-layer weights unchanged — every recording to date scores identically, pinned
by `tests/test_lane_compliance.py::TestGoldens`) and `tools/lane_compliance.py` reports what it would score with target = the
configured ego lane (analyze §29, `summary["lane_compliance"]`). Geometry at the car from the GT lane index / centre-offset fields
that already exist; lint `lane_index_contract` (FAIL-class) pins their agreement (equal indices → equal offsets; different → one lane
width apart; target in range). Diagnostics: issues `unintended_lane_crossing` / `lane_change_failed`, triage `lane_compliance_breach`
(safety), layer flag `outside_target_lane`. Definitions in metrics.md §7b. What Phase 1 must record for the layer to be complete:
`ground_truth/lane_count`, `lane_width_m`, every actor's lane index (the gap term), and an IMU-grade lateral signal (the jerk term).

## Posted speed limit — a per-station ceiling in the profile (2026-11-08, T-LONG-POSTED-LIMIT-NOT-IN-TARGET)

**Defect.** The track YAML posts a speed limit per segment (`speed_limit_mph`; hairpin_15: 15 mph straights, 12 mph R20,
8 mph R15). Unity reports it at the car (`vehicle/speed_limit`, with previews) and clamps the car to it (`CarController`:
throttle ×0.15 above 90 % of the limit, cut above 98 %, hard velocity clamp after the physics step). The stack RECORDED it
and never used it: `_pf_run_speed_governor` passed `original_target_speed` as the governor's `track_speed_limit`, the
profile's only ceiling was `v_max_mps = original_target_speed`, the curves loader dropped `speed_limit_mph`, and
`_apply_speed_limits` / the `speed_limit_preview_*` chain had no caller since the 10-18 consolidation. The owner label
`target_limit` means "config target". On hairpin's straights the stack therefore commanded 12.0 m/s, the outer speed loop
saturated at +0.6 m/s², throttle sat on `straight_throttle_cap` 0.45 and Unity held the car at 6.63 — since the track
existed (11-05: same speed on throttle 0.30). The SpeedCompliance scorer uses min(limit, target) and read 100, so nothing
flagged it until the §28b hold line printed a −5.37 m/s p10 on the first independent closed_pi sample.

**Fix.** `posted_limits_from_track_config(cfg)` (trajectory/velocity_profiler.py) walks the segments exactly like the
curves loader into `[{start_m, end_m, v_limit_mps}]`; `build_profile(..., limits=)` applies v_lim(s) as a Pass 1 ceiling
(`v = min(v_curv, v_lim(s))`) when `trajectory.velocity_profiler.posted_limit_ceiling` is true (dataclass default False =
legacy, bit-exact), and the existing backward/forward passes shape the approach to a lower posted segment at
`a_lon_brake_mps2` — the job the retired preview chain approximated with a decel constant and hold frames. Arcs are
untouched wherever the curvature speed is below the posted limit (every arc on every track today). Per frame the orchestrator
records `control/profile_posted_limit_mps` (`lookup_limit`, a step), labels the owner `posted_limit` when the profile's value
IS the posted ceiling, and keeps Unity's at-car limit as a labelled runtime BACKSTOP (`posted_limit_backstop`, expected on
0 % of frames; lint `posted_limit_in_target` WARNs when it binds = the YAML and Unity disagree on a segment).

**Exposure.** Only hairpin_15 (39 % of frames) and s_loop's 25 mph straights (~2 %) post below the 12 m/s target; hill,
highway, mixed, sweeping and every ACC scenario are bit-identical (`TestPostedLimitCeiling` pins the four unchanged tracks).

**Diagnostics.** `tools/longitudinal_delivery.posted_limit_unbound`; lint `posted_limit_in_target` (WARN; SKIP on legacy
snapshots); analyze §28b "Posted limit"; issue `posted_limit_unbound` → triage `posted_limit_not_in_owner_chain` (control);
layer flag `posted_limit_unbound`. `speed_hold_authority` measures against min(target, posted limit) everywhere — the scorer's
quantity. Rule: a car that reaches the posted limit on Unity's clamp is a chain defect, never a throttle-cap or outer-loop
tuning item. Retired proxies of the same quantity, listed for T-LONG-SPEED-PROXY-RETIRE: `speed_limit_preview_*` (8 keys),
`speed_limit_slew_rate*` (3), `min_speed_limit_ratio`, `min_speed_floor`, `_apply_speed_limits`.

## Speed owner (2026-10-18, T-SPEED-OWNER-CONSOLIDATION P2)

One quantity — the curve speed from a lateral-acceleration budget — was approximated by six budgets and a chain of
limiters (comfort governor 0.20 g, curve-cap peak 0.26 g, dynamic-curve comfort 0.18/0.25 g, profiler key 0.05 g
overridden, regime 1.5 m/s², a flat 7 m/s curve-intent guardrail, the −0.2 m/s `speed_planner.speed_limit_bias`,
`speed_limit_preview_*`). The recorded `speed_governor_active_limiter` showed who actually bound on the 10-17 production
runs: planner (profile − 0.2 bias) 86–100 % of moving frames, governor preview 5–11 % at curve entries, profile 1–3 %,
comfort / curve_cap 0 %.

`trajectory.speed_owner_mode: legacy_chain | unified_profile` (dataclass default legacy_chain = kill-switch; **production `unified_profile` since 2026-10-18**). In
`unified_profile` `SpeedGovernor.compute_target_speed` short-circuits comfort, preview, horizon and curve cap, the
orchestrator skips the curve-intent guardrail, and the planner bias is 0; the velocity profile
(`trajectory/velocity_profiler.py`, 3-pass v(s) from the track geometry, ONE budget `trajectory.lateral_accel_budget_g`),
the posted limit (in the profile since 2026-11-08 — see "Posted speed limit" below; before that this sentence was wrong: the
governor's `track_speed_limit` argument carried the config target and nothing bound the posted limit), the planner's
jerk-limited ramp, ACC (`rebuild_with_constraint`) and the feasibility backstop are the only owners. Recorded per frame: `control/speed_owner_binding` ∈ {profile, target_limit, planner, acc, feasibility_backstop,
guardrail, comfort, preview, horizon, curve_cap}; the runtime snapshot carries `trajectory.lateral_accel_budget_g` and
`speed_owner_mode`. Diagnostics: issue `non_owner_limiter_binding`, triage pattern of the same name, layer-health flag
(all three read the mode from the recording's snapshot, legacy recordings are never flagged);
`analyze_drive_overall.py` §28b "SPEED OWNER" (binding %, profile − final, κ·v² P95). Tests:
`tests/test_speed_governor.py::TestUnifiedProfileOwnerMode`, `tests/test_speed_owner_diagnostics.py`.

**Measured (journal #67/#68).** Phase 1, unified at 0.08 g, 18 runs: every track within ±0.4 overall of the legacy
references, Safety 100, OOL 0; hill Control 94 → 100 (the legacy preview braked mid-curve and tripped the
oscillation-growth metric); hairpin Traj 95.0 → 93.6 and mixed Control 98.2 → 96.1 are the retired −0.2 bias. The April
"replacing preview/curve_cap costs 97 → 79" result did not recur — the 10-15..17 Stanley / curvature-sign fixes removed
the lateral loop's dependence on those limiters' side effects. Staircase step 0.12 g (18 runs): s_loop 94.6 → 97.9
(SpeedCompliance 48 → 96, Traj 96.8 → 94.8), hill 97.8 → 98.2 (SC 88 → 100, Control 94.2 → 92.6), hairpin 98.0 → 97.3
(Traj 92.2, arc speed unchanged), mixed / highway / sweeping unchanged; κ·v² P95 ≤ 1.4 m/s² everywhere (gate 3.0).
**Step gate failed on hill Control (−1.6 vs −1.0 allowed) → staircase stopped at 0.12; 0.16 / 0.20 not run.** The
binders are controller ceilings, not speed-chain items: (1) LMPC on hill's R100 arcs at 10.7 m/s — at-car RMS 0.05 →
0.07–0.10 m, max 0.19, 0.5–1.4 Hz, growing through the arc (the lightly damped mode of T-LATERAL-LMPC-SPEED-MARGIN, closed
for mixed R200 but binding on hill); (2) Stanley at-car error on R40 grows 0.075 → 0.123 m from 5.4 to 6.7 m/s; (3) the
longitudinal PI (kp 0.25, ki 0.02) holds 0.2–0.7 m/s under the profile on arcs (T-LONG-ARC-SPEED-SHORTFALL — hairpin
cannot use any budget increase). `unified_profile` at 0.08 g was PROMOTED 2026-10-18; a budget step is a user decision after the binders; the staircase
resumes with `BUDGET=0.12 staircase.sh` once a binder is fixed.

**Step 0.10 g PROMOTED 2026-11-11 00:20 (T-SPEED-BUDGET-STAIRCASE-RESUME).** After the LMPC re-base (26149b6, 8929d41) and the 11-07 outer loop, a
2-run hill probe (asleep + awake) at 0.10 g showed decaying arc envelopes at 9.9 m/s (Control 100, SpeedCompliance 100) and the 7-run step held every
gate: hill 99.61–99.69 ×5 (ALL layers ≥ 95), s_loop 95.3 → 97.6/97.7 (SpeedCompliance 55.9 → 86.6, Trajectory 96.1–96.3; R40 rms 0.063 → 0.078 at
6.30 m/s), hairpin 97.57 (Traj 93.2), mixed unchanged. `config/exp_ab_budget_0_08.yaml` = kill-switch. The sign-contract harness put today's loop's
margin cliff at 9.3 m/s on κ 0.010 (and the legacy loop's above 12, though Unity grew at 10.7 on 10-18): the harness ranks loops, it does not
measure margin — a budget step is certified in Unity, both regimes. **0.12 g is gated by T-STANLEY-ERROR-VS-SPEED** (Stanley R40/R13 error ∝ v²:
s_loop Trajectory predicted 94.5 at 6.86 m/s) **and T-LMPC-SPEED-MARGIN-DESIGN** (a hill probe at 10.85 before any step; speed-scheduled weights if it
grows). 4 of 6 tracks pass the all-layers rule (highway, sweeping, mixed, hill).

**Rules.** The arm of a budget A/B is asserted from the recording: snapshot keys AND recorded profile speed on the arcs
(= ref_0.08 · √(b/0.08); the profiler's R is the track's nominal radius — hairpin_15 → 3.43 m/s, while GT lane-centre
curvature reads R13). A run that drives under the profile on an arc is a longitudinal-controller question
(`longitudinal_accel_cmd_raw` vs error), never a speed-chain one. Never add another budget or limiter: a new constraint
goes into the profile's inputs (a_lat budget, a_lon_accel / a_lon_brake) or into ACC's constraint rebuild.

