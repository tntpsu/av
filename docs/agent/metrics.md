# Metrics — What We Measure, Why, and What's Missing

**Last updated:** 2026-12-05 01:03 — §3d: delivered-lane and absolute-accuracy scoring validated; final lint/gate parity. Previous: 2026-12-01 18:50 — lane-change pose rates on the physics step.
**Companion docs:** `docs/agent/performance.md` (cadence/latency), `docs/ODD.md` (operating envelope)

This is the reasoning layer behind `tools/scoring_registry.py`. The registry
holds the numbers; this holds *why those numbers*, and where they mislead.

---

## 1. The scoring model in one table

Overall score = weighted sum of six layers, then limited by a **continuous** critical-layer cap (Safety/Trajectory: 100 at ≥ 80, linear to 59 at 60, to 0 at 0 — `OVERALL_CRITICAL_CAP_MODE`, 2026-10-10; the legacy step cap 79/59 made s_loop flip 79 ↔ 94 on a 0.8-pt move).

| Layer | Weight | Answers | Main deductions |
|---|---|---|---|
| Safety | 27.1% | Did we avoid harm? | Out-of-lane events, emergency stops, collisions |
| Trajectory | 25.4% | Did we follow the path? | Lateral Error RMSE (curv-adj), Lateral P95 |
| Control | 13.5% | Was actuation clean? | Steering jerk, oscillation growth (demeaned at-car envelope on a stationary operating point, 2026-11-09 — see §3b) |
| Perception | 11.9% | Did we see correctly? | Lane detection, stale data, instability (variance of the perception − GT lane-line residual, 2026-11-17 — see §3c), jitter |
| LongitudinalComfort | 6.8% | Was speed control smooth? | Accel P95, jerk P95 |
| SignalIntegrity | 7.4% | Were signals trustworthy? | Heading suppression, reference jitter |
| SpeedCompliance | 8.0% | Did we use the road we were given? | median v/allowed < 0.85, time under 0.70 (2026-10-11; absent on ACC runs → six-layer weights) |
| LaneCompliance | 8.0% | Were we in the lane we were supposed to be in, and did we change lanes well? | time in target lane < 0.95, failed / aborted changes, lateral accel p95 > 1.5 m/s² during a change, unintended crossings (2026-11-08, T-CAP-MULTILANE-HIGHWAY Phase 0; ABSENT until `control/target_lane_index` is recorded → seven-layer weights; report-only line in analyze §29) |

**SignalIntegrity rate-limiter source (2026-11-13, T-METRIC-SI-RATE-LIMIT-BYPASSED-PIPELINE):** the "Rate Limit Saturation Rate (curves)" deduction reads the limiter of the writer that OWNED the command on each frame (`scoring_registry.SIGNAL_INTEGRITY_RATE_LIMIT_SOURCE = "active_writer"`): the trajectory layer's `diag_ref_x_rate_limit_active` on Pure Pursuit frames, the LMPC's `control/mpc_rate_limiter_active` on bypassed LMPC frames, 0 on Stanley frames. The legacy source (`trajectory_ref_x`, kill-switch) read the PERCEPTION reference point's limiter everywhere — saturated by the CV detector on highway_3lane's middle lane (47 % of a run), it deducted −20 on every 11-12 lane-change run while no LMPC command passed through it. Goldens identity (0.0 % either way). The legacy rate is kept in the deduction entry (`legacy_ref_x_rate_pct`) and lint `signal_integrity_rate_limit_source` WARNs when it saturates on bypassed frames (the perception symptom stays visible).

**Pass bar: every layer ≥ 95.** The 60/80 thresholds in
`test_scoring_regression.py` are drift-detection floors, not the pass bar — see
`CLAUDE.md`.

---

## 2. Gate thresholds and their basis

| Gate | Value | Basis | Confidence |
|---|---|---|---|
| Accel P95 | ≤ 3.0 m/s² | Comfort convention | Reasonable |
| Jerk P95 | ≤ 6.0 m/s³ | Comfort convention | Reasonable |
| ACC following jerk P95 (filtered) | ≤ 6.0 m/s³ on a UNIFORM time grid | Same comfort convention; the metric resamples each ACC-active run onto its median dt before differentiating (`ACC_JERK_GRID`, 2026-11-03) | The recorded-grid version was ~80 % cadence jitter (12–17 vs 1.4–3.9 m/s³); its 15.0 gate was provisional |
| Lateral RMSE (adj) | ≤ 0.40 m | Lane-keeping requirement | Reasonable |
| Centered frames | ≥ 70% | Project convention | Arbitrary |
| Steering jerk | ≤ 20 (norm/s²) | Actuator limit | Empirical |
| Emergency stops | 0 | Safety | Correct |
| ACC TTC min | ≥ 2.0 s | Safety convention | Reasonable |
| ACC collisions | 0 | Safety | Correct |
| ACC detection | ≥ 95% | Sensor requirement | Reasonable |
| ACC gap RMSE | ≤ 35 m | IDM equilibrium physics | Derived — good |
| Layer pass | ≥ 95 | User policy | Deliberate |

---

## 3. Known metric defects — history

Every one of these produced a confident, wrong number. Recorded so the class of
error is recognisable, not just the instances.

| Metric | Defect | Effect | Status |
|---|---|---|---|
| `_sign_flips_per_min` | Hardcoded `fps=30` on a 13 FPS stack | Every rate inflated **2.3×** | Fixed 2026-08-14 |
| `_sign_flips_per_min` | Zero guard `s[s==0]=0` was a **no-op** | `+ → 0 → +` counted 2 spurious flips | Fixed 2026-08-14 |
| `_sign_flips_per_min` | No magnitude dead-band | Counts zero-crossings of a signal idling at −0.01 m/s² | **Open** — see §5 |
| `stream_front_unity_dt_ms` | Subtracts Unity sim clock from a different clock | Reported 9.3 s "staleness"; true frame age 39.5 ms | Open (T-PERF-METRIC-1) |
| `cadence_breakdown` QUEUE_BACKLOG | Fires on `depth ≈ capacity` for a ring buffer designed to sit full | False alarm | Open (T-PERF-METRIC-2) |
| `cadence_breakdown` PACKET_FALLBACK | Flags configured `packet_shadow` mode as a fault | False alarm | Open (T-PERF-METRIC-2) |
| `oscillation_rms_growth_slope_mps` | Read `control/mpc_e_lat` (the LOOKAHEAD quantity) on MPC frames — 97 % of hill's — two months after every other lateral metric moved to the car | hill 192742's last window 0.47 m (at the car 0.03–0.12); −8.3 Control on a run that grew nowhere | Fixed 2026-11-09 (T-METRIC-OSC-GROWTH-END-WINDOW) |
| `oscillation_rms_growth_slope_mps` | One regression across every straight window of the run: the launch ramp, arc-exit transients and a later straight at a different speed all read as "growth" | mixed_radius −2.9 … −7.0 from 18 launch windows vs ONE window 35 s later; hill's deduction set by the end-of-run arc phase | Fixed 2026-11-09 |
| `oscillation_rms_growth_slope_mps` | Straight-only windows (κ < 0.003) — blind to arcs, where the growing oscillations are | sweeping golden: 0.5 Hz, 0.08 → 0.47 m p2p over its κ 0.0033 arc, Control 100; hill 164254 R100 arc 0.08 → 0.19 m, Control 100 | Fixed 2026-11-09 |
| Perception `lane_position_variance` / `lane_width_variance` | Whole-run `np.var` of the perceived lane centre in the VEHICLE frame at the 6 m lookahead — moves by ≈ ½·Ld²·κ with the road and the car's path | A perfect detector took −6.0 on hairpin_15 (GT lines: 0.545 m²); appeared only once the car followed the arcs | Fixed 2026-11-17 (`PERCEPTION_STABILITY_REFERENCE = "gt_residual"`, §3c) |
| `oscillation_rms_growth_slope_mps` (stretch label) | The stretch test is a rank test (ρ ≥ 0.7) with no size condition | `GROWING` on envelopes ending at 2.1–7.4 mm: 3 of the 24 I-79 gate runs, hill_g2, hill_highway; −1.87 Control on a 5 mm stretch (Oct-07 hill_g1 v2) | Fixed 2026-11-21 (`OSCILLATION_GROWTH_AMPLITUDE_FLOOR_M = 0.010`, §3b) |
| `oscillation_rms_growth_slope_mps` | One diverging last window cannot move ρ over a long quiet stretch; the 1-s window grid, anchored at the run start, also leaves up to 1 s of a stretch's tail in no window | The six 18 m/s runs that left the road (2026-11-19) read "stable", deduction 0 | **Open** (T-METRIC-OSC-GROWTH-END-ANCHOR) |

**The recurring pattern: a metric names a physical quantity but computes
something else.** Before trusting any diagnostic, read the function that emits
it (`feedback_read_source_function_before_designing_fix`).

### 3b. Oscillation growth — definition (2026-11-09, T-METRIC-OSC-GROWTH-END-WINDOW)

Instability of the lateral loop = the oscillatory component's amplitude rising while the operating point is
stationary. `drive_summary_core.oscillation_envelope_growth()`:

- **Frames:** the scored (at-car) lateral error on the scored clock — `control/mpc_e_lat` is never read (it is ref_x).
- **Stationary window:** a 2-s window (step 1 s) whose `curvature_map_abs` varies by < 0.001 1/m and whose speed trend
  is < 0.25 m/s² over the window ± 3 s. Constant-radius arcs qualify; clothoids, arc exits and the launch ramp do not
  (the LMPC is scheduled on (κ, v) — different operating points are different loops and are never compared).
- **Envelope:** RMS of the demeaned window — an arc's tracking bias and a slow offset drift are not an amplitude.
- **Stretch:** consecutive stationary windows; scorable at ≥ 5 (≥ 6 s). A stretch is GROWING when its slope is
  positive, Spearman ρ(time, envelope) ≥ 0.7 AND its last window's envelope is ≥ `OSCILLATION_GROWTH_AMPLITUDE_FLOOR_M`
  (0.010 m since 2026-11-21; kill `0.0`). A rank test reads a trend, never its size: without the floor it flagged
  envelopes ending at 2–7 mm on the I-79 corridor, hill_g2 and hill_highway. A burst that recovers (s_loop R40:
  0.08 → 0.75 → 0.18 m, ρ 0.57) is a disturbance response, scored by Trajectory P95, not instability.
- **Not scored yet — a divergence in a stretch's last window.** One window cannot move ρ over a long quiet stretch (the
  six 18 m/s runs of 2026-11-19 read "stable"). `OSCILLATION_GROWTH_END_RATIO_MIN` exists and is `0.0` (off): its rule
  depends on where the 1-s window grid falls relative to the stretch end (T-METRIC-OSC-GROWTH-END-ANCHOR).
- **Scored slope:** pooled fixed-effects fit over the growing stretches; penalty `(slope − 0.001) × 5000`, cap 15.
  Zero-crossing rate is the per-window mean on the same frames. `oscillation_growth_measurable` is False when no
  stretch reaches 5 windows — the report says so instead of printing a clean 100.
- **Known signature:** a 0.5 Hz LMPC limit cycle growing on a constant arc — hill R100 at 8.9 m/s (11-08: 164254,
  192326, 132650; p2p 0.08 → 0.19 m), sweeping κ 0.0033 at 11 m/s (Oct-5 golden), mixed R200 at 11.8 m/s under the
  regular 50 ms cadence (143609). See tasks T-LMPC-ARC-OSCILLATION-GROWTH-R100.
- Kill-switch `scoring_registry.OSCILLATION_GROWTH_WINDOWS = "legacy_straight"`; PhilViz reads the same function
  (`scoring_frames.oscillation_growth`).
- **The curvature in the stationarity test is SIGNED** (2026-11-17, `OSCILLATION_STATIONARY_KAPPA_SIGN = "signed"`, kill `"abs"`):
  `curvature_map_abs` × the sign of `ground_truth/path_curvature`, so a +R → −R reversal at equal radius ends a stretch. The table
  still prints |κ|; `oscillation_stationary_kappa_sign` says which test ran (`abs` when the GT field has no negative sample).
  A track whose arcs are shorter than five windows + the settle margins (s_loop) reads NOT MEASURABLE.

### 3c. Perception stability — definition (2026-11-17, T-METRIC-PERCEPTION-STABILITY-FRAME)

- Residual centre = perceived lane centre − GT lane centre; residual width = perceived width − GT width; both at the same 6.00 m lookahead
  (`vehicle/ground_truth_lookahead_distance`), on frames valid for both (finite, width 2–10 m, |centre| < 5 m).
- Stretches = maximal runs of frames outside a lane-change manoeuvre window. Variance = frame-weighted, about each stretch's OWN mean; stretches of ≤ 10 valid frames are
  dropped. No manoeuvre → one stretch → plain `np.var(residual)`.
- Scored: the two variances against the unchanged 0.1 / 0.2 m² thresholds. Reported, not scored by this stability term: `perception_centre_bias_m`, `perception_centre_rms_error_m`. Absolute accuracy is scored separately since 2026-12-05 (§3d).
- What it no longer charges: road curvature at the lookahead and the car's own lateral motion (Trajectory and Control score those). What it still charges: detector noise,
  a lane-identity change outside a manoeuvre window.
- Known limits: on the 3-lane track the perceived pair is not the GT lane (lint `perception_lines_vs_gt_lane` labels it); the 0.1 m² threshold is nearly inert on the
  residual (largest single-lane value 0.039) — T-METRIC-PERCEPTION-ACCURACY-DEDUCTION; the jitter terms keep their frame.
- Kill-switch `"vehicle_frame"` reproduces the legacy numbers bit for bit; fallback frames are named in `perception_quality.perception_stability_reference`.

---

### 3d. Lane delivery and absolute accuracy (2026-12-05, T-METRIC-PERCEPTION-DETECTION-PROXY)

`PERCEPTION_DETECTION_BASIS = "lane_pair"` counts delivered finite, ordered left/right positions with width [1, 10] m. It does not
require two visible decoder lines. `two_line_detection_rate` remains diagnostic; `line_count` restores the old detection deduction.
`PERCEPTION_ACCURACY_SCORING = True` adds `Lane Accuracy vs GT`, implemented in `tools/perception_quality.py`:

- Use the recorded perceived and GT lines at their shared lookahead, all road curvatures, outside the existing manoeuvre windows.
- Each maximal between-manoeuvre stretch needs ≥ 50 valid paired frames. Compute median ABSOLUTE centre and width errors; signed errors cannot cancel.
- Free bands: centre 0.15 m, width 0.25 m. Normalize the excess to (half GT width − 0.15) and (GT width − 0.25), respectively.
  Deduction = `min(100, 100 * max(0, normalized centre excess, normalized width excess))`, taking the WORST eligible stretch.
  Thus a stable lane one full lane away cannot score well, and a shorter passing segment cannot disappear into a whole-drive median.
- Missing GT, invalid pairs and insufficient samples are explicitly unmeasured, with coverage and per-stretch results in `perception_quality.lane_accuracy`.
  No deduction on an unmeasurable accuracy term does not establish a pass; the lane-change gate requires measured accuracy when enabled.
- Stability remains demeaned (the separate noise measurement); jitter/stale deductions remain. Median accuracy does not bound transient tails.
- `False` disables the accuracy deduction. PhilViz shares the scorer and exposes both registry switches. With the accuracy-aware ruler active,
  the lane-change gate enforces Perception ≥ 95 with no multi-lane exception; the old ruler restores the historical exemption explicitly.

Revalidation: `tools/analyze/revalidate_perception.py`. Initial full replay: 589 readable pool/round-1 recordings, every other layer identical,
six goldens unchanged; one preserved pre-existing corrupt file excluded. 248 Perception scores changed. Old L2 ≈ 77 → 0; correct decoder
round-1 L2 ≈ 92 → 98; old C1 ≈ 97 → 10–14, corrected C1 ≈ 95 → 97.3–97.5. This is scoring drift on identical recordings, not new car behaviour.
Do not compare Perception/overall across 2026-12-05. Baselines HOLD because all six registered goldens have zero delta.

## 4. Saturating caps destroy ranking

| Cap | Value | Consequence |
|---|---|---|
| `ACC_SCORE_GAP_RMSE_PENALTY_CAP` | 50 pts | 55 m and 200 m gap error score identically |
| `ACC_SCORE_OSC_PENALTY_CAP` | 30 pts | Every oscillating scenario looks equally bad |
| `ACC_SCORE_JERK_PENALTY_CAP` | 50 pts | — |
| `ACC_SCORE_HUNTING_PENALTY_CAP` | 30 pts | — |
| `ACC_SCORE_BANGBANG_PENALTY_CAP` | 20 pts | — |
| `STEERING_JERK_PENALTY_CAP` | 18.0 | hairpin pinned here in both A/B arms |

A cap means **the worst performers are indistinguishable, and improvement is
invisible until you drop below the cap** — precisely the region where guidance
matters most. Measured 2026-08-14: 3 of 10 ACC scenarios were still at a cap
even after the fps fix.

**Landed 2026-10-10 (T-METRIC-UNCAP):** every `ACC_SCORE_*_PENALTY_CAP` is a soft knee
`cap·(1−e^(−raw/cap))` (`ACC_SCORE_SOFT_CAPS`), the overall critical-layer cap is continuous.
`STEERING_JERK_PENALTY_CAP` is a threshold (penalty starts above 18), not a saturating cap.

### ACC composite semantics since 2026-10-10 (T-METRIC-ACC-COMPOSITE-2026-10)

Tracking = post-convergence gap RMSE vs the IDM equilibrium (free ≤ 5 m) + convergence time from
first engagement, counted past the start's kinematic minimum since 2026-12-01 (`ACC_SCORE_CONV_TIME_ORIGIN`, kill `first_engagement`; free ≤ 20 s) + gap-error hunting beyond a 2.0 m deadband (free ≤ 20/min).
Behavior = jerk P95 + accel-command sign flips beyond ±0.315 m/s² (ISO 2631-1 "not uncomfortable")
+ ACC engage/disengage edges over the whole run (free ≤ 2/min) + bang-bang. The IDM equilibrium is
treated as undefined where it exceeds 3× the target gap (it diverges near free-flow speed).
Composites before this date scaled with run length and pinned at caps; do not compare across it.

---

## 5. Frequency blindness — the largest validity gap

Every comfort gate is an **amplitude percentile**. Human discomfort depends far
more on **frequency**.

| Band | Range | What lives there | Our coverage |
|---|---|---|---|
| Motion sickness (ISO 2631-1 MSDV, `W_f`) | 0.1–0.5 Hz | Slow weave, speed hunting | **None until 2026-08-15** |
| Ride comfort (ISO 2631-1, `W_d`/`W_k`) | 0.5–80 Hz | Road roughness, shake | Accel/jerk P95 (unweighted) |

Measured on `highway_h3` (`recording_20260814_154040`):

| Axis | Dominant frequency | In sickness band? |
|---|---|---|
| Lateral path weave | **0.243 Hz** (4.1 s period) | **Yes** |
| Longitudinal speed | **0.157 Hz** (6.4 s period) | **Yes** |

Both sit inside the motion-sickness band and **below** the band our P95 gates
address. A 0.24 Hz weave and a 3 Hz shake with identical P95 score identically
but feel completely different — one causes nausea, the other feels like a rough
road. This is why a weave visible to the naked eye was invisible to every
existing number.

**Addressed:** `tools/analyze/analyze_ride_comfort.py` (MSDV, `a_w` RMS,
dominant frequency, both axes). Tests: `tests/test_ride_comfort.py`.
Not yet wired into the scoring layers — see §7.

---

## 6. What we do well (vs industry)

| Practice | Industry reference | Us |
|---|---|---|
| Module-level attribution | Nuro module metrics | ✅ six-layer breakdown |
| Solver/compute health | standard | ✅ solve time, feasibility, fallback, regime chatter |
| Collision / TTC / near-miss | standard | ✅ present and correct |
| Frozen regression baselines | standard | ✅ `scoring_baselines.json` + golden recordings |
| Per-recording provenance | standard | ✅ HDF5 `recording_provenance` |

---

## 7. Open gaps

| Gap | Why it matters | Task |
|---|---|---|
| MSDV not in the scoring layers | Metric exists but doesn't gate anything | T-METRIC-MSDV-WIRE |
| Speed / progress unscored | RMSE is the top deduction and slowing down always reduces it — a one-way ratchet | T-SCORE-SPEED-COMPLIANCE |
| Saturating caps | Worst cases unrankable | T-METRIC-UNCAP |
| Sign-flip dead-band | Counts noise around zero | T-METRIC-DEADBAND |
| ODD-conditioned metrics | Waymo decomposes goals → per-ODD behavioural metrics; we are per-track | — |
| Human-referenced benchmark | Waymo benchmarks against attentive-human response | — (arguably out of scope for a sim research stack) |

---

## 7b. LaneCompliance — definitions (T-CAP-MULTILANE-HIGHWAY Phase 0, 2026-11-08)

Module `tools/lane_compliance.py`; registry block `LANE_*`. Defined BEFORE the lane-change behaviour exists so the behaviour is built
against a fixed yardstick (the SpeedCompliance lesson).

- **Reference:** `control/target_lane_index` per frame (the behaviour layer writes it from Phase 3). Until it exists the layer is
  ABSENT from the score and the module reports what it would score with target = `ground_truth/ego_lane_index`.
- **Geometry (at the car, road frame, +right):** lane width = median GT lane-line spacing (fallback 3.6; `ground_truth/lane_width_m`
  from Phase 1); N = 2 lanes until `ground_truth/lane_count`; lane i centre offset = (i − (N−1)/2)·width; cross-track to the TARGET
  centre = `selected_lane_cross_track_road_frame_at_car` + (selected offset − target offset); **in lane** = |ct_target| ≤ width/2 −
  `EGO_HALF_WIDTH_M` 0.9. Never from the lookahead lane lines (T-METRIC-OOL-FRAME).
- **Eligible frames:** after the 10 s start-up, speed > 1 m/s.
- **Lane change** = a change of the target: *success* if in the target lane within `LANE_CHANGE_T_MAX_S` 6 s and held
  `LANE_CHANGE_HOLD_S` 2 s; *aborted* if the target reverts first; *failed* otherwise. Manoeuvre window = change → hold end + 1 s.
  *incomplete* (`LANE_CHANGE_RUN_END_CENSORING = "incomplete"`, 2026-11-17; kill `"failed"`) if the recording stops while success is still
  reachable — the run ends before T_MAX, or the car entered the lane within T_MAX and its hold is unbroken on the last frame. An incomplete
  change is unscored (no fail penalty, not a success) and its frames leave time-in-target; its lateral accel and crossings are still read.
  A car that arrives after T_MAX is *failed* wherever the run ends. The scenario gate accepts `incomplete` only as the LAST change.
- **Unintended crossing** = ≥ 3 consecutive eligible frames outside the target lane while the target is unchanged, outside manoeuvre
  windows, after the car has been in the target lane since the last target change (a car still in the old lane after a failed
  change is the failed change, not a crossing).
- **Comfort:** lateral acceleration p95 of ct_target over the manoeuvre windows on a 10 Hz uniform grid after a 0.5 s moving average
  (a 3.6 m cosine change in 4 s peaks at A/2·(π/T)² = 1.1 m/s²; free ≤ 1.5). Lateral **jerk** is reported, not scored: a third
  derivative of a 28 Hz sampled position with mm quantisation and clock jitter is noise (closed form 0.87 m/s³, measured 41 on the
  first attempt) — it becomes scorable with an IMU-grade lateral signal (Phase 1).
  **Clock (2026-12-01, `POSE_RATE_TIME_BASE = "physics_step"`; kill `"render_stamp"`):** the car's offset is a POSE — the rigidbody at the
  last 20 ms physics step, `0.02·floor(unity_time / 0.02)`, not at the frame's stamp — so each window is re-timed onto that step
  (`tools/pose_clock.py`; two frames in one step are one sample) before the grid. The commanded path, which Python computes at the stamp,
  stays on the stamp. On the stamp a car exactly on its path read a median +0.07, up to +0.23 m/s² over the path's own p95 (205 pool
  changes); on the physics step within ± 0.009. `lane_compliance["lateral_rate_clock"]` names the clock used; a harness recording, whose
  pose follows its stamp, keeps the stamp (lint `pose_clock_physics_step`).
- **Gap:** min `radar_fwd_distance_m` during manoeuvres, reported "lead only" (every actor from Phase 1); the deduction is reserved (0).
- **Deductions (soft-knee):** time-in-target shortfall below 0.95 (2 pts / %, cap 60); 15 per failed / aborted change (cap 45);
  10 per (m/s² over 1.5) lateral accel (cap 30); 10 per unintended crossing (cap 40).
- **Honest baseline:** report-only on the five 2026-10-05 goldens — 100 % in lane everywhere except hairpin_15 (73.7 %, 3 crossings:
  the PP-era R15 excursions of limitation 19); the 2026-11-08 Stanley-era hairpin reads 100 %.

**Lane-change windows in the Trajectory and Safety layers (2026-11-12, Phase 3):** inside a manoeuvre window (a change of `control/target_lane_index` →
LANE_CHANGE_T_MAX_S + LANE_CHANGE_HOLD_S + 1 s) the at-car lateral error and the out-of-lane mask read `control/lane_reference_cross_track_m` — the car
vs the COMMANDED reference path — instead of Unity's selected-lane cross-track (which steps by one lane width at the commit, since Unity's selected lane
follows the target). The controller's path-tracking error is still scored; a car doing what it was asked is not out of lane. Identity on every recording
without a target change. `scoring_registry.LATERAL_ERROR_LANE_CHANGE_MODE` (`planner_reference` | `lane_centre` kill-switch),
`tools/lane_change_analysis.py::scored_at_car_series`, routed through `scoring_frames` (PhilViz parity). The reference is GT-verified outside windows
(lint `lane_reference_identity`) and inside (lint `lane_change_reference_replay`). Known: the LaneCompliance lateral-accel term on an ABORTED change
reads the one-lane-width step of its own ct_target series (72 m/s² on the harness L3), not the car — the layer's abort semantics are a follow-up.

## 8. How to add a metric here

1. Name the **physical quantity** first. If you cannot state it, the metric is a proxy — see the `feedback_tuning_vs_architecture` smell list.
2. Derive rates from **measured** timestamps. Never hardcode a frame rate; this stack runs at ~13 FPS, not 30.
3. Give sign-based metrics a **magnitude dead-band**, or they measure noise.
4. Prefer **soft-knee** penalties over hard caps, so severity keeps ranking.
5. Add a regression test that **fails on the bug you are preventing**, not just on the happy path. The 28 pre-existing ACC tests all passed both before and after a 2.5× error.
