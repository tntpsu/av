# Metrics — What We Measure, Why, and What's Missing

**Last updated:** 2026-08-15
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
| Control | 13.5% | Was actuation clean? | Steering jerk, oscillation growth |
| Perception | 11.9% | Did we see correctly? | Lane detection, stale data, instability, jitter |
| LongitudinalComfort | 6.8% | Was speed control smooth? | Accel P95, jerk P95 |
| SignalIntegrity | 7.4% | Were signals trustworthy? | Heading suppression, reference jitter |
| SpeedCompliance | 8.0% | Did we use the road we were given? | median v/allowed < 0.85, time under 0.70 (2026-10-11; absent on ACC runs → six-layer weights) |
| LaneCompliance | 8.0% | Were we in the lane we were supposed to be in, and did we change lanes well? | time in target lane < 0.95, failed / aborted changes, lateral accel p95 > 1.5 m/s² during a change, unintended crossings (2026-11-08, T-CAP-MULTILANE-HIGHWAY Phase 0; ABSENT until `control/target_lane_index` is recorded → seven-layer weights; report-only line in analyze §29) |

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

**The recurring pattern: a metric names a physical quantity but computes
something else.** Before trusting any diagnostic, read the function that emits
it (`feedback_read_source_function_before_designing_fix`).

---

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
first engagement (free ≤ 20 s) + gap-error hunting beyond a 2.0 m deadband (free ≤ 20/min).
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
- **Unintended crossing** = ≥ 3 consecutive eligible frames outside the target lane while the target is unchanged, outside manoeuvre
  windows, after the car has been in the target lane since the last target change (a car still in the old lane after a failed
  change is the failed change, not a crossing).
- **Comfort:** lateral acceleration p95 of ct_target over the manoeuvre windows on a 10 Hz uniform grid after a 0.5 s moving average
  (a 3.6 m cosine change in 4 s peaks at A/2·(π/T)² = 1.1 m/s²; free ≤ 1.5). Lateral **jerk** is reported, not scored: a third
  derivative of a 28 Hz sampled position with mm quantisation and clock jitter is noise (closed form 0.87 m/s³, measured 41 on the
  first attempt) — it becomes scorable with an IMU-grade lateral signal (Phase 1).
- **Gap:** min `radar_fwd_distance_m` during manoeuvres, reported "lead only" (every actor from Phase 1); the deduction is reserved (0).
- **Deductions (soft-knee):** time-in-target shortfall below 0.95 (2 pts / %, cap 60); 15 per failed / aborted change (cap 45);
  10 per (m/s² over 1.5) lateral accel (cap 30); 10 per unintended crossing (cap 40).
- **Honest baseline:** report-only on the five 2026-10-05 goldens — 100 % in lane everywhere except hairpin_15 (73.7 %, 3 crossings:
  the PP-era R15 excursions of limitation 19); the 2026-11-08 Stanley-era hairpin reads 100 %.

## 8. How to add a metric here

1. Name the **physical quantity** first. If you cannot state it, the metric is a proxy — see the `feedback_tuning_vs_architecture` smell list.
2. Derive rates from **measured** timestamps. Never hardcode a frame rate; this stack runs at ~13 FPS, not 30.
3. Give sign-based metrics a **magnitude dead-band**, or they measure noise.
4. Prefer **soft-knee** penalties over hard caps, so severity keeps ranking.
5. Add a regression test that **fails on the bug you are preventing**, not just on the happy path. The 28 pre-existing ACC tests all passed both before and after a 2.5× error.
