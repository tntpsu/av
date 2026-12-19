"""
Centralized scoring thresholds for the AV stack.

Single source of truth for metric thresholds shared across scoring,
testing, and diagnostic modules. Pure constants — no project imports.

Consumers:
    tests/conftest.py           — COMFORT_GATES dict
    tools/drive_summary_core.py — penalty thresholds, OOL detection
    tools/debug_visualizer/backend/layer_health.py   — control/traj/ACC thresholds
    tools/debug_visualizer/backend/issue_detector.py  — OOL, catastrophic, MPC/ACC budget
    tools/debug_visualizer/backend/acc_pipeline.py    — ACC tab (PhilViz)
    tools/analyze/acc_pipeline_analysis.py            — ACC pipeline diagnostic CLI
"""

from __future__ import annotations

# ── Comfort gates (S1-M39) ───────────────────────────────────────────────────
ACCEL_P95_GATE_MPS2: float = 3.0       # m/s²  — EMA-filtered accel P95
JERK_P95_GATE_MPS3: float = 6.0        # m/s³  — commanded jerk P95
LATERAL_P95_GATE_M: float = 0.40       # m     — curvature-adjusted lateral error P95
CENTERED_PCT_MIN: float = 70.0         # %     — minimum % frames within centered band
CENTERED_BAND_M: float = 0.5           # m     — half-width of centered band (±0.5m)
STEERING_JERK_GATE: float = 20.0       # norm/s² — steering jerk max (test gate)

# ── Out-of-lane / safety ─────────────────────────────────────────────────────
OUT_OF_LANE_THRESHOLD_M: float = 0.5   # m     — lateral error beyond this = out of lane
CATASTROPHIC_ERROR_M: float = 2.0       # m     — lateral error beyond this = catastrophic
MIN_CONSECUTIVE_OOL: int = 10           # frames — sustained OOL event minimum duration
# Frame for the GT out-of-lane test (2026-10-15, fifth metric-frame defect). Unity's left/right lane-line fields are
# computed AT THE LOOKAHEAD (T-SAFETY-ESTOP-FRAME): on a tight curve they sit ~½·Ld²·κ inside (1.17 m on hairpin_15), so
# the legacy "car at x=0 between the lines" test flagged a CENTRED car (at-car max 0.49 m in a 1.80 m half-lane) while a
# car running wide the other way passed. "at_car" tests the car's road-frame cross-track against the half-width from the
# line spacing (fallback OUT_OF_LANE_FALLBACK_HALF_WIDTH_M); "lookahead" is the legacy behaviour.
OUT_OF_LANE_GT_FRAME: str = "at_car"        # "at_car" | "lookahead"
OUT_OF_LANE_FALLBACK_HALF_WIDTH_M: float = 1.8
GT_LANE_BOUNDARY_MAX_ABS_M: float = 20.0  # m — GT plausibility bound. Real lane boundaries
                                           #     are always within ±20m of the vehicle. Values
                                           #     beyond this (e.g., Unity mesh-seam artifacts
                                           #     producing ±1500m) are treated as missing data,
                                           #     not as real out-of-lane events.

# ── Scoring penalty thresholds ───────────────────────────────────────────────
CURVATURE_FLOOR_COEFF: float = 3.0      # arc-chord tracking error floor coefficient

# ── Lateral-error frame (T-METRIC-LATERAL-ERROR-FRAME, 2026-09-28) ──────────
# `control/lateral_error` is ref_x: the lateral offset of the trajectory reference
# point 3.7–7.2 m AHEAD of the car (= d_at_car + Ld·sin(ψ_err) + ½·Ld²·κ). It is
# 2–5× the car's real lane error on gentle curves and UNDER-reports it on tight
# ones (s_loop 0.14 vs 0.34 m, hairpin 0.19 vs 0.63 m at the car). Scoring uses
# the Unity at-car road-frame cross-track when a recording carries it; set the
# frame to "lookahead" to restore the pre-2026-09-28 behaviour.
LATERAL_ERROR_SCORING_FRAME: str = "at_car"   # "at_car" | "lookahead"
LATERAL_ERROR_AT_CAR_FIELDS: tuple = (
    "ground_truth/selected_lane_cross_track_road_frame_at_car",  # Unity road frame, +right
    "control/mpc_gt_cross_track_road_frame_at_car_m",            # same quantity via the MPC path
)
LATERAL_ERROR_AT_CAR_MIN_FINITE_FRAC: float = 0.90  # below this the field is "missing"

# ── Scoring time base (T-CLOCK-SYNTHETIC-CAPTURE-TIMESTAMP, 2026-10-05) ─────────
# `vehicle/timestamps` (= camera/control timestamps) was Unity CameraCapture's synthetic
# captureClock — +1/13 s per capture whatever the real interval — and ran 1.7–2.0× faster
# than Unity time on every recording since April. All dt-derived metrics (accel, jerk,
# steering rate, cadence) were under-reported by that ratio (jerk by ratio²). Scoring now
# uses Unity sim time when the recording carries it; "recorded" restores the old behaviour.
TIME_BASE_SCORING: str = "unity_time"   # "unity_time" | "recorded"
TIME_BASE_FIELDS: tuple = (
    "vehicle/unity_time",                   # Unity Time.time at the vehicle-state sample (sim clock)
    "vehicle/stream_front_last_realtime_s", # Time.realtimeSinceStartup at camera receive (wall clock)
)
STEERING_JERK_PENALTY_CAP: float = 18.0 # norm/s² — penalty applied above this cap
HEADING_PENALTY_FLOOR_DEG: float = 10.0 # degrees — heading RMSE penalty floor
# Which heading the Trajectory heading penalty scores (2026-10-15, sixth metric-frame defect). Legacy
# "controller_heading_error" = control/heading_error, Pure Pursuit's pursuit angle to its lookahead point — a
# CONTROLLER-INTERNAL signal that is ~atan(Ld·κ) by geometry on a tight curve (hairpin_15 Stanley run: 17.98° while the
# vehicle's true heading error was 2.95°) → a flat −20 on hairpin regardless of tracking, and a score that depends on
# which controller runs. "gt_path_tangent" = vehicle/heading_delta_deg, the car's heading vs the path tangent at the car.
TRAJECTORY_HEADING_SOURCE: str = "gt_path_tangent"   # "gt_path_tangent" | "controller_heading_error"

# ── Layer score pass gate ────────────────────────────────────────────────────
LAYER_SCORE_MIN_PASS: float = 95.0      # —  — every layer must score >= this to pass

# ── Layer health thresholds (shared with triage_engine via re-export) ────────
PERCEPTION_CONF_FLOOR: float = 0.1      # confidence below this → hard fallback
TRAJ_REF_ERROR_MAX_M: float = 2.0       # lateral ref error > this → full penalty
CTRL_LATERAL_ERROR_MAX: float = 2.0     # lateral error > this → full penalty
CTRL_JERK_GATE: float = JERK_P95_GATE_MPS3  # alias for layer_health consumers
LOOKAHEAD_MIN_M: float = 5.0            # lookahead below this is suspiciously short
LOOKAHEAD_MAX_M: float = 25.0           # lookahead above this is unusually long

# ── Derived thresholds ───────────────────────────────────────────────────────
JERK_ALERT_MPS3: float = JERK_P95_GATE_MPS3 * 0.75  # 4.5 — 75% of gate; triggers flag
CTRL_JERK_ALERT: float = JERK_ALERT_MPS3            # alias for layer_health consumers
LOOKAHEAD_CONCERN_M: float = 8.0        # "short at speed" alert threshold

# ── MPC thresholds ───────────────────────────────────────────────────────────
MPC_SOLVE_TIME_BUDGET_MS: float = 5.0   # ms — solve time budget
MPC_SOLVE_TIME_ALERT_MS: float = 8.0    # ms — slow solve alert
MPC_SOLVE_TIME_P95_MS_GATE: float = 5.0       # ms — P95 solve time gate
MPC_SOLVE_TIME_MARGINAL_MS: float = 3.0       # ms — marginal solve time threshold
MPC_INFEASIBILITY_RATE_GATE: float = 0.005    # — max infeasibility rate
MPC_FALLBACK_RATE_GATE: float = 0.005         # — max fallback rate
MPC_REGIME_CHATTER_PER_MIN: float = 6.0       # transitions/min — chatter threshold
MPC_STEERING_OSC_RATE_GATE: float = 0.30      # — steering sign-change rate gate
MPC_HEADING_ERROR_P95_RAD: float = 0.25       # rad — heading error P95 gate
MPC_MIN_SPEED_DEFAULT_MPS: float = 3.0        # m/s — DEPRECATED: replaced by lateral accel budget
MPC_MAX_CURVATURE_DEFAULT: float = 0.020      # 1/m — DEPRECATED: replaced by lateral accel budget

# ── Regime lateral acceleration budget (replaces speed/curvature proxies) ────
MPC_MAX_LATERAL_ACCEL_MPS2: float = 1.5       # m/s² — κ×v² budget; MPC→PP above this
MPC_LATERAL_ACCEL_HYSTERESIS_MPS2: float = 0.3  # m/s² — dead band ±0.3 around threshold
MPC_MIN_SPEED_ABSOLUTE_MPS: float = 2.0       # m/s — hard floor; MPC needs nonzero speed

# ── NMPC thresholds (Step 5) ─────────────────────────────────────────────────
NMPC_SOLVE_TIME_BUDGET_MS: float = 20.0       # ms — hard solve budget (scipy SLSQP warm-started)
NMPC_SOLVE_TIME_ALERT_MS: float = 15.0        # ms — soft alert threshold (approaching budget)
NMPC_SOLVE_TIME_P95_MS_GATE: float = 20.0     # ms — P95 gate for analysis report pass/fail
NMPC_FALLBACK_RATE_GATE: float = 0.01         # — max acceptable NMPC→LMPC fallback rate (1%)
NMPC_INFEASIBILITY_RATE_GATE: float = 0.01    # — max acceptable infeasibility rate
NMPC_REGIME_CHATTER_PER_MIN: float = 6.0      # LMPC↔NMPC transitions/min — chatter threshold
NMPC_MIN_SPEED_MPS: float = 20.0              # m/s — LMPC→NMPC upshift threshold (lmpc_max_speed_mps)

# ── Grade compensation ──────────────────────────────────────────────────────
GRADE_MAX_SAFE_PCT: float = 10.0           # %     — max safe road grade
GRADE_EMA_ALPHA: float = 0.3              # —     — EMA smoothing for grade signal
GRADE_CLAMP_RAD: float = 0.15             # rad   — max grade input to MPC (~8.5°)
DOWNHILL_SPEED_MARGIN_MPS: float = 1.0    # m/s   — allowable overspeed margin on downhill
GRADE_FF_GAIN_DEFAULT: float = 1.8       # —     — calibrated for Unity WheelCollider physics (promoted to base)
GRADE_FF_GAIN_UNITY: float = 1.8         # —     — calibrated for Unity WheelCollider physics
GRADE_THROTTLE_BUDGET_MIN_RATIO: float = 0.5   # — — min acceptable (effective_max_accel - gravity) / max_accel
GRADE_THROTTLE_SATURATION_RATE: float = 0.10   # — — max acceptable fraction of graded frames at throttle > 0.95
GRADE_JERK_RELAXATION_GAIN: float = 2.0        # — — jerk limit bonus per unit gravity_accel
GRADE_STEERING_DAMPING_GAIN: float = 5.0       # — — steering alpha reduction per rad of grade
GRADE_TRANSITION_BLEND_M: float = 3.0          # m — cosine blend radius at grade transitions (TrackBuilder)

# ── ACC — Hard safety gates (Tier 1) ─────────────────────────────────────────
ACC_COLLISION_GATE: int = 0                   # events — zero tolerance; score → 0
ACC_TTC_CRITICAL_S: float = 1.5              # s  — e-stop trigger (same path as OOL)
ACC_NEAR_MISS_GAP_M: float = 2.0             # m  — gap < s0; inside minimum gap (orange)
ACC_RADAR_RANGE_OFFSET_M: float = 4.43       # m  — radar_fwd_distance_m is centre-to-centre; bumpers touch at this reported
                                              #      range (11 hill_g2 recordings, 2026-09-22). Subtract before comparing a
                                              #      recorded distance to any physical gap threshold. Keep equal to
                                              #      config acc.radar_range_offset_m.

# ── ACC — Graduated safety thresholds (Tier 2) ───────────────────────────────
ACC_TTC_MIN_GATE_S: float = 2.0              # s  — promotion gate (must stay above)
ACC_TTC_WARNING_S: float = 2.5              # s  — start of warning zone (2.0–2.5s)
ACC_TTC_COMFORTABLE_S: float = 4.0          # s  — comfortable headway (green)
ACC_DESIRED_GAP_FRACTION_WARN: float = 0.5  # —  — < 50% desired gap = IDM struggling
ACC_NEAR_MISS_PENALTY_PTS: float = 15.0     # pts — per near-miss event (Safety layer)
ACC_TTC_WARNING_PENALTY_PER_PCT: float = 0.3  # pts — per % of ACC frames in warning zone

# ── ACC — Comfort and quality (Tier 3) ───────────────────────────────────────
ACC_GAP_RMSE_GATE_M: float = 35.0           # m  — full-run gap RMSE gate (includes startup phase).
ACC_GAP_RMSE_POST_CONV_GATE_M: float = 10.0  # m  — post-convergence gap RMSE vs the IDM EQUILIBRIUM gap
                                              #      (acc_idm_equilibrium_gap_m), not vs s*. IDM settles at
                                              #      s*/sqrt(1-(v/v0)^4), which is 1.3-1.8x s* when the lead is
                                              #      near the free-flow target, so "RMSE <= 0.5 m vs s*" was
                                              #      unreachable by construction (pool: 17-24 m post-convergence).
                                              #      Healthy pool vs EQ on 2026-09-26: 4.3-7.5 m; tighten toward
                                              #      5 m once T-ACC-EQ-BIAS (+3-5 m standing offset) is fixed.
ACC_POST_CONV_TOL_FRAC: float = 0.20          # —  — convergence = first ACC frame with |gap-EQ| < max(2 m, 20% EQ)
                                            #      IDM equilibrium gap = target_gap / sqrt(1-(v/v0)^4).
                                            #      At v_lead=12, v0=15: eq_gap≈26m vs target≈20m → steady-state
                                            #      gap_error≈6–8m. With ego-from-rest startup, full-run RMSE≈30m.
                                            #      Gate at 35m catches broken ACC (gap never closes, RMSE≈50m+)
                                            #      while passing correctly-converging ACC (RMSE≈28–32m).
# 2026-10-07 PROVISIONAL: 4.0 was calibrated on the synthetic 1/13 s clock. Measured jerk
# scales with 1/dt², and the real frame period is ~0.036–0.05 s, so the same vehicle
# behaviour now reads ~4–5× larger. Post-fix real-clock values: H2 7.8, H8 8.4 (34 %
# active), H4 2.9 m/s³. 15.0 = 4.0 × (0.0769/0.040)². Re-derive from a week of real-clock
# recordings (T-METRIC-JERK-CADENCE: a frame-rate-dependent jerk gate is the wrong metric;
# gate a fixed-cutoff filtered jerk or the commanded jerk instead).
# ACC following-jerk metric (T-METRIC-ACC-JERK-CADENCE-JITTER, 2026-11-03). The gate value is the P95 of |d²v/dt²| of an
# EMA-filtered speed over ACC-active, non-emergency frames. Differentiating on the RECORDED frame grid (dt 0.033–0.075 s at the
# loop's own cadence) made ~80 % of the number frame-interval jitter: the same traces read 12–17 m/s³ on the recorded grid and
# 1.4–3.9 m/s³ on a uniform grid (h3 10-09 12.47 → 2.46; h2_steady 11.81 → 1.79). The 2026-10-07 re-base of the gate from
# 4.0 to 15.0 absorbed the real-clock factor but not the jitter (the synthetic 1/13 s clock had none). "uniform" resamples each
# contiguous ACC-active run onto its median dt before the two differences; "recorded" is the legacy kill-switch.
ACC_JERK_GRID: str = "uniform"              # uniform | recorded
ACC_JERK_P95_GATE_MPS3: float = 6.0         # m/s³ on the uniform grid — the longitudinal comfort convention (JERK_P95_GATE_MPS3);
                                            # was 15.0 (2026-10-07, recorded grid, real clock) and 4.0 (synthetic clock)
ACC_DETECTION_RATE_GATE: float = 0.95       # —  — min detection rate when lead present
ACC_EMERGENCY_BRAKE_GAP_FACTOR: float = 1.5  # —  — gap < factor×speed → emergency brake
ACC_MIN_ACTIVE_FRAME_RATE: float = 0.10     # —  — min fraction for ACC section to activate

# ── ACC composite score (Proposal A, 2026-05-05) ─────────────────────────────
# Continuous 0-100 score that lives BESIDE the gate-based PASS/FAIL verdicts.
# Three sub-layers, weighted to a composite. Lets the sweep show trend signal
# (am I getting better/worse) alongside the existing pass-bar signal (am I safe).
ACC_SCORE_WEIGHT_SAFETY: float   = 0.50  # — composite weight for Safety sub-layer
ACC_SCORE_WEIGHT_TRACKING: float = 0.30  # — composite weight for Tracking sub-layer
ACC_SCORE_WEIGHT_BEHAVIOR: float = 0.20  # — composite weight for Behavior sub-layer

# Safety sub-layer: hard safety bar. Penalizes near-misses / e-stops / TTC violations.
ACC_SCORE_ESTOP_PENALTY: float       = 25.0  # pts per e-stop frame (capped at floor)
ACC_SCORE_NEAR_MISS_PENALTY: float   = 15.0  # pts per near-miss event (gap<2m sustained ≥3 frames)
ACC_SCORE_TTC_WARN_PENALTY: float    = 10.0  # pts when TTC_min in [1.5, 2.0)
ACC_SCORE_TTC_CRIT_PENALTY: float    = 20.0  # pts when TTC_min < 1.5
ACC_SCORE_COLLISION_FORCES_ZERO: bool = True  # 1+ collision frame → composite = 0

# Tracking sub-layer: gap RMSE, hunting, gap-collapse events.
ACC_SCORE_GAP_RMSE_FREE_M: float       = 5.0   # m   — gap RMSE below this is "free" (no deduction)
ACC_SCORE_GAP_RMSE_PENALTY_PER_M: float = 1.0  # pts per m above the free band
ACC_SCORE_GAP_RMSE_PENALTY_CAP: float  = 50.0  # pts max deducted from Tracking
ACC_SCORE_HUNTING_FREE_PER_MIN: float  = 20.0  # gap-error sign-flips/min below this is "free"
ACC_SCORE_HUNTING_PENALTY_PER_UNIT: float = 1.0   # pts per excess sign-flip/min
ACC_SCORE_HUNTING_PENALTY_CAP: float   = 30.0    # pts max deducted from Tracking

# Behavior sub-layer: longitudinal smoothness — the user-requested "are we
# oscillating" signal. Catches "passed all gates but ride is awful" cases.
ACC_SCORE_JERK_FREE_MPS3: float        = 4.0    # m/s³ — jerk P95 below this is free
ACC_SCORE_JERK_PENALTY_PER_MPS3: float = 10.0   # pts per m/s³ above free band
ACC_SCORE_JERK_PENALTY_CAP: float      = 50.0   # pts max from Behavior
ACC_SCORE_OSC_FREE_PER_MIN: float      = 30.0   # accel_cmd sign-flips/min below this is free
ACC_SCORE_OSC_PENALTY_PER_UNIT: float  = 1.0    # pts per excess sign-flip/min (catches hunting/oscillation)
ACC_SCORE_OSC_PENALTY_CAP: float       = 30.0   # pts max from Behavior
ACC_SCORE_BANGBANG_PENALTY: float      = 5.0    # pts per bang-bang event (brake+throttle within 1s)
ACC_SCORE_BANGBANG_PENALTY_CAP: float  = 20.0   # pts max from Behavior

# ── ACC composite: scorer work-package 2026-10-10 (T-METRIC-DEADBAND, T-METRIC-UNCAP, post-conv Tracking) ──
# Sign-flip metrics ignore excursions inside a magnitude deadband. 0.315 m/s² is the ISO 2631-1
# a_w boundary below which weighted acceleration is "not uncomfortable": a command that crosses zero
# without leaving that band is chatter, not oscillation. Night-59 production runs: 76–103 flips/min
# raw, 4–13/min at this deadband (command std 0.08–0.13 m/s²); a ±0.5 m/s² hunt still counts.
ACC_SCORE_OSC_DEADBAND_MPS2: float     = 0.315
# Gap-error flips: measured post-convergence vs the IDM equilibrium the error hovers near zero, so
# radar quantisation and EQ drift with speed produce 25–130 crossings/min on runs with 0–1 engage edges.
# 2.0 m = IDM s0 = the convergence-tolerance floor: steady following (H2/H4/H5/H6/A1/G2) reads 1–17/min,
# post-manoeuvre gap swings (A2/H3/H8/G1) and the Night-58 hunting H8 read 27–52/min.
ACC_SCORE_HUNTING_DEADBAND_M: float    = 2.0
# Soft-knee caps: pen = cap·(1 − exp(−raw/cap)). Same cap asymptotically, but severity keeps ranking
# instead of pegging (A2 gap RMSE 55.9 m and 49.6 m were both exactly −50.0).
ACC_SCORE_SOFT_CAPS: bool              = True
# Tracking window: "post_conv" scores gap RMSE vs the IDM equilibrium from convergence onward (same
# definition as the ACC_GAP_RMSE_POST_CONV_GATE_M gate) plus a convergence-time term; "full_run" is the
# legacy startup-inclusive RMSE vs target, which scaled with run length (a 90 s run of identical driving
# scored 5–15 pts below a 200 s run on Night-59).
ACC_SCORE_TRACKING_WINDOW: str         = "post_conv"
ACC_SCORE_CONV_TIME_FREE_S: float      = 20.0    # s from first ACC-active frame to convergence — free band
ACC_SCORE_CONV_TIME_PENALTY_PER_S: float = 1.0   # pts per s beyond the free band (soft-capped)
ACC_SCORE_CONV_TIME_PENALTY_CAP: float = 20.0    # pts max; also the deduction when ACC never converges
# Origin of the convergence time (T-ACC-H8-FAR-DETECTION-CONV-TIME, 2026-12-01). "first_engagement" timed the whole approach
# from the first ACC-active frame, so a start no controller can converge from inside the free band lost points for the
# scenario's geometry (H8: lead detected 185 m ahead of a car at rest, 25 s flat out; the corridor's C4 / C1 at 115 m, 13 s).
# "kinematic_minimum" scores the time PAST the earliest instant any controller could have closed the run's own start gap:
# IDM's max accel up to the free-flow speed, then held, against the lead as recorded. A start whose gap has to OPEN, or a
# recording without the inputs, has no minimum and is scored as before. Free band and slope are unchanged.
ACC_SCORE_CONV_TIME_ORIGIN: str        = "kinematic_minimum"
# Overall score critical-layer cap (Safety/Trajectory): "step" = legacy hard cap 79 (yellow) / 59 (red),
# which made s_loop flip 79 ↔ 94 on a 0.8-pt Trajectory move; "continuous" = 100 at layer ≥ 80, linear to
# 59 at 60, linear to 0 at 0 — same bands, no cliff.
OVERALL_CRITICAL_CAP_MODE: str         = "continuous"

# ── SpeedCompliance layer (T-SCORE-SPEED-COMPLIANCE, 2026-10-11) ─────────────────────────────────
# Nothing scored whether the car did the job: hill_highway scored 99 at 60 % of its posted limit,
# s_loop at 53 %. Seventh layer from tools/speed_utilization.py (v / min(limit, target) over eligible
# frames: after start-up, not following a lead, not e-stopped, not braking toward a lower limit).
# Absent (and weights fall back to the six-layer set) when < 30 eligible frames — ACC scenarios.
SPEED_COMPLIANCE_LAYER_ENABLED: bool   = True
SPEED_COMPLIANCE_WEIGHT: float         = 0.08    # the other six layers scale by (1 − this), as SignalIntegrity did
SPEED_COMPLIANCE_FREE_RATIO: float     = 0.85    # median v/allowed at or above this is free
SPEED_COMPLIANCE_PENALTY_PER_PCT: float = 2.0    # pts per 1 % of median shortfall below the free ratio (soft-capped)
SPEED_COMPLIANCE_PENALTY_CAP: float    = 60.0
SPEED_COMPLIANCE_UNDER_RATIO: float    = 0.70    # a frame below this fraction of allowed is "under-utilised"
# `allowed` = min(posted limit, config target). Since 2026-11-08 (T-LONG-POSTED-LIMIT-NOT-IN-TARGET) the controller binds the SAME
# minimum (velocity profile v_lim(s)); a recording whose target_speed_final sits above vehicle/speed_limit is a legacy-chain file or
# the kill-switch (trajectory.velocity_profiler.posted_limit_ceiling: false) — lint `posted_limit_in_target` names it.
# Plant side (T-UNITY-SPEED-PREVENTION-BAND, player rebuilt 2026-11-08): no soft governor near the limit any more — a limit-bound car
# reads ≈ 1.00 of the posted limit; a legacy player (vehicle/throttle_effective absent) held ≈ 0.975 (lint `throttle_band`).
SPEED_COMPLIANCE_UNDER_FREE_PCT: float = 10.0    # % of eligible time under that ratio that is free
SPEED_COMPLIANCE_UNDER_PENALTY_PER_PCT: float = 0.5
SPEED_COMPLIANCE_UNDER_PENALTY_CAP: float = 40.0

# ── LaneCompliance layer (T-CAP-MULTILANE-HIGHWAY Phase 0, 2026-11-08) ──────────────────────────────
# The eighth layer, defined BEFORE the lane-change behaviour exists (the SpeedCompliance lesson): was the car in the lane
# it was supposed to be in (control/target_lane_index, written by the behaviour layer from Phase 3), did each lane change
# complete within LANE_CHANGE_T_MAX_S and hold LANE_CHANGE_HOLD_S, was it comfortable (lateral jerk on a uniform grid), did
# the car ever leave its target lane without intent. ABSENT (seven-layer weights unchanged) on every recording without the
# target-lane field — every existing recording scores identically; tools/lane_compliance.py reports what it WOULD score
# with target = the configured ego lane. Targets from ROADMAP Phase 4 (success ≥ 95 %, time-in-target ≥ 95 %, jerk ≤ 6.0).
LANE_COMPLIANCE_LAYER_ENABLED: bool    = True
LANE_COMPLIANCE_WEIGHT: float          = 0.08    # the other seven layers scale by (1 − this), as SpeedCompliance did
LANE_TARGET_FIELD: str                 = "control/target_lane_index"
EGO_HALF_WIDTH_M: float                = 0.9     # the car's half-width: in-lane = |cross-track to the target centre| ≤ lane half-width − this
LANE_TIME_IN_TARGET_FREE_FRAC: float   = 0.95    # fraction of eligible time in the target lane that is free
LANE_TIME_IN_TARGET_EXCLUDES_MANOEUVRE: str = "successful_changes"   # 2026-11-14 (Phase 4): the frames of a SUCCESSFUL change — commit → in-lane-and-held — are the
                                                 # manoeuvre, not non-compliance, and leave the time-in-target fraction; "legacy" counts them (the 5 % free fraction
                                                 # was sized for ONE 5.6 s change per 90 s run: a second change — the keep-right return — failed the layer by construction)
LANE_TIME_IN_TARGET_PENALTY_PER_PCT: float = 2.0
LANE_TIME_IN_TARGET_PENALTY_CAP: float = 60.0
LANE_CHANGE_T_MAX_S: float             = 6.0     # a change not completed within this is failed
LANE_CHANGE_HOLD_S: float              = 2.0     # success = in the target lane and held this long
LANE_CHANGE_FAIL_PENALTY: float        = 15.0    # per failed / aborted change (soft-capped)
LANE_CHANGE_RUN_END_CENSORING: str     = "incomplete"   # 2026-11-17 (T-LANE-CHANGE-RUN-END-CENSORED): a change whose success is still REACHABLE on the
                                                 # recording's last frame (the run ends before T_MAX, or the car entered the lane in time and its hold is unbroken)
                                                 # is right-censored — `incomplete`: unscored, its frames out of time-in-target. "failed" = legacy (the default
                                                 # outcome; L3d 173132 FAILed 0.04 s short of its 2.0 s hold at the 90 s run end)
LANE_CHANGE_ABORT_SCORING: str          = "justified_unpenalised"   # 2026-11-14 (Phase 4): an abort the planner recorded as `aborted_follower` / `aborted_leader`
                                                 # (its safety term failed mid-change) is correct behaviour — not penalised, and the reference's return to the origin
                                                 # lane is not a change; "legacy" penalises every abort and counted the return as a success (L3 read 57.2 with the car
                                                 # doing exactly the right thing)
LANE_CHANGE_FAIL_PENALTY_CAP: float    = 45.0
LANE_CHANGE_ABORT_WINDOW_SCORING: str = "safety"   # 2026-11-14 (T-LANE-CHANGE-ABORT-REACHABLE-SET): a JUSTIFIED abort's window (and its return) is an EVASIVE manoeuvre —
                                                 # it leaves the comfort term (lateral accel p95 is a PLANNED-manoeuvre quantity; the arrest is designed to 1.5 m/s²) and
                                                 # is judged on safety: the car's body beyond the ORIGIN lane's in-band for ≥ 3 frames after the abort = an abort crossing
                                                 # (the unintended-crossing penalty). "comfort" = legacy (every manoeuvre window in the comfort term, no crossing test inside it)
POSE_RATE_TIME_BASE: str = "physics_step"    # 2026-12-01 (T-LC-OVERHEAD-RULER-POSE-CLOCK): the clock a POSE-derived lane-change rate is formed on. The stamp is
                                                 # the RENDER frame's Time.time; the pose is the rigidbody at the last 20 ms physics step = 0.02·floor(stamp / 0.02),
                                                 # up to 20 ms older by an amount that changes every frame. On the stamp a car exactly on its path read a median +0.07, up to +0.23
                                                 # m/s² over the path's own p95 (C1 awake return 1.045 → 0.833). The car's offset is re-timed where the recording shows
                                                 # whole steps on that grid (tools/pose_clock.py); the commanded path stays on the stamp. "render_stamp" = legacy
LANE_CHANGE_LATERAL_ACCEL_P95_MAX: float = 1.5   # scored comfort term: lateral accel p95 during a change (10 Hz grid, 0.5 s smoothing);
                                                 # a 3.6 m cosine change over 4 s peaks at 1.1 m/s² (A/2·(π/T)²); ISO 2631 comfort ≈ 1.5
LANE_LATERAL_ACCEL_PENALTY_PER_MPS2: float = 10.0
LANE_LATERAL_ACCEL_PENALTY_CAP: float  = 30.0
LANE_CHANGE_LATERAL_JERK_P95_MAX: float = 6.0    # REPORT-ONLY until an IMU-grade lateral signal is recorded (Phase 1): a third derivative
                                                 # of a 28 Hz sampled position with mm quantisation and clock jitter is noise (synthetic 3.6 m / 4 s
                                                 # change: closed form 0.87 m/s³, measured 41 on the first attempt)
LANE_UNINTENDED_CROSSING_PENALTY: float = 10.0   # per ≥ 3-frame excursion out of the target lane with the target unchanged
LANE_UNINTENDED_CROSSING_PENALTY_CAP: float = 40.0
LANE_CHANGE_MIN_GAP_M: float           = 8.0     # reserved: IDM s0 + one car; scored from every actor once Phase 1 records them
# Phase 3 (2026-11-12): during a COMMANDED lane change the Trajectory layer's at-car lateral error and the out-of-lane mask read the
# car vs the commanded reference path (control/lane_reference_cross_track_m) inside the manoeuvre window (change → T_MAX + HOLD +
# pad), not vs the new lane's centre (a 3.6 m excursion for ~4 s would read as ~0.5 m RMSE on a 60 s run — a deduction for doing what
# was asked). The controller's path-tracking error is STILL scored; the reference is GT-verified by lint lane_reference_identity
# outside windows and lane_change_reference_replay inside. Identity on every recording without a target change. "lane_centre" =
# kill-switch (the raw Unity field everywhere). tools/lane_change_analysis.py::scored_at_car_series; routed through scoring_frames.
LATERAL_ERROR_LANE_CHANGE_MODE: str    = "planner_reference"   # "planner_reference" | "lane_centre"
LANE_CHANGE_SCORING_WINDOW_PAD_S: float = 1.0
# T-METRIC-SI-RATE-LIMIT-BYPASSED-PIPELINE (2026-11-13): SignalIntegrity's "Rate Limit Saturation Rate (curves)" used to read
# trajectory/diag_ref_x_rate_limit_active on every frame — the TRAJECTORY layer's rate limiter on the PERCEPTION reference point's x, a
# quantity no LMPC / Stanley command passes through (control/pp_pipeline_bypass_active 1 on ~98 % of frames). On the 2026-11-12 lane-change
# gate the CV detector pairs the middle lane's dashed dividers wrongly, that limiter saturated on 47 % of the run, and the deduction read
# −20 on every lane-change run (the only runs with |κ_ref| > 0.0005 "approach" frames on a straight highway) while the LMPC's own limiter
# (control/mpc_rate_limiter_active) was 0 %. "active_writer": the flag is the PP pipeline's on frames it owns (bypass 0 or no bypass field),
# the LMPC's on bypassed LMPC frames, 0 on Stanley frames (its slew limiter has no saturation flag — report-only). Identity on every golden
# (ref_x saturation 0.0 % on their approach frames). "trajectory_ref_x" = kill-switch. tools/drive_summary_core.resolve_rate_limit_saturation_flag;
# routed through scoring_frames. The seventh scorer-frame defect (feedback_verify_metric_frame_before_tuning, instance 21).
SIGNAL_INTEGRITY_RATE_LIMIT_SOURCE: str = "active_writer"   # "active_writer" | "trajectory_ref_x"
# Heading-gate provenance: only a fully selected, nonfallback LMPC with explicit
# finite direct heading feedback proves the PP heading gate was bypassed.
# Missing/partial/transition evidence keeps the original PP gate. Thresholds stay.
SIGNAL_INTEGRITY_HEADING_SOURCE: str = "active_writer"  # rollback: "trajectory_heading_gate"
# Reference for the Perception "instability" variance (2026-11-17, T-METRIC-PERCEPTION-STABILITY-FRAME). The legacy term took the
# whole-run variance of the perceived lane centre in the VEHICLE frame at the lookahead, which moves ~½·Ld²·κ on a curve
# whether or not the detector is right: the GT lines themselves scored the same −6.0 on hairpin_15 (0.545 m² vs perception
# 0.872), and the 10-05 hairpin golden (Trajectory 51) scored 0.031. "gt_residual" takes the variance of (perception − GT
# lane lines, same lookahead) about the mean of each stretch between lane-change manoeuvres (windows excluded — on the
# 3-lane track the perceived pair is not the GT lane and the two change identity at different instants). Thresholds
# unchanged. "vehicle_frame" = kill-switch. tools/drive_summary_core.perception_stability_variances; routed through
# scoring_frames. feedback_verify_metric_frame_before_tuning, instance 26.
PERCEPTION_STABILITY_REFERENCE: str = "gt_residual"        # "gt_residual" | "vehicle_frame"
PERCEPTION_STABILITY_MIN_FRAMES: int = 10                  # valid frames a run (and a stretch) needs — the legacy floor

# T-METRIC-PERCEPTION-DETECTION-PROXY (2026-12-05). Pool replay: 589 readable
# recordings, all other layers identical; six goldens unchanged. One pre-existing
# corrupt HDF5 is explicitly excluded. Kill-switches restore the old ruler.
PERCEPTION_DETECTION_BASIS: str = "lane_pair"              # "lane_pair" | "line_count"
PERCEPTION_ACCURACY_SCORING: bool = True
PERCEPTION_ACCURACY_MIN_FRAMES: int = 50
PERCEPTION_ACCURACY_CENTRE_FREE_M: float = 0.15
PERCEPTION_ACCURACY_WIDTH_FREE_M: float = 0.25
PERCEPTION_ACCURACY_CENTRE_ZERO_LANE_FRACTION: float = 0.5
PERCEPTION_ACCURACY_WIDTH_ZERO_LANE_FRACTION: float = 1.0
# ACC engage/disengage toggling (the H8 Night-58 mechanism: 27 edges in 120 s via out_of_cone
# dropouts). Measured over the whole run, not ACC-active frames — a dropout removes itself from the
# active mask, which is exactly why no other term saw it. Healthy pool 0–1 edges/min; hunting runs
# 13.5–24/min. Free band = one engage + one disengage per minute.
ACC_SCORE_ENGAGE_EDGES_FREE_PER_MIN: float = 2.0
ACC_SCORE_ENGAGE_EDGE_PENALTY_PER_UNIT: float = 2.0   # pts per excess edge/min (soft-capped)
ACC_SCORE_ENGAGE_EDGE_PENALTY_CAP: float = 30.0
# IDM equilibrium gap s* / sqrt(1 − (v/v0)^4) diverges as the ego nears its free-flow speed, so a
# 145 m catch-up gap can read "converged" (H8: converged_at 0.5 s). Frames whose EQ exceeds this
# multiple of the target gap carry no usable equilibrium and are excluded from the convergence mask.
ACC_POST_CONV_EQ_MAX_OVER_TARGET: float = 3.0

# Activity floor — below this the run has too few ACC frames to score meaningfully.
ACC_SCORE_MIN_ACTIVE_FRAMES: int       = 30     # frames; if fewer ACC-active, score is None

# ── ACC emergency-state comfort exemptions (acc-idm-accel-plumbing.md) ───────
# When ACC state ∈ EMERGENCY_ACC_STATES, the controller is authorized to apply
# up to IDM's floor (-12 m/s²) to prevent collision. Nominal comfort gates
# (3.0 m/s², 6.0 m/s³) would mis-score this legitimate response as a
# catastrophic comfort violation. These looser variants apply ONLY within
# emergency-state frames; nominal driving still uses the base gates.
#
# Infrastructure only — consumers (drive_summary_core, triage_engine) wire
# the exemption in Commit B (activation). Keeping constants unconsumed in
# Commit A preserves zero-behavior-change for the scoring regression suite.
EMERGENCY_ACC_STATES: frozenset[str] = frozenset({
    "EMERGENCY_BRAKE", "TTC_ESTOP", "COLLAPSED_GAP_STOP",
})
ACCEL_P95_EMERGENCY_GATE_MPS2: float = 12.0  # matches IDM -12 m/s² saturation floor
JERK_P95_EMERGENCY_GATE_MPS3: float = 12.0   # 2× nominal (6.0) for brake-onset transient
ACC_JERK_P95_EMERGENCY_GATE_MPS3: float = 15.0  # 2.5× nominal follow-mode (6.0 on the uniform grid, 2026-11-03; was 37.5 / 10.0)


def is_emergency_acc_state(state_code: "str | None") -> bool:
    """Return True when state authorizes emergency-decel comfort exemption.

    Consumers (drive_summary_core, triage_engine) apply looser jerk/accel
    gates to frames where this returns True. The three exempt states
    correspond to controller modes where collision avoidance takes
    precedence over comfort (EMERGENCY_BRAKE, TTC_ESTOP,
    COLLAPSED_GAP_STOP). Any other state (CUTOUT, ACC_ACTIVE, DISABLED,
    empty string, None) returns False and stays on nominal gates.
    """
    if state_code is None:
        return False
    return str(state_code).strip() in EMERGENCY_ACC_STATES

# ── Steering profile reversal ────────────────────────────────────────────────
PROFILE_REVERSAL_URGENCY_HIGH: float = 0.8      # — urgency above this = "high urgency" event
PROFILE_REVERSAL_TRACKING_ERROR_M: float = 0.10  # m — post-reversal steering error threshold

# ── Oscillation amplitude growth ─────────────────────────────────────────────
OSCILLATION_AMPLITUDE_GROWTH_THRESHOLD_MPS: float = 0.001  # m/s — RMS growth slope below this is benign
OSCILLATION_AMPLITUDE_GROWTH_SCALE: float = 5000.0         # penalty per unit slope (0.001→0, 0.003→10)
OSCILLATION_AMPLITUDE_GROWTH_MAX_PENALTY: float = 15.0     # max points deducted in Control layer
# Which frames the growth slope is fitted on (T-METRIC-OSC-GROWTH-END-WINDOW, 2026-11-09).
#   "stationary"      — the scored (at-car) error, 2-s windows that sit on ONE operating point (map curvature constant
#                       within DKAPPA and speed constant within ACCEL over the window ± SETTLE), demeaned per window so
#                       the arc tracking bias is not an "amplitude"; growth = pooled slope within each stationary stretch
#                       of >= MIN_WINDOWS whose envelope rises monotonically (Spearman rho >= RHO_MIN). Arcs count.
#   "legacy_straight" — kill-switch: the 2026-04 metric (control/mpc_e_lat — the LOOKAHEAD quantity — on MPC frames,
#                       straight-only windows by curvature_map_abs < 0.003, one regression across every straight of the
#                       run). It scored the end-of-run arc phase and the launch ramp, and was blind to the growing 0.5 Hz
#                       LMPC oscillation on sweeping_highway's and hill_highway's constant-radius arcs.
OSCILLATION_GROWTH_WINDOWS: str = "stationary"
OSCILLATION_GROWTH_EXCLUDE_MANOEUVRES: bool = True   # 2026-11-14 (T-METRIC-OSC-GROWTH-LANE-CHANGE-WINDOW): the stationary windows exclude lane-change manoeuvre frames
                                                     # (lane_change_analysis.window_mask ± the settle margin) — an abort swing inside a κ-0 straight read as a GROWING envelope
                                                     # (L3 −0.7 / −3.0 Control on every run). False = legacy. Identity on every recording without a lane change.
OSCILLATION_STATIONARY_KAPPA_SIGN: str = "signed"   # "signed" | "abs" — 2026-11-17 (T-METRIC-OSC-GROWTH-KAPPA-SIGN): the stationarity test reads the SIGNED curvature
                                                     # (curvature_map_abs × sign of ground_truth/path_curvature). On |κ| an S reversal at equal radius (s_loop +R40 → −R40) is
                                                     # "one operating point", and its reversal transient read as a rising envelope: ρ 0.66–0.69 on every 0.10 g run, 0.70 → −15
                                                     # Control on 20261117_103735. "abs" = legacy; identity when the GT field has no negative sample. The sign inherits that field's
                                                     # frame: a legacy-player grade artefact on an arc reads as a reversal and can only REMOVE windows (none on the hill goldens).
OSCILLATION_STATIONARY_SETTLE_S: float = 3.0        # s   — margin either side of a window with no change of operating point
                                                    #       (hill 132650's arc-exit decay still sat inside 2 s)
OSCILLATION_STATIONARY_ACCEL_MPS2: float = 0.25     # m/s² — |dv/dt| over window ± margin; the launch ramp ends ≈ 11.7 m/s
                                                    #       on every track and 0.5 admitted its 9–11 m/s windows
OSCILLATION_STATIONARY_DKAPPA: float = 0.001        # 1/m — ptp of curvature_map_abs over window ± margin (hill's R100 arcs
                                                    #       read 0.0099–0.0100; clothoids and exits are excluded)
OSCILLATION_GROWTH_MIN_WINDOWS: int = 5             # —   a stretch of >= 5 consecutive windows (>= 6 s) is scorable
OSCILLATION_GROWTH_MONOTONE_RHO_MIN: float = 0.7    # —   Spearman rho(time, envelope); a burst that recovers (s_loop R40
                                                    #       132536: 0.08→0.75→0.18 m, rho 0.57) is a disturbance, not growth
OSCILLATION_GROWTH_AMPLITUDE_FLOOR_M: float = 0.010  # m — 2026-11-21 (T-METRIC-OSC-GROWTH-AMPLITUDE): a stretch is GROWING only when its LAST window's envelope is at least this.
                                                     # The rank test reads a trend and never its size: three I-79 corridor runs were flagged on envelopes ending at 2.6–3.6 mm
                                                     # (hill_g2 2.1, hill_highway 7.4). Pool-wide it clears 41 labels ending at <= 7.4 mm and keeps 31 ending at >= 10.8 mm (every pinned grower >= 19.9). 10 mm RMS at ~1 Hz is ~0.39 m/s²
                                                     # RMS lateral accel (ISO 2631's 0.315 comfort line) and is the LMPC oracle's own floor. 0.0 = legacy (no floor).
OSCILLATION_GROWTH_END_RATIO_MIN: float = 0.0        # — 2026-11-21, NOT PROMOTED (candidate 10.0): a scorable stretch whose last window is its maximum, >= the floor and >= this ×
                                                     # the median of its earlier windows is DIVERGING (and GROWING) whatever its rho, scored on max(pooled slope, its slope over
                                                     # the last MIN_WINDOWS windows). At 10.0 it catches six 18 m/s runs the rank rule scores 0 (rho −0.23 … 0.55, end ratio
                                                     # 16.6–76.5; every other scorable stretch in the pool <= 8.6) and nothing else — but it reads the window GRID's last window,
                                                     # and the grid drops up to 1 s of a stretch's tail: a 6×/s divergence over the last 2 s is seen at 3 of 20 window phases.
                                                     # Stays 0.0 (off; needs the floor > 0) until the tail is read on a window anchored at the stretch END (T-METRIC-OSC-GROWTH-END-ANCHOR).

# ── Inter-frame control extrapolation ─────────────────────────────────────────
INTERFRAME_STALE_GT_THRESHOLD_MS: float = 50.0     # ms — skip inter-frame if GT older than this
INTERFRAME_E_LAT_DIVERGENCE_THRESHOLD_M: float = 0.2  # m — flag if inter-frame e_lat diverges from camera
INTERFRAME_MAX_UPDATES_PER_CYCLE: int = 3          # max inter-frame updates between camera frames

# ── L_eff online wheelbase estimation ───────────────────────────────────────
LEFF_NOMINAL_M: float = 2.5                  # m  — kinematic wheelbase (no adaptation)
LEFF_BOUNDS_MIN_M: float = 1.5               # m  — hard safety clamp (60% of nominal)
LEFF_BOUNDS_MAX_M: float = 8.0               # m  — hard safety clamp (320% of nominal; high due to actuator delay)
LEFF_EXCITATION_THRESHOLD: float = 0.01      # —  — min |v·δ·δ_max·dt| per frame for RLS update

# ── Dynamic bicycle model / tire estimation ────────────────────────────────
TIRE_CF_NOMINAL: float = 40000.0              # N/rad — front cornering stiffness nominal
TIRE_CR_NOMINAL: float = 40000.0              # N/rad — rear cornering stiffness nominal
TIRE_CF_BOUNDS_MIN: float = 15000.0           # N/rad — hard lower safety clamp
TIRE_CF_BOUNDS_MAX: float = 80000.0           # N/rad — hard upper safety clamp
TIRE_CR_BOUNDS_MIN: float = 15000.0           # N/rad — hard lower safety clamp
TIRE_CR_BOUNDS_MAX: float = 80000.0           # N/rad — hard upper safety clamp
TIRE_SLIP_ANGLE_LINEAR_MAX_RAD: float = 0.087 # rad (~5°) — linear tire region limit
TIRE_SLIP_ANGLE_SATURATION_RAD: float = 0.15  # rad (~8.6°) — saturation onset
TIRE_EKF_INNOVATION_P95_GATE: float = 0.05    # rad/s — yaw rate innovation P95 gate
TIRE_EKF_INNOVATION_DIVERGENCE: float = 0.15  # rad/s — innovation above this = divergent
TIRE_EKF_IMU_YAW_RATE_P95_GATE: float = 0.30      # rad/s — IMU yaw rate P95 sanity check
TIRE_EKF_IMU_SIGNAL_PRESENCE_GATE: float = 0.95    # min fraction of frames with non-zero IMU
TIRE_UNDERSTEER_GRADIENT_NOMINAL: float = 0.002  # rad/(m/s²) — expected K_us
TIRE_UNDERSTEER_GRADIENT_MAX: float = 0.01    # rad/(m/s²) — anomalous understeer threshold

# ── Vehicle geometry sanity bounds ───────────────────────────────────────────
VEHICLE_LF_MIN_M: float = 0.5                # m — min distance CoG to front axle
VEHICLE_LF_MAX_M: float = 3.0                # m — max distance CoG to front axle
VEHICLE_LR_MIN_M: float = 0.5                # m — min distance CoG to rear axle
VEHICLE_LR_MAX_M: float = 3.0                # m — max distance CoG to rear axle
VEHICLE_MASS_MIN_KG: float = 500.0            # kg — min vehicle mass
VEHICLE_MASS_MAX_KG: float = 5000.0           # kg — max vehicle mass
VEHICLE_IZ_MIN_KGMM: float = 200.0           # kg*m² — min yaw inertia
VEHICLE_IZ_MAX_KGMM: float = 10000.0         # kg*m² — max yaw inertia
GEOMETRY_OVERRIDE_FRAME_DEADLINE: int = 30    # frames — must receive Unity params within this

# ── Blind perception gates ────────────────────────────────────────────────────
PERCEPTION_BLIND_RATE_GATE: float = 0.05       # —     — max fraction of frames with no lane detection
PERCEPTION_BLIND_CONSECUTIVE_GATE: int = 5     # frames — consecutive no-detection before blind flag
PERCEPTION_BLIND_PENALTY_MAX: float = 25.0     # pts   — max perception layer deduction for blind

# ── Benign stale reasons ─────────────────────────────────────────────────────
BENIGN_STALE_REASONS: frozenset[str] = frozenset({"left_lane_low_visibility"})

# ── Convenience dict matching conftest shape ─────────────────────────────────
COMFORT_GATES: dict[str, float] = {
    "accel_p95_filtered_max":  ACCEL_P95_GATE_MPS2,
    "commanded_jerk_p95_max":  JERK_P95_GATE_MPS3,
    "lateral_p95_max":         LATERAL_P95_GATE_M,
    "centered_pct_min":        CENTERED_PCT_MIN,
    "out_of_lane_events_max":  0,
    "emergency_stops_max":     0,
    "steering_jerk_max_max":   STEERING_JERK_GATE,
}
