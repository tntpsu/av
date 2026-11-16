# AV Stack — Claude Code Instructions

## Project Overview

Autonomous vehicle pipeline running inside a **Unity 2021.3 LTS** simulation.
Handles perception, trajectory planning, and vehicle control for lane-keeping.
Research/development system — not production safety-critical.

**Stage:** Stage 2 — Robustness, Infrastructure & Speed Expansion (active)
**Current milestone:** S2-M1 complete — automated comfort-gate CI
**Last hand-written commit:** 2026-05-06 (`8e95382`). Since then the repo has run
nightly automation only. Confirm this line is still accurate before relying on it.

---

## Agent Protocol

Before starting any work session, read the agent docs:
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
repeating it — on 2026-09-07 `sweep_report.txt` opened with "newest recording is
2026-08-15 (23 days old)" when the newest was that morning (its conclusion was
right for its own six tracks; its stated evidence was not). Critically: if the
newest recording *for a given track* is more than a few days old, that sweep is
re-analyzing frozen recordings — its scores in `data/reports/sweep_report.txt`
or `acc_sweep_report.txt` are historical, and a nightly "delta" is a baseline
change, not a system change. Say so explicitly rather than reporting it as live.

After completing work, update the relevant `docs/agent/*.md` files — including
their `**Last updated:**` line. That line holds the current entry plus ONE
`Previous:` — drop the older one when you add yours (it had chained 17 entries,
13 KB per file, by 2026-11-16; the history is in the sections below it and in git).
Read it with `sed -n 3p <file> | cut -c1-300`.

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
| `perception/inference.py` | 489 | Lane detection. CV fallback is de facto active path. |
| `bridge/server.py` | — | FastAPI Unity↔Python bridge. |
| `data/recorder.py` | — | Async HDF5 recording. |
| `tools/scoring_registry.py` | ~60 | Single source of truth for 25+ scoring thresholds. Update here, not in consumers. |
| `av_stack/lane_model.py` | ~110 | The reference lane as a Python object (T-CAP-MULTILANE-HIGHWAY Phase 2). Both LMPC writers read `_lane_reference_cross_track`; a lane change is this reference moving. |
| `behavior/lane_change.py` | ~330 | The behaviour layer (Phase 3): MOBIL on the production IDM decides the target lane; kill-switched by `behavior.lane_change.enabled`. |
| `av_stack/lane_change_reference.py` | ~190 | The lane-change reference PATH in distance travelled — offset, heading AND curvature to every lateral writer. Never parameterise it in time. |

---

## Active Control Configuration

- **Lateral mode:** LMPC default; **Stanley on tight curves** (map κ ≥ 0.015, PROMOTED 2026-10-16, option B); Pure Pursuit is the solver-failure fallback only; low-speed Stanley < 2 m/s
- **PID pipeline:** Bypassed in PP mode (S1-M35)
- **Target speed:** 12.0 m/s
- **Speed owner (PROMOTED 2026-10-18, T-SPEED-OWNER-CONSOLIDATION P2):** `trajectory.speed_owner_mode: unified_profile` at
  `lateral_accel_budget_g: 0.10` (0.08 until 2026-11-11 00:20; `config/exp_ab_budget_0_08.yaml` = kill-switch) — the velocity profile is the only curve-speed owner; comfort governor, curve preview, horizon
  guardrail, curve cap, the 7 m/s curve-intent guardrail and the −0.2 planner bias are retired (`legacy_chain` is the kill-switch).
  Behaviour-preserving at 0.08 g (±0.4 overall on all six tracks, hill Control 94 → 100). **Step 0.10 g PROMOTED 2026-11-11** after the
  LMPC re-base and the 11-07 outer loop: hill SpeedCompliance 89.9 → 100 (all layers ≥ 95, 99.6 ×5 both regimes, R100 arcs decaying at 9.9 m/s),
  s_loop 95.3 → 97.7 (SpeedCompliance 56 → 87, Trajectory 96.1–96.3), hairpin / mixed unchanged. **Do not step to 0.12 g** until T-STANLEY-ERROR-VS-SPEED
  (Stanley R40/R13 error ∝ v²: s_loop Trajectory predicted 94.5 at 6.86 m/s) and a hill margin probe at 10.85 m/s (T-LMPC-SPEED-MARGIN-DESIGN: the
  sign-contract harness put today's loop's cliff at 9.3 m/s, Unity holds 9.9 — the harness ranks loops, it does not measure margin). Certify every
  budget step in Unity in BOTH cadence regimes. Owner per frame: `control/speed_owner_binding`. See architecture.md "Speed owner".
- **LMPC plant gain model (landed 2026-10-21, kill-switched OFF):** `trajectory.mpc.mpc_plant_gain_model: kinematic` —
  `understeer_gain` puts L_eff(v) = L + K_us·v² (K_us from the sysid stiffnesses) into the model's heading row. Do NOT enable it:
  the Phase 0.5 oracle gate failed at the recorded rate limit (0.044–0.08; journal #70) because today's q_lat/r_steer were tuned
  around the wrong model. Enable only after T-LMPC-LOOP-DESIGN-CORRECT-MODEL passes its oracle gate. In a 2DOF MPC the steady
  state is the model's, not the feedforward's — see `tests/test_mpc_plant_gain_model.py`.
- **LMPC actuator-lag model UNGATED (PROMOTED 2026-11-09, T-LMPC-ARC-OSCILLATION-GROWTH-R100):** `trajectory.mpc.mpc_actuator_speed_gate_mps: 0.0` —
  ONE actuator-augmented QP at every speed. The 10-12 gate (actuator above 9.0 ± 0.5 m/s, kinematic below) landed the same day the 0.08 g budget put
  hill's R100 arcs at 8.86 m/s — inside the band — so the QP that drove an arc was the entry braking's choice: on the 11-08 runs the kinematic solver
  (κ-scheduled q_lat 1.9) grew a 0.5 Hz oscillation on 5 of 8 arcs (Control 85–100 run to run), the actuator solver on 0 of 6. A/B 20 runs in both
  cadence regimes: ungated hill Control 100 ×7, no regression elsewhere. `9.0` = kill-switch (two-solver dispatch; overlay
  `config/exp_ab_lmpc_gate_9.yaml`). Per-frame solver state is recorded (`control/mpc_actuator_model_active`, `control/mpc_q_lat_effective`); lint
  `lmpc_solver_dispatch` WARNs when LMPC frames dwell inside any gate band or the structure switches on an arc. Known cost: the actuator solver holds
  hill's arcs −0.08 m inside under the nightly cadence (0 … −0.045 awake) — **measured 2026-11-10 (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3):**
  the camera-frame writer's `mpc_e_lat` = e_car + Ld·sin ψ − ½Ld²κ (Unity's lookahead field, Ld 6.0; a 0.157 m constant on R100) while the
  inter-frame writer steers to e_car, and the car settles at −(camera hold fraction)·0.157 — a function of the cadence regime (camera-only
  arm −0.163 in both). One at-car reference for both writers (`mpc_e_lat_reference_mode: at_car_gt_legacy`, cost off; overlay
  `config/exp_ab_at_car_no_preview.yaml`) makes the writers agree and leaves the MODEL's load (hill +0.02 asleep / +0.03…+0.075 awake,
  mixed R200 −0.10, sweeping R300 +0.06, Control 100) — NOT promoted (missed its ±0.03 m gate awake by 0.01–0.045); the preview as a
  COST (`mpc_lookahead_cost_enabled`) collapses the QP's gain on e_car and is rejected. `mpc_actuator_gain_ratio` 0.78 is wheel ÷ camera
  command (the actuator's DC gain is 1.0), NOT a tuning knob. Read analyze §3's `ref_gap=` / lint `lmpc_writer_reference_gap` before any
  lateral steady offset (`tools/lmpc_writers.py`). **Superseded the same evening — see the next bullet (items 1–3 PROMOTED).** A speed
  threshold between two controller structures must be re-checked against every track's profile speed whenever a speed owner moves
  (`feedback_gate_band_on_operating_point`).
- **LMPC command interface + plant model + one reference (PROMOTED 2026-11-10 21:30, T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–3):**
  `trajectory.mpc.mpc_output_units: speed_map` — the QP's normalised command (units of its max-steer-at-speed = Unity's `maxSteerAtSpeedDeg`) is
  Unity's input, clipped to ±`control.lateral.max_steering`; BOTH LMPC writers used to multiply it by that 0.7 (`normalized_legacy` = kill-switch),
  and `mpc_actuator_gain_ratio` 0.78 (now **1.0**, the plant's DC gain) was that 0.7 × 1.02. `mpc_plant_gain_model: measured_leff`, `mpc_plant_leff_m: 3.6`
  — the plant's steer-to-yaw wheelbase, tan(wheel)/κ on eleven arcs (model + feedforward; `kinematic` = kill-switch, L 2.5).
  `mpc_ff_decomposition_actuator_consistent: true` — the actuator-augmented QP had added δ_ff back to its solution without substituting it into the
  actuator row (zero-error command 1.58× the model's need; the 0.7 cancelled it). `mpc_actuator_state_source: command` — the camera writer fed a
  ~100 ms-stale wheel angle as the actuator state (writers 0.77 apart). `mpc_e_lat_reference_mode: at_car_gt_legacy` — one reference for both writers.
  Unity's road heading is the centred tangent at the car (`GroundTruthReporter.roadHeadingCenteredTangent`, arm `vehicle/road_heading_centered_tangent`;
  the legacy chord sat half a sample behind). Unity 18 runs both regimes: hill arcs −0.006…−0.012 m asleep AND awake (Traj 96.8–97.2 → 99.1–99.2),
  mixed −0.064 (was −0.08…−0.11), sweeping +0.042, H2 99.7, Control 100 everywhere. Weights unchanged (design gain; `tools/lmpc_gain_hold.py` STOP).
  The +0.39° / −0.27° heading bias left on mixed/sweeping's arcs was the body heading's steady SIDESLIP, resolved 23:30 (next bullet). Read analyze §26 "LMPC plant gain" / lint `lmpc_command_interface` (interface ratio,
  implied L_eff vs model, writers' command ratio) before any lateral steady offset; never re-identify an "actuator gain" without tracing the chain
  QP → sent → Unity input → wheel in ONE unit (`tools/lmpc_plant_gain.py`). Overlay `config/exp_ab_lmpc_legacy_interface.yaml` = the legacy set.
- **LMPC heading state = COURSE + explicit lead (PROMOTED 2026-11-13 ~20:30, stage 1c; the body − slow-sideslip state of 2026-11-10 → 11-13 is the kill-switch — history in this bullet):** `trajectory.mpc.mpc_heading_error_source:
  body_minus_slow_slip` — both LMPC writers are driven, through ONE orchestrator helper (`_lmpc_heading_error_rad`), on Unity's body heading minus a
  3 s low-pass of the sideslip (body − course; Unity reports the rigidbody course as `vehicle/course_delta_deg` / `vehicle/body_slip_deg`, player
  rebuilt). The kinematic model's ψ is the COURSE; the body heading carried a steady slip β on arcs (mixed R200 +0.39°, sweeping R300 −0.27°) that
  the QP corrected through K_ψ as a constant error (−(K_ψ/K_e)·β = 0.05 m outside — the residual after the model fixes). **The pure `course` is
  UNSTABLE (mixed 57, H2 awake 49; journal #74):** β's fast part is the yaw lead that damps the loop (β leads steering by 7 frames) — never feed the
  raw course or lower q_heading for this; a slip correction must be low-passed (`mpc_heading_slip_filter_tau_s` 3.0 ≥ 6× the lead). Unity 10 runs
  both regimes: mixed −0.001 (Traj 96.9 → 97.4–97.8), sweeping −0.002 (98.3 → 99.5), hill ±0.01 held, Control 100, lint clean. `body` = kill-switch
  (overlay `config/exp_ab_lmpc_heading_body.yaml`); Stanley and the scorer keep the body heading. Read analyze §26 "LMPC heading state" / lint
  `lmpc_heading_source` (`travel_minus_road_deg` = the GT tangent's own bias, `body_slip_deg`, `qp_heading_minus_course_deg`) before attributing an arc
  offset to a weight. The filed "lane-station" hypothesis (T-GT-ROAD-HEADING-LANE-STATION) was refuted by that measurement (travel − road −0.002°).
  **Steady-sideslip model (PROMOTED 2026-11-12 14:10, `mpc_heading_slip_steady_model: kappa_scheduled`; `none` = kill-switch, overlay `config/exp_ab_heading_slip_legacy.yaml`):** the low-pass alone
  has a 3 s memory of a tight arc's steady slip (hairpin R15 at 4 m/s +5–6°, gone within 1 s of the exit → the state 1.5–2.5° off for ~4 s, the
  LMPC under-corrects the exit, 0.25 m). `kappa_scheduled` subtracts β_ss = κ_GT·(a − b·v²) at once (a 1.714 m, b 0.02239 s² since 2026-11-13 — identified in β/κ space on 17 settled road arcs 3.6–15.0 m/s; the 11-11 pair 1.647 / 0.02034 regressed β itself and under-read every LMPC arc 12–28 %, kill-switch `config/exp_ab_heading_slip_2026_11_12.yaml`; Unity lean gate 11-13 PASS: hill arcs −0.020/−0.015, highway_65 steady p95 0.147 → 0.173° exactly as predicted, hairpin exit 0.40–0.45°, L2 unchanged — the refit moves the lane change 0.5–1 cm, so the lane change stays OFF and its lever is the loop's κ response, T-LMPC-LOOP-GAIN-VS-SPEED; the bicycle form identified on ten
  arcs, rms 0.22°, sign change 9.0 m/s; `tools/lmpc_heading_slip_model.py` re-identifies) and low-passes only the deviation — offline the hairpin
  exit 2.84° → 0.44°; Unity 11-12: hill arcs −0.013…−0.016 / mixed +0.003 / sweeping −0.003 (promoted numbers held, both regimes), hairpin exit state
  0.40° recorded, its straight 0.098 → 0.02 m. Lint `lmpc_heading_source` WARNs on an exit error > 1°. Never lower τ for this. **`course_yaw_lead` (LANDED 2026-11-13 PM, kill-switched, stage 1b of T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING):** the heading state = the course error + an explicit lead T(v)·LP(ψ̇) from the IMU yaw rate (ψ̇ = r − v·κ_ref, T(v) the identified plant's sideslip lead, `control/sideslip_plant.py`) — the damping the body's slip transient supplied by accident, written explicitly; dynamic plant ζ 0.04–0.08 → 0.29–0.44, arcs identical, lane-change overhead 0.31 → 0.14. **Unity gate 2026-11-13 (17 runs): NOT PROMOTED** — H2 / sweeping / highway identical (H2 awake Control has been 100 since 11-10), hill Trajectory 98.4 → 96.6 at the arc ENTRIES (C1 peak 0.065 → 0.25 m), lane-change path error 0.10–0.13 → 0.20–0.23 m with the car's accel unchanged. Two defects: **Unity's `ground_truth/path_curvature` reads −0.004…−0.018 on hill's 5 m grade-transition straights while the map reads 0** (T-GT-PATH-CURVATURE-GRADE-ARTEFACT, P1 — the production slip model turns it into +0.03 steer and a 0.12 m pre-arc drift TODAY; lint `gt_curvature_vs_map` WARNs; read it before any κ-scheduled verdict on hill), and the lead reads the heading-error rate against the AT-CAR reference while the QP pre-steers on its horizon, so it fights the preview. **Stage 1c (2026-11-13 evening, `mpc_heading_lead_reference: path_extrapolated`; `at_car` = the 1b form):** the lead's reference rate is v·κ̄, κ̄ the mean path κ over the next v·T (map horizon + lane-change path) — the heading error extrapolated T ahead against the path T ahead. The filed innovation lead (r − v·tan δ/L_eff) was REFUTED on the dynamic plant (ζ −0.17 / −0.40 at 12 / 14.5 with either sign: a yaw-acceleration term, no derivative content); the extrapolated reference keeps the 1b damping (ζ 0.44 / 0.36 / 0.29), beats both the 1b lead and body_minus_slow_slip at every LMPC entry (R100 at 12 m/s 0.245 / 0.203 → 0.13) and takes the lane-change controller overhead 0.31 → −0.02 with the path error held. Field `control/mpc_heading_lead_kappa_bar`; lint `lmpc_heading_lead` (mean on arcs, pre-steer conflict, κ̄ contract). **Unity gate 2026-11-13 18:13–18:31 (11 runs, both regimes, plan-view player): NOT PROMOTED (STOP rule: an entry peak above the control's).** hill C1 entry peak 0.113–0.162 → 0.037 / 0.062 / 0.037 / 0.109 (better on 4/4) but C2 0.030–0.045 → 0.076 / 0.038 / 0.106 / 0.053 (worse on 3/4); arcs −0.016…−0.023 (control −0.010…−0.015), pre-arc ≤ 0.005, Trajectory 98.4–98.7 (control 98.6–98.8), Control 100; H2 / sweeping / highway identical with every LMPC entry smaller (H2 0.058 → 0.024–0.038, sweeping 0.052 → 0.037, highway 0.030 → 0.020, mixed R200 0.122 → 0.046; Trajectory mixed 98.2); L2 peak path error 0.10–0.13 → 0.065 / 0.069 with car accel p95 0.72–0.81 (control 0.82–0.95), ρ_Unity +0.07 awake / +0.38 asleep, SI 100, lint `lmpc_heading_lead` PASS on 11/11 (0 pre-steer conflict frames, κ̄ contract pass, settled-arc lead +0.02–0.03°). **Mechanism of the C2 regression (frame table 39.5–41.5 s):** the lead extrapolates along the MAP horizon, and the stack's dead-reckoned odometer leads the GT by ≈ 1 % of distance on hill — the map's κ steps sit 0.8 m early at C1 (odo 162), 2.8–3.1 m at the first exit (318), 3.3–3.9 m at C2 (394), 5.0–5.8 m at the second exit (551), identically on the control runs (mixed: −1.2 m at 196, +1.7 at 510) — so at C2 κ̄ reads 0.0100 for 0.3 s before the real arc, the lead adds +1.0…+1.3° of heading state, the QP pre-steers 3 m early and the car overshoots INSIDE (−0.10 m at 40.7 s; the control, whose FF is on the same early map but has no lead, −0.038). The lead is right wherever its reference is aligned (C1, the planner's own lane-change path, H2 / sweeping / highway) and wrong exactly where the map is off. NEW: T-MAP-ODOMETER-LEADS-GT (the FF already lives with it). That evening the odometer WAS corrected (T-MAP-ODOMETER-LEADS-GT, the Frenet denominator) and the re-gate passed: **Unity gate 2 (2026-11-13 19:53–20:04, the stage-1c re-gate ON THE CORRECTED ODOMETER, 7 runs): PASS — PROMOTED ~20:30 (`mpc_heading_error_source: course_yaw_lead`, `mpc_heading_lead_reference: path_extrapolated`; `body_minus_slow_slip` = kill-switch overlay config/exp_ab_heading_body_minus_slow_slip.yaml).** hill ×4 (both regimes): C1 entry peak 0.061 / 0.093 / 0.054 / 0.069, C2 0.086 / 0.089 / 0.058 / 0.093 (body_minus_slow_slip on the same station 0.139–0.143 / 0.118–0.123; the 15:27 legacy-odometer control 0.113–0.162 / 0.030–0.045), arcs −0.015…−0.022, pre-arc ≤ 0.006, Trajectory 98.7–98.8 (vs 98.2–98.3 / 98.6–98.8), Control 100, lint PASS (0 pre-steer conflict frames, κ̄ contract pass, settled-arc lead +0.035°); L2 asleep / awake: peak path error 0.062 / 0.068 (control 0.10–0.13), car accel p95 0.82 / 0.70 (control 0.82–0.95), ρ_Unity +0.15 / +0.09 (control 0.35–0.45), 1/1 changes, SI 100, LaneCompliance 100; H2 awake 99.96, Control 100. First base-config run 20:08 (hill asleep): 99.72, Trajectory 98.8, C1 0.068, C2 0.072, every arm asserted from the snapshot, lint PASS. Stage 2 (re-identify `tracking_overhead_ratio`: the planner still reserves ρ 0.47 for a loop that now adds 0.09–0.15) filed. **Scheduled on the REFERENCE curvature (PROMOTED 2026-11-13, `mpc_heading_slip_curvature_source: reference`; `road_gt` = kill-switch `config/exp_ab_slip_curvature_road_gt.yaml`):** β_ss reads road κ_GT + the lane-change path's κ — the curvature the car DRIVES; bit-exact wherever no planner path is active (highway_65 re-gate: slip κ ≡ GT κ, max |Δ| 0.0). On the straight highway the road's κ is 0 and the 11-12 gate's changes got no slip compensation (0.19–0.35 m ∝ κ_path). Lint `lmpc_heading_source` WARNs "path-arc sideslip unsubtracted"; analyze §29 "tracking vs path" prints e/κ, corr, lag (∝ κ with no lag = heading-state bias, ∝ κ̇ = lag).
- **Lane model (PROMOTED 2026-11-11 13:30, T-CAP-MULTILANE-HIGHWAY Phases 1–2 + Phase G):** `trajectory.lane_reference_source: lane_model` —
  `av_stack/lane_model.py` (road-frame offset − centre offset of the TARGET lane, ONE orchestrator helper for both LMPC writers); `unity_selected` =
  kill-switch (overlay `config/exp_ab_lane_reference_unity_selected.yaml`). Unity identity A/B 11 runs on the rebuilt player: lint
  `lane_reference_identity` 0 bad frames / max |Δ| 0.000 m on six tracks + H2 + H9, H9 `wrong_lane` 100 %, same-player controls within run-to-run
  scatter. Lanes are first-class in the track YAML (`lanes` / `lane_width_m` / `ego_lane`, actor `lane: i`; defaults = 2 × 3.6, ego right) and in
  Unity: N − 1 dashed dividers (two lanes keep the yellow centre line), the SELECTED lane's GT lines = centre ∓ w/2, lane centres / start pose from the
  lane count (N = 2 bit-exact). `tracks/highway_3lane.yml` (10.8 m, 3 × 3.6, ego lane 2) is the worked example: first drive 93.5, sub-millimetre after
  25 s; its deficit is a LAUNCH wobble — the CV perception pairs the wrong lines on dashed dividers and the low-speed lateral writer follows the
  perception reference while the LMPC follows the lane model (T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE, T-PERC-MULTILANE-CV-FALLBACK). On a
  multi-lane track read the perception layer as report-only. `control/target_lane_index` (= ego lane until Phase 3) activated the LaneCompliance
  layer on the 2026-11-11 nightly (overall ≈ 0.92·old + 8 — never compare an overall score across that night). `tools/lane_model_replay.py` is the
  offline identity. See architecture.md "Lane model".
- **Regime crossfade partner (PROMOTED 2026-11-11 evening, T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE):** `control.regime.transition_blend_partner:
  stanley_law` — a regime hand-off blends (1 − w)·partner + w·incoming, and the partner is the LIVE GT-based Stanley law on this frame's state
  (`VehicleController._stanley_command`, one method for the Stanley regime and the partner; the inter-frame writer applies the same blend).
  Legacy `pp_pipeline` (kill-switch, overlay `config/exp_ab_blend_partner_pp.yaml`) blended from the Pure Pursuit pipeline's LIVE command on the
  trajectory's perception reference point: on the first three-lane drive the CV fallback put that point 3.1 m right, PP sat at its 0.70 clip, and
  both launch transitions injected it (1.06 m at 4 s) while the LMPC and Stanley read 0. **Two variants were rejected on the harness the same
  evening** (`tests/test_stanley_tight_curve_contract.py`, an LMPC→Stanley hand-off mid-correction from a 0.5 m offset): the outgoing command
  FROZEN for the window 0.79 m, the previous command replayed 0.64 m, legacy PP 0.50, stanley_law 0.50 — a replayed command cannot see the state
  turning; the partner must be live and read the trusted reference. Unity: highway_3lane launch 0.000 m in both regimes (93.5 → 97.4), every
  two-lane track within scatter, lint 0 FAIL 0 WARN. **Known on mixed:** the regime guard hands LMPC to Stanley 7 s before the R60 arc on the
  PREVIEW curvature and Stanley oscillates ±0.15–0.2 m at 12 m/s on that straight on every arm (T-REGIME-PREVIEW-HANDOFF-TOO-EARLY — resolved 11-12 by the hand-off horizon + the κ-scheduled heading state, next bullets). Fields
  `control/regime_blend_partner_cmd` / `_source` / `regime_blend_incoming_cmd`; lint `regime_transition_partner` (WARN), analyze §25 "Regime
  transitions", `tools/regime_transitions.py`. A crossfade partner must be a party to the switch and LIVE (`feedback_time_multiplexed_writers_one_reference`, instance 3).
- **Regime hand-off horizon (PROMOTED 2026-11-12 14:10, T-REGIME-PREVIEW-HANDOFF-TOO-EARLY):** `control.regime.regime_preview_mode: handoff_horizon` —
  the tight-curve guard previews the max map κ within v·`stanley_handoff_preview_s` (1.6 s = hold 15 + blend 10 frames at 50 ms + Stanley's 0.35 s
  FF preview) from the 50 m map horizon, so Stanley takes over 0.4–0.7 s before every tight arc and the LMPC keeps the straights. Legacy
  `curve_entry_preview` (kill-switch, overlay `config/exp_ab_regime_preview_legacy.yaml`) previewed the reference entry preview's curvature — the
  NEXT curve's κ however far away (mixed: the R60 from 79 m, Stanley on the 12 m/s straight for 7 s at ±0.15–0.2 m; s_loop / hairpin Stanley 99 %
  of the lap). Its first Unity A/B (11-11) failed on hairpin (92.7 → 90.4) because the LMPC then inherited a tight arc's sideslip through its
  heading filter; with the κ-scheduled heading state (previous bullet) the 11-12 gate read hairpin 93.4, s_loop 96.5, mixed 97.9 (legacy 92.7 /
  96.2–96.5 / 97.4), mixed's straight 0.10 → 0.05 m rms. Lint `regime_handoff_lead` WARNs on a hand-off > 3 s before the arc. A hand-off horizon
  is a TIME at the current speed, and a hand-off exposes the INCOMING controller's state — certify the exit side like the entry.
- **Lane change (LANDED 2026-11-12, PROMOTED 2026-11-13 12:30, T-CAP-MULTILANE-HIGHWAY Phase 3):** `behavior.lane_change.enabled: true` — MOBIL on the production
  IDM (`control.acc_controller.idm_acceleration`, one car-following model for the ACC and the lane change) decides the TARGET lane with time hysteresis
  (`confirm_s`, `min_dwell_s`), aborts while on the origin side, and only on a road whose track YAML says `lane_change_permitted: true` (highway_3lane;
  every two-lane two-way track and ACC scenario is unaffected by construction). The change is a reference PATH in DISTANCE TRAVELLED
  (`av_stack/lane_change_reference.py`): offset, heading and curvature to BOTH LMPC writers and Stanley through the orchestrator's one set of helpers;
  length = v_commit × √(5.77·w / remaining budget) from `trajectory.lateral_accel_budget_g` (no second comfort knob). Unity follows the target
  (`currentLane`), the radar accepts a lead in the physical OR the target lane during a change (the ACC keeps the old lead to the divider), and
  the candidate's lane index / speed are reported. Scorer: inside a manoeuvre window the Trajectory at-car error and the OOL mask read the car vs the
  commanded path (`LATERAL_ERROR_LANE_CHANGE_MODE`, identity otherwise). Harness `tests/lane_change_harness.py` (L1–L4, graded by the real
  LaneCompliance scorer). Unity gate: `tracks/scenarios/highway_3lane_l2_pass_slow_lead.yml` with `config/exp_ab_lane_change_on.yaml` + `acc_highway.yaml`,
  both cadence regimes; promote = flip the base to true. **Gate RUN 2026-11-12 18:27–18:49:** 4/4 scored changes succeeded (2.6–2.8 s), 0 collisions,
  lint clean, ACC held the old lead to the divider, controls identical (highway_3lane ON 97.45 / OFF 97.44, H9 `not_permitted`, highway_65 identity) —
  but lateral accel p95 1.46–1.68 vs the 1.5 gate and a rate-limiter saturation deduction: the LMPC lags the moving reference (0.19–0.35 m) and
  corrects hard; a path PREVIEW was filed (T-LANE-CHANGE-PATH-PREVIEW) — **REFUTED 2026-11-13 by measurement:** the camera writer already previews the path's κ; the error is a κ-PROPORTIONAL OFFSET (corr(e, κ_path) 0.9, 41–54 m per 1/m, lag 0.05 s) from the steady-sideslip model scheduled on the ROAD's κ (0 on the straight) while the body slipped 1.0° ∝ κ_path — through K_ψ/K_e (10.8 m/rad at 14.5 m/s) that is the 0.19–0.35 m; `trajectory.mpc.mpc_heading_slip_curvature_source: reference` (road + path κ; `road_gt` = kill-switch, bit-exact when idle) landed with a harness reproducer (0.33 m → 0.15–0.20); and the SignalIntegrity −20 read the trajectory layer's PERCEPTION-reference limiter on LMPC-owned frames (`SIGNAL_INTEGRITY_RATE_LIMIT_SOURCE: active_writer`, goldens identity). **Re-gate 2026-11-13 06:20–06:35 (7 runs):** 5/5 changes succeed, SI 100 on every run, the slip model subtracts 0.70° following the path, peak error 0.16–0.23 m (was 0.26–0.35), accel p95 asleep 1.26 / 1.49 / 1.53, awake 1.33 / 1.39 (was 1.64–1.68 / 1.46); `reference` PROMOTED (bit-exact on highway_65: slip κ ≡ GT κ); the lane change STAYS OFF — one asleep run 0.03 over the gate; the bicycle slip fit misses 22–29 % at 14.5 m/s (T-LMPC-SLIP-MODEL-REFIT-HIGH-SPEED next), the loop's own κ response at that speed is 0.14 m (T-LMPC-LOOP-GAIN-VS-SPEED). **Then (11-13 09:00–12:00) the refit landed (constants 1.714 / 0.02239; 0.5–1 cm on the change), the loop-gain premise was REFUTED (cmd0 ≡ FF at every speed; no schedule arm moves the error), the reference-preview premise was REFUTED (the Frenet κ(s) horizon IS the preview), and the remaining 0.16–0.23 m / +0.4–0.5 m/s² was DECOMPOSED: the slip TRANSIENT the heading state carries commands 0.47–0.62 m/s² through K_ψ on every run (= the accel excess) and is also the loop's damping — the lane change waits for T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING (an architecture item), not for tuning.** **PROMOTED 2026-11-13 12:30 (`behavior.lane_change.enabled: true`, T-LANE-CHANGE-TRACKING-OVERHEAD-RESERVE):** the path is sized for the CAR's budget, a_path = a_rem / (1 + ρ) with `tracking_overhead_ratio` 0.47 the IDENTIFIED controller overhead (the planner had assumed perfect tracking and the car ran 1.4× its budget); 5.58 s / 84 m at 15 m/s; Unity 7 runs: 5/5 changes at accel p95 0.82–0.95, peak path error 0.10–0.13, SI 100, LaneCompliance 100, controls identical. `false` = kill-switch `config/exp_ab_lane_change_off.yaml`; ρ 0 = `exp_ab_lane_change_overhead_ratio_0.yaml`. Re-identify ρ after any lateral-loop change. **Stage 2 — ρ RE-IDENTIFIED 2026-11-13 ~21:20 on the promoted course-lead loop (T-LANE-CHANGE-OVERHEAD-REIDENTIFY): `tracking_overhead_ratio` 0.47 → 0.35.** ONE definition (`tools/lane_change_analysis.tracking_overhead`): car accel p95 ÷ path accel p95 − 1 over the `changing` frames on the 10 Hz grid; ten L2 runs, five per cadence regime — asleep 0.27 / 0.30 / 0.24 / 0.09 / 0.15, awake 0.13 / 0.13 / 0.19 / 0.12 / 0.27; the constant = the max of the worse regime rounded UP to 0.05 (the 12:30 median had under-reserved one run: car 0.968 vs the 0.95 bar). T 5.57 → 5.34 s / 84 → 80 m at 15 m/s; predicted car p95 on the worst recorded run 0.91. Lint `lane_change_decision_contract` now WARNs when the car exceeds the a_rem the path was sized for or ρ_measured > ρ_planner + 0.10; analyze §29 prints the measured overhead per change. The window definition moves ρ by ±0.1 (the gate scripts' path-arc window read 0.07–0.38 on the same runs) — quote it with the number. Kill-switch `config/exp_ab_lane_change_overhead_ratio_0_47.yaml`. **Unity gate 2026-11-13 21:23–21:36 (ρ 0.35, base config): PASS — PROMOTED.** L2 ×3 asleep + ×2 awake: 5/5 changes succeed in 5.35 s (predicted 5.34), car accel p95 0.897 / 0.822 / 0.829 / 0.889 / 0.793 ≤ 0.95 (path p95 0.69–0.70; ρ_measured +0.29 / +0.19 / +0.19 / +0.28 / +0.14 — inside the identification's max 0.30), peak path error 0.065–0.081 (≤ 0.13), SI 100, LaneCompliance 100, Trajectory 99.1–99.4, 0 collisions, lint 0 FAIL (the two known L2 WARNs only); highway_65 99.97 identity, lint clean. One awake run read 0.28 — the regime split seen on the first four runs was scatter; the max-of-all-runs rule covers it. **Phase 4 — the lane change IN TRAFFIC (2026-11-14, player rebuilt 11:19):** Unity spawns N traffic actors (`traffic_actors:` list; `lead_vehicle:` = actor 0), the forward radar's candidate is chosen per frame among them (nearest ahead in the ego's physical / target lane; one actor = the old behaviour), and a ground-truth per-lane traffic TABLE (nearest actor ahead / behind per lane: `vehicle/lane_traffic_*`) is MOBIL's view (`behavior.lane_change.traffic_source: gt_lane_table`; `radar_candidate` = the Phase-3 single candidate that could never see a follower — the safety term was vacuous on every gate before 11-14). Keep-right bias `keep_right_bias_mps2: 0.5` (Treiber's asymmetric MOBIL; > Δa_th 0.3 for a free-lane return, < the +1.5 pass incentive; 0 = symmetric) — the pass now commits at a 70 m gap (32 s, was 18 s) and the car returns right after the pass. Scorer: `LANE_TIME_IN_TARGET_EXCLUDES_MANOEUVRE` (a successful change's frames leave the time-in-target fraction — its 5 % allowance was sized for one change per run). Scenarios: L2 pass, L3 abort (`accel_on_ego_commit` follower), L4 stay (`unsafe_follower`), L5 pass-and-return; lint `lane_traffic_vs_radar` (29 checks). Gate 2026-11-14 11:19–11:55 (both regimes): L4 0 changes / `unsafe_follower` ×1000 frames, L3 one justified abort 1.2 s after the commit at 0.13 m then a legitimate pass and return, L5 two successes at car accel p95 ≤ 0.68, LaneCompliance 100 on all after the scorer fixes (`LANE_CHANGE_ABORT_SCORING`, the comfort term on the car's own offset), 0 collisions, highway_65 / H2 / hill identity. **Nightly (2026-11-14 13:25, T-NIGHTLY-LANE-CHANGE-SCENARIO):** L2–L5 are in the ACC sweep; their verdict is `tools/analyze/lane_change_scenario_gate.py` (exit 0/1/2; one expectation table per scenario on the scorer's and the lint's own helpers — the ACC cards' detection ≥ 95 % / gap-RMSE bars are NOT gates on a lead that is passed by design; renderer accepts `L` ids; `/e2e` l2–l5). Its first run found two defects: (1) **the L3 abort swung the car 1.03 m INTO the aborted lane for 2.5 s** (the header had read 0.13 m — up to the abort frame, not over the abort) because the return path was sized like a FULL change (80 m matched-state reversal) — `behavior.lane_change.abort_path_sizing: two_phase` (ARREST the lateral velocity within the path budget, then a from-rest return; `full_change` = kill-switch `config/exp_ab_lane_change_abort_full_change.yaml`, `budget` = one quintic within the budget, 0.83–0.99 m in Unity, `config/exp_ab_lane_change_abort_budget_quintic.yaml`): Unity gate L (13:07 asleep / 13:10 awake): abort at progress 0.206 / 0.178, return 63 / 51 m ending 5.2 / 4.1 s after the abort, excursion over the whole abort **0.84 / 0.60 m** (legacy 1.01 / 1.03; one bounded quintic 0.83 / 0.99), LaneCompliance 100, lint 0/0, 0 collisions, car p95 0.47 / 0.42 within the budget, the later pass + return unchanged; Control 97.0 on the awake run = the "Oscillation Growth" window reading the abort swing inside a stationary 16–44 s straight stretch (asleep −0.7, a scorer-window item: T-METRIC-OSC-GROWTH-LANE-CHANGE-WINDOW). The excursion follows the abort PROGRESS: reversing the lateral acceleration at the min-jerk peak under the comfort budget costs ≈ 0.7 m (0.67 m/s × the flip time) before the velocity is braked (ẏ²/2a ≈ 0.3) — the comfort budget's floor there is ≈ 1 m and the margin to 0.9 is physics, not tuning; the abort decision belongs to the REACHABLE SET under an evasive budget (T-LANE-CHANGE-ABORT-REACHABLE-SET, P1), not to `abort_progress_max` 0.5 (where the floor exceeds a lane); the gate's bound is 0.9 m (the body on the origin side of the divider), measured over the WHOLE abort; (2) lint `lmpc_heading_source`'s "path-arc sideslip unsubtracted" rule assumed the body-based heading state and WARNed on every lane change since `course_yaw_lead` was promoted — now gated on the heading source. **Abort = a reachability decision (2026-11-14 18:55, T-LANE-CHANGE-ABORT-REACHABLE-SET):** the arrest is an evasive manoeuvre designed to `behavior.lane_change.abort_lateral_accel_budget_mps2: 1.5` (= `LANE_CHANGE_LATERAL_ACCEL_P95_MAX`, pinned; 0 = comfort arrest, overlay `exp_ab_lane_change_abort_comfort_arrest.yaml`), and `abort_decision: reachable_set` aborts only if the return keeps the body on the origin side (clearance ≥ 0, recorded `control/lane_change_abort_clearance_m`), else `committed_past_abort_point` (`progress` = legacy, overlay `exp_ab_lane_change_abort_progress_rule.yaml`). Phase 0: the form was not the lever (a jerk-bounded arrest at the actuator's jerk equals the quintic); the point of no return at 12.6 m/s is progress ≈ 0.27, not 0.5. Scorer `LANE_CHANGE_ABORT_WINDOW_SCORING: safety` (a justified abort leaves the comfort term; the body must stay in the origin lane after the revert), `OSCILLATION_GROWTH_EXCLUDE_MANOEUVRES: True`. Gate: L3 ×6 PASS, excursion 0.40–0.77 m (was 0.60–1.03), car overshoot of the plan 0.10–0.14 → margin 0.15 identified. Not tested on: a change on the corner by design, dense traffic, two followers, oncoming traffic. **Reactive traffic (2026-11-16, T-TRAFFIC-REACTIVE-ACTORS, player rebuilt):** a traffic actor with `reaction: idm` follows the vehicle ahead in its lane (another actor, or the ego once its BODY overlaps the lane) with the production IDM, its scripted profile being the DESIRED speed (`TrackWaypointFollower.IdmAcceleration`, `AVBridge.UpdateReactiveTrafficLeaders`; parameters = the base acc IDM block, a = the profile's accel; pinned by `tests/test_traffic_reactive_actors.py`); `scripted` (default) = the profile is the speed — every ACC lead stays scripted by design. Recorded `vehicle/traffic_actor_*` (per actor), lint `traffic_actor_reaction`. A scripted follower makes every commit-past a rear-end (the harness only counted collisions AHEAD until 11-15); L3c (`highway_3lane_l3c_reactive_aggressive_follower`, L3b uncapped, desired 25 m/s at 8 m/s²) ×5 both regimes: commit-past at 0.555–0.572, 4 changes succeed, follower ≥ 31 m behind, its hardest decel −0.77…−0.83 m/s² (≤ b 3.0), 0 collisions; L2 / L3 / L3b / H2 / G2 (TTC 2.30) / highway_65 identity. The decision moved later than L3b (0.42 → 0.57) because a reacting follower accelerates more gently — the harness had predicted "identical" because its traffic view fed MOBIL the actor's PROFILE speed (fixed 11-16: +0.10 on the actual speed, Unity +0.13). **Two reactive followers (2026-11-16, T-TRAFFIC-DENSE-FOLLOWERS, player rebuilt 10:33):** L3d (`highway_3lane_l3d_two_reactive_followers`) ×6 (4 asleep + 2 awake) + L3c ×2 controls: the FIRST decision is L3c's (commit-past 0.560–0.580 vs 0.561 / 0.587 — the lane table holds the nearest follower per lane), braking decays down the chain (F1 −0.75…−0.81, F2 −0.59…−0.65 m/s², F1–F2 min gap 23.57 m = the IDM equilibrium), and the RETURN to lane 1 waits ≈ 8 s for the second follower (`unsafe_follower` 376–413 frames vs L3c 91–92), 24/24 changes, 0 collisions. An IDM actor's first step takes only the profile speed (its leader's speed read 0 for one step: −4.64 m/s²). The gate and lint `traffic_actor_reaction` attribute a road user's braking to the ego only AFTER its first commit (before = WARN `spawn_settled`) and read actor contact from the actor-led gap (Unity raises no event). **Every traffic gap is quantised to the 1 m path sample spacing** (T-TRAFFIC-STATION-QUANTISED-1M, open): follower-decel numbers include 0.3–0.5 m/s² of it — never tune the IDM or MOBIL thresholds on a per-frame actor accel. A display-awake run is verified from the recording (median dt 0.050 s), not from the launch flag — `caffeinate -u` alone ran asleep once; use `caffeinate -d -u`. The GT lane-boundary e-stop now
  reads the car vs the commanded path during a change (it latched a stop at the first commit); `min_speed_ratio` 0.5 blocks launch-transient commits;
  the path is sized for the free-flow speed. Read analyze §29 "Lane change" / lint `lane_change_reference_replay` and
  `lane_change_decision_contract` before any lane-change verdict. **Found on the way (T-LMPC-OSQP-INACCURATE-STATUS):** OSQP's `solved inaccurate`
  (a space) never matched the LMPC's `solved_inaccurate`, so every inaccurate solve counted toward the PP fallback; landed as the legacy
  classification (`mpc_solver_accept_inaccurate: false`, arm `config/exp_ab_lmpc_accept_inaccurate.yaml`) with `control/mpc_solver_status` recorded.
- **GT path curvature is a PLAN-VIEW quantity (player REBUILT 2026-11-13 15:27, T-GT-PATH-CURVATURE-GRADE-ARTEFACT):** `GroundTruthReporter.pathCurvatureHorizontalProjection`
  true — `GetPathCurvature` measures the heading change of the XZ-projected path (`−Vector3.SignedAngle(prev, next, up)`); the legacy `Vector3.Angle` of 3-D directions read a grade
  ramp's PITCH change as curvature: −0.0177 (an R56 right-hander, negative on the climb AND the descent — Dot(Cross, up) ≈ 0 and Mathf.Sign(0) = +1) at every one of hill_highway's
  12 grade boundaries, exactly reproduced offline (`tools/gt_path_curvature_replay.py`). The production steady-sideslip model scheduled +1.5–1.7° of false heading state on it at
  12 m/s → a +0.03 right steer and a 0.12 m pre-arc drift before every R100; the map-backed chain never saw it. Arm in every recording: `vehicle/path_curvature_horizontal_projection`
  (absent/0 = legacy player); `false` = kill-switch. Gate 11 runs: hill pre-arc |e| 0.118 → 0.015–0.036, Trajectory 98.4 → 98.6–98.8, every flat track's arc κ_GT identical to 5e-7.
  Never compare hill / g1 / g2 pre-arc numbers or any κ-scheduled heading-state number across this rebuild; read lint `gt_curvature_vs_map` (GRADE windows = the artefact;
  arc-boundary windows = the map's at-car κ one sample behind the GT, information) before any κ-scheduled verdict. Only hill_highway / hill_g1 / hill_g2 have grade.
- **Map odometer = the CENTRELINE station (LANDED 2026-11-13 evening, T-MAP-ODOMETER-LEADS-GT):** `trajectory.map_odometer_lane_offset_correction: true` — the dead-reckoned
  track odometer (`_track_odometer_m`: the station of EVERY map lookup — the LMPC κ(s) horizon and feedforward, the inter-frame `map_signed` κ, Stanley's `map_horizon` FF, the regime
  hand-off horizon, the velocity profile's braking / posted-limit stations, the ACC lead station, the course lead's κ̄) used to sum |Δposition| of the CAR, while the map's stations
  are the centreline's arc length; a car e metres right of the centreline travels (1 + κ·e) per centreline metre, so at e = +1.8 m (the right lane) hill's two LEFT R100 arcs put the
  station +2.6 / +2.8 / +5.2 m AHEAD of the ground truth at its κ steps (s_loop / hairpin / mixed ±3 m, sign of the arc) — replayed from the recorded position to 0.000 m and
  corrected to ≤ 0.5 m. Each increment is now divided by (1 + κ_map·e_right), e_right = Unity's `roadFrameLateralOffset` (the at-car reference the whole lateral loop already runs on;
  the Frenet denominator the LMPC's own model carries). `false` = the legacy integrator (overlay `config/exp_ab_map_odometer_legacy.yaml`); fields `control/track_odometer_raw_m`
  (legacy) / `map_odometer_correction_m`; lint `map_odometer_vs_gt` (per-κ-step odometer − GT ladder; WARN > 1 m, FAIL > 3 m on the corrected arm). Found on the stage-1c gate: the
  extrapolated course lead turned the 3.6 m at hill's C2 into +1.3° of heading state; the production FF / brake / hand-off stations were 3–6 m early on every arc track before this.
  **Unity gate 1 (2026-11-13 19:47–19:52, production arm body_minus_slow_slip, corrected odometer):** the station now sits within ±0.7 m of the GT at every κ fiducial — hill +0.5 / −0.2 / +0.2 / −0.3 and +0.3 / −0.6 / +0.3 / −0.2 (asleep / awake; was +2.5 / +2.9 / +5.6), mixed ±0.5 (was −3.1), hairpin ±1.2 (was ±1.5 by the lint, ±3 by the YAML replay), s_loop one step −1.7 at 86 m (others ±0.6; was −4.2). s_loop 98.44 (Trajectory 98.5, control 96.5), hairpin 98.64 (Trajectory 97.0, control 91.9–93.6), mixed 99.69 (Trajectory 98.7, control 97.4–97.8), Control 100 everywhere. **Hill's production-arm entries got WORSE on the true station — C1 0.139 / 0.143 (control 0.113–0.162), C2 0.118 / 0.123 (control 0.030–0.045), Trajectory 98.2–98.3 (control 98.6–98.8):** the legacy odometer's 3.6 m earliness at C2 had been pre-steering the feedforward by about the actuator lag and masking the LMPC's entry transient; with the station correct both entries show the loop's true 0.12–0.14 m (T-LMPC-ENTRY-LAG-UNDER-TRUE-STATION filed). The course lead recovers them (gate 2 below). PROMOTED as the base (`true`).
- **Tight-curve lateral (PROMOTED 2026-10-16, option B):** classical Stanley takes PP's slot on map κ ≥ 0.015 at all speeds ≤ 20 m/s
  (`control.regime.stanley_tight_curve_routing`); its law fixes live under `control.lateral.stanley_*` (source-aware
  sign, `radians` units, `gt_path_tangent` heading, `map_horizon` FF with 0.35 s lag-preview, `radians_speed_map` steer-command interface fed by
  Unity's per-frame `maxSteerAtSpeedDeg` — PROMOTED 2026-10-17; the 0.78 gain is only the legacy `radians` mode's). See architecture.md
  "Stanley tight-curve controller". Every curvature is signed **+left** since 2026-10-17: Unity's `GetPathCurvature` (axis fix in GroundTruthReporter.cs),
  `reference_point['curvature']` (`trajectory.reference_curvature_sign_source: gt_map`) and `curvature_horizon_signed` share one
  convention (T-LATERAL-DUAL-CURVATURE-SIGN resolved). Before that date `reference_point['curvature']` and the GT field were UNSIGNED.
- **LMPC inter-frame curvature (PROMOTED 2026-10-17):** `trajectory.mpc.mpc_interframe_curvature_source: map_signed` — the
  inter-frame writer used to receive Unity's UNSIGNED `groundTruthPathCurvature` (wrong-way FF on every right-hand curve for
  ~57 % of LMPC commands; mixed 96.2→98.8, weave gone). `gt_current` is the legacy kill-switch position.
  Since 2026-10-17 `reference_point['curvature']` is signed (+left) as well, so both LMPC writers share one convention.
- **LMPC curvature sign:** `trajectory.mpc.mpc_curvature_sign: -1.0` since 2026-10-11 (applied inside `MPCController` for the camera-frame AND inter-frame writers; 1.0 = the legacy wrong-way feedforward, kill-switch). See the Lateral Sign Contract protocol below.
- **Brake actuator (LANDED 2026-11-04, T-ACC-BRAKE-ACTUATOR-SATURATION):** Unity's brake input is a DECELERATION REQUEST —
  `brakeInput · brakeDecelMax` (5.0 m/s², the friction limit) via `ForceMode.Acceleration`, wheel torque only as a standstill
  hold (`CarController.cs` `brakeAsDecelRequest`; `false` = the legacy WheelCollider path, which locked the wheels at ANY input
  below ~9 m/s: brake 0.005 → −3.8 m/s², the same as 1.0). The arm is in every recording: `vehicle/brake_accel_applied_mps2`
  (all-zero = legacy player). Never compare ACC LongitudinalComfort / jerk on slow-following scenarios (h6, g1, h5) or s_loop
  curve-entry braking across the 2026-11-04 player rebuild. Check the plant before the controller on any longitudinal comfort
  number: `python3 tools/analyze/brake_actuator_map.py <rec>` (lint WARN `brake_gain_by_speed` says the same). See
  architecture.md "Longitudinal actuator contract".
- **Longitudinal inner loop (LANDED 2026-11-05, T-ACC-G2-APPROACH-AUTHORITY-UNMASKED):** `control.longitudinal.accel_tracking_measured_accel_source:
  same_filter` — the accel-tracking PID compares `reference_accel` against a difference quotient of ONE filter's consecutive values.
  `cross_filter_legacy` (the 2026-02-10 formula, this frame's 0.3-EMA speed − LAST frame's 0.8-EMA speed) read ≈ 4.6× the true
  acceleration; the loop pushed back against its own braking, delivered ≈ 45 % of any reference and throttled toward a decelerating
  lead (G2 TTC 1.57 once the wheel lock stopped hiding it). `measured_jerk_cap_enabled: false` retires the measured-jerk brake cap
  (fired on 42–45 % of frames on a frame-jittered second difference; the 0.05/frame brake rate limit then averaged the chattering
  brake to 0.2–0.4). Unity G2 TTC 2.29 / 2.30 / 2.28, H5 3.26 (harness predicted 2.22 / 3.26). Never compare ACC TTC, approach
  braking, G1 EQ bias or any longitudinal tracking number across 2026-11-05; read `acc_pipeline_analysis.py` card 7 (IDM demand
  delivery) before any TTC verdict. See architecture.md "Longitudinal inner loop". **Cadence regime (2026-11-07,
  T-LAT-FOLLOWING-WEAVE-12MPS, diagnosed — stack mechanism open):** with the display AWAKE Unity is vsync-locked at 60 Hz and
  the control loop samples at a perfectly regular 50 ms; with the display ASLEEP (every nightly run) the render runs free at
  ~57 Hz and the loop alternates 36 / 70 ms at the same mean rate. The LMPC at 12 m/s weaves at 0.23 Hz under the regular
  pattern (H2 Control 94.8) and not under the jittered one (100; two `pmset displaysleepnow` runs on the production arm
  reproduce the nightly). The inner loop and the 11-04 player were exonerated. The cadence PATTERN is an arm: record the
  regular-50 ms fraction with the snapshot keys, never compare a lateral Control / oscillation number between a nightly and a
  daytime run without stating it, and certify any lateral fix in both regimes. See tasks.md.
- **Longitudinal outer speed loop (LANDED 2026-11-07, d1f5567, T-LONG-ARC-SPEED-SHORTFALL):** `control.longitudinal.speed_loop_mode:
  closed_pi` — a PI on the speed error (τ 1.5 s, ki 0.05, |I| ≤ 0.3, |a| ≤ 0.6 m/s²) added to the accel-tracking loop's REFERENCE on
  planner-owned frames (IDM-owned frames bypass it). Before: the speed planner never re-closes on the car (`sync_speed_threshold`
  50, `speed_error_gain` 0.0 → reference_accel 0 at target) and the controller's speed term (0.12 × 0.35 = 0.042 m/s² per m/s) sat
  under the 0.05 deadband — the car parked where the entry braking ended (s_loop R40 −0.1 m/s under the 5.60 profile = 0.70 × the
  limit, hairpin R13 −0.15, highway −0.25; the ACC equilibrium bias was the same loop). `legacy_bias` = kill-switch. The planner
  is a reference shaper: do not re-enable its `speed_error_gain` or lower `sync_speed_threshold` (two closing loops on one error).
  Known trade: driving the profile costs hairpin Trajectory (94 → 91, Stanley error-vs-speed) and hill SpeedCompliance (92.6 →
  90, the legacy bias ran 0.18 m/s above the profile). s_loop still parks −0.07: its R40 speed signal swings ±1.5 m/s² per frame
  and the inner PID brakes on it (T-LONG-INNER-LOOP-ARC-NOISE). Read `analyze_drive_overall.py` §28b "Speed hold" / lint
  `speed_hold_authority` before any speed-utilisation verdict. See architecture.md "Longitudinal outer speed loop".
- **Posted speed limit in the profile (LANDED 2026-11-08, c84d355, T-LONG-POSTED-LIMIT-NOT-IN-TARGET):**
  `trajectory.velocity_profiler.posted_limit_ceiling: true` — the per-segment `speed_limit_mph` from the track YAML is a per-station
  ceiling in the velocity profile's Pass 1 (the backward pass shapes the approach). Before: the owner chain NEVER bound the posted
  limit (the governor's `track_speed_limit` argument was the config target, the profile's only ceiling the same number); on
  hairpin_15's 15 mph straights the stack commanded 12.0 m/s and Unity's `CarController` clamp held the car at 6.63 while the
  outer loop saturated at +0.6 m/s² and throttle sat on `straight_throttle_cap`. Only hairpin (39 % of frames) and s_loop's
  25 mph straights are exposed. `false` = kill-switch. Unity's at-car limit is a labelled BACKSTOP (`posted_limit_backstop`);
  a run where it binds, or where `target_speed_final` sits above `vehicle/speed_limit`, is a chain defect (lint
  `posted_limit_in_target`), never a throttle-cap or outer-loop tuning item. The hold line / lint measure the hold against
  min(target, posted limit) — the SpeedCompliance scorer's quantity. See architecture.md "Posted speed limit".
- **Throttle actuator (player REBUILT 2026-11-08, 8515210, T-UNITY-SPEED-PREVENTION-BAND):** `CarController.speedPreventionBandEnabled`
  false — Unity no longer multiplies the throttle by 0.15 above 0.90 of the posted limit and cuts it above 0.98 (a second, hidden
  speed controller that held a limit-bound car at 0.975 × limit on throttle ≈ 0 and wound the outer loop's integral to its clip);
  the hard velocity clamp is the only plant-side limit and is recorded (`vehicle/speed_clamp_active`). The arm is in every
  recording: `vehicle/throttle_effective` (absent = pre-rebuild player; ≈ 0.15 × `control/throttle` near the limit = legacy band).
  Never compare a v/limit > 0.90 number (hairpin straights, hill's 30 mph straights) across the 2026-11-08 rebuild; read
  `analyze_drive_overall.py` §28b "Plant near limit" / lint `throttle_band` before blaming the outer loop or `straight_throttle_cap`.
  With the band off, hairpin's straights STILL average 0.975 of the limit: Unity's `vehicle/speed` carries a ±0.2 m/s oscillation
  in the 5–7 m/s band (accel std 1.5 m/s² on hairpin κ = 0 straights, s_loop R40 and mixed alike; 0.17 at 12 m/s) and the inner
  accel PID chatters on it (T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS, absorbs T-LONG-INNER-LOOP-ARC-NOISE) — the s_loop SpeedCompliance
  ceiling lives there too. Do not tune the inner PID or the outer loop around it; diagnose the speed signal first.
  See architecture.md "Longitudinal actuator contract, throttle side".
- **Tyre (player REBUILT 2026-11-08 evening, T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS):** the 5–9 m/s speed noise above was
  a WheelCollider limit cycle — one tyre integration step per 33 ms GT-sync physics step against a stiff falling friction curve;
  `vehicle/wheel_forward_slip` ±0.45 flipping sign every frame, wheel speed ±3–6 m/s about the body, on EVERY recording since
  11-03 under every longitudinal arm and on coasting frames. `CarController.wheelSubsteps*` → `WheelCollider.ConfigureVehicleSubsteps`
  (8 below 10 m/s, 4 above; 0 = legacy). Arm: `vehicle/tyre_substeps` (absent = legacy tyre). Never compare any 5–9 m/s hold,
  SpeedCompliance (s_loop, hill) or low-speed LongitudinalComfort number across this rebuild; read §28b "Tyre" / lint
  `wheel_slip_band` before any longitudinal verdict in that band. See architecture.md "Longitudinal actuator contract, tyre".
- **Perception:** Segmentation model active but needs retraining (current checkpoint mislabels car hood as lane). Retraining pipeline ready: `./tools/segmentation/train_pipeline.sh`. See `training/TRAINING_GUIDE.md`.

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

Per-frame data flow: Unity → bridge → perception → EMA gating (av_stack.py) → trajectory → Pure Pursuit → rate/jerk limit → safety clip → control command back to Unity → async HDF5 write.

---

## Comfort Gates (S1-M39)

**Lateral-error frame (2026-09-28, T-METRIC-LATERAL-ERROR-FRAME):** every lateral
metric below and in the scorer is measured **at the car** — Unity's road-frame
cross-track of the car vs the selected lane centre
(`ground_truth/selected_lane_cross_track_road_frame_at_car`, +right, returned in
ref_x sign). `control/lateral_error` is ref_x, the reference point's offset
3.7–7.2 m *ahead* (`= d_at_car + Ld·sin(ψ_err) + ½Ld²κ`); it was the scored quantity
until 2026-09-28 and is 2–5× the true error on gentle curves while
**under-reporting** it on tight ones (s_loop 0.14 vs 0.34 m, hairpin 0.19 vs
0.63 m at the car). The scorer reports both (`lateral_error_frame`,
`lateral_error_lookahead_rmse`, `lateral_error_at_car_rmse`); the kill-switch is
`scoring_registry.LATERAL_ERROR_SCORING_FRAME = "lookahead"`. When you quote a
lateral RMSE, say which frame. The curvature-adjusted floor applies to the
lookahead frame only.

**Time base (2026-10-05, T-CLOCK-SYNTHETIC-CAPTURE-TIMESTAMP):** every rate the scorer
computes (accel, jerk, steering rate, cadence) is differentiated against
`vehicle/unity_time`, not `vehicle/timestamps`. The latter was Unity CameraCapture's
synthetic counter (+1/13 s per capture) and ran 1.9–2.0× faster than real time on every
recording before 2026-10-05, so pre-10-05 accel/jerk numbers are ~2×/~3.5× too small and
"13 FPS" was never the machine's rate (it runs ~21.6 Hz). Rule: a recorded clock that agrees with
`vehicle/unity_time` within 5 % is kept (`recorded_verified` — it is the control loop's own
cadence; the 20 Hz vehicle-state stamp would add jitter); a synthetic one (ratio ≈ 1.9–2.0,
every pre-10-05 file) is replaced by `unity_time`. Kill-switch:
`scoring_registry.TIME_BASE_SCORING = "recorded"`. Never derive a rate from a pre-10-05
`vehicle/timestamps`, and never compare accel/jerk/steering-jerk across the 2026-10-05 boundary.

**Scoring semantics (2026-10-10, T-METRIC-ACC-COMPOSITE-2026-10 / T-METRIC-UNCAP / T-METRIC-DEADBAND):**
the overall critical-layer cap is continuous (`OVERALL_CRITICAL_CAP_MODE`; goldens s_loop 94.0,
hairpin_15 50.2 — the old step cap had pinned them at 79.0/59.0), and the ACC composite scores
post-convergence tracking vs the IDM equilibrium plus convergence time, sign flips beyond a deadband
(0.315 m/s² accel, 2.0 m gap), engage/disengage edges, with soft-knee caps. Header `Expected:` gates
are unchanged. 2026-10-11: seventh layer **SpeedCompliance** (8 %, six others × 0.92) scores the
utilisation metric; hill_highway (40) and s_loop (31) now fail the all-layers-≥ 95 rule for driving at
half their allowed speed — known, strict-xfail floors, fixed by design work not tuning. mixed_radius
(88–95, at 0.78–0.82 of allowed) and hairpin_15 (79–88) also sit below 95 on this layer; only
highway_65 and sweeping_highway are at 100. On 2026-10-11 numbers, 1 of 6 tracks passes every layer.
**Never compare an overall score or an ACC composite across the 2026-10-10/11 boundary**;
the kill-switches are the `ACC_SCORE_*` / `OVERALL_CRITICAL_CAP_MODE` constants in
`tools/scoring_registry.py`.

**Out-of-lane and heading frames (2026-10-15):** `scoring_registry.OUT_OF_LANE_GT_FRAME = "at_car"` — the GT lane-line
fields (`ground_truth/left|right_lane_line_x`) are computed at the LOOKAHEAD and sit ~½·Ld²·κ inside on a tight curve
(1.17 m on hairpin_15), so the legacy "car between the lines" test flagged a CENTRED car and passed a wide one; the
scorer now tests the car's road-frame cross-track against the half-width from the line spacing. `TRAJECTORY_HEADING_SOURCE
= "gt_path_tangent"` — the heading penalty scored `control/heading_error` (PP's pursuit angle, ~atan(Ld·κ) by geometry:
17.98° on hairpin vs a true 2.95°, a flat −20) and now scores `vehicle/heading_delta_deg`. Goldens unchanged by both
(PP's true heading sits below the 10° floor; PP never left the at-car lane). Fifth and sixth metric-frame defects —
when a deduction appears on a run whose at-car error is small, check the FRAME of the field the detector reads first.

**ACC following jerk on a uniform grid (2026-11-03, T-METRIC-ACC-JERK-CADENCE-JITTER):** `scoring_registry.ACC_JERK_GRID = "uniform"` —
the ACC jerk gate value used to be second differences of EMA'd speed divided by the per-frame dt twice; at the loop's own cadence
(dt 0.033–0.075 s) ~80 % of it was frame-interval jitter (h3 10-09 12.47 → 2.46 m/s³, h2_steady 11.81 → 1.79 on a uniform grid),
and LongitudinalComfort flipped 100 ↔ 92 ↔ 85 on seven ACC scenarios on noise. Each contiguous ACC-active run is now resampled
onto its median dt before differentiating; the gate is the longitudinal comfort convention `ACC_JERK_P95_GATE_MPS3 = 6.0`
(was 15.0 provisional on the recorded grid, 4.0 on the synthetic clock; emergency 15.0 = 2.5×). Kill-switch `"recorded"`. Never
compare an ACC LongitudinalComfort or jerk number across the 2026-11-03 boundary; rate metrics differentiate on a uniform grid —
ask what grid a rate was measured on before reading it (`feedback_verify_metric_frame_before_tuning`, instance 11).

**PhilViz follows the same switches (2026-11-03, T-PHILVIZ-FRAME-PARITY):** every PhilViz backend resolves the lateral
frame, clock, out-of-lane frame and heading source through `tools/debug_visualizer/backend/scoring_frames.py`, which wraps
the scorer's resolvers; `tests/test_philviz_scoring_frames_parity.py` pins PhilViz's numbers to the scorer's on the goldens.
A new frame or clock switch in `scoring_registry` must be routed through that module in the same commit. Quote the frame
(`/api/recording/<f>/scoring-frames`, or the header badge) with any lateral number taken from PhilViz.

**Recording contracts are linted (2026-11-03, T-PHILVIZ-INVARIANT-LINT):** `tools/debug_visualizer/backend/invariant_lint.py`
checks the cross-field agreements that the autumn's ten sign/frame/unit/clock defects broke (clock vs `unity_time`, curvature
sign pairs, curvature vs steering sign with the UNSIGNED field named, at-car pair anti-correlation, steer gain per speed bin,
snapshot arm keys, field health, layer == 100 − Σ deductions). Run `python3 tools/analyze/lint_recording_invariants.py <rec>`
(or read the `contracts:` header badge / `/api/recording/<f>/invariants`) BEFORE quoting any lateral, jerk or sign-dependent
number from a recording; a FAIL names the writer to fix — never the consumer. When you add a signed field, a frame, a clock
or a unit convention, add its agreement check to that module in the same commit (`tests/test_philviz_invariant_lint.py`).
An EXPERIMENT recording (steer-injection plant ID: snapshot `experiment.steering_injection.enabled`, or a `config/exp_*.yaml`
overlay on files before 2026-11-09 — `invariant_lint.experiment_arm`) is not a track's sample: the lint header says
`EXPERIMENT=…`, `steer_gain_by_speed` SKIPs on it by construction, and every freshest-per-track picker (sweep, suite history,
lint test, brake map) rejects it (T-LINT-INJECTION-ARM, 2026-11-09 — the test nightly had reported one as a REAL_BREAK).

**LaneCompliance (2026-11-08, T-CAP-MULTILANE-HIGHWAY Phase 0):** an eighth layer (8 %, others × 0.92) scores time in the TARGET
lane, lane-change success / abort, lateral accel during a change and unintended crossings against `control/target_lane_index` —
a field no writer produces yet. The layer is ABSENT until the behaviour layer records it; every recording to date scores identically
(`tests/test_lane_compliance.py::TestGoldens`), and analyze §29 prints the would-be score with target = the ego lane. Never compare
an overall score across the day the field first appears. Lateral jerk is report-only (a third derivative of a 28 Hz position is
noise); definitions in `docs/agent/metrics.md` §7b.

**Oscillation growth on a stationary operating point (2026-11-09, T-METRIC-OSC-GROWTH-END-WINDOW):**
`scoring_registry.OSCILLATION_GROWTH_WINDOWS = "stationary"` — the Control "Oscillation Growth" deduction is the slope of the
DEMEANED at-car error envelope within stretches of constant map curvature and speed (2-s windows, ± 3 s settle margin, ≥ 5
windows, Spearman ρ ≥ 0.7 so a burst that recovers never counts); constant-radius ARCS count. The 2026-04 metric
(`"legacy_straight"`) read `control/mpc_e_lat` — the LOOKAHEAD quantity — on 97 % of hill's frames, regressed across every
straight of the run (launch ramp, arc exits and a later straight all read as "growth": hill's Control 92–100 band was the
end-of-run arc phase, mixed's −3…−7 was 18 launch windows vs one later window) and was blind to the growing 0.5 Hz LMPC
oscillation on sweeping's κ 0.0033 arc (golden Control 100 → 85, truthfully) and hill's R100 arcs at 8.9 m/s (164254: 0 → −8.2).
Never compare a Control oscillation-growth number across 2026-11-09; read analyze §3's per-stretch lines (`GROWING` names
t0–t1, κ, v, rms start → end, ρ) before attributing a Control delta — a growing arc was T-LMPC-ARC-OSCILLATION-GROWTH-R100 (the LMPC two-solver speed gate on hill's 8.86 m/s profile speed — UNGATED 2026-11-09; read analyze §3's `solver=` token)
(LMPC speed margin / cadence regime), not a tuning item. PhilViz triage `osc_slope`, issue `lateral_oscillation_growth` and the
layer-health flag read the same function (`scoring_frames.oscillation_growth`). Sweeping's baseline re-frozen 98.5 → 96.4.

| Metric | Target |
|---|---|
| Accel P95 | ≤ 3.0 m/s² |
| Jerk P95 | ≤ 6.0 m/s³ |
| Lateral RMSE | ≤ 0.40 m |
| Centered frames | ≥ 70% |
| Emergency stops | 0 |
| Speed vs allowed (median, SpeedCompliance layer) | ≥ 0.85 of min(limit, target); ≤ 10 % of eligible time under 0.70 |

---

## Testing Protocol — Comfort Gate Regression

`tests/test_comfort_gate_replay.py` — 32 tests, two tiers, no Unity required.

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

`tests/test_scoring_regression.py` — 25 tests (5 per track), no Unity required.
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
**Known floor breaches:** `GOLDEN_BELOW_FLOOR` in `tests/conftest.py` lists goldens that
sit below a drift floor in the at-car frame (s_loop Traj 79.2, hairpin_15 Traj 50.0 as
of 2026-09-28). `assert_or_known_floor` makes them strict xfails: a fix that lifts a
track over a listed floor FAILS the suite until the entry is removed — the list can
only shrink deliberately. Never add to it to make a regression green.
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

`tests/test_acc_closedloop.py` — ~160 tests, ~7 s, no Unity. Closes the
longitudinal loop (radar → ACC → owner-resolver → LongitudinalController → safety
clip → point-mass plant) with the **production controllers built from the real
merged YAML**. Harness in `tests/acc_closedloop_harness.py`. **Plant identified on
the 2026-11-08 sub-stepped player in the REAL time base (T-HARNESS-PLANT-REFIT-POST-TYRE):**
k_throttle 10.1 m/s² per unit effective throttle, brake −5·b linear, actuator lag
0.09 s (a time, converted at the run's dt), `FRAME_DT_MEASURED_S 0.035` with
`dt_pattern=FRAME_DT_PATTERN_ASLEEP` (34/70 ms, the nightly) and `FRAME_DT_AWAKE_S`
0.050; anchored on the fresh H5 (TTC 3.25) / G2 (2.28) / H6 recordings. The
September (7.0 / 4.5 / 1 frame / 0.0769 synthetic) and 11-04 plants survive as
`PointMassPlant.legacy_constants()` / `measured_map_plant_2026_11_04()` for the
reproducers anchored to Unity numbers of those days — a reproducer runs on the plant
it was measured against, never on today's. Re-identify after ANY Unity plant change
(three plant fixes in one week each moved a harness constant).

**Run when you touch:** `control/acc_controller.py`, the longitudinal path in
`control/pid_controller.py`, `_pf_resolve_longitudinal_target` or the ACC
routing in `av_stack/orchestrator.py`, or any `acc:` / `control.longitudinal:`
YAML key.

```bash
pytest tests/test_acc_closedloop.py -v
```

**Reading the result:** `TestG2StopOnGrade` runs the production config and must
pass. `TestG2Mechanism` / `TestFlatGroundJerkCooldownPin` deliberately run
with the two 2026-09-22 kill-switches in their legacy position
(`cutout_requires_no_lead=False`, `acc_jerk_cooldown_bypass_states=()`) so the
diagnosis stays on record — they must also pass. `TestFixFlags::
test_legacy_flags_reproduce_the_failure` is the rollback proof. **Pattern for
the next ACC failure:** add a `run_<scenario>()` to the harness, land a
strict-xfail reproducer, fix behind a config flag, remove the marker, keep the
mechanism tests. A 90 s Unity A/B is confirmation, not investigation.

**Radar frame (2026-09-22):** Unity's radar range is centre-to-centre — bumpers
touch at ~4.43 m. `ForwardRadarSensor` subtracts `acc.radar_range_offset_m`
(4.43); keep it equal to `scoring_registry.ACC_RADAR_RANGE_OFFSET_M`. The
recorded `radar_fwd_distance_m` is the sensor's FILTERED gap after that offset
(orchestrator.py:9760), and `recording_provenance.radar_range_offset_m` records
which frame a file is in — pre-09-22 files are centre-to-centre. Collisions come
from `vehicle/lead_collision_detected` (the `distance < 0` line is structurally
0); e-stop events exclude EMERGENCY_BRAKE reflex frames. The harness models both
frames (`_legacy_cfg`).

## Testing Protocol — Lateral Sign Contract (2026-10-11)

`tests/test_lateral_sign_contract.py` — ~30 tests, ~5 s, no Unity. One kinematic plant in **Unity's measured
frame** (negative command = left, orchestrator +κ = left, ground-truth fields as the orchestrator fills them,
conventions pinned from two mirrored recordings) driven through the production `VehicleController.compute_control`
and `compute_interframe_steering`. A minus sign has been blamed four times (NMPC e_lat, NMPC κ, LMPC e_lat, LMPC κ);
the older `test_closedloop_stability.py` plant is written in the solver's own convention and cannot see a
disagreement with the orchestrator.

**Run when you touch:** any lateral dispatch in `control/pid_controller.py`, `MPCController.compute_steering`,
the orchestrator's `_pf_compute_steering` / `_run_interframe_update`, or any `trajectory.mpc.*` sign/FF key.

**Reading the result:** strict xfails are open defects, not noise — `test_zero_error_feedforward_points_into_the_left_arc`
(the LMPC FF points out of every arc), `test_arc_entry_is_symmetric` (`kappa_transition_warmup` fires on signed
increase, left arcs only), `R200_right_13.5` (speed-margin reproducer). `TestInterframePathSharesTheCurvatureSign`
is the regression test for the 2026-10-11 half-flip A/B: the orchestrator writes steering from TWO paths per camera
cycle; a switch on a controller input belongs in `MPCParams`, never at one call site. `TestHarnessCalibration` pins
the plant to Unity's legacy numbers (highway 0.094 m, hill 0.05–0.08 m) — if a future Unity A/B disagrees with the
harness ranking, diff the plant before touching config. **The plant is a GENERATION (2026-11-13):** `_plant_for(cfg)` selects the DC gain AND the
steer-to-yaw wheelbase law together — legacy interface / explicit gain → the 10-11 plant (0.8, `2.5·(1 + 0.0046v²)`), the fixed set → the 11-08 plant
(1.0, L_eff 3.6 constant: Unity 3.60 ± 0.07 on settled arcs at 9.8–15 m/s). The old v² law read 5.1 m at 15 m/s and made the lane-change harness agree
with Unity's 20 m per 1/m by a plant/model mismatch Unity does not have. Re-identify the HARNESS plant after any tyre / mass / interface change. **A harness DRIVER must do what the orchestrator does around the controller:** `run_closed_loop` and the lane-change harness never committed the sent command (`update_last_steering_norm`), so the QP anchored its first-step rate penalty on 2× its output every frame (the camera writer's fallback stored the legacy `steering / max_steering`) — a steady +0.03–0.045 m on every harness arc and a fake "8 m per 1/m lag floor" (2026-11-13 PM; fixed, pins re-measured). The DYNAMIC plant (`plant="dynamic"`, a fitted neutral bicycle with sideslip, Iz_eff 4000) is the only harness that can show the course state's instability (journal #74) and the lane-change slip transient; it reads about half Unity's magnitude — it ranks, it does not measure.

## Fragile Areas

- **A derivative must be formed from ONE filter's consecutive values.** `measured_accel_for_pid` was `(this frame's 0.3-EMA speed −
  LAST frame's 0.8-EMA speed) / dt` for nine months — the difference of two differently lagged copies of one signal is
  a·(lag_slow + 1 − lag_fast) ≈ 4.6·a, not an acceleration, and every A/B that touched longitudinal gains, jerk caps or `max_decel`
  was tuning around it (T-ACC-G2-APPROACH-AUTHORITY-UNMASKED). Before trusting any controller-internal rate, record it and lint it
  against the unity_time-derived truth (`check_accel_tracking_measurement` is the template). Measured-jerk / measured-accel caps on
  the loop clock are noise-driven (|jerk| p50 9 m/s³ vs max_jerk 0.7): comfort limits belong on the COMMAND.

- **A lane change is a reference PATH in distance travelled — offset, heading AND curvature to every lateral writer — never an offset alone and
  never a function of time.** The first Phase 3 build moved the reference along y(t); its heading reference atan(ẏ/v) grew as the car braked behind
  the lead it was passing, and the LMPC's QP stopped converging on every braking change (harness 2026-11-12: 153/280 inaccurate solves, 4 m off the
  path). A geometric y(u) has no speed coupling (800/800 solves). Also: during a change the ACC must accept the lead in the physical OR the target
  lane (the virtual lead), and MOBIL's free-flow speed is the planner's target, never the ACC output (incentive 0 by construction).
- **A harness that agrees with Unity's NUMBER may do so by a different MECHANISM — diff the plant before trusting it.** The lane-change harness read the
  same 20 m per 1/m as Unity at 14.5 m/s; Unity's was half the slip transient in the heading state (−K_ψ/K_e × (β − β_ss − LP)), the harness's was a
  stale v² wheelbase law (4.9 vs 3.6 m). Every schedule arm swept on that harness "did nothing" — truthfully, for the wrong reason. Check a
  reproducer's steady constant-κ offset against Unity's settled arc at the SAME speed before reading any arm sweep on it (2026-11-13).
- **Identify a per-unit gain in the per-unit quantity.** The steady-sideslip constants (β_ss = κ·(a − b·v²)) were fitted by least squares in β, which weights
  each arc by κ²: two hairpin rows (|β| 4–5°) set both constants and every LMPC-driven arc (κ ≤ 0.01) sat 12–28 % short while "rms 0.22°" looked fine — the
  0.05° residuals were a quarter of those arcs' slip. Read a fit's residuals as RATIOS per operating point, and regress the quantity the consumer multiplies
  by (β/κ here; `lmpc_heading_slip_model.py fit --space ratio`). Transient manoeuvres (a lane change: κ_car/κ_path 1.26, β lagging κ 0.2 s) validate an
  identification, they never feed it; the settled 49-s ACC arcs at 15 m/s were the right data and were already in the pool (2026-11-13).
- **Every κ-scheduled term reads the curvature the car is DRIVING — the one reference, road + planner path.** The steady-sideslip model (`kappa_scheduled`, promoted
  11-12) read `groundTruthPathCurvature` — the ROAD's κ — so on the 11-12 lane-change gate it subtracted 0.000° while the body slipped 1.0° ∝ the path's κ, and the QP
  parked the car −(K_ψ/K_e)·β = 0.19–0.35 m off the path on every half-arc. The filed hypothesis ("no preview") was wrong: the camera writer already previewed the
  path's κ. Before blaming a controller for a lane-change offset, read analyze §29 "tracking vs path" (e/κ slope, corr, lag) and lint `lmpc_heading_source`: an error
  ∝ κ with no lag is a heading-state bias, an error ∝ κ̇ is a lag. And read the writer of any scorer flag: SignalIntegrity's rate-limiter deduction read a BYPASSED
  pipeline's limiter (the perception reference's) on LMPC frames — the 7th scorer-frame defect (T-METRIC-SI-RATE-LIMIT-BYPASSED-PIPELINE).
- **A GT field a κ-scheduled term consumes inherits that field's FRAME, and the term multiplies the field's artefacts by its gain.** Unity's path curvature was a 3-D angle
  (pitch included) for a plan-view quantity; the slip model turned −0.018 into +1.7° of heading state, the course lead into 2.3°. Lint every GT input a new κ-scheduled term reads
  against the map (`gt_curvature_vs_map`) and reproduce a GT artefact offline from the track geometry (`tools/gt_path_curvature_replay.py`) before touching C#; the 10-17 sign
  fix touched the same function and was "verified on sweeping / mixed" — tracks with no grade.
- **A dead-reckoned station must be projected onto the reference it indexes, and a preview term inherits the map's alignment error.** The map odometer summed the car's own
  path length for a year while every map lookup assumed the centreline's: 1.8 % per metre of arc at the lane offset, invisible as long as only the feedforward read it (the loop
  corrected a 3 m-early pre-steer into a −0.04 m entry offset), and +1.3° of heading state the evening a lead extrapolated along the horizon. Replay an integrator from the recorded
  inputs (`vehicle/position`) and compare it with the truth at known stations (GT κ half-crossings, grade edges) before promoting anything that previews along the map; lint
  `map_odometer_vs_gt`.
- **A lead on a controller state extrapolates the error — so it must extrapolate the REFERENCE too, and it must have derivative content.** The 11-13 course_yaw_lead
  formed T·(r − v·κ_at_car): during the QP's preview-driven pre-steer (r rising 0.7 s before a κ step while κ_at_car is still 0) it read a heading-error rate of
  −1.5…−2.9° and fought the pre-steer (hill entries 4×, lane-change path error 2×). The first remedy filed — the lead on the yaw-rate INNOVATION r − v·tan δ/L_eff —
  was REFUTED on the dynamic plant the same evening: in closed loop the yaw rate IS mostly the commanded rate, so the innovation is −τ_r·ṙ, a yaw-ACCELERATION
  term with no phase lead (ζ −0.17 / −0.40 at 12 / 14.5 m/s with EITHER sign; 1b: +0.36 / +0.29). The correct form compares r with the mean path κ over the next
  v·T (`mpc_heading_lead_reference: path_extrapolated`): same damping, every LMPC entry below both the 1b lead and today's base, lane-change overhead ≈ 0.
  Test a damping term's ζ on the dynamic plant (`run_closed_loop(..., plant="dynamic")`) before any Unity run; and a term scheduled on a GT field inherits that
  field's artefacts (Unity's path curvature read −0.018 on grade transitions) — lint the input against the map first.
- **An evasive manoeuvre is sized to its own envelope and judged on safety; a point of no return is DERIVED from the reachable set, never a progress
  fraction.** The lane-change abort ran its arrest at the planned change's comfort budget and was allowed anywhere before progress 0.5 — where no arrest can
  keep the body in lane (the measured point of no return at 12.6 m/s and 1.5 m/s² is ≈ 0.27); the scorer then charged the arrest's lateral accel to the comfort
  term. Before tuning a manoeuvre's shape, tabulate its reachable outcome against the budget and the trigger point (2026-11-14: the path FORM moved the
  excursion by nothing, the budget and the decision by half).
- **A scenario's configuration lives in the scenario file, and a recording is a sample of its scenario only if it ran on it.** Every
  `tracks/scenarios/*.yml` names its overlay in a `# config:` header that `start_av_stack.sh` applies when no `--config` is given; lint
  `scenario_config_overlay` compares the overlay's KEYS with the snapshot. Never score a scenario recording that FAILs it — the 11-14 nightly
  launched G1 / G2 / H6 without it and G2 read as a TTC 1.84 s regression for two nights (base ACC block; re-seeded 2.29–2.31). When a verdict
  flips between nights with no relevant commit, diff `meta/runtime_config_json` against the last good night first (2026-11-15).
- **A regime crossfade blends between the two parties of the switch — never from a third controller.** Until 2026-11-11 every LMPC↔Stanley
  hand-off blended from the Pure Pursuit pipeline's live command (its reference is the perception point); it was invisible for a year because
  perception agreed with the ground truth on every two-lane track, and the first three-lane road exposed it as a 1.06 m launch swing. When a
  new road, sensor or lane condition appears, read `tools/regime_transitions.py` on the first recording: the partner must equal the command
  sent the frame before the window or a live party's command (lint `regime_transition_partner`). And it must be LIVE: holding or replaying
  the outgoing command through the window doubled a mid-correction hand-off overshoot on the harness (0.33 → 0.79 m).

- **`MPCController` instance attributes set in `__init__` must be guarded in `reset()` / `compute_steering()`** —
  several unit tests (`test_leff_estimation`, others) build the controller via `MPCController.__new__(...)`,
  bypassing `__init__`. A new attribute referenced in `reset()`/`compute_steering()` without a `getattr(self,
  '_x', default)` guard raises `AttributeError` for those instances (caused the 2026-10-12 `_actuator_gated`
  REAL_BREAK, commit 71c8530). After editing `__init__`/`reset`/`compute_steering`, run the FULL MPC + leff
  suite (`pytest tests/test_mpc_*.py tests/test_leff_estimation.py`), not a targeted subset — the subset I ran
  before 2d2404e missed it; the nightly full-suite caught it.

- **`av_stack.py` lane gating** — `clamp_lane_center_and_width()`, `apply_lane_ema_gating()`, `blend_lane_pair_with_previous()` are deeply interdependent
- **Curvature measurement** — errors cascade to speed planning AND steering
- **Perception stale fallback** — multi-condition blending logic; can fail silently
- **Temporal sync** — camera frames and vehicle state have different timestamps
- **Parameter surface** — 100+ config params; untested combos can produce unstable behavior

---

## Tech Stack

| Layer | Tools |
|---|---|
| Simulation | Unity 2021.3 LTS (C#) |
| Core stack | Python 3 |
| ML / Vision | PyTorch ≥ 2.0, OpenCV ≥ 4.8, scikit-learn |
| API bridge | FastAPI + uvicorn (async) |
| Data storage | HDF5 via h5py |
| Numerics | NumPy, SciPy, Pandas |
| Testing | pytest (98 test files, 126+ passing) |
| Visualization | PhilViz (Flask, port 5001), Matplotlib |
| Config | YAML (`config/av_stack_config.yaml`) |
