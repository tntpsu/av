# Scenario Registry

Single source of truth mapping a scenario name to its **track YAML**, **config overlay**, and
**duration**. `/run`, `/e2e`, and `/diagnose` resolve `$ARGUMENTS` through this file. The nightly
`/acc-sweep` Step 2.5 re-seed (`/e2e tracks/scenarios/<name>.yml`) also depends on it.

**Since 2026-11-15 (T-ACC-SCENARIO-OVERLAY-DROP) every scenario YAML ALSO names its overlay in a `# config:` header that `start_av_stack.sh` applies when no `--config` is given, and lint `scenario_config_overlay` FAILs a run without it — keep this table and the header in agreement (`tests/test_scenario_config_overlay.py`).**

**Why this file exists (2026-10-12, T-ACC-H8-OVERLAY-DROP).** It was missing for months; `/e2e` fell
back to "convention" and on Night-61 launched the fresh H8 and G1 re-seeds with **no `--config` overlay**.
H8 then ran at the base 12 m/s target instead of its scenario 15 m/s, could not close on a lead that
starts beyond radar range, never engaged ACC, and the composite collapsed to 80.9 (a FALSE regression that
looked like the curvature-sign promotion but was an overlay-application bug — the recording's
`runtime_config_json` showed `target_speed 12.0` and no overlay path). G1 survived only because grade
following does not need the closing speed. **An ACC scenario MUST be launched with both its track YAML and
its ACC overlay.** Verify after any re-seed: the recording's merged config must show the overlay's
`control.longitudinal.target_speed`, not the base 12.0.

---

## Launch command

**Lane-change scenarios (L2–L5, highway_3lane):** the verdict is `python3 tools/analyze/lane_change_scenario_gate.py <recording>` (2026-11-14) — not
the ACC cards; see `.claude/commands/acc-sweep.md`. Their `track_id` is the YAML stem, one per scenario.

**Corridor scenarios (C1–C6, I-79 corridors, 2026-11-27; C4 / C5 2026-11-29; C6 2026-11-30):** the road is a COPY of a `tracks/corridors/` file (the
scenario's `# base:` header), the overlay is `config/acc_corridor.yaml`. C1 and C4 are lane-change scenarios — the gate tool judges each on
its own two-lane table (C4: one justified abort of the pass, then the pass and the return). C2 / C3 / C5 / C6 are FOLLOWING scenarios judged on
their `Expected:` line like H5 / H3 / H2; the gate tool has no table for them (exit 3). C6 is C1 with the passing lane occupied (120 s).

```bash
./start_av_stack.sh --skip-unity-build-if-clean \
  --config config/<overlay>.yaml \
  --track-yaml <track-yaml> \
  --duration <seconds>
```

- For ACC scenarios the track YAML **is** the scenario file under `tracks/scenarios/` (it carries the
  base road geometry plus the `lead_vehicle` block); the overlay carries the ACC block and the scenario
  speed target. Both are required — omitting `--config` silently runs the base 12 m/s stack.
- For the lateral base tracks, `--config` is omitted on `hill_highway` (auto-derived q_lat); the others
  take no overlay either unless a specific experiment config is named.
- `--ego-initial-speed <m/s>` starts the drive at that speed (2026-11-25, T-CAP-ROLLING-START; `0` = from rest). It is a start
  OVERRIDE: the recording carries `EXPERIMENT=start_override:ego_initial_speed`, every freshest-per-scenario picker and the suite
  ledger reject it, and it is never a scenario's nightly sample. No scenario declares a rolling start in its own file.

---

## ACC scenarios

| Scenario | Aliases | Track YAML | Config overlay | Duration | Premise (target / lead) |
|---|---|---|---|---|---|
| `autobahn_a1_steady` | a1, autobahn steady | `tracks/scenarios/autobahn_a1_steady.yml` | `config/acc_autobahn.yaml` | 120 | ego 12 / lead 11.5 steady |
| `autobahn_a2_hard_brake` | a2, autobahn brake | `tracks/scenarios/autobahn_a2_hard_brake.yml` | `config/acc_autobahn.yaml` | 120 | ego 12 / lead 20→brake |
| `highway_h2_steady` | h2, steady | `tracks/scenarios/highway_h2_steady.yml` | `config/acc_highway.yaml` | 90 | lead 12 steady |
| `highway_h3_hard_brake` | h3, hard brake | `tracks/scenarios/highway_h3_hard_brake.yml` | `config/acc_highway.yaml` | 90 | lead 12→brake |
| `highway_h4_accel_away` | h4, accel away | `tracks/scenarios/highway_h4_accel_away.yml` | `config/acc_highway.yaml` | 120 | lead 8→accel |
| `highway_h5_stop_go` | h5, stop go | `tracks/scenarios/highway_h5_stop_go.yml` | `config/acc_highway.yaml` | 90 | lead 8 stop-and-go |
| `highway_h6_close_gap` | h6, close gap | `tracks/scenarios/highway_h6_close_gap.yml` | `config/acc_highway.yaml` | 120 | lead 5 close gap |
| `highway_h7_straight_catchup` | h7, straight catchup | `tracks/scenarios/highway_h7_straight_catchup.yml` | `config/acc_highway.yaml` | 120 | ego 15 / lead 10, straight |
| `highway_h8_curve_catchup` | h8, curve catchup | `tracks/scenarios/highway_h8_curve_catchup.yml` | `config/acc_highway.yaml` | 90 | **ego 15 / lead 10, lead detected from the start ≈ 185 m ahead; long catch-up from rest, then following through the R500 S-curve** |
| `highway_h9_adjacent_lane_parallel_reject` | h9, adjacent reject | `tracks/scenarios/highway_h9_adjacent_lane_parallel_reject.yml` | `config/acc_highway.yaml` | 90 | adjacent-lane lead, must NOT engage |
| `highway_h10_oncoming_straight_reject` | h10, oncoming reject | `tracks/scenarios/highway_h10_oncoming_straight_reject.yml` | `config/acc_highway.yaml` | 90 | oncoming lead, must NOT engage |
| `highway_h11_freeflow_mild_curve` | h11, freeflow | `tracks/scenarios/highway_h11_freeflow_mild_curve.yml` | `config/acc_highway.yaml` | 90 | lateral-only, no lead in range |
| `hill_g1_grade_following` | g1, grade following | `tracks/scenarios/hill_g1_grade_following.yml` | `config/acc_hill_highway.yaml` | 90 | lead 5.5 up/down grade |
| `hill_g2_stop_on_grade` | g2, stop on grade | `tracks/scenarios/hill_g2_stop_on_grade.yml` | `config/acc_hill_highway.yaml` | 90 | lead 10→stop on grade |
| `highway_3lane_l2_pass_slow_lead` | l2, pass slow lead, lane change | `tracks/scenarios/highway_3lane_l2_pass_slow_lead.yml` | `config/acc_highway.yaml` (+ `config/exp_ab_lane_change_on.yaml` while the behaviour is kill-switched — merge, never two `--config`; 2026-11-13 gate arm `config/exp_ab_slip_curvature_reference.yaml` = lane change ON + `mpc_heading_slip_curvature_source: reference`) | 90 | ego 15 / lead 10 in the ego lane of three; MOBIL changes 2 → 1 and passes (T-CAP-MULTILANE-HIGHWAY Phase 3) **PROMOTED 2026-11-13 12:30** (lane change ON in the base; path sized for the car's budget, ρ 0.47: 5.58 s, accel p95 0.82–0.95). |
| `highway_3lane_l4_stay_when_unsafe` | l4, stay when unsafe, lane change in traffic | `tracks/scenarios/highway_3lane_l4_stay_when_unsafe.yml` | `config/acc_highway.yaml` | 90 | L2 + a 10 m/s lane-1 actor that ends ≈ 15 m behind the ego: MOBIL's safety term must hold lane 2 (0 changes, `unsafe_follower`) — Phase 4, 2026-11-14 |
| `highway_3lane_l3_abort_accelerating_follower` | l3, abort, lane change in traffic | `tracks/scenarios/highway_3lane_l3_abort_accelerating_follower.yml` | `config/acc_highway.yaml` | 90 | L2 + a lane-1 follower safe at the commit that accelerates 8 m/s² from 18.6 s: one commit, one `aborted_follower` before progress 0.5 — Phase 4 |
| `highway_3lane_l5_pass_and_return` | l5, pass and return, keep-right | `tracks/scenarios/highway_3lane_l5_pass_and_return.yml` | `config/acc_highway.yaml` | 90 | L2's layout with the keep-right bias: 2 → 1 then 1 → 2, both success — Phase 4 |
| `highway_3lane_l3b_late_follower_commit_past` | l3b, late follower, commit past | `tracks/scenarios/highway_3lane_l3b_late_follower_commit_past.yml` | `config/acc_highway.yaml` | 90 | L3 with the follower reacting 2.0 s late (cap 16 m/s): the planner must commit past the point of no return, not abort — 2026-11-15 |
| `highway_3lane_l3c_reactive_aggressive_follower` | l3c, reactive follower | `tracks/scenarios/highway_3lane_l3c_reactive_aggressive_follower.yml` | `config/acc_highway.yaml` | 90 | L3b with the follower uncapped (v0 25) and REACTIVE (`reaction: idm`): commit past, the follower holds back within b — 2026-11-15 |
| `highway_3lane_l3d_two_reactive_followers` | l3d, two followers | `tracks/scenarios/highway_3lane_l3d_two_reactive_followers.yml` | `config/acc_highway.yaml` | 90 | L3c + a SECOND reactive follower behind the first (layout +40 m): same ego decision, actor-behind-actor following without contact, braking attributed to the ego only after its commit — 2026-11-16 |
| `i79_nb_km37_c1_pass_and_return` | c1, corridor pass | `tracks/scenarios/i79_nb_km37_c1_pass_and_return.yml` | `config/acc_corridor.yaml` | 120 | 12 m/s / lead 120 m ahead at a constant 8 m/s, passing lane free: pass 1 → 0 then return 0 → 1, both on the R889 left arc, +0.6 … +3.0 % grade — verdict from the gate tool (C1 table) — 2026-11-27 |
| `i79_nb_km53_c2_stop_go_blocked` | c2, corridor stop go | `tracks/scenarios/i79_nb_km53_c2_stop_go_blocked.yml` | `config/acc_corridor.yaml` | 90 | 12 m/s / start at station 300 m; lead 20 m ahead on H5's 0↔8 m/s 20 s sinusoid, a second actor on the same profile beside it in the passing lane: stop-and-go FOLLOWING on a +3.5 % climb, 0 lane changes — 2026-11-27 |
| `i79_nb_km3_c3_hard_brake` | c3, corridor hard brake | `tracks/scenarios/i79_nb_km3_c3_hard_brake.yml` | `config/acc_corridor.yaml` | 90 | 12 m/s / lead 30 m ahead at 10 m/s, brakes at t = 45 s (3 m/s²) to 3 m/s on the −2.9 % descent; this copy declares `lane_change_permitted: false` — 2026-11-27 |
| `i79_nb_km37_c4_abort_accelerating_follower` | c4, corridor abort | `tracks/scenarios/i79_nb_km37_c4_abort_accelerating_follower.yml` | `config/acc_corridor.yaml` | 120 | C1 plus a lane-0 actor at 8 m/s that the ego passes on its right and that accelerates (8 m/s² toward 25 m/s) 0.5 s after the ego commits 1 → 0: ONE justified abort of the pass, the body stays in lane 1, then the pass and the return — verdict from the gate tool (C4 table) — 2026-11-29 |
| `i79_nb_km3_c5_brake_to_stop` | c5, corridor brake to stop | `tracks/scenarios/i79_nb_km3_c5_brake_to_stop.yml` | `config/acc_corridor.yaml` | 90 | C3 with the lead braking (3 m/s²) to a STANDSTILL at t = 45 s and staying stopped on the −2.9 % descent; `lane_change_permitted: false`; the car stops once and stands since `acc.standstill_launch_mode: idm_admission` (T-ACC-STANDSTILL-GAP-CREEP, fixed 2026-11-29; a creep toward the stopped lead is a regression — lint `standstill_creep` WARN since 2026-11-30) — 2026-11-29 |
| `i79_nb_km37_c6_steady_follow_blocked` | c6, corridor steady follow | `tracks/scenarios/i79_nb_km37_c6_steady_follow_blocked.yml` | `config/acc_corridor.yaml` | 120 | 12 m/s / C1's lead (30 m ahead, constant 8 m/s) with a second actor at the same speed beside it in the passing lane: steady FOLLOWING down the −3.7 % descent, through the sag and up the +2.95 % climb (R1591 / R889 / R2196 left); settled bumper gap 24.6 m, settled by station ≈ 222 m on the harness twin; passing stays permitted, MOBIL reads `no_incentive` — 2026-11-30 |
| `i79_nb_km53_c7_stop_go_free_lane` | c7, corridor stop-go free lane | `tracks/scenarios/i79_nb_km53_c7_stop_go_free_lane.yml` | `config/acc_corridor.yaml` | 90 | 12 m/s / C2's stop-and-go lead (0↔8 m/s, 20 s) 20 m ahead on the +3.5 % climb with the passing lane EMPTY: a FOLLOWING test since the lead-aware in-time guard (2026-12-02) — the fitting window is shorter than the 1 s confirmation, so no commit; a `failed` change is the regression it catches — 2026-12-02 |

`config/acc_highway.yaml` sets `control.longitudinal.target_speed: 15.0`; `config/acc_autobahn.yaml`
and `config/acc_hill_highway.yaml` set their own. The overlays are the minimal 2026-10-09 form (ACC block
+ scenario speed keys, no `_inherits`); the archived full stacks are under `config/legacy/`.
`config/acc_corridor.yaml` (2026-11-27) is the ACC block ONLY, equal to acc_highway's: corridor scenarios run at the base 12 m/s target under
the corridor's posted limits, so it carries no speed key (pinned by `tests/test_scenario_config_overlay.py`).

---

## Lateral base tracks

| Track | Aliases | Track YAML | Config overlay | Duration |
|---|---|---|---|---|
| `s_loop` | sloop, s loop | `tracks/s_loop.yml` | (none) | 60 |
| `highway_65` | highway, hwy, 65 | `tracks/highway_65.yml` | (none) | 60 |
| `hairpin_15` | hairpin, 15 | `tracks/hairpin_15.yml` | (none) | 60 |
| `sweeping_highway` | sweeping | `tracks/sweeping_highway.yml` | (none) | 60 |
| `mixed_radius` | mixed | `tracks/mixed_radius.yml` | (none) | 60 |
| `hill_highway` | hill, hill highway | `tracks/hill_highway.yml` | (none — auto-derived q_lat) | 60 |

Durations are the values that have been producing converging, gate-valid recordings. A scenario that needs
more convergence time (the catch-up / close-gap / accel-away / autobahn cases) is set to 120 s; the steady
and reject cases are 90 s. Change a duration only with a reason, and never compare a detection rate or a
composite across two different durations without stating both.

## Corridor sections (generated real roads — T-CAP-REAL-CORRIDOR-I79)

| Section | Aliases | Track YAML | Config overlay | Duration | Premise |
|---|---|---|---|---|---|
| `i79_nb_km53_climb` | i79, i79 climb, corridor | `tracks/corridors/i79_nb_km53_climb.yml` | none (base config) | 430 | I-79 nb km 53.2–57.7 north of Pittsburgh: 2.5 km climb at ~3.5 %, crest, −3 % descent, R501–R550 arcs, 2 lanes, posted 70 mph; 60 m level lead-in; ego at the 12 m/s target, no traffic |
| `i79_nb_km37_rolling` | i79 rolling, corridor 2 | `tracks/corridors/i79_nb_km37_rolling.yml` | none (base config) | 430 | I-79 nb km 37.3–41.8: rolling −3.7 … +3.6 % with crests and sags, R ≥ 343 m (regenerated 2026-11-21, shape max 1.43 m), 2 lanes, posted 70 mph; 60 m level lead-in; ego at the 12 m/s target, no traffic |
| `i79_nb_km37_rolling_noleadin` | i79 rolling no lead-in | `tracks/corridors/i79_nb_km37_rolling_noleadin.yml` | none (base config) | 430 | The SAME 4.5 km as `i79_nb_km37_rolling`, regenerated 2026-11-23 with `--lead-in-m 0`: the file starts on the R1591 left arc at −3.74 % (48 segments, 4,500 m in plan view). The test section for O3 clauses 1 and 3 (T-O3-CORRIDOR-FIRST-METRE); the four O1 sections keep their lead-in. Launch with NO `--start-distance`; ego at the 12 m/s target, no traffic |
| `i79_nb_km3_steep_curve` | i79 steep, corridor 3 | `tracks/corridors/i79_nb_km3_steep_curve.yml` | none (base config) | 430 | I-79 nb km 3.0–7.5: the corridor's steepest 2-lane grade (−4.9 %) on its tightest curve (R350), posted 55 mph; 60 m level lead-in; ego at the 12 m/s target, no traffic (O1) |
| `i79_nb_km180_descent` | i79 descent, corridor 4 | `tracks/corridors/i79_nb_km180_descent.yml` | none (base config) | 430 | I-79 nb km 180.0–184.5 near Erie: the corridor's longest continuous ≥ 2 % descent (2.25 km, to −3.0 %), R ≥ 1017 m, 2 lanes, posted 70 mph; 60 m level lead-in; ego at the 12 m/s target, no traffic (O1) |
