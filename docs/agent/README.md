# AV Stack — Agent Memory: Project Overview

**Last updated:** 2026-12-08 18:46 EST — native observation/camera uncertainty development pass. Previous: 2026-12-08 16:05 EST — world-input projection and synthetic shadow replay pass.

**O4 native camera/merge advice — targeted development pass:** Four fresh 35-second mainline clips pass with traffic/empty controls in both display regimes. Actual native body/actor observations are joined to the camera estimate and its full current covariance for advisory gap planning. No active merge authority. Runtime shadow binding, future execution/holding uncertainty and physical ramp integration follow; tonight's frozen exits remain separate. Plan: `docs/plans/o4-native-camera-merge-shadow-2026-12-08.md`; evidence: `data/reports/o4_native_camera_merge_shadow_2026_12_08.json`.

**O4 world-input shadow component — isolated development pass:** Branch `codex/onramp-gap-planner` now projects source-bound world bodies from a distinct adjacent ramp and mainline into the adviser frame. All 16 fixed input cases and 394 focused tests pass, including 61 new world/replay checks. Seventeen synthetic HDF5 shadow traces replay exactly; tampering and overwrite are refused. Original clocks, complete coverage, persistent body identity, footprint containment, explicit permission and body-padded map no-cross vetoes are required. This consumer supports straight uniform corridors with explicitly zero input uncertainty. This earlier distinct-ramp consumer remains exact-input only; the separate native mainline/current-camera component above now passes. Live runtime/PhilViz binding and physical merge qualification remain pending; every output is advisory and unqualified. Plan: `docs/plans/o4-merge-world-shadow-2026-12-08.md`; report: `data/reports/o4_merge_world_shadow_development_2026_12_08.json`. Original exit sources and the 21:00 EST task remain unchanged. Publication/exact-head CI receipts belong to draft PR #6.

**O4 on-ramp advisory planning — isolated development pass:** The `codex/onramp-gap-planner` branch adds a reusable gap/speed adviser without runtime command authority. All 14 primary cells and four controls pass in two offline time-step patterns, including slower-flow speed matching, early reachable abort and explicit late/past-abort reporting. The 239 focused tests pass; 321 independent forward gap checks pass. Fresh complete target-lane coverage and explicit source-approach clearance are required. Existing velocity-profile, IDM/MOBIL and lane-change owners remain unchanged. This is headless evidence using declared `gt_lane_table` assistance, not live projection, camera delivery or physical merge qualification. The original exit checkout and its 21:00 EST qualification stay frozen. Plan: `docs/plans/o4-onramp-gap-speed-planner-2026-12-08.md`; report: `data/reports/o4_onramp_planner_development_2026_12_08.json`. Branch publication and exact-head CI are recorded on the draft PR; native integration follows qualified exits.

**Validation workflow:** Read [testing.md](testing.md) before selecting live runs: targeted design checks, then a separate frozen full milestone qualification, normally overnight. Routine nightly maintenance is different coverage.

**O4 physical exits — focused qualification passes; full sweep tonight:** All16physical exit cases pass in both displays, as do all10feature-on matched comparisons. All10feature-off fork comparators fail and remain reported. The18valid original highway recordings pass partial analysis;60original cells and4default/rollback probes remain. Two display-interrupted recordings are retained without credit. The user requested selective daytime checks and a separate full qualification tonight; the one-time21:00EST task resumes the prepared frozen continuation. Tested executable head9fa283c has exact-head CI success; full7,273Python/four isolated timing/44native checks pass. No CNN/gain/speed/gate/default change. Root rear/side traffic is declared simulator assistance; branch rear/side remains unknown. Full milestone completion, publication and exact-final-head CI remain pending. Report: `data/reports/o4_exit_execution_focused_2026_12_08.json`.

**O4 moving-junction perception — 2026-12-08 00:35 EST:** Continuous joint station/lateral/body-heading estimation and full covariance are validated in shadow on two fresh native drives (awake/asleep), with four causal main/alternate-chart replays. Minimum moving availability and uncertainty eligibility 99.5106%; all station/lateral/body/course empirical three-sigma coverage 100%; maximum lateral error 0.02126 m. Four coordinate changes preserve world pose, covariance and original image identity; overlapping paint IDs remain unresolved where appropriate. Localization is explicitly ideal simulator GNSS/map assistance, exposing scalar analytic station only. Frozen CNN, normal mainline camera-feedback default, controllers, speeds and gates are unchanged. Conservative matching acceleration preserves exact hypotheses and full estimator sequences. This is offline moving-shadow evidence, without live command-delivery or physical exit completion credit. Next: shared physical branch path/collider and all-writer integration, then the seven registered exits plus original 39×2 matrix before promotion; merges follow exits. Contract: `docs/plans/o4-moving-junction-perception-2026-12-07.md`; report: `data/reports/o4_moving_junction_perception_2026-12-07.json`.

**Historical O4 actual-camera and visible-paint study — 2026-12-07 19:15 EST:** The real car camera/hood now captures source-bound junction paint. Native projection and root-render controls pass; the unchanged runtime decoder has 1.08–2.05 px nearest-paint p95 error across 22 observed side sets. The quarantined matcher finds unique boundary hypotheses in 10/11 static images (maximum lateral error 0.02352 m). The remaining fork image retains a pose candidate while boundary identity stays unresolved and unavailable. The original 80% native-pixel screen remains FAIL, but its exact output-grid/hood ceiling is only 60.4–71.1%; that diagnostic cannot determine retraining or release. No training, new drive, default change or exit steering occurred. Next: causal hypothesis fusion, joint station covariance, then common-path/all-writer integration and registered physical exits in both display states. Contract: `docs/plans/o4-mounted-camera-visible-paint-2026-12-07.md`; evidence: `data/reports/o4_mounted_camera_visible_paint_2026-12-07.json`. Mainline camera-led qualification remains unchanged.

**Camera-led lane feedback released — 2026-12-07 08:04 EST:** `camera_lane_map_context` is the normal lateral-feedback default. All 39 registered cases in each display regime pass (78 unique cells), five matched baseline/camera pairs per regime pass, and both normal-default loading probes pass. Minimum actual moving camera-command availability 99.1786%; minimum layer 96.0037; minimum empirical position/body/course three-sigma coverage 100.0000%; maximum lane-position estimation error 0.05526 m. Measured maneuver tracking overhead is at most 0.1950, within the unchanged 0.50 reserve. The frozen refined CNN, speeds, controller laws/gains, scoring bars and 200 ms native freshness deadline are unchanged. Maps still provide route geometry and assisted GNSS/map-station localization; own sensors are simulated, and rear traffic remains `gt_lane_table`. Raw truth stays separate for grading/protection; unavailable camera state requests a stop and never a truth-steering fallback. Eighty byte-identical qualified recordings are published; failed and interrupted attempts remain uncredited. Rollback: `config/exp_ab_lane_reference_lane_model.yaml`. See `docs/plans/perception-lane-feedback-integration-report-2026-12-06.md` and `data/reports/perception_lane_feedback_release_2026-12-06.json`. O4 physical exits, then merges, follow the implemented topology/intent slice; implementation plan: `docs/plans/o4-exits-onramps-master-plan-2026-12-06.md`.



**Historical command-timing checkpoint — 2026-12-06:** Six fresh highway/hairpin/hill ×awake/asleep cells PASS with7,722images and7,723verified first physics-input commands; camera+interframe writers exercised in every cell, zero event gaps/conflicting IDs/collision/e-stop/lintFAIL or physical asleep wakes. Python queue/send events and Unity receive/input-copy/physics use are distinct; held commands retain first application time and growing sampled image age. Both initial launch and mixed-callback clock-check misses remain preserved. Full6,714pass/16skip/8xfail; isolated4pass+existingXPASS; Unity6EditModepasses. Neural weights/config/control laws/scoring unchanged; runtime steering remainslane_model. Uncertainty calibration, boundary association, all-writer camera integration and paired/39x2closed-loop qualification remain before O4. `docs/plans/perception-command-clock-report-2026-12-06.md`, `data/reports/perception_command_clock_validation_2026-12-06.json`.

**Current work:** Complete world-input shadow review/CI in the isolated branch; develop the qualified native observation producer and camera-uncertainty adapter next. The frozen physical exit qualification remains scheduled for 21:00 EST. Active merge integration follows its required gates.

---

## Purpose

A complete autonomous vehicle (AV) pipeline running inside a **Unity 6.4 (6000.4.1f1, URP 17.4)** simulation. The stack handles perception, trajectory planning, and vehicle control for lane-keeping. This is a research/development system — not production safety-critical.

---

## Tech Stack

| Layer | Language / Libraries |
|---|---|
| Simulation | Unity 6.4 / 6000.4.1f1 (C#), URP 17.4 |
| Core stack | Python 3.14.3 (local and GitHub CI) |
| ML / Vision | PyTorch ≥ 2.0, OpenCV ≥ 4.8, scikit-learn |
| API bridge | FastAPI + uvicorn (async) |
| Data storage | HDF5 via h5py |
| Numerics | NumPy, SciPy, Pandas |
| Testing | pytest; latest regression 7145 parallel passes plus one isolated performance recovery /16 skipped /8 xfailed; isolated timing 4 passed + existing XPASS; native 39 EditMode passed |
| Visualization | Flask-based web tool (PhilViz), Matplotlib |
| Config | YAML (config/av_stack_config.yaml, ~17 KB) |

---

## Major Folders

```
av/
├── av_stack/orchestrator.py   # Main orchestrator — read the relevant sections before editing
├── config/av_stack_config.yaml  # All tuning parameters (100+ params)
├── perception/                # Lane detection (ML + CV fallback)
├── trajectory/                # Path planning and speed planning
├── control/                   # PID / Pure Pursuit / Stanley controllers
├── bridge/                    # FastAPI Unity↔Python bridge
├── data/                      # HDF5 recorder and replay
├── tools/
│   ├── analyze/               # 50+ analysis scripts (primary diagnostic workflow)
│   └── debug_visualizer/      # PhilViz — web-based frame inspector (port 5001)
├── tests/                     # Unit, harness, recording, scoring and contract tests
├── tracks/                    # YAML track definitions (s_loop, oval, highway_65…)
├── docs/                      # Documentation (ARCHITECTURE, TODO, ROADMAP, agent/)
└── unity/AVSimulation/        # Unity project (C# bridge, scene)
```

---

## Development Stage

**Stage 2: Robustness, Infrastructure & Speed Expansion.** The next outcome is O4 exits/merges; O5 registered perception criteria and O2 traffic criteria are met.
Use `docs/agent/roadmap.md` for outcome order and acceptance criteria, and `current_state.md` / `tasks.md` for the current experiment.

---

## Key Entry Points

| Purpose | Command |
|---|---|
| Run AV stack | `./start_av_stack.sh --skip-unity-build-if-clean --track-yaml tracks/s_loop.yml --duration 60` |
| Ground truth baseline | `./start_ground_truth.sh --track-yaml tracks/s_loop.yml --duration 60` |
| Quick summary | `python tools/analyze/analyze_drive_overall.py --latest` |
| Frame inspector | `python tools/debug_visualizer/server.py` → http://localhost:5001 |
| A/B test | `python tools/analyze/run_ab_batch.py --help` |

---

## Related Memory Files

- `docs/agent/architecture.md` — system components, data flow, execution sequence
- `docs/agent/current_state.md` — active work, incomplete items, known issues
- `docs/agent/tasks.md` — structured task list with priorities
- `docs/agent/performance.md` — measured cadence/latency baseline, bottleneck
  attribution, and the lockstep proposal (read before any FPS work)
