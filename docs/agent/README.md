# AV Stack — Agent Memory: Project Overview

**Last updated:** 2026-12-07 16:30 EST — junction preview implemented; static camera screen fails, mounted-camera evidence next. Previous: 2026-12-07 15:13 EST — connected geometry/candidate handoff implemented.

**O4 junction preview — 2026-12-07 16:30 EST:** Source-bound unioned pavement, clipped edge paint, dashed dividers and a separate physical gore now render through an opt-in Unity camera preview. All19surface checks and32native checks pass; total fixture road-edge sampling/grid/float bound is0.40843mm. The corrected seven RGB/paint pairs agree100%, but the unchanged CNN fails the registered static development screen; the invalid blank-startup attempt and every model failure are retained. These simplified cameras do not establish mounted-camera or driving readiness. Normal camera-led mainline control is unchanged, and branch feedback stays blocked. Next: representative mounted-camera junction evidence, then unique image-road membership, station covariance propagation and all-writer physical exits before merges. Contract: `docs/plans/o4-junction-surface-2026-12-07.md`; evidence: `data/reports/o4_junction_surface_2026-12-07.json`; physical cases: `docs/plans/o4-controlled-exit-cases-2026-12-07.md`.

**Camera-led lane feedback released — 2026-12-07 08:04 EST:** `camera_lane_map_context` is the normal lateral-feedback default. All 39 registered cases in each display regime pass (78 unique cells), five matched baseline/camera pairs per regime pass, and both normal-default loading probes pass. Minimum actual moving camera-command availability 99.1786%; minimum layer 96.0037; minimum empirical position/body/course three-sigma coverage 100.0000%; maximum lane-position estimation error 0.05526 m. Measured maneuver tracking overhead is at most 0.1950, within the unchanged 0.50 reserve. The frozen refined CNN, speeds, controller laws/gains, scoring bars and 200 ms native freshness deadline are unchanged. Maps still provide route geometry and assisted GNSS/map-station localization; own sensors are simulated, and rear traffic remains `gt_lane_table`. Raw truth stays separate for grading/protection; unavailable camera state requests a stop and never a truth-steering fallback. Eighty byte-identical qualified recordings are published; failed and interrupted attempts remain uncredited. Rollback: `config/exp_ab_lane_reference_lane_model.yaml`. See `docs/plans/perception-lane-feedback-integration-report-2026-12-06.md` and `data/reports/perception_lane_feedback_release_2026-12-06.json`. O4 topology/route intent, then exits and merges, is next; implementation plan: `docs/plans/o4-exits-onramps-master-plan-2026-12-06.md`.



**Historical command-timing checkpoint — 2026-12-06:** Six fresh highway/hairpin/hill ×awake/asleep cells PASS with7,722images and7,723verified first physics-input commands; camera+interframe writers exercised in every cell, zero event gaps/conflicting IDs/collision/e-stop/lintFAIL or physical asleep wakes. Python queue/send events and Unity receive/input-copy/physics use are distinct; held commands retain first application time and growing sampled image age. Both initial launch and mixed-callback clock-check misses remain preserved. Full6,714pass/16skip/8xfail; isolated4pass+existingXPASS; Unity6EditModepasses. Neural weights/config/control laws/scoring unchanged; runtime steering remainslane_model. Uncertainty calibration, boundary association, all-writer camera integration and paired/39x2closed-loop qualification remain before O4. `docs/plans/perception-command-clock-report-2026-12-06.md`, `data/reports/perception_command_clock_validation_2026-12-06.json`.

**Current work:** Camera-led lateral feedback remains qualified/default. O4 connected geometry, quarantined handoff and junction preview are implemented; representative mounted-camera evidence, road membership and station uncertainty qualification precede exit steering and merges.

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
| Testing | pytest; latest regression: 7007 parallel passes; isolated integration 14 pass/timing 4 pass + existing XPASS; Unity 21 EditMode pass (2026-12-07) |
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
