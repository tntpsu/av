# AV Stack — Agent Memory: Project Overview

**Last updated:** 2026-12-06 08:31 — GitHub CI aligned with the validated Python runtime and isolated timing policy. Previous: 2026-12-06 08:14 — capture-clock gate and causal geometry replay verified; motion/command-age and uncertainty gates remain.
**Current work:** perception-led lane feedback before O4 exits/merges; offline motion observer and direct-capture geometry implemented. Exact pose/command timing, uncertainty and maneuver qualification remain; production steering is map/Unity-assisted. O5 detector criteria remain met.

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
| Testing | pytest; latest full non-timing suite: 6,601 passed (2026-12-06) |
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
