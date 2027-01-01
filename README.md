# Autonomous Vehicle Stack for Unity 3D Simulation

[Capability dashboard](docs/agent/capability_dashboard.md) · [Interactive view](docs/agent/capability_dashboard.html) · Current driving priority, evidence, blockers and next steps.

C29 controlled departure/continuation selective design checks pass in all six awake/asleep cases. [Evidence and limits](data/reports/o4_response_departure_c29_2026_12_18/completed-design/README.md) · [Next: actual reachable return](docs/plans/response-return-c30-2026-12-18.md). Final publication-head CI is verified separately; no default promotion or full traffic-exit qualification.

**O4 moving-junction perception — 2026-12-08 00:35 EST:** Continuous joint station/lateral/body-heading estimation and full covariance are validated in shadow on two fresh native drives (awake/asleep), with four causal main/alternate-chart replays. Minimum moving availability and uncertainty eligibility 99.5106%; all station/lateral/body/course empirical three-sigma coverage 100%; maximum lateral error 0.02126 m. Four coordinate changes preserve world pose, covariance and original image identity; overlapping paint IDs remain unresolved where appropriate. Localization is explicitly ideal simulator GNSS/map assistance, exposing scalar analytic station only. Frozen CNN, normal mainline camera-feedback default, controllers, speeds and gates are unchanged. Conservative matching acceleration preserves exact hypotheses and full estimator sequences. This is offline moving-shadow evidence, without live command-delivery or physical exit completion credit. Next: shared physical branch path/collider and all-writer integration, then the seven registered exits plus original 39×2 matrix before promotion; merges follow exits. Contract: `docs/plans/o4-moving-junction-perception-2026-12-07.md`; report: `data/reports/o4_moving_junction_perception_2026-12-07.json`.

**Historical O4 actual-camera and visible-paint study — 2026-12-07 19:15 EST:** The real car camera/hood now captures source-bound junction paint. Native projection and root-render controls pass; the unchanged runtime decoder has 1.08–2.05 px nearest-paint p95 error across 22 observed side sets. The quarantined matcher finds unique boundary hypotheses in 10/11 static images (maximum lateral error 0.02352 m). The remaining fork image retains a pose candidate while boundary identity stays unresolved and unavailable. The original 80% native-pixel screen remains FAIL, but its exact output-grid/hood ceiling is only 60.4–71.1%; that diagnostic cannot determine retraining or release. No training, new drive, default change or exit steering occurred. Next: causal hypothesis fusion, joint station covariance, then common-path/all-writer integration and registered physical exits in both display states. Contract: `docs/plans/o4-mounted-camera-visible-paint-2026-12-07.md`; evidence: `data/reports/o4_mounted_camera_visible_paint_2026-12-07.json`. Mainline camera-led qualification remains unchanged.

**Camera-led lane feedback released — 2026-12-07 08:04 EST:** `camera_lane_map_context` is the normal lateral-feedback default. All 39 registered cases in each display regime pass (78 unique cells), five matched baseline/camera pairs per regime pass, and both normal-default loading probes pass. Minimum actual moving camera-command availability 99.1786%; minimum layer 96.0037; minimum empirical position/body/course three-sigma coverage 100.0000%; maximum lane-position estimation error 0.05526 m. Measured maneuver tracking overhead is at most 0.1950, within the unchanged 0.50 reserve. The frozen refined CNN, speeds, controller laws/gains, scoring bars and 200 ms native freshness deadline are unchanged. Maps still provide route geometry and assisted GNSS/map-station localization; own sensors are simulated, and rear traffic remains `gt_lane_table`. Raw truth stays separate for grading/protection; unavailable camera state requests a stop and never a truth-steering fallback. Eighty byte-identical qualified recordings are published; failed and interrupted attempts remain uncredited. Rollback: `config/exp_ab_lane_reference_lane_model.yaml`. See `docs/plans/perception-lane-feedback-integration-report-2026-12-06.md` and `data/reports/perception_lane_feedback_release_2026-12-06.json`. O4 physical exits, then merges, follow the opt-in topology/intent slice; implementation plan: `docs/plans/o4-exits-onramps-master-plan-2026-12-06.md`.


A complete autonomous vehicle stack implementing perception, trajectory planning, and control for Unity 3D simulation. This project implements single-camera lane following with ground truth following capabilities and comprehensive analysis tools.

**Status — 2026-12-07:** Camera-led lane feedback is the normal steering source, qualified on39cases in both display states. Maps provide planning/localization context and surrounding traffic retains simulated assistance. O4 passive route intent is opt-in; physical exits and merges remain open.

Active work: [O4 exit/merge plan](docs/plans/o4-exits-onramps-master-plan-2026-12-06.md), with [actual-camera paint hypotheses](docs/plans/o4-mounted-camera-visible-paint-2026-12-07.md) implemented in research code. Joint moving-junction uncertainty/fusion are validated in shadow; shared physical branch/all-writer integration and actual exit qualification are next. [Perception feedback qualification](docs/plans/perception-lane-feedback-integration-report-2026-12-06.md) remains the frozen baseline.

## Current System State

### ✅ Implemented Features

- **Perception**: Segmentation-based lane detection (default) with CV fallback (color masks, edge detection, Hough lines) and polynomial fitting
- **Trained Segmentation Model**: Refined `segnet_rgb_refine_v1` checkpoint is the default (SHA256 `0f248764…`); the exact April checkpoint remains available for rollback. The loader accepts both formats and records the loaded-byte fingerprint.
- **Trajectory Planning**: Rule-based path planning with reference point smoothing and bias correction
- **Control**: LMPC by default, Stanley on tight curves and at low speed, with Pure Pursuit as solver-failure fallback. The active lane-position feedback comes from camera estimates with mapped planning/localization context; the map/Unity lane model is an explicit rollback.
- **Speed Planning**: Jerk-limited speed planner for smooth curve and limit transitions
- **ACC / Lead Following**: Same-lane lead following on validated highway scenarios with producer-side lead association and continuity tracking
- **Single-Actor Wrong-Target Coverage**: Isolated adjacent-lane same-direction and oncoming straight reject scenarios for ACC validation
- **Ground Truth Following**: Direct velocity control mode for precise ground truth path following
- **Data Recording**: Automatic HDF5 recording of all frames, vehicle state (including Unity time/frame count), control commands, and ground truth data
- **Analysis Tools**: Comprehensive analysis suite for evaluating drive performance
- **Debug Visualizer**: PhilViz displays recorded data and exports whole drives, trims, or ordered multi-drive MP4 clips; speed/maneuver labels default ON.
- **Testing**: Extensive test suite covering control, trajectory, perception, and integration scenarios
- **Standalone Unity Player Workflow**: Build and run the Unity player directly from scripts for automated testing

### Operational Design Domain
See [docs/ODD.md](docs/ODD.md) for the system's operational design domain — track constraints, sensor assumptions, control modes, and known limitations.

Current traffic-model scope:
- lead following, passing/return and abort scenarios on the registered highway and I-79 roads
- scripted and reactive actors, including followers and blocked adjacent lanes, through Unity's ground-truth traffic table
- isolated adjacent-lane and oncoming rejection scenarios
- dense traffic, perception-based rear/side sensing, exits and on-ramp merges remain outside the validated capability

### 🔧 Current Architecture

```text
Camera → CNN paint observations + own-sensor fusion → lateral state
Map + assisted station → route, speed and continuous path planning
                              ↓
             LMPC / Stanley (PP fallback) → Unity controls
                              ↓
        HDF5 → independent grading, PhilViz and labeled video
```

The camera model runs on every frame. Camera estimates supply shared lateral feedback; maps and ideal simulator localization supply planning/station context, and rear traffic remains simulated assistance. Maps remain useful for routes, curvature and speed preview. Integration boundaries are described in [the agent architecture](docs/agent/architecture.md).

### Key Components

- **Perception**: `perception/inference.py` - Segmentation default with CV fallback and temporal filtering
- **Trajectory**: `trajectory/inference.py` - Rule-based planner with reference point smoothing
- **Control**: `control/pid_controller.py` - lateral dispatch to LMPC/Stanley, PP solver-failure fallback, longitudinal control and command limits
- **Bridge**: `bridge/server.py` - FastAPI server for Unity-Python communication
- **Data**: `data/recorder.py` - HDF5 recording with ground truth support
- **Main Stack**: `av_stack/orchestrator.py` - Integration of all components (AVStack class)

## Quick Start

### 1. Architecture

See `docs/ARCHITECTURE.md` for the overall system design, layer responsibilities,
methods at each layer (perception, trajectory, control), and interface definitions.
For a canonical script map (what to run for each intent), see `docs/SCRIPT_RUNBOOK.md`.

### 2. Setup Python Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Setup Unity

Follow the detailed instructions in [setup_unity.md](setup_unity.md)

### 3. Running the System

#### Primary Run Scripts

**Option A: Standard AV Stack (Perception → Trajectory → Control)**
```bash
# Basic startup (segmentation default)
./start_av_stack.sh

# With Unity auto-launch and auto-play
./start_av_stack.sh --launch-unity --unity-auto-play

# Run for specific duration (e.g., 60 seconds)
./start_av_stack.sh --duration 60 --launch-unity

# Force CV-only mode
./start_av_stack.sh --use-cv

# Use a trained segmentation checkpoint
./start_av_stack.sh --segmentation-checkpoint /path/to/checkpoint.pt

# Force kill existing processes on port 8000
./start_av_stack.sh --force
```

**Option B: Ground Truth Follower (Direct GT Path Following)**
```bash
# One-command ground truth run (build optional)
./start_ground_truth.sh --track-yaml tracks/oval.yml --duration 60 --speed 8.0

# Constant speed (no GT PID braking)
./start_ground_truth.sh --track-yaml tracks/oval.yml --duration 60 --speed 8.0 --constant-speed

# Randomized start with reproducible seed
./start_ground_truth.sh --track-yaml tracks/oval.yml --random-start --random-seed 50

# Replay-quality GT capture (full stack running, low-overhead logging)
./start_ground_truth.sh --track-yaml tracks/s_loop.yml --duration 60 --strict-gt-pose --stream-sync-policy latest --log-level error

# Diagnosis run (more logs, better temporal pairing across streams)
./start_ground_truth.sh --track-yaml tracks/s_loop.yml --duration 60 --strict-gt-pose --stream-sync-policy aligned --diagnostic-logging

# Promote a recording to canonical golden naming (non-destructive copy by default)
./tools/promote_golden_gt.sh --source data/recordings/recording_YYYYMMDD_HHMMSS.h5 --track sloop --duration 45s --sync-policy latest
```

**Option C: Standalone Unity Player (Automated Workflow)**
```bash
# Build and run Unity player for a 60s test (no editor interaction)
./start_av_stack.sh --build-unity-player --skip-unity-build-if-clean --run-unity-player --duration 60
```

**Script behavior reference:** See `docs/SCRIPT_RUNBOOK.md` for canonical script definitions and mode defaults.

#### Manual Startup (Alternative)

```bash
# Terminal 1 - Bridge Server
python -m bridge.server

# Terminal 2 - AV Stack
python av_stack.py  # Data recording enabled by default

# Or Ground Truth Follower
python tools/ground_truth_follower.py --duration 60
```

### 4. Unity Setup

**Option A: Auto-launch (Recommended)**
```bash
./start_av_stack.sh --launch-unity --unity-auto-play
```

**Option B: Manual**
1. Open Unity project (`unity/AVSimulation`)
2. Load the `SampleScene` scene
3. Select your Car GameObject
4. In AV Bridge component → Check **"Enable AV Control"**
5. Press **▶ PLAY**

The system will automatically:
- Capture camera frames (30 FPS)
- Run perception model
- Plan trajectory
- Control the vehicle
- Record all data to HDF5 files in `data/recordings/`

## Analysis and Debugging

### Overall Drive Analysis

**Quick performance overview:**
```bash
# Analyze latest recording
python tools/analyze/analyze_drive_overall.py --latest

# Analyze specific recording
python tools/analyze/analyze_drive_overall.py data/recordings/recording_YYYYMMDD_HHMMSS.h5

# List available recordings
python tools/analyze/analyze_drive_overall.py --list
```

**Detailed diagnostics:**
```bash
# Comprehensive analysis with root cause identification
python tools/analyze/analyze_recording_comprehensive.py --latest
```

**Projection/trajectory baseline workflow (curve diagnosis):**
```bash
# 1) Run GT capture (s_loop example)
./start_ground_truth.sh --track-yaml tracks/s_loop.yml --duration 30 --strict-gt-pose --stream-sync-policy latest --log-level error

# 2) Promote recording to golden tag
./tools/promote_golden_gt.sh --source data/recordings/recording_YYYYMMDD_HHMMSS.h5 --track sloop --duration 30s --sync-policy latest --force

# 3) Save baseline metrics artifact (projection + planner-vs-oracle gap)
# Example output path:
# tmp/analysis/gt_projection_baseline_recording_YYYYMMDD_HHMMSS.json
```

The baseline JSON should include:
- Right-lane fiducial reprojection error (mean/p95/max pixels; 5m/10m/15m bins)
- Planner-vs-oracle lateral gap stats (mean/p95 abs/max abs at 5m/10m/15m)

### Sync-first engineering rationale

To keep visualization and debugging fundamentals reliable, this project now uses a sync-first workflow:
- Treat **time alignment contract** as the primary quality gate (`camera` vs `trajectory/control` timestamp agreement).
- Treat frame-cadence indicators (for example frame-id deltas) as **secondary diagnostics**, not primary pass/fail.
- Require deterministic replay parity and acceptance reports before concluding behavior quality.

This ordering avoids conflating projection correctness with temporal misalignment and mirrors production AV debugging practice.

See [tools/analyze/README.md](tools/analyze/README.md) for all analysis tools.

### Debug Visualizer

**Start the visualizer server:**
```bash
cd tools/debug_visualizer
python server.py
```

The server runs on `http://localhost:5001` and serves both the API and the HTML.

**Open the visualizer:**
```bash
# Recommended: Use the Flask server (serves HTML + API from port 5001)
open http://localhost:5001/

# Alternative: Separate static server (set port 8000, then open index.html)
# The visualizer will use API_BASE to reach port 5001 for API calls
cd tools/debug_visualizer && python -m http.server 8000
# Then open http://localhost:8000/index.html
```

**Features:**

**✅ Phase 1: Frame-Level Diagnostics (Complete)**
- **Polynomial Inspector**: Analyze polynomial fitting for any frame
  - Shows recorded vs. re-run detection
  - Full system validation (what av_stack.py would do)
  - Explains why detections would be rejected
  - Provides recommendations for fixes
- **On-Demand Debug Overlays**: Generate edges, yellow_mask, and combined for ANY frame
  - No longer limited to every 30th frame
  - Visualize detected points/edges that led to bad polynomial fits
- Frame-by-frame navigation with keyboard controls
- Visual overlays for lane lines, trajectory, and ground truth
- Data side panel showing all frame data
- Export frames as PNG

**🚧 Phase 2: Recording-Level Analysis (In Progress)**
- Recording Summary tab (overall metrics and health graphs)
- Issues Detection (auto-detect problematic frames and jump to them)
- Trajectory vs Steering Diagnostic (identify which component is failing)

See [tools/debug_visualizer/README.md](tools/debug_visualizer/README.md) for full details and [tools/debug_visualizer/CONSOLIDATION_PLAN.md](tools/debug_visualizer/CONSOLIDATION_PLAN.md) for the consolidation roadmap.

### Other Analysis Tools

```bash
# Trajectory accuracy analysis
python tools/analyze/analyze_trajectory.py --latest

# Oscillation root cause analysis
python tools/analyze/analyze_oscillation_root_cause.py --latest

# Jerkiness analysis
python tools/analyze/analyze_jerkiness.py --latest

# Perception quality analysis
python tools/analyze/analyze_perception_questions.py --latest
```

`analyze_perception_questions.py` now reports:
- Q1-Q7 scored checks (including heading correctness using `vehicle/car_heading_deg` vs `ground_truth/desired_heading`)
- Q8 diagnostic-only planner/heading contract check (`trajectory/reference_point_heading` vs `vehicle/heading_delta_deg`)

## Project Structure

```
av/
├── unity/                           # Unity project files
│   └── AVSimulation/
│       ├── Assets/
│       │   ├── Scripts/            # C# scripts (AVBridge, CarController, etc.)
│       │   ├── Scenes/             # Unity scenes
│       │   ├── Materials/         # Lane marking materials
│       │   └── Prefabs/           # Car prefab with camera
│       └── .unity_autoplay         # Auto-play flag file
├── perception/                     # Perception module
│   ├── inference.py                # Segmentation + CV fallback
│   └── models/                     # Model definitions (checkpoints are gitignored)
├── trajectory/                     # Trajectory planning
│   ├── inference.py                # Trajectory planning inference
│   └── models/                     # Trajectory planning models
├── control/                        # Control stack
│   ├── pid_controller.py           # Pure Pursuit (default) / PID / Stanley
│   └── vehicle_model.py           # Bicycle model
├── bridge/                         # Unity-Python communication
│   ├── server.py                   # FastAPI server
│   └── client.py                   # Unity bridge client
├── data/                           # Data recording and replay
│   ├── recorder.py                 # HDF5 data recorder
│   ├── formats/                    # Data format definitions
│   └── recordings/                 # HDF5 recording files
├── tools/                          # Analysis and utility tools (see tools/README.md)
│   ├── analyze/                    # Analysis scripts (see tools/analyze/README.md)
│   │   ├── analyze_drive_overall.py      # Primary overall analysis
│   │   ├── analyze_recording_comprehensive.py  # Detailed diagnostics
│   │   └── ...                    # Specialized analysis tools
│   ├── debug_visualizer/           # Web-based debug visualizer (see tools/debug_visualizer/README.md)
│   │   ├── server.py              # Visualizer backend server
│   │   ├── index.html             # Visualizer frontend
│   │   ├── visualizer.js          # Visualization logic
│   │   ├── backend/               # Analysis backend modules (Phase 2)
│   │   └── CONSOLIDATION_PLAN.md  # Tool consolidation roadmap
│   ├── ground_truth_follower.py   # Ground truth path follower
│   ├── replay_perception.py       # Perception replay tool
│   └── calibrate_perception.py    # Perception calibration
├── tests/                          # Test suite (see tests/README.md)
│   ├── test_control.py            # Control system tests
│   ├── test_trajectory.py         # Trajectory planning tests
│   ├── test_perception_*.py       # Perception tests
│   └── test_integration.py        # Integration tests
├── start_av_stack.sh              # Primary startup script
├── launch_unity.sh                 # Unity launcher script
├── av_stack.py                     # Main AV stack integration
└── config/av_stack_config.yaml    # Configuration file
```

## Data Collection

Data recording is **enabled by default** when running `av_stack.py` or `ground_truth_follower.py`. All frames, vehicle state, control commands, and ground truth data are automatically saved to HDF5 files in `data/recordings/`.

**Recording format:**
- `camera/`: Camera frames (images)
- `vehicle_state/`: Position, speed, heading, etc.
- `perception/`: Lane detection results
- `trajectory/`: Trajectory planning results
- `control/`: Control commands (steering, throttle, brake)
- `ground_truth/`: Ground truth lane positions (when available)

**View recordings:**
```bash
# List recordings
python tools/list_recordings.py

# Replay recording
python -m data.replay --file data/recordings/recording_YYYYMMDD_HHMMSS.h5
```

## Testing

### Running Tests

```bash
# Run all tests
pytest tests/

# Run with verbose output
pytest tests/ -v

# Run specific test file
pytest tests/test_control.py -v

# Run tests by category (using markers)
pytest tests/ -m unit          # Fast unit tests
pytest tests/ -m integration   # Integration tests
pytest tests/ -m control       # Control system tests
pytest tests/ -m trajectory    # Trajectory planning tests
pytest tests/ -m perception    # Perception tests

# Run with coverage
pytest tests/ --cov=perception --cov=trajectory --cov=control --cov-report=term-missing

# Run tests and drop into debugger on failure
pytest tests/ --pdb
```

### Test Categories

- **Control Tests** (`-m control`): PID controller, steering logic, integral accumulation
- **Trajectory Tests** (`-m trajectory`): Reference point calculation, smoothing, bias correction
- **Perception Tests** (`-m perception`): Lane detection, coordinate conversion
- **Integration Tests** (`-m integration`): End-to-end scenarios, system stability
- **Unit Tests** (`-m unit`): Fast, isolated unit tests

See [tests/README.md](tests/README.md) for comprehensive test documentation.

### Debugging Workflow

1. **Reproduce the bug** - Create a minimal test case
2. **Write a failing test** - Test should fail before fix, pass after
3. **Fix the bug** - Address root cause, not symptoms
4. **Run full test suite** - Ensure no regressions: `pytest tests/`
5. **Verify in Unity** - Test in actual simulation if applicable

**Important**: Every bug fix must include a test that reproduces the original issue.

## Configuration

Configuration is managed through `config/av_stack_config.yaml`. Key sections:

- `control/`: PID gains, steering limits, rate limiting, longitudinal comfort (accel/jerk caps)
- `trajectory/`: Lookahead distance, smoothing parameters, bias correction, speed planner
- `safety/`: Emergency stop thresholds, bounds checking

See [CONFIG_GUIDE.md](CONFIG_GUIDE.md) for detailed configuration options (including Longitudinal Comfort S1-M39).

## Development

### Code Structure

- `perception/`: Lane detection models and inference
- `trajectory/`: Path planning algorithms
- `control/`: Vehicle control (PID with feedforward)
- `bridge/`: Unity-Python communication layer
- `data/`: Data recording and replay utilities
- `tools/`: Analysis and utility tools

### Pre-commit Hooks (Optional)

Install pre-commit hooks to run tests and linting automatically:

```bash
pip install pre-commit
pre-commit install
```

This will run tests, format code, and check for issues before each commit.

## Requirements

- Python 3.14.3 (validated local and GitHub CI runtime)
- PyTorch 1.12+ (required for segmentation model)
- Unity 2021.3 LTS or later
- FastAPI
- NumPy, OpenCV, h5py

See `requirements.txt` for complete list.

## Documentation

### Core Documentation
- **[README.md](README.md)** - This file (project overview and quick start)
- **[setup_unity.md](setup_unity.md)** - Unity setup instructions
- **[CONFIG_GUIDE.md](CONFIG_GUIDE.md)** - Configuration system guide

### Additional Documentation
- **[docs/README.md](docs/README.md)** - Documentation index
- **[docs/TODO.md](docs/TODO.md)** - Active and backlog TODO tracker
- **[docs/ROADMAP.md](docs/ROADMAP.md)** - Unified robust full-stack roadmap with layered phases, incremental lane-keeping ladder, status tracking, and promotion gates
- **[docs/README_STARTUP.md](docs/README_STARTUP.md)** - Detailed startup instructions and troubleshooting
- **[docs/DEVELOPMENT_GUIDELINES.md](docs/DEVELOPMENT_GUIDELINES.md)** - Development best practices and critical lessons learned
- **[docs/AI_MEMORY_GUIDE.md](docs/AI_MEMORY_GUIDE.md)** - AI assistant memory and context guide
- **[docs/archive/](docs/archive/)** - Historical analysis and investigation notes (archived)

### Component Documentation
- **[tools/README.md](tools/README.md)** - Tools directory documentation (data collection, tuning, diagnostics)
- **[tools/analyze/README.md](tools/analyze/README.md)** - Analysis tools documentation
- **[tools/debug_visualizer/README.md](tools/debug_visualizer/README.md)** - Debug visualizer documentation
- **[tests/README.md](tests/README.md)** - Test suite documentation

## Roadmap

See **[docs/ROADMAP.md](docs/ROADMAP.md)** for current stages, phases, and promotion gates (single source of truth).

**Completed:** Unity setup, bridge, recorder, lane detection (segmentation + CV), trajectory planner, control (Pure Pursuit/PID), ground truth following, analysis tools, PhilViz, test suite.

**Future:** Multi-camera, lidar, radar, sensor fusion, MPC trajectory planning, reinforcement learning.

## License

MIT License

## Contributing

Contributions welcome! Please read `docs/DEVELOPMENT_GUIDELINES.md` before submitting PRs.
