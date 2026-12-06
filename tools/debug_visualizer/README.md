# AV Stack Debug Visualizer

Interactive web-based debug visualizer for analyzing AV stack recordings. Displays synchronized camera frames with all associated data, debug visualizations, and ground truth comparisons.

## Features

### ✅ Phase 1: Frame-Level Diagnostics (Complete)
- **Polynomial Inspector**: Analyze polynomial fitting for any frame
  - Shows recorded vs. re-run detection
  - Full system validation (what av_stack.py would do)
  - Explains why detections would be rejected
  - Provides recommendations for fixes
- **On-Demand Debug Overlays**: Generate edges, yellow_mask, and combined for ANY frame
  - No longer limited to every 30th frame
  - Visualize detected points/edges that led to bad polynomial fits
- **Frame Navigation**: Slider, keyboard controls, and direct frame jump
- **Data Overlays**: Visual overlays for lane lines, trajectory, and reference point
- **Ground Truth Comparison**: Compare detected lanes with ground truth data
- **Data Side Panel**: View all frame data organized by category

### ✅ Phase 2: Recording-Level Analysis (Complete)
- **Recording Summary Tab**: Overall metrics and health graphs ✅
- **Issues Detection & Navigation**: Auto-detect problematic frames and jump to them ✅
- **Trajectory vs Steering Diagnostic**: Identify which component is failing ✅
- **Oscillation Attribution (Chain tab)**: Lead–lag + subtype + prioritized fix list (API: `/api/recording/<file>/oscillation-attribution`; CLI: `tools/oscillation_attribution.py`) ✅
- **Grade–Lateral Breakdown (Chain tab)**: Bin table + `road_grade` sparkline (API: `/api/recording/<file>/grade-lateral`; CLI: `tools/analyze_grade_lateral.py`) ✅
- **Foxglove export (2026-11-03, T-PHILVIZ-MCAP-EXPORT)**: `tools/analyze/export_mcap.py <rec>` / `GET /api/recording/<file>/export.mcap` writes an MCAP with JSON-schema channels (per-group scalars, the four decision lanes, the scorer's derived signals, lint + issue diagnostics, 2 Hz camera JPEGs) stamped on the scorer's clock. **Direction:** the Flask UI below is frozen to bug fixes; playback, 3D and multi-plot inspection move to Foxglove / Rerun, PhilViz keeps the backend (parity, lint, triage, ledger) and the API. Needs the `mcap` package (installed 2026-11-04). Layout: `foxglove_layout.json` in this directory (Overview / Control / ACC tabs; import via Foxglove → Layouts → Import; `tests/test_export_mcap.py` keeps its paths in step with the exporter).
- **Recording contract lint (2026-11-03)**: `backend/invariant_lint.py` checks the cross-field agreements that ten 2026-09/10 convention defects broke (recorded clock vs `unity_time`, GT vs reference curvature sign, curvature vs steering sign — names an UNSIGNED field —, at-car pair anti-correlation, actual/commanded steer gain per speed bin, snapshot experiment-arm keys, field health, layer == 100 − Σ deductions). Header badge `contracts: OK | n FAIL · m WARN`; triage pattern `measurement_contract_violation` sorts first. API: `/api/recording/<file>/invariants` (`?score=1` for the layer check), counts in `/meta.invariants`. CLI: `tools/analyze/lint_recording_invariants.py`. Test: `tests/test_philviz_invariant_lint.py`.
- **Scorer frame/clock parity (2026-11-03)**: every tab reads the lateral-error frame, clock, out-of-lane frame and heading source the scorer uses (`backend/scoring_frames.py` → `tools/scoring_registry.py`). The header badge shows which fields won (`lat: at_car · clock: recorded_verified · …`); the Control tab shows the scored (at-car) and the raw lookahead `ref_x` value side by side; chart presets plot `derived/lateral_error_scored_m` next to `control/lateral_error` on the `derived/scoring_time_s` axis. API: `/api/recording/<file>/scoring-frames`. Test: `tests/test_philviz_scoring_frames_parity.py`.
- **Projection Tab Diagnostics**:
  - First-visible trajectory source distance, turn-sign checks
  - Planner-vs-oracle lateral error at 5m/10m/15m
  - Right-lane fiducial reprojection error (5m/10m/15m + mean/max)
- **Right-Lane Fiducials Overlay**:
  - Unity screen-truth fiducials (`WorldToScreenPoint`) vs current projection
  - Per-point connector lines for quick visual residual checks in front camera

## Export a drive or maneuver montage

Restart the viewer after updating, open `http://localhost:5001`, and click **Export Video**. Choose a drive, then **Add entire drive**, **Add time range**, or **Add lane-change clips**. Add clips from other drives, move them up/down to set the order, choose the camera and playback speed, then **Export MP4**. Preview or download the finished video. **Speed and maneuver labels are on by default**; uncheck them for clean camera footage. The title is editable for each clip. Export can be cancelled; the clip list and latest job survive a page refresh in that browser tab.

Front, top-down and split views use the saved images. Sparse captures hold their previous real image: export cannot recover frames the drive did not record. For smooth footage, capture a new drive with `--camera-stride 1`; routine nightly recordings often use a larger stride. Front and top-down captures have independent timing. The MP4 uses the same verified clock as analysis, with mph, recorded maneuver state and source time labels. No audio is recorded. Copy a finished MP4 somewhere permanent if needed; source recordings remain subject to the existing retention policy.

Videos and JSON clip metadata are saved in `data/exports/videos/`. Jobs run one at a time, with at most four active/queued jobs, 30 clips and 30 output minutes. Finished downloads survive a viewer restart; interrupted jobs show a restart message and can be exported again. Exporting does not edit recordings, model weights, scores or controller settings. Avoid encoding during a validation drive so it does not change the simulator's cadence.

Command-line export uses the same renderer:

```bash
venv/bin/python tools/analyze/export_video.py data/recordings/recording_NAME.h5 --start 30 --end 45 --label "Passing a slow car" --output data/exports/videos/pass.mp4
venv/bin/python tools/analyze/export_video.py --playlist clips.json --view split --output data/exports/videos/maneuvers.mp4
```

Playlist recording paths are relative to the playlist file; clip times are seconds from the drive's start. Example `clips.json`:

```json
{"clips": [
  {"recording": "data/recordings/recording_FIRST.h5", "start": 30, "end": 45, "label": "Passing"},
  {"recording": "data/recordings/recording_SECOND.h5", "start": 34, "end": 47, "label": "Aborting for a follower"}
]}
```

Optional CLI flags: `--clean`, `--view front|topdown|split`, `--speed 0.5`, `--fps 30`. Existing output is protected unless `--overwrite` is explicit. FFmpeg must be installed on the machine running the viewer/CLI.

API: `GET /api/recording/<file>/video-info` returns duration, camera capture rates and lane-change clip suggestions; `POST /api/video/exports` accepts `{clips, view, labels, fps, playback_rate}`; `GET`/`DELETE /api/video/exports/<id>` reads status/cancels; `GET /api/video/exports/<id>/download` downloads the MP4 (`?inline=1` previews it). Recording paths are restricted to the viewer's recording library. Tests: `tests/test_drive_video.py`.

The 2026-12-05 video feature is the user's requested extension of the existing Export Video button. The wider playback/3D direction remains Foxglove/Rerun; this adds a shared recording-to-MP4 backend and a small export dialog.

## Setup

### Prerequisites

- Python 3.7+
- Flask and Flask-CORS
- h5py, numpy, Pillow, opencv-python
- FFmpeg on the server PATH for MP4 export (`brew install ffmpeg` on macOS)

Install Python dependencies:

```bash
pip install flask flask-cors h5py numpy Pillow opencv-python
```

### Starting the Server

1. Start the Python server:

```bash
cd tools/debug_visualizer
python server.py
```

The server will start on `http://localhost:5001`. **Open http://localhost:5001/** in your browser to use the visualizer (the server serves both HTML and API). If you use a separate static server (e.g. `python -m http.server 8000`), the visualizer will use `PHILVIZ_API_BASE` to reach the API on port 5001.

### Opening the Visualizer

1. Open `tools/debug_visualizer/index.html` in a web browser
2. The visualizer will automatically connect to the server

**Note**: Due to browser security restrictions, you may need to serve the HTML file through a local web server. You can use Python's built-in server:

```bash
cd tools/debug_visualizer
python -m http.server 8000
```

Then open `http://localhost:8000/index.html` in your browser.

## Usage

### Loading and Navigating

1. **Load Recording**: 
   - Select a recording from the dropdown
   - Click "Load" to load the recording

2. **Navigate Frames**:
   - Use the frame slider at the bottom
   - Use arrow keys (← →) to move frame by frame
   - Use spacebar to play/pause
   - Type frame number in "Jump to frame" box and click "Go"
   - Adjust playback speed with the speed slider

3. **View Data**:
   - Switch between tabs (Perception, Trajectory, Control, Vehicle, Ground Truth) to view different data
   - All values update automatically as you navigate frames

### Frame-Level Diagnostics

#### Polynomial Inspector
1. Navigate to a frame of interest (e.g., frame 399)
2. Click "Analyze Current Frame" button in the Perception tab
3. View:
   - **Recorded Detection**: What was actually saved in the HDF5 file
   - **Re-Run Detection**: What the current code would detect
   - **Full System Validation**: Whether av_stack.py would ACCEPT or REJECT
   - **Rejection Reasons**: Specific reasons if rejected
   - **Recommendations**: How to fix the issues

#### Debug Overlays
1. Navigate to any frame
2. Click "Generate Debug Overlays (Current Frame)" button
3. Check the "Edges", "Yellow Mask", or "Combined" checkboxes
4. See what points/edges were detected that led to the polynomial fit

### Toggle Overlays

- Use checkboxes to toggle lane lines, trajectory, reference point, and ground truth
- Use debug overlay checkboxes to show edges, masks, histograms
- Adjust opacity of debug overlays with the opacity slider
- Adjust ground truth distance with the dropdown (5.0m to 10.0m)

### Export

- Click "Export Frame" to save the current frame with all overlays as PNG

## Keyboard Shortcuts

- `←` (Left Arrow): Previous frame
- `→` (Right Arrow): Next frame
- `Space`: Play/Pause

## Verify APIs (CI / local)

Automated smoke tests (no browser; uses `tests/fixtures/hill_highway_trim_400f_no_camera.h5`):

```bash
pytest tests/test_philviz_recording_api_smoke.py -v
```

Manual curl (recording must exist under `data/recordings/`):

```bash
REC=your_recording.h5
curl -s "http://localhost:5001/api/recording/$REC/cadence-breakdown" | head -c 200
curl -s "http://localhost:5001/api/recording/$REC/oscillation-attribution?pre_failure_only=true" | head -c 200
curl -s "http://localhost:5001/api/recording/$REC/grade-lateral?pre_failure_only=true" | head -c 200
```

## API Endpoints

The server provides the following REST API endpoints:

### Frame Data
- `GET /api/recordings` - List all available recordings
- `GET /api/recording/<filename>/frames` - Get frame count
- `GET /api/recording/<filename>/frame/<index>` - Get frame data as JSON
- `GET /api/recording/<filename>/frame/<index>/image` - Get camera frame as base64

### Debug Tools
- `GET /api/recording/<filename>/frame/<index>/polynomial-analysis` - Analyze polynomial fitting
- `GET /api/recording/<filename>/frame/<index>/generate-debug` - Generate debug overlays on-demand

### Recording Analysis
- `GET /api/recording/<filename>/summary?analyze_to_failure=<true|false>` - Get recording summary metrics
- `GET /api/recording/<filename>/issues?analyze_to_failure=<true|false>` - Get detected issues
- `GET /api/recording/<filename>/diagnostics?analyze_to_failure=<true|false>` - Get trajectory vs steering diagnostics
- `GET /api/recording/<filename>/topdown-diagnostics` - Timing/projection trust diagnostics for top-down trajectory overlay
- `GET /api/recording/<filename>/export.mcap` - MCAP export for Foxglove / Rerun (`export_mcap_v1`; query `images=0`, `all=1`, `diagnostics=0`, `image_hz=`). Cached under `data/exports/`. 501 + install hint without the `mcap` package.
- `GET /api/dashboards/suite-history` - Cross-track, over-time score history (`suite_history_v1`): per-track Δ vs the previous 5 runs on the same scorer, REGRESSION / LAYER_DROP / CONTRACT_FAIL flags, suite roll-up by day. Source: `tools/analyze/suite_history.py report`.
- `GET /api/recording/<filename>/invariants` - Cross-field contract lint (`invariant_lint_v1`): clock, curvature sign pairs, at-car pair, steer gain by speed, snapshot arm keys, field health; `?score=1` adds the layer-arithmetic check. Each finding: id, PASS/WARN/FAIL/SKIP, detail, fields, threshold, `motivated_by` (improvement-log precedent). Counts also in `/meta` as `invariants`. A FAIL means the recording's conventions are broken — read before any lateral number.
- `GET /api/recording/<filename>/scoring-frames` - Which field the scorer (and every PhilViz card) reads for lateral error, clock, out-of-lane and heading, with RMSE in both lateral frames (`scoring_frames_v1`; same resolution as `tools/drive_summary_core.py`; also embedded in `/meta` as `scoring_frames`). Quote the frame with any PhilViz lateral number — the frames differ 2–5× on gentle curves.
- `GET /api/recording/<filename>/signals` / `GET /api/recording/<filename>/timeseries?signals=a,b&time=<key>` - Signal list and aligned series; `time` defaults to `derived/scoring_time_s` (the scorer's clock, zeroed). Derived signals: `derived/scoring_time_s`, `derived/lateral_error_scored_m`, `derived/lateral_error_at_car_m`, `derived/distance_m` (integrated on the scored clock), `derived/expected_right_center`.
- `GET /api/recording/<filename>/grade-lateral?pre_failure_only=true&grade_threshold=0.02` - Grade vs lateral bin metrics (`grade_lateral_v1` JSON)
- `GET /api/recording/<filename>/grade-lateral-flat-focus` - Flat grade bin + high |lateral_error| frame ranges (Chain tab **Grade–Lateral**; CLI: `tools/analyze_grade_lateral_flat_focus.py`)
- `POST /api/recording/<filename>/run-perception-questions` - Run `tools/analyze/analyze_perception_questions.py` and return Q1-Q8 output (used by Summary tab "Run Q Script" button)

### Debug Images (Legacy)
- `GET /api/debug/<filename>/<frame_id>` - Get debug visualization image (if saved)

## File Structure

```
tools/debug_visualizer/
├── index.html              # Main HTML interface
├── visualizer.js           # Core visualization logic
├── data_loader.js          # Data loading utilities
├── overlay_renderer.js     # Overlay rendering functions
├── style.css               # Styling
├── server.py               # Python backend server
├── backend/                # Analysis backend modules (Phase 2)
│   ├── summary_analyzer.py    # Recording summary analysis
│   ├── issue_detector.py       # Issue detection logic
│   └── diagnostics.py         # Trajectory vs steering diagnostics
├── CONSOLIDATION_PLAN.md   # Tool consolidation roadmap
└── README.md               # This file
```

## Troubleshooting

### Server Connection Issues

- Ensure the server is running on port 5001
- Check browser console for CORS errors
- Verify the API_BASE URL in `data_loader.js` matches your server

### Debug Images Not Loading

- Debug images are only saved every 30 frames during recording
- Use "Generate Debug Overlays" button for on-demand generation
- Check browser console for error messages

### Performance Issues

- The visualizer caches frames (up to 50 frames)
- For large recordings, consider loading frames on demand only
- Debug images are loaded lazily when toggled

## Tool Consolidation Status

### ✅ Phase 1: Frame-Level Diagnostics (Complete)
- Polynomial Fitting Inspector
- On-Demand Debug Overlay Generation
- Frame-by-Frame Analysis (integrated into tabs)

### ✅ Phase 2: Recording-Level Analysis (Complete)
- Recording Summary Tab ✅
- Issues Detection & Navigation ✅
- Trajectory vs Steering Diagnostic ✅

### 📋 Phase 3: Layer Attribution Engine (Planned)
- `backend/layer_health.py` — per-frame Perception / Trajectory / Control health scores (0–1)
- New "Layers" tab — 3-row color-coded health timeline, clickable to navigate frames
- `/api/layer_health` endpoint

### 📋 Phase 4: Root Cause Tracer (Planned)
- `backend/blame_tracer.py` — backward blame trace from metric spike to originating layer
- Stale propagation timeline — visualize how a stale perception event cascades downstream
- Chain tab enhancements: "Trace Blame" button + propagation arrow diagram

### 📋 Phase 5: Triage Report + Code Pointers (Planned)
- `backend/triage_engine.py` — 12-pattern library mapping failure signatures → code locations
- New "Triage" tab — attribution pie chart, pattern table with code pointers, action checklist
- `/api/triage_report` endpoint

See [CONSOLIDATION_PLAN.md](CONSOLIDATION_PLAN.md) for full design details, API schemas, and data structures.

## Related Tools

For command-line analysis and batch processing, see:
- `tools/analyze/` - Analysis scripts for detailed diagnostics
- `tools/README.md` - Documentation for all tools
