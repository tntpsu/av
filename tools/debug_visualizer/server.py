"""
Python server for debug visualizer.
Converts HDF5 recordings to JSON and serves camera frames.
"""

import h5py
import numpy as np
from flask import Flask, jsonify, send_from_directory, request
from flask.json.provider import DefaultJSONProvider
from flask_cors import CORS
from pathlib import Path
import base64
from io import BytesIO
from PIL import Image
import json
import sys
import logging
import subprocess
import re
import yaml
import math

# Add project root to path (for tools.* package imports and tools.scoring_registry)
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "tools"))
# Add backend modules to path
backend_path = Path(__file__).parent / "backend"
sys.path.insert(0, str(backend_path))
# Add analysis modules to path
analysis_path = Path(__file__).parent.parent / "analyze"
sys.path.insert(0, str(analysis_path))
from summary_analyzer import analyze_recording_summary
from diagnostics import analyze_trajectory_vs_steering, analyze_signal_chain, analyze_speed_curvature, compute_grade_diagnostics
from issue_detector import detect_issues
from analyze_trajectory_layer_localization import analyze_trajectory_layer_localization
import skills_runner
import dashboards
# Scorer frame/clock resolution shared with every PhilViz backend (T-PHILVIZ-FRAME-PARITY, 2026-11-03).
from scoring_frames import (
    resolve_open as _scoring_frames_open,
    resolve_path as _scoring_frames_path,
    labels as _scoring_frame_labels,
    registry_switches as _scoring_registry_switches,
)
from invariant_lint import lint_path as _invariant_lint_path, summary_counts as _invariant_summary_counts

SCORING_TIME_SIGNAL = "derived/scoring_time_s"            # the scorer's clock, zeroed at frame 0
SCORED_LATERAL_SIGNAL = "derived/lateral_error_scored_m"  # lateral error in the scored frame (ref_x sign)
AT_CAR_LATERAL_SIGNAL = "derived/lateral_error_at_car_m"  # Unity road-frame cross-track at the car (+right)

app = Flask(__name__)


class _FiniteJSONProvider(DefaultJSONProvider):
    """Every response replaces NaN / Inf with null before serialisation (2026-11-11): Python's json emits the bare token
    `NaN`, which the browser's JSON.parse rejects — the Summary tab died on any recording whose summary carried a NaN
    (lateral_accel_p95_mps2 on a straight-only run, min_lead_gap_m without a lead). One provider, every route."""

    def dumps(self, obj, **kwargs):
        return super().dumps(sanitize_non_finite_for_json(obj), **kwargs)


app.json = _FiniteJSONProvider(app)
CORS(app)  # Enable CORS for local development
logging.getLogger("werkzeug").setLevel(logging.ERROR)
app.logger.setLevel(logging.ERROR)

# Paths
RECORDINGS_DIR = Path(__file__).parent.parent.parent / "data" / "recordings"
DEBUG_VIS_DIR = Path(__file__).parent.parent.parent / "tmp" / "debug_visualizations"
REPO_ROOT = Path(__file__).parent.parent.parent
GATES_REPORTS_DIR = REPO_ROOT / "data" / "reports" / "gates"

# The existing Export Video action uses the same renderer as the CLI.
from tools.debug_visualizer.backend.video_exports import create_video_blueprint
app.register_blueprint(create_video_blueprint(RECORDINGS_DIR, REPO_ROOT / "data" / "exports" / "videos"))


def _load_lateral_control_config() -> dict:
    """Read current control config for UI state/context fields."""
    config_path = REPO_ROOT / "config" / "av_stack_config.yaml"
    if not config_path.exists():
        return {}
    try:
        with open(config_path, "r") as cfg:
            config = yaml.safe_load(cfg) or {}
    except Exception:
        return {}
    lateral_cfg = {}
    control_lateral = (config.get("control", {}) or {}).get("lateral", {}) or {}
    root_lateral = config.get("lateral_control", {}) or {}
    if isinstance(control_lateral, dict):
        lateral_cfg.update(control_lateral)
    if isinstance(root_lateral, dict):
        lateral_cfg.update(root_lateral)
    return lateral_cfg


def _load_track_curve_windows(track_name: str) -> dict:
    """Build canonical curve windows from a track YAML definition."""
    safe_name = re.sub(r"[^a-zA-Z0-9_\\-]", "", str(track_name or "").strip())
    if not safe_name:
        raise ValueError("Track name is required")
    from gt_station_replay import track_yaml_for
    track_path = track_yaml_for(safe_name)                 # tracks/ and every directory under it (scenarios, corridors)
    if track_path is None:
        raise FileNotFoundError(f"Track YAML not found: {safe_name}.yml under {REPO_ROOT / 'tracks'}")

    with open(track_path, "r") as f:
        cfg = yaml.safe_load(f) or {}

    segments = cfg.get("segments", []) or []
    s = 0.0
    seg_out = []
    curve_out = []
    curve_idx = 0
    for idx, segment in enumerate(segments):
        seg = segment or {}
        seg_type = str(seg.get("type", "straight")).strip().lower()
        start_m = s
        length_m = 0.0
        out = {
            "segment_index": int(idx),
            "type": seg_type,
            "start_m": float(start_m),
        }
        if seg_type == "arc":
            radius = float(seg.get("radius", 0.0) or 0.0)
            angle_deg = float(seg.get("angle_deg", seg.get("angle", 0.0)) or 0.0)
            angle_rad = math.radians(abs(angle_deg))
            length_m = max(0.0, radius * angle_rad)
            out["radius_m"] = radius
            out["angle_deg"] = angle_deg
            out["direction"] = str(seg.get("direction", "left")).strip().lower()
            curve_idx += 1
            out["curve_index"] = int(curve_idx)
        else:
            length_m = max(0.0, float(seg.get("length", 0.0) or 0.0))
            out["length_m"] = length_m

        s += length_m
        out["end_m"] = float(s)
        out["segment_length_m"] = float(length_m)
        seg_out.append(out)
        if seg_type == "arc":
            curve_out.append(out)

    return {
        "track_name": cfg.get("name", safe_name),
        "track_key": safe_name,
        "loop": bool(cfg.get("loop", False)),
        "total_length_m": float(s),
        "curve_windows": curve_out,
        "segments": seg_out,
    }


def numpy_to_list(obj):
    """Convert numpy arrays to lists recursively."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.generic):
        return obj.item()
    elif isinstance(obj, dict):
        return {k: numpy_to_list(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [numpy_to_list(item) for item in obj]
    elif isinstance(obj, bytes):
        return obj.decode('utf-8')
    return obj


def sanitize_non_finite_for_json(obj):
    """Recursively replace NaN/Inf with None for strict JSON compatibility."""
    if isinstance(obj, dict):
        return {k: sanitize_non_finite_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_non_finite_for_json(item) for item in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    return obj


def parse_flattened_xy_points(row, include_valid=False):
    """Parse flattened [x0,y0,x1,y1,...] to point objects."""
    if row is None:
        return []
    try:
        arr = np.asarray(row, dtype=np.float32).reshape(-1)
    except Exception:
        return []
    if arr.size < 2 or arr.size % 2 != 0:
        return []
    points = []
    for i in range(0, arr.size, 2):
        x = float(arr[i])
        y = float(arr[i + 1])
        if include_valid:
            valid = bool(np.isfinite(x) and np.isfinite(y) and x >= 0.0 and y >= 0.0)
            points.append({"x": x, "y": y, "valid": valid})
        else:
            if np.isfinite(x) and np.isfinite(y):
                points.append({"x": x, "y": y})
    return points


def parse_flattened_xyz_points(row):
    """Parse flattened [x0,y0,z0,x1,y1,z1,...] to point objects."""
    if row is None:
        return []
    try:
        arr = np.asarray(row, dtype=np.float32).reshape(-1)
    except Exception:
        return []
    if arr.size < 3 or arr.size % 3 != 0:
        return []
    points = []
    for i in range(0, arr.size, 3):
        x = float(arr[i])
        y = float(arr[i + 1])
        z = float(arr[i + 2])
        if np.isfinite(x) and np.isfinite(y) and np.isfinite(z):
            points.append({"x": x, "y": y, "z": z})
    return points


def _is_numeric_series(dataset: h5py.Dataset) -> bool:
    if not isinstance(dataset, h5py.Dataset):
        return False
    if dataset.ndim != 1:
        return False
    if dataset.dtype.kind not in ("i", "u", "f"):
        return False
    return True


def _read_recording_metadata_dict(h5_file: h5py.File) -> dict:
    meta_raw = h5_file.attrs.get("metadata")
    if meta_raw is None:
        return {}
    try:
        meta_str = (
            meta_raw.decode("utf-8", "ignore")
            if isinstance(meta_raw, (bytes, bytearray))
            else str(meta_raw)
        )
        parsed = json.loads(meta_str)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _safe_bundle_dir(bundle_id: str) -> Path:
    base = GATES_REPORTS_DIR.resolve()
    candidate = (GATES_REPORTS_DIR / bundle_id).resolve()
    if candidate == base:
        return candidate
    if base not in candidate.parents:
        raise ValueError("Invalid bundle id")
    return candidate


def _read_json_file(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}



def _nearest_kept_index(f, dataset: str, frame_index: int) -> int:
    """Camera-strided recordings (AV_RECORD_CAMERA_STRIDE, 2026-10-01) store zero
    placeholders between kept images; return the nearest earlier kept index."""
    flag_key = {
        "camera/images": "camera/image_is_placeholder",
        "camera/topdown_images": "camera/topdown_image_is_placeholder",
    }.get(dataset)
    if not flag_key or flag_key not in f or frame_index >= len(f[flag_key]):
        return frame_index
    flags = f[flag_key]
    idx = frame_index
    while idx > 0 and int(flags[idx]) == 1:
        idx -= 1
    return idx

@app.route('/api/recordings')
def list_recordings():
    """List all available HDF5 recordings."""
    recordings = []
    if RECORDINGS_DIR.exists():
        # Recursively include recordings in subfolders (e.g., phase_sloop/*).
        files = sorted(
            RECORDINGS_DIR.rglob("*.h5"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for file in files:
            rel_from_recordings = str(file.relative_to(RECORDINGS_DIR))
            rec = {
                # Frontend/API contract uses "filename" for selection and endpoint access.
                # Keep it as path relative to data/recordings so nested files work.
                "filename": rel_from_recordings,
                "display_name": file.name,
                "path": str(file.relative_to(REPO_ROOT)),
            }
            try:
                with h5py.File(file, "r") as f:
                    metadata = _read_recording_metadata_dict(f)
                    provenance = metadata.get("recording_provenance", {})
                    if not isinstance(provenance, dict):
                        provenance = {}
                    rec["recording_type"] = metadata.get("recording_type", "unknown")
                    rec["recording_provenance"] = provenance
                    rec["recorded_at_utc"] = provenance.get("recorded_at_utc") or metadata.get(
                        "recording_start_time"
                    )
                    rec["software_version"] = provenance.get("software_version", "unknown")
                    rec["git_sha_short"] = provenance.get("git_sha_short", "unknown")
                    rec["replay_type"] = provenance.get("replay_type", "unknown")
                    rec["policy_profile"] = provenance.get("policy_profile", "unknown")
                    rec["track_id"] = provenance.get("track_id", "unknown")
                    rec["candidate_label"] = provenance.get("candidate_label", "unknown")
            except Exception:
                pass
            recordings.append(rec)
    return jsonify(recordings)


@app.route('/api/gates')
def list_gate_bundles():
    """List available gate/triage report bundles."""
    bundles = []
    if not GATES_REPORTS_DIR.exists():
        return jsonify(bundles)

    for bundle_dir in sorted(GATES_REPORTS_DIR.iterdir(), reverse=True):
        if not bundle_dir.is_dir():
            continue
        gate_report = _read_json_file(bundle_dir / "gate_report.json")
        decision = _read_json_file(bundle_dir / "decision.json")
        bundles.append(
            {
                "bundle_id": bundle_dir.name,
                "path": str(bundle_dir),
                "pass_fail": gate_report.get("pass_fail"),
                "decision": decision.get("decision"),
                "recording_count": len(gate_report.get("recording_ids", []))
                if isinstance(gate_report.get("recording_ids"), list)
                else 0,
                "generated_at_utc": gate_report.get("generated_at_utc") or decision.get("generated_at_utc"),
                "label": gate_report.get("label"),
            }
        )
    return jsonify(bundles)


@app.route('/api/gates/<path:bundle_id>')
def get_gate_bundle(bundle_id):
    """Load one gate/triage report bundle for PhilViz inspection."""
    try:
        bundle_dir = _safe_bundle_dir(bundle_id)
    except ValueError:
        return jsonify({"error": "Invalid bundle id"}), 400
    if not bundle_dir.exists():
        return jsonify({"error": f"Bundle not found: {bundle_id}"}), 404

    gate_report = _read_json_file(bundle_dir / "gate_report.json")
    decision = _read_json_file(bundle_dir / "decision.json")
    triage_packets = []
    triage_dir = bundle_dir / "triage_packets"
    if triage_dir.exists():
        for packet_path in sorted(triage_dir.glob("*.json")):
            packet = _read_json_file(packet_path)
            if packet:
                packet["file"] = packet_path.name
                triage_packets.append(packet)

    # Load scoring regression report if available
    scoring_regression = _read_json_file(
        GATES_REPORTS_DIR / "latest_scoring_regression.json"
    )

    response = {
        "bundle_id": bundle_dir.name,
        "bundle_path": str(bundle_dir),
        "gate_report": gate_report,
        "decision": decision,
        "triage_packets": triage_packets,
        "scoring_regression": scoring_regression,
    }
    return jsonify(sanitize_non_finite_for_json(numpy_to_list(response)))


@app.route('/api/recording/<path:filename>/frames')
def get_frame_count(filename):
    """Get total number of frames in recording.
    
    Uses <path:filename> to handle filenames with special characters.
    """
    # Decode URL-encoded filename if needed
    from urllib.parse import unquote
    filename = unquote(filename)
    
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}", "filepath": str(filepath)}), 404
    
    try:
        with h5py.File(filepath, 'r') as f:
            if 'camera/images' in f:
                frame_count = len(f['camera/images'])
            elif 'camera/frame_ids' in f:
                frame_count = len(f['camera/frame_ids'])
            else:
                frame_count = 0
            return jsonify({"frame_count": frame_count})
    except Exception as e:
        import traceback
        error_msg = f"Error reading recording {filename}: {str(e)}"
        print(f"[SERVER ERROR] {error_msg}")
        print(f"[SERVER ERROR] Filepath: {filepath}")
        print(f"[SERVER ERROR] File exists: {filepath.exists()}")
        print(f"[SERVER ERROR] Traceback:\n{traceback.format_exc()}")
        # Return error with more details for debugging
        return jsonify({
            "error": error_msg,
            "filepath": str(filepath),
            "file_exists": filepath.exists(),
            "traceback": traceback.format_exc()
        }), 500


@app.route('/api/recording/<path:filename>/meta')
def get_recording_meta(filename):
    """Get recording metadata (type/source/top-down availability)."""
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404

    try:
        with h5py.File(filepath, 'r') as f:
            metadata = _read_recording_metadata_dict(f)
            provenance = metadata.get("recording_provenance", {})
            if not isinstance(provenance, dict):
                provenance = {}

            topdown_available = (
                "camera/topdown_images" in f and len(f["camera/topdown_images"]) > 0
            )
            try:
                scoring_frames = _scoring_frame_labels(_scoring_frames_open(f, filepath))
            except Exception as _sf_err:  # never let the badge break the page
                scoring_frames = {"error": str(_sf_err)}
            try:
                # Cross-field contract checks (sign / frame / clock / gain / snapshot / field health) — counts + ids only;
                # the findings are at /api/recording/<f>/invariants. Cached by mtime in backend/invariant_lint.py.
                invariants = _invariant_summary_counts(_invariant_lint_path(filepath))
            except Exception as _il_err:
                invariants = {"error": str(_il_err)}
            return jsonify(
                {
                    "scoring_frames": scoring_frames,
                    "invariants": invariants,
                    "recording_type": metadata.get("recording_type", "unknown"),
                    "source_recording": metadata.get("source_recording"),
                    "lock_source_recording": metadata.get("lock_source_recording"),
                    "control_lock_source_recording": metadata.get("control_lock_source_recording"),
                    "perception_mode": metadata.get("perception_mode"),
                    "topdown_available": bool(topdown_available),
                    "metadata": metadata,
                    "recording_provenance": provenance,
                }
            )
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/scoring-frames')
def get_scoring_frames(filename):
    """Which field won each scorer switch for this recording (lateral frame, clock, OOL frame, heading source).

    Same resolution as tools/drive_summary_core.py; every PhilViz backend reads these arrays. Quote the frame with
    any lateral RMSE taken from PhilViz — the two frames differ 2–5× on gentle curves.
    """
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    try:
        payload = _scoring_frame_labels(_scoring_frames_path(filepath))
        payload["derived_signals"] = {
            "time": SCORING_TIME_SIGNAL,
            "lateral_error_scored": SCORED_LATERAL_SIGNAL,
            "lateral_error_at_car": AT_CAR_LATERAL_SIGNAL,
        }
        return jsonify(numpy_to_list(payload))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/invariants')
def get_recording_invariants(filename):
    """Cross-field contract lint for one recording (invariant_lint_v1).

    Checks the agreements that ten 2026-09/10 convention defects broke: recorded clock vs unity_time, GT vs reference
    curvature sign, curvature vs steering sign (an UNSIGNED field is named), the two at-car lateral fields' declared
    anti-correlation, actual/commanded steer gain per speed bin, snapshot experiment-arm keys, field health (zero-fill /
    length drift / idle labels) and, with ?score=1, layer score == 100 - listed deductions. Read FAIL findings before
    any lateral number from the file. CLI twin: tools/analyze/lint_recording_invariants.py.
    """
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    try:
        summary = None
        if request.args.get("score") in ("1", "true", "yes"):
            summary = analyze_recording_summary(filepath)
        return jsonify(numpy_to_list(_invariant_lint_path(filepath, summary=summary)))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/export.mcap')
def get_recording_mcap(filename):
    """Export the recording to MCAP for Foxglove / Rerun (T-PHILVIZ-MCAP-EXPORT; tools/analyze/export_mcap.py).

    Cached under data/exports/<stem>.<mtime>.mcap. Query: images=0, all=1, diagnostics=0, image_hz=<float>.
    Returns 501 with the install hint when the `mcap` package is missing.
    """
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    try:
        import importlib.util
        if importlib.util.find_spec("mcap") is None:
            return jsonify({"error": "the `mcap` package is not installed on the server", "install": "python3 -m pip install mcap"}), 501
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analyze"))
        import export_mcap as _em
        images = request.args.get("images", "1") not in ("0", "false", "no")
        all_fields = request.args.get("all", "0") in ("1", "true", "yes")
        diagnostics = request.args.get("diagnostics", "1") not in ("0", "false", "no")
        image_hz = float(request.args.get("image_hz", _em.MAX_IMAGE_HZ_DEFAULT))
        st = filepath.stat()
        out = RECORDINGS_DIR.parent / "exports" / f"{filepath.stem}.{st.st_mtime_ns}.{int(images)}{int(all_fields)}{int(diagnostics)}.mcap"
        if not out.exists():
            _em.export(filepath, out, all_fields=all_fields, images=images, diagnostics=diagnostics, max_image_hz=image_hz)
        return send_from_directory(out.parent, out.name, as_attachment=True, download_name=f"{filepath.stem}.mcap",
                                   mimetype="application/octet-stream")
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/signals')
def list_signals(filename):
    """List numeric time-series signals available in the recording."""
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404

    signals = []
    try:
        with h5py.File(filepath, 'r') as f:
            def visit(name, obj):
                if not isinstance(obj, h5py.Dataset):
                    return
                if name in ("camera/images", "camera/topdown_images"):
                    return
                if _is_numeric_series(obj):
                    signals.append({
                        "name": name,
                        "length": int(obj.shape[0]),
                        "dtype": str(obj.dtype),
                    })

            f.visititems(visit)

            # Derived signals — the scorer's clock and lateral frame (T-PHILVIZ-FRAME-PARITY)
            try:
                _sf = _scoring_frames_open(f, filepath)
            except Exception:
                _sf = None
            if _sf is not None:
                if _sf.get("time_s") is not None:
                    signals.append({"name": SCORING_TIME_SIGNAL, "length": int(len(_sf["time_s"])), "dtype": "float64"})
                if _sf.get("lateral_error") is not None:
                    signals.append({"name": SCORED_LATERAL_SIGNAL, "length": int(len(_sf["lateral_error"])), "dtype": "float64"})
                if _sf.get("lateral_error_at_car") is not None:
                    signals.append({"name": AT_CAR_LATERAL_SIGNAL, "length": int(len(_sf["lateral_error_at_car"])), "dtype": "float64"})
            if "vehicle/speed" in f and "vehicle/timestamps" in f:
                signals.append({
                    "name": "derived/distance_m",
                    "length": int(min(len(f["vehicle/speed"]), len(f["vehicle/timestamps"]))),
                    "dtype": "float64",
                })
            # Expected right lane center (for debugging ref_x_raw)
            if "perception/right_lane_line_x" in f:
                # Read config to get target_lane_width_m
                import yaml
                config_path = Path(__file__).parent.parent.parent / "config" / "av_stack_config.yaml"
                target_lane_width = 3.6  # default
                if config_path.exists():
                    try:
                        with open(config_path, 'r') as cfg:
                            config = yaml.safe_load(cfg)
                            target_lane_width = config.get('trajectory', {}).get('target_lane_width_m', 3.6)
                    except:
                        pass
                signals.append({
                    "name": "derived/expected_right_center",
                    "length": int(len(f["perception/right_lane_line_x"])),
                    "dtype": "float64",
                })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    signals.sort(key=lambda s: s["name"])
    return jsonify({"signals": signals})


@app.route('/api/recording/<path:filename>/timeseries')
def get_timeseries(filename):
    """Return aligned time-series data for selected signals."""
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404

    signal_param = request.args.get("signals", "")
    time_key = request.args.get("time", "")
    signal_names = [s.strip() for s in signal_param.split(",") if s.strip()]
    if not signal_names:
        return jsonify({"error": "No signals provided"}), 400

    try:
        with h5py.File(filepath, 'r') as f:
            try:
                _sf = _scoring_frames_open(f, filepath)
            except Exception:
                _sf = None
            scored_time = _sf.get("time_s") if _sf is not None else None
            if not time_key or (time_key == SCORING_TIME_SIGNAL and scored_time is None):
                # Default x axis: the scorer's clock (unity_time when the recorded clock is synthetic); legacy fallbacks
                # for recordings without a resolvable clock.
                if scored_time is not None:
                    time_key = SCORING_TIME_SIGNAL
                elif "control/timestamps" in f:
                    time_key = "control/timestamps"
                elif "vehicle/timestamps" in f:
                    time_key = "vehicle/timestamps"
                elif "camera/timestamps" in f:
                    time_key = "camera/timestamps"

            time_series = None
            if time_key == SCORING_TIME_SIGNAL and scored_time is not None:
                time_series = np.asarray(scored_time, dtype=float)
            elif time_key and time_key in f and _is_numeric_series(f[time_key]):
                time_series = f[time_key][:]

            series = {}
            min_len = len(time_series) if time_series is not None else None
            for name in signal_names:
                if name in (SCORING_TIME_SIGNAL, SCORED_LATERAL_SIGNAL, AT_CAR_LATERAL_SIGNAL):
                    if _sf is None:
                        continue
                    _key = {SCORING_TIME_SIGNAL: "time_s", SCORED_LATERAL_SIGNAL: "lateral_error",
                            AT_CAR_LATERAL_SIGNAL: "lateral_error_at_car"}[name]
                    _vals = _sf.get(_key)
                    if _vals is None:
                        continue
                    _vals = np.asarray(_vals, dtype=float)
                    series[name] = _vals
                    min_len = len(_vals) if min_len is None else min(min_len, len(_vals))
                elif name == "derived/distance_m":
                    if "vehicle/speed" not in f or "vehicle/timestamps" not in f:
                        continue
                    speed = f["vehicle/speed"][:]
                    # Integrate on the scorer's clock — a synthetic recorded clock over-states distance by its ratio.
                    base_time = f["vehicle/timestamps"][:]
                    if _sf is not None and _sf.get("timestamps") is not None and len(_sf["timestamps"]) == len(base_time):
                        base_time = np.asarray(_sf["timestamps"], dtype=float)
                    base_len = min(len(speed), len(base_time))
                    speed = speed[:base_len]
                    base_time = base_time[:base_len]
                    dt = np.diff(base_time, prepend=base_time[0])
                    dt[0] = 0.0
                    distance = np.cumsum(speed * dt)
                    series[name] = distance
                    min_len = len(distance) if min_len is None else min(min_len, len(distance))
                elif name == "derived/expected_right_center":
                    if "perception/right_lane_line_x" not in f:
                        continue
                    # Read config to get target_lane_width_m
                    import yaml
                    config_path = Path(__file__).parent.parent.parent / "config" / "av_stack_config.yaml"
                    target_lane_width = 3.6  # default
                    if config_path.exists():
                        try:
                            with open(config_path, 'r') as cfg:
                                config = yaml.safe_load(cfg)
                                target_lane_width = config.get('trajectory', {}).get('target_lane_width_m', 3.6)
                        except:
                            pass
                    right_lane_line_x = f["perception/right_lane_line_x"][:]
                    expected_right_center = right_lane_line_x - (target_lane_width / 2.0)
                    series[name] = expected_right_center
                    min_len = len(expected_right_center) if min_len is None else min(min_len, len(expected_right_center))
                else:
                    if name not in f or not _is_numeric_series(f[name]):
                        continue
                    values = f[name][:]
                    series[name] = values
                    min_len = len(values) if min_len is None else min(min_len, len(values))

            if min_len is None or min_len == 0:
                return jsonify({"error": "No valid signals found"}), 400

            payload = {
                "time_key": time_key if time_series is not None else None,
                "time": time_series[:min_len].astype(float).tolist() if time_series is not None else None,
                "signals": {},
            }
            for name, values in series.items():
                payload["signals"][name] = values[:min_len].astype(float).tolist()

            return jsonify(payload)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/track/<track_name>/curve-windows')
def get_track_curve_windows(track_name):
    """Return canonical segment and curve distance windows for a track."""
    try:
        payload = _load_track_curve_windows(track_name)
        return jsonify(payload)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/recording/<path:filename>/frame/<int:frame_index>')
def get_frame_data(filename, frame_index):
    """Get all data for a specific frame.
    
    Uses timestamp-based synchronization to match data from different datasets
    that may have different lengths or frame indices.
    """
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    
    try:
        lateral_cfg = _load_lateral_control_config()
        with h5py.File(filepath, 'r') as f:
            frame_data = {}
            
            # Get camera frame timestamp (this is our reference)
            camera_timestamp = None
            if 'camera/images' in f and frame_index < len(f['camera/images']):
                camera_timestamp = float(f['camera/timestamps'][frame_index])
                frame_data['camera'] = {
                    'timestamp': camera_timestamp,
                    'frame_id': int(f['camera/frame_ids'][frame_index])
                }
                if 'camera/topdown_images' in f and frame_index < len(f['camera/topdown_images']):
                    frame_data['camera_topdown'] = {
                        'timestamp': float(f['camera/topdown_timestamps'][frame_index]),
                        'frame_id': int(f['camera/topdown_frame_ids'][frame_index])
                    }
            else:
                # No camera frame at this index - return empty
                return jsonify(frame_data)
            
            # Nearest-valid bounded pairing policy (seconds).
            max_pair_diff_s = {
                "vehicle": 0.2,
                "perception": 0.2,
                "trajectory": 0.2,
                "control": 0.2,
            }

            # Helper function to find closest timestamp match.
            def find_nearest_with_diff(timestamps, target_ts, max_diff=0.1):
                """Find closest index and absolute diff (seconds), bounded by max_diff."""
                if len(timestamps) == 0 or target_ts is None or not np.isfinite(target_ts):
                    return None, None
                diffs = np.abs(timestamps - target_ts)
                closest_idx = int(np.argmin(diffs))
                closest_diff = float(diffs[closest_idx])
                if max_diff is not None and closest_diff > float(max_diff):
                    return None, closest_diff
                return closest_idx, closest_diff
            
            # Initialize indices
            vehicle_idx = None
            perception_idx = None
            trajectory_idx = None
            control_idx = None
            vehicle_dt_s = None
            perception_dt_s = None
            trajectory_dt_s = None
            control_dt_s = None
            
            # Vehicle state - find closest by timestamp
            if 'vehicle/timestamps' in f and len(f['vehicle/timestamps']) > 0:
                vehicle_timestamps = np.array(f['vehicle/timestamps'])
                vehicle_idx, vehicle_dt_s = find_nearest_with_diff(
                    vehicle_timestamps, camera_timestamp, max_diff=max_pair_diff_s["vehicle"]
                )
                
                if vehicle_idx is not None and vehicle_idx < len(f['vehicle/position']):
                    frame_data['vehicle'] = {
                        # NEW: Camera calibration - actual y pixel where 8m appears
                        'camera_8m_screen_y': float(f['vehicle/camera_8m_screen_y'][vehicle_idx]) if 'vehicle/camera_8m_screen_y' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/camera_8m_screen_y']) else None,
                        'camera_lookahead_screen_y': float(f['vehicle/camera_lookahead_screen_y'][vehicle_idx]) if 'vehicle/camera_lookahead_screen_y' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/camera_lookahead_screen_y']) else None,
                        'ground_truth_lookahead_distance': float(f['vehicle/ground_truth_lookahead_distance'][vehicle_idx]) if 'vehicle/ground_truth_lookahead_distance' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/ground_truth_lookahead_distance']) else None,
                        'right_lane_fiducials_point_count': int(f['vehicle/right_lane_fiducials_point_count'][vehicle_idx]) if 'vehicle/right_lane_fiducials_point_count' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/right_lane_fiducials_point_count']) else 0,
                        'right_lane_fiducials_horizon_meters': float(f['vehicle/right_lane_fiducials_horizon_meters'][vehicle_idx]) if 'vehicle/right_lane_fiducials_horizon_meters' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/right_lane_fiducials_horizon_meters']) else 0.0,
                        'right_lane_fiducials_spacing_meters': float(f['vehicle/right_lane_fiducials_spacing_meters'][vehicle_idx]) if 'vehicle/right_lane_fiducials_spacing_meters' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/right_lane_fiducials_spacing_meters']) else 0.0,
                        'right_lane_fiducials_enabled': bool(f['vehicle/right_lane_fiducials_enabled'][vehicle_idx]) if 'vehicle/right_lane_fiducials_enabled' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/right_lane_fiducials_enabled']) else False,
                        # NEW: Camera FOV values from Unity
                        'camera_field_of_view': float(f['vehicle/camera_field_of_view'][vehicle_idx]) if 'vehicle/camera_field_of_view' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/camera_field_of_view']) else None,
                        'camera_horizontal_fov': float(f['vehicle/camera_horizontal_fov'][vehicle_idx]) if 'vehicle/camera_horizontal_fov' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/camera_horizontal_fov']) else None,
                        # NEW: Camera position and forward direction from Unity
                        'camera_pos_x': float(f['vehicle/camera_pos_x'][vehicle_idx]) if 'vehicle/camera_pos_x' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/camera_pos_x']) else None,
                        'camera_pos_y': float(f['vehicle/camera_pos_y'][vehicle_idx]) if 'vehicle/camera_pos_y' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/camera_pos_y']) else None,
                        'camera_pos_z': float(f['vehicle/camera_pos_z'][vehicle_idx]) if 'vehicle/camera_pos_z' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/camera_pos_z']) else None,
                        'camera_forward_x': float(f['vehicle/camera_forward_x'][vehicle_idx]) if 'vehicle/camera_forward_x' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/camera_forward_x']) else None,
                        'camera_forward_y': float(f['vehicle/camera_forward_y'][vehicle_idx]) if 'vehicle/camera_forward_y' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/camera_forward_y']) else None,
                        'camera_forward_z': float(f['vehicle/camera_forward_z'][vehicle_idx]) if 'vehicle/camera_forward_z' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/camera_forward_z']) else None,
                        'topdown_camera_pos_x': float(f['vehicle/topdown_camera_pos_x'][vehicle_idx]) if 'vehicle/topdown_camera_pos_x' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/topdown_camera_pos_x']) else None,
                        'topdown_camera_pos_y': float(f['vehicle/topdown_camera_pos_y'][vehicle_idx]) if 'vehicle/topdown_camera_pos_y' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/topdown_camera_pos_y']) else None,
                        'topdown_camera_pos_z': float(f['vehicle/topdown_camera_pos_z'][vehicle_idx]) if 'vehicle/topdown_camera_pos_z' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/topdown_camera_pos_z']) else None,
                        'topdown_camera_forward_x': float(f['vehicle/topdown_camera_forward_x'][vehicle_idx]) if 'vehicle/topdown_camera_forward_x' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/topdown_camera_forward_x']) else None,
                        'topdown_camera_forward_y': float(f['vehicle/topdown_camera_forward_y'][vehicle_idx]) if 'vehicle/topdown_camera_forward_y' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/topdown_camera_forward_y']) else None,
                        'topdown_camera_forward_z': float(f['vehicle/topdown_camera_forward_z'][vehicle_idx]) if 'vehicle/topdown_camera_forward_z' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/topdown_camera_forward_z']) else None,
                        'topdown_camera_orthographic_size': float(f['vehicle/topdown_camera_orthographic_size'][vehicle_idx]) if 'vehicle/topdown_camera_orthographic_size' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/topdown_camera_orthographic_size']) else None,
                        # NEW: Debug fields for diagnosing ground truth offset issues
                        'road_center_at_car_x': float(f['vehicle/road_center_at_car_x'][vehicle_idx]) if 'vehicle/road_center_at_car_x' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/road_center_at_car_x']) else None,
                        'road_center_at_car_y': float(f['vehicle/road_center_at_car_y'][vehicle_idx]) if 'vehicle/road_center_at_car_y' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/road_center_at_car_y']) else None,
                        'road_center_at_car_z': float(f['vehicle/road_center_at_car_z'][vehicle_idx]) if 'vehicle/road_center_at_car_z' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/road_center_at_car_z']) else None,
                        'road_center_at_lookahead_x': float(f['vehicle/road_center_at_lookahead_x'][vehicle_idx]) if 'vehicle/road_center_at_lookahead_x' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/road_center_at_lookahead_x']) else None,
                        'road_center_at_lookahead_y': float(f['vehicle/road_center_at_lookahead_y'][vehicle_idx]) if 'vehicle/road_center_at_lookahead_y' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/road_center_at_lookahead_y']) else None,
                        'road_center_at_lookahead_z': float(f['vehicle/road_center_at_lookahead_z'][vehicle_idx]) if 'vehicle/road_center_at_lookahead_z' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/road_center_at_lookahead_z']) else None,
                        'road_center_reference_t': float(f['vehicle/road_center_reference_t'][vehicle_idx]) if 'vehicle/road_center_reference_t' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/road_center_reference_t']) else None,
                        # NEW: Calculate actual 2D distance from camera to road center at lookahead (XZ plane, ignoring Y)
                        'actual_distance_to_road_center': None,  # Will calculate below if we have the data
                        'timestamp': float(vehicle_timestamps[vehicle_idx]),
                        'position': numpy_to_list(f['vehicle/position'][vehicle_idx]),
                        'rotation': numpy_to_list(f['vehicle/rotation'][vehicle_idx]),
                        'velocity': numpy_to_list(f['vehicle/velocity'][vehicle_idx]),
                        'angular_velocity': numpy_to_list(f['vehicle/angular_velocity'][vehicle_idx]),
                        'speed': float(f['vehicle/speed'][vehicle_idx]),
                        'speed_limit': float(f['vehicle/speed_limit'][vehicle_idx]) if 'vehicle/speed_limit' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/speed_limit']) else None,
                        'speed_limit_preview': float(f['vehicle/speed_limit_preview'][vehicle_idx]) if 'vehicle/speed_limit_preview' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/speed_limit_preview']) else None,
                        'speed_limit_preview_distance': float(f['vehicle/speed_limit_preview_distance'][vehicle_idx]) if 'vehicle/speed_limit_preview_distance' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/speed_limit_preview_distance']) else None,
                        'speed_limit_preview_min_distance': float(f['vehicle/speed_limit_preview_min_distance'][vehicle_idx]) if 'vehicle/speed_limit_preview_min_distance' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/speed_limit_preview_min_distance']) else None,
                        'speed_limit_preview_mid': float(f['vehicle/speed_limit_preview_mid'][vehicle_idx]) if 'vehicle/speed_limit_preview_mid' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/speed_limit_preview_mid']) else None,
                        'speed_limit_preview_mid_distance': float(f['vehicle/speed_limit_preview_mid_distance'][vehicle_idx]) if 'vehicle/speed_limit_preview_mid_distance' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/speed_limit_preview_mid_distance']) else None,
                        'speed_limit_preview_mid_min_distance': float(f['vehicle/speed_limit_preview_mid_min_distance'][vehicle_idx]) if 'vehicle/speed_limit_preview_mid_min_distance' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/speed_limit_preview_mid_min_distance']) else None,
                        'speed_limit_preview_long': float(f['vehicle/speed_limit_preview_long'][vehicle_idx]) if 'vehicle/speed_limit_preview_long' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/speed_limit_preview_long']) else None,
                        'speed_limit_preview_long_distance': float(f['vehicle/speed_limit_preview_long_distance'][vehicle_idx]) if 'vehicle/speed_limit_preview_long_distance' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/speed_limit_preview_long_distance']) else None,
                        'speed_limit_preview_long_min_distance': float(f['vehicle/speed_limit_preview_long_min_distance'][vehicle_idx]) if 'vehicle/speed_limit_preview_long_min_distance' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/speed_limit_preview_long_min_distance']) else None,
                        'steering_angle': float(f['vehicle/steering_angle'][vehicle_idx]),
                        'steering_angle_actual': float(f['vehicle/steering_angle_actual'][vehicle_idx])
                        if 'vehicle/steering_angle_actual' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/steering_angle_actual']) else None
                        ,
                        'steering_input': float(f['vehicle/steering_input'][vehicle_idx])
                        if 'vehicle/steering_input' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/steering_input']) else None,
                        'desired_steer_angle': float(f['vehicle/desired_steer_angle'][vehicle_idx])
                        if 'vehicle/desired_steer_angle' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/desired_steer_angle']) else None,
                        'unity_time': float(f['vehicle/unity_time'][vehicle_idx]) if 'vehicle/unity_time' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/unity_time']) else None,
                        'unity_frame_count': int(f['vehicle/unity_frame_count'][vehicle_idx]) if 'vehicle/unity_frame_count' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/unity_frame_count']) else None,
                        'unity_delta_time': float(f['vehicle/unity_delta_time'][vehicle_idx]) if 'vehicle/unity_delta_time' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/unity_delta_time']) else None,
                        'unity_smooth_delta_time': float(f['vehicle/unity_smooth_delta_time'][vehicle_idx]) if 'vehicle/unity_smooth_delta_time' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/unity_smooth_delta_time']) else None,
                        'unity_unscaled_delta_time': float(f['vehicle/unity_unscaled_delta_time'][vehicle_idx]) if 'vehicle/unity_unscaled_delta_time' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/unity_unscaled_delta_time']) else None,
                        'unity_time_scale': float(f['vehicle/unity_time_scale'][vehicle_idx]) if 'vehicle/unity_time_scale' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/unity_time_scale']) else None,
                        'radar_fwd_detected': float(f['vehicle/radar_fwd_detected'][vehicle_idx]) if 'vehicle/radar_fwd_detected' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/radar_fwd_detected']) else None,
                        'radar_fwd_distance_m': float(f['vehicle/radar_fwd_distance_m'][vehicle_idx]) if 'vehicle/radar_fwd_distance_m' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/radar_fwd_distance_m']) else None,
                        'radar_fwd_range_rate_mps': float(f['vehicle/radar_fwd_range_rate_mps'][vehicle_idx]) if 'vehicle/radar_fwd_range_rate_mps' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/radar_fwd_range_rate_mps']) else None,
                        'acc_active': float(f['vehicle/acc_active'][vehicle_idx]) if 'vehicle/acc_active' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/acc_active']) else None,
                        'acc_target_gap_m': float(f['vehicle/acc_target_gap_m'][vehicle_idx]) if 'vehicle/acc_target_gap_m' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/acc_target_gap_m']) else None,
                        'acc_gap_error_m': float(f['vehicle/acc_gap_error_m'][vehicle_idx]) if 'vehicle/acc_gap_error_m' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/acc_gap_error_m']) else None,
                        'acc_ttc_s': float(f['vehicle/acc_ttc_s'][vehicle_idx]) if 'vehicle/acc_ttc_s' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/acc_ttc_s']) else None,
                        'acc_target_speed_mps': float(f['vehicle/acc_target_speed_mps'][vehicle_idx]) if 'vehicle/acc_target_speed_mps' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/acc_target_speed_mps']) else None,
                        'acc_request_estop': bool(f['vehicle/acc_request_estop'][vehicle_idx]) if 'vehicle/acc_request_estop' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/acc_request_estop']) else False,
                        'lead_collision_override_active': bool(f['vehicle/lead_collision_override_active'][vehicle_idx]) if 'vehicle/lead_collision_override_active' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/lead_collision_override_active']) else False,
                    }
                    if 'vehicle/acc_state_code' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/acc_state_code']):
                        raw_state = f['vehicle/acc_state_code'][vehicle_idx]
                        frame_data['vehicle']['acc_state_code'] = raw_state.decode('utf-8', 'ignore') if isinstance(raw_state, (bytes, bytearray)) else str(raw_state)
                    if 'vehicle/acc_safety_mode_code' in f and vehicle_idx is not None and vehicle_idx < len(f['vehicle/acc_safety_mode_code']):
                        raw_mode = f['vehicle/acc_safety_mode_code'][vehicle_idx]
                        frame_data['vehicle']['acc_safety_mode_code'] = raw_mode.decode('utf-8', 'ignore') if isinstance(raw_mode, (bytes, bytearray)) else str(raw_mode)
                    for stream_key in [
                        'stream_front_source_timestamp',
                        'stream_topdown_source_timestamp',
                        'stream_front_timestamp_reused',
                        'stream_topdown_timestamp_reused',
                        'stream_front_timestamp_non_monotonic',
                        'stream_topdown_timestamp_non_monotonic',
                        'stream_front_negative_frame_delta',
                        'stream_topdown_negative_frame_delta',
                        'stream_front_frame_id_reused',
                        'stream_topdown_frame_id_reused',
                        'stream_front_clock_jump',
                        'stream_topdown_clock_jump',
                    ]:
                        ds = f"vehicle/{stream_key}"
                        if ds in f and vehicle_idx < len(f[ds]):
                            frame_data['vehicle'][stream_key] = float(f[ds][vehicle_idx])
                    
                    # Calculate actual distance from camera to road center at lookahead (2D, XZ plane)
                    if (frame_data['vehicle'].get('camera_pos_x') is not None and 
                        frame_data['vehicle'].get('camera_pos_z') is not None and
                        frame_data['vehicle'].get('road_center_at_lookahead_x') is not None and
                        frame_data['vehicle'].get('road_center_at_lookahead_z') is not None):
                        cam_x = frame_data['vehicle']['camera_pos_x']
                        cam_z = frame_data['vehicle']['camera_pos_z']
                        road_x = frame_data['vehicle']['road_center_at_lookahead_x']
                        road_z = frame_data['vehicle']['road_center_at_lookahead_z']
                        actual_dist = np.sqrt((road_x - cam_x)**2 + (road_z - cam_z)**2)
                        frame_data['vehicle']['actual_distance_to_road_center'] = float(actual_dist)

                    if 'vehicle/right_lane_fiducials_vehicle_xy' in f and vehicle_idx < len(f['vehicle/right_lane_fiducials_vehicle_xy']):
                        frame_data['vehicle']['right_lane_fiducials_vehicle_points'] = parse_flattened_xy_points(
                            f['vehicle/right_lane_fiducials_vehicle_xy'][vehicle_idx],
                            include_valid=False,
                        )
                    else:
                        frame_data['vehicle']['right_lane_fiducials_vehicle_points'] = []
                    if 'vehicle/right_lane_fiducials_vehicle_true_xy' in f and vehicle_idx < len(f['vehicle/right_lane_fiducials_vehicle_true_xy']):
                        frame_data['vehicle']['right_lane_fiducials_vehicle_true_points'] = parse_flattened_xy_points(
                            f['vehicle/right_lane_fiducials_vehicle_true_xy'][vehicle_idx],
                            include_valid=False,
                        )
                    else:
                        frame_data['vehicle']['right_lane_fiducials_vehicle_true_points'] = []
                    if 'vehicle/right_lane_fiducials_vehicle_monotonic_xy' in f and vehicle_idx < len(f['vehicle/right_lane_fiducials_vehicle_monotonic_xy']):
                        frame_data['vehicle']['right_lane_fiducials_vehicle_monotonic_points'] = parse_flattened_xy_points(
                            f['vehicle/right_lane_fiducials_vehicle_monotonic_xy'][vehicle_idx],
                            include_valid=False,
                        )
                    else:
                        frame_data['vehicle']['right_lane_fiducials_vehicle_monotonic_points'] = []
                    if 'vehicle/right_lane_fiducials_world_xyz' in f and vehicle_idx < len(f['vehicle/right_lane_fiducials_world_xyz']):
                        frame_data['vehicle']['right_lane_fiducials_world_points'] = parse_flattened_xyz_points(
                            f['vehicle/right_lane_fiducials_world_xyz'][vehicle_idx],
                        )
                    else:
                        frame_data['vehicle']['right_lane_fiducials_world_points'] = []
                    if 'vehicle/oracle_trajectory_world_xyz' in f and vehicle_idx < len(f['vehicle/oracle_trajectory_world_xyz']):
                        frame_data['vehicle']['oracle_trajectory_world_points'] = parse_flattened_xyz_points(
                            f['vehicle/oracle_trajectory_world_xyz'][vehicle_idx],
                        )
                    else:
                        frame_data['vehicle']['oracle_trajectory_world_points'] = []
                    if 'vehicle/oracle_trajectory_screen_xy' in f and vehicle_idx < len(f['vehicle/oracle_trajectory_screen_xy']):
                        frame_data['vehicle']['oracle_trajectory_screen_points'] = parse_flattened_xy_points(
                            f['vehicle/oracle_trajectory_screen_xy'][vehicle_idx],
                            include_valid=True,
                        )
                    else:
                        frame_data['vehicle']['oracle_trajectory_screen_points'] = []

                    if 'vehicle/right_lane_fiducials_screen_xy' in f and vehicle_idx < len(f['vehicle/right_lane_fiducials_screen_xy']):
                        frame_data['vehicle']['right_lane_fiducials_screen_points'] = parse_flattened_xy_points(
                            f['vehicle/right_lane_fiducials_screen_xy'][vehicle_idx],
                            include_valid=True,
                        )
                    else:
                        frame_data['vehicle']['right_lane_fiducials_screen_points'] = []
            
            # Perception data - find closest by timestamp
            if 'perception/timestamps' in f and len(f['perception/timestamps']) > 0:
                perception_timestamps = np.array(f['perception/timestamps'])
                perception_idx, perception_dt_s = find_nearest_with_diff(
                    perception_timestamps, camera_timestamp, max_diff=max_pair_diff_s["perception"]
                )
                
                if perception_idx is not None and perception_idx < len(f['perception/confidence']):
                    frame_data['perception'] = {
                        'timestamp': float(perception_timestamps[perception_idx]),
                        'confidence': float(f['perception/confidence'][perception_idx]),
                        'detection_method': f['perception/detection_method'][perception_idx].decode('utf-8') if isinstance(f['perception/detection_method'][perception_idx], bytes) else str(f['perception/detection_method'][perception_idx]),
                        'num_lanes_detected': int(f['perception/num_lanes_detected'][perception_idx]) if 'perception/num_lanes_detected' in f and perception_idx < len(f['perception/num_lanes_detected']) else None
                    }
                    
                    # Try new name first, fall back to old name for backward compatibility
                    if 'perception/left_lane_line_x' in f and perception_idx < len(f['perception/left_lane_line_x']):
                        frame_data['perception']['left_lane_line_x'] = float(f['perception/left_lane_line_x'][perception_idx])
                    elif 'perception/left_lane_x' in f and perception_idx < len(f['perception/left_lane_x']):
                        frame_data['perception']['left_lane_line_x'] = float(f['perception/left_lane_x'][perception_idx])  # Backward compatibility
                    if 'perception/right_lane_line_x' in f and perception_idx < len(f['perception/right_lane_line_x']):
                        frame_data['perception']['right_lane_line_x'] = float(f['perception/right_lane_line_x'][perception_idx])
                    elif 'perception/right_lane_x' in f and perception_idx < len(f['perception/right_lane_x']):
                        frame_data['perception']['right_lane_line_x'] = float(f['perception/right_lane_x'][perception_idx])  # Backward compatibility
                    
                    # NEW: Read perception health metrics
                    if 'perception/consecutive_bad_detection_frames' in f and perception_idx < len(f['perception/consecutive_bad_detection_frames']):
                        frame_data['perception']['consecutive_bad_detection_frames'] = int(f['perception/consecutive_bad_detection_frames'][perception_idx])
                    if 'perception/perception_health_score' in f and perception_idx < len(f['perception/perception_health_score']):
                        frame_data['perception']['perception_health_score'] = float(f['perception/perception_health_score'][perception_idx])
                    if 'perception/perception_health_status' in f and perception_idx < len(f['perception/perception_health_status']):
                        health_status = f['perception/perception_health_status'][perception_idx]
                        if isinstance(health_status, bytes):
                            health_status = health_status.decode('utf-8')
                        frame_data['perception']['perception_health_status'] = health_status
                    if 'perception/perception_bad_events' in f and perception_idx < len(f['perception/perception_bad_events']):
                        bad_events = f['perception/perception_bad_events'][perception_idx]
                        if isinstance(bad_events, bytes):
                            bad_events = bad_events.decode('utf-8')
                        frame_data['perception']['perception_bad_events'] = bad_events if bad_events else None
                    if 'perception/perception_bad_events_recent' in f and perception_idx < len(f['perception/perception_bad_events_recent']):
                        bad_events_recent = f['perception/perception_bad_events_recent'][perception_idx]
                        if isinstance(bad_events_recent, bytes):
                            bad_events_recent = bad_events_recent.decode('utf-8')
                        frame_data['perception']['perception_bad_events_recent'] = (
                            bad_events_recent if bad_events_recent else None
                        )
                    if 'perception/perception_clamp_events' in f and perception_idx < len(f['perception/perception_clamp_events']):
                        clamp_events = f['perception/perception_clamp_events'][perception_idx]
                        if isinstance(clamp_events, bytes):
                            clamp_events = clamp_events.decode('utf-8')
                        frame_data['perception']['perception_clamp_events'] = clamp_events if clamp_events else None
                    if 'perception/perception_timestamp_frozen' in f and perception_idx < len(f['perception/perception_timestamp_frozen']):
                        frame_data['perception']['perception_timestamp_frozen'] = bool(
                            f['perception/perception_timestamp_frozen'][perception_idx]
                        )
                    
                    # NEW: Read stale data fields
                    if 'perception/using_stale_data' in f and perception_idx < len(f['perception/using_stale_data']):
                        frame_data['perception']['using_stale_data'] = bool(f['perception/using_stale_data'][perception_idx])
                    if 'perception/stale_reason' in f and perception_idx < len(f['perception/stale_reason']):
                        stale_reason = f['perception/stale_reason'][perception_idx]
                        if isinstance(stale_reason, bytes):
                            stale_reason = stale_reason.decode('utf-8')
                        stale_reason = stale_reason.strip('\x00').strip()
                        frame_data['perception']['stale_data_reason'] = stale_reason if stale_reason else None
                    if 'perception/reject_reason' in f and perception_idx < len(f['perception/reject_reason']):
                        reject_reason = f['perception/reject_reason'][perception_idx]
                        if isinstance(reject_reason, bytes):
                            reject_reason = reject_reason.decode('utf-8')
                        frame_data['perception']['reject_reason'] = reject_reason if reject_reason else None
                    
                    # NEW: Read jump detection fields (help understand why stale data is used)
                    if 'perception/left_jump_magnitude' in f and perception_idx < len(f['perception/left_jump_magnitude']):
                        left_jump = float(f['perception/left_jump_magnitude'][perception_idx])
                        frame_data['perception']['left_jump_magnitude'] = left_jump if left_jump > 0.0 else None
                    if 'perception/right_jump_magnitude' in f and perception_idx < len(f['perception/right_jump_magnitude']):
                        right_jump = float(f['perception/right_jump_magnitude'][perception_idx])
                        frame_data['perception']['right_jump_magnitude'] = right_jump if right_jump > 0.0 else None
                    if 'perception/jump_threshold' in f and perception_idx < len(f['perception/jump_threshold']):
                        jump_threshold = float(f['perception/jump_threshold'][perception_idx])
                        frame_data['perception']['jump_threshold'] = jump_threshold if jump_threshold > 0.0 else None
                    
                    # NEW: Read instability diagnostic fields
                    if 'perception/actual_detected_left_lane_x' in f and perception_idx < len(f['perception/actual_detected_left_lane_x']):
                        actual_left = float(f['perception/actual_detected_left_lane_x'][perception_idx])
                        frame_data['perception']['actual_detected_left_lane_x'] = actual_left if actual_left != 0.0 else None
                    if 'perception/actual_detected_right_lane_x' in f and perception_idx < len(f['perception/actual_detected_right_lane_x']):
                        actual_right = float(f['perception/actual_detected_right_lane_x'][perception_idx])
                        frame_data['perception']['actual_detected_right_lane_x'] = actual_right if actual_right != 0.0 else None
                    if 'perception/instability_width_change' in f and perception_idx < len(f['perception/instability_width_change']):
                        width_change = float(f['perception/instability_width_change'][perception_idx])
                        frame_data['perception']['instability_width_change'] = width_change if width_change > 0.0 else None
                    if 'perception/instability_center_shift' in f and perception_idx < len(f['perception/instability_center_shift']):
                        center_shift = float(f['perception/instability_center_shift'][perception_idx])
                        frame_data['perception']['instability_center_shift'] = center_shift if center_shift > 0.0 else None
                    
                    # NEW: Read fit_points (points used for polynomial fitting)
                    if 'perception/fit_points_left' in f and perception_idx < len(f['perception/fit_points_left']):
                        try:
                            fit_points_left_json = f['perception/fit_points_left'][perception_idx]
                            if isinstance(fit_points_left_json, bytes):
                                fit_points_left_json = fit_points_left_json.decode('utf-8')
                            if fit_points_left_json:
                                frame_data['perception']['fit_points_left'] = json.loads(fit_points_left_json)
                        except Exception:
                            pass
                    if 'perception/fit_points_right' in f and perception_idx < len(f['perception/fit_points_right']):
                        try:
                            fit_points_right_json = f['perception/fit_points_right'][perception_idx]
                            if isinstance(fit_points_right_json, bytes):
                                fit_points_right_json = fit_points_right_json.decode('utf-8')
                            if fit_points_right_json:
                                frame_data['perception']['fit_points_right'] = json.loads(fit_points_right_json)
                        except Exception:
                            pass
                    if 'perception/segmentation_mask_png' in f and perception_idx < len(f['perception/segmentation_mask_png']):
                        try:
                            mask_bytes = f['perception/segmentation_mask_png'][perception_idx]
                            has_data = False
                            if isinstance(mask_bytes, np.ndarray):
                                has_data = len(mask_bytes) > 0
                                mask_bytes = mask_bytes.tobytes() if has_data else b""
                            elif isinstance(mask_bytes, (bytes, bytearray)):
                                has_data = len(mask_bytes) > 0
                            if has_data:
                                mask_b64 = base64.b64encode(mask_bytes).decode('utf-8')
                                frame_data['perception']['segmentation_mask_png'] = (
                                    f"data:image/png;base64,{mask_b64}"
                                )
                        except Exception:
                            pass
                    
                    # Read lane line coefficients if available
                    if 'perception/lane_line_coefficients' in f and perception_idx < len(f['perception/lane_line_coefficients']):
                        coeffs_array = f['perception/lane_line_coefficients'][perception_idx]
                        num_lanes = frame_data['perception'].get('num_lanes_detected', 0)
                        num_coeffs_per_lane = 3  # 2nd degree polynomial: ax^2 + bx + c
                        
                        # Handle both flattened array and nested array formats
                        if hasattr(coeffs_array, '__len__') and len(coeffs_array) > 0:
                            # Check if it's already a nested array (list of arrays)
                            if num_lanes > 0 and isinstance(coeffs_array[0], (list, np.ndarray)) and len(coeffs_array[0]) == num_coeffs_per_lane:
                                # Already nested - convert to list of lists
                                lane_coeffs_list = [list(c) if isinstance(c, np.ndarray) else c for c in coeffs_array]
                                frame_data['perception']['lane_line_coefficients'] = lane_coeffs_list
                            else:
                                # Flattened array: [coeff0_lane0, coeff1_lane0, coeff2_lane0, coeff0_lane1, ...]
                                expected_length = num_lanes * num_coeffs_per_lane
                                if len(coeffs_array) >= expected_length:
                                    lane_coeffs_list = []
                                    for i in range(num_lanes):
                                        start_idx = i * num_coeffs_per_lane
                                        end_idx = start_idx + num_coeffs_per_lane
                                        lane_coeffs = coeffs_array[start_idx:end_idx].tolist()
                                        lane_coeffs_list.append(lane_coeffs)
                                    frame_data['perception']['lane_line_coefficients'] = lane_coeffs_list
            
            # Trajectory data - find closest by timestamp
            if 'trajectory/timestamps' in f and len(f['trajectory/timestamps']) > 0:
                trajectory_timestamps = np.array(f['trajectory/timestamps'])
                trajectory_idx, trajectory_dt_s = find_nearest_with_diff(
                    trajectory_timestamps, camera_timestamp, max_diff=max_pair_diff_s["trajectory"]
                )
                
                if trajectory_idx is not None and trajectory_idx < len(f['trajectory/reference_point_x']):
                    frame_data['trajectory'] = {
                        'timestamp': float(trajectory_timestamps[trajectory_idx]),
                        'reference_point': {
                            'x': float(f['trajectory/reference_point_x'][trajectory_idx]),
                            'y': float(f['trajectory/reference_point_y'][trajectory_idx]),
                            'heading': float(f['trajectory/reference_point_heading'][trajectory_idx]),
                            'velocity': float(f['trajectory/reference_point_velocity'][trajectory_idx]) if 'trajectory/reference_point_velocity' in f and trajectory_idx < len(f['trajectory/reference_point_velocity']) else None
                        }
                    }
                    
                    if 'trajectory/reference_point_raw_x' in f and trajectory_idx < len(f['trajectory/reference_point_raw_x']):
                        frame_data['trajectory']['reference_point_raw'] = {
                            'x': float(f['trajectory/reference_point_raw_x'][trajectory_idx]),
                            'y': float(f['trajectory/reference_point_raw_y'][trajectory_idx]),
                            'heading': float(f['trajectory/reference_point_raw_heading'][trajectory_idx])
                        }
                    
                    # NEW: Load debug fields (method and perception center)
                    if 'trajectory/reference_point_method' in f and trajectory_idx < len(f['trajectory/reference_point_method']):
                        method_val = f['trajectory/reference_point_method'][trajectory_idx]
                        if isinstance(method_val, bytes):
                            method_val = method_val.decode('utf-8')
                        frame_data['trajectory']['reference_point_method'] = method_val
                    if 'trajectory/perception_center_x' in f and trajectory_idx < len(f['trajectory/perception_center_x']):
                        frame_data['trajectory']['perception_center_x'] = float(f['trajectory/perception_center_x'][trajectory_idx])
                    
                    # NEW: Load trajectory points if available
                    if 'trajectory/trajectory_points' in f and trajectory_idx < len(f['trajectory/trajectory_points']):
                        traj_points = f['trajectory/trajectory_points'][trajectory_idx]
                        if traj_points is not None and len(traj_points) > 0:
                            # CRITICAL FIX: trajectory_points are stored as flattened arrays (N*3,)
                            # Need to reshape to (N, 3) before iterating
                            try:
                                # Check if it's already 2D
                                if traj_points.ndim == 2 and traj_points.shape[1] == 3:
                                    # Already 2D [N, 3] - use as is
                                    traj_points_2d = traj_points
                                elif traj_points.ndim == 1:
                                    # Flattened array - reshape to (N, 3)
                                    if len(traj_points) % 3 == 0:
                                        traj_points_2d = traj_points.reshape(-1, 3)
                                    else:
                                        # Invalid size - skip
                                        traj_points_2d = np.array([], dtype=np.float32).reshape(0, 3)
                                else:
                                    # Invalid shape - skip
                                    traj_points_2d = np.array([], dtype=np.float32).reshape(0, 3)
                                
                                # Convert to list of dicts for JSON serialization
                                frame_data['trajectory']['trajectory_points'] = [
                                    {'x': float(p[0]), 'y': float(p[1]), 'heading': float(p[2])}
                                    for p in traj_points_2d
                                ]
                            except Exception as e:
                                # If there's any error reading trajectory points, skip them
                                # Don't break the entire frame loading
                                print(f"Warning: Error reading trajectory_points for frame {trajectory_idx}: {e}")
                                frame_data['trajectory']['trajectory_points'] = []
                    if 'trajectory/oracle_points' in f and trajectory_idx < len(f['trajectory/oracle_points']):
                        oracle_points = f['trajectory/oracle_points'][trajectory_idx]
                        if oracle_points is not None and len(oracle_points) > 0:
                            try:
                                if oracle_points.ndim == 2 and oracle_points.shape[1] == 2:
                                    oracle_points_2d = oracle_points
                                elif oracle_points.ndim == 1:
                                    if len(oracle_points) % 2 == 0:
                                        oracle_points_2d = oracle_points.reshape(-1, 2)
                                    else:
                                        oracle_points_2d = np.array([], dtype=np.float32).reshape(0, 2)
                                else:
                                    oracle_points_2d = np.array([], dtype=np.float32).reshape(0, 2)
                                frame_data['trajectory']['oracle_points'] = [
                                    {'x': float(p[0]), 'y': float(p[1])}
                                    for p in oracle_points_2d
                                ]
                            except Exception as e:
                                print(f"Warning: Error reading oracle_points for frame {trajectory_idx}: {e}")
                                frame_data['trajectory']['oracle_points'] = []
                        else:
                            frame_data['trajectory']['oracle_points'] = []
                    if 'trajectory/oracle_point_count' in f and trajectory_idx < len(f['trajectory/oracle_point_count']):
                        frame_data['trajectory']['oracle_point_count'] = int(
                            f['trajectory/oracle_point_count'][trajectory_idx]
                        )
                    if 'trajectory/oracle_horizon_meters' in f and trajectory_idx < len(f['trajectory/oracle_horizon_meters']):
                        frame_data['trajectory']['oracle_horizon_meters'] = float(
                            f['trajectory/oracle_horizon_meters'][trajectory_idx]
                        )
                    if 'trajectory/oracle_point_spacing_meters' in f and trajectory_idx < len(f['trajectory/oracle_point_spacing_meters']):
                        frame_data['trajectory']['oracle_point_spacing_meters'] = float(
                            f['trajectory/oracle_point_spacing_meters'][trajectory_idx]
                        )
                    if 'trajectory/oracle_samples_enabled' in f and trajectory_idx < len(f['trajectory/oracle_samples_enabled']):
                        frame_data['trajectory']['oracle_samples_enabled'] = bool(
                            f['trajectory/oracle_samples_enabled'][trajectory_idx]
                        )
                    traj_diag_fields = [
                        "diag_available",
                        "diag_generated_by_fallback",
                        "diag_points_generated",
                        "diag_x_clip_count",
                        "diag_pre_y0",
                        "diag_pre_y1",
                        "diag_pre_y2",
                        "diag_post_y0",
                        "diag_post_y1",
                        "diag_post_y2",
                        "diag_used_provided_distance0",
                        "diag_used_provided_distance1",
                        "diag_used_provided_distance2",
                        "diag_post_minus_pre_y0",
                        "diag_post_minus_pre_y1",
                        "diag_post_minus_pre_y2",
                        "diag_preclip_x0",
                        "diag_preclip_x1",
                        "diag_preclip_x2",
                        "diag_preclip_x_abs_max",
                        "diag_preclip_x_abs_p95",
                        "diag_preclip_mean_12_20m_lane_source_x",
                        "diag_preclip_mean_12_20m_distance_scale_delta_x",
                        "diag_preclip_mean_12_20m_camera_offset_delta_x",
                        "diag_preclip_abs_mean_12_20m_lane_source_x",
                        "diag_preclip_abs_mean_12_20m_distance_scale_delta_x",
                        "diag_preclip_abs_mean_12_20m_camera_offset_delta_x",
                        "diag_heading_zero_gate_active",
                        "diag_small_heading_gate_active",
                        "diag_multi_lookahead_active",
                        "diag_smoothing_jump_reject",
                        "diag_ref_x_rate_limit_active",
                        "diag_raw_ref_x",
                        "diag_smoothed_ref_x",
                        "diag_ref_x_suppression_abs",
                        "diag_raw_ref_heading",
                        "diag_smoothed_ref_heading",
                        "diag_heading_suppression_abs",
                        "diag_smoothing_alpha",
                        "diag_smoothing_alpha_x",
                        "diag_multi_lookahead_heading_base",
                        "diag_multi_lookahead_heading_far",
                        "diag_multi_lookahead_heading_blended",
                        "diag_multi_lookahead_blend_alpha",
                        "diag_dynamic_effective_horizon_m",
                        "diag_dynamic_effective_horizon_base_m",
                        "diag_dynamic_effective_horizon_min_m",
                        "diag_dynamic_effective_horizon_max_m",
                        "diag_dynamic_effective_horizon_speed_scale",
                        "diag_dynamic_effective_horizon_curvature_scale",
                        "diag_dynamic_effective_horizon_confidence_scale",
                        "diag_dynamic_effective_horizon_final_scale",
                        "diag_dynamic_effective_horizon_speed_mps",
                        "diag_dynamic_effective_horizon_curvature_abs",
                        "diag_dynamic_effective_horizon_confidence_used",
                        "diag_dynamic_effective_horizon_limiter_code",
                        "diag_dynamic_effective_horizon_applied",
                        "diag_preclip_abs_mean_0_8m",
                        "diag_preclip_abs_mean_8_12m",
                        "diag_preclip_abs_mean_12_20m",
                        "diag_postclip_x0",
                        "diag_postclip_x1",
                        "diag_postclip_x2",
                        "diag_postclip_abs_mean_0_8m",
                        "diag_postclip_abs_mean_8_12m",
                        "diag_postclip_abs_mean_12_20m",
                        "diag_postclip_near_clip_frac_12_20m",
                        "diag_first_segment_y0_gt_y1_pre",
                        "diag_first_segment_y0_gt_y1_post",
                        "diag_inversion_introduced_after_conversion",
                        "diag_far_band_contribution_limited_active",
                        "diag_far_band_contribution_limit_start_m",
                        "diag_far_band_contribution_limit_gain",
                        "diag_far_band_contribution_scale_mean_12_20m",
                        "diag_far_band_contribution_limited_frac_12_20m",
                        "diag_speed_horizon_guardrail_active",
                        "diag_speed_horizon_guardrail_margin_m",
                        "diag_speed_horizon_guardrail_horizon_m",
                        "diag_speed_horizon_guardrail_time_headway_s",
                        "diag_speed_horizon_guardrail_margin_buffer_m",
                        "diag_speed_horizon_guardrail_allowed_speed_mps",
                        "diag_speed_horizon_guardrail_target_speed_before_mps",
                        "diag_speed_horizon_guardrail_target_speed_after_mps",
                    ]
                    for diag_key in traj_diag_fields:
                        ds = f"trajectory/{diag_key}"
                        if ds in f and trajectory_idx < len(f[ds]):
                            frame_data['trajectory'][diag_key] = float(f[ds][trajectory_idx])
            
            # Control data - find closest by timestamp
            if 'control/timestamps' in f and len(f['control/timestamps']) > 0:
                control_timestamps = np.array(f['control/timestamps'])
                control_idx, control_dt_s = find_nearest_with_diff(
                    control_timestamps, camera_timestamp, max_diff=max_pair_diff_s["control"]
                )
                
                if control_idx is not None and control_idx < len(f['control/steering']):
                    frame_data['control'] = {
                        'timestamp': float(control_timestamps[control_idx]),
                        'steering': float(f['control/steering'][control_idx]),
                        'throttle': float(f['control/throttle'][control_idx]),
                        'brake': float(f['control/brake'][control_idx])
                    }
                    
                    # Add optional fields if they exist
                    if 'control/steering_before_limits' in f and control_idx < len(f['control/steering_before_limits']):
                        frame_data['control']['steering_before_limits'] = float(f['control/steering_before_limits'][control_idx])
                    if 'control/throttle_before_limits' in f and control_idx < len(f['control/throttle_before_limits']):
                        frame_data['control']['throttle_before_limits'] = float(f['control/throttle_before_limits'][control_idx])
                    if 'control/brake_before_limits' in f and control_idx < len(f['control/brake_before_limits']):
                        frame_data['control']['brake_before_limits'] = float(f['control/brake_before_limits'][control_idx])
                    if 'control/pid_integral' in f and control_idx < len(f['control/pid_integral']):
                        frame_data['control']['pid_integral'] = float(f['control/pid_integral'][control_idx])
                    if 'control/pid_derivative' in f and control_idx < len(f['control/pid_derivative']):
                        frame_data['control']['pid_derivative'] = float(f['control/pid_derivative'][control_idx])
                    if 'control/pid_error' in f and control_idx < len(f['control/pid_error']):
                        frame_data['control']['pid_error'] = float(f['control/pid_error'][control_idx])
                    if 'control/lateral_error' in f and control_idx < len(f['control/lateral_error']):
                        # Raw ref_x (lookahead). The scored frame follows below so cards can show both.
                        frame_data['control']['lateral_error'] = float(f['control/lateral_error'][control_idx])
                        try:
                            _sf = _scoring_frames_open(f, filepath)
                            _ser = _sf.get("lateral_error")
                            if _ser is not None and control_idx < len(_ser) and np.isfinite(_ser[control_idx]):
                                frame_data['control']['lateral_error_scored'] = float(_ser[control_idx])
                                frame_data['control']['lateral_error_frame'] = _sf.get("lateral_error_frame")
                            _ac = _sf.get("lateral_error_at_car")
                            if _ac is not None and control_idx < len(_ac) and np.isfinite(_ac[control_idx]):
                                frame_data['control']['lateral_error_at_car_road_frame'] = float(_ac[control_idx])
                        except Exception:
                            pass
                    if 'control/heading_error' in f and control_idx < len(f['control/heading_error']):
                        heading_err_rad = float(f['control/heading_error'][control_idx])
                        frame_data['control']['heading_error'] = heading_err_rad
                    if 'control/total_error' in f and control_idx < len(f['control/total_error']):
                        frame_data['control']['total_error'] = float(f['control/total_error'][control_idx])
                    if 'control/total_error_scaled' in f and control_idx < len(f['control/total_error_scaled']):
                        frame_data['control']['total_error_scaled'] = float(f['control/total_error_scaled'][control_idx])
                    if 'control/feedforward_steering' in f and control_idx < len(f['control/feedforward_steering']):
                        frame_data['control']['feedforward_steering'] = float(f['control/feedforward_steering'][control_idx])
                    if 'control/feedback_steering' in f and control_idx < len(f['control/feedback_steering']):
                        frame_data['control']['feedback_steering'] = float(f['control/feedback_steering'][control_idx])
                    if 'control/straight_sign_flip_override_active' in f and control_idx < len(
                        f['control/straight_sign_flip_override_active']
                    ):
                        frame_data['control']['straight_sign_flip_override_active'] = (
                            int(f['control/straight_sign_flip_override_active'][control_idx]) == 1
                        )
                    if 'control/target_speed_raw' in f and control_idx < len(f['control/target_speed_raw']):
                        frame_data['control']['target_speed_raw'] = float(f['control/target_speed_raw'][control_idx])
                    if 'control/target_speed_post_limits' in f and control_idx < len(f['control/target_speed_post_limits']):
                        frame_data['control']['target_speed_post_limits'] = float(f['control/target_speed_post_limits'][control_idx])
                    if 'control/target_speed_planned' in f and control_idx < len(f['control/target_speed_planned']):
                        frame_data['control']['target_speed_planned'] = float(f['control/target_speed_planned'][control_idx])
                    if 'control/target_speed_final' in f and control_idx < len(f['control/target_speed_final']):
                        frame_data['control']['target_speed_final'] = float(f['control/target_speed_final'][control_idx])
                    if 'control/governor_target_speed_mps' in f and control_idx < len(f['control/governor_target_speed_mps']):
                        frame_data['control']['governor_target_speed_mps'] = float(f['control/governor_target_speed_mps'][control_idx])
                    if 'control/acc_target_speed_mps' in f and control_idx < len(f['control/acc_target_speed_mps']):
                        frame_data['control']['acc_target_speed_mps'] = float(f['control/acc_target_speed_mps'][control_idx])
                    if 'control/planner_target_speed_applied_mps' in f and control_idx < len(f['control/planner_target_speed_applied_mps']):
                        frame_data['control']['planner_target_speed_applied_mps'] = float(f['control/planner_target_speed_applied_mps'][control_idx])
                    if 'control/final_longitudinal_target_mps' in f and control_idx < len(f['control/final_longitudinal_target_mps']):
                        frame_data['control']['final_longitudinal_target_mps'] = float(f['control/final_longitudinal_target_mps'][control_idx])
                    if 'control/final_longitudinal_owner_code' in f and control_idx < len(f['control/final_longitudinal_owner_code']):
                        raw_owner = f['control/final_longitudinal_owner_code'][control_idx]
                        frame_data['control']['final_longitudinal_owner_code'] = (
                            raw_owner.decode('utf-8', 'ignore')
                            if isinstance(raw_owner, (bytes, bytearray))
                            else str(raw_owner)
                        )
                    if 'control/reference_velocity_source_code' in f and control_idx < len(f['control/reference_velocity_source_code']):
                        raw_source = f['control/reference_velocity_source_code'][control_idx]
                        frame_data['control']['reference_velocity_source_code'] = (
                            raw_source.decode('utf-8', 'ignore')
                            if isinstance(raw_source, (bytes, bytearray))
                            else str(raw_source)
                        )
                    if 'control/reference_velocity_effective' in f and control_idx < len(f['control/reference_velocity_effective']):
                        frame_data['control']['reference_velocity_effective'] = float(
                            f['control/reference_velocity_effective'][control_idx]
                        )
                    if 'control/post_jump_cooldown_active' in f and control_idx < len(f['control/post_jump_cooldown_active']):
                        frame_data['control']['post_jump_cooldown_active'] = int(
                            f['control/post_jump_cooldown_active'][control_idx]
                        ) == 1
                    if 'control/post_jump_cooldown_frames_remaining' in f and control_idx < len(f['control/post_jump_cooldown_frames_remaining']):
                        frame_data['control']['post_jump_cooldown_frames_remaining'] = int(
                            f['control/post_jump_cooldown_frames_remaining'][control_idx]
                        )
                    if 'control/post_jump_reason_code' in f and control_idx < len(f['control/post_jump_reason_code']):
                        raw_reason = f['control/post_jump_reason_code'][control_idx]
                        frame_data['control']['post_jump_reason_code'] = (
                            raw_reason.decode('utf-8', 'ignore')
                            if isinstance(raw_reason, (bytes, bytearray))
                            else str(raw_reason)
                        )
                    if 'control/teleport_detected' in f and control_idx < len(f['control/teleport_detected']):
                        frame_data['control']['teleport_detected'] = int(
                            f['control/teleport_detected'][control_idx]
                        ) == 1
                    if 'control/teleport_jump_m' in f and control_idx < len(f['control/teleport_jump_m']):
                        frame_data['control']['teleport_jump_m'] = float(f['control/teleport_jump_m'][control_idx])
                    if 'control/teleport_expected_motion_m' in f and control_idx < len(f['control/teleport_expected_motion_m']):
                        frame_data['control']['teleport_expected_motion_m'] = float(
                            f['control/teleport_expected_motion_m'][control_idx]
                        )
                    if 'control/teleport_motion_ratio' in f and control_idx < len(f['control/teleport_motion_ratio']):
                        frame_data['control']['teleport_motion_ratio'] = float(
                            f['control/teleport_motion_ratio'][control_idx]
                        )
                    if 'control/teleport_guard_suppressed' in f and control_idx < len(f['control/teleport_guard_suppressed']):
                        frame_data['control']['teleport_guard_suppressed'] = int(
                            f['control/teleport_guard_suppressed'][control_idx]
                        ) == 1
                    if 'control/teleport_continuity_suspect' in f and control_idx < len(f['control/teleport_continuity_suspect']):
                        frame_data['control']['teleport_continuity_suspect'] = int(
                            f['control/teleport_continuity_suspect'][control_idx]
                        ) == 1
                    if 'control/teleport_guard_reason_code' in f and control_idx < len(f['control/teleport_guard_reason_code']):
                        raw_reason = f['control/teleport_guard_reason_code'][control_idx]
                        frame_data['control']['teleport_guard_reason_code'] = (
                            raw_reason.decode('utf-8', 'ignore')
                            if isinstance(raw_reason, (bytes, bytearray))
                            else str(raw_reason)
                        )
                    if 'control/teleport_dynamic_threshold_m' in f and control_idx < len(f['control/teleport_dynamic_threshold_m']):
                        frame_data['control']['teleport_dynamic_threshold_m'] = float(
                            f['control/teleport_dynamic_threshold_m'][control_idx]
                        )
                    if 'control/teleport_hard_override_threshold_m' in f and control_idx < len(f['control/teleport_hard_override_threshold_m']):
                        frame_data['control']['teleport_hard_override_threshold_m'] = float(
                            f['control/teleport_hard_override_threshold_m'][control_idx]
                        )
                    if 'control/teleport_effective_dt_s' in f and control_idx < len(f['control/teleport_effective_dt_s']):
                        frame_data['control']['teleport_effective_dt_s'] = float(
                            f['control/teleport_effective_dt_s'][control_idx]
                        )
                    if 'control/teleport_unity_dt_s' in f and control_idx < len(f['control/teleport_unity_dt_s']):
                        frame_data['control']['teleport_unity_dt_s'] = float(
                            f['control/teleport_unity_dt_s'][control_idx]
                        )
                    if 'control/target_speed_slew_active' in f and control_idx < len(f['control/target_speed_slew_active']):
                        frame_data['control']['target_speed_slew_active'] = int(f['control/target_speed_slew_active'][control_idx]) == 1
                    if 'control/target_speed_ramp_active' in f and control_idx < len(f['control/target_speed_ramp_active']):
                        frame_data['control']['target_speed_ramp_active'] = int(f['control/target_speed_ramp_active'][control_idx]) == 1
                    if 'control/speed_governor_comfort_speed' in f and control_idx < len(f['control/speed_governor_comfort_speed']):
                        frame_data['control']['speed_governor_comfort_speed'] = float(f['control/speed_governor_comfort_speed'][control_idx])
                    if 'control/speed_governor_preview_speed' in f and control_idx < len(f['control/speed_governor_preview_speed']):
                        frame_data['control']['speed_governor_preview_speed'] = float(f['control/speed_governor_preview_speed'][control_idx])
                    if 'control/speed_governor_horizon_speed' in f and control_idx < len(f['control/speed_governor_horizon_speed']):
                        frame_data['control']['speed_governor_horizon_speed'] = float(f['control/speed_governor_horizon_speed'][control_idx])
                    for pp_key in ['pp_alpha', 'pp_lookahead_distance', 'pp_geometric_steering',
                                   'pp_feedback_steering', 'pp_ref_jump_clamped',
                                   'pp_stale_hold_active', 'pp_steering_jerk_limited',
                                   'pp_effective_steering_rate', 'pp_pipeline_bypass_active']:
                        ds_name = f'control/{pp_key}'
                        if ds_name in f and control_idx < len(f[ds_name]):
                            frame_data['control'][pp_key] = float(f[ds_name][control_idx])
                    # Regime selector + MPC telemetry
                    if 'control/regime' in f and control_idx < len(f['control/regime']):
                        regime_val = int(f['control/regime'][control_idx])
                        frame_data['control']['regime'] = regime_val
                        _MODE_NAMES = {-1: 'stanley', 0: 'pure_pursuit', 1: 'linear_mpc', 2: 'nonlinear_mpc'}
                        frame_data['control']['control_mode'] = _MODE_NAMES.get(regime_val, f'regime_{regime_val}')
                    else:
                        frame_data['control']['control_mode'] = 'pure_pursuit'
                    if 'control/regime_blend_weight' in f and control_idx < len(f['control/regime_blend_weight']):
                        frame_data['control']['regime_blend_weight'] = float(f['control/regime_blend_weight'][control_idx])
                    for mpc_key in ['mpc_feasible', 'mpc_fallback_active', 'mpc_kappa_preview_used']:
                        ds_name = f'control/{mpc_key}'
                        if ds_name in f and control_idx < len(f[ds_name]):
                            frame_data['control'][mpc_key] = int(f[ds_name][control_idx]) == 1
                    for mpc_key in ['mpc_solve_time_ms', 'mpc_e_lat', 'mpc_e_heading',
                                    'mpc_kappa_ref', 'mpc_consecutive_failures',
                                    'mpc_gt_cross_track_m', 'mpc_gt_cross_track_at_car_m',
                                    'mpc_gt_cross_track_lookahead_m', 'mpc_gt_heading_error_rad',
                                    'mpc_using_ground_truth', 'mpc_kappa_preview_range']:
                        ds_name = f'control/{mpc_key}'
                        if ds_name in f and control_idx < len(f[ds_name]):
                            frame_data['control'][mpc_key] = float(f[ds_name][control_idx])
                    if 'control/mpc_gt_cross_track_source_code' in f and control_idx < len(
                        f['control/mpc_gt_cross_track_source_code']
                    ):
                        value = f['control/mpc_gt_cross_track_source_code'][control_idx]
                        frame_data['control']['mpc_gt_cross_track_source_code'] = (
                            value.decode('utf-8', errors='ignore')
                            if isinstance(value, (bytes, np.bytes_))
                            else str(value)
                        )
                    if 'control/launch_throttle_cap' in f and control_idx < len(f['control/launch_throttle_cap']):
                        frame_data['control']['launch_throttle_cap'] = float(f['control/launch_throttle_cap'][control_idx])
                    if 'control/launch_throttle_cap_active' in f and control_idx < len(f['control/launch_throttle_cap_active']):
                        frame_data['control']['launch_throttle_cap_active'] = int(f['control/launch_throttle_cap_active'][control_idx]) == 1
                    if 'control/longitudinal_accel_capped' in f and control_idx < len(f['control/longitudinal_accel_capped']):
                        frame_data['control']['longitudinal_accel_capped'] = int(f['control/longitudinal_accel_capped'][control_idx]) == 1
                    if 'control/longitudinal_jerk_capped' in f and control_idx < len(f['control/longitudinal_jerk_capped']):
                        frame_data['control']['longitudinal_jerk_capped'] = int(f['control/longitudinal_jerk_capped'][control_idx]) == 1
                    if 'control/is_straight' in f and control_idx < len(f['control/is_straight']):
                        frame_data['control']['is_straight'] = int(f['control/is_straight'][control_idx]) == 1
                    if 'control/is_control_straight_proxy' in f and control_idx < len(
                        f['control/is_control_straight_proxy']
                    ):
                        frame_data['control']['is_control_straight_proxy'] = int(
                            f['control/is_control_straight_proxy'][control_idx]
                        ) == 1
                    elif 'control/is_straight' in f and control_idx < len(f['control/is_straight']):
                        # Backward compatibility for older recordings.
                        frame_data['control']['is_control_straight_proxy'] = int(
                            f['control/is_straight'][control_idx]
                        ) == 1
                    if 'control/curve_upcoming' in f and control_idx < len(
                        f['control/curve_upcoming']
                    ):
                        frame_data['control']['curve_upcoming'] = int(
                            f['control/curve_upcoming'][control_idx]
                        ) == 1
                    if 'control/curve_at_car' in f and control_idx < len(
                        f['control/curve_at_car']
                    ):
                        frame_data['control']['curve_at_car'] = int(
                            f['control/curve_at_car'][control_idx]
                        ) == 1
                    if 'control/curve_at_car_distance_remaining_m' in f and control_idx < len(
                        f['control/curve_at_car_distance_remaining_m']
                    ):
                        frame_data['control']['curve_at_car_distance_remaining_m'] = float(
                            f['control/curve_at_car_distance_remaining_m'][control_idx]
                        )
                    if 'control/curve_scheduler_mode' in f and control_idx < len(
                        f['control/curve_scheduler_mode']
                    ):
                        mode_val = f['control/curve_scheduler_mode'][control_idx]
                        if isinstance(mode_val, bytes):
                            mode_val = mode_val.decode('utf-8', 'ignore')
                        frame_data['control']['curve_scheduler_mode'] = (
                            str(mode_val) if mode_val is not None else ''
                        )
                    if 'control/curve_phase_state' in f and control_idx < len(
                        f['control/curve_phase_state']
                    ):
                        state_val = f['control/curve_phase_state'][control_idx]
                        if isinstance(state_val, bytes):
                            state_val = state_val.decode('utf-8', 'ignore')
                        frame_data['control']['curve_phase_state'] = (
                            str(state_val) if state_val is not None else ''
                        )
                    if 'control/curve_intent_state' in f and control_idx < len(
                        f['control/curve_intent_state']
                    ):
                        intent_state_val = f['control/curve_intent_state'][control_idx]
                        if isinstance(intent_state_val, bytes):
                            intent_state_val = intent_state_val.decode('utf-8', 'ignore')
                        frame_data['control']['curve_intent_state'] = (
                            str(intent_state_val) if intent_state_val is not None else ''
                        )
                    if 'control/curve_local_state' in f and control_idx < len(
                        f['control/curve_local_state']
                    ):
                        local_state_val = f['control/curve_local_state'][control_idx]
                        if isinstance(local_state_val, bytes):
                            local_state_val = local_state_val.decode('utf-8', 'ignore')
                        frame_data['control']['curve_local_state'] = (
                            str(local_state_val) if local_state_val is not None else ''
                        )
                    if 'control/curve_phase_source' in f and control_idx < len(
                        f['control/curve_phase_source']
                    ):
                        curve_phase_source_val = f['control/curve_phase_source'][control_idx]
                        if isinstance(curve_phase_source_val, bytes):
                            curve_phase_source_val = curve_phase_source_val.decode('utf-8', 'ignore')
                        frame_data['control']['curve_phase_source'] = (
                            str(curve_phase_source_val) if curve_phase_source_val is not None else ''
                        )
                    if 'control/curve_local_phase_source' in f and control_idx < len(
                        f['control/curve_local_phase_source']
                    ):
                        curve_local_source_val = f['control/curve_local_phase_source'][control_idx]
                        if isinstance(curve_local_source_val, bytes):
                            curve_local_source_val = curve_local_source_val.decode('utf-8', 'ignore')
                        frame_data['control']['curve_local_phase_source'] = (
                            str(curve_local_source_val) if curve_local_source_val is not None else ''
                        )
                    if 'control/curve_local_entry_driver' in f and control_idx < len(
                        f['control/curve_local_entry_driver']
                    ):
                        curve_local_entry_driver_val = f['control/curve_local_entry_driver'][control_idx]
                        if isinstance(curve_local_entry_driver_val, bytes):
                            curve_local_entry_driver_val = curve_local_entry_driver_val.decode('utf-8', 'ignore')
                        frame_data['control']['curve_local_entry_driver'] = (
                            str(curve_local_entry_driver_val)
                            if curve_local_entry_driver_val is not None
                            else ''
                        )
                    if 'control/curve_local_commit_driver' in f and control_idx < len(
                        f['control/curve_local_commit_driver']
                    ):
                        curve_local_commit_driver_val = f['control/curve_local_commit_driver'][control_idx]
                        if isinstance(curve_local_commit_driver_val, bytes):
                            curve_local_commit_driver_val = curve_local_commit_driver_val.decode('utf-8', 'ignore')
                        frame_data['control']['curve_local_commit_driver'] = (
                            str(curve_local_commit_driver_val)
                            if curve_local_commit_driver_val is not None
                            else ''
                        )
                    if 'control/reference_lookahead_owner_mode' in f and control_idx < len(
                        f['control/reference_lookahead_owner_mode']
                    ):
                        owner_mode_val = f['control/reference_lookahead_owner_mode'][control_idx]
                        if isinstance(owner_mode_val, bytes):
                            owner_mode_val = owner_mode_val.decode('utf-8', 'ignore')
                        frame_data['control']['reference_lookahead_owner_mode'] = (
                            str(owner_mode_val) if owner_mode_val is not None else ''
                        )
                    if 'control/reference_lookahead_entry_weight_source' in f and control_idx < len(
                        f['control/reference_lookahead_entry_weight_source']
                    ):
                        entry_source_val = f['control/reference_lookahead_entry_weight_source'][control_idx]
                        if isinstance(entry_source_val, bytes):
                            entry_source_val = entry_source_val.decode('utf-8', 'ignore')
                        frame_data['control']['reference_lookahead_entry_weight_source'] = (
                            str(entry_source_val) if entry_source_val is not None else ''
                        )
                    for key in (
                        'curve_phase',
                        'curve_phase_raw',
                        'curve_phase_term_preview',
                        'curve_phase_term_path',
                        'curve_phase_term_rise',
                        'curve_phase_term_time',
                        'curve_phase_curvature_rise_abs',
                        'curve_preview_far_phase',
                        'curve_local_phase',
                        'curve_local_phase_raw',
                        'curve_local_entry_severity',
                        'curve_local_entry_on_effective',
                        'curve_local_phase_distance_start_effective_m',
                        'curve_local_phase_time_start_effective_s',
                        'curve_local_arm_phase_raw',
                        'curve_local_sustain_phase_raw',
                        'curve_local_distance_horizon_m',
                        'curve_local_time_horizon_s',
                        'curve_intent',
                        'curve_intent_raw',
                        'curve_intent_term_preview',
                        'curve_intent_term_path',
                        'curve_intent_term_rise',
                        'curve_intent_confidence',
                        'curve_intent_speed_guardrail_cap_mps',
                        'curve_intent_speed_guardrail_confidence',
                        'reference_lookahead_target',
                        'reference_lookahead_target_pre_entry_guard',
                        'reference_lookahead_after_slew',
                        'reference_lookahead_active',
                        'reference_lookahead_owner_nominal_target',
                        'reference_lookahead_owner_commit_band_target',
                        'reference_lookahead_owner_entry_progress',
                        'reference_lookahead_owner_commit_distance_progress',
                        'reference_lookahead_owner_commit_phase_progress',
                        'reference_lookahead_owner_commit_progress',
                        'reference_lookahead_owner_commit_distance_start_effective_m',
                        'reference_lookahead_owner_commit_band_clamp_delta_m',
                        'reference_lookahead_local_gate_weight',
                        'reference_lookahead_entry_shorten_guard_delta_m',
                        'local_curve_reference_blend_weight',
                        'local_curve_reference_progress_weight',
                        'local_curve_reference_arc_curvature_abs',
                        'local_curve_reference_target_x',
                        'local_curve_reference_target_y',
                        'local_curve_reference_target_heading',
                        'local_curve_reference_target_distance_m',
                        'local_curve_reference_vs_planner_delta_m',
                        'local_curve_reference_curve_direction_sign',
                        'local_curve_reference_curve_progress_ratio',
                        'local_curve_reference_distance_to_curve_start_m',
                        'curve_anticipation_score',
                        'curve_anticipation_score_raw',
                        'curve_anticipation_term_curvature',
                        'curve_anticipation_term_heading',
                        'curve_anticipation_term_far_rise',
                        'distance_to_next_curve_start_m',
                        'time_to_next_curve_start_s',
                        'pp_curve_local_floor_m',
                        'pp_curve_local_lookahead_pre_floor',
                        'pp_curve_local_lookahead_post_floor',
                        'pp_curve_local_shorten_delta_m',
                    ):
                        ds_name = f'control/{key}'
                        if ds_name in f and control_idx < len(f[ds_name]):
                            frame_data['control'][key] = float(f[ds_name][control_idx])
                    for key in (
                        'curve_phase_rearm_event',
                        'curve_preview_far_upcoming',
                        'curve_local_arm_ready',
                        'curve_local_time_ready',
                        'curve_local_in_curve_now',
                        'curve_local_commit_ready',
                        'curve_local_path_sustain_active',
                        'curve_local_distance_ready',
                        'curve_local_reentry_ready',
                        'curve_local_rearm_cooldown_active',
                        'curve_local_force_straight_active',
                        'curve_anticipation_active',
                        'curve_intent_watchdog_triggered',
                        'curve_intent_speed_guardrail_active',
                        'reference_lookahead_fallback_active',
                        'reference_lookahead_owner_commit_band_clamp_active',
                        'reference_lookahead_entry_shorten_guard_active',
                        'local_curve_reference_active',
                        'local_curve_reference_shadow_only',
                        'local_curve_reference_valid',
                        'local_curve_reference_fallback_active',
                        'pp_curve_local_floor_active',
                        'pp_curve_local_shorten_slew_active',
                    ):
                        ds_name = f'control/{key}'
                        if ds_name in f and control_idx < len(f[ds_name]):
                            frame_data['control'][key] = int(f[ds_name][control_idx]) == 1
                    for key in (
                        'curve_phase_entry_frames',
                        'curve_phase_rearm_hold_frames',
                        'curve_local_commit_streak_frames',
                    ):
                        ds_name = f'control/{key}'
                        if ds_name in f and control_idx < len(f[ds_name]):
                            frame_data['control'][key] = int(f[ds_name][control_idx])
                    if 'control/curve_anticipation_source' in f and control_idx < len(
                        f['control/curve_anticipation_source']
                    ):
                        source_val = f['control/curve_anticipation_source'][control_idx]
                        if isinstance(source_val, bytes):
                            source_val = source_val.decode('utf-8', 'ignore')
                        frame_data['control']['curve_anticipation_source'] = (
                            str(source_val) if source_val is not None else ''
                        )
                    if 'control/local_curve_reference_mode' in f and control_idx < len(
                        f['control/local_curve_reference_mode']
                    ):
                        source_val = f['control/local_curve_reference_mode'][control_idx]
                        if isinstance(source_val, bytes):
                            source_val = source_val.decode('utf-8', 'ignore')
                        frame_data['control']['local_curve_reference_mode'] = (
                            str(source_val) if source_val is not None else ''
                        )
                    if 'control/local_curve_reference_source' in f and control_idx < len(
                        f['control/local_curve_reference_source']
                    ):
                        source_val = f['control/local_curve_reference_source'][control_idx]
                        if isinstance(source_val, bytes):
                            source_val = source_val.decode('utf-8', 'ignore')
                        frame_data['control']['local_curve_reference_source'] = (
                            str(source_val) if source_val is not None else ''
                        )
                    if 'control/local_curve_reference_fallback_reason' in f and control_idx < len(
                        f['control/local_curve_reference_fallback_reason']
                    ):
                        source_val = f['control/local_curve_reference_fallback_reason'][control_idx]
                        if isinstance(source_val, bytes):
                            source_val = source_val.decode('utf-8', 'ignore')
                        frame_data['control']['local_curve_reference_fallback_reason'] = (
                            str(source_val) if source_val is not None else ''
                        )
                    if 'control/is_road_straight' in f and control_idx < len(f['control/is_road_straight']):
                        frame_data['control']['is_road_straight'] = int(
                            f['control/is_road_straight'][control_idx]
                        ) == 1
                    if 'control/road_curvature_valid' in f and control_idx < len(
                        f['control/road_curvature_valid']
                    ):
                        frame_data['control']['road_curvature_valid'] = int(
                            f['control/road_curvature_valid'][control_idx]
                        ) == 1
                    if 'control/road_curvature_abs' in f and control_idx < len(
                        f['control/road_curvature_abs']
                    ):
                        frame_data['control']['road_curvature_abs'] = float(
                            f['control/road_curvature_abs'][control_idx]
                        )
                    if 'control/road_curvature_source' in f and control_idx < len(
                        f['control/road_curvature_source']
                    ):
                        source_val = f['control/road_curvature_source'][control_idx]
                        if isinstance(source_val, bytes):
                            source_val = source_val.decode('utf-8', 'ignore')
                        frame_data['control']['road_curvature_source'] = (
                            str(source_val) if source_val is not None else ''
                        )
                    if 'control/straight_oscillation_rate' in f and control_idx < len(f['control/straight_oscillation_rate']):
                        frame_data['control']['straight_oscillation_rate'] = float(f['control/straight_oscillation_rate'][control_idx])
                    if 'control/tuned_deadband' in f and control_idx < len(f['control/tuned_deadband']):
                        frame_data['control']['tuned_deadband'] = float(f['control/tuned_deadband'][control_idx])
                    if 'control/tuned_error_smoothing_alpha' in f and control_idx < len(f['control/tuned_error_smoothing_alpha']):
                        frame_data['control']['tuned_error_smoothing_alpha'] = float(f['control/tuned_error_smoothing_alpha'][control_idx])
                    if 'control/steering_pre_rate_limit' in f and control_idx < len(f['control/steering_pre_rate_limit']):
                        frame_data['control']['steering_pre_rate_limit'] = float(f['control/steering_pre_rate_limit'][control_idx])
                    if 'control/steering_post_rate_limit' in f and control_idx < len(f['control/steering_post_rate_limit']):
                        frame_data['control']['steering_post_rate_limit'] = float(f['control/steering_post_rate_limit'][control_idx])
                    if 'control/steering_post_jerk_limit' in f and control_idx < len(f['control/steering_post_jerk_limit']):
                        frame_data['control']['steering_post_jerk_limit'] = float(f['control/steering_post_jerk_limit'][control_idx])
                    # Lateral-error recovery term (project_recovery_mode_post_limiter.md)
                    if 'control/lateral_error_recovery_term_applied_rad' in f and control_idx < len(f['control/lateral_error_recovery_term_applied_rad']):
                        frame_data['control']['lateral_error_recovery_term_applied_rad'] = float(f['control/lateral_error_recovery_term_applied_rad'][control_idx])
                    if 'control/lateral_error_recovery_smoothstep_weight' in f and control_idx < len(f['control/lateral_error_recovery_smoothstep_weight']):
                        frame_data['control']['lateral_error_recovery_smoothstep_weight'] = float(f['control/lateral_error_recovery_smoothstep_weight'][control_idx])
                    if 'control/lateral_error_recovery_e_lat_source' in f and control_idx < len(f['control/lateral_error_recovery_e_lat_source']):
                        _src_raw = f['control/lateral_error_recovery_e_lat_source'][control_idx]
                        frame_data['control']['lateral_error_recovery_e_lat_source'] = (
                            bytes(_src_raw).rstrip(b'\x00').rstrip().decode('ascii', errors='ignore')
                        )
                    if 'control/lateral_error_recovery_shadow_mode' in f and control_idx < len(f['control/lateral_error_recovery_shadow_mode']):
                        frame_data['control']['lateral_error_recovery_shadow_mode'] = int(f['control/lateral_error_recovery_shadow_mode'][control_idx])
                    if 'control/steering_post_sign_flip' in f and control_idx < len(f['control/steering_post_sign_flip']):
                        frame_data['control']['steering_post_sign_flip'] = float(f['control/steering_post_sign_flip'][control_idx])
                    if 'control/steering_post_hard_clip' in f and control_idx < len(f['control/steering_post_hard_clip']):
                        frame_data['control']['steering_post_hard_clip'] = float(f['control/steering_post_hard_clip'][control_idx])
                    if 'control/steering_post_smoothing' in f and control_idx < len(f['control/steering_post_smoothing']):
                        frame_data['control']['steering_post_smoothing'] = float(f['control/steering_post_smoothing'][control_idx])
                    if 'control/steering_rate_limited_active' in f and control_idx < len(f['control/steering_rate_limited_active']):
                        frame_data['control']['steering_rate_limited_active'] = int(f['control/steering_rate_limited_active'][control_idx]) == 1
                    if 'control/steering_jerk_limited_active' in f and control_idx < len(f['control/steering_jerk_limited_active']):
                        frame_data['control']['steering_jerk_limited_active'] = int(f['control/steering_jerk_limited_active'][control_idx]) == 1
                    if 'control/steering_hard_clip_active' in f and control_idx < len(f['control/steering_hard_clip_active']):
                        frame_data['control']['steering_hard_clip_active'] = int(f['control/steering_hard_clip_active'][control_idx]) == 1
                    if 'control/steering_smoothing_active' in f and control_idx < len(f['control/steering_smoothing_active']):
                        frame_data['control']['steering_smoothing_active'] = int(f['control/steering_smoothing_active'][control_idx]) == 1
                    if 'control/steering_rate_limited_delta' in f and control_idx < len(f['control/steering_rate_limited_delta']):
                        frame_data['control']['steering_rate_limited_delta'] = float(f['control/steering_rate_limited_delta'][control_idx])
                    if 'control/steering_jerk_limited_delta' in f and control_idx < len(f['control/steering_jerk_limited_delta']):
                        frame_data['control']['steering_jerk_limited_delta'] = float(f['control/steering_jerk_limited_delta'][control_idx])
                    if 'control/steering_hard_clip_delta' in f and control_idx < len(f['control/steering_hard_clip_delta']):
                        frame_data['control']['steering_hard_clip_delta'] = float(f['control/steering_hard_clip_delta'][control_idx])
                    if 'control/steering_smoothing_delta' in f and control_idx < len(f['control/steering_smoothing_delta']):
                        frame_data['control']['steering_smoothing_delta'] = float(f['control/steering_smoothing_delta'][control_idx])
                    if 'control/steering_authority_gap' in f and control_idx < len(f['control/steering_authority_gap']):
                        frame_data['control']['steering_authority_gap'] = float(
                            f['control/steering_authority_gap'][control_idx]
                        )
                    if 'control/steering_transfer_ratio' in f and control_idx < len(f['control/steering_transfer_ratio']):
                        frame_data['control']['steering_transfer_ratio'] = float(
                            f['control/steering_transfer_ratio'][control_idx]
                        )
                    if 'control/steering_first_limiter_stage_code' in f and control_idx < len(
                        f['control/steering_first_limiter_stage_code']
                    ):
                        frame_data['control']['steering_first_limiter_stage_code'] = float(
                            f['control/steering_first_limiter_stage_code'][control_idx]
                        )
                    if 'control/steering_rate_limit_base_from_error' in f and control_idx < len(f['control/steering_rate_limit_base_from_error']):
                        frame_data['control']['steering_rate_limit_base_from_error'] = float(f['control/steering_rate_limit_base_from_error'][control_idx])
                    if 'control/steering_rate_limit_curve_scale' in f and control_idx < len(f['control/steering_rate_limit_curve_scale']):
                        frame_data['control']['steering_rate_limit_curve_scale'] = float(f['control/steering_rate_limit_curve_scale'][control_idx])
                    if 'control/steering_rate_limit_curve_metric_abs' in f and control_idx < len(f['control/steering_rate_limit_curve_metric_abs']):
                        frame_data['control']['steering_rate_limit_curve_metric_abs'] = float(f['control/steering_rate_limit_curve_metric_abs'][control_idx])
                    if 'control/steering_rate_limit_curve_metric_source' in f and control_idx < len(f['control/steering_rate_limit_curve_metric_source']):
                        source_val = f['control/steering_rate_limit_curve_metric_source'][control_idx]
                        if isinstance(source_val, bytes):
                            source_val = source_val.decode('utf-8', 'ignore')
                        frame_data['control']['steering_rate_limit_curve_metric_source'] = str(source_val)
                    if 'control/steering_rate_limit_curve_min' in f and control_idx < len(f['control/steering_rate_limit_curve_min']):
                        frame_data['control']['steering_rate_limit_curve_min'] = float(f['control/steering_rate_limit_curve_min'][control_idx])
                    if 'control/steering_rate_limit_curve_max' in f and control_idx < len(f['control/steering_rate_limit_curve_max']):
                        frame_data['control']['steering_rate_limit_curve_max'] = float(f['control/steering_rate_limit_curve_max'][control_idx])
                    if 'control/steering_rate_limit_scale_min' in f and control_idx < len(f['control/steering_rate_limit_scale_min']):
                        frame_data['control']['steering_rate_limit_scale_min'] = float(f['control/steering_rate_limit_scale_min'][control_idx])
                    if 'control/steering_rate_limit_curve_regime_code' in f and control_idx < len(f['control/steering_rate_limit_curve_regime_code']):
                        frame_data['control']['steering_rate_limit_curve_regime_code'] = float(f['control/steering_rate_limit_curve_regime_code'][control_idx])
                    if 'control/steering_rate_limit_after_curve' in f and control_idx < len(f['control/steering_rate_limit_after_curve']):
                        frame_data['control']['steering_rate_limit_after_curve'] = float(f['control/steering_rate_limit_after_curve'][control_idx])
                    if 'control/steering_rate_limit_after_floor' in f and control_idx < len(f['control/steering_rate_limit_after_floor']):
                        frame_data['control']['steering_rate_limit_after_floor'] = float(f['control/steering_rate_limit_after_floor'][control_idx])
                    if 'control/steering_rate_limit_effective' in f and control_idx < len(f['control/steering_rate_limit_effective']):
                        frame_data['control']['steering_rate_limit_effective'] = float(f['control/steering_rate_limit_effective'][control_idx])
                    if 'control/steering_rate_limit_requested_delta' in f and control_idx < len(f['control/steering_rate_limit_requested_delta']):
                        frame_data['control']['steering_rate_limit_requested_delta'] = float(f['control/steering_rate_limit_requested_delta'][control_idx])
                    if 'control/steering_rate_limit_margin' in f and control_idx < len(f['control/steering_rate_limit_margin']):
                        frame_data['control']['steering_rate_limit_margin'] = float(f['control/steering_rate_limit_margin'][control_idx])
                    if 'control/steering_rate_limit_unlock_delta_needed' in f and control_idx < len(f['control/steering_rate_limit_unlock_delta_needed']):
                        frame_data['control']['steering_rate_limit_unlock_delta_needed'] = float(f['control/steering_rate_limit_unlock_delta_needed'][control_idx])
                    if 'control/curve_entry_assist_active' in f and control_idx < len(f['control/curve_entry_assist_active']):
                        frame_data['control']['curve_entry_assist_active'] = int(
                            f['control/curve_entry_assist_active'][control_idx]
                        ) == 1
                    if 'control/curve_entry_assist_triggered' in f and control_idx < len(f['control/curve_entry_assist_triggered']):
                        frame_data['control']['curve_entry_assist_triggered'] = int(
                            f['control/curve_entry_assist_triggered'][control_idx]
                        ) == 1
                    if 'control/curve_entry_assist_rearm_frames_remaining' in f and control_idx < len(
                        f['control/curve_entry_assist_rearm_frames_remaining']
                    ):
                        frame_data['control']['curve_entry_assist_rearm_frames_remaining'] = int(
                            f['control/curve_entry_assist_rearm_frames_remaining'][control_idx]
                        )
                    if 'control/dynamic_curve_authority_active' in f and control_idx < len(
                        f['control/dynamic_curve_authority_active']
                    ):
                        frame_data['control']['dynamic_curve_authority_active'] = int(
                            f['control/dynamic_curve_authority_active'][control_idx]
                        ) == 1
                    if 'control/dynamic_curve_rate_request_delta' in f and control_idx < len(
                        f['control/dynamic_curve_rate_request_delta']
                    ):
                        frame_data['control']['dynamic_curve_rate_request_delta'] = float(
                            f['control/dynamic_curve_rate_request_delta'][control_idx]
                        )
                    if 'control/dynamic_curve_rate_deficit' in f and control_idx < len(
                        f['control/dynamic_curve_rate_deficit']
                    ):
                        frame_data['control']['dynamic_curve_rate_deficit'] = float(
                            f['control/dynamic_curve_rate_deficit'][control_idx]
                        )
                    if 'control/dynamic_curve_rate_boost' in f and control_idx < len(
                        f['control/dynamic_curve_rate_boost']
                    ):
                        frame_data['control']['dynamic_curve_rate_boost'] = float(
                            f['control/dynamic_curve_rate_boost'][control_idx]
                        )
                    if 'control/dynamic_curve_jerk_boost_factor' in f and control_idx < len(
                        f['control/dynamic_curve_jerk_boost_factor']
                    ):
                        frame_data['control']['dynamic_curve_jerk_boost_factor'] = float(
                            f['control/dynamic_curve_jerk_boost_factor'][control_idx]
                        )
                    if 'control/dynamic_curve_lateral_accel_est_g' in f and control_idx < len(
                        f['control/dynamic_curve_lateral_accel_est_g']
                    ):
                        frame_data['control']['dynamic_curve_lateral_accel_est_g'] = float(
                            f['control/dynamic_curve_lateral_accel_est_g'][control_idx]
                        )
                    if 'control/dynamic_curve_lateral_jerk_est_gps' in f and control_idx < len(
                        f['control/dynamic_curve_lateral_jerk_est_gps']
                    ):
                        frame_data['control']['dynamic_curve_lateral_jerk_est_gps'] = float(
                            f['control/dynamic_curve_lateral_jerk_est_gps'][control_idx]
                        )
                    if 'control/dynamic_curve_lateral_jerk_est_smoothed_gps' in f and control_idx < len(
                        f['control/dynamic_curve_lateral_jerk_est_smoothed_gps']
                    ):
                        frame_data['control']['dynamic_curve_lateral_jerk_est_smoothed_gps'] = float(
                            f['control/dynamic_curve_lateral_jerk_est_smoothed_gps'][control_idx]
                        )
                    if 'control/dynamic_curve_speed_scale' in f and control_idx < len(
                        f['control/dynamic_curve_speed_scale']
                    ):
                        frame_data['control']['dynamic_curve_speed_scale'] = float(
                            f['control/dynamic_curve_speed_scale'][control_idx]
                        )
                    if 'control/dynamic_curve_comfort_scale' in f and control_idx < len(
                        f['control/dynamic_curve_comfort_scale']
                    ):
                        frame_data['control']['dynamic_curve_comfort_scale'] = float(
                            f['control/dynamic_curve_comfort_scale'][control_idx]
                        )
                    if 'control/dynamic_curve_comfort_accel_gate' in f and control_idx < len(
                        f['control/dynamic_curve_comfort_accel_gate']
                    ):
                        frame_data['control']['dynamic_curve_comfort_accel_gate'] = float(
                            f['control/dynamic_curve_comfort_accel_gate'][control_idx]
                        )
                    if 'control/dynamic_curve_comfort_jerk_penalty' in f and control_idx < len(
                        f['control/dynamic_curve_comfort_jerk_penalty']
                    ):
                        frame_data['control']['dynamic_curve_comfort_jerk_penalty'] = float(
                            f['control/dynamic_curve_comfort_jerk_penalty'][control_idx]
                        )
                    if 'control/dynamic_curve_rate_boost_cap_effective' in f and control_idx < len(
                        f['control/dynamic_curve_rate_boost_cap_effective']
                    ):
                        frame_data['control']['dynamic_curve_rate_boost_cap_effective'] = float(
                            f['control/dynamic_curve_rate_boost_cap_effective'][control_idx]
                        )
                    if 'control/dynamic_curve_jerk_boost_cap_effective' in f and control_idx < len(
                        f['control/dynamic_curve_jerk_boost_cap_effective']
                    ):
                        frame_data['control']['dynamic_curve_jerk_boost_cap_effective'] = float(
                            f['control/dynamic_curve_jerk_boost_cap_effective'][control_idx]
                        )
                    if 'control/dynamic_curve_hard_clip_boost' in f and control_idx < len(
                        f['control/dynamic_curve_hard_clip_boost']
                    ):
                        frame_data['control']['dynamic_curve_hard_clip_boost'] = float(
                            f['control/dynamic_curve_hard_clip_boost'][control_idx]
                        )
                    if 'control/dynamic_curve_hard_clip_boost_cap_effective' in f and control_idx < len(
                        f['control/dynamic_curve_hard_clip_boost_cap_effective']
                    ):
                        frame_data['control']['dynamic_curve_hard_clip_boost_cap_effective'] = float(
                            f['control/dynamic_curve_hard_clip_boost_cap_effective'][control_idx]
                        )
                    if 'control/dynamic_curve_hard_clip_limit_effective' in f and control_idx < len(
                        f['control/dynamic_curve_hard_clip_limit_effective']
                    ):
                        frame_data['control']['dynamic_curve_hard_clip_limit_effective'] = float(
                            f['control/dynamic_curve_hard_clip_limit_effective'][control_idx]
                        )
                    if 'control/dynamic_curve_entry_governor_active' in f and control_idx < len(
                        f['control/dynamic_curve_entry_governor_active']
                    ):
                        frame_data['control']['dynamic_curve_entry_governor_active'] = int(
                            f['control/dynamic_curve_entry_governor_active'][control_idx]
                        )
                    if 'control/dynamic_curve_entry_governor_scale' in f and control_idx < len(
                        f['control/dynamic_curve_entry_governor_scale']
                    ):
                        frame_data['control']['dynamic_curve_entry_governor_scale'] = float(
                            f['control/dynamic_curve_entry_governor_scale'][control_idx]
                        )
                    if 'control/dynamic_curve_authority_deficit_streak' in f and control_idx < len(
                        f['control/dynamic_curve_authority_deficit_streak']
                    ):
                        frame_data['control']['dynamic_curve_authority_deficit_streak'] = int(
                            f['control/dynamic_curve_authority_deficit_streak'][control_idx]
                        )
                    if 'control/turn_feasibility_active' in f and control_idx < len(
                        f['control/turn_feasibility_active']
                    ):
                        frame_data['control']['turn_feasibility_active'] = int(
                            f['control/turn_feasibility_active'][control_idx]
                        ) == 1
                    if 'control/turn_feasibility_infeasible' in f and control_idx < len(
                        f['control/turn_feasibility_infeasible']
                    ):
                        frame_data['control']['turn_feasibility_infeasible'] = int(
                            f['control/turn_feasibility_infeasible'][control_idx]
                        ) == 1
                    if 'control/turn_feasibility_curvature_abs' in f and control_idx < len(
                        f['control/turn_feasibility_curvature_abs']
                    ):
                        frame_data['control']['turn_feasibility_curvature_abs'] = float(
                            f['control/turn_feasibility_curvature_abs'][control_idx]
                        )
                    if 'control/turn_feasibility_speed_mps' in f and control_idx < len(
                        f['control/turn_feasibility_speed_mps']
                    ):
                        frame_data['control']['turn_feasibility_speed_mps'] = float(
                            f['control/turn_feasibility_speed_mps'][control_idx]
                        )
                    if 'control/turn_feasibility_required_lat_accel_g' in f and control_idx < len(
                        f['control/turn_feasibility_required_lat_accel_g']
                    ):
                        frame_data['control']['turn_feasibility_required_lat_accel_g'] = float(
                            f['control/turn_feasibility_required_lat_accel_g'][control_idx]
                        )
                    if 'control/turn_feasibility_comfort_limit_g' in f and control_idx < len(
                        f['control/turn_feasibility_comfort_limit_g']
                    ):
                        frame_data['control']['turn_feasibility_comfort_limit_g'] = float(
                            f['control/turn_feasibility_comfort_limit_g'][control_idx]
                        )
                    if 'control/turn_feasibility_peak_limit_g' in f and control_idx < len(
                        f['control/turn_feasibility_peak_limit_g']
                    ):
                        frame_data['control']['turn_feasibility_peak_limit_g'] = float(
                            f['control/turn_feasibility_peak_limit_g'][control_idx]
                        )
                    if 'control/turn_feasibility_selected_limit_g' in f and control_idx < len(
                        f['control/turn_feasibility_selected_limit_g']
                    ):
                        frame_data['control']['turn_feasibility_selected_limit_g'] = float(
                            f['control/turn_feasibility_selected_limit_g'][control_idx]
                        )
                    if 'control/turn_feasibility_guardband_g' in f and control_idx < len(
                        f['control/turn_feasibility_guardband_g']
                    ):
                        frame_data['control']['turn_feasibility_guardband_g'] = float(
                            f['control/turn_feasibility_guardband_g'][control_idx]
                        )
                    if 'control/turn_feasibility_margin_g' in f and control_idx < len(
                        f['control/turn_feasibility_margin_g']
                    ):
                        frame_data['control']['turn_feasibility_margin_g'] = float(
                            f['control/turn_feasibility_margin_g'][control_idx]
                        )
                    if 'control/turn_feasibility_speed_limit_mps' in f and control_idx < len(
                        f['control/turn_feasibility_speed_limit_mps']
                    ):
                        frame_data['control']['turn_feasibility_speed_limit_mps'] = float(
                            f['control/turn_feasibility_speed_limit_mps'][control_idx]
                        )
                    if 'control/turn_feasibility_speed_delta_mps' in f and control_idx < len(
                        f['control/turn_feasibility_speed_delta_mps']
                    ):
                        frame_data['control']['turn_feasibility_speed_delta_mps'] = float(
                            f['control/turn_feasibility_speed_delta_mps'][control_idx]
                        )
                    if 'control/turn_feasibility_use_peak_bound' in f and control_idx < len(
                        f['control/turn_feasibility_use_peak_bound']
                    ):
                        frame_data['control']['turn_feasibility_use_peak_bound'] = int(
                            f['control/turn_feasibility_use_peak_bound'][control_idx]
                        ) == 1
                    if 'control/curve_unwind_active' in f and control_idx < len(
                        f['control/curve_unwind_active']
                    ):
                        frame_data['control']['curve_unwind_active'] = int(
                            f['control/curve_unwind_active'][control_idx]
                        ) == 1
                    if 'control/curve_unwind_frames_remaining' in f and control_idx < len(
                        f['control/curve_unwind_frames_remaining']
                    ):
                        frame_data['control']['curve_unwind_frames_remaining'] = int(
                            f['control/curve_unwind_frames_remaining'][control_idx]
                        )
                    if 'control/curve_unwind_progress' in f and control_idx < len(
                        f['control/curve_unwind_progress']
                    ):
                        frame_data['control']['curve_unwind_progress'] = float(
                            f['control/curve_unwind_progress'][control_idx]
                        )
                    if 'control/curve_unwind_rate_scale' in f and control_idx < len(
                        f['control/curve_unwind_rate_scale']
                    ):
                        frame_data['control']['curve_unwind_rate_scale'] = float(
                            f['control/curve_unwind_rate_scale'][control_idx]
                        )
                    if 'control/curve_unwind_jerk_scale' in f and control_idx < len(
                        f['control/curve_unwind_jerk_scale']
                    ):
                        frame_data['control']['curve_unwind_jerk_scale'] = float(
                            f['control/curve_unwind_jerk_scale'][control_idx]
                        )
                    if 'control/curve_unwind_integral_decay_applied' in f and control_idx < len(
                        f['control/curve_unwind_integral_decay_applied']
                    ):
                        frame_data['control']['curve_unwind_integral_decay_applied'] = float(
                            f['control/curve_unwind_integral_decay_applied'][control_idx]
                        )
                    if 'control/curve_entry_schedule_active' in f and control_idx < len(f['control/curve_entry_schedule_active']):
                        frame_data['control']['curve_entry_schedule_active'] = int(
                            f['control/curve_entry_schedule_active'][control_idx]
                        ) == 1
                    if 'control/curve_entry_schedule_triggered' in f and control_idx < len(f['control/curve_entry_schedule_triggered']):
                        frame_data['control']['curve_entry_schedule_triggered'] = int(
                            f['control/curve_entry_schedule_triggered'][control_idx]
                        ) == 1
                    if 'control/curve_entry_schedule_handoff_triggered' in f and control_idx < len(
                        f['control/curve_entry_schedule_handoff_triggered']
                    ):
                        frame_data['control']['curve_entry_schedule_handoff_triggered'] = int(
                            f['control/curve_entry_schedule_handoff_triggered'][control_idx]
                        ) == 1
                    if 'control/curve_entry_schedule_frames_remaining' in f and control_idx < len(
                        f['control/curve_entry_schedule_frames_remaining']
                    ):
                        frame_data['control']['curve_entry_schedule_frames_remaining'] = int(
                            f['control/curve_entry_schedule_frames_remaining'][control_idx]
                        )
                    if 'control/curve_commit_mode_active' in f and control_idx < len(f['control/curve_commit_mode_active']):
                        frame_data['control']['curve_commit_mode_active'] = int(
                            f['control/curve_commit_mode_active'][control_idx]
                        ) == 1
                    if 'control/curve_commit_mode_triggered' in f and control_idx < len(f['control/curve_commit_mode_triggered']):
                        frame_data['control']['curve_commit_mode_triggered'] = int(
                            f['control/curve_commit_mode_triggered'][control_idx]
                        ) == 1
                    if 'control/curve_commit_mode_handoff_triggered' in f and control_idx < len(
                        f['control/curve_commit_mode_handoff_triggered']
                    ):
                        frame_data['control']['curve_commit_mode_handoff_triggered'] = int(
                            f['control/curve_commit_mode_handoff_triggered'][control_idx]
                        ) == 1
                    if 'control/curve_commit_mode_frames_remaining' in f and control_idx < len(
                        f['control/curve_commit_mode_frames_remaining']
                    ):
                        frame_data['control']['curve_commit_mode_frames_remaining'] = int(
                            f['control/curve_commit_mode_frames_remaining'][control_idx]
                        )
                    
                    if 'control/steering_jerk_limit_effective' in f and control_idx < len(f['control/steering_jerk_limit_effective']):
                        frame_data['control']['steering_jerk_limit_effective'] = float(f['control/steering_jerk_limit_effective'][control_idx])
                    if 'control/steering_jerk_curve_scale' in f and control_idx < len(f['control/steering_jerk_curve_scale']):
                        frame_data['control']['steering_jerk_curve_scale'] = float(f['control/steering_jerk_curve_scale'][control_idx])
                    if 'control/steering_jerk_limit_requested_rate_delta' in f and control_idx < len(f['control/steering_jerk_limit_requested_rate_delta']):
                        frame_data['control']['steering_jerk_limit_requested_rate_delta'] = float(f['control/steering_jerk_limit_requested_rate_delta'][control_idx])
                    if 'control/steering_jerk_limit_allowed_rate_delta' in f and control_idx < len(f['control/steering_jerk_limit_allowed_rate_delta']):
                        frame_data['control']['steering_jerk_limit_allowed_rate_delta'] = float(f['control/steering_jerk_limit_allowed_rate_delta'][control_idx])
                    if 'control/steering_jerk_limit_margin' in f and control_idx < len(f['control/steering_jerk_limit_margin']):
                        frame_data['control']['steering_jerk_limit_margin'] = float(f['control/steering_jerk_limit_margin'][control_idx])
                    if 'control/steering_jerk_limit_unlock_rate_delta_needed' in f and control_idx < len(f['control/steering_jerk_limit_unlock_rate_delta_needed']):
                        frame_data['control']['steering_jerk_limit_unlock_rate_delta_needed'] = float(f['control/steering_jerk_limit_unlock_rate_delta_needed'][control_idx])
            
            # Always expose current config-side policy state, even when per-frame control
            # telemetry is unavailable for this frame.
            if 'control' not in frame_data:
                frame_data['control'] = {}
            frame_data['control']['curve_entry_assist_enabled_cfg'] = bool(
                lateral_cfg.get('curve_entry_assist_enabled', False)
            )
            frame_data['control']['curve_entry_assist_rate_boost_cfg'] = float(
                lateral_cfg.get('curve_entry_assist_rate_boost', 1.0)
            )
            frame_data['control']['curve_entry_assist_jerk_boost_cfg'] = float(
                lateral_cfg.get('curve_entry_assist_jerk_boost', 1.0)
            )
            frame_data['control']['curve_entry_schedule_enabled_cfg'] = bool(
                lateral_cfg.get('curve_entry_schedule_enabled', False)
            )
            frame_data['control']['curve_entry_schedule_frames_cfg'] = int(
                lateral_cfg.get('curve_entry_schedule_frames', 0)
            )
            frame_data['control']['curve_entry_schedule_min_rate_cfg'] = float(
                lateral_cfg.get('curve_entry_schedule_min_rate', 0.0)
            )
            frame_data['control']['curve_entry_schedule_min_jerk_cfg'] = float(
                lateral_cfg.get('curve_entry_schedule_min_jerk', 0.0)
            )
            frame_data['control']['curve_entry_schedule_min_hold_frames_cfg'] = int(
                lateral_cfg.get('curve_entry_schedule_min_hold_frames', 12)
            )
            frame_data['control']['curve_entry_schedule_min_curve_progress_ratio_cfg'] = float(
                lateral_cfg.get('curve_entry_schedule_min_curve_progress_ratio', 0.20)
            )
            frame_data['control']['curve_entry_schedule_fallback_only_when_dynamic_cfg'] = bool(
                lateral_cfg.get('curve_entry_schedule_fallback_only_when_dynamic', False)
            )
            frame_data['control']['curve_entry_schedule_fallback_deficit_frames_cfg'] = int(
                lateral_cfg.get('curve_entry_schedule_fallback_deficit_frames', 6)
            )
            frame_data['control']['curve_entry_schedule_fallback_rate_deficit_min_cfg'] = float(
                lateral_cfg.get('curve_entry_schedule_fallback_rate_deficit_min', 0.03)
            )
            frame_data['control']['curve_entry_schedule_fallback_rearm_cooldown_frames_cfg'] = int(
                lateral_cfg.get('curve_entry_schedule_fallback_rearm_cooldown_frames', 18)
            )
            frame_data['control']['dynamic_curve_authority_enabled_cfg'] = bool(
                lateral_cfg.get('dynamic_curve_authority_enabled', True)
            )
            frame_data['control']['dynamic_curve_rate_deficit_deadband_cfg'] = float(
                lateral_cfg.get('dynamic_curve_rate_deficit_deadband', 0.01)
            )
            frame_data['control']['dynamic_curve_rate_boost_gain_cfg'] = float(
                lateral_cfg.get('dynamic_curve_rate_boost_gain', 1.0)
            )
            frame_data['control']['dynamic_curve_rate_boost_max_cfg'] = float(
                lateral_cfg.get('dynamic_curve_rate_boost_max', 0.30)
            )
            frame_data['control']['dynamic_curve_jerk_boost_gain_cfg'] = float(
                lateral_cfg.get('dynamic_curve_jerk_boost_gain', 4.0)
            )
            frame_data['control']['dynamic_curve_jerk_boost_max_factor_cfg'] = float(
                lateral_cfg.get('dynamic_curve_jerk_boost_max_factor', 3.5)
            )
            frame_data['control']['dynamic_curve_hard_clip_boost_gain_cfg'] = float(
                lateral_cfg.get('dynamic_curve_hard_clip_boost_gain', 1.0)
            )
            frame_data['control']['dynamic_curve_hard_clip_boost_max_cfg'] = float(
                lateral_cfg.get('dynamic_curve_hard_clip_boost_max', 0.12)
            )
            frame_data['control']['dynamic_curve_entry_governor_enabled_cfg'] = bool(
                lateral_cfg.get('dynamic_curve_entry_governor_enabled', True)
            )
            frame_data['control']['dynamic_curve_entry_governor_gain_cfg'] = float(
                lateral_cfg.get('dynamic_curve_entry_governor_gain', 1.2)
            )
            frame_data['control']['dynamic_curve_entry_governor_max_scale_cfg'] = float(
                lateral_cfg.get('dynamic_curve_entry_governor_max_scale', 1.8)
            )
            frame_data['control']['dynamic_curve_entry_governor_stale_floor_scale_cfg'] = float(
                lateral_cfg.get('dynamic_curve_entry_governor_stale_floor_scale', 1.15)
            )
            frame_data['control']['dynamic_curve_entry_governor_exclusive_mode_cfg'] = bool(
                lateral_cfg.get('dynamic_curve_entry_governor_exclusive_mode', True)
            )
            frame_data['control']['dynamic_curve_entry_governor_anticipatory_enabled_cfg'] = bool(
                lateral_cfg.get('dynamic_curve_entry_governor_anticipatory_enabled', True)
            )
            frame_data['control']['dynamic_curve_entry_governor_upcoming_phase_weight_cfg'] = float(
                lateral_cfg.get('dynamic_curve_entry_governor_upcoming_phase_weight', 0.55)
            )
            frame_data['control']['dynamic_curve_authority_precurve_enabled_cfg'] = bool(
                lateral_cfg.get('dynamic_curve_authority_precurve_enabled', True)
            )
            frame_data['control']['dynamic_curve_authority_precurve_scale_cfg'] = float(
                lateral_cfg.get('dynamic_curve_authority_precurve_scale', 0.8)
            )
            frame_data['control']['dynamic_curve_single_owner_mode_cfg'] = bool(
                lateral_cfg.get('dynamic_curve_single_owner_mode', False)
            )
            frame_data['control']['dynamic_curve_single_owner_min_rate_cfg'] = float(
                lateral_cfg.get('dynamic_curve_single_owner_min_rate', 0.22)
            )
            frame_data['control']['dynamic_curve_single_owner_min_jerk_cfg'] = float(
                lateral_cfg.get('dynamic_curve_single_owner_min_jerk', 0.6)
            )
            frame_data['control']['dynamic_curve_comfort_lat_accel_comfort_max_g_cfg'] = float(
                lateral_cfg.get('dynamic_curve_comfort_lat_accel_comfort_max_g', 0.18)
            )
            frame_data['control']['dynamic_curve_comfort_lat_accel_peak_max_g_cfg'] = float(
                lateral_cfg.get('dynamic_curve_comfort_lat_accel_peak_max_g', 0.25)
            )
            frame_data['control']['dynamic_curve_comfort_lat_jerk_comfort_max_gps_cfg'] = float(
                lateral_cfg.get('dynamic_curve_comfort_lat_jerk_comfort_max_gps', 0.30)
            )
            frame_data['control']['dynamic_curve_lat_jerk_smoothing_alpha_cfg'] = float(
                lateral_cfg.get('dynamic_curve_lat_jerk_smoothing_alpha', 0.25)
            )
            frame_data['control']['dynamic_curve_lat_jerk_soft_start_ratio_cfg'] = float(
                lateral_cfg.get('dynamic_curve_lat_jerk_soft_start_ratio', 0.60)
            )
            frame_data['control']['dynamic_curve_lat_jerk_soft_floor_scale_cfg'] = float(
                lateral_cfg.get('dynamic_curve_lat_jerk_soft_floor_scale', 0.35)
            )
            frame_data['control']['dynamic_curve_speed_low_mps_cfg'] = float(
                lateral_cfg.get('dynamic_curve_speed_low_mps', 4.0)
            )
            frame_data['control']['dynamic_curve_speed_high_mps_cfg'] = float(
                lateral_cfg.get('dynamic_curve_speed_high_mps', 10.0)
            )
            frame_data['control']['dynamic_curve_speed_boost_max_scale_cfg'] = float(
                lateral_cfg.get('dynamic_curve_speed_boost_max_scale', 1.4)
            )
            frame_data['control']['turn_feasibility_governor_enabled_cfg'] = bool(
                lateral_cfg.get('turn_feasibility_governor_enabled', True)
            )
            frame_data['control']['turn_feasibility_curvature_min_cfg'] = float(
                lateral_cfg.get('turn_feasibility_curvature_min', 0.002)
            )
            frame_data['control']['turn_feasibility_guardband_g_cfg'] = float(
                lateral_cfg.get('turn_feasibility_guardband_g', 0.015)
            )
            frame_data['control']['turn_feasibility_use_peak_bound_cfg'] = bool(
                lateral_cfg.get('turn_feasibility_use_peak_bound', True)
            )
            frame_data['control']['curve_unwind_policy_enabled_cfg'] = bool(
                lateral_cfg.get('curve_unwind_policy_enabled', False)
            )
            frame_data['control']['curve_unwind_frames_cfg'] = int(
                lateral_cfg.get('curve_unwind_frames', 12)
            )
            frame_data['control']['curve_unwind_rate_scale_start_cfg'] = float(
                lateral_cfg.get('curve_unwind_rate_scale_start', 1.0)
            )
            frame_data['control']['curve_unwind_rate_scale_end_cfg'] = float(
                lateral_cfg.get('curve_unwind_rate_scale_end', 0.8)
            )
            frame_data['control']['curve_unwind_jerk_scale_start_cfg'] = float(
                lateral_cfg.get('curve_unwind_jerk_scale_start', 1.0)
            )
            frame_data['control']['curve_unwind_jerk_scale_end_cfg'] = float(
                lateral_cfg.get('curve_unwind_jerk_scale_end', 0.7)
            )
            frame_data['control']['curve_unwind_integral_decay_cfg'] = float(
                lateral_cfg.get('curve_unwind_integral_decay', 0.85)
            )
            frame_data['control']['curve_commit_mode_retrigger_on_dynamic_deficit_cfg'] = bool(
                lateral_cfg.get('curve_commit_mode_retrigger_on_dynamic_deficit', True)
            )
            frame_data['control']['curve_commit_mode_dynamic_deficit_frames_cfg'] = int(
                lateral_cfg.get('curve_commit_mode_dynamic_deficit_frames', 8)
            )
            frame_data['control']['curve_commit_mode_dynamic_deficit_min_cfg'] = float(
                lateral_cfg.get('curve_commit_mode_dynamic_deficit_min', 0.03)
            )
            frame_data['control']['curve_commit_mode_retrigger_cooldown_frames_cfg'] = int(
                lateral_cfg.get('curve_commit_mode_retrigger_cooldown_frames', 12)
            )
            frame_data['control']['straight_curvature_threshold_cfg'] = float(
                lateral_cfg.get('straight_curvature_threshold', 0.0)
            )
            frame_data['control']['curve_upcoming_enter_threshold_cfg'] = float(
                lateral_cfg.get('curve_upcoming_enter_threshold', 0.012)
            )
            frame_data['control']['curve_upcoming_exit_threshold_cfg'] = float(
                lateral_cfg.get('curve_upcoming_exit_threshold', 0.009)
            )
            frame_data['control']['curve_at_car_distance_min_m_cfg'] = float(
                lateral_cfg.get('curve_at_car_distance_min_m', 0.0)
            )
            frame_data['control']['road_curve_enter_threshold_cfg'] = float(
                lateral_cfg.get('road_curve_enter_threshold', lateral_cfg.get('straight_curvature_threshold', 0.0))
            )
            frame_data['control']['road_curve_exit_threshold_cfg'] = float(
                lateral_cfg.get('road_curve_exit_threshold', lateral_cfg.get('straight_curvature_threshold', 0.0))
            )
            frame_data['control']['road_straight_hold_invalid_frames_cfg'] = int(
                lateral_cfg.get('road_straight_hold_invalid_frames', 0)
            )
            frame_data['control']['curve_commit_mode_enabled_cfg'] = bool(
                lateral_cfg.get('curve_commit_mode_enabled', False)
            )
            frame_data['control']['curve_commit_mode_max_frames_cfg'] = int(
                lateral_cfg.get('curve_commit_mode_max_frames', 0)
            )
            frame_data['control']['curve_commit_mode_min_rate_cfg'] = float(
                lateral_cfg.get('curve_commit_mode_min_rate', 0.0)
            )
            frame_data['control']['curve_commit_mode_min_jerk_cfg'] = float(
                lateral_cfg.get('curve_commit_mode_min_jerk', 0.0)
            )
            frame_data['control']['curve_commit_mode_exit_consecutive_frames_cfg'] = int(
                lateral_cfg.get('curve_commit_mode_exit_consecutive_frames', 4)
            )

            # Ground truth data - use same index as vehicle state (they should be synchronized)
            # Try new name first, fall back to old name for backward compatibility
            if 'ground_truth/left_lane_line_x' in f and len(f['ground_truth/left_lane_line_x']) > 0:
                # Use vehicle state index if available, otherwise use frame_index
                gt_idx = vehicle_idx if vehicle_idx is not None else frame_index
                
                if gt_idx is not None and gt_idx < len(f['ground_truth/left_lane_line_x']):
                    frame_data['ground_truth'] = {
                        'left_lane_line_x': float(f['ground_truth/left_lane_line_x'][gt_idx]),
                        'right_lane_line_x': float(f['ground_truth/right_lane_line_x'][gt_idx]),
                        'lane_center_x': float(f['ground_truth/lane_center_x'][gt_idx]) if 'ground_truth/lane_center_x' in f and gt_idx < len(f['ground_truth/lane_center_x']) else None,
                    }
                    # Add path curvature and desired heading if available
                    if 'ground_truth/path_curvature' in f and gt_idx < len(f['ground_truth/path_curvature']):
                        frame_data['ground_truth']['path_curvature'] = float(f['ground_truth/path_curvature'][gt_idx])
                    if 'ground_truth/desired_heading' in f and gt_idx < len(f['ground_truth/desired_heading']):
                        frame_data['ground_truth']['desired_heading'] = float(f['ground_truth/desired_heading'][gt_idx])
            elif 'ground_truth/left_lane_x' in f and len(f['ground_truth/left_lane_x']) > 0:  # Backward compatibility
                # Use vehicle state index if available, otherwise use frame_index
                gt_idx = vehicle_idx if vehicle_idx is not None else frame_index
                
                if gt_idx < len(f['ground_truth/left_lane_x']):
                    frame_data['ground_truth'] = {
                        'left_lane_line_x': float(f['ground_truth/left_lane_x'][gt_idx]),  # Map old name to new
                        'right_lane_line_x': float(f['ground_truth/right_lane_x'][gt_idx]),  # Map old name to new
                        'lane_center_x': float(f['ground_truth/lane_center_x'][gt_idx])
                    }
                    
                    # Add path curvature and desired heading if available
                    if 'ground_truth/path_curvature' in f and gt_idx < len(f['ground_truth/path_curvature']):
                        frame_data['ground_truth']['path_curvature'] = float(f['ground_truth/path_curvature'][gt_idx])
                    if 'ground_truth/desired_heading' in f and gt_idx < len(f['ground_truth/desired_heading']):
                        frame_data['ground_truth']['desired_heading'] = float(f['ground_truth/desired_heading'][gt_idx])
            
            # Unity feedback data (if available) - find closest by timestamp
            if 'unity_feedback/timestamps' in f and len(f['unity_feedback/timestamps']) > 0:
                unity_timestamps = np.array(f['unity_feedback/timestamps'])
                unity_idx, _unity_dt_s = find_nearest_with_diff(
                    unity_timestamps, camera_timestamp, max_diff=1.0
                )  # Larger tolerance (sent every 1s)
                
                if unity_idx is not None and unity_idx < len(f['unity_feedback/ground_truth_mode_active']):
                    frame_data['unity_feedback'] = {
                        'ground_truth_mode_active': bool(f['unity_feedback/ground_truth_mode_active'][unity_idx]),
                        'path_curvature_calculated': bool(f['unity_feedback/path_curvature_calculated'][unity_idx]) if 'unity_feedback/path_curvature_calculated' in f and unity_idx < len(f['unity_feedback/path_curvature_calculated']) else None
                    }
                    if 'unity_feedback/actual_steering_applied' in f and unity_idx < len(f['unity_feedback/actual_steering_applied']):
                        frame_data['unity_feedback']['actual_steering_applied'] = float(f['unity_feedback/actual_steering_applied'][unity_idx])

            alignment_window_ms = 20.0

            def _alignment_for(dt_s, idx):
                if camera_timestamp is None or not np.isfinite(camera_timestamp):
                    return "missing", "camera_timestamp_invalid"
                if idx is None:
                    return "missing", "missing_sample_in_window"
                if dt_s is None or not np.isfinite(dt_s):
                    return "missing", "invalid_dt"
                dt_ms = float(dt_s) * 1000.0
                if abs(dt_ms) <= alignment_window_ms:
                    return "aligned", "within_window"
                return "misaligned", "out_of_window"

            traj_status, traj_reason = _alignment_for(trajectory_dt_s, trajectory_idx)
            control_status, control_reason = _alignment_for(control_dt_s, control_idx)
            vehicle_status, vehicle_reason = _alignment_for(vehicle_dt_s, vehicle_idx)
            overall = "aligned" if (traj_status == "aligned" and control_status == "aligned") else "degraded"

            frame_data['sync'] = {
                'alignment_window_ms': alignment_window_ms,
                'camera_timestamp': float(camera_timestamp) if camera_timestamp is not None else None,
                'vehicle_timestamp': frame_data.get('vehicle', {}).get('timestamp'),
                'trajectory_timestamp': frame_data.get('trajectory', {}).get('timestamp'),
                'control_timestamp': frame_data.get('control', {}).get('timestamp'),
                'perception_timestamp': frame_data.get('perception', {}).get('timestamp'),
                'dt_cam_vehicle_ms': float(vehicle_dt_s) * 1000.0 if vehicle_dt_s is not None else None,
                'dt_cam_traj_ms': float(trajectory_dt_s) * 1000.0 if trajectory_dt_s is not None else None,
                'dt_cam_control_ms': float(control_dt_s) * 1000.0 if control_dt_s is not None else None,
                'dt_cam_perception_ms': float(perception_dt_s) * 1000.0 if perception_dt_s is not None else None,
                'vehicle_alignment_status': vehicle_status,
                'vehicle_alignment_reason': vehicle_reason,
                'trajectory_alignment_status': traj_status,
                'trajectory_alignment_reason': traj_reason,
                'control_alignment_status': control_status,
                'control_alignment_reason': control_reason,
                'overall_alignment_status': overall,
                'source_indices': {
                    'camera_index': int(frame_index),
                    'vehicle_index': int(vehicle_idx) if vehicle_idx is not None else None,
                    'trajectory_index': int(trajectory_idx) if trajectory_idx is not None else None,
                    'control_index': int(control_idx) if control_idx is not None else None,
                    'perception_index': int(perception_idx) if perception_idx is not None else None,
                },
                'pairing_max_diff_ms': {
                    'vehicle': float(max_pair_diff_s["vehicle"] * 1000.0),
                    'trajectory': float(max_pair_diff_s["trajectory"] * 1000.0),
                    'control': float(max_pair_diff_s["control"] * 1000.0),
                    'perception': float(max_pair_diff_s["perception"] * 1000.0),
                },
            }
            if vehicle_idx is not None:
                sync_vehicle_fields = {
                    'sync_packet_mode': ('vehicle/sync_packet_mode', 'str'),
                    'sync_packet_schema_version': ('vehicle/sync_packet_schema_version', 'int'),
                    'sync_packet_id': ('vehicle/sync_packet_id', 'int'),
                    'sync_packet_unity_frame_count': ('vehicle/sync_packet_unity_frame_count', 'int'),
                    'sync_packet_consume_policy': ('vehicle/sync_packet_consume_policy', 'str'),
                    'sync_packet_complete': ('vehicle/sync_packet_complete', 'tri_bool'),
                    'sync_packet_fallback_active': ('vehicle/sync_packet_fallback_active', 'tri_bool'),
                    'sync_packet_fallback_reason_code': ('vehicle/sync_packet_fallback_reason_code', 'str'),
                    'sync_packet_queue_depth': ('vehicle/sync_packet_queue_depth', 'int'),
                    'sync_packet_drop_count': ('vehicle/sync_packet_drop_count', 'int'),
                    'sync_packet_payload_queue_depth': ('vehicle/sync_packet_payload_queue_depth', 'int'),
                    'sync_packet_payload_drop_count': ('vehicle/sync_packet_payload_drop_count', 'int'),
                    'sync_packet_orphan_camera_count': ('vehicle/sync_packet_orphan_camera_count', 'int'),
                    'sync_packet_orphan_vehicle_count': ('vehicle/sync_packet_orphan_vehicle_count', 'int'),
                    'sync_packet_timeout_count': ('vehicle/sync_packet_timeout_count', 'int'),
                    'sync_packet_skipped_unity_frames': ('vehicle/sync_packet_skipped_unity_frames', 'int'),
                    'sync_packet_age_ms': ('vehicle/sync_packet_age_ms', 'float'),
                    'sync_packet_payload_oldest_age_ms': ('vehicle/sync_packet_payload_oldest_age_ms', 'float'),
                    'sync_packet_payload_bytes': ('vehicle/sync_packet_payload_bytes', 'int'),
                    'sync_packet_payload_fallback_reason_code': ('vehicle/sync_packet_payload_fallback_reason_code', 'str'),
                    'sync_packet_payload_selected_age_ms': ('vehicle/sync_packet_payload_selected_age_ms', 'float'),
                    'sync_packet_payload_selected_fresh': ('vehicle/sync_packet_payload_selected_fresh', 'tri_bool'),
                    'sync_packet_payload_warn_age_exceeded': ('vehicle/sync_packet_payload_warn_age_exceeded', 'tri_bool'),
                    'sync_packet_payload_stale_drop_count': ('vehicle/sync_packet_payload_stale_drop_count', 'int'),
                    'sync_packet_payload_drained_count': ('vehicle/sync_packet_payload_drained_count', 'int'),
                    'sync_packet_payload_max_drained_age_ms': ('vehicle/sync_packet_payload_max_drained_age_ms', 'float'),
                    'sync_packet_payload_selection_source': ('vehicle/sync_packet_payload_selection_source', 'str'),
                    'sync_packet_payload_selection_fallback_active': ('vehicle/sync_packet_payload_selection_fallback_active', 'tri_bool'),
                    'sync_packet_payload_selection_fallback_reason_code': ('vehicle/sync_packet_payload_selection_fallback_reason_code', 'str'),
                    'sync_packet_payload_server_queue_depth_after_select': ('vehicle/sync_packet_payload_server_queue_depth_after_select', 'int'),
                    'sync_packet_payload_server_oldest_age_ms_after_select': ('vehicle/sync_packet_payload_server_oldest_age_ms_after_select', 'float'),
                    'sync_packet_selection_result': ('vehicle/sync_packet_selection_result', 'str'),
                    'sync_packet_join_source': ('vehicle/sync_packet_join_source', 'str'),
                    'sync_packet_join_key_present': ('vehicle/sync_packet_join_key_present', 'tri_bool'),
                    'sync_packet_join_failure_reason_code': ('vehicle/sync_packet_join_failure_reason_code', 'str'),
                    'sync_packet_join_failure_side_code': ('vehicle/sync_packet_join_failure_side_code', 'str'),
                    'sync_packet_selected_failure_contract_reason_code': ('vehicle/sync_packet_selected_failure_contract_reason_code', 'str'),
                    'sync_packet_selected_failure_source_stage_code': ('vehicle/sync_packet_selected_failure_source_stage_code', 'str'),
                    'sync_packet_source_key_present_camera': ('vehicle/sync_packet_source_key_present_camera', 'tri_bool'),
                    'sync_packet_source_key_present_vehicle': ('vehicle/sync_packet_source_key_present_vehicle', 'tri_bool'),
                    'sync_packet_selected_packet_key': ('vehicle/sync_packet_selected_packet_key', 'str'),
                    'sync_packet_timeout_event_delta': ('vehicle/sync_packet_timeout_event_delta', 'int'),
                    'sync_packet_coherence_pass': ('vehicle/sync_packet_coherence_pass', 'tri_bool'),
                    'sync_packet_coherence_reason_code': ('vehicle/sync_packet_coherence_reason_code', 'str'),
                    'sync_packet_complete_but_incoherent': ('vehicle/sync_packet_complete_but_incoherent', 'tri_bool'),
                    'sync_packet_front_vehicle_time_delta_budget_exceeded': ('vehicle/sync_packet_front_vehicle_time_delta_budget_exceeded', 'tri_bool'),
                    'sync_packet_front_vehicle_frame_delta_budget_exceeded': ('vehicle/sync_packet_front_vehicle_frame_delta_budget_exceeded', 'tri_bool'),
                    'sync_packet_join_wait_budget_exceeded': ('vehicle/sync_packet_join_wait_budget_exceeded', 'tri_bool'),
                    'sync_packet_component_age_budget_exceeded': ('vehicle/sync_packet_component_age_budget_exceeded', 'tri_bool'),
                    'sync_packet_source_context_queue_depth': ('vehicle/sync_packet_source_context_queue_depth', 'int'),
                    'sync_packet_source_context_dropped_stale_count': ('vehicle/sync_packet_source_context_dropped_stale_count', 'int'),
                    'sync_packet_source_context_missing_count': ('vehicle/sync_packet_source_context_missing_count', 'int'),
                    'sync_packet_source_context_frame_delta': ('vehicle/sync_packet_source_context_frame_delta', 'float'),
                    'sync_packet_source_context_time_delta_ms': ('vehicle/sync_packet_source_context_time_delta_ms', 'float'),
                    'sync_packet_source_bundle_close_reason': ('vehicle/sync_packet_source_bundle_close_reason', 'str'),
                    'sync_packet_source_bundle_deadline_ms': ('vehicle/sync_packet_source_bundle_deadline_ms', 'float'),
                    'sync_packet_source_bundle_age_ms': ('vehicle/sync_packet_source_bundle_age_ms', 'float'),
                    'sync_packet_source_bundle_inflight_count': ('vehicle/sync_packet_source_bundle_inflight_count', 'int'),
                    'sync_packet_source_bundle_vehicle_state_built': ('vehicle/sync_packet_source_bundle_vehicle_state_built', 'tri_bool'),
                    'sync_packet_source_bundle_vehicle_state_enqueued': ('vehicle/sync_packet_source_bundle_vehicle_state_enqueued', 'tri_bool'),
                    'sync_packet_source_bundle_vehicle_state_sent': ('vehicle/sync_packet_source_bundle_vehicle_state_sent', 'tri_bool'),
                    'sync_packet_source_bundle_camera_requested': ('vehicle/sync_packet_source_bundle_camera_requested', 'tri_bool'),
                    'sync_packet_source_camera_request_attempted': ('vehicle/sync_packet_source_camera_request_attempted', 'tri_bool'),
                    'sync_packet_source_camera_request_accepted': ('vehicle/sync_packet_source_camera_request_accepted', 'tri_bool'),
                    'sync_packet_source_camera_request_rejected_reason': ('vehicle/sync_packet_source_camera_request_rejected_reason', 'str'),
                    'sync_packet_source_camera_request_skipped_reason': ('vehicle/sync_packet_source_camera_request_skipped_reason', 'str'),
                    'sync_packet_source_camera_request_disposition_code': ('vehicle/sync_packet_source_camera_request_disposition_code', 'str'),
                    'sync_packet_source_camera_request_attempt_age_ms': ('vehicle/sync_packet_source_camera_request_attempt_age_ms', 'float'),
                    'sync_packet_source_camera_request_accept_age_ms': ('vehicle/sync_packet_source_camera_request_accept_age_ms', 'float'),
                    'sync_packet_source_camera_request_queue_depth': ('vehicle/sync_packet_source_camera_request_queue_depth', 'int'),
                    'sync_packet_source_bundle_active_transport_eligible': ('vehicle/sync_packet_source_bundle_active_transport_eligible', 'tri_bool'),
                    'sync_packet_source_bundle_debug_unbundled_capture': ('vehicle/sync_packet_source_bundle_debug_unbundled_capture', 'tri_bool'),
                    'sync_packet_camera_capture_contract_reason': ('vehicle/sync_packet_camera_capture_contract_reason', 'str'),
                    'sync_packet_source_bundle_camera_sent': ('vehicle/sync_packet_source_bundle_camera_sent', 'tri_bool'),
                    'sync_packet_source_bundle_aborted_before_vehicle_send': ('vehicle/sync_packet_source_bundle_aborted_before_vehicle_send', 'tri_bool'),
                    'sync_packet_source_bundle_abort_reason': ('vehicle/sync_packet_source_bundle_abort_reason', 'str'),
                    'sync_packet_source_vehicle_send_blocked_by_camera_request': ('vehicle/sync_packet_source_vehicle_send_blocked_by_camera_request', 'tri_bool'),
                    'sync_packet_source_bundle_superseded_before_send': ('vehicle/sync_packet_source_bundle_superseded_before_send', 'tri_bool'),
                    'sync_packet_active_camera_excluded_event_delta': ('vehicle/sync_packet_active_camera_excluded_event_delta', 'int'),
                    'sync_packet_active_camera_excluded_reason_code': ('vehicle/sync_packet_active_camera_excluded_reason_code', 'str'),
                    'sync_packet_unbundled_camera_entered_active_path_event_delta': ('vehicle/sync_packet_unbundled_camera_entered_active_path_event_delta', 'int'),
                    'sync_packet_join_wait_ms': ('vehicle/sync_packet_join_wait_ms', 'float'),
                    'sync_packet_key_match_count': ('vehicle/sync_packet_key_match_count', 'int'),
                    'sync_packet_unity_fallback_count': ('vehicle/sync_packet_unity_fallback_count', 'int'),
                    'sync_packet_superseded_camera_count': ('vehicle/sync_packet_superseded_camera_count', 'int'),
                    'sync_packet_superseded_vehicle_count': ('vehicle/sync_packet_superseded_vehicle_count', 'int'),
                    'sync_packet_packet_superseded_camera_count': ('vehicle/sync_packet_packet_superseded_camera_count', 'int'),
                    'sync_packet_packet_superseded_vehicle_count': ('vehicle/sync_packet_packet_superseded_vehicle_count', 'int'),
                    'sync_front_age_ms': ('vehicle/sync_front_age_ms', 'float'),
                    'sync_vehicle_age_ms': ('vehicle/sync_vehicle_age_ms', 'float'),
                    'sync_front_vehicle_frame_delta': ('vehicle/sync_front_vehicle_frame_delta', 'float'),
                    'sync_front_vehicle_time_delta_ms': ('vehicle/sync_front_vehicle_time_delta_ms', 'float'),
                    'sync_packet_missing_front': ('vehicle/sync_packet_missing_front', 'tri_bool'),
                    'sync_packet_missing_vehicle': ('vehicle/sync_packet_missing_vehicle', 'tri_bool'),
                }
                for out_key, (ds_name, kind) in sync_vehicle_fields.items():
                    if ds_name not in f or vehicle_idx >= len(f[ds_name]):
                        continue
                    raw_val = f[ds_name][vehicle_idx]
                    if kind == 'str':
                        frame_data['sync'][out_key] = (
                            raw_val.decode('utf-8', 'ignore')
                            if isinstance(raw_val, (bytes, bytearray))
                            else str(raw_val)
                        )
                    elif kind == 'int':
                        frame_data['sync'][out_key] = int(raw_val)
                    elif kind == 'float':
                        frame_data['sync'][out_key] = float(raw_val)
                    elif kind == 'tri_bool':
                        ival = int(raw_val)
                        frame_data['sync'][out_key] = None if ival < 0 else bool(ival)
            
            return jsonify(sanitize_non_finite_for_json(frame_data))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/recording/<path:filename>/frame/<int:frame_index>/image')
def get_frame_image(filename, frame_index):
    """Get camera frame as JSON data URL or raw PNG."""
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    
    camera_id = request.args.get("camera_id", "front_center")
    use_topdown = camera_id in ("top_down", "topdown")

    try:
        with h5py.File(filepath, 'r') as f:
            if use_topdown:
                if 'camera/topdown_images' not in f or frame_index >= len(f['camera/topdown_images']):
                    return jsonify({"error": "Frame not found"}), 404
                image = f['camera/topdown_images'][_nearest_kept_index(f, 'camera/topdown_images', frame_index)]
            else:
                if 'camera/images' not in f or frame_index >= len(f['camera/images']):
                    return jsonify({"error": "Frame not found"}), 404
                image = f['camera/images'][_nearest_kept_index(f, 'camera/images', frame_index)]
            # Convert to PIL Image
            img = Image.fromarray(image)
            
            # Encode PNG once and return either raw bytes or JSON data URL.
            buffer = BytesIO()
            img.save(buffer, format='PNG')
            png_bytes = buffer.getvalue()
            if request.args.get("format") == "png":
                response = app.response_class(png_bytes, mimetype="image/png")
                response.headers["Cache-Control"] = "no-store, max-age=0"
                return response

            img_str = base64.b64encode(png_bytes).decode('utf-8')
            response = jsonify({"image": f"data:image/png;base64,{img_str}"})
            response.headers["Cache-Control"] = "no-store, max-age=0"
            return response
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/debug/<path:image_name>')
def get_debug_image(image_name):
    """Get debug visualization image by name."""
    # image_name format: "frame_000000_combined" or "frame_000000_edges.png"
    if not image_name.endswith('.png'):
        image_name += '.png'
    filepath = DEBUG_VIS_DIR / image_name
    if filepath.exists():
        return send_from_directory(str(DEBUG_VIS_DIR), image_name)
    return jsonify({"error": "Debug image not found"}), 404


@app.route('/api/recording/<path:filename>/frame/<int:frame_index>/generate-debug')
def generate_debug_overlays(filename, frame_index):
    """Generate debug overlays (edges, yellow_mask, combined) for a specific frame on-demand.
    
    This allows viewing debug overlays for any frame, not just every 30th frame.
    """
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    
    try:
        # Import here to avoid circular dependencies
        import sys
        from pathlib import Path
        import base64
        from io import BytesIO
        from PIL import Image
        
        project_root = Path(__file__).parent.parent.parent
        sys.path.insert(0, str(project_root))
        
        from perception.models.lane_detection import SimpleLaneDetector
        import cv2
        
        with h5py.File(filepath, 'r') as f:
            if 'camera/images' not in f or frame_index >= len(f['camera/images']):
                return jsonify({"error": "Frame not found"}), 404
            
            # Load image
            image = f['camera/images'][_nearest_kept_index(f, 'camera/images', frame_index)]
            
            # Re-run perception to get debug images AND fit_points
            detector = SimpleLaneDetector()
            # Call detect with return_debug=True to get fit_points
            lane_coeffs, debug_info = detector.detect(image, return_debug=True)
            
            # Extract fit_points from debug_info
            fit_points_left = None
            fit_points_right = None
            if debug_info and 'fit_points' in debug_info:
                fit_points = debug_info['fit_points']
                if isinstance(fit_points, dict):
                    fit_points_left = fit_points.get('left')
                    fit_points_right = fit_points.get('right')
                    # Convert numpy arrays to lists for JSON serialization
                    if fit_points_left is not None:
                        fit_points_left = fit_points_left.tolist() if hasattr(fit_points_left, 'tolist') else fit_points_left
                    if fit_points_right is not None:
                        fit_points_right = fit_points_right.tolist() if hasattr(fit_points_right, 'tolist') else fit_points_right
            
            # Extract lane_line_coefficients from lane_coeffs (for orange curves)
            # Format: [[left_a, left_b, left_c], [right_a, right_b, right_c]] or [None, ...] if not detected
            lane_line_coefficients = []
            if lane_coeffs[0] is not None:
                lane_line_coefficients.append(lane_coeffs[0].tolist() if hasattr(lane_coeffs[0], 'tolist') else list(lane_coeffs[0]))
            else:
                lane_line_coefficients.append(None)
            if lane_coeffs[1] is not None:
                lane_line_coefficients.append(lane_coeffs[1].tolist() if hasattr(lane_coeffs[1], 'tolist') else list(lane_coeffs[1]))
            else:
                lane_line_coefficients.append(None)
            
            # Also generate the debug images manually (for consistency with existing code)
            h, w = image.shape[:2]
            
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # Generate yellow mask
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            yellow_mask = cv2.inRange(hsv, (15, 80, 80), (35, 255, 255))
            
            # Generate edges
            mean_brightness = np.mean(gray)
            brightness_factor = max(0.5, min(2.0, mean_brightness / 128.0))
            median_val = np.median(blurred)
            lower_threshold = int(max(10, median_val * 0.3))
            upper_threshold = int(min(200, median_val * 2.0))
            edges = cv2.Canny(blurred, lower_threshold, upper_threshold)
            
            # Generate combined
            # Create ROI mask - MATCH ACTUAL DETECTION SETTINGS
            # Detection uses: roi_margin=0 (0% margin, 100% width), start at 18% from top, exclude bottom 20%
            roi_margin = 0  # No horizontal margin - use full image width (matches detection)
            roi_mask = np.zeros((h, w), dtype=np.uint8)
            roi_vertices = np.array([[
                (roi_margin, int(h * 0.80)),  # Stop 20% from bottom (matches detection)
                (w - roi_margin, int(h * 0.80)),
                (w - roi_margin, int(h * 0.18)),  # Start at 18% from top (matches detection)
                (roi_margin, int(h * 0.18))
            ]], dtype=np.int32)
            cv2.fillPoly(roi_mask, roi_vertices, 255)
            
            # Apply ROI to edges
            edges_roi = cv2.bitwise_and(edges, roi_mask)
            
            # Combined (yellow mask + edges)
            # NOTE: yellow_mask is created on full image, but we apply ROI mask here
            # This matches the detection logic: yellow_mask is full image, then ROI is applied
            yellow_mask_roi = cv2.bitwise_and(yellow_mask, roi_mask)
            combined = cv2.bitwise_or(yellow_mask_roi, edges_roi)
            
            # Convert to base64 for JSON response
            def image_to_base64(img_array, is_binary=False):
                """Convert numpy array to base64 PNG."""
                if is_binary:
                    # Binary mask - convert to 3-channel for display
                    img_3channel = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
                    img_pil = Image.fromarray(img_3channel)
                else:
                    img_pil = Image.fromarray(img_array)
                
                buffer = BytesIO()
                img_pil.save(buffer, format='PNG')
                img_str = base64.b64encode(buffer.getvalue()).decode('utf-8')
                return f"data:image/png;base64,{img_str}"
            
            result = {
                "frame_index": frame_index,
                "edges": image_to_base64(edges_roi, is_binary=True),
                "yellow_mask": image_to_base64(yellow_mask_roi, is_binary=True),
                "combined": image_to_base64(combined, is_binary=True)
            }
            
            # Add fit_points if available
            if fit_points_left is not None:
                result["fit_points_left"] = fit_points_left
            if fit_points_right is not None:
                result["fit_points_right"] = fit_points_right
            
            # Add lane_line_coefficients (for orange curves) - these are the newly generated coefficients
            result["lane_line_coefficients"] = lane_line_coefficients
            
            return jsonify(result)
            
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/frame/<int:frame_index>/polynomial-analysis')
def get_polynomial_analysis(filename, frame_index):
    """Get polynomial fitting analysis for a specific frame.
    
    Re-runs perception on the frame and returns detailed debug information
    about detected line segments, points used for fitting, and polynomial evaluation.
    """
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    
    try:
        # Import here to avoid circular dependencies
        import sys
        from pathlib import Path
        project_root = Path(__file__).parent.parent.parent
        sys.path.insert(0, str(project_root))
        
        from perception.models.lane_detection import SimpleLaneDetector
        
        with h5py.File(filepath, 'r') as f:
            if 'camera/images' not in f or frame_index >= len(f['camera/images']):
                return jsonify({"error": "Frame not found"}), 404
            
            # Load image
            image = f['camera/images'][_nearest_kept_index(f, 'camera/images', frame_index)]
            
            # Load what was actually recorded in the original run
            recorded_data = {}
            if 'perception/timestamps' in f and len(f['perception/timestamps']) > 0:
                # Find matching perception frame by timestamp
                camera_timestamp = float(f['camera/timestamps'][frame_index])
                perception_timestamps = np.array(f['perception/timestamps'])
                diffs = np.abs(perception_timestamps - camera_timestamp)
                perception_idx = int(np.argmin(diffs)) if len(diffs) > 0 else None
                
                if perception_idx is not None and perception_idx < len(f['perception/timestamps']):
                    recorded_data = {
                        "num_lanes_detected": int(f['perception/num_lanes_detected'][perception_idx]) if 'perception/num_lanes_detected' in f and perception_idx < len(f['perception/num_lanes_detected']) else 0,
                        "lane_coefficients": None,
                        "using_stale_data": bool(f['perception/using_stale_data'][perception_idx]) if 'perception/using_stale_data' in f and perception_idx < len(f['perception/using_stale_data']) else False,
                        "stale_data_reason": None,
                        "reject_reason": None,
                    }
                    
                    # Load recorded coefficients
                    if 'perception/lane_line_coefficients' in f and perception_idx < len(f['perception/lane_line_coefficients']):
                        recorded_coeffs = f['perception/lane_line_coefficients'][perception_idx]
                        if hasattr(recorded_coeffs, '__len__') and len(recorded_coeffs) >= 6:
                            # Flattened format: [left_a, left_b, left_c, right_a, right_b, right_c]
                            recorded_data["lane_coefficients"] = [
                                numpy_to_list(recorded_coeffs[0:3]) if not np.all(np.isnan(recorded_coeffs[0:3])) else None,
                                numpy_to_list(recorded_coeffs[3:6]) if not np.all(np.isnan(recorded_coeffs[3:6])) else None
                            ]
                    
                    if 'perception/stale_reason' in f and perception_idx < len(f['perception/stale_reason']):
                        reason = f['perception/stale_reason'][perception_idx]
                        if isinstance(reason, bytes):
                            reason = reason.decode('utf-8')
                        recorded_data["stale_data_reason"] = reason.strip('\x00').strip()
                    if 'perception/reject_reason' in f and perception_idx < len(f['perception/reject_reason']):
                        reason = f['perception/reject_reason'][perception_idx]
                        if isinstance(reason, bytes):
                            reason = reason.decode('utf-8')
                        recorded_data["reject_reason"] = reason
            
            # Re-run perception with debug info (current code)
            detector = SimpleLaneDetector()
            result = detector.detect(image, return_debug=True)
            
            if isinstance(result, tuple) and len(result) == 2:
                lane_coeffs, debug_info = result
                
                analysis = {
                    "frame_index": frame_index,
                    "recorded": recorded_data,  # What was actually recorded
                    "rerun": {  # What current code detects
                        "num_lanes_detected": sum(1 for c in lane_coeffs if c is not None),
                        "lane_coefficients": [
                            numpy_to_list(c) if c is not None else None 
                            for c in lane_coeffs
                        ]
                    },
                    "num_lanes_detected": sum(1 for c in lane_coeffs if c is not None),  # Keep for backward compatibility
                    "lane_coefficients": [
                        numpy_to_list(c) if c is not None else None 
                        for c in lane_coeffs
                    ],
                    "debug_info": {}
                }
                
                if debug_info:
                    # Extract relevant debug information
                    analysis["debug_info"] = {
                        "num_lines_detected": debug_info.get('num_lines_detected', 0),
                        "left_lines_count": debug_info.get('left_lines_count', 0),
                        "right_lines_count": debug_info.get('right_lines_count', 0),
                        "all_lines": numpy_to_list(debug_info.get('all_lines', [])),
                        "validation_failures": debug_info.get('validation_failures', {})
                    }
                    
                    # Add point information if available
                    for lane_name in ['left', 'right']:
                        points_key = f'{lane_name}_points_for_fit'
                        if points_key in debug_info and debug_info[points_key] is not None:
                            points = debug_info[points_key]
                            analysis["debug_info"][f'{lane_name}_points'] = numpy_to_list(points)
                            analysis["debug_info"][f'{lane_name}_points_count'] = len(points)
                            if len(points) > 0:
                                analysis["debug_info"][f'{lane_name}_y_range'] = [
                                    float(np.min(points[:, 1])),
                                    float(np.max(points[:, 1]))
                                ]
                                analysis["debug_info"][f'{lane_name}_x_range'] = [
                                    float(np.min(points[:, 0])),
                                    float(np.max(points[:, 0]))
                                ]
                
                # Evaluate polynomials at various y positions
                image_height = image.shape[0]
                image_width = image.shape[1]
                y_eval_points = [0, image_height // 4, image_height // 2, image_height * 3 // 4, image_height - 1]
                
                for lane_idx, lane_name in enumerate(['left', 'right']):
                    if lane_coeffs[lane_idx] is not None:
                        coeffs = lane_coeffs[lane_idx]
                        evaluations = []
                        for y_val in y_eval_points:
                            x_eval = coeffs[0] * y_val * y_val + coeffs[1] * y_val + coeffs[2]
                            evaluations.append({
                                "y": int(y_val),
                                "x": float(x_eval),
                                "in_bounds": bool(0 <= x_eval <= image_width)  # Convert numpy bool to Python bool
                            })
                        analysis["debug_info"][f'{lane_name}_polynomial_evaluation'] = evaluations
                
                # NEW: Run full system validation (same as av_stack.py)
                # This shows what the real system would reject
                from trajectory.models.trajectory_planner import RuleBasedTrajectoryPlanner
                
                # Initialize planner (needed for coordinate conversion)
                planner = RuleBasedTrajectoryPlanner(
                    lookahead_distance=20.0,
                    image_width=float(image_width),
                    image_height=float(image_height)
                )
                
                full_system_validation = {
                    "polynomial_x_validation": {},
                    "lane_width_validation": None,
                    "would_reject": False,  # Python bool, should be fine
                    "rejection_reasons": []
                }
                
                # 1. Polynomial x-value validation (same as av_stack.py)
                # CRITICAL: Only validate where we actually use the polynomial (lookahead distance)
                # Don't check top of image (y=0) - extrapolation there can be extreme on curves
                # Get lookahead y position from recording if available, otherwise use middle
                try:
                    # Try to get camera_8m_screen_y from recording (most accurate)
                    y_image_at_lookahead = None
                    if 'vehicle/camera_8m_screen_y' in h5_file and frame_idx < len(h5_file['vehicle/camera_8m_screen_y']):
                        camera_8m_screen_y = float(h5_file['vehicle/camera_8m_screen_y'][frame_idx])
                        if camera_8m_screen_y > 0:
                            y_image_at_lookahead = int(camera_8m_screen_y)
                    
                    if y_image_at_lookahead is None:
                        # Fallback: Use middle of image (typical lookahead position)
                        y_image_at_lookahead = int(image_height * 0.7)  # Bottom 30% of image
                except:
                    # If we can't get it, use middle
                    y_image_at_lookahead = int(image_height * 0.7)
                
                # CRITICAL: Only check at lookahead distance (where we actually use the polynomial)
                # Don't check bottom - missing dashed lines can cause incorrect extrapolation there
                # The polynomial is correct at the lookahead distance, which is what matters for control
                y_check_positions = [y_image_at_lookahead]  # Only check where we actually use it
                max_reasonable_x = image_width * 2.5  # Allow up to 2.5x image width (for curves)
                min_reasonable_x = -image_width * 1.5  # Allow some negative (for curves)
                
                for lane_idx, lane_name in enumerate(['left', 'right']):
                    if lane_coeffs[lane_idx] is not None and len(lane_coeffs[lane_idx]) >= 3:
                        coeffs = lane_coeffs[lane_idx]
                        extreme_detected = False
                        extreme_positions = []
                        
                        for y_check in y_check_positions:
                            x_eval = coeffs[0] * y_check * y_check + coeffs[1] * y_check + coeffs[2]
                            if x_eval < min_reasonable_x or x_eval > max_reasonable_x:
                                extreme_detected = True
                                extreme_positions.append({
                                    "y": int(y_check),
                                    "x": float(x_eval),
                                    "reason": f"x={x_eval:.1f}px outside range [{min_reasonable_x:.0f}, {max_reasonable_x:.0f}]px"
                                })
                        
                        full_system_validation["polynomial_x_validation"][lane_name] = {
                            "passed": bool(not extreme_detected),  # Convert to Python bool
                            "extreme_positions": extreme_positions if extreme_detected else []
                        }
                        
                        if extreme_detected:
                            full_system_validation["would_reject"] = True
                            full_system_validation["rejection_reasons"].append(f"{lane_name}_extreme_coefficients")
                
                # 2. Lane width validation (convert to vehicle coords and check width)
                if (lane_coeffs[0] is not None and lane_coeffs[1] is not None and 
                    len(lane_coeffs[0]) >= 3 and len(lane_coeffs[1]) >= 3):
                    try:
                        # Get lookahead distance and y position (simplified - use middle of image)
                        lookahead_distance = 8.0  # meters (typical lookahead)
                        y_image_at_lookahead = image_height * 0.7  # Bottom 30% of image
                        
                        # Evaluate polynomials at lookahead
                        left_x_image = lane_coeffs[0][0] * y_image_at_lookahead * y_image_at_lookahead + \
                                      lane_coeffs[0][1] * y_image_at_lookahead + lane_coeffs[0][2]
                        right_x_image = lane_coeffs[1][0] * y_image_at_lookahead * y_image_at_lookahead + \
                                       lane_coeffs[1][1] * y_image_at_lookahead + lane_coeffs[1][2]
                        
                        # Convert to vehicle coordinates (simplified - use planner's method)
                        # Note: This is approximate - full conversion needs camera FOV from recording
                        left_x_vehicle, _ = planner._convert_image_to_vehicle_coords(
                            left_x_image, y_image_at_lookahead, lookahead_distance=lookahead_distance
                        )
                        right_x_vehicle, _ = planner._convert_image_to_vehicle_coords(
                            right_x_image, y_image_at_lookahead, lookahead_distance=lookahead_distance
                        )
                        
                        calculated_lane_width = right_x_vehicle - left_x_vehicle
                        min_lane_width = 2.0  # meters
                        max_lane_width = 10.0  # meters
                        
                        width_valid = min_lane_width <= calculated_lane_width <= max_lane_width
                        
                        full_system_validation["lane_width_validation"] = {
                            "passed": bool(width_valid),  # Convert to Python bool
                            "width_meters": float(calculated_lane_width),
                            "left_x_vehicle": float(left_x_vehicle),
                            "right_x_vehicle": float(right_x_vehicle),
                            "expected_range": [float(min_lane_width), float(max_lane_width)]
                        }
                        
                        if not width_valid:
                            full_system_validation["would_reject"] = True
                            full_system_validation["rejection_reasons"].append("invalid_width")
                    except Exception as e:
                        # If conversion fails, skip width validation
                        full_system_validation["lane_width_validation"] = {
                            "passed": None,
                            "error": str(e)
                        }
                
                analysis["full_system_validation"] = full_system_validation
                
                return jsonify(analysis)
            else:
                return jsonify({"error": "Failed to get debug info from detector"}), 500
                
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/')
def index():
    """Serve the main HTML file."""
    response = send_from_directory(Path(__file__).parent, 'index.html')
    response.headers["Cache-Control"] = "no-store, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.route('/api/recording/<path:filename>/summary')
def get_recording_summary(filename):
    """Get recording summary metrics."""
    from flask import request
    from urllib.parse import unquote
    
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    
    # Get query parameter for analyze_to_failure
    analyze_to_failure = request.args.get('analyze_to_failure', 'true').lower() == 'true'
    
    try:
        summary = analyze_recording_summary(filepath, analyze_to_failure=analyze_to_failure)
        if isinstance(summary, dict):
            with h5py.File(filepath, "r") as f:
                metadata = _read_recording_metadata_dict(f)
                provenance = metadata.get("recording_provenance", {})
                if not isinstance(provenance, dict):
                    provenance = {}
                summary.setdefault("recording_provenance", provenance)
        return jsonify(numpy_to_list(summary))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/compare')
def get_compare_summary():
    """Compare multiple recordings using summary-level gate metrics."""
    recordings_raw = request.args.get("recordings", "")
    baseline_name = request.args.get("baseline", "").strip()
    analyze_to_failure = request.args.get('analyze_to_failure', 'true').lower() == 'true'
    filenames = [x.strip() for x in recordings_raw.split(",") if x.strip()]
    if not filenames:
        return jsonify({"error": "No recordings specified"}), 400

    rows = []
    first_failure_reason = None
    for filename in filenames:
        filepath = RECORDINGS_DIR / filename
        if not filepath.exists():
            reason = f"File not found: {filename}"
            if first_failure_reason is None:
                first_failure_reason = reason
            app.logger.warning(f"Compare: {reason}")
            continue
        try:
            summary = analyze_recording_summary(filepath, analyze_to_failure=analyze_to_failure)
            if not isinstance(summary, dict) or summary.get("error"):
                reason = f"Summary invalid or error for {filename}: {summary.get('error', 'invalid')}"
                if first_failure_reason is None:
                    first_failure_reason = reason
                app.logger.warning(f"Compare: skip - {reason}")
                continue
            with h5py.File(filepath, "r") as f:
                metadata = _read_recording_metadata_dict(f)
                provenance = metadata.get("recording_provenance", {})
                if not isinstance(provenance, dict):
                    provenance = {}

                # V4: Signal chain and speed-curvature metrics
                signal_chain = analyze_signal_chain(f, failure_frame=None)
                speed_curvature = analyze_speed_curvature(f, failure_frame=None)

            # Safety: first centerline cross and first outer lane cross (from issue detector)
            centerline_cross_frame = None
            road_departure_frame = None
            try:
                issues_data = detect_issues(filepath, analyze_to_failure=analyze_to_failure)
                if issues_data and not issues_data.get("error"):
                    issue_summary = issues_data.get("summary") or {}
                    centerline_cross_frame = issue_summary.get("centerline_cross_start_frame")
                    road_departure_frame = issue_summary.get("road_departure_start_frame")
                    if centerline_cross_frame is not None:
                        centerline_cross_frame = int(centerline_cross_frame)
                    if road_departure_frame is not None:
                        road_departure_frame = int(road_departure_frame)
            except Exception as ie:
                app.logger.warning(f"Compare: issue detection failed for {filename}: {ie}")

            row = {
                "recording": filename,
                "overall_score": float(summary.get("executive_summary", {}).get("overall_score", 0.0)),
                "gate_pass": bool(
                    summary.get("executive_summary", {}).get("overall_score", 0.0) >= 60.0
                    and not summary.get("executive_summary", {}).get("failure_detected", False)
                ),
                "safety_out_of_lane_events": int(summary.get("safety", {}).get("out_of_lane_events", 0)),
                "safety_out_of_lane_time": float(summary.get("safety", {}).get("out_of_lane_time", 0.0)),
                "centerline_cross_start_frame": centerline_cross_frame,
                "road_departure_start_frame": road_departure_frame,
                "stale_hard_rate": float(summary.get("perception_quality", {}).get("stale_hard_rate", 0.0)),
                "authority_gap_mean": float(
                    (summary.get("turn_bias") or {}).get("road_frame_lane_center_error_rmse", 0.0)
                ),
                "transfer_ratio_mean": float(
                    (summary.get("diagnostic_summary") or {}).get("transfer_ratio_mean", 0.0)
                ),
                "accel_p95_g": float(summary.get("comfort", {}).get("acceleration_p95_g", 0.0)),
                "jerk_p95_gps": float(summary.get("comfort", {}).get("jerk_p95_gps", 0.0)),
                "lateral_error_rmse": float(
                    (summary.get("path_tracking") or {}).get("lateral_error_rmse", 0.0)
                ),
                "speed_error_rmse": float(
                    (summary.get("speed_control") or {}).get("speed_error_rmse", 0.0)
                ),
                "recording_provenance": provenance,
                # V4: Signal chain metrics
                "signal_delay_frames": (
                    int(signal_chain["signal_delay_frames"])
                    if signal_chain.get("signal_delay_frames") is not None
                    else None
                ),
                "heading_zero_frames": int(signal_chain.get("heading_zero_total_frames", 0)),
                "rate_limit_active_frames": int(signal_chain.get("rate_limit_total_frames", 0)),
                # V4: Speed-curvature metrics
                "speed_at_curve_entry_mps": (
                    float(speed_curvature["speed_at_curve_entry"])
                    if speed_curvature.get("speed_at_curve_entry") is not None
                    else None
                ),
                "v_max_feasible_at_entry": (
                    float(speed_curvature["v_max_feasible_at_entry"])
                    if speed_curvature.get("v_max_feasible_at_entry") is not None
                    else None
                ),
                "decel_lead_time_frames": (
                    int(speed_curvature["decel_lead_time_frames"])
                    if speed_curvature.get("decel_lead_time_frames") is not None
                    else None
                ),
            }
            mpc_health = summary.get("mpc_health")
            if mpc_health and mpc_health.get("mpc_frames", 0) > 0:
                row["mpc_active_rate"] = mpc_health.get("mpc_rate")
                row["mpc_feasibility_rate"] = mpc_health.get("feasibility_rate")
                row["mpc_solve_p95_ms"] = mpc_health.get("solve_time_p95_ms")
                row["mpc_fallback_rate"] = mpc_health.get("fallback_rate")
            rows.append(row)
        except Exception as e:
            import traceback
            reason = f"{filename}: {type(e).__name__}: {e}"
            if first_failure_reason is None:
                first_failure_reason = reason
            app.logger.warning(f"Compare: skip - {reason}\n{traceback.format_exc()}")
            continue

    if not rows:
        err_msg = "No comparable recordings found."
        if first_failure_reason:
            err_msg += f" First failure: {first_failure_reason}"
        return jsonify({
            "error": err_msg,
            "baseline": baseline_name or (filenames[0] if filenames else ""),
            "rows": [],
            "analyze_to_failure": analyze_to_failure,
        }), 200

    baseline_row = None
    if baseline_name:
        baseline_row = next((r for r in rows if r["recording"] == baseline_name), None)
    if baseline_row is None:
        baseline_row = rows[0]

    baseline_metrics = {
        "overall_score": baseline_row["overall_score"],
        "safety_out_of_lane_events": baseline_row["safety_out_of_lane_events"],
        "safety_out_of_lane_time": baseline_row["safety_out_of_lane_time"],
        "centerline_cross_start_frame": baseline_row.get("centerline_cross_start_frame"),
        "road_departure_start_frame": baseline_row.get("road_departure_start_frame"),
        "stale_hard_rate": baseline_row["stale_hard_rate"],
        "authority_gap_mean": baseline_row["authority_gap_mean"],
        "transfer_ratio_mean": baseline_row["transfer_ratio_mean"],
        "accel_p95_g": baseline_row["accel_p95_g"],
        "jerk_p95_gps": baseline_row["jerk_p95_gps"],
        "lateral_error_rmse": baseline_row.get("lateral_error_rmse"),
        "speed_error_rmse": baseline_row.get("speed_error_rmse"),
        "signal_delay_frames": baseline_row.get("signal_delay_frames"),
        "heading_zero_frames": baseline_row.get("heading_zero_frames", 0),
        "rate_limit_active_frames": baseline_row.get("rate_limit_active_frames", 0),
        "speed_at_curve_entry_mps": baseline_row.get("speed_at_curve_entry_mps"),
        "v_max_feasible_at_entry": baseline_row.get("v_max_feasible_at_entry"),
        "decel_lead_time_frames": baseline_row.get("decel_lead_time_frames"),
    }

    def _safe_delta(row_val, base_val):
        if row_val is None or base_val is None:
            return None
        try:
            return float(row_val) - float(base_val)
        except (TypeError, ValueError):
            return None

    for row in rows:
        row["delta_vs_baseline"] = {
            metric: _safe_delta(row.get(metric), baseline_metrics.get(metric))
            for metric in baseline_metrics
        }

    return jsonify(
        {
            "baseline": baseline_row["recording"],
            "rows": rows,
            "analyze_to_failure": analyze_to_failure,
        }
    )


@app.route('/api/recording/<path:filename>/issues')
def get_recording_issues(filename):
    """Get detected issues in recording."""
    from flask import request
    from urllib.parse import unquote
    
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    
    # Get query parameter for analyze_to_failure
    analyze_to_failure = request.args.get('analyze_to_failure', 'false').lower() == 'true'
    
    try:
        issues_data = detect_issues(filepath, analyze_to_failure=analyze_to_failure)
        return jsonify(numpy_to_list(issues_data))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/recording/<path:filename>/diagnostics')
def get_recording_diagnostics(filename):
    """Get trajectory vs steering diagnostic analysis."""
    from flask import request
    from urllib.parse import unquote
    
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    
    # Get query parameter for analyze_to_failure
    analyze_to_failure = request.args.get('analyze_to_failure', 'false').lower() == 'true'
    curve_entry_start_distance_m = request.args.get('curve_entry_start_distance_m', None)
    curve_entry_window_distance_m = request.args.get('curve_entry_window_distance_m', None)
    try:
        curve_entry_start_distance_m = (
            float(curve_entry_start_distance_m)
            if curve_entry_start_distance_m is not None and curve_entry_start_distance_m != ''
            else None
        )
    except (TypeError, ValueError):
        curve_entry_start_distance_m = None
    try:
        curve_entry_window_distance_m = (
            float(curve_entry_window_distance_m)
            if curve_entry_window_distance_m is not None and curve_entry_window_distance_m != ''
            else None
        )
    except (TypeError, ValueError):
        curve_entry_window_distance_m = None
    
    try:
        diagnostics = analyze_trajectory_vs_steering(
            filepath,
            analyze_to_failure=analyze_to_failure,
            curve_entry_start_distance_m=curve_entry_start_distance_m,
            curve_entry_window_distance_m=curve_entry_window_distance_m,
        )
        return jsonify(numpy_to_list(diagnostics))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/layer-health')
def get_layer_health(filename):
    """Compute per-frame Perception / Trajectory / Control health scores (Phase 3)."""
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    try:
        from backend.layer_health import LayerHealthAnalyzer
        result = LayerHealthAnalyzer(filepath).compute()
        return jsonify(numpy_to_list(result))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/blame-trace')
def get_blame_trace(filename):
    """Backward blame trace from target_frame to originating layer (Phase 4)."""
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    try:
        target_frame = int(request.args.get('frame', 0))
        metric = request.args.get('metric', 'lateral_error')
        from backend.blame_tracer import BlameTracer
        result = BlameTracer(filepath).trace_blame(target_frame, metric)
        return jsonify(numpy_to_list(result))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/stale-propagation')
def get_stale_propagation(filename):
    """Find stale perception events and their downstream cascade (Phase 4)."""
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    try:
        from backend.blame_tracer import BlameTracer
        result = BlameTracer(filepath).find_stale_propagation()
        return jsonify(numpy_to_list(result))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/trajectory-degradation')
def get_trajectory_degradation(filename):
    """Find trajectory degradation events and their downstream control impact (Chain tab)."""
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    try:
        from backend.blame_tracer import BlameTracer
        result = BlameTracer(filepath).find_trajectory_degradation()
        return jsonify(numpy_to_list(result))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/triage-report')
def get_triage_report(filename):
    """Generate session-level triage report with pattern attribution and checklist (Phase 5)."""
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    try:
        from backend.triage_engine import TriageEngine
        result = TriageEngine(filepath).generate_triage()
        return jsonify(numpy_to_list(result))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/mpc-pipeline')
def get_mpc_pipeline(filename):
    """Phase 2.8 MPC pipeline diagnostic — 4-card report."""
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    try:
        from backend.mpc_pipeline import analyze_mpc_pipeline
        result = analyze_mpc_pipeline(filepath)
        if result is None:
            return jsonify({"has_mpc": False, "message": "PP-only recording — no MPC telemetry"})
        return jsonify(numpy_to_list(result))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/acc-pipeline')
def get_acc_pipeline(filename):
    """Step 5 ACC pipeline diagnostic — 4-card report."""
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    try:
        from backend.acc_pipeline import get_acc_pipeline_data
        result = get_acc_pipeline_data(filepath)
        if result is None:
            return jsonify({"has_acc": False, "message": "ACC inactive — acc_active_pct below threshold"})
        return jsonify(numpy_to_list(result))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/cadence-breakdown')
def get_cadence_breakdown(filename):
    """Wall-loop / wait_input / pipeline attribution + recommendations (cadence_breakdown_v1)."""
    from urllib.parse import unquote

    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    try:
        from cadence_breakdown import analyze_cadence

        severe_ms = float(request.args.get("severe_ms", 200))
        target_hz_raw = request.args.get("target_hz")
        target_hz_opt = float(target_hz_raw) if target_hz_raw not in (None, "") else None
        pre_failure_only = request.args.get("pre_failure_only", "false").lower() == "true"
        result = analyze_cadence(
            filepath,
            severe_ms=severe_ms,
            target_hz=target_hz_opt,
            pre_failure_only=pre_failure_only,
        )
        return jsonify(sanitize_non_finite_for_json(result))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/oscillation-attribution')
def get_oscillation_attribution(filename):
    """Lead–lag oscillation subtype + prioritized fix recommendations (PhilViz + CLI parity)."""
    from urllib.parse import unquote

    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    try:
        from oscillation_attribution import analyze_oscillation_attribution

        pre_failure_only = request.args.get("pre_failure_only", "true").lower() == "true"
        raw_hh = request.args.get("hill_highway", None)
        if raw_hh is None or str(raw_hh).strip().lower() in ("", "auto"):
            hill_override = None
        elif str(raw_hh).strip().lower() in ("true", "1", "yes", "on"):
            hill_override = True
        else:
            hill_override = False
        result = analyze_oscillation_attribution(
            filepath,
            pre_failure_only=pre_failure_only,
            hill_highway_override=hill_override,
        )
        return jsonify(numpy_to_list(result))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/grade-lateral')
def get_grade_lateral(filename):
    """Grade vs lateral bins (CLI parity with ``tools/analyze_grade_lateral.py``)."""
    from urllib.parse import unquote

    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    try:
        from grade_lateral_analysis import analyze_grade_lateral

        pre_failure_only = request.args.get("pre_failure_only", "true").lower() == "true"
        gt_raw = request.args.get("grade_threshold", "0.02")
        try:
            grade_threshold = float(gt_raw)
        except (TypeError, ValueError):
            grade_threshold = 0.02
        result = analyze_grade_lateral(
            filepath,
            pre_failure_only=pre_failure_only,
            grade_threshold=grade_threshold,
        )
        return jsonify(sanitize_non_finite_for_json(result))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/grade-lateral-flat-focus')
def get_grade_lateral_flat_focus(filename):
    """Flat grade bin + worst |lateral_error| frame ranges (CLI parity)."""
    from urllib.parse import unquote

    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    try:
        from analyze_grade_lateral_flat_focus import analyze_flat_focus

        gt_raw = request.args.get("grade_threshold", "0.02")
        try:
            grade_threshold = float(gt_raw)
        except (TypeError, ValueError):
            grade_threshold = 0.02
        af_raw = request.args.get("abs_focus_m", "0.25")
        try:
            abs_focus_m = float(af_raw)
        except (TypeError, ValueError):
            abs_focus_m = 0.25
        top_n_raw = request.args.get("top_n", "25")
        try:
            top_n = int(top_n_raw)
        except (TypeError, ValueError):
            top_n = 25
        result = analyze_flat_focus(
            filepath,
            grade_threshold=grade_threshold,
            abs_focus_m=abs_focus_m,
            top_n=max(1, top_n),
        )
        return jsonify(sanitize_non_finite_for_json(result))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/signal-chain/<path:recording>')
def get_signal_chain(recording):
    """Get signal chain diagnostic analysis for a recording."""
    from urllib.parse import unquote

    recording = unquote(recording)
    filepath = RECORDINGS_DIR / recording
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {recording}"}), 404

    failure_frame_param = request.args.get("failure_frame", None)
    failure_frame = None
    if failure_frame_param is not None and failure_frame_param != "":
        try:
            failure_frame = int(failure_frame_param)
        except (TypeError, ValueError):
            pass

    try:
        with h5py.File(filepath, "r") as f:
            result = analyze_signal_chain(f, failure_frame=failure_frame)
        return jsonify(numpy_to_list(result))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/speed-curvature/<path:recording>')
def get_speed_curvature(recording):
    """Get speed-curvature feasibility analysis for a recording."""
    from urllib.parse import unquote

    recording = unquote(recording)
    filepath = RECORDINGS_DIR / recording
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {recording}"}), 404

    failure_frame_param = request.args.get("failure_frame", None)
    failure_frame = None
    if failure_frame_param is not None and failure_frame_param != "":
        try:
            failure_frame = int(failure_frame_param)
        except (TypeError, ValueError):
            pass

    try:
        with h5py.File(filepath, "r") as f:
            result = analyze_speed_curvature(f, failure_frame=failure_frame)
        return jsonify(numpy_to_list(result))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/trajectory-layer-localization')
def get_trajectory_layer_localization(filename):
    """Get run-level trajectory layer/location localization summary."""
    from urllib.parse import unquote

    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404

    clip_limit_m_raw = request.args.get('clip_limit_m', '15.0')
    try:
        clip_limit_m = float(clip_limit_m_raw)
    except (TypeError, ValueError):
        clip_limit_m = 15.0

    try:
        summary = analyze_trajectory_layer_localization(filepath, clip_limit_m=clip_limit_m)
        return jsonify(numpy_to_list(summary))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/topdown-diagnostics')
def get_topdown_diagnostics(filename):
    """Return timing/projection diagnostics for top-down trajectory overlay trust."""
    from urllib.parse import unquote

    def _nearest_abs_deltas(reference_ts: np.ndarray, target_ts: np.ndarray) -> np.ndarray:
        if reference_ts.size == 0 or target_ts.size == 0:
            return np.array([], dtype=float)
        idx = np.searchsorted(target_ts, reference_ts, side='left')
        idx = np.clip(idx, 0, target_ts.size - 1)
        prev_idx = np.clip(idx - 1, 0, target_ts.size - 1)
        d1 = np.abs(reference_ts - target_ts[idx])
        d0 = np.abs(reference_ts - target_ts[prev_idx])
        return np.minimum(d0, d1)

    def _stats_ms(seconds: np.ndarray) -> dict:
        if seconds.size == 0:
            return {"count": 0, "mean_ms": None, "p95_ms": None, "max_ms": None}
        abs_ms = np.abs(seconds) * 1000.0
        return {
            "count": int(abs_ms.size),
            "mean_ms": float(np.mean(abs_ms)),
            "p95_ms": float(np.percentile(abs_ms, 95)),
            "max_ms": float(np.max(abs_ms)),
        }

    def _quality_from_p95(p95_ms: float | None) -> str:
        if p95_ms is None:
            return "unknown"
        if p95_ms <= 33.5:
            return "good"
        if p95_ms <= 66.5:
            return "warn"
        return "poor"

    def _nearest_indices(reference_ts: np.ndarray, target_ts: np.ndarray) -> np.ndarray:
        if reference_ts.size == 0 or target_ts.size == 0:
            return np.array([], dtype=int)
        idx = np.searchsorted(target_ts, reference_ts, side='left')
        idx = np.clip(idx, 0, target_ts.size - 1)
        prev_idx = np.clip(idx - 1, 0, target_ts.size - 1)
        d1 = np.abs(reference_ts - target_ts[idx])
        d0 = np.abs(reference_ts - target_ts[prev_idx])
        choose_prev = d0 <= d1
        return np.where(choose_prev, prev_idx, idx).astype(int)

    def _stats_signed(arr: np.ndarray) -> dict:
        if arr.size == 0:
            return {
                "count": 0,
                "mean": None,
                "p95_abs": None,
                "max_abs": None,
            }
        abs_arr = np.abs(arr)
        return {
            "count": int(arr.size),
            "mean": float(np.mean(arr)),
            "p95_abs": float(np.percentile(abs_arr, 95)),
            "max_abs": float(np.max(abs_arr)),
        }

    def _finite_stats(arr: np.ndarray) -> dict:
        if arr.size == 0:
            return {"count": 0, "valid_ratio": 0.0, "mean": None, "p95": None, "max": None}
        finite = np.isfinite(arr)
        valid = arr[finite]
        if valid.size == 0:
            return {"count": int(arr.size), "valid_ratio": 0.0, "mean": None, "p95": None, "max": None}
        abs_valid = np.abs(valid)
        return {
            "count": int(arr.size),
            "valid_ratio": float(np.mean(finite)),
            "mean": float(np.mean(valid)),
            "p95": float(np.percentile(valid, 95)),
            "max": float(np.max(abs_valid)),
        }

    def _parse_traj_xy(row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.array(row, dtype=float).reshape(-1)
        if arr.size < 3 or arr.size % 3 != 0:
            return np.array([], dtype=float), np.array([], dtype=float)
        arr = arr.reshape(-1, 3)
        x = arr[:, 0]
        y = arr[:, 1]
        finite = np.isfinite(x) & np.isfinite(y)
        if not np.any(finite):
            return np.array([], dtype=float), np.array([], dtype=float)
        return x[finite], y[finite]

    def _parse_oracle_xy(row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.array(row, dtype=float).reshape(-1)
        if arr.size < 2 or arr.size % 2 != 0:
            return np.array([], dtype=float), np.array([], dtype=float)
        arr = arr.reshape(-1, 2)
        x = arr[:, 0]
        y = arr[:, 1]
        finite = np.isfinite(x) & np.isfinite(y)
        if not np.any(finite):
            return np.array([], dtype=float), np.array([], dtype=float)
        return x[finite], y[finite]

    def _prepare_curve(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if x.size == 0 or y.size == 0:
            return np.array([], dtype=float), np.array([], dtype=float)
        finite = np.isfinite(x) & np.isfinite(y)
        if not np.any(finite):
            return np.array([], dtype=float), np.array([], dtype=float)
        x = x[finite]
        y = y[finite]
        order = np.argsort(y)
        y_sorted = y[order]
        x_sorted = x[order]
        y_unique, unique_idx = np.unique(y_sorted, return_index=True)
        x_unique = x_sorted[unique_idx]
        return y_unique, x_unique

    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404

    try:
        with h5py.File(filepath, 'r') as f:
            topdown_ts = (
                np.array(f['camera/topdown_timestamps'][:], dtype=float)
                if 'camera/topdown_timestamps' in f
                else np.array([], dtype=float)
            )
            topdown_frame_ids = (
                np.array(f['camera/topdown_frame_ids'][:], dtype=float)
                if 'camera/topdown_frame_ids' in f
                else np.array([], dtype=float)
            )
            trajectory_ts = (
                np.array(f['trajectory/timestamps'][:], dtype=float)
                if 'trajectory/timestamps' in f
                else np.array([], dtype=float)
            )
            unity_ts = (
                np.array(f['vehicle/unity_time'][:], dtype=float)
                if 'vehicle/unity_time' in f
                else np.array([], dtype=float)
            )

            dt_topdown_traj = _nearest_abs_deltas(topdown_ts, trajectory_ts)
            dt_topdown_unity = _nearest_abs_deltas(topdown_ts, unity_ts)
            stats_traj = _stats_ms(dt_topdown_traj)
            stats_unity = _stats_ms(dt_topdown_unity)
            nearest_traj_idx = _nearest_indices(topdown_ts, trajectory_ts)
            nearest_unity_idx = _nearest_indices(topdown_ts, unity_ts)
            td_idx = np.arange(topdown_ts.size, dtype=float)
            idx_delta_traj = (
                nearest_traj_idx.astype(float) - td_idx
                if nearest_traj_idx.size == topdown_ts.size
                else np.array([], dtype=float)
            )
            idx_delta_unity = (
                nearest_unity_idx.astype(float) - td_idx
                if nearest_unity_idx.size == topdown_ts.size
                else np.array([], dtype=float)
            )
            traj_period_ms = (
                float(np.median(np.diff(trajectory_ts)) * 1000.0)
                if trajectory_ts.size > 1
                else None
            )
            unity_period_ms = (
                float(np.median(np.diff(unity_ts)) * 1000.0)
                if unity_ts.size > 1
                else None
            )
            dt_topdown_traj_frames = (
                (np.abs(dt_topdown_traj) * 1000.0) / traj_period_ms
                if traj_period_ms and traj_period_ms > 1e-6
                else np.array([], dtype=float)
            )
            dt_topdown_unity_frames = (
                (np.abs(dt_topdown_unity) * 1000.0) / unity_period_ms
                if unity_period_ms and unity_period_ms > 1e-6
                else np.array([], dtype=float)
            )
            topdown_frame_id_step = (
                np.diff(topdown_frame_ids) if topdown_frame_ids.size > 1 else np.array([], dtype=float)
            )
            topdown_frame_id_monotonic_ratio = (
                float(np.mean(topdown_frame_id_step >= 0.0))
                if topdown_frame_id_step.size > 0
                else None
            )
            timestamp_domain_mismatch_suspected = (
                stats_traj["p95_ms"] is not None
                and stats_traj["p95_ms"] > 120.0
                and _stats_signed(idx_delta_traj)["p95_abs"] is not None
                and _stats_signed(idx_delta_traj)["p95_abs"] <= 3.0
            )

            # Consume-point lag metrics recorded by AV stack (if present).
            stream_front_unity_dt_ms = (
                np.array(f['vehicle/stream_front_unity_dt_ms'][:], dtype=float)
                if 'vehicle/stream_front_unity_dt_ms' in f
                else np.array([], dtype=float)
            )
            stream_topdown_unity_dt_ms = (
                np.array(f['vehicle/stream_topdown_unity_dt_ms'][:], dtype=float)
                if 'vehicle/stream_topdown_unity_dt_ms' in f
                else np.array([], dtype=float)
            )
            stream_topdown_front_dt_ms = (
                np.array(f['vehicle/stream_topdown_front_dt_ms'][:], dtype=float)
                if 'vehicle/stream_topdown_front_dt_ms' in f
                else np.array([], dtype=float)
            )
            stream_front_frame_id_delta = (
                np.array(f['vehicle/stream_front_frame_id_delta'][:], dtype=float)
                if 'vehicle/stream_front_frame_id_delta' in f
                else np.array([], dtype=float)
            )
            stream_topdown_frame_id_delta = (
                np.array(f['vehicle/stream_topdown_frame_id_delta'][:], dtype=float)
                if 'vehicle/stream_topdown_frame_id_delta' in f
                else np.array([], dtype=float)
            )
            stream_topdown_front_frame_id_delta = (
                np.array(f['vehicle/stream_topdown_front_frame_id_delta'][:], dtype=float)
                if 'vehicle/stream_topdown_front_frame_id_delta' in f
                else np.array([], dtype=float)
            )
            stream_front_latest_age_ms = (
                np.array(f['vehicle/stream_front_latest_age_ms'][:], dtype=float)
                if 'vehicle/stream_front_latest_age_ms' in f
                else np.array([], dtype=float)
            )
            stream_front_queue_depth = (
                np.array(f['vehicle/stream_front_queue_depth'][:], dtype=float)
                if 'vehicle/stream_front_queue_depth' in f
                else np.array([], dtype=float)
            )
            stream_front_drop_count = (
                np.array(f['vehicle/stream_front_drop_count'][:], dtype=float)
                if 'vehicle/stream_front_drop_count' in f
                else np.array([], dtype=float)
            )
            stream_front_decode_in_flight = (
                np.array(f['vehicle/stream_front_decode_in_flight'][:], dtype=float)
                if 'vehicle/stream_front_decode_in_flight' in f
                else np.array([], dtype=float)
            )
            stream_topdown_latest_age_ms = (
                np.array(f['vehicle/stream_topdown_latest_age_ms'][:], dtype=float)
                if 'vehicle/stream_topdown_latest_age_ms' in f
                else np.array([], dtype=float)
            )
            stream_topdown_queue_depth = (
                np.array(f['vehicle/stream_topdown_queue_depth'][:], dtype=float)
                if 'vehicle/stream_topdown_queue_depth' in f
                else np.array([], dtype=float)
            )
            stream_topdown_drop_count = (
                np.array(f['vehicle/stream_topdown_drop_count'][:], dtype=float)
                if 'vehicle/stream_topdown_drop_count' in f
                else np.array([], dtype=float)
            )
            stream_topdown_decode_in_flight = (
                np.array(f['vehicle/stream_topdown_decode_in_flight'][:], dtype=float)
                if 'vehicle/stream_topdown_decode_in_flight' in f
                else np.array([], dtype=float)
            )
            stream_front_timestamp_minus_realtime_ms = (
                np.array(f['vehicle/stream_front_timestamp_minus_realtime_ms'][:], dtype=float)
                if 'vehicle/stream_front_timestamp_minus_realtime_ms' in f
                else np.array([], dtype=float)
            )
            stream_topdown_timestamp_minus_realtime_ms = (
                np.array(f['vehicle/stream_topdown_timestamp_minus_realtime_ms'][:], dtype=float)
                if 'vehicle/stream_topdown_timestamp_minus_realtime_ms' in f
                else np.array([], dtype=float)
            )

            # Projection input availability (for calibrated render feasibility).
            projection_fields = [
                'vehicle/camera_pos_x',
                'vehicle/camera_pos_y',
                'vehicle/camera_pos_z',
                'vehicle/camera_forward_x',
                'vehicle/camera_forward_y',
                'vehicle/camera_forward_z',
                'vehicle/camera_field_of_view',
                'vehicle/camera_horizontal_fov',
            ]
            projection_availability = {}
            for key in projection_fields:
                if key not in f:
                    projection_availability[key] = 0.0
                    continue
                arr = np.array(f[key][:], dtype=float)
                projection_availability[key] = float(np.mean(np.isfinite(arr))) if arr.size > 0 else 0.0

            # Explicit top-down camera calibration fields (currently not recorded).
            topdown_projection_fields = [
                'vehicle/topdown_camera_pos_x',
                'vehicle/topdown_camera_pos_y',
                'vehicle/topdown_camera_pos_z',
                'vehicle/topdown_camera_forward_x',
                'vehicle/topdown_camera_forward_y',
                'vehicle/topdown_camera_forward_z',
                'vehicle/topdown_camera_orthographic_size',
                'vehicle/topdown_camera_field_of_view',
            ]
            missing_topdown_projection_fields = [k for k in topdown_projection_fields if k not in f]

            # Compute top-down projection sanity metrics when calibration exists.
            topdown_projection_availability = {}
            for key in topdown_projection_fields:
                if key not in f:
                    topdown_projection_availability[key] = 0.0
                    continue
                arr = np.array(f[key][:], dtype=float)
                finite = np.isfinite(arr)
                if arr.size == 0:
                    topdown_projection_availability[key] = 0.0
                elif key.endswith("orthographic_size") or key.endswith("field_of_view"):
                    topdown_projection_availability[key] = float(np.mean(finite & (arr > 0.0)))
                else:
                    topdown_projection_availability[key] = float(np.mean(finite))

            topdown_forward_y = (
                np.array(f['vehicle/topdown_camera_forward_y'][:], dtype=float)
                if 'vehicle/topdown_camera_forward_y' in f
                else np.array([], dtype=float)
            )
            topdown_ortho = (
                np.array(f['vehicle/topdown_camera_orthographic_size'][:], dtype=float)
                if 'vehicle/topdown_camera_orthographic_size' in f
                else np.array([], dtype=float)
            )
            # Recorder currently stores top-down images at 640x480.
            topdown_image_height_px = 480.0
            topdown_meters_per_pixel = (
                (2.0 * topdown_ortho) / topdown_image_height_px
                if topdown_ortho.size > 0
                else np.array([], dtype=float)
            )
            topdown_calibrated_projection_ready = (
                len(missing_topdown_projection_fields) == 0
                and topdown_ortho.size > 0
                and float(np.mean(np.isfinite(topdown_ortho) & (topdown_ortho > 0.0))) > 0.95
            )

            # Step-1 trajectory geometry instrumentation (display vs planner separation).
            trajectory_geometry = {
                "available": False,
                "frames_analyzed": 0,
                "frames_with_non_monotonic_y": 0,
                "frames_with_x_saturation": 0,
                "sat_point_ratio": None,
                "y_monotonic_breaks_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                "sat_points_per_frame_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                "first_point_ref_dx_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                "first_point_ref_dy_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                "first_point_ref_dist_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                "top_monotonic_break_frames": [],
                "top_saturation_frames": [],
            }
            if (
                "trajectory/trajectory_points" in f
                and "trajectory/reference_point_x" in f
                and "trajectory/reference_point_y" in f
            ):
                tp = f["trajectory/trajectory_points"]
                ref_x = np.array(f["trajectory/reference_point_x"][:], dtype=float)
                ref_y = np.array(f["trajectory/reference_point_y"][:], dtype=float)
                n = min(len(tp), ref_x.size, ref_y.size)
                breaks_arr = np.zeros(n, dtype=float)
                sat_arr = np.zeros(n, dtype=float)
                first_dx_arr = np.full(n, np.nan, dtype=float)
                first_dy_arr = np.full(n, np.nan, dtype=float)
                first_dist_arr = np.full(n, np.nan, dtype=float)
                total_points = 0
                total_sat_points = 0
                for i in range(n):
                    x, y = _parse_traj_xy(tp[i])
                    if x.size == 0:
                        continue
                    breaks = float(np.sum(np.diff(y) < -1e-6)) if y.size > 1 else 0.0
                    sat = float(np.sum(np.isclose(np.abs(x), 10.0, atol=1e-6)))
                    breaks_arr[i] = breaks
                    sat_arr[i] = sat
                    total_points += int(x.size)
                    total_sat_points += int(sat)
                    if np.isfinite(ref_x[i]) and np.isfinite(ref_y[i]):
                        dx = float(x[0] - ref_x[i])
                        dy = float(y[0] - ref_y[i])
                        first_dx_arr[i] = dx
                        first_dy_arr[i] = dy
                        first_dist_arr[i] = float(np.hypot(dx, dy))
                monotonic_rank = np.argsort(-breaks_arr)
                sat_rank = np.argsort(-sat_arr)
                top_breaks = []
                top_sat = []
                for idx in monotonic_rank[:5]:
                    if breaks_arr[idx] <= 0:
                        continue
                    top_breaks.append({"frame_idx": int(idx), "breaks": int(breaks_arr[idx])})
                for idx in sat_rank[:5]:
                    if sat_arr[idx] <= 0:
                        continue
                    top_sat.append({"frame_idx": int(idx), "sat_points": int(sat_arr[idx])})
                valid_first = np.isfinite(first_dx_arr) & np.isfinite(first_dy_arr) & np.isfinite(first_dist_arr)
                trajectory_geometry = {
                    "available": True,
                    "frames_analyzed": int(n),
                    "frames_with_non_monotonic_y": int(np.sum(breaks_arr > 0)),
                    "frames_with_x_saturation": int(np.sum(sat_arr > 0)),
                    "sat_point_ratio": (float(total_sat_points) / float(total_points)) if total_points > 0 else None,
                    "y_monotonic_breaks_stats": _stats_signed(breaks_arr),
                    "sat_points_per_frame_stats": _stats_signed(sat_arr),
                    "first_point_ref_dx_stats": _stats_signed(first_dx_arr[valid_first]),
                    "first_point_ref_dy_stats": _stats_signed(first_dy_arr[valid_first]),
                    "first_point_ref_dist_stats": _stats_signed(first_dist_arr[valid_first]),
                    "top_monotonic_break_frames": top_breaks,
                    "top_saturation_frames": top_sat,
                }

            # Source-isolation diagnostics: planner path vs serialized/augmented path.
            trajectory_source_isolation = {
                "available": False,
                "frames_analyzed": 0,
                "full_path_monotonic_breaks_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                "without_first_point_monotonic_breaks_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                "breaks_removed_by_dropping_first_point_ratio": None,
                "first_point_equals_reference_ratio": None,
                "first_point_y_greater_than_second_ratio": None,
                "x_saturation_ratio_without_first_point": None,
                "x_saturation_ratio_full_path": None,
                "reference_vs_lane_center_error_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                "planner_vs_oracle_gap_metrics": {
                    "frames_with_oracle_overlap": 0,
                    "gap_at_lookahead_8m_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                    "mean_lateral_gap_0_20m_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                    "mean_lateral_gap_20_50m_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                    "max_lateral_gap_0_h_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                    "integrated_abs_gap_0_h_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                },
                "generation_stage_diagnostics": {
                    "available_ratio": None,
                    "generated_by_fallback_ratio": None,
                    "x_clip_count_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                    "first_segment_y0_gt_y1_pre_ratio": None,
                    "first_segment_y0_gt_y1_post_ratio": None,
                    "inversion_introduced_after_conversion_ratio": None,
                    "used_provided_distance0_ratio": None,
                    "used_provided_distance1_ratio": None,
                    "used_provided_distance2_ratio": None,
                    "post_minus_pre_y0_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                    "post_minus_pre_y1_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                    "post_minus_pre_y2_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                    "preclip_x0_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                    "postclip_x0_stats": {"count": 0, "mean": None, "p95_abs": None, "max_abs": None},
                },
            }
            if (
                "trajectory/trajectory_points" in f
                and "trajectory/reference_point_x" in f
                and "trajectory/reference_point_y" in f
            ):
                tp = f["trajectory/trajectory_points"]
                ref_x = np.array(f["trajectory/reference_point_x"][:], dtype=float)
                ref_y = np.array(f["trajectory/reference_point_y"][:], dtype=float)
                # Optional centerline intent check when GT lane center is available.
                gt_center = (
                    np.array(f["ground_truth/lane_center_x"][:], dtype=float)
                    if "ground_truth/lane_center_x" in f
                    else np.array([], dtype=float)
                )
                n = min(len(tp), ref_x.size, ref_y.size)
                breaks_full = np.zeros(n, dtype=float)
                breaks_wo_first = np.zeros(n, dtype=float)
                first_eq_ref = np.zeros(n, dtype=float)
                first_y_gt_second = np.zeros(n, dtype=float)
                sat_full_points = 0
                sat_wo_first_points = 0
                full_points = 0
                wo_first_points = 0
                ref_center_err = np.full(n, np.nan, dtype=float)
                for i in range(n):
                    x, y = _parse_traj_xy(tp[i])
                    if x.size == 0:
                        continue
                    full_points += int(x.size)
                    sat_full_points += int(np.sum(np.isclose(np.abs(x), 10.0, atol=1e-6)))
                    if y.size > 1:
                        breaks_full[i] = float(np.sum(np.diff(y) < -1e-6))
                    if np.isfinite(ref_x[i]) and np.isfinite(ref_y[i]):
                        first_eq_ref[i] = 1.0 if (abs(x[0] - ref_x[i]) < 1e-6 and abs(y[0] - ref_y[i]) < 1e-6) else 0.0
                    if y.size > 1 and (y[0] > y[1]):
                        first_y_gt_second[i] = 1.0
                    if x.size > 1:
                        x2 = x[1:]
                        y2 = y[1:]
                        wo_first_points += int(x2.size)
                        sat_wo_first_points += int(np.sum(np.isclose(np.abs(x2), 10.0, atol=1e-6)))
                        if y2.size > 1:
                            breaks_wo_first[i] = float(np.sum(np.diff(y2) < -1e-6))
                    if gt_center.size > i and np.isfinite(gt_center[i]) and np.isfinite(ref_x[i]):
                        ref_center_err[i] = float(ref_x[i] - gt_center[i])
                removed_ratio = None
                full_break_sum = float(np.sum(breaks_full))
                if full_break_sum > 0:
                    removed_ratio = float((np.sum(breaks_full) - np.sum(breaks_wo_first)) / full_break_sum)
                valid_ref_center = np.isfinite(ref_center_err)
                gen_diag = trajectory_source_isolation["generation_stage_diagnostics"]
                if "trajectory/diag_available" in f:
                    diag_available = np.array(f["trajectory/diag_available"][:], dtype=float)
                    m = min(int(n), int(diag_available.size))
                    if m > 0:
                        valid_diag = np.isfinite(diag_available[:m])
                        if np.any(valid_diag):
                            gen_diag["available_ratio"] = float(np.mean(diag_available[:m][valid_diag] > 0.5))
                if "trajectory/diag_generated_by_fallback" in f:
                    diag_fb = np.array(f["trajectory/diag_generated_by_fallback"][:], dtype=float)
                    m = min(int(n), int(diag_fb.size))
                    if m > 0:
                        valid_fb = np.isfinite(diag_fb[:m])
                        if np.any(valid_fb):
                            gen_diag["generated_by_fallback_ratio"] = float(np.mean(diag_fb[:m][valid_fb] > 0.5))
                if "trajectory/diag_x_clip_count" in f:
                    clip = np.array(f["trajectory/diag_x_clip_count"][:], dtype=float)
                    m = min(int(n), int(clip.size))
                    if m > 0:
                        valid_clip = np.isfinite(clip[:m])
                        gen_diag["x_clip_count_stats"] = _stats_signed(clip[:m][valid_clip])
                if "trajectory/diag_first_segment_y0_gt_y1_pre" in f:
                    pre_inv = np.array(f["trajectory/diag_first_segment_y0_gt_y1_pre"][:], dtype=float)
                    m = min(int(n), int(pre_inv.size))
                    if m > 0:
                        valid_pre = np.isfinite(pre_inv[:m])
                        if np.any(valid_pre):
                            gen_diag["first_segment_y0_gt_y1_pre_ratio"] = float(np.mean(pre_inv[:m][valid_pre] > 0.5))
                if "trajectory/diag_first_segment_y0_gt_y1_post" in f:
                    post_inv = np.array(f["trajectory/diag_first_segment_y0_gt_y1_post"][:], dtype=float)
                    m = min(int(n), int(post_inv.size))
                    if m > 0:
                        valid_post = np.isfinite(post_inv[:m])
                        if np.any(valid_post):
                            gen_diag["first_segment_y0_gt_y1_post_ratio"] = float(np.mean(post_inv[:m][valid_post] > 0.5))
                if "trajectory/diag_inversion_introduced_after_conversion" in f:
                    intro = np.array(f["trajectory/diag_inversion_introduced_after_conversion"][:], dtype=float)
                    m = min(int(n), int(intro.size))
                    if m > 0:
                        valid_intro = np.isfinite(intro[:m])
                        if np.any(valid_intro):
                            gen_diag["inversion_introduced_after_conversion_ratio"] = float(np.mean(intro[:m][valid_intro] > 0.5))
                if "trajectory/diag_used_provided_distance0" in f:
                    used0 = np.array(f["trajectory/diag_used_provided_distance0"][:], dtype=float)
                    m = min(int(n), int(used0.size))
                    if m > 0:
                        valid0 = np.isfinite(used0[:m])
                        if np.any(valid0):
                            gen_diag["used_provided_distance0_ratio"] = float(np.mean(used0[:m][valid0] > 0.5))
                if "trajectory/diag_used_provided_distance1" in f:
                    used1 = np.array(f["trajectory/diag_used_provided_distance1"][:], dtype=float)
                    m = min(int(n), int(used1.size))
                    if m > 0:
                        valid1 = np.isfinite(used1[:m])
                        if np.any(valid1):
                            gen_diag["used_provided_distance1_ratio"] = float(np.mean(used1[:m][valid1] > 0.5))
                if "trajectory/diag_used_provided_distance2" in f:
                    used2 = np.array(f["trajectory/diag_used_provided_distance2"][:], dtype=float)
                    m = min(int(n), int(used2.size))
                    if m > 0:
                        valid2 = np.isfinite(used2[:m])
                        if np.any(valid2):
                            gen_diag["used_provided_distance2_ratio"] = float(np.mean(used2[:m][valid2] > 0.5))
                if "trajectory/diag_post_minus_pre_y0" in f:
                    delta0 = np.array(f["trajectory/diag_post_minus_pre_y0"][:], dtype=float)
                    m = min(int(n), int(delta0.size))
                    if m > 0:
                        valid_delta0 = np.isfinite(delta0[:m])
                        gen_diag["post_minus_pre_y0_stats"] = _stats_signed(delta0[:m][valid_delta0])
                if "trajectory/diag_post_minus_pre_y1" in f:
                    delta1 = np.array(f["trajectory/diag_post_minus_pre_y1"][:], dtype=float)
                    m = min(int(n), int(delta1.size))
                    if m > 0:
                        valid_delta1 = np.isfinite(delta1[:m])
                        gen_diag["post_minus_pre_y1_stats"] = _stats_signed(delta1[:m][valid_delta1])
                if "trajectory/diag_post_minus_pre_y2" in f:
                    delta2 = np.array(f["trajectory/diag_post_minus_pre_y2"][:], dtype=float)
                    m = min(int(n), int(delta2.size))
                    if m > 0:
                        valid_delta2 = np.isfinite(delta2[:m])
                        gen_diag["post_minus_pre_y2_stats"] = _stats_signed(delta2[:m][valid_delta2])
                if "trajectory/diag_preclip_x0" in f:
                    pre_x0 = np.array(f["trajectory/diag_preclip_x0"][:], dtype=float)
                    m = min(int(n), int(pre_x0.size))
                    if m > 0:
                        valid_pre_x0 = np.isfinite(pre_x0[:m])
                        gen_diag["preclip_x0_stats"] = _stats_signed(pre_x0[:m][valid_pre_x0])
                if "trajectory/diag_postclip_x0" in f:
                    post_x0 = np.array(f["trajectory/diag_postclip_x0"][:], dtype=float)
                    m = min(int(n), int(post_x0.size))
                    if m > 0:
                        valid_post_x0 = np.isfinite(post_x0[:m])
                        gen_diag["postclip_x0_stats"] = _stats_signed(post_x0[:m][valid_post_x0])

                # Planner-vs-oracle gap metrics across near/far/full horizons.
                oracle_gap_diag = trajectory_source_isolation["planner_vs_oracle_gap_metrics"]
                if "trajectory/oracle_points" in f:
                    oracle_ds = f["trajectory/oracle_points"]
                    n_oracle = min(int(n), int(len(oracle_ds)))
                    gap_8m = []
                    gap_0_20 = []
                    gap_20_50 = []
                    gap_max_0_h = []
                    gap_int_0_h = []
                    for i in range(n_oracle):
                        px, py = _parse_traj_xy(tp[i])
                        ox, oy = _parse_oracle_xy(oracle_ds[i])
                        if px.size < 2 or ox.size < 2:
                            continue
                        # Compare planner-only path (drop prepended reference point when present).
                        if (
                            np.isfinite(ref_x[i]) and np.isfinite(ref_y[i]) and
                            abs(px[0] - ref_x[i]) < 1e-6 and abs(py[0] - ref_y[i]) < 1e-6 and
                            px.size > 1
                        ):
                            px = px[1:]
                            py = py[1:]
                        p_y, p_x = _prepare_curve(px, py)
                        o_y, o_x = _prepare_curve(ox, oy)
                        if p_y.size < 2 or o_y.size < 2:
                            continue
                        y_min = max(float(p_y[0]), float(o_y[0]), 0.0)
                        y_max = min(float(p_y[-1]), float(o_y[-1]), 50.0)
                        if y_max <= y_min + 1e-6:
                            continue
                        ys = np.arange(y_min, y_max + 1e-6, 1.0, dtype=float)
                        if ys.size < 2:
                            ys = np.array([y_min, y_max], dtype=float)
                        p_interp = np.interp(ys, p_y, p_x)
                        o_interp = np.interp(ys, o_y, o_x)
                        g = p_interp - o_interp
                        abs_g = np.abs(g)
                        if y_min <= 8.0 <= y_max:
                            g8 = float(np.interp(8.0, ys, g))
                            gap_8m.append(g8)
                        near = (ys >= 0.0) & (ys <= 20.0)
                        if np.any(near):
                            gap_0_20.append(float(np.mean(abs_g[near])))
                        far = (ys >= 20.0) & (ys <= 50.0)
                        if np.any(far):
                            gap_20_50.append(float(np.mean(abs_g[far])))
                        gap_max_0_h.append(float(np.max(abs_g)))
                        # Trapezoidal integral of absolute lateral gap across overlap horizon.
                        gap_int_0_h.append(float(np.trapezoid(abs_g, ys)))
                    oracle_gap_diag = {
                        "frames_with_oracle_overlap": int(len(gap_max_0_h)),
                        "gap_at_lookahead_8m_stats": _stats_signed(np.array(gap_8m, dtype=float)),
                        "mean_lateral_gap_0_20m_stats": _stats_signed(np.array(gap_0_20, dtype=float)),
                        "mean_lateral_gap_20_50m_stats": _stats_signed(np.array(gap_20_50, dtype=float)),
                        "max_lateral_gap_0_h_stats": _stats_signed(np.array(gap_max_0_h, dtype=float)),
                        "integrated_abs_gap_0_h_stats": _stats_signed(np.array(gap_int_0_h, dtype=float)),
                    }
                trajectory_source_isolation = {
                    "available": True,
                    "frames_analyzed": int(n),
                    "full_path_monotonic_breaks_stats": _stats_signed(breaks_full),
                    "without_first_point_monotonic_breaks_stats": _stats_signed(breaks_wo_first),
                    "breaks_removed_by_dropping_first_point_ratio": removed_ratio,
                    "first_point_equals_reference_ratio": float(np.mean(first_eq_ref)) if n > 0 else None,
                    "first_point_y_greater_than_second_ratio": float(np.mean(first_y_gt_second)) if n > 0 else None,
                    "x_saturation_ratio_without_first_point": (float(sat_wo_first_points) / float(wo_first_points)) if wo_first_points > 0 else None,
                    "x_saturation_ratio_full_path": (float(sat_full_points) / float(full_points)) if full_points > 0 else None,
                    "reference_vs_lane_center_error_stats": _stats_signed(ref_center_err[valid_ref_center]),
                    "planner_vs_oracle_gap_metrics": oracle_gap_diag,
                    "generation_stage_diagnostics": gen_diag,
                }

            return jsonify(
                {
                    "topdown_frames": int(topdown_ts.size),
                    "trajectory_frames": int(trajectory_ts.size),
                    "unity_frames": int(unity_ts.size),
                    "dt_topdown_traj": stats_traj,
                    "dt_topdown_unity": stats_unity,
                    "dt_topdown_traj_frames": _finite_stats(dt_topdown_traj_frames),
                    "dt_topdown_unity_frames": _finite_stats(dt_topdown_unity_frames),
                    "topdown_traj_index_delta": _stats_signed(idx_delta_traj),
                    "topdown_unity_index_delta": _stats_signed(idx_delta_unity),
                    "topdown_frame_id_step_stats": _finite_stats(topdown_frame_id_step),
                    "topdown_frame_id_monotonic_ratio": topdown_frame_id_monotonic_ratio,
                    "trajectory_period_ms_median": traj_period_ms,
                    "unity_period_ms_median": unity_period_ms,
                    "timestamp_domain_mismatch_suspected": bool(timestamp_domain_mismatch_suspected),
                    "stream_front_unity_dt_ms_stats": _stats_signed(stream_front_unity_dt_ms),
                    "stream_topdown_unity_dt_ms_stats": _stats_signed(stream_topdown_unity_dt_ms),
                    "stream_topdown_front_dt_ms_stats": _stats_signed(stream_topdown_front_dt_ms),
                    "stream_front_frame_id_delta_stats": _stats_signed(stream_front_frame_id_delta),
                    "stream_topdown_frame_id_delta_stats": _stats_signed(stream_topdown_frame_id_delta),
                    "stream_topdown_front_frame_id_delta_stats": _stats_signed(stream_topdown_front_frame_id_delta),
                    "stream_front_latest_age_ms_stats": _stats_signed(stream_front_latest_age_ms),
                    "stream_front_queue_depth_stats": _stats_signed(stream_front_queue_depth),
                    "stream_front_drop_count_stats": _stats_signed(stream_front_drop_count),
                    "stream_front_decode_in_flight_stats": _stats_signed(stream_front_decode_in_flight),
                    "stream_topdown_latest_age_ms_stats": _stats_signed(stream_topdown_latest_age_ms),
                    "stream_topdown_queue_depth_stats": _stats_signed(stream_topdown_queue_depth),
                    "stream_topdown_drop_count_stats": _stats_signed(stream_topdown_drop_count),
                    "stream_topdown_decode_in_flight_stats": _stats_signed(stream_topdown_decode_in_flight),
                    "stream_front_timestamp_minus_realtime_ms_stats": _stats_signed(
                        stream_front_timestamp_minus_realtime_ms
                    ),
                    "stream_topdown_timestamp_minus_realtime_ms_stats": _stats_signed(
                        stream_topdown_timestamp_minus_realtime_ms
                    ),
                    "sync_quality": _quality_from_p95(stats_traj["p95_ms"]),
                    "projection_inputs_available_ratio": projection_availability,
                    "topdown_projection_fields_missing": missing_topdown_projection_fields,
                    "topdown_projection_inputs_available_ratio": topdown_projection_availability,
                    "topdown_forward_y_stats": _finite_stats(topdown_forward_y),
                    "topdown_orthographic_size_stats": _finite_stats(topdown_ortho),
                    "topdown_meters_per_pixel_stats": _finite_stats(topdown_meters_per_pixel),
                    "topdown_calibrated_projection_ready": bool(topdown_calibrated_projection_ready),
                    "trajectory_geometry_diagnostics": trajectory_geometry,
                    "trajectory_source_isolation": trajectory_source_isolation,
                }
            )
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/grade-diagnostics')
def get_grade_diagnostics(filename):
    """Return grade/pitch/roll diagnostics. Returns {has_grade: false} for pre-grade recordings."""
    from urllib.parse import unquote
    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404
    try:
        result = compute_grade_diagnostics(filepath)
        if result is None:
            return jsonify({"has_grade": False})
        return jsonify(result)
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/api/recording/<path:filename>/run-perception-questions', methods=['POST'])
def run_perception_questions(filename):
    """Run tools/analyze/analyze_perception_questions.py for a recording and return parsed results."""
    from urllib.parse import unquote

    filename = unquote(filename)
    filepath = RECORDINGS_DIR / filename
    if not filepath.exists():
        return jsonify({"error": f"Recording not found: {filename}"}), 404

    script_path = REPO_ROOT / "tools" / "analyze" / "analyze_perception_questions.py"
    if not script_path.exists():
        return jsonify({"error": f"Analyzer script not found: {script_path}"}), 500

    try:
        proc = subprocess.run(
            [sys.executable, str(script_path), str(filepath)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        combined_output = stdout if not stderr else f"{stdout}\n\n[stderr]\n{stderr}"

        question_results = {}
        for match in re.finditer(r"(?:✓|⚠️|❌)\s+Question\s+(\d+):\s+([A-Z]+)", stdout):
            question_results[f"q{match.group(1)}"] = match.group(2)
        # Q8 summary line format: "• Question 8 (diagnostic-only): Residual MAE ..."
        q8_match = re.search(r"Question 8 \(diagnostic-only\):\s*(.+)", stdout)
        if q8_match:
            question_results["q8"] = q8_match.group(1).strip()

        return jsonify(
            {
                "ok": proc.returncode == 0,
                "return_code": proc.returncode,
                "questions": question_results,
                "output": combined_output,
            }
        )
    except subprocess.TimeoutExpired:
        return jsonify({"error": "Perception questions analysis timed out after 240s"}), 504
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


# ──────────────────────────────────────────────────────────────────────────────
# Skills runner routes (PhilViz Skills page)
# Registered BEFORE the catch-all serve_static so /skills, /api/skills/* aren't
# swallowed by the static file handler.
# ──────────────────────────────────────────────────────────────────────────────

@app.route('/skills')
def skills_page():
    """Serve the Skills runner HTML page."""
    response = send_from_directory(Path(__file__).parent, 'skills.html')
    response.headers["Cache-Control"] = "no-store, max-age=0"
    return response


@app.route('/api/skills/list')
def api_skills_list():
    """Auto-discover available skills from .claude/commands/*.md."""
    return jsonify(skills_runner.list_skills())


@app.route('/api/skills/run', methods=['POST'])
def api_skills_run():
    """Spawn a `claude -p` subprocess for the given skill. Returns job_id."""
    data = request.get_json(silent=True) or {}
    skill = data.get("skill", "").strip()
    args = data.get("args", "")
    if not skill:
        return jsonify({"error": "missing 'skill' field"}), 400
    job_id = skills_runner.start_job(skill, args)
    if job_id is None:
        return jsonify({"error": f"unknown skill: {skill}"}), 404
    return jsonify({"job_id": job_id, "skill": skill})


@app.route('/api/skills/jobs')
def api_skills_jobs():
    """List recent jobs (most recent first, capped at 20)."""
    return jsonify(skills_runner.list_jobs(limit=20))


@app.route('/api/skills/stream/<job_id>')
def api_skills_stream(job_id):
    """SSE stream of subprocess output. Reconnect-safe via ?last=<index> query."""
    from flask import Response, stream_with_context
    last_index = request.args.get("last", "0")
    try:
        last_index = int(last_index)
    except ValueError:
        last_index = 0

    def generate():
        line_num = last_index
        for line in skills_runner.stream_output(job_id, last_index=last_index):
            line_num += 1
            safe = line.replace("\n", "\\n")
            yield f"id: {line_num}\ndata: {safe}\n\n"
        yield "event: done\ndata: \n\n"

    return Response(stream_with_context(generate()),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route('/api/skills/cancel/<job_id>', methods=['POST'])
def api_skills_cancel(job_id):
    """SIGTERM the subprocess for a running job."""
    ok = skills_runner.cancel_job(job_id)
    return jsonify({"cancelled": ok})


@app.route('/api/tracks/list')
def api_tracks_list():
    """List available track YAMLs, separated into base tracks and ACC scenarios."""
    repo = Path(__file__).resolve().parents[2]
    tracks_dir = repo / "tracks"
    base = sorted(p.stem for p in tracks_dir.glob("*.yml")) if tracks_dir.is_dir() else []
    scen_dir = tracks_dir / "scenarios"
    scenarios = sorted(p.stem for p in scen_dir.glob("*.yml")) if scen_dir.is_dir() else []
    return jsonify({"tracks": base, "scenarios": scenarios})


@app.route('/api/configs/list')
def api_configs_list():
    """List available config YAMLs in config/."""
    repo = Path(__file__).resolve().parents[2]
    config_dir = repo / "config"
    configs = sorted(p.stem for p in config_dir.glob("*.yaml")) if config_dir.is_dir() else []
    # Mark the default first
    default = "av_stack_config"
    return jsonify({"configs": configs, "default": default})


@app.route('/dashboards')
def dashboards_page():
    """Mobile-friendly nightly results dashboard."""
    response = send_from_directory(Path(__file__).parent, 'dashboards.html')
    response.headers["Cache-Control"] = "no-store, max-age=0"
    return response


@app.route('/tracks')
def tracks_page():
    """Standalone track / scenario browser + multi-select picker."""
    response = send_from_directory(Path(__file__).parent, 'tracks.html')
    response.headers["Cache-Control"] = "no-store, max-age=0"
    return response


@app.route('/api/dashboards/all')
def api_dashboards_all():
    """Combined sweep + acc-sweep + fix-tests for the dashboard page."""
    return jsonify({
        "sweep": dashboards.parse_sweep_status(),
        "acc_sweep": dashboards.parse_acc_sweep_status(),
        "fix_tests": dashboards.parse_fix_tests_status(),
        "suite_history": _suite_history_report(),
    })


def _suite_history_report():
    """data/reports/suite_history_report.json as written by tools/analyze/suite_history.py report (suite_history_v1)."""
    p = RECORDINGS_DIR.parent / "reports" / "suite_history_report.json"
    try:
        return json.loads(p.read_text())
    except FileNotFoundError:
        return {"error": "no report yet — run: python3 tools/analyze/suite_history.py report"}
    except Exception as exc:
        return {"error": str(exc)}


@app.route('/api/dashboards/suite-history')
def api_dashboards_suite_history():
    """Cross-track, over-time score history: per-track Δ vs the previous runs on the same scorer, flags, suite roll-up by day."""
    return jsonify(_suite_history_report())


@app.route('/api/dashboards/sweep')
def api_dashboards_sweep():
    return jsonify(dashboards.parse_sweep_status())


@app.route('/api/dashboards/acc-sweep')
def api_dashboards_acc_sweep():
    return jsonify(dashboards.parse_acc_sweep_status())


@app.route('/api/dashboards/fix-tests')
def api_dashboards_fix_tests():
    return jsonify(dashboards.parse_fix_tests_status())


@app.route('/api/tracks/with-metadata')
def api_tracks_with_metadata():
    """Tracks list + latest recording per track (best-effort filename match)."""
    return jsonify(dashboards.list_tracks_with_metadata())


@app.route('/api/sites/list')
def api_sites_list():
    """Return user-configurable site directory from ~/.philviz_sites.json.

    Creates a sensible default if the file doesn't exist yet — auto-detected
    services that were listening when this endpoint was first added (2026-05-02).
    """
    sites_path = Path.home() / ".philviz_sites.json"
    if not sites_path.is_file():
        default_sites = [
            {"name": "PhilViz Analysis", "url": "/", "icon": "🎬"},
            {"name": "PhilViz Skills", "url": "/skills", "icon": "⚡"},
            {"name": "EvenHub simulator", "url": "http://localhost:9903", "icon": "👓"},
            {"name": "Vite dev server", "url": "http://localhost:5177", "icon": "🛠"},
            {"name": "Ollama", "url": "http://localhost:11434", "icon": "🦙"},
        ]
        try:
            sites_path.write_text(json.dumps(default_sites, indent=2))
        except OSError:
            pass
        return jsonify(default_sites)
    try:
        return jsonify(json.loads(sites_path.read_text()))
    except (OSError, json.JSONDecodeError) as e:
        return jsonify({"error": f"failed to read {sites_path}: {e}"}), 500


@app.route('/<path:filename>')
def serve_static(filename):
    """Serve static files (JS, CSS)."""
    response = send_from_directory(Path(__file__).parent, filename)
    if filename.endswith((".js", ".css", ".html")):
        response.headers["Cache-Control"] = "no-store, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


if __name__ == '__main__':
    print(f"Starting debug visualizer server...")
    print(f"Recordings directory: {RECORDINGS_DIR}")
    print(f"Debug visualizations directory: {DEBUG_VIS_DIR}")
    print(f"Server running at http://localhost:5001")
    app.run(host='0.0.0.0', port=5001, debug=False)
