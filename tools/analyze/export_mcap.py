#!/usr/bin/env python3
"""Export an HDF5 recording to MCAP for Foxglove / Rerun (T-PHILVIZ-MCAP-EXPORT, 2026-11-03).

Buy the viewer, build the judgment: PhilViz keeps its backend (scorer parity, invariant lint, triage, suite ledger) and the
playback UI moves to a standard log container. Channels (JSON-schema encoded, one message per frame, all stamped on the
scorer's clock from backend/scoring_frames.py):

  /vehicle /control /ground_truth /trajectory /perception /unity_feedback   allow-listed scalar fields per HDF5 group
  /decisions          steering_owner · speed_owner · radar_gate · lane_source · lane_change_state   (the decision lanes, enum strings)
  /derived            scoring_time_s · lateral_error_scored_m · lateral_error_at_car_m · lateral_error_lookahead_m · out_of_lane
  /derived/labels     one message at t0: scoring_frames.labels()  (which field won each registry switch)
  /diagnostics/invariants   one message per invariant-lint finding at t0
  /diagnostics/issues       issue-detector dicts stamped at their frame   (--no-diagnostics skips both)
  /camera/front       foxglove.CompressedImage (JPEG) on the stored stride (non-placeholder frames)   (--no-images skips)

`build_channels(f)` needs only h5py/numpy and is what the tests exercise; `write_mcap()` needs the `mcap` package
(`python3 -m pip install mcap`) and fails with a clear message when it is absent.

    python3 tools/analyze/export_mcap.py <rec.h5> [-o out.mcap] [--all] [--no-images] [--no-diagnostics]
    python3 tools/analyze/export_mcap.py --latest
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "debug_visualizer"))

from backend import scoring_frames as sf  # noqa: E402

EXPORT_VERSION = "export_mcap_v1"
GROUPS = ("vehicle", "control", "ground_truth", "trajectory", "perception", "unity_feedback")
OWN_CADENCE_PREFIXES = ("camera/", "meta/")

# Default allow-list: what PhilViz charts today (chart presets + Control / Chain / Vehicle / GT cards). `--all` exports every
# 1-D dataset. When T-PHILVIZ-SIGNAL-REGISTRY-GATE lands this list is generated from the registry rows.
DEFAULT_FIELDS: Tuple[str, ...] = (
    # vehicle
    "vehicle/speed", "vehicle/unity_time", "vehicle/timestamps", "vehicle/steering_angle_actual", "vehicle/steering_input",
    "vehicle/max_steer_angle_deg_at_speed", "vehicle/heading_delta_deg", "vehicle/longitudinal_acceleration",
    "vehicle/brake_torque", "vehicle/motor_torque", "vehicle/brake_accel_applied_mps2",   # actuator input (÷5000) and applied decel (2026-11-04)
    "control/longitudinal_accel_tracking_measured_mps2",                                   # what the accel-tracking PID compared against (2026-11-04)
    "control/longitudinal_speed_loop_accel_mps2", "control/reference_accel_mps2",         # outer speed loop + planner accel received (2026-11-07)
    "control/profile_posted_limit_mps",                                                   # posted-limit ceiling at the car (2026-11-08)
    "vehicle/throttle_effective", "vehicle/speed_clamp_active", "vehicle/speed_clamp_cut_mps",   # plant audit: Unity band/slew + hard clamp (2026-11-08 player)
    "vehicle/wheel_forward_slip", "vehicle/tyre_substeps",                                       # tyre limit cycle / substep arm (2026-11-08)
    "vehicle/acc_active", "vehicle/acc_state_code", "vehicle/radar_fwd_distance_m", "vehicle/radar_fwd_candidate_present",
    "vehicle/radar_fwd_reject_reason", "vehicle/acc_lead_speed_estimate_mps", "vehicle/lead_collision_detected",
    "vehicle/position", "vehicle/rotation", "vehicle/velocity", "vehicle/angular_velocity",
    # control
    "control/steering", "control/steering_before_limits", "control/steering_pre_rate_limit", "control/steering_post_rate_limit",
    "control/steering_post_jerk_limit", "control/steering_post_hard_clip", "control/throttle", "control/brake",
    "control/lateral_error", "control/heading_error", "control/regime", "control/regime_blend_weight", "control/stanley_active",
    "control/mpc_fallback_active", "control/speed_owner_binding", "control/mpc_gt_cross_track_road_frame_at_car_m",
    "control/mpc_gt_cross_track_lookahead_m", "control/path_curvature_input", "control/curvature_primary_abs",
    "control/curvature_map_abs", "control/steering_rate_limit_after_floor", "control/steering_jerk_limit_effective",
    "control/longitudinal_jerk_capped", "control/acc_accel_cmd_raw", "control/reference_lookahead_owner_commit_phase_progress",
    # ground truth
    "ground_truth/path_curvature", "ground_truth/lane_center_x", "ground_truth/lane_center_x_at_car",
    "ground_truth/left_lane_line_x", "ground_truth/right_lane_line_x",
    "ground_truth/selected_lane_cross_track_road_frame_at_car", "ground_truth/selected_lane_index", "ground_truth/ego_lane_index",
    # trajectory
    "trajectory/reference_point_curvature", "trajectory/reference_point_curvature_preview", "trajectory/target_speed",
    "trajectory/reference_x", "trajectory/lookahead_distance",
    # perception
    "perception/confidence", "perception/lanes_detected", "perception/stale",
    # unity feedback
    "unity_feedback/actual_steering_applied", "unity_feedback/actual_throttle_applied", "unity_feedback/actual_brake_applied",
)


# ── helpers ────────────────────────────────────────────────────────────────────────────────────────────────────
def _json_value(a: np.ndarray, i: int):
    """One frame of a dataset as a JSON-safe value (NaN → None, bytes → str, vectors → list)."""
    v = a[i]
    if isinstance(v, (bytes, np.bytes_)):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray):
        return [None if (isinstance(x, (float, np.floating)) and not np.isfinite(x)) else (x.item() if hasattr(x, "item") else x) for x in v.tolist()] if v.dtype.kind in "fiub" else v.tolist()
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    return v if isinstance(v, (str, type(None))) else str(v)


def _schema_type(ds: h5py.Dataset) -> Dict[str, Any]:
    k = ds.dtype.kind
    if ds.ndim == 2:
        return {"type": ["array", "null"], "items": {"type": "number"}}
    if k == "b":
        return {"type": "boolean"}
    if k in "iu":
        return {"type": "integer"}
    if k == "f":
        return {"type": ["number", "null"]}
    return {"type": ["string", "null"]}


def list_fields(f: h5py.File, all_fields: bool = False) -> List[str]:
    names: List[str] = []
    f.visititems(lambda n, o: names.append(n) if isinstance(o, h5py.Dataset) else None)
    n_frames = sf.frame_count(f)
    out = []
    for n in names:
        if not n.startswith(GROUPS) or n.startswith(OWN_CADENCE_PREFIXES):
            continue
        ds = f[n]
        if ds.ndim not in (1, 2) or len(ds) != n_frames or (ds.ndim == 2 and ds.shape[1] > 16):
            continue
        if all_fields or n in DEFAULT_FIELDS:
            out.append(n)
    return out


def _owner_lanes(f: h5py.File, n: int) -> Dict[str, List[str]]:
    """The four decision lanes as per-frame enum strings (DECISION-STRIP backend payload)."""
    def arr(k, default=None):
        if k not in f:
            return None
        try:
            return np.asarray(f[k][:n])
        except Exception:
            return None
    stanley = arr("control/stanley_active"); regime = arr("control/regime"); fb = arr("control/mpc_fallback_active")
    blend = arr("control/regime_blend_weight"); speed = arr("vehicle/speed")
    steering_owner = []
    for i in range(n):
        if stanley is not None and float(stanley[i]) > 0.5:
            steering_owner.append("stanley_low_speed" if speed is not None and float(speed[i]) < 2.0 else "stanley")
        elif fb is not None and float(fb[i]) > 0.5:
            steering_owner.append("pp_fallback")
        elif blend is not None and 0.0 < float(blend[i]) < 1.0:
            steering_owner.append("lmpc_blend")
        else:
            steering_owner.append("lmpc")
    so = arr("control/speed_owner_binding")
    speed_owner = [(_json_value(so, i) or "unknown") for i in range(n)] if so is not None else ["unrecorded"] * n
    act = arr("vehicle/acc_active"); rej = arr("vehicle/radar_fwd_reject_reason"); cand = arr("vehicle/radar_fwd_candidate_present")
    radar_gate = []
    for i in range(n):
        if act is not None and float(act[i]) > 0.5:
            radar_gate.append("accepted")
        elif cand is not None and float(cand[i]) < 0.5:
            radar_gate.append("no_candidate")
        elif rej is not None:
            radar_gate.append(_json_value(rej, i) or "rejected")
        else:
            radar_gate.append("unrecorded")
    src = arr("ground_truth/lane_selection_source")
    lane_source = [(_json_value(src, i) or "unknown") for i in range(n)] if src is not None else ["unrecorded"] * n
    # T-CAP-MULTILANE-HIGHWAY Phase 3 (2026-11-12): the behaviour layer's lane-change state (keep | prepare | changing | abort | cooldown).
    lcs = arr("control/lane_change_state")
    lane_change_state = [(_json_value(lcs, i) or "off") for i in range(n)] if lcs is not None else ["unrecorded"] * n
    return {"steering_owner": steering_owner, "speed_owner": speed_owner, "radar_gate": radar_gate, "lane_source": lane_source,
            "lane_change_state": lane_change_state}


# ── channel assembly (no mcap dependency) ───────────────────────────────────────────────────────────────────────
MAX_IMAGE_HZ_DEFAULT = 2.0   # full-rate goldens carry ~21 images/s; a viewer needs ~2/s (nightly recordings are already 1:22)


def build_channels(f: h5py.File, *, all_fields: bool = False, images: bool = True, diagnostics: bool = True,
                   recording_path: Optional[Path] = None, max_image_hz: float = MAX_IMAGE_HZ_DEFAULT) -> Dict[str, Any]:
    """Return {"t_ns": int64[n], "channels": {topic: {"schema": {...}, "messages": [(t_ns, dict), ...]}}, "meta": {...}}."""
    res = sf.resolve(f)
    n = int(res["n"])
    t = np.asarray(res["timestamps"], dtype=float)
    if t.size != n or not np.all(np.isfinite(t)):
        raise ValueError("scored clock unavailable or non-finite — run lint_recording_invariants.py first")
    bumped = 0
    t_ns = np.empty(n, dtype=np.int64)
    last = -1
    for i in range(n):
        v = int(round(t[i] * 1e9))
        if v <= last:
            v = last + 1; bumped += 1
        t_ns[i] = v; last = v
    channels: Dict[str, Any] = {}

    fields = list_fields(f, all_fields=all_fields)
    for group in GROUPS:
        gf = [x for x in fields if x.startswith(group + "/")]
        if not gf:
            continue
        arrays = {x: f[x][:n] for x in gf}
        props = {x.split("/", 1)[1]: _schema_type(f[x]) for x in gf}
        msgs = []
        for i in range(n):
            msgs.append((int(t_ns[i]), {k.split("/", 1)[1]: _json_value(a, i) for k, a in arrays.items()}))
        channels[f"/{group}"] = {"schema": {"type": "object", "properties": props, "title": group}, "messages": msgs}

    lanes = _owner_lanes(f, n)
    channels["/decisions"] = {
        "schema": {"type": "object", "title": "decisions", "properties": {k: {"type": "string"} for k in lanes}},
        "messages": [(int(t_ns[i]), {k: lanes[k][i] for k in lanes}) for i in range(n)],
    }

    le = np.asarray(res["lateral_error"], dtype=float); la = res.get("lateral_error_at_car"); ll = res.get("lateral_error_lookahead")
    ool = res.get("out_of_lane_mask"); ts = np.asarray(res["time_s"], dtype=float)
    def fv(a, i):
        if a is None:
            return None
        x = float(np.asarray(a)[i]); return None if not np.isfinite(x) else x
    channels["/derived"] = {
        "schema": {"type": "object", "title": "derived", "properties": {
            "scoring_time_s": {"type": "number"}, "lateral_error_scored_m": {"type": ["number", "null"]},
            "lateral_error_at_car_m": {"type": ["number", "null"]}, "lateral_error_lookahead_m": {"type": ["number", "null"]},
            "out_of_lane": {"type": "boolean"}}},
        "messages": [(int(t_ns[i]), {"scoring_time_s": float(ts[i]), "lateral_error_scored_m": fv(le, i), "lateral_error_at_car_m": fv(la, i),
                                     "lateral_error_lookahead_m": fv(ll, i),
                                     "out_of_lane": bool(np.asarray(ool)[i]) if ool is not None else False}) for i in range(n)],
    }
    channels["/derived/labels"] = {"schema": {"type": "object", "title": "scoring_frame_labels"},
                                   "messages": [(int(t_ns[0]), json.loads(json.dumps(sf.labels(res), default=str)))]}

    if diagnostics:
        try:
            from backend import invariant_lint as il
            rep = il.lint(f)
            channels["/diagnostics/invariants"] = {
                "schema": {"type": "object", "title": "invariant_finding"},
                "messages": [(int(t_ns[0]), json.loads(json.dumps(x, default=str))) for x in rep["findings"]]}
        except Exception as exc:  # the export must not die on a lint failure; say so in the stream
            channels["/diagnostics/invariants"] = {"schema": {"type": "object", "title": "invariant_finding"},
                                                   "messages": [(int(t_ns[0]), {"id": "lint_error", "severity": "FAIL", "detail": str(exc)})]}
        try:
            from backend.issue_detector import detect_issues
            issues = detect_issues(f) if recording_path is None else detect_issues(recording_path)
            if isinstance(issues, dict):
                issues = issues.get("issues", [])
            msgs = []
            for it in issues or []:
                fr = it.get("frame", it.get("frame_index", 0)) if isinstance(it, dict) else 0
                fr = int(min(max(int(fr or 0), 0), n - 1))
                msgs.append((int(t_ns[fr]), json.loads(json.dumps(it, default=str))))
            channels["/diagnostics/issues"] = {"schema": {"type": "object", "title": "issue"}, "messages": msgs}
        except Exception as exc:
            channels["/diagnostics/issues"] = {"schema": {"type": "object", "title": "issue"},
                                               "messages": [(int(t_ns[0]), {"type": "issue_detector_error", "detail": str(exc)})]}

    n_images = 0
    if images and "camera/images" in f:
        try:
            import cv2
            imgs = f["camera/images"]
            placeholder = np.asarray(f["camera/image_is_placeholder"][:n]) if "camera/image_is_placeholder" in f else np.zeros(n, bool)
            real = np.flatnonzero(~placeholder[: min(n, len(imgs))])
            span_s = max(float(t[-1] - t[0]), 1e-6)
            stride = max(1, int(np.ceil(real.size / (span_s * max_image_hz)))) if max_image_hz > 0 else 1
            keep = set(real[::stride].tolist())
            msgs = []
            for i in range(min(n, len(imgs))):
                if i not in keep:
                    continue
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.asarray(imgs[i]), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if not ok:
                    continue
                sec, nsec = divmod(int(t_ns[i]), 1_000_000_000)
                msgs.append((int(t_ns[i]), {"timestamp": {"sec": sec, "nsec": nsec}, "frame_id": "camera_front",
                                            "data": base64.b64encode(buf.tobytes()).decode("ascii"), "format": "jpeg"}))
            n_images = len(msgs)
            channels["/camera/front"] = {"schema": {"title": "foxglove.CompressedImage", "type": "object", "properties": {
                "timestamp": {"type": "object", "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}},
                "frame_id": {"type": "string"}, "data": {"type": "string", "contentEncoding": "base64"}, "format": {"type": "string"}}},
                "messages": msgs}
        except Exception as exc:
            channels["/camera/front"] = {"schema": {"title": "foxglove.CompressedImage", "type": "object"},
                                         "messages": [(int(t_ns[0]), {"error": str(exc)})]}

    meta: Dict[str, Any] = {"export_version": EXPORT_VERSION, "n_frames": n, "clock_bumped": bumped,
                            "time_base": res.get("time_base"), "time_base_field": res.get("time_base_field"),
                            "lateral_error_frame": res.get("lateral_error_frame"), "fields": len(fields), "images": n_images}
    try:
        md = json.loads(f.attrs["metadata"]) if "metadata" in f.attrs else {}
        meta["provenance"] = md.get("recording_provenance") or {}
    except Exception:
        meta["provenance"] = {}
    if "meta/runtime_config_json" in f:
        try:
            raw = f["meta/runtime_config_json"][0]
            meta["runtime_config_json"] = raw.decode() if isinstance(raw, bytes) else str(raw)
        except Exception:
            pass
    return {"t_ns": t_ns, "channels": channels, "meta": meta}


# ── MCAP writing (needs the mcap package) ───────────────────────────────────────────────────────────────────────
def write_mcap(bundle: Dict[str, Any], out_path: Path) -> Dict[str, Any]:
    try:
        from mcap.writer import Writer  # type: ignore
    except ImportError as exc:  # pragma: no cover - exercised only without the package
        raise SystemExit("the `mcap` package is not installed — run: python3 -m pip install mcap") from exc
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); n_msgs = 0
    with out_path.open("wb") as fh:
        w = Writer(fh)
        w.start(profile="", library=f"av-stack {EXPORT_VERSION}")
        for topic, ch in bundle["channels"].items():
            sid = w.register_schema(name=ch["schema"].get("title", topic.strip("/")), encoding="jsonschema",
                                    data=json.dumps(ch["schema"]).encode("utf-8"))
            cid = w.register_channel(topic=topic, message_encoding="json", schema_id=sid)
            for seq, (ts, msg) in enumerate(ch["messages"]):
                w.add_message(channel_id=cid, log_time=int(ts), publish_time=int(ts), sequence=seq,
                              data=json.dumps(msg, separators=(",", ":"), default=str).encode("utf-8"))
                n_msgs += 1
        meta = dict(bundle["meta"]); cfg = meta.pop("runtime_config_json", None)
        w.add_metadata("recording", {k: json.dumps(v) if not isinstance(v, str) else v for k, v in meta.items()})
        if cfg:
            w.add_attachment(create_time=int(bundle["t_ns"][0]), log_time=int(bundle["t_ns"][0]), name="runtime_config.json",
                             media_type="application/json", data=cfg.encode("utf-8"))
        w.finish()
    return {"path": str(out_path), "messages": n_msgs, "channels": len(bundle["channels"]), "seconds": round(time.time() - t0, 2),
            "bytes": out_path.stat().st_size}


def export(recording: Path, out_path: Optional[Path] = None, *, all_fields: bool = False, images: bool = True,
           diagnostics: bool = True, max_image_hz: float = MAX_IMAGE_HZ_DEFAULT) -> Dict[str, Any]:
    recording = Path(recording)
    out_path = Path(out_path) if out_path else REPO_ROOT / "data" / "exports" / (recording.stem + ".mcap")
    with h5py.File(recording, "r") as f:
        bundle = build_channels(f, all_fields=all_fields, images=images, diagnostics=diagnostics, recording_path=recording,
                                max_image_hz=max_image_hz)
    info = write_mcap(bundle, out_path)
    info.update({k: bundle["meta"][k] for k in ("n_frames", "clock_bumped", "time_base", "lateral_error_frame", "fields", "images")})
    return info


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recording", nargs="?")
    ap.add_argument("--latest", action="store_true")
    ap.add_argument("-o", "--out")
    ap.add_argument("--all", action="store_true", help="export every 1-D dataset, not the PhilViz allow-list")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--no-diagnostics", action="store_true")
    ap.add_argument("--image-hz", type=float, default=MAX_IMAGE_HZ_DEFAULT, help="cap exported camera frames per second (0 = all)")
    a = ap.parse_args(argv)
    if a.latest or not a.recording:
        recs = sorted((REPO_ROOT / "data" / "recordings").glob("recording_*.h5"), key=lambda p: p.stat().st_mtime)
        if not recs:
            sys.exit("no recordings")
        rec = recs[-1]
    else:
        rec = Path(a.recording)
    info = export(rec, Path(a.out) if a.out else None, all_fields=a.all, images=not a.no_images, diagnostics=not a.no_diagnostics,
                  max_image_hz=a.image_hz)
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
