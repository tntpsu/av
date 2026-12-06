#!/usr/bin/env python3
"""Replay the segmentation decoder offline on a recording's REAL camera frames (T-PERC-LANE-ASSIGNMENT, 2026-12-03).

For every non-placeholder camera frame: run the production segmentation model once, decode the same mask with each `perception.lane_assignment`
rule (`class_median` = legacy, `nearest_pair`), convert the lines to vehicle metres the way the orchestrator's two-line path does (the lookahead
row, the ground-truth lookahead distance, Unity's horizontal FOV, no distance scaling for segmentation) and compare with the ground-truth lane
lines. Also prints what the legacy single-line path would read (its fixed row 350) — the maker of the "7 m lane" on multi-lane roads.

    python3 tools/analyze/segmentation_decoder_replay.py <rec.h5> [--max-frames N] [--json out.json]

No Unity. The model runs on the device the config names (MPS on Apple Silicon). The oracle for the decoder A/B: a rule that pairs the ego lane on
multi-lane recordings and reproduces the legacy pair on single-lane ones within a few centimetres is ready for a Unity A/B.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from perception.inference import LaneDetectionInference                    # noqa: E402
from perception.lookahead_row import lookahead_row_px                     # noqa: E402
import math                                                                # noqa: E402
from trajectory.models.trajectory_planner import RuleBasedTrajectoryPlanner   # noqa: E402

CHECKPOINT = REPO / "data" / "segmentation_dataset" / "checkpoints" / "segnet_best.pt"
RULES = ("class_median", "nearest_pair")


def _snapshot(f):
    try:
        raw = f["meta/runtime_config_json"][0]
        return json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
    except Exception:
        return {}


def build_detector(cfg: dict) -> LaneDetectionInference:
    pc = cfg.get("perception", {}) or {}
    size = pc.get("segmentation_input_size", [256, 512])
    return LaneDetectionInference(model_path=None, use_gpu=bool(pc.get("use_gpu", True)), prefer_mps=bool(pc.get("prefer_mps", True)), fallback_to_cv=False,
                                  segmentation_model_path=str(CHECKPOINT), segmentation_mode=True, segmentation_input_size=(int(size[0]), int(size[1])),
                                  segmentation_fit_min_row_ratio=float(pc.get("segmentation_fit_min_row_ratio", 0.45)),
                                  segmentation_fit_max_row_ratio=float(pc.get("segmentation_fit_max_row_ratio", 0.75)),
                                  segmentation_ransac_enabled=bool(pc.get("segmentation_ransac_enabled", False)),
                                  segmentation_ransac_residual_px=float(pc.get("segmentation_ransac_residual_px", 6.0)),
                                  segmentation_ransac_min_inliers=int(pc.get("segmentation_ransac_min_inliers", 10)),
                                  segmentation_ransac_max_trials=int(pc.get("segmentation_ransac_max_trials", 40)))


def replay(path: str, max_frames: int = 0) -> dict:
    cfg = yaml.safe_load(open(REPO / "config" / "av_stack_config.yaml"))
    with h5py.File(path, "r") as f:
        snap = _snapshot(f)
        for k in ("perception", "trajectory"):
            if isinstance(snap.get(k), dict):
                cfg.setdefault(k, {}).update({kk: vv for kk, vv in snap[k].items() if vv is not None})
        tc = cfg.get("trajectory", {})
        planner = RuleBasedTrajectoryPlanner(lookahead_distance=float(tc.get("lookahead_distance", 8.0)), image_width=640.0, image_height=480.0,
                                    camera_fov=float(tc.get("camera_fov", 75.0)), distance_scaling_factor=float(tc.get("distance_scaling_factor", 0.875)))
        det = build_detector(cfg)
        imgs = f["camera/images"]; ph = np.asarray(f["camera/image_is_placeholder"][...]) > 0.5 if "camera/image_is_placeholder" in f else np.zeros(imgs.shape[0], bool)
        # camera row i is vehicle row i (their timestamps agree to the millisecond); camera/frame_ids is Unity's frame COUNTER, not an index
        n = f["vehicle/speed"].shape[0]
        gtl = np.asarray(f["ground_truth/left_lane_line_x"][...], dtype=float); gtr = np.asarray(f["ground_truth/right_lane_line_x"][...], dtype=float)
        # the production row: the camera model's row of the road point D ahead (perception.lookahead_row_source camera_model; tools/analyze/lookahead_row_replay.py)
        vfov = np.asarray(f["vehicle/camera_field_of_view"][...], dtype=float) if "vehicle/camera_field_of_view" in f else np.full(n, np.nan)
        mount = np.asarray(f["vehicle/camera_pos_y"][...], dtype=float) if "vehicle/camera_pos_y" in f else np.full(n, np.nan)
        quat = np.asarray(f["vehicle/rotation"][...], dtype=float) if "vehicle/rotation" in f else None
        grade = np.asarray(f["vehicle/road_grade"][...], dtype=float) if "vehicle/road_grade" in f else np.zeros(n)
        ride = float((cfg.get("perception", {}) or {}).get("vehicle_ride_height_m", 0.797) or 0.797)
        def model_row(fr, D):
            if quat is None or not (np.isfinite(vfov[fr]) and np.isfinite(mount[fr])): return None
            q = quat[fr]; pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q[1] * q[2] - q[3] * q[0]))))
            return lookahead_row_px(D, 480.0, float(vfov[fr]), float(mount[fr]) + ride, pitch - math.atan(float(grade[fr]) if np.isfinite(grade[fr]) else 0.0))
        fov = np.asarray(f["vehicle/camera_horizontal_fov"][...], dtype=float) if "vehicle/camera_horizontal_fov" in f else np.full(n, np.nan)
        dist = np.asarray(f["vehicle/ground_truth_lookahead_distance"][...], dtype=float) if "vehicle/ground_truth_lookahead_distance" in f else np.full(n, 6.0)
        recL = np.asarray(f["perception/left_lane_line_x"][...], dtype=float) if "perception/left_lane_line_x" in f else None
        recR = np.asarray(f["perception/right_lane_line_x"][...], dtype=float) if "perception/right_lane_line_x" in f else None
        sel = np.asarray(f["ground_truth/selected_lane_index"][...]) if "ground_truth/selected_lane_index" in f else np.zeros(n, int)
        lane_w = np.asarray(f["ground_truth/lane_width_m"][...], dtype=float) if "ground_truth/lane_width_m" in f else np.full(n, 3.6)   # the lane model's width
        real = [i for i in range(imgs.shape[0]) if not ph[i]]
        if max_frames and len(real) > max_frames:
            real = real[:: max(1, len(real) // max_frames)][:max_frames]
        rows = []
        for i in real:
            fr = min(i, n - 1)
            img = np.asarray(imgs[i]); img = cv2.imdecode(img, cv2.IMREAD_COLOR) if img.ndim == 1 else img
            if img is None:
                continue
            D = float(dist[fr]) if np.isfinite(dist[fr]) and dist[fr] > 0 else 6.0
            _r = model_row(fr, D); y = float(_r) if _r is not None else 327.3
            fo = float(fov[fr]) if np.isfinite(fov[fr]) and fov[fr] > 0 else None
            out = {"frame": fr, "selected_lane": int(sel[fr]), "gt_left": float(gtl[fr]), "gt_right": float(gtr[fr]), "rec_left": None if recL is None else float(recL[fr]), "rec_right": None if recR is None else float(recR[fr])}
            mask = None
            for rule in RULES:
                det.lane_assignment = rule
                coeffs, conf = det._detect_with_segmentation(img) if mask is None else (det._mask_to_lane_data(mask, img.shape[:2])[0], None)
                if mask is None:
                    mask = det.last_segmentation_debug["mask"]
                def to_m(c, yy, dd, skip):
                    return None if c is None else float(planner._convert_image_to_vehicle_coords(float(np.polyval(c, yy)), yy, lookahead_distance=dd, horizontal_fov_override=fo, skip_distance_scaling=skip)[0])
                out[rule] = {"left_m": to_m(coeffs[0], y, D, True), "right_m": to_m(coeffs[1], y, D, True), "n_lines": det.last_num_lines_detected,
                             "row_px": y, "depth_m": D,
                             "single_path_m": (to_m([c for c in coeffs if c is not None][0], 350.0, planner.lookahead_distance, False)
                                               if sum(c is not None for c in coeffs) == 1 else None),
                             "single_at_model_row_m": (to_m([c for c in coeffs if c is not None][0], y, D, True) if sum(c is not None for c in coeffs) == 1 else None)}
                o = out[rule]
                if o["left_m"] is not None and o["right_m"] is not None:
                    o["pair_legacy"] = o["pair_lane_model"] = (o["left_m"], o["right_m"])
                elif o["single_path_m"] is not None:
                    c1 = [c for c in coeffs if c is not None][0]
                    xl = float(np.polyval(c1, 350.0)) < 320.0; xm = float(np.polyval(c1, y)) < 320.0        # is_left_lane by the image centre, at each rule's row
                    sp, sm, w = o["single_path_m"], o["single_at_model_row_m"], float(lane_w[fr]) if np.isfinite(lane_w[fr]) and 1.0 <= lane_w[fr] <= 10.0 else 3.6
                    o["pair_legacy"] = (sp, sp + 7.0) if xl else (sp - 7.0, sp)
                    o["pair_lane_model"] = (sm, sm + w) if xm else (sm - w, sm)
                else:
                    o["pair_legacy"] = o["pair_lane_model"] = None
            rows.append(out)
    return {"recording": str(path), "frames": rows}


def summarise(res: dict) -> str:
    rows = res["frames"]; lines = [f"segmentation decoder replay — {Path(res['recording']).name}: {len(rows)} real camera frames"]
    for rule in RULES:
        both = [r for r in rows if r[rule]["left_m"] is not None and r[rule]["right_m"] is not None]
        one = [r for r in rows if (r[rule]["left_m"] is None) != (r[rule]["right_m"] is None)]
        if both:
            dc = np.array([0.5 * (r[rule]["left_m"] + r[rule]["right_m"]) - 0.5 * (r["gt_left"] + r["gt_right"]) for r in both])
            dw = np.array([(r[rule]["right_m"] - r[rule]["left_m"]) - (r["gt_right"] - r["gt_left"]) for r in both])
            lines.append(f"  {rule:<13} both lines on {len(both)}/{len(rows)} frames: centre − GT median {np.median(dc):+.2f} m (p95 |·| {np.percentile(np.abs(dc), 95):.2f}), width − GT median {np.median(dw):+.2f} m (p95 |·| {np.percentile(np.abs(dw), 95):.2f}); one line on {len(one)}")
        else:
            lines.append(f"  {rule:<13} both lines on 0/{len(rows)} frames; one line on {len(one)}")
        sp = [r[rule]["single_path_m"] for r in one if r[rule]["single_path_m"] is not None]
        if sp:
            sm = [r[rule]["single_at_model_row_m"] for r in one if r[rule]["single_at_model_row_m"] is not None]
            lines.append(f"  {'':<13} one-line frames: the legacy single-line path reads the line at {np.median(sp):+.2f} m (row 350, 20 m × 0.875 depth) and completes 7.0 m; "
                         f"at the model row with the GT depth the same line reads {np.median(sm):+.2f} m")
        nl = [r[rule]["n_lines"] for r in rows if r[rule]["n_lines"] is not None]
        if nl:
            lines.append(f"  {'':<13} line candidates per frame: {dict(zip(*[x.tolist() for x in np.unique(nl, return_counts=True)]))}")
    lines.append("  full pipeline (decoder pair, or one line completed) — centre / width error vs GT, median (p95 |·|), frames with a pair:")
    for rule in RULES:
        for comp in ("pair_legacy", "pair_lane_model"):
            prs = [(r, r[rule][comp]) for r in rows if r[rule].get(comp)]
            if not prs: lines.append(f"    {rule:<13} + {comp[5:]:<10} no pair"); continue
            dc = np.array([0.5 * (p[0] + p[1]) - 0.5 * (r["gt_left"] + r["gt_right"]) for r, p in prs]); dw = np.array([(p[1] - p[0]) - (r["gt_right"] - r["gt_left"]) for r, p in prs])
            lines.append(f"    {rule:<13} + {comp[5:]:<10} centre {np.median(dc):+.2f} ({np.percentile(np.abs(dc), 95):.2f})  width {np.median(dw):+.2f} ({np.percentile(np.abs(dw), 95):.2f})  pairs {len(prs)}/{len(rows)}")
    lanes = sorted({r["selected_lane"] for r in rows})
    if len(lanes) > 1:
        for ln in lanes:
            sub_ = [r for r in rows if r["selected_lane"] == ln]
            parts = []
            for rule in RULES:
                both = [r for r in sub_ if r[rule]["left_m"] is not None and r[rule]["right_m"] is not None]
                if both:
                    dc = np.median([0.5 * (r[rule]["left_m"] + r[rule]["right_m"]) - 0.5 * (r["gt_left"] + r["gt_right"]) for r in both])
                    dw = np.median([(r[rule]["right_m"] - r[rule]["left_m"]) - (r["gt_right"] - r["gt_left"]) for r in both])
                    parts.append(f"{rule} both {len(both)}/{len(sub_)} centre {dc:+.2f} width {dw:+.2f}")
                else:
                    parts.append(f"{rule} both 0/{len(sub_)}")
            lines.append(f"  selected lane {ln}: " + " | ".join(parts))
    rec = [r for r in rows if r["rec_left"] is not None and np.isfinite(r["rec_left"])]
    if rec:
        lines.append(f"  recorded (live) pair median {np.median([r['rec_left'] for r in rec]):+.2f} / {np.median([r['rec_right'] for r in rec]):+.2f} m; GT median {np.median([r['gt_left'] for r in rows]):+.2f} / {np.median([r['gt_right'] for r in rows]):+.2f}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recording"); ap.add_argument("--max-frames", type=int, default=0); ap.add_argument("--json", default=None)
    a = ap.parse_args()
    res = replay(a.recording, a.max_frames)
    print(summarise(res))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1)); print("wrote", a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
