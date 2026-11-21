#!/usr/bin/env python3
"""Offline oracle for perception.lookahead_row_source (T-PERC-LANE-WIDTH-ON-GRADE): re-evaluate each recording's lane polynomials at the
camera-model row (perception/lookahead_row.py) instead of the row the stack used, and report the perceived − GT lane width both ways.

The width is the pixel gap between the two fitted lines times a scale that is the same at every row, so the replay is exact without the
converter: width_model = width_recorded × gap(row_model) / gap(row_used). `row_used` is what the orchestrator did under unity_reported —
Unity's row when > 0, else 480·(1 − 1.5 / D) — so run it on recordings made under that source.

    python3 tools/analyze/lookahead_row_replay.py data/recordings/recording_*.h5
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from perception.lookahead_row import lookahead_row_px  # noqa: E402


def _gap(c: np.ndarray, y: float) -> float:
    return abs(float(np.polyval(c[3:6], y) - np.polyval(c[:3], y)))


def replay(path: str, ride_height_m: float = 0.797) -> dict:
    with h5py.File(path, "r") as f:
        snap = json.loads(f["meta/runtime_config_json"][0]) if "meta/runtime_config_json" in f else {}
        H = float((snap.get("trajectory") or {}).get("image_height", 480) or 480)
        pl, pr = f["perception/left_lane_line_x"][:], f["perception/right_lane_line_x"][:]
        gl, gr = f["ground_truth/left_lane_line_x"][:], f["ground_truth/right_lane_line_x"][:]
        row = f["vehicle/camera_lookahead_screen_y"][:].astype(float); co = f["perception/lane_line_coefficients"]
        fov = f["vehicle/camera_field_of_view"][:]; mount = f["vehicle/camera_pos_y"][:]; q = f["vehicle/rotation"][:]
        grade = f["vehicle/road_grade"][:] if "vehicle/road_grade" in f else np.zeros(len(row))
        D = f["vehicle/ground_truth_lookahead_distance"][:] if "vehicle/ground_truth_lookahead_distance" in f else np.full(len(row), 6.0)
        n = min(len(pl), len(gl), len(row), len(co), len(fov), len(q))
        old, new, gt = [], [], []
        for i in range(n):
            c = np.asarray(co[i], float); w = float(pr[i] - pl[i]); g = float(gr[i] - gl[i])
            if c.size < 6 or not (np.isfinite(w) and np.isfinite(g) and 2.0 < w < 10.0):
                continue
            d = float(D[i]); used = row[i] if row[i] > 0 else H - (1.5 / d) * H
            used = max(0, min(int(H) - 1, int(used)))
            pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q[i][1] * q[i][2] - q[i][3] * q[i][0]))))
            m = lookahead_row_px(d, H, fov[i], float(mount[i]) + ride_height_m, pitch - math.atan(float(grade[i])))
            g0 = _gap(c, used)
            if m is None or g0 < 1e-6:
                continue
            old.append(w); new.append(w * _gap(c, int(m)) / g0); gt.append(g)
    old, new, gt = map(np.asarray, (old, new, gt))
    def stats(w):
        r = w - gt; ok = (w > 2.0) & (w < 10.0)
        return {"median_m": round(float(np.median(r[ok])), 3), "std_m": round(float(np.std(r[ok])), 3), "var_m2": round(float(np.var(r[ok])), 3),
                "over_1m_pct": round(100.0 * float(np.mean(np.abs(r[ok]) > 1.0)), 1)}
    return {"recording": Path(path).name, "track": (snap.get("track") or {}).get("name"), "frames": int(len(gt)),
            "unity_row_valid_pct": round(100.0 * float(np.mean(row[:n] > H / 2)), 1), "recorded": stats(old), "camera_model": stats(new)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recordings", nargs="+"); ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    for p in a.recordings:
        r = replay(p)
        if a.json:
            print(json.dumps(r)); continue
        print(f"{r['recording']}  {r['track']}  frames {r['frames']}  Unity row valid {r['unity_row_valid_pct']} %")
        for k in ("recorded", "camera_model"):
            s = r[k]
            print(f"   {k:12s} width − GT median {s['median_m']:+.3f} m  std {s['std_m']:.3f}  var {s['var_m2']:.3f} m²  |·| > 1 m {s['over_1m_pct']} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
