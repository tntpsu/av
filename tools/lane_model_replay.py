"""Lane-model identity replay (T-CAP-MULTILANE-HIGHWAY Phase 2, 2026-11-11).

The orchestrator's LaneModel forms the controller's at-car reference as road-frame offset − centre offset of the target lane. On every
recording to date the target is the selected lane, so that number must equal Unity's `ground_truth/selected_lane_cross_track_road_frame_at_car`
to the float — the two are the same arithmetic on the same Unity state. This tool rebuilds the LaneModel from the RECORDED GT fields frame by
frame and reports max |Δ| per file (goldens + any list); `tests/test_lane_model_replay.py` pins it below 1 mm. A non-zero Δ means the model
(or a GT lane field) is wrong, never the controller.

    python3 tools/lane_model_replay.py [rec.h5 ...]      # default: the six goldens
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from av_stack.lane_model import LaneModel  # noqa: E402

F_RFO = "vehicle/road_frame_lateral_offset"
F_SEL_CT = "ground_truth/selected_lane_cross_track_road_frame_at_car"
F_SEL_IDX = "ground_truth/selected_lane_index"
F_EGO_IDX = "ground_truth/ego_lane_index"
F_SEL_OFF = "ground_truth/selected_lane_center_offset_road_frame"
F_EGO_OFF = "ground_truth/ego_lane_center_offset_road_frame"
F_LANE_COUNT = "ground_truth/lane_count"
F_LANE_WIDTH = "ground_truth/lane_width_m"
IDENTITY_TOL_M = 0.001


def golden_paths() -> List[Path]:
    g = json.loads((REPO / "tests/fixtures/golden_recordings.json").read_text())
    return [REPO / p for p in g.get("tracks", {}).values()]


def replay(f: h5py.File, stride: int = 1) -> Dict[str, object]:
    """Rebuild the LaneModel per frame from the recorded GT state and compare its selected-lane cross-track with Unity's field."""
    need = [F_RFO, F_SEL_CT, F_SEL_IDX, F_EGO_IDX, F_SEL_OFF, F_EGO_OFF]
    missing = [k for k in need if k not in f]
    if missing:
        return {"status": "absent", "missing": missing, "n": 0, "max_abs_diff_m": float("nan")}
    n = len(f[F_RFO])
    rfo = np.asarray(f[F_RFO][:n], dtype=float); ct = np.asarray(f[F_SEL_CT][:n], dtype=float)
    sel = np.asarray(f[F_SEL_IDX][:n], dtype=float); ego = np.asarray(f[F_EGO_IDX][:n], dtype=float)
    so = np.asarray(f[F_SEL_OFF][:n], dtype=float); eo = np.asarray(f[F_EGO_OFF][:n], dtype=float)
    lc = np.asarray(f[F_LANE_COUNT][:n], dtype=float) if F_LANE_COUNT in f else None
    lw = np.asarray(f[F_LANE_WIDTH][:n], dtype=float) if F_LANE_WIDTH in f else None
    diffs = np.full(n, np.nan); sources: Dict[str, int] = {}
    for i in range(0, n, max(1, stride)):
        vsd = {"roadFrameLateralOffset": rfo[i], "groundTruthSelectedLaneIndex": int(sel[i]), "groundTruthEgoLaneIndex": int(ego[i]),
               "groundTruthSelectedLaneCenterOffsetRoadFrame": so[i], "groundTruthEgoLaneCenterOffsetRoadFrame": eo[i]}
        if lc is not None and lw is not None and lc[i] > 0 and lw[i] > 0:
            vsd["groundTruthLaneCount"] = int(lc[i]); vsd["groundTruthLaneWidthM"] = float(lw[i])
        m = LaneModel.from_vehicle_state(vsd, target_lane_index=int(sel[i]))
        if m is None:
            continue
        sources[m.source] = sources.get(m.source, 0) + 1
        diffs[i] = m.target_cross_track_m - ct[i]
    ok = np.isfinite(diffs)
    mx = float(np.nanmax(np.abs(diffs[ok]))) if ok.any() else float("nan")
    return {"status": ("ok" if np.isfinite(mx) and mx <= IDENTITY_TOL_M else "mismatch" if np.isfinite(mx) else "no_frames"),
            "n": int(ok.sum()), "max_abs_diff_m": mx, "sources": sources,
            "lane_count": int(np.nanmax(lc)) if lc is not None and np.isfinite(lc).any() else None}


def main(argv: Optional[List[str]] = None) -> int:
    paths = [Path(a) for a in (argv if argv is not None else sys.argv[1:])] or golden_paths()
    worst = 0.0; rc = 0
    for p in paths:
        if not p.exists():
            print(f"{p.name}: MISSING"); continue
        with h5py.File(p, "r") as f:
            r = replay(f)
        print(f"{p.name}: {r['status']}  n {r.get('n')}  max |Δ| {r.get('max_abs_diff_m', float('nan')):.6f} m  sources {r.get('sources')}  lane_count {r.get('lane_count')}")
        if r["status"] == "mismatch":
            rc = 2
        if np.isfinite(r.get("max_abs_diff_m", float("nan"))):
            worst = max(worst, r["max_abs_diff_m"])
    print(f"worst |Δ| {worst:.6f} m ({'within' if worst <= IDENTITY_TOL_M else 'OUTSIDE'} {IDENTITY_TOL_M} m)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
