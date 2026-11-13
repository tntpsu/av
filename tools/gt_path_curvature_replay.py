#!/usr/bin/env python3
"""Offline replay of Unity's ground-truth path curvature (T-GT-PATH-CURVATURE-GRADE-ARTEFACT, 2026-11-13).

Rebuilds a track's 3-D centre-line exactly as `TrackBuilder.cs` does (straights `y = y0 + grade·d`, arcs, `SmoothGradeTransitions` cosine-eased ±3 m at
every |Δgrade| > 0.005, 1 m spacing) and evaluates `GroundTruthReporter.GetPathCurvature` along the path two ways:

  * `legacy_3d`   — the pre-2026-11-13 formula: Vector3.Angle of the two 3-D path directions at s ∓ 1.5 m, sign −Sign(Dot(Cross, up)) with Mathf.Sign(0) = +1.
                    A grade ramp's PITCH change reads as curvature (hill_highway: −0.0177 at every grade boundary, negative on the climb and the descent).
  * `horizontal`  — the plan-view formula (the rebuilt player): the same directions projected onto XZ; a grade ramp contributes nothing.

On a flat track the two are identical (y constant). Usage:

    python3 tools/gt_path_curvature_replay.py tracks/hill_highway.yml            # per-boundary extremes + arc check
    python3 tools/gt_path_curvature_replay.py tracks/*.yml --identity           # max |legacy − horizontal| per track
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import yaml

SAMPLE_DISTANCE_M = 1.5          # GetPathCurvature's half-window
BLEND_RADIUS_M = 3.0             # SmoothGradeTransitions


def _fwd(h: float) -> np.ndarray:
    return np.array([math.sin(h), 0.0, math.cos(h)])


def _right(h: float) -> np.ndarray:
    return np.array([math.cos(h), 0.0, -math.sin(h)])


def build_path(track: dict) -> Dict[str, np.ndarray]:
    """TrackBuilder.cs mirror → points (N,3) in Unity's frame (x right, y up, z forward), grades (N,), cumulative distances (N,)."""
    segs = track.get("segments") or (track.get("track") or {}).get("segments") or []
    spacing = float(track.get("sample_spacing", 1.0) or 1.0)
    pts: List[np.ndarray] = []
    grades: List[float] = []
    pos = np.zeros(3)
    elev = 0.0
    heading = 0.0

    def add(p: np.ndarray, g: float) -> None:
        if pts and np.linalg.norm(p - pts[-1]) < 1e-6:
            return
        pts.append(p.copy())
        grades.append(g)

    add(pos.copy(), 0.0)
    for s in segs:
        g = float(s.get("grade", 0.0) or 0.0)
        if s.get("type") == "straight":
            L = float(s["length"])
            steps = max(1, math.ceil(L / spacing))
            f = _fwd(heading)
            y0 = elev
            for i in range(1, steps + 1):
                d = L * i / steps
                p = pos + f * d
                p[1] = y0 + g * d
                add(p, g)
            elev = y0 + g * L
            pos = pos + f * L
        else:
            R = max(0.1, float(s["radius"]))
            ang = math.radians(abs(float(s["angle_deg"])))
            turn = 1.0 if s.get("direction") == "right" else -1.0
            asign = -turn
            arc = R * ang
            steps = max(4, math.ceil(arc / spacing))
            r = _right(heading)
            c = pos + r * turn * R
            fc = pos - c
            a0 = math.atan2(fc[2], fc[0])
            y0 = elev
            for i in range(1, steps + 1):
                tt = i / steps
                a = a0 + asign * ang * tt
                add(np.array([c[0] + math.cos(a) * R, y0 + g * arc * tt, c[2] + math.sin(a) * R]), g)
            elev = y0 + g * arc
            heading += turn * ang
            pos = pts[-1].copy()
    P = np.array(pts)
    G = np.array(grades)
    # SmoothGradeTransitions
    bp = max(1, math.ceil(BLEND_RADIUS_M / spacing))
    boundaries = [i for i in range(1, len(G)) if abs(G[i] - G[i - 1]) > 0.005]
    for b in boundaries:
        st, en = max(1, b - bp), min(len(G) - 1, b + bp)
        if en <= st:
            continue
        gA, gB = G[max(0, st - 1)], G[min(len(G) - 1, en)]
        for j in range(st, en + 1):
            tt = (j - st) / (en - st)
            bg = gA + (gB - gA) * 0.5 * (1.0 - math.cos(tt * math.pi))
            dx = math.hypot(P[j, 0] - P[j - 1, 0], P[j, 2] - P[j - 1, 2])
            P[j, 1] = P[j - 1, 1] + bg * dx
            G[j] = bg
    D = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    return {"points": P, "grades": G, "distances": D, "boundary_odo": np.array([D[b] for b in boundaries])}


class PathCurvature:
    def __init__(self, path: Dict[str, np.ndarray]):
        self.P, self.D = path["points"], path["distances"]
        self.total = float(self.D[-1])

    def _seg_idx(self, d: float) -> int:
        lo, hi = 1, len(self.D) - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            if self.D[mid] < d:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def direction(self, d: float, horizontal: bool) -> np.ndarray:
        d = d % self.total
        i = self._seg_idx(d)
        a, b = max(0, min(i - 1, len(self.P) - 2)), max(1, min(i, len(self.P) - 1))
        v = self.P[b] - self.P[a]
        if horizontal:
            v = np.array([v[0], 0.0, v[2]])
        n = np.linalg.norm(v)
        return v / n if n > 0 else np.array([0.0, 0.0, 1.0])

    def kappa(self, d: float, mode: str) -> float:
        horizontal = mode == "horizontal"
        dp, dn = self.direction(d - SAMPLE_DISTANCE_M, horizontal), self.direction(d + SAMPLE_DISTANCE_M, horizontal)
        cr = np.cross(dp, dn)
        if horizontal:
            # -SignedAngle(prev, next, up): atan2(dot(cross, up), dot(prev, next))
            return -math.atan2(cr[1], float(dp @ dn)) / (2.0 * SAMPLE_DISTANCE_M)
        sign = 0.0
        if cr @ cr > 1e-12:
            sign = -np.sign(cr[1]) if cr[1] != 0.0 else -1.0      # Mathf.Sign(0) = +1 → −1: the legacy degenerate case
        ang = math.acos(float(np.clip(dp @ dn, -1.0, 1.0))) * sign
        return ang / (2.0 * SAMPLE_DISTANCE_M)

    def profile(self, step: float = 0.25, mode: str = "legacy_3d") -> Dict[str, np.ndarray]:
        S = np.arange(0.0, self.total, step)
        return {"s": S, "kappa": np.array([self.kappa(s, mode) for s in S])}


def summarize(track_path: str) -> dict:
    track = yaml.safe_load(open(track_path))
    path = build_path(track)
    pc = PathCurvature(path)
    leg, hor = pc.profile(mode="legacy_3d"), pc.profile(mode="horizontal")
    S = leg["s"]
    rows = []
    for odo in path["boundary_odo"]:
        m = (S >= odo - 4.0) & (S <= odo + 4.0)
        rows.append({"odo_m": float(odo), "legacy_min": float(leg["kappa"][m].min()), "legacy_max": float(leg["kappa"][m].max()),
                     "horizontal_min": float(hor["kappa"][m].min()), "horizontal_max": float(hor["kappa"][m].max())})
    return {"track": Path(track_path).stem, "length_m": pc.total, "n_points": int(len(path["points"])), "grade_boundaries": rows,
            "max_abs_diff": float(np.abs(leg["kappa"] - hor["kappa"]).max()), "s": S, "legacy": leg["kappa"], "horizontal": hor["kappa"],
            "grades": path["grades"], "distances": path["distances"]}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tracks", nargs="+")
    ap.add_argument("--identity", action="store_true", help="print only max |legacy − horizontal| per track")
    a = ap.parse_args(argv)
    for tp in a.tracks:
        r = summarize(tp)
        if a.identity:
            print(f"{r['track']:28s} max |κ_3D − κ_horizontal| {r['max_abs_diff']:.2e}  ({len(r['grade_boundaries'])} grade boundaries)")
            continue
        print(f"{r['track']}: {r['length_m']:.1f} m, {r['n_points']} points, {len(r['grade_boundaries'])} grade boundaries; max |κ_3D − κ_h| {r['max_abs_diff']:.4f}")
        for b in r["grade_boundaries"]:
            print(f"  odo {b['odo_m']:7.1f} m: legacy_3d {b['legacy_min']:+.4f}…{b['legacy_max']:+.4f}   horizontal {b['horizontal_min']:+.4f}…{b['horizontal_max']:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
