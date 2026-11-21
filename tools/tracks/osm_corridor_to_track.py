#!/usr/bin/env python3
"""A real road section as a track YAML: OpenStreetMap carriageway + USGS elevation (T-CAP-REAL-CORRIDOR-I79 stage 1, 2026-11-20).

The track YAML stays the single source of truth for Unity's mesh and Python's map; this tool only WRITES one, in the existing vocabulary
(straight / arc / grade / speed_limit_mph, track-wide lanes), and reports how far the written geometry departs from the source road.

Pipeline: chain the carriageway's ways by shared node (a one-way motorway carriageway shares no nodes with the opposite one) → project to local
metres → resample → heading θ(s) smoothed → pieces of near-constant curvature, each an arc whose angle is the piece's own heading change (so the
heading is exact at every piece boundary; straights only where the heading change is negligible) → elevation from USGS 3DEP 1/3 arc-second (NED 10 m,
via the OpenTopoData API), bridge spans interpolated across (the DEM samples the valley floor under a deck) → piecewise-constant grade → pieces cut
at the union of curvature and grade boundaries. Validation rebuilds the centreline with `av_stack.track_geometry.build_centerline_points` and
measures the lateral deviation from the source line.

Data: © OpenStreetMap contributors, ODbL 1.0 (attribution written into every generated YAML). USGS 3DEP elevation is public domain.

Usage:
    python3 tools/tracks/osm_corridor_to_track.py rank  --osm data/osm_cache/i79_pa_motorway.json [--direction north] [--window-km 6]
    python3 tools/tracks/osm_corridor_to_track.py build --osm data/osm_cache/i79_pa_motorway.json --start-km 40 --length-km 6 \\
        --name i79_nb_km40 --out tracks/i79_nb_km40.yml
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from av_stack.track_geometry import build_centerline_points  # noqa: E402

EARTH_R = 6371008.8
ELEV_API = "https://api.opentopodata.org/v1/ned10m"
USER_AGENT = "av-stack-track-converter/0.1 (research)"
LANE_WIDTH_M = 3.6
STRAIGHT_MAX_DTHETA_DEG = 0.05      # a piece turning less than this is written as a straight; its heading change is carried into the next piece
STRAIGHT_CLASS_KAPPA = 1.0 / 10000.0 # |κ| below this starts a straight run (R > 10 km) in the INITIAL layout; `fit_section` refines it
FIT_TARGET_MAX_M = 1.5               # refinement stops when the fit is within this of the source everywhere (OSM's own accuracy, 1–2 m)
MIN_SPLIT_M = 50.0                   # a refinement split never makes a piece shorter than this
MAX_ARC_RADIUS_M = 20000.0          # Unity builds the path in float32 about the arc centre: 20 km → ~2 mm; larger arcs are written as straights
MERGE_RADIUS_RATIO = 0.15            # adjacent arc pieces whose radii differ by less than this are one arc
MIN_PIECE_M = 40.0


# ── source data ───────────────────────────────────────────────────────────────

def load_ways(path: Path) -> List[dict]:
    d = json.loads(Path(path).read_text())
    ways = [e for e in d.get("elements", []) if e.get("type") == "way" and len(e.get("geometry") or []) >= 2]
    if not ways:
        raise SystemExit(f"no ways with geometry in {path} (query with `out geom tags;`)")
    return ways


def chain_carriageway(ways: List[dict], direction: str = "north") -> Tuple[np.ndarray, List[dict]]:
    """The carriageway as one ordered polyline (lat, lon) and, per vertex, the tags of the way it belongs to. Starts at the way whose first
    vertex is the southernmost (north) / northernmost (south) of the ways that run that way overall, then follows shared end → start nodes —
    matched by COORDINATE (a shared OSM node has one position; `out geom` does not list node ids)."""
    sign = 1.0 if direction == "north" else -1.0
    key = lambda pt: (round(pt["lat"], 7), round(pt["lon"], 7))
    running = [w for w in ways if sign * (w["geometry"][-1]["lat"] - w["geometry"][0]["lat"]) > 0.0]
    by_first: Dict[tuple, List[dict]] = {}
    for w in ways:
        by_first.setdefault(key(w["geometry"][0]), []).append(w)
    start = min(running, key=lambda w: sign * w["geometry"][0]["lat"])
    pts: List[Tuple[float, float]] = []
    tags: List[dict] = []
    seen = set()
    w = start
    while w is not None and w["id"] not in seen:
        seen.add(w["id"])
        g = [(p["lat"], p["lon"]) for p in w["geometry"]]
        if pts:
            g = g[1:]                                              # the shared node is already the previous way's last vertex
        pts.extend(g)
        tags.extend([dict(w.get("tags", {}), _way_id=w["id"])] * len(g))
        def bearing(a, b):
            return math.atan2(b["lat"] - a["lat"], (b["lon"] - a["lon"]) * math.cos(math.radians(a["lat"])))
        out_b = bearing(w["geometry"][-2], w["geometry"][-1])
        nxt = [c for c in by_first.get(key(w["geometry"][-1]), []) if c["id"] not in seen
               and abs((bearing(c["geometry"][0], c["geometry"][1]) - out_b + math.pi) % (2 * math.pi) - math.pi) < math.pi / 2]   # never turn back
        w = max(nxt, key=lambda c: len(c["geometry"])) if nxt else None
    return np.asarray(pts, dtype=float), tags


def project(latlon: np.ndarray, origin: Tuple[float, float]) -> np.ndarray:
    lat0, lon0 = map(math.radians, origin)
    lat = np.radians(latlon[:, 0]); lon = np.radians(latlon[:, 1])
    return np.column_stack([EARTH_R * (lon - lon0) * math.cos(lat0), EARTH_R * (lat - lat0)])


def resample(xy: np.ndarray, ds: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    seg = np.hypot(*np.diff(xy, axis=0).T)
    keep = np.concatenate([[True], seg > 1e-6])
    xy = xy[keep]; seg = np.hypot(*np.diff(xy, axis=0).T)
    s_src = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.arange(0.0, s_src[-1], ds)
    x = np.interp(s, s_src, xy[:, 0]); y = np.interp(s, s_src, xy[:, 1])
    src_idx = np.clip(np.searchsorted(s_src, s, side="right") - 1, 0, len(s_src) - 1)
    return s, np.column_stack([x, y]), np.where(keep)[0][src_idx]


def denoise_polyline(xy: np.ndarray, window_m: float = 50.0, fine_m: float = 2.0) -> np.ndarray:
    """The source line at `fine_m` spacing with a Savitzky–Golay (cubic) fit over `window_m` applied to x and y. Station measured along raw vertices
    is INFLATED by their zig-zag (≈ σ²/spacing per vertex: 0.44 % for ±0.8 m every 12 m) and every fitted length inherits it; a cubic over 50 m is
    exact to well under a centimetre on an R300 arc."""
    from scipy.signal import savgol_filter
    _, f, _ = resample(xy, fine_m)
    n = max(5, int(round(window_m / fine_m)) | 1)
    if len(f) <= n:
        return f
    return np.column_stack([savgol_filter(f[:, 0], n, 3, mode="interp"), savgol_filter(f[:, 1], n, 3, mode="interp")])


def fetch_elevation(latlon: np.ndarray, cache_path: Path) -> np.ndarray:
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    keys = [f"{a:.5f},{b:.5f}" for a, b in latlon]
    todo = sorted({k for k in keys if k not in cache})
    for i in range(0, len(todo), 100):
        chunk = todo[i:i + 100]
        url = ELEV_API + "?" + urllib.parse.urlencode({"locations": "|".join(chunk)})
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    res = json.loads(r.read())["results"]
                break
            except Exception as exc:                                  # rate limit / transient: back off
                if attempt == 4:
                    raise
                time.sleep(2.0 * (attempt + 1)); print(f"  elevation retry {attempt + 1}: {exc}", file=sys.stderr)
        for k, rr in zip(chunk, res):
            cache[k] = rr.get("elevation")
        cache_path.write_text(json.dumps(cache))
        time.sleep(1.1)                                               # OpenTopoData public limit: 1 call / s
    z = np.array([np.nan if cache.get(k) is None else float(cache[k]) for k in keys])
    if np.isnan(z).any():
        good = ~np.isnan(z); z[~good] = np.interp(np.flatnonzero(~good), np.flatnonzero(good), z[good])
    return z


# ── geometry ──────────────────────────────────────────────────────────────────

def smooth(a: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return a.copy()
    pad = n // 2
    ap = np.concatenate([np.full(pad, a[0]), a, np.full(pad, a[-1])])
    return np.convolve(ap, np.ones(n) / n, mode="same")[pad:pad + len(a)]


def heading_and_curvature(s: np.ndarray, xy: np.ndarray, smooth_m: float) -> Tuple[np.ndarray, np.ndarray]:
    """Savitzky–Golay derivatives of x(s), y(s) — a local quadratic fit, so the section's END headings are fitted too (an edge-padded moving average
    of vertex headings left 6° at the ends on ±0.8 m OSM-like noise, and the first piece then turned by the wrong amount)."""
    from scipy.signal import savgol_filter
    ds = float(s[1] - s[0])
    n = max(5, int(round(smooth_m / ds)) | 1)
    n = min(n, (len(s) - 1) | 1 if len(s) % 2 == 0 else len(s))
    dx = savgol_filter(xy[:, 0], n, 2, deriv=1, delta=ds, mode="interp")
    dy = savgol_filter(xy[:, 1], n, 2, deriv=1, delta=ds, mode="interp")
    th = np.unwrap(np.arctan2(dy, dx))
    return th, savgol_filter(th, n, 2, deriv=1, delta=ds, mode="interp")


def robust_profile(s: np.ndarray, z: np.ndarray, is_bridge: np.ndarray, margin_m: float = 75.0, window_m: float = 250.0, tol_m: float = 2.0) -> np.ndarray:
    """The road's elevation from DEM samples: bridge spans widened by `margin_m` (an OSM bridge way can start inside the deck — I-79 nb km 95.7:
    a 20 m valley dip 200 m before the tag) and interpolated deck end to deck end, then every sample more than `tol_m` off a `window_m` rolling
    median replaced (untagged structures, overpass decks above the road). An interstate's profile changes grade slowly by design, so the median
    cannot remove a real hill."""
    from scipy.ndimage import binary_dilation, median_filter
    ds = float(np.median(np.diff(s)))
    br = binary_dilation(is_bridge, iterations=max(1, int(round(margin_m / ds)))) if is_bridge.any() else is_bridge
    z = bridge_corrected_elevation(s, z, br)
    med = median_filter(z, size=max(3, int(round(window_m / ds)) | 1), mode="nearest")
    bad = np.abs(z - med) > tol_m
    if bad.any() and (~bad).sum() >= 2:
        z = z.copy(); z[bad] = np.interp(s[bad], s[~bad], z[~bad])
    return z


def bridge_corrected_elevation(s: np.ndarray, z: np.ndarray, is_bridge: np.ndarray) -> np.ndarray:
    z = z.copy(); i = 0; n = len(z)
    while i < n:
        if is_bridge[i]:
            j = i
            while j < n and is_bridge[j]:
                j += 1
            a, b = max(i - 1, 0), min(j, n - 1)
            z[i:j] = np.interp(s[i:j], [s[a], s[b]], [z[a], z[b]])
            i = j
        else:
            i += 1
    return z


def curvature_pieces(s: np.ndarray, th: np.ndarray, kappa: np.ndarray, min_len_m: float = MIN_PIECE_M) -> List[Tuple[int, int]]:
    """Index ranges [i, j) of near-constant curvature — the INITIAL layout for `fit_pieces`. Start from sign/straight runs, split runs whose curvature
    drifts (spirals, compound curves), then merge every piece shorter than `min_len_m` (the smoothing window: a κ step is smeared over it, and pieces
    inside the smear only give the fit freedom to kink) into the neighbour whose mean curvature is closer."""
    cls = np.where(np.abs(kappa) < STRAIGHT_CLASS_KAPPA, 0, np.sign(kappa)).astype(int)
    cuts = [0] + [i for i in range(1, len(cls)) if cls[i] != cls[i - 1]] + [len(cls)]
    pieces: List[Tuple[int, int]] = []
    ds = float(s[1] - s[0]); step = max(1, int(round(MIN_PIECE_M / ds)))
    for a, b in zip(cuts[:-1], cuts[1:]):
        if cls[a] == 0 or b - a <= step:
            pieces.append((a, b)); continue
        start = a                                                     # split a curved run where |κ| leaves ±MERGE_RADIUS_RATIO of the piece's start
        ref = abs(kappa[a:a + step].mean())
        for i in range(a + step, b, step):
            cur = abs(kappa[i:i + step].mean())
            if ref > 0 and abs(cur - ref) / ref > MERGE_RADIUS_RATIO:
                pieces.append((start, i)); start = i; ref = cur
        pieces.append((start, b))
    pieces = [list(p) for p in pieces]
    mean_k = lambda p: float(kappa[p[0]:p[1]].mean())
    while len(pieces) > 1:
        lens = [(p[1] - p[0]) * ds for p in pieces]
        i = int(np.argmin(lens))
        if lens[i] >= min_len_m:
            break
        if i == 0:
            j = 1
        elif i == len(pieces) - 1:
            j = i - 1
        else:
            j = i - 1 if abs(mean_k(pieces[i - 1]) - mean_k(pieces[i])) <= abs(mean_k(pieces[i + 1]) - mean_k(pieces[i])) else i + 1
        a, b = min(i, j), max(i, j)
        pieces[a] = [pieces[a][0], pieces[b][1]]; pieces.pop(b)
    return [tuple(p) for p in pieces]


def _integrate(s: np.ndarray, kap_int: np.ndarray, th0: float, x0: float, y0: float) -> Tuple[np.ndarray, np.ndarray]:
    """Heading and positions at the stations s for a curvature constant on each interval (midpoint heading per step: exact to O(κ²ds³))."""
    ds = np.diff(s)
    th = th0 + np.concatenate([[0.0], np.cumsum(kap_int * ds)])
    mid = th[:-1] + 0.5 * kap_int * ds
    x = x0 + np.concatenate([[0.0], np.cumsum(ds * np.cos(mid))]); y = y0 + np.concatenate([[0.0], np.cumsum(ds * np.sin(mid))])
    return th, np.column_stack([x, y])


def kappa_per_interval(s: np.ndarray, edges: np.ndarray, kaps: np.ndarray) -> np.ndarray:
    """Curvature on each station interval [s_j, s_j+1] for pieces bounded by `edges` (an interval a boundary crosses takes the length-weighted mix).
    THE mapping — the solver, the refinement and the residual all use it: assigning a boundary interval wholly to one piece moves the heading by
    ~0.1° per boundary, which a dead-reckoned line turns into metres over kilometres (I-79 km 53: 21 m read where the fit was 4.3 m)."""
    lo, hi = s[:-1], s[1:]
    ov = np.clip(np.minimum(hi[None, :], edges[1:, None]) - np.maximum(lo[None, :], edges[:-1, None]), 0.0, None)
    return (np.asarray(kaps)[:, None] * ov).sum(0) / (hi - lo)


def fit_pieces(s: np.ndarray, xy: np.ndarray, th: np.ndarray, pieces: List[Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """Least squares of the piece curvatures, their interior boundaries and the start pose to the SOURCE POSITIONS. Position noise averages over each
    piece; a fit through the smoothed heading lets each piece's heading error integrate into a random walk, and fixed boundaries taken from the smoothed
    curvature sit up to half a window off the road's real curvature steps. Each boundary moves within ±40 % of its shorter neighbour (they cannot cross).
    Returns (edges [0 … L], curvature per piece, start pose (θ0, x0, y0))."""
    from scipy.optimize import least_squares
    L = float(s[-1]); n = len(pieces)
    e0 = np.array([float(s[a]) for a, _ in pieces[1:]])
    k0 = np.array([(th[min(b, len(s) - 1)] - th[a]) / max(s[min(b, len(s) - 1)] - s[a], 1e-6) for a, b in pieces])
    # Only a piece gentler than the largest writable arc (MAX_ARC_RADIUS_M) is a straight: it keeps κ = 0, else the fit bends it to absorb vertex
    # noise and the bend — unwritable — becomes a straight whose heading is carried, i.e. lost at the section end. Pinning at the straight CLASS
    # (R > 5 km) was wrong for real roads: I-79 nb km 38–42 has R 3.5–10 km sweepers, and pinning them straight left 13 m of drift.
    k_pin = 1.0 / MAX_ARC_RADIUS_M
    free = np.abs(k0) >= k_pin
    lens = np.diff(np.concatenate([[0.0], e0, [L]]))
    slack = 0.4 * np.minimum(lens[:-1], lens[1:])
    s_lo, s_hi = s[:-1], s[1:]

    def kap_int(edges, kap):
        return kappa_per_interval(s, np.concatenate([[0.0], edges, [L]]), kap)

    def solve(free, start=None):
        nf = int(free.sum())

        def kap_all(kf):
            k = np.zeros(n); k[free] = kf; return k

        def resid(p):
            _, q = _integrate(s, kap_int(p[3 + nf:], kap_all(p[3:3 + nf])), p[0], p[1], p[2])
            return (q - xy).ravel()

        kf0 = (start if start is not None else k0)[free]
        p0 = np.concatenate([[th[0], xy[0, 0], xy[0, 1]], kf0, e0])
        lo = np.concatenate([[-np.inf] * (3 + nf), e0 - slack]); hi = np.concatenate([[np.inf] * (3 + nf), e0 + slack])
        sol = least_squares(resid, p0, bounds=(lo, hi), x_scale=np.concatenate([[1e-2, 1.0, 1.0], np.full(nf, 1e-4), np.full(n - 1, 10.0)]), method="trf")
        return np.concatenate([[0.0], sol.x[3 + nf:], [L]]), kap_all(sol.x[3:3 + nf]), (float(sol.x[0]), float(sol.x[1]), float(sol.x[2]))

    edges, kaps, pose = solve(free)
    weak = free & (np.abs(kaps) < k_pin)                              # the fit took a free piece past the writable arc: pin it and refit
    if weak.any():
        edges, kaps, pose = solve(free & ~weak, start=kaps)
    return edges, kaps, pose


def _fit_residual(s: np.ndarray, xy: np.ndarray, edges: np.ndarray, kaps: np.ndarray, pose: Tuple[float, float, float]) -> np.ndarray:
    _, q = _integrate(s, kappa_per_interval(s, edges, kaps), *pose)
    return np.hypot(*(q - xy).T)


def fit_section(s: np.ndarray, xy: np.ndarray, th: np.ndarray, kappa: np.ndarray, min_len_m: float,
                target_max_m: float = FIT_TARGET_MAX_M, max_splits: int = 40) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """The initial layout (`curvature_pieces`) fitted by `fit_pieces`, then refined greedily: try splitting EVERY piece at its middle, keep the split
    that lowers the largest residual most, repeat; stop at `target_max_m` or when no split gains 5 cm. A dead-reckoned fit's largest residual sits
    DOWNSTREAM of the piece that causes it, so splitting where the residual peaks does not converge (I-79 km 53: 4.27 m, unchanged). A threshold-free
    answer to the layout's sensitivity (no single straight-class radius suited both I-79 sections and the synthetic sweepers)."""
    ds = float(s[1] - s[0])
    pieces = list(curvature_pieces(s, th, kappa, min_len_m=min_len_m))
    best = fit_pieces(s, xy, th, pieces)
    err_max = float(_fit_residual(s, xy, *best).max())
    for _ in range(max_splits):
        if err_max <= target_max_m:
            break
        cand = None
        for j, (a, b) in enumerate(pieces):
            if (b - a) * ds < 2.0 * MIN_SPLIT_M:
                continue
            mid = (a + b) // 2
            tp = pieces[:j] + [(a, mid), (mid, b)] + pieces[j + 1:]
            tf = fit_pieces(s, xy, th, tp)
            te = float(_fit_residual(s, xy, *tf).max())
            if cand is None or te < cand[0]:
                cand = (te, tp, tf)
        if cand is None or cand[0] >= err_max - 0.05:
            break
        err_max, pieces, best = cand
    return best


def grade_pieces(s: np.ndarray, z: np.ndarray, bin_m: float = 50.0, merge_tol: float = 0.004) -> List[Tuple[float, float, float]]:
    """(s0, s1, grade) — piecewise-constant grade from the smoothed profile; adjacent bins within merge_tol are one piece (its own end-to-end grade)."""
    edges = list(np.arange(s[0], s[-1], bin_m)) + [float(s[-1])]
    zi = np.interp(edges, s, z)
    out: List[List[float]] = []
    for a, b, za, zb in zip(edges[:-1], edges[1:], zi[:-1], zi[1:]):
        g = (zb - za) / (b - a)
        if out and abs(g - out[-1][2]) < merge_tol:
            out[-1][1] = b; out[-1][2] = (zb - out[-1][3]) / (b - out[-1][0])
        else:
            out.append([a, b, g, za])
    return [(p[0], p[1], p[2]) for p in out]


def build_segments(s, edges, kappas, z_smooth, speed_mph) -> List[dict]:
    gp = grade_pieces(s, z_smooth)
    cut_s = sorted({float(e) for e in edges[:-1]} | {g[0] for g in gp} | {float(edges[-1])})
    segs: List[dict] = []
    carry = 0.0                                                       # heading not yet written (a cut emitted as a straight)
    for a, b in zip(cut_s[:-1], cut_s[1:]):
        if b - a < 1.0:
            continue
        i = min(int(np.searchsorted(edges, a + 1e-6, side="right")) - 1, len(kappas) - 1)
        dth = float(kappas[i]) * (b - a) + carry
        ia, ib = int(np.searchsorted(s, a)), min(int(np.searchsorted(s, b)), len(s) - 1)
        grade = next(g for g0, g1, g in gp if g0 <= a + 1e-6 < g1 + 1e-6)
        lim = Counter(speed_mph[ia:max(ib, ia + 1)]).most_common(1)[0][0]
        length = float(b - a); dth = float(dth)
        if abs(math.degrees(dth)) < STRAIGHT_MAX_DTHETA_DEG or length / max(abs(dth), 1e-12) > MAX_ARC_RADIUS_M:
            seg = {"type": "straight", "length": round(length, 3)}; carry = dth
        else:
            carry = 0.0
            seg = {"type": "arc", "radius": round(length / abs(dth), 3), "angle_deg": round(abs(math.degrees(dth)), 5),
                   "direction": "left" if dth > 0 else "right"}
        seg["grade"] = round(float(grade), 5)
        seg["speed_limit_mph"] = float(lim)
        segs.append(seg)
    return segs


def fit_error(xy_local: np.ndarray, segs: List[dict]) -> Dict[str, float]:
    """Lateral deviation of the source line from the rebuilt centreline, both in the track frame (start at the origin, heading east)."""
    from scipy.spatial import cKDTree
    rebuilt = np.asarray(build_centerline_points(segs, spacing_m=0.5))
    d, _ = cKDTree(rebuilt).query(xy_local)
    end_gap = float(np.hypot(*(rebuilt[-1] - xy_local[-1])))
    # SHAPE error: the rebuilt line at the source's stations, rigidly aligned to the source (Kabsch) — independent of the start-heading convention
    sr = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(rebuilt, axis=0).T))])
    ss = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy_local, axis=0).T))])
    q = np.column_stack([np.interp(ss, sr, rebuilt[:, 0]), np.interp(ss, sr, rebuilt[:, 1])])
    pc, qc = xy_local - xy_local.mean(0), q - q.mean(0)
    u, _, vt = np.linalg.svd(qc.T @ pc); r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1; r = u @ vt
    shape = np.hypot(*(qc @ r - pc).T)
    return {"max_m": float(d.max()), "p95_m": float(np.percentile(d, 95)), "mean_m": float(d.mean()), "end_gap_m": end_gap,
            "shape_max_m": float(shape.max()), "shape_p95_m": float(np.percentile(shape, 95))}


def parse_mph(tag: Optional[str], default: float = 65.0) -> float:
    if not tag:
        return default
    t = str(tag).lower().replace("mph", "").strip()
    try:
        return float(t.split(";")[0])
    except ValueError:
        return default


# ── commands ──────────────────────────────────────────────────────────────────

def corridor(osm: Path, direction: str, ds: float):
    ways = load_ways(osm)
    latlon, tags = chain_carriageway(ways, direction)
    xy = project(latlon, (float(latlon[0, 0]), float(latlon[0, 1])))
    s_raw = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    clean = denoise_polyline(xy)
    s, xyr, _ = resample(clean, ds)
    # per-station tags / lat-lon from the raw line at the matching fraction of its length (the two lengths differ by the zig-zag inflation only)
    frac = s / s[-1] * s_raw[-1]
    src = np.clip(np.searchsorted(s_raw, frac, side="right") - 1, 0, len(s_raw) - 1)
    lat = np.interp(frac, s_raw, latlon[:, 0])
    lon = np.interp(frac, s_raw, latlon[:, 1])
    vt = [tags[i] for i in src]
    return s, xyr, np.column_stack([lat, lon]), vt


def longest_run_m(s: np.ndarray, mask: np.ndarray) -> float:
    """Length of the longest stretch of consecutive samples where `mask` holds (station `s` in metres)."""
    best, start = 0.0, None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if start is not None and (not m or i == len(mask) - 1):
            end = i if m else i - 1
            best = max(best, float(s[end] - s[start]))
            start = None
    return best


def cmd_rank(a) -> None:
    s, xy, ll, vt = corridor(Path(a.osm), a.direction, 25.0)
    cache = Path(a.osm).with_name(Path(a.osm).stem + "_elev.json")
    z = fetch_elevation(ll[::2], cache)                              # 50 m along the whole corridor
    s2 = s[::2]
    br = np.array([str(t.get("bridge", "no")) not in ("no", "") for t in vt])[::2]
    z = smooth(robust_profile(s2, z, br), 6)                        # grade over ~300 m: what a driver (and the speed loop) feels
    g = np.gradient(z, s2)
    _, k = heading_and_curvature(s, xy, 100.0)
    lanes = np.array([int(str(t.get("lanes", "0")).split(";")[0] or 0) for t in vt])
    print(f"{a.direction}bound carriageway: {s[-1] / 1000:.1f} km, {len(set(t['_way_id'] for t in vt))} ways; elevation {z.min():.0f}–{z.max():.0f} m")
    print(f"{'km':>6s} {'min R m':>8s} {'max grade %':>11s} {'climb m':>8s} {'descent m':>9s} {'2%-descent m':>12s} {'grade@R<800 %':>13s} "
          f"{'lanes':>8s} {'bridges':>7s}")
    k2 = np.interp(s2, s, np.abs(k))
    w = a.window_km * 1000.0
    for s0 in np.arange(0.0, s[-1] - w, 1000.0 * a.step_km):
        m = (s >= s0) & (s < s0 + w); m2 = (s2 >= s0) & (s2 < s0 + w)
        rmin = 1.0 / max(np.abs(k[m]).max(), 1e-6)
        ln = sorted(int(x) for x in set(lanes[m]) - {0})
        nb = int(np.sum(np.diff(br[m2].astype(int)) == 1))
        curve = m2 & (k2 > 1.0 / 800.0)
        g_curve = 100 * np.abs(g[curve]).max() if curve.any() else 0.0
        print(f"{s0 / 1000:6.1f} {rmin:8.0f} {100 * np.abs(g[m2]).max():11.1f} {np.clip(np.diff(z[m2]), 0, None).sum():8.0f} "
              f"{-np.clip(np.diff(z[m2]), None, 0).sum():9.0f} {longest_run_m(s2[m2], g[m2] < -0.02):12.0f} {g_curve:13.1f} {str(ln):>8s} {nb:7d}")


ELEV_MARGIN_M = 300.0   # > the robust profile's 250 m median window and the grade smoothing


def cmd_build(a) -> None:
    s, xy, ll, vt = corridor(Path(a.osm), a.direction, a.spacing)
    s0, s1 = a.start_km * 1000.0, (a.start_km + a.length_km) * 1000.0
    m = (s >= s0) & (s <= s1)
    if m.sum() < 20:
        raise SystemExit(f"section {a.start_km}–{a.start_km + a.length_km} km is outside the {s[-1] / 1000:.1f} km corridor")
    th_all, k_all = heading_and_curvature(s, xy, a.smooth_m)        # on the WHOLE corridor: the section's ends are not data edges
    s_, xy_, ll_ = s[m] - s[m][0], xy[m], ll[m]; vt_ = [t for t, k in zip(vt, m) if k]
    th, k = th_all[m], k_all[m]
    cache = Path(a.osm).with_name(Path(a.osm).stem + "_elev.json")
    stride = max(1, int(round(a.elev_spacing / a.spacing)))
    # the profile is built on the section plus ELEV_MARGIN_M each side and then cut: the 250 m median and the grade smoothing must not meet a data
    # edge at the section's ends (2026-11-21: km 180's last 100 m read −7.9 / −8.9 % from the one-sided window; the heading already does this)
    me = (s >= s0 - ELEV_MARGIN_M) & (s <= s1 + ELEV_MARGIN_M)
    se, lle = s[me] - s[m][0], ll[me]
    zi = fetch_elevation(lle[::stride], cache)
    bre = np.array([str(t.get("bridge", "no")) not in ("no", "") for t, k in zip(vt, me) if k])
    zr = robust_profile(se[::stride], zi, bre[::stride])
    z = np.interp(s_, se, smooth(np.interp(se, se[::stride], zr), max(1, int(round(a.grade_smooth_m / a.spacing)))))
    mph = np.array([parse_mph(t.get("maxspeed")) for t in vt_])
    edges, kaps, (th0, x0, y0) = fit_section(s_, xy_, th, k, min_len_m=a.smooth_m)
    segs = build_segments(s_, edges, kaps, z, mph)
    # the track frame: the fitted start pose at the origin, heading east (build_centerline_points' convention)
    c, sn = math.cos(-th0), math.sin(-th0)
    local = (xy_ - np.array([x0, y0])) @ np.array([[c, sn], [-sn, c]])
    err = fit_error(local, segs)
    if a.lead_in_m > 0:
        # a level straight before the real road: Unity's spawn on an ARC places the car into the road (frame-1 contact impulse 20,946 on a flat
        # arc, 171,890 with the grade — the car flipped; 21–51 on a straight start) — T-UNITY-SPAWN-ON-ARC
        segs.insert(0, {"type": "straight", "length": float(a.lead_in_m), "grade": 0.0, "speed_limit_mph": segs[0]["speed_limit_mph"]})
    lanes_c = Counter(int(str(t.get("lanes", "2")).split(";")[0] or 2) for t in vt_)
    lanes = lanes_c.most_common(1)[0][0]
    way_ids = sorted({t["_way_id"] for t in vt_})
    hdr = [
        f"# {a.name} — I-79 {a.direction}bound, km {a.start_km:g}–{a.start_km + a.length_km:g} of the carriageway from its "
        f"{'southern' if a.direction == 'north' else 'northern'} end (T-CAP-REAL-CORRIDOR-I79).",
        f"# GENERATED by tools/tracks/osm_corridor_to_track.py on {datetime.date.today()} — regenerate, do not hand-edit.",
        "# Road data © OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright). Elevation: USGS 3DEP 1/3 arc-second",
        "# (NED 10 m, public domain) via OpenTopoData; bridge spans interpolated deck-end to deck-end.",
        f"# Start {ll_[0, 0]:.6f}, {ll_[0, 1]:.6f}; end {ll_[-1, 0]:.6f}, {ll_[-1, 1]:.6f}; {len(way_ids)} OSM ways ({way_ids[0]} … {way_ids[-1]}).",
        f"# Fit vs the source centreline: start-aligned max {err['max_m']:.2f} m (end gap {err['end_gap_m']:.2f} m); shape max {err['shape_max_m']:.2f} m, "
        f"p95 {err['shape_p95_m']:.2f} m; "
        f"{len(segs)} segments; elevation {z.min():.0f}–{z.max():.0f} m; lanes in source {dict(lanes_c)}.",
    ] + ([f"# The first {a.lead_in_m:g} m are a level straight lead-in, not the real road (Unity cannot spawn on an arc — T-UNITY-SPAWN-ON-ARC)."]
         if a.lead_in_m > 0 else [])
    lanes = int(lanes)
    cfg = {"name": a.name, "road_width": round(lanes * LANE_WIDTH_M, 3), "lanes": lanes, "lane_width_m": LANE_WIDTH_M,
           "ego_lane": int(lanes - 1), "lane_change_permitted": True, "lane_line_width": 0.2, "sample_spacing": 1.0, "loop": False,
           "start_distance": 10.0, "speed_limit_mph": float(Counter(mph).most_common(1)[0][0]), "segments": segs}
    import yaml
    Path(a.out).write_text("\n".join(hdr) + "\n" + yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False))
    print("\n".join(hdr))
    print(f"wrote {a.out}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("rank", "build"):
        p = sub.add_parser(name)
        p.add_argument("--osm", required=True, help="Overpass JSON of the motorway ways (`out geom tags;`)")
        p.add_argument("--direction", choices=("north", "south"), default="north")
    r = sub.choices["rank"]; r.add_argument("--window-km", type=float, default=6.0); r.add_argument("--step-km", type=float, default=2.0)
    b = sub.choices["build"]
    b.add_argument("--start-km", type=float, required=True); b.add_argument("--length-km", type=float, default=6.0)
    b.add_argument("--name", required=True); b.add_argument("--out", required=True)
    b.add_argument("--spacing", type=float, default=5.0, help="resample spacing along the road (m)")
    b.add_argument("--smooth-m", type=float, default=150.0, help="heading smoothing window (m) — OSM vertices are noisy at 1–5 m; interstate curvature varies over hundreds of metres")
    b.add_argument("--elev-spacing", type=float, default=25.0, help="elevation sample spacing (m)")
    b.add_argument("--grade-smooth-m", type=float, default=150.0, help="elevation smoothing window before the grade (m)")
    b.add_argument("--lead-in-m", type=float, default=60.0, help="level straight before the real road (m); 0 = none (T-UNITY-SPAWN-ON-ARC)")
    a = ap.parse_args(argv)
    (cmd_rank if a.cmd == "rank" else cmd_build)(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
