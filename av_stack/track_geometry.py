"""
track_geometry.py — 2D centerline builder and self-intersection checker.

Converts track YAML segment descriptions into 2D (x, y) coordinates via
dead-reckoning heading integration, then detects:
  1. Exact centerline self-intersections (road crosses itself).
  2. Road-clearance violations (parallel sections too close for road_width).

No external dependencies beyond math.

Usage (runtime):
    from av_stack.track_geometry import validate_track_geometry
    errors = validate_track_geometry(track_cfg_dict)
    for msg in errors:
        logger.warning("[TRACK GEOMETRY] %s", msg)

Usage (tests):
    from av_stack.track_geometry import build_centerline_points, find_geometry_violations
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import NamedTuple, Optional


class GeometryViolation(NamedTuple):
    kind: str           # "self_intersection" | "road_clearance"
    s1_m: float         # arc-length of first location (metres)
    s2_m: float         # arc-length of second location (metres)
    detail: str         # human-readable description


# ── 2D centerline builder ─────────────────────────────────────────────────────

def build_centerline_points(
    segments: list[dict],
    spacing_m: float = 0.5,
) -> list[tuple[float, float]]:
    """Dead-reckon 2D centerline (x, y) from track segment descriptions.

    Coordinate convention:
      - Origin (0, 0) at the track start.
      - Heading 0 = east (+X); positive heading = counter-clockwise (left).
      - Left turns increase heading; right turns decrease it.

    Args:
        segments: list of segment dicts with keys:
            type: "straight" | "arc"
            length: float  (straight only)
            radius: float  (arc only)
            angle_deg: float  (arc only)
            direction: "left" | "right"  (arc only)
        spacing_m: sample spacing in metres (default 0.5 m).

    Returns:
        List of (x, y) tuples sampled along the centerline.
    """
    x, y = 0.0, 0.0
    heading = 0.0  # radians
    pts: list[tuple[float, float]] = [(x, y)]

    for seg in (segments or []):
        seg_type = str(seg.get("type", "straight")).strip().lower()

        if seg_type == "straight":
            length = float(seg.get("length", 0.0) or 0.0)
            if length <= 0.0:
                continue
            n = max(1, round(length / spacing_m))
            dl = length / n
            for _ in range(n):
                x += dl * math.cos(heading)
                y += dl * math.sin(heading)
                pts.append((x, y))

        elif seg_type == "arc":
            radius = float(seg.get("radius", 0.0) or 0.0)
            angle_deg = float(seg.get("angle_deg", seg.get("angle", 0.0)) or 0.0)
            if radius <= 0.0 or angle_deg <= 0.0:
                continue
            direction = str(seg.get("direction", "left")).strip().lower()
            sweep = math.radians(angle_deg)
            if direction == "right":
                sweep = -sweep  # CW → negative sweep

            arc_len = abs(radius * sweep)
            n = max(1, round(arc_len / spacing_m))

            # Centre of curvature (perpendicular to current heading).
            # Left turn: centre is heading+90° (north if heading east)
            #   cx = x - R·sin(h),  cy = y + R·cos(h)
            # Right turn: centre is heading-90°
            #   cx = x + R·sin(h),  cy = y - R·cos(h)
            if direction == "left":
                cx = x - radius * math.sin(heading)
                cy = y + radius * math.cos(heading)
            else:
                cx = x + radius * math.sin(heading)
                cy = y - radius * math.cos(heading)

            cur_angle = math.atan2(y - cy, x - cx)
            d_angle = sweep / n
            for _ in range(n):
                cur_angle += d_angle
                x = cx + radius * math.cos(cur_angle)
                y = cy + radius * math.sin(cur_angle)
                pts.append((x, y))
            heading += sweep

    return pts


# ── Segment–segment intersection ──────────────────────────────────────────────

def _ccw(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> bool:
    """Counter-clockwise orientation test."""
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])


def _segments_cross(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
) -> bool:
    """Return True iff line segments p1–p2 and p3–p4 properly cross each other.

    Uses the CCW cross-product test.  Collinear / endpoint-touching segments
    are not flagged (avoids false positives at segment junctions).
    """
    return (
        _ccw(p1, p3, p4) != _ccw(p2, p3, p4)
        and _ccw(p1, p2, p3) != _ccw(p1, p2, p4)
    )


# ── Violation detectors ───────────────────────────────────────────────────────

def find_geometry_violations(
    pts: list[tuple[float, float]],
    road_width_m: float = 7.0,
    spacing_m: float = 0.5,
    is_loop: bool = False,
) -> list[GeometryViolation]:
    """Detect self-intersections and road-clearance violations.

    Args:
        pts: Centerline points from build_centerline_points().
        road_width_m: Road width in metres (from track YAML road_width key).
        spacing_m: The same spacing_m used when building pts (for arc-length estimates).

    Returns:
        List of GeometryViolation; empty means geometry is valid.
    """
    n = len(pts)

    # ── 1. Centerline self-intersection ──────────────────────────────────────
    # Skip segment i+1 (shares an endpoint with segment i). On a path that closes
    # (Unity's TrackPath.IsClosed test) the last segment ends where the first
    # begins — the same shared endpoint, across the seam.
    closed = n > 3 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 0.5 * spacing_m
    # Candidate pairs come from a uniform grid: two segments that cross share the
    # cell holding the crossing point, and that cell lies inside both bounding
    # boxes. All-pairs was O(n²) — 31 s on a 7 km track (n ≈ 14,000).
    cell = max(4.0 * spacing_m, 1e-6)
    seg_cells: dict[tuple[int, int], list[int]] = defaultdict(list)
    boxes: list[tuple[int, int, int, int]] = []
    for i in range(n - 1):
        (x1, y1), (x2, y2) = pts[i], pts[i + 1]
        box = (math.floor(min(x1, x2) / cell), math.floor(max(x1, x2) / cell),
               math.floor(min(y1, y2) / cell), math.floor(max(y1, y2) / cell))
        boxes.append(box)
        for cx in range(box[0], box[1] + 1):
            for cy in range(box[2], box[3] + 1):
                seg_cells[(cx, cy)].append(i)

    for i in range(n - 1):
        box = boxes[i]
        candidates: set[int] = set()
        for cx in range(box[0], box[1] + 1):
            for cy in range(box[2], box[3] + 1):
                candidates.update(j for j in seg_cells[(cx, cy)] if j >= i + 2)
        if closed and i == 0:
            candidates.discard(n - 2)
        for j in sorted(candidates):
            if _segments_cross(pts[i], pts[i + 1], pts[j], pts[j + 1]):
                # Report first crossing only — subsequent ones are usually downstream artefacts.
                return [GeometryViolation(
                    kind="self_intersection",
                    s1_m=i * spacing_m,
                    s2_m=j * spacing_m,
                    detail=(
                        f"centerline crosses itself: segment at s≈{i * spacing_m:.1f}m "
                        f"intersects segment at s≈{j * spacing_m:.1f}m"
                    ),
                )]

    # ── 2. Road-clearance violation ───────────────────────────────────────────
    # Two non-adjacent centerline sections within road_width of each other means
    # their road edges overlap in Unity.
    #
    # Skip window: points within road_width*4 of arc distance are considered
    # "adjacent" geometry (e.g. S-curve with parallel legs that are legitimately
    # close).  Tighter spacing would cause false positives on tight-radius tracks.
    #
    # For loop tracks the last sample rejoins the first — skip wrap-around pairs
    # within skip points of the closure seam to avoid false positives there.
    #
    # Points closer than road_width sit in the same or a neighbouring grid cell
    # of that size.
    skip = max(10, round(road_width_m * 4.0 / spacing_m))
    width_cell = max(road_width_m, 1e-6)
    pt_cells: dict[tuple[int, int], list[int]] = defaultdict(list)
    keys: list[tuple[int, int]] = []
    for i, (x, y) in enumerate(pts):
        key = (math.floor(x / width_cell), math.floor(y / width_cell))
        keys.append(key)
        pt_cells[key].append(i)

    for i in range(n):
        kx, ky = keys[i]
        near: list[int] = []
        for cx in (kx - 1, kx, kx + 1):
            for cy in (ky - 1, ky, ky + 1):
                near.extend(j for j in pt_cells.get((cx, cy), ()) if j >= i + skip)
        for j in sorted(near):
            # For loop tracks: also treat j close to the end as "adjacent" to i
            # close to the start (circular distance ≤ skip).
            if is_loop and (n - j) + i < skip:
                continue
            dx = pts[i][0] - pts[j][0]
            dy = pts[i][1] - pts[j][1]
            if math.hypot(dx, dy) < road_width_m:
                return [GeometryViolation(  # First violation is enough; stop early.
                    kind="road_clearance",
                    s1_m=i * spacing_m,
                    s2_m=j * spacing_m,
                    detail=(
                        f"road sections too close: s≈{i * spacing_m:.1f}m and "
                        f"s≈{j * spacing_m:.1f}m are within road_width={road_width_m:.1f}m "
                        "— road edges will overlap in Unity"
                    ),
                )]

    return []


# ── Top-level validator (used by orchestrator + tests) ────────────────────────

def validate_track_geometry(track_cfg: dict) -> list[str]:
    """Validate track YAML geometry.  Returns list of error strings (empty = ok).

    Args:
        track_cfg: Parsed track YAML dict (output of yaml.safe_load).

    Returns:
        List of human-readable error strings.  Empty list means no problems found.
    """
    segments = track_cfg.get("segments") or []
    road_width_m = float(track_cfg.get("road_width", 7.0) or 7.0)
    track_name = str(track_cfg.get("name", "unknown"))
    spacing_m = 0.5

    if not segments:
        return [f"{track_name}: no segments defined"]

    pts = build_centerline_points(segments, spacing_m=spacing_m)
    is_loop = bool(track_cfg.get("loop", False))
    violations = find_geometry_violations(pts, road_width_m=road_width_m, spacing_m=spacing_m, is_loop=is_loop)

    return [f"{track_name}: {v.detail}" for v in violations]


class LaneLayout(NamedTuple):
    lanes: int
    lane_width_m: float
    ego_lane: int
    lane_change_permitted: bool = False   # Phase 3 (2026-11-12): the road's traffic rule — only a one-way multi-lane road may change lanes


def lane_layout(track_cfg: dict) -> LaneLayout:
    """Lane layout of a track YAML (T-CAP-MULTILANE-HIGHWAY Phase 1, 2026-11-11): `lanes` (default 2), `lane_width_m` (default
    road_width / lanes — what GroundTruthReporter derived before the keys existed: 7.2 → 2 × 3.6), `ego_lane` (default the right lane,
    lanes − 1, = `startInRightLane`). The same derivation Unity's TrackLoader applies, so Python consumers and tests agree with the player."""
    lanes = int(track_cfg.get("lanes") or 0)
    if lanes <= 0:
        lanes = 2
    road_width = float(track_cfg.get("road_width", 7.2) or 7.2)
    width = float(track_cfg.get("lane_width_m") or 0.0)
    if width <= 0.0:
        width = road_width / lanes
    ego = track_cfg.get("ego_lane")
    ego = lanes - 1 if ego is None else min(max(int(ego), 0), lanes - 1)
    permitted = bool(track_cfg.get("lane_change_permitted", False))
    return LaneLayout(lanes, width, ego, permitted)


def actor_lane_offset_m(actor_cfg: dict, layout: LaneLayout) -> float:
    """Metre offset (+right) of a scenario actor: from `lane` (index) when authored, else the deprecated `lane_offset_m`."""
    if actor_cfg.get("lane") is not None:
        i = min(max(int(actor_cfg["lane"]), 0), layout.lanes - 1)
        return (i - (layout.lanes - 1) * 0.5) * layout.lane_width_m
    return float(actor_cfg.get("lane_offset_m", 0.0) or 0.0)


# ── the end of an open track (T-SLOOP-OPEN-TRACK-END, 2026-11-18) ─────────────────────────────────────────────────────

# The map odometer's own tolerance: lint `map_odometer_vs_gt` WARNs above it (invariant_lint.MAP_ODOMETER_WARN_M — a test keeps the two equal).
TRACK_END_ODOMETER_TOLERANCE_M = 1.0


class TrackClosure(NamedTuple):
    closed: bool
    end_gap_m: float
    path_length_m: float
    sample_spacing_m: float


def track_path_closure(track_cfg: dict) -> Optional[TrackClosure]:
    """Whether the path Unity builds from this YAML closes, by the test Unity applies (`TrackPath.IsClosed`: more than two samples and
    |P[0] − P[-1]| < ½ · sample spacing, 3-D). A closed path wraps its station at the seam; an open one clamps at its last sample and every ground-truth
    field past it is extrapolated. The YAML `loop` flag does not close a path. None = not decidable here (no segments, or a `loop_connector` Unity adds
    that the Python twin of the path does not build)."""
    if not isinstance(track_cfg, dict) or not track_cfg.get("segments") or bool(track_cfg.get("loop_connector", False)):
        return None
    try:
        import numpy as np
        from tools.gt_path_curvature_replay import build_path
        from tools.gt_station_replay import StationReplay
        spacing = float(track_cfg.get("sample_spacing", 1.0) or 1.0)
        replay = StationReplay(build_path(track_cfg), spacing=spacing, loop=True)
        gap = float(np.linalg.norm(np.asarray(replay.P[0], dtype=float) - np.asarray(replay.P[-1], dtype=float)))
        return TrackClosure(bool(len(replay.P) > 2 and gap < 0.5 * spacing), gap, float(replay.total), spacing)
    except Exception:
        return None


def open_track_stop_station_m(total_length_m: float, gt_lookahead_m: float, sample_spacing_m: float, frame_travel_m: float) -> float:
    """The last station at which every ground-truth field of an OPEN track is still a measurement of the road. Unity evaluates the lane lines
    `gt_lookahead_m` ahead of the car on a path sampled every `sample_spacing_m`; past the last sample they are extrapolated (s_loop: 15.9–18.3 m "lane
    lines" from 5.6–6.2 m before the end, under the 20 m sanity limit), and past the end itself the at-car fields wrap to the far side of the path. The
    stop leaves that reach, the odometer's tolerance and the distance the car covers before the next check."""
    reach = max(0.0, float(gt_lookahead_m)) + max(0.0, float(sample_spacing_m))
    return float(total_length_m) - reach - TRACK_END_ODOMETER_TOLERANCE_M - max(0.0, float(frame_travel_m))
