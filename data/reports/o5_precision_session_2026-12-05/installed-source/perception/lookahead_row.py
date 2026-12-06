"""The image row of the road point D ahead, from the camera's own geometry (T-PERC-LANE-WIDTH-ON-GRADE, 2026-11-21).

Unity's `cameraLookaheadScreenY` intersects the camera ray with a WORLD-HORIZONTAL plane at carY − 0.5 and answers in window pixels: on a grade
it picks a row whose road is 5.15–6.92 m away and the orchestrator scales it as 6 m (hill_highway width +0.64 m), and on rolling terrain it
returns −1 on 39 % of frames, where the orchestrator's fallback row 480·(1 − 1.5/D) sees the road 4.4 m away (I-79 km 37: width +1.46 m).
A camera rigid to a car that sits on the road sees a road point D ahead atan(h / D) below the road plane, plus the car's own pitch relative to
that plane. Used by the TWO-line evaluation only: the single-line fallback (row 350, the other line synthesized at 7.0 m) runs on
every 3-lane frame and is its own defect (T-PERC-SINGLE-LINE-FALLBACK). Offline, on the recorded lane polynomials, this row takes the I-79 width variance 0.673 → 0.002 m² and hill_highway's bias
+0.64 → +0.07 m, and leaves the flat tracks' spread unchanged."""
from __future__ import annotations

import math
from typing import Optional


def camera_pitch_up_rad(rotation: object) -> Optional[float]:
    """Nose-up pitch of a Unity rotation quaternion {x, y, z, w}: asin of forward·up, forward = rotation · (0, 0, 1)."""
    if not isinstance(rotation, dict):
        return None
    try:
        x, y, z, w = (float(rotation.get(k, d)) for k, d in (('x', 0.0), ('y', 0.0), ('z', 0.0), ('w', 1.0)))
    except (TypeError, ValueError):
        return None
    fy = 2.0 * (y * z - w * x)
    return math.asin(max(-1.0, min(1.0, fy))) if math.isfinite(fy) else None


def lookahead_row_px(distance_m: float, image_height_px: float, vertical_fov_deg: float, camera_height_above_road_m: float,
                     pitch_rel_road_rad: float = 0.0) -> Optional[float]:
    """Row (0 = top) where the road point `distance_m` ahead appears. None when the geometry is unusable or the point is off the image."""
    try:
        d, H, fov, h, p = (float(v) for v in (distance_m, image_height_px, vertical_fov_deg, camera_height_above_road_m, pitch_rel_road_rad))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (d, H, fov, h, p)) or d <= 0.0 or H <= 0.0 or not 1.0 < fov < 179.0 or h <= 0.0:
        return None
    angle = math.atan2(h, d) + p
    if not -1.5 < angle < 1.5:
        return None
    fy = 0.5 * H / math.tan(math.radians(fov) / 2.0)
    row = 0.5 * H + fy * math.tan(angle)
    return row if 0.0 <= row <= H - 1.0 else None
