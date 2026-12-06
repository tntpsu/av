"""Delivered-lane coverage and absolute accuracy in the recorded lookahead frame.

These are scoring measurements, not inputs to the driving stack. Accuracy is
measured per stretch between the scorer's manoeuvre windows: a shorter stretch
in the wrong lane must not disappear into a whole-drive median.
"""
from __future__ import annotations

import numpy as np
import scoring_registry as reg


def _array(values):
    return np.asarray(values, dtype=float).reshape(-1)


def delivered_pair_mask(left, right, n):
    """Missing/truncated/nonfinite/reversed/implausible pairs are not detections."""
    out = np.zeros(n, dtype=bool)
    if left is None or right is None:
        return out
    left, right = _array(left), _array(right)
    m = min(n, left.size, right.size)
    with np.errstate(invalid="ignore"):
        width = right[:m] - left[:m]
        out[:m] = (np.isfinite(left[:m]) & np.isfinite(right[:m])
                   & (width >= 1.0) & (width <= 10.0))
    return out


def lane_detection_metrics(n, line_counts, left, right, *, basis):
    if basis not in ("line_count", "lane_pair"):
        raise ValueError(f"Unknown perception detection basis: {basis}")
    pair = delivered_pair_mask(left, right, n)
    lines = np.zeros(n, dtype=bool)
    if line_counts is not None:
        counts = _array(line_counts)
        m = min(n, counts.size)
        lines[:m] = np.isfinite(counts[:m]) & (counts[:m] >= 2)
    rate = lambda mask: float(np.mean(mask) * 100.0) if n else 0.0
    return {"basis": basis, "rate_pct": rate(pair if basis == "lane_pair" else lines),
            "pair_rate_pct": rate(pair), "two_line_rate_pct": rate(lines),
            "pair_fields_available": left is not None and right is not None}


def lane_accuracy_metrics(left, right, gt_left, gt_right, manoeuvre_mask=None):
    """Worst eligible stretch's median absolute error; missing truth is unmeasured.

    Free bands are 15 cm centre / 25 cm width. The linear deduction reaches
    100 at a half-lane centre error or one-lane width error, using each stretch's
    actual GT width. No track names, fitted coefficients or demeaned errors.
    All road curvatures count. The existing straight-only lint remains diagnostic.
    """
    out = {"status": "missing_lane_lines", "frame": "recorded_lookahead_gt",
           "aggregation": "worst_between_manoeuvre_stretch_median_absolute",
           "eligible_frames": 0, "valid_frames": 0, "coverage_pct": None,
           "centre_median_abs_m": None, "width_median_abs_m": None,
           "penalty": 0.0, "stretches": []}
    if any(x is None for x in (left, right, gt_left, gt_right)):
        return out
    left, right, gl, gr = map(_array, (left, right, gt_left, gt_right))
    n = min(gl.size, gr.size)
    window = np.zeros(n, dtype=bool)
    if manoeuvre_mask is not None:
        w = np.asarray(manoeuvre_mask, dtype=bool).reshape(-1)
        window[:min(n, w.size)] = w[:n]
    gt_ok = delivered_pair_mask(gl, gr, n)
    gt_ok &= (np.abs(gl[:n]) < reg.GT_LANE_BOUNDARY_MAX_ABS_M) & (np.abs(gr[:n]) < reg.GT_LANE_BOUNDARY_MAX_ABS_M)
    eligible = gt_ok & ~window
    ok = eligible & delivered_pair_mask(left, right, n)
    out.update(eligible_frames=int(eligible.sum()), valid_frames=int(ok.sum()),
               coverage_pct=float(100 * ok.sum() / eligible.sum()) if eligible.any() else None)
    # Segment on manoeuvres, not on missing detections: isolated dropouts must
    # not fragment a stretch into pieces too short to measure.
    edges = np.flatnonzero(np.diff(np.r_[False, ~window, False]))
    for start, stop in zip(edges[::2], edges[1::2]):
        k = np.flatnonzero(ok[start:stop]) + start
        if k.size < reg.PERCEPTION_ACCURACY_MIN_FRAMES:
            continue
        centre_error = (left[k] + right[k] - gl[k] - gr[k]) / 2.0
        width_error = (right[k] - left[k]) - (gr[k] - gl[k])
        c = float(np.median(np.abs(centre_error)))
        w = float(np.median(np.abs(width_error)))
        width = float(np.median(gr[k] - gl[k]))
        c_free, w_free = reg.PERCEPTION_ACCURACY_CENTRE_FREE_M, reg.PERCEPTION_ACCURACY_WIDTH_FREE_M
        c_scale = max(width * reg.PERCEPTION_ACCURACY_CENTRE_ZERO_LANE_FRACTION - c_free, 1e-6)
        w_scale = max(width * reg.PERCEPTION_ACCURACY_WIDTH_ZERO_LANE_FRACTION - w_free, 1e-6)
        penalty = float(np.clip(100 * max((c - c_free) / c_scale, (w - w_free) / w_scale, 0), 0, 100))
        out["stretches"].append({"start_frame": int(start), "end_frame": int(stop - 1), "frames": int(k.size),
                                 "centre_median_abs_m": c, "width_median_abs_m": w,
                                 "gt_width_m": width, "penalty": penalty})
    if out["stretches"]:
        out.update(status="measured", penalty=max(s["penalty"] for s in out["stretches"]),
                   centre_median_abs_m=max(s["centre_median_abs_m"] for s in out["stretches"]),
                   width_median_abs_m=max(s["width_median_abs_m"] for s in out["stretches"]))
    else:
        out["status"] = "too_few_valid_frames"
    return out
