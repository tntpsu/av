"""
scoring_frames — PhilViz reads the scorer's frame and clock decisions instead of keeping its own copies.

Why this module exists (2026-11-03, T-PHILVIZ-FRAME-PARITY). The scorer centralised four measurement decisions in
``tools/scoring_registry.py`` and resolves them per recording in ``tools/drive_summary_core.py``:

* ``LATERAL_ERROR_SCORING_FRAME`` — ``control/lateral_error`` is ref_x, the reference point 3.7–7.2 m AHEAD of the
  car; the scorer grades the car's road-frame cross-track at the car (2026-09-28). PhilViz kept charting, flagging
  and scoring the lookahead field: 2–5× the true error on gentle curves, under-reported on tight ones
  (hill_highway golden: PhilViz 0.195 m vs scorer 0.035 m; hairpin_15: 0.176 vs 0.579).
* ``TIME_BASE_SCORING`` — ``vehicle/timestamps`` was a synthetic +1/13 s counter until 2026-10-05, 1.9–2.0× real
  time; every rate PhilViz differentiated against it on an older file is 2× fast (jerk 4×).
* ``OUT_OF_LANE_GT_FRAME`` — the GT lane-line fields sit at the LOOKAHEAD; the legacy "car between the lines" test
  flags a centred car on a tight curve.
* ``TRAJECTORY_HEADING_SOURCE`` — ``control/heading_error`` is PP's pursuit angle, geometry not error.

Every PhilViz backend that means "how far is the car from the lane centre", "how fast did X change" or "did the car
leave the lane" calls :func:`resolve` (or :func:`resolve_path`) and reads the arrays it returns. The functions wrap
the scorer's own resolvers — ``select_lateral_error_frame``, ``select_time_base``, ``gt_out_of_lane_mask`` and
``scored_heading_rmse`` — so a registry kill-switch flips PhilViz and the scorer together, and
``tests/test_philviz_scoring_frames_parity.py`` asserts the two agree on the golden recordings.

What stays on the raw fields, deliberately: detectors about the CONTROLLER'S INPUT (the reference-geometry
under-activation detectors, the MPC ground-truth cross-track contract, the mpc_e_lat alignment check) keep reading
``control/lateral_error`` — there the lookahead quantity is the subject, not a proxy for the car's error.
"""

from __future__ import annotations

import os
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Optional

import h5py
import numpy as np

from tools.feedback_contract import mpc_state_feedback_active

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT, _REPO_ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scoring_registry import (  # noqa: E402
    GT_LANE_BOUNDARY_MAX_ABS_M,
    LATERAL_ERROR_LANE_CHANGE_MODE,
    LATERAL_ERROR_SCORING_FRAME,
    OSCILLATION_GROWTH_WINDOWS,
    OUT_OF_LANE_FALLBACK_HALF_WIDTH_M,
    OUT_OF_LANE_GT_FRAME,
    PERCEPTION_STABILITY_REFERENCE,
    PERCEPTION_DETECTION_BASIS,
    PERCEPTION_ACCURACY_SCORING,
    POSE_RATE_TIME_BASE,
    SIGNAL_INTEGRITY_RATE_LIMIT_SOURCE,
    SIGNAL_INTEGRITY_HEADING_SOURCE,
    LANE_TIME_IN_TARGET_EXCLUDES_MANOEUVRE,
    LANE_CHANGE_ABORT_SCORING,
    LANE_CHANGE_RUN_END_CENSORING,
    LANE_CHANGE_ABORT_WINDOW_SCORING,
    OSCILLATION_GROWTH_AMPLITUDE_FLOOR_M,
    OSCILLATION_GROWTH_END_RATIO_MIN,
    OSCILLATION_GROWTH_EXCLUDE_MANOEUVRES,
    OSCILLATION_STATIONARY_KAPPA_SIGN,
    TIME_BASE_SCORING,
    TRAJECTORY_HEADING_SOURCE,
)
from tools.cadence_pattern import cadence_pattern, format_cadence  # noqa: E402,F401  (format_cadence: the lint header's line)
from tools import pose_clock as _pose_clock  # noqa: E402
from tools.drive_summary_core import (  # noqa: E402
    gt_out_of_lane_mask,
    oscillation_envelope_growth,
    resolve_rate_limit_saturation_flag,
    resolve_heading_suppression_flag,
    scored_heading_rmse,
    select_lateral_error_frame,
    select_time_base,
)

LOOKAHEAD_LATERAL_FIELD = "control/lateral_error"
AT_CAR_GT_FIELD = "ground_truth/selected_lane_cross_track_road_frame_at_car"
CONTROLLER_HEADING_FIELD = "control/heading_error"
GT_HEADING_FIELD = "vehicle/heading_delta_deg"
GT_LEFT_LINE_FIELD = "ground_truth/left_lane_line_x"
GT_RIGHT_LINE_FIELD = "ground_truth/right_lane_line_x"

# The scorer's clock-field precedence (drive_summary_core.analyze_recording_summary). Only the ``vehicle/timestamps``
# path is passed through ``select_time_base``; the others are taken as recorded, exactly as the scorer does.
_RECORDED_CLOCK_PRECEDENCE = (
    ("vehicle_state/timestamp", False),
    ("vehicle/timestamps", True),
    ("control/timestamps", False),
    ("control/timestamp", False),
)

SCHEMA_VERSION = "scoring_frames_v1"


def registry_switches() -> Dict[str, object]:
    """The registry switches PhilViz follows, as the API reports them (four frames/clocks + the oscillation-growth windows)."""
    return {
        "lateral_error_scoring_frame": LATERAL_ERROR_SCORING_FRAME,
        "time_base_scoring": TIME_BASE_SCORING,
        "out_of_lane_gt_frame": OUT_OF_LANE_GT_FRAME,
        "trajectory_heading_source": TRAJECTORY_HEADING_SOURCE,
        "oscillation_growth_windows": OSCILLATION_GROWTH_WINDOWS,
        "lateral_error_lane_change_mode": LATERAL_ERROR_LANE_CHANGE_MODE,   # Phase 3 (2026-11-12)
        "signal_integrity_rate_limit_source": SIGNAL_INTEGRITY_RATE_LIMIT_SOURCE,   # T-METRIC-SI-RATE-LIMIT-BYPASSED-PIPELINE (2026-11-13)
        "signal_integrity_heading_source": SIGNAL_INTEGRITY_HEADING_SOURCE,
        "lane_time_in_target_excludes_manoeuvre": LANE_TIME_IN_TARGET_EXCLUDES_MANOEUVRE,   # Phase 4 (2026-11-14): successful changes leave the time-in-target fraction
        "lane_change_abort_window_scoring": LANE_CHANGE_ABORT_WINDOW_SCORING,   # 2026-11-14: a justified abort judged on safety, not the comfort term
        "oscillation_growth_exclude_manoeuvres": OSCILLATION_GROWTH_EXCLUDE_MANOEUVRES,   # 2026-11-14: stationary windows exclude lane-change frames
        "oscillation_stationary_kappa_sign": OSCILLATION_STATIONARY_KAPPA_SIGN,   # 2026-11-17: the stationarity test reads the signed curvature (a +R → −R reversal is not one operating point)
        "lane_change_run_end_censoring": LANE_CHANGE_RUN_END_CENSORING,   # 2026-11-17: a change still reachable at the run end is `incomplete`, unscored
        "lane_change_abort_scoring": LANE_CHANGE_ABORT_SCORING,   # Phase 4 (2026-11-14): justified aborts unpenalised, their return not a change
        "perception_stability_reference": PERCEPTION_STABILITY_REFERENCE,   # 2026-11-17: Perception stability variance vs the GT lane lines
        "perception_detection_basis": PERCEPTION_DETECTION_BASIS,
        "perception_accuracy_scoring": PERCEPTION_ACCURACY_SCORING,
        "oscillation_growth_amplitude_floor_m": OSCILLATION_GROWTH_AMPLITUDE_FLOOR_M,   # 2026-11-21: a stretch is GROWING only when its last window is at least this (0.0 = legacy)
        "oscillation_growth_end_ratio_min": OSCILLATION_GROWTH_END_RATIO_MIN,   # 2026-11-21: last window >= this × the earlier median = DIVERGING — 0.0 = off, NOT promoted (T-METRIC-OSC-GROWTH-END-ANCHOR)
        "pose_rate_time_base": POSE_RATE_TIME_BASE,   # 2026-12-01 (T-LC-OVERHEAD-RULER-POSE-CLOCK): a lane-change rate formed from a POSE is on the physics clock the pose was computed on
    }


def rate_limit_saturation_flag(f: h5py.File, n: Optional[int] = None):
    """The per-frame rate-limiter saturation flag SignalIntegrity scores — the ACTIVE writer's (2026-11-13) — as ``(flag, source)``;
    the scorer's own resolver (tools.drive_summary_core.resolve_rate_limit_saturation_flag) on the recording's fields."""
    return resolve_rate_limit_saturation_flag(_read(f, "trajectory/diag_ref_x_rate_limit_active", n), _read(f, "control/pp_pipeline_bypass_active", n),
                                              _read(f, "control/regime", n), _read(f, "control/mpc_rate_limiter_active", n), n)



def heading_suppression_flag(f: h5py.File, n: Optional[int] = None):
    """Use the scorer's conservative active-heading resolver on original fields."""
    def field(key):
        return _read(f,key,n) if key in f and f[key].ndim == 1 else None
    return resolve_heading_suppression_flag(field('trajectory/diag_heading_zero_gate_active'),
        field('control/pp_pipeline_bypass_active'),field('control/regime'),
        field('control/regime_blend_weight'),field('control/mpc_state_feedback_active'),
        field('control/mpc_gt_heading_error_rad'),field('control/mpc_fallback_active'),n)

def _read(f: h5py.File, key: str, n: Optional[int] = None) -> Optional[np.ndarray]:
    if key not in f:
        return None
    try:
        arr = np.asarray(f[key][:], dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    return arr[:n] if n is not None else arr


def frame_count(f: h5py.File) -> int:
    """Frame count the way the lateral consumers see it: the lookahead field, else the recorded clock, else steering."""
    for key in (LOOKAHEAD_LATERAL_FIELD, "vehicle/timestamps", "control/timestamps", "control/steering",
                "vehicle/timestamp", "perception/confidence"):
        if key in f:
            return int(len(f[key]))
    return 0


def resolve(f: h5py.File, n: Optional[int] = None) -> Dict:
    """Resolve every scorer frame/clock switch for an open recording.

    Returns a dict of equal-length arrays (``n`` frames) plus the labels that say which field won:

    lateral_error / lateral_error_frame / lateral_error_field / lateral_error_lookahead / lateral_error_at_car
        ``lateral_error`` is the scored series in ref_x sign (positive = lane centre to the RIGHT of the car), so
        every consumer keeps its sign semantics. ``lateral_error_at_car`` is Unity's road-frame d (+right) or None.
    timestamps / time_s / time_base / time_base_field / recorded_field / recorded_over_base_ratio
        ``timestamps`` is the clock the scorer differentiates against (absolute); ``time_s`` is the same clock
        zeroed at the first frame for axes. None when the recording has no clock at all.
    cadence
        The frame-interval pattern on that clock (tools/cadence_pattern.py): the regular-50 ms fraction beside the median dt.
    out_of_lane_mask / out_of_lane_excess_m / out_of_lane_half_width_m / out_of_lane_frame / out_of_lane_source
        The scorer's GT out-of-lane test; None/empty when the GT lane lines are absent.
    heading_error_rad / heading_source / heading_field / heading_rmse_rad
        The heading series the Trajectory heading penalty scores (radians).
    """
    if n is None:
        n = frame_count(f)
    n = int(n)
    out: Dict = {"schema_version": SCHEMA_VERSION, "n": n, "switches": registry_switches()}
    # ── SignalIntegrity rate-limiter flag: the active writer's (T-METRIC-SI-RATE-LIMIT-BYPASSED-PIPELINE, 2026-11-13) ───────
    out["rate_limit_flag"], out["rate_limit_flag_source"] = rate_limit_saturation_flag(f, n)
    out["heading_gate_flag"], out["heading_gate_source"] = heading_suppression_flag(f, n)

    # ── lateral-error frame ───────────────────────────────────────────────────────────────────────────────────
    lookahead = _read(f, LOOKAHEAD_LATERAL_FIELD, n)
    sel = select_lateral_error_frame(f, lookahead) if lookahead is not None else {
        "lateral_error": None, "lookahead": None, "at_car": None, "frame": "lookahead", "at_car_field": None}
    out.update({
        "lateral_error": sel["lateral_error"],
        "lateral_error_lookahead": sel["lookahead"],
        "lateral_error_at_car": sel["at_car"],
        "lateral_error_frame": sel["frame"],
        "lateral_error_field": sel["at_car_field"] if sel["frame"] == "at_car" else (
            LOOKAHEAD_LATERAL_FIELD if lookahead is not None else None),
    })

    # ── time base ─────────────────────────────────────────────────────────────────────────────────────────────
    timestamps = None
    recorded_field = None
    tb = {"time_base": "recorded", "time_base_field": None, "recorded_over_base_ratio": None}
    for key, through_selector in _RECORDED_CLOCK_PRECEDENCE:
        if key not in f:
            continue
        recorded = _read(f, key)  # full length: select_time_base compares spans against the full unity_time
        if recorded is None or recorded.size == 0:
            continue
        recorded_field = key
        if through_selector:
            tb = select_time_base(f, recorded)
            timestamps = np.asarray(tb["timestamps"], dtype=float)
        else:
            timestamps = recorded
        break
    if timestamps is not None:
        timestamps = timestamps[:n]
        time_s = timestamps - timestamps[0] if timestamps.size else timestamps
    else:
        time_s = None
    out.update({
        "timestamps": timestamps,
        "time_s": time_s,
        "time_base": tb["time_base"],
        "time_base_field": tb["time_base_field"] or recorded_field,
        "recorded_field": recorded_field,
        "recorded_over_base_ratio": tb["recorded_over_base_ratio"],
    })
    # The cadence PATTERN on that clock (T-CADENCE-PATTERN-NOT-RECORDED, 2026-11-24): a 50 ms median does not say the loop is regular.
    out["cadence"] = cadence_pattern(timestamps, _read(f, "vehicle/unity_frame_count", n), _read(f, "vehicle/unity_time", n))

    # ── out-of-lane frame ─────────────────────────────────────────────────────────────────────────────────────
    gt_left = _read(f, GT_LEFT_LINE_FIELD, n)
    gt_right = _read(f, GT_RIGHT_LINE_FIELD, n)
    d_at_car_raw = _read(f, AT_CAR_GT_FIELD, n)
    # Phase 3 (2026-11-12): inside a commanded lane change the at-car series is the car vs the commanded reference path — the same
    # substitution the scorer applies (tools/lane_change_analysis.scored_at_car_series), so PhilViz's OOL mask equals the scorer's.
    if d_at_car_raw is not None:
        from tools.lane_change_analysis import scored_at_car_series as _lc_scored
        d_at_car_raw, _ = _lc_scored(f, d_at_car_raw, n)
    if gt_left is not None and gt_right is not None and gt_left.size == n and gt_right.size == n:
        mask, excess, half = gt_out_of_lane_mask(
            OUT_OF_LANE_GT_FRAME, gt_left, gt_right, d_at_car_raw,
            GT_LANE_BOUNDARY_MAX_ABS_M, OUT_OF_LANE_FALLBACK_HALF_WIDTH_M)
        ool_frame = "at_car" if (OUT_OF_LANE_GT_FRAME == "at_car" and d_at_car_raw is not None) else "lookahead"
        out.update({
            "out_of_lane_mask": np.asarray(mask, dtype=bool),
            "out_of_lane_excess_m": np.asarray(excess, dtype=float),
            "out_of_lane_half_width_m": float(half),
            "out_of_lane_frame": ool_frame,
            "out_of_lane_source": "ground_truth_boundaries",
            "gt_left_lane_line_x": gt_left,
            "gt_right_lane_line_x": gt_right,
            "gt_cross_track_at_car": d_at_car_raw,
        })
    else:
        out.update({
            "out_of_lane_mask": None, "out_of_lane_excess_m": None, "out_of_lane_half_width_m": None,
            "out_of_lane_frame": None, "out_of_lane_source": None,
            "gt_left_lane_line_x": gt_left, "gt_right_lane_line_x": gt_right, "gt_cross_track_at_car": d_at_car_raw,
        })

    # ── heading source ────────────────────────────────────────────────────────────────────────────────────────
    ctrl_heading = _read(f, CONTROLLER_HEADING_FIELD, n)
    gt_heading_deg = _read(f, GT_HEADING_FIELD, n)
    rmse, source = scored_heading_rmse(TRAJECTORY_HEADING_SOURCE, ctrl_heading, gt_heading_deg)
    if source == "gt_path_tangent":
        heading = np.radians(gt_heading_deg)
        heading_field = GT_HEADING_FIELD
    elif source == "controller_heading_error":
        heading = ctrl_heading
        heading_field = CONTROLLER_HEADING_FIELD
    else:
        heading, heading_field = None, None
    out.update({
        "heading_error_rad": heading,
        "heading_source": source,
        "heading_field": heading_field,
        "heading_rmse_rad": float(rmse),
    })

    # ── pose clock (2026-12-01) ───────────────────────────────────────────────────────────────────────────────
    # The clock THIS recording's pose-derived lane-change rates were formed on — the scorer's own resolver. A harness or pre-position recording
    # resolves to the stamp whatever the switch says; the label is what tells a reader which clock a lane-change accel number is on.
    _pc = _pose_clock.pose_clock(f)
    out.update({"pose_rate_clock": _pc["clock"], "pose_rate_clock_reason": _pc["reason"], "pose_rate_clock_evidence": _pc.get("evidence")})
    return out


def left_boundary_cross_mask(res: Dict) -> Optional[np.ndarray]:
    """Frames where the car is LEFT of the left lane line, in the scorer's out-of-lane frame.

    'at_car': road-frame d (+right) below −half-width. 'lookahead' (legacy): left line x > 0 in the vehicle frame.
    None when the recording has no GT lane lines.
    """
    if res.get("out_of_lane_source") is None:
        return None
    if res.get("out_of_lane_frame") == "at_car":
        d = np.asarray(res["gt_cross_track_at_car"], dtype=float)
        half = float(res["out_of_lane_half_width_m"])
        return np.isfinite(d) & (d < -half)
    gt_left = np.asarray(res["gt_left_lane_line_x"], dtype=float)
    return np.isfinite(gt_left) & (gt_left > 1e-3) & (np.abs(gt_left) < GT_LANE_BOUNDARY_MAX_ABS_M)


def _stats(arr: Optional[np.ndarray]) -> Dict[str, Optional[float]]:
    if arr is None:
        return {"rmse_m": None, "p95_abs_m": None, "max_abs_m": None}
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"rmse_m": None, "p95_abs_m": None, "max_abs_m": None}
    return {
        "rmse_m": float(np.sqrt(np.mean(a ** 2))),
        "p95_abs_m": float(np.percentile(np.abs(a), 95)),
        "max_abs_m": float(np.max(np.abs(a))),
    }


def labels(res: Dict) -> Dict:
    """JSON-ready summary of a :func:`resolve` result: which field won each switch, plus the headline numbers that
    show why it matters (RMSE in both lateral frames). This is what the API, the header badge and an agent read."""
    ts = res.get("timestamps")
    span = float(ts[-1] - ts[0]) if ts is not None and len(ts) > 1 else None
    return {
        "schema_version": SCHEMA_VERSION,
        "n_frames": res.get("n"),
        "switches": res.get("switches"),
        "lateral_error": {
            "frame": res.get("lateral_error_frame"),
            "field": res.get("lateral_error_field"),
            "lookahead_field": LOOKAHEAD_LATERAL_FIELD,
            "scored": _stats(res.get("lateral_error")),
            "lookahead": _stats(res.get("lateral_error_lookahead")),
            "at_car": _stats(res.get("lateral_error_at_car")),
        },
        "time_base": {
            "mode": res.get("time_base"),
            "field": res.get("time_base_field"),
            "recorded_field": res.get("recorded_field"),
            "recorded_over_base_ratio": res.get("recorded_over_base_ratio"),
            "span_s": span,
            "cadence": dict(res.get("cadence") or cadence_pattern(None), clock_field=res.get("time_base_field")),
        },
        "out_of_lane": {
            "frame": res.get("out_of_lane_frame"),
            "source": res.get("out_of_lane_source"),
            "half_width_m": res.get("out_of_lane_half_width_m"),
            "frames_out": int(np.sum(res["out_of_lane_mask"])) if res.get("out_of_lane_mask") is not None else None,
        },
        "heading": {
            "source": res.get("heading_source"),
            "field": res.get("heading_field"),
            "rmse_deg": float(np.degrees(res["heading_rmse_rad"])) if res.get("heading_rmse_rad") is not None else None,
        },
        "heading_suppression": {
            "source": res.get("heading_gate_source"),
            "frames_suppressed": int(np.sum(np.asarray(res["heading_gate_flag"]) > .5)) if res.get("heading_gate_flag") is not None else None,
        },
        "rate_limit_saturation": {
            "source": res.get("rate_limit_flag_source"),
            "frames_saturated": int(np.sum(np.asarray(res["rate_limit_flag"]) > 0.5)) if res.get("rate_limit_flag") is not None else None,
        },
        "pose_rate": {
            "clock": res.get("pose_rate_clock"),
            "reason": res.get("pose_rate_clock_reason"),
            "evidence": res.get("pose_rate_clock_evidence"),
        },
    }


# ── per-path cache (the frame endpoint is hit once per frame; the arrays are a few thousand floats) ───────────
_CACHE: "OrderedDict[tuple, Dict]" = OrderedDict()
_CACHE_MAX = 8
_CACHE_LOCK = threading.Lock()


def _cache_key(path: Path) -> tuple:
    st = os.stat(path)
    return (str(path), st.st_mtime_ns, st.st_size, tuple(sorted(registry_switches().items())))


def resolve_path(path, n: Optional[int] = None) -> Dict:
    """:func:`resolve` for a recording on disk, cached on (path, mtime, size, registry switches)."""
    path = Path(path)
    key = _cache_key(path) + (n,)
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return hit
    with h5py.File(path, "r") as f:
        res = resolve(f, n)
    with _CACHE_LOCK:
        _CACHE[key] = res
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return res


def resolve_open(f: h5py.File, path, n: Optional[int] = None) -> Dict:
    """:func:`resolve` for a handle that is already open (the frame endpoint), sharing :func:`resolve_path`'s cache."""
    path = Path(path)
    key = _cache_key(path) + (n,)
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return hit
    res = resolve(f, n)
    with _CACHE_LOCK:
        _CACHE[key] = res
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return res


def _manoeuvre_mask(f: h5py.File, n: int):
    """The lane-change manoeuvre frames (the scorer's oscillation-growth exclusion, 2026-11-14); None without a target-lane field."""
    if "control/target_lane_index" not in f:
        return None
    try:
        from tools.lane_change_analysis import window_mask
    except ImportError:  # pragma: no cover
        from lane_change_analysis import window_mask  # type: ignore
    try:
        return np.asarray(window_mask(f, n), dtype=bool)
    except Exception:
        return None


def oscillation_growth(f: h5py.File, frames: Dict) -> Dict:
    """The scorer's oscillation-growth quantities on the resolved frames (T-METRIC-OSC-GROWTH-END-WINDOW, 2026-11-09).

    Every PhilViz consumer that means "is the lateral loop's oscillation growing" (triage ``osc_slope`` / pattern
    ``ctrl_lateral_oscillation``, issue ``lateral_oscillation_growth``, layer-health flag ``oscillation_growth_stretch``)
    reads this dict, so the scorer and PhilViz agree on the frames, the clock, the stationary windows and the slope.
    """
    n = int(frames.get("n") or 0)
    e = frames.get("lateral_error")
    t = frames.get("time_s")
    if e is None or t is None or n == 0:
        return oscillation_envelope_growth(None, None, None, None)
    kappa = _read(f, "control/curvature_map_abs", n)
    speed = _read(f, "vehicle/speed", n)
    return oscillation_envelope_growth(
        np.asarray(e, dtype=float)[:n], np.asarray(t, dtype=float)[:n], kappa, speed, n_frames=n,
        mpc_e_lat=_read(f, "control/mpc_e_lat", n), mpc_using_ground_truth=mpc_state_feedback_active(f, n),
        gt_path_curvature=_read(f, "ground_truth/path_curvature", n), exclude_mask=_manoeuvre_mask(f, n),
    )


def oscillation_growth_frame_mask(osc: Dict, n: int) -> np.ndarray:
    """Boolean per-frame mask of the GROWING stretches in an :func:`oscillation_growth` result."""
    mask = np.zeros(int(n), dtype=bool)
    for st in osc.get("oscillation_stretches") or []:
        if st.get("growing"):
            a, b = int(st["frame_start"]), int(st["frame_end"])
            mask[max(0, a):min(int(n), b + 1)] = True
    return mask


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()
