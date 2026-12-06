#!/usr/bin/env python3
"""Describe MPC reference terms on recorded clocks; correlations are not causal evidence.

The historical lookahead bundle is d + Ld*sin(body_heading) + Ld**2*kappa/2.
Ld may be a PP proxy, and this body heading is not the active course/yaw-lead
controller state. This diagnostic neither identifies damping nor authorizes a
controller/configuration change. See the perception-led lane-feedback plan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT, ROOT / "tools"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from tools import pose_clock  # noqa: E402
from tools.drive_summary_core import select_time_base  # noqa: E402

SCHEMA_VERSION = "mpc_term_roles_v2"
LEAD_TIMES_S = (0.1, 0.3, 0.5)
MAX_GAP_S = pose_clock.MAX_FRAME_GAP_S
COMPARE_RECORDINGS = [
    ("H2 baseline", "data/recordings/recording_20260418_195233.h5"),
    ("H2 Frenet G2 failure", "data/recordings/recording_20260419_140403.h5"),
    ("H2 at-car probe", "data/recordings/recording_20260419_165036.h5"),
    ("mixed_radius at-car probe", "data/recordings/recording_20260419_165335.h5"),
]


def _corr(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 10 or np.std(x[valid]) < 1e-9 or np.std(y[valid]) < 1e-9:
        return None
    return float(np.corrcoef(x[valid], y[valid])[0, 1])


def _segments(t, valid):
    indices = np.flatnonzero(valid)
    if not len(indices):
        return []
    delta = np.diff(t[indices])
    cuts = np.flatnonzero((np.diff(indices) != 1) | (delta <= 0) | (delta > MAX_GAP_S)) + 1
    return np.split(indices, cuts)


def _derivative(t, x, valid):
    result = np.full(len(x), np.nan)
    for indices in _segments(t, valid & np.isfinite(x)):
        if len(indices) >= 3:
            result[indices] = np.gradient(x[indices], t[indices], edge_order=2)
    return result


def _lead(t, x, lead_s, valid):
    result = np.full(len(x), np.nan)
    for indices in _segments(t, valid & np.isfinite(x)):
        if len(indices) >= 2:
            query = t[indices] + lead_s
            result[indices] = np.interp(query, t[indices], x[indices], left=np.nan, right=np.nan)
    return result


def _spectrum(t, x, valid):
    segments = _segments(t, valid & np.isfinite(x))
    indices = max(segments, key=len, default=np.array([], dtype=int))
    if len(indices) < 64:
        return None
    tx, xx = t[indices], x[indices]
    dt = float(np.median(np.diff(tx)))
    uniform = np.arange(tx[0], tx[-1], dt)
    if len(uniform) < 64:
        return None
    values = np.interp(uniform, tx, xx)
    values -= np.polyval(np.polyfit(uniform - uniform[0], values, 1), uniform - uniform[0])
    power = np.abs(np.fft.rfft(values * np.hanning(len(values)))) ** 2
    if power[1:].sum() < 1e-18:
        return None
    peak = int(np.argmax(power[1:])) + 1
    return {"peak_hz": float(np.fft.rfftfreq(len(values), dt)[peak]),
            "ac_power_fraction": float(power[peak] / power[1:].sum()),
            "start_frame": int(indices[0]), "end_frame": int(indices[-1]),
            "duration_s": float(tx[-1] - tx[0]), "uniform_dt_s": dt,
            "method": "longest contiguous active segment; interpolated, linear detrend, Hann window"}


def _clock(f, n):
    if "vehicle/timestamps" in f:
        selected = select_time_base(f, np.asarray(f["vehicle/timestamps"][:], dtype=float))
        if selected["time_base"] == "recorded":
            raise ValueError("No verified recording clock; refusing an assumed cadence")
        stamps = np.asarray(selected["timestamps"], dtype=float)
        info = {k: v for k, v in selected.items() if k != "timestamps"}
    elif "vehicle/unity_time" in f:
        stamps = np.asarray(f["vehicle/unity_time"][:], dtype=float)
        info = {"time_base": "unity_time", "time_base_field": "vehicle/unity_time",
                "recorded_over_base_ratio": None}
    else:
        raise ValueError("No verified recording clock; refusing an assumed cadence")
    if len(stamps) != n or not np.all(np.isfinite(stamps)) or np.any(np.diff(stamps) <= 0):
        raise ValueError("Recording clock must be finite, increasing and signal-aligned")
    pc = pose_clock.pose_clock(f, n)
    times = np.asarray(pc["t"], dtype=float) if pc["t"] is not None else stamps.copy()
    if len(times) != n or not np.all(np.isfinite(times)) or np.any(np.diff(times) < 0):
        raise ValueError("Pose clock must be finite, nondecreasing and signal-aligned")
    info.update({"pose_clock": pc["clock"], "pose_clock_reason": pc["reason"],
                 "pose_clock_evidence": pc.get("evidence"),
                 "capture_dt_median_s": float(np.median(np.diff(stamps))),
                 "capture_duration_s": float(stamps[-1] - stamps[0]),
                 "rate_duplicate_pose_frames": int(np.count_nonzero(np.diff(times) == 0)),
                 "max_gap_s": MAX_GAP_S})
    return times, info


def _load_signals(f):
    def read(key, required=True):
        if key in f:
            return np.asarray(f[key][:], dtype=float)
        if required:
            raise KeyError(f"Missing required field: {key}")
        return None

    body = read("vehicle/heading_delta_deg") * np.pi / 180.0
    sig = {"e_h": body,
           "controller_heading": read("control/mpc_gt_heading_error_rad"),
           "d_at_car": read("control/mpc_gt_cross_track_at_car_m"),
           "lookahead": read("control/mpc_gt_cross_track_lookahead_m"),
           "speed": read("vehicle/speed", False)}
    n = len(sig["e_h"])
    sources = {"heading": "vehicle/heading_delta_deg (body relative to road, converted to radians)",
               "controller_heading": "control/mpc_gt_heading_error_rad (active MPC state; course/yaw-lead on current baseline)",
               "Ld": "control/pp_lookahead_distance (proxy, not identified MPC depth)"}
    sig["kappa_ref"] = None
    for key in ("control/mpc_kappa_ref", "control/curvature_preview_abs", "control/curvature_primary_abs"):
        sig["kappa_ref"] = read(key, False)
        if sig["kappa_ref"] is not None:
            sources["curvature"] = key
            break
    if sig["kappa_ref"] is None:
        raise KeyError("No curvature reference; do not silently substitute zero")
    sig["Ld"] = read("control/pp_lookahead_distance", False)
    if sig["Ld"] is None:
        sig["Ld"] = np.full(n, 8.0)
        sources["Ld"] = "assumed 8 m; amplitude diagnostics unsupported as exact MPC terms"
    key = "control/mpc_e_lat_reference_source"
    sig["ref_source"] = np.asarray([s.decode() if isinstance(s, bytes) else str(s)
                                    for s in f[key][:]]) if key in f else np.full(n, "unknown")
    for key, value in sig.items():
        if value is not None and (value.ndim != 1 or len(value) != n):
            raise ValueError(f"Signal {key} must be one-dimensional and frame-aligned")
    return sig, sources


def summarize(sig, t):
    active = np.isfinite(sig["e_h"]) & ~np.isin(sig["ref_source"], ["inactive", "fallback_pp"])
    if sig["speed"] is not None:
        active &= np.isfinite(sig["speed"]) & (sig["speed"] > 2.0)
    # One rate sample per pose; do not manufacture derivatives from duplicate physics states.
    rate_valid = active & np.r_[True, np.diff(t) > 0]
    terms = {"ld_sin_eh": sig["Ld"] * np.sin(sig["e_h"]),
             "ld2_k_half": sig["Ld"] ** 2 * sig["kappa_ref"] / 2,
             "d_at_car": sig["d_at_car"], "body_heading_rad": sig["e_h"],
             "active_mpc_heading_rad": sig["controller_heading"]}
    derivative = _derivative(t, sig["e_h"], rate_valid)
    masks = {"all": active, "straight": active & (np.abs(sig["kappa_ref"]) < .003),
             "curve": active & (np.abs(sig["kappa_ref"]) >= .003)}
    rows = {}
    for name, mask in masks.items():
        lead = {str(seconds): _corr(terms["ld_sin_eh"][mask],
                                   _lead(t, sig["e_h"], seconds, rate_valid)[mask])
                for seconds in LEAD_TIMES_S}
        rows[name] = {"frames": int(mask.sum()),
                      "heading_derivative_corr": _corr(terms["ld_sin_eh"][mask], derivative[mask]),
                      "zero_lag_heading_corr": _corr(terms["ld_sin_eh"][mask], sig["e_h"][mask]),
                      "lead_heading_corr": lead,
                      "curvature_self_corr": _corr(terms["ld2_k_half"][mask], sig["kappa_ref"][mask])}
    amplitudes = {}
    for name, value in terms.items():
        finite = np.abs(value[active & np.isfinite(value)])
        amplitudes[name] = dict(zip(("abs_p50", "abs_p95", "abs_max"),
                                    map(float, np.percentile(finite, [50, 95, 100])))) if len(finite) else None
    source, counts = np.unique(sig["ref_source"], return_counts=True)
    return {"total_frames": len(t), "excluded_inactive_or_fallback_frames": int(np.isin(sig['ref_source'], ['inactive', 'fallback_pp']).sum()),
            "active_definition": "finite body heading, not MPC inactive/fallback_pp; speed >2 m/s when available; Stanley/tight-curve phases excluded",
            "groups": rows, "amplitudes": amplitudes,
            "heading_spectrum": _spectrum(t, sig["e_h"], rate_valid),
            "reference_sources": dict(zip(source.tolist(), map(int, counts)))}


def analyze(path, label=None):
    path = Path(path).resolve()
    with h5py.File(path, "r") as recording:
        signals, sources = _load_signals(recording)
        times, clock = _clock(recording, len(signals["e_h"]))
        result = summarize(signals, times)
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    result.update({"path": str(path), "label": label or path.name, "clock": clock, "signal_sources": sources,
                   "recording_sha256": digest})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="*")
    parser.add_argument("--compare", action="store_true", help="Analyze the four historical April sources")
    parser.add_argument("--json", type=Path, help="Write a reproducible structured report")
    args = parser.parse_args()
    cases = COMPARE_RECORDINGS if args.compare else [(None, path) for path in args.recordings]
    if not cases:
        parser.error("Provide recordings or --compare")
    reports, errors = [], []
    for label, path in cases:
        try:
            report = analyze(path, label)
            reports.append(report)
            print(json.dumps(report, indent=2, allow_nan=False))
        except (OSError, ValueError, KeyError) as error:
            errors.append({"path": path, "error": str(error)})
            print(f"ERROR {path}: {error}", file=sys.stderr)
    payload = {"schema_version": SCHEMA_VERSION, "reports": reports, "errors": errors,
               "interpretation": ["Correlations do not prove damping, preview or stability.",
                                  "Compare lead correlations with zero lag; autocorrelation is not preview proof.",
                                  "Curvature self-correlation is algebraic, not independent feedforward coverage.",
                                  "No configuration activation decision follows from this tool."]}
    if args.json:
        args.json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
