#!/usr/bin/env python3
"""Identify Unity's brake actuator map from a recording: delivered deceleration per brake input, by speed.

Why (2026-11-04, T-ACC-BRAKE-ACTUATOR-SATURATION): the WheelCollider brake locked the wheels at ANY input below ~9 m/s
(brake 0.005 → −3.8 m/s² one frame later, same as brake 1.0) while the controller and the harness assumed a proportional
brake; the h6 close-gap limit cycle hid behind that for 25 days. The contract since the fix is decel = 5·brake. This CLI
prints the measured map so that contract is checked in one command, before and after any Unity or controller change.

    python3 tools/analyze/brake_actuator_map.py --latest
    python3 tools/analyze/brake_actuator_map.py data/recordings/recording_20261103_040934.h5 [--json]
    python3 tools/analyze/brake_actuator_map.py --all-tracks        # one line per track (latest recording each)

Exit code: 1 if a step response is found (small requests delivered at ≤ −2 m/s²), 0 otherwise.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from tools.actuator_map import brake_input_arrays, brake_response, format_text, wheel_slip_by_speed  # noqa: E402


def _latest_recording() -> Path:
    recs = sorted((REPO_ROOT / "data" / "recordings").glob("recording_*.h5"), key=lambda p: p.stat().st_mtime)
    if not recs:
        sys.exit("no recordings under data/recordings/")
    return recs[-1]


def latest_per_track(recordings_dir="data/recordings"):
    """Verbatim from memory reference_hdf5_track_id (feedback_sweep_use_latest_per_track_verbatim)."""
    best = {}  # track_id → (mtime, path)
    for path in glob.glob(f"{recordings_dir}/*.h5"):
        size = os.path.getsize(path)
        if size < 500_000: continue  # skip aborted runs
        try:
            with h5py.File(path, 'r') as f:
                if 'metadata' not in f.attrs: continue
                meta = json.loads(f.attrs['metadata'])
                tid = meta['recording_provenance']['track_id']
                frames = meta.get('total_frames', 0)
                if frames < 200: continue
                # Experiment runs (steer injection, config/exp_*.yaml, a launch-overridden start speed or start point) are not a track's sample (T-LINT-INJECTION-ARM, 2026-11-09)
                if 'meta/runtime_config_json' in f:
                    snap = json.loads(f['meta/runtime_config_json'][0])
                    inj = ((snap.get('experiment') or {}).get('steering_injection') or {}).get('enabled')
                    if inj or os.path.basename(snap.get('config_overlay_path') or '').startswith('exp_'): continue
                    if (snap.get('track') or {}).get('ego_initial_speed_source') == 'launch_option': continue
                    if (snap.get('track') or {}).get('start_position_source') == 'launch_option': continue
                mtime = os.path.getmtime(path)
                if tid not in best or mtime > best[tid][0]:
                    best[tid] = (mtime, path)
        except Exception:
            continue
    return {tid: path for tid, (_, path) in best.items()}


def analyze(path: Path) -> tuple[dict, str]:
    with h5py.File(path, "r") as f:
        if "vehicle/speed" not in f:
            raise SystemExit(f"{path.name}: no vehicle/speed")
        v = np.asarray(f["vehicle/speed"][:], dtype=float)
        tkey = "vehicle/unity_time" if "vehicle/unity_time" in f else "vehicle/timestamps"
        t = np.asarray(f[tkey][:], dtype=float)
        b, source = brake_input_arrays(f)
        if b is None:
            raise SystemExit(f"{path.name}: no brake field")
        th = np.asarray(f["control/throttle"][:], dtype=float) if "control/throttle" in f else None
        ap = np.asarray(f["vehicle/brake_accel_applied_mps2"][:], dtype=float) if "vehicle/brake_accel_applied_mps2" in f else None
        return brake_response(v, t, b, th, ap), source


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recording", nargs="?", help="HDF5 recording (default: --latest)")
    ap.add_argument("--latest", action="store_true")
    ap.add_argument("--all-tracks", action="store_true", help="latest recording per track_id, one summary line each")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.all_tracks:
        picks = latest_per_track(str(REPO_ROOT / "data" / "recordings"))
        rows, any_step = [], False
        print(f"{'track':34s} {'recording':30s} {'small-req n':>11s} {'p50 m/s²':>9s}  verdict")
        for tid in sorted(picks):
            try:
                resp, src = analyze(Path(picks[tid]))
            except SystemExit as exc:
                print(f"{tid:34s} {os.path.basename(picks[tid]):30s} {exc}")
                continue
            s = resp["small_request"]
            any_step |= resp["step_response"]
            tag = "STEP" if resp["step_response"] else ("ok" if s["n"] >= 20 else "n/a")
            print(f"{tid:34s} {os.path.basename(picks[tid]):30s} {s['n']:>11d} {(s['p50'] if s['p50'] is not None else float('nan')):>9.2f}  {tag}")
            rows.append({"track_id": tid, "recording": picks[tid], **resp})
        if args.json:
            print(json.dumps(rows, indent=2))
        return 1 if any_step else 0

    path = Path(args.recording) if args.recording and not args.latest else _latest_recording()
    if not path.exists():
        sys.exit(f"not found: {path}")
    resp, src = analyze(path)
    if args.json:
        print(json.dumps({"recording": str(path), "brake_source": src, **resp}, indent=2))
    else:
        print(f"{path.name}")
        print(format_text(resp, brake_source=src))
        # Tyre (T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS, 2026-11-08): forward slip by speed bin — the plant map's other actuator
        try:
            with h5py.File(path, "r") as f:
                if "vehicle/wheel_forward_slip" in f and "vehicle/speed" in f:
                    ws = wheel_slip_by_speed(f["vehicle/speed"][:], f["vehicle/wheel_forward_slip"][:],
                                             f["control/throttle"][:] if "control/throttle" in f else None,
                                             f["control/brake"][:] if "control/brake" in f else None)
                    sub = int(np.max(f["vehicle/tyre_substeps"][:])) if "vehicle/tyre_substeps" in f and len(f["vehicle/tyre_substeps"]) else None
                    if ws is not None:
                        print(f"\nTyre ({'tyre_substeps ' + str(sub) if sub is not None else 'legacy single-step player'}): {ws['summary']}")
                        for b in ws["bins"]:
                            print(f"   {b['speed_lo']:4.0f}-{b['speed_hi']:2.0f} m/s  n={b['n']:4d}  |slip| median {b['slip_median']:.3f}  sign flips {100 * b['sign_flip_frac']:3.0f} %")
        except Exception as exc:  # report-only
            print(f"Tyre: unavailable ({exc!r})")
    return 1 if resp["step_response"] else 0


if __name__ == "__main__":
    sys.exit(main())
