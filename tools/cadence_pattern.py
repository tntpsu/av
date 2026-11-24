"""The control loop's cadence PATTERN of a recording (T-CADENCE-PATTERN-NOT-RECORDED, 2026-11-24).

A median frame interval of 50 ms does not say the loop is regular. With the display awake Unity is vsync-locked at 60 Hz and the loop
consumes 2, 3 or 4 render frames per control frame (33.3 / 50.0 / 66.7 ms): a run that splits 40 % / 41 % / 17 % across those three and a
run that is 83 % at 50 ms have the same median, and on 2026-11-07 they were two different lateral loops (H2 Control 99.0–99.6 vs 94.8).
The one number that separates them is the REGULAR-50 ms FRACTION — the share of frame intervals inside REGULAR_WINDOW_MS — read on the clock
the scorer differentiates against (`scoring_frames.resolve(f)["timestamps"]`). It equals the share of control frames that consumed exactly
three render frames (`vehicle/unity_frame_count`), which is reported beside it with the render rate. Quote the fraction, and its window,
beside the median dt with any lateral number. ONE definition for the lint header, analyze, the PhilViz `/scoring-frames` labels and the
suite ledger.

The render rate is the display state, and it has THREE clusters in the pool (1,624 recordings, 2026-11-24): vsync-locked 58.69–60.00 Hz
(n 785, mean interval 46.6 ms); free-running 56.58–58.51 Hz (n 767, any hour, median 35.4 / mean 47.5 ms); free-running 54.03–54.96 Hz
(n 72, every one between 03:00 and 04:59 since 2026-11-08, median 40.5 / mean 52.2 ms). The label is read from the interval pattern and
the render state is printed beside it; the two disagreed on 6 of the 1,624, and the line says so when they do.

    python3 tools/cadence_pattern.py <recording.h5> [...]        one line per recording
    python3 tools/cadence_pattern.py --hist <recording.h5>       the interval histogram, 1 ms bins
    python3 tools/cadence_pattern.py --pool [--since YYYYMMDD] [--budget-g 0.12] [--track ID] [--json rows.json]
                                                                 the pool's lateral numbers per track x pattern
    python3 tools/cadence_pattern.py --rows rows.json [filters]  the same report from saved rows (scan once, slice many)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
REGULAR_WINDOW_MS = (47.0, 53.0)   # 3 render frames at 60 Hz = 50.0 ms, ±3 ms. The 2026-11-16 note read ±6 ms: the two are not comparable
REGULAR_FRACTION_MIN = 0.80        # label split only, NOT identified: the pool's awake fraction runs 0.25–0.83 with lumps at 0.35–0.50 and 0.65–0.75
AWAKE_LUMP_SPLIT = 0.60            # the trough between those two lumps (697 below, 82 at or above) — the pool report's two-group comparison
MIN_INTERVALS = 40
VSYNC_RENDER_HZ_MIN = 58.6         # the pool's empty band is 58.51–58.69 Hz
FREE_RUNNING_SPLIT_HZ = 56.0       # ... and 54.96–56.58 Hz between the two free-running clusters
POOL_MIN_FRAMES = 400
PATTERNS = ("asleep", "awake-mixed", "awake-regular", "slow", "unknown")
F_RENDER_FRAMES = "vehicle/unity_frame_count"
F_RENDER_TIME = "vehicle/unity_time"
F_STEERING = "control/steering"


def cadence_pattern(timestamps, render_frame_count=None, render_time=None) -> Dict[str, Any]:
    """The interval statistics of one clock series (seconds) and the report-only pattern label.

    asleep         median interval below the regular window (the render runs free, the loop alternates 2 / 4 render frames). The median
                   sits there only while the 2-frame share is above one half: 0.54–0.70 on the pool's 835, never observed under it
    awake-mixed    median inside the window, regular fraction < REGULAR_FRACTION_MIN
    awake-regular  median inside the window, regular fraction >= REGULAR_FRACTION_MIN
    slow           median above the window (e.g. the inter-frame writer off: ~12 Hz)
    unknown        fewer than MIN_INTERVALS intervals

    ``render_frame_count`` / ``render_time`` (Unity's frame counter and clock, per recorded frame) add the render rate and the share of
    control frames that consumed 2 / 3 / 4 render frames, and ``render_state``; None on a recording without the counter.
    """
    out: Dict[str, Any] = {"pattern": "unknown", "n_intervals": 0, "dt_median_ms": None, "dt_mean_ms": None, "regular_fraction": None,
                           "regular_window_ms": list(REGULAR_WINDOW_MS), "render_hz": None, "render_state": None,
                           "render_frames_per_control": None}
    if render_frame_count is not None and render_time is not None:
        fc = np.asarray(render_frame_count, dtype=float).ravel(); rt = np.asarray(render_time, dtype=float).ravel()
        m = min(fc.size, rt.size)
        if m > MIN_INTERVALS and rt[m - 1] > rt[0] and fc[m - 1] > fc[0]:
            d = np.diff(fc[:m])
            shares = {str(k): float(np.mean(d == k)) for k in (2, 3, 4)}
            shares["other"] = max(0.0, 1.0 - sum(shares.values()))
            out["render_hz"] = float((fc[m - 1] - fc[0]) / (rt[m - 1] - rt[0]))
            out["render_state"] = render_state(out["render_hz"])
            out["render_frames_per_control"] = shares
    if timestamps is None:
        return out
    t = np.asarray(timestamps, dtype=float).ravel()
    dt = np.diff(t[np.isfinite(t)]) * 1000.0
    n = int(dt.size)
    out["n_intervals"] = n
    if n == 0:
        return out
    lo, hi = REGULAR_WINDOW_MS
    regular = float(np.mean((dt >= lo) & (dt <= hi)))
    med = float(np.median(dt))
    out.update({"dt_median_ms": med, "dt_mean_ms": float(np.mean(dt)), "regular_fraction": regular})
    out["pattern"] = pattern_label(med, regular, n)
    return out


def pattern_label(dt_median_ms: Optional[float], regular_fraction: Optional[float], n_intervals: int) -> str:
    if dt_median_ms is None or regular_fraction is None or n_intervals < MIN_INTERVALS:
        return "unknown"
    lo, hi = REGULAR_WINDOW_MS
    if dt_median_ms < lo:
        return "asleep"
    if dt_median_ms > hi:
        return "slow"
    return "awake-regular" if regular_fraction >= REGULAR_FRACTION_MIN else "awake-mixed"


def render_state(render_hz: Optional[float]) -> Optional[str]:
    if render_hz is None:
        return None
    return "vsync-locked" if render_hz >= VSYNC_RENDER_HZ_MIN else "free-running"


def label_disagrees_with_render(pattern: Optional[str], state: Optional[str]) -> bool:
    """The label names a display state from the interval pattern; the render rate measures it. `slow` / `unknown` name none."""
    if state is None or pattern not in ("asleep", "awake-mixed", "awake-regular"):
        return False
    return pattern.startswith("awake") != (state == "vsync-locked")


def format_cadence(c: Optional[Dict[str, Any]], clock_field: Optional[str] = None) -> str:
    """One line: the label, the fraction with its window, the median and the clock it was read on, then the render-frame split."""
    if not c or c.get("regular_fraction") is None:
        return "unknown (no clock)"
    lo, hi = c.get("regular_window_ms") or REGULAR_WINDOW_MS
    field = clock_field or c.get("clock_field")
    line = (f"{c['pattern']} — regular-50 ms fraction {c['regular_fraction']:.2f} ({lo:.0f}–{hi:.0f} ms), median dt {c['dt_median_ms']:.1f} ms "
            f"(mean {c['dt_mean_ms']:.1f})" + (f" on {field}" if field else ""))
    fpc = c.get("render_frames_per_control")
    if fpc and c.get("render_hz") is not None:
        state = c.get("render_state") or render_state(c["render_hz"])
        line += (f"; render {c['render_hz']:.1f} Hz {state}, render frames per control frame 2 / 3 / 4 = "
                 f"{fpc['2']:.2f} / {fpc['3']:.2f} / {fpc['4']:.2f}")
        if label_disagrees_with_render(c.get("pattern"), state):
            line += f" — the interval pattern reads {c['pattern']} on a {state} render: read the histogram (--hist) before using the label"
    return line


def _backend():
    for p in (REPO_ROOT, REPO_ROOT / "tools"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from tools.debug_visualizer.backend import invariant_lint as il, scoring_frames as sf
    return sf, il


def recording_cadence(path) -> Dict[str, Any]:
    """The cadence pattern of a recording on the scorer's clock — the dict `scoring_frames.labels(...)["time_base"]["cadence"]` carries."""
    sf, _ = _backend()
    return sf.labels(sf.resolve_path(path))["time_base"]["cadence"]


def interval_histogram(path, lo_ms: int = 0, hi_ms: int = 120) -> List[str]:
    import h5py
    sf, _ = _backend()
    with h5py.File(str(path), "r") as f:
        res = sf.resolve(f)
    ts = res.get("timestamps")
    if ts is None or len(ts) < 2:
        return ["no clock"]
    dt = np.diff(np.asarray(ts, dtype=float)) * 1000.0
    counts, edges = np.histogram(dt, bins=np.arange(lo_ms, hi_ms + 1, 1.0))
    lines = [f"interval histogram on {res.get('time_base_field')} ({dt.size} intervals; "
             f"{int(np.sum((dt < lo_ms) | (dt >= hi_ms)))} outside {lo_ms}–{hi_ms} ms)"]
    for c, e in zip(counts, edges[:-1]):
        if c:
            lines.append(f"  {e:5.0f} ms  {c / dt.size:6.3f}  {'#' * int(round(60 * c / dt.size))}")
    return lines


# ── the pool: lateral numbers against the pattern ──────────────────────────────────────────────────────────────
def lateral_numbers(f, res: Dict, sf) -> Dict[str, Any]:
    """The scorer's lateral quantities the cadence is read against, on the scorer's frames: the at-car RMSE, the oscillation envelope
    of the stationary windows (Control "Oscillation Growth"'s own windows) and the steering std inside those stretches."""
    lat = sf.labels(res)["lateral_error"]
    osc = sf.oscillation_growth(f, res)
    stretches = osc.get("oscillation_stretches") or []
    w = np.asarray([s["n_windows"] for s in stretches], dtype=float)
    out = {"lat_frame": lat.get("frame"), "lat_rmse_m": (lat.get("scored") or {}).get("rmse_m"),
           "osc_windows": int(w.sum()) if w.size else 0, "osc_env_mm": None, "osc_env_p95_mm": None, "steer_std": None,
           "osc_slope_mmps": 1000.0 * float(osc.get("oscillation_rms_growth_slope_mps") or 0.0),
           "osc_growing": int(sum(1 for s in stretches if s.get("growing")))}
    if not w.size:
        return out
    out["osc_env_mm"] = 1000.0 * float(np.average([s["rms_mean_m"] for s in stretches], weights=w))
    if osc.get("oscillation_rms_window_p95_m") is not None:
        out["osc_env_p95_mm"] = 1000.0 * float(osc["oscillation_rms_window_p95_m"])
    if F_STEERING in f:
        steer = np.asarray(f[F_STEERING][:], dtype=float).ravel()
        stds = [float(np.std(steer[int(s["frame_start"]):int(s["frame_end"]) + 1])) for s in stretches]
        out["steer_std"] = float(np.average(stds, weights=w))
    return out


def pool_row(path: Path) -> Optional[Dict[str, Any]]:
    import h5py
    sf, il = _backend()
    with h5py.File(str(path), "r") as f:
        try:
            meta = json.loads(f.attrs["metadata"]) if "metadata" in f.attrs else {}
        except Exception:
            meta = {}
        track = (meta.get("recording_provenance") or {}).get("track_id")
        res = sf.resolve(f)
        if not track or int(res.get("n") or 0) < POOL_MIN_FRAMES:
            return None
        cfg = il.read_snapshot(f) or {}
        row = {"recording": path.name, "track_id": track, "frames": int(res["n"]), "experiment": il.experiment_arm(cfg),
               "budget_g": (cfg.get("trajectory") or {}).get("lateral_accel_budget_g")}
        row.update(sf.labels(res)["time_base"]["cadence"])
        row.update(lateral_numbers(f, res, sf))
    return row


def _ledger_scores(ledger: Path) -> Dict[str, Dict[str, Any]]:
    """recording → the last ledger row's Control / overall (rows are appended, so the last one is the current scorer's)."""
    out: Dict[str, Dict[str, Any]] = {}
    if not ledger.exists():
        return out
    for line in ledger.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        out[r.get("recording")] = {"control": (r.get("layers") or {}).get("Control"), "overall": r.get("overall")}
    return out


def _med(rows: List[Dict[str, Any]], key: str) -> Optional[float]:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return float(np.median(vals)) if vals else None


def _fmt(v: Optional[float], spec: str) -> str:
    return format(v, spec) if v is not None else "-".rjust(len(format(0.0, spec)))


def pool_group(row: Dict[str, Any]) -> str:
    """The pool table's row key: the label, with `asleep` split into the two free-running render clusters."""
    if row["pattern"] != "asleep" or row.get("render_hz") is None or row["render_hz"] >= VSYNC_RENDER_HZ_MIN:
        return row["pattern"]
    return f"asleep {'<' if row['render_hz'] < FREE_RUNNING_SPLIT_HZ else '≥'}{FREE_RUNNING_SPLIT_HZ:.0f} Hz"


POOL_GROUPS = (f"asleep <{FREE_RUNNING_SPLIT_HZ:.0f} Hz", f"asleep ≥{FREE_RUNNING_SPLIT_HZ:.0f} Hz") + PATTERNS


def pool_report(rows: List[Dict[str, Any]]) -> List[str]:
    """Per track x pattern (asleep split by render cluster): the fraction's range and the medians of the lateral numbers; then INSIDE
    awake, per track, the two fraction lumps side by side and the rank correlation of each lateral number with the fraction; then the
    label-vs-render-rate disagreements."""
    tracks = sorted({r["track_id"] for r in rows})
    tw = max([len(t) for t in tracks] + [5])
    lines = [f"CADENCE POOL — {len(rows)} recordings, regular window {REGULAR_WINDOW_MS[0]:.0f}–{REGULAR_WINDOW_MS[1]:.0f} ms, "
             f"lateral numbers on the scorer's frames (medians per cell)",
             f"{'track':<{tw}} {'pattern':<14} {'n':>3}  {'fraction med [min–max]':<23} {'mean ms':>7} {'RMSE m':>7} {'env mm':>7} {'p95 mm':>7} "
             f"{'steer σ':>8} {'growing':>7} {'Control (n)':>12}"]
    for tr in tracks:
        for pat in POOL_GROUPS:
            cell = [r for r in rows if r["track_id"] == tr and pool_group(r) == pat]
            if not cell:
                continue
            fr = [r["regular_fraction"] for r in cell if r.get("regular_fraction") is not None]
            ctl = [r for r in cell if r.get("control") is not None]
            lines.append(f"{tr:<{tw}} {pat:<14} {len(cell):>3}  "
                         f"{(f'{np.median(fr):.2f} [{min(fr):.2f}–{max(fr):.2f}]' if fr else '-'):<23} {_fmt(_med(cell, 'dt_mean_ms'), '7.1f')} "
                         f"{_fmt(_med(cell, 'lat_rmse_m'), '7.3f')} {_fmt(_med(cell, 'osc_env_mm'), '7.1f')} "
                         f"{_fmt(_med(cell, 'osc_env_p95_mm'), '7.1f')} {_fmt(_med(cell, 'steer_std'), '8.4f')} "
                         f"{sum(1 for r in cell if r.get('osc_growing')):>7} "
                         f"{(_fmt(_med(ctl, 'control'), '6.1f') + f' ({len(ctl)})'):>12}")
    lines += ["", f"Inside awake, fraction < {AWAKE_LUMP_SPLIT:.2f} vs >= {AWAKE_LUMP_SPLIT:.2f} — tracks with >= 2 runs in each "
                  f"(n: RMSE m / envelope mm / steer σ, medians):"]
    any_lump = False
    for tr in tracks:
        awake = [r for r in rows if r["track_id"] == tr and r["pattern"] in ("awake-mixed", "awake-regular")]
        low = [r for r in awake if r["regular_fraction"] < AWAKE_LUMP_SPLIT]
        high = [r for r in awake if r["regular_fraction"] >= AWAKE_LUMP_SPLIT]
        if len(low) < 2 or len(high) < 2:
            continue
        any_lump = True
        cells = [f"{len(g)}: {_fmt(_med(g, 'lat_rmse_m'), '.3f')} / {_fmt(_med(g, 'osc_env_mm'), '.1f')} / {_fmt(_med(g, 'steer_std'), '.4f')}"
                 for g in (low, high)]
        lines.append(f"  {tr:<{tw}} low {cells[0]}   high {cells[1]}")
    if not any_lump:
        lines.append("  (none)")
    lines += ["", "Inside awake (mixed + regular), Spearman rho of each number with the fraction — tracks with >= 6 awake runs:"]
    try:
        from scipy.stats import spearmanr
    except ImportError:  # pragma: no cover
        spearmanr = None
    any_rho = False
    for tr in tracks:
        cell = [r for r in rows if r["track_id"] == tr and r["pattern"] in ("awake-mixed", "awake-regular")]
        if len(cell) < 6 or spearmanr is None:
            continue
        parts = []
        for key, name in (("lat_rmse_m", "RMSE"), ("osc_env_mm", "env"), ("steer_std", "steer σ")):
            pairs = [(r["regular_fraction"], r[key]) for r in cell if r.get(key) is not None]
            if len(pairs) >= 6 and len({p[0] for p in pairs}) > 1 and len({p[1] for p in pairs}) > 1:
                rho, p = spearmanr([a for a, _ in pairs], [b for _, b in pairs])
                parts.append(f"{name} {rho:+.2f} (p {p:.2f}, n {len(pairs)})")
        if parts:
            any_rho = True
            fr = [r["regular_fraction"] for r in cell]
            lines.append(f"  {tr:<{tw}} fraction {min(fr):.2f}–{max(fr):.2f}: " + ", ".join(parts))
    if not any_rho:
        lines.append("  (none)")
    bad = [r for r in rows if label_disagrees_with_render(r["pattern"], render_state(r.get("render_hz")))]
    lines += ["", f"Label (median dt) vs render rate (vsync-locked >= {VSYNC_RENDER_HZ_MIN} Hz): {len(bad)} disagreement(s) "
                  f"of {sum(1 for r in rows if r.get('render_hz') is not None)} with a frame counter"]
    for r in bad[:12]:
        lines.append(f"  {r['recording']}  {r['track_id']}  {r['pattern']}  median {r['dt_median_ms']:.1f} ms  render {r['render_hz']:.1f} Hz  "
                     f"fraction {r['regular_fraction']:.2f}")
    return lines


def scan_pool(recordings_dir: Path, since: Optional[str] = None, track: Optional[str] = None, budget_g: Optional[float] = None,
              include_experiments: bool = False, ledger: Optional[Path] = None, progress=None) -> List[Dict[str, Any]]:
    scores = _ledger_scores(ledger) if ledger else {}
    rows: List[Dict[str, Any]] = []
    paths = sorted(p for p in Path(recordings_dir).glob("recording_*.h5") if since is None or p.stem.replace("recording_", "")[:8] >= since)
    for i, p in enumerate(paths):
        if progress and i % 50 == 0:
            progress(f"{i}/{len(paths)}")
        try:
            row = pool_row(p)
        except Exception as exc:
            if progress:
                progress(f"skip {p.name}: {exc!r}")
            continue
        if row is None or (track and row["track_id"] != track) or (row["experiment"] and not include_experiments):
            continue
        if budget_g is not None and (row["budget_g"] is None or abs(float(row["budget_g"]) - budget_g) > 1e-9):
            continue
        row.update(scores.get(p.name, {}))
        rows.append(row)
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Cadence pattern of a recording: the regular-50 ms fraction beside the median dt")
    ap.add_argument("recordings", nargs="*")
    ap.add_argument("--hist", action="store_true", help="print the 1 ms interval histogram")
    ap.add_argument("--pool", action="store_true", help="scan the recordings pool: lateral numbers per track x pattern")
    ap.add_argument("--recordings-dir", default=str(REPO_ROOT / "data" / "recordings"))
    ap.add_argument("--ledger", default=str(REPO_ROOT / "data" / "reports" / "suite_history.jsonl"))
    ap.add_argument("--since", help="YYYYMMDD: only recordings from this day on")
    ap.add_argument("--track", help="exact track_id")
    ap.add_argument("--budget-g", type=float, help="only recordings whose snapshot has this trajectory.lateral_accel_budget_g")
    ap.add_argument("--include-experiments", action="store_true", help="keep EXPERIMENT recordings (not a track's sample)")
    ap.add_argument("--json", help="write the per-recording rows here")
    ap.add_argument("--rows", help="report from rows a previous --pool --json wrote, instead of scanning (filters apply)")
    args = ap.parse_args(argv)
    if args.rows:
        rows = [dict(r, pattern=pattern_label(r.get("dt_median_ms"), r.get("regular_fraction"), int(r.get("n_intervals") or 0)))
                for r in json.loads(Path(args.rows).read_text())]
        rows = [r for r in rows if (args.since is None or r["recording"].replace("recording_", "")[:8] >= args.since)
                and (not args.track or r["track_id"] == args.track) and (args.include_experiments or not r.get("experiment"))
                and (args.budget_g is None or (r.get("budget_g") is not None and abs(float(r["budget_g"]) - args.budget_g) < 1e-9))]
        print("\n".join(pool_report(rows)))
        return 0
    if args.pool:
        rows = scan_pool(Path(args.recordings_dir), since=args.since, track=args.track, budget_g=args.budget_g,
                         include_experiments=args.include_experiments, ledger=Path(args.ledger),
                         progress=lambda s: print(s, file=sys.stderr, flush=True))
        if args.json:
            Path(args.json).write_text(json.dumps(rows, indent=1))
        print("\n".join(pool_report(rows)))
        return 0
    if not args.recordings:
        ap.error("give at least one recording, or --pool")
    for p in args.recordings:
        print(f"{Path(p).name}  {format_cadence(recording_cadence(p))}")
        if args.hist:
            print("\n".join(interval_histogram(p)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
