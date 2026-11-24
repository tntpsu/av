#!/usr/bin/env python3
"""Suite-level score history: an append-only ledger of scored recordings and a cross-track, over-time regression report.

Why. Until 2026-11-03 no score history survived: the nightly sweeps overwrote data/reports/sweep_report.txt each night,
the heartbeat files held only the current night, the logs carried no score lines, and recordings are pruned after 14 days
(newest 3 per track). Once the scenario suite scales, nobody will read individual runs — regressions have to show up in
suite-level numbers across tracks and over time. This tool is that ledger and that report.

    python3 tools/analyze/suite_history.py record <rec.h5> [...]        # score + append (dedupe on recording × scorer hash)
    python3 tools/analyze/suite_history.py record --latest-per-track      # newest valid recording per track
    python3 tools/analyze/suite_history.py record --all [--rescore]       # backfill every recording on disk
    python3 tools/analyze/suite_history.py report [--family lateral|acc|all] [--track T] [--window 5] [--json]
    python3 tools/analyze/suite_history.py epochs                          # which scorer versions the ledger holds

Rows carry the scorer hash (scoring_registry + drive_summary_core + speed_utilization), the stack commit from the recording's
provenance, the experiment arms from the runtime snapshot, every layer, the comfort metrics in the scorer's frames, and the
recording's invariant-lint verdict. Deltas are only ever computed between rows scored by the SAME scorer hash (CLAUDE.md:
never compare across a scoring boundary); after a scorer change run `record --all --rescore` to re-base the history.

Flags per track (latest row vs the median of the previous WINDOW rows recorded within 45 days, same scorer): REGRESSION (overall −2 or worse),
LAYER_DROP (a layer fell ≥ 3 or crossed below 95), IMPROVEMENT (+2 or better), CONTRACT_FAIL (invariant lint FAIL on the
latest row), STALE (latest row older than 7 days), NO_HISTORY, THIN_HISTORY (one prior row in the window). Suite roll-up per recorded date: tracks scored, how many pass
the all-layers-≥ 95 rule, mean overall, the lowest layer and where, e-stops, contract failures.

Ledger: data/reports/suite_history.jsonl (git-tracked; one JSON object per line). Report JSON: data/reports/suite_history_report.json
(served by PhilViz at /api/dashboards/suite-history). Exit 2 if any REGRESSION/LAYER_DROP/CONTRACT_FAIL, else 0.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools" / "debug_visualizer"))

LEDGER_DEFAULT = REPO_ROOT / "data" / "reports" / "suite_history.jsonl"
REPORT_JSON_DEFAULT = REPO_ROOT / "data" / "reports" / "suite_history_report.json"
SCORER_FILES = ("tools/scoring_registry.py", "tools/drive_summary_core.py", "tools/speed_utilization.py")
LATERAL_TRACKS = ("s_loop", "highway_65", "hairpin_15", "sweeping_highway", "mixed_radius", "hill_highway", "autobahn_30")
LAYERS = ("Safety", "Trajectory", "Control", "Perception", "LongitudinalComfort", "SignalIntegrity", "SpeedCompliance")
PASS_BAR = 95.0
REGRESSION_PTS = 2.0
LAYER_DROP_PTS = 3.0
STALE_DAYS = 7
MAX_BASELINE_AGE_DAYS = 45       # prior rows older than this (vs the latest row) are not a baseline: a different stack era
SCHEMA_VERSION = "suite_history_v1"
MIN_FRAMES = 200
ARM_KEYS = {
    "speed_owner_mode": ("trajectory", "speed_owner_mode"),
    "lateral_accel_budget_g": ("trajectory", "lateral_accel_budget_g"),
    "mpc_plant_gain_model": ("trajectory", "mpc", "mpc_plant_gain_model"),
    "mpc_curvature_sign": ("trajectory", "mpc", "mpc_curvature_sign"),
    "mpc_interframe_curvature_source": ("trajectory", "mpc", "mpc_interframe_curvature_source"),
    "stanley_tight_curve_routing": ("control", "regime", "stanley_tight_curve_routing"),
    "steering_injection": ("experiment", "steering_injection", "enabled"),   # T-LINT-INJECTION-ARM (2026-11-09)
}


# ── scoring one recording into a row ───────────────────────────────────────────────────────────────────────────
def scorer_hash() -> str:
    h = hashlib.sha1()
    for rel in SCORER_FILES:
        p = REPO_ROOT / rel
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:10]


def _family(track_id: str) -> str:
    if track_id in LATERAL_TRACKS:
        return "lateral"
    if (REPO_ROOT / "tracks" / "scenarios" / f"{track_id}.yml").exists():
        return "acc"
    return "acc" if any(f"_{k}" in track_id for k in ("h", "a", "g")) and track_id[-1].isdigit() or "_h" in track_id else "other"


def _dig(d: Any, path: Iterable[str]) -> Any:
    for k in path:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def _find(d: Any, names: tuple, depth: int = 3) -> Any:
    """First value for any key in `names`, searching nested dicts breadth-first to `depth`."""
    frontier = [d]
    for _ in range(depth):
        nxt = []
        for node in frontier:
            if not isinstance(node, dict):
                continue
            for n in names:
                if n in node and node[n] is not None:
                    return node[n]
            nxt.extend(v for v in node.values() if isinstance(v, dict))
        frontier = nxt
    return None


def _recorded_at(path: Path, prov: dict) -> str:
    raw = prov.get("recorded_at_utc")
    if raw:
        return str(raw)[:19]
    stem = path.stem.replace("recording_", "")
    try:
        return datetime.strptime(stem[:15], "%Y%m%d_%H%M%S").strftime("%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%dT%H:%M:%S")


def score_recording(path: Path) -> Optional[Dict[str, Any]]:
    import h5py
    from tools.drive_summary_core import analyze_recording_summary
    try:
        from backend import invariant_lint as il
    except Exception:  # pragma: no cover
        il = None
    path = Path(path)
    with h5py.File(path, "r") as f:
        try:
            meta = json.loads(f.attrs["metadata"]) if "metadata" in f.attrs else {}
        except Exception:
            meta = {}
        prov = meta.get("recording_provenance") or {}
        track_id = prov.get("track_id")
        n = int(len(f["vehicle/unity_time"])) if "vehicle/unity_time" in f else 0
        cfg = {}
        if "meta/runtime_config_json" in f:
            try:
                raw = f["meta/runtime_config_json"][0]
                cfg = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
            except Exception:
                cfg = {}
    if not track_id or n < MIN_FRAMES:
        return None
    s = analyze_recording_summary(str(path), analyze_to_failure=True)
    es = s.get("executive_summary") or {}
    layers = {k: float(v) for k, v in (s.get("layer_scores") or {}).items()}
    comfort = s.get("comfort") or {}
    pt = s.get("path_tracking") or {}
    inv = cadence = None
    if il is not None:
        try:
            r = il.lint_path(path, summary=s)
            inv = {"FAIL": r["summary"]["FAIL"], "WARN": r["summary"]["WARN"], "fail_ids": r["summary"]["fail_ids"]}
            cad = _dig(r, ("scoring_frames", "time_base", "cadence")) or {}
            if cad.get("regular_fraction") is not None:
                cadence = {"pattern": cad.get("pattern"), "regular_fraction": round(float(cad["regular_fraction"]), 3),
                           "dt_median_ms": round(float(cad["dt_median_ms"]), 2), "dt_mean_ms": round(float(cad["dt_mean_ms"]), 2),
                           "render_hz": round(float(cad["render_hz"]), 2) if cad.get("render_hz") is not None else None}
        except Exception as exc:
            inv = {"error": str(exc)[:120]}
    return {
        "schema_version": SCHEMA_VERSION,
        "recording": path.name,
        "track_id": track_id,
        "family": _family(track_id),
        "recorded_at": _recorded_at(path, prov),
        "scored_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scorer_hash": scorer_hash(),
        "stack_commit": prov.get("git_sha_short"),
        "config_fingerprint": (prov.get("config_fingerprint_sha256") or "")[:12] or None,
        "frames": n,
        "overall": round(float(es.get("overall_score", 0.0)), 2),
        "cap_reason": _dig(es, ("score_breakdown", "cap_reason")) or "none",
        "layers": {k: round(v, 2) for k, v in layers.items()},
        "min_layer": round(min(layers.values()), 2) if layers else None,
        "all_layers_pass": bool(layers) and min(layers.values()) >= PASS_BAR,
        "metrics": {
            "lat_rmse_at_car_m": pt.get("lateral_error_at_car_rmse"),
            "lat_rmse_lookahead_m": pt.get("lateral_error_lookahead_rmse"),
            "lateral_error_frame": pt.get("lateral_error_frame"),
            "time_base": s.get("time_base"),
            "accel_p95": comfort.get("acceleration_p95"),
            "jerk_p95": comfort.get("jerk_p95"),
            "commanded_jerk_p95": comfort.get("commanded_jerk_p95"),
            "steering_jerk_max": comfort.get("steering_jerk_max"),
            "emergency_stops": _find(s, ("emergency_stop_count", "emergency_stops", "e_stop_count")),
            "out_of_lane_frames": _find(s, ("out_of_lane_frames", "frames_out_of_lane", "out_of_lane_count")),
            "speed_util_median": _find(s, ("vs_allowed_median", "utilisation_median", "median_ratio_vs_allowed")),
        },
        "arms": {k: _dig(cfg, p) for k, p in ARM_KEYS.items()},
        "invariants": inv,
        "cadence": cadence,
    }


# ── ledger ─────────────────────────────────────────────────────────────────────────────────────────────────────
def load_ledger(path: Path = LEDGER_DEFAULT) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not Path(path).exists():
        return rows
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def append_rows(rows: Iterable[Dict[str, Any]], path: Path = LEDGER_DEFAULT) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = {(r["recording"], r["scorer_hash"]) for r in load_ledger(path)}
    n = 0
    with path.open("a") as fh:
        for r in rows:
            if (r["recording"], r["scorer_hash"]) in existing:
                continue
            fh.write(json.dumps(r, separators=(",", ":"), default=str) + "\n")
            existing.add((r["recording"], r["scorer_hash"]))
            n += 1
    return n


def _all_recordings() -> List[Path]:
    return sorted((Path(p) for p in glob.glob(str(REPO_ROOT / "data" / "recordings" / "recording_*.h5"))), key=lambda p: p.stat().st_mtime)


def latest_per_track() -> Dict[str, Path]:
    """Newest valid recording per track_id. An experiment recording (steer injection — `invariant_lint.experiment_arm`) is not
    a track's sample and is skipped (T-LINT-INJECTION-ARM, 2026-11-09: the 11-08 injection run would have been highway_65's row)."""
    import h5py
    try:
        from backend.invariant_lint import experiment_arm
    except Exception:  # pragma: no cover
        def experiment_arm(_f):
            return None
    out: Dict[str, Path] = {}
    for p in _all_recordings():
        try:
            with h5py.File(p, "r") as f:
                tid = (json.loads(f.attrs["metadata"]).get("recording_provenance") or {}).get("track_id") if "metadata" in f.attrs else None
                if tid and "vehicle/unity_time" in f and len(f["vehicle/unity_time"]) >= MIN_FRAMES and not experiment_arm(f):
                    out[tid] = p
        except Exception:
            continue
    return out


# ── report ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _median(xs: List[float]) -> float:
    return float(statistics.median(xs))


def _slope(ys: List[float]) -> Optional[float]:
    n = len(ys)
    if n < 3:
        return None
    xs = list(range(n))
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    return None if den == 0 else sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _days_between(a: str, b: str) -> Optional[int]:
    try:
        return (datetime.strptime(a[:10], "%Y-%m-%d") - datetime.strptime(b[:10], "%Y-%m-%d")).days
    except Exception:
        return None


def track_assessment(series: List[Dict[str, Any]], window: int = 5, now: Optional[datetime] = None,
                     max_baseline_age_days: int = MAX_BASELINE_AGE_DAYS) -> Dict[str, Any]:
    """Assess one track from rows that already share a scorer hash, oldest first. The baseline is the previous `window`
    rows recorded within `max_baseline_age_days` of the latest row — a six-month-old row is a different stack, not a baseline
    (the first backfill compared October stop-and-go runs with April ones and called a stable 85.0 a LAYER_DROP)."""
    series = sorted(series, key=lambda r: (r.get("recorded_at") or "", r.get("recording") or ""))
    latest = series[-1]
    recent = [r for r in series[:-1] if (_days_between(latest["recorded_at"], r["recorded_at"]) or 0) <= max_baseline_age_days]
    prior = recent[-window:]
    flags: List[str] = []
    out: Dict[str, Any] = {
        "track_id": latest["track_id"], "family": latest.get("family"), "n_rows": len(series),
        "latest": {"recording": latest["recording"], "recorded_at": latest["recorded_at"], "overall": latest["overall"],
                   "layers": latest.get("layers", {}), "min_layer": latest.get("min_layer"), "all_layers_pass": latest.get("all_layers_pass"),
                   "stack_commit": latest.get("stack_commit"), "arms": latest.get("arms"), "invariants": latest.get("invariants")},
        "baseline_window": len(prior), "flags": flags,
    }
    inv = latest.get("invariants") or {}
    if isinstance(inv, dict) and inv.get("FAIL"):
        flags.append("CONTRACT_FAIL")
    try:
        age_days = ((now or datetime.now()) - datetime.strptime(latest["recorded_at"][:10], "%Y-%m-%d")).days
    except Exception:
        age_days = None
    out["age_days"] = age_days
    if age_days is not None and age_days > STALE_DAYS:
        flags.append("STALE")
    if not prior:
        flags.append("NO_HISTORY")
        out["excluded_old_rows"] = len(series) - 1
        return out
    if len(prior) < 2:
        flags.append("THIN_HISTORY")
    out["baseline_span_days"] = _days_between(latest["recorded_at"], prior[0]["recorded_at"])
    base = _median([r["overall"] for r in prior])
    delta = round(latest["overall"] - base, 2)
    out["baseline_overall_median"] = round(base, 2)
    out["delta_overall"] = delta
    layer_deltas: Dict[str, float] = {}
    layer_drops: List[str] = []
    for layer in LAYERS:
        vals = [r["layers"][layer] for r in prior if layer in (r.get("layers") or {})]
        if layer in (latest.get("layers") or {}) and vals:
            b = _median(vals)
            d = round(latest["layers"][layer] - b, 2)
            layer_deltas[layer] = d
            if d <= -LAYER_DROP_PTS or (b >= PASS_BAR > latest["layers"][layer]):
                layer_drops.append(f"{layer} {b:.1f}→{latest['layers'][layer]:.1f}")
    out["layer_deltas"] = layer_deltas
    out["layer_drops"] = layer_drops
    if delta <= -REGRESSION_PTS:
        flags.append("REGRESSION")
    if layer_drops:
        flags.append("LAYER_DROP")
    if delta >= REGRESSION_PTS:
        flags.append("IMPROVEMENT")
    out["trend_slope_per_run"] = _slope([r["overall"] for r in series[-10:]])
    out["series"] = [{"recorded_at": r["recorded_at"][:10], "overall": r["overall"], "min_layer": r.get("min_layer"),
                      "commit": r.get("stack_commit")} for r in series[-12:]]
    return out


def suite_rollup(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One line per recorded date: how the whole suite did that day (newest first). Within a day, newest row per track."""
    by_day: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in sorted(rows, key=lambda r: r.get("recorded_at") or ""):
        by_day.setdefault(r["recorded_at"][:10], {})[r["track_id"]] = r
    out = []
    for day in sorted(by_day, reverse=True):
        rs = list(by_day[day].values())
        mins = [(r.get("min_layer"), r["track_id"]) for r in rs if r.get("min_layer") is not None]
        worst = min(mins) if mins else (None, None)
        worst_layer = None
        if worst[0] is not None:
            lay = next(r for r in rs if r["track_id"] == worst[1]).get("layers", {})
            worst_layer = min(lay, key=lay.get) if lay else None
        out.append({
            "date": day, "tracks": len(rs), "pass_all_layers": sum(1 for r in rs if r.get("all_layers_pass")),
            "mean_overall": round(sum(r["overall"] for r in rs) / len(rs), 2),
            "min_layer": worst[0], "min_layer_track": worst[1], "min_layer_name": worst_layer,
            "emergency_stops": sum(int(r.get("metrics", {}).get("emergency_stops") or 0) for r in rs),
            "contract_fails": sum(1 for r in rs if isinstance(r.get("invariants"), dict) and r["invariants"].get("FAIL")),
            "commits": sorted({r.get("stack_commit") for r in rs if r.get("stack_commit")}),
        })
    return out


def build_report(rows: List[Dict[str, Any]], *, family: str = "all", track: Optional[str] = None, window: int = 5,
                 since: Optional[str] = None, now: Optional[datetime] = None,
                 max_baseline_age_days: int = MAX_BASELINE_AGE_DAYS) -> Dict[str, Any]:
    rows = [r for r in rows if r.get("overall") is not None]
    if family != "all":
        rows = [r for r in rows if r.get("family") == family]
    if track:
        rows = [r for r in rows if r.get("track_id") == track]
    if since:
        rows = [r for r in rows if (r.get("recorded_at") or "") >= since]
    hashes = sorted({r["scorer_hash"] for r in rows}, key=lambda h: max(r["scored_at"] for r in rows if r["scorer_hash"] == h))
    current = scorer_hash()
    use_hash = current if current in hashes else (hashes[-1] if hashes else None)
    same = [r for r in rows if r["scorer_hash"] == use_hash]
    by_track: Dict[str, List[Dict[str, Any]]] = {}
    for r in same:
        by_track.setdefault(r["track_id"], []).append(r)
    tracks = [track_assessment(v, window=window, now=now, max_baseline_age_days=max_baseline_age_days) for v in by_track.values()]
    tracks.sort(key=lambda t: (0 if "REGRESSION" in t["flags"] or "LAYER_DROP" in t["flags"] or "CONTRACT_FAIL" in t["flags"] else 1, t["track_id"]))
    return {
        "schema_version": SCHEMA_VERSION, "generated_at": (now or datetime.now()).strftime("%Y-%m-%dT%H:%M:%S"),
        "scorer_hash": use_hash, "scorer_hash_current": current, "scorer_epochs_in_ledger": hashes,
        "rows_total": len(rows), "rows_same_scorer": len(same), "window": window, "family": family,
        "max_baseline_age_days": max_baseline_age_days,
        "tracks": tracks, "rollup": suite_rollup(same),
        "summary": {
            "tracks": len(tracks),
            "pass_all_layers_now": sum(1 for t in tracks if t["latest"].get("all_layers_pass")),
            "regressions": [t["track_id"] for t in tracks if "REGRESSION" in t["flags"]],
            "layer_drops": [t["track_id"] for t in tracks if "LAYER_DROP" in t["flags"]],
            "contract_fails": [t["track_id"] for t in tracks if "CONTRACT_FAIL" in t["flags"]],
            "improvements": [t["track_id"] for t in tracks if "IMPROVEMENT" in t["flags"]],
            "stale": [t["track_id"] for t in tracks if "STALE" in t["flags"]],
            "no_history": [t["track_id"] for t in tracks if "NO_HISTORY" in t["flags"]],
        },
    }


def format_report(rep: Dict[str, Any]) -> str:
    L = []
    s = rep["summary"]
    L.append(f"SUITE HISTORY — {rep['generated_at'][:16]}  family={rep['family']}  scorer={rep['scorer_hash']}"
             + ("" if rep["scorer_hash"] == rep["scorer_hash_current"] else f"  (CURRENT scorer {rep['scorer_hash_current']} has no rows — run `record --all --rescore`)"))
    L.append(f"  {s['tracks']} tracks · {s['pass_all_layers_now']} pass all layers ≥ {PASS_BAR:.0f} · window {rep['window']} runs within {rep.get('max_baseline_age_days')} d · "
             f"{rep['rows_same_scorer']}/{rep['rows_total']} rows on this scorer · epochs in ledger: {len(rep['scorer_epochs_in_ledger'])}")
    if s["regressions"] or s["layer_drops"] or s["contract_fails"]:
        L.append(f"  REGRESSION: {s['regressions'] or '—'}   LAYER_DROP: {s['layer_drops'] or '—'}   CONTRACT_FAIL: {s['contract_fails'] or '—'}")
    L.append("")
    L.append(f"{'track':34s} {'latest':10s} {'overall':>7s} {'Δ vs med':>8s} {'min layer':>22s} {'n':>3s} {'slope':>7s}  flags")
    for t in rep["tracks"]:
        lt = t["latest"]; lay = lt.get("layers") or {}
        mn = f"{lt['min_layer']:.1f} {min(lay, key=lay.get)[:14]}" if lay else "-"
        d = t.get("delta_overall"); sl = t.get("trend_slope_per_run")
        L.append(f"{t['track_id'][:34]:34s} {lt['recorded_at'][:10]:10s} {lt['overall']:7.1f} {('%+.1f' % d) if d is not None else '-':>8s} "
                 f"{mn:>22s} {t['n_rows']:3d} {('%+.2f' % sl) if sl is not None else '-':>7s}  {','.join(t['flags']) or 'ok'}")
        for drop in t.get("layer_drops", []):
            L.append(f"{'':34s}   ↳ {drop}")
    L.append("")
    L.append("SUITE BY DAY (newest first)      tracks  pass  mean   min layer                     e-stops  contract-fails  commits")
    for d in rep["rollup"][:12]:
        ml = f"{d['min_layer']:.1f} {d['min_layer_name'] or ''}@{d['min_layer_track'] or ''}" if d["min_layer"] is not None else "-"
        L.append(f"  {d['date']}                  {d['tracks']:6d}  {d['pass_all_layers']:4d}  {d['mean_overall']:5.1f}  {ml[:29]:29s} {d['emergency_stops']:7d}  {d['contract_fails']:14d}  {','.join(d['commits'])[:24]}")
    return "\n".join(L)


# ── CLI ────────────────────────────────────────────────────────────────────────────────────────────────────────
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ledger", default=str(LEDGER_DEFAULT))
    sub = ap.add_subparsers(dest="cmd", required=True)
    rec = sub.add_parser("record", help="score recordings and append rows")
    rec.add_argument("recordings", nargs="*")
    rec.add_argument("--latest-per-track", action="store_true")
    rec.add_argument("--all", action="store_true")
    rec.add_argument("--rescore", action="store_true", help="with --all: score even recordings already in the ledger under an older scorer")
    rep = sub.add_parser("report", help="cross-track, over-time regression report")
    rep.add_argument("--family", choices=["lateral", "acc", "all"], default="all")
    rep.add_argument("--track")
    rep.add_argument("--window", type=int, default=5)
    rep.add_argument("--since")
    rep.add_argument("--baseline-age", type=int, default=MAX_BASELINE_AGE_DAYS, help="prior rows older than this many days (vs the latest) are not a baseline")
    rep.add_argument("--json", action="store_true")
    rep.add_argument("--no-write", action="store_true", help="do not write data/reports/suite_history_report.json")
    sub.add_parser("epochs", help="scorer hashes present in the ledger")
    a = ap.parse_args(argv)
    ledger = Path(a.ledger)

    if a.cmd == "record":
        paths: List[Path] = [Path(p) for p in a.recordings]
        if a.latest_per_track:
            paths += list(latest_per_track().values())
        if a.all:
            paths += _all_recordings()
        if not paths:
            print("nothing to record (give recordings, --latest-per-track or --all)"); return 1
        have = {(r["recording"], r["scorer_hash"]) for r in load_ledger(ledger)}
        h = scorer_hash(); rows = []; skipped = 0
        for p in dict.fromkeys(paths):
            if (p.name, h) in have:
                skipped += 1; continue
            try:
                row = score_recording(p)
            except Exception as exc:
                print(f"  ! {p.name}: {exc!r}"[:160]); continue
            if row is None:
                skipped += 1; continue
            rows.append(row); print(f"  + {row['track_id']:34s} {row['recorded_at'][:10]} overall {row['overall']:5.1f} min {row['min_layer']}")
        n = append_rows(rows, ledger)
        print(f"recorded {n} rows (skipped {skipped}) → {ledger}  scorer {h}")
        return 0

    rows = load_ledger(ledger)
    if a.cmd == "epochs":
        for h in sorted({r["scorer_hash"] for r in rows}):
            rs = [r for r in rows if r["scorer_hash"] == h]
            print(f"{h}  rows={len(rs):4d}  scored {min(r['scored_at'] for r in rs)[:10]} … {max(r['scored_at'] for r in rs)[:10]}  {'(current)' if h == scorer_hash() else ''}")
        return 0
    report = build_report(rows, family=a.family, track=a.track, window=a.window, since=a.since, max_baseline_age_days=a.baseline_age)
    if not a.no_write and ledger == LEDGER_DEFAULT:
        REPORT_JSON_DEFAULT.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str) if a.json else format_report(report))
    s = report["summary"]
    return 2 if (s["regressions"] or s["layer_drops"] or s["contract_fails"]) else 0


if __name__ == "__main__":
    sys.exit(main())
