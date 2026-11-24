"""Suite-level score history (tools/analyze/suite_history.py, 2026-11-03).

Pins the ledger's dedupe rule, the per-track flags (REGRESSION / LAYER_DROP / IMPROVEMENT / CONTRACT_FAIL / STALE /
NO_HISTORY), the same-scorer rule (rows from another scorer hash never enter a baseline), the suite roll-up by day,
and `record` on a golden recording. Run: pytest tests/test_suite_history.py -v
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "analyze"))
import suite_history as sh  # noqa: E402

NOW = datetime(2026, 11, 3, 12, 0, 0)
LAYERS_OK = {l: 99.0 for l in sh.LAYERS}


def _row(track, day, overall, layers=None, scorer="aaaaaaaaaa", inv_fail=0, estops=0, commit="abc1234"):
    layers = dict(layers or LAYERS_OK)
    return {
        "schema_version": sh.SCHEMA_VERSION, "recording": f"recording_{day.replace('-', '')}_{track}.h5", "track_id": track,
        "family": "lateral" if track in sh.LATERAL_TRACKS else "acc", "recorded_at": f"{day}T03:00:00",
        "scored_at": f"{day}T04:00:00Z", "scorer_hash": scorer, "stack_commit": commit, "frames": 1300,
        "overall": overall, "cap_reason": "none", "layers": layers, "min_layer": min(layers.values()),
        "all_layers_pass": min(layers.values()) >= sh.PASS_BAR,
        "metrics": {"emergency_stops": estops}, "arms": {}, "invariants": {"FAIL": inv_fail, "WARN": 0, "fail_ids": ["x"] * inv_fail},
    }


def _days(n, start="2026-10-25"):
    from datetime import timedelta
    d0 = datetime.strptime(start, "%Y-%m-%d")
    return [(d0 + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(n)]


def test_regression_and_layer_drop_flags() -> None:
    days = _days(7)
    series = [_row("s_loop", d, 98.0 + 0.2 * (i % 2)) for i, d in enumerate(days[:6])]
    bad_layers = dict(LAYERS_OK, Control=91.0)
    series.append(_row("s_loop", days[6], 95.5, layers=bad_layers))
    t = sh.track_assessment(series, window=5, now=NOW)
    assert "REGRESSION" in t["flags"] and "LAYER_DROP" in t["flags"]
    assert t["delta_overall"] <= -2.0
    assert t["layer_drops"] and t["layer_drops"][0].startswith("Control 99.0→91.0")
    assert t["baseline_window"] == 5 and t["n_rows"] == 7


def test_noise_is_not_a_regression_and_improvement_is_flagged() -> None:
    days = _days(6)
    quiet = [_row("highway_65", d, 99.0 + 0.3 * ((-1) ** i)) for i, d in enumerate(days)]
    t = sh.track_assessment(quiet, window=5, now=NOW)
    assert not {"REGRESSION", "LAYER_DROP", "IMPROVEMENT"} & set(t["flags"]), t["flags"]
    better = quiet[:-1] + [_row("highway_65", days[-1], 101.5 - 0.0)]
    assert "IMPROVEMENT" in sh.track_assessment(better, window=5, now=NOW)["flags"]


def test_no_history_stale_and_contract_fail() -> None:
    t = sh.track_assessment([_row("hill_highway", "2026-10-01", 97.0, inv_fail=1)], window=5, now=NOW)
    assert set(t["flags"]) >= {"NO_HISTORY", "STALE", "CONTRACT_FAIL"}
    assert t["age_days"] == 33


def test_other_scorer_rows_never_enter_the_baseline() -> None:
    days = _days(7)
    old = [_row("mixed_radius", d, 60.0, scorer="oldscorer1") for d in days[:5]]          # pre-boundary numbers
    new = [_row("mixed_radius", d, 98.0, scorer=sh.scorer_hash()) for d in days[5:]]
    rep = sh.build_report(old + new, window=5, now=NOW)
    assert rep["scorer_hash"] == sh.scorer_hash() and rep["rows_same_scorer"] == 2
    t = rep["tracks"][0]
    assert "REGRESSION" not in t["flags"] and "IMPROVEMENT" not in t["flags"]     # 98 vs 98, not 98 vs 60
    assert rep["scorer_epochs_in_ledger"] == ["oldscorer1", sh.scorer_hash()] or set(rep["scorer_epochs_in_ledger"]) == {"oldscorer1", sh.scorer_hash()}


def test_suite_rollup_counts_pass_and_min_layer() -> None:
    day = "2026-11-03"
    rows = [
        _row("highway_65", day, 99.8),
        _row("s_loop", day, 95.0, layers=dict(LAYERS_OK, SpeedCompliance=53.9)),
        _row("hill_highway", day, 98.8, layers=dict(LAYERS_OK, SpeedCompliance=90.3), estops=0),
        _row("highway_65", "2026-11-02", 99.4),
    ]
    roll = sh.suite_rollup(rows)
    assert roll[0]["date"] == day and roll[0]["tracks"] == 3 and roll[0]["pass_all_layers"] == 1
    assert roll[0]["min_layer"] == 53.9 and roll[0]["min_layer_track"] == "s_loop" and roll[0]["min_layer_name"] == "SpeedCompliance"
    assert roll[1]["date"] == "2026-11-02" and roll[1]["tracks"] == 1


def test_ledger_dedupes_on_recording_and_scorer(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    r = _row("s_loop", "2026-11-03", 95.0)
    assert sh.append_rows([r], ledger) == 1
    assert sh.append_rows([r], ledger) == 0
    r2 = dict(r, scorer_hash="otherhash1")
    assert sh.append_rows([r2], ledger) == 1
    assert len(sh.load_ledger(ledger)) == 2


def test_report_text_and_exit_codes(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    days = _days(7)
    rows = [_row("s_loop", d, 98.0, scorer=sh.scorer_hash()) for d in days[:6]] + [_row("s_loop", days[6], 94.0, scorer=sh.scorer_hash())]
    sh.append_rows(rows, ledger)
    cli = REPO_ROOT / "tools" / "analyze" / "suite_history.py"
    r = subprocess.run([sys.executable, str(cli), "--ledger", str(ledger), "report", "--no-write"], capture_output=True, text=True, cwd=REPO_ROOT)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "SUITE HISTORY" in r.stdout and "REGRESSION" in r.stdout and "SUITE BY DAY" in r.stdout
    r = subprocess.run([sys.executable, str(cli), "--ledger", str(ledger), "report", "--no-write", "--json"], capture_output=True, text=True, cwd=REPO_ROOT)
    assert json.loads(r.stdout)["summary"]["regressions"] == ["s_loop"]
    r = subprocess.run([sys.executable, str(cli), "--ledger", str(ledger), "epochs"], capture_output=True, text=True, cwd=REPO_ROOT)
    assert sh.scorer_hash() in r.stdout and "(current)" in r.stdout


def test_record_scores_a_golden_into_the_ledger(tmp_path: Path) -> None:
    manifest = json.loads((REPO_ROOT / "tests" / "fixtures" / "golden_recordings.json").read_text())
    rel = manifest["tracks"].get("hill_highway")
    p = REPO_ROOT / rel if rel else None
    if p is None or not p.exists():
        pytest.skip("hill_highway golden not on disk")
    row = sh.score_recording(p)
    assert row["track_id"] == "hill_highway" and row["family"] == "lateral"
    assert set(row["layers"]) >= {"Safety", "Trajectory", "Control", "Perception"}
    assert 0 < row["overall"] <= 100 and row["min_layer"] == min(row["layers"].values())
    assert row["metrics"]["lateral_error_frame"] == "at_car" and row["metrics"]["lat_rmse_at_car_m"] is not None
    assert row["invariants"] is not None and "FAIL" in row["invariants"]
    assert set(row["cadence"]) == {"pattern", "regular_fraction", "dt_median_ms", "dt_mean_ms", "render_hz"}
    assert row["cadence"]["pattern"] in ("asleep", "awake-mixed", "awake-regular") and 0.0 <= row["cadence"]["regular_fraction"] <= 1.0
    assert 30.0 < row["cadence"]["dt_median_ms"] < 60.0 and 50.0 < row["cadence"]["render_hz"] <= 60.5
    assert row["scorer_hash"] == sh.scorer_hash()
    recorded = datetime.fromisoformat(row["recorded_at"])
    registered = datetime.strptime(manifest["recorded_at"], "%Y-%m-%d")
    assert 0 <= (recorded.date() - registered.date()).days <= 1          # the row is stamped in UTC, the manifest in local time
    ledger = tmp_path / "ledger.jsonl"
    assert sh.append_rows([row], ledger) == 1
    rep = sh.build_report(sh.load_ledger(ledger), now=recorded + timedelta(days=sh.STALE_DAYS + 1))
    assert rep["tracks"][0]["flags"] == ["STALE", "NO_HISTORY"] or set(rep["tracks"][0]["flags"]) == {"STALE", "NO_HISTORY"}


def test_old_rows_are_not_a_baseline() -> None:
    """April rows must not be the baseline for an October run (first backfill: stop-and-go 85.0 flagged vs April 100)."""
    old = [_row("highway_h5_stop_go", d, 35.0, layers=dict(LAYERS_OK, LongitudinalComfort=100.0)) for d in _days(3, "2026-04-20")]
    new = [_row("highway_h5_stop_go", d, 98.7, layers=dict(LAYERS_OK, LongitudinalComfort=85.0)) for d in ("2026-10-09", "2026-10-17", "2026-11-02")]
    t = sh.track_assessment(old + new, window=5, now=NOW)
    assert "LAYER_DROP" not in t["flags"] and "IMPROVEMENT" not in t["flags"], t["flags"]
    assert t["baseline_window"] == 2 and t["baseline_span_days"] == 24
    only_old = sh.track_assessment(old + new[:1], window=5, now=NOW)
    assert "NO_HISTORY" in only_old["flags"] and only_old["excluded_old_rows"] == 3
    thin = sh.track_assessment(new[:2], window=5, now=NOW)
    assert "THIN_HISTORY" in thin["flags"]
