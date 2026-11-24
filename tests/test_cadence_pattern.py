"""Tests for tools/cadence_pattern.py — the regular-50 ms fraction beside the median dt (T-CADENCE-PATTERN-NOT-RECORDED).

A control frame consumes a whole number of render frames, so every synthetic clock here is built from a render-frame step sequence:
the regular fraction then equals the share of 3-frame steps at 60 Hz, which is the identity the tool reports.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import cadence_pattern as cp  # noqa: E402


def _clock(shares: dict, render_hz: float = 60.0, n: int = 1000, seed: int = 0):
    """Timestamps and the render-frame counter of n control frames whose render-frame steps follow `shares` ({step: share})."""
    rng = np.random.default_rng(seed)
    steps = np.concatenate([np.full(int(round(n * s)), k) for k, s in shares.items()])
    rng.shuffle(steps)
    fc = np.concatenate([[0], np.cumsum(steps)]).astype(float)
    return 100.0 + fc / render_hz, fc


def _pattern(shares: dict, render_hz: float = 60.0, **kw):
    t, fc = _clock(shares, render_hz, **kw)
    return cp.cadence_pattern(t, fc, t)


def test_awake_mixed_is_a_50_ms_median_that_is_not_regular() -> None:
    """The six 2026-11-23 goldens: median exactly 50.0 ms, fraction 0.38–0.63."""
    c = _pattern({2: 0.40, 3: 0.42, 4: 0.18})
    assert c["pattern"] == "awake-mixed" and c["dt_median_ms"] == pytest.approx(50.0, abs=1e-6)
    assert c["regular_fraction"] == pytest.approx(0.42, abs=1e-9)
    assert c["render_frames_per_control"]["3"] == pytest.approx(c["regular_fraction"], abs=1e-9)   # the fraction IS the 3-frame share
    assert c["render_hz"] == pytest.approx(60.0, rel=1e-9) and c["render_state"] == "vsync-locked"
    assert c["n_intervals"] == 1000 and c["regular_window_ms"] == list(cp.REGULAR_WINDOW_MS)


def test_awake_regular_needs_the_fraction_not_the_median() -> None:
    mixed, regular = _pattern({2: 0.11, 3: 0.79, 4: 0.10}), _pattern({2: 0.08, 3: 0.83, 4: 0.09})
    assert mixed["dt_median_ms"] == pytest.approx(regular["dt_median_ms"])          # the median cannot tell them apart
    assert (mixed["pattern"], regular["pattern"]) == ("awake-mixed", "awake-regular")


@pytest.mark.parametrize("render_hz, shares, mean_ms", [
    (57.5, {2: 0.62, 4: 0.38}, 48.0),      # the free-running cluster of the interactive runs
    (54.5, {2: 0.57, 4: 0.43}, 52.5),      # the 03:00–04:59 cluster: the same label, a ~10 % slower loop
])
def test_asleep_is_read_from_the_median_and_the_mean_separates_its_two_clusters(render_hz, shares, mean_ms) -> None:
    c = _pattern(shares, render_hz)
    assert c["pattern"] == "asleep" and c["regular_fraction"] == 0.0 and c["render_state"] == "free-running"
    assert c["dt_median_ms"] == pytest.approx(2000.0 / render_hz, rel=1e-6)
    assert c["dt_mean_ms"] == pytest.approx(mean_ms, abs=0.2)
    row = dict(c, track_id="t", recording="r")
    assert cp.pool_group(row) == ("asleep <56 Hz" if render_hz < cp.FREE_RUNNING_SPLIT_HZ else "asleep ≥56 Hz")


def test_slow_short_and_missing_clocks() -> None:
    assert _pattern({5: 1.0})["pattern"] == "slow"
    short = _pattern({3: 1.0}, n=cp.MIN_INTERVALS - 1)
    assert short["pattern"] == "unknown" and short["regular_fraction"] == 1.0 and short["render_hz"] is None
    none = cp.cadence_pattern(None)
    assert none["pattern"] == "unknown" and none["regular_fraction"] is None and cp.format_cadence(none) == "unknown (no clock)"
    assert cp.format_cadence(None) == "unknown (no clock)"
    t, _ = _clock({3: 1.0})
    no_counter = cp.cadence_pattern(t)
    assert no_counter["pattern"] == "awake-regular" and no_counter["render_hz"] is None and no_counter["render_frames_per_control"] is None
    assert "render" not in cp.format_cadence(no_counter)


def test_non_finite_timestamps_are_dropped_not_counted_as_intervals() -> None:
    t, fc = _clock({3: 1.0}, n=200)
    t[50] = np.nan
    c = cp.cadence_pattern(t, fc, np.where(np.isfinite(t), t, 0.0))
    assert c["n_intervals"] == 199 and np.isfinite(c["dt_median_ms"]) and c["pattern"] == "awake-regular"


def test_label_boundaries() -> None:
    lo, hi = cp.REGULAR_WINDOW_MS
    assert cp.pattern_label(lo - 0.1, 0.0, 500) == "asleep" and cp.pattern_label(lo, 0.5, 500) == "awake-mixed"
    assert cp.pattern_label(hi, 0.5, 500) == "awake-mixed" and cp.pattern_label(hi + 0.1, 0.0, 500) == "slow"
    assert cp.pattern_label(50.0, cp.REGULAR_FRACTION_MIN, 500) == "awake-regular"
    assert cp.pattern_label(50.0, cp.REGULAR_FRACTION_MIN - 0.01, 500) == "awake-mixed"
    assert cp.pattern_label(50.0, 1.0, cp.MIN_INTERVALS - 1) == "unknown" and cp.pattern_label(None, None, 500) == "unknown"


def test_render_state_splits_inside_the_pool_s_empty_band() -> None:
    """Pool of 1,624 on 2026-11-24: nothing between 58.51 and 58.69 Hz."""
    assert 58.51 < cp.VSYNC_RENDER_HZ_MIN < 58.69 and 54.96 < cp.FREE_RUNNING_SPLIT_HZ < 56.58
    assert cp.render_state(58.69) == "vsync-locked" and cp.render_state(58.51) == "free-running" and cp.render_state(None) is None


def test_the_line_says_when_the_label_and_the_render_rate_disagree() -> None:
    """recording_20261113_153148: 2 / 3 / 4 = 0.51 / 0.16 / 0.32 at 59.4 Hz — an asleep interval pattern on a vsync-locked render."""
    c = _pattern({2: 0.52, 3: 0.16, 4: 0.32}, 59.4)
    line = cp.format_cadence(c, "vehicle/timestamps")
    assert c["pattern"] == "asleep" and c["render_state"] == "vsync-locked"
    assert "reads asleep on a vsync-locked render" in line and "on vehicle/timestamps" in line
    assert cp.pool_group(dict(c, track_id="t")) == "asleep"                         # neither free-running cluster
    agree = cp.format_cadence(_pattern({2: 0.40, 3: 0.42, 4: 0.18}))
    assert "59" not in agree and "render 60.0 Hz vsync-locked, render frames per control frame 2 / 3 / 4 = 0.40 / 0.42 / 0.18" in agree
    assert "reads" not in agree and agree.startswith("awake-mixed — regular-50 ms fraction 0.42 (47–53 ms), median dt 50.0 ms (mean ")
    assert not cp.label_disagrees_with_render("slow", "vsync-locked") and not cp.label_disagrees_with_render("unknown", "free-running")
    assert cp.label_disagrees_with_render("awake-mixed", "free-running") and not cp.label_disagrees_with_render("asleep", None)


def _write_recording(path: Path, shares: dict, render_hz: float = 60.0, n: int = 600) -> None:
    t, fc = _clock(shares, render_hz, n=n)
    m = t.size
    with h5py.File(path, "w") as f:
        f.attrs["metadata"] = json.dumps({"recording_provenance": {"track_id": "synthetic_track"}})
        f.create_dataset("vehicle/timestamps", data=t)
        f.create_dataset("control/timestamps", data=t)
        f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("vehicle/unity_frame_count", data=fc)
        f.create_dataset("vehicle/speed", data=np.full(m, 10.0, dtype=np.float32))
        f.create_dataset("control/steering", data=np.zeros(m, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=np.zeros(m, dtype=np.float32))


def test_a_recording_is_read_on_the_scorer_s_clock_and_names_it(tmp_path: Path, capsys) -> None:
    p = tmp_path / "recording_20260101_000000.h5"
    _write_recording(p, {2: 0.40, 3: 0.42, 4: 0.18})
    c = cp.recording_cadence(p)
    assert c["pattern"] == "awake-mixed" and c["regular_fraction"] == pytest.approx(0.42, abs=1e-9)
    assert c["clock_field"] in ("vehicle/unity_time", "vehicle/timestamps")
    assert cp.main([str(p), "--hist"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"{p.name}  awake-mixed — regular-50 ms fraction 0.42") and f"on {c['clock_field']}" in out
    assert "interval histogram on" in out and "   50 ms" in out and "   33 ms" in out


def test_pool_rows_group_by_track_and_pattern_and_replay_from_json(tmp_path: Path, capsys) -> None:
    d = tmp_path / "recordings"
    d.mkdir()
    _write_recording(d / "recording_20261124_040000.h5", {2: 0.57, 4: 0.43}, 54.5)
    _write_recording(d / "recording_20261124_120000.h5", {2: 0.62, 4: 0.38}, 57.5)
    _write_recording(d / "recording_20261124_130000.h5", {2: 0.40, 3: 0.42, 4: 0.18})
    _write_recording(d / "recording_20261124_140000.h5", {2: 0.16, 3: 0.70, 4: 0.14})
    _write_recording(d / "recording_20261124_150000.h5", {2: 0.17, 3: 0.68, 4: 0.15})
    _write_recording(d / "recording_20261124_160000.h5", {2: 0.41, 3: 0.40, 4: 0.19})
    _write_recording(d / "recording_20261124_170000.h5", {3: 1.0}, n=cp.POOL_MIN_FRAMES - 50)      # too short for the pool
    rows = cp.scan_pool(d)
    assert [r["recording"][10:25] for r in rows] == [f"20261124_{h}0000" for h in ("04", "12", "13", "14", "15", "16")]
    assert {r["track_id"] for r in rows} == {"synthetic_track"} and all(r["experiment"] is None for r in rows)
    assert [cp.pool_group(r) for r in rows] == ["asleep <56 Hz", "asleep ≥56 Hz"] + ["awake-mixed"] * 4
    report = "\n".join(cp.pool_report(rows))
    assert "CADENCE POOL — 6 recordings" in report
    assert "synthetic_track asleep <56 Hz    1" in report and "synthetic_track asleep ≥56 Hz    1" in report
    assert "synthetic_track awake-mixed      4" in report
    assert f"fraction < {cp.AWAKE_LUMP_SPLIT:.2f} vs >= {cp.AWAKE_LUMP_SPLIT:.2f}" in report and "low 2:" in report and "high 2:" in report
    assert "0 disagreement(s) of 6 with a frame counter" in report
    rows_json = tmp_path / "rows.json"
    rows_json.write_text(json.dumps(rows))
    assert cp.main(["--rows", str(rows_json)]) == 0
    assert capsys.readouterr().out.strip() == report
    assert cp.main(["--rows", str(rows_json), "--track", "another_track"]) == 0
    assert "CADENCE POOL — 0 recordings" in capsys.readouterr().out
