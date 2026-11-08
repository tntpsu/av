"""ACC following-jerk metric on a uniform differentiation grid (T-METRIC-ACC-JERK-CADENCE-JITTER, 2026-11-03).

The legacy formula took second differences of EMA-filtered speed divided by the per-frame dt twice. At the control loop's own
cadence (dt 0.033–0.075 s) ~80 % of the result was frame-interval jitter: the same traces read 12–17 m/s³ on the recorded grid
and 1.4–3.9 on a uniform one, and the LongitudinalComfort layer flipped 100 ↔ 92 ↔ 85 on seven ACC scenarios on noise.
These tests pin: jitter invariance of the uniform grid, that a real jerk event is still seen, that ACC drop-outs are not
interpolated across, the kill-switch, and the registry gates. Run: pytest tests/test_acc_jerk_grid.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from tools.drive_summary_core import acc_rate_metrics  # noqa: E402
from tools.scoring_registry import (  # noqa: E402
    ACC_JERK_GRID,
    ACC_JERK_P95_EMERGENCY_GATE_MPS3,
    ACC_JERK_P95_GATE_MPS3,
    JERK_P95_GATE_MPS3,
)


def _speed(t: np.ndarray) -> np.ndarray:
    """Smooth following profile: 10 m/s with a gentle 0.15 Hz, 0.6 m/s modulation (true jerk ≈ 0.5 m/s³)."""
    return 10.0 + 0.6 * np.sin(2 * np.pi * 0.15 * t)


def _jittered_times(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dt = rng.uniform(0.033, 0.075, n)          # the measured p05–p95 of the recorded clock
    return 3.0 + np.concatenate([[0.0], np.cumsum(dt[1:])])


def test_uniform_grid_is_jitter_invariant_and_recorded_grid_is_not() -> None:
    t_j = _jittered_times(1200)
    t_u = np.linspace(t_j[0], t_j[-1], 1200)
    v_j, v_u = _speed(t_j), _speed(t_u)
    uni_j = acc_rate_metrics(t_j, v_j, grid="uniform")["jerk_p95_filtered"]
    uni_u = acc_rate_metrics(t_u, v_u, grid="uniform")["jerk_p95_filtered"]
    rec_j = acc_rate_metrics(t_j, v_j, grid="recorded")["jerk_p95_filtered"]
    rec_u = acc_rate_metrics(t_u, v_u, grid="recorded")["jerk_p95_filtered"]
    assert uni_j == pytest.approx(uni_u, rel=0.25)          # same car, same number
    assert rec_u == pytest.approx(uni_u, rel=0.25)          # on a truly uniform clock both grids agree
    assert rec_j > 3.0 * uni_j                               # the recorded grid amplifies the jitter
    assert uni_j < ACC_JERK_P95_GATE_MPS3                    # a gentle follower passes


def test_a_real_jerk_event_is_still_measured() -> None:
    """Stop-go style following: acceleration alternates ±1.5 m/s² every 4 s with 0.4 s transitions (jerk ≈ 7.5 m/s³ for
    ~10 % of the time). A P95 over the active frames must see it; a single 0.3 s event (< 1 % of frames) by design does not."""
    t = _jittered_times(1600)
    tt = t - t[0]
    phase = np.floor(tt / 4.0)
    frac = (tt % 4.0) / 0.4
    sign = np.where(phase % 2 == 0, 1.0, -1.0)
    accel = sign * 1.5 * np.clip(frac, 0.0, 1.0) + np.where(frac < 1.0, -sign * 1.5 * (1.0 - frac), 0.0)
    v = 10.0 + np.concatenate([[0.0], np.cumsum(accel[1:] * np.diff(t))])
    quiet = acc_rate_metrics(t, _speed(t), grid="uniform")["jerk_p95_filtered"]
    event = acc_rate_metrics(t, v, grid="uniform")["jerk_p95_filtered"]
    assert event > 2.0 * quiet
    assert event > 1.0
    # and the recorded grid does not change the verdict direction either
    assert acc_rate_metrics(t, v, grid="recorded")["jerk_p95_filtered"] > acc_rate_metrics(t, _speed(t), grid="recorded")["jerk_p95_filtered"]


def test_drop_outs_are_not_interpolated_across() -> None:
    t1 = _jittered_times(400, seed=1)
    t2 = t1[-1] + 12.0 + (_jittered_times(400, seed=2) - 3.0)   # 12 s ACC drop-out between the two runs
    v1 = _speed(t1)
    v2 = _speed(t2) - 4.0                                    # the car is 4 m/s slower when ACC re-engages
    joined = acc_rate_metrics(np.concatenate([t1, t2]), np.concatenate([v1, v2]), grid="uniform")
    separate = max(acc_rate_metrics(t1, v1, grid="uniform")["jerk_p95_filtered"],
                   acc_rate_metrics(t2, v2, grid="uniform")["jerk_p95_filtered"])
    assert joined["runs"] == 2
    assert joined["jerk_p95_filtered"] <= separate * 1.05    # no synthetic jerk from bridging the gap


def test_commanded_accel_follows_the_same_grid() -> None:
    t = _jittered_times(600)
    cmd = 0.5 * np.sin(2 * np.pi * 0.2 * t)
    r = acc_rate_metrics(t, _speed(t), cmd, grid="uniform")
    assert r["commanded_jerk_p95"] > 0.0 and r["commanded_accel_delta_p95"] > 0.0
    assert r["grid_dt_s"] == pytest.approx(float(np.median(np.diff(t))), rel=1e-6)
    r0 = acc_rate_metrics(t[:2], _speed(t[:2]), grid="uniform")
    assert r0["jerk_p95_filtered"] == 0.0 and r0["runs"] == 0


def test_registry_gates_are_the_comfort_convention() -> None:
    assert ACC_JERK_GRID == "uniform"
    assert ACC_JERK_P95_GATE_MPS3 == pytest.approx(JERK_P95_GATE_MPS3) == pytest.approx(6.0)
    assert ACC_JERK_P95_EMERGENCY_GATE_MPS3 == pytest.approx(2.5 * ACC_JERK_P95_GATE_MPS3)


def test_kill_switch_reproduces_the_legacy_value_on_a_real_recording() -> None:
    """h2_steady 2026-11-03 read 11.81 m/s³ on the recorded grid and 1.79 on the uniform one (session measurement)."""
    import glob, json, os
    import h5py
    ledger = REPO_ROOT / "data" / "reports" / "suite_history.jsonl"
    cands = [json.loads(l) for l in ledger.read_text().splitlines()] if ledger.exists() else []
    # The numbers below belong to THE 2026-11-03 recording (recording_20261103_040438): the first selector took the newest
    # H2 row ≥ 11-03 and broke on the first fresh H2 of 2026-11-07 (jittered vs regular cadence changes the recorded-grid
    # value: 10.1 vs 11.8). Pin to the dated recording; skip when it is pruned.
    cands = [r for r in cands if r["track_id"] == "highway_h2_steady" and str(r["recorded_at"]).startswith("2026-11-03")]
    if not cands:
        pytest.skip("the 2026-11-03 highway_h2_steady recording is not in the ledger")
    p = REPO_ROOT / "data" / "recordings" / sorted(cands, key=lambda r: r["recorded_at"])[-1]["recording"]
    if not p.exists():
        pytest.skip("recording pruned")
    with h5py.File(p, "r") as f:
        t = f["vehicle/timestamps"][:].astype(float)
        v = f["vehicle/speed"][:].astype(float)
        act = f["vehicle/acc_active"][:] > 0.5
    m = act & np.isfinite(v)
    rec = acc_rate_metrics(t[m], v[m], grid="recorded")["jerk_p95_filtered"]
    uni = acc_rate_metrics(t[m], v[m], grid="uniform")["jerk_p95_filtered"]
    assert rec == pytest.approx(11.81, abs=0.6)
    assert uni == pytest.approx(1.8, abs=0.4)
    assert rec > 5 * uni
