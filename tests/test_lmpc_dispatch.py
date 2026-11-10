"""tools/lmpc_dispatch — which LMPC QP structure drove each frame (T-LMPC-ARC-OSCILLATION-GROWTH-R100, 2026-11-09).

The two-solver speed gate (kinematic / actuator-augmented, hysteresis) sat on hill's 8.86 m/s profile speed; the solver that drove an
arc was the entry transient's choice. The helper reconstructs the controller's state machine from speed on older recordings and reads
the recorded fields on newer ones; the invariant lint WARNs when LMPC frames dwell in the band or the structure switches on an arc."""
from __future__ import annotations

import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from tools import lmpc_dispatch as ld
from tools.debug_visualizer.backend import invariant_lint as il

REPO = Path(__file__).resolve().parents[1]
REC_164254 = REPO / "data/recordings/recording_20261108_164254.h5"


def _snapshot(gate=9.0, hys=0.5, enabled=True):
    return json.dumps({"trajectory": {"mpc": {"mpc_actuator_model_enabled": enabled, "mpc_actuator_speed_gate_mps": gate,
                                              "mpc_actuator_speed_gate_hysteresis_mps": hys}}})


def _write(path, speed, kappa, regime=None, snapshot=None, recorded_active=None, q_lat=None):
    n = len(speed)
    with h5py.File(path, "w") as f:
        f.create_dataset(ld.SPEED, data=np.asarray(speed, dtype=np.float32))
        f.create_dataset(ld.KAPPA_MAP_ABS, data=np.asarray(kappa, dtype=np.float32))
        f.create_dataset(ld.REGIME, data=np.asarray(regime if regime is not None else np.ones(n), dtype=np.int32))
        f.create_dataset(ld.SNAPSHOT, data=np.array([snapshot or _snapshot()], dtype=h5py.string_dtype()))
        f.create_dataset("vehicle/unity_time", data=np.arange(n, dtype=np.float64) * 0.05)
        if recorded_active is not None:
            f.create_dataset(ld.RECORDED_ACTIVE, data=np.asarray(recorded_active, dtype=bool))
        if q_lat is not None:
            f.create_dataset(ld.RECORDED_Q_LAT, data=np.asarray(q_lat, dtype=np.float32))
    return path


# ── the state machine ───────────────────────────────────────────────────────────────────────────────────────────
class TestReconstruct:
    def test_starts_below_the_gate_and_arms_above_gate_plus_hysteresis(self):
        v = np.array([8.9, 9.2, 9.49, 9.5, 9.6, 9.0, 8.6, 8.5, 8.4, 9.0])
        a = ld.reconstruct_active(v, 9.0, 0.5)
        assert a.tolist() == [False, False, False, True, True, True, True, False, False, False]

    def test_hysteresis_holds_inside_the_band(self):
        v = np.concatenate([[10.0], np.full(50, 8.86)])      # armed on the launch straight, then the hill profile speed
        assert ld.reconstruct_active(v, 9.0, 0.5).all()
        v2 = np.concatenate([[10.0, 8.4], np.full(50, 8.86)])  # one dip to 8.4 → kinematic for the whole arc
        a2 = ld.reconstruct_active(v2, 9.0, 0.5)
        assert a2[0] and not a2[2:].any()

    def test_gate_zero_is_always_actuator_and_disabled_is_never(self):
        v = np.linspace(0, 14, 50)
        assert ld.reconstruct_active(v, 0.0, 0.5).all()
        assert not ld.reconstruct_active(v, 9.0, 0.5, enabled=False).any()


# ── the helper on recordings ────────────────────────────────────────────────────────────────────────────────────
def _hill_like(tmp_path, **kw):
    """Launch to 11.7, brake into an R100 arc (κ 0.01) at 8.86 with a dip to 8.4 on entry, straight, second arc without the dip."""
    v = np.concatenate([np.linspace(0, 11.7, 120), np.full(60, 11.7), np.linspace(11.7, 8.4, 40), np.full(200, 8.86),
                        np.linspace(8.86, 11.7, 60), np.full(60, 11.7), np.linspace(11.7, 8.9, 40), np.full(200, 8.9)])
    k = np.concatenate([np.zeros(220), np.full(240, 0.01), np.zeros(160), np.full(160, 0.01)])
    return _write(tmp_path / "hill_like.h5", v, k, **kw)


class TestSolverDispatch:
    def test_reconstructed_on_a_pre_field_recording_names_the_arc_switch(self, tmp_path):
        with h5py.File(_hill_like(tmp_path), "r") as f:
            d = ld.solver_dispatch(f)
        assert d["source"] == "reconstructed" and d["enabled"] and d["gate_mps"] == 9.0
        a = d["actuator_active"]
        assert a[150] and not a[300]            # armed on the launch straight; kinematic through arc 1 after the 8.4 dip
        assert a[700]                           # arc 2: no dip → actuator
        assert d["dwell_in_band_frac"] > 0.20   # the hill operating point sits in the band
        assert ld.solver_label(d, 220, 430).startswith("kinematic") and ld.solver_label(d, 620, 780).startswith("actuator")
        assert d["switches_on_arc"].tolist() == [434]       # re-arms while still on arc 1 — a switch ON an arc

    def test_recorded_fields_win_over_the_reconstruction(self, tmp_path):
        n = 780
        rec = np.zeros(n, dtype=bool); rec[400:] = True
        with h5py.File(_hill_like(tmp_path, recorded_active=rec, q_lat=np.full(n, 1.9)), "r") as f:
            d = ld.solver_dispatch(f)
        assert d["source"] == "recorded" and d["actuator_active"].tolist() == rec.tolist()
        assert d["q_lat_effective"] is not None and float(d["q_lat_effective"][0]) == pytest.approx(1.9)
        assert ld.solver_label(d, 0, 100) == "kinematic"

    def test_ungated_recording_has_no_band_and_one_solver(self, tmp_path):
        with h5py.File(_hill_like(tmp_path, snapshot=_snapshot(gate=0.0)), "r") as f:
            d = ld.solver_dispatch(f)
        assert d["actuator_active"].all() and not d["in_band"].any() and d["switches"].size == 0

    def test_label_is_not_lmpc_on_stanley_frames(self, tmp_path):
        v = np.full(300, 6.0); k = np.full(300, 0.0167); regime = np.full(300, -1)   # Stanley on mixed R60
        with h5py.File(_write(tmp_path / "st.h5", v, k, regime=regime), "r") as f:
            d = ld.solver_dispatch(f)
        assert ld.solver_label(d, 0, 300) == "not-LMPC"

    def test_switch_on_a_straight_is_not_an_arc_switch(self, tmp_path):
        v = np.concatenate([np.linspace(0, 11.7, 100), np.linspace(11.7, 8.0, 100), np.full(100, 8.0)])
        with h5py.File(_write(tmp_path / "s.h5", v, np.zeros(300)), "r") as f:
            d = ld.solver_dispatch(f)
        assert d["switches"].size == 2 and d["switches_on_arc"].size == 0


# ── the lint check ──────────────────────────────────────────────────────────────────────────────────────────────
class TestLintCheck:
    def test_registered(self):
        assert il.check_lmpc_solver_dispatch in il.CHECKS
        assert "trajectory.mpc.mpc_actuator_speed_gate_mps" in il.ARM_KEYS

    def test_warns_on_dwell_and_arc_switch(self, tmp_path):
        with h5py.File(_hill_like(tmp_path), "r") as f:
            r = il.check_lmpc_solver_dispatch(f)
        assert r["severity"] == "WARN" and "gate band" in r["detail"] and "switch" in r["detail"] and "never tune q_lat" in r["detail"]
        assert r["value"]["source"] == "reconstructed" and r["value"]["switches_on_arc"]

    def test_skips_when_ungated(self, tmp_path):
        with h5py.File(_hill_like(tmp_path, snapshot=_snapshot(gate=0.0)), "r") as f:
            r = il.check_lmpc_solver_dispatch(f)
        assert r["severity"] == "SKIP" and "ungated" in r["detail"]

    def test_passes_when_the_operating_point_is_clear_of_the_band(self, tmp_path):
        v = np.concatenate([np.linspace(0, 12.0, 100), np.full(400, 12.0)])
        k = np.concatenate([np.zeros(200), np.full(300, 0.002)])
        with h5py.File(_write(tmp_path / "hwy.h5", v, k), "r") as f:
            r = il.check_lmpc_solver_dispatch(f)
        assert r["severity"] == "PASS"


@pytest.mark.skipif(not REC_164254.exists(), reason="2026-11-08 hill recording not on disk")
def test_real_tier_164254_is_the_filed_case():
    """The worst 11-08 grower: both arcs on the kinematic solver after a dip to 8.5, two structure switches on arcs (lint WARN)."""
    with h5py.File(REC_164254, "r") as f:
        d = ld.solver_dispatch(f)
        r = il.check_lmpc_solver_dispatch(f)
    assert d["source"] == "reconstructed" and d["gate_mps"] == 9.0
    assert d["dwell_in_band_frac"] > 0.5 and len(d["switches_on_arc"]) == 2
    assert 8.7 < d["arc_speed_median_mps"] < 9.0
    assert r["severity"] == "WARN"
