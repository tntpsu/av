"""tools/lmpc_plant_gain — the LMPC command chain in one unit and the plant's steer-to-yaw wheelbase per arc
(T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2, 2026-11-10). Real tier on the one-reference recordings of 2026-11-10 (legacy
interface, kinematic model): interface 0.70, implied L_eff 3.5–3.7 vs model 3.21, writers 0.74–0.77. Synthetic tier pins the
verdicts and the lint check's severities."""
from __future__ import annotations

import json
import math
from pathlib import Path

import h5py
import numpy as np
import pytest

from tools import lmpc_plant_gain as pg
from tools import lmpc_writers as lw
from tools.debug_visualizer.backend import invariant_lint as il

REPO = Path(__file__).resolve().parents[1]
REC_HILL = REPO / "data/recordings/recording_20261110_102657.h5"
REC_MIXED = REPO / "data/recordings/recording_20261110_102543.h5"
REC_SWEEP = REPO / "data/recordings/recording_20261110_102426.h5"


def _snapshot(units="normalized_legacy", mode="kinematic", leff=0.0, g=0.78, act=True, max_steering=0.7):
    return json.dumps({"trajectory": {"mpc": {"mpc_output_units": units, "mpc_plant_gain_model": mode, "mpc_plant_leff_m": leff,
                                              "mpc_wheelbase_m": 2.5, "mpc_actuator_gain_ratio": g, "mpc_actuator_model_enabled": act,
                                              "mpc_e_lat_reference_mode": "at_car_gt_legacy"}},
                       "control": {"lateral": {"max_steering": max_steering}, "interframe_extrapolation": {"enabled": True}}})


def _write(path, *, n=600, kappa=0.010, speed=8.8, leff_plant=3.6, interface=0.7, writer_ratio=1.0, snapshot=None, fired_every=2):
    """A steady LMPC arc: the wheel holds atan(L_plant·κ); the camera QP output q sends q×interface; inter-frame sends ratio × that."""
    t = np.arange(n) * 0.05
    on = np.arange(n) >= 100
    k = np.where(on, kappa, 0.0)
    maxdeg = 30.0 + (16.0 - 30.0) * min(speed / 12.0, 1.0)
    wheel_deg = np.where(on, math.degrees(math.atan(leff_plant * kappa)), 0.0)
    need = wheel_deg / maxdeg                                  # Unity-norm input that holds the arc
    qp = -need / interface                                     # the QP output that, after the interface, yields the need
    cam = qp * interface
    count = np.zeros(n, dtype=np.int16)
    if fired_every:
        count[::fired_every] = 1
    ifs = np.where(count > 0, cam * writer_ratio, np.nan)
    with h5py.File(path, "w") as f:
        f.create_dataset(lw.UNITY_TIME, data=t)
        f.create_dataset(lw.SPEED, data=np.full(n, speed, dtype=np.float32))
        f.create_dataset(lw.KAPPA_MAP_ABS, data=k.astype(np.float32))
        f.create_dataset(lw.KAPPA_MPC, data=(-k).astype(np.float32))
        f.create_dataset(lw.REGIME, data=np.full(n, lw.LINEAR_MPC_CODE, dtype=np.int32))
        f.create_dataset(lw.CAMERA_E_LAT, data=np.zeros(n, dtype=np.float32))
        f.create_dataset(lw.CAMERA_SOURCE, data=np.array(["at_car_gt"] * n, dtype="S32"))
        f.create_dataset(lw.INTERFRAME_E_LAT, data=np.zeros(n, dtype=np.float32))
        f.create_dataset(lw.INTERFRAME_COUNT, data=count)
        f.create_dataset(lw.AT_CAR_ROAD_FRAME, data=np.zeros(n, dtype=np.float32))
        f.create_dataset(lw.HEADING_ERR, data=np.zeros(n, dtype=np.float32))
        f.create_dataset(lw.GT_LOOKAHEAD, data=np.full(n, 6.0, dtype=np.float32))
        f.create_dataset(pg.QP_OUTPUT, data=qp.astype(np.float32))
        f.create_dataset(pg.CAMERA_SENT, data=cam.astype(np.float32))
        f.create_dataset(lw.INTERFRAME_STEERING, data=ifs.astype(np.float32))
        f.create_dataset(pg.UNITY_INPUT, data=(-need).astype(np.float32))
        f.create_dataset(pg.UNITY_MAX_DEG, data=np.full(n, maxdeg, dtype=np.float32))
        f.create_dataset(pg.DESIRED_DEG, data=(-wheel_deg).astype(np.float32))
        f.create_dataset(pg.WHEEL_DEG, data=wheel_deg.astype(np.float32))
        f.create_dataset(pg.HEADING, data=np.zeros(n, dtype=np.float32))
        f.create_dataset(lw.SNAPSHOT, data=np.array([snapshot or _snapshot()], dtype=h5py.string_dtype()))
    return path


class TestSynthetic:
    def test_legacy_set_is_a_three_way_mismatch(self, tmp_path):
        p = _write(tmp_path / "legacy.h5", interface=0.7, writer_ratio=0.77, snapshot=_snapshot())
        with h5py.File(p, "r") as f:
            r = pg.arc_plant_gain(f)
        assert r["verdict"] == "mismatch:interface+plant_leff+writer_split"
        assert r["interface_ratio"] == pytest.approx(0.70, abs=0.01)
        assert r["implied_leff_m"] == pytest.approx(3.6, abs=0.02) and r["arms"]["model_dc_leff_m"] == pytest.approx(2.5 / 0.78, abs=0.01)
        assert r["writer_cmd_ratio"] == pytest.approx(0.77, abs=0.01)

    def test_fixed_set_matches_the_plant(self, tmp_path):
        p = _write(tmp_path / "fixed.h5", interface=1.0, writer_ratio=1.0, snapshot=_snapshot(units="speed_map", mode="measured_leff", leff=3.6, g=1.0))
        with h5py.File(p, "r") as f:
            r = pg.arc_plant_gain(f)
            fnd = il.check_lmpc_command_interface(f)
        assert r["verdict"] == "model_matches_plant" and r["leff_ratio"] == pytest.approx(1.0, abs=0.02)
        assert fnd["severity"] == "PASS"

    def test_lint_warn_names_each_offending_constant(self, tmp_path):
        p = _write(tmp_path / "legacy.h5", interface=0.7, writer_ratio=0.77)
        with h5py.File(p, "r") as f:
            fnd = il.check_lmpc_command_interface(f)
        assert fnd["severity"] == "WARN"
        for word in ("0.70× the QP output", "L_eff 3.60 m", "0.77× the camera writer", "never q_lat"):
            assert word in fnd["detail"], fnd["detail"]

    def test_straight_run_skips(self, tmp_path):
        p = _write(tmp_path / "straight.h5", kappa=0.0)
        with h5py.File(p, "r") as f:
            r = pg.arc_plant_gain(f)
            fnd = il.check_lmpc_command_interface(f)
        assert r["verdict"] == "no_arc_frames" and fnd["severity"] == "SKIP"

    def test_model_arms_from_config(self):
        cfg = json.loads(_snapshot(units="speed_map", mode="measured_leff", leff=3.6, g=1.0))
        a = pg.model_arms(cfg)
        assert a["output_units"] == "speed_map" and a["expected_interface"] == 1.0 and a["model_dc_leff_m"] == pytest.approx(3.6)

    def test_check_registered_before_arm_keys_and_keys_are_arms(self):
        names = [c.__name__ for c in il.CHECKS]
        assert names.index("check_lmpc_command_interface") < names.index("check_snapshot_arm_keys")
        for key in ("trajectory.mpc.mpc_output_units", "trajectory.mpc.mpc_plant_leff_m", "trajectory.mpc.mpc_actuator_gain_ratio",
                    "trajectory.mpc.mpc_ff_decomposition_actuator_consistent"):
            assert key in il.ARM_KEYS


@pytest.mark.skipif(not (REC_HILL.exists() and REC_MIXED.exists() and REC_SWEEP.exists()), reason="2026-11-10 one-reference recordings not on disk")
class TestOneReferenceRecordings:
    """The legacy interface and model, measured: the numbers the fix was designed from."""

    @pytest.mark.parametrize("rec,kappa,leff_lo,leff_hi", [(REC_HILL, 0.010, 3.45, 3.65), (REC_MIXED, 0.005, 3.55, 3.75), (REC_SWEEP, 0.0033, 3.5, 3.7)])
    def test_plant_wheelbase_interface_and_writer_split(self, rec, kappa, leff_lo, leff_hi):
        with h5py.File(rec, "r") as f:
            r = pg.arc_plant_gain(f)
            fnd = il.check_lmpc_command_interface(f)
        assert r["verdict"].startswith("mismatch")
        assert leff_lo < r["implied_leff_m"] < leff_hi
        assert r["interface_ratio"] == pytest.approx(0.70, abs=0.02)            # control.lateral.max_steering applied to the LMPC
        assert 0.65 < r["writer_cmd_ratio"] < 0.80                                # inter-frame ÷ camera at the same state
        assert 0.98 < r["plant_dc_gain"] < 1.07                                   # wheel ÷ desired: the actuator's DC gain is 1
        assert fnd["severity"] == "WARN"
        assert all(abs(s["kappa_map"] - kappa) < 0.0005 for s in r["stretches"])

    def test_heading_bias_on_arcs_has_the_sign_of_curvature(self):
        """ψ_measured on steady arcs is −0.2° (hill, left), +0.5° (mixed, right), −0.35° (sweeping, left) while the kinematic heading error is
        0 — the chord-lag defect in Unity's road heading (fixed in GroundTruthReporter the same day)."""
        signs = []
        for rec in (REC_HILL, REC_MIXED, REC_SWEEP):
            with h5py.File(rec, "r") as f:
                r = pg.arc_plant_gain(f)
            s = r["stretches"][0]
            assert 0.1 < abs(s["heading_bias_deg"]) < 1.0
            signs.append(np.sign(s["heading_bias_deg"]) == np.sign(s["kappa_mpc"]))
        assert all(signs)
