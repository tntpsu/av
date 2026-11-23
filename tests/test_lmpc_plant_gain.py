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


def _snapshot(units="normalized_legacy", mode="kinematic", leff=0.0, g=0.78, act=True, max_steering=0.7, heading_source="body"):
    return json.dumps({"trajectory": {"mpc": {"mpc_output_units": units, "mpc_plant_gain_model": mode, "mpc_plant_leff_m": leff,
                                              "mpc_wheelbase_m": 2.5, "mpc_actuator_gain_ratio": g, "mpc_actuator_model_enabled": act,
                                              "mpc_e_lat_reference_mode": "at_car_gt_legacy", "mpc_heading_error_source": heading_source}},
                       "control": {"lateral": {"max_steering": max_steering}, "interframe_extrapolation": {"enabled": True}}})


def _write(path, *, n=600, kappa=0.010, speed=8.8, leff_plant=3.6, interface=0.7, writer_ratio=1.0, snapshot=None, fired_every=2,
           body_slip_deg=0.0, qp_heading_from="body"):
    """A steady LMPC arc: the wheel holds atan(L_plant·κ); the camera QP output q sends q×interface; inter-frame sends ratio × that.
    The car travels the arc exactly (course = road tangent) with its body `body_slip_deg` off the travel; the QP's ψ is the body
    heading (`qp_heading_from="body"`, legacy) or the course (0)."""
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
        # world path: arc of curvature κ (turning +x = right in Unity heading atan2(x, z)); travel direction == road tangent
        s_odo = np.cumsum(np.r_[0.0, np.full(n - 1, speed * 0.05)])
        if kappa > 0:
            R = 1.0 / kappa; th = kappa * s_odo
            pos = np.stack([R * (1 - np.cos(th)), np.full(n, 0.8), R * np.sin(th)], axis=1)
        else:
            th = np.zeros(n); pos = np.stack([np.zeros(n), np.full(n, 0.8), s_odo], axis=1)
        road_deg = np.degrees(th) % 360.0
        f.create_dataset(pg.POSITION, data=pos.astype(np.float32))
        f.create_dataset(pg.ROAD_HEADING, data=road_deg.astype(np.float32))
        f.create_dataset(pg.CAR_HEADING, data=((road_deg + body_slip_deg) % 360.0).astype(np.float32))
        psi_qp = np.where(on, math.radians(body_slip_deg) if qp_heading_from == "body" else 0.0, 0.0)
        f.create_dataset(pg.HEADING, data=psi_qp.astype(np.float32))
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


REC_MIXED_FIXED = REPO / "data/recordings/recording_20261110_205613.h5"      # fixed set (26149b6), body heading as ψ: slip +0.39°
REC_SWEEP_FIXED = REPO / "data/recordings/recording_20261110_205446.h5"      # −0.27°
REC_HILL_FIXED = REPO / "data/recordings/recording_20261110_210608.h5"       # +0.06°


class TestHeadingIsBodyNotCourse:
    """T-GT-HEADING-IS-BODY-NOT-COURSE (2026-11-10): the travel direction from positions equals the GT road tangent on steady arcs;
    the body heading does not — and the QP was driven on the body heading."""

    def test_synthetic_body_slip_in_the_qp_heading_warns(self, tmp_path):
        p = _write(tmp_path / "body.h5", interface=1.0, writer_ratio=1.0, body_slip_deg=0.39, qp_heading_from="body",
                   snapshot=_snapshot(units="speed_map", mode="measured_leff", leff=3.6, g=1.0, heading_source="body"))
        with h5py.File(p, "r") as f:
            r = pg.arc_plant_gain(f)
            fnd = il.check_lmpc_heading_source(f)
        s0 = r["stretches"][0]
        assert abs(s0["travel_minus_road_deg"]) < 0.02                      # the course IS the tangent
        assert s0["body_slip_deg"] == pytest.approx(0.39, abs=0.02)
        assert s0["qp_heading_minus_course_deg"] == pytest.approx(0.39, abs=0.02)
        assert r["heading_verdict"] == "qp_heading_carries_body_slip" and r["heading_source"] == "body"
        assert fnd["severity"] == "WARN" and "body slip" in fnd["detail"] and "never q_heading" in fnd["detail"]
        assert pg.stretch_slip_label(r, s0["frame_start"], s0["frame_end"]).startswith("slip=+0.39")

    def test_synthetic_course_as_the_qp_heading_passes(self, tmp_path):
        p = _write(tmp_path / "course.h5", interface=1.0, writer_ratio=1.0, body_slip_deg=0.39, qp_heading_from="course",
                   snapshot=_snapshot(units="speed_map", mode="measured_leff", leff=3.6, g=1.0, heading_source="course"))
        with h5py.File(p, "r") as f:
            r = pg.arc_plant_gain(f)
            fnd = il.check_lmpc_heading_source(f)
        assert r["heading_verdict"] == "qp_heading_is_course"
        assert r["stretches"][0]["body_slip_deg"] == pytest.approx(0.39, abs=0.02)   # the slip is still there — it just is not the QP's ψ
        assert fnd["severity"] == "PASS"

    def test_straight_run_skips_the_heading_check(self, tmp_path):
        p = _write(tmp_path / "straight.h5", kappa=0.0)
        with h5py.File(p, "r") as f:
            assert il.check_lmpc_heading_source(f)["severity"] == "SKIP"

    def test_check_registered_before_arm_keys_and_key_is_an_arm(self):
        names = [c.__name__ for c in il.CHECKS]
        assert names.index("check_lmpc_heading_source") < names.index("check_snapshot_arm_keys")
        assert "trajectory.mpc.mpc_heading_error_source" in il.ARM_KEYS

    @pytest.mark.skipif(not (REC_MIXED_FIXED.exists() and REC_SWEEP_FIXED.exists() and REC_HILL_FIXED.exists()), reason="2026-11-10 fixed-set recordings not on disk")
    @pytest.mark.parametrize("rec,slip_lo,slip_hi", [(REC_MIXED_FIXED, 0.33, 0.45), (REC_SWEEP_FIXED, -0.32, -0.22), (REC_HILL_FIXED, 0.0, 0.12)])
    def test_fixed_set_recordings_travel_is_the_tangent_and_the_body_is_not(self, rec, slip_lo, slip_hi):
        """Measured 2026-11-10 22:30: travel − road −0.002 / −0.002 / −0.013°; body − travel +0.389 / −0.265 / +0.063°; the QP's ψ was the body."""
        with h5py.File(rec, "r") as f:
            r = pg.arc_plant_gain(f)
            fnd = il.check_lmpc_heading_source(f)
        s0 = r["stretches"][0]
        assert abs(s0["travel_minus_road_deg"]) < 0.05
        assert slip_lo < s0["body_slip_deg"] < slip_hi
        assert r["heading_source"] == "body"
        if abs(s0["body_slip_deg"]) > pg.HEADING_SLIP_BAND_DEG:
            assert r["heading_verdict"] == "qp_heading_carries_body_slip" and fnd["severity"] == "WARN"


def _write_arc_exits(path, *, exits_s, run_s=60.0, dt=0.05, state_off_deg=1.8, decay_s=1.0):
    """A tight arc (κ 0.04) ending on a straight at each of `exits_s`; from the exit the LMPC's heading state sits `state_off_deg` off the
    body heading and decays with `decay_s` — the transient every exit shows. Its 3 s mean is state_off·decay·(1 − e^(−3/decay))/3."""
    n = int(round(run_s / dt)); t = np.arange(n) * dt
    k = np.zeros(n); state = np.zeros(n)
    for t0 in exits_s:
        k[(t >= t0 - 5.0) & (t < t0)] = 0.04
        after = t >= t0
        state[after] = np.radians(state_off_deg) * np.exp(-(t[after] - t0) / decay_s)
    with h5py.File(path, "w") as f:
        f.create_dataset(pg.UNITY_TIME, data=10.0 + t)
        f.create_dataset(pg.KAPPA_MAP_ABS, data=k.astype(np.float32))
        f.create_dataset(pg.BODY_HEADING_DEG, data=np.zeros(n, dtype=np.float32))
        f.create_dataset(pg.HEADING_STATE, data=state)
        f.create_dataset(pg.REGIME, data=np.full(n, pg.LINEAR_MPC_CODE, dtype=np.int32))


class TestArcExitWindowCutByTheRunEnd:
    """T-LINT-ARC-EXIT-WINDOW-TRUNCATED (2026-11-23): hairpin_15's second arc exit is 0.8 s before the end of a 60 s run. The mean over
    what the run left of the 3 s window (1.66–1.86°) was held against a bar set on full windows (the same runs' first exit: 0.75–0.83°),
    and whether the exit was counted at all turned on a few frames — WARN on one arm, SKIP on its control."""

    def _exits(self, tmp_path, **kw):
        p = tmp_path / "exits.h5"; _write_arc_exits(p, **kw)
        with h5py.File(p, "r") as f:
            return pg.arc_exit_state_errors(f)

    def test_a_window_cut_by_the_run_end_is_listed_not_judged(self, tmp_path):
        r = self._exits(tmp_path, exits_s=(27.0, 59.2))
        assert r["verdict"] == "ok" and len(r["exits"]) == 1
        assert r["exits"][0]["t0_s"] == pytest.approx(27.0, abs=0.06) and r["exits"][0]["error_deg"] == pytest.approx(0.57, abs=0.03)
        cut = r["truncated_exits"]
        assert len(cut) == 1 and cut[0]["window_s"] == pytest.approx(0.75, abs=0.06) and cut[0]["error_deg"] > pg.ARC_EXIT_STATE_ERROR_WARN_DEG
        assert r["max_error_deg"] == pytest.approx(r["exits"][0]["error_deg"])

    def test_the_same_exit_is_judged_once_the_run_covers_its_window(self, tmp_path):
        r = self._exits(tmp_path, exits_s=(27.0, 59.2), run_s=63.0)
        assert r["verdict"] == "ok" and len(r["exits"]) == 2 and r["truncated_exits"] == []
        assert all(e["error_deg"] < pg.ARC_EXIT_STATE_ERROR_WARN_DEG for e in r["exits"])

    def test_a_filter_memory_is_still_named_on_a_full_window(self, tmp_path):
        r = self._exits(tmp_path, exits_s=(27.0,), state_off_deg=2.8, decay_s=3.0)          # the legacy filter: a 3 s memory of the arc's slip
        assert r["verdict"] == "memory" and r["exits"][0]["error_deg"] == pytest.approx(1.77, abs=0.05)

    def test_a_run_whose_only_exit_is_cut_has_no_exit_to_judge(self, tmp_path):
        r = self._exits(tmp_path, exits_s=(59.2,))
        assert r["verdict"] == "no_lmpc_arc_exits" and r["exits"] == [] and len(r["truncated_exits"]) == 1
