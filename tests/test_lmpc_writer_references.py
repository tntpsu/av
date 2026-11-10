"""tools/lmpc_writers — the two LMPC steering writers' references (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3, 2026-11-10).

Pins the measurement that designed the fix: on the 11-09 hill runs the camera writer's `mpc_e_lat` equals
e_car + Ld·sin ψ − ½Ld²κ_mpc (Ld 6.0), the inter-frame writer steers to e_car, the two differ by ~0.15 m on R100 and the car
settles at −w_cam·gap with w_cam the camera command's hold fraction (asleep ≈ 0.5, awake 0 … 0.3). Real-tier tests skip when the
recordings are not on disk; the synthetic tier pins the helper's verdicts and the lint check's severities."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from tools import lmpc_writers as lw
from tools.debug_visualizer.backend import invariant_lint as il

REPO = Path(__file__).resolve().parents[1]
REC_ASLEEP = REPO / "data/recordings/recording_20261109_225301.h5"   # hill, display asleep (34/70 ms), gate-0 arm
REC_AWAKE_1 = REPO / "data/recordings/recording_20261109_223941.h5"  # hill, display awake, inter-frame fired 0.5–0.6 of cycles
REC_AWAKE_2 = REPO / "data/recordings/recording_20261109_224054.h5"  # hill, display awake, inter-frame dominant (at-car ≈ 0)
REC_H2_AWAKE = REPO / "data/recordings/recording_20261107_144348.h5"  # H2 straight, awake weave fixture — no arc frames


# ── synthetic tier ───────────────────────────────────────────────────────────────────────────────────────────────
def _snapshot(mode="lookahead_gt_legacy", la_cost=False, source="planner", interframe=True):
    return json.dumps({"trajectory": {"mpc": {"mpc_e_lat_reference_mode": mode, "mpc_lookahead_cost_enabled": la_cost,
                                              "mpc_lookahead_cost_distance_source": source}},
                       "control": {"interframe_extrapolation": {"enabled": interframe}}})


def _write(path, *, n=600, kappa_left=0.010, gap=0.15, at_car=-0.08, fired_every=2, source="lookahead_gt", snapshot=None,
           ld=6.0, speed=8.86):
    """A hill-like LMPC arc: constant κ, the inter-frame writer firing every `fired_every` cycles (0 = never), camera e_lat =
    at_car + gap, inter-frame e_lat = at_car. Straight run-in for the first 100 frames."""
    t = np.arange(n) * 0.05
    k_map = np.where(np.arange(n) >= 100, abs(kappa_left), 0.0)
    k_mpc = -np.sign(kappa_left) * k_map                        # mpc_curvature_sign −1: left arc → negative κ in the QP
    car = np.where(np.arange(n) >= 100, at_car, 0.0)
    psi = np.zeros(n)
    cam = car + ld * np.sin(psi) - 0.5 * ld ** 2 * k_mpc * 0.0 + np.where(np.arange(n) >= 100, gap, 0.0)
    count = np.zeros(n, dtype=np.int16)
    if fired_every:
        count[::fired_every] = 1
    ife = np.where(count > 0, car, 0.0)
    with h5py.File(path, "w") as f:
        f.create_dataset(lw.UNITY_TIME, data=t)
        f.create_dataset(lw.SPEED, data=np.full(n, speed, dtype=np.float32))
        f.create_dataset(lw.KAPPA_MAP_ABS, data=k_map.astype(np.float32))
        f.create_dataset(lw.KAPPA_MPC, data=k_mpc.astype(np.float32))
        f.create_dataset(lw.REGIME, data=np.full(n, lw.LINEAR_MPC_CODE, dtype=np.int32))
        f.create_dataset(lw.CAMERA_E_LAT, data=cam.astype(np.float32))
        f.create_dataset(lw.CAMERA_SOURCE, data=np.array([source] * n, dtype="S32"))
        f.create_dataset(lw.INTERFRAME_E_LAT, data=ife.astype(np.float32))
        f.create_dataset(lw.INTERFRAME_COUNT, data=count)
        f.create_dataset(lw.AT_CAR_ROAD_FRAME, data=car.astype(np.float32))
        f.create_dataset(lw.HEADING_ERR, data=psi.astype(np.float32))
        f.create_dataset(lw.GT_LOOKAHEAD, data=np.full(n, ld, dtype=np.float32))
        f.create_dataset(lw.SNAPSHOT, data=np.array([snapshot or _snapshot()], dtype=h5py.string_dtype()))
    return path


class TestHelperOnSynthetic:
    def test_two_references_verdict_gap_and_implied_hold(self, tmp_path):
        p = _write(tmp_path / "two.h5", gap=0.15, at_car=-0.08)
        with h5py.File(p, "r") as f:
            r = lw.writer_gap_report(f)
        assert r["verdict"] == "two_references" and r["camera_source_main"] == "lookahead_gt"
        assert r["arc_gap_mean"] == pytest.approx(0.15, abs=1e-3)
        assert len(r["stretches"]) == 1
        s = r["stretches"][0]
        assert s["gap_mean"] == pytest.approx(0.15, abs=1e-3) and s["at_car_mean"] == pytest.approx(-0.08, abs=1e-3)
        assert s["implied_w_cam"] == pytest.approx(0.08 / 0.15, abs=0.01)
        assert s["interframe_fired_frac"] == pytest.approx(0.5, abs=0.02)
        # count model: every other 50 ms cycle has one send → camera holds (1 + 0.5) / 2 of the time
        assert s["model_w_cam"] == pytest.approx(0.75, abs=0.02) and s["predicted_offset_model"] == pytest.approx(-0.1125, abs=0.005)

    def test_one_reference_verdict_when_the_gap_is_zero(self, tmp_path):
        p = _write(tmp_path / "one.h5", gap=0.0, at_car=0.0, source="at_car_gt",
                   snapshot=_snapshot(mode="at_car_gt_legacy", la_cost=True, source="gt_lookahead"))
        with h5py.File(p, "r") as f:
            r = lw.writer_gap_report(f)
        assert r["verdict"] == "one_reference" and abs(r["arc_gap_mean"]) < 1e-6
        assert r["arms"] == {"reference_mode": "at_car_gt_legacy", "lookahead_cost": True, "lookahead_cost_source": "gt_lookahead",
                             "interframe_enabled": True, "interframe_source": "snapshot"}

    def test_no_interframe_sends_is_its_own_verdict(self, tmp_path):
        p = _write(tmp_path / "cam_only.h5", fired_every=0, snapshot=_snapshot(interframe=False))
        with h5py.File(p, "r") as f:
            r = lw.writer_gap_report(f)
        assert r["verdict"] == "no_interframe" and not r["arms"]["interframe_enabled"] and r["stretches"][0]["gap_mean"] != r["stretches"][0]["gap_mean"]

    def test_reference_arms_from_a_config_dict(self):
        cfg = {"trajectory": {"mpc": {"mpc_e_lat_reference_mode": "at_car_gt_legacy", "mpc_lookahead_cost_enabled": True,
                                      "mpc_lookahead_cost_distance_source": "gt_lookahead"}},
               "control": {"interframe_extrapolation": {"enabled": False}}}
        assert lw.reference_arms(cfg) == {"reference_mode": "at_car_gt_legacy", "lookahead_cost": True,
                                          "lookahead_cost_source": "gt_lookahead", "interframe_enabled": False, "interframe_source": "snapshot"}

    def test_interframe_arm_falls_back_to_the_recorded_activity_without_the_snapshot_key(self, tmp_path):
        snap = json.dumps({"trajectory": {"mpc": {"mpc_e_lat_reference_mode": "lookahead_gt_legacy"}}, "control": {"lateral": {}}})
        p_on = _write(tmp_path / "on.h5", snapshot=snap)
        p_off = _write(tmp_path / "off.h5", fired_every=0, snapshot=snap)
        with h5py.File(p_on, "r") as f:
            a_on = lw.reference_arms(f)
        with h5py.File(p_off, "r") as f:
            a_off = lw.reference_arms(f)
        assert a_on["interframe_enabled"] and a_on["interframe_source"] == "recorded"
        assert not a_off["interframe_enabled"] and a_off["interframe_source"] == "recorded"

    def test_absent_fields_report_absent(self, tmp_path):
        p = tmp_path / "bare.h5"
        with h5py.File(p, "w") as f:
            f.create_dataset(lw.UNITY_TIME, data=np.arange(10) * 0.05)
        with h5py.File(p, "r") as f:
            r = lw.writer_gap_report(f)
        assert r["verdict"] == "absent" and not r["present"]


class TestLintCheck:
    def test_two_references_warn_names_both_writers_and_the_hold_fraction(self, tmp_path):
        p = _write(tmp_path / "two.h5", gap=0.15, at_car=-0.08)
        with h5py.File(p, "r") as f:
            fnd = il.check_lmpc_writer_references(f)
        assert fnd["severity"] == "WARN" and fnd["id"] == "lmpc_writer_reference_gap"
        assert "lookahead_gt" in fnd["detail"] and "inter-frame at-car" in fnd["detail"] and "hold" in fnd["detail"]
        assert "mpc_actuator_gain_ratio" in fnd["detail"]   # the knob the WARN forbids
        assert fnd["value"]["arc_gap_mean_m"] == pytest.approx(0.15, abs=1e-3)

    def test_one_reference_passes(self, tmp_path):
        p = _write(tmp_path / "one.h5", gap=0.0, at_car=0.0, source="at_car_gt",
                   snapshot=_snapshot(mode="at_car_gt_legacy", la_cost=True, source="gt_lookahead"))
        with h5py.File(p, "r") as f:
            fnd = il.check_lmpc_writer_references(f)
        assert fnd["severity"] == "PASS" and "one reference" in fnd["detail"]

    def test_camera_only_run_skips(self, tmp_path):
        p = _write(tmp_path / "cam_only.h5", fired_every=0)
        with h5py.File(p, "r") as f:
            fnd = il.check_lmpc_writer_references(f)
        assert fnd["severity"] == "SKIP" and "never fired" in fnd["detail"]

    def test_check_is_registered_before_the_arm_key_check(self):
        names = [c.__name__ for c in il.CHECKS]
        assert names.index("check_lmpc_writer_references") < names.index("check_snapshot_arm_keys")
        for key in ("trajectory.mpc.mpc_e_lat_reference_mode", "trajectory.mpc.mpc_lookahead_cost_enabled",
                    "trajectory.mpc.mpc_lookahead_cost_distance_source", "control.interframe_extrapolation.enabled"):
            assert key in il.ARM_KEYS


# ── real tier: the recordings that designed the fix ─────────────────────────────────────────────────────────────
@pytest.mark.skipif(not (REC_ASLEEP.exists() and REC_AWAKE_1.exists() and REC_AWAKE_2.exists()), reason="2026-11-09 hill recordings not on disk")
class TestHillRecordings:
    @pytest.fixture(scope="class")
    def reports(self):
        out = {}
        for name, p in (("asleep", REC_ASLEEP), ("awake_1", REC_AWAKE_1), ("awake_2", REC_AWAKE_2)):
            with h5py.File(p, "r") as f:
                out[name] = lw.writer_gap_report(f)
        return out

    def test_camera_e_lat_is_at_car_plus_heading_preview_minus_the_geometry(self, reports):
        for r in reports.values():
            assert r["camera_source_main"] == "lookahead_gt"
            assert r["identity_residual_std"] < 0.03   # e_car + Ld·sin ψ − ½Ld²κ_mpc reproduces mpc_e_lat on every LMPC frame

    def test_the_two_writers_differ_by_the_r100_geometry_in_every_regime(self, reports):
        for r in reports.values():
            assert r["verdict"] == "two_references"
            assert len(r["stretches"]) == 2
            for s in r["stretches"]:
                assert 0.13 < s["gap_mean"] < 0.17          # ½Ld²κ − Ld·sin ψ with Ld 6.0, κ 0.010, ψ ≈ −0.2°
                assert abs(s["gap_mean"] - s["geometry_gap_pred"]) < 0.02

    def test_asleep_offset_is_about_half_the_gap_and_the_count_model_is_close(self, reports):
        for s in reports["asleep"]["stretches"]:
            assert -0.10 < s["at_car_mean"] < -0.06
            assert 0.4 < s["implied_w_cam"] < 0.7
            assert abs(s["predicted_offset_model"] - s["at_car_mean"]) < 0.04   # the count model is an ESTIMATE (it ignores phase)

    def test_awake_runs_sit_closer_to_the_at_car_zero_than_asleep(self, reports):
        asleep = np.mean([abs(s["at_car_mean"]) for s in reports["asleep"]["stretches"]])
        for name in ("awake_1", "awake_2"):
            awake = np.mean([abs(s["at_car_mean"]) for s in reports[name]["stretches"]])
            assert awake < asleep
        # awake_2: the inter-frame writer holds — the camera command's implied share is ≈ 0
        assert all(s["implied_w_cam"] < 0.1 for s in reports["awake_2"]["stretches"])

    def test_lint_warns_on_the_asleep_recording_and_names_the_gap(self):
        with h5py.File(REC_ASLEEP, "r") as f:
            fnd = il.check_lmpc_writer_references(f)
        assert fnd["severity"] == "WARN" and "+0.14" in fnd["detail"]


@pytest.mark.skipif(not REC_H2_AWAKE.exists(), reason="2026-11-07 H2 recording not on disk")
def test_straight_line_run_has_no_arc_gap_and_skips():
    with h5py.File(REC_H2_AWAKE, "r") as f:
        r = lw.writer_gap_report(f)
        fnd = il.check_lmpc_writer_references(f)
    assert r["verdict"] == "no_arc_frames" and r["identity_residual_std"] < 0.01
    assert fnd["severity"] == "SKIP" and "straight" in fnd["detail"]
