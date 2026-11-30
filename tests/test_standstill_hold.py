"""T-G2-ROLLBACK-UNSIGNED-SPEED (2026-11-20): a standstill hold. Unity holds a stopped car with wheel brake torque only while brakeInput > 0 at
|v| ≤ brakeHoldSpeed (0.3 m/s); `vehicle/speed` is |velocity|. The longitudinal loop's standstill output hunts throttle ↔ brake around zero, so on
G2's 5 % grade a frame with both at 0 let the car roll back 9.7–10.0 m (3 of 50 Unity runs) — more often once the grade feed-forward's 1.8 gain no
longer pushed the stopped car forward (T-LONG-GRADE-HUNT round 2). The harness plant's `unity_brake_hold` models Unity's real hold and reproduces it
(up to 10.1 m); the hold removes it."""
from __future__ import annotations

import logging
import math

import h5py
import numpy as np
import pytest

import tests.acc_closedloop_harness as H
from av_stack.config import load_config
from av_stack.orchestrator import ROLLBACK_SPEED_MPS, signed_longitudinal_speed

logging.disable(logging.WARNING)
PATTERNS = {"awake": None, "asleep": H.FRAME_DT_PATTERN_ASLEEP}


def _rollback(res) -> float:
    t = np.array(res.trace["t"]); v = np.array(res.trace["speed"])
    s = np.concatenate([[0.0], np.cumsum(v[:-1] * np.diff(t))])
    return float((np.maximum.accumulate(s) - s).max())


def _g2(hold: bool, gain: float, pattern, seed: int):
    cfg = H.load_scenario_config("config/acc_hill_highway.yaml"); lon = cfg["control"]["longitudinal"]
    lon["grade_ff_gain"] = gain; lon["standstill_hold_enabled"] = hold
    return H.run_g2_from_rest(cfg=cfg, plant=H.PointMassPlant(unity_brake_hold=True), n_frames=int(95.0 / H.FRAME_DT_MEASURED_S),
                              dt_pattern=pattern, speed_noise_sigma_mps=0.025, rng_seed=seed)


class TestSignedSpeed:
    def test_the_sign_follows_the_cars_own_axis(self):
        ident = {"x": 0, "y": 0, "z": 0, "w": 1}
        assert signed_longitudinal_speed({"velocity": {"x": 0, "y": 0, "z": 2.0}, "rotation": ident}) == pytest.approx(2.0)
        assert signed_longitudinal_speed({"velocity": {"x": 0, "y": 0, "z": -1.5}, "rotation": ident}) == pytest.approx(-1.5)
        h = math.radians(90); q = {"x": 0, "y": math.sin(h / 2), "z": 0, "w": math.cos(h / 2)}
        assert signed_longitudinal_speed({"velocity": {"x": 3.0, "y": 0, "z": 0}, "rotation": q}) == pytest.approx(3.0)
        p = math.radians(-2.86); qp = {"x": math.sin(p / 2), "y": 0, "z": 0, "w": math.cos(p / 2)}                 # nose up on a 5 % grade
        assert signed_longitudinal_speed({"velocity": {"x": 0, "y": -0.0499, "z": -0.9988}, "rotation": qp}) == pytest.approx(-1.0, abs=1e-3)

    def test_missing_fields_give_none(self):
        assert signed_longitudinal_speed({}) is None and signed_longitudinal_speed({"velocity": {"x": 1}}) is None
        assert ROLLBACK_SPEED_MPS == 0.05


class TestHarnessReproducer:
    def test_without_the_hold_the_physical_gain_rolls_back_asleep(self):
        """The mechanism, kept on record: Unity's real hold + the throttle-hunting standstill + gain 1.0 → a 10 m roll on some seeds. Since the
        plant's delay buffer stopped dropping commands (T-HARNESS-LAG-BUFFER-RESIZE) that is 6 seeds in 24 with the standstill launch admission
        and 1 in 24 on the legacy launch — Unity: 3 runs in 50."""
        assert max(_rollback(_g2(False, 1.0, PATTERNS["asleep"], seed)) for seed in range(6)) > 5.0

    @pytest.mark.parametrize("regime", ["awake", "asleep"])
    @pytest.mark.parametrize("gain", [1.8, 1.0])
    def test_the_hold_keeps_the_car_where_it_stopped(self, gain, regime):
        on = [_g2(True, gain, PATTERNS[regime], seed) for seed in range(6)]
        off = [_g2(False, gain, PATTERNS[regime], seed) for seed in range(6)]
        assert max(_rollback(r) for r in on) <= 0.5
        assert not any(r.collided for r in on)
        assert min(r.ttc_min() for r in on) >= min(r.ttc_min() for r in off) - 0.05


class TestStopAndGo:
    @pytest.mark.parametrize("regime", ["awake", "asleep"])
    def test_h5_launches_no_later_and_keeps_its_ttc(self, regime):
        def run(hold):
            cfg = H.load_scenario_config("config/acc_highway.yaml"); cfg["control"]["longitudinal"]["standstill_hold_enabled"] = hold
            res = H.run_h5_stop_go(cfg=cfg, plant=H.PointMassPlant(unity_brake_hold=True), dt_pattern=PATTERNS[regime], speed_noise_sigma_mps=0.025)
            t = np.array(res.trace["t"]); v = np.array(res.trace["speed"]); stopped = np.flatnonzero(v < 0.05)
            after = np.flatnonzero((t > t[stopped[-1]]) & (v > 1.0))
            return res, float(t[after[0]] - t[stopped[-1]])
        (r0, l0), (r1, l1) = run(False), run(True)
        assert not r1.collided and r1.ttc_min() >= r0.ttc_min() - 0.05 and l1 <= l0 + 0.2


class TestConfiguration:
    def test_on_in_the_base_and_in_the_round3_arms(self):
        import yaml
        lon = load_config(None)["control"]["longitudinal"]
        assert lon["standstill_hold_enabled"] is True and lon["standstill_hold_speed_mps"] == 0.3 and lon["standstill_hold_brake"] == 0.2   # promoted 11-20
        for p in ("config/exp_ab_grade_physical_hold.yaml", "config/exp_ab_grade_physical_hold_acc_hill_highway.yaml",
                  "config/exp_ab_grade_physical_hold_acc_highway.yaml"):
            ov = yaml.safe_load(open(p))["control"]["longitudinal"]
            assert ov["standstill_hold_enabled"] is True and ov["grade_ff_gain"] == 1.0 and ov["grade_reference_offset_enabled"] is False, p

    def test_the_scenario_arms_restate_their_overlays_verbatim(self):
        import yaml
        for base, arm in (("config/acc_hill_highway.yaml", "config/exp_ab_grade_physical_hold_acc_hill_highway.yaml"),
                          ("config/acc_highway.yaml", "config/exp_ab_grade_physical_hold_acc_highway.yaml")):
            a = yaml.safe_load(open(base)); b = yaml.safe_load(open(arm))
            for k in ("grade_reference_offset_enabled", "grade_ff_gain", "standstill_hold_enabled"):
                del b["control"]["longitudinal"][k]
            assert a == b, arm


class TestRollbackLint:
    def _file(self, tmp_path, z):
        p = tmp_path / "r.h5"; n = len(z)
        with h5py.File(p, "w") as f:
            f["vehicle/position"] = np.column_stack([np.zeros(n), np.zeros(n), np.asarray(z, dtype=float)])
            f["vehicle/rotation"] = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
            f["vehicle/unity_time"] = np.arange(n) * 0.05
        return p

    def _check(self, path):
        from tools.debug_visualizer.backend.invariant_lint import check_standstill_rollback
        with h5py.File(path, "r") as f:
            return check_standstill_rollback(f)

    def test_a_roll_back_fails_and_a_settle_passes(self, tmp_path):
        z_roll = np.concatenate([np.linspace(0, 100, 200), np.linspace(100, 90, 100), np.linspace(90, 120, 100)])
        assert self._check(self._file(tmp_path, z_roll))["severity"] == "FAIL"
        z_settle = np.concatenate([np.linspace(0, 100, 200), np.full(100, 99.8)])
        assert self._check(self._file(tmp_path, z_settle))["severity"] == "PASS"
