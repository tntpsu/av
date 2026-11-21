"""T-LONG-GRADE-HUNT (2026-11-20): gravity is counted ONCE — the longitudinal controller's throttle feed-forward — never also in the speed planner's
acceleration reference. With both, I-79's 3.5 % climb alternated throttle and brake at ~0.9 Hz (Unity `20261120_140250`: throttle on 38 %, brake on
28 % of climb frames, v 12.15–12.74 m/s). The harness below is the production LongitudinalController (base config, as the corridor ran) on the
2026-11-08 identified point-mass plant; it reproduces Unity's split (39 % / 30 %, 0.78 Hz awake). No Unity."""
from __future__ import annotations

import copy
import math

import h5py
import numpy as np
import pytest

import tests.acc_closedloop_harness as H
from av_stack.config import load_config
from av_stack.orchestrator import planner_grade_offset_mps2

GAIN = float(load_config(None)["control"]["longitudinal"]["grade_ff_gain"])


def _hold(grade: float, legacy_double: bool, pattern=None, v_ref: float = 12.0, T: float = 60.0, seed: int = 0, gain: float | None = None):
    """What the orchestrator sends the controller on a free road at the planner's cruise (planned accel 0): the reference carries the planner's
    grade offset only in the legacy arm; grade_rad always reaches the controller. `gain` pins grade_ff_gain (the legacy arm ran at 1.8)."""
    cfg = copy.deepcopy(load_config(None))
    if gain is not None:
        cfg["control"]["longitudinal"]["grade_ff_gain"] = gain
    lon = H.build_longitudinal_controller(cfg); lon.max_speed = 17.0
    plant = H.PointMassPlant(drag_per_mps=0.10 / v_ref)
    ref_a = 0.0 + planner_grade_offset_mps2(grade, float(cfg["control"]["longitudinal"]["grade_ff_gain"]), legacy_double)
    rng = np.random.default_rng(seed); v = v_ref; t = 0.0; k = 0; rows = []
    while t < T:
        dt = pattern[k % len(pattern)] if pattern else H.FRAME_DT_AWAKE_S
        th, br = lon.compute_control(current_speed=max(0.0, v + rng.normal(0.0, 0.02)), reference_velocity=v_ref, dt=dt, reference_accel=ref_a,
                                     current_curvature=0.0, grade_rad=grade, acc_state_code="ACC_INACTIVE")
        rows.append((t, v, th, br)); v = plant.step(v, th, br, grade, dt); t += dt; k += 1
    a = np.array(rows)
    return a[a[:, 0] > 10.0]


PATTERNS = {"awake": None, "asleep": H.FRAME_DT_PATTERN_ASLEEP}


class TestThePlannerOffset:
    def test_the_base_counts_gravity_once_at_the_physical_gain(self):
        """PROMOTED 2026-11-20 (round 3, with the standstill hold): the planner's reference is kinematic and the feed-forward gain is g·sin θ × 1.0."""
        lon = load_config(None)["control"]["longitudinal"]
        assert lon["grade_reference_offset_enabled"] is False and lon["grade_ff_gain"] == 1.0
        assert planner_grade_offset_mps2(0.035, GAIN, False) == 0.0
        assert planner_grade_offset_mps2(0.0, GAIN, True) == 0.0 and planner_grade_offset_mps2(0.0009, GAIN, True) == 0.0

    def test_the_legacy_arm_is_the_old_term_exactly(self):
        assert planner_grade_offset_mps2(0.035, GAIN, True) == 9.81 * math.sin(0.035) * GAIN
        assert planner_grade_offset_mps2(-0.05, GAIN, True) == 9.81 * math.sin(-0.05) * GAIN

    def test_the_two_arms(self):
        import yaml
        assert yaml.safe_load(open("config/exp_ab_grade_reference_offset_legacy.yaml")) == {"control": {"longitudinal": {"grade_reference_offset_enabled": True}}}
        assert yaml.safe_load(open("config/exp_ab_grade_legacy.yaml"))["control"]["longitudinal"] == {
            "grade_reference_offset_enabled": True, "grade_ff_gain": 1.8, "standstill_hold_enabled": False}
        assert yaml.safe_load(open("config/exp_ab_grade_reference_offset_single.yaml")) == {"control": {"longitudinal": {"grade_reference_offset_enabled": False}}}


class TestGradeHoldMechanism:
    @pytest.mark.parametrize("regime", ["awake", "asleep"])
    def test_the_legacy_double_count_hunts_on_a_climb(self, regime):
        """The diagnosis, kept on record: both terms → throttle ↔ brake alternation, the car riding over target."""
        a = _hold(0.035, True, PATTERNS[regime], gain=1.8)               # the legacy configuration: both terms at 1.8
        assert np.mean(a[:, 3] > 0.01) > 0.05 and np.median(a[:, 1]) > 12.15 and a[:, 1].max() - a[:, 1].min() > 0.3

    @pytest.mark.parametrize("regime", ["awake", "asleep"])
    @pytest.mark.parametrize("grade", [0.02, 0.035, 0.05])
    def test_one_term_climbs_on_throttle_alone(self, grade, regime):
        a = _hold(grade, False, PATTERNS[regime])
        assert np.mean(a[:, 3] > 0.01) <= 0.01                  # 0 – 0.1 % (one frame at 2 % asleep); the double count is 5 – 30 %
        assert abs(np.median(a[:, 1]) - 12.0) < 0.15 and a[:, 1].max() - a[:, 1].min() < 0.45

    @pytest.mark.parametrize("regime", ["awake", "asleep"])
    @pytest.mark.parametrize("grade", [-0.035, -0.05])
    def test_one_term_descends_on_the_brake_alone(self, grade, regime):
        a = _hold(grade, False, PATTERNS[regime])
        assert np.mean(a[:, 2] > 0.01) <= 0.02
        assert abs(np.median(a[:, 1]) - 12.0) < 0.15

    @pytest.mark.parametrize("regime", ["awake", "asleep"])
    def test_flat_ground_is_identical_in_both_arms(self, regime):
        assert np.array_equal(_hold(0.0, True, PATTERNS[regime], T=30.0, gain=1.8), _hold(0.0, False, PATTERNS[regime], T=30.0, gain=1.8))


def _lint_file(tmp_path, grade, throttle, brake, n=600, acc=0.0, target=None):
    p = tmp_path / "rec.h5"
    with h5py.File(p, "w") as f:
        if target is not None:
            f["control/target_speed_final"] = np.asarray(target, dtype=float) * np.ones(n)
        f["vehicle/unity_time"] = np.arange(n) * 0.05
        f["vehicle/speed"] = np.full(n, 12.0)
        f["vehicle/road_grade"] = np.asarray(grade, dtype=float) * np.ones(n)
        f["control/throttle"] = np.asarray(throttle, dtype=float) * np.ones(n)
        f["control/brake"] = np.asarray(brake, dtype=float) * np.ones(n)
        f["vehicle/acc_active"] = np.full(n, acc)
    return p


class TestGradeSpeedHoldLint:
    def _check(self, path):
        from tools.debug_visualizer.backend.invariant_lint import check_grade_speed_hold
        with h5py.File(path, "r") as f:
            return check_grade_speed_hold(f)

    def test_brake_on_a_climb_warns(self, tmp_path):
        n = 600; br = np.where(np.arange(n) % 4 == 0, 0.05, 0.0); th = np.where(br > 0, 0.0, 0.1)
        assert self._check(_lint_file(tmp_path, 0.035, th, br))["severity"] == "WARN"

    def test_a_clean_climb_and_descent_pass(self, tmp_path):
        assert self._check(_lint_file(tmp_path, 0.035, 0.12, 0.0))["severity"] == "PASS"
        assert self._check(_lint_file(tmp_path, -0.035, 0.0, 0.06))["severity"] == "PASS"

    def test_throttle_while_the_target_ramps_up_a_descent_is_not_judged(self, tmp_path):
        """hill_highway: the profile ramps 10.85 → 12 m/s at up to 1.16 m/s² down a 5 % descent after an R100 arc — throttle there is correct."""
        n = 600; ramp = 10.0 + np.minimum(np.arange(n) * 0.05, 30.0) * 0.5          # +0.5 m/s² for 30 s, then held
        p = _lint_file(tmp_path, -0.05, np.where(np.arange(n) * 0.05 < 30.0, 0.08, 0.0), np.where(np.arange(n) * 0.05 >= 30.0, 0.1, 0.0), target=ramp)
        with h5py.File(p, "r+") as f:
            del f["vehicle/speed"]; f["vehicle/speed"] = ramp
        assert self._check(p)["severity"] in ("PASS", "SKIP")

    def test_flat_ground_and_acc_frames_skip(self, tmp_path):
        assert self._check(_lint_file(tmp_path, 0.0, 0.1, 0.05))["severity"] == "SKIP"
        assert self._check(_lint_file(tmp_path, 0.035, 0.0, 0.05, acc=1.0))["severity"] == "SKIP"
