"""control/solve_deadline.py (2026-11-21): a harness steps simulated time, so its result must not depend on the CPU. The nightly runs at
launchd Background priority on efficiency cores; there the dynamic-plant κ-step test's harness solves crossed the LMPC's 8 ms budget, the
controller held its last command, and the peak error ratio read 0.786 (bar 0.75) instead of 0.729 — five nights reported as a REAL_BREAK.
A fake clock that makes every solve "take" 50 ms reproduces it on any machine."""
from __future__ import annotations

import itertools
import types

import numpy as np
import pytest

import control.mpc_controller as MPC
import tests.test_lateral_sign_contract as SC
from control import solve_deadline


def _slow_clock(monkeypatch, step_s: float = 0.025):
    ticks = itertools.count()
    fake = types.SimpleNamespace(perf_counter=lambda: next(ticks) * step_s)
    monkeypatch.setattr(MPC, "time", fake)                           # every solve: two reads, 50 ms apart


def _kappa_step_run() -> np.ndarray:
    cfg = SC._production_cfg(); cfg["trajectory"]["mpc"]["mpc_heading_error_source"] = "course_yaw_lead"
    return SC.run_closed_loop(0.010, 9.9, n_frames=160, cfg=cfg, plant="dynamic")["d"]


@pytest.fixture(scope="module")
def module_scoped_reading():
    return solve_deadline.missed(1e9, 8.0)


@pytest.fixture(scope="class")
def class_scoped_reading():
    return solve_deadline.missed(1e9, 8.0)


class TestTheSuiteIgnoresTheWallClock:
    def test_the_deadline_is_replaced(self):
        assert solve_deadline.missed(1e9, 8.0) is False

    def test_a_module_or_class_scoped_harness_fixture_runs_under_the_replacement_too(self, module_scoped_reading, class_scoped_reading):
        """pytest builds a higher-scoped fixture BEFORE any function-scoped one, so a replacement made per test never covered the closed-loop
        runs that module- and class-scoped fixtures hold (21 of them). 2026-11-26 nightly: the module-scoped L2 lane-change run read 0.315 m of
        tracking error in one xdist worker against 0.016 m alone; eight consecutive over-budget solves during the change give 0.29–0.44 m."""
        assert module_scoped_reading is False and class_scoped_reading is False

    def test_a_slow_cpu_drives_the_same_path(self, monkeypatch):
        fast = _kappa_step_run()
        _slow_clock(monkeypatch)
        assert np.array_equal(_kappa_step_run(), fast)


@pytest.mark.wall_clock_deadline
class TestTheRealDeadline:
    def test_semantics(self):
        assert solve_deadline.missed(8.01, 8.0) and not solve_deadline.missed(8.0, 8.0) and not solve_deadline.missed(0.4, 8.0)

    def test_the_mechanism_a_slow_cpu_changes_the_simulated_path(self, monkeypatch):
        """Kept on record: with the real deadline, solves that 'take' 50 ms are discarded and the car drives a different path."""
        fast = _kappa_step_run()
        _slow_clock(monkeypatch)
        slow = _kappa_step_run()
        assert not np.array_equal(slow, fast) and np.abs(slow - fast).max() > 0.005
