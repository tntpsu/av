"""The clock a Unity pose belongs on (T-LC-OVERHEAD-RULER-POSE-CLOCK, 2026-12-01).

A recorded pose is the rigidbody at the last 20 ms physics step; its stamp is the render frame's. A lane-change lateral acceleration formed from the pose
against the stamp differentiates the beat between the two. The ORACLE here needs no controller: a car placed EXACTLY on the commanded path must read the
path's own number. On the stamp it read +0.21 m/s² over it on the window that missed the 2026-11-30 corridor gate (C1, display awake, the return).

The fixture is that window's recorded arrays (122 frames). No Unity, no recording from the pool.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from tools import pose_clock as pc  # noqa: E402
from tools import scoring_registry as reg  # noqa: E402
from tools import lane_change_analysis as lca  # noqa: E402
from tools.lane_compliance import lateral_rates  # noqa: E402

FIXTURE = REPO_ROOT / "tests" / "fixtures" / "pose_clock_c1_return_window.json"
STEP = pc.PHYSICS_STEP_S


@pytest.fixture(scope="module")
def window():
    d = json.loads(FIXTURE.read_text())
    t = np.asarray(d["unity_time_s"], dtype=float)
    return {"t": t, "car": np.asarray(d["road_frame_lateral_offset_m"], dtype=float), "err": np.asarray(d["lane_reference_cross_track_m"], dtype=float),
            "pos": np.column_stack([d["position_x_m"], np.zeros(len(t)), d["position_z_m"]]), "v": np.asarray(d["speed_mps"], dtype=float)}


def _p95(t, x) -> float:
    return float(lateral_rates(t, x)["accel_p95"])


def _on_clock(k, t, x):
    """A pose series on the step index k: (time, value), one sample per physics step — what `pose_window` hands the ruler."""
    return pc.pose_window({"clock": "physics_step", "t": STEP * np.asarray(k, dtype=float)}, t, x, 0, len(t) - 1)


def _min_jerk(tau, t0: float, T: float, w: float) -> np.ndarray:
    u = np.clip((np.asarray(tau, dtype=float) - t0) / T, 0.0, 1.0)
    return w * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)


def _unity_frames(stamps, *, v: float = 10.0, ahead=None):
    """Frames as a Unity player writes them: float32 stamps, the pose at the last physics step (`ahead` = frames whose step had already run although the
    stamp reads just below its edge). Returns (t, k_true, position, speed)."""
    t = np.asarray(np.asarray(stamps, dtype=np.float32), dtype=float)
    k = np.floor(t / STEP + 1e-9).astype(np.int64) + (np.asarray(ahead, dtype=np.int64) if ahead is not None else 0)
    pos = np.column_stack([np.zeros(len(t)), np.zeros(len(t)), v * STEP * k])
    return t, k, pos, np.full(len(t), v)


def _asleep_stamps(n: int, t0: float = 0.013) -> np.ndarray:
    return t0 + np.concatenate([[0.0], np.cumsum(np.tile([0.036, 0.070], n // 2 + 1)[:n - 1])])


class TestTheMissedWindow:
    """The recorded C1 return that read 1.045 m/s² against a 0.982 bar."""

    def test_the_pose_moves_in_whole_physics_steps_on_the_stamps_grid(self, window):
        ev = pc.step_evidence(window["t"], window["pos"], window["v"])
        assert ev["on_physics_grid"] and ev["agreement"] == 1.0 and ev["whole_step_residual_p95"] < 0.01, ev
        assert 5.0 < ev["pose_age_ms_median"] < 15.0 and ev["pose_age_ms_p95"] > 15.0          # the pose is 0–20 ms older than its stamp, differently each frame

    def test_recorded_car_reads_1_045_on_the_stamp_and_0_833_on_its_own_clock(self, window):
        k = pc.pose_steps(window["t"], window["pos"], window["v"])["k"]
        assert _p95(window["t"], window["car"]) == pytest.approx(1.045, abs=0.002)
        assert _p95(*_on_clock(k, window["t"], window["car"])) == pytest.approx(0.833, abs=0.002)

    def test_a_car_exactly_on_the_path_reads_the_paths_own_number(self, window):
        """THE ORACLE. The commanded path (offset − error) is the planner's value at the frame's stamp; a car on it, seen as Unity shows a pose (the state at
        the last physics step), reads the path's p95 on the physics clock and 0.21 over it on the stamp."""
        t = window["t"]; path = window["car"] - window["err"]
        k = pc.pose_steps(t, window["pos"], window["v"])["k"]
        ideal = np.interp(STEP * k, t, path)
        truth = _p95(t, path)
        assert truth == pytest.approx(0.662, abs=0.002)
        assert _p95(*_on_clock(k, t, ideal)) == pytest.approx(truth, abs=0.01)
        assert _p95(t, ideal) - truth > 0.15

    def test_tracking_overhead_reads_it_through_the_production_function(self, window, tmp_path, monkeypatch):
        n = len(window["t"]); p = tmp_path / "window.h5"
        with h5py.File(p, "w") as f:
            f[pc.F_TIME] = window["t"]; f[pc.F_POSITION] = window["pos"]; f[pc.F_SPEED] = window["v"].astype(np.float32)
            f[lca.F_RFO] = window["car"]; f[lca.F_REF_CT] = window["err"]; f["control/steering"] = np.zeros(n); f[lca.F_TARGET] = np.zeros(n, dtype=np.int32)
            f[lca.F_STATE] = np.asarray(["changing"] * n, dtype="S16"); f[lca.F_DUR] = np.full(n, 5.5); f[lca.F_LEN] = np.full(n, 60.0)
        with h5py.File(p, "r") as f:
            new = lca.tracking_overhead(f)
            monkeypatch.setattr(reg, "POSE_RATE_TIME_BASE", "render_stamp")
            old = lca.tracking_overhead(f)
        assert new["car_rate_clock"] == "physics_step" and old["car_rate_clock"] == "render_stamp"
        (a,), (b,) = old["changes"], new["changes"]
        assert a["car_p95"] == pytest.approx(1.045, abs=0.002) and b["car_p95"] == pytest.approx(0.833, abs=0.002)
        assert a["path_p95"] == b["path_p95"] == pytest.approx(0.662, abs=0.002)                 # the path stays on the stamp: the planner computed it there
        assert b["rho_measured"] < a["rho_measured"] - 0.25


class TestWhichClock:
    def _file(self, tmp_path, t, pos, v, name="r.h5", position=True):
        p = tmp_path / name
        with h5py.File(p, "w") as f:
            f[pc.F_TIME] = t; f[pc.F_SPEED] = np.asarray(v, dtype=np.float32)
            if position:
                f[pc.F_POSITION] = pos
        return p

    def test_a_unity_recording_is_re_timed(self, tmp_path):
        t, k, pos, v = _unity_frames(_asleep_stamps(1500))
        with h5py.File(self._file(tmp_path, t, pos, v), "r") as f:
            c = pc.pose_clock(f)
        assert c["clock"] == "physics_step" and np.array_equal(c["t"], STEP * k) and "physics_step" in pc.label(c)

    def test_the_kill_switch_is_the_legacy_ruler_bit_for_bit(self, tmp_path, monkeypatch):
        t, k, pos, v = _unity_frames(_asleep_stamps(1500))
        x = _min_jerk(STEP * k, 20.0, 6.0, 3.6)
        monkeypatch.setattr(reg, "POSE_RATE_TIME_BASE", "render_stamp")
        with h5py.File(self._file(tmp_path, t, pos, v), "r") as f:
            c = pc.pose_clock(f)
        assert c["clock"] == "render_stamp" and c["t"] is None and c["reason"] == "scoring_registry.POSE_RATE_TIME_BASE"
        tw, xw = pc.pose_window(c, t, x, 400, 700)
        assert np.array_equal(tw, t[400:701]) and np.array_equal(xw, x[400:701])
        assert lateral_rates(tw, xw) == lateral_rates(t[400:701], x[400:701])

    def test_a_pose_that_follows_its_stamp_keeps_the_stamp(self, tmp_path):
        """A harness or a synthetic trace: position = v·t. Nothing to re-time, and re-timing it would ADD the beat."""
        t = _asleep_stamps(1500); pos = np.column_stack([np.zeros(len(t)), np.zeros(len(t)), 10.0 * t])
        with h5py.File(self._file(tmp_path, t, pos, np.full(len(t), 10.0)), "r") as f:
            c = pc.pose_clock(f)
        assert c["clock"] == "render_stamp" and c["evidence"]["whole_step_residual_p95"] > 0.15 and "whole physics steps" in c["reason"]

    def test_a_pose_on_another_grid_keeps_the_stamp(self, tmp_path):
        """Whole steps, but not the ones floor(stamp) names (a grid half a step off): the evidence must not pass on quantisation alone."""
        t, k, pos, v = _unity_frames(_asleep_stamps(1500))
        k_off = np.floor((t + 0.5 * STEP) / STEP).astype(np.int64)
        pos = np.column_stack([np.zeros(len(t)), np.zeros(len(t)), 10.0 * STEP * k_off])
        with h5py.File(self._file(tmp_path, t, pos, v), "r") as f:
            c = pc.pose_clock(f)
        assert c["clock"] == "render_stamp" and c["evidence"]["whole_step_residual_p95"] < 0.01 and c["evidence"]["agreement"] < 0.9, c["evidence"]

    def test_without_a_position_or_without_motion_it_keeps_the_stamp(self, tmp_path):
        t, k, pos, v = _unity_frames(_asleep_stamps(400))
        with h5py.File(self._file(tmp_path, t, pos, v, "nopos.h5", position=False), "r") as f:
            assert pc.pose_clock(f)["clock"] == "render_stamp" and "vehicle/position" in pc.pose_clock(f)["reason"]
        with h5py.File(self._file(tmp_path, t, pos * 0.0, v * 0.0, "parked.h5"), "r") as f:
            assert pc.pose_clock(f)["clock"] == "render_stamp" and "too few moving frames" in pc.pose_clock(f)["reason"]

    def test_two_frames_inside_one_physics_step_are_one_sample(self):
        t = np.array([1.001, 1.012, 1.031, 1.055]); x = np.array([0.1, 0.1, 0.2, 0.3])
        tw, xw = pc.pose_window({"clock": "physics_step", "t": STEP * np.floor(t / STEP)}, t, x, 0, 3)
        assert np.allclose(tw, [1.00, 1.02, 1.04]) and np.array_equal(xw, [0.1, 0.2, 0.3])


class TestStampOnAStepEdge:
    """Within a fraction of a millisecond below a step edge the float32 stamp cannot say whether the step had run, and on the pool every such frame carried
    the pose one step AHEAD of floor(stamp) (5,720 frames; band 0.02 ms at 60 s → 0.14 ms at 383 s). The pool's lane changes all happen before 80 s, where
    floor(stamp) alone is right to 0.002 m/s². This is the case the pool does not hold: a lane change 300 s into a run on an irregular vsync cadence
    (33 / 50 / 67 ms = 2 / 3 / 4 ticks of 1/60 s) whose stamp reads 0.06 ms behind the clock physics ran on. SYNTHETIC — no recording shows it."""

    T0 = 300.0
    LAG_S = 6e-5
    TICKS = (3, 3, 3, 2, 3, 4)

    def _run(self, n: int = 600):
        ticks = int(self.T0 * 60) + np.concatenate([[0], np.cumsum(np.tile(self.TICKS, n // len(self.TICKS) + 1)[:n - 1])])
        exact = ticks / 60.0                                      # the clock physics ran on
        k = np.floor(exact / STEP + 1e-9).astype(np.int64)
        t = np.asarray(np.asarray(exact - self.LAG_S, dtype=np.float32), dtype=float)
        pos = np.column_stack([np.zeros(n), np.zeros(n), 10.0 * STEP * k])
        return t, k, pos, np.full(n, 10.0)

    def test_edge_frames_are_placed_by_the_distance_moved(self):
        t, k, pos, v = self._run()
        floor_only = np.floor(t / STEP + 1e-9).astype(np.int64)
        ahead = int((floor_only != k).sum())
        r = pc.pose_steps(t, pos, v)
        assert ahead > 150 and np.array_equal(floor_only[floor_only != k] + 1, k[floor_only != k])     # a third of the frames, each one step ahead
        assert np.array_equal(r["k"], k)
        assert r["on_physics_grid"] and r["agreement"] == 1.0 and r["agreement_clear_of_edges"] == 1.0 and r["edge_frames_moved_a_step"] == ahead, r
        assert 0.03 < r["edge_band_ms_max"] < 0.10 and r["edge_frames_left_on_the_stamp_moving"] == 0

    def test_the_oracle_holds_on_an_edge_riding_lane_change_and_floor_alone_fails_it(self):
        t, k, pos, v = self._run()
        t0, T = float(t[0]) + 8.0, 5.5
        path = _min_jerk(t, t0, T, 3.6)                           # the commanded path, on the stamp
        car = _min_jerk(STEP * k, t0, T, 3.6)                     # a car exactly on it, as Unity shows the pose
        a, b = int(np.searchsorted(t, t0 - 0.3)), int(np.searchsorted(t, t0 + T + 0.3))
        truth = _p95(t[a:b + 1], path[a:b + 1])
        placed = pc.pose_steps(t, pos, v)["k"]
        floor_only = np.floor(t / STEP + 1e-9).astype(np.int64)
        assert _p95(*_on_clock(placed[a:b + 1], t[a:b + 1], car[a:b + 1])) == pytest.approx(truth, abs=0.01)
        assert _p95(*_on_clock(floor_only[a:b + 1], t[a:b + 1], car[a:b + 1])) - truth > 0.05

    def test_a_regular_50_ms_loop_hides_the_beat_from_this_ruler(self):
        """Every second frame of a regular 50 ms loop sits on a step edge and the ruler's 10 Hz grid lands on every second frame: stamp, floor and placed
        all read the same. Pinned so a clean reading on a regular loop is not taken as evidence that the clock does not matter."""
        n = 600; ticks = int(self.T0 * 60) + 3 * np.arange(n); exact = ticks / 60.0
        k = np.floor(exact / STEP + 1e-9).astype(np.int64); t = np.asarray(np.asarray(exact - self.LAG_S, dtype=np.float32), dtype=float)
        t0, T = float(t[0]) + 8.0, 5.5
        car = _min_jerk(STEP * k, t0, T, 3.6); truth = _p95(t, _min_jerk(t, t0, T, 3.6))
        assert _p95(t, car) == pytest.approx(truth, abs=0.005)
        assert _p95(*_on_clock(np.floor(t / STEP + 1e-9).astype(np.int64), t, car)) == pytest.approx(truth, abs=0.005)

    def test_a_stopped_car_on_an_edge_keeps_the_stamps_step(self):
        """No distance, nothing to count: the pose is not changing, so either step is the same pose."""
        t, k, pos, v = self._run()
        pos = pos.copy(); v = v.copy(); pos[400:] = pos[400]; v[400:] = 0.0
        r = pc.pose_steps(t, pos, v)
        assert np.array_equal(r["k"][450:], np.floor(t[450:] / STEP + 1e-9).astype(np.int64)) and r["on_physics_grid"]


class TestSwitch:
    def test_registry_default_and_kill_switch_name(self):
        assert reg.POSE_RATE_TIME_BASE == "physics_step"

    def test_the_scorer_reports_the_clock_it_used(self, tmp_path):
        """LaneCompliance on a synthetic trace with no `vehicle/position` (every existing synthetic test): the stamp, and it says so."""
        from tests.test_lane_compliance import _write, _cosine_ramp, LANE_W
        from tools.lane_compliance import compute_lane_compliance
        n = 1400; target = np.ones(n, dtype=int); target[600:] = 0
        s = compute_lane_compliance(_write(tmp_path / "c.h5", n=n, ct=_cosine_ramp(n, 600, 4.0, LANE_W), target=target))
        assert s["lateral_rate_clock"] == "render_stamp" and "vehicle/position" in s["lateral_rate_clock_reason"]
