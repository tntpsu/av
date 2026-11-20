"""T-CAP-ROLLING-START, Python side (2026-11-19): a scenario that spawns the ego at speed (track YAML `ego_initial_speed_mps`) starts the longitudinal
speed filter from its first measurement. From 0.0 the filter reads (1 − speed_smoothing)·v on frame 0 — 10.5 m/s at 15 — and the loop answers a 4.5 m/s
under-speed that does not exist. Harness first: the production controller alone, no Unity. The C# spawn (rigidbody velocity, parking brake, actor
release) is not built yet, so no scenario declares the key; standing starts are untouched (the flag defaults off and the snapshot key is absent)."""
from __future__ import annotations

import copy
import glob
import logging

import pytest
import yaml

from av_stack.config import load_config
from av_stack.orchestrator import AVStack, track_ego_initial_speed_mps
from control.pid_controller import VehicleController

logging.disable(logging.WARNING)


def _longitudinal(seed: bool):
    cfg = copy.deepcopy(load_config(None))
    lc = VehicleController(full_config=cfg).longitudinal_controller
    lc.speed_smoothing_alpha = float(cfg["control"]["longitudinal"]["speed_smoothing"])   # what the orchestrator passes (0.3)
    lc.max_speed = 17.0
    lc.seed_speed_filter_on_first_frame = seed
    return lc


def _hold(lc, v: float, n: int = 12):
    rows = []
    for _ in range(n):
        th, br = lc.compute_control(current_speed=v, reference_velocity=v, dt=0.05, reference_accel=0.0)
        rows.append((float(th), float(br), float(lc.last_speed)))
    return rows


class TestSpeedFilterSeed:
    def test_unseeded_filter_reads_a_rolling_start_as_under_speed(self):
        """The mechanism, kept on record: frame 0 smoothed = 0.7·15, a throttle pulse while the filter catches up."""
        rows = _hold(_longitudinal(seed=False), 15.0)
        assert rows[0][2] == pytest.approx(10.5)
        assert max(r[0] for r in rows[:5]) > 0.03

    def test_seeded_filter_starts_at_the_measurement_and_holds_like_a_warm_controller(self):
        warm = _longitudinal(seed=False)
        _hold(warm, 15.0, n=200)
        th_w, br_w, _ = _hold(warm, 15.0, n=1)[0]
        rows = _hold(_longitudinal(seed=True), 15.0)
        assert all(r[2] == pytest.approx(15.0) for r in rows)
        assert all(r[0] == pytest.approx(th_w, abs=1e-9) and r[1] == pytest.approx(br_w, abs=1e-9) for r in rows)

    def test_seed_fires_once_then_the_filter_runs(self):
        lc = _longitudinal(seed=True)
        _hold(lc, 15.0, n=1)
        assert lc.seed_speed_filter_on_first_frame is False
        lc.compute_control(current_speed=16.0, reference_velocity=16.0, dt=0.05, reference_accel=0.0)
        a = lc.speed_smoothing_alpha
        assert lc.last_speed == pytest.approx(a * 15.0 + (1 - a) * 16.0)

    def test_standing_start_is_untouched(self):
        assert VehicleController(full_config=copy.deepcopy(load_config(None))).longitudinal_controller.seed_speed_filter_on_first_frame is False
        assert _hold(_longitudinal(seed=False), 0.0) == _hold(_longitudinal(seed=True), 0.0)


class TestScenarioKey:
    def test_the_key_is_read_from_the_track_yaml(self, tmp_path):
        p = tmp_path / "t.yml"
        for text, want in (("ego_initial_speed_mps: 15.0\n", 15.0), ("name: x\n", 0.0), ("ego_initial_speed_mps: -3\n", 0.0),
                           ("ego_initial_speed_mps: .nan\n", 0.0), ("ego_initial_speed_mps: fast\n", 0.0)):
            p.write_text(text)
            assert track_ego_initial_speed_mps(str(p)) == want, text
        assert track_ego_initial_speed_mps(None) == 0.0
        assert track_ego_initial_speed_mps(str(tmp_path / "missing.yml")) == 0.0

    def test_no_track_declares_a_rolling_start_until_the_player_can_apply_it(self):
        """The C# TrackLoader does not know the key yet (a new top-level key must join `isUnambiguousTopLevel`): a YAML carrying it before the
        player is rebuilt would be a recording whose Python side seeds a filter for a car that spawned at rest."""
        files = glob.glob("tracks/*.yml") + glob.glob("tracks/scenarios/*.yml")
        assert files and all(track_ego_initial_speed_mps(f) == 0.0 for f in files)

    def test_snapshot_carries_the_arm_only_for_a_rolling_start(self, tmp_path):
        base = yaml.safe_load(open("tracks/highway_3lane.yml"))
        stack = AVStack.__new__(AVStack)
        p = tmp_path / "highway_3lane.yml"
        p.write_text(yaml.safe_dump(base))
        assert "ego_initial_speed_mps" not in stack._track_snapshot_dict(str(p))
        base["ego_initial_speed_mps"] = 15.0
        p.write_text(yaml.safe_dump(base))
        assert stack._track_snapshot_dict(str(p))["ego_initial_speed_mps"] == 15.0
