"""T-LC-STALE-HOLD-DURING-CHANGE (2026-11-29): the stale-perception speed hold sits behind `trajectory.speed_governor.stale_speed_hold_mode`
(`reference_aware`, the default since the 2026-11-29 promotion, holds only when the lateral reference IS perception; `always` = the legacy
kill-switch); the lint names the hold when it owns the speed target on the lane model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "debug_visualizer"))
sys.path.insert(0, str(REPO / "tools" / "ci"))

from backend import invariant_lint as il  # noqa: E402
from trajectory.inference import stale_speed_hold_enabled, stale_speed_hold_limit  # noqa: E402

KEY = "trajectory.speed_governor.stale_speed_hold_mode"
KILL = {"trajectory": {"speed_governor": {"stale_speed_hold_mode": "always"}}}


def _base():
    return yaml.safe_load((REPO / "config" / "av_stack_config.yaml").read_text())


def test_base_config_holds_for_camera_and_keeps_legacy_rollback():
    cfg = _base()["trajectory"]
    assert cfg["speed_governor"]["stale_speed_hold_mode"] == "reference_aware" and cfg["lane_reference_source"] == "camera_lane_map_context"
    assert stale_speed_hold_enabled(cfg) is True
    assert stale_speed_hold_enabled({**cfg,"lane_reference_source":"lane_model"}) is False
    assert stale_speed_hold_enabled({**cfg, "lane_reference_source": "unity_selected"}) is True      # a perception reference keeps the guard


@pytest.mark.parametrize("cfg,on", [
    ({"speed_governor": {"stale_speed_hold_mode": "always"}, "lane_reference_source": "lane_model"}, True),
    ({"speed_governor": {"stale_speed_hold_mode": "reference_aware"}, "lane_reference_source": "lane_model"}, False),
    ({"speed_governor": {"stale_speed_hold_mode": "reference_aware"}, "lane_reference_source": "unity_selected"}, True),
    ({"speed_governor": {"stale_speed_hold_mode": "reference_aware"}}, True),          # no lane model named = perception reference
    ({"speed_governor": None, "lane_reference_source": "lane_model"}, True),
    ({}, True),                                                                        # absent key = legacy
    (None, True),
])
def test_modes(cfg, on):
    assert stale_speed_hold_enabled(cfg) is on


def test_kill_overlay_restores_the_legacy_hold():
    ov = yaml.safe_load((REPO / "config" / "exp_ab_stale_speed_hold_always.yaml").read_text())
    assert ov == KILL
    cfg = _base()["trajectory"]
    cfg["speed_governor"] = {**cfg["speed_governor"], **ov["trajectory"]["speed_governor"]}
    assert stale_speed_hold_enabled(cfg) is True


def test_corridor_kill_is_the_corridor_overlay_plus_the_key():
    ov = yaml.safe_load((REPO / "config" / "exp_ab_stale_speed_hold_always_acc_corridor.yaml").read_text())
    corridor = yaml.safe_load((REPO / "config" / "acc_corridor.yaml").read_text())
    assert ov == {**corridor, **KILL}


@pytest.mark.parametrize("target,v,run,frames", [(12.0, 9.0, 0, 3), (12.0, 9.0, 2, 3), (12.0, 9.0, 3, 3), (12.0, 9.0, 400, 3),
                                                 (12.0, 13.0, 9, 3), (12.0, 0.0, 9, 3), (12.0, -0.2, 9, 3), (15.0, 4.8, 5, 5)])
def test_enabled_hold_is_the_legacy_expression(target, v, run, frames):
    active = run >= frames
    legacy = min(float(target), float(v)) if active and v > 0 else float(target)
    assert stale_speed_hold_limit(target, v, run, frames) == (legacy, active)


def test_disabled_hold_leaves_the_target_and_reports_inactive():
    assert stale_speed_hold_limit(12.0, 4.8, 400, 3, enabled=False) == (12.0, False)


def test_the_hold_follows_the_car_down_and_keeps_every_loss():
    v = np.concatenate([np.linspace(11.0, 4.8, 200), np.linspace(4.8, 5.4, 20)])
    held = [stale_speed_hold_limit(12.0, x, 3 + i, 3)[0] for i, x in enumerate(v)]
    assert held == [float(x) for x in v]                       # the limit IS the measured speed: nothing pulls the car back to 12
    assert all(stale_speed_hold_limit(12.0, x, 3 + i, 3, enabled=False)[0] == 12.0 for i, x in enumerate(v))


def test_orchestrator_reads_the_switch_through_the_helper():
    src = (REPO / "av_stack" / "orchestrator.py").read_text()
    assert src.count("self.stale_speed_hold_enabled = stale_speed_hold_enabled(trajectory_cfg)") == 1
    assert src.count("enabled=getattr(self, 'stale_speed_hold_enabled', True)") == 1          # AVStack.__new__ tests keep the legacy hold
    assert "min(effective_track_limit, float(current_speed))" not in src                      # one implementation of the hold


def test_switch_is_an_arm_key_a_lint_check_and_scoring_critical():
    import check_config_regression as ccr
    assert KEY in il.ARM_KEYS and il.check_stale_speed_hold_binding in il.CHECKS
    assert ccr.SCORING_CRITICAL_PARAMS["stale_speed_hold_mode"] == "speed_governor"


def _rec(path, *, held_from=300, stale=True, source="lane_model", mode="always", acc=False, snapshot=True):
    n = 900
    i = np.arange(n)
    t = i * 0.05
    raw = np.full(n, 12.0)
    v = np.where(i > held_from, np.maximum(12.0 - 0.03 * (i - held_from), 5.0), 12.0)
    gov = np.where((i > held_from) & stale, v, raw)
    with h5py.File(path, "w") as f:
        f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("vehicle/speed", data=v)
        f.create_dataset("control/target_speed_raw", data=raw)
        f.create_dataset("trajectory/diag_speed_horizon_guardrail_target_speed_after_mps", data=gov)
        f.create_dataset("perception/using_stale_data", data=((i > held_from - 3) & stale).astype(float))
        f.create_dataset("vehicle/acc_active", data=np.full(n, 1.0 if acc else 0.0))
        f.create_dataset("control/lane_reference_source", data=np.array([source.encode()] * n, dtype="S16"))
        if snapshot:
            cfg = {"trajectory": {"lane_reference_source": "lane_model" if source.startswith("lane_") else "unity_selected",
                                  "speed_governor": {"stale_speed_hold_mode": mode}}}
            f.create_dataset("meta/runtime_config_json", data=np.array([json.dumps(cfg).encode()], dtype="S"))


def _lint(path):
    with h5py.File(path, "r") as f:
        return il.check_stale_speed_hold_binding(f)


def test_lint_names_the_hold_on_the_lane_model(tmp_path):
    _rec(tmp_path / "r.h5")
    r = _lint(tmp_path / "r.h5")
    assert r["severity"] == "WARN", r["detail"]
    assert r["value"]["hold_binding_on_lane_model_share"] > 0.5 and r["value"]["worst_target_loss_mps"] == 7.0
    assert "stale_speed_hold_mode" in r["detail"] and r["value"]["stale_speed_hold_mode"] == "always"


def test_lint_counts_a_lane_change_path_frame_as_the_lane_model(tmp_path):
    _rec(tmp_path / "r.h5", source="lane_change_profile")        # recorded 16 wide: lane_change_prof
    assert _lint(tmp_path / "r.h5")["severity"] == "WARN"


def test_lint_passes_when_perception_is_fresh(tmp_path):
    _rec(tmp_path / "r.h5", stale=False)
    r = _lint(tmp_path / "r.h5")
    assert r["severity"] == "PASS" and r["value"]["hold_binding_share"] == 0.0


def test_lint_passes_when_the_reference_is_perception(tmp_path):
    _rec(tmp_path / "r.h5", source="unity_selected")
    r = _lint(tmp_path / "r.h5")
    assert r["severity"] == "PASS" and r["value"]["hold_binding_share"] > 0.5 and "blind-speed guard" in r["detail"]


def test_lint_does_not_judge_acc_owned_frames(tmp_path):
    _rec(tmp_path / "r.h5", acc=True)
    assert _lint(tmp_path / "r.h5")["severity"] == "SKIP"


def test_lint_skips_without_the_fields(tmp_path):
    with h5py.File(tmp_path / "r.h5", "w") as f:
        f.create_dataset("vehicle/unity_time", data=np.arange(100) * 0.05)
    assert _lint(tmp_path / "r.h5")["severity"] == "SKIP"
