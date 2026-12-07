"""T-LONG-REFERENCE-VELOCITY-CONFIDENCE-DERATE (2026-11-15): the perception-confidence speed derate applies only when the lateral reference
IS perception; the lint names the derate when the reference velocity sits under target_speed_final."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "debug_visualizer"))

from backend import invariant_lint as il  # noqa: E402
from trajectory.inference import confidence_speed_scaling_enabled  # noqa: E402


def test_base_config_is_reference_aware_for_camera_and_legacy_rollback():
    cfg = yaml.safe_load((REPO / "config" / "av_stack_config.yaml").read_text())["trajectory"]
    assert cfg["perception_confidence_speed_scaling"] == "reference_aware" and cfg["lane_reference_source"] == "camera_lane_map_context"
    assert confidence_speed_scaling_enabled(cfg) is True
    assert confidence_speed_scaling_enabled({**cfg,"lane_reference_source":"lane_model"}) is False


@pytest.mark.parametrize("cfg,on", [
    ({"perception_confidence_speed_scaling": "always", "lane_reference_source": "lane_model"}, True),
    ({"perception_confidence_speed_scaling": "reference_aware", "lane_reference_source": "unity_selected"}, True),
    ({}, True),                                                    # absent key = legacy
])
def test_modes(cfg, on):
    assert confidence_speed_scaling_enabled(cfg) is on


def test_kill_switch_overlay_restores_legacy():
    ov = yaml.safe_load((REPO / "config" / "exp_ab_confidence_speed_scaling_always.yaml").read_text())
    assert ov == {"trajectory": {"perception_confidence_speed_scaling": "always"}}


def _rec(path, conf, ref_short):
    n = 600
    t = np.arange(n) * 0.05
    tgt = np.full(n, 15.0)
    ref = tgt - np.where(np.arange(n) > 300, ref_short, 0.0)
    with h5py.File(path, "w") as f:
        f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("control/target_speed_final", data=tgt)
        f.create_dataset("trajectory/reference_point_velocity", data=ref)
        f.create_dataset("perception/confidence", data=np.where(np.arange(n) > 300, conf, 0.6))
        f.create_dataset("vehicle/acc_active", data=np.zeros(n))


def test_lint_names_the_derate(tmp_path):
    _rec(tmp_path / "r.h5", 0.32, 1.5)
    with h5py.File(tmp_path / "r.h5", "r") as f:
        r = il.check_reference_velocity_vs_target(f)
    assert r["severity"] == "WARN" and r["value"]["confidence_derate_share"] == 1.0 and "perception_confidence_speed_scaling" in r["detail"]


def test_lint_passes_when_the_reference_is_the_target(tmp_path):
    _rec(tmp_path / "r.h5", 0.32, 0.0)
    with h5py.File(tmp_path / "r.h5", "r") as f:
        assert il.check_reference_velocity_vs_target(f)["severity"] == "PASS"
