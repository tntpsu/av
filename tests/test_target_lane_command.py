"""The ego's commit reaches Unity on every command (T-LANE-CHANGE-COMMIT-TRANSPORT, 2026-11-18).

The bridge holds ONE latest command and the orchestrator writes it from two paths per camera cycle. While only the camera writer's command
carried the target lane, the inter-frame writer's overwrote it with −1 and Unity saw the commit 0.07–0.82 s late, cadence-dependent
(display awake worse) — the L3 follower's `accel_on_ego_commit` trigger, the GT selected-lane fields and the radar association with it.
"""
import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "debug_visualizer"))

from av_stack.orchestrator import AVStack                        # noqa: E402
from backend import invariant_lint as il                         # noqa: E402
from tools.lane_compliance import target_lane_command_latency, TARGET_LANE_COMMAND_LATENCY_WARN_S   # noqa: E402


def _stack(writers=None, target=1):
    s = AVStack.__new__(AVStack)
    s.config = {"behavior": {"lane_change": ({} if writers is None else {"target_lane_command_writers": writers})}}
    s._lane_model = None if target is None else SimpleNamespace(target_lane_index=target)
    return s


class TestEveryWriterCarriesTheTargetLane:
    def test_both_writers_send_the_models_target_by_default(self):
        s = _stack()
        assert s._command_target_lane_index() == 1
        assert s._command_target_lane_index(writer="interframe") == 1

    def test_camera_only_is_the_legacy_transport(self):
        s = _stack("camera_only")
        assert s._command_target_lane_index() == 1
        assert s._command_target_lane_index(writer="interframe") == -1

    def test_no_lane_model_sends_not_set(self):
        s = _stack(target=None)
        assert s._command_target_lane_index() == -1
        assert s._command_target_lane_index(writer="interframe") == -1

    def test_every_command_sender_in_the_orchestrator_passes_the_target_lane(self):
        tree = ast.parse((REPO / "av_stack" / "orchestrator.py").read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "set_control_command"]
        assert len(calls) >= 2
        bare = [n.lineno for n in calls if "target_lane_index" not in {k.arg for k in n.keywords}]
        assert not bare, f"set_control_command without target_lane_index at lines {bare}: the bridge keeps the LATEST command, so this writer erases the commit"

    def test_production_config_carries_it_on_both_writers(self):
        import yaml
        cfg = yaml.safe_load((REPO / "config" / "av_stack_config.yaml").read_text())
        assert cfg["behavior"]["lane_change"]["target_lane_command_writers"] == "all"
        kill = yaml.safe_load((REPO / "config" / "exp_ab_target_lane_command_camera_only.yaml").read_text())
        assert kill == {"behavior": {"lane_change": {"target_lane_command_writers": "camera_only"}}}


def _rec(tmp_path, target, selected, dt=0.05, writers="all"):
    p = tmp_path / "r.h5"
    n = len(target)
    with h5py.File(p, "w") as f:
        f["control/target_lane_index"] = np.asarray(target, dtype=np.int8)
        f["ground_truth/selected_lane_index"] = np.asarray(selected, dtype=np.int8)
        f["vehicle/unity_time"] = np.arange(n) * dt
        cfg = {"behavior": {"lane_change": ({"target_lane_command_writers": writers} if writers else {})}}
        f.create_dataset("meta/runtime_config_json", data=np.array([json.dumps(cfg).encode()]))
    return p


def _lanes(n, steps):
    a = np.full(n, 2)
    for i, v in steps:
        a[i:] = v
    return a


class TestCommitTransportLatency:
    def test_a_commit_applied_two_frames_later_passes(self, tmp_path):
        p = _rec(tmp_path, _lanes(200, [(100, 1)]), _lanes(200, [(102, 1)]))
        with h5py.File(p, "r") as f:
            r = target_lane_command_latency(f)
            assert r["latency_frames"] == [2] and r["latency_s"] == [pytest.approx(0.1)]
            assert il.check_target_lane_command_latency(f)["severity"] == "PASS"

    def test_a_commit_applied_seventeen_frames_later_warns_and_names_the_arm(self, tmp_path):
        p = _rec(tmp_path, _lanes(200, [(100, 1)]), _lanes(200, [(117, 1)]), writers=None)
        with h5py.File(p, "r") as f:
            out = il.check_target_lane_command_latency(f)
        assert out["severity"] == "WARN" and out["value"]["max_latency_s"] > TARGET_LANE_COMMAND_LATENCY_WARN_S
        assert "target_lane_command_writers: all" in out["detail"]

    def test_a_late_commit_with_both_writers_points_at_the_transport_not_the_arm(self, tmp_path):
        p = _rec(tmp_path, _lanes(200, [(100, 1)]), _lanes(200, [(117, 1)]), writers="all")
        with h5py.File(p, "r") as f:
            out = il.check_target_lane_command_latency(f)
        assert out["severity"] == "WARN" and "command poll" in out["detail"]

    def test_a_change_unity_never_showed_is_counted(self, tmp_path):
        p = _rec(tmp_path, _lanes(200, [(100, 1), (110, 2)]), _lanes(200, []))
        with h5py.File(p, "r") as f:
            r = target_lane_command_latency(f)
            assert r["unapplied"] == 1 and r["latency_frames"] == [0]
            assert il.check_target_lane_command_latency(f)["severity"] == "WARN"

    def test_no_change_and_missing_fields_skip(self, tmp_path):
        p = _rec(tmp_path, _lanes(50, []), _lanes(50, []))
        with h5py.File(p, "r") as f:
            assert il.check_target_lane_command_latency(f)["severity"] == "SKIP"
        q = tmp_path / "old.h5"
        with h5py.File(q, "w") as f:
            f["vehicle/unity_time"] = np.arange(10) * 0.05
        with h5py.File(q, "r") as f:
            assert il.check_target_lane_command_latency(f)["severity"] == "SKIP"
