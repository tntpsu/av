"""Speed-owner drift diagnostics (T-SPEED-OWNER-CONSOLIDATION P2, 2026-10-18).

In ``trajectory.speed_owner_mode: unified_profile`` the velocity profile, the posted limit, the planner ramp, ACC and
the feasibility backstop are the only speed owners; comfort / preview / horizon / curve_cap / guardrail are retired.
A recording that shows one of them binding in unified mode is an incomplete bypass. The three diagnostic backends
must agree (diagnostic-coverage rule), and all three must stay silent on a legacy_chain recording, where those
limiters bind by design. The mode is read from the recording's own snapshot, never from the live config.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "debug_visualizer"))
from backend.issue_detector import detect_issues  # noqa: E402
from backend.layer_health import LayerHealthAnalyzer  # noqa: E402
from backend.triage_engine import TriageEngine  # noqa: E402

N = 200


def _write(path: Path, mode: str, owners: list[str]) -> Path:
    n = N
    with h5py.File(path, "w") as f:
        f.create_dataset("vehicle/timestamps", data=np.linspace(0.0, n / 20.0, n))
        f.create_dataset("vehicle/timestamp", data=np.linspace(0.0, n / 20.0, n))
        f.create_dataset("vehicle/unity_time", data=np.linspace(0.0, n / 20.0, n))
        f.create_dataset("vehicle/heading", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("vehicle/speed", data=np.full(n, 6.0, dtype=np.float32))
        f.create_dataset("control/steering", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("control/lateral_error", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("perception/num_lanes_detected", data=np.full(n, 2, dtype=np.int8))
        f.create_dataset("perception/left_lane_line_x", data=np.zeros(n, dtype=np.float32))
        f.create_dataset("perception/confidence", data=np.ones(n, dtype=np.float32))
        f.create_dataset("control/speed_owner_binding", data=np.array(owners, dtype="S32"))
        meta = f.require_group("meta")
        snap = {"trajectory": {"speed_owner_mode": mode, "lateral_accel_budget_g": 0.08}}
        ds = meta.create_dataset("runtime_config_json", (1,), dtype=h5py.special_dtype(vlen=str))
        ds[0] = json.dumps(snap)
    return path


def _owners_with_leak() -> list[str]:
    owners = ["profile"] * N
    for i in range(40, 60):          # 20 frames = 10 % of the run: the curve preview leaked back
        owners[i] = "preview"
    for i in range(120, 124):        # and a few comfort frames
        owners[i] = "comfort"
    return owners


class TestUnifiedModeLeakFires:
    def test_issue_detector_emits_non_owner_limiter_binding(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "unified_leak.h5", "unified_profile", _owners_with_leak())
        issues = [i for i in detect_issues(p).get("issues", []) if i["type"] == "non_owner_limiter_binding"]
        assert len(issues) == 1
        iss = issues[0]
        assert iss["frame"] == 40 and iss["end_frame"] == 123 and iss["duration"] == 24
        assert iss["retired_limiters"] == {"preview": 20, "comfort": 4}
        assert iss["severity"] == "high"          # 24/200 = 12 % > 5 %

    def test_triage_pattern_fires_with_measured_rate(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "unified_leak.h5", "unified_profile", _owners_with_leak())
        eng = TriageEngine(p)
        metrics = eng._extract_aggregate_metrics()
        assert metrics["speed_owner_mode"] == "unified_profile"
        assert metrics["non_owner_limiter_binding_rate"] == 24 / N
        ids = [m.pattern_id for m in eng._match_patterns(metrics)]
        assert "non_owner_limiter_binding" in ids

    def test_layer_health_flags_the_leaking_frames_only(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "unified_leak.h5", "unified_profile", _owners_with_leak())
        a = LayerHealthAnalyzer(p)
        with h5py.File(p, "r") as f:
            a._speed_owner_mode = a._read_speed_owner_mode(f)
            assert a._speed_owner_mode == "unified_profile"
            leaking = a._score_control(f, 45)
            clean = a._score_control(f, 10)
        assert "non_owner_limiter_binding" in leaking["flags"]
        assert "non_owner_limiter_binding" not in clean["flags"]
        assert leaking["score"] <= clean["score"] - 0.10 + 1e-9


class TestLegacyModeIsSilent:
    """legacy_chain binds preview/comfort by design — the same frames must not be an issue."""

    def test_all_three_backends_stay_silent(self, tmp_path: Path) -> None:
        p = _write(tmp_path / "legacy.h5", "legacy_chain", _owners_with_leak())
        assert not [i for i in detect_issues(p).get("issues", []) if i["type"] == "non_owner_limiter_binding"]
        eng = TriageEngine(p)
        metrics = eng._extract_aggregate_metrics()
        assert "non_owner_limiter_binding_rate" not in metrics
        assert "non_owner_limiter_binding" not in [m.pattern_id for m in eng._match_patterns(metrics)]
        a = LayerHealthAnalyzer(p)
        with h5py.File(p, "r") as f:
            a._speed_owner_mode = a._read_speed_owner_mode(f)
            assert "non_owner_limiter_binding" not in a._score_control(f, 45)["flags"]


class TestCleanUnifiedRecording:
    def test_profile_and_limit_owners_are_not_issues(self, tmp_path: Path) -> None:
        owners = ["profile"] * 150 + ["target_limit"] * 30 + ["planner_ramp"] * 20
        p = _write(tmp_path / "unified_clean.h5", "unified_profile", owners)
        assert not [i for i in detect_issues(p).get("issues", []) if i["type"] == "non_owner_limiter_binding"]
        eng = TriageEngine(p)
        metrics = eng._extract_aggregate_metrics()
        assert metrics["non_owner_limiter_binding_rate"] == 0.0


class TestSnapshotWithoutTheKey:
    """Recordings before 2026-10-18 have no speed_owner_mode in the snapshot: unknown mode → never an issue."""

    def test_missing_key_is_silent(self, tmp_path: Path) -> None:
        p = tmp_path / "old.h5"
        _write(p, "unified_profile", _owners_with_leak())
        with h5py.File(p, "a") as f:
            f["meta/runtime_config_json"][0] = json.dumps({"trajectory": {}})
        assert not [i for i in detect_issues(p).get("issues", []) if i["type"] == "non_owner_limiter_binding"]
        assert TriageEngine(p)._extract_aggregate_metrics()["speed_owner_mode"] == "unknown"


class TestPostedLimitOwners:
    """T-LONG-POSTED-LIMIT-NOT-IN-TARGET (2026-11-08): `posted_limit` is a legitimate unified-mode owner; `posted_limit_backstop`
    (Unity's at-car limit binding under the profile) is a YAML/Unity disagreement — the lint names it, not this detector."""

    def test_posted_limit_owner_is_not_a_leak(self, tmp_path: Path) -> None:
        owners = ["profile"] * 100 + ["posted_limit"] * 80 + ["target_limit"] * 20
        p = _write(tmp_path / "unified_posted.h5", "unified_profile", owners)
        assert not [i for i in detect_issues(p).get("issues", []) if i["type"] == "non_owner_limiter_binding"]
        assert TriageEngine(p)._extract_aggregate_metrics()["non_owner_limiter_binding_rate"] == 0.0

    def test_backstop_owner_is_not_counted_as_a_retired_limiter(self, tmp_path: Path) -> None:
        owners = ["profile"] * 190 + ["posted_limit_backstop"] * 10
        p = _write(tmp_path / "unified_backstop.h5", "unified_profile", owners)
        assert not [i for i in detect_issues(p).get("issues", []) if i["type"] == "non_owner_limiter_binding"]
