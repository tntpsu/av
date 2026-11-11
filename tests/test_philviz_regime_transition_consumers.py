"""PhilViz consumers of tools/regime_transitions (T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE, 2026-11-11): issue `regime_transition_injection`,
triage pattern `regime_blend_partner_mismatch`, layer-health flag `regime_transition_injection` — all three read the one helper, on the first
three-lane drive (recording_20261111_125107, legacy pp_pipeline arm: both launch windows crossfaded from PP's +0.70 on the mis-paired
perception reference; the partner is estimated from the PP pipeline's final command on this pre-field file)."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "debug_visualizer"))
from backend.issue_detector import detect_issues  # noqa: E402
from backend.layer_health import LayerHealthAnalyzer  # noqa: E402
from backend.triage_engine import TriageEngine  # noqa: E402

from tools.regime_transitions import transition_windows  # noqa: E402

REC = REPO_ROOT / "data/recordings/recording_20261111_125107.h5"
pytestmark = pytest.mark.skipif(not REC.exists(), reason="2026-11-11 highway_3lane recording not on disk")


def test_helper_finds_both_launch_windows_with_the_pp_partner():
    with h5py.File(REC, "r") as f:
        r = transition_windows(f)
    assert r["status"] == "injection" and r["n_windows"] == 2 and r["partner_estimated"]
    assert [(w["from_name"], w["to_name"]) for w in r["windows"]] == [("LMPC", "Stanley"), ("Stanley", "LMPC")]
    assert 0.6 < r["max_injection"] < 0.8


def test_issue_detector_files_one_issue_per_window():
    issues = [i for i in detect_issues(REC)["issues"] if i["type"] == "regime_transition_injection"]
    assert len(issues) == 2
    assert all("third controller" in i["description"] and i["root_cause"] == "regime_blend_partner_mismatch" for i in issues)


def test_triage_pattern_fires_with_the_transition_metrics():
    eng = TriageEngine(REC)
    m = eng._extract_aggregate_metrics()
    assert m["regime_transition_status"] == "injection" and m["regime_transition_count"] == 2 and 0.6 < m["regime_transition_max_injection"] < 0.8
    assert "regime_blend_partner_mismatch" in {p["pattern_id"] for p in eng.generate_triage()["matched_patterns"]}


def test_layer_health_flags_the_window_frames():
    lh = LayerHealthAnalyzer(REC).compute()
    flagged = sum(1 for fr in lh["frames"] if "regime_transition_injection" in fr.get("control_flags", []))
    assert 15 <= flagged <= 40, flagged
