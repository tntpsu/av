"""PhilViz consumers of tools/lmpc_writers (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3, 2026-11-10): issue `lmpc_writer_reference_gap`,
triage pattern `lmpc_two_reference_offset`, layer-health flag `lmpc_writer_gap` — all three read the one helper, on a 2026-11-09 hill
recording on the legacy reference (camera lookahead vs inter-frame at-car, gap 0.145 m, car −0.08 m inside)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "debug_visualizer"))
from backend.issue_detector import detect_issues  # noqa: E402
from backend.layer_health import LayerHealthAnalyzer  # noqa: E402
from backend.triage_engine import TriageEngine  # noqa: E402

REC = REPO_ROOT / "data/recordings/recording_20261109_225301.h5"
pytestmark = pytest.mark.skipif(not REC.exists(), reason="2026-11-09 hill recording not on disk")


def test_issue_detector_files_one_issue_per_arc_stretch_with_a_reference_gap():
    issues = [i for i in detect_issues(REC)["issues"] if i["type"] == "lmpc_writer_reference_gap"]
    assert len(issues) == 2                                   # the two R100 arcs
    for i in issues:
        assert "camera lookahead_gt" in i["message"] and "inter-frame" in i["message"] and "camera hold" in i["message"]
        assert "not a gain" in i["message"]


def test_triage_pattern_fires_with_the_writer_metrics():
    eng = TriageEngine(REC)
    m = eng._extract_aggregate_metrics()
    assert m["lmpc_writer_verdict"] == "two_references" and 0.13 < m["lmpc_writer_gap_m"] < 0.17
    assert 0.4 < m["lmpc_cam_hold_frac"] < 0.7 and m["lmpc_writer_arc_offset_m"] > 0.06
    assert m["lmpc_camera_source"] == "lookahead_gt"
    rep = eng.generate_triage()
    assert "lmpc_two_reference_offset" in {p["pattern_id"] for p in rep["matched_patterns"]}


def test_layer_health_flags_the_arc_frames_inside_a_gap_stretch():
    lh = LayerHealthAnalyzer(REC).compute()
    flagged = sum(1 for fr in lh["frames"] if "lmpc_writer_gap" in fr.get("control_flags", []))
    assert 300 < flagged < 700                                # two ~12 s arcs of ~250 frames each
