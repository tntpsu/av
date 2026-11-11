"""PhilViz consumers of tools/lmpc_plant_gain (T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2, 2026-11-10): issue `lmpc_model_gain_mismatch`,
triage pattern `lmpc_model_dc_gain_mismatch`, layer-health flag `lmpc_model_gain_mismatch` — all three read the one helper, on a
2026-11-10 one-reference hill recording on the legacy interface/model (interface 0.70, implied L_eff 3.53 vs 3.21, writers 0.74)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "debug_visualizer"))
from backend.issue_detector import detect_issues  # noqa: E402
from backend.layer_health import LayerHealthAnalyzer  # noqa: E402
from backend.triage_engine import TriageEngine  # noqa: E402

REC = REPO_ROOT / "data/recordings/recording_20261110_102657.h5"
pytestmark = pytest.mark.skipif(not REC.exists(), reason="2026-11-10 hill recording not on disk")


def test_issue_detector_files_one_issue_per_arc_stretch():
    issues = [i for i in detect_issues(REC)["issues"] if i["type"] == "lmpc_model_gain_mismatch"]
    assert len(issues) == 2
    for i in issues:
        assert "interface 0.70" in i["message"] and "L_eff" in i["message"] and "not a gain" in i["message"]


def test_triage_pattern_fires_with_the_plant_gain_metrics():
    eng = TriageEngine(REC)
    m = eng._extract_aggregate_metrics()
    assert m["lmpc_plant_gain_verdict"].startswith("mismatch")
    assert m["lmpc_interface_ratio"] == pytest.approx(0.70, abs=0.02) and 3.4 < m["lmpc_implied_leff_m"] < 3.7 and 0.65 < m["lmpc_writer_cmd_ratio"] < 0.8
    assert "lmpc_model_dc_gain_mismatch" in {p["pattern_id"] for p in eng.generate_triage()["matched_patterns"]}


def test_layer_health_flags_the_arc_frames():
    lh = LayerHealthAnalyzer(REC).compute()
    flagged = sum(1 for fr in lh["frames"] if "lmpc_model_gain_mismatch" in fr.get("control_flags", []))
    assert 300 < flagged < 700


REC_MIXED_FIXED = REPO_ROOT / "data/recordings/recording_20261110_205613.h5"   # fixed set, QP driven on the body heading: slip +0.39° on R200
_mixed = pytest.mark.skipif(not REC_MIXED_FIXED.exists(), reason="2026-11-10 mixed fixed-set recording not on disk")


@_mixed
def test_issue_detector_files_the_body_slip_per_arc():
    issues = [i for i in detect_issues(REC_MIXED_FIXED)["issues"] if i["type"] == "lmpc_heading_body_slip"]
    assert len(issues) >= 1
    assert all("body − travel" in i["message"] and "never q_heading" in i["message"] for i in issues)


@_mixed
def test_triage_pattern_fires_on_the_body_heading_source():
    eng = TriageEngine(REC_MIXED_FIXED)
    m = eng._extract_aggregate_metrics()
    assert m["lmpc_heading_verdict"] == "qp_heading_carries_body_slip" and m["lmpc_heading_source"] == "body"
    assert 0.3 < m["lmpc_body_slip_deg"] < 0.5
    assert "lmpc_heading_source_body" in {p["pattern_id"] for p in eng.generate_triage()["matched_patterns"]}


@_mixed
def test_layer_health_flags_the_arc_frames_with_body_slip():
    lh = LayerHealthAnalyzer(REC_MIXED_FIXED).compute()
    flagged = sum(1 for fr in lh["frames"] if "lmpc_heading_body_slip" in fr.get("control_flags", []))
    assert flagged > 100
