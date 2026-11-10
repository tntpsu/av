"""PhilViz consumers of tools/lmpc_dispatch (T-LMPC-ARC-OSCILLATION-GROWTH-R100, 2026-11-09): issue `lmpc_solver_switch_on_arc`,
triage pattern `lmpc_gate_at_operating_speed`, layer-health flag `lmpc_gate_band` — all three read the one helper, on the recording
that filed the defect (hill 164254: two solver switches on arcs at frames 428 / 901, 62 % of LMPC frames inside the 8.5–9.5 band)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "debug_visualizer"))
from backend.issue_detector import detect_issues  # noqa: E402
from backend.layer_health import LayerHealthAnalyzer  # noqa: E402
from backend.triage_engine import TriageEngine  # noqa: E402

REC = REPO_ROOT / "data/recordings/recording_20261108_164254.h5"
pytestmark = pytest.mark.skipif(not REC.exists(), reason="2026-11-08 hill recording not on disk")


def test_issue_detector_files_one_issue_per_switch_on_an_arc():
    issues = detect_issues(REC)["issues"]
    sw = [i for i in issues if i["type"] == "lmpc_solver_switch_on_arc"]
    assert sorted(i["frame"] for i in sw) == [428, 901]
    assert all("speed gate 9.0" in i["message"] and "reconstructed" in i["message"] for i in sw)


def test_triage_pattern_fires_with_the_dispatch_metrics():
    eng = TriageEngine(REC)
    m = eng._extract_aggregate_metrics()
    assert m["lmpc_gate_mps"] == 9.0 and m["lmpc_gate_dwell_frac"] > 0.5 and m["lmpc_switches_on_arc"] == 2
    assert m["lmpc_dispatch_source"] == "reconstructed"
    rep = eng.generate_triage()
    assert "lmpc_gate_at_operating_speed" in {p["pattern_id"] for p in rep["matched_patterns"]}


def test_layer_health_flags_frames_inside_the_gate_band():
    lh = LayerHealthAnalyzer(REC).compute()
    frames = lh["frames"]
    flagged = sum(1 for fr in frames if "lmpc_gate_band" in fr.get("control_flags", []))
    assert flagged > 0.4 * len(frames)
