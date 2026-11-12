"""PhilViz consumers of the arc-exit heading-state check (T-LMPC-HEADING-SLIP-MEMORY-AT-ARC-EXIT, 2026-11-11): issue
`lmpc_heading_arc_exit_memory`, triage `lmpc_heading_slip_memory`, layer-health flag — on hairpin 194906 (the hand-off-horizon arm, legacy
filter: the LMPC drove the 27.4 s exit with its recorded QP heading implying a state 1.6° off the body heading; the helper replay reads 2.8°)."""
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

from tools.lmpc_plant_gain import arc_exit_state_errors  # noqa: E402

REC = REPO_ROOT / "data/recordings/recording_20261111_194906.h5"
pytestmark = pytest.mark.skipif(not REC.exists(), reason="2026-11-11 hairpin recording not on disk")


def test_helper_reads_the_exit_from_the_implied_state():
    with h5py.File(REC, "r") as f:
        r = arc_exit_state_errors(f)
    assert r["present"] and r["state_source"] == "implied_from_mpc_e_heading" and r["verdict"] == "memory"
    assert len(r["exits"]) == 1 and r["exits"][0]["t0_s"] == pytest.approx(27.4, abs=0.3) and 1.0 < r["exits"][0]["error_deg"] < 3.5


def test_issue_detector_files_the_exit():
    issues = [i for i in detect_issues(REC)["issues"] if i["type"] == "lmpc_heading_arc_exit_memory"]
    assert len(issues) == 1 and issues[0]["root_cause"] == "lmpc_heading_slip_memory"


def test_triage_pattern_fires():
    eng = TriageEngine(REC)
    m = eng._extract_aggregate_metrics()
    assert m["lmpc_heading_arc_exit_verdict"] == "memory" and 1.0 < m["lmpc_heading_arc_exit_error_deg"] < 3.5
    assert "lmpc_heading_slip_memory" in {p["pattern_id"] for p in eng.generate_triage()["matched_patterns"]}


def test_layer_health_flags_the_three_seconds_after_the_exit():
    lh = LayerHealthAnalyzer(REC).compute()
    flagged = sum(1 for fr in lh["frames"] if "lmpc_heading_arc_exit_memory" in fr.get("control_flags", []))
    assert 40 <= flagged <= 110, flagged
