"""PhilViz consumers of `heading_lead_analysis` (stage 1c of T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING, 2026-11-13 evening): issue
`lmpc_heading_lead_opposes_presteer`, triage metrics / pattern `lmpc_heading_lead_fights_preview`, layer-health flag `lmpc_lead_presteer_conflict`,
lint `lmpc_heading_lead` — on the 11-13 14:08 hill gate run (the at-car lead: 24 + 27 conflict frames before the two R100 entries) and on the
same gate's H2 run (no entry, clear)."""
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
from backend import invariant_lint as il  # noqa: E402

HILL_1B = REPO_ROOT / "data" / "recordings" / "recording_20261113_140815.h5"     # course_yaw_lead, at-car reference, hill asleep
H2_1B = REPO_ROOT / "data" / "recordings" / "recording_20261113_140138.h5"       # course_yaw_lead, H2 steady awake — no κ step
pytestmark = pytest.mark.skipif(not (HILL_1B.exists() and H2_1B.exists()), reason="the 2026-11-13 stage-1b gate recordings are not on this machine")


def test_hill_at_car_lead_fires_every_consumer():
    with h5py.File(HILL_1B, "r") as f:
        a = il.heading_lead_analysis(f)
        assert a["available"] and a["reference"] == "at_car" and len(a["entries"]) == 2
        assert all(e["conflict_frames"] >= 10 and e["worst_term_deg"] < -1.5 and e["turn"] == "left" for e in a["entries"])
        lint = il.check_lmpc_heading_lead(f)
        assert lint["severity"] == "WARN" and "opposes the upcoming turn" in lint["detail"]
    issues = [i for i in detect_issues(HILL_1B)["issues"] if i["type"] == "lmpc_heading_lead_opposes_presteer"]
    assert len(issues) == 2 and all(i["severity"] == "high" and i["root_cause"] == "lmpc_heading_lead_reference_at_car" for i in issues)
    eng = TriageEngine(HILL_1B); m = eng._extract_aggregate_metrics()
    assert m["lmpc_heading_lead_reference"] == "at_car" and m["lmpc_heading_lead_worst_entry_conflict_frames"] >= 10
    assert "lmpc_heading_lead_fights_preview" in {p["pattern_id"] for p in eng.generate_triage()["matched_patterns"]}
    lh = LayerHealthAnalyzer(HILL_1B).compute()
    assert sum(1 for fr in lh["frames"] if "lmpc_lead_presteer_conflict" in fr.get("control_flags", [])) == a["conflict_frames"] >= 20


def test_h2_without_an_entry_is_clear():
    with h5py.File(H2_1B, "r") as f:
        a = il.heading_lead_analysis(f)
        assert a["available"] and a["conflict_frames"] == 0 and abs(a["arc_bias_deg"]) < 0.1
        assert il.check_lmpc_heading_lead(f)["severity"] == "PASS"
    assert not [i for i in detect_issues(H2_1B)["issues"] if i["type"] == "lmpc_heading_lead_opposes_presteer"]
    eng = TriageEngine(H2_1B)
    assert "lmpc_heading_lead_fights_preview" not in {p["pattern_id"] for p in eng.generate_triage()["matched_patterns"]}


def test_body_heading_recording_skips():
    p = REPO_ROOT / "data" / "recordings" / "recording_20261113_152735.h5"      # body_minus_slow_slip, plan-view player
    if not p.exists():
        pytest.skip("the 2026-11-13 15:27 hill control is not on this machine")
    with h5py.File(p, "r") as f:
        a = il.heading_lead_analysis(f)
        assert a["mode"] == "body_minus_slow_slip" and not a["available"] and a["conflict_mask"] is None
        assert il.check_lmpc_heading_lead(f)["severity"] == "SKIP"
