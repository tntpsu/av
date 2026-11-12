"""PhilViz consumers of tools/lane_change_analysis (T-CAP-MULTILANE-HIGHWAY Phase 3, 2026-11-12): issues `lane_change_unsafe_commit` /
`lane_change_reference_mismatch`, triage patterns `lane_change_incentive_without_safety` / `lane_change_profile_replay_broken`, layer-health
flags `lane_change_active` / `lane_change_reference_mismatch`, the analyze §29 lines and the scorer's lane-change substitution — on the
harness L2 recording (clean) and on a copy whose reference offset is corrupted inside the manoeuvre (every consumer must fire)."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "debug_visualizer"))
from backend.issue_detector import detect_issues  # noqa: E402
from backend.layer_health import LayerHealthAnalyzer  # noqa: E402
from backend.triage_engine import TriageEngine  # noqa: E402


@pytest.fixture(scope="module")
def recs(tmp_path_factory):
    import tests.lane_change_harness as H
    d = tmp_path_factory.mktemp("lc_philviz")
    tr = H.run_l2_pass_slow_lead(duration_s=45.0)
    clean = d / "l2_clean.h5"
    H.score(tr, clean)
    bad = d / "l2_bad.h5"
    shutil.copy(clean, bad)
    with h5py.File(bad, "r+") as f:
        st = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in f["control/lane_change_state"][:]])
        idx = np.where(st == "changing")[0]
        off = f["control/lane_reference_offset_m"][:]
        off[idx[10:40]] += 0.25                                   # the reference left the commanded path for 1.5 s
        f["control/lane_reference_offset_m"][...] = off
        inc = f["control/lane_change_incentive_mps2"][:]
        rs = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in f["control/lane_change_reason"][:]])
        inc[np.where(rs == "committed")[0]] = 0.1                 # a commit below Δa_th
        f["control/lane_change_incentive_mps2"][...] = inc
    return clean, bad


def test_clean_recording_has_no_lane_change_issues_and_the_flags_mark_the_manoeuvre(recs):
    clean, _ = recs
    issues = [i for i in detect_issues(clean)["issues"] if i["type"] in ("lane_change_unsafe_commit", "lane_change_reference_mismatch")]
    assert issues == []
    eng = TriageEngine(clean)
    m = eng._extract_aggregate_metrics()
    assert m["lane_change_contract"] == "ok" and m["lane_change_n_violations"] == 0 and m["lane_change_n_commits"] == 1 and m["lane_change_replay"] == "ok"
    ids = {p["pattern_id"] for p in eng.generate_triage()["matched_patterns"]}
    assert "lane_change_incentive_without_safety" not in ids and "lane_change_profile_replay_broken" not in ids
    lh = LayerHealthAnalyzer(clean).compute()
    active = sum(1 for fr in lh["frames"] if "lane_change_active" in fr.get("control_flags", []))
    mismatch = sum(1 for fr in lh["frames"] if "lane_change_reference_mismatch" in fr.get("control_flags", []))
    assert 40 < active < 200 and mismatch == 0


def test_corrupted_recording_fires_every_consumer(recs):
    _, bad = recs
    issues = detect_issues(bad)["issues"]
    types = {i["type"] for i in issues}
    assert "lane_change_unsafe_commit" in types and "lane_change_reference_mismatch" in types
    eng = TriageEngine(bad)
    m = eng._extract_aggregate_metrics()
    assert m["lane_change_contract"] == "violation" and m["lane_change_n_violations"] >= 1 and m["lane_change_replay"] == "mismatch"
    ids = {p["pattern_id"] for p in eng.generate_triage()["matched_patterns"]}
    assert {"lane_change_incentive_without_safety", "lane_change_profile_replay_broken"} <= ids
    lh = LayerHealthAnalyzer(bad).compute()
    assert sum(1 for fr in lh["frames"] if "lane_change_reference_mismatch" in fr.get("control_flags", [])) >= 20
    from tools.debug_visualizer.backend import invariant_lint as il
    with h5py.File(bad, "r") as f:
        assert il.check_lane_change_reference_replay(f)["severity"] == "FAIL"
        assert il.check_lane_change_decision_contract(f)["severity"] == "WARN"


def test_analyze_summary_lines_and_the_scorer_substitution(recs):
    clean, _ = recs
    from tools.lane_change_analysis import summary_lines
    lines = summary_lines(clean)
    assert any("behaviour ON" in ln for ln in lines) and any("commit @" in ln for ln in lines) and any("reference replay: ok" in ln for ln in lines)
    from tools.debug_visualizer.backend import scoring_frames as sf
    with h5py.File(clean, "r") as f:
        res = sf.resolve(f)
        raw = np.asarray(f["ground_truth/selected_lane_cross_track_road_frame_at_car"][:], dtype=float)
        ref = np.asarray(f["control/lane_reference_cross_track_m"][:], dtype=float)
    assert res["switches"]["lateral_error_lane_change_mode"] == "planner_reference"
    at_car = np.asarray(res["lateral_error_at_car"], dtype=float)
    # inside the manoeuvre the scored at-car series is the car vs the commanded path (small), not vs the new lane centre (up to 3.6 m)
    mid = np.argmax(np.abs(raw - ref))
    assert abs(raw[mid] - ref[mid]) > 1.0 and abs(at_car[mid] - ref[mid]) < 1e-5
    assert not res["out_of_lane_mask"][mid]
