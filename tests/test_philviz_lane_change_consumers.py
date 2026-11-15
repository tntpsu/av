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


def test_curvature_bias_consumers_fire_on_the_slip_reproducer_and_clear_with_the_reference_source(tmp_path_factory):
    """T-LMPC-SLIP-MODEL-ON-REFERENCE-CURVATURE (2026-11-13): the harness L2 with Unity's measured sideslip under `road_gt` is the 11-12 gate —
    the error is proportional to the path's curvature and the slip model subtracted nothing; every consumer must say so (issue, triage,
    layer-health flag, lint lmpc_heading_source, analyze §29) and the slip-unsubtracted verdict must clear under `reference`."""
    import tests.lane_change_harness as H
    from tools.lane_change_analysis import curvature_bias, summary_lines
    from tools.debug_visualizer.backend import invariant_lint as il
    d = tmp_path_factory.mktemp("lc_bias")
    out = {}
    for src in ("road_gt", "reference"):
        cfg = H._harness_cfg(behavior_overrides={"enabled": True, "tracking_overhead_ratio": 0.0}); cfg["trajectory"]["mpc"]["mpc_heading_slip_curvature_source"] = src; cfg["trajectory"]["mpc"]["mpc_heading_error_source"] = "body_minus_slow_slip"   # the reproducer runs on the heading state it was measured against (the base is course_yaw_lead since 2026-11-13 evening)   # the 11-12 gate's path (ρ 0)
        tr = H.run_l2_pass_slow_lead(gap0=120.0, duration_s=45.0, cfg=cfg, plant="dynamic")   # 2026-11-13 PM: the sideslip plant (steady + transient), the mechanism Unity has
        out[src] = tr.write_h5(d / f"l2_slip_{src}.h5")
    with h5py.File(out["road_gt"], "r") as f:
        cb = curvature_bias(f)
        assert cb["status"] == "bias" and cb["n_slip_unsubtracted"] == 1 and cb["max_slope_m_per_inv_m"] > 22.0   # 11-08 plant (L_eff 3.6): 26 m per 1/m (was 37 on the 10-11 v² law)
        lint = il.check_lmpc_heading_source(f)
        assert lint["severity"] == "WARN" and "path-arc sideslip unsubtracted" in lint["detail"]
    issues = detect_issues(out["road_gt"])["issues"]
    bias = [i for i in issues if i["type"] == "lane_change_offset_tracks_curvature"]
    assert bias and bias[0]["root_cause"] == "lmpc_slip_unsubtracted_on_planner_path"
    eng = TriageEngine(out["road_gt"]); m = eng._extract_aggregate_metrics()
    assert m["lane_change_curvature_bias"] == "bias" and m["lane_change_slip_unsubtracted_windows"] == 1
    assert "lmpc_slip_unsubtracted_on_planner_path" in {p["pattern_id"] for p in eng.generate_triage()["matched_patterns"]}
    lh = LayerHealthAnalyzer(out["road_gt"]).compute()
    assert sum(1 for fr in lh["frames"] if "lane_change_curvature_bias" in fr.get("control_flags", [])) > 40
    assert any("PATH-ARC SLIP UNSUBTRACTED" in ln for ln in summary_lines(out["road_gt"]))
    with h5py.File(out["reference"], "r") as f:
        cb2 = curvature_bias(f)
        assert cb2["n_slip_unsubtracted"] == 0 and cb2["windows"][0]["slip_kappa_follows_path"]
        assert cb2["max_peak_abs_error_m"] < 0.7 * cb["max_peak_abs_error_m"]
        lint2 = il.check_lmpc_heading_source(f)
        assert "path-arc sideslip unsubtracted" not in lint2["detail"]
    eng2 = TriageEngine(out["reference"])
    assert "lmpc_slip_unsubtracted_on_planner_path" not in {p["pattern_id"] for p in eng2.generate_triage()["matched_patterns"]}


def test_tracking_overhead_consumers_fire_when_the_car_exceeds_the_sized_budget_and_are_clear_on_the_harness(recs):
    """T-LANE-CHANGE-OVERHEAD-REIDENTIFY (2026-11-13): `tracking_overhead()` — car accel p95 vs the path's over the `changing` window (10 Hz grid) → ρ_measured
    against the planner's reserve. The 06:20 gate run (ρ_planner 0, car 1.56 vs a_rem 0.98) is the reserve failing; the clean harness trace is inside."""
    from tools.lane_change_analysis import tracking_overhead
    from tools.debug_visualizer.backend import invariant_lint as il
    clean, _ = recs
    with h5py.File(clean, "r") as f:
        r = tracking_overhead(f)
        assert r["status"] in ("ok", "absent") and all(not c["car_over_budget"] for c in r["changes"])
    assert not [i for i in detect_issues(clean)["issues"] if i["type"] in ("lane_change_budget_exceeded", "lane_change_reserve_under_identified")]
    eng = TriageEngine(clean)
    assert "lane_change_reserve_under_identified" not in {p["pattern_id"] for p in eng.generate_triage()["matched_patterns"]}
    bad = REPO_ROOT / "data" / "recordings" / "recording_20261113_062048.h5"
    if not bad.exists():
        pytest.skip("the 2026-11-13 06:20 lane-change gate recording (ρ_planner 0) is not on this machine")
    with h5py.File(bad, "r") as f:
        r = tracking_overhead(f)
        assert r["status"] == "over_budget" and r["changes"][0]["car_over_budget"] and r["changes"][0]["rho_measured"] > 0.5 and r["changes"][0]["rho_planner"] == 0.0
        lint = il.check_lane_change_decision_contract(f)
        assert lint["severity"] == "WARN" and "reserve failed" in lint["detail"]
    issues = [i for i in detect_issues(bad)["issues"] if i["type"] == "lane_change_budget_exceeded"]
    assert len(issues) == 1 and issues[0]["root_cause"] == "lane_change_tracking_overhead_reserve"
    eng = TriageEngine(bad); m = eng._extract_aggregate_metrics()
    assert m["lane_change_overhead_status"] == "over_budget" and m["lane_change_car_accel_p95"] > 1.3
    assert "lane_change_reserve_under_identified" in {p["pattern_id"] for p in eng.generate_triage()["matched_patterns"]}
    lh = LayerHealthAnalyzer(bad).compute()
    assert sum(1 for fr in lh["frames"] if "lane_change_over_budget" in fr.get("control_flags", [])) >= 40
    good = REPO_ROOT / "data" / "recordings" / "recording_20261113_200032.h5"     # course lead, ρ_planner 0.47: car 0.72 vs a_rem 0.98, ρ 0.13
    if good.exists():
        with h5py.File(good, "r") as f:
            lint = il.check_lane_change_decision_contract(f)
            assert lint["severity"] == "PASS" and "measured overhead" in lint["detail"]


def test_abort_reachable_set_consumers_fire_on_a_contradicting_decision_and_are_clear_on_the_production_rule(tmp_path_factory):
    """T-LANE-CHANGE-ABORT-REACHABLE-SET (2026-11-14): the late-reacting follower (abort reachable only up to progress ≈ 0.27). Under the production rule the
    planner commits past the abort point — every consumer clear; a recording whose decision AGAINST its recorded reachable set (the legacy progress rule's
    abort at progress 0.36, clearance < 0, labelled reachable_set in the snapshot = a behaviour-layer defect) fires the issue, the triage pattern, the
    layer-health flag and the lint."""
    import json
    import tests.lane_change_harness as H
    from tools.debug_visualizer.backend import invariant_lint as il
    d = tmp_path_factory.mktemp("lc_abort_rs")
    good = H.run_l3_abort(follower_accel_at_s=15.0).write_h5(d / "late_reachable_set.h5")
    bad = H.run_l3_abort(follower_accel_at_s=15.0, behavior_overrides={"abort_decision": "progress"}).write_h5(d / "late_progress_rule.h5")
    with h5py.File(bad, "r+") as f:
        snap = json.loads(f["meta/runtime_config_json"][0]); snap["behavior"]["lane_change"]["abort_decision"] = "reachable_set"
        del f["meta/runtime_config_json"]; f.create_dataset("meta/runtime_config_json", (1,), dtype=h5py.string_dtype(), data=[json.dumps(snap)])
    for p, expect in ((good, False), (bad, True)):
        types = {i["type"] for i in detect_issues(p)["issues"]}
        assert ("lane_change_abort_unreachable" in types) is expect
        eng = TriageEngine(p)
        assert (eng._extract_aggregate_metrics()["lane_change_abort_reachable_violations"] > 0) is expect
        assert ("lane_change_abort_decision_contract" in {x["pattern_id"] for x in eng.generate_triage()["matched_patterns"]}) is expect
        lh = LayerHealthAnalyzer(p).compute()
        assert (any("lane_change_abort_unreachable" in fr.get("control_flags", []) for fr in lh["frames"])) is expect
        with h5py.File(p, "r") as f:
            dc = il.check_lane_change_decision_contract(f)
            assert (("reachable" in dc["detail"]) or ("abort" in dc["detail"] and dc["severity"] == "WARN")) if expect else dc["severity"] == "PASS"
