"""LaneCompliance layer (T-CAP-MULTILANE-HIGHWAY Phase 0, 2026-11-08) — synthetic traces + golden identity.

The layer is defined before any lane-change behaviour exists. It must (a) leave every existing recording's score untouched
(absent without control/target_lane_index), (b) fire the intended deductions on synthetic traces, (c) report honestly on the
goldens (target = ego lane).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from tools.lane_compliance import compute_lane_compliance, score_lane_compliance, format_summary, lane_width_from_lines, lane_center_offset  # noqa: E402
from tools import scoring_registry as reg  # noqa: E402

LANE_W = 3.6
DT = 0.035


def _write(path: Path, *, n: int = 1400, ct=None, target=None, speed: float = 10.0, sel_lane: int = 1, gap=None, reason=None, margin=None) -> Path:
    """Two lanes at ±1.8 m; the car's cross-track to the SELECTED lane centre is `ct`; `target` (optional) = control/target_lane_index."""
    rng = np.random.default_rng(0)
    t = np.cumsum(np.full(n, DT) + rng.normal(0.0, 0.004, n)); t -= t[0]
    ct = np.zeros(n) if ct is None else np.asarray(ct, dtype=float)
    sel = np.full(n, sel_lane, dtype=np.int32)
    with h5py.File(path, "w") as f:
        f.create_dataset("vehicle/unity_time", data=t)
        f.create_dataset("vehicle/timestamps", data=t)
        f.create_dataset("vehicle/speed", data=np.full(n, speed, dtype=np.float32))
        f.create_dataset("ground_truth/selected_lane_index", data=sel)
        f.create_dataset("ground_truth/ego_lane_index", data=sel)
        f.create_dataset("ground_truth/selected_lane_center_offset_road_frame", data=np.full(n, lane_center_offset(sel_lane, 2, LANE_W), dtype=np.float32))
        f.create_dataset("ground_truth/ego_lane_center_offset_road_frame", data=np.full(n, lane_center_offset(sel_lane, 2, LANE_W), dtype=np.float32))
        f.create_dataset("ground_truth/selected_lane_cross_track_road_frame_at_car", data=ct.astype(np.float32))
        f.create_dataset("ground_truth/left_lane_line_x", data=np.full(n, -LANE_W / 2, dtype=np.float32))
        f.create_dataset("ground_truth/right_lane_line_x", data=np.full(n, LANE_W / 2, dtype=np.float32))
        if target is not None:
            f.create_dataset("control/target_lane_index", data=np.asarray(target, dtype=np.int32))
        if gap is not None:
            f.create_dataset("vehicle/radar_fwd_distance_m", data=np.asarray(gap, dtype=np.float32))
        if reason is not None:
            f.create_dataset("control/lane_change_reason", data=np.asarray(reason, dtype="S32"))
        if margin is not None:
            f.create_dataset("control/lane_change_safety_margin_mps2", data=np.asarray(margin, dtype=np.float32))
    return path


def _cosine_ramp(n: int, i0: int, dur_s: float, amp: float) -> np.ndarray:
    """Cross-track to the ORIGINAL (selected) lane centre during a change to the left-hand lane: 0 → −amp over dur_s."""
    k = int(round(dur_s / DT)); ct = np.zeros(n)
    ramp = -amp * (1 - np.cos(np.pi * np.arange(k) / k)) / 2
    ct[i0:i0 + k] = ramp; ct[i0 + k:] = -amp
    return ct


class TestAbsentLayer:
    def test_without_the_target_field_the_layer_is_absent_but_the_summary_reports(self, tmp_path):
        p = _write(tmp_path / "plain.h5")
        s = compute_lane_compliance(p)
        assert s["status"] == "ok" and s["scored"] is False and s["target_source"].startswith("ego lane")
        assert s["time_in_target_lane_frac"] == 1.0 and s["n_changes"] == 0 and s["n_unintended_crossings"] == 0
        assert score_lane_compliance(s) is None
        assert "report-only" in format_summary(s)

    def test_missing_gt_fields_report_absent(self, tmp_path):
        p = tmp_path / "nogt.h5"
        with h5py.File(p, "w") as f:
            f.create_dataset("vehicle/unity_time", data=np.arange(100) * DT); f.create_dataset("vehicle/speed", data=np.full(100, 5.0))
        s = compute_lane_compliance(p)
        assert s["status"] == "absent" and score_lane_compliance(s) is None and "n/a" in format_summary(s)


class TestScoredTraces:
    def test_centred_car_with_a_constant_target_scores_100(self, tmp_path):
        n = 1400
        p = _write(tmp_path / "centred.h5", n=n, target=np.ones(n))
        s = compute_lane_compliance(p); sc = score_lane_compliance(s)
        assert s["scored"] and sc["score"] == 100.0 and s["n_changes"] == 0

    def test_clean_lane_change_succeeds_with_comfort_jerk(self, tmp_path):
        n = 1400; i0 = 600; dur = 4.0
        target = np.ones(n, dtype=int); target[i0:] = 0            # right lane (1) → left lane (0)
        ct = _cosine_ramp(n, i0, dur, LANE_W)                       # car moves −3.6 m relative to the selected (right) lane centre
        p = _write(tmp_path / "change.h5", n=n, ct=ct, target=target)
        s = compute_lane_compliance(p); sc = score_lane_compliance(s)
        assert s["n_changes"] == 1 and s["n_success"] == 1 and s["lane_changes"][0]["outcome"] == "success", s["lane_changes"]
        assert 2.0 <= s["lane_changes"][0]["completion_s"] <= dur + 0.5
        assert s["time_in_target_lane_frac"] > 0.93 and s["n_unintended_crossings"] == 0
        peak = (LANE_W / 2) * (math.pi / dur) ** 2                 # closed-form peak lateral accel of the cosine ramp (1.11 m/s²)
        assert 0.6 * peak <= s["lateral_accel_p95_mps2"] <= 1.3 * peak, (s["lateral_accel_p95_mps2"], peak)
        assert math.isfinite(s["lateral_jerk_p95_mps3"])          # reported, not scored
        assert sc["score"] >= 95.0, sc

    def test_slow_change_fails_and_is_penalised(self, tmp_path):
        n = 1800; i0 = 600
        target = np.ones(n, dtype=int); target[i0:] = 0
        ct = _cosine_ramp(n, i0, 9.0, LANE_W)                       # 9 s > T_MAX 6 s
        s = compute_lane_compliance(_write(tmp_path / "slow.h5", n=n, ct=ct, target=target)); sc = score_lane_compliance(s)
        assert s["n_failed"] == 1 and s["n_success"] == 0
        assert sc["score"] < 100.0 and any(d["name"].startswith("Lane changes") and d["value"] > 10 for d in sc["deductions"])

    def test_target_reverting_before_completion_is_an_abort(self, tmp_path):
        n = 1400; i0 = 600
        target = np.ones(n, dtype=int); target[i0:i0 + 40] = 0     # 1.4 s of intent, then back
        ct = np.zeros(n); ct[i0:i0 + 40] = -0.3 * np.arange(40) / 40
        s = compute_lane_compliance(_write(tmp_path / "abort.h5", n=n, ct=ct, target=target))
        assert s["n_aborted"] == 1 and s["lane_changes"][0]["outcome"] == "aborted"

    def test_excursion_without_intent_is_an_unintended_crossing(self, tmp_path):
        n = 1400
        ct = np.zeros(n); ct[700:712] = 1.2                         # 1.2 m > in-lane band 0.9 for 12 frames
        s = compute_lane_compliance(_write(tmp_path / "cross.h5", n=n, ct=ct, target=np.ones(n)))
        sc = score_lane_compliance(s)
        assert s["n_unintended_crossings"] == 1 and s["unintended_crossings"][0]["max_excess_m"] == pytest.approx(0.3, abs=0.02)
        assert any(d["name"] == "Unintended lane crossings" and d["value"] > 5 for d in sc["deductions"])

    def test_startup_and_stopped_frames_are_not_eligible(self, tmp_path):
        n = 1400
        ct = np.zeros(n); ct[:200] = 2.0                           # wide during the 10 s start-up only
        s = compute_lane_compliance(_write(tmp_path / "startup.h5", n=n, ct=ct, target=np.ones(n)))
        assert s["time_in_target_lane_frac"] == 1.0 and s["n_unintended_crossings"] == 0
        s2 = compute_lane_compliance(_write(tmp_path / "stopped.h5", n=n, speed=0.0, target=np.ones(n)))
        assert s2["status"] == "insufficient" and score_lane_compliance(s2) is None

    def test_min_lead_gap_is_reported_from_the_radar_during_the_manoeuvre(self, tmp_path):
        n = 1400; i0 = 600
        target = np.ones(n, dtype=int); target[i0:] = 0
        gap = np.full(n, 40.0); gap[i0:i0 + 60] = 12.0
        s = compute_lane_compliance(_write(tmp_path / "gap.h5", n=n, ct=_cosine_ramp(n, i0, 4.0, LANE_W), target=target, gap=gap))
        assert s["min_lead_gap_m"] == pytest.approx(12.0)


class TestGeometryHelpers:
    def test_lane_width_from_lines_and_centre_offsets(self):
        assert lane_width_from_lines(np.full(10, -1.8), np.full(10, 1.8)) == pytest.approx(3.6)
        assert lane_width_from_lines(np.full(10, 30.0), np.full(10, 33.0)) == pytest.approx(3.6)   # implausible → fallback
        assert lane_width_from_lines(None, None) == pytest.approx(3.6)
        assert list(lane_center_offset([0, 1], 2, 3.6)) == pytest.approx([-1.8, 1.8])
        assert list(lane_center_offset([0, 1, 2], 3, 3.6)) == pytest.approx([-3.6, 0.0, 3.6])


class TestGoldens:
    """The current goldens carry the layer at 100; the 2026-10-05 witnesses predate `control/target_lane_index`, so on them the
    layer is absent and the report-only summary must stay honest."""

    @staticmethod
    def _on_disk(tracks: dict):
        paths = {k: REPO_ROOT / v for k, v in tracks.items() if (REPO_ROOT / v).exists()}
        if not paths:
            pytest.skip("golden recordings not on disk")
        return paths

    @pytest.fixture(scope="class")
    def manifest(self):
        return json.loads((REPO_ROOT / "tests" / "fixtures" / "golden_recordings.json").read_text())

    @pytest.fixture(scope="class")
    def goldens(self, manifest):
        return self._on_disk(manifest["tracks"])

    @pytest.fixture(scope="class")
    def witnesses(self, manifest):
        return self._on_disk(manifest.get("legacy_tracks", {}).get("tracks", {}))

    def test_layer_scores_100_on_every_golden(self, goldens):
        for track, p in goldens.items():
            s = compute_lane_compliance(p)
            assert s["status"] == "ok" and s["scored"] is True, (track, s.get("status"))
            assert score_lane_compliance(s)["score"] == pytest.approx(100.0), track
            assert s["time_in_target_lane_frac"] >= 0.98 and s["n_unintended_crossings"] == 0 and s["n_changes"] == 0, (track, s)

    def test_layer_absent_on_every_witness(self, witnesses):
        for track, p in witnesses.items():
            s = compute_lane_compliance(p)
            assert s["status"] == "ok" and s["scored"] is False, (track, s.get("status"))
            assert score_lane_compliance(s) is None, track

    def test_report_only_summary_is_honest_on_the_witnesses(self, witnesses):
        for track, p in witnesses.items():
            s = compute_lane_compliance(p)
            if track == "hairpin_15":   # the 2026-10-05 PP-era recording leaves the at-car lane on R15 (limitation 19) — must show, not hide
                assert s["time_in_target_lane_frac"] < 0.9 and s["n_unintended_crossings"] >= 1, s
            else:
                assert s["time_in_target_lane_frac"] >= 0.98, (track, s["time_in_target_lane_frac"])
            assert s["n_changes"] == 0, track

    @staticmethod
    def _find(d, key):
        if isinstance(d, dict):
            if key in d:
                return d[key]
            for v in d.values():
                r = TestGoldens._find(v, key)
                if r is not None:
                    return r
        return None

    def test_scorer_summary_carries_the_lane_layer_on_a_golden(self, goldens):
        from tools.drive_summary_core import analyze_recording_summary
        summary = analyze_recording_summary(goldens.get("highway_65") or next(iter(goldens.values())))
        lane = self._find(summary, "lane_compliance")
        assert isinstance(lane, dict) and lane.get("status") == "ok" and lane.get("scored") is True
        layers = self._find(summary, "layer_scores") or {}
        assert layers.get("LaneCompliance") == pytest.approx(100.0) and "SpeedCompliance" in layers

    def test_scorer_summary_carries_the_lane_summary_and_no_lane_layer_on_a_witness(self, witnesses):
        from tools.drive_summary_core import analyze_recording_summary
        summary = analyze_recording_summary(witnesses.get("highway_65") or next(iter(witnesses.values())))
        lane = self._find(summary, "lane_compliance")
        assert isinstance(lane, dict) and lane.get("status") == "ok" and lane.get("scored") is False
        layers = self._find(summary, "layer_scores") or {}
        assert "LaneCompliance" not in layers and "SpeedCompliance" in layers


class TestManoeuvreFramesLeaveTheTimeInTarget:
    """Phase 4 (2026-11-14, `LANE_TIME_IN_TARGET_EXCLUDES_MANOEUVRE`): the frames of a SUCCESSFUL change are the sanctioned manoeuvre, not non-compliance.
    Under the legacy count two 7 s changes in a 70 s run eat 10 % of the eligible time against a 5 % allowance sized for ONE change (the first L2 run
    with the keep-right return scored LaneCompliance 89.4 with both changes successful)."""

    def _two_changes(self, tmp_path, n=1400, dur=7.0):
        target = np.ones(n, dtype=int); i1, i2 = 400, 900
        target[i1:i2] = 0; target[i2:] = 1                                        # 1 → 0 then back 0 → 1
        ct = _cosine_ramp(n, i1, dur, LANE_W) + _cosine_ramp(n, i2, dur, -LANE_W)
        return _write(tmp_path / "two.h5", n=n, ct=ct, target=target)

    def test_two_successful_changes_score_100_under_the_switch_and_lose_under_legacy(self, tmp_path, monkeypatch):
        p = self._two_changes(tmp_path)
        s = compute_lane_compliance(p); sc = score_lane_compliance(s)
        assert s["n_changes"] == 2 and s["n_success"] == 2 and s["time_in_target_lane_frac"] > 0.99 and sc["score"] == pytest.approx(100.0), (s["time_in_target_lane_frac"], sc)
        monkeypatch.setattr(reg, "LANE_TIME_IN_TARGET_EXCLUDES_MANOEUVRE", "legacy")
        s0 = compute_lane_compliance(p); sc0 = score_lane_compliance(s0)
        assert s0["time_in_target_lane_frac"] < 0.95 and sc0["score"] < 95.0                   # the legacy count penalised the second change by construction

    def test_a_failed_change_still_counts_against_the_time_in_target(self, tmp_path):
        n = 1400; i0 = 600
        target = np.ones(n, dtype=int); target[i0:] = 0
        ct = _cosine_ramp(n, i0, 9.0, LANE_W)                                       # 9 s: not in lane within T_MAX → failed
        s = compute_lane_compliance(_write(tmp_path / "slow.h5", n=n, ct=ct, target=target))
        assert s["n_failed"] == 1 and s["time_in_target_lane_frac"] < 0.95                    # only SUCCESSFUL manoeuvres leave the fraction


class TestRunEndCensoring:
    """T-LANE-CHANGE-RUN-END-CENSORED (2026-11-17, `LANE_CHANGE_RUN_END_CENSORING`): the outcome defaults to `failed`, so a change whose hold window was
    cut by the end of the recording was scored as a failure of the manoeuvre (L3d 173132: the fourth change 0.04 s short of its 2.0 s hold at the 90 s
    run end). A change is `incomplete` only while success is still REACHABLE on the last frame; a late change is failed wherever the run ends."""

    I0 = 1200

    def _trace(self, tmp_path, *, ramp_s: float, run_after_commit_s: float):
        n = self.I0 + int(round(run_after_commit_s / DT))
        target = np.ones(n, dtype=int); target[self.I0:] = 0
        ct = _cosine_ramp(max(n, self.I0 + int(round(ramp_s / DT)) + 1), self.I0, ramp_s, LANE_W)[:n]      # the recording stops wherever the run does
        return _write(tmp_path / "cut.h5", n=n, ct=ct, target=target)

    def test_a_hold_cut_by_the_run_end_is_incomplete_and_unscored(self, tmp_path, monkeypatch):
        p = self._trace(tmp_path, ramp_s=4.0, run_after_commit_s=4.0)             # in lane at ≈ 2.7 s, 1.3 s of the 2.0 s hold recorded
        s = compute_lane_compliance(p); sc = score_lane_compliance(s)
        assert s["n_changes"] == 1 and s["lane_changes"][0]["outcome"] == "incomplete" and s["n_incomplete"] == 1 and s["n_failed"] == 0, s["lane_changes"]
        assert s["time_in_target_lane_frac"] > 0.99 and sc["score"] == pytest.approx(100.0), sc
        assert "incomplete at the run end" in format_summary(s)
        monkeypatch.setattr(reg, "LANE_CHANGE_RUN_END_CENSORING", "failed")       # kill-switch: the legacy default outcome
        s0 = compute_lane_compliance(p); sc0 = score_lane_compliance(s0)
        assert s0["lane_changes"][0]["outcome"] == "failed" and s0["n_failed"] == 1 and s0["n_incomplete"] == 0 and sc0["score"] < 90.0, sc0

    def test_a_run_that_ends_before_t_max_with_the_car_still_crossing_is_incomplete(self, tmp_path):
        s = compute_lane_compliance(self._trace(tmp_path, ramp_s=4.0, run_after_commit_s=2.0))
        assert s["lane_changes"][0]["outcome"] == "incomplete" and s["n_failed"] == 0

    def test_a_car_not_in_lane_by_t_max_is_failed_even_when_the_run_ends_inside_the_hold_allowance(self, tmp_path):
        s = compute_lane_compliance(self._trace(tmp_path, ramp_s=12.0, run_after_commit_s=7.0))     # in lane at ≈ 8 s; the run ends at 7 s > T_MAX
        assert s["lane_changes"][0]["outcome"] == "failed" and s["n_failed"] == 1 and s["n_incomplete"] == 0

    def test_a_late_arrival_still_holding_at_the_run_end_is_failed(self, tmp_path):
        s = compute_lane_compliance(self._trace(tmp_path, ramp_s=10.0, run_after_commit_s=7.5))     # in lane at ≈ 6.7 s > T_MAX, holding when the run ends
        assert s["lane_changes"][0]["outcome"] == "failed" and s["n_incomplete"] == 0

    def test_a_completed_change_is_unaffected(self, tmp_path):
        s = compute_lane_compliance(self._trace(tmp_path, ramp_s=4.0, run_after_commit_s=6.0))      # in lane at ≈ 2.7 s, the full hold is on the recording
        assert s["lane_changes"][0]["outcome"] == "success" and s["n_incomplete"] == 0


class TestJustifiedAbort:
    """Phase 4 (2026-11-14, `LANE_CHANGE_ABORT_SCORING`): an abort the planner recorded as `aborted_follower` with a negative safety margin is correct
    behaviour — unpenalised — and the reference's return to the origin lane while the car is still in it is the abort's second half, not a change.
    Under "legacy" L3 (one justified abort, then a pass and the keep-right return, all correct) scored LaneCompliance 57.2."""

    def _abort_trace(self, tmp_path):
        n = 1400; i0 = 600; i1 = i0 + 24                                    # commit 1 → 0 at i0, abort 1.2 s later, reference back to 1
        target = np.ones(n, dtype=int); target[i0:i1] = 0
        ct = np.zeros(n); ct[i0:i1] = -0.13 * (np.arange(i1 - i0) / (i1 - i0)); ct[i1:i1 + 30] = np.linspace(-0.13, 0.0, 30)   # 0.13 m excursion, back
        reason = np.array(["no_incentive"] * n, dtype=object); reason[i0] = "committed"; reason[i0 + 1:i1] = "changing"; reason[i1] = "aborted_follower"; reason[i1 + 1:i1 + 60] = "aborting"
        margin = np.full(n, 2.0); margin[i1] = -0.3
        return _write(tmp_path / "abort.h5", n=n, ct=ct, target=target, reason=reason, margin=margin)

    def test_justified_abort_is_unpenalised_and_its_return_is_not_a_change(self, tmp_path, monkeypatch):
        p = self._abort_trace(tmp_path)
        s = compute_lane_compliance(p); sc = score_lane_compliance(s)
        assert s["n_changes"] == 1 and s["lane_changes"][0]["outcome"] == "aborted_justified" and s["n_aborted"] == 0 and s["n_aborted_justified"] == 1
        assert len(s["abort_returns"]) == 1 and s["n_success"] == 0 and sc["score"] == pytest.approx(100.0), sc
        monkeypatch.setattr(reg, "LANE_CHANGE_ABORT_SCORING", "legacy")
        s0 = compute_lane_compliance(p); sc0 = score_lane_compliance(s0)
        assert s0["n_aborted"] == 1 and s0["n_changes"] == 2 and sc0["score"] < 90.0                 # legacy: the abort penalised, the return a second change

    def test_an_abort_without_the_planner_s_safety_reason_is_still_penalised(self, tmp_path):
        n = 1400; i0 = 600; i1 = i0 + 24
        target = np.ones(n, dtype=int); target[i0:i1] = 0
        reason = np.array(["no_incentive"] * n, dtype=object); reason[i0] = "committed"; reason[i0 + 1:i1] = "changing"
        s = compute_lane_compliance(_write(tmp_path / "abort2.h5", n=n, target=target, reason=reason))
        assert s["n_aborted"] == 1 and s["n_aborted_justified"] == 0 and score_lane_compliance(s)["score"] < 95.0



class TestAbortWindowSafetyScoring:
    """T-LANE-CHANGE-ABORT-REACHABLE-SET (2026-11-14, `LANE_CHANGE_ABORT_WINDOW_SCORING`): a justified abort is an EVASIVE manoeuvre — its window leaves the
    comfort term and is judged on safety (the body must stay in the ORIGIN lane after the revert)."""

    def _trace(self, tmp_path, amp, name):
        n = 1400; i0 = 600; i1 = i0 + 6                                                    # the abort comes early in the swing (Unity: 0.1–0.2 m into it)
        target = np.ones(n, dtype=int); target[i0:i1] = 0
        k = np.arange(60)
        ct = np.zeros(n); ct[i0:i0 + 60] = -amp * np.sin(np.pi * k / 60) ** 2              # a fast swing toward lane 0 and back (≈ 2.5 s)
        reason = np.array(["no_incentive"] * n, dtype=object); reason[i0] = "committed"; reason[i0 + 1:i1] = "changing"; reason[i1] = "aborted_follower"; reason[i1 + 1:i1 + 60] = "aborting"
        margin = np.full(n, 2.0); margin[i1] = -0.3
        return _write(tmp_path / f"{name}.h5", n=n, ct=ct, target=target, reason=reason, margin=margin)

    def test_an_evasive_justified_abort_is_not_a_comfort_deduction(self, tmp_path, monkeypatch):
        p = self._trace(tmp_path, 0.8, "evasive")                                           # 0.8 m: inside the 0.9 in-band, ≈ 2 m/s²
        s = compute_lane_compliance(p); sc = score_lane_compliance(s)
        assert s["n_aborted_justified"] == 1 and s.get("n_abort_crossings") == 0 and sc["score"] == pytest.approx(100.0), sc
        monkeypatch.setattr(reg, "LANE_CHANGE_ABORT_WINDOW_SCORING", "comfort")
        s0 = compute_lane_compliance(p); sc0 = score_lane_compliance(s0)
        assert s0["lateral_accel_p95_mps2"] > reg.LANE_CHANGE_LATERAL_ACCEL_P95_MAX and sc0["score"] < 100.0       # legacy: the evasive swing reads as discomfort

    def test_an_abort_whose_body_leaves_the_origin_lane_is_penalised(self, tmp_path, monkeypatch):
        p = self._trace(tmp_path, 1.2, "crossing")                                          # beyond the in-band 0.9 after the revert
        s = compute_lane_compliance(p); sc = score_lane_compliance(s)
        assert s["n_abort_crossings"] == 1 and s["n_unintended_crossings"] == 1 and sc["score"] < 100.0
        monkeypatch.setattr(reg, "LANE_CHANGE_ABORT_WINDOW_SCORING", "comfort")
        assert compute_lane_compliance(p)["n_unintended_crossings"] == 0                    # legacy: no crossing test inside a manoeuvre window
