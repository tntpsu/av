"""LaneModel — the reference lane as a Python object (T-CAP-MULTILANE-HIGHWAY Phase 1–2, 2026-11-11).

Lane indices 0 = left … N−1 = right; centre offsets (i − (N−1)/2)·w (+right) — the same arithmetic as Unity's GetLaneCenterOffsetForLane, so
`cross_track_to(selected)` equals Unity's selected-lane cross-track field. `lane_layout()` is the Python twin of TrackLoader's defaults."""
from __future__ import annotations

import numpy as np
import h5py
import pytest

from av_stack.lane_model import LaneModel, lane_center_offset
from av_stack.track_geometry import actor_lane_offset_m, lane_layout
from tools.lane_compliance import lane_reference_identity, F_REF_CT, F_REF_SOURCE, F_CT_SEL, F_TARGET, F_SEL_IDX
from tools.debug_visualizer.backend import invariant_lint as il


class TestGeometry:
    def test_two_lane_offsets_are_plus_minus_half_a_lane(self):
        assert lane_center_offset(0, 2, 3.6) == pytest.approx(-1.8) and lane_center_offset(1, 2, 3.6) == pytest.approx(+1.8)

    def test_three_lane_offsets_are_symmetric_about_the_centre(self):
        assert [lane_center_offset(i, 3, 3.5) for i in range(3)] == pytest.approx([-3.5, 0.0, 3.5])

    def test_index_is_clamped(self):
        assert lane_center_offset(7, 2, 3.6) == pytest.approx(1.8) and lane_center_offset(-3, 2, 3.6) == pytest.approx(-1.8)

    def test_cross_track_sign_is_plus_right(self):
        """Car 0.3 m right of the right lane's centre on a 2 × 3.6 road: road-frame offset 2.1, cross-track +0.3; to the LEFT lane +3.9."""
        m = LaneModel(2, 3.6, 1, 1, 2.1)
        assert m.cross_track_to(1) == pytest.approx(0.3) and m.cross_track_to(0) == pytest.approx(3.9)
        assert m.in_lane(1, 0.9) and not m.in_lane(0, 0.9)


class TestFromVehicleState:
    PRE_REBUILD = {"roadFrameLateralOffset": 1.74, "groundTruthEgoLaneIndex": 1, "groundTruthSelectedLaneIndex": 1,
                   "groundTruthEgoLaneCenterOffsetRoadFrame": 1.8, "groundTruthSelectedLaneCenterOffsetRoadFrame": 1.8}

    def test_pre_rebuild_player_derives_two_lanes_from_the_ego_offset(self):
        m = LaneModel.from_vehicle_state(self.PRE_REBUILD)
        assert (m.lane_count, m.lane_width_m, m.source) == (2, pytest.approx(3.6), "derived")
        assert m.target_lane_index == 1 and m.target_cross_track_m == pytest.approx(-0.06)

    def test_phase1_fields_win_over_the_derivation(self):
        m = LaneModel.from_vehicle_state({**self.PRE_REBUILD, "groundTruthLaneCount": 3, "groundTruthLaneWidthM": 3.5})
        assert (m.lane_count, m.lane_width_m, m.source) == (3, 3.5, "gt")

    def test_target_override_and_missing_offset(self):
        m = LaneModel.from_vehicle_state(self.PRE_REBUILD, target_lane_index=0)
        assert m.target_lane_index == 0 and m.target_cross_track_m == pytest.approx(1.74 + 1.8)
        assert LaneModel.from_vehicle_state({"groundTruthEgoLaneIndex": 1}) is None
        assert LaneModel.from_vehicle_state({"roadFrameLateralOffset": float("nan")}) is None

    def test_default_width_when_no_offsets_are_recorded(self):
        m = LaneModel.from_vehicle_state({"roadFrameLateralOffset": 0.0, "groundTruthEgoLaneIndex": 0})
        assert (m.lane_count, m.lane_width_m, m.source) == (2, 3.6, "default")


class TestLaneLayout:
    def test_defaults_reproduce_the_legacy_two_lane_road(self):
        L = lane_layout({"road_width": 7.2})
        assert (L.lanes, L.lane_width_m, L.ego_lane) == (2, pytest.approx(3.6), 1)
        assert lane_layout({}).lane_width_m == pytest.approx(3.6)

    def test_explicit_keys(self):
        L = lane_layout({"road_width": 10.5, "lanes": 3, "ego_lane": 0})
        assert (L.lanes, L.lane_width_m, L.ego_lane) == (3, pytest.approx(3.5), 0)
        assert lane_layout({"road_width": 7.2, "lane_width_m": 3.0}).lane_width_m == 3.0
        assert lane_layout({"road_width": 7.2, "ego_lane": 9}).ego_lane == 1

    def test_actor_by_lane_index_equals_the_deprecated_metre_offset(self):
        L = lane_layout({"road_width": 7.2})
        assert actor_lane_offset_m({"lane": 0}, L) == pytest.approx(-1.8) == actor_lane_offset_m({"lane_offset_m": -1.8}, L)
        assert actor_lane_offset_m({"lane": 1}, L) == pytest.approx(1.8)


def _write(path, n=300, source="lane_model", target=1, selected=1, delta=0.0):
    with h5py.File(path, "w") as f:
        f.create_dataset(F_CT_SEL, data=np.linspace(-0.05, 0.05, n).astype(np.float32))
        f.create_dataset(F_REF_CT, data=(np.linspace(-0.05, 0.05, n) + delta).astype(np.float32))
        f.create_dataset(F_REF_SOURCE, data=np.array([source] * n, dtype=h5py.string_dtype(encoding="utf-8", length=16)))
        f.create_dataset(F_TARGET, data=np.full(n, target, dtype=np.int8))
        f.create_dataset(F_SEL_IDX, data=np.full(n, selected, dtype=np.int8))
    return path


class TestIdentityLint:
    def test_identity_holds_passes(self, tmp_path):
        with h5py.File(_write(tmp_path / "ok.h5"), "r") as f:
            assert lane_reference_identity(f)["status"] == "ok"
            assert il.check_lane_reference_identity(f)["severity"] == "PASS"

    def test_a_shifted_reference_fails_and_names_the_writer(self, tmp_path):
        with h5py.File(_write(tmp_path / "bad.h5", delta=0.02), "r") as f:
            r = lane_reference_identity(f); fnd = il.check_lane_reference_identity(f)
        assert r["status"] == "mismatch" and r["n_bad"] == 300 and r["max_abs_diff_m"] == pytest.approx(0.02, abs=1e-5)
        assert fnd["severity"] == "FAIL" and "fix the WRITER" in fnd["detail"]

    def test_target_not_selected_or_unity_source_skips(self, tmp_path):
        with h5py.File(_write(tmp_path / "other.h5", target=0, selected=1, delta=3.6), "r") as f:
            assert il.check_lane_reference_identity(f)["severity"] == "SKIP"
        with h5py.File(_write(tmp_path / "unity.h5", source="unity_selected", delta=0.5), "r") as f:
            assert il.check_lane_reference_identity(f)["severity"] == "SKIP"

    def test_absent_fields_skip_and_check_is_registered_before_arm_keys(self, tmp_path):
        with h5py.File(tmp_path / "empty.h5", "w") as f:
            f.create_dataset("vehicle/speed", data=np.zeros(10))
        with h5py.File(tmp_path / "empty.h5", "r") as f:
            assert il.check_lane_reference_identity(f)["severity"] == "SKIP"
        names = [c.__name__ for c in il.CHECKS]
        assert names.index("check_lane_reference_identity") < names.index("check_snapshot_arm_keys")
        assert "trajectory.lane_reference_source" in il.ARM_KEYS
