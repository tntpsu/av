"""Both LMPC writers read ONE lane reference (T-CAP-MULTILANE-HIGHWAY Phase 2, 2026-11-11): `_lane_reference_cross_track` — the LaneModel's
target-lane cross-track (`lane_reference_source: lane_model`) or Unity's selected-lane field (`unity_selected`, kill-switch, bit-exact)."""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

import av_stack.orchestrator as orch

_OWNER = next(c for c in vars(orch).values() if isinstance(c, type) and "_lane_reference_cross_track" in vars(c))
VSD = {"roadFrameLateralOffset": 1.74, "groundTruthEgoLaneIndex": 1, "groundTruthSelectedLaneIndex": 1,
       "groundTruthEgoLaneCenterOffsetRoadFrame": 1.8, "groundTruthSelectedLaneCenterOffsetRoadFrame": 1.8,
       "groundTruthSelectedLaneCrossTrackRoadFrameAtCar": -0.06}


def _ns(mode, target=None):
    ns = SimpleNamespace(config={"trajectory": {"lane_reference_source": mode}})
    if target is not None:
        ns._lane_target_index = target
    return ns


class TestReference:
    def test_unity_selected_is_bit_exact(self):
        ns = _ns("unity_selected")
        assert _OWNER._lane_reference_cross_track(ns, VSD) == -0.06
        assert ns._lane_reference_source_used == "unity_selected"
        assert ns._lane_model is not None and ns._lane_model.target_lane_index == 1      # built (recorded) in both modes, steered to only in lane_model

    def test_lane_model_equals_unity_while_target_is_the_selected_lane(self):
        ns = _ns("lane_model")
        v = _OWNER._lane_reference_cross_track(ns, VSD)
        assert v == pytest.approx(-0.06, abs=1e-9) and ns._lane_reference_source_used == "lane_model"
        assert ns._lane_model.target_lane_index == 1 and ns._lane_reference_cross_track_used == pytest.approx(v)

    def test_target_in_the_other_lane_moves_the_reference_by_one_lane_width(self):
        """The Phase 4 pre-condition: a lane change is the reference moving by one lane width, nothing in the controller changes."""
        v = _OWNER._lane_reference_cross_track(_ns("lane_model", target=0), VSD)
        assert v == pytest.approx(-0.06 + 3.6, abs=1e-9)

    def test_missing_config_means_unity_selected(self):
        ns = SimpleNamespace(config={})
        assert _OWNER._lane_reference_cross_track(ns, VSD) == -0.06 and ns._lane_reference_source_used == "unity_selected"

    def test_no_reference_available_returns_none(self):
        ns = _ns("lane_model")
        assert _OWNER._lane_reference_cross_track(ns, {"groundTruthEgoLaneIndex": 1}) is None and ns._lane_reference_source_used == ""


class TestBothWritersOneHelper:
    def test_camera_and_interframe_sites_call_the_helper(self):
        src = inspect.getsource(orch)
        assert "gt_lane_cross_track_road_frame_at_car = self._lane_reference_cross_track(vehicle_state_dict)" in src
        assert "gt_raw = self._lane_reference_cross_track(vehicle_state_dict)" in src

    def test_production_config_arm_is_recorded_and_the_overlay_flips_it(self):
        """Camera feedback is the qualified default; both privileged legacy references remain explicit rollbacks."""
        import yaml
        from av_stack.config import load_config
        assert load_config(None)["trajectory"]["lane_reference_source"] == "camera_lane_map_context"
        rollback = yaml.safe_load(open("config/exp_ab_lane_reference_lane_model.yaml"))
        assert rollback == {"trajectory":{"lane_reference_source":"lane_model"}}
        ov = yaml.safe_load(open("config/exp_ab_lane_reference_unity_selected.yaml"))
        assert ov["trajectory"]["lane_reference_source"] == "unity_selected"
