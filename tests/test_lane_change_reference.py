"""The lane-change reference PATH (T-CAP-MULTILANE-HIGHWAY Phase 3, 2026-11-12): av_stack/lane_change_reference.py.

A lane change is the reference moving along a quintic path in DISTANCE TRAVELLED that hands every lateral writer offset, heading AND
curvature. These tests pin the quintic's boundary conditions, the minimum-jerk peak acceleration (5.7735·w·v²/L² = 5.7735·w/T² at the
design speed), the length derived from the lateral budget, the sign conventions (heading +right like Unity's headingDeltaDeg, curvature
+left like the orchestrator), the speed-independence of heading and curvature (the time-parameterised first build coupled the heading
reference to the car's speed and the LMPC's QP stopped converging on every braking lane change), the identity when idle, and that every
reference site in the orchestrator reads the ONE path (source inspection, like test_lane_reference_hand_off.py)."""
from __future__ import annotations

import inspect
import math
from types import SimpleNamespace

import numpy as np
import pytest

import av_stack.orchestrator as orch
from av_stack.lane_change_reference import (G_MPS2, MIN_JERK_PEAK_ACCEL_FACTOR, LaneChangePath, apply_to_reference,
                                            duration_from_budget, in_lane_fraction, length_from_budget, path_curvature_over_horizon)

W = 3.6
A_BUDGET = 0.10 * G_MPS2


def _path(y0=1.8, y1=-1.8, v_d=12.0, u0=100.0):
    L = length_from_budget(W, A_BUDGET, v_d)
    return LaneChangePath.minimum_jerk(u0, y0, y1, L, 1, 0, design_speed_mps=v_d, t0=10.0), L


class TestQuintic:
    def test_minimum_jerk_boundary_conditions(self):
        p, L = _path()
        assert p.offset(100.0) == pytest.approx(1.8) and p.offset(100.0 + L) == pytest.approx(-1.8)
        assert p.slope(100.0 + 1e-9) == pytest.approx(0.0, abs=1e-9) and p.slope_rate(100.0 + 1e-9) == pytest.approx(0.0, abs=1e-7)
        assert p.slope(100.0 + L - 1e-9) == pytest.approx(0.0, abs=1e-7) and p.slope_rate(100.0 + L - 1e-9) == pytest.approx(0.0, abs=1e-5)
        assert p.offset(100.0 + L / 2) == pytest.approx(0.0, abs=1e-9)
        assert p.offset(50.0) == pytest.approx(1.8) and p.offset(500.0) == pytest.approx(-1.8)      # clamped outside
        assert not p.active(99.0) and p.active(100.0) and p.active(100.0 + L - 1e-6) and p.finished(100.0 + L)

    def test_duration_and_length_from_the_lateral_budget(self):
        T = duration_from_budget(W, A_BUDGET)
        assert T == pytest.approx(math.sqrt(MIN_JERK_PEAK_ACCEL_FACTOR * W / A_BUDGET), rel=1e-9) and 4.5 < T < 4.7      # 4.60 s at 0.10 g
        assert length_from_budget(W, A_BUDGET, 12.0) == pytest.approx(12.0 * T) and length_from_budget(W, A_BUDGET, 15.0) == pytest.approx(15.0 * T)
        assert math.isinf(duration_from_budget(W, 0.0)) and math.isinf(length_from_budget(W, -0.1, 12.0))
        # on an R500 arc at 12 m/s the road takes 0.288 m/s² → a slower (longer) change
        assert 5.3 < duration_from_budget(W, A_BUDGET - 12.0 ** 2 / 500.0) < 5.7

    def test_peak_lateral_accel_is_the_budget_at_the_design_speed_and_scales_with_v_squared(self):
        p, L = _path(v_d=12.0)
        us = np.linspace(p.u0, p.u0 + L, 4001)
        peak = max(abs(p.lateral_accel(u, 12.0)) for u in us)
        assert peak == pytest.approx(A_BUDGET, rel=2e-3)                                   # the design point
        assert p.peak_lateral_accel() == pytest.approx(peak, rel=2e-3) and p.duration_s == pytest.approx(duration_from_budget(W, A_BUDGET))
        assert max(abs(p.lateral_accel(u, 6.0)) for u in us) == pytest.approx(A_BUDGET / 4.0, rel=2e-3)   # a car at half speed: a quarter
        assert MIN_JERK_PEAK_ACCEL_FACTOR == pytest.approx(10.0 / math.sqrt(3.0))

    def test_heading_and_curvature_are_geometry_not_speed(self):
        """The defect of the time-parameterised first build: atan(ẏ/v) grew as the car braked. A geometric path is the same at any speed."""
        p, L = _path()
        for u in (p.u0 + 0.2 * L, p.u0 + 0.5 * L, p.u0 + 0.8 * L):
            assert p.heading_rad(u) == p.heading_rad(u, 15.0) == p.heading_rad(u, 5.0)
            assert p.curvature(u) == p.curvature(u, 15.0) == p.curvature(u, 5.0)

    def test_matched_state_reversal_is_continuous(self):
        p, L = _path(y0=0.0, y1=W, v_d=12.0)
        u_ab = p.u0 + 0.3 * L
        back = p.reversed_from(u_ab, 0.0, 0.6 * L, 0, t=12.0)
        assert back.offset(u_ab) == pytest.approx(p.offset(u_ab), abs=1e-9)
        assert back.slope(u_ab + 1e-9) == pytest.approx(p.slope(u_ab), abs=1e-7)
        assert back.slope_rate(u_ab + 1e-9) == pytest.approx(p.slope_rate(u_ab), abs=1e-6)
        assert back.offset(u_ab + 0.6 * L) == pytest.approx(0.0, abs=1e-9) and back.slope(u_ab + 0.6 * L - 1e-9) == pytest.approx(0.0, abs=1e-6)


class TestInLaneFraction:
    """T-LC-IN-LANE-FRACTION (2026-11-26): the fraction of a minimum-jerk change's LENGTH at which the body is wholly inside the target lane —
    the centre within W/2 − b/2 of the target centre. The planner's in-time guard carried it as a constant (0.58) whose comment named another
    point of the curve; it is derived from the lane and body widths and checked here against the path it describes."""

    def test_the_point_is_where_the_body_edge_meets_the_lane_line_on_the_path_itself(self):
        p, L = _path()                                                              # 1.8 → −1.8: one 3.6 m lane to the left
        for body in (1.8, 1.9, 0.0):
            tau = in_lane_fraction(W, body)
            assert abs(p.offset(100.0 + tau * L) - (-1.8)) == pytest.approx(W / 2.0 - body / 2.0, abs=1e-6)
        assert in_lane_fraction(W, 1.8) == pytest.approx(0.6406, abs=1e-4)          # the scorer's body (EGO_HALF_WIDTH_M 0.9): 75 % of the offset done
        assert in_lane_fraction(W, 1.9) == pytest.approx(0.6494, abs=1e-4)          # the planner's (safety.car_width)

    def test_it_solves_the_progress_the_geometry_asks_for(self):
        for lane, body in ((3.6, 1.8), (3.6, 1.9), (3.0, 1.9), (3.7, 1.9)):
            tau = in_lane_fraction(lane, body)
            assert 10.0 * tau ** 3 - 15.0 * tau ** 4 + 6.0 * tau ** 5 == pytest.approx(0.5 + 0.5 * body / lane, abs=1e-9)

    def test_monotone_in_the_body_width_and_clamped(self):
        taus = [in_lane_fraction(W, b) for b in (0.0, 0.9, 1.8, 1.9, 2.5, 3.5)]
        assert all(a < b for a, b in zip(taus, taus[1:]))
        assert in_lane_fraction(W, 0.0) == pytest.approx(0.5, abs=1e-9) == in_lane_fraction(W, -1.0)    # a point is in the lane as it crosses the line
        assert in_lane_fraction(W, 4.0) == pytest.approx(1.0, abs=1e-4)                                # a body wider than the lane is never wholly inside
        assert in_lane_fraction(0.0, 1.9) == pytest.approx(1.0, abs=1e-4)                              # … and a degenerate lane width does not divide by zero


class TestSigns:
    """Road frame +right. A change to the RIGHT (y increasing) heads right (+) and curves right first (κ < 0, +left convention), then
    left to straighten out (κ > 0). A change to the LEFT is the exact mirror."""

    def test_heading_and_curvature_signs_mirror(self):
        L = length_from_budget(W, A_BUDGET, 12.0)
        right = LaneChangePath.minimum_jerk(0.0, 0.0, +W, L, 0, 1, design_speed_mps=12.0)
        left = LaneChangePath.minimum_jerk(0.0, 0.0, -W, L, 1, 0, design_speed_mps=12.0)
        assert right.heading_rad(L / 2) > 0.0 and left.heading_rad(L / 2) == pytest.approx(-right.heading_rad(L / 2))
        assert right.curvature(0.2 * L) < 0.0 and right.curvature(0.8 * L) > 0.0      # right then left
        assert left.curvature(0.2 * L) == pytest.approx(-right.curvature(0.2 * L))
        # magnitudes: peak slope 1.875·w/L; peak κ ≈ 5.77·w/L² (small slopes)
        assert abs(right.heading_rad(L / 2)) == pytest.approx(math.atan(1.875 * W / L), rel=1e-3)
        assert max(abs(right.curvature(u)) for u in np.linspace(0, L, 800)) == pytest.approx(MIN_JERK_PEAK_ACCEL_FACTOR * W / L ** 2, rel=2e-2)

    def test_apply_adds_the_path_curvature_to_the_at_car_and_horizon_feeds(self):
        L = length_from_budget(W, A_BUDGET, 12.0)
        p = LaneChangePath.minimum_jerk(0.0, 0.0, +W, L, 0, 1, design_speed_mps=12.0)
        ref = {"curvature": 0.002, "curvature_horizon_signed": [0.002] * 5, "curvature_horizon_distances": [0.0, 12.0, 24.0, 36.0, 48.0]}
        k = apply_to_reference(ref, p, 0.2 * L)
        assert k == pytest.approx(p.curvature(0.2 * L)) and ref["curvature"] == pytest.approx(0.002 + k)
        exp = path_curvature_over_horizon(p, 0.2 * L, ref["curvature_horizon_distances"])
        assert ref["curvature_horizon_signed"] == pytest.approx([0.002 + e for e in exp])
        assert exp[0] == pytest.approx(k) and exp[1] == pytest.approx(p.curvature(0.2 * L + 12.0))   # 12 m ahead = 12 m further along

    def test_idle_path_is_the_identity(self):
        L = length_from_budget(W, A_BUDGET, 12.0)
        p = LaneChangePath.minimum_jerk(100.0, 0.0, W, L, 0, 1, design_speed_mps=12.0)
        ref = {"curvature": 0.002, "curvature_horizon_signed": [0.002, 0.002], "curvature_horizon_distances": [0.0, 10.0]}
        assert apply_to_reference(ref, p, 90.0) == 0.0 and ref["curvature"] == 0.002 and ref["curvature_horizon_signed"] == [0.002, 0.002]
        assert apply_to_reference(ref, None, 120.0) == 0.0
        assert apply_to_reference(ref, p, 100.0 + L + 5.0) == 0.0 and p.offset(100.0 + L + 5.0) == pytest.approx(W)


class TestOrchestratorSites:
    """Every lateral writer reads the one path: the lane reference (offset), both heading helpers (heading) and the two curvature feeds."""

    VSD = {"roadFrameLateralOffset": 1.74, "groundTruthEgoLaneIndex": 1, "groundTruthSelectedLaneIndex": 1,
           "groundTruthEgoLaneCenterOffsetRoadFrame": 1.8, "groundTruthSelectedLaneCenterOffsetRoadFrame": 1.8,
           "groundTruthSelectedLaneCrossTrackRoadFrameAtCar": -0.06, "unityTime": 12.0, "speed": 12.0}

    def test_reference_helper_follows_the_path_while_active_and_is_bit_exact_when_idle(self):
        OWNER = next(c for c in vars(orch).values() if isinstance(c, type) and "_lane_reference_cross_track" in vars(c))
        ns = SimpleNamespace(config={"trajectory": {"lane_reference_source": "lane_model"}})
        assert OWNER._lane_reference_cross_track(ns, self.VSD) == pytest.approx(-0.06, abs=1e-9) and ns._lane_reference_source_used == "lane_model"
        assert ns._lane_reference_offset_used == pytest.approx(1.8)
        path, L = _path(u0=100.0)
        ns = SimpleNamespace(config={"trajectory": {"lane_reference_source": "lane_model"}}, _lane_change_path=path, _lane_target_index=0,
                             _lane_change_u=100.0 + 0.4 * L, _lane_change_u_time=12.0)
        v = OWNER._lane_reference_cross_track(ns, self.VSD)
        assert ns._lane_reference_source_used == "lane_change_profile"
        assert v == pytest.approx(1.74 - path.offset(100.0 + 0.4 * L), abs=1e-9) and ns._lane_reference_offset_used == pytest.approx(path.offset(100.0 + 0.4 * L))
        # a fresher state (the inter-frame writer) extrapolates the station by speed × elapsed time
        v2 = OWNER._lane_reference_cross_track(ns, dict(self.VSD, unityTime=12.1))
        assert v2 == pytest.approx(1.74 - path.offset(100.0 + 0.4 * L + 1.2), abs=1e-9)
        ns._lane_change_u = 100.0 + L + 1.0
        assert OWNER._lane_reference_cross_track(ns, self.VSD) == pytest.approx(1.74 + 1.8, abs=1e-9) and ns._lane_reference_source_used == "lane_model"

    def test_heading_helper_subtracts_the_path_heading(self):
        OWNER = next(c for c in vars(orch).values() if isinstance(c, type) and "_lmpc_heading_error_rad" in vars(c))
        path, L = _path(u0=100.0)
        vsd = {"headingDeltaDeg": 1.0, "courseDeltaDeg": 1.0, "unityTime": 12.0, "speed": 12.0, "groundTruthPathCurvature": 0.0}
        cfg = {"trajectory": {"mpc": {"mpc_heading_error_source": "body"}}}
        idle = OWNER._lmpc_heading_error_rad(SimpleNamespace(config=cfg), vsd, 12.0)
        ns = SimpleNamespace(config=cfg, _lane_change_path=path, _lane_change_u=100.0 + 0.5 * L, _lane_change_u_time=12.0)
        active = OWNER._lmpc_heading_error_rad(ns, vsd, 12.0)
        assert idle == pytest.approx(math.radians(1.0))
        h = path.heading_rad(100.0 + 0.5 * L)
        assert h < 0.0 and active == pytest.approx(math.radians(1.0) - h)          # a leftward path heads left; the error is relative to it

    def test_every_reference_site_reads_the_path(self):
        src = inspect.getsource(orch)
        assert "_y_path = _lane_change_path_offset(getattr(self, '_lane_change_path', None), vehicle_state_dict, _lane_change_station(self, vehicle_state_dict))" in src
        assert src.count("_lane_change_path_heading_rad(getattr(self, '_lane_change_path', None), vehicle_state_dict,") >= 2   # LMPC helper + camera gt_heading
        assert "self._lane_change_kappa_ref = (_lc_apply(reference_point, getattr(self, '_lane_change_path', None), _lc_u)" in src   # camera κ + horizon
        assert "_lane_change_path_curvature(getattr(self, '_lane_change_path', None), vehicle_state_dict, _lane_change_station(self, vehicle_state_dict))" in src   # inter-frame κ
        assert "self._pf_plan_lane_change(traj, gov, gated, vehicle_state_dict, fv)" in src


def test_no_module_level_definition_follows_the_main_guard():
    """start_av_stack.sh runs av_stack/orchestrator.py as a SCRIPT: anything defined after `if __name__ == "__main__": main()` does not exist
    while main() runs (the first gate run crashed with NameError on `_lane_change_vsd_time`, 2026-11-12, while every import-based test passed)."""
    import ast
    tree = ast.parse(inspect.getsource(orch))
    guards = [i for i, n in enumerate(tree.body) if isinstance(n, ast.If) and ast.unparse(n.test) == "__name__ == '__main__'"]
    assert guards, "no main guard"
    after = [type(n).__name__ for n in tree.body[guards[-1] + 1:]]
    assert after == [], f"definitions after the main guard: {after}"
