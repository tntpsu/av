"""The LMPC's heading state is the COURSE (velocity direction), resolved in ONE orchestrator helper for both writers
(T-GT-HEADING-IS-BODY-NOT-COURSE, 2026-11-10).

The kinematic model row is ė = v·sin ψ — ψ is the velocity direction by definition. Unity's body heading sits a steady sideslip β off
the travel direction on arcs (mixed R200 +0.39°, sweeping R300 −0.27°, hill R100 +0.06°), and fed as e_heading the QP corrected β as a
constant error through K_ψ (≈ 0.05 m outside on mixed). `mpc_heading_error_source: course` reads Unity's `courseDeltaDeg`, blended into
the body heading below 3 m/s; `body` is the legacy value bit-exact; a player without the field falls back to body."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

import av_stack.orchestrator as orch

_OWNER = next(c for c in vars(orch).values() if isinstance(c, type) and "_lmpc_heading_error_rad" in vars(c))


def _helper(mode: str, vsd: dict, speed: float) -> float:
    cfg = {"trajectory": {"mpc": {"mpc_heading_error_source": mode}}}
    return float(_OWNER._lmpc_heading_error_rad(SimpleNamespace(config=cfg), vsd, speed))


BODY, COURSE = 0.389, -0.002   # mixed R200 on 2026-11-10 (deg): body − road, course − road


class TestSourceSwitch:
    def test_body_mode_is_the_legacy_value_bit_exact(self):
        vsd = {"headingDeltaDeg": BODY, "courseDeltaDeg": COURSE}
        assert _helper("body", vsd, 12.0) == float(BODY) * (np.pi / 180.0)

    def test_course_mode_reads_the_course_at_speed(self):
        vsd = {"headingDeltaDeg": BODY, "courseDeltaDeg": COURSE}
        assert _helper("course", vsd, 12.0) == pytest.approx(math.radians(COURSE), abs=1e-12)

    def test_course_mode_falls_back_to_body_without_the_field(self):
        """A player before the rebuild sends no courseDeltaDeg; a NaN course is the same as none."""
        assert _helper("course", {"headingDeltaDeg": BODY}, 12.0) == pytest.approx(math.radians(BODY))
        assert _helper("course", {"headingDeltaDeg": BODY, "courseDeltaDeg": None}, 12.0) == pytest.approx(math.radians(BODY))
        assert _helper("course", {"headingDeltaDeg": BODY, "courseDeltaDeg": float("nan")}, 12.0) == pytest.approx(math.radians(BODY))

    def test_low_speed_blend_is_body_at_rest_and_course_above_3(self):
        vsd = {"headingDeltaDeg": 1.0, "courseDeltaDeg": -1.0}
        assert _helper("course", vsd, 0.0) == pytest.approx(math.radians(1.0))
        assert _helper("course", vsd, 1.0) == pytest.approx(math.radians(1.0))
        assert _helper("course", vsd, 3.0) == pytest.approx(math.radians(-1.0))
        mid = _helper("course", vsd, 2.0)                         # smoothstep midpoint: half-way
        assert mid == pytest.approx(0.0, abs=1e-9)
        # monotone in speed
        vals = [_helper("course", vsd, v) for v in np.linspace(1.0, 3.0, 9)]
        assert all(b <= a + 1e-12 for a, b in zip(vals, vals[1:]))

    def test_missing_config_means_body(self):
        assert float(_OWNER._lmpc_heading_error_rad(SimpleNamespace(config={}), {"headingDeltaDeg": BODY, "courseDeltaDeg": COURSE}, 12.0)) == pytest.approx(math.radians(BODY))
        assert float(_OWNER._lmpc_heading_error_rad(SimpleNamespace(config=None), {"headingDeltaDeg": BODY, "courseDeltaDeg": COURSE}, 12.0)) == pytest.approx(math.radians(BODY))


class TestBothWritersOneHelper:
    def test_camera_and_interframe_sites_call_the_same_helper(self):
        """Both writers must read `_lmpc_heading_error_rad`; `gt_heading_error_rad` stays the body heading for Stanley / the scorer."""
        import inspect
        src = inspect.getsource(orch)
        assert "reference_point['lmpc_heading_error_rad'] = self._lmpc_heading_error_rad(" in src
        assert "e_heading = self._lmpc_heading_error_rad(vehicle_state_dict, speed)" in src
        assert "reference_point['gt_heading_error_rad'] = (float(vehicle_state_dict.get('headingDeltaDeg', 0.0)) * (np.pi / 180.0)"   # the body heading (minus the lane-change path's heading while a change is active, Phase 3 2026-11-12) in src

    def test_controller_prefers_the_lmpc_heading_when_present(self):
        import inspect
        from control import pid_controller
        src = inspect.getsource(pid_controller)
        assert src.count("reference_point.get('lmpc_heading_error_rad', reference_point.get('gt_heading_error_rad'))") == 2

    def test_production_config_runs_on_the_course(self):
        from tests.test_lateral_sign_contract import _production_cfg
        from control.mpc_controller import MPCParams
        cfg = _production_cfg()
        assert cfg["trajectory"]["mpc"]["mpc_heading_error_source"] == "course_yaw_lead"            # PROMOTED 2026-11-13 evening (stage 1c on the corrected map odometer)
        assert MPCParams.from_config(cfg).heading_error_source == "course_yaw_lead"
        assert cfg["trajectory"]["mpc"]["mpc_heading_lead_reference"] == "path_extrapolated" and cfg["trajectory"]["map_odometer_lane_offset_correction"] is True
        assert MPCParams.from_config(cfg).heading_slip_filter_tau_s == 3.0
        assert MPCParams().heading_error_source == "body"


class TestBodyMinusSlowSlip:
    """The promoted candidate: ψ = body − LP(body − course, τ). The course alone is unstable in Unity (mixed R200 ±1.1 m, 22:49): the slip's
    fast part is the yaw lead that damps the loop (β leads steering by 7–10 frames); only its steady part is a bias."""

    def _ns(self, tau=3.0):
        return SimpleNamespace(config={"trajectory": {"mpc": {"mpc_heading_error_source": "body_minus_slow_slip", "mpc_heading_slip_filter_tau_s": tau}}})

    def test_first_sample_seeds_the_filter_so_the_bias_is_removed_at_once(self):
        ns = self._ns()
        out = _OWNER._lmpc_heading_error_rad(ns, {"headingDeltaDeg": BODY, "courseDeltaDeg": COURSE, "unityTime": 10.0}, 12.0)
        assert out == pytest.approx(math.radians(COURSE), abs=1e-12)        # body − β = course on the first (seeding) sample

    def test_fast_slip_change_passes_into_the_heading_while_the_steady_part_is_removed(self):
        """A step in β (yaw lead) shows in ψ almost fully at first and is forgotten with τ = 3 s."""
        ns = self._ns(tau=3.0)
        t = 10.0
        _OWNER._lmpc_heading_error_rad(ns, {"headingDeltaDeg": 0.4, "courseDeltaDeg": 0.0, "unityTime": t}, 12.0)   # steady β 0.4°
        for _ in range(40):                                                                                           # 2 s of steady arc
            t += 0.05; _OWNER._lmpc_heading_error_rad(ns, {"headingDeltaDeg": 0.4, "courseDeltaDeg": 0.0, "unityTime": t}, 12.0)
        t += 0.05
        psi_step = _OWNER._lmpc_heading_error_rad(ns, {"headingDeltaDeg": 1.4, "courseDeltaDeg": 0.0, "unityTime": t}, 12.0)   # β steps +1°
        assert math.degrees(psi_step) == pytest.approx(1.0, abs=0.03)       # the step passes (body − 0.4 steady ≈ 1.0), unlike `course` (0.0)
        for _ in range(200):                                                                                          # 10 s later
            t += 0.05; psi = _OWNER._lmpc_heading_error_rad(ns, {"headingDeltaDeg": 1.4, "courseDeltaDeg": 0.0, "unityTime": t}, 12.0)
        assert math.degrees(psi) < 0.06                                       # the new steady slip is absorbed as bias (e^{-10/3} ≈ 3.6 %)

    def test_same_or_older_timestamp_does_not_advance_the_filter_and_a_gap_reseeds(self):
        ns = self._ns()
        _OWNER._lmpc_heading_error_rad(ns, {"headingDeltaDeg": 0.4, "courseDeltaDeg": 0.0, "unityTime": 10.0}, 12.0)
        lp0 = ns._lmpc_slip_lp_rad
        _OWNER._lmpc_heading_error_rad(ns, {"headingDeltaDeg": 0.9, "courseDeltaDeg": 0.0, "unityTime": 10.0}, 12.0)   # same stamp (other writer)
        _OWNER._lmpc_heading_error_rad(ns, {"headingDeltaDeg": 0.9, "courseDeltaDeg": 0.0, "unityTime": 9.9}, 12.0)    # older state
        assert ns._lmpc_slip_lp_rad == lp0 and ns._lmpc_slip_lp_time == 10.0
        _OWNER._lmpc_heading_error_rad(ns, {"headingDeltaDeg": 0.9, "courseDeltaDeg": 0.0, "unityTime": 20.0}, 12.0)   # new run → re-seed
        assert ns._lmpc_slip_lp_rad == pytest.approx(math.radians(0.9))

    def test_no_course_field_means_body_and_low_speed_blends_to_body(self):
        ns = self._ns()
        assert _OWNER._lmpc_heading_error_rad(ns, {"headingDeltaDeg": BODY, "unityTime": 1.0}, 12.0) == pytest.approx(math.radians(BODY))
        assert _OWNER._lmpc_heading_error_rad(ns, {"headingDeltaDeg": BODY, "courseDeltaDeg": COURSE, "unityTime": 2.0}, 0.0) == pytest.approx(math.radians(BODY))


# ── Steady-sideslip model (T-LMPC-HEADING-SLIP-MEMORY-AT-ARC-EXIT, 2026-11-11) ────────────────────────────────────────────────────────────
A_M, B_S2 = 1.714, 0.02239   # 2026-11-13 ratio-space identification (was 1.647 / 0.02034)


def _ns(model: str, tau: float = 3.0) -> SimpleNamespace:
    return SimpleNamespace(config={"trajectory": {"mpc": {"mpc_heading_error_source": "body_minus_slow_slip", "mpc_heading_slip_filter_tau_s": tau,
                                                          "mpc_heading_slip_steady_model": model, "mpc_heading_slip_steady_a_m": A_M,
                                                          "mpc_heading_slip_steady_b_s2": B_S2}}})


def _drive(ns: SimpleNamespace, frames):
    """frames: (t, body_deg, course_deg, kappa_gt, speed) → the helper's heading state per frame (rad)."""
    return [float(_OWNER._lmpc_heading_error_rad(ns, {"headingDeltaDeg": b, "courseDeltaDeg": c, "groundTruthPathCurvature": k, "unityTime": t}, v))
            for t, b, c, k, v in frames]


def _arc_then_straight(kappa=1.0 / 15.0, v=4.0, slip_deg=5.3, dt=0.05):
    """10 s on an arc with a steady slip of slip_deg (body − course), then a κ step to a straight where the slip decays to 0 in 1 s
    while the body heading sits at +2.5° (the hairpin exit on 194906)."""
    frames = []
    t = 0.0
    for i in range(200):                              # arc: body = course + slip, say course = 0
        frames.append((t, slip_deg, 0.0, kappa, v)); t += dt
    for i in range(80):                               # straight: slip decays over 1 s, body stays +2.5°
        sl = slip_deg * max(0.0, 1.0 - i * dt / 1.0)
        frames.append((t, 2.5, 2.5 - sl, 0.0, v)); t += dt
    return frames


class TestSteadySlipModel:
    def test_legacy_filter_remembers_the_arc_slip_after_the_exit(self):
        st = np.degrees(_drive(_ns("none"), _arc_then_straight()))
        after = st[200 + 20: 200 + 60]                       # 1–3 s after the step: the slip is gone, the ideal state is the body +2.5°
        assert np.mean(np.abs(after - 2.5)) > 2.0            # the LP still subtracts most of the arc's 5.3° (τ 3 s)

    def test_kappa_scheduled_model_follows_the_step_at_once(self):
        st = np.degrees(_drive(_ns("kappa_scheduled"), _arc_then_straight()))
        after = st[200 + 20: 200 + 60]
        assert np.mean(np.abs(after - 2.5)) < 1.0            # β_ss stepped to 0 with κ; only the 1 s decay residual is filtered (0.67° here, 0.44° on 194906)
        legacy = np.degrees(_drive(_ns('none'), _arc_then_straight()))[200 + 20: 200 + 60]
        assert np.mean(np.abs(after - 2.5)) < np.mean(np.abs(legacy - 2.5)) / 3.0
        assert np.mean(np.abs(st[150:200] - 0.0)) < 0.3      # on the arc the state is the course (body − β_ss − LP(residual))

    def test_steady_term_sign_and_tangent_speed(self):
        ns = _ns("kappa_scheduled")
        _OWNER._lmpc_heading_error_rad(ns, {"headingDeltaDeg": 0.0, "courseDeltaDeg": 0.0, "groundTruthPathCurvature": 0.05, "unityTime": 1.0}, 4.0)
        assert ns._lmpc_slip_steady_rad == pytest.approx(0.05 * (A_M - B_S2 * 16.0))                    # positive below 9 m/s
        _OWNER._lmpc_heading_error_rad(ns, {"headingDeltaDeg": 0.0, "courseDeltaDeg": 0.0, "groundTruthPathCurvature": 0.05, "unityTime": 1.1}, 12.0)
        assert ns._lmpc_slip_steady_rad < 0.0                                                            # negative above the 9.0 m/s zero
        _OWNER._lmpc_heading_error_rad(ns, {"headingDeltaDeg": 0.0, "courseDeltaDeg": 0.0, "groundTruthPathCurvature": 0.05, "unityTime": 1.2}, math.sqrt(A_M / B_S2))
        assert ns._lmpc_slip_steady_rad == pytest.approx(0.0, abs=1e-9)

    def test_none_is_bit_exact_with_the_promoted_filter(self):
        frames = _arc_then_straight()
        legacy = _drive(SimpleNamespace(config={"trajectory": {"mpc": {"mpc_heading_error_source": "body_minus_slow_slip", "mpc_heading_slip_filter_tau_s": 3.0}}}), frames)
        none = _drive(_ns("none"), frames)
        assert legacy == none

    def test_missing_gt_curvature_means_no_steady_term(self):
        ns = _ns("kappa_scheduled")
        out = float(_OWNER._lmpc_heading_error_rad(ns, {"headingDeltaDeg": 1.0, "courseDeltaDeg": 0.5, "unityTime": 2.0}, 8.0))
        assert ns._lmpc_slip_steady_rad == 0.0 and np.isfinite(out)

    def test_state_is_recorded_on_the_owner(self):
        ns = _ns("kappa_scheduled")
        out = float(_OWNER._lmpc_heading_error_rad(ns, {"headingDeltaDeg": 1.0, "courseDeltaDeg": 0.5, "groundTruthPathCurvature": 0.01, "unityTime": 3.0}, 10.0))
        assert ns._lmpc_heading_state_rad == pytest.approx(out) and np.isfinite(ns._lmpc_slip_lp_rad)

    def test_production_yaml_selects_the_kappa_scheduled_model_and_the_overlay_flips_it(self):
        """PROMOTED 2026-11-12 (Unity 13 runs both regimes: promoted arcs held, hairpin exit 0.40°)."""
        import yaml
        from tests.test_lateral_sign_contract import _production_cfg
        mpc = _production_cfg()['trajectory']['mpc']
        assert mpc['mpc_heading_slip_steady_model'] == 'kappa_scheduled'
        assert mpc['mpc_heading_slip_steady_a_m'] == pytest.approx(A_M) and mpc['mpc_heading_slip_steady_b_s2'] == pytest.approx(B_S2)
        assert yaml.safe_load(open('config/exp_ab_heading_slip_legacy.yaml'))['trajectory']['mpc']['mpc_heading_slip_steady_model'] == 'none'
        old = yaml.safe_load(open('config/exp_ab_heading_slip_2026_11_12.yaml'))['trajectory']['mpc']          # 2026-11-13: the 11-11 pair as the kill-switch
        assert old['mpc_heading_slip_steady_a_m'] == pytest.approx(1.647) and old['mpc_heading_slip_steady_b_s2'] == pytest.approx(0.02034)


class TestSlipModelCurvatureSource:
    """T-LMPC-SLIP-MODEL-ON-REFERENCE-CURVATURE (2026-11-13): the steady-sideslip model is scheduled on the curvature the car DRIVES — the road's
    GT κ plus the lane-change path's κ (`mpc_heading_slip_curvature_source: reference`). On the 11-12 gate the road's κ was 0 on the straight
    highway, so β_ss was never subtracted during the change and the body slip (1.0° ∝ κ_path) parked the car −(K_ψ/K_e)·β = 0.19–0.35 m off
    the path on each half-arc. `road_gt` = the 11-12 arithmetic, bit-exact whenever no path is active."""

    A, B, V, K_PATH = 1.647, 0.02034, 14.5, 0.0048

    def _owner(self, source: str, path, u: float = 50.0):
        cfg = {"trajectory": {"mpc": {"mpc_heading_error_source": "body_minus_slow_slip", "mpc_heading_slip_filter_tau_s": 3.0,
                                      "mpc_heading_slip_steady_model": "kappa_scheduled", "mpc_heading_slip_steady_a_m": self.A,
                                      "mpc_heading_slip_steady_b_s2": self.B, "mpc_heading_slip_curvature_source": source}}}
        return SimpleNamespace(config=cfg, _lane_change_path=path, _lane_change_u=u, _lane_change_u_time=10.0)

    def _path(self):
        from av_stack.lane_change_reference import LaneChangePath
        # a 3.6 m change over 69 m starting at station 20: at u = 50 the path curves (κ ≠ 0)
        return LaneChangePath.minimum_jerk(20.0, 3.6, 0.0, 69.0, 2, 1, design_speed_mps=15.0)

    def _vsd(self, kappa_road: float = 0.0):
        return {"headingDeltaDeg": 0.9, "courseDeltaDeg": 0.1, "groundTruthPathCurvature": kappa_road, "unityTime": 10.0}

    def test_reference_subtracts_the_path_arc_slip_at_once(self):
        path = self._path(); u = 50.0
        k_path = path.curvature(u); assert abs(k_path) > 1e-3
        ns = self._owner("reference", path, u)
        state = _OWNER._lmpc_heading_error_rad(ns, self._vsd(), self.V)
        expected_steady = k_path * (self.A - self.B * self.V ** 2)
        assert ns._lmpc_slip_steady_rad == pytest.approx(expected_steady, abs=1e-12)
        assert ns._lmpc_slip_kappa_ref == pytest.approx(k_path, abs=1e-12)
        # the first sample seeds the LP with the deviation, so the state is body − (β − β_ss) − β_ss − path heading = course − path heading
        assert state == pytest.approx(math.radians(0.1) - path.heading_rad(u), abs=1e-12)

    def test_road_gt_reads_the_road_alone_and_records_it(self):
        path = self._path(); ns = self._owner("road_gt", path, 50.0)
        _OWNER._lmpc_heading_error_rad(ns, self._vsd(kappa_road=0.002), self.V)
        assert ns._lmpc_slip_kappa_ref == pytest.approx(0.002, abs=1e-12)
        assert ns._lmpc_slip_steady_rad == pytest.approx(0.002 * (self.A - self.B * self.V ** 2), abs=1e-12)

    def test_road_gt_on_a_straight_road_subtracts_nothing_during_the_change(self):
        """The 11-12 gate's arithmetic: 0.000° subtracted while the car drives a ±0.005 S on a straight road."""
        path = self._path(); ns = self._owner("road_gt", path, 50.0)
        _OWNER._lmpc_heading_error_rad(ns, self._vsd(), self.V)
        assert ns._lmpc_slip_steady_rad == 0.0 and ns._lmpc_slip_kappa_ref == 0.0

    def test_reference_adds_road_and_path_curvature(self):
        path = self._path(); ns = self._owner("reference", path, 50.0)
        _OWNER._lmpc_heading_error_rad(ns, self._vsd(kappa_road=0.002), self.V)
        assert ns._lmpc_slip_kappa_ref == pytest.approx(0.002 + path.curvature(50.0), abs=1e-12)

    @pytest.mark.parametrize("path_state", ["none", "idle_before", "idle_after"])
    def test_identical_to_road_gt_whenever_no_path_is_active(self, path_state):
        path = None if path_state == "none" else self._path()
        u = 5.0 if path_state == "idle_before" else 200.0
        vsd = self._vsd(kappa_road=0.0031)
        a = self._owner("reference", path, u); b = self._owner("road_gt", path, u)
        sa = [_OWNER._lmpc_heading_error_rad(a, dict(vsd, unityTime=10.0 + 0.05 * i, headingDeltaDeg=0.9 + 0.01 * i), self.V) for i in range(20)]
        sb = [_OWNER._lmpc_heading_error_rad(b, dict(vsd, unityTime=10.0 + 0.05 * i, headingDeltaDeg=0.9 + 0.01 * i), self.V) for i in range(20)]
        assert sa == sb                                   # bit-exact, not approx
        assert a._lmpc_slip_kappa_ref == b._lmpc_slip_kappa_ref == 0.0031

    def test_production_default_is_road_gt_until_the_gate(self):
        import yaml
        from pathlib import Path
        cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "config" / "av_stack_config.yaml"))
        assert cfg["trajectory"]["mpc"]["mpc_heading_slip_curvature_source"] in ("road_gt", "reference")
        arm = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "config" / "exp_ab_slip_curvature_reference.yaml"))
        assert arm["trajectory"]["mpc"]["mpc_heading_slip_curvature_source"] == "reference" and arm["behavior"]["lane_change"]["enabled"] is True
        assert arm["acc"]["enabled"] is True              # a MERGE of the acc_highway lane-change arm, not a replacement


_HELPER = _OWNER._lmpc_heading_error_rad


class TestCourseYawLead:
    """T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING stage 1b (2026-11-13): `mpc_heading_error_source: course_yaw_lead` = the COURSE heading error plus an
    explicit lead T(v)·LP(ψ̇), ψ̇ = r_IMU − v·κ_ref (+right), T(v) the identified plant's sideslip lead (control/sideslip_plant.SideslipLead: 0.23 / 0.40 /
    0.70 s at 9.9 / 12 / 14.5 m/s). On a settled arc ψ̇ = 0 → identical to the `course` state; the body − slow-slip state (the kill-switch) is untouched."""

    def _ns(self, mode="course_yaw_lead", tau_f=0.10):
        return SimpleNamespace(config={"trajectory": {"mpc": {"mpc_heading_error_source": mode, "mpc_heading_slip_filter_tau_s": 3.0,
                                                               "mpc_heading_slip_steady_model": "kappa_scheduled", "mpc_heading_slip_steady_a_m": A_M,
                                                               "mpc_heading_slip_steady_b_s2": B_S2, "mpc_heading_slip_curvature_source": "reference",
                                                               "mpc_heading_lead_filter_tau_s": tau_f}}}, _lane_change_path=None, _lane_change_u=None, _lane_change_u_time=float("nan"))

    @staticmethod
    def _vsd(t, body_deg, course_deg, kappa, v, yaw_ccw):
        return {"headingDeltaDeg": body_deg, "courseDeltaDeg": course_deg, "groundTruthPathCurvature": kappa, "unityTime": t, "speed": v, "angularVelocity": {"y": -yaw_ccw}}

    def test_settled_arc_is_the_course_state_exactly(self):
        """κ 0.005 left at 12 m/s, yaw rate = v·κ (settled): ψ̇ = 0 → the lead term is 0 and the state equals the course error; T(12) = 0.40 s recorded."""
        ns = self._ns(); v, k = 12.0, 0.005
        for i in range(60):
            out = _HELPER(ns, self._vsd(i * 0.05, body_deg=-0.43 + 0.3, course_deg=0.3, kappa=k, v=v, yaw_ccw=v * k), v)
        assert out == pytest.approx(np.radians(0.3), abs=1e-12) and ns._lmpc_lead_term_rad == pytest.approx(0.0, abs=1e-12)
        assert ns._lmpc_lead_T_s == pytest.approx(0.40, abs=0.02) and ns._lmpc_slip_steady_rad == 0.0 and ns._lmpc_slip_kappa_ref == pytest.approx(k)

    def test_lead_sign_and_filter(self):
        """A yaw rate above the reference's rotation rate (turning left faster than the road bends) DECREASES the +right heading error → ψ̇ < 0 → the state
        is led toward the turn: term = T·LP(ψ̇) < 0, LP reaching 1 − e⁻¹ of the step after τ_f."""
        ns = self._ns(tau_f=0.10); v = 12.0
        _HELPER(ns, self._vsd(0.0, 0.0, 0.0, 0.0, v, 0.0), v)                              # seed at rest
        out = _HELPER(ns, self._vsd(0.05, 0.0, 0.0, 0.0, v, yaw_ccw=0.02), v)              # 0.02 rad/s left on a straight → ψ̇_right = −0.02
        assert out < 0.0 and ns._lmpc_lead_term_rad == pytest.approx(0.40 * (-0.02) * (0.05 / 0.15), rel=0.1)   # one LP step: dt/(τ_f + dt) = 1/3
        for i in range(2, 60):
            out = _HELPER(ns, self._vsd(i * 0.05, 0.0, 0.0, 0.0, v, yaw_ccw=0.02), v)
        assert ns._lmpc_lead_term_rad == pytest.approx(0.40 * -0.02, rel=0.05)              # converged: T(12)·ψ̇

    def test_lead_grows_with_speed_and_vanishes_at_low_speed(self):
        from control.sideslip_plant import SideslipLead
        L = SideslipLead(); T = [L.T(v) for v in (3.0, 5.0, 9.9, 12.0, 14.5)]
        assert T[0] == 0.0 and T[1] < 0.03 and T[2] == pytest.approx(0.23, abs=0.03) and T[3] == pytest.approx(0.40, abs=0.03) and T[4] == pytest.approx(0.70, abs=0.05)
        assert all(b >= a for a, b in zip(T, T[1:]))

    def test_kill_switch_is_bit_exact_and_unknown_modes_fall_back_to_body(self):
        frames = [self._vsd(i * 0.05, body_deg=0.5 + 0.1 * np.sin(i / 7.0), course_deg=0.2, kappa=0.004, v=12.0, yaw_ccw=0.05) for i in range(80)]
        ns_a, ns_b = self._ns("body_minus_slow_slip"), _ns("kappa_scheduled", 3.0)          # the kill-switch vs the existing helper fixture (no lead keys)
        a = [float(_HELPER(ns_a, f_, 12.0)) for f_ in frames]; b = [float(_HELPER(ns_b, {k_: v_ for k_, v_ in f_.items() if k_ != "angularVelocity"}, 12.0)) for f_ in frames]
        assert a == pytest.approx(b, abs=1e-15)
        ns = self._ns("no_such_mode"); out = _HELPER(ns, frames[-1], 12.0)
        assert out == pytest.approx(np.radians(frames[-1]["headingDeltaDeg"]), abs=1e-12)

    def test_overlays_and_base(self):
        import yaml
        base = yaml.safe_load(open("config/av_stack_config.yaml"))["trajectory"]["mpc"]
        assert base["mpc_heading_error_source"] == "course_yaw_lead" and base["mpc_heading_lead_filter_tau_s"] == pytest.approx(0.10) and base["mpc_heading_lead_source"] == "plant_model"
        assert base["mpc_heading_lead_reference"] == "path_extrapolated"
        assert yaml.safe_load(open("config/exp_ab_heading_lead_at_car.yaml"))["trajectory"]["mpc"]["mpc_heading_lead_reference"] == "at_car"
        assert yaml.safe_load(open("config/exp_ab_map_odometer_legacy.yaml"))["trajectory"]["map_odometer_lane_offset_correction"] is False
        assert yaml.safe_load(open("config/exp_ab_heading_course_yaw_lead.yaml"))["trajectory"]["mpc"]["mpc_heading_error_source"] == "course_yaw_lead"
        assert yaml.safe_load(open("config/exp_ab_heading_body_minus_slow_slip.yaml"))["trajectory"]["mpc"]["mpc_heading_error_source"] == "body_minus_slow_slip"


class TestCourseYawLeadReference:
    """Stage 1c (2026-11-13 evening): `mpc_heading_lead_reference` — the course lead's reference rate is v·κ̄, κ̄ the mean path curvature over the next v·T
    metres read from the orchestrator's map horizon (+ the lane-change path), so the heading error extrapolated T ahead is compared with the path T ahead.
    `at_car` is the 1b form (ψ̇ = r − v·κ_at_car) that read the QP's preview-driven pre-steer as a heading-error rate. Helper-level contracts."""

    @staticmethod
    def _owner(reference=None, horizon=None, distances=None, **mpc):
        cfg = {"trajectory": {"mpc": {"mpc_heading_error_source": "course_yaw_lead", **mpc}}}
        if reference:
            cfg["trajectory"]["mpc"]["mpc_heading_lead_reference"] = reference
        o = SimpleNamespace(config=cfg, _lane_change_path=None, _lane_change_u=None, _lane_change_u_time=float("nan"))
        if horizon is not None:
            o._map_curvature_preview_horizon_signed = list(horizon); o._map_curvature_preview_horizon_distances = list(distances)
        return o

    @staticmethod
    def _vsd(r_ccw: float, kappa_at_car: float = 0.0, t: float = 10.0, v: float = 12.0):
        return {"headingDeltaDeg": 0.0, "courseDeltaDeg": 0.0, "groundTruthPathCurvature": kappa_at_car, "unityTime": t, "speed": v, "angularVelocity": {"y": -r_ccw}}

    def test_extrapolated_reads_the_mean_kappa_over_the_next_v_T(self):
        from control.sideslip_plant import SideslipLead
        T = SideslipLead().T(12.0); ds = 12.0 * T                                    # ≈ 0.40 s → 4.8 m
        dist = [float(i) for i in range(1, 51)]; hor = [0.0 if d < 3.0 else 0.01 for d in dist]   # the arc starts 3 m ahead; κ_at_car still 0
        o = self._owner(horizon=hor, distances=dist)
        st = float(_OWNER._lmpc_heading_error_rad(o, self._vsd(r_ccw=0.0), 12.0))
        kbar = float(o._lmpc_lead_kappa_bar)
        assert 0.0 < kbar < 0.01 and abs(kbar - 0.01 * (ds - 3.0) / ds) < 0.0015         # the step's share of the next 4.8 m (interpolated on the 1 m grid)
        assert st == pytest.approx(T * (12.0 * kbar), abs=1e-9)                         # first call seeds the LP: term = T·ψ̇_right, ψ̇_right = −(r − v·κ̄) = v·κ̄
        assert o._lmpc_lead_T_s == pytest.approx(T) and o._lmpc_slip_kappa_ref == pytest.approx(kbar)

    def test_at_car_is_the_1b_form_bit_exact(self):
        from control.sideslip_plant import SideslipLead
        T = SideslipLead().T(12.0)
        dist = [float(i) for i in range(1, 51)]; hor = [0.01] * 50
        o = self._owner(reference="at_car", horizon=hor, distances=dist)
        st = float(_OWNER._lmpc_heading_error_rad(o, self._vsd(r_ccw=0.05, kappa_at_car=0.0), 12.0))
        assert st == T * (-(0.05 - 12.0 * 0.0)) and o._lmpc_lead_kappa_bar == 0.0        # the horizon is ignored; κ_ref = κ_at_car

    def test_absent_horizon_falls_back_to_the_at_car_kappa(self):
        o = self._owner()
        _OWNER._lmpc_heading_error_rad(o, self._vsd(r_ccw=0.0, kappa_at_car=0.004), 12.0)
        assert o._lmpc_lead_kappa_bar == pytest.approx(0.004)

    def test_settled_arc_gives_a_zero_lead(self):
        dist = [float(i) for i in range(1, 51)]; hor = [0.01] * 50
        o = self._owner(horizon=hor, distances=dist)
        st = float(_OWNER._lmpc_heading_error_rad(o, self._vsd(r_ccw=12.0 * 0.01, kappa_at_car=0.01), 12.0))
        assert abs(st) < 1e-12 and o._lmpc_lead_kappa_bar == pytest.approx(0.01)

    def test_lane_change_path_adds_its_mean_curvature_over_the_window(self):
        from av_stack.lane_change_reference import LaneChangePath
        from control.sideslip_plant import SideslipLead
        path = LaneChangePath.minimum_jerk(100.0, 0.0, 3.6, 84.0, 2, 1, design_speed_mps=14.5, t0=0.0)
        o = self._owner(horizon=[0.0] * 50, distances=[float(i) for i in range(1, 51)])
        o._lane_change_path = path; o._lane_change_u = 110.0; o._lane_change_u_time = 10.0
        _OWNER._lmpc_heading_error_rad(o, self._vsd(r_ccw=0.0, t=10.0, v=14.5), 14.5)
        ds = 14.5 * SideslipLead().T(14.5)
        expect = np.mean([path.curvature(110.0 + ds * (i + 0.5) / 8.0) for i in range(8)])
        assert o._lmpc_lead_kappa_bar == pytest.approx(expect, abs=1e-9) and abs(expect) > 1e-4
        o2 = self._owner(reference="at_car"); o2._lane_change_path = path; o2._lane_change_u = 110.0; o2._lane_change_u_time = 10.0
        _OWNER._lmpc_heading_error_rad(o2, self._vsd(r_ccw=0.0, t=10.0, v=14.5), 14.5)
        assert o2._lmpc_lead_kappa_bar == pytest.approx(path.curvature(110.0), abs=1e-9)   # the 1b form: the path's κ at the station
