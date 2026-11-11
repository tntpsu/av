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
        assert "reference_point['gt_heading_error_rad'] = float(vehicle_state_dict.get('headingDeltaDeg', 0.0)) * (np.pi / 180.0)" in src

    def test_controller_prefers_the_lmpc_heading_when_present(self):
        import inspect
        from control import pid_controller
        src = inspect.getsource(pid_controller)
        assert src.count("reference_point.get('lmpc_heading_error_rad', reference_point.get('gt_heading_error_rad'))") == 2

    def test_production_config_runs_on_the_course(self):
        from tests.test_lateral_sign_contract import _production_cfg
        from control.mpc_controller import MPCParams
        cfg = _production_cfg()
        assert cfg["trajectory"]["mpc"]["mpc_heading_error_source"] == "body_minus_slow_slip"
        assert MPCParams.from_config(cfg).heading_error_source == "body_minus_slow_slip"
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
