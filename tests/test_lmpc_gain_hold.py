"""tools/lmpc_gain_hold — the derivation that holds the validated loop gain across the plant-model correction
(T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 2, 2026-11-10) and its RECORDED RESULT: no single state-weight scale reproduces both of today's
Unity-domain DC gains on the corrected structure (best w 0.20: K_e within 2 %, K_ψ +33 %), so production runs the corrected model at its
design gain and w 0.20 is the informational Unity arm. If a future change makes a single scale fit, `test_no_single_weight_scale_holds_both_gains`
fails on purpose — update the task entry and re-derive deliberately."""
from __future__ import annotations

import math

import pytest

from tests.test_lateral_sign_contract import _production_cfg
from tools import lmpc_gain_hold as gh

POINTS = {"hill R100 @ 8.8": (0.010, 8.8), "mixed R200 @ 12": (-0.005, 12.0)}


@pytest.fixture(scope="module")
def base():
    return _production_cfg()


def test_today_commands_more_than_the_models_need_and_sends_less_than_the_plant_needs(base):
    """The legacy chain: QP −0.134 (1.45× the model's 0.0925 — the double-counted FF) × 0.7 interface = −0.094 Unity vs the plant's −0.1005."""
    cfg = gh._cfg(base, gh.TODAY)
    c0 = gh.steady_command(cfg, 0.010, 8.8)
    assert abs(c0) == pytest.approx(0.134, abs=0.01)
    assert abs(c0) * gh.interface_scale(cfg) == pytest.approx(0.094, abs=0.01)


def test_candidate_zero_error_command_is_the_feedforward(base):
    """Corrected model + interface + actuator-row FF: cmd(e = ψ = 0) = atan(L_eff κ)/δmax(v) — no double count, no scale."""
    from control.mpc_controller import MPCParams, MPCSolver
    cfg = gh._cfg(base, gh.CANDIDATE)
    s = MPCSolver(MPCParams.from_config(cfg))
    for k, v in ((0.010, 8.8), (0.005, 12.0)):
        c0 = abs(gh.steady_command(cfg, k, v))
        assert c0 == pytest.approx(math.atan(3.6 * k) / s._max_steer_at_speed(v), rel=0.02)
    assert gh.interface_scale(cfg) == 1.0


def test_no_single_weight_scale_holds_both_gains(base):
    """The recorded STOP: K_e and K_ψ do not scale together with the state weights."""
    res = gh.scan(base, ws=(0.2, 0.5, 1.0), verbose=False)
    # patched point set for speed: use the module's full set only in the tool; here two points suffice to show the structural mismatch
    assert not res["accepted"]
    ref = res["reference"]
    assert ref["hill R100 @ 8.8"]["K_e_unity_per_m"] == pytest.approx(-0.287, abs=0.03)
    assert ref["hill R100 @ 8.8"]["K_psi_unity_per_rad"] == pytest.approx(-2.05, abs=0.2)
    assert res["best_w"] == pytest.approx(0.2)


def test_gains_vs_speed_steady_command_is_the_feedforward_at_every_speed(base):
    """2026-11-13 (T-LMPC-LOOP-GAIN-VS-SPEED Phase 0): on the production arm the QP's converged zero-error command equals atan(L_eff κ)/δmax(v)
    at 9.9, 12 and 14.5 m/s (ratio 1.000) — there is no feedforward under-delivery at speed; K_e falls 0.45 → 0.28/m because the κv² fade takes
    q_lat 1.72 → 1.20 and the steer map saturates at 16°, by design. A ratio ≠ 1 would be a κ-proportional steady error of (1 − ratio)·FF/K_e."""
    cfg = gh._cfg(base, gh.CANDIDATE)
    rows = gh.gains_vs_speed(cfg, kappa=0.0048, speeds=(9.9, 12.0, 14.5))
    assert [r["speed_mps"] for r in rows] == [9.9, 12.0, 14.5]
    for r in rows:
        assert r["ff_ratio"] == pytest.approx(1.0, abs=0.01), r
        assert r["L_eff_m"] == pytest.approx(3.6)
    ke = [abs(r["K_e_per_m"]) for r in rows]; ql = [r["q_lat_eff"] for r in rows]
    assert ke[0] > ke[1] > ke[2] and ke[0] == pytest.approx(0.453, abs=0.03) and ke[2] == pytest.approx(0.284, abs=0.03)
    assert ql[0] == pytest.approx(1.72, abs=0.03) and ql[2] == pytest.approx(1.20, abs=0.03)        # 1 + 0.72·fade, fade = 1 − (κv² − 0.5)/0.7
    assert rows[2]["K_psi_over_K_e_m_per_rad"] == pytest.approx(10.8, abs=0.5)


def test_heading_state_mode_does_not_touch_the_qp_gains(base):
    """course_yaw_lead changes the heading INPUT the orchestrator forms, not the QP: the gains tool probes the solver and must read the same table."""
    import copy
    a = gh.gains_vs_speed(gh._cfg(base, gh.CANDIDATE), kappa=0.0048, speeds=(9.9, 14.5))
    cfg = gh._cfg(base, gh.CANDIDATE); cfg["trajectory"]["mpc"]["mpc_heading_error_source"] = "course_yaw_lead"
    b = gh.gains_vs_speed(cfg, kappa=0.0048, speeds=(9.9, 14.5))
    for ra, rb in zip(a, b):
        assert ra["cmd0"] == pytest.approx(rb["cmd0"], abs=1e-9) and ra["K_e_per_m"] == pytest.approx(rb["K_e_per_m"], abs=1e-6) and ra["K_psi_per_rad"] == pytest.approx(rb["K_psi_per_rad"], abs=1e-6)
