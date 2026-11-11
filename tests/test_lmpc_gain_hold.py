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
