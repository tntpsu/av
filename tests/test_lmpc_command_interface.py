"""The LMPC command interface (T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2, 2026-11-10).

Both LMPC writers (camera frame and inter-frame) send the QP's normalised command through ONE helper pair in
`VehicleController`. `speed_map` sends it as-is (units of the model's max-steer-at-speed = Unity's maxSteerAtSpeedDeg), clipped
to ±control.lateral.max_steering; `normalized_legacy` multiplied it by max_steering (0.7) — the gain error that
`mpc_actuator_gain_ratio` 0.78 modelled by accident. On the harness the two writers must now command the same thing at the
same state; under the legacy interface the camera writer, fed the measured wheel angle the model could not reconcile with
g·cmd, commanded more than the inter-frame writer (recorded 0.77)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from tests.test_lateral_sign_contract import (FINE_DT, INTERFACE_FIX, LEGACY_INTERFACE, TRACK_SPEED_LIMIT_MPS, Path, UnityFramePlant,
                                              VehicleController, _production_cfg, run_closed_loop_interframe)


def _vc(**over):
    cfg = _production_cfg(mpc_actuator_model_enabled=True, mpc_e_lat_reference_mode='at_car_gt_legacy', mpc_lookahead_cost_enabled=False, **over)
    vc = VehicleController(full_config=cfg)
    vc.longitudinal_controller.max_speed = TRACK_SPEED_LIMIT_MPS
    return vc


class TestHelperPair:
    def test_speed_map_is_identity_with_a_clip(self):
        vc = _vc(**INTERFACE_FIX)
        m = vc.lateral_controller.max_steering
        assert vc._mpc_norm_to_command(0.123) == pytest.approx(0.123)
        assert vc._mpc_norm_to_command(-0.05) == pytest.approx(-0.05)
        assert vc._mpc_norm_to_command(0.95) == pytest.approx(m)          # clipped at ±max_steering (0.7)
        assert vc._command_to_mpc_norm(0.123) == pytest.approx(0.123)
        assert vc._mpc_command_scale() == 1.0

    def test_legacy_multiplies_and_divides_by_max_steering(self):
        vc = _vc(**LEGACY_INTERFACE)
        m = vc.lateral_controller.max_steering          # 0.7 at runtime (control.lateral.max_steering); the harness config may carry another value
        assert 0.3 < m < 1.0
        assert vc._mpc_norm_to_command(0.2) == pytest.approx(0.2 * m)
        assert vc._command_to_mpc_norm(0.14) == pytest.approx(0.14 / m)
        assert vc._mpc_command_scale() == pytest.approx(m)

    def test_round_trip_through_update_last_steering_norm(self):
        from control.regime_selector import ControlRegime
        for over in (INTERFACE_FIX, LEGACY_INTERFACE):
            vc = _vc(**over)
            vc._regime_selector._active = ControlRegime.LINEAR_MPC if hasattr(vc._regime_selector, "_active") else None
            cmd = vc._mpc_norm_to_command(-0.1617)
            vc.update_last_steering_norm(cmd)
            if vc._regime_selector.active_regime in (ControlRegime.LINEAR_MPC, ControlRegime.NONLINEAR_MPC):
                assert vc._last_steering_norm == pytest.approx(-0.1617, abs=1e-9)


def _writer_commands(over, n_camera=140, kappa=+0.010, speed=8.8):
    """Both writers on the harness; returns (camera commands, inter-frame commands) over the settled tail."""
    cfg = _production_cfg(mpc_actuator_model_enabled=True, mpc_e_lat_reference_mode='at_car_gt_legacy', mpc_lookahead_cost_enabled=False, **over)
    res = run_closed_loop_interframe(kappa, speed, n_camera=n_camera, cfg=cfg, noise=False)
    u = np.asarray(res['u']); ui = np.asarray(res['u_inter'])
    return u[-40:], ui[-40:]


class TestBothWritersOneCommand:
    def test_fixed_interface_writers_agree_at_the_same_state(self):
        """Residual on the harness: its plant delivers ACTUATOR_GAIN (< 1) of the command while the model carries g 1.0, so the camera
        writer (fed the measured wheel) still sees a small actuator shortfall — Unity's DC gain is 1.02, where the split closes."""
        u, ui = _writer_commands(INTERFACE_FIX)
        ratio = float(np.mean(ui) / np.mean(u))
        assert 0.85 < ratio < 1.1, ratio

    def test_legacy_interface_reproduces_the_writer_split(self):
        """Recorded 2026-11-10: inter-frame ÷ camera 0.74–0.77 on hill R100 (camera fed the measured wheel, model expected g·cmd)."""
        u, ui = _writer_commands(LEGACY_INTERFACE)
        ratio = float(np.mean(ui) / np.mean(u))
        assert ratio < 0.85, ratio

    def test_fixed_interface_zero_error_command_is_the_plant_need(self):
        """At R100 the Unity input that holds the arc is ≈ −0.1005 (wheel 2.03° at δmax 19.8°); the fixed set commands atan(3.6κ)/δmax."""
        u, ui = _writer_commands(INTERFACE_FIX)
        from control.mpc_controller import MPCParams, MPCSolver
        p = MPCParams.from_config(_production_cfg(mpc_actuator_model_enabled=True, **INTERFACE_FIX))
        s = MPCSolver(p)
        ff = math.atan(3.6 * 0.010) / s._max_steer_at_speed(8.8)
        assert abs(float(np.mean(u))) == pytest.approx(ff, rel=0.25)       # direction/magnitude on the harness plant (its load differs from Unity's)
