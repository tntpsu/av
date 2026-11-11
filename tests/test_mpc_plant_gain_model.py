"""LMPC plant gain model (T-LMPC-UNDERSTEER-FF, 2026-10-21) — kill-switched OFF in production.

`trajectory.mpc.mpc_plant_gain_model: kinematic | understeer_gain`. In `understeer_gain` the model's heading-row gain is
g·v/L_eff(v)·δ_max(v)·dt with L_eff(v) = L + K_us·v² and K_us = m/L·(lr/Cf − lf/Cr) derived from the sysid stiffnesses in
config (0.0100 rad per m/s²); the feedforward uses the same L_eff so the 2DOF decomposition cancels curvature exactly.
Journal #69/#70: the legacy model omits the understeer term and (below the actuator gate) the actuator gain, so the
P-loop carried them as a steady curve offset growing with lateral acceleration (hill R100 +0.07 m at 10.7 m/s).

Phase 0.5 verdict (journal #70): the harness steady offsets at 10.7–12 m/s fall from +0.13/+0.24 to ±0.03 m, but the
corrected model with today's weights loses loop margin at the stack's recorded per-frame rate limit (0.044–0.08):
oracle sensitivity 2.5× → 13× at 9.7 m/s, divergence at 0.044 at all speeds. The mode therefore stays OFF until the loop
is designed for the correct model (T-LMPC-LOOP-DESIGN-CORRECT-MODEL). These tests pin the model itself and the
bit-exactness of the kill-switch position.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from av_stack.config import load_config
from control.mpc_controller import MPCParams, MPCSolver

BASE = MPCParams.from_config(load_config(None))


def _solver(**kw) -> MPCSolver:
    return MPCSolver(dataclasses.replace(BASE, **kw))


class TestUndersteerGradientFromConfig:
    def test_k_us_is_derived_from_the_sysid_stiffnesses(self):
        s = _solver(plant_gain_model="understeer_gain")
        L = BASE.vehicle_lf_m + BASE.vehicle_lr_m
        expected = BASE.vehicle_mass_kg / L * (BASE.vehicle_lr_m / BASE.tire_cf_nominal - BASE.vehicle_lf_m / BASE.tire_cr_nominal)
        assert s._understeer_gradient() == pytest.approx(expected, rel=1e-9)
        assert s._understeer_gradient() == pytest.approx(0.0100, abs=2e-4)     # Cf 36662, Cr 71799, m 1500, lf = lr = 1.25

    def test_k_us_is_zero_when_stiffnesses_are_unset(self):
        s = _solver(plant_gain_model="understeer_gain", tire_cf_nominal=0.0)
        assert s._understeer_gradient() == 0.0
        assert s._plant_L_eff(10.0) == BASE.wheelbase_m


class TestEffectiveWheelbase:
    @pytest.mark.parametrize("v,expected", [(0.0, 2.5), (8.7, 2.5 + 0.0100 * 8.7**2), (10.7, 2.5 + 0.0100 * 10.7**2)])
    def test_l_eff_grows_with_v_squared(self, v, expected):
        s = _solver(plant_gain_model="understeer_gain")
        assert s._plant_L_eff(v) == pytest.approx(expected, abs=0.03)

    def test_legacy_mode_is_the_plain_wheelbase_at_every_speed(self):
        s = _solver(plant_gain_model="kinematic")
        for v in (0.0, 6.6, 10.7, 13.5):
            assert s._plant_L_eff(v) == BASE.wheelbase_m
            assert s._model_actuator_gain() == 1.0
            assert s._ff_wheelbase_for(v) == s._ff_wheelbase_m

    def test_feedforward_uses_the_model_wheelbase_in_understeer_mode(self):
        s = _solver(plant_gain_model="understeer_gain")
        assert s._ff_wheelbase_for(10.7) == s._plant_L_eff(10.7)


class TestActuatorGainPlacement:
    """g belongs in exactly one row: δ_actual dynamics when the actuator model is on, the heading row otherwise."""

    def test_kinematic_solver_carries_g_only_when_asked(self):
        kin = _solver(plant_gain_model="understeer_gain", actuator_model_enabled=False, actuator_gain_ratio=0.78)
        assert kin._model_actuator_gain() == 1.0
        kin = _solver(plant_gain_model="understeer_gain", actuator_model_enabled=False, actuator_gain_ratio=0.78,
                      plant_gain_actuator_ratio_in_model=True)
        assert kin._model_actuator_gain() == pytest.approx(0.78)

    def test_actuator_solver_never_double_applies_g(self):
        act = _solver(plant_gain_model="understeer_gain", actuator_model_enabled=True, actuator_gain_ratio=0.78,
                      plant_gain_actuator_ratio_in_model=True)
        assert act._model_actuator_gain() == 1.0

    def test_model_steer_gain_formula(self):
        s = _solver(plant_gain_model="understeer_gain", actuator_model_enabled=False, actuator_gain_ratio=0.78,
                    plant_gain_actuator_ratio_in_model=True)
        v, dt = 10.7, BASE.dt
        expected = 0.78 * v / s._plant_L_eff(v) * s._max_steer_at_speed(v) * dt
        assert s._model_steer_gain(v, dt) == pytest.approx(expected, rel=1e-12)


def _steady_command(solver: MPCSolver, kappa: float, v: float, steps: int = 60) -> float:
    """Drive the solver on its OWN model (zero error, constant κ) and return the converged normalized command."""
    N = solver._N
    last = 0.0
    e_lat = e_heading = 0.0
    dt = solver.p.dt
    for _ in range(steps):
        res = solver.solve(e_lat=e_lat, e_heading=e_heading, v=v, last_delta_norm=last,
                           kappa_ref_horizon=np.full(N, kappa), v_target=v, v_max=15.0, dt=dt,
                           delta_actual_norm=last, lookahead_distance=0.0)
        last = float(res["steering_normalized"])
        # advance the solver's own model one step (kinematic rows): heading drift under the applied command
        e_heading += solver._model_steer_gain(v, dt) * last - kappa * v * dt
        e_lat += v * e_heading * dt
    return last


class TestSteadyStateIsTheModels:
    """The 2DOF QP settles where the MODEL predicts zero heading drift — this is why the FF alone cannot move the offset."""

    def test_understeer_mode_commands_l_eff_kappa_over_g(self):
        s = _solver(plant_gain_model="understeer_gain", actuator_model_enabled=False, actuator_gain_ratio=0.78,
                    plant_gain_actuator_ratio_in_model=True, curvature_sign=1.0)
        v, kappa = 10.7, 0.0099
        cmd = abs(_steady_command(s, kappa, v))
        expected = math.atan(s._plant_L_eff(v) * kappa) / 0.78 / s._max_steer_at_speed(v)
        assert cmd == pytest.approx(expected, rel=0.08)
        # the wheel angle the plant then delivers is the understeer-corrected one (2.08° at 10.7 m/s on R100)
        wheel_deg = math.degrees(0.78 * cmd * s._max_steer_at_speed(v))
        assert wheel_deg == pytest.approx(math.degrees(math.atan(s._plant_L_eff(v) * kappa)), abs=0.2)

    def test_legacy_mode_commands_l_kappa(self):
        s = _solver(plant_gain_model="kinematic", actuator_model_enabled=False, curvature_sign=1.0)
        v, kappa = 10.7, 0.0099
        cmd = abs(_steady_command(s, kappa, v))
        assert cmd == pytest.approx(math.atan(BASE.wheelbase_m * kappa) / s._max_steer_at_speed(v), rel=0.08)


class TestKillSwitchIsBitExact:
    def test_default_params_are_legacy(self):
        assert MPCParams().plant_gain_model == "kinematic"
        assert MPCParams().plant_gain_actuator_ratio_in_model is False
        # 2026-11-10 (T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2): the loop WAS redesigned — production is the measured plant wheelbase.
        assert BASE.plant_gain_model == "measured_leff" and BASE.plant_leff_m == pytest.approx(3.6)

    def test_legacy_solution_is_unchanged_by_the_new_code_path(self):
        a = _solver(plant_gain_model="kinematic")
        b = _solver()  # default
        N = a._N
        kw = dict(e_lat=0.12, e_heading=-0.02, v=10.7, last_delta_norm=-0.05, kappa_ref_horizon=np.full(N, 0.0099),
                  v_target=12.0, v_max=15.0, dt=BASE.dt, delta_actual_norm=-0.05, lookahead_distance=0.0)
        ra, rb = a.solve(**kw), b.solve(**kw)
        assert ra["steering_normalized"] == pytest.approx(rb["steering_normalized"], abs=1e-9)
        assert ra["model_leff_m"] == BASE.wheelbase_m and ra["model_steer_gain_scale"] == 1.0

    def test_result_reports_the_model_used(self):
        s = _solver(plant_gain_model="understeer_gain", actuator_model_enabled=False, actuator_gain_ratio=0.78,
                    plant_gain_actuator_ratio_in_model=True)
        N = s._N
        r = s.solve(e_lat=0.0, e_heading=0.0, v=10.7, last_delta_norm=0.0, kappa_ref_horizon=np.zeros(N), v_target=12.0,
                    v_max=15.0, dt=BASE.dt, delta_actual_norm=0.0, lookahead_distance=0.0)
        assert r["model_leff_m"] == pytest.approx(s._plant_L_eff(10.7))
        assert r["model_steer_gain_scale"] == pytest.approx(0.78 * BASE.wheelbase_m / s._plant_L_eff(10.7))

    def test_helpers_survive_a_params_object_without_the_new_fields(self):
        """Fragile-area rule: attributes are getattr-guarded."""
        s = _solver()
        class _OldParams:  # mimics a pickled/older MPCParams lacking the new fields
            wheelbase_m = 2.5; vehicle_lf_m = 1.25; vehicle_lr_m = 1.25; vehicle_mass_kg = 1500.0
            tire_cf_nominal = 36662.0; tire_cr_nominal = 71799.0; actuator_model_enabled = False; actuator_gain_ratio = 0.78
            speed_dependent_steer_enabled = BASE.speed_dependent_steer_enabled; max_steer_rad = BASE.max_steer_rad
            max_steer_speed_saturation_mps = BASE.max_steer_speed_saturation_mps
            max_steer_low_speed_rad = BASE.max_steer_low_speed_rad; max_steer_high_speed_rad = BASE.max_steer_high_speed_rad
        s.p = _OldParams()
        assert s._plant_L_eff(10.0) == 2.5 and s._model_actuator_gain() == 1.0


# ---------------------------------------------------------------------------
# measured_leff + the actuator-row feedforward (T-LMPC-LOOP-DESIGN-CORRECT-MODEL items 1–2, 2026-11-10)
# ---------------------------------------------------------------------------
class TestMeasuredLeffAndActuatorRowFeedforward:
    """The plant's steer-to-yaw wheelbase (3.6 m measured) in the heading row AND the feedforward, and the 2DOF decomposition carried
    through the actuator row so the solution's add-back is not a double count."""

    def test_measured_leff_mode_uses_plant_leff_in_model_and_ff(self):
        s = _solver(plant_gain_model="measured_leff", plant_leff_m=3.6, actuator_model_enabled=False)
        assert s._plant_L_eff(8.8) == pytest.approx(3.6) and s._ff_wheelbase_for(8.8) == pytest.approx(3.6)
        v, kappa = 8.8, 0.010
        cmd = abs(_steady_command(s, kappa, v))
        assert cmd == pytest.approx(math.atan(3.6 * kappa) / s._max_steer_at_speed(v), rel=0.08)

    def test_measured_leff_zero_falls_back_to_wheelbase(self):
        s = _solver(plant_gain_model="measured_leff", plant_leff_m=0.0)
        assert s._plant_L_eff(8.8) == pytest.approx(BASE.wheelbase_m)

    def test_legacy_kinematic_solution_unchanged_by_the_new_mode_and_flag(self):
        a = _solver(plant_gain_model="kinematic")
        b = _solver(plant_gain_model="kinematic", ff_decomposition_actuator_consistent=False, plant_leff_m=3.6)   # the flag is inert off the actuator rows
        N = a._N
        kw = dict(e_lat=0.12, e_heading=-0.02, v=10.7, last_delta_norm=-0.05, kappa_ref_horizon=np.full(N, 0.0099),
                  v_target=12.0, v_max=15.0, dt=BASE.dt, delta_actual_norm=-0.05, lookahead_distance=0.0)
        assert a.solve(**kw)["steering_normalized"] == pytest.approx(b.solve(**kw)["steering_normalized"], abs=1e-9)

    @staticmethod
    def _probe_ratio(consistent: bool) -> float:
        """Zero-error command ÷ the model's own steady need with the actuator state AT that need — 1.0 means no double count."""
        s = _solver(plant_gain_model="measured_leff", plant_leff_m=3.6, actuator_model_enabled=True, actuator_gain_ratio=1.0,
                    ff_decomposition_enabled=True, ff_decomposition_actuator_consistent=consistent)
        v, kappa = 8.8, -0.010
        need = math.atan(3.6 * 0.010) / s._max_steer_at_speed(v)
        N = s._N
        r = None
        for _ in range(5):
            r = s.solve(e_lat=0.0, e_heading=0.0, v=v, last_delta_norm=-need, kappa_ref_horizon=np.full(N, kappa), v_target=v, v_max=15.0,
                        dt=s.p.dt, delta_actual_norm=-need, lookahead_distance=0.0)
        return abs(float(r["steering_normalized"])) / need

    def test_actuator_row_feedforward_removes_the_double_count(self):
        assert self._probe_ratio(True) == pytest.approx(1.0, abs=0.03)

    def test_legacy_actuator_rows_double_count_the_feedforward(self):
        """The defect on record: ε solved for the full curve steer and δ_ff was added on top (1.5–2.0× at e = ψ = 0)."""
        assert self._probe_ratio(False) > 1.4

    def test_default_flag_is_legacy(self):
        assert MPCParams().ff_decomposition_actuator_consistent is False and MPCParams().output_units == "normalized_legacy"
