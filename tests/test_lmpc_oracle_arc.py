"""tools/lmpc_loop_oracle — the production LMPC closed around the sign-contract harness plant on an ARC, both writers, any cadence.

T-LMPC-ARC-OSCILLATION-GROWTH-R100 Phase 0.5 (2026-11-09). These tests pin the PLUMBING (symmetry, the two-writer schedule, the
cadence arm, the plant records, the production metric on the output) and the RECORDED NEGATIVE RESULT: on the 11-08 plant the oracle
does not reproduce the recordings' numbers (12 m/s sensitivity, R100 @ 8.9 offsets per solver, the kinematic-vs-actuator split) —
see the module docstring and tasks.md. If the gate ever PASSES, `test_acceptance_gate_is_the_recorded_negative_result` fails on
purpose: update the task entry and promote the oracle back to a ranking instrument deliberately."""
from __future__ import annotations

import numpy as np
import pytest

from tools import lmpc_loop_oracle as lo

T_SHORT = 14.0   # enough for ~8 s of arc after the 20 m run-in at 8.9 m/s; each run ≈ 1 s


@pytest.fixture(scope="module")
def kin_cfg():
    return lo.oracle_cfg(actuator=False)


@pytest.fixture(scope="module")
def act_cfg():
    return lo.oracle_cfg(actuator=True)


def test_plants_and_cadences_are_named_records():
    assert lo.PLANT_2026_11_08["gain"] == 1.0 and lo.PLANT_2026_11_08["lateral_ratio"] == 1.0   # DC gain: wheel/desired 1.03–1.07 on the 11-08 arcs
    assert lo.PLANT_2026_11_08_MIDBAND["gain"] == 0.87                                        # the 0.45 Hz reading, kept as a named variant
    assert lo.PLANT_2026_10_11["lateral_ratio"] == 0.45
    assert lo.CADENCE_ASLEEP == (0.034, 0.070) and lo.CADENCE_AWAKE == (0.050,)
    assert set(lo.PLANTS) == {"1108", "1108mid", "1011"}


def test_oracle_cfg_builds_one_solver_of_the_requested_structure(kin_cfg, act_cfg):
    assert kin_cfg["trajectory"]["mpc"]["mpc_actuator_model_enabled"] is False
    assert act_cfg["trajectory"]["mpc"]["mpc_actuator_model_enabled"] is True
    assert act_cfg["trajectory"]["mpc"]["mpc_actuator_speed_gate_mps"] == 0.0
    assert lo.oracle_cfg(actuator=True, mpc_actuator_gain_ratio=0.87)["trajectory"]["mpc"]["mpc_actuator_gain_ratio"] == 0.87


def test_two_writer_schedule_reproduces_the_nightly_interframe_counts(act_cfg):
    """164254 / 115331 (34/70 ms): one inter-frame update in 0.90 of the 70 ms cycles, 0.06 of the 34 ms ones."""
    r = lo.run_arc(0.0, 8.9, act_cfg, dt_pattern=lo.CADENCE_ASLEEP, T_s=T_SHORT)
    dts = np.diff(r["t"])
    n_if = r["n_interframe"][1:]
    long_cycles, short_cycles = dts > 0.05, dts < 0.05
    assert long_cycles.any() and short_cycles.any()
    assert n_if[long_cycles].mean() >= 0.7 and n_if[short_cycles].mean() <= 0.2
    assert r["u_sent"].shape == r["u"].shape and np.isfinite(r["u_sent"]).all()


def test_single_writer_has_no_interframe_updates(act_cfg):
    r = lo.run_arc(0.0, 8.9, act_cfg, dt_pattern=lo.CADENCE_AWAKE, T_s=T_SHORT, writers=1)
    assert int(r["n_interframe"].sum()) == 0


def test_cadence_pattern_is_honoured(kin_cfg):
    r = lo.run_arc(0.0, 8.9, kin_cfg, dt_pattern=lo.CADENCE_ASLEEP, T_s=T_SHORT)
    dts = np.round(np.diff(r["t"]), 3)
    assert set(dts.tolist()) <= {0.034, 0.07}
    assert abs(dts.mean() - 0.052) < 0.002


def test_arc_runs_are_mirror_symmetric(kin_cfg):
    """+κ and −κ must give the same envelope and opposite offsets — the oracle has no hidden sign (the 10-11 oracle's κ path did)."""
    sp = lo.score_arc(lo.run_arc(+0.010, 8.9, kin_cfg, T_s=T_SHORT))
    sm = lo.score_arc(lo.run_arc(-0.010, 8.9, kin_cfg, T_s=T_SHORT))
    assert sp["steady_offset_m"] == pytest.approx(-sm["steady_offset_m"], abs=0.002)
    # Both envelopes are solver-noise-level on a damped arc (0.1–3 mm) and OSQP's saddle jitter under suite load moves them
    # (feedback_mpc_tests_xdist_flaky): compare them on an absolute millimetre band, not relatively.
    assert abs(sp["env_last_m"] - sm["env_last_m"]) < 0.004
    assert sp["env_last_m"] < 0.01 and sm["env_last_m"] < 0.01


def test_arc_length_is_capped_at_the_harness_geometry_limit(kin_cfg):
    """The harness Path is valid to 180° of arc; a 60 s run on R100 at 8.9 m/s would wrap — the oracle stops at 170°."""
    r = lo.run_arc(0.010, 8.9, kin_cfg, T_s=60.0)
    assert r["t"][-1] < (20 - 5) / 8.9 + np.radians(170) / 0.010 / 8.9 + 0.2
    assert not r["diverged"] and np.abs(r["d"]).max() < 1.0


def test_score_uses_the_production_stationary_metric(act_cfg):
    r = lo.run_arc(0.010, 8.9, act_cfg, T_s=T_SHORT)
    s = lo.score_arc(r)
    for k in ("growing", "slope_mps", "rho", "env_ratio", "steady_offset_m", "q_lat_eff_arc", "actuator_frac", "n_stretches"):
        assert k in s
    assert s["actuator_frac"] == 1.0
    assert 1.5 < s["q_lat_eff_arc"] < 2.0      # κ 0.010 at 8.9 m/s: the κ-schedule the recordings reconstructed (1.87–1.94)


def test_sensitivity_estimator_returns_tones(act_cfg):
    inj = lo.InjectionConfig(enabled=True, amplitude=0.25, f_min_hz=0.15, f_max_hz=1.5, n_tones=12, start_s=2.0, duration_s=20.0, min_speed_mps=3.0)
    r = lo.run_arc(0.0, 12.0, act_cfg, T_s=22.0, inject=inj)
    s = lo.sensitivity(r, inj)
    assert len(s["G"]) == 12 and np.isfinite(s["peak"]) and s["band"].sum() >= 4


@pytest.mark.slow
def test_acceptance_gate_is_the_recorded_negative_result():
    """2026-11-09: the re-based oracle FAILS its gate on the 11-08 plant (sensitivity 2.6–3.7× vs 1.4–1.7× measured; R100 @ 8.9 actuator
    offset far from −0.083; no kinematic growth). The ungating was therefore certified in Unity in both cadence regimes (tasks.md).
    A PASS here means the oracle became quantitative — re-read the Phase 0.5 STOP rule and update tasks.md before trusting rankings."""
    res = lo.acceptance(lo.PLANT_2026_11_08, lo.CADENCE_ASLEEP, T_s=30.0, verbose=False)
    assert res["symmetry"] is True
    assert not all(res.values()), "the oracle gate passed — update T-LMPC-LOOP-DESIGN-CORRECT-MODEL's record of the negative result"
