"""Steering excitation for plant identification (tools/sysid_injection.py)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from tools.sysid_injection import InjectionConfig  # noqa: E402


def test_disabled_by_default_and_in_base_config():
    import yaml
    assert InjectionConfig().enabled is False
    cfg = yaml.safe_load((REPO_ROOT / "config" / "av_stack_config.yaml").read_text())
    assert cfg["experiment"]["steering_injection"]["enabled"] is False
    assert InjectionConfig.from_config(cfg).value(30.0, 10.0) == 0.0


def test_window_amplitude_and_determinism():
    c = InjectionConfig(enabled=True, amplitude=0.1, start_s=12.0, duration_s=50.0)
    t = np.arange(0, 80, 0.05)
    r = c.series(t, np.full_like(t, 10.0))
    assert np.all(r[t < 12.0] == 0.0) and np.all(r[t > 62.0] == 0.0)
    assert 0.09 < np.max(np.abs(r)) <= 0.1 + 1e-9
    assert np.allclose(r, c.series(t, np.full_like(t, 10.0)))
    assert c.value(30.0, 10.0) == pytest.approx(r[int(30.0 / 0.05)], abs=1e-9)
    assert c.value(30.0, 1.0) == 0.0                       # speed gate


def test_tones_are_present_and_only_tones():
    c = InjectionConfig(enabled=True, amplitude=0.1, start_s=0.0, duration_s=200.0)
    t = np.arange(0, 200, 0.05); r = c.series(t)
    f = np.fft.rfftfreq(len(t), 0.05); P = np.abs(np.fft.rfft(r * np.hanning(len(t))))
    tone_power = [P[np.argmin(np.abs(f - fk))] for fk in c.tones_hz()]
    assert min(tone_power) > 20 * np.median(P)
    assert P[np.argmin(np.abs(f - 2.5))] < 0.05 * max(tone_power)     # no energy off the tone grid


def test_overlays_set_speed_and_enable():
    import yaml
    for v in (8, 10, 12, 14):
        o = yaml.safe_load((REPO_ROOT / "config" / f"exp_sysid_v{v:02d}.yaml").read_text())
        assert o["experiment"]["steering_injection"]["enabled"] is True
        assert o["trajectory"]["target_speed"] == float(v)


# --- per-rad model contract (2026-11-08): the per-rad measurement has the actuator removed, so its model must too -----
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("sysid_steer_injection", REPO_ROOT / "tools" / "analyze" / "sysid_steer_injection.py")
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)   # tools/analyze.py shadows the package name
ackermann_per_rad, kinematic_model, KUS_PRE_TYRE_FIX = _mod.ackermann_per_rad, _mod.kinematic_model, _mod.KUS_PRE_TYRE_FIX


def test_ackermann_per_rad_is_the_actuator_free_kinematic_response():
    v, f = 12.0, 0.427
    w = 2 * np.pi * f
    assert ackermann_per_rad(v, f) == pytest.approx(v * v / (2.5 * w * w), rel=1e-9)
    # identical to the command model with the actuator, delay and understeer switched off and 1 rad per unit
    assert ackermann_per_rad(v, f) == pytest.approx(abs(kinematic_model(v, f, Kus=0.0, tau=0.0, delay=0.0, cmd_gain_deg=180 / np.pi)), rel=1e-9)
    # understeer lengthens the effective wheelbase and lowers the response — never raises it
    assert ackermann_per_rad(v, f, Kus=KUS_PRE_TYRE_FIX) < ackermann_per_rad(v, f)


def test_legacy_per_rad_comparison_carried_a_two_fold_bias_at_12_mps():
    """Until 2026-11-08 the per-rad summary was compared with kinematic_model(cmd_gain_deg=180/pi), which still
    contains the actuator 1/(1+s*tau) and the pre-tyre-fix K_us. At 12 m/s mid-band that model is ~half of
    Ackermann, so a car at 0.96 of Ackermann read as "1.9x kinematic" (and the 10-11 tyre at 0.45 read as 0.9)."""
    v = 12.0
    bias = [ackermann_per_rad(v, f) / abs(kinematic_model(v, f, cmd_gain_deg=180 / np.pi)) for f in (0.347, 0.427, 0.527)]
    assert 1.8 < np.median(bias) < 2.2
    # the two factors are separable: understeer alone ...
    us = ackermann_per_rad(v, 0.427) / ackermann_per_rad(v, 0.427, Kus=KUS_PRE_TYRE_FIX)
    assert us == pytest.approx(1 + KUS_PRE_TYRE_FIX * v * v, rel=1e-9)
    # ... and the actuator alone, |1/(1+j*w*tau)| at 0.427 Hz with tau 0.25
    act = abs(kinematic_model(v, 0.427, Kus=0.0, delay=0.0, cmd_gain_deg=180 / np.pi)) / ackermann_per_rad(v, 0.427)
    assert act == pytest.approx(1 / np.sqrt(1 + (2 * np.pi * 0.427 * 0.25) ** 2), rel=1e-6)
