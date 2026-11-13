"""tools/lane_change_analysis.curvature_bias — the three-term decomposition of a lane change's path error (T-LMPC-LOOP-GAIN-VS-SPEED Phase 0,
2026-11-13): e ≈ c_r·(β − β_ss − LP) + c_κ·κ_path + c_κ̇·κ̇_path. On every 2026-11-13 gate run the slip-TRANSIENT coefficient is −K_ψ/K_e
(−10.4 … −12.2 m/rad at 14.5 m/s) and R² rises 0.54–0.66 → 0.86–0.89: the QP corrects the transient sideslip the heading state still carries as
heading error (T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING); what remains is the loop's lag response (T-LANE-CHANGE-REFERENCE-PREVIEW). The harness
(steady slip only, no transient) must NOT show a transient share — the field is present and the coefficient small."""
from __future__ import annotations

from pathlib import Path

import h5py
import pytest

from tools.lane_change_analysis import curvature_bias

REPO = Path(__file__).resolve().parents[1]
GATE = REPO / "data" / "recordings" / "recording_20261113_062300.h5"


def test_unity_gate_run_error_is_half_the_slip_transient_through_k_psi_over_k_e():
    if not GATE.exists():
        pytest.skip("the 2026-11-13 06:23 lane-change gate recording is not on this machine")
    with h5py.File(GATE, "r") as f:
        cb = curvature_bias(f)
    assert cb["status"] in ("ok", "bias") and len(cb["windows"]) == 1
    w = cb["windows"][0]
    assert w["r2_three_term"] >= 0.80 and w["r2_three_term"] - w["lag_r2_two_term"] >= 0.15
    assert -14.0 <= w["slip_transient_coef_m_per_rad"] <= -8.0            # −K_ψ/K_e at 14.5 m/s = −10.8
    assert 0.4 <= w["slip_transient_p95_deg"] <= 0.8
    assert cb["slip_transient_coef_m_per_rad"] == w["slip_transient_coef_m_per_rad"] and cb["slip_transient_share_max"] == w["slip_transient_share"]


def test_harness_trace_has_no_transient_share(tmp_path):
    import numpy as np
    import tests.lane_change_harness as H
    cfg = H._harness_cfg(behavior_overrides={"enabled": True})
    tr = H.run_l2_pass_slow_lead(gap0=120.0, duration_s=45.0, cfg=cfg, body_slip=True)
    p = tr.write_h5(tmp_path / "l2.h5")
    with h5py.File(str(p), "r") as f:
        cb = curvature_bias(f)
    w = cb["windows"][0]
    assert "slip_transient_share" in w and w["slip_transient_share"] < 0.15         # the harness slip is steady: nothing for the transient term to explain
    assert np.isfinite(w["lag_kappa_coef_m_per_inv_m"])
