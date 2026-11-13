"""The harness plant WITH sideslip dynamics (T-LMPC-COURSE-STATE-WITH-EXPLICIT-DAMPING stage 1a, 2026-11-13) — the trust gate.

`DynamicBicyclePlant` is a 2-DOF linear bicycle on the 11-08 actuator with EFFECTIVE constants pinned by Unity's two measured facts (steer-to-yaw
wheelbase 3.60 speed-independent; β_ss/κ = 1.714 − 0.02239·v²) and Iz_eff 4000 fitted on the slip's lead (tools/sideslip_plant_fit.py). It is trusted
only if it (a) reproduces the steady law, (b) the lead (≈ 0.4 s at 12 m/s, none at 5), (c) journal #74's ranking of the three heading states with the
PRODUCTION controller — `course` unstable at 12 m/s, `body` biased −(K_ψ/K_e)·β_ss on an arc, `body_minus_slow_slip` stable and on the arc — and
(d) the lane-change mechanism measured on the 11-13 gate runs (the slip TRANSIENT corrected through K_ψ: a negative coefficient of order −K_ψ/K_e,
an overhead ρ > 0 that the kinematic plant does not have). Magnitudes: the plant reads about half of Unity's transient share (ρ 0.19 vs 0.40–0.59,
coefficient −5 vs −10.4…−12.2 m/rad) — it RANKS mechanisms; it does not measure Unity's number (feedback_harness_sensor_frame_and_ab_loop)."""
from __future__ import annotations

import numpy as np
import pytest

import tests.test_lateral_sign_contract as SC
from tools.sideslip_plant_fit import NEUTRAL_BICYCLE_2026_11_13, A_M, B_S2, model_lead


def _cfg(mode: str = "body_minus_slow_slip") -> dict:
    c = SC._production_cfg(); m = c["trajectory"]["mpc"]
    m["mpc_actuator_model_enabled"] = True; m["mpc_actuator_speed_gate_mps"] = 0.0; m["mpc_heading_error_source"] = mode
    return c


class TestPlantIdentification:
    def test_constants_reproduce_both_unity_facts(self):
        c = NEUTRAL_BICYCLE_2026_11_13; a, b = c.steady_law()
        assert a == pytest.approx(A_M, rel=1e-6) and b == pytest.approx(B_S2, rel=1e-3)
        assert all(c.l_eff(v) == pytest.approx(3.6, abs=1e-6) for v in (5.0, 9.8, 12.0, 15.0))          # neutral steer: K_us = 0
        assert c.Iz == 4000.0

    @pytest.mark.parametrize("v,lead_lo,lead_hi", [(5.0, -0.05, 0.05), (9.9, 0.15, 0.30), (12.0, 0.30, 0.50), (14.5, 0.55, 0.85)])
    def test_slip_leads_the_cars_curvature_like_unity(self, v, lead_lo, lead_hi):
        """Unity: hairpin 5 m/s −0.05 s; hill 10.5 +0.28; highway_65 / sweeping 12 m/s +0.37…+0.43; h11 15 m/s +0.83."""
        r = model_lead(NEUTRAL_BICYCLE_2026_11_13, v)
        assert 0.9 <= r["gain"] <= 1.02 and lead_lo <= r["lead_s"] <= lead_hi, r


class TestJournal74Ranking:
    """The production controller on the dynamic plant must rank the three heading states the way Unity did on 2026-11-10."""

    def test_course_state_is_unstable_at_12_mps_and_body_minus_slow_slip_is_not(self):
        out = {}
        for mode in ("course", "body_minus_slow_slip", "body"):
            d = SC.run_closed_loop(0.0, 12.0, n_frames=400, d0_right=0.3, cfg=_cfg(mode), plant="dynamic")["d"]; t = np.arange(len(d)) * SC.FRAME_DT
            out[mode] = tuple(float(np.sqrt(np.mean(d[(t >= a) & (t < b)] ** 2))) for a, b in ((5, 10), (10, 15), (15, 20)))
        assert out["course"][2] > out["course"][1] > 0.2 and out["course"][2] > 0.5                    # growing: journal #74 (mixed 57, H2 awake 49)
        assert out["body_minus_slow_slip"][2] < 0.01 and out["body_minus_slow_slip"][1] < 0.02        # the promoted state settles
        assert out["body"][2] < 0.02                                                                  # the legacy body state is stable (biased on arcs, not here)

    def test_kinematic_plant_cannot_see_the_mechanism(self):
        d = SC.run_closed_loop(0.0, 12.0, n_frames=400, d0_right=0.3, cfg=_cfg("course"), plant="kinematic")["d"]
        assert float(np.sqrt(np.mean(d[-100:] ** 2))) < 0.005                                        # heading ≡ course: every mode is the same stable loop

    def test_body_state_parks_at_minus_k_psi_over_k_e_beta_on_r200(self):
        """mixed R200 at 12 m/s: β_ss = κ·(1.714 − 0.02239·144) = −0.43°; K_ψ/K_e 9.1 m/rad → ≈ 0.07 m (Unity 11-10 measured +0.064 before the slip state)."""
        bias = SC.run_closed_loop(-0.005, 12.0, n_frames=500, cfg=_cfg("body"), plant="dynamic")["d"][-120:].mean()
        good = SC.run_closed_loop(-0.005, 12.0, n_frames=500, cfg=_cfg("body_minus_slow_slip"), plant="dynamic")["d"][-120:].mean()
        assert 0.04 <= abs(bias) <= 0.11 and abs(good) <= 0.01, (bias, good)

    @pytest.mark.parametrize("kappa,v", [(0.0033, 12.0), (0.002, 15.0), (0.010, 9.8), (0.0048, 14.5)])
    def test_promoted_state_holds_every_lmpc_arc(self, kappa, v):
        r = SC.run_closed_loop(kappa, v, n_frames=500, cfg=_cfg(), plant="dynamic")
        d = r["d"][-120:]; beta = np.radians(r["beta_deg"][-120:])
        assert abs(d.mean()) <= 0.01 and d.std() <= 0.02                                                # Unity: hill −0.015…−0.020, the others within ±0.004
        assert beta.mean() / kappa == pytest.approx(A_M - B_S2 * v * v, rel=0.05)                      # the steady law on the arc, through the loop


class TestLaneChangeMechanism:
    def test_dynamic_plant_shows_the_transient_slip_overhead_the_kinematic_plant_lacks(self, tmp_path):
        import h5py
        import tests.lane_change_harness as H
        from tools.lane_compliance import lateral_rates
        from tools.lane_change_analysis import curvature_bias
        rows = {}
        for plant in ("kinematic", "dynamic"):
            cfg = H._harness_cfg(behavior_overrides={"enabled": True, "tracking_overhead_ratio": 0.0})      # the 11-13 06:xx gate's path
            tr = H.run_l2_pass_slow_lead(gap0=120.0, duration_s=45.0, cfg=cfg, plant=plant)
            st = tr.col("state").astype(str); ch = np.where(st == "changing")[0]; w = slice(ch[0], ch[-1] + 1)
            e = tr.col("e_ref").astype(float)[w]; t = tr.col("t").astype(float)[w]; rfo = tr.col("rfo").astype(float)[w]
            ap = lateral_rates(t, rfo - e)["accel_p95"]; ac = lateral_rates(t, rfo)["accel_p95"]
            p = tr.write_h5(tmp_path / f"l2_{plant}.h5")
            with h5py.File(str(p), "r") as f:
                wn = curvature_bias(f)["windows"][0]
            rows[plant] = {"peak": float(np.abs(e).max()), "rho": (ac - ap) / ap, "coef": wn.get("slip_transient_coef_m_per_rad"), "share": wn.get("slip_transient_share")}
        k, d = rows["kinematic"], rows["dynamic"]
        assert k["peak"] < 0.04 and k["rho"] < 0.08                                                     # no slip → the loop's own lag only (0.025 / 0.04)
        assert d["peak"] > 2 * k["peak"] and 0.10 <= d["rho"] <= 0.40                                   # 0.080 / 0.19 (Unity 0.16–0.23 / 0.40–0.59)
        assert d["coef"] is not None and -9.0 <= d["coef"] <= -3.0 and d["share"] >= 0.15               # −5.0 m/rad, R² 0.42 → 0.67 (Unity −10.4…−12.2, 0.6 → 0.87)
