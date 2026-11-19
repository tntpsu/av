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
from control.sideslip_plant import NEUTRAL_BICYCLE_2026_11_13, A_M, B_S2, model_lead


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
            cfg = H._harness_cfg(behavior_overrides={"enabled": True, "tracking_overhead_ratio": 0.0}); cfg["trajectory"]["mpc"]["mpc_heading_error_source"] = "body_minus_slow_slip"   # the reproducer runs on the heading state it was measured against (the base is course_yaw_lead since 2026-11-13 evening)      # the 11-13 06:xx gate's path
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


class TestCourseYawLead:
    """Stage 1b (2026-11-13): `mpc_heading_error_source: course_yaw_lead` on the dynamic plant through the production helper — the explicit lead
    T(v)·LP(ψ̇) replaces the damping the sideslip transient supplied by accident: step ζ 0.04 / 0.08 / 0.08 → 0.44 / 0.36 / 0.29 at 9.9 / 12 / 14.5 m/s,
    every settled arc still 0.000 (ψ̇ = 0 there), the lane-change controller overhead 0.31 → 0.14 at today's sizing; the kinematic plant is identical
    (its heading IS its course and the plant's yaw rate equals v·κ on its arcs)."""

    @staticmethod
    def _zeta(d, dt=SC.FRAME_DT):
        s = np.sign(d); zc = np.where(np.diff(s) != 0)[0]; peaks = [float(np.max(np.abs(d[a:b]))) for a, b in zip(zc[:-1], zc[1:]) if b - a > 2]
        if len(peaks) < 2 or peaks[0] < 1e-4 or peaks[1] < 1e-4:
            return float("nan")
        ln = np.log(peaks[1] / peaks[0]); return float(-ln / np.sqrt(np.pi ** 2 + ln ** 2))

    @pytest.mark.parametrize("v,zeta_today_max,zeta_lead_min", [(9.9, 0.12, 0.30), (12.0, 0.15, 0.25), (14.5, 0.15, 0.20)])
    def test_step_damping_ratio_rises_at_every_lmpc_speed(self, v, zeta_today_max, zeta_lead_min):
        dA = SC.run_closed_loop(0.0, v, n_frames=400, d0_right=0.3, cfg=_cfg(), plant="dynamic")["d"]
        dC = SC.run_closed_loop(0.0, v, n_frames=400, d0_right=0.3, cfg=_cfg("course_yaw_lead"), plant="dynamic")["d"]
        zA, zC = self._zeta(dA), self._zeta(dC); t = np.arange(len(dA)) * SC.FRAME_DT
        assert zA < zeta_today_max and zC > zeta_lead_min, (zA, zC)
        assert np.sqrt(np.mean(dC[t > 10] ** 2)) < np.sqrt(np.mean(dA[t > 10] ** 2))          # settles faster

    @pytest.mark.parametrize("kappa,v", [(0.010, 9.8), (-0.005, 12.0), (0.0033, 12.0), (0.002, 15.0), (0.0048, 14.5)])
    def test_settled_arcs_are_untouched(self, kappa, v):
        d = SC.run_closed_loop(kappa, v, n_frames=500, cfg=_cfg("course_yaw_lead"), plant="dynamic")["d"][-120:]
        assert abs(d.mean()) <= 0.002 and d.std() <= 0.003

    def test_lane_change_overhead_drops_at_todays_sizing(self, tmp_path):
        import tests.lane_change_harness as H
        from tools.lane_compliance import lateral_rates
        rows = {}
        for mode in ("body_minus_slow_slip", "course_yaw_lead"):
            cfg = H._harness_cfg(behavior_overrides={"enabled": True}); cfg["trajectory"]["mpc"]["mpc_heading_error_source"] = mode
            tr = H.run_l2_pass_slow_lead(gap0=120.0, duration_s=45.0, cfg=cfg, plant="dynamic")
            st = tr.col("state").astype(str); ch = np.where(st == "changing")[0]; w = slice(ch[0], ch[-1] + 1)
            e = tr.col("e_ref").astype(float)[w]; t = tr.col("t").astype(float)[w]; rfo = tr.col("rfo").astype(float)[w]
            ap = lateral_rates(t, rfo - e)["accel_p95"]; ac = lateral_rates(t, rfo)["accel_p95"]; s_, _ = H.score(tr, tmp_path / f"l2_{mode}.h5")
            rows[mode] = {"rho": (ac - ap) / ap, "success": s_["n_success"], "peak": float(np.abs(e).max())}
        assert rows["course_yaw_lead"]["success"] == 1 and rows["body_minus_slow_slip"]["success"] == 1
        assert rows["course_yaw_lead"]["rho"] < 0.6 * rows["body_minus_slow_slip"]["rho"] and rows["course_yaw_lead"]["rho"] <= 0.20   # 0.14 vs 0.31
        assert rows["course_yaw_lead"]["peak"] < 0.15                                                                                  # the trade: 0.105 vs 0.056

    def test_kinematic_plant_is_identical(self):
        a = SC.run_closed_loop(0.0, 12.0, n_frames=300, d0_right=0.3, cfg=_cfg(), plant="kinematic")["d"]
        b = SC.run_closed_loop(0.0, 12.0, n_frames=300, d0_right=0.3, cfg=_cfg("course_yaw_lead"), plant="kinematic")["d"]
        assert np.allclose(a, b, atol=2e-3)


class TestCourseYawLeadReference:
    """Stage 1c (2026-11-13 evening): `mpc_heading_lead_reference: path_extrapolated` — the course lead compares the yaw rate with the mean path
    curvature over the next v·T (the heading error extrapolated T ahead against the path T ahead), not with κ AT THE CAR (`at_car`, the 1b form
    that read the QP's preview-driven pre-steer as a heading-error rate). On the dynamic plant: step ζ identical to 1b (κ̄ = 0 on a straight), settled
    arcs 0 (κ̄ = κ), every LMPC κ-step ENTRY with preview below BOTH the 1b lead and body_minus_slow_slip (R100 at 12 m/s 0.245 / 0.203 → 0.13), the
    lane-change controller overhead 0.31 → ≈ 0 with the path error held. The filed yaw-rate-INNOVATION lead (r − v·tan δ/L_eff) was REFUTED on this
    plant the same evening: ζ −0.17 / −0.40 at 12 / 14.5 m/s with either sign — no derivative content, only a derivative of the error damps."""

    @staticmethod
    def _cfg(mode="body_minus_slow_slip", reference=None):
        cfg = SC._production_cfg(); cfg["trajectory"]["mpc"]["mpc_heading_error_source"] = mode
        if reference:
            cfg["trajectory"]["mpc"]["mpc_heading_lead_reference"] = reference
        return cfg

    @pytest.mark.parametrize("v,zeta_min", [(9.9, 0.30), (12.0, 0.25), (14.5, 0.20)])
    def test_step_damping_equals_the_1b_lead(self, v, zeta_min):
        dA = SC.run_closed_loop(0.0, v, n_frames=400, d0_right=0.3, cfg=self._cfg("course_yaw_lead", "at_car"), plant="dynamic")["d"]
        dB = SC.run_closed_loop(0.0, v, n_frames=400, d0_right=0.3, cfg=self._cfg("course_yaw_lead"), plant="dynamic")["d"]
        zA, zB = TestCourseYawLead._zeta(dA), TestCourseYawLead._zeta(dB)
        assert zB > zeta_min and abs(zB - zA) < 0.03, (zA, zB)          # κ̄ = 0 on a straight: the two references are the same lead

    @pytest.mark.parametrize("kappa,v", [(0.010, 9.9), (0.010, 12.0), (-0.005, 12.0), (0.0033, 12.0), (0.0048, 14.5)])
    def test_kappa_step_entry_with_preview_beats_both_the_1b_lead_and_the_base(self, kappa, v):
        peaks = {}
        for name, cfg in (("body", self._cfg()), ("at_car", self._cfg("course_yaw_lead", "at_car")), ("extrapolated", self._cfg("course_yaw_lead"))):
            d = SC.run_closed_loop(kappa, v, n_frames=320, cfg=cfg, plant="dynamic")["d"]; t = np.arange(len(d)) * SC.FRAME_DT
            w = (t > 40.0 / v - 1.0) & (t < 40.0 / v + 3.0)                 # Path: 40 m straight then the arc; the QP sees the step in its horizon
            peaks[name] = float(np.abs(d[w]).max())
        assert peaks["at_car"] > peaks["body"]                              # the 1b defect: the at-car lead fights the pre-steer
        assert peaks["extrapolated"] < 0.95 * peaks["body"] and peaks["extrapolated"] < 0.75 * peaks["at_car"], peaks   # 9.9 m/s R100: 0.057 vs 0.064 / 0.079; 12 m/s: 0.13 vs 0.20 / 0.245

    @pytest.mark.parametrize("kappa,v", [(0.010, 9.8), (-0.005, 12.0), (0.0048, 14.5)])
    def test_settled_arcs_are_untouched(self, kappa, v):
        d = SC.run_closed_loop(kappa, v, n_frames=500, cfg=self._cfg("course_yaw_lead"), plant="dynamic")["d"][-120:]
        assert abs(d.mean()) <= 0.002 and d.std() <= 0.003

    def test_lane_change_overhead_vanishes_with_the_path_error_held(self, tmp_path):
        import tests.lane_change_harness as H
        from tools.lane_compliance import lateral_rates
        rows = {}
        for name, ref in (("at_car", "at_car"), ("extrapolated", None)):
            cfg = H._harness_cfg(behavior_overrides={"enabled": True}); cfg["trajectory"]["mpc"]["mpc_heading_error_source"] = "course_yaw_lead"
            if ref:
                cfg["trajectory"]["mpc"]["mpc_heading_lead_reference"] = ref
            tr = H.run_l2_pass_slow_lead(gap0=120.0, duration_s=45.0, cfg=cfg, plant="dynamic")
            st = tr.col("state").astype(str); ch = np.where(st == "changing")[0]; w = slice(ch[0], ch[-1] + 1)
            e = tr.col("e_ref").astype(float)[w]; t = tr.col("t").astype(float)[w]; rfo = tr.col("rfo").astype(float)[w]
            ap = lateral_rates(t, rfo - e)["accel_p95"]; ac = lateral_rates(t, rfo)["accel_p95"]; s_, _ = H.score(tr, tmp_path / f"l2_{name}.h5")
            rows[name] = {"rho": (ac - ap) / ap, "success": s_["n_success"], "peak": float(np.abs(e).max())}
        assert rows["extrapolated"]["success"] == 1
        assert rows["extrapolated"]["rho"] <= 0.05 and rows["extrapolated"]["rho"] < rows["at_car"]["rho"]       # −0.015 vs 0.14 (today's base 0.31)
        kdot = (float(cfg["trajectory"]["lateral_accel_budget_g"]) / 0.10) ** 1.5                     # the path's peak κ̇ ∝ T⁻³ ∝ a^1.5 (budget 0.10 → 0.12 g: × 1.31)
        assert rows["extrapolated"]["peak"] < 0.08 * kdot and rows["extrapolated"]["peak"] < rows["at_car"]["peak"]   # 0.062 vs 0.100 at 0.10 g; 0.085 vs 0.139 at 0.12
