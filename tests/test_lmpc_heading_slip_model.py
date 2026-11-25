"""tools/lmpc_heading_slip_model — the steady-sideslip identification and the heading-state replay (T-LMPC-HEADING-SLIP-MEMORY-AT-ARC-EXIT,
2026-11-11), pinned on the 2026-11-11 six-track recordings + six ACC-scenario road arcs (11.3–15.0 m/s). 2026-11-13 (T-LMPC-SLIP-MODEL-REFIT-
HIGH-SPEED): the identification regresses y = β/κ (a ≈ 1.71 m, b ≈ 0.0224 s², y rms < 0.1 m, the settled 15.0 m/s arcs within 3 %); the 11-11
β-space regression (a 1.647, b 0.02034) is kept as the record — it under-read every LMPC-driven arc 12–28 % in the ratio. The hairpin exit at 27.4 s
reads 2.8° under the legacy filter and < 0.6° under the model; mixed / hill arcs within 0.1° under both."""
from __future__ import annotations

from pathlib import Path

import pytest

from tools import lmpc_heading_slip_model as hsm

REPO = Path(__file__).resolve().parents[1]
REC_DIR = REPO / "data" / "recordings"                                                # names in full: retention keeps a recording only when its stamp is literal in the repo
RECS = {"hairpin": REC_DIR / "recording_20261111_194906.h5", "s_loop": REC_DIR / "recording_20261111_194752.h5", "mixed": REC_DIR / "recording_20261111_182846.h5",
        "hill": REC_DIR / "recording_20261111_195203.h5", "sweeping": REC_DIR / "recording_20261111_180212.h5", "highway": REC_DIR / "recording_20261111_195020.h5"}
ACC_ARCS = [REC_DIR / n for n in                                                      # settled κ 0.002 road arcs of the ACC scenarios, 11.3–15.0 m/s
            ("recording_20261111_040953.h5", "recording_20261112_040508.h5", "recording_20261112_040718.h5", "recording_20261112_041220.h5",
             "recording_20261111_130735.h5", "recording_20261111_130513.h5", "recording_20261111_180328.h5")]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in RECS.values()), reason="2026-11-11 six-track recordings not on disk")


def test_fit_in_ratio_space_identifies_the_bicycle_form_on_sixteen_arcs():
    """2026-11-13: y = β/κ regressed on [1, −v²], one point per settled arc; the three 49-s 15.0 m/s arcs (h11 / h9 / h10) pin the high-speed end.
    Seventeen arcs until 2026-11-25: retention deleted recording_20261111_040725 while this file still built its names from fragments."""
    if not all(p.exists() for p in ACC_ARCS):
        pytest.skip("the 11-11 / 11-12 ACC-scenario recordings are not on this machine")
    r = hsm.fit([str(p) for p in list(RECS.values()) + ACC_ARCS])
    assert r["space"] == "ratio" and len(r["rows"]) >= 16
    assert r["a_m"] == pytest.approx(1.714, abs=0.05) and r["b_s2"] == pytest.approx(0.02239, abs=0.001) and 8.2 < r["tangent_speed_mps"] < 9.2
    assert r["rms_y_m"] < 0.1 and r["rms_deg"] < 0.25
    fast = [row for row in r["rows"] if row["speed"] > 14.5]
    assert len(fast) >= 3 and all(abs(row["ratio"] - 1.0) < 0.03 for row in fast)                       # the 15 m/s arcs within 3 %
    assert all(0.8 <= row["ratio"] <= 1.2 for row in r["rows"])                                         # R15 (κ 0.0667) is the 0.84–0.90 outlier
    assert hsm.A_M_DEFAULT == pytest.approx(r["a_m"], abs=0.01) and hsm.B_S2_DEFAULT == pytest.approx(r["b_s2"], abs=0.0003)


def test_fit_in_beta_space_reproduces_the_2026_11_11_identification():
    """The record: the β-space regression lets the hairpin's two ±4–5° rows set both constants — rms 0.22° in β, but the 9.8–12 m/s LMPC arcs 15–28 % short."""
    r = hsm.fit([str(p) for p in RECS.values()], space="beta")
    assert len(r["rows"]) >= 9 and r["space"] == "beta"
    assert r["a_m"] == pytest.approx(hsm.A_M_2026_11_11, abs=0.01) and r["b_s2"] == pytest.approx(hsm.B_S2_2026_11_11, abs=0.0002)
    assert r["rms_deg"] < 0.3 and 8.0 < r["tangent_speed_mps"] < 10.0
    lmpc_arcs = [row for row in r["rows"] if 9.5 < row["speed"] < 12.5]
    assert len(lmpc_arcs) >= 4 and all(row["ratio"] > 1.1 for row in lmpc_arcs)                        # the defect the ratio column exposes


def test_replay_fixes_the_hairpin_exit_and_holds_the_arcs():
    r = hsm.replay(str(RECS["hairpin"]))
    legacy, model = r["none"], r["kappa_scheduled"]
    assert legacy["exits"] and legacy["exits"][0]["t0_s"] == pytest.approx(27.4, abs=0.3)
    assert legacy["exits"][0]["error_deg"] > 2.0 and model["exits"][0]["error_deg"] < 0.6          # 0.44° on the 11-11 pair, 0.51° on the 11-13 pair
    assert all(abs(a["steady_err_deg"]) < 0.7 for a in model["arcs"])


@pytest.mark.parametrize("track", ["mixed", "hill"])
def test_replay_leaves_the_promoted_arcs_and_their_yaw_lead_untouched(track):
    r = hsm.replay(str(RECS[track]))
    for a_leg, a_mod in zip(r["none"]["arcs"], r["kappa_scheduled"]["arcs"]):
        assert abs(a_mod["steady_err_deg"]) < 0.1 and abs(a_leg["steady_err_deg"]) < 0.1
        assert abs(a_mod["fast_corr"] - a_leg["fast_corr"]) < 0.25 and (a_mod["fast_corr"] > 0) == (a_leg["fast_corr"] > 0)


def test_path_arc_slip_reports_the_lane_change_windows_and_the_kappa_source(tmp_path, capsys):
    """2026-11-13 (T-LMPC-SLIP-MODEL-ON-REFERENCE-CURVATURE): on a lane change the slip follows the PATH's κ; `reference` schedules β_ss on it.
    The harness trace with Unity's measured 1.10× manoeuvre slip: the per-window fit of (a − b·v²) reads above the model (κ_car/κ_path > 1 on the
    harness too) and the heading-state residual is smaller under `reference` than under `road_gt`; the CLI prints the window without crashing
    (2026-11-13: `main()` iterated the `path_arcs` list as a model dict — a traceback after the first line on every lane-change recording)."""
    import tests.lane_change_harness as H
    cfg = H._harness_cfg(behavior_overrides={"enabled": True, "tracking_overhead_ratio": 0.0}); cfg["trajectory"]["mpc"]["mpc_heading_slip_curvature_source"] = "road_gt"; cfg["trajectory"]["mpc"]["mpc_heading_error_source"] = "body_minus_slow_slip"   # the reproducer runs on the heading state it was measured against (the base is course_yaw_lead since 2026-11-13 evening)   # the 11-12 gate's path (ρ 0)
    tr = H.run_l2_pass_slow_lead(gap0=120.0, duration_s=45.0, cfg=cfg, plant="dynamic")   # 2026-11-13 PM: the sideslip plant (steady + transient), the mechanism Unity has
    p = tr.write_h5(tmp_path / "l2_slip.h5")
    r = hsm.replay(str(p))
    arcs = r["path_arcs"]; assert len(arcs) == 1
    a = arcs[0]
    assert abs(a["corr_slip_kappa"]) > 0.75 and 0.9 < a["ratio_measured_over_model"] < 1.6   # dynamic plant: corr 0.82 (Unity 0.88 — the transient), ratio = the steady law × κ_car/κ_path
    assert a["residual_p95_deg_reference"] < 0.85 * a["residual_p95_deg_road_gt"]   # dynamic plant 0.53 vs 0.70 (0.76; Unity 0.51–0.66 vs 0.87–0.97 = 0.6–0.7): the TRANSIENT stays under `reference`
    import h5py
    with h5py.File(p, "r") as f:
        d = hsm._load(f)
    hs_ref = hsm.heading_state(d, hsm.A_M_DEFAULT, hsm.B_S2_DEFAULT, "kappa_scheduled", kappa_source="reference")
    hs_road = hsm.heading_state(d, hsm.A_M_DEFAULT, hsm.B_S2_DEFAULT, "kappa_scheduled", kappa_source="road_gt")
    import numpy as np
    assert np.abs(hs_road["steady"]).max() == 0.0 and np.abs(hs_ref["steady"]).max() > 0.005   # road κ 0 → nothing; path κ → β_ss
    assert hsm.main(["hsm", "replay", "--source", "reference", str(p)]) == 0                   # the CLI on a recording WITH a lane change
    out = capsys.readouterr().out
    assert "lane-change arcs" in out and "kappa_scheduled" in out and "Traceback" not in out


def test_recording_without_a_lane_change_has_no_path_arcs():
    from pathlib import Path
    import json
    p = str(Path(__file__).resolve().parents[1] / "data" / "recordings" / "recording_20261112_184720.h5")   # highway_65 OFF, 2026-11-12 gate control
    if not Path(p).exists():
        pytest.skip("the 2026-11-12 highway_65 control recording is not on this machine")
    r = hsm.replay(p)
    assert r["path_arcs"] == []
    assert hsm.replay(p, kappa_source="reference")["kappa_scheduled"] == r["kappa_scheduled"]   # no path → identical replay


def test_unity_gate_windows_read_within_15pct_of_the_2026_11_13_constants():
    """The 06:xx 2026-11-13 L2 gate (reference source, 14.5 m/s): the per-window ratio against the refit is 1.07–1.14 — the manoeuvre's transient
    residual (κ_car/κ_path 1.26, β lagging κ_path 0.2 s) — and the flag that read 1.22–1.29 against the 11-11 pair clears. Validation, not identification."""
    p = REPO / "data" / "recordings" / "recording_20261113_062300.h5"
    if not p.exists():
        pytest.skip("the 2026-11-13 06:23 lane-change gate recording is not on this machine")
    arcs = hsm.replay(str(p), kappa_source="reference")["path_arcs"]
    assert len(arcs) == 1 and 14.0 < arcs[0]["speed_mps"] < 15.0
    assert 1.0 < arcs[0]["ratio_measured_over_model"] < 1.15 and not arcs[0]["high_speed_residual"]
    old = hsm.path_arc_slip(hsm._load(__import__("h5py").File(str(p), "r")), hsm.A_M_2026_11_11, hsm.B_S2_2026_11_11)[0]
    assert old["ratio_measured_over_model"] > 1.2 and old["high_speed_residual"]
    assert arcs[0]["residual_p95_deg_reference"] < old["residual_p95_deg_reference"]
