"""tools/lmpc_heading_slip_model — the steady-sideslip identification and the heading-state replay (T-LMPC-HEADING-SLIP-MEMORY-AT-ARC-EXIT,
2026-11-11), pinned on the 2026-11-11 recordings: a ≈ 1.65 m, b ≈ 0.0203 s² (sign change 9.0 m/s), rms < 0.3°; the hairpin exit at 27.4 s reads
2.8° under the legacy filter and < 0.6° under the model; mixed / hill arcs within 0.1° under both."""
from __future__ import annotations

from pathlib import Path

import pytest

from tools import lmpc_heading_slip_model as hsm

REPO = Path(__file__).resolve().parents[1]
RECS = {n: REPO / f"data/recordings/recording_20261111_{s}.h5" for n, s in
        (("hairpin", "194906"), ("s_loop", "194752"), ("mixed", "182846"), ("hill", "195203"), ("sweeping", "180212"), ("highway", "195020"))}
pytestmark = pytest.mark.skipif(not all(p.exists() for p in RECS.values()), reason="2026-11-11 six-track recordings not on disk")


def test_fit_identifies_the_bicycle_form_on_ten_arcs():
    r = hsm.fit([str(p) for p in RECS.values()])
    assert len(r["rows"]) >= 9
    assert r["a_m"] == pytest.approx(1.65, abs=0.1) and r["b_s2"] == pytest.approx(0.0203, abs=0.002)
    assert r["rms_deg"] < 0.3 and 8.0 < r["tangent_speed_mps"] < 10.0
    assert all(abs(row["residual_deg"]) < 0.7 for row in r["rows"])


def test_replay_fixes_the_hairpin_exit_and_holds_the_arcs():
    r = hsm.replay(str(RECS["hairpin"]))
    legacy, model = r["none"], r["kappa_scheduled"]
    assert legacy["exits"] and legacy["exits"][0]["t0_s"] == pytest.approx(27.4, abs=0.3)
    assert legacy["exits"][0]["error_deg"] > 2.0 and model["exits"][0]["error_deg"] < 0.6
    assert all(abs(a["steady_err_deg"]) < 0.7 for a in model["arcs"])


@pytest.mark.parametrize("track", ["mixed", "hill"])
def test_replay_leaves_the_promoted_arcs_and_their_yaw_lead_untouched(track):
    r = hsm.replay(str(RECS[track]))
    for a_leg, a_mod in zip(r["none"]["arcs"], r["kappa_scheduled"]["arcs"]):
        assert abs(a_mod["steady_err_deg"]) < 0.1 and abs(a_leg["steady_err_deg"]) < 0.1
        assert abs(a_mod["fast_corr"] - a_leg["fast_corr"]) < 0.25 and (a_mod["fast_corr"] > 0) == (a_leg["fast_corr"] > 0)


def test_path_arc_slip_reports_the_lane_change_windows_and_the_kappa_source(tmp_path):
    """2026-11-13 (T-LMPC-SLIP-MODEL-ON-REFERENCE-CURVATURE): on a lane change the slip follows the PATH's κ; `reference` schedules β_ss on it.
    The harness trace with Unity's measured 1.35× slip: the per-window fit of (a − b·v²) reads 1.35× the model (the HIGH-SPEED RESIDUAL flag)
    and the heading-state residual is smaller under `reference` than under `road_gt`."""
    import tests.lane_change_harness as H
    cfg = H._harness_cfg(behavior_overrides={"enabled": True}); cfg["trajectory"]["mpc"]["mpc_heading_slip_curvature_source"] = "road_gt"
    tr = H.run_l2_pass_slow_lead(gap0=120.0, duration_s=45.0, cfg=cfg, body_slip=True, slip_scale=1.35)
    p = tr.write_h5(tmp_path / "l2_slip.h5")
    r = hsm.replay(str(p))
    arcs = r["path_arcs"]; assert len(arcs) == 1
    a = arcs[0]
    assert abs(a["corr_slip_kappa"]) > 0.9 and 1.2 < a["ratio_measured_over_model"] < 1.8 and a["high_speed_residual"]   # corr < 0 above 9 m/s (a − b·v² < 0); 1.35 × κ_car/κ_path (the car tracks a displaced path) ≈ 1.56
    assert a["residual_p95_deg_reference"] < 0.6 * a["residual_p95_deg_road_gt"]
    import h5py
    with h5py.File(p, "r") as f:
        d = hsm._load(f)
    hs_ref = hsm.heading_state(d, hsm.A_M_2026_11_11, hsm.B_S2_2026_11_11, "kappa_scheduled", kappa_source="reference")
    hs_road = hsm.heading_state(d, hsm.A_M_2026_11_11, hsm.B_S2_2026_11_11, "kappa_scheduled", kappa_source="road_gt")
    import numpy as np
    assert np.abs(hs_road["steady"]).max() == 0.0 and np.abs(hs_ref["steady"]).max() > 0.005   # road κ 0 → nothing; path κ → β_ss


def test_recording_without_a_lane_change_has_no_path_arcs():
    from pathlib import Path
    import json
    p = str(Path(__file__).resolve().parents[1] / "data" / "recordings" / "recording_20261112_184720.h5")   # highway_65 OFF, 2026-11-12 gate control
    if not Path(p).exists():
        pytest.skip("the 2026-11-12 highway_65 control recording is not on this machine")
    r = hsm.replay(p)
    assert r["path_arcs"] == []
    assert hsm.replay(p, kappa_source="reference")["kappa_scheduled"] == r["kappa_scheduled"]   # no path → identical replay
