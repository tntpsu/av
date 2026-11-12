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
