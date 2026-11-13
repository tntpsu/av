"""tools/gt_path_curvature_replay — Unity's GetPathCurvature replayed offline on the track geometry (T-GT-PATH-CURVATURE-GRADE-ARTEFACT, 2026-11-13).
The legacy 3-D formula (Vector3.Angle of 3-D path directions, sign −Sign(Dot(Cross, up)) with Mathf.Sign(0) = +1) reads hill_highway's grade ramps as
curvature: −0.0176 / −0.0177 at every 5 m grade boundary, negative on the climb and the descent (the recording reads exactly that); the plan-view formula
of the rebuilt player reads 0 there, both read +0.0100 on the R100 arcs, and on every flat track the two are identical (y constant)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tools import gt_path_curvature_replay as gr

REPO = Path(__file__).resolve().parents[1]
HILL = REPO / "tracks" / "hill_highway.yml"
FLAT = ["sweeping_highway", "highway_65", "mixed_radius", "s_loop", "hairpin_15"]


@pytest.fixture(scope="module")
def hill():
    return gr.summarize(str(HILL))


def test_hill_grade_boundaries_read_as_curvature_in_3d_and_zero_in_plan_view(hill):
    b = hill["grade_boundaries"]
    assert len(b) == 12
    legacy_min = min(w["legacy_min"] for w in b)
    assert legacy_min == pytest.approx(-0.0177, abs=0.0005)                      # the recording's −0.0177
    assert sum(1 for w in b if w["legacy_min"] < -0.014) >= 6                     # the 0.025 → 0.05 and 0.05 → 0.025 steps
    assert all(abs(w["horizontal_min"]) < 1e-6 for w in b if w["horizontal_max"] < 0.005)   # plan view: nothing on a straight grade ramp
    assert all(w["legacy_min"] <= 0.0 for w in b)                                 # negative on the climb AND the descent (the degenerate sign)


def test_hill_arcs_read_the_same_in_both_formulas(hill):
    s, leg, hor = hill["s"], hill["legacy"], hill["horizontal"]
    arc = (s > 168) & (s < 188)                                                   # inside the first R100 left arc (odo 165 + 0.5 rad·100 m)
    assert leg[arc].mean() == pytest.approx(0.0100, abs=1e-4) and hor[arc].mean() == pytest.approx(0.0100, abs=1e-4)
    assert np.abs(leg[arc] - hor[arc]).max() < 1e-6


@pytest.mark.parametrize("track", FLAT)
def test_flat_tracks_are_bit_identical(track):
    r = gr.summarize(str(REPO / "tracks" / f"{track}.yml"))
    assert r["grade_boundaries"] == [] and r["max_abs_diff"] < 1e-9


def test_synthetic_arc_on_a_grade_keeps_its_plan_view_curvature():
    """An R100 left arc climbing at 5 %: the plan-view κ is 1/100; the 3-D formula mixes the pitch into the angle."""
    track = {"sample_spacing": 1.0, "segments": [{"type": "straight", "length": 40, "grade": 0.05},
                                                 {"type": "arc", "radius": 100, "angle_deg": 60, "direction": "left", "grade": 0.05},
                                                 {"type": "straight", "length": 40, "grade": 0.05}]}
    pc = gr.PathCurvature(gr.build_path(track))
    s = np.arange(50.0, 130.0, 0.5)
    hor = np.array([pc.kappa(x, "horizontal") for x in s]); leg = np.array([pc.kappa(x, "legacy_3d") for x in s])
    assert hor.mean() == pytest.approx(0.0100, abs=2e-4) and hor.std() < 1e-3       # 1 m chords under a 3 m window quantise the estimate
    assert leg.mean() == pytest.approx(0.0100, abs=2e-4) and leg.mean() < hor.mean()   # the 3-D angle of two equally pitched directions is cos(pitch)× the yaw change


def test_recording_minimum_matches_the_legacy_formula():
    p = REPO / "data" / "recordings" / "recording_20261113_093706.h5"
    if not p.exists():
        pytest.skip("the 2026-11-13 hill recording is not on this machine")
    import h5py
    with h5py.File(p, "r") as f:
        kgt = f["ground_truth/path_curvature"][:].astype(float); kmap = f["control/curvature_map_abs"][:].astype(float)
        assert "vehicle/path_curvature_horizontal_projection" not in f            # a legacy-player file
    rec_min = float(kgt[kmap < 0.0005].min())
    assert rec_min == pytest.approx(min(w["legacy_min"] for w in gr.summarize(str(HILL))["grade_boundaries"]), abs=2e-4)
