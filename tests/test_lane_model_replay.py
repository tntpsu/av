"""Lane-model identity on real recordings (T-CAP-MULTILANE-HIGHWAY Phase 2, 2026-11-11): the LaneModel rebuilt from the recorded GT state
reproduces Unity's selected-lane cross-track to the float on every golden — the mechanism check that gated the orchestrator change."""
from __future__ import annotations

from pathlib import Path

import h5py
import pytest

from tools.lane_model_replay import IDENTITY_TOL_M, golden_paths, replay

GOLDENS = [p for p in golden_paths() if p.exists()]
pytestmark = pytest.mark.skipif(not GOLDENS, reason="goldens not on disk")


@pytest.mark.parametrize("path", GOLDENS, ids=lambda p: Path(p).name)
def test_lane_model_reproduces_unitys_selected_lane_cross_track(path):
    with h5py.File(path, "r") as f:
        r = replay(f, stride=3)
    assert r["status"] == "ok", r
    assert r["n"] > 200 and r["max_abs_diff_m"] <= IDENTITY_TOL_M
    assert set(r["sources"]) <= {"derived", "gt"}     # pre-rebuild goldens derive the two-lane geometry from the recorded offsets
