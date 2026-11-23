"""
The 2026-10-05 goldens as WITNESSES (golden re-registration, 2026-11-22).

The current goldens all score 99-100, so they exercise only the top of every scoring curve: a scorer change that stopped
charging a 0.58 m hairpin miss, a lap at half the allowed speed or a growing oscillation would leave every one of them
untouched. These six recordings - the PP-era stack on the real-time player - are the ones the scorer must keep marking
down. Each breach below was a strict xfail in `conftest.GOLDEN_BELOW_FLOOR` while these files were the goldens; here it
is a plain assertion, and the overall score stays pinned so a drift at the LOW end of a curve is caught too.

They are not baselines: nothing here says what the stack does today (tests/test_scoring_regression.py does).

Run: pytest tests/test_golden_witnesses.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from conftest import COMFORT_GATES, SCORE_TOLERANCE, legacy_golden_recording_path, load_golden_manifest  # noqa: E402
from drive_summary_core import analyze_recording_summary  # noqa: E402

_LEGACY = load_golden_manifest().get("legacy_tracks", {})
_TRACKS = sorted(_LEGACY.get("tracks", {})) or ["s_loop"]

# layer -> the bar the witness must stay UNDER. 60 / 80 are the drift floors; 95 is the pass bar.
MUST_STAY_BELOW: dict[str, dict[str, float]] = {
    "s_loop":           {"Trajectory": 80.0, "SpeedCompliance": 60.0},    # 0.34 m RMS off centre on R40; 0.49 of the allowed speed
    "hairpin_15":       {"Trajectory": 60.0, "SpeedCompliance": 95.0},    # 0.58 m RMS / 1.18 m P95 on R15
    "hill_highway":     {"SpeedCompliance": 60.0},                        # 0.56 of allowed, curve cap binding
    "sweeping_highway": {"Control": 95.0, "Trajectory": 95.0},            # the 0.5 Hz oscillation growing over the kappa 0.0033 arc
    "mixed_radius":     {"SpeedCompliance": 95.0},                        # 0.78 of allowed
}
LATERAL_P95_OVER_GATE = ("s_loop", "hairpin_15")


@pytest.fixture(scope="module")
def summaries() -> dict:
    cache: dict = {}

    def get(track_id: str) -> dict:
        if track_id not in cache:
            path = legacy_golden_recording_path(track_id)
            if path is None:
                pytest.skip(f"{track_id} witness recording not on disk")
            cache[track_id] = analyze_recording_summary(path)
        return cache[track_id]
    return get


@pytest.mark.parametrize("track_id", _TRACKS)
def test_witness_overall_score_holds(summaries, track_id: str) -> None:
    documented = float(_LEGACY["documented_scores"][track_id])
    overall = float(summaries(track_id)["executive_summary"]["overall_score"])
    assert abs(overall - documented) <= SCORE_TOLERANCE, (
        f"{track_id} witness scores {overall:.1f}, documented {documented:.1f} - the scorer moved at the low end of a curve"
    )


@pytest.mark.parametrize("track_id,layer", [(t, l) for t, bars in MUST_STAY_BELOW.items() for l in bars])
def test_witness_layer_stays_marked_down(summaries, track_id: str, layer: str) -> None:
    score = float(summaries(track_id)["layer_scores"][layer])
    bar = MUST_STAY_BELOW[track_id][layer]
    assert score < bar, f"{track_id} witness {layer} {score:.1f} >= {bar:.0f} - the scorer stopped charging a known defect"


@pytest.mark.parametrize("track_id", LATERAL_P95_OVER_GATE)
def test_witness_lateral_p95_stays_over_the_gate(summaries, track_id: str) -> None:
    p95 = float(summaries(track_id)["path_tracking"]["lateral_error_adj_p95"])
    assert p95 > COMFORT_GATES["lateral_p95_max"], f"{track_id} witness at-car lateral P95 {p95:.3f} m is inside the gate"


def test_the_witnesses_are_not_the_goldens() -> None:
    manifest = load_golden_manifest()
    assert set(manifest["tracks"].values()).isdisjoint(_LEGACY["tracks"].values())
    assert _LEGACY["recorded_at"] < manifest["recorded_at"]
