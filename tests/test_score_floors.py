"""Score floor registry tests.

These tests assert that the overall score and key layer scores from the
latest recording of each track stay above the floors committed in
tests/scores.json.

WHY THIS MATTERS
----------------
Without score floor tests, a config change that fixes one bug can silently
regress another layer and only reveal itself after a Unity run.  By
committing floors after each validated run, any regression is caught
locally before the next drive.

HOW TO USE
----------
1. After a good Unity run, check the score breakdown in the analyzer.
2. Update tests/scores.json with the new floors (raise, never lower):

       python tools/update_score_floor.py --track sloop --score 92.5

3. Run pytest locally to confirm the floors hold on the latest recording.

SKIPPING IN CI
--------------
These tests require HDF5 recording files which are not committed to git.
They automatically skip when no recording is found for a track, so CI
passes without recordings.

TRACK DETECTION
---------------
The test finds the latest recording matching a track by scanning
data/recordings/*.h5 and reading the 'track_name' attribute (or falling
back to filename heuristics).
"""

import json
import sys
import pytest
from pathlib import Path

_ROOT      = Path(__file__).resolve().parent.parent
_FLOORS    = _ROOT / "tests" / "scores.json"
_REC_DIR   = _ROOT / "data" / "recordings"

sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "tools"))
sys.path.insert(0, str(_ROOT / "tools" / "debug_visualizer"))

MIN_SAMPLE_FRAMES = 200


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_floors() -> dict:
    with open(_FLOORS) as f:
        return json.load(f)["floors"]


def _recording_track_id(p: Path) -> str | None:
    """Extract track_id from an HDF5 recording, or None if unidentifiable.

    Checks in order:
      1. f.attrs["track_name"]  (legacy direct attribute)
      2. f.attrs["metadata"] JSON blob → recording_provenance.track_id  (current format)
      3. Top-level group key heuristic
      4. Filename heuristic
    Returns None when none of the checks can identify a track (truly untagged recordings).
    """
    import json as _json
    import h5py
    try:
        with h5py.File(p, "r") as f:
            # 1. Legacy direct attribute
            if "track_name" in f.attrs:
                return str(f.attrs["track_name"]).lower()
            # 2. Current JSON metadata blob
            if "metadata" in f.attrs:
                try:
                    meta = _json.loads(str(f.attrs["metadata"]))
                    tid = (
                        meta.get("recording_provenance", {}).get("track_id")
                        or meta.get("track_id")
                    )
                    if tid:
                        return str(tid).lower()
                except Exception:
                    pass
            # 3. Top-level group key heuristic (very old recordings)
            all_keys = " ".join(f.keys()).lower()
            for known in ("sloop", "highway", "hairpin", "mixed", "autobahn"):
                if known in all_keys:
                    return known
    except Exception:
        pass
    return None  # truly untagged — caller may use as wildcard fallback


def _is_track_sample(p: Path) -> bool:
    """A track's sample is a production drive of usable length — the rule every freshest-per-track picker applies
    (`suite_history.latest_per_track`, the lint test's `_fresh_per_track`). An EXPERIMENT recording (steer injection, a
    `config/exp_*.yaml` overlay) measures its arm, not the track: with floors near today's scores a daytime A/B run would
    trip the nightly as a REAL_BREAK (T-SCORE-FLOOR-PICKER-EXPERIMENT, 2026-11-22)."""
    import h5py
    from backend.invariant_lint import experiment_arm
    try:
        with h5py.File(p, "r") as f:
            return "vehicle/unity_time" in f and len(f["vehicle/unity_time"]) >= MIN_SAMPLE_FRAMES and not experiment_arm(f)
    except Exception:
        return False


def _find_latest_recording(track: str) -> Path | None:
    """Return the most recently modified .h5 recording that is likely for *track*."""
    if not _REC_DIR.exists():
        return None

    track_key = track.lower().replace("_", "")
    candidates = []
    untagged = []

    for p in _REC_DIR.glob("recording_*.h5"):
        tid = _recording_track_id(p)
        if tid is None:
            # Untagged recording — keep as wildcard fallback
            untagged.append(p)
        elif tid.replace("_", "") == track_key:      # the id itself: a scenario ON the track (`s_loop_…`) is another sample
            candidates.append(p)
        # If tid is set but doesn't match this track, skip — don't use as fallback.

        # Also apply filename heuristic for any recording (belt-and-suspenders)
        if not candidates or p not in candidates:
            if track_key in p.name.lower().replace("_", "") and p not in candidates:
                candidates.append(p)

    if candidates:
        return next((p for p in sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True) if _is_track_sample(p)), None)

    # Fallback: accept most recent untagged recording (user runs one track at a time,
    # older recordings lack metadata). Tagged recordings that didn't match are excluded.
    all_recs = sorted(untagged, key=lambda p: p.stat().st_mtime, reverse=True)
    return all_recs[0] if all_recs else None


def _run_analysis(recording_path: Path) -> dict:
    """Run drive_summary_core analysis and return the full result dict."""
    from drive_summary_core import analyze_recording_summary  # type: ignore
    result = analyze_recording_summary(recording_path)
    return result


def _is_cadence_invalid(result: dict) -> bool:
    """Return True if the run is flagged cadence-invalid by the analyzer.

    Cadence-invalid runs are explicitly excluded from tuning comparison
    (marked 'Run excluded from tuning' in key_issues).  They should not
    be used to update or enforce score floors because their scores are
    distorted by E2E latency spikes, not by code regressions.
    """
    issues = result.get("executive_summary", {}).get("key_issues", [])
    return any("cadence" in str(i).lower() for i in issues)


# ---------------------------------------------------------------------------
# Parametrized score floor tests
# ---------------------------------------------------------------------------

def _floor_params():
    """Generate (track, floor_dict) pairs from scores.json."""
    floors = _load_floors()
    return [(track, floor) for track, floor in floors.items()]


@pytest.mark.parametrize("track,floor", _floor_params())
def test_overall_score_meets_floor(track, floor):
    """Overall score for the latest recording must be ≥ the committed floor."""
    recording = _find_latest_recording(track)
    if recording is None:
        pytest.skip(f"No recording found for track '{track}' in {_REC_DIR}")

    result   = _run_analysis(recording)

    if _is_cadence_invalid(result):
        pytest.skip(
            f"Track '{track}': latest recording {recording.name} is cadence-invalid "
            f"(E2E latency spikes distort the score). "
            f"Re-run in Unity to get a valid comparison against the floor."
        )

    score    = result.get("executive_summary", {}).get("overall_score")

    if score is None:
        pytest.skip(f"overall_score not found in analysis result for {recording.name}")

    floor_val = float(floor["overall"])
    assert float(score) >= floor_val, (
        f"Track '{track}': overall score {score:.1f} < floor {floor_val:.1f}. "
        f"Recording: {recording.name}. "
        f"Update scores.json if this is a known regression and the floor needs lowering."
    )


@pytest.mark.parametrize("track,floor", _floor_params())
def test_layer_scores_meet_floors(track, floor):
    """Each layer score in the committed floor must be met."""
    recording = _find_latest_recording(track)
    if recording is None:
        pytest.skip(f"No recording found for track '{track}' in {_REC_DIR}")

    result = _run_analysis(recording)

    if _is_cadence_invalid(result):
        pytest.skip(
            f"Track '{track}': latest recording {recording.name} is cadence-invalid. "
            f"Skipping layer floor check — re-run in Unity for a valid comparison."
        )

    # `layer_scores` is the scorer's flat {layer: score}. Until 2026-11-22 this read `layer_breakdowns`, a key the scorer never emitted, and SKIPPED on
    # every run — so a missing map or a floor for a layer the scorer does not emit is a failure here, never a skip.
    layers = result.get("layer_scores") or {}
    assert layers, f"No layer_scores in the scorer's summary for {recording.name}"

    layer_names = [k for k in floor if not k.startswith(("overall", "notes", "_"))]
    unknown = [k for k in layer_names if k not in layers]
    assert not unknown, f"Track '{track}': scores.json holds a floor for {unknown}, which the scorer does not emit (it emits {sorted(layers)})"
    failures = []
    for layer_name in layer_names:
        actual = float(layers[layer_name])
        minimum = float(floor[layer_name])
        if actual < minimum:
            failures.append(f"  {layer_name}: {actual:.1f} < floor {minimum:.1f}")

    assert not failures, (
        f"Track '{track}' layer score regressions in {recording.name}:\n"
        + "\n".join(failures)
    )


# ---------------------------------------------------------------------------
# The picker
# ---------------------------------------------------------------------------

def _write_recording(p: Path, track_id: str, mtime: int, *, frames: int = 300, overlay: str | None = None) -> None:
    import os
    import h5py
    import numpy as np
    with h5py.File(p, "w") as f:
        f.attrs["metadata"] = json.dumps({"recording_provenance": {"track_id": track_id}})
        f.create_dataset("vehicle/unity_time", data=np.arange(frames) * 0.05)
        f.create_dataset("meta/runtime_config_json", (1,), dtype=h5py.string_dtype(), data=[json.dumps({"config_overlay_path": overlay})])
    os.utime(p, (mtime, mtime))


def test_the_picker_returns_the_newest_production_drive_of_the_track_itself(tmp_path, monkeypatch):
    """Newest first: an A/B arm, an aborted run and a scenario ON the track are each not the track's sample."""
    monkeypatch.setattr(sys.modules[__name__], "_REC_DIR", tmp_path)
    prod = tmp_path / "recording_20261122_172928.h5"
    _write_recording(prod, "s_loop", 1_700_000_000)
    _write_recording(tmp_path / "recording_20261122_180000.h5", "s_loop", 1_700_000_100, overlay="config/exp_ab_budget_0_10.yaml")
    _write_recording(tmp_path / "recording_20261122_190000.h5", "s_loop", 1_700_000_200, frames=40)
    _write_recording(tmp_path / "recording_20261122_200000.h5", "s_loop_s1_lead", 1_700_000_300)
    assert _find_latest_recording("sloop") == prod
    _write_recording(tmp_path / "recording_20261122_210000.h5", "s_loop", 1_700_000_400, overlay="config/acc_highway.yaml")
    assert _find_latest_recording("sloop").name == "recording_20261122_210000.h5"     # a production overlay is still a sample
    assert _find_latest_recording("hill_highway") is None

