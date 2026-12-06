#!/usr/bin/env python3
"""Replay the old and proposed Perception ruler on identical recordings.

No recording or baseline is modified. Errors are recorded and make the command
fail; unavailable truth is explicitly unmeasured, never a validated pass.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import sys

import h5py

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "tools")]
import drive_summary_core as core  # noqa: E402


@contextmanager
def ruler(basis, accuracy):
    previous = core.PERCEPTION_DETECTION_BASIS, core.PERCEPTION_ACCURACY_SCORING
    core.PERCEPTION_DETECTION_BASIS, core.PERCEPTION_ACCURACY_SCORING = basis, accuracy
    try:
        yield
    finally:
        core.PERCEPTION_DETECTION_BASIS, core.PERCEPTION_ACCURACY_SCORING = previous


def compare(path):
    with ruler("line_count", False):
        old = core.analyze_recording_summary(path)
    with ruler("lane_pair", True):
        new = core.analyze_recording_summary(path)
    if "layer_scores" not in old or "layer_scores" not in new:
        raise ValueError(f"Scorer did not return layer scores: {old.get('error')}, {new.get('error')}")
    with h5py.File(path, "r") as f:
        meta = json.loads(f.attrs.get("metadata", "{}"))
        track = (meta.get("recording_provenance") or {}).get("track_id", "unknown")
    return {"recording": str(path), "track_id": track,
            "old_layers": old["layer_scores"], "new_layers": new["layer_scores"],
            "old_overall": old["executive_summary"]["overall_score"],
            "new_overall": new["executive_summary"]["overall_score"],
            "old_detection_rate": old["perception_quality"]["lane_detection_rate"],
            "new_detection_rate": new["perception_quality"]["lane_detection_rate"],
            "accuracy": new["perception_quality"]["lane_accuracy"],
            "other_layer_deltas": {k: new["layer_scores"][k] - v for k, v in old["layer_scores"].items() if k != "Perception"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Recordings or directories (recursive)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sources = {name: hashlib.sha256((REPO / name).read_bytes()).hexdigest() for name in (
        "tools/drive_summary_core.py", "tools/perception_quality.py", "tools/scoring_registry.py")}
    files = sorted({p.resolve() for root in args.inputs for p in (root.rglob("*.h5") if root.is_dir() else [root])})
    rows, errors = [], []
    for i, path in enumerate(files):
        try:
            rows.append(compare(path))
        except Exception as exc:
            errors.append({"recording": str(path), "error": f"{type(exc).__name__}: {exc}"})
            print(f"ERROR {path}: {exc}", flush=True)
        if (i + 1) % 25 == 0:
            print(f"Replayed {i + 1}/{len(files)}; errors {len(errors)}", flush=True)
    summary = {"recordings": len(rows), "errors": len(errors),
               "accuracy_status": dict(Counter(r["accuracy"]["status"] for r in rows)),
               "perception_changed": sum(abs(r["new_layers"]["Perception"] - r["old_layers"]["Perception"]) > 1e-6 for r in rows),
               "other_layers_changed": sum(any(abs(v) > 1e-6 for v in r["other_layer_deltas"].values()) for r in rows)}
    result = {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
              "source_sha256_at_start": sources,
              "rulers": {"old": {"detection": "line_count", "accuracy_scored": False},
                         "new": {"detection": "lane_pair", "accuracy_scored": True}},
              "classification": "scoring_pipeline_drift_on_identical_recordings", "summary": summary,
              "results": rows, "errors": errors}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return int(bool(errors) or bool(summary["other_layers_changed"]) or not rows)


if __name__ == "__main__":
    raise SystemExit(main())
