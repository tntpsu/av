#!/usr/bin/env python3
"""Lint one recording's cross-field contracts (sign, frame, clock, steer gain, snapshot arms, field health, layer arithmetic).

Thin CLI over tools/debug_visualizer/backend/invariant_lint.py — the same checks PhilViz shows in its "contracts" header
badge and at /api/recording/<file>/invariants. Run it FIRST in /diagnose: a FAIL means a convention or clock defect in the
recording itself, and every lateral number read from that file inherits it (the ten 2026-09/10 sign/frame/unit/clock fixes).

    python3 tools/analyze/lint_recording_invariants.py --latest
    python3 tools/analyze/lint_recording_invariants.py data/recordings/recording_20261103_155350.h5 --json
    python3 tools/analyze/lint_recording_invariants.py <rec> --no-score      # skip the scorer (layer arithmetic -> SKIP)

Exit code: 2 if any FAIL, 1 if any WARN (and no FAIL), 0 otherwise — so a wrapper can gate on it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools" / "debug_visualizer"))

from backend import invariant_lint as il  # noqa: E402


def _latest_recording() -> Path:
    recs = sorted((REPO_ROOT / "data" / "recordings").glob("recording_*.h5"), key=lambda p: p.stat().st_mtime)
    if not recs:
        sys.exit("no recordings under data/recordings/")
    return recs[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recording", nargs="?", help="HDF5 recording (default: --latest)")
    ap.add_argument("--latest", action="store_true", help="lint the most recently modified recording")
    ap.add_argument("--no-score", action="store_true", help="skip analyze_recording_summary (layer arithmetic check -> SKIP)")
    ap.add_argument("--json", action="store_true", help="print the invariant_lint_v1 report as JSON")
    args = ap.parse_args()

    path = Path(args.recording) if args.recording and not args.latest else _latest_recording()
    if not path.exists():
        sys.exit(f"not found: {path}")
    summary = None
    if not args.no_score:
        from tools.drive_summary_core import analyze_recording_summary
        summary = analyze_recording_summary(str(path))
    report = il.lint_path(path, summary=summary)
    if args.json:
        print(json.dumps(report, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    else:
        print(il.format_text(report))
    s = report["summary"]
    return 2 if s["FAIL"] else (1 if s["WARN"] else 0)


if __name__ == "__main__":
    sys.exit(main())
