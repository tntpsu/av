#!/usr/bin/env python3
"""Evaluate the fixed advisory on-ramp planning case pack without Unity."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.merge_planner_validation import run_pack  # noqa: E402 - direct CLI root bootstrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", type=Path, default=ROOT / "tests/fixtures/o4_merge_planner_cases.json"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="New directory; existing evidence is never overwritten",
    )
    args = parser.parse_args()
    report = run_pack(args.cases.resolve(), args.out_dir.resolve())
    print("ADVISORY_PLANNING", report["status"], report["all_passes"], "/", report["all_cells"])
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
