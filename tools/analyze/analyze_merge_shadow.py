#!/usr/bin/env python3
"""Evaluate or verify source-bound merge shadow traces without Unity."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.merge_shadow_validation import run_acceptance, verify_trace  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract", type=Path, default=ROOT / "tests/fixtures/o4_merge_world_shadow.json"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out-dir", type=Path)
    group.add_argument("--verify", type=Path)
    args = parser.parse_args()
    try:
        report = (
            verify_trace(args.verify)
            if args.verify
            else run_acceptance(args.contract, args.out_dir)
        )
    except (ValueError, KeyError, TypeError, OSError) as error:
        print("MERGE_WORLD_SHADOW FAIL", str(error))
        return 2
    print("MERGE_WORLD_SHADOW", report["status"])
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
