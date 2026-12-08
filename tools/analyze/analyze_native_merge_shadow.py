#!/usr/bin/env python3
"""Independently assess native observations joined to recorded camera feedback."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.native_merge_validation import analyze_native_merge  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("observations", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args()
    result = analyze_native_merge(a.recording, a.observations, a.out_dir)
    print(result["status"], result["failures"])
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
