#!/usr/bin/env python3
"""Grade a registered traffic-level exit recording without launching Unity."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.exit_traffic import analyze  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("--case", required=True)
    p.add_argument("--surface", required=True, type=Path)
    p.add_argument("--regime", required=True, choices=["awake", "asleep"])
    p.add_argument("--out-dir", required=True, type=Path)
    a = p.parse_args()
    try:
        report = analyze(
            a.recording, case_id=a.case, surface_path=a.surface, regime=a.regime, output=a.out_dir
        )
    except (ValueError, KeyError, TypeError, StopIteration, OSError) as error:
        print("TRAFFIC_LEVEL NOT_MET", str(error))
        return 2
    print("TRAFFIC_LEVEL", report["status"], json.dumps(report["failures"]))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
