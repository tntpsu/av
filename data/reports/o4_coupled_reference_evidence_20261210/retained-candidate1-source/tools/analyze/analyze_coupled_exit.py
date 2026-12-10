"""Assess an explicit recorded yield reference/path counterfactual offline."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.coupled_exit_assessment import analyze  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument(
        "--frames",
        type=int,
        nargs="+",
        required=True,
        help="Original recording indices; no retiming",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = analyze(args.recording, frames=args.frames, output=args.output)
    for row in report["results"]:
        a = row["assessment"]
        print(
            row["frame"], a["profile_result"], a.get("reason", ""), "whole maneuver NOT_EVALUATED"
        )
