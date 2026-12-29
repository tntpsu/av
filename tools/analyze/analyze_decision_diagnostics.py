"""Explain recorded exit decision blockers; no simulator or planner mutation."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.decision_diagnostics import analyze  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("--mode", choices=["recorded", "reconstruct"], required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    r = analyze(a.recording, mode=a.mode, output=a.output)
    print(
        r["evidence_scope"],
        r["frames"],
        "frames;",
        round(r["proposal_gap_pass_navigation_wait_s"], 3),
        "s current-gap/navigation overlap;",
        "complete future maneuver feasibility NOT_EVALUATED",
    )
