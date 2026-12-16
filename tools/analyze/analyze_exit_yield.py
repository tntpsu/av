"""Grade one prospectively registered yield-behind development cell."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.exit_yield import analyze  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("--case", required=True)
    p.add_argument("--surface", required=True, type=Path)
    p.add_argument("--regime", choices=["awake", "asleep"], required=True)
    p.add_argument("--out-dir", required=True, type=Path)
    a = p.parse_args()
    r = analyze(
        a.recording, case_id=a.case, surface_path=a.surface, regime=a.regime, output=a.out_dir
    )
    print(r["status"], r["failures"])
    raise SystemExit(0 if r["status"] == "PASS" else 2)
