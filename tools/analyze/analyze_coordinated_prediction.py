"""Grade executed shadow motion forecasts against later native observations."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.coordinated_prediction_validation import analyze  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    r = analyze(args.recording, args.output)
    print(r["status"], r["scored_future_points"], "future points; admission NOT QUALIFIED")
