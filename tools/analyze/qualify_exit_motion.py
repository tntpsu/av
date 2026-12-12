"""Grade a frozen independent native model holdout; never launches Unity."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.coordination_qualification import qualify  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    value = qualify(args.plan, args.output)
    print(
        json.dumps(
            dict(
                status=value["status"], failures=value["failures"], driving_release_complete=False
            ),
            indent=2,
        )
    )
    return 0 if value["status"] == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())
