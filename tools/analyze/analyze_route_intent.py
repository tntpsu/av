#!/usr/bin/env python3
"""Inspect route contracts; physical exit completion requires independent grading."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import h5py
from tools.route_intent import analyze_route_intent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    with h5py.File(args.recording, 'r') as recording:
        result = analyze_route_intent(recording)
    result.pop('rows', None)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(f"Route intent: {result['status']} (command authority: {result.get('command_authority', False)}; physical completion separate)")
        print('States:', result['states'])
        for error in result['failures'][:10]:
            print(error)
    return 2 if result['status'] == 'FAIL' else 0


if __name__ == '__main__':
    raise SystemExit(main())
