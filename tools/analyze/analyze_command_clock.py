#!/usr/bin/env python3
"""Report exact selected-image to Unity physics-input age; offline only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import h5py
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.command_clock import analyze_command_clock

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording',type=Path);parser.add_argument('--json',type=Path,required=True)
    args=parser.parse_args()
    with h5py.File(args.recording) as f:report=analyze_command_clock(f)
    with args.recording.open('rb') as stream:report['recording_sha256']=hashlib.file_digest(stream,'sha256').hexdigest()
    report['recording']=str(args.recording.resolve())
    report['limitations']=['Physics-input use is distinct from wheel/body response','Queue supersession and incomplete tail commands remain explicit','No host clock mapped into simulation time; no perception-control qualification']
    args.json.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report['summary'],indent=2));return int(not report.get('pass_metadata_gate'))
if __name__=='__main__':sys.exit(main())
