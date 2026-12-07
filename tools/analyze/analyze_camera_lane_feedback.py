#!/usr/bin/env python3
"""Inspect camera-led feedback source, independent clocks and physical budgets."""
import argparse,json,sys
from pathlib import Path
import h5py
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.camera_lane_feedback import analyze_camera_lane_feedback

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording',type=Path);parser.add_argument('--json',type=Path)
    args=parser.parse_args()
    with h5py.File(args.recording) as f:report=analyze_camera_lane_feedback(f)
    text=json.dumps(report,indent=2,allow_nan=False)+'\n'
    if args.json:args.json.write_text(text)
    else:print(text,end='')
    return int(report['status']=='FAIL')

if __name__=='__main__':sys.exit(main())
