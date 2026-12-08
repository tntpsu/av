#!/usr/bin/env python3
"""Grade a simulated exit from independent world/body geometry and source clocks."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import h5py
from tools.exit_execution import analyze_exit_execution


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recording',type=Path);p.add_argument('--surface',type=Path,required=True)
    p.add_argument('--case',required=True,choices=('intended_exit','traffic_exit','stay_mainline','blocked_exit','late_missed_exit','curved_exit','taper_paint_loss','follower_abort'))
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    with h5py.File(args.recording) as f:report=analyze_exit_execution(f,case=args.case,surface_path=args.surface)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='independent_grades'},indent=2,allow_nan=False))
    return 0 if report['status']=='PASS' else 2

if __name__=='__main__':raise SystemExit(main())
