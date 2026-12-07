#!/usr/bin/env python3
"""Export an opt-in junction preview mesh. No runtime steering or training."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import yaml
from av_stack.road_network import RoadNetwork
from av_stack.junction_surface import build_surface


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('track',type=Path)
    parser.add_argument('--spec',required=True,type=Path)
    parser.add_argument('--export',required=True,type=Path,help='New JSON path; existing evidence is never overwritten')
    parser.add_argument('--spacing',type=float,default=.5)
    args=parser.parse_args()
    try:
        if args.export.exists():raise ValueError('Export must be a new file')
        raw=args.track.read_bytes(); spec=args.spec.read_bytes()
        network=RoadNetwork.from_track(yaml.safe_load(raw))
        payload=build_surface(network,yaml.safe_load(spec),spacing_m=args.spacing)
        payload['source_file_sha256']=hashlib.sha256(raw).hexdigest()
        payload['specification_file_sha256']=hashlib.sha256(spec).hexdigest()
        encoded=(json.dumps(payload,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
        args.export.parent.mkdir(parents=True,exist_ok=True)
        with args.export.open('xb') as stream:stream.write(encoded)
        print(json.dumps(dict(status='PASS',artifact_sha256=hashlib.sha256(encoded).hexdigest(),
            source_file_sha256=payload['source_file_sha256'],specification_file_sha256=payload['specification_file_sha256'],
            sampling=payload['sampling'],meshes=[dict(id=m['id'],vertices=len(m['vertices']),triangles=len(m['triangles'])//3,area_m2=m['area_m2']) for m in payload['meshes']],
            gores=payload['gores'],branch_control_supported=False),indent=2))
        return 0
    except (ValueError,KeyError,TypeError,OSError) as error:
        print(json.dumps(dict(status='FAIL',error=str(error))))
        return 2


if __name__=='__main__':raise SystemExit(main())
