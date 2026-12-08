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
from tools.junction_sources import verify_sources


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('track',type=Path)
    parser.add_argument('--spec',required=True,type=Path)
    parser.add_argument('--export',required=True,type=Path,help='New JSON path; existing evidence is never overwritten')
    parser.add_argument('--spacing',type=float,default=.5)
    parser.add_argument('--visible-boundaries',action='store_true',help='Export clipped boundary paths for quarantined image support inspection')
    parser.add_argument('--native-paint',type=Path,help='Source-bound actual native root dash paths')
    parser.add_argument('--native-sources',type=Path,help='Required native producer source manifest')
    parser.add_argument('--native-source-archive',type=Path)
    args=parser.parse_args()
    try:
        if args.export.exists():raise ValueError('Export must be a new file')
        raw=args.track.read_bytes(); spec=args.spec.read_bytes()
        network=RoadNetwork.from_track(yaml.safe_load(raw))
        if bool(args.native_paint)!=bool(args.native_sources):raise ValueError('Native paint and producer manifest are required together')
        native=None
        if args.native_paint:
            native=json.loads(args.native_paint.read_bytes());manifest=json.loads(args.native_sources.read_bytes())
            if native.get('track_file_sha256')!=hashlib.sha256(raw).hexdigest() or native.get('sources_sha256')!=hashlib.sha256(args.native_sources.read_bytes()).hexdigest():
                raise ValueError('Native paint belongs to a different track/source manifest')
            verify_sources(args.native_sources,expected_sha256=native['sources_sha256'],archive=args.native_source_archive)
        payload=build_surface(network,yaml.safe_load(spec),spacing_m=args.spacing,include_boundaries=args.visible_boundaries,native_paint=native)
        if args.native_paint:payload['native_paint_sha256']=hashlib.sha256(args.native_paint.read_bytes()).hexdigest()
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
