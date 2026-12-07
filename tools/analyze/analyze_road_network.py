#!/usr/bin/env python3
"""Inspect/export connected map geometry. Never launches Unity or authorizes a maneuver."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import yaml
from av_stack.road_network import RoadNetwork


def draw_network(network, destination, spacing):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.collections import PolyCollection
    figure,axis=plt.subplots(figsize=(11,7))
    for index,(rid,curve) in enumerate(network.curves.items()):
        stations,points,_=network.sample(rid,spacing)
        left,right=[],[]
        for s in stations:
            values=list(curve.road.section(s).layout(s).values())
            left.append(curve.world_point(s,values[0][0]-values[0][1]/2)[[0,2]])
            right.append(curve.world_point(s,values[-1][0]+values[-1][1]/2)[[0,2]])
        quads=[[left[i],right[i],right[i+1],left[i+1]] for i in range(len(stations)-1)]
        axis.add_collection(PolyCollection(quads,facecolor=f'C{index%10}',alpha=.18,edgecolors='none'))
        axis.plot(points[:,0],points[:,2],color=f'C{index%10}',label=rid)
        axis.plot(*np.array(left).T,color=f'C{index%10}',lw=.5)
        axis.plot(*np.array(right).T,color=f'C{index%10}',lw=.5)
    for seam in network.seams():
        c=network.topology.connections[seam['connection_id']]
        p=network.curves[c.from_road].lane_frame(c.from_station_m,c.from_lane).point
        axis.scatter(p[0],p[2],color='green' if seam['curvature_continuous'] else 'red',zorder=10)
        axis.annotate(c.id,(p[0],p[2]),xytext=(5,5),textcoords='offset points')
    axis.autoscale();axis.set_aspect('equal',adjustable='datalim')
    axis.set(xlabel='Unity world X (m)',ylabel='Unity world Z (m)',
             title='Connected map geometry — junction paint and driving remain unqualified')
    axis.legend();axis.grid(alpha=.2);figure.tight_layout()
    try:
        with destination.open('xb') as stream:
            figure.savefig(stream,format=destination.suffix[1:],dpi=140)
    finally:
        plt.close(figure)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('track',type=Path)
    parser.add_argument('--export',type=Path,help='New resolved geometry JSON (never overwrite an artifact)')
    parser.add_argument('--preview',type=Path,help='New PNG or SVG map preview, not a camera/drive qualification')
    parser.add_argument('--spacing',type=float,default=1.,help='Maximum plan-view sample spacing in metres')
    parser.add_argument('--json',action='store_true',help='Print the inspection summary as JSON')
    args=parser.parse_args()
    try:
        outputs=[p.resolve() for p in (args.export,args.preview) if p is not None]
        if len(set(outputs))!=len(outputs) or any(p.exists() for p in outputs):
            raise ValueError('Output paths must be distinct new files')
        if args.preview and args.preview.suffix.lower() not in ('.png','.svg'):
            raise ValueError('Preview output must be PNG or SVG')
        raw=args.track.read_bytes()
        network=RoadNetwork.from_track(yaml.safe_load(raw))
        payload=network.snapshot(args.spacing)
        payload['source_file_sha256']=hashlib.sha256(raw).hexdigest()
        summary=dict(status='PASS',schema_version=payload['schema_version'],
            source_sha256=network.source_sha256,source_file_sha256=payload['source_file_sha256'],
            roads={r['id']:dict(length_plan_m=r['length_plan_m'],samples=len(r['points'])) for r in payload['roads']},
            seams=payload['connections'],branch_control_supported=False,route_completion_qualified=False)
        for p in outputs:p.parent.mkdir(parents=True,exist_ok=True)
        if args.export:
            encoded=(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
            with args.export.open('xb') as stream:stream.write(encoded)
            summary['export_sha256']=hashlib.sha256(encoded).hexdigest()
            summary['export']=str(args.export)
        if args.preview:
            draw_network(network,args.preview,args.spacing)
            summary['preview']=str(args.preview)
        if args.json:print(json.dumps(summary,indent=2,allow_nan=False))
        else:
            print(f"Connected map: {len(network.curves)} roads; no branch control or route-completion credit.")
            for seam in summary['seams']:
                print(f"{seam['connection_id']}: position {seam['position_error_m']:.3g}m; tangent {seam['heading_error_rad']:.3g}rad; lane curvature jump {seam['lane_curvature_jump_per_m']:.6g}/m")
        return 0
    except (ValueError,KeyError,TypeError,OSError) as error:
        if args.json:print(json.dumps(dict(status='FAIL',error=str(error))))
        else:print(str(error),file=sys.stderr)
        return 2


if __name__=='__main__':raise SystemExit(main())
