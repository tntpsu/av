#!/usr/bin/env python3
"""Export source-bound physical road assets and an explicit exit-control overlay."""
import argparse,hashlib,json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import yaml
from av_stack.road_network import RoadNetwork
from av_stack.junction_surface import build_surface


def export(track_path,spec_path,output,*,requested=True,request_station_m=0.):
    track_path=Path(track_path).resolve();spec_path=Path(spec_path).resolve();output=Path(output).resolve()
    if output.exists():raise ValueError('Export directory must be new')
    track=track_path.read_bytes();spec=spec_path.read_bytes();sha=lambda raw:hashlib.sha256(raw).hexdigest()
    network=RoadNetwork.from_track(yaml.safe_load(track));root=network.topology.root_road_id
    exits=[c for c in network.topology.connections.values() if c.kind=='exit' and c.from_road==root]
    if len(exits)!=1:raise ValueError('An explicit single root-to-exit connection is required')
    if any(not s['curvature_continuous'] for s in network.seams()):raise ValueError('Physical driving requires continuous connection curvature')
    surface=build_surface(network,yaml.safe_load(spec),include_boundaries=True)
    surface.update(source_file_sha256=sha(track),specification_file_sha256=sha(spec))
    geometry=dict(schema_version='road_network_geometry_v1',root_road_id=root,source_sha256=network.source_sha256,source_file_sha256=sha(track),branch_control_supported=False,roads=[])
    roads=[]
    for rid,curve in network.curves.items():
        plan,points,distance=network.sample(rid,.1)
        layout=curve.road.sections[0].layout(0.);widths=[v[1] for v in layout.values()]
        if len(set(widths))!=1:raise ValueError('Runtime requires uniform centered lanes')
        geometry['roads'].append(dict(id=rid,length_plan_m=curve.road.length_m,points=[dict(zip('xyz',map(float,p))) for p in points],plan_stations_m=plan.tolist(),surface_stations_m=distance.tolist()))
        roads.append(dict(id=rid,lanes=len(widths),lane_width_m=widths[0]))
    output.mkdir(parents=True)
    def write(name,value):
        p=output/name;p.write_text(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');return p,sha(p.read_bytes())
    surface_path,surface_hash=write('surface.json',surface);geometry_path,geometry_hash=write('geometry.json',geometry)
    manifest=dict(schema_version='connected_road_driving_v1',track=str(track_path),track_sha256=sha(track),geometry=str(geometry_path),geometry_sha256=geometry_hash,surface=str(surface_path),surface_sha256=surface_hash,specification_sha256=sha(spec),roads=roads,connections=[dict(id=c.id,from_road=c.from_road,to_road=c.to_road) for c in network.topology.connections.values()])
    manifest_path,_=write('native-manifest.json',manifest)
    route=dict(enabled=True,mode='exit',connection_id=exits[0].id,requested=bool(requested),request_station_m=float(request_station_m),track_path=str(track_path),track_sha256=sha(track),surface_path=str(surface_path),surface_sha256=surface_hash,specification_sha256=sha(spec),
        joint=dict(station_speed_noise_mps_per_sqrt_hz=.01,station_floor_sigma_m=.001,station_uncertainty_model='explicit_simulator_gnss_analytic_station_float_bound_v2'),localization_sigma_m=.001)
    overlay=output/'route-overlay.yaml';overlay.write_text(yaml.safe_dump(dict(behavior=dict(route_intent=route)),sort_keys=False))
    return dict(native_manifest=str(manifest_path),overlay=str(overlay),track=str(track_path),track_sha256=sha(track),surface_sha256=surface_hash,geometry_sha256=geometry_hash,physical_exit_qualified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('track',type=Path);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--no-exit-request',action='store_true');p.add_argument('--request-station',type=float,default=0.);a=p.parse_args()
    print(json.dumps(export(a.track,a.spec,a.output,requested=not a.no_exit_request,request_station_m=a.request_station),indent=2))

if __name__=='__main__':main()
