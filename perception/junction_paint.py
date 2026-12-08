"""Quarantined visible-paint map support, retaining gaps and road ownership.

No automatic road selection, state reset, controller call or maneuver authority.
Only declared static geometry, station and an uncertain caller pose are inputs.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
import numpy as np
from perception.lane_geometry import project


def readonly(values):
    array=np.asarray(values,dtype=np.float64)
    return np.frombuffer(array.tobytes(),dtype=np.float64).reshape(array.shape)


@dataclass(frozen=True)
class PaintBoundary:
    road_id: str
    boundary_id: str
    style: str
    paths_world_xyz: tuple[np.ndarray,...]


def clip_path(path,lo,hi):
    """Clip each connected polyline to longitudinal support, never span a gap."""
    pieces=[];current=[]
    for a,b in zip(path,path[1:]):
        dz=b[2]-a[2]
        if abs(dz)<1e-12:
            support=(0.,1.) if lo<=a[2]<=hi else None
        else:
            u,v=sorted(((lo-a[2])/dz,(hi-a[2])/dz));support=(max(0.,u),min(1.,v))
            if support[0]>support[1]:support=None
        if support is None:
            if len(current)>=2:pieces.append(readonly(current))
            current=[];continue
        x,y=(a+u*(b-a) for u in support)
        if current and not np.allclose(current[-1],x,atol=1e-8,rtol=0):
            if len(current)>=2:pieces.append(readonly(current))
            current=[]
        if not current:current.append(x)
        if np.linalg.norm(y-current[-1])>1e-12:current.append(y)
    if len(current)>=2:pieces.append(readonly(current))
    return tuple(pieces)


def predict_unique_rows(pixel_paths,rows):
    """Return NaN for absent or ambiguous row support, including dash gaps.

    This is an exact geometric support query, not a quantized-pixel association
    or a pose observation. No support is invented across separate paths.
    """
    rows=np.asarray(rows,dtype=float)
    if rows.ndim!=1 or not np.isfinite(rows).all():raise ValueError('Invalid image rows')
    hypotheses=[[] for _ in rows]
    for path in pixel_paths:
        p=np.asarray(path,dtype=float)
        if p.ndim!=2 or p.shape[1]!=2 or len(p)<2 or not np.isfinite(p).all():raise ValueError('Invalid projected paint path')
        # Treat separate line segments independently; a folding projection can
        # supply multiple x values on one row and must stay ambiguous.
        for a,b in zip(p,p[1:]):
            if abs(b[1]-a[1])<1e-12:continue
            lo,hi=sorted((a[1],b[1]));indices=np.flatnonzero((rows>=lo)&(rows<=hi))
            for i in indices:
                x=float(a[0]+(rows[i]-a[1])/(b[1]-a[1])*(b[0]-a[0]))
                if not any(abs(x-v)<=1e-8 for v in hypotheses[i]):hypotheses[i].append(x)
    return np.array([values[0] if len(values)==1 else np.nan for values in hypotheses])


class VisiblePaintMap:
    qualified_for_control=False
    road_membership_verified=False

    def __init__(self,network,payload,*,expected_track_sha256,expected_specification_sha256):
        for value in (expected_track_sha256,expected_specification_sha256):
            if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdefABCDEF' for c in value):
                raise ValueError('Visible paint requires complete SHA256 source pins')
        if (payload.get('visibility_schema')!='visible_paint_boundaries_v1' or payload.get('branch_control_supported') is not False or
            payload.get('boundary_projection_qualified_for_control') is not False or payload.get('route_completion_qualified') is not False or
            payload.get('source_sha256')!=network.source_sha256 or payload.get('source_file_sha256')!=expected_track_sha256 or
            payload.get('specification_file_sha256')!=expected_specification_sha256):
            raise ValueError('Unsupported, mismatched or control-authoritative visible paint')
        owners={bid:rid for rid,curve in network.curves.items() for section in curve.road.sections for bid in section.boundaries}
        records={}
        for record in payload.get('visible_boundaries',[]):
            bid=record.get('boundary_id');rid=record.get('road_id')
            if owners.get(bid)!=rid or bid in records or record.get('style') not in ('solid','dashed'):
                raise ValueError('Invalid visible paint ownership/identity')
            paths=[]
            for raw in record.get('paths_world_xyz',[]):
                points=np.asarray(raw,dtype=float)
                if points.ndim!=2 or points.shape[1]!=3 or not 2<=len(points)<=100_000 or not np.isfinite(points).all():raise ValueError('Malformed visible paint path')
                paths.append(readonly(points))
            records[bid]=PaintBoundary(rid,bid,record['style'],tuple(paths))
        if set(records)!=set(owners):raise ValueError('Incomplete visible paint identities')
        self.network=network;self.boundaries=MappingProxyType(records)

    @classmethod
    def load_file(cls,network,path,*,expected_artifact_sha256,expected_track_sha256,expected_specification_sha256):
        raw=Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=expected_artifact_sha256:raise ValueError('Visible paint artifact hash mismatch')
        return cls(network,json.loads(raw),expected_track_sha256=expected_track_sha256,expected_specification_sha256=expected_specification_sha256)

    def local_paths(self,boundary_id,chart_road_id,station_plan_m,*,forward_window_m=(-2.,40.)):
        lo,hi=map(float,forward_window_m)
        if not math.isfinite(lo) or not math.isfinite(hi) or not lo<hi:raise ValueError('Invalid paint support window')
        frame=self.network.curves[chart_road_id].frame(station_plan_m)
        basis=np.column_stack([frame.right,[0.,1.,0.],frame.tangent])
        paths=[]
        for world in self.boundaries[boundary_id].paths_world_xyz:
            local=(world-np.asarray(frame.point))@basis
            paths.extend(clip_path(local,lo,hi))
        return tuple(paths)

    def project_paths(self,boundary_id,chart_road_id,station_plan_m,calibration,gravity_up_body,*,offset_right_m,body_heading_world_right_rad):
        calibration.validate()
        phi=self.network.curves[chart_road_id].frame(station_plan_m).heading_right_rad
        heading=(float(body_heading_world_right_rad)-phi+math.pi)%(2*math.pi)-math.pi
        if not math.isfinite(heading) or not math.isfinite(offset_right_m):raise ValueError('Invalid caller paint pose')
        result=[]
        for local in self.local_paths(boundary_id,chart_road_id,station_plan_m):
            uv=project(local,calibration,gravity_up_body,offset_right_m,heading)
            good=np.isfinite(uv).all(axis=1)
            starts=np.flatnonzero(good&~np.r_[False,good[:-1]])
            ends=np.flatnonzero(good&~np.r_[good[1:],False])+1
            result.extend(readonly(uv[a:b]) for a,b in zip(starts,ends) if b-a>=2)
        return tuple(result)
