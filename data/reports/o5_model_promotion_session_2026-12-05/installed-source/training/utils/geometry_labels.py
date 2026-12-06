"""Conservative visible-paint labels tied to recorded road and camera geometry.

v1 classes: 0 background, 1 yellow paint, 2 white paint, 255 uncertain/ignore.
Geometry determines which painted boundary a pixel belongs to. White paint is
positive on BOTH road edges and every internal divider, independent of ego lane.
No learned detector supplies these labels. No active checkpoint is modified.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path

import cv2
import h5py
import numpy as np
import yaml

from tools.gt_path_curvature_replay import build_path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'geometry_visible_paint_v1'
IGNORE = 255

# Reuse the existing diagnostic's world-camera projection rather than a new
# camera convention. Its source hash is included in the preparation manifest.
_projection_path = ROOT / 'tools/analyze/analyze_fiducial_reprojection_static.py'
_spec = importlib.util.spec_from_file_location('_label_projection', _projection_path)
_projection = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_projection)
project_world_points = _projection.project_world_points


class LabelUnavailable(ValueError):
    """The frame cannot safely supply a training label; keep a skip reason."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_split(recording_id: str, validation_fraction=.2, test_fraction=.1, seed='o5-v1') -> str:
    """Stable whole-recording split: adjacent frames can never cross splits."""
    if not 0 <= validation_fraction < 1 or not 0 <= test_fraction < 1 or validation_fraction + test_fraction >= 1:
        raise ValueError('Split fractions must leave a nonempty training fraction')
    u = int(hashlib.sha256(f'{seed}:{recording_id}'.encode()).hexdigest()[:16], 16) / 2**64
    return 'test' if u < test_fraction else ('val' if u < test_fraction + validation_fraction else 'train')


def camera_vector(f, row, prefix):
    names = [f'vehicle/{prefix}_{axis}' for axis in 'xyz']
    if any(name not in f or row >= len(f[name]) for name in names):
        raise LabelUnavailable(f'Missing {prefix} calibration')
    v = np.array([f[name][row] for name in names], dtype=float)
    if not np.isfinite(v).all():
        raise LabelUnavailable(f'Nonfinite {prefix} calibration')
    return v


@dataclass
class Camera:
    position: np.ndarray
    forward: np.ndarray
    width: int
    height: int
    hfov: float
    vfov: float
    up: np.ndarray | None = None

    @classmethod
    def from_recording(cls, f, row, shape):
        try:
            hfov = float(f['vehicle/camera_horizontal_fov'][row])
            vfov = float(f['vehicle/camera_field_of_view'][row])
        except (KeyError, IndexError) as exc:
            raise LabelUnavailable('Camera FOV missing') from exc
        forward = camera_vector(f, row, 'camera_forward')
        if not 1 < hfov < 179 or not 1 < vfov < 179 or np.linalg.norm(forward) < .5:
            raise LabelUnavailable('Camera FOV/forward invalid')
        try:
            pose=_projection.recorded_camera_pose(f,row)
        except ValueError as exc:
            raise LabelUnavailable(str(exc)) from exc
        return cls(pose['position'],forward,shape[1],shape[0],hfov,vfov,pose['up'])

    def project(self, points):
        return project_world_points(np.asarray(points, dtype=float), self.position, self.forward,
                                    self.width, self.height, self.hfov, self.vfov,camera_up=self.up)

    def calibration_check(self, f, row, max_error_px=2.):
        """Independent Unity screen truth; do not fit the projection to labels."""
        try:
            world = np.asarray(f['vehicle/right_lane_fiducials_world_xyz'][row], dtype=float).reshape(-1, 3)
            screen = np.asarray(f['vehicle/right_lane_fiducials_screen_xy'][row], dtype=float).reshape(-1, 2)
        except (KeyError, ValueError, IndexError) as exc:
            raise LabelUnavailable('Unity screen fiducials missing/malformed') from exc
        n = min(len(world), len(screen))
        p = self.project(world[:n]); truth = screen[:n]
        good = np.isfinite(p).all(axis=1) & np.isfinite(truth).all(axis=1) & (truth >= 0).all(axis=1)
        if good.sum() < 3:
            raise LabelUnavailable('Fewer than three visible screen fiducials')
        error = np.linalg.norm(p[good] - truth[good], axis=1)
        result = {'points': int(good.sum()), 'mean_error_px': float(error.mean()), 'max_error_px': float(error.max())}
        if error.max() > max_error_px:
            raise LabelUnavailable(f'Camera reprojection error {error.max():.3f}px > {max_error_px:g}px')
        return result


class RoadMarkings:
    """Mirror the road's offset-line sampling, including the 5 cm paint lift."""
    def __init__(self, track_path: Path):
        self.path = Path(track_path)
        self.track = yaml.safe_load(self.path.read_text())
        built = build_path(self.track)
        self.points, self.distances = built['points'], built['distances']
        self.length = float(self.distances[-1])
        self.lanes = int(self.track.get('lanes', 2))
        self.road_width = float(self.track.get('road_width', 7.2))
        self.lane_width = float(self.track.get('lane_width_m', self.road_width / self.lanes))
        self.paint_width = float(self.track.get('lane_line_width', .2))
        if not 1 <= self.lanes <= 4 or not .05 <= self.paint_width <= 1:
            raise ValueError('Unsupported lane geometry')
        self.has_traffic = bool(self.track.get('lead_vehicle') or self.track.get('traffic_vehicles'))
        self.boundaries = []
        # Solid lines use 1 m samples; dividers use 0.5 m samples in Unity.
        for k in range(self.lanes + 1):
            solid = k in (0, self.lanes)
            offset = (-self.road_width/2 if k == 0 else self.road_width/2 if k == self.lanes else (k-self.lanes/2)*self.lane_width)
            step = 1.0 if solid else .5
            station = np.arange(0, self.length, step)
            center, right = self.sample(station)
            line = center + right * offset
            line[:, 1] += .05  # RoadGenerator.SampleOffsetPoints
            # CreateLineMesh computes its ribbon normal from neighbouring
            # OFFSET points; a road-centre tangent is only an approximation.
            tangent = np.empty_like(line)
            tangent[0], tangent[-1] = line[1]-line[0], line[-1]-line[-2]
            tangent[1:-1] = line[2:]-line[:-2]
            tangent[:, 1] = 0
            tangent /= np.maximum(np.linalg.norm(tangent, axis=1), 1e-9)[:, None]
            normal = np.column_stack((tangent[:, 2], np.zeros(len(tangent)), -tangent[:, 0]))
            edges = np.stack((line-normal*self.paint_width/2, line+normal*self.paint_width/2), axis=1)
            paint_class = 1 if self.lanes == 2 and k == 1 else 2
            self.boundaries.append((k, paint_class, station, edges))

    def sample(self, station):
        """No open-path wrap: frames near the far end use only real road."""
        s = np.clip(np.asarray(station), 0, self.length-1e-6)
        i = np.clip(np.searchsorted(self.distances, s, side='left'), 1, len(self.distances)-1)
        t = (s-self.distances[i-1]) / (self.distances[i]-self.distances[i-1])
        center = self.points[i-1] + t[:, None]*(self.points[i]-self.points[i-1])
        tangent = self.points[i]-self.points[i-1]; tangent[:, 1] = 0
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1), 1e-9)[:, None]
        right = np.column_stack((tangent[:, 2], np.zeros(len(tangent)), -tangent[:, 0]))
        return center, right

    def visible_corridors(self, camera: Camera, station: float, horizon=60., tolerance_px=2):
        corridors = {1: np.zeros((camera.height, camera.width), np.uint8), 2: np.zeros((camera.height, camera.width), np.uint8)}
        boundary_masks = []
        forward = camera.forward / np.linalg.norm(camera.forward)
        for boundary_id, paint_class, s, edges in self.boundaries:
            keep = (s >= max(0, station-5)) & (s <= min(self.length, station+horizon))
            e = edges[keep]
            mask = np.zeros((camera.height, camera.width), np.uint8)
            if len(e) >= 2:
                flat = e.reshape(-1, 3); pixels = camera.project(flat).reshape(-1, 2, 2)
                depths = ((flat-camera.position)@forward).reshape(-1, 2)
                for j in range(len(e)-1):
                    quad = pixels[[j,j,j+1,j+1],[0,1,1,0]]
                    if not np.isfinite(quad).all() or np.min(depths[j:j+2]) <= .2:
                        continue
                    if np.max(np.abs(quad)) > 10000: continue
                    cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 1)
                if tolerance_px:
                    mask = cv2.dilate(mask, np.ones((2*tolerance_px+1, 2*tolerance_px+1), np.uint8))
            corridors[paint_class] |= mask
            boundary_masks.append((boundary_id, mask))
        return corridors, boundary_masks

    def reject_occluded_frame(self, f, row, horizon=60.):
        """Conservatively skip nearby traffic instead of painting through it.

        This v1 teacher deliberately does not claim training occlusion coverage.
        Future exact render labels may add it without changing these semantics.
        """
        if not self.has_traffic: return
        for field, clearance in [('lane_traffic_leader_gap_m', horizon+5), ('lane_traffic_follower_gap_m', 10)]:
            key=f'vehicle/{field}'
            if key not in f: raise LabelUnavailable('Traffic visibility cannot be verified')
            gaps=np.asarray(f[key][row],dtype=float)[:self.lanes]
            if not np.isfinite(gaps).all():raise LabelUnavailable('Invalid traffic table')
            if np.any((gaps>=0)&(gaps<clearance)):
                raise LabelUnavailable('Nearby traffic: conservative occlusion exclusion')


def visible_paint_labels(image, corridors, hood_fraction=.80):
    """Intersect visible paint with geometry; preserve dash gaps and uncertainty."""
    hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV); h,s,v=np.moveaxis(hsv,-1,0)
    yellow=(h>=15)&(h<=40)&(s>=80)&(v>=140)
    white=(s<=60)&(v>=210)
    possible=((h>=10)&(h<=45)&(s>=50)&(v>=100))|((s<=110)&(v>=180))
    labels=np.zeros(image.shape[:2],np.uint8)
    labels[possible]=IGNORE
    labels[yellow&(corridors[1]>0)]=1
    labels[white&(corridors[2]>0)]=2
    labels[int(image.shape[0]*hood_fraction):]=0
    return labels


def boundary_instances(labels, boundaries):
    """Keep geometric identities for evaluation without pretending ties are known."""
    result=np.zeros(labels.shape,np.uint8)
    foreground=(labels>0)&(labels<IGNORE)
    for boundary_id,mask in boundaries:
        m=foreground&(mask>0)
        overlap=m&(result!=0)
        result[m&(result==0)]=boundary_id+1
        result[overlap]=IGNORE
    result[labels==IGNORE]=IGNORE
    return result


def make_frame_label(f, row, road: RoadMarkings, max_projection_error_px=2.):
    if 'camera/image_is_placeholder' not in f:
        raise LabelUnavailable('No placeholder provenance')
    if f['camera/image_is_placeholder'][row]: raise LabelUnavailable('Camera placeholder')
    road.reject_occluded_frame(f,row)
    image=np.asarray(f['camera/images'][row])
    if image.ndim != 3 or image.shape[2] != 3:raise LabelUnavailable('Camera image is not RGB')
    camera=Camera.from_recording(f,row,image.shape)
    calibration=camera.calibration_check(f,row,max_projection_error_px)
    if 'vehicle/gt_station_m' not in f:raise LabelUnavailable('Ground-truth station unavailable')
    station=float(f['vehicle/gt_station_m'][row])
    if not np.isfinite(station) or not 0<=station<road.length:raise LabelUnavailable('Station outside real road')
    corridors,boundaries=road.visible_corridors(camera,station)
    labels=visible_paint_labels(image,corridors)
    counts={str(i):int(np.count_nonzero(labels==i)) for i in (0,1,2,IGNORE)}
    boundary_counts={str(i):int(np.count_nonzero((labels>0)&(labels<IGNORE)&(m>0))) for i,m in boundaries}
    stats={'schema':SCHEMA,'projection':calibration,'pixels':counts,'boundary_pixels':boundary_counts,'station_m':station,'lane_count':road.lanes}
    return image,labels,boundary_instances(labels,boundaries),stats
