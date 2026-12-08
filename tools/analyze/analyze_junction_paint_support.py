#!/usr/bin/env python3
"""Post-screen diagnostic of decoded visible-boundary support, not feedback.

Native camera pose is used ONLY by this independent grader. The frozen detector
receives RGB only. No association, controller state or road-membership is set.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
import torch
import yaml
from av_stack.road_network import RoadNetwork
from perception.inference import LaneDetectionInference
from perception.junction_paint import VisiblePaintMap
from tools.junction_metric_limits import nearest_mask_iou_ceiling

ROOT=Path(__file__).resolve().parents[2]
_spec=importlib.util.spec_from_file_location('support_projection',ROOT/'tools/analyze/analyze_fiducial_reprojection_static.py')
_projection=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_projection)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def xyz(raw):return np.array([raw[k] for k in ('x','y','z')],float)


def distances_to_paths(points,paths):
    """Independent 2D point-to-segment distances; never interpolate dash gaps."""
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=2 or not np.isfinite(points).all():raise ValueError('Invalid decoded image points')
    result=np.full(len(points),np.inf)
    for path in paths:
        path=np.asarray(path,float)
        for a,b in zip(path,path[1:]):
            if not np.isfinite(a).all() or not np.isfinite(b).all():continue
            delta=b-a;length=float(delta@delta)
            if length<1e-12:continue
            t=np.clip((points-a)@delta/length,0,1)
            result=np.minimum(result,np.linalg.norm(points-(a+t[:,None]*delta),axis=1))
    return result


def analyze(directory,surface,track,checkpoint,config,previous_evaluation,output):
    if output.exists():raise ValueError('Support diagnostic output must be new')
    receipt=json.loads((directory/'receipt.json').read_text());previous=json.loads((previous_evaluation/'report.json').read_text());validation=json.loads((previous_evaluation/'validation.json').read_text())
    if sha(previous_evaluation/'validation.json')!=previous['validation_sha256'] or validation['status']!='PASS' or sha(directory/'receipt.json')!=validation['receipt_sha256'] or sha(surface)!=receipt['artifact_sha256'] or sha(track)!=receipt['track_sha256']:
        raise ValueError('Support grading requires the same validated capture/map')
    if sha(checkpoint)!=previous['checkpoint_sha256'] or sha(config)!=previous['config_sha256']:raise ValueError('Frozen detector/config changed')
    n=RoadNetwork.from_track(yaml.safe_load(track.read_bytes()));paint=VisiblePaintMap.load_file(n,surface,expected_artifact_sha256=receipt['artifact_sha256'],
        expected_track_sha256=receipt['track_sha256'],expected_specification_sha256=receipt['specification_sha256'])
    cfg=yaml.safe_load(config.read_bytes())['perception'];size=cfg['segmentation_input_size'];torch.set_num_threads(1)
    detector=LaneDetectionInference(use_gpu=False,fallback_to_cv=False,segmentation_model_path=str(checkpoint),segmentation_mode=True,
        segmentation_input_size=tuple(size),segmentation_fit_min_row_ratio=cfg['segmentation_fit_min_row_ratio'],segmentation_fit_max_row_ratio=cfg['segmentation_fit_max_row_ratio'],
        segmentation_ransac_enabled=cfg['segmentation_ransac_enabled'],segmentation_ransac_residual_px=cfg['segmentation_ransac_residual_px'],
        segmentation_ransac_min_inliers=cfg['segmentation_ransac_min_inliers'],segmentation_ransac_max_trials=cfg['segmentation_ransac_max_trials'],lane_assignment=cfg['lane_assignment'])
    if not detector.segmentation_model_loaded or detector.segmentation_model.checkpoint_sha256!=previous['checkpoint_sha256']:raise ValueError('Wrong loaded support detector')
    rows=[]
    for capture in receipt['captures']:
        rgb=cv2.cvtColor(cv2.imread(str(directory/capture['rgb'])),cv2.COLOR_BGR2RGB);truth=cv2.imread(str(directory/capture['paint']),0)>127
        _,confidence=detector.detect(rgb)
        paths={}
        for bid,boundary in paint.boundaries.items():
            projected=[]
            for world in boundary.paths_world_xyz:
                uv=_projection.project_world_points(world,xyz(capture['camera_position']),xyz(capture['camera_forward']),receipt['width'],receipt['height'],
                    capture['horizontal_fov_deg'],capture['vertical_fov_deg'],camera_up=xyz(capture['camera_up']))
                good=np.isfinite(uv).all(axis=1);starts=np.flatnonzero(good&~np.r_[False,good[:-1]]);ends=np.flatnonzero(good&~np.r_[good[1:],False])+1
                projected.extend(uv[a:b] for a,b in zip(starts,ends) if b-a>=2)
            paths[bid]=projected
        sides={}
        for side in ('left','right'):
            points=np.array(detector.last_segmentation_debug['fit_points_'+side],float).reshape(-1,2)
            if not len(points):sides[side]=dict(points=0,available=False);continue
            per_boundary={bid:distances_to_paths(points,segments) for bid,segments in paths.items()}
            best=np.min(np.array(list(per_boundary.values())),axis=0);finite=np.isfinite(best)
            sides[side]=dict(points=len(points),row_span_px=float(np.ptp(points[:,1])),available=bool(len(points)>=6 and np.ptp(points[:,1])>=20),
                nearest_visible_paint_p95_px=float(np.percentile(best[finite],95)) if finite.any() else None,
                within_existing_6px_pct=100*float(np.mean(best<=6)),
                possible_boundary_ids={bid:int(np.count_nonzero(distance<=6)) for bid,distance in per_boundary.items() if np.any(distance<=6)})
        rows.append(dict(id=capture['id'],variant=capture['variant'],confidence=float(confidence),decoded_sides=sides,
            native_pixel_iou_ceiling=nearest_mask_iou_ceiling(truth,size),qualified_for_control=False,road_membership_verified=False))
    report=dict(schema_version='junction_decoded_support_diagnostic_v1',purpose='Post-screen diagnosis, not registered qualification or training evidence',
        frozen_registered_screen_status=previous['status'],evaluation_sha256=sha(previous_evaluation/'report.json'),checkpoint_sha256=previous['checkpoint_sha256'],config_sha256=sha(config),
        source_geometry_sha256=sha(surface),native_camera_pose_used_only_for_independent_grading=True,detector_input='RGB only',
        controller_feedback_enabled=False,road_membership_verified=False,training_run=False,captures=rows,
        limits=['static single-image diagnostic','native ideal-mask ceiling does not excuse remaining model error','no moving pose/covariance or road-membership qualification','no original failed screen overwritten','current runtime RANSAC uses unseeded default_rng; first decoded pass retained, not selected by repeat trials'])
    output.mkdir(parents=True);(output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('capture_directory',type=Path)
    for name in ('surface','track','checkpoint','config','previous-evaluation','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    try:
        report=analyze(args.capture_directory,args.surface,args.track,args.checkpoint,args.config,args.previous_evaluation,args.output)
        print(json.dumps(dict(status='DIAGNOSTIC_COMPLETE',frames=len(report['captures']),controller_feedback_enabled=False)));return 0
    except (ValueError,KeyError,TypeError,OSError) as error:print(json.dumps(dict(status='INVALID',error=str(error))));return 2


if __name__=='__main__':raise SystemExit(main())
