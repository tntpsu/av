#!/usr/bin/env python3
"""Static spawn-initialized association study. Never a moving observer reset.

Priors come from the registered fixture's nominal spawn and fixed uncertainty.
Native lateral/yaw truth is used only after fitting for independent grading.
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
import yaml
from av_stack.road_network import RoadNetwork
from perception.inference import LaneDetectionInference
from perception.junction_paint import VisiblePaintMap
from perception.junction_association import JunctionBoundaryAssociator
from perception.lane_geometry import Calibration,LaneEvidence
from perception.lane_association import AssociationPrior,wrap


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(directory,surface,track,checkpoint,config,plan,output,*,retain_partial_identity_pose=False):
    if output.exists():raise ValueError('Static association output must be new')
    receipt=json.loads((directory/'receipt.json').read_text());declaration=json.loads(plan.read_text())
    if receipt.get('driving_qualified') is not False or sha(surface)!=receipt['artifact_sha256'] or sha(track)!=receipt['track_sha256'] or sha(checkpoint)!=declaration['frozen_neural_sha256']:
        raise ValueError('Static association source/model mismatch')
    n=RoadNetwork.from_track(yaml.safe_load(track.read_bytes()));p=VisiblePaintMap.load_file(n,surface,expected_artifact_sha256=receipt['artifact_sha256'],expected_track_sha256=receipt['track_sha256'],expected_specification_sha256=receipt['specification_sha256']);matcher=JunctionBoundaryAssociator(p)
    cfg=yaml.safe_load(config.read_bytes())['perception']
    detector=LaneDetectionInference(use_gpu=False,fallback_to_cv=False,segmentation_model_path=str(checkpoint),segmentation_mode=True,segmentation_input_size=tuple(cfg['segmentation_input_size']),
        segmentation_fit_min_row_ratio=cfg['segmentation_fit_min_row_ratio'],segmentation_fit_max_row_ratio=cfg['segmentation_fit_max_row_ratio'],segmentation_ransac_enabled=cfg['segmentation_ransac_enabled'],
        segmentation_ransac_residual_px=cfg['segmentation_ransac_residual_px'],segmentation_ransac_min_inliers=cfg['segmentation_ransac_min_inliers'],segmentation_ransac_max_trials=cfg['segmentation_ransac_max_trials'],lane_assignment=cfg['lane_assignment'])
    if not detector.segmentation_model_loaded or detector.segmentation_model.checkpoint_sha256!=declaration['frozen_neural_sha256']:raise ValueError('Loaded static detector mismatch')
    nominal={group['road']:group['offset_right_m'] for group in declaration['poses']};rows=[]
    for index,capture in enumerate(receipt['captures']):
        road=capture['road_id'];station=capture['station_m'];frame=n.curves[road].frame(station)
        # This is an explicit, stationary fixture initialization. No native body
        # pose or heading measurement supplies the prior, and no observer exists.
        prior=AssociationPrior(nominal[road],frame.heading_right_rad,.05,.01)
        rgb=cv2.cvtColor(cv2.imread(str(directory/capture['rgb'])),cv2.COLOR_BGR2RGB);detector.detect(rgb)
        left=np.array(detector.last_segmentation_debug['fit_points_left'],float).reshape(-1,2);right=np.array(detector.last_segmentation_debug['fit_points_right'],float).reshape(-1,2)
        evidence=LaneEvidence(left[:,1],left[:,0],right[:,0],0.,index,right_rows_px=right[:,1])
        calibration=Calibration(receipt['width'],receipt['height'],capture['horizontal_fov_deg'],capture['vertical_fov_deg'],ride_height_m=cfg['vehicle_ride_height_m'])
        baseline=matcher.fit(evidence,calibration,road,station,[0,1,0],prior)
        result=matcher.fit(evidence,calibration,road,station,[0,1,0],prior,retain_partial_identity_pose=True) if retain_partial_identity_pose else baseline
        row=dict(id=capture['id'],available=result['available'],reason=result['reason'],candidate_count=len(result['candidates']),result=result,pair_only_available=baseline['available'],pair_only_reason=baseline['reason'],observed_fit_points=dict(left=left.tolist(),right=right.tolist()),
            initializer='registered stationary nominal spawn only; sigma .05m/.01rad',image_epoch_kind='static_index_not_physics_clock',qualified_for_control=False)
        if result['available']:
            body=np.array([capture['body_position'][k] for k in ('x','y','z')]);body[1]=frame.point[1]
            _,truth_d=n.curves[road].project(body,(0.,n.curves[road].road.length_m));forward=capture['camera_forward'];truth_heading=float(np.arctan2(forward['x'],forward['z']))
            row['independent_grade']=dict(position_error_m=result['pose']['offset_right_m']-truth_d,body_heading_error_rad=wrap(result['pose']['body_heading_world_right_rad']-truth_heading))
        if result['partial_pose_candidates']:
            body=np.array([capture['body_position'][k] for k in ('x','y','z')]);body[1]=frame.point[1]
            _,truth_d=n.curves[road].project(body,(0.,n.curves[road].road.length_m))
            row['partial_candidate_position_errors_m']=[c['offset_right_m']-truth_d for c in result['partial_pose_candidates']]
        rows.append(row)
    report=dict(schema_version='junction_static_association_study_v1',status='RESEARCH_RESULT',checkpoint_sha256=sha(checkpoint),config_sha256=sha(config),surface_sha256=sha(surface),plan_sha256=sha(plan),
        detector_input='RGB only',native_pose_used_only_after_fit_for_grade=True,controller_feedback_enabled=False,road_membership_verified=False,station_covariance_qualified=False,captures=rows,
        limitations=['independent stationary spawn initializations','not causal moving tracking or empirical covariance qualification','unavailable and ambiguous frames all retained','unseeded runtime RANSAC first pass; no repeat selection'])
    output.mkdir(parents=True)
    def encode(value):
        if isinstance(value,np.ndarray):return value.tolist()
        if isinstance(value,np.generic):return value.item()
        raise TypeError(type(value).__name__)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False,default=encode)+'\n');return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('capture_directory',type=Path)
    for key in ('surface','track','checkpoint','config','plan','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--retain-partial-identity-pose',action='store_true')
    a=p.parse_args()
    try:
        r=analyze(a.capture_directory,a.surface,a.track,a.checkpoint,a.config,a.plan,a.output,retain_partial_identity_pose=a.retain_partial_identity_pose);print(json.dumps(dict(status=r['status'],frames=len(r['captures']),available=sum(c['available'] for c in r['captures']),controller_feedback_enabled=False)));return 0
    except (ValueError,KeyError,TypeError,OSError) as error:print(json.dumps(dict(status='INVALID',error=str(error))));return 2


if __name__=='__main__':raise SystemExit(main())
