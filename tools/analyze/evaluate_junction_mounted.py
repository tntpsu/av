#!/usr/bin/env python3
"""Validate actual-rig static captures before frozen-model development scoring.

No observer/controller promotion, training or moving-drive qualification.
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
from perception.models.segmentation_model import load_segmentation_model
from tools.junction_sources import verify_sources

ROOT=Path(__file__).resolve().parents[2]


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path); result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


shared=module('junction_preview_metrics',ROOT/'tools/analyze/evaluate_junction_preview.py')
projection=module('junction_native_projection',ROOT/'tools/analyze/analyze_fiducial_reprojection_static.py')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def vector(raw):
    result=np.array([raw[k] for k in ('x','y','z')],float)
    if not np.isfinite(result).all():raise ValueError('Nonfinite camera pose')
    return result


def contrast_check(rgb,unpainted,teacher):
    if rgb is None or unpainted is None or teacher is None or rgb.shape!=unpainted.shape or rgb.shape[:2]!=teacher.shape:
        raise ValueError('Missing/mismatched actual-camera RGB/contrast/teacher images')
    truth=teacher>127
    if not truth.any():raise ValueError('Empty actual-camera paint teacher')
    contrast=np.max(np.abs(rgb.astype(np.int16)-unpainted.astype(np.int16)),axis=2)>16
    agreement=float(np.count_nonzero(truth&contrast)/np.count_nonzero(truth|contrast))
    return truth,agreement


def reproject(capture,width,height):
    points=np.array([vector(p['world']) for p in capture['fiducials']])
    native=np.array([[p['screen_top_left']['x'],p['screen_top_left']['y']] for p in capture['fiducials']],float)
    if len(points)<3:raise ValueError('Fewer than three native visible paint fiducials')
    uv=projection.project_world_points(points,vector(capture['camera_position']),vector(capture['camera_forward']),width,height,
        capture['horizontal_fov_deg'],capture['vertical_fov_deg'],camera_up=vector(capture['camera_up']))
    error=np.linalg.norm(uv-native,axis=1)
    if not np.isfinite(error).all():raise ValueError('Invalid independent native reprojection')
    return dict(points=len(points),max_error_px=float(error.max()),mean_error_px=float(error.mean()))


def near_field_mask(capture,width,height,paint_y,depth):
    forward=vector(capture['camera_forward']);up=vector(capture['camera_up']);right=np.cross(up,forward)
    fy=height/(2*np.tan(np.deg2rad(capture['vertical_fov_deg']/2)));fx=width/(2*np.tan(np.deg2rad(capture['horizontal_fov_deg']/2)))
    y,x=np.mgrid[:height,:width]
    ray_y=forward[1]+right[1]*(x+.5-width/2)/fx+up[1]*(height/2-y-.5)/fy
    with np.errstate(divide='ignore',invalid='ignore'):distance=(paint_y-vector(capture['camera_position'])[1])/ray_y
    return np.isfinite(distance)&(distance>0)&(distance<=depth)


def evaluate(capture_dir,sources_path,surface_path,plan_path,checkpoint,config,output,*,source_archive=None):
    if output.exists():raise ValueError('Mounted evaluation directory must be new')
    receipt_path=capture_dir/'receipt.json';receipt=json.loads(receipt_path.read_text());plan=json.loads(plan_path.read_text())
    if receipt.get('schema_version')!='junction_mounted_camera_development_v1' or receipt.get('driving_qualified') is not False or receipt.get('branch_control_supported') is not False:
        raise ValueError('Unsupported/authoritative actual-camera receipt')
    if receipt['sources_sha256']!=sha(sources_path) or receipt['artifact_sha256']!=sha(surface_path):raise ValueError('Mounted source/artifact pin mismatch')
    sources=verify_sources(sources_path,expected_sha256=receipt['sources_sha256'],archive=source_archive)
    captures=receipt['captures'];expected=set()
    for group in plan['poses']:
        for station in group['stations']:
            expected.add(f"{group['road']}_{station}")
            if group['road']=='main' and station in plan['legacy_root_controls']:expected.add(f'legacy_main_{station}')
    if len(captures)!=len(expected) or {c['id'] for c in captures}!=expected:raise ValueError('Missing/duplicate/unregistered mounted-camera case')
    cfg=yaml.safe_load(config.read_bytes());size=cfg['perception']['segmentation_input_size'];width,height=receipt['width'],receipt['height']
    surface=json.loads(surface_path.read_text());paint_y=surface['meshes'][1]['vertices'][0]['y'];rows=[];images={};failures=[]
    for capture in captures:
        files={}
        for key in ('rgb','unpainted','paint'):
            name=capture[key]
            if Path(name).name!=name:raise ValueError('Capture file must be a local basename')
            path=capture_dir/name
            if path.resolve().parent!=capture_dir.resolve():raise ValueError('Capture image escaped directory')
            files[key]=path
        rgb=cv2.imread(str(files['rgb']));black=cv2.imread(str(files['unpainted']));teacher=cv2.imread(str(files['paint']),cv2.IMREAD_GRAYSCALE)
        truth,agreement=contrast_check(rgb,black,teacher)
        if truth.shape!=(height,width):raise ValueError('Capture dimensions contradict native receipt')
        reprojection=reproject(capture,width,height)
        row=dict(id=capture['id'],road_id=capture['road_id'],variant=capture['variant'],station_m=capture['station_m'],
            files_sha256={k:sha(p) for k,p in files.items()},contrast_teacher_iou=agreement,reprojection=reprojection)
        if agreement<plan['RGB_teacher_contrast_iou_min']:failures.append(capture['id']+':RGB_teacher_contrast')
        if reprojection['max_error_px']>plan['projection_limit_px']:failures.append(capture['id']+':native_reprojection')
        rows.append(row);images[capture['id']]=(capture,cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB),truth)
    controls=[]
    for station in plan['legacy_root_controls']:
        native,_,a=images[f'legacy_main_{station}'];current,_,b=images[f'main_{station}']
        roi=near_field_mask(native,width,height,paint_y,plan['legacy_control_gate']['near_field_m'])
        metric=shared.metrics(b,a,roi);controls.append(dict(station_m=station,**metric))
        if metric['iou_pct'] is None or metric['iou_pct']<plan['legacy_control_gate']['paint_iou_min_pct']:failures.append(f'main_{station}:legacy_geometry')
    validation=dict(status='PASS' if not failures else 'INVALID',failures=failures,source_files=len(sources['files']),
        sources_sha256=sha(sources_path),receipt_sha256=sha(receipt_path),surface_sha256=sha(surface_path),plan_sha256=sha(plan_path),
        captures=rows,legacy_controls=controls,driving_qualified=False)
    output.mkdir(parents=True)
    (output/'validation.json').write_text(json.dumps(validation,indent=2,allow_nan=False)+'\n')
    if failures:return validation
    if sha(checkpoint)!=plan['frozen_neural_sha256']:raise ValueError('Frozen model pin mismatch')
    torch.set_num_threads(1);model=load_segmentation_model(str(checkpoint),torch.device('cpu'))
    if model.checkpoint_sha256!=plan['frozen_neural_sha256']:raise ValueError('Loaded model bytes changed')
    scores=[]
    for row in rows:
        capture,rgb,truth=images[row['id']];raw,pred=shared.predict_masks(model,rgb,size)
        score=dict(id=row['id'],variant=row['variant'],raw_full_frame=shared.metrics(raw,truth,np.s_[:,:]),
            runtime_full_frame=shared.metrics(pred,truth,np.s_[:,:]),runtime_top80=shared.metrics(pred,truth,np.s_[:int(height*.8),:]))
        score['development_screen_pass']=all(v is not None and v>=plan['development_screen']['floor_pct'] for k,v in score['runtime_full_frame'].items() if k.endswith('_pct'))
        scores.append(score);cv2.imwrite(str(output/(row['id']+'_prediction.png')),pred.astype(np.uint8)*255)
        overlay=rgb.copy();overlay[truth]=[255,40,200];overlay[pred]=[30,230,255];overlay[truth&pred]=[80,255,80]
        cv2.imwrite(str(output/(row['id']+'_overlay.png')),cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR))
    report=dict(schema_version='junction_mounted_frozen_camera_v1',status='PASS' if all(s['development_screen_pass'] for s in scores) else 'FAIL',
        validation_sha256=sha(output/'validation.json'),checkpoint_sha256=model.checkpoint_sha256,config_sha256=sha(config),input_size_hw=size,
        driving_qualified=False,road_membership_qualified=False,branch_control_supported=False,training_run=False,captures=scores,
        limitations=['static assisted body height/placement','no moving observer or command age/covariance evidence','no branch membership or physical route completion','development views; not whole-drive final holdout'])
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('capture_directory',type=Path)
    for name in ('sources','surface','plan','checkpoint','config','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--source-archive',type=Path,help='Portable producer snapshot for historical capture verification')
    args=parser.parse_args()
    try:
        report=evaluate(args.capture_directory,args.sources,args.surface,args.plan,args.checkpoint,args.config,args.output,source_archive=args.source_archive)
        print(json.dumps(dict(status=report['status'],driving_qualified=False,output=str(args.output))))
        return {'PASS':0,'FAIL':1,'INVALID':2}[report['status']]
    except (ValueError,KeyError,TypeError,OSError) as error:
        print(json.dumps(dict(status='INVALID',error=str(error))));return 2


if __name__=='__main__':raise SystemExit(main())
