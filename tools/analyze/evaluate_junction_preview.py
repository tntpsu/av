#!/usr/bin/env python3
"""Frozen-model development screen on source-pinned Unity static paint renders.

These frames have no moving vehicle, traffic, native delivery clock or observer
membership. A PASS is never closed-loop, road-association or release evidence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
import torch
import yaml
from perception.models.segmentation_model import load_segmentation_model


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(prediction,truth,roi):
    p=prediction[roi]; t=truth[roi]
    intersection=int(np.count_nonzero(p&t)); union=int(np.count_nonzero(p|t))
    return dict(iou_pct=100*intersection/union if union else None,
        recall_pct=100*intersection/int(t.sum()) if t.any() else None,
        precision_pct=100*intersection/int(p.sum()) if p.any() else 0.,
        truth_pixels=int(t.sum()),predicted_pixels=int(p.sum()))


def validate_pair(bgr, teacher, expected_shape):
    if bgr is None or teacher is None or bgr.shape[:2]!=teacher.shape or teacher.shape!=expected_shape:
        raise ValueError('Missing or mismatched RGB/paint camera pair')
    truth=teacher>127
    if not truth.any():raise ValueError('Empty independent paint teacher')
    # This preview uses white Lit paint, fixed lighting, no AA/postprocessing.
    # A startup-empty RGB is invalid evidence, not a neural-network failure.
    rgb_white=np.min(bgr,axis=2)>200
    agreement=float(np.count_nonzero(rgb_white&truth)/np.count_nonzero(rgb_white|truth))
    if agreement < .99:raise ValueError(f'RGB/teacher paint mismatch: {agreement:.6f} IoU')
    return truth,agreement


def predict_masks(model,rgb,size):
    tensor=torch.from_numpy(cv2.resize(rgb,(size[1],size[0])).astype(np.float32)/255).permute(2,0,1)[None]
    with torch.inference_mode():classes=model(tensor).argmax(1)[0].numpy().astype(np.uint8)
    raw=cv2.resize(classes,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_NEAREST)>0
    runtime=classes.copy(); runtime[int(runtime.shape[0]*.8):]=0  # exact existing inference hood policy
    pred=cv2.resize(runtime,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_NEAREST)>0
    return raw,pred


def evaluate(directory, checkpoint, config, expected_model_sha, output):
    if output.exists():raise ValueError('Evaluation directory must be new')
    receipt_path=directory/'receipt.json'; receipt=json.loads(receipt_path.read_text())
    if receipt.get('schema_version')!='junction_static_camera_preview_v1' or receipt.get('driving_qualified') is not False or receipt.get('branch_control_supported') is not False:
        raise ValueError('Unsupported or control-authoritative preview receipt')
    if digest(checkpoint)!=expected_model_sha:raise ValueError('Frozen checkpoint hash mismatch')
    cfg=yaml.safe_load(config.read_bytes()); size=cfg['perception']['segmentation_input_size']
    if len(size)!=2 or any(isinstance(v,bool) or not isinstance(v,int) or not 64<=v<=2048 for v in size):
        raise ValueError('Invalid current segmentation resize')
    torch.set_num_threads(1)
    model=load_segmentation_model(str(checkpoint),torch.device('cpu'))
    if model.checkpoint_sha256!=expected_model_sha:raise ValueError('Loaded model bytes changed')
    rows=[]; images=[]; seen=set()
    captures=receipt.get('captures')
    if not isinstance(captures,list) or not captures:raise ValueError('Missing static camera captures')
    for capture in captures:
        if capture['id'] in seen:raise ValueError('Duplicate camera frame ID')
        seen.add(capture['id']); files=[]
        for key in ('rgb','paint'):
            name=capture[key]
            if Path(name).name!=name:raise ValueError('Preview files must be local basenames')
            path=directory/name
            if path.resolve().parent!=directory.resolve():raise ValueError('Preview file escaped capture directory')
            files.append(path)
        bgr=cv2.imread(str(files[0])); teacher=cv2.imread(str(files[1]),cv2.IMREAD_GRAYSCALE)
        truth,agreement=validate_pair(bgr,teacher,(receipt['height'],receipt['width']))
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        raw,pred=predict_masks(model,rgb,size)
        row=dict(id=capture['id'],road_id=capture['road_id'],station_m=capture['station_m'],rgb_sha256=digest(files[0]),paint_sha256=digest(files[1]),
                 rgb_teacher_paint_iou=agreement,raw_full_frame=metrics(raw,truth,np.s_[:,:]),runtime_full_frame=metrics(pred,truth,np.s_[:,:]),
                 runtime_top80=metrics(pred,truth,np.s_[:int(rgb.shape[0]*.8),:]))
        # The preregistered full-frame 80% screen is diagnostic only. Report
        # the standard hood exclusion separately; never drop failed rows.
        row['development_screen_pass']=all(v is not None and v>=80 for k,v in row['runtime_full_frame'].items() if k.endswith('_pct'))
        rows.append(row); images.append((capture['id'],pred,rgb,truth))
    report=dict(schema_version='junction_frozen_camera_development_v1',status='PASS' if all(r['development_screen_pass'] for r in rows) else 'FAIL',
        driving_qualified=False,road_membership_qualified=False,branch_control_supported=False,
        receipt_sha256=digest(receipt_path),source_pins={k:receipt[k] for k in ('artifact_sha256','track_sha256','specification_sha256','views_sha256')},
        checkpoint_sha256=model.checkpoint_sha256,config_sha256=digest(config),input_size_hw=size,
        screen=dict(floor_pct=80,scope='runtime_full_frame',purpose='development only; full frame includes normal hood suppression'),captures=rows,
        limitations=['static preview camera differs from mounted runtime camera','no hood or traffic','no native delivery or moving observer','no observed road membership or station covariance qualification','not a held-out drive dataset'])
    output.mkdir(parents=True)
    for identity,pred,rgb,truth in images:
        cv2.imwrite(str(output/(identity+'_prediction.png')),pred.astype(np.uint8)*255)
        overlay=rgb.copy(); overlay[truth]=[255,40,200]; overlay[pred]=[30,230,255]; overlay[pred&truth]=[80,255,80]
        cv2.imwrite(str(output/(identity+'_overlay.png')),cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR))
    with (output/'report.json').open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_directory',type=Path)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--expected-model-sha',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:
        report=evaluate(args.capture_directory,args.checkpoint,args.config,args.expected_model_sha,args.output)
        print(json.dumps(dict(status=report['status'],frames=len(report['captures']),driving_qualified=False,report=str(args.output/'report.json'))))
        return 0 if report['status']=='PASS' else 1
    except (ValueError,KeyError,TypeError,OSError) as error:
        print(json.dumps(dict(status='INVALID',error=str(error))));return 2


if __name__=='__main__':raise SystemExit(main())
