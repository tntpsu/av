#!/usr/bin/env python3
"""Prepare an isolated, auditable geometry-aware lane-paint dataset.

Input JSON: {"recordings": [{"recording": "/abs/drive.h5", "split": "train"}, ...]}
Omit split for deterministic whole-recording assignment. Validation/test drives
must be chosen before examining model results. This script never trains a model.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
import cv2
import h5py
import numpy as np
from tools.drive_summary_core import select_time_base
from tools.gt_station_replay import track_yaml_for
from training.utils.geometry_labels import (SCHEMA,LabelUnavailable,RoadMarkings,make_frame_label,record_split,sha256,_projection_path)


def source_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def resolve_sources(input_manifest):
    data=json.loads(input_manifest.read_text())
    rows=data.get('recordings') if isinstance(data,dict) else None
    if not isinstance(rows,list) or not rows:raise ValueError('Input needs a nonempty recordings list')
    sources=[];seen={}
    for row in rows:
        if not isinstance(row,dict):raise ValueError('Recording entries must be objects')
        p=(input_manifest.parent/row['recording']).resolve()
        if not p.is_file():raise ValueError(f'Recording missing: {p}')
        identity=source_hash(p)
        if row.get('source_sha256') is not None and row['source_sha256']!=identity:
            raise ValueError(f'Pinned source content changed: {p.name}')
        split=row.get('split') or record_split(identity)
        if split not in ['train','val','test']:raise ValueError(f'Invalid split: {split}')
        if identity in seen:
            if seen[identity]!=split:raise ValueError(f'Same drive assigned across splits: {p.name}')
            raise ValueError(f'Duplicate drive content: {p.name}')
        seen[identity]=split
        with h5py.File(p,'r') as f:
            meta=json.loads(f.attrs.get('metadata','{}'))
            tid=(meta.get('recording_provenance') or {}).get('track_id')
        if not isinstance(tid,str) or not tid:raise ValueError('Recording has no proven track identity')
        track=(input_manifest.parent/row['track_yaml']).resolve() if row.get('track_yaml') else track_yaml_for(tid)
        if track is None or not track.is_file():raise ValueError(f'Track YAML not found for {p.name}')
        start=float(row.get('start_s',0));end=None if row.get('end_s') is None else float(row['end_s'])
        if not np.isfinite(start) or start<0 or (end is not None and (not np.isfinite(end) or end<=start)):
            raise ValueError('Invalid source time window')
        sources.append({'path':p,'sha256':identity,'split':split,'track':track,'track_id':tid,'start_s':start,'end_s':end})
    return sources


def overlay(image,labels):
    out=image.copy();colors={1:(255,215,0),2:(0,240,255)}
    for label,color in colors.items():
        m=labels==label
        out[m]=(.35*image[m]+.65*np.array(color)).astype(np.uint8)
    # Ignore pixels are deliberately left unobscured for inspection.
    return out


def prepare(input_manifest,output_dir,*,sample_every_s=1.,max_frames_per_recording=120,min_foreground_pixels=100):
    input_manifest=Path(input_manifest).resolve();output_dir=Path(output_dir).resolve()
    if output_dir.exists():raise ValueError('Dataset output already exists; choose a new version')
    if not np.isfinite(sample_every_s) or sample_every_s<=0 or not 1<=max_frames_per_recording<=10000:
        raise ValueError('Use a positive sample interval and 1–10000 frames per recording')
    sources=resolve_sources(input_manifest)  # validate identity/splits before creating outputs
    output_dir.mkdir(parents=True)
    skip=Counter();samples=[];source_reports=[]
    code={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__).resolve(),ROOT/'training/utils/geometry_labels.py',_projection_path,ROOT/'tools/gt_path_curvature_replay.py']}
    try:
        for source in sources:
            road=RoadMarkings(source['track']);kept=0;source_skip=Counter();examples={}
            with h5py.File(source['path'],'r',rdcc_nbytes=64*1024*1024) as f:
                if 'vehicle/timestamps' not in f or 'camera/images' not in f:
                    raise ValueError(f'{source["path"].name}: playback/image fields missing')
                raw=np.asarray(f['vehicle/timestamps'][:],dtype=float)
                resolved=select_time_base(f,raw);t=np.asarray(resolved['timestamps'],dtype=float)
                if len(t)!=len(f['camera/images']) or len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<0):
                    raise ValueError('Front image/control rows or clock do not align')
                relative=t-t[0]
                start=source['start_s'];end=source['end_s'] if source['end_s'] is not None else float(relative[-1])
                if not start<end<=relative[-1]+1e-6:raise ValueError('Source time window lies outside the recording')
                interval=max(sample_every_s,(end-start)/max_frames_per_recording)
                last=start-interval
                for index,seconds in enumerate(relative):
                    if seconds<start or seconds>end or seconds-last<interval-1e-9:continue
                    if 'camera/image_is_placeholder' in f and f['camera/image_is_placeholder'][index]:
                        source_skip['Camera placeholder']+=1;continue
                    last=float(seconds)
                    try:
                        image,labels,instances,stats=make_frame_label(f,index,road)
                        foreground=int(np.count_nonzero((labels>0)&(labels<255)))
                        if foreground<min_foreground_pixels:raise LabelUnavailable('Too few confident paint pixels')
                        if sum(n>=3 for n in stats['boundary_pixels'].values())<2:
                            raise LabelUnavailable('Fewer than two visible geometric boundaries')
                    except LabelUnavailable as exc:
                        reason=str(exc);category=reason.split(' error ')[0] if 'reprojection error' in reason else reason
                        source_skip[category]+=1
                        examples.setdefault(category,[])
                        if len(examples[category])<3:examples[category].append({'frame':index,'detail':reason})
                        continue
                    stem=f'{source["sha256"][:12]}_{index:06d}'
                    split=source['split'];folder=output_dir/split
                    for name in ['images','masks','overlays','boundaries']:(folder/name).mkdir(parents=True,exist_ok=True)
                    paths={'image':Path(split)/'images'/f'{stem}.png','mask':Path(split)/'masks'/f'{stem}.png','overlay':Path(split)/'overlays'/f'{stem}.png','boundaries':Path(split)/'boundaries'/f'{stem}.png'}
                    for key,pixels in [('image',cv2.cvtColor(image,cv2.COLOR_RGB2BGR)),('mask',labels),('boundaries',instances),('overlay',cv2.cvtColor(overlay(image,labels),cv2.COLOR_RGB2BGR))]:
                        if not cv2.imwrite(str(output_dir/paths[key]),pixels):raise OSError(f'Cannot save {key}')
                    artifact_hashes={k:sha256(output_dir/v) for k,v in paths.items()}
                    samples.append({'recording':str(source['path']),'source_sha256':source['sha256'],'track_id':source['track_id'],'split':split,'sha256':artifact_hashes,
                                    'frame':index,'time_s':float(seconds),**{k:str(v) for k,v in paths.items()},**stats})
                    kept+=1
                    if kept>=max_frames_per_recording:break
            skip.update(source_skip)
            source_reports.append({'recording':str(source['path']),'source_sha256':source['sha256'],'split':source['split'],'track_id':source['track_id'],
                                   'track_yaml':str(source['track']),'track_sha256':sha256(source['track']),'start_s':start,'end_s':end,'sample_interval_s':interval,'kept':kept,'skipped':dict(source_skip),'examples':examples})
        report={'schema':SCHEMA,'artifact_hash_schema':'sha256_per_sample_v1','classes':{'0':'background','1':'yellow road marking','2':'white road marking on any boundary','255':'uncertain/ignore'},
                'geometry_gate':'<=2px max independent Unity screen reprojection error, >=3 points',
                'occlusion_policy':'Skip frames with nearby traffic; v1 does not claim occlusion coverage',
                'split_policy':'Whole source-file SHA256 identity, explicit split or deterministic hash; duplicate sources rejected',
                'source_manifest':str(input_manifest),'source_manifest_sha256':sha256(input_manifest),'code_sha256':code,
                'parameters':{'sample_every_s':sample_every_s,'max_frames_per_recording':max_frames_per_recording,'min_foreground_pixels':min_foreground_pixels},
                'frames':len(samples),'by_split':dict(Counter(s['split'] for s in samples)),'skipped':dict(skip),'sources':source_reports,'samples':samples}
        (output_dir/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
        if not samples:raise ValueError('No validated frames; inspect manifest skip reasons before training')
        return report
    except Exception as exc:
        (output_dir/'preparation_error.json').write_text(json.dumps({'error':str(exc),'completed_frames':len(samples),'sources':source_reports},indent=2)+'\n')
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-manifest',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--sample-every-s',type=float,default=1.);p.add_argument('--max-frames-per-recording',type=int,default=120)
    args=p.parse_args()
    try:
        report=prepare(args.input_manifest,args.output_dir,sample_every_s=args.sample_every_s,max_frames_per_recording=args.max_frames_per_recording)
    except (ValueError,OSError,KeyError) as exc:p.exit(1,f'Preparation failed: {exc}\n')
    print(json.dumps({k:report[k] for k in ['schema','frames','by_split','skipped']},indent=2))
if __name__=='__main__':main()
