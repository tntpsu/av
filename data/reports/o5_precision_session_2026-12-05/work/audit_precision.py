"""Validation-only diagnosis of round-one paint errors; never selects on test."""
import json,sys
from pathlib import Path
from collections import defaultdict
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
import cv2,numpy as np,torch
from training.scripts.train_geometry_candidate import GeometryDataset,pixel_counts,counts_metrics
from perception.models.segmentation_model import load_segmentation_model
run=R/'data/segmentation_geometry_candidate_20261205_round1';config=json.loads((run/'config.json').read_text());result=json.loads((run/'result.json').read_text())
manifest=Path(config['manifest']);data=json.loads(manifest.read_text());samples=[s for s in data['samples'] if s['split']=='val'];assert len(samples)==182
model=load_segmentation_model(result['best']['checkpoint'],torch.device('mps'));assert model.checkpoint_sha256==result['selected_checkpoint_sha256'];torch.set_num_threads(2)
dataset=GeometryDataset(manifest.parent,samples);totals=defaultdict(lambda:defaultdict(int));oracle=defaultdict(lambda:np.zeros(7,np.int64));crops=[]
with torch.no_grad():
 for i,(tensor,truth,ids,source,track) in enumerate(dataset):
  pred=model(tensor.unsqueeze(0).to('mps')).argmax(1)[0].cpu();count=pixel_counts(pred,truth,ids);t=totals[track]
  for k,v in zip(['tp','fp','fn','left_tp','left_n','hood_fp','hood_n'],count):t[k]+=int(v)
  gt=truth.numpy();p=pred.numpy();valid=gt!=255;fg=(gt>0)&valid;fp=(p>0)&valid&~fg
  distance=cv2.distanceTransform((~fg).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
  rgb=(tensor.numpy().transpose(1,2,0)*255).round().astype(np.uint8);hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);h,s,v=np.moveaxis(hsv,-1,0)
  photometric=((s<=60)&(v>=210))|((h>=15)&(h<=40)&(s>=80)&(v>=140))
  photometric[int(len(gt)*.8):]=False
  oracle[track]+=pixel_counts(torch.from_numpy(photometric.astype(np.int64)),truth,ids)
  for name,m in [('within_1px',distance<=1.01),('within_2px',distance<=2.01),('above_fit_band',np.indices(fp.shape)[0]<len(gt)*.2),('hood',np.indices(fp.shape)[0]>=len(gt)*.8),('photometric_paint',photometric)]:t['fp_'+name]+=int((fp&m).sum())
  if 'l3b_' in track and len(crops)<1 and i==len([s for s in samples[:i] if 'l3b_' in s['track_id']]) and i>=10:
   # Fixed eleventh validation example, choose largest FP component for diagnosis.
   visible=fp.copy();visible[:int(len(gt)*.2)]=False;visible[int(len(gt)*.8):]=False
   n,cc,stats,_=cv2.connectedComponentsWithStats(visible.astype(np.uint8))
   if n>1:
    k=1+np.argmax(stats[1:,cv2.CC_STAT_AREA]);x,y,w,h=stats[k,:4];x0=max(0,x-15);x1=min(gt.shape[1],x+w+15);y0=max(0,y-15);y1=min(len(gt),y+h+15)
    palette=np.array([[30,30,30],[255,210,0],[0,220,255]],np.uint8);label=palette[np.minimum(gt,2)];label[gt==255]=100;prediction=palette[p];error=rgb.copy();error[fp]=(255,0,0)
    pieces=[]
    for title,img in [('input',rgb),('label',label),('prediction',prediction),('false paint',error)]:
     crop=cv2.resize(img[y0:y1,x0:x1],(300,300),interpolation=cv2.INTER_NEAREST);panel=np.zeros((330,300,3),np.uint8);panel[30:]=crop;cv2.putText(panel,title,(5,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1);pieces.append(panel)
    cv2.imwrite(str(W/'validation-fp-crop.jpg'),cv2.cvtColor(np.hstack(pieces),cv2.COLOR_RGB2BGR));crops.append(samples[i])
report={'validation_only':True,'candidate_sha256':model.checkpoint_sha256,'by_track':{},'preview_samples':crops}
for track,t in totals.items():
 counts=[t[k] for k in ['tp','fp','fn','left_tp','left_n','hood_fp','hood_n']];m=counts_metrics(counts);m['precision']=t['tp']/(t['tp']+t['fp']);m['recall']=t['tp']/(t['tp']+t['fn']);m['fp_regions']={k:round(v/t['fp'],4) for k,v in t.items() if k.startswith('fp_')};m['photometric_oracle']=counts_metrics(oracle[track]);report['by_track'][track]=m
(W/'precision_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['by_track'],indent=2))
