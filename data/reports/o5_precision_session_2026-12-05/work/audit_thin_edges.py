"""Validation-only diagnosis after the round-6 final verdict; no test reads."""
from pathlib import Path
from collections import defaultdict
import json,sys
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
import cv2,numpy as np,torch
from training.scripts.train_geometry_candidate import GeometryDataset
from perception.models.segmentation_model import load_segmentation_model
run=R/'data/segmentation_geometry_candidate_20261205_round6';result=json.loads((run/'result.json').read_text());config=json.loads((run/'config.json').read_text())
manifest=Path(config['manifest']);data=json.loads(manifest.read_text());samples=[s for s in data['samples'] if s['split']=='val'];assert len(samples)==182
dataset=GeometryDataset(manifest.parent,samples);torch.set_num_threads(2)
model=load_segmentation_model(result['best']['checkpoint'],torch.device('mps'));assert model.checkpoint_sha256==result['selected_checkpoint_sha256']
totals=defaultdict(lambda:defaultdict(int));preview=False
with torch.no_grad():
 for i,(image,truth,ids,source,track) in enumerate(dataset):
  prediction=model(image[None].to('mps')).argmax(1)[0].cpu().numpy();gt=truth.numpy();positive=(gt>0)&(gt!=255);pred=prediction>0;missing=positive&~pred
  distance=cv2.distanceTransform((~pred).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
  t=totals[track];t['paint_pixels']+=int(positive.sum());t['missed_pixels']+=int(missing.sum())
  for n in [1,2,3]:t[f'missed_within_{n}px_of_prediction']+=int((missing&(distance<=n+.01)).sum())
  left=(ids.numpy()==1)&positive;t['left_pixels']+=int(left.sum());t['left_missed']+=int((left&missing).sum())
  if 'l3b_' in track and not preview and i>=10:
   n,cc,stats,_=cv2.connectedComponentsWithStats(missing.astype(np.uint8))
   if n>1:
    k=1+np.argmax(stats[1:,cv2.CC_STAT_AREA]);x,y,w,h=stats[k,:4];x0=max(0,x-15);x1=min(gt.shape[1],x+w+15);y0=max(0,y-15);y1=min(len(gt),y+h+15)
    rgb=(image.numpy().transpose(1,2,0)*255).round().astype(np.uint8);palette=np.array([[30,30,30],[255,210,0],[0,220,255]],np.uint8);label=palette[np.minimum(gt,2)];label[gt==255]=100;error=rgb.copy();error[missing]=(255,0,0);pieces=[]
    for title,pixels in [('input',rgb),('label',label),('prediction',palette[prediction]),('missed paint',error)]:
     crop=cv2.resize(pixels[y0:y1,x0:x1],(300,300),interpolation=cv2.INTER_NEAREST);panel=np.zeros((330,300,3),np.uint8);panel[30:]=crop;cv2.putText(panel,title,(5,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1);pieces.append(panel)
    cv2.imwrite(str(W/'round6-validation-thin-crop.jpg'),cv2.cvtColor(np.hstack(pieces),cv2.COLOR_RGB2BGR));preview=True
report={'validation_only':True,'test_sources_read':False,'candidate_sha256':model.checkpoint_sha256,'by_track':dict(totals)}
for t in report['by_track'].values():
 t['missed_near_2px_fraction']=t['missed_within_2px_of_prediction']/max(1,t['missed_pixels'])
p=W/'round6-validation-thin-audit.json';assert not p.exists();p.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
