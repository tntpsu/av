"""Inspect fixed validation/training examples after the bounded run; no selection."""
from pathlib import Path
import json,sys
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
import cv2,numpy as np,torch
from perception.models.segmentation_model import load_segmentation_model
run=R/'data/segmentation_geometry_candidate_20261205_round1'
config=json.loads((run/'config.json').read_text());result=json.loads((run/'result.json').read_text())
manifest=Path(config['manifest']);data=json.loads(manifest.read_text());device=torch.device(config['device']);torch.set_num_threads(2)
base=load_segmentation_model(config['init_checkpoint'],device);candidate=load_segmentation_model(result['best']['checkpoint'],device)
assert base.checkpoint_sha256==config['init_checkpoint_sha256']
assert candidate.checkpoint_sha256==result['selected_checkpoint_sha256']
tracks=['highway_3lane_l3b_late_follower_commit_past','highway_65','i79_nb_km3_steep_curve','highway_3lane_l2_pass_slow_lead','i79_nb_km37_c1_pass_and_return']
rows=[];selected=[]
for track in tracks:
 samples=[s for s in data['samples'] if s['track_id']==track];s=samples[len(samples)//2];selected.append({k:s[k] for k in ['track_id','split','frame','time_s','source_sha256']})
 image=cv2.imread(str(manifest.parent/s['image']));truth=cv2.imread(str(manifest.parent/s['mask']),cv2.IMREAD_GRAYSCALE)
 rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB);input=cv2.resize(rgb,tuple(config['size']),interpolation=cv2.INTER_LINEAR)
 tensor=torch.from_numpy(np.transpose(input.astype(np.float32)/255,(2,0,1))).unsqueeze(0).to(device)
 with torch.no_grad():masks=[m(tensor).argmax(1)[0].cpu().numpy().astype(np.uint8) for m in [base,candidate]]
 masks=[cv2.resize(m,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_NEAREST) for m in masks]
 def paint(mask):
  out=(image*.6).astype(np.uint8);out[mask==1]=(0,215,255);out[mask==2]=(255,220,0);out[mask==255]=(70,70,70);return out
 row=np.zeros((240,1024,3),np.uint8)
 cv2.putText(row,f'{track} | {s["split"]} | {s["time_s"]:.1f}s',(8,20),cv2.FONT_HERSHEY_SIMPLEX,.45,(240,240,240),1,cv2.LINE_AA)
 for i,(name,pixels) in enumerate([('camera',image),('teacher',paint(truth)),('April checkpoint',paint(masks[0])),('candidate',paint(masks[1]))]):
  cv2.putText(row,name,(i*256+8,40),cv2.FONT_HERSHEY_SIMPLEX,.43,(220,220,220),1,cv2.LINE_AA)
  row[48:240,i*256:(i+1)*256]=cv2.resize(pixels,(256,192),interpolation=cv2.INTER_AREA if i==0 else cv2.INTER_NEAREST)
 rows.append(row)
out=W/'o5-candidate-comparison.jpg';assert cv2.imwrite(str(out),np.vstack(rows))
(W/'o5-candidate-preview-frames.json').write_text(json.dumps(selected,indent=2)+'\n')
print(out)
