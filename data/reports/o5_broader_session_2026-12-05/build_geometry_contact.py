"""Deterministic middle-frame teacher previews, before any candidate metrics."""
import argparse,json
from collections import defaultdict
from pathlib import Path
import cv2,numpy as np

p=argparse.ArgumentParser();p.add_argument('manifest',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
data=json.loads(args.manifest.read_text());root=args.manifest.parent;groups=defaultdict(list)
for sample in data['samples']:groups[sample['track_id']].append(sample)
rows=[]
for track,samples in groups.items():
 sample=samples[len(samples)//2];raw=cv2.imread(str(root/sample['image']));overlay=cv2.imread(str(root/sample['overlay']))
 mask=cv2.imread(str(root/sample['mask']),cv2.IMREAD_GRAYSCALE)
 colors=np.zeros_like(raw);colors[mask==1]=(0,215,255);colors[mask==2]=(255,220,0);colors[mask==255]=(80,80,80)
 row=np.zeros((280,960,3),np.uint8)
 title=f'{track} | {sample["split"]} | {sample["time_s"]:.1f}s'
 cv2.putText(row,title,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.47,(240,240,240),1,cv2.LINE_AA)
 for i,(label,img) in enumerate([('camera',raw),('visible-paint label',colors),('overlay',overlay)]):
  cv2.putText(row,label,(i*320+8,42),cv2.FONT_HERSHEY_SIMPLEX,.45,(210,210,210),1,cv2.LINE_AA)
  row[48:280,i*320:(i+1)*320]=cv2.resize(img,(320,232),interpolation=cv2.INTER_NEAREST if i==1 else cv2.INTER_AREA)
 rows.append(row)
args.output.parent.mkdir(parents=True,exist_ok=True)
if not rows:raise SystemExit('No label previews')
outputs=[]
for start in range(0,len(rows),5):
 output=args.output.with_name(f'{args.output.stem}-{start//5+1}{args.output.suffix}')
 if not cv2.imwrite(str(output),np.vstack(rows[start:start+5])):raise SystemExit('Cannot write label contact sheet')
 outputs.append(str(output))
print(json.dumps({'tracks':len(rows),'outputs':outputs},indent=2))
