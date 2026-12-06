"""Fixed midpoint examples after final selection; no tuning or frame cherry-picking."""
from pathlib import Path
import json,sys
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
import cv2,numpy as np,torch
from PIL import Image,ImageDraw
from training.scripts.train_geometry_candidate import GeometryDataset
from perception.models.segmentation_model import load_segmentation_model
p=R/'data/segmentation_geometry_candidate_20261205_round8/result.json';result=json.loads(p.read_text());assert result['offline_candidate_ready']
manifest=R/'data/segmentation_geometry_dataset_20261205_round8/manifest.json';m=json.loads(manifest.read_text())
groups={}
for s in m['samples']:
 if s['split']=='test':groups.setdefault(s['source_sha256'],[]).append(s)
samples=[items[len(items)//2] for items in groups.values()];assert len(samples)==4
torch.set_num_threads(2);device=torch.device('mps')
models=[load_segmentation_model(str(R/'data/segmentation_dataset/checkpoints/segnet_best.pt'),device),load_segmentation_model(result['best']['checkpoint'],device)]
assert models[0].checkpoint_sha256=='5ff60c6f7198827284d60d975468526d87c97af59dc760958b0570ca6d121734'
assert models[1].checkpoint_sha256==result['selected_checkpoint_sha256']
canvas=Image.new('RGB',(2048,4*292),'#202020');draw=ImageDraw.Draw(canvas);palette=np.array([[25,25,25],[255,210,0],[0,220,255]],np.uint8)
with torch.no_grad():
 for row,(tensor,truth,ids,source,track) in enumerate(GeometryDataset(manifest.parent,samples)):
  rgb=(tensor.numpy().transpose(1,2,0)*255).round().astype(np.uint8);gt=truth.numpy();label=palette[np.minimum(gt,2)];label[gt==255]=100
  images=[rgb,label]+[palette[model(tensor[None].to(device)).argmax(1)[0].cpu().numpy()] for model in models]
  for col,(title,pixels) in enumerate(zip(['RGB input','geometry visible paint','April prediction','selected candidate'],images)):
   canvas.paste(Image.fromarray(pixels),(col*512,row*292+32));draw.text((col*512+5,row*292+6),f'{track} | {title}',fill='white')
path=W/'round8-mask-review.jpg';canvas.save(path,quality=95)
(W/'round8-mask-review.json').write_text(json.dumps({'selection':'fixed midpoint sample for each final-test source, chosen after candidate frozen','samples':samples,'checkpoints':[model.checkpoint_sha256 for model in models],'image':str(path)},indent=2)+'\n')
print(path)
