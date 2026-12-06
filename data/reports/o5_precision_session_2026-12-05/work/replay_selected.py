"""Post-selection raw-line versus map-width-completed geometry diagnostic."""
from pathlib import Path
import hashlib,importlib.util,json,math,sys
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
import numpy as np
p=R/'data/segmentation_geometry_candidate_20261205_round8/result.json';result=json.loads(p.read_text())
assert result['offline_candidate_ready'],'No functional candidate before offline gates'
spec=importlib.util.spec_from_file_location('decoder_replay',R/'tools/analyze/segmentation_decoder_replay.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
models={'April':R/'data/segmentation_dataset/checkpoints/segnet_best.pt','candidate':Path(result['best']['checkpoint'])}
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(models['candidate'])==result['selected_checkpoint_sha256']
manifest=json.loads((R/'data/segmentation_geometry_dataset_20261205_round8/manifest.json').read_text())
sources=[s for s in manifest['sources'] if s['split']=='test'];assert len(sources)==4
out=W/'round8-decoder-replay';out.mkdir(exist_ok=False);summary=[]
original=module.build_detector
for arm,checkpoint in models.items():
 module.CHECKPOINT=checkpoint;expected=digest(checkpoint)
 def build(cfg):
  detector=original(cfg);assert detector.segmentation_model.checkpoint_sha256==expected
  return detector
 module.build_detector=build
 for source in sources:
  rec=Path(source['recording']);assert digest(rec)==source['source_sha256']
  raw=module.replay(str(rec),100);rows=raw['frames'];both=[];completed=[]
  for row in rows:
   o=row['nearest_pair'];gt=(row['gt_left']+row['gt_right'])/2
   if o['left_m'] is not None and o['right_m'] is not None:
    error=(o['left_m']+o['right_m'])/2-gt
    if math.isfinite(error):both.append(error)
   pair=o['pair_lane_model']
   if pair is not None:
    error=(pair[0]+pair[1])/2-gt
    if math.isfinite(error):completed.append(error)
  def stats(errors):return {'frames':len(errors),'median_center_error_m':float(np.median(errors)) if errors else None,'p95_abs_center_error_m':float(np.percentile(np.abs(errors),95)) if errors else None}
  entry={'arm':arm,'track':source['track_id'],'checkpoint_sha256':expected,'real_camera_frames':len(rows),
         'raw_two_line':stats(both),'after_map_width_completion':stats(completed)}
  summary.append(entry);(out/f'{arm}_{source["track_id"]}.json').write_text(json.dumps(raw,indent=2)+'\n')
  print(entry,flush=True)
(out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
