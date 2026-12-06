"""Independent identity/matrix audit after Unity validation has finished."""
from pathlib import Path
import hashlib,json,math,sys
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent
import h5py
s=json.loads((W/'state.json').read_text());reg=json.loads((W/'registry.json').read_text())
assert all(json.loads((W/name/'verdict.json').read_text())['status']=='PASS' for name in ['continuation-awake','continuation-asleep'])
manifest=json.loads((W/'broader/manifest.json').read_text());rows=[]
for group in ['implementation_sha256','overlay_sha256','track_sha256']:
 for rel,h in manifest[group].items():assert hashlib.sha256((R/rel).read_bytes()).hexdigest()==h,rel
assert hashlib.sha256((R/'config/av_stack_config.yaml').read_bytes()).hexdigest()==s['config_sha256']
assert hashlib.sha256((R/'data/segmentation_dataset/checkpoints/segnet_best.pt').read_bytes()).hexdigest()==s['baseline_sha256']
for c in manifest['credits']:rows.append((c['track'],c['regime'],c['row']))
excluded=[]
for name in ['broader','continuation-awake','continuation-asleep']:
 for row in json.loads((W/name/'results.json').read_text()):
  if row['quality_pass']:rows.append((row['track'],row['regime'],row))
  else:excluded.append({'phase':name,'row':row})
assert len(excluded)==1 and excluded[0]['row']['track']=='highway_h7_straight_catchup'

expected={(tid,mode) for tid,_,_ in reg for mode in ['asleep','awake']}
assert len(rows)==78 and {(tid,mode) for tid,mode,_ in rows}==expected
matrix=[]
for tid,mode,row in rows:
 assert row['valid'] and row.get('pass',row.get('quality_pass'))
 assert all(math.isfinite(v) and v>=95 for v in row['layers'].values())
 assert row['collisions']==row['emergency_stops']==row['lint']['FAIL']==0
 p=row['perception'];assert p['lane_pair_delivery_rate']>=99 and p['lane_accuracy']['status']=='measured' and p['lane_accuracy']['coverage_pct']>=95
 c=row['cadence'];assert (c['pattern']=='asleep' and c['render_state']=='free-running') if mode=='asleep' else (c['pattern'] in ['awake-mixed','awake-regular'] and c['render_state']=='vsync-locked')
 with h5py.File(row['recording'],'r') as f:
  m=json.loads(f.attrs['metadata']);cfg=json.loads(f['meta/runtime_config_json'][0]);n=len(f['vehicle/unity_time'])
  assert m['segmentation_checkpoint_loaded'] is True and m['segmentation_checkpoint_sha256']==s['candidate_sha256']
  assert m['segmentation_checkpoint_architecture']=='segnet_rgb_refine_v1'
  assert m['recording_provenance']['track_id']==tid and m['recording_provenance']['camera_stride']==1
  assert cfg['perception']['lane_assignment']=='nearest_pair' and cfg['perception']['single_line_completion']=='lane_model_width'
  assert n>=500
  clock=f['vehicle/unity_time'];duration=float(clock[-1]-clock[0]);target=next(item[2] for item in reg if item[0]==tid)
  if duration<.95*target:
   end=row.get('track_end',{});assert '/corridors/' in next(item[1] for item in reg if item[0]==tid)
   assert end.get('run_end_reason')=='track_end_open_path' and end.get('station_max_m',0)>=.9*end.get('path_length_plan_m',float('inf'))
  flags=f['camera/image_is_placeholder'][:];camera_frames=len(f['camera/images']);assert len(flags)==camera_frames and camera_frames>=500 and not flags.any()

 matrix.append({'track':tid,'regime':mode,'recording':row['recording'],'frames':n,'camera_frames':camera_frames,'duration_s':duration,'layers':row['layers'],'warnings':row['lint']['warn_ids']})
assert hashlib.sha256(Path(s['candidate']).read_bytes()).hexdigest()==s['candidate_sha256']
result={'status':'PASS','candidate_sha256':s['candidate_sha256'],'cells':78,'awake':39,'asleep':39,
 'minimum_perception':min(x['layers']['Perception'] for x in matrix),'minimum_layer':min(min(x['layers'].values()) for x in matrix),
 'warning_cells':[x for x in matrix if x['warnings']],'excluded_attempts':excluded,'matrix':matrix}
# Non-applicable diagnostic metrics in an excluded following run are NaN in the raw summary.
# Keep the original untouched; write explicit nulls in this strict JSON audit only.
def clean(value):
 if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
 if isinstance(value,list):return [clean(v) for v in value]
 if isinstance(value,float) and not math.isfinite(value):return None
 return value
result=clean(result)
p=W/'matrix-audit.json';assert not p.exists();p.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['matrix','warning_cells','excluded_attempts']},indent=2))
