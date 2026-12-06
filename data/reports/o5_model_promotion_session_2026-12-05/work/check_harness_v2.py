"""Check classification and exact-model rejection on already qualified recordings."""
from pathlib import Path
import json,sys
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent;sys.path[:0]=[str(R),str(W),str(W.parent)]
from assess_case import assess
out=W/'harness-checks-v2';out.mkdir(exist_ok=False)
state=json.loads((W/'state.json').read_text())
old=json.loads((R/'data/reports/o5_perception_precision_2026-12-05.json').read_text())
b=next(x for x in old['awake_pairs'][-1]['rows'] if x['arm']=='B' and x['case']=='L2')
records=json.loads((R/'data/reports/o5_broader_coverage_2026-12-05.json').read_text())['normalized_prior_cells']
c=next(x for x in records if x['track']=='i79_nb_km37_c4_abort_accelerating_follower' and x['regime']=='awake')
cases=[('candidate_positive',b['recording'],'highway_3lane_l2_pass_slow_lead',90,state['candidate_sha256'],'segnet_rgb_refine_v1',True),
       ('wrong_model_negative',b['recording'],'highway_3lane_l2_pass_slow_lead',90,state['baseline_sha256'],'simple_segnet_v1',False),
       ('c4_lane_change',c['recording'],'i79_nb_km37_c4_abort_accelerating_follower',120,state['baseline_sha256'],'simple_segnet_v1',False)]
rows=[]
for label,rec,tid,duration,sha,arch,expected in cases:
 cell=out/label;cell.mkdir();row=assess(Path(rec),cell,'awake',duration,tid,f'tracks/scenarios/{tid}.yml',sha,arch)
 rows.append({'label':label,'recording':rec,'expected_pass':expected,'actual_pass':row['quality_pass'],'failures':row['failures'],'scenario_exit':row['scenario_gate_exit'],'model_proof':row['model_proof']})
 assert row['quality_pass']==expected,(label,row['failures'])
 if label=='c4_lane_change':
  assert row['scenario_gate_exit'] in [0,1] and not row['valid']
  assert row['model_proof']['segmentation_checkpoint_loaded'] is None and row['model_proof']['segmentation_checkpoint_sha256'] is None
(out/'verdict.json').write_text(json.dumps({'status':'PASS','checks':rows},indent=2)+'\n')
print(json.dumps(rows,indent=2))
