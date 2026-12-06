"""Resolve the preregistered folds without looking at model metrics."""
import hashlib,json
from pathlib import Path
W=Path(__file__).resolve().parent
output=W/'o5-geometry-drive-folds.json'
if output.exists():raise SystemExit('Fold manifest already exists; preserve it')
rows=json.loads((W/'o5-label-pilot-input.json').read_text())['recordings']
assignments={
 's_loop':'train','sweeping_highway':'train','highway_3lane_l2_pass_slow_lead':'train','i79_nb_km37_c1_pass_and_return':'train',
 'i79_nb_km53_climb':'train','i79_nb_km37_rolling':'train','i79_nb_km37_rolling_noleadin':'train',
 'highway_65':'val','i79_nb_km3_steep_curve':'val','mixed_radius':'test','i79_nb_km180_descent':'test'}
seen=set()
for phase in ['1','3']:
 p=W/f'o5-broader-20261205-phase{phase}-awake-continuation'
 verdict=json.loads((p/'verdict.json').read_text())
 if verdict['verdict']!='PASS':raise SystemExit(f'Phase {phase} has not passed; no silent replacement sources')
 for r in json.loads((p/'results.json').read_text()):
  if r['track'] not in assignments:continue
  assert r['valid'] and r['quality_pass']
  assert r['track'] not in seen
  rows.append({'recording':r['recording'],'split':assignments[r['track']],'start_s':5})
  seen.add(r['track'])
assert seen==set(assignments),'A preregistered source is missing'
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
for row in rows:row['source_sha256']=digest(row['recording'])
assert len({r['source_sha256'] for r in rows})==len(rows)
result={'preregistration':'/Users/philtullai/av/docs/plans/o5-geometry-candidate-2026-12-05.md','recordings':rows}
output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'recordings':len(rows),'by_split':{s:sum(r['split']==s for r in rows) for s in ['train','val','test']}},indent=2))
