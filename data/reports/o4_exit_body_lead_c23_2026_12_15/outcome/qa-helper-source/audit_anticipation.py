"""Independent extra coverage after the complete unchanged model qualifier."""
from pathlib import Path
import json,sys,h5py
from anticipated_gap_coverage import coverage
B=Path(sys.argv[1]).resolve()
q=json.loads((B/'independent-qualification/qualification.json').read_text())
assert q['status']=='PASS'
result=[]
for c in q['cells']:
    if c['id'] not in ('awake_anticipatory_gap_control','asleep_anticipatory_gap_control'):continue
    receipt=json.loads((B/c['id']/'receipt.json').read_text())
    report=json.loads((B/'independent-qualification'/c['id']/'report.json').read_text())
    with h5py.File(receipt['recordings'][0]['path'],'r') as f:
        rows=[json.loads(x) for x in f['control/route_intent_json'][:]]
    v=coverage(report,set(c['qualified_source_frames']),rows)
    result.append(dict(id=c['id'],**v))
value=dict(status='PASS' if len(result)==2 and all(x['pass_coverage'] for x in result) else 'NOT_MET',cells=result)
with (B/'anticipation-coverage.json').open('x') as f:json.dump(value,f,indent=2);f.write('\n')
print(json.dumps(value),flush=True)
raise SystemExit(0 if value['status']=='PASS' else 3)
