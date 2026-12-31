from pathlib import Path
import sys,json
D=Path(__file__).resolve().parent;sys.path.insert(0,str((D/'repo').resolve()))
from native_body_lead_coverage import from_recording
B=Path(sys.argv[1]).resolve();q=json.loads((B/'independent-qualification/qualification.json').read_text())
assert q['status']=='PASS';cells=[]
for c in q['cells']:
    if not c['id'].endswith('_native_body_lead_control'):continue
    receipt=json.loads((B/c['id']/'receipt.json').read_text())
    report=json.loads((B/'independent-qualification'/c['id']/'report.json').read_text())
    errors=json.loads((B/'independent-qualification'/c['id']/'errors.json').read_text())
    cells.append(dict(id=c['id'],**from_recording(receipt['recordings'][0]['path'],report,errors,set(c['qualified_source_frames']))))
result=dict(status='PASS' if len(cells)==2 and all(c['pass_coverage'] for c in cells) else 'NOT_MET',cells=cells)
with (B/'body-lead-coverage.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps(result),flush=True)
raise SystemExit(0 if result['status']=='PASS' else 3)
