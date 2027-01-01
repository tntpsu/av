"""Complete the already registered fast-actor coverage before enabled driving.

The frozen incremental checker tests actual fast actors on braking_follow;
the C22 supplemental positive families required that check too. Preserve that
original requirement explicitly in addition to C23's frozen independent result.
No source selection, future error, physical grade or numerical limit changes.
"""
from pathlib import Path
import json,sys

def sustained_fast(times):
    # Identical count/span bar to C22 check_supplemental_coverage.py.
    span=max(times)-min(times) if times else 0.
    return len(times)>=2 and span>=.5

def audit(base):
    import h5py
    q=json.loads((base/'independent-qualification/qualification.json').read_text())
    assert q['status']=='PASS';cells=[]
    for c in q['cells']:
        if not c['id'].endswith('_anticipatory_gap_control'):continue
        receipt=json.loads((base/c['id']/'receipt.json').read_text())
        report=json.loads((base/'independent-qualification'/c['id']/'report.json').read_text())
        frames=set(c['qualified_source_frames']);fast={}
        with h5py.File(receipt['recordings'][0]['path'],'r') as f:
            for p in report['forecasts']:
                if (p['frame'] in frames and p['scored_points']>0
                    and max(f['vehicle/traffic_actor_speed_mps'][p['frame']])>=13.5):
                    fast[p['frame']]=p['source_time_s']
        cells.append(dict(id=c['id'],actual_fast_actor_sources_exercised=sustained_fast(list(fast.values())),
            qualified_source_frames=sorted(fast),span_s=max(fast.values())-min(fast.values()) if fast else 0.))
    r=dict(status='PASS' if len(cells)==2 and all(c['actual_fast_actor_sources_exercised'] for c in cells) else 'NOT_MET',
        cells=cells,scope='Original C22 supplemental actual-fast check retained; no independent or original report overwritten')
    with (base/'retained-fast-coverage.json').open('x') as f:json.dump(r,f,indent=2);f.write('\n')
    print(json.dumps(r),flush=True)
    return 0 if r['status']=='PASS' else 3

if __name__=='__main__':raise SystemExit(audit(Path(sys.argv[1]).resolve()))
