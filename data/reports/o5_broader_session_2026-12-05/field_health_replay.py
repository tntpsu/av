"""Replay only the changed constant-field classification, without rescoring."""
import hashlib,json,sys
from collections import Counter
from pathlib import Path
W=Path(__file__).resolve().parent;S=W/'av-video-work';R=Path('/Users/philtullai/av')
sys.path.insert(0,str(S))
import h5py,numpy as np
from tools.debug_visualizer.backend import invariant_lint as il
rows=[];unreadable=[];count=0
for p in sorted((R/'data/recordings').glob('*.h5')):
 try:
  with h5py.File(p,'r') as f:
   old=[k for k in il.MUST_VARY if k in f and (lambda a:a is not None and len(a)>=il.MIN_FRAMES and np.nanstd(a)==0)(il._arr(f,k))]
   proof=il._unexcited_straight_lateral_fields(f) if old else {}
   unexcited=[k for k in old if k in proof.get('fields',[])]
   if unexcited:
    tid=(json.loads(f.attrs.get('metadata','{}')).get('recording_provenance') or {}).get('track_id')
    frozen=[k for k in old if k not in unexcited]
    rows.append({'recording':str(p),'track_id':tid,'before':'FAIL','after':'FAIL' if frozen else 'WARN','unexcited_fields':unexcited,'still_frozen':frozen,'proof':proof})
   count+=1
 except Exception as e:unreadable.append({'recording':str(p),'error':str(e)})
report={'schema':'field_health_excitation_replay_v1','source_sha256':hashlib.sha256((S/'tools/debug_visualizer/backend/invariant_lint.py').read_bytes()).hexdigest(),
        'readable':count,'unreadable':unreadable,'changed':rows,'changed_count':len(rows),'changed_by_track':dict(Counter(r['track_id'] for r in rows)),
        'score_changes':False,'note':'Only constant-field eligibility replayed. Original phase verdicts remain preserved. WARN means unobservable, not certified populated.'}
(W/'o5-field-health-replay.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ['readable','changed_count','changed_by_track','unreadable']},indent=2))
