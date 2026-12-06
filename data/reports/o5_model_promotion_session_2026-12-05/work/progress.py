"""Read completed JSON only; never inspect or score a live recording."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json
W=Path(__file__).resolve().parent;s=json.loads((W/'state.json').read_text())
credits=json.loads((W/'broader/manifest.json').read_text())['credits'];rows=[]
for source in ['broader','continuation-awake','continuation-asleep']:
 p=W/source/'results.json'
 if p.exists():
  for row in json.loads(p.read_text()):row['attempt_phase']=source;rows.append(row)
counts={mode:sum(c['regime']==mode for c in credits)+sum(r['regime']==mode and r['quality_pass'] for r in rows) for mode in ['awake','asleep']}
active=s.get('active_cell')
if active:active=dict(active,wall_elapsed_s=round((datetime.now(ZoneInfo('America/New_York'))-datetime.fromisoformat(active['started_at'])).total_seconds()))
def brief(r):return {k:r.get(k) for k in ['track','regime','quality_pass','failures']}|{'perception':r.get('layers',{}).get('Perception'),'minimum_layer':min(r.get('layers',{}).values(),default=None),'warnings':r.get('lint',{}).get('warn_ids')}
print(json.dumps({'phase':s['phase'],'passed':sum(counts.values()),'by_regime':counts,'latest':brief(rows[-1]) if rows else None,'active':active,'excluded_attempts':sum(not r['quality_pass'] for r in rows)},indent=2))
