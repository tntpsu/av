"""Advance only after the awake phase passes; keep the original interrupted attempt intact."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,re,shutil,socket,subprocess,sys
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent
verdict=json.loads((W/'continuation-awake/verdict.json').read_text());assert verdict['status']=='PASS'
with socket.socket() as sock:assert sock.connect_ex(('127.0.0.1',8000))!=0,'Bridge busy'
stamp=datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M')
for name in ['current_state.md','tasks.md','roadmap.md']:
 p=R/'docs/agent'/name;s=p.read_text();match=re.search(r'^\*\*Last updated:\*\* (.*)$',s,flags=re.M);previous=match.group(1).split(' Previous:')[0].rstrip('.')
 s=s[:match.start()]+f'**Last updated:** {stamp} — candidate awake39/39 PASS; asleep continuation starting. Previous: {previous}.'+s[match.end():]
 s=re.sub(r'^\*\*Current O5 validation.*$',f'**Current O5 validation — {stamp}:** Frozen candidate0f248... now has39/39 awake and12/39 asleep qualified cells (51/78). Five paired comparisons per regime PASS. Both screen states remain authorized. Prospectively starting27 missing asleep cells, including fresh H7; the original H7 mixed-timing recording remains INVALID after the19:49:42 Jump Desktop wake. Save system display events per asleep case and stop on any physical wake or ordinary gate miss. Model/source/config/scorer/starts/durations/strict acceptance bars unchanged. April remains default; no promotion before all78 plus compatibility/suite/default-load checks. No heavy offline work during Unity. Plans: `docs/plans/o5-frozen-model-both-regimes-2026-12-05.md` and `docs/plans/o5-frozen-model-continuation-2026-12-05.md`. Live progress: `{W}/state.json`.',s,count=1,flags=re.M)
 p.write_text(s)
shutil.copy2(W/'continuation-plan.md',R/'docs/plans/o5-frozen-model-continuation-2026-12-05.md')
s=json.loads((W/'state.json').read_text());s.update(phase='asleep continuation starting',awake_continuation_session_id=None,next=['Complete27 missing asleep cells with display-event proof','Independently audit78 unique qualified cells','Activate exact frozen model only after matrix PASS; check formats/suite/default loads']);(W/'state.json').write_text(json.dumps(s,indent=2)+'\n')
raise SystemExit(subprocess.run([str(R/'venv/bin/python'),str(W/'run_asleep_continuation.py'),'asleep'],cwd=R).returncode)
