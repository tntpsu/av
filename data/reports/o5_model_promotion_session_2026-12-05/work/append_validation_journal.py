"""Append current evidence without rewriting earlier failed or active attempts."""
from pathlib import Path
import hashlib,json
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent
report=R/'data/reports/o5_perception_model_promotion_2026-12-05.json';r=json.loads(report.read_text());assert r['promoted']
p=R/'data/reports/experiment_journal.json';entries=json.loads(p.read_text());original=entries.copy();rows=[]
def add(key,status,target,detail,before=None,after=None,level='VALIDATION'):
 assert not any(x.get('session_key')==key for x in entries)
 rows.append({'session_key':key,'target_metric':'all finite scored layers>=95; exact model/config/source/regime proof; zero collision/e-stop/lint FAIL','target_track':target,'approach':'Frozen round8 model, preregistered registry, unchanged strict gates; original attempts retained','hypothesis':'The improved visible-paint model preserves functional quality across both display cadences','outcome':'CONFIRMED' if status in ['CONFIRMED','PROMOTED'] else 'NOT_MET','outcome_status':status,'metric_before':before,'metric_after':after,'root_cause_of_failure':None if status in ['CONFIRMED','PROMOTED'] else 'External display wake invalidated intended regime','root_cause_detail':detail,'evidence':'data/reports/o5_perception_model_promotion_2026-12-05.json','date':'2026-12-05','fix_level':level,'iterations_spent':1,'files_changed':[]})
add('codex-o5-frozen-asleep-pairs-20261205','CONFIRMED','L2/L3b/C1/hairpin/hill, matched asleep','10/10 drives PASS;5B cells qualified. Preflight asleep/free-running; original throttle/map warnings retained. Canonical harness selfcheck v1 wrong expectation correctly rejected old C4 without model proof; v2 positive/negative checks PASS.',min(x['layers']['Perception'] for x in r['phase_results']['asleep-pairs']['results'] if x['arm']=='A'),min(x['layers']['Perception'] for x in r['phase_results']['asleep-pairs']['results'] if x['arm']=='B'))
add('codex-o5-frozen-broader-initial-20261205','PARTIAL','broader initial asleep','First7 fresh cells qualified;8th H7 all driving gates PASS but screen woke19:49:42 during19:48:43 capture when Jump Desktop connected. Cadence mixed; invalid for either regime. Original NOT_MET preserved. No auto retry/rebucketing; prospective continuation declared after diagnosis.')
for mode in ['awake','asleep']:
 phase=r['phase_results']['continuation-'+mode]
 assert phase['verdict']['status']=='PASS'
 add('codex-o5-frozen-continuation-'+mode+'-20261205','CONFIRMED','all39 registered '+mode+' cases',f"{phase['verdict']['completed_new']} new cells PASS; exact qualified credits complete39/39 in this mode. Frozen model/config/source/overlays/starts, full camera; warnings retained; no failed attempt relabeled.",None,min(x['layers']['Perception'] for x in phase['results']))
add('codex-o5-refined-model-promotion-20261205','PROMOTED','39 cases x both regimes; default-loaded L2 both modes','78 unique matrix cells PASS; two no-override default probes PASS. Four real CLI old/new format checks and visual review PASS; full suite/timing PASS. Exact0f248... model activated, April5ff... backup retained, master config/scorer/controller unchanged.80 qualified captures published byte-for-byte. Registered O5 criteria met; O4 next; map/GT/rear-traffic limitations remain.',None,r['matrix']['minimum_perception'],'MODEL')
entries.extend(rows);assert entries[:len(original)]==original
backup=W/'experiment-journal-before.json';assert not backup.exists();backup.write_bytes(p.read_bytes());p.write_text(json.dumps(entries,indent=2)+'\n')
print(json.dumps({'appended':len(rows),'total':len(entries),'prior_entries_unchanged':True},indent=2))
