"""Reconcile canonical docs only after promotion; historical outcomes stay dated."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,re,shutil
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent
report_path=R/'data/reports/o5_perception_model_promotion_2026-12-05.json';report=json.loads(report_path.read_text());assert report['promoted']
stamp=datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M');m=report['matrix'];receipt=report['activation'];summary=receipt['suite']['summary'];sha=report['candidate_sha256']
assert hashlib.sha256((R/'data/segmentation_dataset/checkpoints/segnet_best.pt').read_bytes()).hexdigest()==sha
entry=f'**Last updated:** {stamp} — refined model promoted; O5 registered both-regime criteria met. Previous: 2026-12-05 20:00 — candidate validation running.'
def header(source):
 match=re.search(r'^\*\*Last updated:\*\* (.*)$',source,flags=re.M)
 assert match
 previous=match.group(1).split(' Previous:')[0].rstrip('.')
 replacement=f'**Last updated:** {stamp} — refined model promoted; O5 registered both-regime criteria met. Previous: {previous}.'
 return source[:match.start()]+replacement+source[match.end():]
text=f'''**Current O5 result — {stamp}: PROMOTED; registered criteria MET.** Frozen round8 model is now the default `data/segmentation_dataset/checkpoints/segnet_best.pt`, SHA256 `{sha}`, format `segnet_rgb_refine_v1`. All39 registered cases PASS in each screen state (78 unique cells), including every L/ACC/grade/rejection case, six base roads and five full I79 sections. Minimum Perception {m['minimum_perception']:.4f}; minimum scored layer {m['minimum_layer']:.4f}. All lane delivery>=99%, accuracy measured/coverage>=95%, zero collision/e-stop/lint FAIL. All warnings retained. Five paired April/candidate comparisons per regime (20 drives) PASS; two additional default-loaded probes PASS with no checkpoint override. Model/config/controller/scorer stayed frozen during qualification. Original H7 asleep recording remains INVALID after the19:49:42 remote-display wake; no rebucketing. Corrected harness fixture expectation is documented separately. No bars relaxed and no old miss rewritten.

**Activation and rollback:** Canonical runtime loader supports both versioned refined and raw-state April checkpoints; two preview tools now use it too, with four real CLI/image checks. Full suite: {summary['suite_summary']}; isolated timing: {summary['timing_summary']}. April rollback: `--segmentation-checkpoint data/segmentation_dataset/checkpoints/segnet_legacy_5ff60c6f.pt` (SHA5ff60...). Master config unchanged (`ef016c...`). All80 qualified matrix/default-probe captures copied byte-for-byte to the production pool; original failures stay outside it. Report: `data/reports/o5_perception_model_promotion_2026-12-05.json`; original training: `data/reports/o5_perception_precision_2026-12-05.json`.

**Next outcome:** O4 exits and on-ramp merges at current speeds. Start with lane count varying along a road and a merge scenario, then mandatory lane selection before an exit gore. O5 evidence is the current Unity road/scenery set, not a reliability-rate estimate or sensor-only driving. Map/GT-supported completion/control and rear-traffic Unity GT remain; rear camera/radar sensing is not implemented. Final test is consumed: reserve a new cohort before future weight tuning. No commit/push requested.'''
changes={}
for name in ['current_state.md','tasks.md','roadmap.md']:
 p=R/'docs/agent'/name;s=p.read_text();s=header(s)
 start=s.index('**Current O5 validation');end=s.index('\n\n',start)
 s=s[:start]+text+s[end:]
 if name!='roadmap.md':
  s=s.replace('**O5 precision continuation — 2026-12-05 18:14:', '**Historical O5 precision continuation — 2026-12-05 18:14:')
  s=re.sub(r'^\*\*Next O5:\*\* Complete the candidate39-case matrix.*$', '**Current next step:** O4 exits/merges; see the promoted result above. The earlier snapshot below is retained as historical evidence.',s,count=1,flags=re.M)
 else:
  s=re.sub(r'^\| \*\*O5\*\* \|.*$', f'| **O5** | **Perception that holds on real roads** | Perception ≥ 95 on every track and scenario with no report-only exemption — the 3-lane L set, rolling terrain, arcs | **REGISTERED DONE-CRITERIA MET {stamp}.** Refined model0f248... promoted;39/39 awake +39/39 asleep, all scored layers>=95, no collision/e-stop/lint FAIL; original warnings/invalids retained. Offline paint IoU92.02%, worst-source left recall83.06%. Map/GT-assisted simulation, same scenery. `data/reports/o5_perception_model_promotion_2026-12-05.json`. |',s,count=1,flags=re.M)
  s=s.replace('| **O4** | **Routing: take an exit, merge** | The car reaches the exit lane before the gore in N / N runs in traffic, both regimes; an on-ramp merge passes the lane-change gate | Not started', '| **O4** | **Routing: take an exit, merge** | The car reaches the exit lane before the gore in N / N runs in traffic, both regimes; an on-ramp merge passes the lane-change gate | **NEXT ACTIVE OUTCOME; implementation not started**')
  s+=f'\n- {stamp} — O5 registered39×2 criteria met; refined0f248... promoted after offline, paired both-regime, full matrix, compatibility/suite and default-load checks. Original H7 external-wake invalid attempt and all warnings retained. O4 is next; no speed/scenery/sensor-only expansion.\n'
 changes[p]=s
p=R/'docs/agent/architecture.md';s=p.read_text();s=header(s);point=s.index('### 3. Perception');end=s.index('\n',point)
s=s[:end+1]+f'**Active model — {stamp}:** RGB-detail-refined `segnet_rgb_refine_v1`, SHA256`{sha}`, through the default checkpoint alias. Joint base/detail training restores thin visible paint at full input resolution; decoder remains nearest_pair/lane_model_width. Offline paint IoU92.02%, left-edge recall92.03%, worst-drive IoU90.47%/left recall83.06%. Both-regime39-case matrix and default-loaded probes pass; quality/warning details, format compatibility, source pins and rollback are in `data/reports/o5_perception_model_promotion_2026-12-05.json`. April remains available with `--segmentation-checkpoint data/segmentation_dataset/checkpoints/segnet_legacy_5ff60c6f.pt`. Historical diagnoses below describe the earlier active model. Map/GT/rear-traffic assistance and teacher occlusion limitations remain.\n\n'+s[end+1:]
s=s.replace('**Precision continuation (2026-12-05 18:14):**','**Historical precision continuation (2026-12-05 18:14):**').replace('All weights remain isolated. `data/reports/o5_perception_precision_2026-12-05.json`.','All weights were isolated at that point. `data/reports/o5_perception_precision_2026-12-05.json`.')
s=re.sub(r'^- \*\*Perception \(status 2026-12-05 18:14\):\*\*.*$',f'- **Perception (status {stamp}):** refined0f248... active after39/39 cases in each regime; O5 registered criteria met. April rollback retained. See §3 and `data/reports/o5_perception_model_promotion_2026-12-05.json`.',s,count=1,flags=re.M);changes[p]=s
p=R/'docs/agent/README.md';s=p.read_text();s=header(s);s=s.replace('**Current outcome:** O5 — Perception that holds on real roads (active; O2 traffic outcome confirmed met).','**Current outcome:** O4 — exits and on-ramp merges (next); O5 registered both-regime perception criteria met, refined model promoted.').replace('The active work is O5 perception; corridor traffic (O2) is confirmed met.','The next outcome is O4 exits/merges; O5 registered perception criteria and O2 traffic criteria are met.');changes[p]=s
p=R/'training/TRAINING_GUIDE.md';s=p.read_text();start=s.index('**Latest (2026-12-05 18:14):');end=s.index('\n\n',start);s=s[:start]+f'**Latest ({stamp}): PROMOTED.** Round8 refined model0f248... is active after offline gates, five paired comparisons per screen state,39 registered cases per state and default-loaded probes. April backup is `data/segmentation_dataset/checkpoints/segnet_legacy_5ff60c6f.pt`; both preview tools load either checkpoint format through the canonical loader. Paint IoU92.02%, left recall92.03%, worst-source left recall83.06%. Same decoder/config and frozen final test; reserve fresh final drives before any further tuning. Report: `data/reports/o5_perception_model_promotion_2026-12-05.json`.\n\n**Historical results below:**'+s[end:];s=s.replace('The earlier O5 decoder/scorer fixes did not retrain the model. The active', 'Before the later round8 promotion, the O5 decoder/scorer fixes did not retrain the model. At that earlier point the active');changes[p]=s
p=R/'docs/SCRIPT_RUNBOOK.md';s=p.read_text();s=s.replace('- **Perception default:** Segmentation by default; override with `--use-cv`.','- **Perception default:** Refined segmentation0f248...; `--segmentation-checkpoint data/segmentation_dataset/checkpoints/segnet_legacy_5ff60c6f.pt` selects April rollback; `--use-cv` selects CV.',1);changes[p]=s
p=R/'CLAUDE.md';s=p.read_text();start=s.index('- The CNN runs every frame');end=s.index('\n\n---',start);s=s[:start]+'''- **CNN:** every frame; `segnet_best.pt` = `segnet_rgb_refine_v1` (SHA `0f248764`).
  Rollback: `--segmentation-checkpoint data/segmentation_dataset/checkpoints/segnet_legacy_5ff60c6f.pt`; CV: `--use-cv`.
- **Ego lane:** `nearest_pair` / `lane_model_width`; rollback overlays `config/exp_ab_perception_*`.
  Read architecture §3, tasks and lint `perception_lines_vs_gt_lane` before a new road/retrain.'''+s[end:]
marker='### Comparison boundaries';point=s.index(marker);lines=s.splitlines();idx=next(i for i,x in enumerate(lines) if x.startswith(marker));last=idx
for i in range(idx+1,len(lines)):
 if lines[i].startswith('|'):last=i
 elif last>idx and not lines[i].strip():break
lines.insert(last+1,'| 2026-12-05 model | refined `0f248764`; April `5ff60c6f` rollback | camera/model-dependent results; scorer unchanged |');s='\n'.join(lines)+'\n';assert len(s.encode())<=45000,len(s.encode());changes[p]=s
backup=W/'before-promotion-memory';assert not backup.exists()
for p,s in changes.items():
 old=backup/p.relative_to(R);old.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,old);p.write_text(s)
print(json.dumps({'updated':[str(p) for p in changes],'CLAUDE_bytes':len(changes[R/'CLAUDE.md'].encode())},indent=2))
