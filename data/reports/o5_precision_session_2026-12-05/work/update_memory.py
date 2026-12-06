"""Reconcile final evidence without editing earlier experiment entries."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,re,shutil
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent
report_path=R/'data/reports/o5_perception_precision_2026-12-05.json'
report=json.loads(report_path.read_text());latest=report['rounds'][-1]
latest_config=json.loads((Path(latest['result']).parent/'config.json').read_text());frame_counts=latest_config['dataset_readiness']
stamp=datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M')
ref='data/reports/o5_perception_precision_2026-12-05.json'
v=latest['validation'];t=latest['test'];b=latest['baseline_test']
fmt=lambda x:f'{x*100:.2f}%'
ready=latest['status']=='OFFLINE_READY'
status='OFFLINE READY; not promoted' if ready else 'NOT READY; not promoted'
test_line=(f"Fresh final test: April→candidate paint IoU {fmt(b['foreground_iou'])}→{fmt(t['foreground_iou'])}, left-edge recall {fmt(b['left_edge_recall'])}→{fmt(t['left_edge_recall'])}; worst drive IoU {fmt(t['worst_drive_iou'])}, worst left recall {fmt(t['worst_drive_left_edge_recall'])}." if t else 'Final test deferred because validation did not pass; that cohort remains unused.')
pair_line='No candidate live comparison completed.'
if report['awake_pairs']:
 p=report['awake_pairs'][-1];pair_line=f"Awake A/B comparison {p['verdict']['status']}: {p['verdict']['completed']}/{p['verdict']['planned']} attempted drives; warnings retained."
 if p['verdict']['status']!='PASS':pair_line+=f" First miss preserved: {p['verdict'].get('failure')}."
suite=report['suite_checks'][-1]['summary'] if report['suite_checks'] else 'See raw focused checks.'
block=f'''**O5 precision continuation — {stamp}: {status}.** Round {latest['round']} validation minimum {fmt(v['selection_score'])}. {test_line} {pair_line} The final cohort is now consumed; selected weights stay frozen for functional validation. Reserve another fresh final cohort before any future weight tuning. Active April checkpoint and production config unchanged; no promotion and no sensor-only claim.

**What changed:** validation audit found most extra foreground near paint edges; replaced heavy foreground class weighting with uniform CE + foreground overlap. A frozen RGB refinement branch did not materially improve the worst road. Added dedicated left/middle/right three-lane training drives and lane-count-balanced sampling. New optional per-boundary soft recall gives thin visible boundaries attention. Paired flip augmentation failed validation (round 5: 77.86% minimum); controlled round 6 removes only flips. Round 6 still missed thin outer edges on final test (75.70% worst recall); validation close-up shows one-input-pixel distant dashes absent after coarse pooling. Round 7 jointly trains the existing full-resolution RGB detail branch and base. Geometry teacher, ignore labels, argmax and all 80% candidate bars stay unchanged. Round 7 also missed (worst final left recall 57.95% on mixed_radius). The manifest proved no mixed/hairpin/hill training or validation samples. Round 8 adds separate new train/validation drives for these known families and a fresh final cohort. Current dataset: {frame_counts['train_frames']} train / {frame_counts['val_frames']} validation / {frame_counts['test_frames']} fresh test frames; consumed earlier test drives excluded.

**Misses preserved:** round 2 validation 73.08%, round 3 73.19%; both deferred final test. Round 4 validation 80.08% passed, but fresh test worst left recall 66.68% and hairpin IoU 79.85% missed. Round 5 validation 77.86% missed and deferred test. Round 6 validation 85.25% passed but worst final left recall 75.70% missed. Round 7 validation 85.31% passed but final mixed-radius recall57.95% / overlap79.48% missed. These are separate prospective rounds, not retries relabeled PASS. Fresh drives are on known road families/different starts, not new scenery; nearby-traffic exclusions do not establish occlusion coverage.

**Next O5:** {report['next']} Production coverage remains 39/39 awake, 14/39 asleep; 25 asleep cells await a user-authorized idle-display session. User is using the Mac: awake tests only. Ground-truth/map assistance and rear-traffic GT remain explicit. O5 ACTIVE, O4 exits/merges next, no speed expansion. Full checks: {suite.strip().replace(chr(10),'; ')}. Evidence: `{ref}`; raw plans, code hashes, collections, overlays, histories and original attempts in `data/reports/o5_precision_session_2026-12-05/`.

'''
paths=['docs/agent/current_state.md','docs/agent/tasks.md','docs/agent/roadmap.md','docs/agent/README.md','docs/agent/architecture.md','training/TRAINING_GUIDE.md','docs/SCRIPT_RUNBOOK.md','data/reports/experiment_journal.json']
backup=W/'before-final-memory';backup.mkdir(exist_ok=False)
before={}
for name in paths:
 p=R/name;before[name]=hashlib.sha256(p.read_bytes()).hexdigest();q=backup/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
new={}
for name in paths[:2]:
 old=(R/name).read_text();head,rest=old.split('\n',1)
 new[name]=head+f'\n\n**Last updated:** {stamp} — candidate precision rounds preserved; April active.\n\n'+block+'## Earlier snapshots (retained)\n'+rest
name='docs/agent/roadmap.md';old=(R/name).read_text()
old=re.sub(r'^\*\*Last updated:\*\*.*$',f'**Last updated:** {stamp} — perception precision rounds; active model unchanged.',old,count=1,flags=re.M)
lines=old.splitlines()
for i,line in enumerate(lines):
 if line.startswith('| **O5** |'):
  parts=line.split('|');parts[-2]=f' **ACTIVE.** 39/39 production awake cases pass on April, asleep 14/39 with 25 pending. Candidate round {latest["round"]}: {status}; validation min {fmt(v["selection_score"])}. {test_line} {pair_line} Both regimes/broader candidate coverage still required. `{ref}`. ';lines[i]='|'.join(parts)
old='\n'.join(lines)+'\n';old+=f'\n- {stamp} — O5 precision round {latest["round"]}: {status}. {test_line} {pair_line} Prior misses retained; no bars moved, no promotion.\n';new[name]=old
name='docs/agent/README.md';old=(R/name).read_text();match=re.search(r'suite_summary=(\d+) passed',suite)
if match:old=re.sub(r'latest full non-timing suite: [\d,]+ passed',f'latest full non-timing suite: {int(match.group(1)):,} passed',old)
new[name]=old
name='docs/agent/architecture.md';old=(R/name).read_text();anchor='**Candidate contract:**';assert anchor in old
old=old.replace(anchor,f'**Precision continuation ({stamp}):** {status}. {test_line} {pair_line} Trainer adds optional uniform CE/soft-IoU, boundary soft recall, seeded lane-count balancing, train-only paired flips and continuation after first validation eligibility. New work explicitly requires validation before final test. Frozen RGB refiner was a negative candidate; canonical loader supports its versioned format while legacy raw-state loading remains unchanged. Round 7 adds joint base/detail training to the existing refined checkpoint format; legacy raw-state and frozen-base options remain unchanged. All weights remain isolated. `{ref}`.\n\n'+anchor,1)
old=re.sub(r'^- \*\*Perception \(status corrected 2026-12-05\):\*\*.*$',f'- **Perception (status {stamp}):** April checkpoint active; separate geometry-label candidates were actually retrained. Latest round {latest["round"]}: {status}. O5 remains active; see the current Perception section, training guide and `{ref}`.',old,flags=re.M);new[name]=old
name='training/TRAINING_GUIDE.md';old=(R/name).read_text();anchor='## O5 status — 2026-12-05';assert anchor in old
api='''Optional precision objectives: `uniform_ce_iou` combines uniform CE and masked foreground soft-IoU. Supply one loss-mode entry for every learning rate; two rates need, for example, `--loss-modes uniform_ce_iou uniform_ce_iou`. `uniform_ce_iou_boundary` also adds 0.1 times mean per-visible-boundary soft recall loss (at least three positive pixels); boundary IDs supervise training only. `--balance-lane-count` balances proven lane-count groups with seeded replacement sampling. `--horizontal-flip-probability` defaults to zero; when enabled, train RGB/masks/IDs flip together after resize, IDs reverse via lane_count+2-id, and 0/255 remain unchanged. Validation/test never flip. Round 5 showed that augmentation can hurt; do not enable it simply because it is available.

Use `--baseline-checkpoint` to compare protected active weights while initializing from a separate candidate. Always use `--require-validation-before-test` for new experiments. `--continue-after-target` completes the bounded validation search instead of consuming final test at the first barely eligible epoch. Every trial resets initialization, sampling and augmentation seeds. Legacy defaults remain available for reproducibility.

'''
old=old.replace(anchor,api+anchor+'\n\n'+f'**Latest ({stamp}): {status}.** {test_line} {pair_line} See `{ref}`. Active model/config unchanged. Prior round-1 result below is historical; all later misses remain preserved.\n',1);new[name]=old
name='docs/SCRIPT_RUNBOOK.md';new[name]=(R/name).read_text()+f'\n\n**Boundary training / controlled augmentation ({stamp}):** `train_geometry_candidate.py --loss-modes uniform_ce_iou_boundary uniform_ce_iou_boundary --balance-lane-count --horizontal-flip-probability 0 --continue-after-target --require-validation-before-test` uses the masked overlap objective plus 0.1 mean per-visible-boundary recall loss. IDs never enter the model. Optional flips are train-only and reverse geometry identities after resize; round 5 missed validation with flips, so round 6 removes only that transform. Same initialization, folds and gates. Plans: `docs/plans/o5-perception-boundary-round5-2026-12-05.md`, `docs/plans/o5-perception-no-flip-round6-2026-12-05.md`, `docs/plans/o5-perception-joint-detail-round7-2026-12-05.md`, `docs/plans/o5-perception-diversity-round8-2026-12-05.md`. Joint detail training uses `--model-architecture rgb_refine_joint_v1`; defaults retain the original architecture and frozen refiner option.\n'
name=paths[-1];journal=json.loads((R/name).read_text());assert isinstance(journal,list)
for row in report['rounds']:
 key=f'codex-o5-precision-round{row["round"]}-20261205';assert not any(x.get('session_key')==key for x in journal)
 raw=json.loads(Path(row['result']).read_text());minimum=row['validation']['selection_score']
 journal.append({'session_key':key,'target_metric':'minimum of paint IoU / left-edge recall, overall and worst drive','target_track':'whole-drive geometry teacher v1 folds',
  'approach':f'Prospective bounded round {row["round"]}; source-pinned training, no threshold changes, protected April active weights',
  'hypothesis':{2:'Uniform background weighting and overlap loss reduce over-wide paint',3:'Frozen input-resolution RGB head sharpens boundaries',4:'Dedicated three-lane data and balanced exposure recover thin boundaries',5:'Boundary recall plus paired flips generalizes thin paint',6:'Remove only flips from round 5 recipe to isolate augmentation harm',7:'Jointly train the input-resolution RGB detail and coarse base to recover visible one-pixel paint',8:'Add missing mixed-radius/hairpin/hill training and validation drives; keep implementation and gates fixed'}.get(row['round'],'See prospective plan'),
  'outcome':'IMPROVEMENT' if row['status']=='OFFLINE_READY' else 'TARGET_MISSED','outcome_status':'ACTIVE' if row['status']=='OFFLINE_READY' else 'FAILURE',
  'metric_before':raw['baseline_validation']['selection_score'],'metric_after':minimum,
  'root_cause_of_failure':None if row['status']=='OFFLINE_READY' else ('offline_test_target_missed' if row['test'] else 'offline_validation_target_missed'),
  'root_cause_detail':f"{row['status']}; val min {minimum}; test {row['test_evaluation']}; {row['trials']} trials/{row['epochs']} epochs, {row['elapsed_s']:.2f}s, stop={row['stop_reason']}. Selected SHA {row['selected_checkpoint_sha256']}. Original result preserved. No promotion; active/config unchanged.",
  'evidence':ref,'date':'2026-12-05','fix_level':'CODE_PATCH','iterations_spent':1,'files_changed':[]})
if report['awake_pairs']:
 pair=report['awake_pairs'][-1];verdict=pair['verdict'];key='codex-o5-precision-awake-pairs-round8-20261205'
 assert not any(x.get('session_key')==key for x in journal)
 minima={arm:min((row['layers']['Perception'] for row in pair['rows'] if row['arm']==arm),default=None) for arm in ['A','B']}
 journal.append({'session_key':key,'target_metric':'all layers>=95, delivery>=99%, measured accuracy coverage>=95%, no safety/contract FAIL','target_track':'L2/L3b/C1/hairpin/hill, paired awake only',
  'approach':'Frozen selected candidate and April baseline, source/config/track/checkpoint fingerprints, scratch recordings, first attempts preserved',
  'hypothesis':'Improved paint recognition retains lane geometry and functional quality on the unchanged production decoder',
  'outcome':'CONFIRMED' if verdict['status']=='PASS' else 'TARGET_MISSED','outcome_status':'ACTIVE' if verdict['status']=='PASS' else 'FAILURE',
  'metric_before':minima['A'],'metric_after':minima['B'],'root_cause_of_failure':None if verdict['status']=='PASS' else 'functional_comparison_missed',
  'root_cause_detail':f"{verdict['status']}, {verdict['completed']}/{verdict['planned']} drives; {verdict.get('failure')}. Awake only; broader candidate and both-regime evidence still required. April active/config unchanged. Original warnings preserved.",
  'evidence':ref,'date':'2026-12-05','fix_level':'VALIDATION','iterations_spent':1,'files_changed':[]})
new[name]=json.dumps(journal,indent=2)+'\n'
for name in paths:
 p=R/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==before[name],name
for name,text in new.items():(R/name).write_text(text)
(W/'memory-update-hashes.json').write_text(json.dumps([{ 'path':n,'before':before[n],'after':hashlib.sha256((R/n).read_bytes()).hexdigest()} for n in paths],indent=2)+'\n')
print(json.dumps({'updated':list(new),'journal_entries':len(journal),'status':status,'stamp':stamp},indent=2))
