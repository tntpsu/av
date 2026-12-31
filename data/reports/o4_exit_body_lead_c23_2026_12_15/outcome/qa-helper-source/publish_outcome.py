"""Publish evidence in a separate checkout; preserve the tested runtime HEAD."""
from pathlib import Path
import sys,json,hashlib,shutil,subprocess,re
D=Path(__file__).resolve().parent;C=(D/'repo').resolve();P=Path(sys.argv[1]).resolve()
R=P/'data/reports/o4_exit_body_lead_c23_2026_12_15/outcome'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def copy(p,q):
    q.parent.mkdir(parents=True,exist_ok=True)
    if Path(p).suffix=='.log':q.write_text('\n'.join(x.rstrip() for x in re.sub(r'\x1b\[[0-9;]*m','',Path(p).read_text()).splitlines())+'\n')
    else:shutil.copyfile(p,q)
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2)+'\n')
def git(*args):return subprocess.check_output(['git',*args],cwd=P,text=True).strip()
s=read(D/'outcome-summary.json');assert s['status']=='TARGETED_PASS' and s['safety_cases']==14 and s['matched_cases']==4
assert git('rev-parse','HEAD')==s['runtime_head']
local=read(D/'local-check-receipt.json')
for name in ['behavior/actor_motion_build.json',*map(lambda p:str(p.relative_to(C)),C.glob('behavior/_actor_motion_native*.so'))]:
    copy(C/name,P/name)
for path,h in local['tested_source_sha256'].items():assert sha(P/Path(path).relative_to(C))==h,path
shutil.copytree(C/'data/reports/o4_exit_body_lead_c23_2026_12_15',R.parent,dirs_exist_ok=True)
if not (P/'data/reports/improvement_log.json').exists():copy(C/'data/reports/improvement_log.json',P/'data/reports/improvement_log.json')
R.mkdir(exist_ok=False)
for n in ['outcome-summary.json','retained-artifacts.json','local-check-receipt.json','ci-receipt.json','ci300-jobs.json','ci300-runs.json',
    'geometry-grader-registration.json','retained-fast-coverage-registration.json','visibility-expansion-registration.json',
    'native-control-registration.json','native-control-preflight.json','pre-geometry-stop-progress.json',
    'diagnostic-native-coverage-nonqualifying.json','baseline-execution-contract.json','matched-execution-contract.json']:
    copy(D/n,R/n)
for n in ['geometry-grader-original.log','geometry-grader-checks.log','measured-lead-lineage-checks.log',
    'native-body-coverage-checks.log','native-body-coverage-confirmed.log','awake_lead_retention_control-model-check.log']:
    copy(D/n,R/'qa-history'/n)
archive=[]
for p in D.glob('*.py'):
    dest=R/'qa-helper-source'/p.name;copy(p,dest);archive.append(dict(original=str(p),published=str(dest.relative_to(P)),sha256=sha(p)))
write(R/'qa-helper-source-manifest.json',dict(purpose='Source archive for review; execute the original registered helpers in the preserved runtime workspace',files=archive))
for p in (D/'artifacts').glob('*/plan.json'):copy(p,R/'plans'/(p.parent.name+'.json'))
B=D/'artifacts/holdout-body-lead-c23-final'
copy(B/'independent-qualification/qualification.json',R/'model/qualification.json')
for n in ['body-lead-coverage.json','anticipation-coverage.json','retained-fast-coverage.json']:
    copy(B/n,R/'model'/n)
for c in s['cases']:
    copy(Path(c['original_report']),R/c['phase']/c['id']/'report.json')
    copy(Path(c['receipt']),R/c['phase']/c['id']/'receipt.json')
    folder=Path(c['receipt']).parent
    if (folder/'coordination-driving-evidence.json').exists():copy(folder/'coordination-driving-evidence.json',R/c['phase']/c['id']/'coordination-driving-evidence.json')
failed=D/'artifacts/holdout-body-lead-c23-visibility/awake_body_lead_visibility_control'
for n in ['assessment/report.json','receipt.json']:copy(failed/n,R/'qa-history/two-actor-control'/n)
for name in ['awake_lead_retention_control','asleep_lead_retention_control']:
    base=D/'artifacts/holdout-body-lead-c23'
    source=next(p for p in [base/'incremental-checks-v3'/(name+'.json'),base/'incremental-checks-v2'/(name+'.json')] if p.exists())
    copy(source,R/'qa-history'/source.name)
minimum=s['minimum_camera_pct'];points=s['correlated_future_points']
readme=f'''# Traffic exit C23 — targeted checks pass

The default 24-car traffic exit that failed on C22 now physically exits in both display regimes. All fourteen safety/control drives pass: dense available-gap exit, named fast rear, ordinary progress, scripted post-commit recovery, blocked platoon, late request and no request, awake/asleep. The four matched 120-second blocked-lane comparisons also pass, enabled/off in both regimes. Each enabled comparison must slow behind the same blocker, make exactly one source-replayed lane change before the old navigation window, and physically exit; disabled arms retain their original behavior and gates.

Fourteen fresh model cells pass with {points:,} correlated future observations and zero registered envelope violations. The native old-lead transient is observed in both regimes, with every credited native epoch bracketed by scored future points from at least two qualified executed forecasts. Every future error is still graded. Minimum camera-command availability across the eighteen driving checks is {minimum:.6f}%; every empirical three-sigma metric remains at least {s['minimum_empirical_three_sigma_pct']:.6f}%. [Measured results](outcome-summary.json).

Runtime `{s['runtime_head']}` is unchanged from the tested checkout. Local 7,880 Python, four isolated timing plus the existing XPASS, 66 golden scoring/comfort, 101 affected and 80 fresh native tests pass; exact runtime CI300 passes. The native tree remains c30bf93ec84adfe8e4a9e43525b742dab519e324. This publication changes documentation/evidence only and leaves the original runtime checkout at its qualified HEAD for replay.

All {s['retained_raw']} raw recordings and {s['retained_artifacts']} sealed HDF/sidecar artifacts are byte-verified and retained on the SSD. Archived input snapshots are hashed only, never unpickled. The failed two-front-actor control is not counted in qualification; its missing rear/following coverage and unrun asleep arm remain explicit. The dense controls' original source-start-based visibility coverage remains NOT_MET. An exact-zero lane-centre assertion and authored-lane-label assumption were corrected without changing driving, radar visibility or physical predicates. Native-time observation resolves the mismatch between a short sensor transient and periodic forecast publication, while requiring two fully qualified forecasts to support every credited native epoch. Original failed reports, helpers, plans and logs are preserved. [QA registrations](native-control-registration.json).

This is targeted simulator design success, not full B05 release or real-road qualification. Rear/side traffic and current driver preferences remain simulator assistance. Scripted recovery is original-owner parity outside the fixed-desired-speed motion-model domain. Genuine own-lane follower hazard, multi-lane/curved preparation and the separate full highway matrix remain open. B06 on-ramps follow the remaining B05 work; bounded driver reactions need matching prediction/uncertainty qualification. No merge or default promotion.
'''
(R/'README.md').write_text(readme)
paragraph=f'**Traffic exit C23 targeted PASS:** Both dense exits, all14 safety/control drives and all4 matched blocked-lane comparisons pass awake/asleep. Fourteen fresh models pass ({points:,} future observations/zero envelope violations); exact runtimeCI300 and required local7880Python/80native/timing/scoring checks PASS. Minimum driving camera availability{minimum:.6f}%, all5sigma at least{s["minimum_empirical_three_sigma_pct"]:.6f}%. All33raw retained, including the unqualified two-car fixture; original extra visibility-coverage failures remain explicit. Full B05 remains open for genuine follower hazard, multi-lane/curved preparation and separate full qualification before B06. [Evidence](../../data/reports/o4_exit_body_lead_c23_2026_12_15/outcome/README.md).'
for name in ['current_state','tasks','roadmap','performance','architecture','README']:
    p=P/'docs/agent'/f'{name}.md';lines=p.read_text().splitlines()
    lines[2]='**Last updated:** 2026-12-16 — C23 targeted traffic exits and controls pass; full B05 pending. Previous: C23 local checkpoint.'
    if name=='README':lines.insert(4,paragraph+'\n')
    else:
        assert lines[4].startswith('**Body-occupied lead retention:**');lines[4]=paragraph
    p.write_text('\n'.join(lines)+'\n')
p=P/'docs/agent/architecture.md';p.write_text(p.read_text()+'''\n### C23 forward-lead association and qualification boundary

Native `AVBridge` and the coupled predictor retain candidates in selected or body-occupied lanes. Project the existing 0.95m half-width and2.215m half-length onto road-right; native uses actual body axes, predictor uses its supported straight-level yaw. Nearest candidate selection still precedes the unchanged250m/12-degree/heading visibility checks. This fixes centre-lane association dropping the old lead before the body clears. No controller, actor dynamics, limits or timers change. Authored radar lane index can be−1 on metre-offset actors; measured candidate road offset is the geometric association witness. Sensor transients are checked on native epochs, each supported by scored future points from two qualified executed forecasts, with all future errors and original physical/scoring/uncertainty gates retained. New native helpers and the complete three-car traffic control are registered before capture. The original malformed/incomplete controls remain unqualified and retained.\n''')
copy(D/'next-driver-reactions-plan.md',P/'docs/plans/bounded-driver-reactions-2026-12-16.md')
p=P/'docs/agent/capability_roadmap.md';p.write_text(p.read_text()+'\nC23 closes the targeted exit/control baseline:14models/18drivesPASS on unchanged runtime90f0d40, including both dense exits and the four matched blocked-lane arms. Full B05 still needs genuine follower hazard, multi-lane/curved preparation and separate full qualification. Next bounded driver responses must expose only current observations to prediction, preserve all old cases and add prospective uncertainty/causal evidence before enabling the new behavior; B06 follows B05.\n')
p=P/'docs/plans/exit-body-lead-c23-2026-12-15.md';p.write_text(p.read_text()+'\n## Final targeted result\n\n'+paragraph+'\n\nThe twelve original traffic/model controls remain, plus two complete three-car native-time association controls. The original two-car visibility fixture failed the full traffic-coverage contract and is not credited; its asleep arm was never run. All original numeric/model/physical gates remain. Every accepted native witness is supported by scored future points from two independently qualified executed forecasts. The runtime checkout remains frozen for original-source replay; publication is a separate checkout.\n')
p=P/'docs/SCRIPT_RUNBOOK.md';p.write_text(p.read_text()+'''\nC23 focused validation:14fresh model cells and18targeted driving cells, awake/asleep, complete before the separately frozen full B05 matrix. Read the C23 outcome for retained failed fixtures and prospective native-time coverage. Native transient witnesses require scored future support from two qualified executed forecasts; no future-error filtering. Keep native acquisition sequential and heavy tests/analysis/encoding outside it. The matched runner reserves duration plus240seconds before the protected01:30–05:30NewYork window. Do not repeat native runs for this documentation-only publication.\n''')
(P/'docs/plans/traffic-exit-c23-outcome-2026-12-16.md').write_text('# Traffic exit C23 targeted outcome\n\n'+paragraph+'\n\nThe original runtime checkout stays frozen at90f0d40 for replay. Full B05 release remains open; no default promotion or merge.\n')
p=R.parent/'README.md';lines=p.read_text().splitlines();lines.insert(2,'Latest: [C23 targeted driving and model outcome](outcome/README.md). The checkpoint below is the pre-capture record.\n');p.write_text('\n'.join(lines)+'\n')
for path,h in local['tested_source_sha256'].items():assert sha(P/Path(path).relative_to(C))==h
write(R/'publication-source-attestation.json',dict(status='PASS',runtime_head=s['runtime_head'],runtime_checkout=str(C),
    publication_checkout=str(P),all_tested_executable_sha256_equal=True,native_tree=git('rev-parse','HEAD:unity/AVSimulation'),
    runtime_checkout_remains_frozen=True,publication_scope='Documentation, test/evidence source archive and outcome metadata only',published_log_transformation='ANSI color/trailing whitespace removed; original raw logs/hashes retained in runtime workspace'))
paths=['data/reports/o4_exit_body_lead_c23_2026_12_15/outcome','data/reports/o4_exit_body_lead_c23_2026_12_15/README.md','docs/agent','docs/plans/exit-body-lead-c23-2026-12-15.md','docs/plans/traffic-exit-c23-outcome-2026-12-16.md','docs/plans/bounded-driver-reactions-2026-12-16.md','docs/SCRIPT_RUNBOOK.md']
subprocess.run(['git','add','--sparse','--',*paths],cwd=P,check=True)
logs=[str(p.relative_to(P)) for p in R.rglob('*.log')]
subprocess.run(['git','add','--sparse','-f','--',*logs],cwd=P,check=True)
subprocess.run(['git','diff','--cached','--check'],cwd=P,check=True)
subprocess.run(['git','commit','-m','Publish qualified traffic exits and matched controls'],cwd=P,check=True)
publication=git('rev-parse','HEAD')
p=P/'data/reports/improvement_log.json';log=read(p);assert len(log)==235
entry=next(e for e in log if e.get('commit')==s['implementation']);entry['validation']=f'14freshmodelsPASS{points}future observations/0violations; exact runtimeCI300PASS;14safety and4matched120s blocked-lane drivesPASS awake/asleep. Both dense exits physically complete; minimumcamera{minimum:.6f}%,all5sigma at least{s["minimum_empirical_three_sigma_pct"]:.6f}%. All33raw/ sealed artifacts byte-verified. Original failed QA controls retained/uncredited. FullB05 remains pending; no merge/default promotion.'
log.append(dict(date='2026-12-16',commit=publication,commit_summary='Qualify native lead retention with native-time evidence and a complete traffic fixture',
    issue='Additional sensor control assumed an exact-zero lane centre, treated authored lane labels as measured lanes, relied on periodic forecast starts during a short transient, and initially omitted a rear actor required by the traffic contract.',
    deduction_eliminated='No driving/visibility/physical gate changes; complete additional native/traffic coverage now passes',
    tracks_affected=['native_body_lead_control','default_heavy_available_gap'],process_stage='testing',process_sub='missing-coverage',
    root_cause='Coverage was bound before checking its full physical contract and measurement cadence.',
    prevention='Read the complete grader before freezing fixtures; use measured geometry and native epochs, require scored support from two qualified full forecasts, and preflight front/rear/ego-following coverage.',
    detection_method='Retained original helper exception, unmet source-start coverage and failed two-car traffic control; corrected19/28/18helper checks and fresh three-car controls',
    detection_delay_iterations=3,validation='14model/18drivingchecksPASS; all original failures and unrun arms retained; no unchanged native retry or error-bound calibration'))
p.write_text(json.dumps(log,indent=2)+'\n')
subprocess.run(['git','add','--sparse','--','data/reports/improvement_log.json'],cwd=P,check=True)
subprocess.run(['git','diff','--cached','--check'],cwd=P,check=True)
subprocess.run(['git','commit','-m','Record traffic exit validation and coverage lessons'],cwd=P,check=True)
head=git('rev-parse','HEAD');assert git('status','--porcelain')==''
write(D/'publication-receipt.json',dict(status='COMMITTED',runtime_head=s['runtime_head'],publication_head=head,publication_commit=publication,
    publication_checkout=str(P),tested_source_unchanged=True,improvement_entries=len(log)))
print(json.dumps(dict(status='COMMITTED',publication_head=head,runtime_head=s['runtime_head'])))
