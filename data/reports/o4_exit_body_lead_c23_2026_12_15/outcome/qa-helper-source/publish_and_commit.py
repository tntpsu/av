from pathlib import Path
import hashlib,json,re,subprocess,shutil
D=Path(__file__).resolve().parent;W=D.parent;P=W/'exit-origin-lead-c22-20261215';C=(D/'repo').resolve()
R=C/'data/reports/o4_exit_body_lead_c23_2026_12_15'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2)+'\n')
def copy(p,q):q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
def git(*args):return subprocess.check_output(['git',*args],cwd=C,text=True).strip()
v=read(D/'local-checks-before-commit.json');assert v['status']=='PASS'
assert all(sha(p)==h for p,h in v['tested_source_sha256'].items())
assert git('rev-parse','HEAD')=='167a4d6c58b4646b02e81bf45e09d48ea8119b9e'
R.mkdir(exist_ok=False)
qpath=P/'artifacts/holdout-anticipated-gap-c22-combined/independent-qualification/qualification.json'
q=read(qpath);assert q['status']=='PASS' and len(q['cells'])==10
copy(qpath,R/'c22-outcome/qualification.json')
for n in ['retained-artifacts.json','ci-receipt.json','ground-grader-registration.json','heavy-lead-diagnosis.json']:
    copy(P/n,R/'c22-outcome'/n)
base=P/'artifacts/safety-anticipated-gap-c22';outcomes=[]
for name in ['awake_fast_rear_close_approach','awake_ordinary_gap_control','awake_post_commit_recovery','awake_blocked_platoon','awake_late_request','awake_available_gap_control']:
    case=base/name;version='assessment-v4' if name=='awake_post_commit_recovery' else 'assessment-v3'
    r=read(case/version/'report.json');p=r['physical']
    outcomes.append(dict(id=name,status=r['status'],failures=r['failures'],physical_exit=p['physical_exit_completed'],
        commits=p['scenario_evidence']['commit_frames'],camera_pct=p['native_moving_camera_availability_pct']))
    copy(case/version/'report.json',R/'c22-outcome'/name/'report.json')
    copy(case/'receipt.json',R/'c22-outcome'/name/'receipt.json')
ledger=read(P/'retained-artifacts.json');assert ledger['status']=='VERIFIED' and ledger['raw_count']==16
write(R/'c22-outcome/summary.json',dict(runtime_head='167a4d6c58b4646b02e81bf45e09d48ea8119b9e',
    model_status='PASS',model_cells=10,correlated_future_points=46407,envelope_violations=0,ci_status='PASS',ci_run=49708819289,
    safety_cases=outcomes,remaining_safety_cells_unrun=8,raw_count=16,artifact_count=1102,
    ground_footprint_regrade='Same source/raw; project X/Z body corners onto road plane, as canonical physical grader. Original failed reports preserved. No numeric gate change.',
    full_b05_complete=False))
for n in ['local-checks-before-commit.json','native-editmode-r2.xml','WORKPLAN.md','body_lead_coverage.py','test_body_lead_coverage.py','audit_body_lead.py']:
    copy(D/n,R/n)
for n in ['native-source-audit.json','private-player-copy-receipt.json']:
    copy(D/'artifacts'/n,R/n)
for n in ['body-lead-before.log','affected-r2.log','full-python-r1.log','isolated-timing-r1.log','scoring-comfort-r1.log','preparation-guards-r1.log','body-lead-coverage-checks-r2.log']:
    p=R/'logs'/n;p.parent.mkdir(exist_ok=True)
    p.write_text('\n'.join(x.rstrip() for x in re.sub(r'\x1b\[[0-9;]*m','',(D/n).read_text()).splitlines())+'\n')
(R/'README.md').write_text('''# Retain the origin-lane lead until the body clears

C22 passes ten fresh models (46,407 future observations, zero envelope violations), exact CI299, and five relevant safety cases. The sixth default 24-actor available-gap drive remains NOT_MET: zero commits/no exit, 99.1875% camera availability, all five empirical three-sigma measures 100%. All 434 departure candidates fail predicted braking against the origin-lane lead traffic/12. The predictor/native radar discarded that lead when the car centre crossed the divider, although the body still occupied its old lane. No cap or anticipatory branch was active in that failed drive. [Retained outcome](c22-outcome/summary.json).

C23 uses body-occupied and selected lanes for forward-lead association in both native producer and coupled predictor. It projects the existing 1.9m by 4.43m rectangular footprint into road-right at the current angle. Nearest selection still precedes the existing range, heading and visibility checks. No controller gain, actor behavior, safety threshold, timing bar or sensor cone changes.

Local checks pass: 7,880 Python, four isolated timing plus the existing XPASS, 66 golden scoring/comfort, 101 affected, 14 storage/anticipation guards, 11 native-coverage helper checks, and 80 fresh native tests. The native tree is c30bf93ec84adfe8e4a9e43525b742dab519e324; 209 native dependencies and independently cloned 189-file player/backup are bound. Controlled fresh-owner probes remain blocked on timing and do not exactly reproduce the archived live state; they earn no driving credit.

Next: exact-head CI and twelve fresh model cells in both display regimes: the ten original actor15 controls plus the exact actor9 dense scene with observed body-overlap lead retention. All original numerical/source/error/physical/uncertainty/scoring/comfort bars remain. Then fresh enabled dense exit and safety controls, stopping on functional failure. B05 release still requires the remaining causal/control coverage, multi-lane/curved preparation bindings and the separately scheduled full matrix before B06 on-ramps. No merge/default promotion; rear/side traffic remains simulator assistance.
''')
plan=C/'docs/plans/exit-body-lead-c23-2026-12-15.md';copy(D/'WORKPLAN.md',plan)
paragraph='**Body-occupied lead retention:** C22 passes ten models (46,407 future observations/zero violations), exact CI299 and five safety cases; default dense available-gap exit remains NOT_MET, with 434 predicted braking vetoes against origin-lane lead12. The radar drops that lead when the centre crosses the divider while the body still occupies its old lane. C23 corrects native/predicted association using the existing rotated footprint. Local 7,880 Python/80 fresh native and required timing/scoring checks PASS; fresh twelve-model, exact-head CI and enabled driving remain pending. All16C22raw/1102artifacts retained. Full B05 remains open before B06. [Evidence](../../data/reports/o4_exit_body_lead_c23_2026_12_15/README.md); [plan](../plans/exit-body-lead-c23-2026-12-15.md).'
for n in ['current_state','tasks','roadmap','performance','architecture']:
    p=C/'docs/agent'/f'{n}.md';lines=p.read_text().splitlines()
    lines[2]='**Last updated:** 2026-12-15 — C23 body-lead correction locally checked; C22 dense exit NOT_MET. Previous: C22 anticipatory preparation.'
    lines.insert(4,paragraph+'\n');p.write_text('\n'.join(lines)+'\n')
p=C/'docs/agent/capability_roadmap.md';p.write_text(p.read_text()+'\nC23: correct centre-lane lead loss during body overlap, then fresh producer/model and enabled dense-exit qualification. C22 ten models/CI and five safety cases pass; dense available-gap control fails. Preserve genuine follower-hazard and multi-lane/curved/full-matrix gaps. Bounded driver reactions follow the targeted exit baseline; B06 follows B05.\n')
paths=['behavior/coordinated_prediction.py','unity/AVSimulation/Assets/Scripts/AVBridge.cs','tests/test_body_lead_radar.py',
    'unity/AVSimulation/Assets/Editor/Tests/ForwardRadarLaneOccupancyTests.cs','unity/AVSimulation/Assets/Editor/Tests/ForwardRadarLaneOccupancyTests.cs.meta',
    'docs/plans/exit-body-lead-c23-2026-12-15.md','docs/agent/capability_roadmap.md',*[f'docs/agent/{n}.md' for n in ['current_state','tasks','roadmap','performance','architecture']],str(R.relative_to(C))]
subprocess.run(['git','add','--sparse','--',*paths],cwd=C,check=True)
logs=[str(p.relative_to(C)) for p in R.rglob('*.log')]
subprocess.run(['git','add','--sparse','-f','--',*logs],cwd=C,check=True)
subprocess.run(['git','diff','--cached','--check'],cwd=C,check=True)
subprocess.run(['git','commit','-m','Retain forward lead while the car body occupies its lane'],cwd=C,check=True)
implementation=git('rev-parse','HEAD')
p=C/'data/reports/improvement_log.json';log=read(p);assert len(log)==234
previous=next(e for e in log if e.get('commit')=='7c979b7c5e7b3d666f4f16904b15155a5d2238e5')
previous['validation']='Ten fresh models PASS46407future observations/zero violations; exact CI299PASS. Fastrear,ordinary,recovery(road-plane grading correction),blocked,late safetyPASS. Default heavy available-gapNOT_MET0commit/noexit with434originlead12 braking vetoes, camera99.1875%,all5sigma100%. All16raw/1102artifacts verified;8unrun. Original grades/coverage-binding failures retained.'
log.append(dict(date='2026-12-15',commit=implementation,commit_summary='Retain origin-lane forward lead while the angled body still overlaps that lane',
    issue='Rounded centre-lane association discards the origin-lane lead midway through a lane change, changing longitudinal prediction while the body still occupies the old lane.',
    deduction_eliminated='No new native driving credit yet; all original timing/model/physical/scoring gates unchanged',
    tracks_affected=['default_heavy_available_gap','forward_radar_lane_change'],root_cause='A discrete centre-lane proxy replaced continuous body occupancy in native selection/confidence and the mirrored predictor.',
    process_stage='design',process_sub='state-discretization',prevention='Rotated rectangular-footprint association in both producer and predictor; signed/yawed/cleared-body/visibility regressions and prospectively bound native coverage',
    detection_method='Fresh C22 failed heavy exit HDF and JSON causal timeline; original source136 forecast loses lead12 at offset1.8365m',detection_delay_iterations=0,
    validation='101affectedPASS;7880fullPASS16skip8xfail;4isolatedPASS+existingXPASS;66goldenPASS;80freshnativePASS;14storage/anticipation and11coverage-helperPASS. Independent209-input/189-file native artifacts verified. Fresh12model/exact-headCI/enabled evidence pending.'))
p.write_text(json.dumps(log,indent=2)+'\n')
subprocess.run(['git','add','--sparse','--','data/reports/improvement_log.json'],cwd=C,check=True)
subprocess.run(['git','diff','--cached','--check'],cwd=C,check=True)
subprocess.run(['git','commit','-m','Record occupied-lane lead retention and C22 outcomes'],cwd=C,check=True)
head=git('rev-parse','HEAD');assert all(sha(p)==h for p,h in v['tested_source_sha256'].items())
assert git('status','--porcelain')=='?? venv'
tree=git('rev-parse','HEAD:unity/AVSimulation')
assert tree==(D/'artifacts/private-player/AVSimulation.app.stamp').read_text().strip()
v.update(requested_commit=head,runtime_implementation_commit=implementation,native_tree=tree,
    tested_executable_unchanged_after_documentation_commits=True)
write(D/'local-check-receipt.json',v)
write(D/'progress.json',dict(status='PREPARING_FRESH_MODEL_QUALIFICATION',runtime_head=head,
    model_status='UNRUN',enabled_status='UNRUN',native_captures=0,ci_status='PENDING',full_b05_complete=False))
print(json.dumps(dict(status='COMMITTED',requested_commit=head,implementation=implementation,improvement_entries=len(log))))
