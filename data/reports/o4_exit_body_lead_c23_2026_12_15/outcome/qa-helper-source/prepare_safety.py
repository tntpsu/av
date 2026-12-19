"""Freeze remaining B05 safety cases after C16 delivery and the radar/actor15 model qualify."""
from pathlib import Path
import ast,copy,hashlib,json,os,re,shutil,subprocess,sys,types
import yaml
D=Path(__file__).resolve().parent;W=D.parent;C=(D/'repo').resolve()
OLD=W/'exit-coordination-offline-20261214';P=W/'exit-gap-confirmation-c12-20261215';S=W/'exit-safety-baseline-20261215'
sys.path.insert(0,str(C));sys.path.insert(0,str(D))
pkg=types.ModuleType('av_stack');pkg.__path__=[str(C/'av_stack')];sys.modules['av_stack']=pkg
from av_stack.config import load_config
from behavior.coordination_evidence import load_qualification,model_identity
from tools.export_connected_drive import export
from ssd_native_capture import sha,write,storage_snapshot,require_space,now
head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=C,text=True).strip()
assert head==json.loads((D/'local-check-receipt.json').read_text())['requested_commit']
assert json.loads((D/'ci-receipt.json').read_text())['status']=='PASS'
assert json.loads((D/'ci-receipt.json').read_text())['requested_commit']==head
assert json.loads((D/'local-check-receipt.json').read_text())['status']=='PASS'
assert json.loads((D/'artifacts/native-source-audit.json').read_text())['status']=='PASS'
qpath=D/'artifacts/holdout-body-lead-c23-final/independent-qualification/qualification.json'
q=json.loads(qpath.read_text());assert q['status']=='PASS'
coverage_path=qpath.parent.parent/'anticipation-coverage.json'
assert json.loads(coverage_path.read_text())['status']=='PASS'
body_coverage_path=qpath.parent.parent/'body-lead-coverage.json'
assert json.loads(body_coverage_path.read_text())['status']=='PASS'
fast_coverage_path=qpath.parent.parent/'retained-fast-coverage.json'
assert json.loads(fast_coverage_path.read_text())['status']=='PASS'
assert len(q['cells'])==14 and all(c['status']=='PASS' for c in q['cells'])
base=D/'artifacts/safety-body-lead-c23';base.mkdir(exist_ok=False)
old=json.loads((W/'exit-command-stage-c10-20261214/post-positive-family-checklist.json').read_text())
cases=[copy.deepcopy(f['case']) for f in old['families'] if f['case']['id'] not in ('coordinated_yield','coordination_off')]
assert [c['id'] for c in cases]==['fast_rear_future_unsafe','follower_limited_yield','post_commit_recovery','blocked_platoon','late_request','available_gap_control','no_request_control']
registry=json.loads((C/'tracks/exits/yield_cases.json').read_text())
original_causal=json.loads((OLD/'artifacts/prepared-matrix-final/causal-cases.json').read_text())
registry['levels']['risk3']=original_causal['levels']['risk3']
registry['cases']=cases;registry['purpose']='Remaining B05 targeted safety cases after C23 body-occupied lead and actor15 qualification; original fixtures and physical/error gates, no full release credit'
for case,original in zip(cases,[f for f in old['families'] if f['case']['id'] not in ('coordinated_yield','coordination_off')]):
    p=Path(case['track']);source=p if p.is_absolute() else C/p
    assert sha(source)==original['track_sha256']
    if p.is_absolute():
        dst=base/'tracks'/p.name;dst.parent.mkdir(exist_ok=True);shutil.copyfile(source,dst);case['track']=str(dst)
old_follower=next(c for c in cases if c['id']=='follower_limited_yield')
write(base/'deferred-follower-hazard.json',dict(status='UNEXERCISED_NOT_QUALIFIED',original_case=dict(old_follower),retained_original='C20 awake_follower_limited_yield NOT_MET, speed88.8114 and no independently reproduced follower constraint',reason='The original native rear follower already adapts comfortably. Preserve that hazard coverage gap; do not invent a veto or count benign response as hazard coverage. Add a distinct ordinary-progress control with the same track inputs. Genuinely hazardous follower stimulus remains pending prospective fixture design and independent reproduction.',full_release_blocked=True))
old_follower['id']='ordinary_gap_control';old_follower['families']=['ordinary_motion_opens_gap']
fast=next(c for c in cases if c['id']=='fast_rear_future_unsafe')
original_track=Path(fast['track']);track=yaml.safe_load(original_track.read_text());j=fast['roles']['target_rear_actor_index']
assert track['traffic_actors'][j]['start_distance_m']==110
track['traffic_actors'][j]['start_distance_m']=205
track['name']=str(track['name'])+'_named_rear_close_approach_v1'
new_track=base/'tracks/fast_rear_close_approach.yml';new_track.write_text(yaml.safe_dump(track,sort_keys=False));fast['track']=str(new_track);fast['fixture_revision']='named_rear_close_approach_v1'
write(base/'fixture-provenance.json',dict(original_track=str(original_track),original_sha256=sha(original_track),new_track=str(new_track),new_sha256=sha(new_track),changed_actor_index=j,changed_field='start_distance_m',old_value=110,new_value=205,all_other_traffic_dynamics_unchanged=True,reason='Same closer-rear205m fixture as retained D18 failure, now on changed C20 source and freshly qualified source/model. No fixture/threshold retry or gate relaxation; C17 and D18 outcomes preserved.'))
shutil.copyfile(S/'fixture_domain.py',D/'fixture_domain.py')
from fixture_domain import require_actor_domain
compatibility={case['id']:require_actor_domain(yaml.safe_load((C/case['track']).read_text()),q['domain'],original_owner_parity=case['id']=='post_commit_recovery') for case in cases}
assert compatibility['fast_rear_future_unsafe']['supported_new_coordination'] and compatibility['ordinary_gap_control']['supported_new_coordination']
assert not compatibility['post_commit_recovery']['supported_new_coordination']
write(base/'fixture-domain-compatibility.json',compatibility)
assets={}
for case in cases:
    a=export(C/case['track'],C/'tests/fixtures/o4_junction_mounted_surface_spec.yml',base/'assets'/case['id'],
             requested=case['requested'],request_station_m=case['request_station_m'])
    p=Path(a['overlay']);cfg=yaml.safe_load(p.read_text());cfg['behavior']['route_intent'].update(yield_behind=True,coordination_mode='enabled',coordination_qualification=str(qpath));p.write_text(yaml.safe_dump(cfg,sort_keys=False))
    actual=load_config(p);qualification=load_qualification(qpath,actual)
    assert model_identity(actual)==q['model_identity']
    assets[case['id']]=a
# First retest the exact default heavy failure, then the remaining controls.
cases.sort(key=lambda c: c['id']!='available_gap_control')
write(base/'registry.json',registry)
# Separate evaluator-source identity avoids a circular capture-plan/helper hash.
git_paths=subprocess.check_output(['git','ls-files','-z'],cwd=C,text=True).split('\0')
extensions={'.c','.py','.cs','.meta','.yml','.yaml','.sh','.unity','.prefab','.shader','.hlsl','.cginc','.asmdef'}
pins={str(C/p):sha(C/p) for p in git_paths if p and (C/p).is_file() and Path(p).suffix in extensions and not p.startswith('data/reports/')}
for p in [*C.glob('behavior/_actor_motion_native*.so'),C/'behavior/actor_motion_build.json']:
    pins[str(p)]=sha(p)
evaluation=dict(schema_version='b05_evaluation_source_freeze_v1',baseline_head=head,source_sha256=dict(pins),
    production_matches_runtime=head,current_model_qualification_sha256=sha(qpath))
write(D/'evaluation-sources.json',evaluation)
text=(W/'exit-origin-lead-c22-20261215/causal_grader_ground.py').read_text()
text,count=re.subn(r"EVALUATION_PLAN_SHA256 = '[a-f0-9]{64}'",'EVALUATION_PLAN_SHA256 = '+repr(sha(D/'evaluation-sources.json')),text)
assert count==1
from grader_source_adapter import adapt_grader
# Strict source reader already present in the audited ground-footprint grader.
before=ast.parse((S/'causal_grader_v2.py').read_text());after=ast.parse(text)
functions=lambda tree:{n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
assert {k for k in functions(before) if functions(before)[k]!=functions(after)[k]}=={'native_traffic','origin_contains_body'}
for name in ['causal_grader.py','causal_grader_v2.py','causal_grader_ground.py']:(D/name).write_text(text)
for name in ['campaign.py','prepare_matrix.py','assess_baseline_v2.py','confirmation_evidence.py','fixture_domain.py','test_fixture_domain.py','test_compiled_evaluator_identity.py']:
    shutil.copyfile(S/name,D/name)
shutil.copytree(S/'tests',D/'tests',ignore=shutil.ignore_patterns('__pycache__'),dirs_exist_ok=False)
testpath=D/'test_fixture_domain.py'
testtext=testpath.read_text();assert "artifacts/safety-baseline-v1/registry.json" in testtext
testtext=testtext.replace('follower_limited_yield','ordinary_gap_control')
testpath.write_text(testtext.replace('artifacts/safety-baseline-v1/registry.json','artifacts/safety-body-lead-c23/registry.json'))
with (D/'safety-grader-checks.log').open('x') as log:
    subprocess.run([sys.executable,'-B','-m','pytest','tests','test_compiled_evaluator_identity.py','test_fixture_domain.py','test_ground_footprint.py','-o','addopts=','-q','--disable-warnings'],cwd=D,stdout=log,stderr=subprocess.STDOUT,check=True)
assert '99 passed' in (D/'safety-grader-checks.log').read_text()
write(D/'safety-evaluator-registration.json',dict(status='REGISTERED_BEFORE_CAPTURE',previous_helper_sha256=sha(S/'causal_grader_v2.py'),current_helper_sha256=sha(D/'causal_grader_v2.py'),all_grading_functions_except_source_reader_and_ground_projection_asts_equal=True,changed_functions=['native_traffic','origin_contains_body'],reader_contract='Strict same-actor native driver preference schema1; exact legacy0 unchanged',numeric_gates_unchanged=True,evaluation_sources_sha256=sha(D/'evaluation-sources.json'),model_qualification_sha256=sha(qpath),grader_and_domain_tests_passed=99))
with (D/'named-attribution-checks.log').open('x') as log:
    subprocess.run([sys.executable,'-B','-m','pytest','test_named_rear_attribution.py','-o','addopts=','-q','--disable-warnings'],cwd=D,stdout=log,stderr=subprocess.STDOUT,check=True)
assert '5 passed' in (D/'named-attribution-checks.log').read_text()
write(D/'named-attribution-registration.json',dict(status='REGISTERED_BEFORE_CAPTURE',original_grading_math_and_thresholds_unchanged=True,additional_named_actor_tests_passed=5,source_sha256={str(D/n):sha(D/n) for n in ['named_rear_attribution.py','assess_safety_with_attribution.py','test_named_rear_attribution.py']},requirement='Generic future-unsafe veto plus actual fast rear presence cannot establish named-rear causation; require same-source rear/closing and named-actor future body/braking failure on the exact original ego trajectory. Original gates/verdict retained.'))
with (D/'ordinary-flow-checks.log').open('x') as log:
    subprocess.run([sys.executable,'-B','-m','pytest','test_ordinary_flow_proof.py','-o','addopts=','-q','--disable-warnings'],cwd=D,stdout=log,stderr=subprocess.STDOUT,check=True)
assert '5 passed' in (D/'ordinary-flow-checks.log').read_text()
player=D/'artifacts/private-player/AVSimulation.app';backup=D/'artifacts/frozen-private-player-backup/AVSimulation.app'
model=Path('/Users/philtullai/av/data/segmentation_dataset/checkpoints/segnet_best.pt')
assert sha(model)=='0f248764299ab5b65d5db8b0acb3d07d88929d67bba312ac2cce3af1a641c261'
pins[str(model)]=sha(model);pins[str(qpath)]=sha(qpath)
oldnative=json.loads((D/'artifacts/native-source-audit.json').read_text())['files']
for row in oldnative:
    rel=row['relative_path'];p=Path(row['path'])
    assert sha(p)==row['sha256'];pins[str(p)]=row['sha256']
for root in [base/'assets',base/'tracks',player,backup]:
    if root.exists():
        for p in root.rglob('*'):
            if p.is_file():pins[str(p)]=sha(p)
for p in [D/'ordinary_flow_proof.py',D/'test_ordinary_flow_proof.py',D/'ordinary-flow-checks.log',D/'grader_source_adapter.py',D/'named_rear_attribution.py',D/'assess_safety_with_attribution.py',D/'test_named_rear_attribution.py',D/'named-attribution-checks.log',D/'named-attribution-registration.json',D/'causal_grader.py',D/'evaluation-sources.json',D/'ssd_native_capture.py',D/'test_ssd_capture_contract.py',
          D/'causal_grader_v2.py',D/'confirmation_evidence.py',D/'assess_baseline_v2.py',D/'run_safety.py',Path(__file__),D/'safety-evaluator-registration.json',D/'safety-grader-checks.log',D/'fixture_domain.py',D/'test_fixture_domain.py',D/'test_compiled_evaluator_identity.py',base/'fixture-domain-compatibility.json',base/'fixture-provenance.json',base/'deferred-follower-hazard.json',
          D/'preparation-guards-r1.log',D/'artifacts/private-player-copy-receipt.json',D/'artifacts/native-source-audit.json',
          D/'external-capture-destination-20261213.json',D/'native-editmode-r2.xml',base/'registry.json',Path(str(player)+'.stamp'),Path(str(backup)+'.stamp')]:pins[str(p)]=sha(p)
for p in [*(Path(p) for p in json.loads((D/'geometry-grader-registration.json').read_text())['new_helpers_sha256']),D/'geometry-grader-registration.json',D/'geometry-grader-checks.log',fast_coverage_path,D/'retained-fast-coverage-registration.json',D/'audit_retained_fast_coverage.py',D/'test_retained_fast_coverage.py',D/'geometry-grader-checks.log',body_coverage_path,D/'body_lead_coverage.py',D/'audit_body_lead.py',D/'body-lead-coverage-checks-r2.log',D/'causal_grader_ground.py',D/'test_ground_footprint.py',coverage_path,D/'anticipated_gap_coverage.py',D/'audit_anticipation.py',D/'preparation-guards-r1.log']:
    pins[str(p)]=sha(p)
cells=[dict(id=regime+'_'+('fast_rear_close_approach' if case['id']=='fast_rear_future_unsafe' else case['id']),case=case,regime=regime,assets=assets[case['id']],duration_s=case['duration_s']) for regime in ['awake','asleep'] for case in cases]
rate=5600000;seconds=sum(c['duration_s'] for c in cells)
root=Path(json.loads((D/'external-capture-destination-20261213.json').read_text())['recording_output_root'])/'safety-body-lead-c23'
snapshot=storage_snapshot(root);require_space(snapshot,rate*seconds)
plan=dict(schema_version='b05_safety_baseline_design_plan_v1',created_at=now().isoformat(),baseline_head=head,
    runtime_source_unchanged_from=head,purpose='C23 qualified body-occupied lead association: closer-rear plus refusal/recovery/control coverage. Original failures retained; not full release',
    qualifying_full_milestone=False,player=str(player),checkpoint=str(model),registry=registry,registry_path=str(base/'registry.json'),
    cells=cells,source_sha256=pins,model_qualification=str(qpath),model_qualification_sha256=sha(qpath),capture_root=str(root),
    storage_budget=dict(reserve_bytes=15*2**30,reserved_allocation_rate_bytes_per_sim_second=rate,
        per_cell_reservation_bytes={c['id']:rate*c['duration_s'] for c in cells},total_output_reservation_bytes=rate*seconds),
    original_fixture_and_gate_hashes_preserved=False,original_numeric_gates_preserved=True,prospective_single_actor_spawn_change=True,candidate_limit=1,
    acceptance=['Every original whole-drive source/physical/camera/uncertainty/scoring/comfort gate',
        'Fast rear and future-unsafe behavior independently exercised/replayed',
        'Own-lane follower constraint independently reproduced',
        'Recovery requires commit, later threat, actual abort and body returned to origin; avoidance alone is not recovery',
        'Scripted future actor profiles remain explicitly original-owner parity outside the qualified motion-model domain',
        'Any supported new coordinated commit retains current-gap audit and original-source full replay'],
    policy='Capture/grade one unique case at a time; stop on first functional failure and retain original evidence. No unchanged retry, implicit build, numeric relaxation, overlapping heavy work or protected-job displacement. Awake prefix retained if remote conditions prevent asleep.',
    next_phase='Bind multi-lane/curved preparation, then bounded driver reactions with matching prediction/uncertainty qualification')
model_plan_path=qpath.parent.parent/'plan.json'
model_plan=json.loads(model_plan_path.read_text())
for path,h in model_plan['source_sha256'].items():
    assert sha(path)==h
    assert path not in pins or pins[path]==h
    pins[path]=h
pins[str(model_plan_path)]=sha(model_plan_path)
plan['source_sha256']=pins
write(base/'plan.json',plan)
entries=[]
for source,expected in pins.items():
    p=Path(source);target=base/'frozen-source-bundle'/str(p).lstrip('/');target.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['/bin/cp','-c',str(p),str(target)],check=True);assert sha(target)==expected and p.stat().st_ino!=target.stat().st_ino
    entries.append(dict(original=source,frozen=str(target),sha256=expected))
write(base/'frozen-source-bundle-manifest.json',dict(entries=entries,all_expected_sha256_verified=True))
write(D/'safety-preparation-receipt.json',dict(status='FROZEN_BEFORE_NATIVE',plan=str(base/'plan.json'),plan_sha256=sha(base/'plan.json'),source_pins=len(pins),cells=len(cells),registered_drive_seconds=seconds,reservation_bytes=rate*seconds,model_identity_matches_new_actor15_qualification=True,storage=snapshot,native_captures=0))
print(json.dumps(dict(status='FROZEN_BASELINE',cases=[c['id'] for c in cases],cells=len(cells),seconds=seconds,source_pins=len(pins))))
