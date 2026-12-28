"""Single prospective C23 registration; old ten controls plus exact heavy scene."""
from pathlib import Path
import copy,json,subprocess,sys,types
import yaml
D=Path(__file__).resolve().parent;C=(D/'repo').resolve();W=D.parent
P=W/'exit-origin-lead-c22-20261215';S=W/'exit-safety-baseline-20261215'
sys.path[:0]=[str(C),str(D)]
pkg=types.ModuleType('av_stack');pkg.__path__=[str(C/'av_stack')];sys.modules['av_stack']=pkg
from av_stack.config import load_config
from behavior.coordination_evidence import model_identity,model_config,digest
from tools.export_connected_drive import export
from ssd_native_capture import sha,write,now,storage_snapshot,require_space
old=json.loads((P/'artifacts/holdout-anticipated-gap-c22-combined/plan.json').read_text())
prior=json.loads((P/'artifacts/holdout-anticipated-gap-c22-combined/independent-qualification/qualification.json').read_text());assert prior['status']=='PASS'
local=json.loads((D/'local-check-receipt.json').read_text());assert local['status']=='PASS'
assert json.loads((D/'artifacts/ssd-capture-setup-receipt.json').read_text())['status']=='PASS'
base=D/'artifacts/holdout-body-lead-c23';base.mkdir(exist_ok=False)
registry=copy.deepcopy(old['registry']);cases=[];assets={};provenance=[]
names=['yield_behind','available_gap','braking_follow','ordinary_gap_control','anticipatory_gap_control','lead_retention_control']
for name in names:
    if name=='lead_retention_control':
        safety=json.loads((P/'artifacts/safety-anticipated-gap-c22/plan.json').read_text())
        case=copy.deepcopy(next(c['case'] for c in safety['cells'] if c['case']['id']=='available_gap_control'))
        source_path=C/'tracks/exits/o4_heavy_exit.yml';case['id']=name
        case['families']=['body_occupied_origin_lane_radar_retention']
    else:
        source=next(c for c in old['cells'] if c['case']['id']==name)
        case=copy.deepcopy(source['case']);source_path=Path(source['assets']['track'])
    path=base/'tracks'/(name+'.yml');path.parent.mkdir(exist_ok=True)
    path.write_bytes(source_path.read_bytes());case['track']=str(path)
    a=export(path,C/'tests/fixtures/o4_junction_mounted_surface_spec.yml',base/'assets'/name,
        requested=case['requested'],request_station_m=case['request_station_m'])
    cfgpath=Path(a['overlay']);raw=yaml.safe_load(cfgpath.read_text())
    raw['behavior']['route_intent'].update(yield_behind=True,coordination_mode='shadow')
    cfgpath.write_text(yaml.safe_dump(raw,sort_keys=False));cfg=load_config(cfgpath);identity=model_identity(cfg)
    changed={k for k,v in prior['model_identity']['source_sha256'].items() if identity['source_sha256'][k]!=v}
    assert changed=={'behavior/coordinated_prediction.py','unity/AVSimulation/Assets/Scripts/AVBridge.cs'},changed
    assert set(identity['source_sha256'])==set(prior['model_identity']['source_sha256'])
    assert identity['config_sha256']==prior['model_identity']['config_sha256']
    assert identity['actor_prediction_backend']==prior['model_identity']['actor_prediction_backend']
    cases.append(case);assets[name]=a
    provenance.append(dict(case=name,original_track=str(source_path),original_sha256=sha(source_path),
        current_track_sha256=sha(path),traffic_dynamics_byte_equal=True))
registry['cases']=cases
assert all(c['level'] in registry['levels'] or c['level']=='light' for c in cases)
registry['purpose']='C23 body-overlap radar association: ten unchanged actor15 controls plus two exact default actor9 heavy-scene checks; shadow only'
write(base/'registry.json',registry);write(base/'fixture-provenance.json',provenance)
contract=copy.deepcopy(old['motion_error_contract']);development=set(contract['development_recording_sha256'])
assert len(development)==1264
ledger=json.loads((P/'retained-artifacts.json').read_text());assert ledger['status']=='VERIFIED' and ledger['raw_count']==16
for item in ledger['raw_recordings']:
    assert sha(item['path'])==item['sha256'];development.add(item['sha256'])
assert len(development)==1280
contract.update(anticipated_gap_control_case_id='anticipatory_gap_control',body_lead_control_case_id='lead_retention_control',
    development_recording_sha256=sorted(development),model_identity=identity,model_configuration=model_config(cfg),
    calibration='Prospective body-occupied plus selected-lane radar association using existing rectangular dimensions. Same actor15/own6–13 domain, unchanged error/physical/source/first-command/count/horizon/uncertainty/comfort/scoring gates. Ten original controls remain; exact default actor9 heavy scene additionally requires native body-overlap association in qualified executed continuation. All1280consumed recordings excluded.',
    scope='Motion-model qualification only; enabled driving and full B05 remain separate.')
assert contract['domain']==prior['domain'] and contract['policy']==old['motion_error_contract']['policy']
assert digest(contract['policy'])==contract['prospective_policy_sha256']
assert contract['minimum_future_points_per_cell']==1000 and contract['minimum_horizon_s']==8.
paths=subprocess.check_output(['git','ls-files','-z'],cwd=C,text=True).split('\0')
ext={'.c','.py','.cs','.meta','.yml','.yaml','.sh','.unity','.prefab','.shader','.hlsl','.cginc','.asmdef'}
pins={str(C/p):sha(C/p) for p in paths if p and (C/p).is_file() and Path(p).suffix in ext and not p.startswith('data/reports/')}
for p in [*C.glob('behavior/_actor_motion_native*.so'),C/'behavior/actor_motion_build.json']:pins[str(p)]=sha(p)
for e in json.loads((D/'artifacts/native-source-audit.json').read_text())['files']:
    p=Path(e['path']);assert sha(p)==e['sha256'];pins[str(p)]=e['sha256']
checkpoint=Path(old['checkpoint']);assert sha(checkpoint)==old['source_sha256'][str(checkpoint)];pins[str(checkpoint)]=sha(checkpoint)
player=D/'artifacts/private-player/AVSimulation.app';backup=D/'artifacts/frozen-private-player-backup/AVSimulation.app'
for root in [base/'assets',base/'tracks',player,backup]:
    for p in root.rglob('*'):
        if p.is_file():pins[str(p)]=sha(p)
helpers=['prepare_domain.py','ssd_native_capture.py','test_ssd_capture_contract.py','assess_holdout.py',
    'check_model_cell.py','finish_model_checks.py','anticipated_gap_coverage.py','test_anticipated_gap_coverage.py',
    'audit_anticipation.py','body_lead_coverage.py','test_body_lead_coverage.py','audit_body_lead.py',
    'preparation-guards-r1.log','body-lead-coverage-checks-r2.log','native-editmode-r2.xml',
    'artifacts/private-player-copy-receipt.json','artifacts/native-source-audit.json',
    'artifacts/ssd-capture-setup-receipt.json','artifacts/ssd-capture-budget-20261213.json',
    'external-capture-destination-20261213.json']
for p in [*(D/n for n in helpers),base/'registry.json',base/'fixture-provenance.json',Path(str(player)+'.stamp'),Path(str(backup)+'.stamp')]:pins[str(p)]=sha(p)
cells=[dict(id=regime+'_'+case['id'],case=case,regime=regime,duration_s=case['duration_s'],assets=assets[case['id']]) for regime in ['awake','asleep'] for case in cases]
seconds=sum(c['duration_s'] for c in cells);assert len(cells)==12 and seconds==1320
root=Path(json.loads((D/'external-capture-destination-20261213.json').read_text())['recording_output_root'])/'holdout-body-lead-c23'
rate=5600000;require_space(storage_snapshot(root),seconds*rate)
head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=C,text=True).strip();assert head==local['requested_commit']
assert subprocess.check_output(['git','rev-parse','HEAD:unity/AVSimulation'],cwd=C,text=True).strip()==Path(str(player)+'.stamp').read_text().strip()
plan=dict(schema_version='exit_motion_independent_holdout_plan_v1',created_at=now().isoformat(),baseline_head=head,
    purpose='Fresh body-occupied lead association qualification; same original gates and ten controls plus exact heavy-scene coverage',
    qualifying_full_milestone=False,player=str(player),checkpoint=str(checkpoint),registry=registry,registry_path=str(base/'registry.json'),
    cells=cells,source_sha256=pins,motion_error_contract=contract,capture_root=str(root),
    storage_budget=dict(reserve_bytes=15*2**30,reserved_allocation_rate_bytes_per_sim_second=rate,
        per_cell_reservation_bytes={c['id']:c['duration_s']*rate for c in cells},total_output_reservation_bytes=seconds*rate),
    additional_coverage='Original ten cells retain actor15 and fast actor/braking/ordinary/anticipatory coverage. Additional exact default heavy scene retains actor9 dynamics and requires fresh native old-lane lead while the body straddles the divider in >=2 qualified executed-continuation epochs spanning>=0.5s. No error filtering.',
    policy='Stop on first failure; no unchanged native retry, gate relaxation, implicit build, overlapping heavy acquisition work or protected-job displacement. All twelve model checks and exact-head CI PASS precede enabled driving.')
write(base/'plan.json',plan);entries=[]
for original,expected in pins.items():
    p=Path(original);target=base/'frozen-source-bundle'/str(p).lstrip('/');target.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['/bin/cp','-c',str(p),str(target)],check=True)
    assert sha(target)==expected and p.stat().st_ino!=target.stat().st_ino
    entries.append(dict(original=original,frozen=str(target),sha256=expected))
write(base/'frozen-source-bundle-manifest.json',dict(entries=entries,all_expected_sha256_verified=True))
write(D/'domain-preparation-receipt.json',dict(status='FROZEN_BEFORE_CAPTURE',plan=str(base/'plan.json'),
    plan_sha256=sha(base/'plan.json'),source_pins=len(pins),domain=contract['domain'],error_and_physical_numeric_gates_unchanged=True,
    excluded_recordings=len(development),native_captures=0))
print(json.dumps(dict(status='FROZEN',cells=12,seconds=seconds,source_pins=len(pins),excluded=len(development))))
