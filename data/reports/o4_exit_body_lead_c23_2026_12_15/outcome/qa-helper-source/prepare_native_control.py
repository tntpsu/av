"""Retain the unmet dense-scene extra coverage and add a distinct positive."""
from pathlib import Path
import copy,json,sys,types,subprocess
import yaml
D=Path(__file__).resolve().parent;C=(D/'repo').resolve();W=D.parent
sys.path[:0]=[str(C),str(D)]
pkg=types.ModuleType('av_stack');pkg.__path__=[str(C/'av_stack')];sys.modules['av_stack']=pkg
from av_stack.config import load_config
from behavior.coordination_evidence import model_identity
from tools.export_connected_drive import export
from ssd_native_capture import sha,write,now,storage_snapshot,require_space
OLD=D/'artifacts/holdout-body-lead-c23';old=json.loads((OLD/'plan.json').read_text())
for p,h in old['source_sha256'].items():assert sha(p)==h,p
failure=OLD/'incremental-checks-v2/awake_lead_retention_control.json';r=json.loads(failure.read_text())
assert r['failures']==['native_occupied_old_lane_lead_retained'] and not r['envelope_violations']
assert all(v for k,v in r['checks'].items() if k!='native_occupied_old_lane_lead_retained')
assert '28 passed' in (D/'measured-lead-lineage-checks.log').read_text()
ADD=D/'artifacts/holdout-body-lead-c23-native';B=D/'artifacts/holdout-body-lead-c23-final'
ADD.mkdir(exist_ok=False);B.mkdir(exist_ok=False)
track=yaml.safe_load((C/'tracks/exits/o4_heavy_exit.yml').read_text())
actors=[copy.deepcopy(track['traffic_actors'][i]) for i in [12,20]]
actors[0]['start_distance_m']=440.;actors[1]['start_distance_m']=540.
rear=copy.deepcopy(track['traffic_actors'][8]);rear['start_distance_m']=230.;actors.append(rear)
track['traffic_actors']=actors;track['name']='native_body_lead_control_c23'
path=ADD/'native_body_lead_control.yml';path.write_text(yaml.safe_dump(track,sort_keys=False))
case=dict(id='native_body_lead_control',track=str(path),duration_s=90,expected='exit',physical_case='traffic_exit',
    requested=True,yield_behind=True,level='risk3',request_station_m=0.,require_ego_response=True,
    families=['source_bound_visible_body_overlap_lead'],roles=dict(origin_lane=1,target_lane=2,leader_actor_index=0))
assets=export(path,C/'tests/fixtures/o4_junction_mounted_surface_spec.yml',ADD/'assets',requested=True,request_station_m=0.)
p=Path(assets['overlay']);cfg=yaml.safe_load(p.read_text());cfg['behavior']['route_intent'].update(yield_behind=True,coordination_mode='shadow');p.write_text(yaml.safe_dump(cfg,sort_keys=False))
assert model_identity(load_config(p))==old['motion_error_contract']['model_identity']
registry=copy.deepcopy(old['registry']);registry['cases']=[case]
assert registry['levels']['risk3']['actor_count']==3
registry['purpose']='Distinct three-actor visible old-lead association control. Does not replace the exact 24-actor dense scene or enabled traffic exit.'
write(ADD/'registry.json',registry)
contract=copy.deepcopy(old['motion_error_contract']);contract['body_lead_control_case_id']='native_body_lead_control'
cells=[dict(id=regime+'_'+case['id'],case=case,regime=regime,duration_s=90,assets=assets) for regime in ['awake','asleep']]
pins=dict(old['source_sha256'])
for p in (ADD/'assets').rglob('*'):
    if p.is_file():pins[str(p)]=sha(p)
helpers=['prepare_native_control.py','finish_native_controls.py','acquisition_lineage.py','test_acquisition_lineage.py',
    'qualify_with_lineage.py','body_lead_coverage_measured_v3.py','native_body_lead_coverage.py','test_native_body_lead_coverage.py','native-body-coverage-checks.log','check_model_cell_native.py','audit_native_body_lead.py',
    'test_measured_lead_geometry.py','audit_retained_fast_coverage.py','test_retained_fast_coverage.py',
    'measured-lead-lineage-checks.log','geometry-grader-registration.json','retained-fast-coverage-registration.json']
for p in [path,ADD/'registry.json',*(D/n for n in helpers)]:pins[str(p)]=sha(p)
rate=5600000;require_space(storage_snapshot(Path(old['capture_root'])),1500*rate)
add=dict(schema_version=old['schema_version'],created_at=now().isoformat(),baseline_head=old['baseline_head'],
    purpose='New prospective visible-body-overlap positive; no unchanged native acquired cell repeated',qualifying_full_milestone=False,
    player=old['player'],checkpoint=old['checkpoint'],registry=registry,registry_path=str(ADD/'registry.json'),cells=cells,source_sha256=pins,
    motion_error_contract=contract,capture_root=str(Path(old['capture_root']).parent/'holdout-body-lead-c23-native'),
    storage_budget=dict(reserve_bytes=15*2**30,reserved_allocation_rate_bytes_per_sim_second=rate,
        per_cell_reservation_bytes={c['id']:90*rate for c in cells},total_output_reservation_bytes=180*rate),
    additional_coverage='Native sensor-time old-lane association must persist over>=0.5s and>=2 distinct fresh native epochs during actual overlap. Every native witness must be bracketed by scored future points of>=2 qualified executed forecasts, all future errors graded unchanged. The original source-start-based coverage remains NOT_MET. All original twelve traffic/model controls and every numerical/physical/source/scoring gate are retained.',
    policy='Retain exact dense controls and original extra NOT_MET; require two new positives. No source/error filtering, implicit build, native retry or gate relaxation.')
write(ADD/'plan.json',add)
retained=dict(original_plan=str(OLD/'plan.json'),original_plan_sha256=sha(OLD/'plan.json'),
    original_exception=str(D/'awake_lead_retention_control-model-check.log'),
    failed_incremental=str(failure),failed_incremental_sha256=sha(failure),
    original_extra_verdict='NOT_MET native_occupied_old_lane_lead_retained',base_physical_model_checks='PASS6419qualifiedfuturepoints/zero violations',
    observed_reason='Lane-index diagnostic is authored metadata (-1 for metre-offset actors), while measured target offset is source-bound geometry. In the exact dense scene only source898 is fresh and inside the unchanged12-degree cone; source920 is already outside. It cannot supply two qualifying fresh epochs over0.5s. Preserve that unmet extra requirement, no native repeat.',
    correction='Map the measured candidate road offset into the original lane geometry. Add two independently registered two-actor controls at440/540m, same original road and actor9 desired-speed/IDM response. The original dense model arms and enabled24-actor failure remain separate; same0.5s/count/freshness/visibility/numerical gates.',
    supplemental_plan=str(ADD/'plan.json'),supplemental_plan_sha256=sha(ADD/'plan.json'),required_positive_binding='native_body_lead_control')
retired=OLD.parent/'holdout-body-lead-c23-visibility/awake_body_lead_visibility_control'
retired_report=retired/'assessment/report.json';retired_receipt=retired/'receipt.json'
retired_result=json.loads(retired_report.read_text());assert retired_result['status']=='NOT_MET'
assert set(retired_result['failures'])=={'flowing_front_and_rear_traffic_not_exercised','follower_response_to_ego_not_exercised'}
retained['retired_two_actor_control']=dict(report=str(retired_report),report_sha256=sha(retired_report),receipt=str(retired_receipt),receipt_sha256=sha(retired_receipt),status='NOT_MET',failures=retired_result['failures'],asleep_arm='UNRUN; prospectively retired because no rear actor exists; never repeated',qualification_credit=False)
retained['correction']='Keep failed two-car control unqualified. Add a new third own-lane rear actor at230m, same desired9/IDM, to exercise original front/rear and ego-leader coverage. Observe the short sensor transient on native epochs with>=2 qualified complete forecasts supporting each epoch, rather than requiring periodic observer starts inside it. Same0.5s/count/freshness/visibility and all original traffic/model/error/physical numeric gates. Original twelve controls remain mandatory.'
write(D/'native-control-registration.json',dict(created_at=now().isoformat(),**retained))
combined_registry=copy.deepcopy(old['registry']);combined_registry['cases'].append(case);write(B/'registry.json',combined_registry)
allcells=old['cells']+cells
for root,cc in [(OLD,old['cells']),(ADD,cells)]:
    for c in cc:(B/c['id']).symlink_to(root/c['id'],target_is_directory=True)
combinedpins=dict(pins)
for p in [OLD/'plan.json',ADD/'plan.json',D/'native-control-registration.json',B/'registry.json',failure,retired_report,retired_receipt]:combinedpins[str(p)]=sha(p)
lineage={c['id']:dict(plan=str(root/'plan.json'),plan_sha256=sha(root/'plan.json')) for root,cc in [(OLD,old['cells']),(ADD,cells)] for c in cc}
combined=dict(schema_version='exit_motion_composite_holdout_plan_v1',created_at=now().isoformat(),baseline_head=old['baseline_head'],
    purpose='Original twelve model controls plus two distinct source-bound native-time lead positives',qualifying_full_milestone=False,
    player=old['player'],checkpoint=old['checkpoint'],registry=combined_registry,registry_path=str(B/'registry.json'),cells=allcells,
    source_sha256=combinedpins,motion_error_contract=contract,capture_root=str(Path(old['capture_root']).parent),
    acquisition_lineage=lineage,retained_original_coverage_failure=retained,
    storage_budget=dict(reserve_bytes=15*2**30,reserved_allocation_rate_bytes_per_sim_second=rate,
        per_cell_reservation_bytes={c['id']:c['duration_s']*rate for c in allcells},total_output_reservation_bytes=1500*rate),
    additional_coverage=add['additional_coverage'],policy='Each drive must match its actual immutable pre-acquisition parent and admission hash. Every original physical/model/error/numerical/source gate retained. Original extra failure retained, new positive coverage mandatory. Stop on any other failure; never repeat acquired cells.')
assert len(allcells)==14 and sum(c['duration_s'] for c in allcells)==1500
write(B/'plan.json',combined);entries=[]
for original,h in combinedpins.items():
    p=Path(original);assert sha(p)==h
    target=B/'frozen-source-bundle'/str(p).lstrip('/');target.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['/bin/cp','-c',str(p),str(target)],check=True);assert sha(target)==h and p.stat().st_ino!=target.stat().st_ino
    entries.append(dict(original=original,frozen=str(target),sha256=h))
write(B/'frozen-source-bundle-manifest.json',dict(entries=entries,all_expected_sha256_verified=True))
print(json.dumps(dict(status='FROZEN_EXPANSION',cells=14,retained=6,unacquired=8,pins=len(combinedpins),unchanged_numeric_gates=True)))
