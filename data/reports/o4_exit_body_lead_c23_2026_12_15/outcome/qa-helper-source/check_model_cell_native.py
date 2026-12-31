"""Incremental read-only check using the frozen qualification functions.

This allows stopping before more acquisition after a failed cell. The complete
six-cell qualifier remains authoritative and runs independently afterward.
"""
from pathlib import Path
import json
import sys
import socket

D=Path(__file__).resolve().parent
C=D/'repo'
sys.path.insert(0,str(C))
from behavior.coordinated_assessment import ErrorEnvelope
from behavior.coordination_evidence import digest,model_config
from anticipated_gap_coverage import coverage as anticipated_coverage
from tools.coordination_qualification import select_source_domain,grade_errors,driver_source_failures,ordinary_gap_coverage

base=Path(sys.argv[1]).resolve()
name=sys.argv[2]
with socket.socket() as s:
    assert s.connect_ex(('127.0.0.1',8000))!=0,'No analysis during acquisition'
plan=json.loads((base/'plan.json').read_text())
contract=plan['motion_error_contract']
cell=next(c for c in plan['cells'] if c['id']==name)
receipt=json.loads((base/name/'receipt.json').read_text())
assert receipt['cell']==cell and receipt['acquisition_valid']
physical=json.loads((base/name/'assessment/report.json').read_text())
report=json.loads((base/name/'model-observation/report.json').read_text())
errors=json.loads((base/name/'model-observation/errors.json').read_text())
policy=ErrorEnvelope(**contract['policy'])
selected,frames=select_source_domain(report,errors,contract['domain'],policy)
violations=grade_errors(selected,policy)
contexts=report.get('producer_model_contexts',[])
context_valid=bool(contexts) and not report.get('missing_model_context_forecasts') and all(
    c['identity']==contract['model_identity'] and digest(model_config(c['configuration']))==contract['model_identity']['config_sha256']
    for c in contexts)
first=report['first_command_absolute_error'].get('maximum_abs')
horizon=max((e['horizon_s'] for e in selected),default=0)
checks=dict(physical_source_contract=physical['status']=='PASS' and not physical['failures'],
    native_body_truth_frame=report.get('truth_basis')=='native_body_position_in_source_bound_straight_root_chart',
    source_model_identity=context_valid,future_error_envelope=not violations,
    future_observation_count=len(selected)>=contract['minimum_future_points_per_cell'],
    future_horizon_coverage=horizon>=contract['minimum_horizon_s'],
    first_command_parity=first is not None and first<=1e-6,
    independent_recording=receipt['recordings'][0]['sha256'] not in contract['development_recording_sha256'])
checks['current_future_driver_source_parity']=not driver_source_failures(report,frames,contract['required_driver_desired_speed_schema'])
# Additional prospective coverage of the newly requested actor-speed band.
import h5py
qualified=[p for p in report['forecasts'] if p['frame'] in frames and p.get('scored_points',0)>0]
if cell['case']['id'] in ('lead_retention_control','native_body_lead_control'):
    from body_lead_coverage_measured_v3 import from_recording
    if cell['case']['id']=='native_body_lead_control':
        from native_body_lead_coverage import from_recording as native_coverage
        checks['native_occupied_old_lane_lead_retained']=native_coverage(receipt['recordings'][0]['path'],report,errors,frames)['pass_coverage']
    else:
        checks['native_occupied_old_lane_lead_retained']=from_recording(receipt['recordings'][0]['path'],report,frames)['pass_coverage']
    checks['exact_default_actor9_sources_exercised']=any(p['source_max_actor_desired_mps']>=9. for p in qualified)
else:
    checks['declared_actor15_sources_exercised']=any(p['source_max_actor_desired_mps']>=15. for p in qualified)
fast_source_times=[]
if cell['case']['id']=='braking_follow':
    with h5py.File(receipt['recordings'][0]['path'],'r') as f:
        for p in qualified:
            if max(f['vehicle/traffic_actor_speed_mps'][p['frame']])>=13.5:
                fast_source_times.append(p['source_time_s'])
    checks['actual_fast_actor_sources_exercised']=(len(fast_source_times)>=2 and max(fast_source_times)-min(fast_source_times)>=.5)
if cell['case']['id']==contract.get('ordinary_gap_control_case_id'):
    with h5py.File(receipt['recordings'][0]['path'],'r') as f:
        original_rows=[json.loads(x) for x in f['control/route_intent_json'][:]]
    extra=ordinary_gap_coverage(report,frames,original_rows)
    checks['ordinary_gap_control_exercised']=extra['pass_coverage']
if cell['case']['id']=='anticipatory_gap_control':
    with h5py.File(receipt['recordings'][0]['path'],'r') as f:
        original_rows=[json.loads(x) for x in f['control/route_intent_json'][:]]
    checks['anticipated_gap_preparation_exercised']=anticipated_coverage(report,frames,original_rows)['pass_coverage']
result=dict(cell=name,status='PASS' if all(checks.values()) else 'NOT_MET',checks=checks,
    failures=[k for k,v in checks.items() if not v],scored_future_points=len(selected),
    raw_future_points=len(errors),qualified_source_frames=len(frames),
    maximum_horizon_s=horizon,first_command_maximum_abs=first,
    envelope_violations=violations,full_six_case_qualification=False)
out=base/'incremental-checks-native'
out.mkdir(exist_ok=True)
with (out/(name+'.json')).open('x') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps(result,indent=2))
raise SystemExit(0 if all(checks.values()) else 3)
