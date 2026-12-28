from pathlib import Path
import json,sys,types
import h5py,numpy as np
D=Path(__file__).resolve().parent;C=(D/'repo').resolve();sys.path[:0]=[str(C),str(D)]
pkg=types.ModuleType('av_stack');pkg.__path__=[str(C/'av_stack')];sys.modules['av_stack']=pkg
from tools.exit_traffic import analyze,sha
from tools.exit_execution import recorded_network
from tools.response_prediction_validation import analyze as predict
from behavior.signal_program import KeepSignalProgram
from signal_evidence_v3 import assess_signals,assess_motion
base=Path(sys.argv[1]);name=sys.argv[2];plan=json.loads((base/'plan.json').read_text());cell=next(c for c in plan['cells'] if c['id']==name)
import ssd_native_capture_lensfix as capture
registration=json.loads((D/'evaluator-v3-registration.json').read_text())
assert sha(base/'plan.json')==registration['original_plan_sha256']
for path,expected in registration['supplemental_sha256'].items():assert sha(path)==expected
capture.check_source(plan)
acquired=base/name;out=acquired/'assessment-v3';out.mkdir(exist_ok=False);receipt=json.loads((acquired/'receipt.json').read_text());assert receipt['acquisition_valid'],receipt['failures']
record=Path(receipt['recordings'][0]['path']);assert sha(record)==receipt['recordings'][0]['sha256']
physical=analyze(record,case_id=cell['case']['id'],surface_path=Path(cell['assets']['native_manifest']).parent/'surface.json',regime=cell['regime'],output=out/'physical-assessment',registry_path=base/'registry.json')
model=predict(record,out/'prediction-assessment',cell['validation_case'],case_sha256=cell['validation_case_sha256'])
manifest=json.loads(Path(cell['signal_experiment_path']).read_text());program=KeepSignalProgram.parse(manifest['program'])
with h5py.File(record,'r') as f:
 network=recorded_network(f);frame=network.curves[network.topology.root_road_id].frame(0)
 own=(f['vehicle/position'][:]-frame.point)@frame.tangent
 times=np.array([json.loads(p)['physics_time_s'] for p in f['vehicle/physics_clock_json'][:]])
 frames=f['vehicle/unity_frame_count'][:]
 applied=[json.loads(p) if p.strip() else None for p in f['vehicle/ego_applied_indication_json'].asstr()[:]]
 observed=[json.loads(p) for p in f['vehicle/traffic_driver_response_observation_json'].asstr()[:]]
 enqueued=[json.loads(p) for p in f['vehicle/control_client_events_json'].asstr()[:]]
 native=[json.loads(p) for p in f['vehicle/command_trace_events_json'].asstr()[:]]
 if 'control_trace/tail_unity_json' in f:native += [json.loads(p) for p in f['control_trace/tail_unity_json'].asstr()[:]]
 if 'control_trace/tail_client_json' in f:enqueued += [json.loads(p) for p in f['control_trace/tail_client_json'].asstr()[:]]
 signal=assess_signals(times=times,frames=frames,applied=applied,rendered=observed,enqueued=enqueued,native_events=native,program=program,
   experiment_sha256=cell['signal_experiment_sha256'],case_id=manifest['case_id'])
 report=json.loads((out/'prediction-assessment/report.json').read_text())
 mechanism=assess_motion(times=times,own_station=own,speed=f['vehicle/traffic_actor_speed_mps'][:,:3],station=f['vehicle/traffic_actor_station_m'][:,:3],
   desired=f['vehicle/traffic_actor_desired_speed_mps'][:,:3],counts=f['vehicle/traffic_actor_count'][:],
   observations=f['vehicle/traffic_driver_response_observation_json'].asstr()[:],audits=f['vehicle/traffic_driver_response_audit_json'].asstr()[:],
   frames=frames,mode=cell['case']['mode'],role=cell['case']['initial_relative_role'],signal_report=signal,forecasts=report['forecasts'],applied=applied)
result=dict(evaluator_revision=3,registration_sha256=sha(D/'evaluator-v3-registration.json'),original_v2_assessment_preserved=(acquired/'design-report.json').exists(),status='PASS' if all(x['status']=='PASS' for x in (physical,model,signal,mechanism)) else 'NOT_MET',
 original_physical_status=physical['status'],original_physical_failures=physical['failures'],model=model,signal=signal,mechanism=mechanism,
 recording_sha256=sha(record),purpose='selective_actual_command_signal_only_response_prediction_design',
 new_exit_authority=False,independent_qualification_credit=False,qualifying_full_milestone=False)
with (out/'design-report.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps(result,allow_nan=False));raise SystemExit(0 if result['status']=='PASS' else 3)
