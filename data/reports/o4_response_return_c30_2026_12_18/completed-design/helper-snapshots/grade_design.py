"""Grade the complete registered C30 drive with the frozen independent reader."""
from pathlib import Path
import json
import sys
import types

D = Path(__file__).resolve().parent
C = (D / 'grader-repo').resolve()
sys.path[:0] = [str(C), str(D)]
pkg = types.ModuleType('av_stack')
pkg.__path__ = [str(C / 'av_stack')]
sys.modules['av_stack'] = pkg

import h5py
import numpy as np
from tools.exit_traffic import analyze, sha
from tools.exit_execution import recorded_network
from tools.response_prediction_validation import analyze as predict
from tools.physical_returns import analyze_returns
from behavior.signal_program import DepartureSignalProgram
from signal_evidence import assess_signals
from departure_evidence import assess
import ssd_native_capture_lensfix as capture
from grading_registration import check_registration


def return_counts(case, proof):
    failures = []
    if proof['status'] != 'PASS':
        failures.append('independent_physical_purpose_audit_not_met')
    if len(proof['accepted']) != case['expected_purpose_returns']:
        failures.append('registered_physical_return_count')
    if len(proof['declined']) != case['expected_late_refusals']:
        failures.append('registered_late_refusal_count')
    return dict(status='NOT_MET' if failures else 'PASS', failures=failures,
                physical=proof, independent_qualification_credit=False)


def signal_end(case, pin, mechanism, proof, times):
    if case['return_expectation'] == 'return':
        if proof['status'] != 'PASS' or len(proof['accepted']) != 1:
            raise ValueError('Actual independently verified purpose source required for cancellation')
        return proof['accepted'][0]['source_time_s']
    if case['expected_commits'] == 1:
        frame = mechanism['completion_frame']
        if frame is None:
            raise ValueError('Ordinary completed path source required for cancellation')
        return float(times[frame])
    return pin['signal_end_time_s']


def prediction_assessment(record, output, cell):
    """Retain a prerequisite failure as failure, with no invented observations."""
    try:
        model = predict(record, output, cell['validation_case'],
                        case_sha256=cell['validation_case_sha256'])
    except ValueError as error:
        return dict(status='NOT_MET', evaluation_complete=False,
            failures=['response_validation_prerequisite_or_contract'], error=str(error),
            independent_qualification_credit=False), []
    report = json.loads((output / 'report.json').read_text())
    return model, report['forecasts']


def main(base, name):
    registration = check_registration(base)
    plan = json.loads((base / 'plan.json').read_text())
    cell = next(c for c in plan['cells'] if c['id'] == name)
    capture.check_source(plan)
    acquired = base / name
    out = D / 'assessments' / name
    out.mkdir(parents=True, exist_ok=False)
    receipt = json.loads((acquired / 'receipt.json').read_text())
    assert receipt['acquisition_valid'], receipt['failures']
    assert len(receipt['recordings']) == 1
    record = Path(receipt['recordings'][0]['path'])
    assert sha(record) == receipt['recordings'][0]['sha256']
    physical = analyze(record, case_id=cell['case']['id'],
        surface_path=Path(cell['assets']['native_manifest']).parent / 'surface.json',
        regime=cell['regime'], output=out / 'physical-assessment', registry_path=base / 'registry.json')
    model, forecasts = prediction_assessment(record, out / 'prediction-assessment', cell)
    pin = json.loads(Path(cell['experiment_path']).read_text())
    with h5py.File(record, 'r') as f:
        proof = analyze_returns(f)
        purpose = return_counts(cell['case'], proof)
        network = recorded_network(f)
        frame = network.curves[network.topology.root_road_id].frame(0)
        position = f['vehicle/position'][:]
        offset = (position - frame.point) @ frame.right
        own_station = (position - frame.point) @ frame.tangent
        times = np.array([json.loads(p)['physics_time_s'] for p in f['vehicle/physics_clock_json'][:]])
        frames = f['vehicle/unity_frame_count'][:]
        applied = [json.loads(p) if p.strip() else None for p in f['vehicle/ego_applied_indication_json'].asstr()[:]]
        observations = f['vehicle/traffic_driver_response_observation_json'].asstr()[:]
        rendered = [json.loads(p) for p in observations]
        enqueued = [json.loads(p) for p in f['vehicle/control_client_events_json'].asstr()[:]]
        native = [json.loads(p) for p in f['vehicle/command_trace_events_json'].asstr()[:]]
        for field, target in [('control_trace/tail_unity_json', native), ('control_trace/tail_client_json', enqueued)]:
            if field in f:
                target += [json.loads(p) for p in f[field].asstr()[:]]
        rows = [json.loads(p) for p in f['control/route_intent_json'].asstr()[:]]
        monitor = [json.loads(p) if p.strip() else None for p in f['vehicle/response_departure_experiment_json'].asstr()[:]]
        mechanism = assess(times=times, frames=frames, speed=f['vehicle/speed'][:],
            actor_speed=f['vehicle/traffic_actor_speed_mps'][:, :3],
            actor_station=f['vehicle/traffic_actor_station_m'][:, :3], own_station=own_station,
            own_offset=offset, counts=f['vehicle/traffic_actor_count'][:], receipts=monitor, pin=pin,
            manifest_sha=cell['experiment_sha256'], case=cell['case'], rows=rows, forecasts=forecasts,
            observations=observations, audits=f['vehicle/traffic_driver_response_audit_json'].asstr()[:],
            native_events=native, client_events=enqueued)
        try:
            end = signal_end(cell['case'], pin, mechanism, proof, times)
            program = DepartureSignalProgram(3, 1, 2, ((pin['signal_start_time_s'], 2), (end, -1)), 210.)
            signal = assess_signals(times=times, frames=frames, applied=applied, rendered=rendered,
                enqueued=enqueued, native_events=native, program=program,
                experiment_sha256=cell['experiment_sha256'], case_id=pin['case_id'],
                expected_owner='independent_monitored_departure_development')
        except ValueError as error:
            signal = dict(status='NOT_MET', failures=[str(error)])
    gates = (physical, model, signal, mechanism, purpose)
    result = dict(status='PASS' if all(x['status'] == 'PASS' for x in gates) else 'NOT_MET',
        original_physical_status=physical['status'], original_physical_failures=physical['failures'],
        model=model, signal=signal, mechanism=mechanism, purpose_return=purpose,
        recording_sha256=sha(record), purpose='selective_actual_return_response_prediction_design',
        new_exit_authority=False, independent_qualification_credit=False, qualifying_full_milestone=False,
        grading_provenance=dict(runtime_head=plan['head_sha'], grader_head=registration['grader_head_sha'],
            corrected_grading_registration=str(D / 'grading-plan.json'),
            corrected_grading_registration_sha256=capture.sha(D / 'grading-plan.json'),
            original_acquisition_plan=str(base / 'plan.json'),
            original_acquisition_plan_sha256=registration['acquisition_plan_sha256'],
            original_assessment_preserved=True))
    capture.write(out / 'design-report.json', result)
    print(json.dumps(result, allow_nan=False))
    return 0 if result['status'] == 'PASS' else 3


if __name__ == '__main__':
    raise SystemExit(main(Path(sys.argv[1]).resolve(), sys.argv[2]))
