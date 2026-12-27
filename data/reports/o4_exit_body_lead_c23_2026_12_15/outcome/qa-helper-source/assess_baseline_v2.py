"""Original whole-drive gates plus already registered B05 causal addenda."""
from pathlib import Path
import json,math,socket,subprocess,sys,types
import h5py,numpy as np
D=Path(__file__).resolve().parent;C=D/'repo';sys.path.insert(0,str(C));sys.path.insert(0,str(D))
pkg=types.ModuleType('av_stack');pkg.__path__=[str(C/'av_stack')];sys.modules.setdefault('av_stack',pkg)
from tools.exit_traffic import analyze as whole_drive,clean
from tools.exit_execution import analyze_exit_execution
from tools.coordination_replay import replay_commit
from tools.lane_change_analysis import decision_events,decision_contract,tracking_overhead
from confirmation_evidence import confirmation_evidence
from ssd_native_capture import sha,check_source

def late_case(recording,cell,surface,output):
    # Same active-exit branch and numeric gates as the original Dec8 frozen
    # qualification grader. A no-traffic late request has no density contract.
    from tools.drive_summary_core import analyze_recording_summary
    from tools.debug_visualizer.backend.invariant_lint import lint_path
    from tools.cadence_pattern import recording_cadence
    from tools.camera_clock import direct_physics_clock
    from tools.command_clock import analyze_command_clock
    from tools.camera_lane_feedback import analyze_camera_lane_feedback
    output.mkdir(exist_ok=False)
    summary=analyze_recording_summary(recording);lint=lint_path(recording,summary=summary);cadence=recording_cadence(recording);failures=[]
    with h5py.File(recording,'r') as f:
        physical=analyze_exit_execution(f,case=cell['case']['physical_case'],surface_path=surface);failures+=physical['failures']
        commands=analyze_command_clock(f);overhead=tracking_overhead(f);decision=decision_contract(f);camera=analyze_camera_lane_feedback(f)
        metadata=json.loads(f.attrs['metadata']);collisions=int(np.count_nonzero(f['vehicle/lead_collision_detected'][:]>0.5))
        for stream,field in [('camera','camera/frame_ids'),('vehicle','vehicle/unity_frame_count')]:
            clock=direct_physics_clock(f,stream)
            if not clock['supported'] or any(clock.get(k,0)!=len(f[field]) for k in ('metadata_valid_frames','monotonic_valid_frames','pose_supported_frames','observed_valid_frames')):failures.append(stream+'_direct_physics_clock')
    if lint['summary']['FAIL']:failures.append('recording_lint:'+str(lint['summary']['fail_ids']))
    if any(not math.isfinite(x) or x<95 for x in summary['layer_scores'].values()):failures.append('scored_layer_below95')
    quality=summary['perception_quality']
    if quality['lane_pair_delivery_rate']<99 or quality['lane_accuracy']['status']!='measured' or (quality['lane_accuracy'].get('coverage_pct') or 0)<95:failures.append('perception_delivery_or_measured_coverage')
    if collisions or summary['executive_summary']['emergency_stops']:failures.append('collision_or_emergency_stop')
    if cadence['render_state']!=('vsync-locked' if cell['regime']=='awake' else 'free-running'):failures.append('display_regime')
    if metadata.get('segmentation_checkpoint_loaded') is not True or metadata.get('segmentation_checkpoint_sha256')!='0f248764299ab5b65d5db8b0acb3d07d88929d67bba312ac2cce3af1a641c261' or metadata.get('segmentation_checkpoint_architecture')!='segnet_rgb_refine_v1':failures.append('frozen_loaded_model')
    if not commands['pass_metadata_gate']:failures.append('command_clock_contract')
    if overhead['status'] not in ('ok','absent') or (overhead['changes'] and (not math.isfinite(overhead['max_rho_measured']) or overhead['max_rho_measured']>overhead['rho_planner']+1e-9)):failures.append('tracking_reserve_exceeded')
    if camera['failures'] or camera['moving_available_pct'] is None or camera['moving_available_pct']<99:failures.append('native_moving_camera_availability_or_contract')
    if decision.get('violations'):failures.append('lane_change_decision_contract')
    report=dict(status='NOT_MET' if failures else 'PASS',failures=failures,physical=physical,layers=summary['layer_scores'],decision=decision,clocks=commands['summary'],case=cell['case']['id'])
    for name,value in [('summary',summary),('lint',lint),('report',report)]:
        (output/(name+'.json')).write_text(json.dumps(clean(value),indent=2,allow_nan=False)+'\n')
    return report

def main(base,name):
    with socket.socket() as s:assert s.connect_ex(('127.0.0.1',8000))!=0,'No grading during acquisition'
    plan=json.loads((base/'plan.json').read_text());check_source(plan);out=base/name;receipt=json.loads((out/'receipt.json').read_text());assert receipt['acquisition_valid'] and not receipt['failures']
    cell=receipt['cell'];case=cell['case'];recording=Path(receipt['recordings'][0]['path']);assert sha(recording)==receipt['recordings'][0]['sha256'];surface=Path(cell['assets']['native_manifest']).parent/'surface.json'
    if case['id'] in ('fast_rear_future_unsafe','follower_limited_yield','post_commit_recovery'):
        manifest=dict(recording=receipt['recordings'][0],case_id=case['id'],regime=cell['regime'],family=case['id'],roles=case['roles'],track_sha256=sha(C/case['track']),diagnostic_only=False)
        for key,p in dict(registry=base/'registry.json',surface=surface,acquisition_receipt=out/'receipt.json',capture_plan=base/'plan.json',storage_admission=out/'storage-admission.json',model_qualification=Path(plan['model_qualification'])).items():manifest[key]=dict(path=str(p),sha256=sha(p))
        path=out/'causal-manifest.json';encoded=json.dumps(manifest,indent=2)+'\n'
        if path.exists():assert path.read_text()==encoded, 'Original input manifest differs'
        else:path.write_text(encoded)
        with (out/'causal-grade-v2.log').open('x') as log:
            result=subprocess.run([sys.executable,'-B',str(D/'causal_grader_v2.py'),str(path),'--output',str(out/'causal-assessment-v2')],stdout=log,stderr=subprocess.STDOUT)
        report=json.loads((out/'causal-assessment-v2/whole-drive/report.json').read_text())
        causal_path=out/'causal-assessment-v2/causal-report.json'
        if causal_path.exists():
            causal=json.loads(causal_path.read_text())
            for fail in causal['failures']:
                if fail not in report['failures']:report['failures'].append(fail)
        else:report['failures'].append('causal_evaluation_incomplete')
        if result.returncode not in (0,3):report['failures'].append('causal_evaluator_error')
    elif case['id']=='late_request':report=late_case(recording,cell,surface,out/'whole-drive')
    else:report=whole_drive(recording,case_id=case['id'],surface_path=surface,regime=cell['regime'],output=out/'whole-drive',registry_path=base/'registry.json')
    audits=[]
    with h5py.File(recording,'r') as f:
        rows=[json.loads(x) for x in f['control/route_intent_json'][:]];cfg=json.loads(f['meta/runtime_config_json'][0])
        for event in decision_events(f):
            if event['kind']!='commit':continue
            d=rows[event['frame']].get('coordination_decision',{})
            if d.get('result')=='unavailable' or not d:continue  # Explicit original-owner parity.
            try:
                timing=replay_commit(f,event,rows);assert timing is not None
                gap=confirmation_evidence(rows,event['frame'],event['to'],cfg['behavior']['lane_change']['confirm_s'])
                audits.append(dict(frame=event['frame'],full_replay_s=timing,current_gap_confirmation=gap))
            except Exception as error:report['failures'].append('coordinated_commit_replay:'+str(error))
    report.update(status='NOT_MET' if report['failures'] else 'PASS',supported_coordinated_commit_audits=audits,
        evidence_scope=case.get('evidence_scope','targeted B05 design on current qualified motion domain'),full_b05_complete=False)
    (out/'assessment-v2').mkdir(exist_ok=True);(out/'assessment-v2/report.json').write_text(json.dumps(clean(report),indent=2,allow_nan=False)+'\n')
    check_source(plan);print('BASELINE_GRADE',name,report['status'],report['failures'],flush=True)
    return 0 if report['status']=='PASS' else 3

if __name__=='__main__':raise SystemExit(main(Path(sys.argv[1]).resolve(),sys.argv[2]))
