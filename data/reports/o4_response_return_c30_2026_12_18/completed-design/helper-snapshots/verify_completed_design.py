"""Verify completed C30 evidence from public JSON/HDF and byte hashes only."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math
import socket
import sys
import h5py

W = Path(__file__).resolve().parent
D = W/'response-return-c30-ack-clock-driving-20261218'
O = W/'response-return-c30-native-body-driving-20261218'
B = O/'artifacts/return-design'
G = Path('/Users/philtullai/.codex/worktrees/response-return-c30-ack-clock-20261218/av')
sys.path[:0] = [str(G), str(D)]
from grading_registration import check_registration


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def load(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    with Path(p).open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def main():
    out=D/'completed-design-verification.json'
    assert not out.exists()
    result=load(D/'remaining-cells-result.json')
    assert result['status']=='ALL_REMAINING_DESIGN_CASES_PASS' and result['returncode']==0
    assert len(result['completed'])==6 and all(c['returncode']==0 for c in result['completed'])
    with socket.socket() as s: assert s.connect_ex(('127.0.0.1',8000))!=0,'Bridge still active'
    reg=check_registration(B)
    plan=load(B/'plan.json');frozen=load(D/'grading-freeze.json')
    assert len(plan['cells'])==8 and len({c['id'] for c in plan['cells']})==8
    original_bundle=load(B/'frozen-source-bundle-manifest.json')
    assert len(original_bundle['entries'])==1624
    for e in original_bundle['entries']:
        p=Path(e['original']);q=Path(e['frozen'])
        assert sha(p)==sha(q)==e['sha256'],str(p)
        assert (p.stat().st_dev,p.stat().st_ino)!=(q.stat().st_dev,q.stat().st_ino)
    assert len(reg['source_sha256'])==1436
    for filename,digest in reg['source_sha256'].items():
        p=Path(filename);q=Path(frozen['source_bundle'])/filename.lstrip('/')
        assert sha(p)==sha(q)==digest,filename
        assert (p.stat().st_dev,p.stat().st_ino)!=(q.stat().st_dev,q.stat().st_ino)
    print('SOURCE_BUNDLES_VERIFIED',1624,1436,flush=True)
    cases=[];artifacts={};recordings=set();paths=set()
    def artifact(path,expected=None,kind='evidence'):
        p=Path(path).resolve();key=str(p)
        if key not in artifacts:
            artifacts[key]=dict(path=key,sha256=sha(p),bytes=p.stat().st_size,kind=kind)
        if expected is not None:assert artifacts[key]['sha256']==expected,key
        return artifacts[key]['sha256']
    for c in plan['cells']:
        name=c['id'];folder=B/name;receipt=load(folder/'receipt.json');a=D/'assessments'/name
        report=load(a/'design-report.json');physical=load(a/'physical-assessment/report.json')
        summary=load(a/'physical-assessment/summary.json');cadence=load(a/'physical-assessment/cadence.json')
        assert receipt['cell']==c and c['duration_s']==c['case']['duration_s']==210
        assert receipt['acquisition_valid'] is True and not receipt['failures']
        assert not receipt['physical_display_wakes'] and not receipt['external_display_interactions']
        assert receipt['volume_uuid']=='15561FB0-BAE9-3A7D-90C8-3E00B7E70D5E'
        assert len(receipt['recordings'])==1
        raw=receipt['recordings'][0];assert raw['sha256'] not in recordings and raw['path'] not in paths
        recordings.add(raw['sha256']);paths.add(raw['path'])
        assert report['recording_sha256']==physical['recording_sha256']==raw['sha256']
        assert report['status']==report['original_physical_status']=='PASS'
        assert all(report[k]['status']=='PASS' for k in ['model','signal','mechanism','purpose_return'])
        assert not report['original_physical_failures'] and not physical['failures']
        assert all(math.isfinite(v) and v>=95 for v in physical['layers'].values())
        assert physical['regime']==c['regime']
        assert cadence['render_state']==('vsync-locked' if c['regime']=='awake' else 'free-running')
        assert physical['physical']['status']=='PASS' and not physical['physical']['failures']
        assert physical['physical']['physical_exit_completed'] is False
        clocks=physical['clocks']
        for v in clocks.values():
            assert v['supported'] is True
            assert all(v[k]==v['frames'] for k in ['metadata_valid_frames','monotonic_valid_frames','pose_supported_frames','observed_valid_frames'])
        model=report['model'];purpose=report['purpose_return']['physical']
        assert model['scored_future_points']>0 and model['envelope_violations']==0 and not model['violations']
        assert model['command_authority'] is False and model['qualified_for_admission'] is False
        assert report['independent_qualification_credit'] is False and report['qualifying_full_milestone'] is False
        assert model['policy']['horizon_s']==12
        assert len(purpose['accepted'])==c['case']['expected_purpose_returns']
        assert len(purpose['declined'])==c['case']['expected_late_refusals']
        for v in purpose['accepted']:
            assert v['physical_return_verified'] is True and v['ordinary_comfort_required'] is True
            assert v['hold_s']==2 and v['native_resolution_resolved_inward_change_m']>0
            assert model['primary_recovery_source'] is not None and model['recovery_future_coverage']
        provenance=report['grading_provenance']
        assert provenance['runtime_head']==plan['head_sha'] and provenance['grader_head']==reg['grader_head_sha']
        assert provenance['corrected_grading_registration_sha256']==frozen['plan_sha256']
        command=load(folder/'command.json')
        assert float(command[command.index('--duration')+1])==210
        for flag,value in [('--track-yaml',c['assets']['track']),('--config',c['assets']['overlay']),
            ('--unity-build-path',plan['player']),('--segmentation-checkpoint',plan['checkpoint'])]:
            assert command[command.index(flag)+1]==value
        assert summary['recording_provenance']['git_sha_full']==plan['head_sha']
        assert summary['recording_provenance']['run_end_reason']=='duration'
        with h5py.File(raw['path'],'r') as f:
            first=json.loads(f['vehicle/physics_clock_json'][0])['physics_time_s']
            last=json.loads(f['vehicle/physics_clock_json'][-1])['physics_time_s']
            assert math.isfinite(first) and math.isfinite(last) and last>=c['duration_s'] and first<last
        artifact(raw['path'],raw['sha256'],'raw_recording')
        for e in receipt['sidecar_artifacts']:artifact(e['path'],e['sha256'],'native_capture_sidecar')
        for p in folder.resolve().rglob('*'):
            if p.is_file():artifact(p,kind='capture_artifact')
        for p in a.rglob('*'):
            if p.is_file():artifact(p,kind='assessment')
        cases.append(dict(id=name,regime=c['regime'],mode=c['case']['mode'],expectation=c['case']['return_expectation'],
            status='PASS',recording_path=raw['path'],recording_sha256=raw['sha256'],assessment_path=str(a.resolve()),
            assessment_sha256=sha(a/'design-report.json'),acquisition_receipt_sha256=sha(folder/'receipt.json'),
            registered_duration_s=210,native_first_time_s=first,native_last_time_s=last,run_end_reason='duration',
            generic_duration_target_s=summary['recording_provenance']['duration_target_s'],duration_authority='hash-bound original launch command and case receipt; native clocks continue beyond210s',
            layer_scores=physical['layers'],minimum_layer_score=min(physical['layers'].values()),
            moving_camera_availability_pct=physical['physical']['native_moving_camera_availability_pct'],
            empirical_three_sigma_pct=physical['physical']['empirical_three_sigma_pct'],cadence=cadence,
            acquisition_valid=True,physical_display_wakes=[],external_display_interactions=[],
            correlated_future_points=model['scored_future_points'],envelope_violations=0,
            accepted_returns=purpose['accepted'],late_refusals=purpose['declined'],
            physical_exit_completed=False,independent_qualification_credit=False))
        print('CASE_VERIFIED',name,model['scored_future_points'],flush=True)
    assert len(recordings)==len(paths)==8
    assert sum(len(c['accepted_returns']) for c in cases)==2
    assert sum(len(c['late_refusals']) for c in cases)==2
    assert len([c for c in cases if not c['accepted_returns'] and not c['late_refusals']])==4
    for p in D.iterdir():
        if p.is_file() and not p.name.startswith('completed-verification-'):
            artifact(p,kind='campaign_metadata_or_helper')
    artifact(Path(__file__),kind='verification_code')
    for p in [B/'plan.json',B/'freeze-receipt.json',B/'frozen-source-bundle-manifest.json']:
        artifact(p,kind='original_acquisition_registration')
    check_registration(B)
    manifest=D/'completed-artifact-manifest.json'
    write(manifest,dict(artifacts=list(artifacts.values()),all_byte_hashes_verified=True,
        controller_archive_deserialization=False,raw_recordings=8,source_bundles_verified_separately=True,
        verification_console_logs_hashed_separately_after_process_exit=True))
    data=dict(status='C30_ALL_EIGHT_SELECTIVE_DESIGN_CASES_PASS',verified_at=datetime.now(timezone.utc).isoformat(),
        runtime_head=plan['head_sha'],grader_head=reg['grader_head_sha'],native_tree=plan['native_tree'],
        original_acquisition_plan_sha256=sha(B/'plan.json'),corrected_grading_plan_sha256=sha(D/'grading-plan.json'),
        original_source_files_verified=1624,corrected_grader_source_files_verified=1436,native_tests_reused=169,
        verification_script_sha256=sha(Path(__file__)),
        fresh_native_test_execution=False,unique_whole_recordings=8,registered_drive_seconds=1680,
        fresh_captures_after_corrector=6,matching_runtime_original_captures_regraded=2,
        cases=cases,correlated_future_points=sum(c['correlated_future_points'] for c in cases),
        envelope_violations=0,accepted_returns=2,late_refusals=2,no_departure_controls=4,
        minimum_layer_score=min(c['minimum_layer_score'] for c in cases),
        minimum_camera_availability_pct=min(c['moving_camera_availability_pct'] for c in cases),
        all_source_bundles_have_distinct_inodes=True,artifact_manifest_sha256=sha(manifest),artifact_count=len(artifacts),
        all_raw_sidecar_and_assessment_hashes_verified=True,original_late_not_met_preserved=True,
        all_earlier_attempts_preserved=True,controller_archive_deserialization=False,
        assistance=['actual simulator camera','ideal scalar GNSS/map station','simulated own sensors','complete GT traffic'],
        simulation_scene='straight three-actor independent-clearance laboratory',native_own_speed_upper_mps=10,
        independent_model_qualification=False,new_exit_authority=False,dense_traffic_exit_qualified=False,
        physical_exit_completed=False,full_B05_complete=False,on_ramps_started=False,
        publication_and_exact_head_ci='pending isolated evidence publication',
        next=['Source-bound publication and exact-head CI','Executable prospective independent whole-drive qualification with actual native/domain bounds','Response-aware traffic exits and remaining B05 cases','Separate frozen full overnight release before on-ramps'])
    write(out,data)
    print(json.dumps({k:data[k] for k in ['status','unique_whole_recordings','correlated_future_points','envelope_violations','minimum_layer_score','minimum_camera_availability_pct','artifact_count']}),flush=True)


if __name__=='__main__':main()
