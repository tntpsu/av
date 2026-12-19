"""Freeze a separately corrected development grader, preserving acquisition D3."""
from pathlib import Path
import ast
import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
import ssd_native_capture_lensfix as capture
from grading_registration import RUNTIME, GRADER, validate_ci, check_registration
from run_window import fits

D = Path(__file__).resolve().parent
W = D.parent
OLD = W / 'response-return-c30-native-body-driving-20261218'
BASE = OLD / 'artifacts/return-design'
C = (D / 'repo').resolve()
G = (D / 'grader-repo').resolve()
S = W / 'response-return-c30-ack-clock-20261218'


def main():
    assert not (D / 'grading-plan.json').exists(), 'Never overwrite a grading registration'
    original = json.loads((BASE / 'plan.json').read_text())
    freeze = json.loads((BASE / 'freeze-receipt.json').read_text())
    assert capture.sha(BASE / 'plan.json') == freeze['plan_sha256']
    capture.check_source(original)
    for root, head in [(C, RUNTIME), (G, GRADER)]:
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip() == head
        assert not subprocess.check_output(['git','diff','HEAD','--name-only'],cwd=root,text=True).strip()
    runtime_ci = W / 'response-return-c30-native-body-20261218/ci-pass.json'
    grader_ci = S / 'ci-pass.json'
    validate_ci(json.loads(runtime_ci.read_text()), RUNTIME)
    validate_ci(json.loads(grader_ci.read_text()), GRADER)
    local_path = S / 'local-validation.json'
    local = json.loads(local_path.read_text())
    assert local['status'] == 'LOCAL_OFFLINE_ACK_CLOCK_CHECKS_PASS'
    assert (local['full_python_passes'],local['focused_passes'],local['isolated_timing_passes'],local['golden_passes']) == (8739,80,4,83)
    for name, digest in local['source_sha256'].items(): assert capture.sha(G/name) == digest
    for e in local['checks']+local['retained_attempts']: assert capture.sha(e['path']) == e['sha256']
    assert '115 passed' in (D/'helper-guards-r2.log').read_text()
    same = json.loads((S/'runtime-equality.json').read_text())
    assert same['model_sources'] == 57 and same['native_inputs_verified'] == 225
    assert same['native_tests_reused'] == 169 and same['fresh_native_execution'] is False
    for name, digest in same['preserved_source_sha256'].items():
        assert capture.sha(C/name) == capture.sha(G/name) == digest
    native = json.loads((W/'response-return-c30-native-body-20261218/native-reuse.json').read_text())
    assert capture.sha(native['test_xml']) == native['test_xml_sha256']
    assert ET.parse(native['test_xml']).getroot().attrib['passed'] == '169'
    assert ET.parse(native['test_xml']).getroot().attrib['failed'] == '0'
    assert len(native['files']) == 225
    for e in native['files']: assert capture.sha(C/e['relative_path']) == capture.sha(G/e['relative_path']) == e['sha256']
    for p in C.glob('behavior/_actor_motion_native*.so'): assert capture.sha(p) == capture.sha(G/'behavior'/p.name)
    preserved=[];acquisitions=[]
    for name, status in [('awake_reachable_c30_native_body','PASS'),('awake_late_c30_native_body','NOT_MET')]:
        path = OLD/'assessments'/name/'design-report.json'
        report = json.loads(path.read_text())
        assert report['status'] == status
        preserved.append(dict(path=str(path),sha256=capture.sha(path),status=status))
        receipt_path = BASE/name/'receipt.json'
        receipt = json.loads(receipt_path.read_text())
        assert receipt['acquisition_valid'] is True and receipt['cell']['id'] == name
        assert len(receipt['recordings']) == 1 and report['recording_sha256'] == receipt['recordings'][0]['sha256']
        acquisitions.append(dict(case_id=name,receipt_path=str(receipt_path),receipt_sha256=capture.sha(receipt_path),
            recording=receipt['recordings'][0],raw_hash_independently_reverified_at_grading=True))
    cells = original['cells']
    assert len(cells) == 8 and all(c['duration_s'] == 210 for c in cells)
    assert all(not (BASE/c['id']).exists() for c in cells[2:])
    assert fits(capture.now(),sum(c['duration_s']+900 for c in cells[2:])), 'Remaining selective cells overlap protected jobs'
    acquirer=OLD/'ssd_native_capture_lensfix.py'
    files={BASE/'plan.json',BASE/'freeze-receipt.json',runtime_ci,grader_ci,local_path,S/'runtime-equality.json'}
    files.update(D.glob('*.py'));files.update(D.glob('native-operating-probe*.json'))
    files.update([D/'helper-guards-r1.log',D/'helper-guards-r2.log',D/'preflight-r1.json'])
    files.update(Path(e['path']) for e in local['checks']+local['retained_attempts'])
    files.update(Path(e['path']) for e in preserved)
    files.update(Path(e['receipt_path']) for e in acquisitions)
    files.update(Path(e['path']) for e in native['files'])
    files.update(G/e['relative_path'] for e in native['files'])
    for name in subprocess.check_output(['git','ls-files'],cwd=G,text=True).splitlines():
        p=G/name
        if p.is_file() and not name.startswith('data/reports/') and p.suffix in ('.py','.c','.yaml','.yml','.json','.sh'): files.add(p)
    files.update(G.glob('behavior/_actor_motion_native*.so'))
    files.update([G/'behavior/actor_motion_build.json',G/'docs/plans/response-return-c30-2026-12-18.md'])
    pins={str(p):capture.sha(p) for p in sorted(files)}
    plan=dict(status='FROZEN_CORRECTED_DEVELOPMENT_GRADING',purpose='offline_acknowledgement_clock_correction_with_unchanged_acquisition',
        created_at=capture.now().isoformat(),acquisition_base=str(BASE),acquisition_plan_sha256=capture.sha(BASE/'plan.json'),
        runtime_head_sha=RUNTIME,grader_head_sha=GRADER,runtime_ci=str(runtime_ci),grader_ci=str(grader_ci),
        unchanged_acquisition_helper=str(acquirer),case_ids=[c['id'] for c in cells],
        preserved_original_reports=preserved,preserved_acquisitions=acquisitions,original_failure_and_first_pass_preserved=True,
        source_sha256=pins,original_acquisition_source_count=len(original['source_sha256']),
        independent_qualification_credit=False,new_exit_authority=False,fresh_capture_credit_for_regrading=False,
        numeric_source_uncertainty_comfort_error_policies_unchanged=True,full_C30_complete=False,full_B05_complete=False)
    for p in D.glob('*.py'): ast.parse(p.read_text())
    bundle=D/'grading-source-bundle';bundle.mkdir(exist_ok=False)
    for filename,digest in pins.items():
        p=Path(filename);target=bundle/str(p).lstrip('/');target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,target);assert capture.sha(target) == digest
    capture.write(D/'grading-plan.json',plan)
    capture.write(D/'grading-freeze.json',dict(plan_sha256=capture.sha(D/'grading-plan.json'),source_count=len(pins),
        source_bundle=str(bundle),original_acquisition_plan_preserved=True,original_reports_preserved=True,
        native_tests_reused=169,fresh_native_execution=False,fresh_capture_credit=False,created_at=capture.now().isoformat()))
    check_registration(BASE)
    print('FROZEN_CORRECTED_DEVELOPMENT_GRADING',len(pins),flush=True)


if __name__ == '__main__': main()
