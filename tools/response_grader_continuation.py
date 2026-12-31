"""C32 scorer-only continuation of an intact, prospectively frozen campaign.

This does not acquire data or waive a grade. Capture stays in the original
producer checkout; every original whole drive is graded by the corrected
collector before issuance. Original NOT_MET, STOP and all raw bytes stay intact.
"""
from pathlib import Path
import argparse
import json
import subprocess

from behavior.coordination_evidence import file_sha, MODEL_SOURCES
from tools.response_holdout_registration import ROOT, _json, _time, load_registration

SCHEMA = 'c32_straight_chart_grader_continuation_v1'
PRODUCER_HEAD = '94e958968414dba028bc456ed6ba563132cc0f8f'
ALLOWED_CHANGES = frozenset((
    'tools/coordinated_prediction_validation.py',
    'tools/response_prediction_validation.py',
    'tools/response_holdout_qualification.py',
    'tools/response_native_capture.py',
    'tools/response_grader_continuation.py',
))
KEYS = frozenset(('schema', 'created_at', 'reason', 'producer_root', 'producer_revision',
    'grader_revision', 'registration', 'acquisition', 'original_stop', 'retained_cases',
    'remaining_case_ids', 'local_checks', 'ci', 'ci_tree'))


def reference(value):
    if (type(value) is not dict or set(value) != {'path', 'sha256'}
            or not isinstance(value['path'], str) or not Path(value['path']).is_absolute()
            or file_sha(value['path']) != value['sha256']):
        raise ValueError('Exact original absolute artifact reference required')
    return Path(value['path'])


def source_equivalence(producer_root, producer_revision, grader_root, grader_revision, pins):
    """Compare the complete executable closures, not only the model shortlist."""
    from tools.response_holdout_qualification import _source_closure
    old = Path(producer_root); new = Path(grader_root)
    before = _source_closure(old, producer_revision)
    after = _source_closure(new, grader_revision)
    if any(pins.get(p) != h or file_sha(p) != h for p, h in before.items()):
        raise ValueError('Original frozen executable/grader closure changed')
    if any(file_sha(p) != h for p, h in after.items()):
        raise ValueError('Current frozen grader executable closure changed')
    native_before = subprocess.check_output(['git', 'ls-tree', '-r', producer_revision, '--', 'unity/AVSimulation'], cwd=old)
    native_after = subprocess.check_output(['git', 'ls-tree', '-r', grader_revision, '--', 'unity/AVSimulation'], cwd=new)
    if native_before != native_after:
        raise ValueError('Every original native build input must remain identical')
    relative_before = {str(Path(p).relative_to(old)): h for p, h in before.items()}
    relative_after = {str(Path(p).relative_to(new)): h for p, h in after.items()}
    changed = {n for n in set(relative_before) | set(relative_after)
        if relative_before.get(n) != relative_after.get(n)}
    if (not changed or not changed <= ALLOWED_CHANGES
            or any(n in MODEL_SOURCES for n in changed)
            or any(n not in relative_after for n in changed)):
        raise ValueError('Only the declared scorer/context correction may change; producer inputs stay identical')
    for n in MODEL_SOURCES:
        if file_sha(old/n) != file_sha(new/n):
            raise ValueError('Original model source changed: ' + n)
    return sorted(changed)


def code_readiness(contract, grader_root):
    checks = _json(reference(contract['local_checks']).read_bytes())
    ci = _json(reference(contract['ci']).read_bytes())
    tree = _json(reference(contract['ci_tree']).read_bytes())
    revision = contract['grader_revision']
    from tools.response_holdout_qualification import _source_closure
    if (checks.get('schema') != 'response_original_local_required_code_checks_v1'
            or checks.get('platform') != 'darwin' or checks.get('source_revision') != revision
            or checks.get('source_sha256') != _source_closure(grader_root, revision)):
        raise ValueError('Complete source-bound original Mac checks required')
    import re
    for name in ('full_python', 'isolated_timing', 'scoring_comfort'):
        check = checks.get('checks', {}).get(name, {})
        if check.get('exit_code') != 0 or check.get('source_revision') != revision:
            raise ValueError('Every required original local code check must pass')
        text = reference(check['log']).read_text()
        summaries = [line for line in text.splitlines() if re.search(r'=+ \d+ passed', line)]
        if not summaries or re.search(r'\d+ (?:failed|errors?)', summaries[-1]):
            raise ValueError('Original complete passing local code log required')
    run = ci.get('workflow_run', {}); jobs = ci.get('jobs', [])
    actual_tree = subprocess.check_output(['git', 'rev-parse', revision+'^{tree}'], cwd=grader_root, text=True).strip()
    if (ci.get('schema') != 'verified_exact_head_ci_v1' or ci.get('head_sha') != revision
            or run.get('head_sha') != revision or run.get('run_attempt') != 1
            or run.get('status') != 'completed' or run.get('conclusion') != 'success'
            or not jobs or any(j.get('status') != 'completed' or j.get('conclusion') != 'success'
                or not j.get('steps') or any(s.get('conclusion') != 'success' for s in j['steps']) for j in jobs)
            or tree.get('head_sha') != revision or tree.get('complete_tree_identical') is not True
            or tree.get('tested_tree') != actual_tree):
        raise ValueError('Original first-attempt all-step exact-tree CI required')
    logs = ci.get('original_job_logs', [])
    if {r.get('job_id') for r in logs} != {j['id'] for j in jobs}:
        raise ValueError('Every original CI job log required')
    for item in logs:
        reference({k: item[k] for k in ('path', 'sha256')})


def retained_evidence(contract, registration, acquisition):
    """Original completed data stay disjoint from untouched, prospectively queued cases."""
    from tools.response_holdout_qualification import verify_acquisition, original_recording
    cells = {c['id']: c for c in registration['cells']}
    entries = {e['id']: e for e in acquisition['cells']}
    retained = contract['retained_cases']
    ids = [r.get('id') for r in retained] if isinstance(retained, list) else []
    expected = [c['id'] for c in registration['cells']]
    if len(ids) != 3 or len(set(ids)) != 3 or ids != expected[:3] or contract['remaining_case_ids'] != expected[3:]:
        raise ValueError('Preserve all three original captures and every one of the 21 untouched cases')
    stop = _json(reference(contract['original_stop']).read_bytes())
    if stop.get('status') != 'STOPPED_FOR_REVIEW' or stop.get('automatic_capture_retry') is not False:
        raise ValueError('Original stopped attempt must remain preserved')
    if _time(contract['created_at']) <= _time(stop['local_time']):
        raise ValueError('Prospective continuation must follow the retained original stop')
    for index, row in enumerate(retained):
        if set(row) != {'id', 'recording', 'receipt', 'original_assessment'}:
            raise ValueError('Exact retained raw/receipt/assessment bindings required')
        cid = row['id']; entry = entries[cid]
        receipt_path = reference(row['receipt'])
        if str(receipt_path) != entry['receipt_path']:
            raise ValueError('Retained acquisition identity differs')
        receipt = verify_acquisition(cells[cid], entry, acquisition, registration,
            contract['registration']['sha256'], contract['acquisition']['sha256'], source_root=contract['producer_root'])
        if reference(row['recording']) != original_recording(entry, receipt):
            raise ValueError('Retained raw recording identity differs')
        assessment_path = reference(row['original_assessment'])
        if assessment_path != receipt_path.parent/'grade/assessment.json':
            raise ValueError('Original grade must stay in its original location')
        old = _json(assessment_path.read_bytes())
        if old.get('id') != cid or old.get('recording_sha256') != row['recording']['sha256']:
            raise ValueError('Original assessment/raw binding differs')
        if index < 2:
            if old.get('status') != 'PASS' or old.get('failures') != []:
                raise ValueError('Both original passing controls must stay preserved')
        else:
            mechanism = assessment_path.parent/'mechanism-assessment.json'
            if (old.get('status') != 'NOT_MET' or old.get('failures') != ['mechanism']
                    or file_sha(mechanism) != old.get('mechanism_assessment_sha256')
                    or _json(mechanism.read_bytes()).get('failures') != ['every_applicable_native_response_phase_not_scored']):
                raise ValueError('A functional failure cannot be continued as a scorer-only correction')
        if _time(receipt['finished_at']) >= _time(contract['created_at']):
            raise ValueError('Retained captures must predate the continuation')
    for cid in expected[3:]:
        path = Path(entries[cid]['receipt_path'])
        if path.exists() and _time(_json(path.read_bytes())['started_at']) <= _time(contract['created_at']):
            raise ValueError('Remaining captures must be acquired after the prospective continuation')


def load_continuation(path, expected_sha256):
    if expected_sha256 is None or file_sha(path) != expected_sha256:
        raise ValueError('Exact prospective scorer-continuation hash required')
    p = _json(Path(path).read_bytes())
    if (type(p) is not dict or set(p) != KEYS or p.get('schema') != SCHEMA
            or p.get('reason') != 'initial_collinear_straight_truth_chart_correction'
            or p.get('producer_revision') != PRODUCER_HEAD
            or not Path(p.get('producer_root', '')).is_absolute() or Path(p['producer_root']).resolve() == ROOT):
        raise ValueError('Separate intact C32 producer and declared scorer-only continuation required')
    for root, revision in ((ROOT, p['grader_revision']), (p['producer_root'], p['producer_revision'])):
        if (subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip() != revision
                or subprocess.check_output(['git', 'status', '--porcelain'], cwd=root, text=True)):
            raise ValueError('Both frozen source checkouts must remain exact and clean')
    reg_path = reference(p['registration']); acq_path = reference(p['acquisition'])
    reg = load_registration(reg_path, p['registration']['sha256'], root=p['producer_root'])
    source_equivalence(p['producer_root'], p['producer_revision'], ROOT, p['grader_revision'], reg['source_sha256'])
    code_readiness(p, ROOT)
    from tools.response_holdout_qualification import collection_contract, _acquisition_manifest
    collection_contract(reg, source_root=p['producer_root'])
    acquisition = _acquisition_manifest(acq_path, p['acquisition']['sha256'], reg, p['registration']['sha256'], source_root=p['producer_root'])
    if len(reg['cells']) != 24 or any(c['regime'] != 'awake' for c in reg['cells']):
        raise ValueError('All 24 original display-on cases remain required')
    retained_evidence(p, reg, acquisition)
    return p


def grade(contract, contract_sha, case_id, output):
    p = load_continuation(contract, contract_sha)
    from tools.response_holdout_qualification import _acquisition_manifest, grade_case
    r = p['registration']; a = p['acquisition']; root = p['producer_root']
    registration = load_registration(r['path'], r['sha256'], root=root)
    acquisition = _acquisition_manifest(a['path'], a['sha256'], registration, r['sha256'], source_root=root)
    cell = next(c for c in registration['cells'] if c['id'] == case_id)
    entry = next(e for e in acquisition['cells'] if e['id'] == case_id)
    result = grade_case(dict(registration, _original_path=r['path']), r['sha256'], cell, entry,
        acquisition, a['sha256'], output, source_root=root)
    load_continuation(contract, contract_sha)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract', required=True); parser.add_argument('--contract-sha256', required=True)
    parser.add_argument('--case-id'); parser.add_argument('--output')
    args = parser.parse_args()
    if args.case_id is None:
        load_continuation(args.contract, args.contract_sha256)
        print(json.dumps(dict(status='SCORER_CONTINUATION_VALID',qualification_issued=False)))
    else:
        if args.output is None:parser.error('--output is required for grading')
        value = grade(args.contract, args.contract_sha256, args.case_id, args.output)
        print(json.dumps(dict(id=value['id'], status=value['status'], qualification_issued=False)))
        if value['status'] != 'PASS':raise SystemExit(3)


if __name__ == '__main__':
    main()
