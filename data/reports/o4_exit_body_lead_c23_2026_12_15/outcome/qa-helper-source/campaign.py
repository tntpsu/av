"""Sequential, resumable execution of prospectively sealed capture/grade commands.

The runner grants no driving qualification. It retains comparison outcomes as
comparison evidence, never turns NOT_MET into PASS, and never retries a failed
capture. Draft inventories are inspectable but cannot execute.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timedelta, time, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from zoneinfo import ZoneInfo

NY = ZoneInfo('America/New_York')
MOUNT = Path('/Volumes/KINGSTON')
UUID = '15561FB0-BAE9-3A7D-90C8-3E00B7E70D5E'
FLOOR = 15 * 2**30
REQUIRED_PREREQUISITES = {'independent_six_cell_model', 'targeted_enabled_awake', 'targeted_enabled_asleep',
                          'matched_comparisons', 'causal_and_control_families', 'exact_runtime_ci'}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def next_allowed_start(now, reserved_s):
    """Reserve capture + bounded teardown/grading, including midnight and DST."""
    if now.tzinfo is None or type(reserved_s) not in (int, float) or not math.isfinite(reserved_s) or not 0 < reserved_s <= 20 * 3600:
        raise ValueError('Aware time and bounded positive case reservation required')
    start = now.astimezone(timezone.utc)
    for _ in range(8):
        local = start.astimezone(NY)
        end = start + timedelta(seconds=reserved_s)
        overlaps = []
        for offset in range(-1, 3):
            day = local.date() + timedelta(days=offset)
            lo = datetime.combine(day, time(1, 30), NY).astimezone(timezone.utc)
            hi = datetime.combine(day, time(5, 30), NY).astimezone(timezone.utc)
            if start < hi and end > lo:
                overlaps.append(hi)
        if not overlaps:
            return start.astimezone(NY)
        start = max(overlaps)
    raise ValueError('Reservation cannot fit outside the protected window')


def verify_files(pins):
    if not pins or not isinstance(pins, dict):
        raise ValueError('Complete frozen source/file pins required')
    for name, expected in pins.items():
        if not Path(name).is_absolute() or not Path(name).is_file() or sha(name) != expected:
            raise ValueError('Pinned source or artifact changed: ' + name)


def validate_sealed(plan):
    if plan.get('status') != 'SEALED_FOR_SEQUENTIAL_CAPTURE':
        raise ValueError('Draft inventory cannot execute')
    if plan.get('full_qualification_credit') is not False:
        raise ValueError('This runner does not grant release qualification')
    if set(plan.get('prerequisites', {})) != REQUIRED_PREREQUISITES:
        raise ValueError('Required pre-release evidence is incomplete')
    verify_files(plan['source_sha256'])
    budget = plan.get('budget_source') or {}
    if (budget.get('path') not in plan['source_sha256'] or sha(budget['path']) != budget.get('sha256')):
        raise ValueError('Pinned measured complete-output budget required')
    rate = plan.get('reserved_allocation_rate_bytes_per_sim_second')
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate < read(budget['path'])['reserved_allocation_rate_bytes_per_sim_second']:
        raise ValueError('Output reservation cannot understate the bound measured allocation rate')
    for name, record in plan['prerequisites'].items():
        if record['path'] not in plan['source_sha256'] or sha(record['path']) != record['sha256']:
            raise ValueError('Unbound prerequisite: ' + name)
        evidence = read(record['path'])
        if evidence.get('status') != 'PASS' or evidence.get('runtime_head') != plan['runtime_head']:
            raise ValueError('Prerequisite does not establish this candidate: ' + name)
    cells = plan['cells']
    ids = [c['id'] for c in cells]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Complete unique case IDs required')
    for c in cells:
        import re
        if not isinstance(c['id'], str) or re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', c['id']) is None:
            raise ValueError('Bounded local case identifiers required')
        if any(type(c.get(k)) not in (int, float) or not math.isfinite(c[k]) for k in
               ('duration_s', 'reserved_wall_s', 'capture_timeout_s', 'grade_timeout_s', 'guard_overhead_s')):
            raise ValueError('Finite bounded capture, grade and guard reservations required')
        if (c['regime'] not in ('awake', 'asleep') or c['role'] not in ('qualification', 'comparison')
                or type(c['duration_s']) not in (int, float) or not math.isfinite(c['duration_s']) or c['duration_s'] <= 0
                or c['reserved_wall_s'] < c['duration_s'] or c['capture_timeout_s'] < c['duration_s']
                or c['grade_timeout_s'] <= 0 or c.get('guard_overhead_s', 0) < 60
                or c['reserved_wall_s'] < c['capture_timeout_s'] + c['grade_timeout_s'] + c['guard_overhead_s']
                or not isinstance(c.get('grade_case_id'), str) or not c['grade_case_id']):
            raise ValueError('Original duration and complete bounded wall reservation required')
        next_allowed_start(datetime.now(NY), c['reserved_wall_s'])
        for key in ('capture_argv', 'grade_argv'):
            argv = c[key]
            if not argv or not isinstance(argv, list) or any(not isinstance(x, str) or not x or '\0' in x for x in argv):
                raise ValueError('Explicit argument vectors required; no shell commands')
            if not Path(argv[0]).is_absolute() or not Path(argv[0]).is_file():
                raise ValueError('Explicit local executable required')
        for helper in c['pinned_helpers']:
            if helper not in plan['source_sha256'] or not any(helper in c[key] for key in ('capture_argv', 'grade_argv')):
                raise ValueError('Unpinned acquisition/grading helper')
        for field in ('receipt', 'grade_report'):
            if not Path(c[field]).is_absolute():
                raise ValueError('Explicit artifact output paths required')
    return plan


def native_host_ready(regime):
    with socket.socket() as s:
        if s.connect_ex(('127.0.0.1', 8000)) == 0:
            return False, 'native_bridge_already_active'
    if regime == 'asleep':
        power = subprocess.check_output(['pmset', '-g', 'assertions'], text=True)
        if any('Jump' in row and ('PreventSystemSleep' in row or 'PreventUserIdleSystemSleep' in row) for row in power.splitlines()):
            return False, 'remote_connection_blocks_screen_off'
    return True, None


def bridge_idle():
    with socket.socket() as s:
        return s.connect_ex(('127.0.0.1', 8000)) != 0


def ssd_ready(plan, remaining):
    import plistlib
    if not MOUNT.is_mount():
        return False, 'ssd_not_mounted'
    info = plistlib.loads(subprocess.check_output(['diskutil', 'info', '-plist', str(MOUNT)], timeout=5))
    if info.get('VolumeUUID') != UUID or not info.get('WritableVolume') or read(MOUNT / 'AV/.av-storage.json').get('volume_uuid') != UUID:
        return False, 'ssd_identity_or_writability_changed'
    root = Path(plan['capture_root'])
    if not root.is_absolute() or not root.resolve().is_relative_to(MOUNT / 'AV/captures'):
        raise ValueError('Capture path escapes the actual SSD')
    ancestor = root
    while not ancestor.exists():
        ancestor = ancestor.parent
    if ancestor.stat().st_dev != MOUNT.stat().st_dev:
        return False, 'capture_filesystem_changed'
    budget = sum(c['duration_s'] for c in remaining) * plan['reserved_allocation_rate_bytes_per_sim_second']
    if shutil.disk_usage(MOUNT).free < FLOOR + budget or shutil.disk_usage(plan['workspace']).free < FLOOR:
        return False, 'complete_output_reservation_or_os_floor'
    return True, None


def run_command(argv, cwd, timeout, log):
    import os
    import signal
    with Path(log).open('x') as f:
        proc = subprocess.Popen(argv, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # Stop only this owned capture group, including the native child.
            for sig, grace in ((signal.SIGINT, 10), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=grace)
                except subprocess.TimeoutExpired:
                    continue
                # The leader can exit before its children; continue the owned
                # group cleanup rather than treating its exit as child cleanup.
                if sig != signal.SIGKILL:
                    continue
                break
            return 124


def run(plan, state_dir, *, clock=lambda: datetime.now(NY), host_ready=native_host_ready,
        storage_ready=ssd_ready, execute=run_command, grading_host_idle=bridge_idle):
    validate_sealed(plan)
    state_dir = Path(state_dir)
    state_dir.mkdir(exist_ok=True, parents=True)
    binding = digest(plan)
    ledger = state_dir / 'events.jsonl'
    records = [json.loads(s) for s in ledger.read_text().splitlines()] if ledger.exists() else []
    if any(r['plan_sha256'] != binding for r in records):
        raise ValueError('Resume plan changed; no rebaseline')
    if any(r['status'] in ('FAILED_RETAINED', 'ATTEMPT_STARTED') for r in records
           if not any(x.get('case_id') == r.get('case_id') and x['status'] in ('CASE_PASS', 'COMPARISON_RETAINED') for x in records)):
        raise ValueError('Failed/interrupted acquisition cannot be retried unchanged')
    if any(r['status'] == 'FAILED_RETAINED' for r in records):
        raise ValueError('Functional failure is retained; no automatic retry')
    done = {}
    for r in records:
        if r['status'] in ('CASE_PASS', 'COMPARISON_RETAINED'):
            if r['case_id'] in done:
                raise ValueError('Duplicate acquired case in resume ledger')
            verify_files(r['artifact_sha256'])
            done[r['case_id']] = r
    if any(name not in {c['id'] for c in plan['cells']} for name in done):
        raise ValueError('Unknown case in resume prefix')
    if list(done) != [c['id'] for c in plan['cells'][:len(done)]]:
        raise ValueError('Resume must preserve the original valid case prefix')
    def event(status, **fields):
        value = dict(plan_sha256=binding, at=clock().isoformat(), status=status, **fields)
        with ledger.open('a') as f:
            f.write(json.dumps(value, allow_nan=False) + '\n')
            f.flush()
            import os
            os.fsync(f.fileno())
        return value
    def fail(c, why, **more):
        return event('FAILED_RETAINED', case_id=c['id'], reason=why, **more)
    for index, cell in enumerate(plan['cells']):
        if cell['id'] in done:
            continue
        verify_files(plan['source_sha256'])
        now = clock()
        allowed = next_allowed_start(now, cell['reserved_wall_s'])
        if allowed > now:
            return event('PAUSED_BEFORE_CAPTURE', case_id=cell['id'], reason='protected_window_reservation', earliest_start=allowed.isoformat())
        ready, why = host_ready(cell['regime'])
        if not ready:
            return event('PAUSED_BEFORE_CAPTURE', case_id=cell['id'], reason=why)
        ready, why = storage_ready(plan, [c for c in plan['cells'][index:] if c['id'] not in done])
        if not ready:
            return event('PAUSED_BEFORE_CAPTURE', case_id=cell['id'], reason=why)
        if Path(cell['receipt']).exists() or Path(cell['grade_report']).exists():
            raise ValueError('Unregistered existing output; never overwrite an attempt')
        event('ATTEMPT_STARTED', case_id=cell['id'])
        code = execute(cell['capture_argv'], plan['workspace'], cell['capture_timeout_s'], state_dir / (cell['id'] + '-capture.log'))
        if code != 0 or not Path(cell['receipt']).is_file():
            return fail(cell, 'capture_failed_or_receipt_absent', returncode=code)
        receipt = read(cell['receipt'])
        if (receipt.get('acquisition_valid') is not True or receipt.get('failures')
                or receipt.get('cell', {}).get('id') != cell['id'] or len(receipt.get('recordings', [])) != 1
                or receipt['cell'].get('duration_s') != cell['duration_s']
                or receipt['cell'].get('regime') != cell['regime']):
            return fail(cell, 'invalid_original_capture_receipt')
        artifacts = {cell['receipt']: sha(cell['receipt'])}
        for r in receipt['recordings'] + receipt.get('sidecar_artifacts', []):
            if not Path(r['path']).resolve().is_relative_to(Path(plan['capture_root']).resolve()) or sha(r['path']) != r['sha256']:
                return fail(cell, 'capture_artifact_hash_or_destination')
            artifacts[r['path']] = r['sha256']
        if not grading_host_idle():
            return fail(cell, 'native_bridge_still_active_before_grading')
        code = execute(cell['grade_argv'], plan['workspace'], cell['grade_timeout_s'], state_dir / (cell['id'] + '-grade.log'))
        allowed_codes = (0, 3) if cell['role'] == 'comparison' else (0,)
        if code not in allowed_codes or not Path(cell['grade_report']).is_file():
            return fail(cell, 'grade_execution_failed', returncode=code)
        report = read(cell['grade_report'])
        reported_case = report.get('case_id') or (report.get('case') or {}).get('id')
        if (reported_case != cell['grade_case_id'] or report.get('regime') != cell['regime']
                or report.get('recording_sha256') != receipt['recordings'][0]['sha256']):
            return fail(cell, 'grade_report_does_not_bind_original_case_regime_recording')
        if report.get('status') not in ('PASS', 'NOT_MET') or code == 0 and report['status'] != 'PASS' or code == 3 and report['status'] != 'NOT_MET':
            return fail(cell, 'grade_process_and_report_disagree')
        if cell['role'] == 'qualification' and report['status'] != 'PASS':
            return fail(cell, 'required_qualification_gate_failed')
        artifacts[cell['grade_report']] = sha(cell['grade_report'])
        try:
            verify_files(plan['source_sha256'])
        except ValueError:
            return fail(cell, 'source_changed_during_attempt')
        event('CASE_PASS' if cell['role'] == 'qualification' else 'COMPARISON_RETAINED',
              case_id=cell['id'], actual_grade_status=report['status'], artifact_sha256=artifacts,
              qualification_credit=cell['role'] == 'qualification')
    return event('CAPTURE_MATRIX_COMPLETE', acquired_unique_cases=len(plan['cells']), full_qualification_credit=False,
                 reason='Original full-release evaluator, all family gates and final publication/CI still own release acceptance')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('plan', type=Path)
    p.add_argument('--state-dir', type=Path)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    plan = read(a.plan)
    if not a.execute:
        print(json.dumps(dict(status='DRY_RUN_ONLY', plan_sha256=digest(plan), draft=plan.get('status') != 'SEALED_FOR_SEQUENTIAL_CAPTURE',
                              cells=len(plan.get('cells', [])), execution_started=False), indent=2))
        return 0
    if a.state_dir is None:
        p.error('--state-dir is required for execution')
    result = run(plan, a.state_dir)
    print(json.dumps(result, indent=2))
    return 3 if result['status'] == 'FAILED_RETAINED' else 0


if __name__ == '__main__':
    raise SystemExit(main())
