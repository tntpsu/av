"""Offline setup repair; preserve the frozen acquisition and every grading function."""
from pathlib import Path
import copy
import hashlib
import json
import runpy
import socket
import sys
from datetime import datetime, timezone

D = Path(__file__).resolve().parent
C = (D / 'repo').resolve()
B = D / 'artifacts/holdout-ordinary-gap-c21'
R = D / 'registry-grading-repair'
S = D.parent / 'exit-coordination-offline-20261214/artifacts/prepared-matrix-final/causal-cases.json'
PREVIOUS = D.parent / 'exit-reference-c20-20261215/artifacts/safety-reference-c20/plan.json'

def read(p):
    return json.loads(p.read_text())

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def write_new(p, value):
    with p.open('x') as f:
        json.dump(value, f, indent=2)
        f.write('\n')

with socket.socket() as s:
    assert s.connect_ex(('127.0.0.1', 8000)) != 0, 'No analysis during acquisition'
plan = read(B / 'plan.json')
for path, expected in plan['source_sha256'].items():
    assert sha(path) == expected, path
original = read(B / 'registry.json')
settings = read(S)['levels']['risk3']
assert settings == read(PREVIOUS)['registry']['levels']['risk3']
assert 'risk3' not in original['levels']
assert settings == dict(original['levels']['risk'], actor_count=3)
corrected = copy.deepcopy(original)
corrected['levels']['risk3'] = settings
assert {k: v for k, v in corrected['levels'].items() if k != 'risk3'} == original['levels']
assert {k: v for k, v in corrected.items() if k != 'levels'} == {k: v for k, v in original.items() if k != 'levels'}
if '--register' in sys.argv:
    R.mkdir(exist_ok=False)
    write_new(R / 'registry.json', corrected)
    write_new(R / 'registration.json', dict(
        status='OFFLINE_GRADING_SETUP_REPAIR_NOT_DRIVING_RETRY',
        created_at=datetime.now(timezone.utc).isoformat(),
        original_plan_sha256=sha(B / 'plan.json'),
        original_registry_sha256=sha(B / 'registry.json'),
        supplementary_registry_sha256=sha(R / 'registry.json'),
        original_helper_sha256=sha(D / 'assess_holdout.py'),
        repair_helper_sha256=sha(Path(__file__)),
        source_registry=str(S), source_registry_sha256=sha(S),
        previous_plan_sha256=sha(PREVIOUS), exact_original_risk3=settings,
        original_error_log_sha256=sha(D / 'awake_ordinary_gap_control-grade.log'),
        original_error="KeyError: 'actor_count': risk3 level omitted from the holdout registry",
        frozen_pins_verified=len(plan['source_sha256']),
        grading_math_and_thresholds_unchanged=True,
        raw_acquisition_and_frozen_plan_unchanged=True,
        post_capture_change_explicit=True,
        scope='Supply only the original pre-existing three-actor risk level omitted during holdout setup. All other registry bytes/values and the original analyze function remain unchanged. No new acquisition, no functional retry, no source or gate relaxation. Original failed setup attempt retained.'))
    print('REGISTERED_EXACT_PREEXISTING_RISK3', len(plan['source_sha256']), flush=True)
    raise SystemExit(0)
registration = read(R / 'registration.json')
assert sha(Path(__file__)) == registration['repair_helper_sha256']
assert sha(R / 'registry.json') == registration['supplementary_registry_sha256']
assert read(R / 'registry.json') == corrected
name = sys.argv[1]
assert name in ('awake_ordinary_gap_control', 'asleep_ordinary_gap_control')
receipt = read(B / name / 'receipt.json')
assert receipt['acquisition_valid']
assert receipt['cell'] == next(c for c in plan['cells'] if c['id'] == name)
for recording in receipt['recordings']:
    assert sha(recording['path']) == recording['sha256']
sys.path.insert(0, str(C))
import tools.exit_traffic as traffic
original_analyze = traffic.analyze

def analyze_with_original_risk3(*args, **kwargs):
    assert kwargs['case_id'] == 'ordinary_gap_control'
    assert Path(kwargs['registry_path']) == B / 'registry.json'
    kwargs['registry_path'] = R / 'registry.json'
    return original_analyze(*args, **kwargs)

traffic.analyze = analyze_with_original_risk3
sys.argv = [str(D / 'assess_holdout.py'), str(B), name]
runpy.run_path(str(D / 'assess_holdout.py'), run_name='__main__')
