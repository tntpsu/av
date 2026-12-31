"""Exercise a pinned advisory planner in isolation. No runtime or Unity hooks."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ADVISORY = '60196100dc3ef20d9a633da1a45139ccf75bedc1'
FIXTURES = 'tests/fixtures/o4_merge_planner_cases.json'


def scenarios(base):
    for case in base['cases']:
        yield base, case, None
    for name, start, speed, expected in (('merge_ahead', 1., 6., 'ahead'),
                                         ('merge_behind', -1., 14., 'behind')):
        yield base, dict(id=name, primary=False, station_m=0., speed_mps=8., duration_s=25.,
                         actors=[dict(id='neighbor', station_m=start, speed_mps=speed)],
                         expect=dict(initial='approach', commit=True, abort=False)), expected
    short = deepcopy(base)
    short['geometry'].update(end_m=132., hold_m=127.)
    yield short, dict(id='short_window', primary=False, station_m=0., speed_mps=8., duration_s=25.,
                      actors=[dict(id='follower', station_m=-80., speed_mps=10.)],
                      expect=dict(initial='wait', never_ready=True, commit=False)), 'hold'


def inspect(result, contract, case, expected):
    """Check the actual relative order at commitment against constant-speed fixtures."""
    failures = list(result['failures'])
    trace = result['trace']
    if any(row['command_authority'] is not False or row['physical_merge_qualified'] is not False
           for row in trace):
        failures.append('authority')
    checks = result['independent_gap_checks']
    committed = [row for row in trace if row['lane_change_reason'] == 'committed']
    if (any(not c['pass_gap'] for c in checks) or (committed and not checks)
            or bool(committed) != result['committed_in_harness'] or len(committed) > 1):
        failures.append('independent_gap_or_commit')
    delta = None
    if expected in ('ahead', 'behind'):
        neighbor, = case['actors']
        for row in committed:
            delta = row['station_m'] - (neighbor['station_m'] + neighbor['speed_mps']*row['time_s'])
        slot = (None, 'neighbor') if expected == 'ahead' else ('neighbor', None)
        ready = [x for x in trace if x['state'] == 'ready' and committed
                 and x['time_s'] < committed[0]['time_s']]
        if (not ready or tuple(ready[-1]['slot']) != slot or delta is None
                or (delta if expected == 'ahead' else -delta) <= 0):
            failures.append('wrong_side_of_neighbor')
    if expected == 'hold':
        if (trace[0]['reason'] != 'merge_window_too_short' or committed
                or any(r['station_m'] > contract['geometry']['hold_m']
                       or not r['safe_hold_feasible'] for r in trace)
                or trace[-1]['own_speed_mps'] > 1e-6):
            failures.append('short_window_hold')
    if case['expect'].get('past_abort_point') and not any(
            r['state'] == 'past_abort_point' and r['requires_external_safety_handling'] for r in trace):
        failures.append('unreported_external_handling')
    if case['expect'].get('abort') and not any(
            x['state'] == 'abort' and x['executor_reason'] == 'aborted_follower' for x in trace):
        failures.append('missing_reachable_abort')
    return dict(case=case['id'], pattern=result['pattern'], initial=trace[0]['state'],
                first_reason=trace[0]['reason'], committed_s=result['commit_time_s'],
                ego_minus_neighbor_m=delta, aborted=result['aborted_in_harness'],
                needs_external_handling=any(x['requires_external_safety_handling'] for x in trace),
                independent_gap_checks=len(checks), final_speed_mps=trace[-1]['own_speed_mps'],
                final_station_m=trace[-1]['station_m'], failures=sorted(set(failures)))


def main(output):
    # Import only the older planner and its own dependencies in this standalone process.
    with tempfile.TemporaryDirectory() as scratch:
        archive = Path(scratch)/'advisory.tar'
        subprocess.run(['git', 'archive', '-o', str(archive), ADVISORY, '*.py', 'config', FIXTURES],
                       cwd=ROOT, check=True)
        import tarfile
        with tarfile.open(archive) as package:
            package.extractall(scratch, filter='data')
        sys.path.insert(0, scratch)
        from tools.merge_planner_validation import run_case
        base = json.loads((Path(scratch)/FIXTURES).read_bytes())
        results = []
        for contract, case, expected in scenarios(base):
            result = run_case(contract, case, 'awake_pattern')
            row = inspect(result, contract, case, expected)
            print(case['id'], row['failures'] or 'as expected', flush=True)
            results.append(row)
    passed = all(not r['failures'] for r in results)
    with output.open('x') as stream:
        json.dump(dict(source=ADVISORY, advisory_only=True, command_authority=False,
                       physical_merge_qualified=False, qualification_credit=False,
                       expectations_met=passed, cases=results), stream, allow_nan=False, indent=2)
    return 0 if passed else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    sys.exit(main(parser.parse_args().output))
