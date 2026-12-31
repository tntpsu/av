"""Explain completed two-hop development results. This tool never schedules or grades a drive."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import h5py
import numpy as np

from behavior.response_native_qualification import NativeQualification
from data.native_observations import verify_isolated_writer
from response_prediction_contract import load_domain
from tools.exit_event_review import Decision, passages, reference, window
from tools.exit_execution import active_config, recorded_network
from tools.exit_replay import camera_reason, opportunity_events, runs
from tools.response_design_inputs import sha, write


def gap_pair(gaps, lanes, target, error):
    """Nearest confirmed front/rear identities, including explicit open ends."""
    eligible = [(float(g), i) for i, (g, lane) in enumerate(zip(gaps, lanes, strict=True)) if lane == target]
    if not eligible or any(not np.isfinite(g) or abs(g) <= error for g, _ in eligible):
        return None
    pair = []
    for sign, name in ((1, 'front'), (-1, 'rear')):
        choices = sorted((sign*g, k) for g, k in eligible if sign*g > 0)
        if len(choices) >= 2 and choices[1][0]-choices[0][0] <= 2*error:
            return None
        pair.append('traffic/'+str(choices[0][1]) if choices else 'open_'+name)
    return tuple(pair)


def evidence(row, clock, hop, digest, pair, supported, commit):
    """Only positive recorded evidence can open an opportunity. No timer reconstruction."""
    origin, target = hop
    t = clock['physics_time_s']
    diag = row.get('decision_diagnostics') or {}
    c = row.get('coordination_decision') or {}
    d = Decision(t, origin, target, row.get('requested') is True, None, None, None, None,
                 None, committed=commit)
    if (not supported or not d.requested or row.get('source_available') is not True
            or row.get('time_s') != t or diag.get('time_s') != t or diag.get('physical_lane') != origin
            or diag.get('read_only') is not True or diag.get('command_authority') is not False
            or any((row.get('traffic') or {}).get(k) is not True for k in ('fresh', 'rear', 'side', 'front'))):
        return d
    statuses = {k: {'pass': True, 'fail': False}.get(v.get('status'))
                for k, v in diag.get('checks', {}).items()}
    def all_checks(*names):
        values = [statuses.get(name) for name in names]
        return False if False in values else (None if None in values else True)

    path = c.get('path') or {}
    full = None
    if (c.get('time_s') == t and c.get('model_qualification_sha256') == digest
            and c.get('source_unity_frame_count') == clock['unity_frame_count']
            and c.get('exit_goal_lane') == 2 and c.get('preparation_target_lane') == target
            and (path.get('from_lane'), path.get('to_lane')) == hop
            and set(c.get('branches') or {}) == {'open', 'hold', 'close'}
            and sorted(c.get('retained_modes') or []) == ['close', 'hold', 'open']
            and c.get('confirmation_basis') == 'current_measured_gap_then_fresh_trajectory'):
        full = {'pass': True, 'blocked': False}.get(c.get('result'))
    confirmation = c.get('current_gap_confirmation') or {}
    confirmed = None
    elapsed, required = confirmation.get('elapsed_s'), confirmation.get('required_s')
    if (confirmation.get('basis') == 'existing_current_measured_gap'
            and confirmation.get('time_s') == t and confirmation.get('target_lane') == target
            and all(type(x) in (int, float) and np.isfinite(x) and x >= 0 for x in (required, elapsed))):
        confirmed = elapsed >= required and statuses.get('confirmation') is not False
    cooldown = (diag.get('timing') or {}).get('cooldown_remaining_s')
    dwell = cooldown == 0 if type(cooldown) in (int, float) and np.isfinite(cooldown) else None
    # Mapped crossing and remaining road may be unevaluated even on a recorded model pass.
    return replace(d, pair=pair, current_clear=statuses.get('lane_change_current_gap'),
                   whole_candidate=full, confirmed=confirmed, dwell_done=dwell,
                   road_available=all_checks('mapped_lane_permission', 'traffic_coverage',
                                             'mapped_crossing', 'remaining_road', 'navigation_admission',
                                             'minimum_speed', 'maneuver_time', 'control_regime'))


def support(row):
    """Surface every missing or negative condition without filling gaps retrospectively."""
    checks = dict(request=row.requested, current_gap=row.current_clear,
                  full_prediction=row.whole_candidate, confirmation=row.confirmed,
                  dwell=row.dwell_done, road=row.road_available,
                  gap_identity=None if not row.pair else True)
    return tuple(name+'_'+('missing' if value is None else 'failed')
                 for name, value in checks.items() if value is not True)


def decision_events(rows, brakes, limit):
    """A repeated camera tick cannot supply an extra interval of confirmation."""
    events, group, commands = [], [], []
    for i, (row, brake) in enumerate(zip(rows, brakes, strict=True)):
        if i and row.time < rows[i-1].time:
            raise ValueError('Reversed time')
        if (i and row.time == rows[i-1].time) or (i+1 < len(rows) and row.time == rows[i+1].time):
            events.extend(opportunity_events(group, commands, limit))
            group, commands = [], []
            if row.committed:
                events.extend(opportunity_events([row], [brake], limit))
            continue
        group.append(row)
        commands.append(brake)
    return events + opportunity_events(group, commands, limit)


def observed_pass(t, gaps, commit, error, limit):
    """An already-ahead vehicle is not an observed pass. Require continuity through commit."""
    last = int(np.searchsorted(t, commit, side='right'))-1
    if last < 0 or gaps[last] <= error or commit-t[last] > limit:
        return None
    crossed = list(passages(t[:last+1], gaps[:last+1], error, limit))
    if crossed:
        a, b, c = crossed[-1]
        if np.all(np.diff(t[a:last+1]) <= limit) and np.all(gaps[c:last+1] > error):
            return dict(behind_s=float(t[a]), crossing_s=float(t[b]), ahead_s=float(t[c]),
                        ahead_at_commit_m=float(gaps[last]))
    return None


def analyze(f, result, inputs, native):
    route = active_config(f)
    domain, lanes = load_domain(route['response_prediction'])
    limit = domain.maximum_source_gap_s
    error = native.scope['own_station_error_m'] + native.scope['actor_station_error_m']
    root = recorded_network(f).curves['main']
    if (route['requested'] is not True or route['track_sha256'] != inputs['track_sha256']
            or route['response_prediction'].get('qualification_sha256') != native.receipt_sha256
            or route['response_prediction'].get('mode') != 'enabled'
            or len(root.segments) != 1 or root.frame(0.).curvature_left_per_m != 0
            or tuple(lanes) != tuple(native.scope['actor_lanes']) or len(lanes) != 24):
        raise ValueError('Expected a source-bound, requested straight-road development run')
    verify_isolated_writer(f)
    v, c = f['vehicle'], f['control']
    clocks = [json.loads(x) for x in v['physics_clock_json'][:]]
    t = np.asarray([x['physics_time_s'] for x in clocks])
    rows = [json.loads(x) if x else {} for x in c['route_intent_json'][:]]
    reasons = c['lane_change_reason'].asstr()[:]
    brakes = c['brake'][:]
    frame = root.frame(0.)
    gaps = v['traffic_actor_station_m'][:] - ((v['position'][:]-frame.point) @ frame.tangent)[:, None]
    monitors = v['response_qualification_json'][:]
    feedback = c['lane_feedback_json'][:]
    health = f['perception/perception_health_status'].asstr()[:]
    commits = np.flatnonzero(reasons == 'committed')
    if (not np.isfinite(t).all() or np.any(np.diff(t) < 0) or not np.isfinite(brakes).all()
            or not np.isfinite(gaps).all() or gaps.shape != (len(t), 24)
            or np.any(v['traffic_actor_count'][:] != 24) or len(commits) > 2
            or list(t[commits]) != result['commit_seconds']
            or any(len(x) != len(t) for x in (rows, reasons, brakes, monitors, feedback, health))):
        raise ValueError('Unaligned recording, actor registry or commit history')
    hops, events = [], []
    for origin, actor in enumerate((12, 20)):
        begin = result['first_whole_body_entry_seconds'][origin]
        if begin is None or (origin and len(commits) < 1):
            break
        start = int(np.searchsorted(t, begin))
        stop = int(commits[origin]+1) if origin < len(commits) else len(t)
        if stop <= start:
            raise ValueError('Commit order differs from physical entries')
        decisions, reasons_by_row = [], []
        for i in range(start, stop):
            clock, row = clocks[i], rows[i]
            issue = camera_reason(json.loads(feedback[i]) if feedback[i] else {}, health[i])
            try:
                native.check_current(dict(responseQualificationJson=monitors[i]),
                                     frame=clock['unity_frame_count'], time_s=t[i])
            except ValueError:
                issue = issue or 'missing_native_support'
            pair = gap_pair(gaps[i], lanes, origin+1, error)
            decisions.append(evidence(row, clock, (origin, origin+1), native.receipt_sha256,
                                      pair, not issue, bool(reasons[i] == 'committed')))
            coord = row.get('coordination_decision') or {}
            reasons_by_row.append((str(reasons[i]), (row.get('yield_plan') or {}).get('reason'),
                                   coord.get('result'), coord.get('reason'), issue,
                                   support(decisions[-1]), decisions[-1].pair))
        spans = [dict(first_row=start+i, last_row=start+j, start_s=float(t[start+i]),
                      end_s=float(t[start+j]), planner=r[0], speed=r[1], prediction=r[2],
                      prediction_reason=r[3], support_issue=r[4], constraints=r[5], gap=r[6])
                 for i, j, r in runs(t[start:stop], reasons_by_row, limit)]
        for item in decision_events(decisions, brakes[start:stop], limit):
            events.append(window(t, item['time_s'], limit, item['kind'], 'decision_review', evidence=item))
        for span in spans:
            if span['support_issue'] or span['prediction'] == 'blocked':
                events.append(window(t, span['start_s'], limit, span['support_issue'] or 'prediction_blocked',
                                     'decision_review', evidence=span))
        commit = float(t[stop-1]) if origin < len(commits) else None
        passage = None
        if result['case'] == 'opening' and commit is not None:
            if lanes[actor] != origin+1:
                raise ValueError('Wrong opening actor lane')
            passage = observed_pass(t, gaps[:, actor], commit, error, limit)
            if passage:
                events.append(window(t, passage['crossing_s'], limit, 'observed_pass',
                                     'traffic_response', actor=actor, evidence=passage))
        first = next((x.time for j, x in enumerate(decisions)
                      if not support(x) and (not j or decisions[j-1].time != x.time)
                      and (j+1 == len(decisions) or decisions[j+1].time != x.time)), None)
        hops.append(dict(origin=origin, target=origin+1, commit_s=commit, passage=passage,
                         first_fully_supported_s=first,
                         whole_entry_s=result['first_whole_body_entry_seconds'][origin+1],
                         decision_spans=spans))
    if result['timing_expirations']:
        for expiry in reference(result['clock'])['times_s']:
            if t[0] <= expiry <= t[-1]:
                events.append(window(t, expiry, limit, 'feedback_expired', 'camera_command_timing'))
    return dict(case=result['case'], recording_sha256=result['recording']['sha256'],
                original_status=result['status'], original_failures=result['failures'],
                original_physical_exit=result['physical_exit'], hops=hops,
                events=sorted(events, key=lambda e: e['time_s']),
                command_authority=False, qualification_credit=False, training_ready=False)


def load_result(path):
    result = json.loads(path.read_bytes())
    if (result['case'] not in ('two_clear', 'opening') or result['status'] not in ('PASS', 'NOT_MET')
            or result['qualification_credit'] is not False or result['output_qualification_issued'] is not False):
        raise ValueError('Finished development results only')
    receipt = reference(result['capture'])
    if (receipt['partition'] != 'development' or receipt['acquisition_valid'] is not True
            or receipt['qualification_credit'] is not False or receipt['case'] != result['case']
            or receipt['recording'] != result['recording']):
        raise ValueError('Unmatched development acquisition')
    ex = reference(receipt['execution'])
    inputs, case = reference(ex['inputs']), reference(ex['case'])
    proof = ex['evidence']
    recording = Path(result['recording']['path'])
    if (ex['qualification_credit'] is not False or inputs['qualification_credit'] is not False
            or inputs['partition'] != 'development' or case['partition'] != 'development'
            or inputs['case'] != result['case'] or case['id'] != ex['entry']['id']
            or case['track_sha256'] != inputs['track_sha256'] or case['qualification'] != proof
            or inputs['environment']['AV_RESPONSE_QUALIFICATION_SHA256'] != proof['sha256']
            or ex['entry']['receipt_path'] != result['capture']['path']
            or recording.resolve().parent != Path(ex['entry']['recording_directory']).resolve()
            or sha(recording) != result['recording']['sha256']):
        raise ValueError('Files differ from the original development chain')
    reference(result['clock'])
    reference(result['physical'])
    certificate = reference(proof)
    native = NativeQualification(proof['sha256'], certificate['native_scope'], certificate['operating_profile'])
    with h5py.File(recording, 'r') as f:
        return analyze(f, result, inputs, native)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('completed_review', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    write(args.output, load_result(args.completed_review))
