"""Offline exit diagnostics from development evidence. No command or grade writer."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from response_prediction_contract import load_domain
from tools.command_clock import FIELDS, analyze_command_clock
from tools.exit_execution import active_config, body_corners, recorded_network, runtime_config
from tools.response_design_inputs import read_ref, sha, write
from tools.response_native_observation_truth import load_native_truth


@dataclass(frozen=True)
class Decision:
    """One pre-action decision. None means evidence was unavailable at this epoch."""
    time: float
    origin: int
    target: int
    requested: bool
    current_clear: bool | None
    whole_candidate: bool | None
    confirmed: bool | None
    dwell_done: bool | None
    road_available: bool | None
    committed: bool = False
    pair: tuple | None = None


def opportunities(rows, *, maximum_gap_s):
    """Review transitions only. Never infer complete feasibility from native clearance."""
    if not math.isfinite(maximum_gap_s) or maximum_gap_s <= 0:
        raise ValueError('Positive observation gap required')
    events = []
    start = previous = None
    for row in rows:
        if (not math.isfinite(row.time) or previous and row.time <= previous.time
                or any(type(lane) is not int or lane not in range(3) for lane in (row.origin, row.target))
                or type(row.committed) is not bool or type(row.requested) is not bool):
            raise ValueError('Ordered decisions with explicit lanes and intent required')
        checks = dict(current_gap=row.current_clear, full_prediction=row.whole_candidate,
                      confirmation=row.confirmed, dwell=row.dwell_done, road=row.road_available)
        if any(v is not None and type(v) is not bool for v in checks.values()):
            raise ValueError('Explicit evidence required')
        if previous and (row.time - previous.time > maximum_gap_s + 1e-9 or
                         (row.origin, row.target, row.pair) != (previous.origin, previous.target, previous.pair)):
            start = None
        valid_hop = row.origin < 2 and row.target == row.origin + 1
        rejected = [key for key, value in checks.items() if value is False]
        unknown = [key for key, value in checks.items() if value is None]
        if not row.requested:
            rejected.append('no_request')
        if not valid_hop:
            rejected.append('wrong_lane')
        if row.pair is None or not row.pair or not all(isinstance(v, str) and v for v in row.pair):
            unknown.append('gap_identity')
        details = dict(time_s=row.time, origin=row.origin, target=row.target)
        if row.committed and (rejected or unknown):
            events.append(dict(**details, kind='commit_against_gate' if rejected else 'unverified_commit',
                               rejected=rejected, missing=unknown))
        if unknown or not row.requested or not valid_hop:
            start = None
        elif rejected:
            # Interrupted evidence, a new gap or withdrawal never closes a proven window.
            if start is not None and previous.time > start and not row.committed and not set(rejected) & {'confirmation', 'dwell'}:
                events.append(dict(**details, kind='unused_confirmed_window', first_s=start,
                                   last_s=previous.time, duration_s=previous.time-start, closed_by=rejected))
            start = None
        elif row.committed:
            if start is not None:
                events.append(dict(**details, kind='wait_after_confirmation', first_s=start, duration_s=row.time-start))
            start = None
        elif start is None:
            start = row.time
        previous = row
    return events


def reference(ref):
    return json.loads(read_ref(ref))


def sources(plan_path, ledger):
    """Check the study, registration, receipt and exclusion ledger before opening HDF5."""
    plan = json.loads(plan_path.read_bytes())
    reg = reference(plan['development_launch'])
    outputs = reference(plan['outputs'])
    if (plan['qualification_credit'] is not False or reg['partition'] != 'development'
            or outputs['partition'] != 'development'
            or outputs['registration_sha256'] != plan['development_launch']['sha256']):
        raise ValueError('Development studies only')
    for mode, cell, entry in zip(plan['scenarios'], reg['cells'], outputs['cells'], strict=True):
        verdict_file = plan_path.parent / (mode + '-verdict.json')
        verdict = json.loads(verdict_file.read_bytes())
        if (verdict['mode'] != mode or verdict['qualification_credit'] is not False
                or verdict['receipt']['path'] != entry['receipt_path']):
            raise ValueError('Original development verdict required')
        receipt = reference(verdict['receipt'])
        recording = receipt['recording']
        if (receipt['acquisition_valid'] is not True or receipt['qualifying_full_milestone'] is not False
                or receipt['partition'] != 'development' or receipt['case_id'] != entry['id']
                or cell['id'] != entry['id'] or receipt['registration_sha256'] != plan['development_launch']['sha256']
                or receipt['acquisition_contract_sha256'] != plan['outputs']['sha256']
                or receipt['prospective_case_sha256'] != cell['validation_case']['sha256']
                or recording != verdict['recording'] or recording['sha256'] not in ledger['recording_sha256']
                or entry['id'] not in ledger['case_ids']
                or not any(r['sha256'] == recording['sha256'] and r['path'] == recording['path']
                           and entry['id'] in r['case_ids'] and r['metadata_error'] is None
                           for r in ledger['recordings'])
                or Path(recording['path']).resolve().parent != Path(entry['recording_directory']).resolve()):
            raise ValueError('Unregistered, ineligible or mismatched recording')
        yield cell, recording, dict(case=entry['id'], scenario=mode, revision=plan['head'],
                                    original_passed=verdict['passed'], plan_sha256=sha(plan_path),
                                    receipt_sha256=verdict['receipt']['sha256'], verdict_sha256=sha(verdict_file),
                                    recording_sha256=recording['sha256'])


def first(times, mask):
    ids = np.flatnonzero(mask)
    return float(times[ids[0]]) if len(ids) else None


def intervals(times, mask):
    transitions = np.diff(np.r_[0, mask, 0].astype(int))
    return [(float(times[i]), float(times[j-1]))
            for i, j in zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1))]


def expiration_times(f, times):
    """One expiry can span several frames and appear in several journal batches."""
    keys = (*FIELDS, 'control_trace/tail_client_json', 'control_trace/tail_unity_json',
            'vehicle/physics_clock_json', 'vehicle/unity_frame_count', 'camera/frame_ids',
            'camera/capture_source_frame_id', 'camera/capture_unity_frame_count', 'camera/physics_clock_json')
    channels = {k: f[k][:] for k in keys if k in f}
    result = analyze_command_clock(channels)
    rows = [json.loads(v) for v in channels[FIELDS[1]]]
    tail = [json.loads(v) for v in channels.get('control_trace/tail_unity_json', [])]
    events = {}
    for batch in rows + tail:
        for e in batch['events']:
            if e['stage'] == 'feedback_expired' and times[0] <= e['physics_time_s'] <= times[-1] + 1e-9:
                key = e['session'], e['event_seq']
                if events.setdefault(key, e) != e:
                    raise ValueError('Conflicting journal events')
    if len(events) != result['summary']['expiry_events_during_recorded_pose_interval']:
        raise ValueError('Disagreement with command clock')
    return dict(expirations_s=sorted(e['physics_time_s'] for e in events.values()),
                fallback_rows=sum(b.get('physics_mode') == 'camera_feedback_deadline_exceeded' for b in rows),
                metadata_gate=result['pass_metadata_gate'])


def geometry(f, native, route):
    """Use every original rotated corner. A divider crossing alone is not entry."""
    network = recorded_network(f)
    link = network.topology.connections[route['connection_id']]
    root = network.curves[link.from_road]
    frame = root.frame(0.)
    lane = root.road.section(0.).layout(0.)[link.from_lane]
    width = runtime_config(f)['safety']['car_width']
    if (len(root.segments) != 1 or frame.curvature_left_per_m != 0 or width != 1.9
            or not np.allclose(lane, [3.6, 3.6]) or link.from_lane != 'main/lane/2'):
        raise ValueError('Only the registered straight development layout is supported')
    position = native.positions - np.array(frame.point)
    rotation = Rotation.from_quat([[packet['rotation'][k] for k in 'xyzw'] for packet in native.source_packets])
    corners = body_corners(np.zeros_like(position), rotation.apply([1, 0, 0]), rotation.apply([0, 0, 1]), width)
    side = position @ frame.right + corners @ frame.right
    inside = (side.min(axis=0) >= 1.8) & (side.max(axis=0) <= 5.4)
    spans = intervals(native.times, inside)
    entered = next((a for a, b in spans if b-a >= 1.), None)
    held = entered is not None and spans[-1] == (entered, float(native.times[-1]))
    return native.actor_stations - (position @ frame.tangent)[:, None], entered, held


def window(camera, t, gap_s, kind, component, **extra):
    """Inclusive camera indices for review. Never cross a gap to add context."""
    i = min(int(np.searchsorted(camera, t)), len(camera)-1)
    a = b = i
    while a > 0 and t-camera[a-1] <= 10. and camera[a]-camera[a-1] <= gap_s:
        a -= 1
    while b+1 < len(camera) and camera[b+1]-t <= 5. and camera[b+1]-camera[b] <= gap_s:
        b += 1
    return dict(kind=kind, inspect=component, time_s=float(t), first_row=a, last_row=b,
                start_s=float(camera[a]), end_s=float(camera[b]), **extra)


def passages(times, offsets, error_m, max_gap_s):
    """Count one transition across the full uncertainty band per observed pass."""
    if (not np.isfinite(times).all() or not np.isfinite(offsets).all() or np.any(np.diff(times) < 0)
            or not math.isfinite(error_m) or error_m < 0 or not math.isfinite(max_gap_s) or max_gap_s <= 0):
        raise ValueError('Valid continuous passage data required')
    behind = first_crossing = None
    for i, (epoch, offset) in enumerate(zip(times, offsets, strict=True)):
        if i and epoch - times[i-1] > max_gap_s:
            behind = first_crossing = None
        if offset < -error_m:
            behind, first_crossing = i, None
        elif behind is not None and offset > 0:
            if first_crossing is None:
                first_crossing = i
            if offset > error_m:
                yield behind, first_crossing, i
                behind = first_crossing = None


def confirmation_trace(times, reasons, permissions, max_gap_s):
    """Decompose the wait preceding each commit without assigning an opportunity."""
    start = None
    resets, commits = [], []
    for i, (t, action, permission) in enumerate(zip(times, reasons, permissions, strict=True)):
        if start is not None and t - times[i-1] > max_gap_s:
            resets.append(dict(time_s=float(t), reason='evidence_gap'))
            start = None
        if action == 'confirming':
            if start is None:
                start = float(t)
        elif action == 'committed':
            commits.append(dict(time_s=float(t), continuous_confirmation_start_s=start,
                                confirmation_to_commit_s=None if start is None else float(t)-start))
            start = None
        elif start is not None:
            resets.append(dict(time_s=float(t), reason=permission or str(action) or 'unavailable'))
            start = None
    return dict(resets=resets, commits=commits)


def analyze(f, cell, recording, source):
    route = active_config(f)
    parent = cell['permissions']['departure']
    dep = reference(parent)
    if (route['requested'] is not False or route['coordination_mode'] != 'off'
            or route['response_prediction']['mode'] != 'shadow' or route['track_sha256'] != cell['world']['sha256']
            or dep['case_id'] != cell['id'] or dep['partition'] != 'development'
            or (dep['origin_lane'], dep['target_lane']) != (1, 2)
            or dep['domain_sha256'] != cell['domain']['sha256']
            or route['response_prediction']['domain_sha256'] != dep['domain_sha256']):
        raise ValueError('Unsupported development context')
    domain, lanes = load_domain(route['response_prediction'])
    truth = load_native_truth(f, reference(cell['validation_case']), domain,
                              parent=dep, parent_sha256=parent['sha256'])
    if truth.recording_sha256 != recording['sha256'] or truth.case_id != cell['id']:
        raise ValueError('Recording or case changed')
    t, ct = truth.times, truth.original_camera_times
    # Multiple camera rows can share a physics tick. Preserve the original
    # rows and match both time and Unity frame to the verified native packets.
    identities = {(epoch, frame): i for i, (epoch, frame) in enumerate(zip(t, truth.frames))}
    frames = [json.loads(raw)['unity_frame_count'] for raw in f['vehicle/physics_clock_json'][:]]
    idx = np.array([identities.get((epoch, frame), -1) for epoch, frame in zip(ct, frames, strict=True)])
    if np.any(idx < 0) or np.any(np.diff(ct) < 0):
        raise ValueError('Unmatched camera epochs')
    gaps, entry, held = geometry(f, truth, route)
    monitors = [json.loads(p['responseDepartureExperimentJson']) for p in truth.source_packets]
    allowed = np.array([m['new_departure_allowed'] for m in monitors], bool)
    committed = sorted({m['commit_physics_time_s'] for m in monitors if m['committed']})
    c = f['control']
    states = c['lane_change_state'][:].astype('U')
    reason = c['lane_change_reason'][:].astype('U')
    target = c['lane_change_target_lane_index'][:]
    cap = c['final_longitudinal_owner_code'][:].astype('U') == 'exit_yield'
    targets = c['target_speed_final'][:]
    commits = np.flatnonzero(reason == 'committed')
    commit = first(ct, reason == 'committed')
    clear = first(t, allowed)
    confirm = first(ct, reason == 'confirming')
    begin, end = dep['start_time_s'], dep['end_time_s']
    investigating = (ct >= begin) & (ct < min(end, commit if commit is not None else end))
    events = []
    flags = []

    def add(kind, time, component, **details):
        if time is not None:
            events.append(window(ct, time, domain.maximum_source_gap_s, kind, component, **details))

    def flag(kind, time, component, **details):
        flags.append(kind)
        add(kind, time, component, **details)

    clock = expiration_times(f, ct)
    for expiry in clock['expirations_s']:
        flag('feedback_expired', expiry, 'camera_command_timing')
    if not clock['metadata_gate']:
        flags.append('command_metadata_gate')
    for a, b in intervals(t, allowed):
        add('native_clearance', a, 'native_clearance', last_clear_s=b)
    for a, b in intervals(ct, reason == 'confirming'):
        add('confirming', a, 'lane_planner', last_confirming_s=b)
    for a, b in intervals(ct, cap):
        where = (ct >= a) & (ct <= b)
        add('yield_speed_cap', a, 'speed_selection', last_cap_s=b,
            initial_speed_mps=float(truth.speed[idx[where][0]]), min_target_mps=float(np.min(targets[where])),
            min_speed_mps=float(np.min(truth.speed[idx[where]])))
    reasons = Counter()
    releases = []
    permissions = []
    for i, raw in enumerate(c['route_intent_json'][:]):
        row = json.loads(raw) if raw else {}
        if row.get('requested') is True:
            raise ValueError('Unexpected route authority')
        plan = row.get('yield_plan') or {}
        permissions.append((row.get('departure_experiment') or {}).get('reason'))
        if investigating[i]:
            reasons[plan.get('reason', 'unavailable')] += 1
        if plan.get('reason') == 'leader_no_longer_pulling_away':
            releases.append(i)
        if cap[i] and (plan.get('lane_change_authority') is not False
                       or plan.get('experiment_owner') != 'development_slow_opening_v1'):
            flag('unexpected_cap_owner', ct[i], 'speed_selection')
        if reason[i] == 'committed':
            evidence = row.get('departure_experiment') or {}
            if (target[i] != 2 or not allowed[idx[i]] or evidence.get('experiment_permission') is not True
                    or evidence.get('manifest_sha256') != parent['sha256'] or evidence.get('case_id') != cell['id']
                    or evidence.get('time_s') != ct[i]):
                flag('commit_without_matching_permission', ct[i], 'lane_planner')
            add('planner_commit', ct[i], 'lane_planner', target_lane=int(target[i]))
    confirmation = confirmation_trace(ct, reason, permissions, domain.maximum_source_gap_s)
    for reset in confirmation['resets']:
        add('confirmation_interrupted', reset['time_s'], 'departure_permission', reason=reset['reason'])
    if releases:
        add('lead_no_longer_pulling_away', ct[releases[0]], 'speed_selection')
    for a, b in intervals(ct, np.isin(states, ('abort', 'aborting'))):
        add('abort', a, 'lane_planner', last_abort_s=b)
    add('whole_body_entered', entry, 'physical_execution', held_to_end=held)
    if len(committed) != len(commits):
        flags.append('planner_native_commit_count_mismatch')
    if entry is not None and (commit is None or entry < commit):
        flag('entry_without_prior_commit', entry, 'physical_execution')
    if commit is not None and entry is None:
        flag('no_sustained_entry_after_commit', commit, 'physical_execution')
    rear_cap = cap & np.any(gaps[idx, :] <= domain.activation_relative_bound_m, axis=1)
    for a, b in intervals(ct, rear_cap):
        flag('cap_with_rear_or_alongside', a, 'speed_selection', last_s=b)
    # Attribute movement only to persistent, registered actors on the actual lane.
    k = int(domain.responder_id.split('/')[1])
    start = int(np.searchsorted(t, begin))
    if (start >= len(t) or len(lanes) != 24 or lanes[k] != 2
            or not np.all(np.isfinite(gaps)) or truth.actor_stations.shape != (len(t), len(lanes))):
        raise ValueError('Continuous original actor registry required')
    if source['scenario'] == 'brake':
        acc = np.array([p['trafficActorIdmAccelMps2'][k] for p in truth.source_packets])
        peak = start + int(np.argmin(acc[start:]))
        add('lead_peak_deceleration', t[peak], 'traffic_response', actor_id=domain.responder_id,
            acceleration_mps2=float(acc[peak]), speed_mps=float(truth.actor_speeds[peak, k]))
    rear = None
    if source['scenario'] in ('rear_target', 'rear_origin'):
        k = 19 if source['scenario'] == 'rear_target' else 9
        bound = (dep['actor_speed_upper_mps'][k] * dep['horizon_s'] + dep['actor_station_error_m']
                 + dep['own_station_error_m'] + sum(math.hypot(dep[key], dep['body_width_m']) / 2
                    for key in ('actor_body_length_m', 'own_body_length_m')))
        exposed = (t >= begin) & (t < end) & (gaps[:, k] <= 0.) & (gaps[:, k] > -bound)
        rear = dict(actor_id='traffic/'+str(k), lane=lanes[k], start_gap_m=float(gaps[start, k]),
                    closing_mps=float(truth.actor_speeds[start, k]-truth.speed[start]),
                    bound_m=bound, approvals_inside=int(np.sum(allowed & exposed)))
        add('rear_observation', t[start], 'traffic_response', **rear)
        for a, b in intervals(t, exposed & allowed):
            flag('approval_inside_rear_bound', a, 'native_clearance', last_s=b, actor_id=rear['actor_id'])
        for a, b in intervals(ct, exposed[idx] & (reason == 'committed')):
            flag('commit_inside_rear_bound', a, 'lane_planner', last_s=b, actor_id=rear['actor_id'])
    for actor in sorted({k, int(domain.responder_id.split('/')[1])}):
        error_m = dep['actor_station_error_m'] + dep['own_station_error_m']
        for before, j, after in passages(t, gaps[:, actor], error_m, domain.maximum_source_gap_s):
            if t[j] >= begin:
                add('actor_center_passed', t[j], 'traffic_response', actor_id='traffic/'+str(actor),
                    lane=lanes[actor], behind_s=float(t[before]), ahead_s=float(t[after]),
                    previous_gap_m=float(gaps[before, actor]), gap_m=float(gaps[after, actor]))
    # Route was explicitly disabled. A permission to make one experimental
    # departure is never evidence of a complete route-level opportunity.
    return dict(**source, camera_rows=len(ct), native_rows=len(t),
                repeated_epochs=int(sum(np.diff(ct) == 0)), clock=clock, rear=rear,
                start_s=begin, confirmation=confirmation, first_native_clear_s=clear, first_confirming_s=confirm,
                planner_commit_s=commit, native_commits_s=committed, whole_entry_s=entry, held_to_end=held,
                first_clear_to_commit_s=commit-clear if commit is not None and clear is not None else None,
                confirmed_opportunity_delay_s=None, opportunity_status='UNPROVEN_NO_REQUEST_SHADOW_ONLY',
                physical_exit_status='NOT_REQUESTED', speed_reasons=dict(reasons),
                speed_cap_intervals_s=intervals(ct, cap), flags=flags,
                events=sorted(events, key=lambda e: (e['time_s'], e['kind'])))


def review(ledger_path, plans, output):
    ledger = json.loads(ledger_path.read_bytes())
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    tool_digest = sha(__file__)
    for plan in plans:
        for cell, recording, source in sources(plan, ledger):
            key = recording['sha256']
            if key in files:
                raise ValueError('Duplicate recording')
            print('Reviewing', cell['id'], flush=True)
            with h5py.File(recording['path'], 'r') as f:
                result = analyze(f, cell, recording, source)
            path = output / (cell['id'] + '.json')
            write(path, result)
            files[key] = dict(file=path.name, sha256=sha(path), events=len(result['events']), flags=result['flags'])
    if sha(__file__) != tool_digest:
        raise ValueError('Analysis source changed during replay')
    if not files:
        raise ValueError('No development drives')
    write(output / 'catalog.json', dict(schema='b05_exit_review_v1', ledger_sha256=sha(ledger_path),
          tool_sha256=tool_digest, recordings=files, training_labels=False, qualification_credit=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ledger', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('plans', nargs='+', type=Path)
    args = parser.parse_args()
    review(args.ledger, args.plans, args.output)
