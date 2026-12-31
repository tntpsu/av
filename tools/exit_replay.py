"""Review completed development drives. Never import or start a capture worker."""
import argparse
from collections import Counter
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from tools.coordinated_prediction_validation import completed_artifact

from response_prediction_contract import load_domain
from tools import exit_event_review as review
from tools.exit_execution import active_config, recorded_network
from tools.response_design_inputs import sha, write


def runs(times, values, max_gap):
    """Inclusive runs of equal observations, without inventing time between samples."""
    start = 0
    for i in range(1, len(times) + 1):
        if i == len(times) or values[i] != values[start] or times[i] - times[i-1] > max_gap:
            yield start, i-1, values[start]
            start = i


def opportunity_events(rows, brakes, max_gap):
    """Require recorded pre-action evidence for the same confirmed gap."""
    if len(rows) != len(brakes) or not np.isfinite(brakes).all():
        raise ValueError('One brake sample per decision required')
    events = review.opportunities(rows, maximum_gap_s=max_gap)
    for event in list(events):
        if 'first_s' not in event:
            continue
        # A braking command is worth inspecting, not a counterfactual fault.
        stop = event.get('last_s', event['time_s'])
        active = [r.time for r, b in zip(rows, brakes) if b > 0 and not r.committed
                  and event['first_s'] <= r.time <= stop]
        if active:
            events.append(dict(kind='braking_during_confirmed_wait', time_s=active[0],
                               last_s=active[-1], origin=event['origin'], target=event['target']))
    return events


def camera_reason(fb, health):
    if fb.get('paint_identity_unique') is False or 'ambig' in str(fb.get('image_reason', '')):
        return 'ambiguous_paint'
    if (fb.get('pose_available') is not True or fb.get('paint_identity_unique') is not True
            or (fb.get('state') or {}).get('clearance_budget_met') is not True
            or fb.get('local_candidate_eligible') is not True or health != 'healthy'):
        return 'perception_support_missing'
    return ''


def close_encounters(gaps, side, lanes, dep, half_width, half_length):
    """Projected rectangles on this straight, fixed-lane chart. A screen, never a collision claim."""
    width = half_width[:, None] + dep['body_width_m']/2
    length = half_length[:, None] + dep['actor_body_length_m']/2
    buffer = dep['actor_station_error_m'] + dep['own_station_error_m']
    lateral = abs(side[:, None] - np.asarray(lanes)[None, :])
    return (lateral <= width) & (abs(gaps) <= length + buffer)


def forecast_residual(packet, actor, lane, start_station, dt, observed):
    """All-mode position range at the actual measurement time. Never fit a branch to outcomes."""
    if (packet['command_authority'] is not False or packet['qualified_for_admission'] is not False
            or packet['pruned_modes'] != [] or set(packet['forecasts']) != {'open', 'hold', 'close'}):
        raise ValueError('Complete non-authoritative forecast required')
    positions = []
    for branch in packet['forecasts'].values():
        trace = branch['trace']
        grid = np.array([p['time_s'] for p in trace])
        if (not len(grid) or grid[0] != 0 or grid[-1] < dt or not np.all(np.diff(grid) > 0)
                or branch['source_time_s'] != packet['source_time_s']):
            raise ValueError('Missing prediction support')
        j = int(np.searchsorted(grid, dt))
        rows = [trace[i]['actors'][actor] for i in (0, j-1, j)]
        if (any(r['id'] != 'traffic/'+str(actor) or r['lane'] != lane
                or not np.isfinite(r['station_m']) for r in rows)
                or np.float32(rows[0]['station_m']) != np.float32(start_station)):
            raise ValueError('Actor identity or source mismatch')
        positions.append(float(np.interp(dt, grid[j-1:j+1], [r['station_m'] for r in rows[1:]])))
    lo, hi = min(positions), max(positions)
    return dict(min_m=lo, max_m=hi, observed_m=float(observed),
                outside_m=float(max(0., lo-observed, observed-hi)))


def compare_forecasts(refs, f, t, station, pre, actors, dep, limit):
    # Match original source and delivery. Do not inspect untrusted pickled inputs.
    frames = f['vehicle/unity_frame_count'][:]
    seen = set()
    for j, ref in refs:
        i = ref['source_recording_frame']
        if (type(i) is not int or not 0 <= i <= j or t[i] != ref['source_time_s']
                or t[j] != ref['recorded_time_s'] or frames[i] != ref['source_unity_frame_count']):
            raise ValueError('Forecast source mismatch')
        if not pre[i] or i in seen:
            continue
        seen.add(i)
        packet = completed_artifact(ref, f.filename)
        for seconds in (1., 3.):
            k = int(np.searchsorted(t, t[i]+seconds))
            if k >= len(t) or not pre[k] or np.any(np.diff(t[i:k+1]) > limit):
                continue
            for actor in actors:
                dt = float(t[k]-t[i])
                residual = forecast_residual(packet, actor, dep['actor_lanes'][actor],
                                             station[i, actor], dt, station[k, actor])
                yield dict(source_row=i, outcome_row=k, dt_s=dt, actor_id='traffic/'+str(actor),
                           forecast_sha256=ref['artifact_sha256'], **residual)


def series(t, start, stop, max_gap, invalid):
    """Return distinct measured epochs only. Reject a broken or contaminated window."""
    if start < t[0] or stop > t[-1]:
        return None
    a = np.searchsorted(t, start, side='right') - 1
    a = np.searchsorted(t, t[a])
    b = np.searchsorted(t, stop)
    if np.any(invalid[a:b+1]) or np.any(np.diff(t[a:b+1]) > max_gap):
        return None
    # First original row at each tick inside the interval. Preserve the row index.
    return np.r_[a, a+1+np.flatnonzero(np.diff(t[a:b+1]) > 0)]


def example(t, i, speed, station, actor_speed, gap, max_gap, invalid):
    """Causal two-second history and separate measured one/three second targets."""
    anchor = t[i]
    before = series(t, anchor-2., anchor, max_gap, invalid)
    after = series(t, anchor, anchor+3., max_gap, invalid)
    if (before is None or after is None or not len(before) or before[-1] != i
            or not all(np.isfinite(arr[before]).all() and np.isfinite(arr[after]).all()
                       for arr in (speed, station, actor_speed, gap))):
        return None
    history = [[int(k), float(t[k]-anchor), float(speed[k]), float(gap[k]),
                float(actor_speed[k])] for k in before]
    outcomes = []
    for horizon in (1., 3.):
        j = int(after[np.searchsorted(t[after], anchor+horizon)])
        dt = float(t[j]-anchor)
        distance = float(station[j])-float(station[i])
        outcomes.append(dict(row=j, dt_s=dt, displacement_m=distance, speed_mps=float(actor_speed[j]),
                             cv_error_m=distance-float(actor_speed[i])*dt))
    return dict(anchor_row=int(i), anchor_s=float(anchor), history=history, future=outcomes)


def explanation(a, motion):
    clear, commit, entered = (a[k] for k in ('first_native_clear_s', 'planner_commit_s', 'whole_entry_s'))
    confirmation = a['confirmation']['commits']
    c = confirmation[0]['continuous_confirmation_start_s'] if len(confirmation) == 1 else None
    def elapsed(start, stop):
        return None if start is None or stop is None else stop-start

    return dict(signal_s=motion['signal_s'], signal_to_entry_s=elapsed(motion['signal_s'], entered),
                window_to_first_clear_s=elapsed(a['start_s'], clear),
                first_clear_to_final_confirmation_start_s=elapsed(clear, c),
                final_confirmation_to_commit_s=elapsed(c, commit),
                commit_to_entry_s=elapsed(commit, entered),
                interrupted_confirmations=len(a['confirmation']['resets']),
                disposition=('entered_and_held' if a['held_to_end'] else
                             'check_commit' if commit is not None else
                             'no_observed_native_clearance' if clear is None else 'clearance_without_commit'))


def bind(catalog, key, info, source, motion):
    path = catalog / info['file']
    if path.resolve().parent != catalog.resolve() or sha(path) != info['sha256']:
        raise ValueError('Catalog entry changed')
    a = json.loads(path.read_bytes())
    if (any(a[name] != value for name, value in source.items()) or a['recording_sha256'] != key
            or motion['recording']['sha256'] != key or motion['qualification_credit'] is not False
            or a['opportunity_status'] != 'UNPROVEN_NO_REQUEST_SHADOW_ONLY'
            or a['physical_exit_status'] != 'NOT_REQUESTED' or a['confirmed_opportunity_delay_s'] is not None
            or len(a['events']) != info['events'] or info['flags'] != a['flags']
            or any(a[x] != motion[y] for x, y in (('first_native_clear_s', 'first_native_clear_s'),
                   ('planner_commit_s', 'commit_s'), ('whole_entry_s', 'whole_entry_s'),
                   ('held_to_end', 'held_to_end'), ('camera_rows', 'camera_rows')))):
        raise ValueError('Different study, acquisition, authority or motion review')
    return a


def read_channels(f, a, cell):
    dep = review.reference(cell['permissions']['departure'])
    route = active_config(f)
    domain, lanes = load_domain(route['response_prediction'])
    v, c = f['vehicle'], f['control']
    clocks = [json.loads(x) for x in v['physics_clock_json'][:]]
    t = np.asarray([x['physics_time_s'] for x in clocks])
    station = v['traffic_actor_station_m'][:].astype(float)
    actor_speed = v['traffic_actor_speed_mps'][:].astype(float)
    speed = v['speed'][:].astype(float)
    brake = c['brake'][:].astype(float)
    target = c['target_speed_final'][:].astype(float)
    network = recorded_network(f)
    root = network.curves[network.topology.connections[route['connection_id']].from_road]
    frame = root.frame(0.)
    pos = v['position'][:] - frame.point
    side = pos @ frame.right
    gaps = station - (pos @ frame.tangent)[:, None]
    if (route['requested'] is not False or route['coordination_mode'] != 'off'
            or route['response_prediction']['mode'] != 'shadow' or route['track_sha256'] != cell['world']['sha256']
            or dep['partition'] != 'development' or dep['case_id'] != cell['id']
            or tuple(dep['actor_lanes']) != tuple(lanes) or len(lanes) != 24
            or len(root.segments) != 1 or frame.curvature_left_per_m != 0
            or len(t) != a['camera_rows'] or np.any(np.diff(t) < 0)
            or station.shape != actor_speed.shape or station.shape != (len(t), 24)
            or np.any(v['traffic_actor_count'][:] != 24)
            or not all(len(x) == len(t) and np.isfinite(x).all()
                       for x in (speed, target, actor_speed, brake, gaps, side, t))):
        raise ValueError('Development-only straight-road recording with intact registry required')
    centers = [root.road.section(0.).layout(0.)[f'main/lane/{i}'][0] for i in lanes]
    rot = Rotation.from_quat(v['rotation'][:])
    corners = review.body_corners(np.zeros_like(pos), rot.apply([1, 0, 0]), rot.apply([0, 0, 1]),
                                  dep['body_width_m'], dep['own_body_length_m'])
    half_width = np.max(abs(corners @ frame.right), axis=0)
    half_length = np.max(abs(corners @ frame.tangent), axis=0)
    return (dep, domain, t, station, actor_speed, speed, brake, target, gaps,
            close_encounters(gaps, side, centers, dep, half_width, half_length))


def extract(f, a, cell, motion):
    dep, domain, t, station, velocity, speed, brake, target, gaps, proximity = read_channels(f, a, cell)
    limit = domain.maximum_source_gap_s
    pre = (t >= a['start_s']) & (t < dep['end_time_s'])
    if a['planner_commit_s'] is not None:
        pre &= t < a['planner_commit_s']
    c, v = f['control'], f['vehicle']
    owners = c['final_longitudinal_owner_code'].asstr()[:]
    cap = owners == 'exit_yield'
    reason = c['lane_change_reason'].asstr()[:]
    fb = c['lane_feedback_json'][:]
    health = f['perception/perception_health_status'].asstr()[:]
    perception = [camera_reason(json.loads(x) if x else {}, h) for x, h in zip(fb, health, strict=True)]
    invalid = np.array([bool(x) for x in perception])
    events = list(a['events'])
    evidence = []
    predictions = Counter()
    refs = []
    unexpected = np.zeros(len(t), dtype=bool)
    for j, raw in enumerate(c['route_intent_json'][:]):
        row = json.loads(raw) if raw else {}
        if row.get('requested') is True:
            raise ValueError('Route request in a no-request experiment')
        plan = row.get('yield_plan') or {}
        why = plan.get('reason', 'unavailable')
        decision = row.get('coordination_decision') or {}
        forecast = row.get('coordination_prediction') or {}
        if pre[j]:
            predictions[forecast.get('state', 'unknown')] += 1
        if forecast.get('state') == 'shadow' and forecast.get('delivery_kind') == 'bounded_background_snapshot':
            refs.append((j, forecast))
        unexpected[j] = cap[j] and (why != 'slow_opening' or plan.get('lane_change_authority') is not False)
        evidence.append((str(reason[j]), why, str(owners[j]), decision.get('result', 'unknown'),
                         decision.get('reason', 'unknown'), perception[j]))
    if len(evidence) != len(t) or len(perception) != len(t):
        raise ValueError('Misaligned diagnostics')

    def add(kind, i, component, **kw):
        events.append(review.window(t, t[i], limit, kind, component, **kw))

    def collect(mask, kind, component, **kw):
        for i, j, on in runs(t, mask, limit):
            if on:
                add(kind, i, component, last_s=float(t[j]), **kw)

    def changes(mask):
        for i, j, val in runs(t, [x if yes else None for x, yes in zip(evidence, mask, strict=True)], limit):
            if val is not None:
                yield dict(first_row=i, last_row=j, start_s=float(t[i]), end_s=float(t[j]),
                           action=val[0], speed_reason=val[1], speed_owner=val[2],
                           coordination=val[3], coordination_reason=val[4], perception=val[5])

    # Full-drive timing and impact signals. Review perception from the signal onward.
    for i, j, val in runs(t, perception, limit):
        if val and t[j] >= motion['signal_s']:
            add(val, max(i, int(np.searchsorted(t, motion['signal_s']))), 'perception', last_s=float(t[j]))
    collect(v['chassis_collision_impulse_max_ns'][:] > 0, 'chassis_impulse', 'physical_execution')
    collect(v['lead_collision_detected'][:] > 0, 'lead_collision', 'physical_execution')
    for k in np.flatnonzero(np.any(proximity, axis=0)):
        collect(proximity[:, k], 'possible_close_encounter', 'physical_execution', actor_id=f'traffic/{k}')
    collect(unexpected, 'cap_without_slow_opening_support', 'speed_selection')
    collect(pre & (brake > 0), 'brake_applied', 'speed_selection')
    collect(pre & (brake > 0) & ~cap, 'braking_outside_yield_cap', 'speed_selection')
    for i in np.flatnonzero(np.diff(t) > limit):
        add('source_discontinuity', i+1, 'camera_command_timing', previous_s=float(t[i]))
    for i, j, state in runs(t, [x if yes else None for x, yes in zip(evidence, pre, strict=True)], limit):
        if state is None:
            continue
        if state[3] == 'blocked':
            add('prediction_blocked', i, 'prediction', reason=state[4], last_s=float(t[j]))
        if state[0] in ('unsafe_follower', 'unsafe_leader'):
            add(state[0], i, 'lane_planner', last_s=float(t[j]))
    # The existing development monitor does not evaluate full route opportunities.
    if (a['clock']['expirations_s'] or a['clock']['fallback_rows']
            or a['clock']['metadata_gate'] is not True or a['flags'] or a['original_passed'] is not True):
        invalid[:] = True
    actors = {int(domain.responder_id.split('/')[1])}
    if a['rear']:
        actors.add(int(a['rear']['actor_id'].split('/')[1]))
    actors = sorted(actors)
    comparisons = list(compare_forecasts(refs, f, t, station, pre, actors, dep, limit))
    # This is a triage screen against three trajectories, not a calibrated prediction envelope.
    for k in actors:
        subset = [x for x in comparisons if x['actor_id'] == f'traffic/{k}']
        if subset:
            worst = max(subset, key=lambda x: x['outside_m'])
            if worst['outside_m'] > dep['actor_station_error_m']:
                add('driver_outside_forecast_range', worst['source_row'], 'prediction', **worst)
    a['forecast_comparisons'] = comparisons
    for event in events:
        if not (0 <= event['first_row'] <= event['last_row'] < len(t)
                and t[event['first_row']] == event['start_s'] <= event['time_s']
                <= event['end_s'] == t[event['last_row']]
                and np.all(np.diff(t[event['first_row']:event['last_row']+1]) <= limit)):
            raise ValueError('Unbound replay window')
    trace = []
    for i in range(len(t)):
        trace.append([int(i), float(t[i]), round(speed[i], 4), round(target[i], 4), round(brake[i], 4),
                      *[v for k in actors for v in (round(gaps[i, k], 3), round(velocity[i, k], 4))]])
    a.update(world_sha256=cell['world']['sha256'], explanation=explanation(a, motion),
             maximum_gap_s=limit, departure_window_end_s=dep['end_time_s'],
             decisions=list(changes(pre)), prediction_states=dict(predictions),
             events=sorted(events, key=lambda e: (e['time_s'], e['kind'])), actors=actors,
             trace=trace, end_s=float(t[-1]), brake_rows=int(np.sum(pre & (brake > 0))))
    return samples(a, t, speed, station, velocity, gaps, limit, invalid)


def samples(a, t, speed, station, velocity, gaps, limit, invalid):
    """One candidate per actor and source tick. Keep overlapping situations together."""
    anchors = {}
    for e in a['events']:
        i = int(np.searchsorted(t, e['time_s'], side='right'))-1
        i = int(np.searchsorted(t, t[i]))
        if e['time_s']-t[i] > limit:
            continue
        for k in a['actors']:
            anchors.setdefault((i, k), []).append(e['kind'])
    examples = []
    for (i, k), kinds in sorted(anchors.items()):
        pair = example(t, i, speed, station[:, k], velocity[:, k], gaps[:, k], limit, invalid)
        if pair:
            examples.append(dict(recording_sha256=a['recording_sha256'], group=a['world_sha256'],
                                 actor=k, events=kinds, review_only=True, **pair))
    a['candidate_count'] = len(examples)
    a['excluded_count'] = len(anchors)-len(examples)
    return examples


def replay(ledger_file, catalog, plans, output):
    ledger = json.loads(ledger_file.read_bytes())
    index = catalog / 'catalog.json'
    cat = json.loads(index.read_bytes())
    if (cat.get('schema') != 'b05_exit_review_v1' or cat['ledger_sha256'] != sha(ledger_file)
            or cat['tool_sha256'] != sha(review.__file__) or cat['qualification_credit'] is not False
            or cat['training_labels'] is not False):
        raise ValueError('Original development catalog and exclusion ledger required')
    tool_hash = sha(__file__)
    drives, candidates = {}, []
    for plan in plans:
        for cell, recording, source in review.sources(plan, ledger):
            print('Checking', cell['id'], flush=True)
            key = recording['sha256']
            if key in drives or key not in cat['recordings']:
                raise ValueError('Unexpected or repeated recording')
            verdict = json.loads((plan.parent / (source['scenario']+'-verdict.json')).read_bytes())
            motion = review.reference(verdict['motion'])
            a = bind(catalog, key, cat['recordings'][key], source, motion)
            raw = Path(recording['path'])
            before = raw.stat()
            if sha(raw) != key:
                raise ValueError('Raw hash mismatch')
            with h5py.File(raw, 'r') as f:
                candidates.extend(extract(f, a, cell, motion))
            after = raw.stat()
            if (after.st_ino, after.st_size, after.st_mtime_ns) != (before.st_ino, before.st_size, before.st_mtime_ns):
                raise ValueError('Raw changed during review')
            print(a['scenario'], len(a['events']), 'events,', a['candidate_count'], 'examples', flush=True)
            drives[key] = a
    if (not drives or drives.keys() != cat['recordings'].keys() or sha(__file__) != tool_hash
            or sha(ledger_file) != cat['ledger_sha256'] or json.loads(index.read_bytes()) != cat):
        raise ValueError('Incomplete catalog or changed replay tool')
    output.mkdir(exist_ok=False, parents=True)
    with (output / 'examples.jsonl').open('x') as out:
        for candidate in candidates:
            print(json.dumps(candidate, allow_nan=False, separators=(',', ':')), file=out)
    with (output / 'events.jsonl').open('x') as out:
        for key, drive in drives.items():
            for e in drive['events']:
                print(json.dumps(dict(recording_sha256=key, case=drive['case'], **e), allow_nan=False), file=out)
    manifest = dict(schema='development_decision_replay_v1', qualification_credit=False,
                    command_authority=False, training_ready=False, group_by='world_sha256',
                    history_columns=['row', 'relative_s', 'ego_mps', 'assisted_gap_m', 'assisted_actor_mps'],
                    trace_columns=['row', 'physics_s', 'speed_mps', 'target_mps', 'brake',
                                   'then gap_m and speed_mps per listed actor'],
                    examples=len(candidates), events=sum(len(a['events']) for a in drives.values()),
                    catalog_sha256=sha(index), ledger_sha256=cat['ledger_sha256'], tool_sha256=tool_hash,
                    examples_sha256=sha(output/'examples.jsonl'), events_sha256=sha(output/'events.jsonl'))
    for key, drive in drives.items():
        with (output / (key+'.json')).open('x') as out:
            json.dump(drive, out, allow_nan=False, separators=(',', ':'))
    write(output / 'index.json', dict(**manifest, drives={k: sha(output / (k+'.json')) for k in drives}))
    print(len(drives), 'drives,', manifest['events'], 'events,', len(candidates), 'review candidates')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('ledger', type=Path)
    p.add_argument('catalog', type=Path)
    p.add_argument('plans', type=Path, nargs='+')
    args = p.parse_args()
    replay(args.ledger, args.catalog, args.plans, args.output)
