"""Rehearse B05 stimulus timing with ideal tracking and baseline IDM only."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import yaml

from av_stack.config import load_config
from av_stack.lane_change_reference import LaneChangePath
from behavior.coordinated_assessment import ErrorEnvelope, assess
from behavior.lane_change import LaneChangeConfig, LaneTraffic, change_duration_s, mobil_terms
from behavior.response_policy import ORIGINAL_POLICY
from tests.exit_yield_harness import run
from tools.multilane_exit_deck import CASES
from tools.response_exit_scenes import TRAFFIC_REGISTRY
from tools.response_design_inputs import sha, write


def constant_motion_probe(track, step, origin, lane_cfg, deadline):
    """What if all 24 actors maintained speed? Synthetic, zero-error, no authority."""
    horizon = ORIGINAL_POLICY['horizon_s']
    speed, limit = step['speed'], track['speed_limit']
    design = max(speed, limit)
    duration, _ = change_duration_s(lane_cfg, 3.6, speed, ((0., 0.), (500., 0.)))
    path = LaneChangePath.minimum_jerk(step['station'], 3.6*(origin-1), 3.6*origin,
            design*duration, origin, origin+1, design_speed_mps=design, t0=step['t'])
    trace = []
    for i in range(round(horizon/.05)+1):
        t = i*.05
        actors = [dict(id='traffic/'+str(k), lane=a['lane'], station_m=s+v*t, speed_mps=v,
                       desired_speed_mps=a['speed_profile']['speed_mps'])
                  for k, ((s, v), a) in enumerate(zip(step['actors'], track['traffic_actors'], strict=True))]
        trace.append(dict(time_s=t, station_m=step['station']+t*speed, speed_mps=speed,
                          estop=False, actors=actors))
    result = assess(prediction=dict(trace=trace), path=path, cfg=lane_cfg,
                    envelope=ErrorEnvelope(horizon, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                    lane_count=3, lane_width_m=3.6, lateral_bound_m=.10,
                    deadline_station_m=deadline, crossing_permitted=True, source_verified=True,
                    free_flow_mps=limit, straight_road=True)
    return dict(result=result['result'], qualified=result['qualified_for_admission'],
                failed=[k for k, v in result['checks'].items() if v['status'] == 'fail'])


def approach_counts(track, pre, starts):
    """Fixed-step design diagnostic using the recorded grader's proximity rule."""
    heavy = json.loads(TRAFFIC_REGISTRY.read_bytes())['levels']['heavy']
    moving = [row for row in pre if row['speed'] > 2.]
    if not moving:
        raise ValueError('Missing moving approach')
    lanes = np.asarray([a['lane'] for a in track['traffic_actors']])
    stations = np.asarray([[s for s, _ in row['actors']] for row in moving])
    if stations.shape != (len(moving), heavy['actor_count']) or not np.isfinite(stations).all():
        raise ValueError('Continuous finite traffic positions required')
    # Keep the same 1 m station allowance as tools.exit_traffic.grade_density.
    offset = stations - np.asarray([row['station'] for row in moving])[:, None]
    near = np.abs(offset) + 1. <= heavy['nearby_radius_m']
    counts = near.sum(axis=1)
    present = np.stack([near[:, lanes == i].any(axis=1) for i in range(track['lanes'])], axis=1)
    at_time = {r['t']: int(n) for r, n in zip(moving, counts)}
    return dict(nearby_fraction=float(np.mean(counts >= heavy['minimum_nearby_cars'])),
                all_lanes_fraction=float(np.mean(present.all(axis=1))),
                at_preparation=[at_time[step['time_s']] for step in starts])


def preview(track, case):
    cfg = deepcopy(load_config())
    cfg['behavior']['lane_change']['enabled'] = True
    cfg['trajectory']['target_speed'] = track['speed_limit']
    deadline = track['route_topology']['connections'][0]['decision_station_m']
    request = deadline - case.request_lead_m if case.request_lead_m else track['start_distance']
    # This harness models constant-preference IDM. It does not emulate the native
    # signal response, coordination, camera or lateral tracking. Keep yield off.
    rows = run(track, cfg, enabled=False, requested=case.request, request_station=request, duration=75.)
    pre = [r for r in rows if r['station'] < deadline]
    if len(rows) == len(pre) or any(len(r['actors']) != 24 for r in rows):
        raise ValueError('Incomplete baseline preview')
    starts = []
    for origin in range(track['ego_lane'], 2):
        step = next((r for r in pre if r['station'] >= request and case.request
                     and r['physical'] == origin and r['route'] == 'prepare_exit'
                     and r['lc_state'] not in ('changing', 'cooldown', 'abort')), None)
        if step is None:
            continue
        traffic = LaneTraffic()
        nearby = []
        for i, (station, speed) in enumerate(step['actors']):
            a = track['traffic_actors'][i]
            gap = float(station - step['station'])
            closing = float(speed - step['speed'])
            if not all(map(math.isfinite, (gap, closing))):
                raise ValueError('Expected initialized actors')
            traffic.add(a['lane'], max(0., abs(gap) - 4.465), speed, ahead=gap >= 0,
                        desired_speed_mps=a['speed_profile']['speed_mps'])
            if a['lane'] == origin + 1:
                nearby.append(dict(actor_id='traffic/' + str(i), signed_center_gap_m=gap,
                                   relative_speed_mps=closing,
                                   constant_speed_gap_at_horizon_m=gap+closing*ORIGINAL_POLICY['horizon_s']))
        terms = mobil_terms(LaneChangeConfig.from_config(cfg), step['speed'], cfg['trajectory']['target_speed'],
                            origin, origin+1, traffic)
        starts.append(dict(time_s=step['t'], station_m=step['station'], lane=origin+1,
                           planner_reason=step['lc_reason'], current_gap_safe=terms.safe,
                           nearest=min(nearby, key=lambda a: abs(a['signed_center_gap_m'])),
                           constant_motion_probe=constant_motion_probe(
                               track, step, origin, LaneChangeConfig.from_config(cfg), deadline)))
    commits = [dict(time_s=r['t'], lane=r['target'], station_m=r['station'])
               for r in rows if r['lc_reason'] == 'committed']
    return dict(starts=starts, commits=commits, lane_before_decision=pre[-1]['physical'],
                approach_counts=approach_counts(track, pre, starts),
                late_commits=sum(c['station_m'] >= deadline for c in commits),
                decision_station_m=deadline, actor_count=24, branch_traversal_evaluated=False)


def run_preview(folder, output):
    deck = json.loads((folder / 'deck.json').read_bytes())
    if deck['status'] != 'STAGING_ONLY' or deck['activation_permitted'] is not False:
        raise ValueError('Expected an offline deck')
    results = {}
    for case in CASES:
        assets = deck['worlds'][case.world]['assets']
        path = folder / (case.world + '.yml')
        if sha(path) != assets['track_sha256']:
            raise ValueError('Changed world')
        result = preview(yaml.safe_load(path.read_bytes()), case)
        results[case.name] = dict(track_sha256=sha(path), **result)
    write(output, dict(schema='exit_stimulus_baseline_v1', results=results, deck_sha256=sha(folder/'deck.json'),
                       assumptions=['ideal lateral tracking', 'constant-preference IDM', 'coordination and yield off'],
                       forecast_validated=False, qualification_credit=False, physical_exit_evaluated=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run_preview(args.folder, args.output)
