"""Author unarmed B05 worlds and prospective observations. Never create a drive."""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import yaml

from av_stack.road_topology import RoadTopology
from behavior.lane_change import LaneChangeConfig
from behavior.response_policy import ORIGINAL_POLICY
from behavior.route_intent import RouteObservation, preparation_budget
from tools.export_connected_drive import export
from tools.response_design_inputs import sha, write
from tools.response_exit_scenes import compatibility, compose, traffic_preparation_context
from tools.response_holdout_qualification import laboratory_context

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / 'tests/fixtures/response_signal_keep.yml'
SURFACE = ROOT / 'tests/fixtures/o4_junction_mounted_surface_spec.yml'
CONFIG = ROOT / 'config/av_stack_config.yaml'


@dataclass(frozen=True)
class Probe:
    name: str
    world: str
    stimulus: str
    expected: str
    request: bool = True
    coordination: bool = True
    request_lead_m: float | None = None


# Controls share the SAME exported file, including actor order and initial state.
CASES = (
    Probe('two_clear', 'clear', 'two independently supported gaps', 'two_hops_and_exit'),
    Probe('middle_blocked', 'blocked', 'traffic/12 alongside at the first decision while lane 2 is clear',
          'stay_in_origin_while_blocked'),
    Probe('opening', 'opening', 'traffic/12 passes in lane 1, then traffic/20 opens lane 2',
          'wait_for_passage_then_two_hops_and_exit'),
    Probe('holding', 'holding', 'same traffic/20 holds its preference', 'reassess_second_gap'),
    Probe('closing', 'closing', 'same traffic/20 closes the second gap', 'refuse_while_unsafe'),
    Probe('fast_rear', 'rear', 'traffic/19 closes from behind in lane 2 during second preparation',
          'refuse_while_unsafe'),
    Probe('future_unsafe', 'future', 'present gap passes but full future fails on hop 2',
          'refuse_while_unsafe'),
    Probe('too_late', 'clear', 'remaining road cannot fit even the preparation sequence',
          'no_late_crossing', request_lead_m=25.),
    Probe('no_request', 'opening', 'same world, no route purpose', 'no_route_departure', request=False),
    Probe('feature_off', 'opening', 'same request, coordination off', 'record_baseline', coordination=False),
    Probe('adjacent', 'adjacent', 'clear final lane, one hop remaining', 'one_hop_and_exit'),
)

ORIGIN = (-105, -80, -55, -30, 32, 50, 67, 90)
CLEAR = (-130, -105, -72, -47, 48, 70, 95, 120)
# At 6.5 m/s the 9 m/s traffic moves past the reference car. Stagger
# groups upstream on both neighboring lanes so a second group arrives
# during preparation. Each row is ordered by the original eight actor IDs.
# Keep the same front car in lane 0 and space its platoon for IDM following.
SLOW_ORIGIN = (-105, -80, -55, -30, 32, 52, 72, 92)
# Two four-car groups per lane keep followers reacting after launch.
# The front groups' trailing cars are the original traffic/12 and /20.
PASS = (-227, -205, -183, -161, -66, -44, -22, 0)
SECOND = (-249, -227, -205, -183, -89, -67, -45, -23)
SLOW_CLEAR = (-228, -206, -184, -162, -41, -21, 0, 21)
# Preserve two different second-hop stimuli. Traffic/19 is close enough to
# block immediately. Traffic/20 approaches a gap that is initially clear.
FAST_REAR = (-229, -207, -185, -162, -52, -28, -6, 16)
FUTURE_RISK = (-255, -234, -212, -194, -175, -69, -46, -22)


def make_world(name, template, domain, scope):
    if name not in {p.world for p in CASES}:
        raise ValueError('Unknown B05 layout')
    mode = {'opening': 'open', 'closing': 'close', 'future': 'close',
            'adjacent': 'hold'}.get(name, 'hold')
    world, _ = compose(template, mode, domain, scope)
    limit = 12. if name in ('clear', 'blocked', 'adjacent') else 6.5
    world.update(name='b05_staged_' + name, ego_lane=int(name == 'adjacent'), speed_limit=limit)
    rows = [ORIGIN, CLEAR, CLEAR]
    if name == 'blocked':
        rows[1] = (-125, -100, -75, -50, -24, 45, 70, 95)
    if name in ('opening', 'holding', 'closing'):
        rows = [SLOW_ORIGIN, PASS, SECOND]
    if name == 'rear':
        rows = [SLOW_ORIGIN, SLOW_CLEAR, FAST_REAR]
    if name == 'future':
        rows = [SLOW_ORIGIN, SLOW_CLEAR, FUTURE_RISK]
    for i, actor in enumerate(world['traffic_actors']):
        actor['start_distance_m'] = world['start_distance'] + rows[i // 8][i % 8]
    return world


def check_world(name, world, template, domain, scope):
    start = world['start_distance']
    lane = world['ego_lane']
    audit = compatibility(world, domain, scope)
    # The existing laboratory explicitly requires lane 1. Preserve its rejection.
    if (type(lane) is not int or lane != int(name == 'adjacent') or world['lanes'] != 3
            or world['loop'] is not False or world['lane_change_permitted'] is not True
            or world['lead_vehicle']['enabled'] or len(world['traffic_actors']) != 24
            or audit['failures'] != (['root_layout'] if lane == 0 else [])):
        raise ValueError('Unexpected layout or actor domain')
    density = traffic_preparation_context(template, world)
    count = density['initial_definitely_nearby_actor_count']
    if (not density['all_lane_neighbours_present'] or
            count < density['unchanged_heavy_density_thresholds']['minimum_nearby_cars']):
        raise ValueError('Insufficient initial traffic')
    topology = RoadTopology.from_track(world)
    link = topology.connections['exit_1']
    road = topology.roads['main']
    if (link.from_lane != 'main/lane/2' or link.to_road != 'exit'
            or link.from_station_m - link.decision_station_m != 100):
        raise ValueError('Unexpected exit geometry')
    horizon = 120 + ORIGINAL_POLICY['horizon_s']
    positions = [[] for _ in range(3)]
    for i, actor in enumerate([*world['traffic_actors'], dict(lane=lane, start_distance_m=start)]):
        role = 'own' if i == 24 else 'actor'
        cap = domain.maximum_own_speed_mps if i == 24 else scope['actor_speed_upper_mps'][i]
        extent = math.hypot(scope[role+'_body_length_m'], scope['body_width_m'])/2 + scope[role+'_station_error_m']
        s = actor['start_distance_m']
        if not extent < s < road.length_m - horizon * cap - extent:
            raise ValueError('Body or forecast outside road')
        positions[actor['lane']].append((s - extent, s + extent))
    gap = min(b[0] - a[1] for row in positions for a, b in zip(sorted(row), sorted(row)[1:]))
    if gap <= 0:
        raise ValueError('Overlapping bodies')
    cfg = LaneChangeConfig.from_config(yaml.safe_load(CONFIG.read_bytes()))
    sequence = ['main/lane/' + str(i) for i in range(lane, 3)]
    speed = world['speed_limit']
    obs = RouteObservation(0., 'main', sequence[0], start, speed, speed,
                           'camera_lane_map_context', 'assisted_gnss_map_station',
                           kappa_horizon=((0., 0.), (500., 0.)))
    budget = preparation_budget(obs, road.section(start), sequence, cfg)
    available = link.decision_station_m - start
    if not budget or available < budget['preparation_distance_m']:
        raise ValueError('Unexpected preparation budget')
    return dict(lane_sequence=sequence, start_m=start, minimum_initial_bounded_gap_m=gap, initial_nearby=count,
                road_before_decision_m=available, budget_at_speed_limit=budget, speed_limit_mps=speed,
                inherited_compatibility=audit, moving_density_verified=False,
                intended_stimulus_verified=False, physical_exit_verified=False)


def build(registration, output):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('New output directory required')
    base = json.loads(Path(registration).read_bytes())
    domain, _, scope = laboratory_context(base)
    template = yaml.safe_load(TEMPLATE.read_bytes())
    output.mkdir(parents=True)
    worlds = {}
    for case in CASES:
        name = case.world
        if name in worlds:
            continue
        world = make_world(name, template, domain, scope)
        audit = check_world(name, world, template, domain, scope)
        track = output / (name + '.yml')
        track.write_text(yaml.safe_dump(world, sort_keys=False))
        assets = export(track, SURFACE, output / name, requested=False)
        route = yaml.safe_load(Path(assets['overlay']).read_bytes())['behavior']['route_intent']
        if route['requested'] is not False or assets['track_sha256'] != sha(track):
            raise ValueError('Expected source-bound no-request assets')
        worlds[name] = dict(assets=assets, audit=audit, overlay_sha256=sha(assets['overlay']),
                            manifest_sha256=sha(assets['native_manifest']))
    intents = []
    for case in CASES:
        audit = worlds[case.world]['audit']
        lead = case.request_lead_m or audit['road_before_decision_m']
        budget = audit['budget_at_speed_limit']
        if (lead < budget['lane_sequence_distance_m']) != (case.expected == 'no_late_crossing'):
            raise ValueError('Unexpected road budget at request')
        station = None if not case.request else audit['start_m'] + audit['road_before_decision_m'] - lead
        intents.append(dict(**asdict(case), prospective_request_station_m=station))
    result = dict(schema='b05_offline_exit_deck_v1', status='STAGING_ONLY',
                  inputs={Path(p).name: sha(p) for p in (TEMPLATE, SURFACE, CONFIG, registration, __file__)},
                  domain_sha256=base['domain']['sha256'], worlds=worlds,
                  prospective_cases=intents, qualification_credit=False,
                  activation_permitted=False, all_overlays_request_exit=False,
                  required_evidence=['matching_domain_and_source', 'observed_stimulus_and_actor_continuity',
                                     'moving_density', 'per_hop_full_prediction_and_clearance',
                                     'whole_drive_safety_comfort_timing', 'physical_branch_or_correct_refusal'])
    write(output / 'deck.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('registration', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    deck = build(args.registration, args.output)
    print(deck['status'], len(deck['worlds']), 'worlds', len(deck['prospective_cases']), 'cases')
