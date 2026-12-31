"""Design probes only. Synthetic decisions never supply runtime credentials."""
from copy import deepcopy
import json

import pytest
import yaml

from av_stack.config import load_config
from data.traffic_actors import ACTOR_FIELDS
from tests.exit_deck_preview import preview
from tests.exit_yield_harness import run
from tools.exit_traffic import grade_density
from tests.test_response_holdout_qualification import intended_lab
from tools.multilane_exit_deck import CASES, TEMPLATE, check_world, make_world
from tools.exit_event_review import Decision, opportunities
from tools.response_exit_scenes import TRAFFIC_REGISTRY


def assert_traffic_present(result):
    rules = json.loads(TRAFFIC_REGISTRY.read_bytes())['levels']['heavy']
    counts = result['approach_counts']
    assert counts['nearby_fraction'] >= rules['minimum_nearby_fraction']
    assert counts['all_lanes_fraction'] >= rules['minimum_nearby_fraction']
    assert all(n >= rules['minimum_nearby_cars'] for n in counts['at_preparation'])


@pytest.mark.parametrize('world', ['opening', 'holding', 'closing', 'rear', 'future'])
def test_staying_in_original_lane_keeps_traffic_nearby(intended_lab, world):
    *_, domain, _, scope = intended_lab
    track = make_world(world, yaml.safe_load(TEMPLATE.read_bytes()), domain, scope)
    cfg = deepcopy(load_config())
    cfg['behavior']['lane_change']['enabled'] = False
    cfg['trajectory']['target_speed'] = track['speed_limit']
    rows = run(track, cfg, enabled=False, requested=False, duration=75., collect_traffic=True)
    assert all(r['physical'] == 0 and r['lc_reason'] != 'committed' for r in rows)
    rules = json.loads(TRAFFIC_REGISTRY.read_bytes())['levels']['heavy']
    rules['preparation_end_station_m'] = track['route_topology']['connections'][0]['decision_station_m']
    assert rows[-1]['station'] > rules['preparation_end_station_m']
    fields = {k: [[a[k.removeprefix('traffic_actor_')] for a in r['traffic']] for r in rows]
              for k in ACTOR_FIELDS}
    result = grade_density([r['t'] for r in rows], [r['station'] for r in rows], [r['speed'] for r in rows],
                           fields, [a['lane'] for a in track['traffic_actors']], rules)
    assert result['status'] == 'PASS', result


def test_control_worlds_and_rejections_are_explicit(intended_lab):
    *_, domain, _, scope = intended_lab
    template = yaml.safe_load(TEMPLATE.read_bytes())
    by_name = {c.name: c for c in CASES}
    assert len(by_name) == len(CASES) == 11
    assert len({c.world for c in CASES}) == 8
    assert by_name['no_request'].world == by_name['opening'].world == by_name['feature_off'].world
    assert not by_name['no_request'].request and not by_name['feature_off'].coordination
    assert by_name['feature_off'].request and by_name['opening'].coordination
    assert by_name['too_late'].world == by_name['two_clear'].world
    variants = []
    for name, mode in [('opening', 'open'), ('holding', 'hold'), ('closing', 'close')]:
        world = make_world(name, template, domain, scope)
        assert world['traffic_actors'][20].pop('gap_response_mode') == mode
        world.pop('name')
        variants.append(world)
    assert variants[0] == variants[1] == variants[2]


@pytest.mark.parametrize('fault', ['duplicate_position', 'disabled_actor', 'loop', 'bad_authority', 'speed'])
def test_reject_malformed_world(intended_lab, fault):
    *_, domain, _, scope = intended_lab
    template = yaml.safe_load(TEMPLATE.read_bytes())
    world = make_world('clear', template, domain, scope)
    actors = world['traffic_actors']
    if fault == 'duplicate_position':
        actors[0]['start_distance_m'] = actors[1]['start_distance_m']
    elif fault == 'disabled_actor':
        actors[2]['enabled'] = False
    elif fault == 'loop':
        world['loop'] = True
    elif fault == 'bad_authority':
        world['lane_change_permitted'] = False
    else:
        world['speed_limit'] = 14.
    with pytest.raises(ValueError):
        check_world('clear', world, template, domain, scope)


@pytest.mark.parametrize('case', CASES, ids=lambda c: c.name)
def test_baseline_and_constant_motion_counterfactual(intended_lab, case):
    *_, domain, _, scope = intended_lab
    template = yaml.safe_load(TEMPLATE.read_bytes())
    original = deepcopy(template)
    track = make_world(case.world, template, domain, scope)
    audit = check_world(case.world, track, template, domain, scope)
    assert template == original
    assert audit['inherited_compatibility']['failures'] == ([] if case.name == 'adjacent' else ['root_layout'])
    assert audit['initial_nearby'] >= 10
    assert not audit['physical_exit_verified'] and not audit['intended_stimulus_verified']
    result = preview(track, case)
    assert not result['late_commits'] and not result['branch_traversal_evaluated']
    commits = [r['lane'] for r in result['commits']]
    starts = result['starts']
    if case.world in ('opening', 'holding', 'closing', 'rear', 'future'):
        assert_traffic_present(result)
    assert all(not r['constant_motion_probe']['qualified'] for r in starts)
    if case.name in ('no_request', 'too_late'):
        assert not commits and not starts and result['lane_before_decision'] == 0
        if case.request:
            assert case.request_lead_m < audit['budget_at_speed_limit']['lane_sequence_distance_m']
        return
    if case.name == 'middle_blocked':
        assert not commits and len(starts) == 1
        assert not starts[0]['current_gap_safe'] and starts[0]['nearest']['actor_id'] == 'traffic/12'
        assert abs(starts[0]['nearest']['signed_center_gap_m']) < 1.
        return
    if case.name == 'adjacent':
        assert commits == [2] and len(starts) == 1
        return
    assert len(starts) == 2 and [r['lane'] for r in starts] == [1, 2]
    assert starts[0]['constant_motion_probe']['result'] == 'conditional_pass'
    second = starts[1]
    assert result['commits'][0]['time_s'] < second['time_s']
    other = second['nearest']
    if case.name == 'fast_rear':
        assert commits == [1] and result['lane_before_decision'] == 1
        assert other['actor_id'] == 'traffic/19' and other['relative_speed_mps'] > 2.
        assert other['signed_center_gap_m'] < 0 and second['planner_reason'] == 'unsafe_follower'
        assert not second['current_gap_safe']
    elif case.name == 'future_unsafe':
        # The uncoordinated baseline attempts both hops. The longer assessment
        # independently vetoes this second hop if the follower maintains speed.
        assert commits == [1, 2] and second['current_gap_safe']
        assert other['actor_id'] == 'traffic/20' and other['relative_speed_mps'] > 2.
        assert other['signed_center_gap_m'] < 0 < other['constant_speed_gap_at_horizon_m']
        assert 'traffic_braking' in second['constant_motion_probe']['failed']
        row = Decision(second['time_s'], 1, 2, True, True, False, True, True, True, True,
                       pair=(other['actor_id'],))
        assert opportunities([row], maximum_gap_s=.2)[0]['rejected'] == ['full_prediction']
    else:
        assert commits == [1, 2] and result['lane_before_decision'] == 2
        assert second['constant_motion_probe']['result'] == 'conditional_pass'
        if case.world in ('opening', 'holding', 'closing'):
            for step, actor in zip(starts, (12, 20)):
                assert step['nearest']['actor_id'] == 'traffic/' + str(actor)
                assert track['traffic_actors'][actor]['start_distance_m'] < track['start_distance']
                assert step['nearest']['signed_center_gap_m'] > 0
