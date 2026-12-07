"""Static identity, continuity and malformed-map gates before branch execution."""
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from av_stack.road_topology import RoadTopology, geometry_length

FIXTURE = Path(__file__).parent / 'fixtures/o4_route_topology.yml'


def track():
    return yaml.safe_load(FIXTURE.read_text())


def test_root_reuses_existing_segments_and_snapshot_cannot_mutate_map():
    raw = track()
    topology = RoadTopology.from_track(raw)
    assert topology.supports_uniform_root(raw)
    assert topology.roads['main'].length_m == pytest.approx(1000 + 500 * 3.141592653589793 / 6)
    section = topology.roads['main'].section(500)
    assert section.layout(500)['main/lane/2'] == pytest.approx((3.6, 3.6))
    seq = section.sequence('main/lane/0', 'main/lane/2')
    assert section.crossed_boundaries(seq) == ('main/b1', 'main/b2')
    before = topology.snapshot()
    raw['segments'][0]['length'] = 9999
    topology.snapshot()['declaration']['roads'].clear()
    assert topology.snapshot() == before
    with pytest.raises(TypeError):
        topology.roads['other'] = topology.roads['main']
    assert topology.crossing_blocked('main', ['main/b2'], 690, 701)
    assert not topology.crossing_blocked('main', ['main/b1'], 690, 701)


@pytest.mark.parametrize('name', ['highway_3lane', 'highway_65', 's_loop', 'mixed_radius', 'hill_highway'])
def test_legacy_uniform_layout_has_no_implicit_route(name):
    path = Path('tracks') / (name + '.yml')
    if not path.exists():
        pytest.skip('Track not registered')
    raw = yaml.safe_load(path.read_text())
    topology = RoadTopology.from_track(raw)
    assert topology.supports_uniform_root(raw)
    assert not topology.connections
    assert topology.roads[topology.root_road_id].length_m == geometry_length(raw['segments'])


def taper_track():
    raw = dict(lanes=2, lane_width_m=3.6, segments=[dict(type='straight', length=200)])
    a = dict(id='a', start_m=0, end_m=100, left_edge_m=-1.8,
             lanes=[dict(id='road/l0', width_m=3.6), dict(id='road/l1', width_m=[3.6, 0])],
             boundary_ids=['b0', 'b1', 'b2'], crossable_boundary_ids=['b1'])
    b = dict(id='b', start_m=100, end_m=200, left_edge_m=-1.8,
             lanes=[dict(id='road/l0', width_m=3.6)], boundary_ids=['b0', 'b1'])
    raw['route_topology'] = dict(schema_version='road_topology_v1', root_road_id='road',
                                 roads={'road': dict(sections=[a, b])})
    return raw


def test_taper_preserves_remaining_lane_and_boundary_identity_but_live_guard_refuses():
    raw = taper_track()
    topology = RoadTopology.from_track(raw)
    a, b = topology.roads['road'].sections
    assert a.layout(100)['road/l0'] == b.layout(100)['road/l0']
    assert a.layout(100)['road/l1'][1] == 0
    assert topology.roads['road'].section(100).id == 'b'
    assert not topology.supports_uniform_root(raw)
    with pytest.raises(ValueError):
        topology.roads['road'].section(201)


@pytest.mark.parametrize('defect', ['gap', 'overlap', 'nonzero_drop', 'lane_jump', 'boundary_jump', 'duplicate_lane',
                                   'bad_number', 'bad_id', 'unknown_key', 'root_geometry', 'unknown_endpoint',
                                   'bad_decision', 'unknown_gore', 'foreign_lane', 'foreign_boundary'])
def test_malformed_contract_rejected(defect):
    raw = track()
    declaration = raw['route_topology']
    main = declaration['roads']['main']
    section = main['sections'][0]
    if defect in ('gap', 'overlap', 'nonzero_drop', 'lane_jump', 'boundary_jump'):
        raw = taper_track()
        a, b = raw['route_topology']['roads']['road']['sections']
        if defect == 'gap': b['start_m'] += 1
        elif defect == 'overlap': b['start_m'] -= 1
        elif defect == 'nonzero_drop': a['lanes'][1]['width_m'] = 3.6
        elif defect == 'lane_jump': b['left_edge_m'] = 0
        else: b['boundary_ids'][0] = 'replacement'
    elif defect == 'duplicate_lane': section['lanes'][1]['id'] = section['lanes'][0]['id']
    elif defect == 'bad_number': section['lanes'][0]['width_m'] = float('nan')
    elif defect == 'bad_id': section['id'] = 'bad id'
    elif defect == 'unknown_key': section['magic'] = 1
    elif defect == 'root_geometry': main['segments'] = deepcopy(raw['segments'])
    elif defect == 'unknown_endpoint': declaration['connections'][0]['to_lane'] = 'missing'
    elif defect == 'bad_decision': declaration['connections'][0]['decision_station_m'] = 801
    elif defect == 'unknown_gore': declaration['no_cross_areas'][0]['boundary_ids'] = ['missing']
    elif defect == 'foreign_lane': declaration['roads']['exit']['sections'][0]['lanes'][0]['id'] = 'main/lane/0'
    else: declaration['roads']['exit']['sections'][0]['boundary_ids'][0] = 'main/b0'
    with pytest.raises(ValueError):
        RoadTopology.from_track(raw)
