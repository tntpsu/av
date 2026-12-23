"""Prospective world compatibility/geometry, not native or driving evidence."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import pytest
import yaml

from av_stack.config import load_config
from av_stack.road_network import RoadNetwork
from av_stack.response_prediction import ResponseYieldRuntime
from behavior.lane_change import LaneChangeConfig
from tools.response_exit_scenes import MODES,TRAFFIC_REGISTRY,compose,compatibility,export_worlds,traffic_preparation_context
from tests.test_response_holdout_qualification import intended_lab

ROOT=Path(__file__).resolve().parents[1]


def route_for(world,registration):
    cfg=load_config()
    return SimpleNamespace(track=world,config=cfg,lane_cfg=LaneChangeConfig.from_config(cfg),
        settings=SimpleNamespace(max_unobserved_s=.2),cfg=dict(yield_behind=True,response_prediction=dict(mode='shadow',
            domain_path=registration['domain']['path'],domain_sha256=registration['domain']['sha256'])))


@pytest.mark.parametrize('mode',MODES)
def test_new_world_is_accepted_by_current_observation_adapter_and_keeps_template(intended_lab,mode):
    r,_,_,_,_,domain,_,scope=intended_lab
    template=yaml.safe_load((ROOT/'tests/fixtures/response_signal_keep.yml').read_bytes());before=deepcopy(template)
    world,ready=compose(template,mode,domain,scope)
    runtime=ResponseYieldRuntime(route_for(world,r))
    assert runtime.domain==domain and runtime.lanes==tuple(scope['actor_lanes'])
    assert not runtime.speed_control_active
    assert template==before
    assert world['traffic_actors'][20]['gap_response_mode']==mode
    assert [a['gap_response_mode'] for a in world['traffic_actors']].count('off')==23
    assert ready['compatibility']['status']=='COMPATIBLE_INPUTS_ONLY'
    assert ready['initial_nearby_actor_count']>=10
    assert ready['traffic_preparation']['initial_nearby_lanes']==[0,1,2]
    assert not ready['traffic_preparation']['actual_moving_density_verified']
    assert ready['minimum_initial_same_lane_body_gap_m']>0
    assert ready['root_length_m']>ready['required_open_root_length_m']
    assert ready['blocker_initial_station_m']==ready['own_initial_station_m']
    assert not ready['actual_initial_blocking_verified'] and not ready['moving_traffic_density_verified']
    network=RoadNetwork.from_track(world)
    assert all(s['curvature_continuous'] for s in network.seams())
    original=before['route_topology']['connections'][0];actual=world['route_topology']['connections'][0]
    assert actual['from_station_m']-world['start_distance']==original['from_station_m']-before['start_distance']
    assert actual['from_station_m']-actual['decision_station_m']==original['from_station_m']-original['decision_station_m']


def test_legacy_fixture_is_preserved_and_cannot_consume_new_domain(intended_lab):
    r,_,_,_,_,domain,_,scope=intended_lab
    path=ROOT/'tracks/exits/o4_yield_behind_exit.yml';raw=path.read_bytes();old=yaml.safe_load(raw)
    audit=compatibility(old,domain,scope)
    assert {'straight_flat_root','native_speed_limit','constant_base_registry','potential_responder_registry'}<=set(audit['failures'])
    with pytest.raises(ValueError,match='constant-base'):ResponseYieldRuntime(route_for(old,r))
    assert path.read_bytes()==raw


@pytest.mark.parametrize('fault',['scripted','base','lane','responder','bound','speed','curve'])
def test_authoring_audit_rejects_violations_of_real_consumer_contract(intended_lab,fault):
    _,_,_,_,_,domain,_,scope=intended_lab
    world,_=compose(yaml.safe_load((ROOT/'tests/fixtures/response_signal_keep.yml').read_bytes()),'hold',domain,scope)
    if fault=='scripted':world['traffic_actors'][0]['speed_profile']['type']='accel_at_time'
    elif fault=='base':world['traffic_actors'][23]['speed_profile']['speed_mps']=10.
    elif fault=='lane':world['traffic_actors'][0]['lane']=2
    elif fault=='responder':world['traffic_actors'][19]['gap_response_mode']='close'
    elif fault=='bound':world['traffic_actors'][20]['gap_response_delta_speed_mps']=.1
    elif fault=='speed':world['speed_limit']=15.
    else:world['segments'][0]['type']='arc'
    assert compatibility(world,domain,scope)['status']=='INCOMPATIBLE_INPUTS'


def test_export_has_only_no_request_staging_assets_and_no_qualification(tmp_path,intended_lab):
    r,_,_,_,_,domain,_,scope=intended_lab
    # Synthetic registration is only a unit input reference; no receipt is made.
    reference=tmp_path/'unit-input-reference.json';reference.write_text('{}')
    output=tmp_path/'new-worlds'
    result=export_worlds(ROOT/'tests/fixtures/response_signal_keep.yml',ROOT/'tests/fixtures/o4_junction_mounted_surface_spec.yml',
        output,domain,scope,prefix='unit_response_exit',base_registration=reference)
    assert set(result['worlds'])==set(MODES) and result['status']=='WORLD_ASSETS_ONLY'
    for value in result['worlds'].values():
        overlay=yaml.safe_load(Path(value['assets']['overlay']).read_bytes())
        assert overlay['behavior']['route_intent']['requested'] is False
        assert value['readiness']['camera_and_native_feasibility_proven'] is False
        assert value['assets']['physical_exit_qualified'] is False
    assert result['enabled_runtime_config_assembled'] is False
    assert result['capture_started'] is False and result['qualification_issued'] is False
    assert not list(output.rglob('*qualification*'))
    with pytest.raises(ValueError,match='New output'):
        export_worlds('unused','unused',output,domain,scope,prefix='unit_response_exit',base_registration=reference)


def test_shifted_world_keeps_registered_heavy_thresholds_and_preparation_extent(intended_lab):
    _,_,_,_,_,domain,_,scope=intended_lab
    template=yaml.safe_load((ROOT/'tests/fixtures/response_signal_keep.yml').read_bytes())
    world,ready=compose(template,'hold',domain,scope)
    actual=ready['traffic_preparation'];original=json.loads(TRAFFIC_REGISTRY.read_bytes())
    expected={k:v for k,v in original['levels']['heavy'].items()
              if k not in ('desired_flow_speed_mps','platoon_head_desired_speed_mps')}
    assert actual['unchanged_heavy_density_thresholds']==expected
    assert actual['preparation_end_station_m']==1400.
    assert actual['preparation_end_station_m']-world['start_distance']==original['preparation_end_station_m']-template['start_distance']
    assert world['segments']==[dict(type='straight',length=3100.)]
    assert not actual['native_reactive_interaction_verified']


def test_unmatched_template_cannot_move_the_registered_preparation_window(intended_lab):
    _,_,_,_,_,domain,_,scope=intended_lab
    template=yaml.safe_load((ROOT/'tests/fixtures/response_signal_keep.yml').read_bytes())
    template['route_topology']['connections'][0]['decision_station_m']-=1
    with pytest.raises(ValueError,match='preparation window'):compose(template,'hold',domain,scope)


def test_initial_nearby_count_respects_existing_one_metre_projection_bound(intended_lab):
    _,_,_,_,_,domain,_,scope=intended_lab
    template=yaml.safe_load((ROOT/'tests/fixtures/response_signal_keep.yml').read_bytes())
    world,_=compose(template,'hold',domain,scope)
    world['traffic_actors'][9]['start_distance_m']=world['start_distance']+75.
    outside=traffic_preparation_context(template,world)
    assert 'traffic/9' not in outside['initial_definitely_nearby_actor_ids']
    world['traffic_actors'][9]['start_distance_m']-=1.
    inside=traffic_preparation_context(template,world)
    assert 'traffic/9' in inside['initial_definitely_nearby_actor_ids']
    assert inside['initial_definitely_nearby_actor_count']==outside['initial_definitely_nearby_actor_count']+1


def test_adjacent_lane_platoons_alone_do_not_supply_required_all_lane_stimulus(intended_lab):
    _,_,_,_,_,domain,_,scope=intended_lab
    template=yaml.safe_load((ROOT/'tests/fixtures/response_signal_keep.yml').read_bytes())
    world,_=compose(template,'hold',domain,scope)
    # Original prospective r1 layout: twelve within75m geometrically, but only
    # eight definitely within the existing projection bound and no own-lane car.
    for slot in range(8):world['traffic_actors'][8+slot]['start_distance_m']=world['start_distance']+250.+50.*slot
    context=traffic_preparation_context(template,world)
    assert context['initial_definitely_nearby_actor_count']==8
    assert context['initial_nearby_lanes']==[0,2] and not context['all_lane_neighbours_present']
    assert not context['actual_moving_density_verified']
