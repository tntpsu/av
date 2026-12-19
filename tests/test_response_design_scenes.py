"""Prospective source-world geometry checks; no drive or model qualification."""
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from av_stack.road_network import RoadNetwork
from tools.response_design_scenes import compose_design_world
from tests.test_response_holdout_qualification import intended_lab

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('kind,mode,limit',[
    ('behind_recovery','open',12.),('ahead_departure','close',6.5),('coupled_keep','close',12.),
])
def test_design_world_uses_actual24_registry_static_preferences_and_full_root(kind,mode,limit,intended_lab):
    _,_,_,_,_,domain,_,scope=intended_lab
    template=yaml.safe_load((ROOT/'tests/fixtures/response_signal_keep.yml').read_bytes())
    before=deepcopy(template);world,readiness=compose_design_world(template,kind,domain,scope)
    assert template==before and readiness['status']=='PROSPECTIVE_INPUTS_ONLY'
    assert not readiness['actual_episode_role_verified'] and not readiness['model_qualification_issued']
    assert readiness['dense_traffic_claim'] is False
    actors=world['traffic_actors'];assert len(actors)==24
    assert [a['lane'] for a in actors]==[i//8 for i in range(24)]
    assert [a['gap_response_mode'] for a in actors]==['off']*20+[mode]+['off']*3
    assert all(a['reaction']=='idm' and a['travel_direction']=='same' and a['speed_profile']==dict(type='constant',speed_mps=9.) for a in actors)
    assert world['speed_limit']==limit and world['loop'] is False and world['start_distance']==1000.
    length=world['segments'][0]['length']
    assert all(length>a['start_distance_m']+cap*362. for a,cap in zip(actors,scope['actor_speed_upper_mps']))
    assert length>1000.+13.*362. and readiness['connection_station_m']>readiness['maximum_supported_ego_end_m']
    network=RoadNetwork.from_track(world)
    assert network.curves[network.topology.root_road_id].road.length_m==length
    assert all(s['curvature_continuous'] for s in network.seams())


def test_off_control_is_exact_same_physical_world_as_positive_behind_recovery(intended_lab):
    _,_,_,_,_,domain,_,scope=intended_lab
    template=yaml.safe_load((ROOT/'tests/fixtures/response_signal_keep.yml').read_bytes())
    positive,_=compose_design_world(template,'behind_recovery',domain,scope)
    off,_=compose_design_world(template,'off_no_request',domain,scope)
    assert positive==off


def test_coupled_input_keeps_named_lead_follower_and_responder_without_scripts(intended_lab):
    _,_,_,_,_,domain,_,scope=intended_lab
    template=yaml.safe_load((ROOT/'tests/fixtures/response_signal_keep.yml').read_bytes())
    world,_=compose_design_world(template,'coupled_keep',domain,scope)
    a=world['traffic_actors']
    assert (a[8]['lane'],a[8]['start_distance_m'])==(1,1200.)
    assert (a[9]['lane'],a[9]['start_distance_m'])==(1,900.)
    assert (a[19]['lane'],a[19]['start_distance_m'])==(2,1090.)
    assert (a[20]['lane'],a[20]['start_distance_m'])==(2,1190.)
    assert all(actor['enabled'] and set(actor['speed_profile'])=={'type','speed_mps'} for actor in a)


@pytest.mark.parametrize('kind,duration',[('easy_case',350.),('behind_recovery',60.),('ahead_departure',349.9)])
def test_scene_compiler_cannot_substitute_easier_mechanism_or_shorter_drive(intended_lab,kind,duration):
    _,_,_,_,_,domain,_,scope=intended_lab
    template=yaml.safe_load((ROOT/'tests/fixtures/response_signal_keep.yml').read_bytes())
    with pytest.raises(ValueError):compose_design_world(template,kind,domain,scope,duration_s=duration)
