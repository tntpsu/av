"""Independent input contracts only; none of these tests earns driving credit."""
from copy import deepcopy
from pathlib import Path
import pytest
import yaml

from tools.response_independent_scenes import matrix, scene_key, compose, export_worlds
from tools.response_holdout_registration import REQUIRED_COVERAGE
from tools.response_holdout_qualification import COUPLED_KEYS
from tests.test_response_holdout_qualification import intended_lab
from av_stack.road_network import RoadNetwork

ROOT=Path(__file__).resolve().parents[1]


def test_complete_original_36_plus_12_coverage_without_substitution():
    rows=matrix()
    assert len(rows)==48
    assert {(r['regime'],r['truth_branch'],r['initial_relative_role'],r['family']) for r in rows if not r['coupled']}==REQUIRED_COVERAGE
    assert {(r['regime'],r['truth_branch'],r['initial_relative_role']) for r in rows if r['coupled']}==COUPLED_KEYS
    assert len({(r['regime'],scene_key(r)) for r in rows})==48


@pytest.mark.parametrize('spec',matrix()[::2]+matrix()[1::2])
def test_actual_world_preserves_every_actor_rule_full_root_and_no_qualification(spec,intended_lab):
    _,_,_,_,_,domain,_,scope=intended_lab
    template=yaml.safe_load((ROOT/'tests/fixtures/response_signal_keep.yml').read_bytes())
    before=deepcopy(template);world,ready=compose(template,spec,domain,scope)
    assert template==before
    assert len(world['traffic_actors'])==24
    assert [a['lane'] for a in world['traffic_actors']]==[i//8 for i in range(24)]
    assert all(a['reaction']=='idm' and a['speed_profile']==dict(type='constant',speed_mps=9.)
               for a in world['traffic_actors'])
    assert [a['gap_response_mode'] for a in world['traffic_actors']]==['off']*20+[spec['truth_branch']]+['off']*3
    assert ready['root_bounds']['all_actor_domain_checked'] and ready['minimum_initial_body_gap_m']>0
    assert not ready['actual_episode_role_verified'] and not ready['camera_and_native_feasibility_proven']
    assert not ready['model_qualification_issued'] and not ready['independent_qualification_credit']
    network=RoadNetwork.from_track(world)
    assert all(row['curvature_continuous'] for row in network.seams())
    if spec['coupled']:
        assert [s['speed_limit'] for s in world['segments']]==[12.,6.5]
        assert world['segments'][0]['length']==2100.
        assert world['traffic_actors'][9]['start_distance_m']==900.
        assert world['traffic_actors'][10]['start_distance_m']==800.
    elif spec['family']=='keep':
        assert ready['keep_blocker_actor_id'] in ('traffic/19','traffic/21')


@pytest.mark.parametrize('fault',['dropped_dimension','role_bool','unknown_branch','coupled_recovery','shortened'])
def test_authoring_rejects_changed_coverage_and_shortened_duration(fault,intended_lab):
    _,_,_,_,_,domain,_,scope=intended_lab
    spec=deepcopy(matrix()[0]);duration=350.
    if fault=='dropped_dimension':spec.pop('regime')
    elif fault=='role_bool':spec['initial_relative_role']=True
    elif fault=='unknown_branch':spec['truth_branch']='favorable'
    elif fault=='coupled_recovery':spec.update(coupled=True,family='recovery')
    else:duration=60.
    template=yaml.safe_load((ROOT/'tests/fixtures/response_signal_keep.yml').read_bytes())
    with pytest.raises(ValueError):compose(template,spec,domain,scope,duration_s=duration)


def test_development_overlap_is_rejected_before_any_export(tmp_path,intended_lab):
    _,_,_,_,_,domain,_,scope=intended_lab
    first=matrix()[0];cid='fresh_'+first['regime']+'_'+scene_key(first)
    output=tmp_path/'worlds'
    with pytest.raises(ValueError,match='development-disjoint'):
        export_worlds('unused','unused',output,domain,scope,prefix='fresh',development_case_ids=[cid])
    assert not output.exists()


@pytest.mark.parametrize('prefix',['','x','../escape'])
def test_invalid_case_prefix_cannot_create_output(prefix,tmp_path,intended_lab):
    _,_,_,_,_,domain,_,scope=intended_lab
    output=tmp_path/'worlds'
    with pytest.raises(ValueError,match='prefix'):
        export_worlds('unused','unused',output,domain,scope,prefix=prefix)
    assert not output.exists()
