from pathlib import Path
import json,sys,types
import pytest,yaml
D=Path(__file__).resolve().parent;C=D/'repo';sys.path.insert(0,str(C))
pkg=types.ModuleType('av_stack');pkg.__path__=[str(C/'av_stack')];sys.modules.setdefault('av_stack',pkg)
from fixture_domain import require_actor_domain

@pytest.mark.parametrize('name',['fast_rear_future_unsafe','follower_limited_yield'])
def test_existing_safety_fixture_requires_independent_actor15_qualification(name):
    registry=json.loads((D/'artifacts/safety-baseline-v1/registry.json').read_text())
    case=next(c for c in registry['cases'] if c['id']==name)
    track=yaml.safe_load((C/case['track']).read_text())
    with pytest.raises(ValueError):require_actor_domain(track,dict(maximum_actor_desired_mps=9.))
    assert require_actor_domain(track,dict(maximum_actor_desired_mps=15.))['supported_new_coordination']

def test_future_script_cannot_be_relabelled_as_supported_prediction():
    track=yaml.safe_load((C/'tracks/exits/o4_follower_abort.yml').read_text())
    with pytest.raises(ValueError):require_actor_domain(track,dict(maximum_actor_desired_mps=15.))
    result=require_actor_domain(track,dict(maximum_actor_desired_mps=15.),original_owner_parity=True)
    assert not result['supported_new_coordination'] and result['original_owner_parity']
