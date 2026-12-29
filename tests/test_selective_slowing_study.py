from types import SimpleNamespace as NS
import pytest
from av_stack.response_prediction import SelectiveSlowingStudy
from behavior.coordination_evidence import model_config,production_model_identity
from av_stack.config import load_config

@pytest.fixture
def scene():
    lanes=[i//8 for i in range(24)]
    value=dict(partition='development',horizon_s=12.,maximum_own_speed_mps=13.,
               actor_lanes=lanes,actor_speed_upper_mps=[10.54]*24,case_id='x',
               origin_lane=1,target_lane=2,start_time_s=105.,end_time_s=305.,
               own_station_error_m=.1,actor_station_error_m=1.)
    dep=NS(value=value,committed=False,completed=False)
    rt=NS(departure_experiment=dep,activation_experiment=object(),return_experiment=None,
          preparation_experiment=None,signal_experiment=None,settings=dict(mode='shadow'))
    route=NS(cfg=dict(requested=False,yield_behind=False,coordination_mode='off'),
             track=dict(speed_limit=6.5,segments=[dict(type='straight',length=8000.)]),track_sha256='abc')
    decl=dict(policy='development_slow_opening_v1',case_id='x',track_sha256='abc')
    study=SelectiveSlowingStudy(decl,route,rt)
    actors=[NS(id='traffic/'+str(i),speed_mps=9.,station_m=3500.+i*50,lane=i//8) for i in range(24)]
    actors[20].station_m=1750.;actors[20].speed_mps=7.5
    o=NS(actors=actors,own_station_m=1700.,own_speed_mps=6.5,physical_lane=1,
         indication=NS(origin='accepted_command',target_lane=2))
    def sample(t,**override):
        o.time_s=t
        args=dict(normal=6.5,coverage=dict(front=True,rear=True,side=True,fresh=True,observed_time_s=t),
                  active=True,road=True,changing=False,packet=dict(committed=False,completed=False,new_departure_allowed=False))
        args.update(override)
        result=study.proposal(o,**args)
        assert result['speed_constraint_only'] and not result['lane_change_authority']
        return result['cap_mps']
    return sample,o,rt,route,decl

def test_speed_window_and_stop(scene):
    sample,o,rt,_,_=scene
    assert sample(104.) is None
    vals=[sample(105.+i*.05) for i in range(101)]
    assert vals[0]==6.5 and vals[-1]==6.25 and all(a>=b for a,b in zip(vals,vals[1:]))
    rt.departure_experiment.committed=True
    assert sample(110.05) is None

@pytest.mark.parametrize('who',[8,19,0])
def test_fast_follower_cancels_and_cannot_restart_at_full_drop(scene,who):
    sample,o,*_=scene
    sample(105.)
    assert sample(105.1)<6.5
    a=o.actors[who];a.speed_mps=10.5;a.station_m=1610.
    assert sample(105.15) is None
    a.station_m=1701.
    assert sample(105.2) is None
    a.station_m=3000.
    assert sample(105.25)==6.5

@pytest.mark.parametrize('speed',[0.,2.,6.5,9.,10.5,float('nan')])
def test_only_slow_opening_and_immediate_release_on_braking(scene,speed):
    sample,o,*_=scene
    sample(105.)
    assert sample(105.1)<6.5
    o.actors[20].speed_mps=speed
    assert sample(105.15) is None

@pytest.mark.parametrize('bad',[dict(changing=True),dict(active=False),dict(road=False),dict(coverage={}),
     dict(normal=5.),dict(normal=float('nan')),dict(packet=dict(committed=False,completed=False,new_departure_allowed=True))])
def test_ineligible_or_stronger_target(scene,bad):
    sample,*_=scene
    assert sample(110.,**bad) is None

def test_gap_or_lost_actor(scene):
    sample,o,*_=scene
    sample(105.)
    assert sample(105.5) is None
    o.actors.pop()
    assert sample(105.6) is None

def test_bound_only_to_explicit_study(scene):
    _,_,rt,route,decl=scene
    base=load_config()
    ident=production_model_identity(base)
    base['behavior']['development_slowing']=decl
    assert production_model_identity(base)!=ident
    assert model_config(model_config(base))==model_config(base)
    with pytest.raises(ValueError):SelectiveSlowingStudy(dict(decl,track_sha256='bad'),route,rt)
    route.cfg['requested']=True
    with pytest.raises(ValueError):SelectiveSlowingStudy(decl,route,rt)
