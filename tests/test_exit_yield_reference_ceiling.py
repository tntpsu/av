"""A stronger active speed ceiling must not hide an unbounded release step."""
from dataclasses import replace
import pytest
from behavior.exit_yield import ExitYieldPlanner,YieldActor,YieldObservation
from behavior.lane_change import LaneChangeConfig


@pytest.mark.parametrize('held_normal',[7.4,12.])
def test_matching_reference_release_preserves_existing_acceleration_and_jerk_limits(held_normal):
    p=ExitYieldPlanner(LaneChangeConfig(enabled=True),reference_accel_mps2=.6,reference_jerk_mps3=.7)
    base=YieldObservation(0.,300.,7.4,12.,1,2,400.,140.,
        (YieldActor('passing',2,300.,15.,15.,True),),1.01)
    previous=None
    for i in range(401):
        t=i*.05
        o=replace(base,time_s=t,station_m=300.+7.4*t,distance_to_decision_m=400.-7.4*t,
            actors=(replace(base.actors[0],station_m=300.+15.*t),))
        r=p.step(o,held_normal)
        assert r['pair']==['passing',None]
        assert r['cap_mps'] <= held_normal
        previous=r
    if held_normal > 7.4:
        # A brief stronger ceiling also owns the applied reference; releasing
        # it cannot reveal an old higher proposal on the following epoch.
        t=20.05
        o=replace(base,time_s=t,station_m=300.+7.4*t,distance_to_decision_m=400.-7.4*t,
            actors=(replace(base.actors[0],station_m=300.+15.*t),))
        previous=p.step(o,7.4)
    t=20.05 if held_normal==7.4 else 20.10
    o=replace(base,time_s=t,station_m=300.+7.4*t,distance_to_decision_m=400.-7.4*t,
        actors=(replace(base.actors[0],station_m=300.+15.*t),))
    released=p.step(o,12.)
    assert released['cap_mps']-previous['cap_mps'] <= .6*.05+1e-9
    assert abs(released['cap_accel_mps2']-previous['cap_accel_mps2']) <= .7*.05+1e-9


def test_invalid_driver_source_remains_serializable_unavailable_advice():
    import json
    p=ExitYieldPlanner(LaneChangeConfig(enabled=True), reference_accel_mps2=.6, reference_jerk_mps3=.7)
    o=YieldObservation(0.,300.,8.,12.,1,2,400.,140.,(),1.01,
                       desired_speed_schema=float("nan"))
    result=p.step(o,12.)
    assert result["state"]=="unavailable" and result["cap_mps"] is None
    assert result["desired_speed_schema"] is None
    json.dumps(result,allow_nan=False)
