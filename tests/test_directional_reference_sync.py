"""A slightly stronger normal cap must not erase valid yielding deceleration."""
from dataclasses import replace
import pytest
from behavior.exit_yield import ExitYieldPlanner,YieldObservation,YieldActor
from behavior.lane_change import LaneChangeConfig


@pytest.mark.parametrize('drop_per_epoch',[.005,.015])
@pytest.mark.parametrize('schema',[0,1])
def test_falling_normal_limit_preserves_progress_toward_the_lower_yield_target(drop_per_epoch,schema):
    cfg=LaneChangeConfig(enabled=True)
    p=ExitYieldPlanner(cfg,reference_accel_mps2=.6,reference_jerk_mps3=.7)
    o=YieldObservation(0.,400.,8.,12.,1,2,600.,140.,
        (YieldActor('blocker',2,398.5,7.76,8.,True),
         YieldActor('rear',2,353.5,7.76,8.,True)),1.003,
        desired_speed_schema=schema)
    r=p.step(o,8.)
    assert r['state']=='yielding' and r['desired_cap_mps']==6.
    for k in range(1,21):
        normal=r['cap_mps']-drop_per_epoch
        t=.05*k
        current=replace(o,time_s=t,station_m=400.+8.*t,
            actors=tuple(replace(a,station_m=a.station_m+7.76*t) for a in o.actors))
        before=r['cap_accel_mps2']
        r=p.step(current,normal)
        assert abs(r['cap_accel_mps2']-before)<=p.jerk*.05+1e-9
        assert r['state']=='yielding' and r['desired_cap_mps']==6.
        assert r['cap_mps']<=normal
    # The persistent lower6m/s target earns the existing bounded braking
    # ramp. Resetting its negative state on every small ceiling change stalls
    # at one jerk increment (.035m/s²) indefinitely, as C19's failed forecast.
    assert r['cap_accel_mps2']==pytest.approx(-p.accel)
