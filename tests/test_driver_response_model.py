from copy import deepcopy
import math
import struct
import pytest
from behavior.driver_response_model import DriverResponse,ResponseMode,ResponseBounds,native_float


BOUNDS=ResponseBounds(1.5,.75,1.,2.,75.)


@pytest.mark.parametrize('mode',list(ResponseMode))
@pytest.mark.parametrize('gap',[-30.,30.])
def test_delayed_bounded_conditional_motion_and_latched_role(mode,gap):
    r=DriverResponse(mode,BOUNDS);r.observe(True,2,2,True,gap)
    rate=offset=0.
    for i in range(600):
        value=r.step(9.,.02)
        if i<37:assert value==9
        assert abs(r.offset_mps)<=1.5+1e-12
        assert abs(r.offset_rate_mps2)<=1+1e-12
        assert abs(r.offset_rate_mps2-rate)/.02<=2+1e-10
        assert abs(r.offset_mps-offset)/.02<=1+1e-10
        # A pass changes observed relative geometry, never the episode role.
        r.observe(True,2,2,True,-gap)
        rate,offset=r.offset_rate_mps2,r.offset_mps
    sign=(1 if gap>0 else -1)*(1 if mode==ResponseMode.OPEN else -1 if mode==ResponseMode.CLOSE else 0)
    assert value==9+1.5*sign
    if mode!=ResponseMode.OFF:assert r.role==(1 if gap>0 else -1)


@pytest.mark.parametrize('cancel_at',[.2,1.4,5.])
@pytest.mark.parametrize('mode',[ResponseMode.OPEN,ResponseMode.HOLD,ResponseMode.CLOSE])
def test_cancellation_and_return_keep_original_rate_and_jerk_bounds(mode,cancel_at):
    r=DriverResponse(mode,BOUNDS);r.observe(True,2,2,True,-30)
    rate=offset=0.
    for i in range(1000):
        if i*.02>=cancel_at:r.observe(False,-1,2,True,-30)
        r.step(9.,.02)
        assert abs(r.offset_rate_mps2-rate)/.02<=2+1e-10
        assert abs(r.offset_mps-offset)/.02<=1+1e-10
        rate,offset=r.offset_rate_mps2,r.offset_mps
    assert r.phase==0 and r.role==0 and r.offset_mps==0


@pytest.mark.parametrize('value',[0.,-0.,1.234567,9.,25.])
def test_off_preserves_the_native_float_input_bits(value):
    r=DriverResponse(ResponseMode.OFF,BOUNDS)
    assert struct.pack('f',r.step(value,.02))==struct.pack('f',value)


def test_native_float_preference_addition_matches_each_actual_interface_rounding():
    r=DriverResponse(ResponseMode.OPEN,BOUNDS);r.observe(True,2,2,True,20.)
    for i in range(200):
        got=r.step(9.1234567,.02)
        assert struct.pack('f',got)==struct.pack('f',native_float(9.1234567)+native_float(r.offset_mps))


@pytest.mark.parametrize('index,value',[(0,0),(1,-1),(2,0),(3,0),(4,0),(0,float('nan')),(2,True)])
def test_missing_or_invalid_simulation_priors_are_not_assumed(index,value):
    args=[1.5,.75,1.,2.,75.];args[index]=value
    with pytest.raises(ValueError):ResponseBounds(*args)


def test_branch_copies_do_not_share_mutable_episode_state():
    a=DriverResponse(ResponseMode.OPEN,BOUNDS);a.observe(True,2,2,True,-10)
    b=deepcopy(a);b.step(9.,1.)
    assert a.age_s==0 and a.offset_mps==0 and b.age_s==1 and b.offset_mps<0


def test_emergency_following_is_still_owned_by_native_idm():
    from control.acc_controller import idm_acceleration,ACCParams
    r=DriverResponse(ResponseMode.OPEN,BOUNDS);r.observe(True,2,2,True,20.)
    for _ in range(500):desired=r.step(9.,.02)
    assert desired==10.5
    assert idm_acceleration(ACCParams(max_accel_mps2=2.,comfortable_decel_mps2=3.,time_headway_s=1.5,min_gap_m=2.),9.,desired,.5,9.)==-12
