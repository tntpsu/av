"""A straight zero is unobservable; genuine excited/frozen channels still fail."""
import h5py
import numpy as np
import pytest
from tools.debug_visualizer.backend import invariant_lint as il


def straight(path):
    n=60;t=np.linspace(0,10,n)
    with h5py.File(path,'w') as f:
        values={il.SPEED:3+np.sin(t),il.UNITY_TIME:t,il.STEERING_CMD:np.zeros(n),
                il.STEER_ACTUAL_DEG:np.zeros(n),il.STEER_INPUT:np.zeros(n),
                il.AT_CAR_CROSS_TRACK:np.zeros(n),il.GT_CURVATURE:np.zeros(n),
                il.CURVATURE_MAP_ABS:np.zeros(n),il.TARGET_LANE_IDX:np.ones(n),
                il.GT_SEL_LANE_IDX:np.ones(n),'control/lateral_error':.01*np.sin(t),
                'vehicle/car_heading_deg':np.zeros(n),'vehicle/road_heading_deg':np.zeros(n),
                'vehicle/position':np.column_stack((np.full(n,1.8),np.ones(n),10+3*t)),
                'control/lane_change_state':np.array([b'keep']*n)}
        for key,value in values.items():f[key]=value
    return path


def check(path):
    with h5py.File(path,'r') as f:return il.check_field_health(f)


def test_straight_zero_is_reported_unobservable_not_certified(tmp_path):
    result=check(straight(tmp_path/'straight.h5'))
    assert result['severity']=='WARN'
    assert set(result['value']['unexcited_lateral'])=={il.STEERING_CMD,il.STEER_ACTUAL_DEG,il.AT_CAR_CROSS_TRACK}
    assert result['value']['frozen_must_vary']==[]
    assert result['value']['straight_motion_evidence']['travel_m']==pytest.approx(30)
    assert 'cannot be proved' in result['detail']


@pytest.mark.parametrize('field', [il.GT_CURVATURE,il.CURVATURE_MAP_ABS,il.STEER_INPUT,
                                  il.STEERING_CMD,il.STEER_ACTUAL_DEG,il.AT_CAR_CROSS_TRACK])
def test_nonzero_or_turn_excitation_does_not_excuse_frozen_channels(tmp_path,field):
    p=straight(tmp_path/'excited.h5')
    with h5py.File(p,'r+') as f:f[field][:]=.01
    assert check(p)['severity']=='FAIL'


@pytest.mark.parametrize('missing', ['vehicle/position','vehicle/road_heading_deg',il.CURVATURE_MAP_ABS,'control/lane_change_state'])
def test_missing_corroboration_preserves_failure(tmp_path,missing):
    p=straight(tmp_path/'missing.h5')
    with h5py.File(p,'r+') as f:del f[missing]
    assert check(p)['severity']=='FAIL'


@pytest.mark.parametrize('kind', ['curve_pose','turn_heading','lane_change','nan_pose','freeze_speed','freeze_time','lateral_error'])
def test_real_motion_or_other_recorder_dropouts_still_fail(tmp_path,kind):
    p=straight(tmp_path/'bad.h5')
    with h5py.File(p,'r+') as f:
        if kind=='curve_pose':f['vehicle/position'][:,0]=np.linspace(1.8,2.0,60)
        elif kind=='turn_heading':f['vehicle/car_heading_deg'][30:]=1.
        elif kind=='lane_change':f[il.TARGET_LANE_IDX][30:]=0
        elif kind=='nan_pose':f['vehicle/position'][20,0]=np.nan
        elif kind=='freeze_speed':f[il.SPEED][:]=0
        elif kind=='freeze_time':f[il.UNITY_TIME][:]=1
        elif kind=='lateral_error':f['control/lateral_error'][:]=0
    assert check(p)['severity']=='FAIL'
