import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_physics_clock import snapshot
from perception.lane_inputs import sensor_from_bridge,selected_image_clock


def vehicle():
    q=Rotation.from_euler('YXZ',[.7,.04,-.03]).as_quat()
    return dict(unityFrameCount=300,physicsClockJson=snapshot('vehicle',-1,300),
                rotation=dict(zip(('x','y','z','w'),q)),angularVelocity=dict(x=99.,y=.03,z=88.),speed=12.,wheelSteerAngleActual=2.)


def test_whitelist_and_yaw_poison_cannot_supply_lane_offset_or_absolute_heading():
    class Inputs(dict):
        def get(self,key,*args):
            assert key in ['unityFrameCount','unity_frame_count','physicsClockJson','rotation','angularVelocity','speed','wheelSteerAngleActual']
            return super().get(key,*args)
    original=vehicle();a=sensor_from_bridge(Inputs(original),30.,'road')
    poisoned=dict(original,headingDeltaDeg=1e6,courseDeltaDeg=1e6,bodySlipDeg=1e6,roadFrameLateralOffset=1e6,egoLaneIndex=0)
    q=Rotation.from_quat([original['rotation'][k] for k in ('x','y','z','w')]);q=(Rotation.from_euler('y',1.9)*q).as_quat()
    poisoned['rotation']=dict(zip(('x','y','z','w'),q))
    b=sensor_from_bridge(Inputs(poisoned),30.,'road')
    assert a.gravity_up_body==pytest.approx(b.gravity_up_body,abs=1e-12)
    assert a.yaw_rate_right_radps==b.yaw_rate_right_radps==.03
    assert a.wheel_angle_left_rad==pytest.approx(np.deg2rad(2.))


@pytest.mark.parametrize('field,value',[('physicsClockJson',''),('speed',None),('speed',True),('wheelSteerAngleActual',float('nan')),('rotation',{}),('angularVelocity',{})])
def test_missing_own_measurements_never_fall_back_to_truth(field,value):
    data=vehicle();data[field]=value
    with pytest.raises(ValueError):sensor_from_bridge(data,30.,'road')


def test_selected_image_requires_independent_identity_and_pose_clock():
    metadata=dict(source_frame_id=7,unity_frame_count=300,capture_clock_json=snapshot())
    assert selected_image_clock(7,metadata).physics_time_s==4.480000000000001
    for changed in [dict(metadata,source_frame_id=8),dict(metadata,capture_clock_json=''),dict(metadata,unity_frame_count=301)]:
        with pytest.raises(ValueError):selected_image_clock(7,changed)
