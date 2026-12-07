"""Whitelisted sensor adapters for camera lane feedback; no lane/heading truth input."""
from dataclasses import dataclass
import math
from numbers import Real
import numpy as np
from scipy.spatial.transform import Rotation
from physics_clock_contract import parse_physics_clock


def _integer(value):
    try:
        if isinstance(value,(bool,np.bool_)):raise ValueError()
        result=int(value)
        if float(value)!=result:raise ValueError()
        return result
    except (ValueError,TypeError,OverflowError):
        raise ValueError('Missing or invalid independent frame identity')


def _number(value):
    if not isinstance(value,Real) or isinstance(value,(bool,np.bool_)) or not math.isfinite(value):
        raise ValueError('Own sensor must be finite and explicitly available')
    return float(value)


def selected_image_clock(frame_id,metadata):
    meta=metadata if isinstance(metadata,dict) else {}
    fid=_integer(frame_id)
    if fid<0 or _integer(meta.get('source_frame_id'))!=fid:
        raise ValueError('Selected image does not match its source identity')
    frame=_integer(meta.get('unity_frame_count'))
    parsed=parse_physics_clock(meta.get('capture_clock_json'),expected_kind='camera',expected_frame_id=fid,expected_unity_frame_count=frame)
    if parsed.clock is None or not parsed.clock.pose_clock_supported:
        raise ValueError('Direct selected-image pose epoch unavailable: '+parsed.reason)
    if parsed.clock.simulation_time_s-parsed.clock.physics_time_s>parsed.clock.fixed_delta_time_s+1e-6:
        raise ValueError('Selected-image pose phase exceeds recorded physics step')
    return parsed.clock


@dataclass(frozen=True)
class LaneSensorSample:
    time_s: float
    speed_3d_mps: float
    yaw_rate_right_radps: float
    wheel_angle_left_rad: float
    gravity_up_body: tuple[float,float,float]
    station_plan_m: float
    road_id: str
    unity_frame_count: int
    frame_time_s: float
    fixed_delta_time_s: float
    assistance: tuple[str,...]=('simulated scalar speed/world-up gyro/own-wheel encoder',
                               'simulated yaw-free gravity; no absolute body yaw input',
                               'GT-assisted map localization/station; static lane topology')

    def validate(self):
        values=[self.time_s,self.speed_3d_mps,self.yaw_rate_right_radps,self.wheel_angle_left_rad,
                self.station_plan_m,self.frame_time_s,self.fixed_delta_time_s,*self.gravity_up_body]
        if (not np.isfinite(values).all() or self.time_s<0 or self.speed_3d_mps<0 or self.station_plan_m<0 or
                not 0<self.fixed_delta_time_s<=1 or self.frame_time_s<self.time_s or
                self.frame_time_s-self.time_s>self.fixed_delta_time_s+1e-6 or
                len(self.gravity_up_body)!=3 or abs(np.linalg.norm(self.gravity_up_body)-1)>.01 or
                not self.road_id or self.unity_frame_count<0):
            raise ValueError('Invalid own-sensor/map sample or pose epoch')


def sensor_from_bridge(vehicle_state,station_plan_m,road_id):
    frame=_integer(vehicle_state.get('unityFrameCount',vehicle_state.get('unity_frame_count')))
    parsed=parse_physics_clock(vehicle_state.get('physicsClockJson'),expected_kind='vehicle',expected_unity_frame_count=frame)
    if parsed.clock is None or not parsed.clock.pose_clock_supported:
        raise ValueError('Direct own-sensor pose epoch unavailable: '+parsed.reason)
    rotation=vehicle_state.get('rotation')
    angular=vehicle_state.get('angularVelocity')
    if not isinstance(rotation,dict) or not isinstance(angular,dict):
        raise ValueError('Own attitude/gyro unavailable')
    quaternion=[_number(rotation.get(k)) for k in ('x','y','z','w')]
    gravity=Rotation.from_quat(quaternion).inv().apply([0.,1.,0.])
    sample=LaneSensorSample(parsed.clock.physics_time_s,_number(vehicle_state.get('speed')),
                            _number(angular.get('y')),math.radians(_number(vehicle_state.get('wheelSteerAngleActual'))),
                            tuple(map(float,gravity)),_number(station_plan_m),str(road_id),frame,
                            parsed.clock.simulation_time_s,parsed.clock.fixed_delta_time_s)
    sample.validate()
    return sample
