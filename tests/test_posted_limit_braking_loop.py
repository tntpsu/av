"""The complete free-flow speed chain must approach a lower posted limit.

Uses the production spatial profile, governor, planner, longitudinal controller
and the identified plant. This is design evidence; native driving is separate.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest
from av_stack.config import load_config
from control.speed_governor import build_speed_governor
from control.longitudinal_plant import PointMassPlant
from trajectory.velocity_profiler import VelocityProfiler, VelocityProfilerConfig
from acc_closedloop_harness import build_longitudinal_controller
from tools.actuator_map import CLAMP_ARRIVAL_WARN_MPS


@pytest.mark.parametrize('dt', [.02, .05, .10])
def test_current_speed_posted_drop_without_native_velocity_clipping(dt):
    cfg = load_config('config/av_stack_config.yaml')
    governor = build_speed_governor(cfg['trajectory'], cfg['trajectory']['speed_planner'])
    controller = build_longitudinal_controller(cfg)
    # Deliberately no speed clamp: measure what the driving chain delivers.
    plant = PointMassPlant()
    profiler = VelocityProfiler(VelocityProfilerConfig(
        1.1772, 2., 1.8, 12., 3., 1., True,
        governor.speed_planner.minimum_jerk_limit_mps3))
    profile = profiler.build_profile([], 8000., False, [
        dict(start_m=0., end_m=2100., v_limit_mps=12.),
        dict(start_m=2100., end_m=8000., v_limit_mps=6.5)])
    speed, station, arrival = 12., 2000., None
    speeds, acceleration = [], []
    for i in range(int(28/dt)):
        spatial_target = profiler.lookup_speed(profile, station)
        output = governor.compute_target_speed(12., 0., 0., 100., speed, i*dt,
                                              profile_speed=spatial_target, profile_shadow_mode=False)
        throttle, brake = controller.compute_control(
            current_speed=speed, reference_velocity=output.target_speed,
            dt=dt, reference_accel=output.planned_accel, current_curvature=0.,
            min_speed_floor=None, grade_rad=0., acc_state_code='FREE_FLOW')
        next_speed = plant.step(speed, throttle, brake, 0., dt)
        next_station = station+next_speed*dt
        if station < 2100. <= next_station:
            arrival = next_speed
        speeds.append(next_speed)
        acceleration.append((next_speed-speed)/dt)
        speed, station = next_speed, next_station
    assert arrival is not None
    assert arrival-6.5 <= CLAMP_ARRIVAL_WARN_MPS
    assert min(speeds) >= 6.5-1.2  # existing own-speed error envelope
    assert abs(speeds[-1]-6.5) < .15
    assert np.percentile(np.abs(acceleration), 95) <= 3.0  # existing comfort gate
