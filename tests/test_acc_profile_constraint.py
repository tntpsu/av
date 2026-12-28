"""Closing-positive radar must constrain the profile at the lead's speed."""
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import pytest

from av_stack.config import load_config
from av_stack.orchestrator import AVStack
from control.radar_sensor import ForwardRadarSensor
from tests.acc_closedloop_harness import build_acc_controller
from trajectory.velocity_profiler import VelocityProfiler, VelocityProfilerConfig, VelocityProfile


@pytest.mark.parametrize("lead_speed", [0.0, 5.0, 8.0, 10.0])
def test_live_profile_uses_physical_lead_speed_for_closing_and_receding_cars(lead_speed):
    cfg = load_config()
    sensor = ForwardRadarSensor(gap_alpha=1, rate_alpha=1, range_offset_m=0)
    reading = sensor.read_frame(dict(radar_fwd_detected=True, radar_fwd_distance_m=12,
        radar_fwd_range_rate_mps=8-lead_speed, radar_fwd_snr=1))
    base = object()
    received = []
    def rebuild(profile, station, speed):
        assert profile is base and station == 112
        received.append(speed)
        return "constrained"
    owner = SimpleNamespace(_acc_enabled=True, _acc_radar_reading=reading,
        _acc_cfg_use_measured_dt=False, acc_controller=build_acc_controller(cfg),
        _velocity_profiler_enabled=True, _velocity_profiler=SimpleNamespace(rebuild_with_constraint=rebuild),
        _velocity_profile_base=base, _track_odometer_m=100)
    raw = dict(speed=8)
    AVStack._pf_apply_acc_override(owner, dict(governor_target_speed_mps=12), raw)
    assert received == [lead_speed]
    assert raw['acc_lead_speed_estimate_mps'] == lead_speed
    assert owner._velocity_profile == "constrained"


def test_prediction_profile_uses_the_same_acc_lead_estimate(monkeypatch):
    from tests.test_coordinated_prediction import scene
    from behavior.coordinated_prediction import rollout, SpeedOwners
    from control.acc_controller import ACCController
    from control.speed_governor import build_speed_governor
    obs, owners = scene()
    cfg = owners['config']
    profile = VelocityProfile(np.arange(2001.), np.full(2001, 12.), 2000., False,
        np.zeros(2001), np.full(2001, 12.))
    governor = build_speed_governor(cfg['trajectory'], cfg['trajectory']['speed_planner'])
    governor.speed_planner.reset(8, timestamp=10)
    owners['speed_owners'] = SpeedOwners(governor,
        VelocityProfiler(VelocityProfilerConfig(.981,.6,3,12,0,1)), profile, profile,12,False)
    obs = replace(obs, actors=tuple(replace(a, speed_mps=10, desired_speed_mps=10) for a in obs.actors))
    estimates, constraints = [], []
    compute = ACCController.compute_target_speed
    rebuild = VelocityProfiler.rebuild_with_constraint
    def compute_spy(self, **kw):
        result = compute(self, **kw)
        estimates.append(result.lead_speed_estimate_mps)
        return result
    def rebuild_spy(self, profile, station, speed, **kw):
        assert speed == estimates[-1]
        constraints.append(speed)
        return rebuild(self, profile, station, speed, **kw)
    monkeypatch.setattr(ACCController, 'compute_target_speed', compute_spy)
    monkeypatch.setattr(VelocityProfiler, 'rebuild_with_constraint', rebuild_spy)
    rollout(obs, **owners, horizon_s=2)
    assert constraints and max(constraints)>obs.speed_mps


def test_current_production_harness_uses_acc_lead_estimate_by_default(monkeypatch):
    from tests import lane_change_harness as harness
    from control.acc_controller import ACCController
    estimates, constraints = [], []
    compute = ACCController.compute_target_speed
    rebuild = VelocityProfiler.rebuild_with_constraint
    def compute_spy(self, **kw):
        output = compute(self, **kw)
        estimates.append(output.lead_speed_estimate_mps)
        return output
    def rebuild_spy(self, profile, station, speed, **kw):
        assert speed == estimates[-1]
        constraints.append(speed)
        return rebuild(self, profile, station, speed, **kw)
    monkeypatch.setattr(ACCController, 'compute_target_speed', compute_spy)
    monkeypatch.setattr(VelocityProfiler, 'rebuild_with_constraint', rebuild_spy)
    harness.run_corridor_launch_behind_stop_go_lead(duration_s=2, planner_start_s=100)
    assert constraints


def test_current_stop_go_pass_keeps_existing_timing_and_safety_limits(tmp_path):
    from tests import lane_change_harness as harness
    trace = harness.run_corridor_launch_behind_stop_go_lead()
    report, score = harness.score(trace, tmp_path/'current_profile_stop_go.h5')
    assert int(trace.col('collided').max()) == 0
    assert (report['n_changes'], report['n_success'], report['n_failed'], report['n_aborted']) == (1,1,0,0)
    assert report['lane_changes'][0]['completion_s'] <= 6.0
    assert score['score'] >= 95
