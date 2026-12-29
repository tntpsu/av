"""Straight geometry initializes the production map and longitudinal owners."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import yaml
from av_stack.config import load_config
from control.speed_governor import build_speed_governor
from tests.test_map_odometer_seed import OWNER_CLS, _owner, _frame
from tests.test_physics_clock import snapshot


@pytest.mark.parametrize('posted_mps',[4.,9.])
def test_straight_map_builds_real_profiles_and_advances_seeded_station(tmp_path,posted_mps):
    world=dict(name='straight-profile',loop=False,start_distance=100.,speed_limit=posted_mps,
        segments=[dict(type='straight',length=600.)])
    path=tmp_path/'straight.yml';path.write_text(yaml.safe_dump(world))
    o=_owner();o.config=load_config(None);o.trajectory_config=o.config['trajectory']
    o._velocity_profiler_enabled=True;o._lookahead_profiler_enabled=True
    o._posted_limit_ceiling=True;o.original_target_speed=9.
    o.speed_governor=build_speed_governor(o.trajectory_config,o.trajectory_config['speed_planner'])
    OWNER_CLS._load_reference_entry_track_profile(o,'straight-profile',str(path))
    assert o._track_profile_loaded and o._reference_entry_track_total_length_m==600.
    assert o._reference_entry_track_curves==[] and o._track_loop is False
    assert o._track_odometer_m==o._track_odometer_raw_m==100.
    profile=o._velocity_profile_base
    assert profile is o._velocity_profile and not profile.is_loop
    assert len(profile.stations_m)==601 and np.all(profile.kappa_abs==0.)
    assert np.allclose(profile.speeds_mps,posted_mps)
    assert o._lookahead_profile is not None
    # The normal production odometer supplies the same station used by prediction.
    o._camera_lane_estimator=lambda: SimpleNamespace(observer=SimpleNamespace(_x=[0.]))
    first=dict(_frame(0.,100.,t=0.),unityFrameCount=1,physicsClockJson=snapshot('vehicle',-1,1,0.))
    second=dict(_frame(1.2,101.2,t=.1),unityFrameCount=2,physicsClockJson=snapshot('vehicle',-1,2,.1))
    assert o._update_track_odometer(first)==100.
    assert o._update_track_odometer(second)==pytest.approx(101.2)
    assert o._map_segment_lookup_success_count>0
    assert o._velocity_profiler.lookup_speed(profile,o._track_odometer_m)==pytest.approx(posted_mps)


def test_empty_track_does_not_fabricate_a_profile(tmp_path):
    path=tmp_path/'empty.yml';path.write_text('name: empty\nsegments: []\nloop: false\n')
    o=_owner();o._velocity_profiler_enabled=True;o._lookahead_profiler_enabled=True
    OWNER_CLS._load_reference_entry_track_profile(o,'empty',str(path))
    assert not o._track_profile_loaded and o._reference_entry_track_total_length_m is None
    assert getattr(o,'_velocity_profile_base',None) is None
