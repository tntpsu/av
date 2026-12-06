from pathlib import Path
import sys

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analyze'))
import analyze_mpc_term_roles as roles


def test_derivative_uses_irregular_physical_seconds():
    t = np.cumsum(np.tile([.036, .070], 250))
    result = roles._derivative(t, t ** 2, np.ones(len(t), dtype=bool))
    assert np.allclose(result, 2 * t, atol=1e-10)


def test_lead_interpolates_seconds_not_rounded_frames():
    t = np.cumsum(np.tile([.036, .070], 250))
    result = roles._lead(t, 3 * t, .3, np.ones(len(t), dtype=bool))
    finite = np.isfinite(result)
    assert np.allclose(result[finite], 3 * (t[finite] + .3))
    assert np.isnan(result[-1])


def test_no_bridge_over_gap_or_inactive_interval():
    t = np.r_[np.arange(100) * .05, 10 + np.arange(100) * .05]
    x = t.copy()
    valid = np.ones(len(t), dtype=bool)
    valid[40:50] = False
    lead = roles._lead(t, x, .3, valid)
    assert np.isnan(lead[39]) and np.isnan(lead[99])
    assert np.isnan(lead[40:50]).all()
    derivative = roles._derivative(t, x, valid)
    assert np.allclose(derivative[np.isfinite(derivative)], 1)


def test_spectrum_uses_time_and_keeps_inactive_gap():
    t = np.cumsum(np.tile([.036, .070], 1000))
    x = np.sin(2 * np.pi * .8 * t)
    valid = np.ones(len(t), dtype=bool)
    valid[900:1100] = False
    result = roles._spectrum(t, x, valid)
    assert abs(result['peak_hz'] - .8) < .025
    assert result['end_frame'] < 900 or result['start_frame'] >= 1100


def test_old_synthetic_capture_clock_resolves_to_unity(tmp_path):
    with h5py.File(tmp_path / 'old.h5', 'w') as f:
        f['vehicle/timestamps'] = np.arange(100) / 13
        f['vehicle/unity_time'] = np.arange(100) * .05
        t, info = roles._clock(f, 100)
        assert np.allclose(t, np.arange(100) * .05)
        assert info['time_base_field'] == 'vehicle/unity_time'
        assert info['capture_dt_median_s'] == pytest.approx(.05)


@pytest.mark.parametrize('clock', [None, np.arange(100) / 13])
def test_unverified_clock_fails_closed(tmp_path, clock):
    with h5py.File(tmp_path / 'unknown.h5', 'w') as f:
        if clock is not None:
            f['vehicle/timestamps'] = clock
        with pytest.raises(ValueError, match='No verified recording clock'):
            roles._clock(f, 100)


@pytest.mark.parametrize('clock', [np.zeros(100), np.r_[np.arange(99) * .05, np.nan], np.arange(99) * .05])
def test_invalid_clock_fails_closed(tmp_path, clock):
    with h5py.File(tmp_path / 'bad.h5', 'w') as f:
        f['vehicle/unity_time'] = clock
        with pytest.raises(ValueError, match='increasing and signal-aligned'):
            roles._clock(f, 100)


def test_known_physics_pose_uses_existing_clock_resolver(tmp_path):
    stamps = .013 + np.cumsum(np.tile([.036, .070], 200))
    pose_time = np.floor(stamps / .02) * .02
    with h5py.File(tmp_path / 'physics.h5', 'w') as f:
        f['vehicle/timestamps'] = stamps
        f['vehicle/unity_time'] = stamps
        f['vehicle/speed'] = np.full(len(stamps), 10.)
        f['vehicle/position'] = np.column_stack([np.zeros(len(stamps)), np.zeros(len(stamps)), 10 * pose_time])
        t, info = roles._clock(f, len(stamps))
        assert info['pose_clock'] == 'physics_step'
        assert np.allclose(t, pose_time)


def test_correlation_is_reported_with_zero_lag_control():
    t = np.arange(1000) * .05
    heading = .01 * np.sin(t)
    sig = {'e_h': heading, 'controller_heading': heading, 'd_at_car': heading, 'lookahead': heading,
           'speed': np.full(len(t), 10.), 'kappa_ref': np.zeros(len(t)),
           'Ld': np.full(len(t), 8.), 'ref_source': np.full(len(t), 'at_car_gt_legacy')}
    result = roles.summarize(sig, t)
    assert result['groups']['all']['zero_lag_heading_corr'] > .999
    assert abs(result['groups']['all']['heading_derivative_corr']) < .05
    assert result['groups']['curve']['heading_derivative_corr'] is None
