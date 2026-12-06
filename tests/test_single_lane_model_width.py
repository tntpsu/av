"""An observed one-line run must recover from a lane-change width outlier."""
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from av_stack import AVStack


def stack(mode, side, model_width=3.6):
    st = AVStack.__new__(AVStack)
    st.frame_count = 1
    st.config = {"perception": {"single_line_completion": mode}}
    st.previous_left_lane_x = -5.6
    st.previous_right_lane_x = 1.8
    st._lane_model = SimpleNamespace(lane_width_m=model_width)
    st.trajectory_planner = SimpleNamespace(
        image_height=480, image_width=640, lookahead_distance=6,
        _convert_image_to_vehicle_coords=lambda x, y, **kw: ((x - 320) * 1.8 / 80, 6),
    )
    coeff = np.array([0., 0., 240. if side == 'left' else 400.])
    pr = dict(lane_coeffs=[coeff, None] if side == 'left' else [None, coeff],
              confidence=.8, detection_method='segmentation', num_lanes_detected=1,
              fit_points_left=[], fit_points_right=[])
    geo = defaultdict(float, current_speed=12., reference_lookahead=6., gt_lookahead_distance=6.)
    return st, pr, geo


@pytest.mark.parametrize('side', ['left', 'right'])
def test_known_lane_width_recovers_from_poisoned_history(side):
    st, pr, geo = stack('lane_model_width', side)
    for _ in range(4):
        result = st._pf_apply_lane_gating(pr, geo, {}, {'prev_timestamp': 1.}, 1.05)
        left, right = result['left_lane_line_x'], result['right_lane_line_x']
        assert right - left == pytest.approx(3.6)
        assert (right + left) / 2 == pytest.approx(0.)
        st.previous_left_lane_x, st.previous_right_lane_x = left, right


def test_prior_mode_keeps_history_for_a_reproducible_rollback():
    st, pr, geo = stack('lane_model', 'right')
    result = st._pf_apply_lane_gating(pr, geo, {}, {'prev_timestamp': 1.}, 1.05)
    assert result['right_lane_line_x'] - result['left_lane_line_x'] == pytest.approx(7.4)


def test_missing_valid_lane_model_keeps_existing_fallback():
    st, pr, geo = stack('lane_model_width', 'right', model_width=float('nan'))
    result = st._pf_apply_lane_gating(pr, geo, {}, {'prev_timestamp': 1.}, 1.05)
    assert result['right_lane_line_x'] - result['left_lane_line_x'] == pytest.approx(7.4)
