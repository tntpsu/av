"""A position correction must not jump a committed reference to its target lane."""
import pytest

from av_stack.lane_change_reference import LaneChangePath
from av_stack.orchestrator import (
    _lane_change_path_offset,
    _lane_change_path_heading_rad,
    _lane_change_path_curvature,
)


@pytest.mark.parametrize("revision", [0.0, -1e-9, -1e-4, -0.01])
def test_committed_path_keeps_origin_during_station_revision(revision):
    path = LaneChangePath.minimum_jerk(421.5473, -3.6, 0.0, 60.0, 0, 1, design_speed_mps=12.0)
    station = path.u0 + revision
    assert _lane_change_path_offset(path, {}, station) == pytest.approx(-3.6)
    assert _lane_change_path_heading_rad(path, {}, station) == pytest.approx(0.0)
    assert _lane_change_path_curvature(path, {}, station) == pytest.approx(0.0)


def test_abort_reference_keeps_matched_derivatives_during_revision():
    original = LaneChangePath.minimum_jerk(400.0, -3.6, 0.0, 60.0, 0, 1, design_speed_mps=12.0)
    abort = original.reversed_from(420.0, -3.6, 40.0, 0, t=2.0)
    assert _lane_change_path_offset(abort, {}, 420.0 - 1e-5) == pytest.approx(abort.y0)
    assert _lane_change_path_heading_rad(abort, {}, 420.0 - 1e-5) == pytest.approx(
        abort.heading_rad(abort.u0)
    )
    assert _lane_change_path_curvature(abort, {}, 420.0 - 1e-5) == pytest.approx(
        abort.curvature(abort.u0)
    )


def test_finished_or_missing_path_preserves_idle_reference():
    path = LaneChangePath.minimum_jerk(400.0, -3.6, 0.0, 60.0, 0, 1, design_speed_mps=12.0)
    assert _lane_change_path_offset(path, {}, 460.0) is None
    assert _lane_change_path_offset(None, {}, 400.0) is None
    assert _lane_change_path_offset(path, {}, None) is None
