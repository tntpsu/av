"""Prospective future-error policy boundaries, separate from current camera coverage."""
from dataclasses import replace
import pytest

from behavior.coordinated_assessment import ErrorEnvelope
from tools.coordination_qualification import grade_errors


def row():
    return dict(
        source_frame=7,
        horizon_s=5.0,
        station_error_m=-1.1,
        speed_error_mps=0.6,
        max_actor_station_error_m=1.25,
        max_actor_speed_error_mps=0.20,
    )


def test_every_error_component_obeys_its_registered_future_bound():
    policy = ErrorEnvelope(12, 0.1, 0.2, 0, 0.6, 0, 1, 0.05, 0, 0.15, 0.01)
    assert grade_errors([row()], policy) == []
    for key in (
        "station_error_m",
        "speed_error_mps",
        "max_actor_station_error_m",
        "max_actor_speed_error_mps",
    ):
        r = row()
        r[key] *= 1.01
        failures = grade_errors([r], policy)
        assert len(failures) == 1 and failures[0]["source_frame"] == 7
    with pytest.raises(ValueError):
        grade_errors([dict(row(), horizon_s=13.0)], policy)
    # Tightening a frozen policy exposes a failure rather than silently
    # assigning it another source/phase or treating it as an empty gap.
    assert grade_errors([row()], replace(policy, actor_station_m=0.5))
