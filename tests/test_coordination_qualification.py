"""Prospective future-error policy boundaries, separate from current camera coverage."""
from dataclasses import replace
import pytest

from behavior.coordinated_assessment import ErrorEnvelope
from tools.coordination_qualification import grade_errors, select_source_domain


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


def test_selection_uses_only_original_current_source_and_keeps_bad_futures():
    policy = ErrorEnvelope(12, 0.1, 0.4, 0, 0.8, 0, 1, 0.05, 0, 0.15, 0.01)
    domain = dict(minimum_speed_mps=6.0, maximum_speed_mps=13.0, maximum_actor_desired_mps=9.0)

    def forecast(frame, speed, **extra):
        return dict(
            frame=frame,
            source_speed_mps=speed,
            source_free_flow_mps=12.0,
            source_max_actor_desired_mps=9.0,
            source_station_bound_m=0.05,
            **extra
        )

    report = dict(forecasts=[forecast(1, 6.0), forecast(2, 5.9), forecast(3, 13.1)])
    errors = [
        dict(row(), source_frame=1, speed_error_mps=100.0),
        dict(row(), source_frame=2),
        dict(row(), source_frame=3),
    ]
    selected, sources = select_source_domain(report, errors, domain, policy)
    assert sources == {1} and selected == [errors[0]]
    assert grade_errors(selected, policy)  # The bad future is retained and fails.
    report["forecasts"][0]["source_station_bound_m"] = None
    assert select_source_domain(report, errors, domain, policy) == ([], set())


@pytest.mark.parametrize("fault", [None, "source", "native", "missing", "boolean"])
def test_current_future_driver_sources_must_match_without_filtering_bad_futures(fault):
    from tools.coordination_qualification import driver_source_failures
    p = dict(frame=7, scored_points=20, source_desired_speed_schema=1,
             native_desired_speed_schema=1)
    if fault == "source": p["source_desired_speed_schema"] = 0
    elif fault == "native": p["native_desired_speed_schema"] = 0
    elif fault == "missing": del p["source_desired_speed_schema"]
    elif fault == "boolean": p["source_desired_speed_schema"] = True
    report = dict(forecasts=[p])
    assert driver_source_failures(report, {7}, 1) == ([] if fault is None else [7])
    assert driver_source_failures(report, {7}) == []  # Legacy contract unchanged.
    assert report["forecasts"][0]["scored_points"] == 20


@pytest.mark.parametrize("fault", [None, "flag_only", "one_source", "outside_domain", "duplicate_role"])
def test_new_ordinary_gap_branch_requires_actual_distinct_qualified_source_epochs(fault):
    from copy import deepcopy
    from tools.coordination_qualification import ordinary_gap_coverage
    p=lambda i,t:dict(frame=i,source_time_s=t,scored_points=10)
    forecasts=[p(0,1.),p(1,1.5)]
    rows=[dict(yield_plan=dict(reason="ordinary_motion_opens_gap",cap_mps=None,
                              lane_change_authority=False)) for _ in range(2)]
    sources={0,1}
    if fault=="flag_only":rows[1]["yield_plan"]["cap_mps"]=6.
    elif fault=="one_source":forecasts=forecasts[:1]
    elif fault=="outside_domain":sources={0}
    elif fault=="duplicate_role":forecasts=[forecasts[0],forecasts[0]]
    report=dict(forecasts=forecasts);before=deepcopy(report)
    result=ordinary_gap_coverage(report,sources,rows)
    assert result["pass_coverage"] is (fault is None)
    assert report==before  # This coverage check never removes bad futures.
