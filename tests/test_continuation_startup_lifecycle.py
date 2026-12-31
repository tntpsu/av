"""Unavailable cameras must not poison a history before its first episode."""
from av_stack.response_prediction import ResponseCoordinationRuntime
from tests.test_preparation_experiment import registered,prepared_scene
from tests.test_response_history_capture import native,camera,seed
from tests.test_active_response_continuation import scalar,cancelled
import pytest


def unavailable(t):
    c=camera(t);c['local_candidate_eligible']=False;return c


def test_unavailable_camera_before_initial_datum_keeps_history_uninitialized_and_usable(registered):
    r,_,_=registered;rt=r.coordination_runtime
    assert not rt.observe_source(native(9.9),unavailable(9.9),lane_count=3,station_source=scalar(9.9,r))
    assert rt.response_history.last is None
    assert rt.response_history.unavailable_reason is None
    assert rt.observe_source(native(9.92),camera(9.92),lane_count=3)
    assert rt.response_history.last.time_s==9.92


def test_brief_unavailable_camera_before_activation_keeps_original_camera_rejoin(registered):
    r,_,_=registered;rt=r.coordination_runtime
    assert rt.observe_source(native(9.9),camera(9.9),lane_count=3)
    assert not rt.observe_source(native(9.92),unavailable(9.92),lane_count=3,station_source=scalar(9.92,r))
    assert rt.response_history.unavailable_reason is None
    assert rt.observe_source(native(9.94),camera(9.94),lane_count=3)
    assert rt.observe_source(native(10.),camera(10.),lane_count=3)
    assert rt.response_history.freeze()


def test_brief_unavailable_camera_after_cancellation_keeps_original_rejoin(registered):
    r,_,_=registered;rt=seed(r)
    assert rt.observe_source(cancelled(10.2,10.18),camera(10.2),lane_count=3)
    assert not rt.observe_source(cancelled(10.22,10.18),unavailable(10.22),lane_count=3,station_source=scalar(10.22,r))
    assert rt.response_history.unavailable_reason is None
    assert rt.observe_source(cancelled(10.24,10.18),camera(10.24),lane_count=3)
    assert rt.response_history.freeze()


@pytest.mark.parametrize('previous_continuation',[False,True])
def test_indication_change_during_unqualified_callback_waits_for_current_camera_without_poisoning(registered,previous_continuation):
    r,_,_=registered;rt=seed(r)
    if previous_continuation:
        assert rt.observe_source(native(10.04),unavailable(10.04),lane_count=3,station_source=scalar(10.04,r))
    assert not rt.observe_source(cancelled(10.08,10.06),unavailable(10.08),lane_count=3,station_source=scalar(10.08,r))
    assert rt.response_history.unavailable_reason is None
    assert rt.observe_source(cancelled(10.12,10.06),camera(10.12),lane_count=3)
    assert rt.response_history.freeze()
