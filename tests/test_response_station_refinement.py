"""Same-epoch camera corrections are distinct from contradictory native motion."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import pytest

from behavior.response_hypotheses import ResponseHistory
from behavior.response_observation import decode_observation
from tests.test_response_hypotheses import DOMAIN,history
from tests.test_response_observation import scene,decode
from response_prediction_contract import load_domain


def test_real_failed_native_rows_refine_the_same_body_without_advancing_response():
    fixture=json.loads((Path(__file__).parent/'fixtures/native_response_station_refinement.json').read_text())
    domain=replace(DOMAIN,base_preferences=(('traffic/0',9.),('traffic/1',9.),('traffic/2',9.)))
    h=ResponseHistory(domain);revised=False
    for row in fixture['rows']:
        o=decode_observation(row['raw'],row['camera'],actor_lanes=(1,2,1),lane_count=3,allow_probe=True)
        before=deepcopy(h.responses);old=h.last;h.update(o)
        if old is not None and o.time_s==old.time_s:
            assert h.responses==before and h.last.own_station_m==o.own_station_m
            assert old.own_station_m!=o.own_station_m;revised=True
    assert revised and fixture['partition']=='development_failed_native_capture'


@pytest.mark.parametrize('shift',[0.,1e-10,.05,.19])
def test_a_bounded_current_estimate_revision_never_restarts_or_steps_a_latched_episode(shift):
    h=history();before=deepcopy(h.responses);o=replace(h.last,own_station_m=h.last.own_station_m+shift)
    h.update(o)
    assert h.last==o and h.responses==before
    assert h.unavailable_reason is None


def test_a_later_render_frame_can_report_the_same_native_physics_sample():
    h=history();before=deepcopy(h.responses);o=h.last
    o=replace(o,unity_frame=o.unity_frame+1,indication=replace(o.indication,unity_frame=o.indication.unity_frame+1),own_station_m=o.own_station_m+.001)
    h.update(o)
    assert h.last==o and h.responses==before
    assert all(s.source_unity_frame==o.unity_frame for s in h.freeze())


@pytest.mark.parametrize('fault',['actor_position','actor_speed','own_speed','signal_identity','indication_event','lane_count','clock_step'])
def test_same_body_revision_cannot_hide_changed_native_motion_or_intention(fault):
    h=history();o=h.last
    if fault=='actor_position':o=replace(o,actors=(replace(o.actors[0],station_m=o.actors[0].station_m+.001),o.actors[1]))
    elif fault=='actor_speed':o=replace(o,actors=(replace(o.actors[0],speed_mps=o.actors[0].speed_mps+.001),o.actors[1]))
    elif fault=='own_speed':o=replace(o,own_speed_mps=o.own_speed_mps+.001)
    elif fault=='signal_identity':o=replace(o,indication=replace(o.indication,trace_seq=o.indication.trace_seq+1))
    elif fault=='indication_event':o=replace(o,indication=replace(o.indication,last_event_seq=o.indication.last_event_seq+1))
    elif fault=='lane_count':o=replace(o,lane_count=o.lane_count+1)
    else:o=replace(o,fixed_dt_s=o.fixed_dt_s*.5)
    with pytest.raises(ValueError):h.update(o)
    with pytest.raises(ValueError):h.freeze()


def test_cumulative_same_body_drift_cannot_evade_the_original_source_budget():
    h=history();origin=h.last.own_station_m
    h.update(replace(h.last,own_station_m=origin+.15))
    with pytest.raises(ValueError,match='Contradictory'):h.update(replace(h.last,own_station_m=origin+.3))


@pytest.mark.parametrize('covariance',[None,[],[[True]],[[float('nan')]],[[float('inf')]],[[.01]],[[-1.]]])
def test_camera_station_uncertainty_must_fit_the_unchanged_original_source_budget(covariance):
    raw,camera=scene();camera['covariance']=covariance
    with pytest.raises(ValueError):decode(raw,camera)
