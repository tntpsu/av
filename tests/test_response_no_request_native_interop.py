"""Strict reader interoperability with original packets emitted by native tests.

These synthetic unit packets provide no drive, prediction or qualification credit.
"""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from behavior.response_observation import decode_indication

FIXTURE=Path(__file__).parent/'fixtures/response_no_request_native_packets.json'


def packet(name):
    value=json.loads(FIXTURE.read_bytes())
    assert value['schema']=='native_no_request_original_controls_v1'
    return value[name]


@pytest.mark.parametrize('name',['fresh','expired'])
def test_original_native_inactive_control_history_is_readable_without_signal_authority(name):
    value=packet(name)
    result=decode_indication(json.dumps(value),time_s=value['physics_time_s'],
        unity_frame=value['unity_frame_count'],lane_count=3)
    assert result.trace_session=='actual-native-control' and result.trace_seq==7
    assert result.feedback_deadline_s==12.
    assert result.target_lane==-1 and result.side==0 and result.events==()
    assert result.last_event_seq==result.dropped_before_seq==0
    assert value['accepted'] is (name=='fresh')
    assert value['source_fresh'] is (name=='fresh')


def test_original_native_startup_does_not_impersonate_a_command():
    value=packet('startup')
    with pytest.raises(ValueError):decode_indication(json.dumps(value),time_s=1.,unity_frame=50,lane_count=3)


@pytest.mark.parametrize('fault',['missing_owner','no_sequence','hidden_transition','active_expired_signal'])
def test_corrupted_inactive_native_history_cannot_hide_activity_or_missing_source(fault):
    value=deepcopy(packet('expired'))
    if fault=='missing_owner':value['trace_session']=''
    if fault=='no_sequence':value['trace_seq']=0
    if fault=='hidden_transition':value['last_event_seq']=1
    if fault=='active_expired_signal':value.update(target_lane=2,side=1,episode_start_physics_s=12.)
    with pytest.raises(ValueError):decode_indication(json.dumps(value),time_s=value['physics_time_s'],
        unity_frame=value['unity_frame_count'],lane_count=3)
