"""Actual HTTP receipt/recorder integration, independent of camera-frame rows."""
from copy import deepcopy
import json
import math
from types import SimpleNamespace

import h5py
import pytest

from bridge.client import UnityBridgeClient
from data.recorder import DataRecorder
from data.formats.data_format import RecordingFrame, VehicleState
from data.native_observations import FIELDS, POLICY, HISTORY_KEY, receive_history
from tests.test_recorded_duration import clock


def test_queued_json_owns_its_input_after_capture():
    from data.native_observations import encode_receipt, snapshot
    sample = {'trafficActorSpeedMps': [2., 3.], 'speed': float('nan'),
              HISTORY_KEY: {'rows': [{'speed': 4.}]}, 'extra': 'ignored'}
    frozen = snapshot(sample)
    encoded = encode_receipt(sample, 12, 987)
    sample['trafficActorSpeedMps'].clear()
    sample.pop(HISTORY_KEY)['rows'].clear()
    saved = json.loads(encoded)
    assert isinstance(encoded, str)
    assert saved['packet']['trafficActorSpeedMps'] == frozen['trafficActorSpeedMps'] == [2., 3.]
    assert saved['native_post_history'] == {'rows': [{'speed': 4.}]}
    assert math.isnan(saved['packet']['speed'])
    assert set(saved['packet']) == set(FIELDS)
    assert (saved['receipt_seq'], saved['received_monotonic_ns']) == (12, 987)
    assert json.loads(encode_receipt([], 13, 988))['packet'] == {'invalid_root': []}


def raw(t=1., frame=50):
    return dict(unityFrameCount=frame, physicsClockJson=clock(t, frame),
        position=dict(x=1., y=2., z=3.), rotation=dict(x=0., y=0., z=0., w=1.),
        velocity=dict(x=0., y=0., z=12.), speed=12.,
        trafficActorStationM=[100., 200.], trafficActorSpeedMps=[9., 9.],
        trafficActorDesiredSpeedMps=[9., 9.], trafficActorDesiredSpeedInitialized=[True, True],
        trafficActorIdmAccelMps2=[0., 0.],
        trafficActorLeaderKind=[0, 0], trafficActorReaction=[1, 1],
        egoAppliedIndicationJson='{}', responseDepartureExperimentJson='{}',
        trafficDriverResponseObservationJson='{}', trafficDriverResponseAuditJson='{}')


def with_history(value,rows=(),after=0.):
    return dict(value,**{HISTORY_KEY:receive_history(rows,value,after)})


def client(values):
    value = UnityBridgeClient.__new__(UnityBridgeClient)
    value.base_url = 'http://recording-test'
    value._native_observation_sink = None
    calls = []
    def get(url, **kwargs):
        calls.append((url, kwargs))
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: values.pop(0))
    value.session = SimpleNamespace(get=get)
    return value, calls


def packets(rec):
    with h5py.File(rec.output_file, 'r') as f:
        rows = [json.loads(x) for x in f['native_observations/packets_json'][:]]
        provenance = json.loads(f.attrs['metadata'])['recording_provenance']
    return rows, provenance


def test_real_camera_and_history_vehicle_receipts_are_recorded_before_caller_mutation(tmp_path):
    rec = DataRecorder(str(tmp_path), recording_name='http_receipts')
    rec.enable_native_observations()
    first, second = with_history(raw()), with_history(raw(1.18, 60),after=1.)
    originals = deepcopy([first, second])
    bridge, calls = client([first, second])
    bridge.set_native_observation_sink(rec.record_native_observation)
    try:
        assert bridge.get_latest_vehicle_state() is first
        assert bridge.get_latest_vehicle_state(own_history_after_physics_s=1., include_response_history=True) is second
        first['position']['x'] = 99.
        second['trafficActorStationM'][0] = 999.
        bridge.set_native_observation_sink(None)
    finally:
        rec.close()
    rows, provenance = packets(rec)
    assert [r['packet'] for r in rows] == [{k:v for k,v in p.items() if k in FIELDS} for p in originals]
    assert [r['native_post_history'] for r in rows] == [p[HISTORY_KEY] for p in originals]
    assert HISTORY_KEY not in first and HISTORY_KEY not in second
    assert [r['receipt_seq'] for r in rows] == [1, 2]
    assert rows[0]['received_monotonic_ns'] <= rows[1]['received_monotonic_ns']
    assert calls[1][1]['params'] == dict(own_history_after_physics_s=1., include_response_history=True,native_observation_after_physics_s=1.)
    assert provenance['native_observation_policy'] == POLICY
    assert provenance['native_observation_evidence']['received_packets'] == 2
    assert provenance['native_observation_evidence']['stored_packets'] == 2
    with h5py.File(rec.output_file, 'r') as f:
        assert len(f['vehicle/speed']) == 0  # no fabricated camera/vehicle rows


def test_real_async_writer_keeps_independent_counts_and_final_partial_batch(tmp_path):
    rec = DataRecorder(str(tmp_path), recording_name='mixed_batches')
    rec.enable_native_observations()
    try:
        for i in range(97):
            rec.record_native_observation(with_history(raw(1. + .02*i, 50+i)))
            if i in (0, 96):
                rec.record_frame(RecordingFrame(timestamp=1.+i*.02, frame_id=i,
                    vehicle_state=VehicleState(timestamp=1.+i*.02,
                        position=(1., 2., 3.), rotation=(0., 0., 0., 1.),
                        velocity=(0., 0., 12.), angular_velocity=(0., 0., 0.), speed=12.,
                        steering_angle=0., motor_torque=0., brake_torque=0.)))
        rec.flush()
    finally:
        rec.close()
    rows, provenance = packets(rec)
    assert len(rows) == 97 and [r['receipt_seq'] for r in rows] == list(range(1, 98))
    assert rows[-1]['packet'] == raw(2.92, 146)
    assert provenance['native_observation_evidence']['writer_error'] is None
    with h5py.File(rec.output_file, 'r') as f:
        assert len(f['vehicle/speed']) == 2


@pytest.mark.parametrize('fault', ['missing', 'nonfinite', 'nonobject'])
def test_capture_retains_invalid_decoded_data_for_strict_reader_rejection(tmp_path, fault):
    rec = DataRecorder(str(tmp_path), recording_name='invalid_'+fault)
    rec.enable_native_observations()
    value = raw()
    if fault == 'missing': del value['position']
    if fault == 'nonfinite': value['speed'] = float('nan')
    if fault == 'nonobject': value = ['invalid native root']
    try: rec.record_native_observation(value)
    finally: rec.close()
    rows, _ = packets(rec)
    captured = rows[0]['packet']
    if fault == 'missing': assert captured['position'] is None and set(captured) == set(FIELDS)
    if fault == 'nonfinite': assert math.isnan(captured['speed'])
    if fault == 'nonobject': assert captured == dict(invalid_root=value)


def test_writer_failure_is_latched_raw_closed_and_no_complete_evidence_issued(tmp_path, monkeypatch):
    rec = DataRecorder(str(tmp_path), recording_name='writer_failure')
    rec.enable_native_observations()
    def fail(_): raise OSError('injected HDF writer failure')
    monkeypatch.setattr(rec, '_flush_native_observations', fail)
    rec.record_native_observation(raw())
    with pytest.raises(RuntimeError, match='original recording retained'):
        rec.close()
    assert not rec.h5_file.id.valid
    rows, provenance = packets(rec)
    assert rows == []
    evidence = provenance['native_observation_evidence']
    assert evidence['received_packets'] == 1 and evidence['stored_packets'] == 0
    assert 'injected HDF writer failure' in evidence['writer_error']


def test_real_run_binds_before_first_get_and_real_stop_detaches_before_cleanup(tmp_path):
    from av_stack.orchestrator import AVStack
    rec = DataRecorder(str(tmp_path), recording_name='run_scope')
    bridge, calls = client([with_history(raw()), with_history(raw(1.18, 60),after=1.), raw(2., 100)])
    bridge.signal_shutdown = lambda: None
    owner = SimpleNamespace(config={'trajectory': {'lane_reference_source': 'camera_lane_map_context'}},
        safety_config={}, recorder=rec, bridge=bridge, _exit_route_runtime=None,
        _wait_for_bridge=lambda **kw: True, _drain_control_trace_events=lambda: '{}')
    def first(**kw):
        bridge.get_latest_vehicle_state()
        bridge.get_latest_vehicle_state(own_history_after_physics_s=1., include_response_history=True)
        return True
    owner._wait_for_first_frame = first
    owner.stop = lambda: AVStack.stop(owner)
    try:
        AVStack.run(owner, duration=0., record_native_observations=True)
    finally:
        if rec.h5_file.id.valid: rec.close()
    rows, _ = packets(rec)
    assert len(calls) == 3 and len(rows) == 2
    assert bridge._native_observation_sink is None
    assert owner._run_end_reason == 'duration'


def test_default_vehicle_get_has_no_observer_or_data_mutation():
    value = raw()
    bridge, _ = client([value])
    assert bridge.get_latest_vehicle_state() is value
    assert value == raw()


@pytest.mark.parametrize('flag', [None, 1, 'true'])
def test_capture_flag_is_explicit_and_typed(flag):
    from av_stack.orchestrator import AVStack
    with pytest.raises(ValueError, match='flag must be boolean'):
        AVStack.run(SimpleNamespace(), duration=0., record_native_observations=flag)


def test_capture_requires_live_recorder_and_bridge():
    from av_stack.orchestrator import AVStack
    with pytest.raises(ValueError, match='live recorder and bridge'):
        AVStack.run(SimpleNamespace(), duration=0., record_native_observations=True)


def test_channel_cannot_be_rebound_or_written_after_close(tmp_path):
    rec = DataRecorder(str(tmp_path), recording_name='channel_owner')
    with pytest.raises(RuntimeError, match='not open'): rec.record_native_observation(raw())
    rec.enable_native_observations()
    with pytest.raises(ValueError, match='once before recording'): rec.enable_native_observations()
    rec.close()
    with pytest.raises(RuntimeError, match='not open'): rec.record_native_observation(raw())


def test_capture_failure_cannot_be_mistaken_for_an_http_timeout():
    import requests
    bridge, _ = client([with_history(raw())])
    def fail(_): raise requests.exceptions.Timeout('recording callback failure')
    bridge.set_native_observation_sink(fail)
    with pytest.raises(requests.exceptions.Timeout, match='recording callback failure'):
        bridge.get_latest_vehicle_state()
