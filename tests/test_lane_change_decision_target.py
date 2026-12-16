"""Logical lane decisions and already-sent command targets have distinct owners."""
from copy import copy
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from av_stack.orchestrator import AVStack
from av_stack.lane_change_reference import LaneChangePath
from data.formats.data_format import ControlCommand, RecordingFrame
from data.recorder import DataRecorder
from tests.test_recorder_lane_change_fields import _vs
from tools.lane_change_analysis import decision_events, reference_replay


def test_recorder_keeps_logical_target_separate_and_all_rows_aligned(tmp_path):
    recorder = DataRecorder(str(tmp_path), recording_name='decision_target')
    for i, (sent, decided) in enumerate([(1, 1), (1, 2), (2, 2)]):
        command = ControlCommand(timestamp=float(i), steering=0., throttle=.1, brake=0.,
            target_lane_index=sent, lane_change_state='changing' if i else 'keep',
            lane_change_reason='committed' if i == 1 else 'changing')
        # Also accepts pre-field API callers during the baseline witness.
        command.lane_change_target_lane_index = decided
        recorder.record_frame(RecordingFrame(timestamp=float(i), frame_id=i,
            vehicle_state=_vs(i), control_command=command))
    recorder.close()
    with h5py.File(recorder.output_file, 'r') as f:
        np.testing.assert_array_equal(f['control/target_lane_index'][:], [1, 1, 2])
        np.testing.assert_array_equal(f['control/lane_change_target_lane_index'][:], [1, 2, 2])
        assert len(f['control/lane_change_state']) == 3


def fixture_file(path, *, logical=True, sent_delayed=True, corrupt=False):
    n = 140
    commit = 2
    station = np.arange(n) * .6
    curve = LaneChangePath.minimum_jerk(station[commit], 0., 3.6, 60., 1, 2,
                                      design_speed_mps=12.)
    offset = np.array([0. if i < commit else curve.offset(s) for i, s in enumerate(station)])
    target = np.ones(n, dtype=np.int8)
    target[commit + int(sent_delayed):] = 2
    decision_target = np.ones(n, dtype=np.int8)
    decision_target[commit:] = 2
    if corrupt:
        decision_target[commit] = 1
    fields = {'control/target_lane_index': target,
        'control/lane_change_station_m': station,
        'control/lane_change_length_m': np.full(n, 60.),
        'control/lane_change_duration_s': np.full(n, 5.),
        'control/lane_reference_offset_m': offset,
        'control/lane_reference_cross_track_m': np.full(n, .02),
        'vehicle/road_frame_lateral_offset': offset + .02,
        'vehicle/unity_time': 10. + np.arange(n) * .05,
        'ground_truth/lane_count': np.full(n, 3),
        'ground_truth/lane_width_m': np.full(n, 3.6)}
    if logical:
        fields['control/lane_change_target_lane_index'] = decision_target
    with h5py.File(path, 'w') as f:
        for name, value in fields.items():
            f.create_dataset(name, data=value)
        reason = ['no_incentive'] * n
        reason[commit] = 'committed'
        state = ['keep'] * commit + ['changing'] * (n-commit)
        for name, value in [('control/lane_change_reason', reason),
                            ('control/lane_change_state', state)]:
            f.create_dataset(name, data=value, dtype=h5py.string_dtype())
    return path


def test_decision_and_path_replay_use_logical_destination_without_relabeling_command(tmp_path):
    with h5py.File(fixture_file(tmp_path/'split.h5'), 'r') as f:
        event = decision_events(f)[0]
        assert (event['from'], event['to']) == (1, 2)
        assert f['control/target_lane_index'][event['frame']] == 1
        replay = reference_replay(f)
        assert replay['status'] == 'ok', replay
        assert replay['n_paths'] == 1 and replay['path_max_abs_diff_m'] < 1e-12


def test_legacy_recording_keeps_original_replay(tmp_path):
    with h5py.File(fixture_file(tmp_path/'legacy.h5', logical=False, sent_delayed=False), 'r') as f:
        assert decision_events(f)[0]['to'] == 2
        assert reference_replay(f)['status'] == 'ok'


def test_original_staged_record_without_logical_destination_stays_failed(tmp_path):
    with h5py.File(fixture_file(tmp_path/'old-staged.h5', logical=False), 'r') as f:
        assert decision_events(f)[0]['to'] == 1
        assert reference_replay(f)['status'] == 'mismatch'


def test_wrong_logical_destination_still_fails_original_path_tolerance(tmp_path):
    with h5py.File(fixture_file(tmp_path/'wrong.h5', corrupt=True), 'r') as f:
        assert reference_replay(f)['status'] == 'mismatch'


def test_reference_corruption_still_fails_with_correct_logical_destination(tmp_path):
    path = fixture_file(tmp_path/'reference-corrupt.h5')
    with h5py.File(path, 'r+') as f:
        f['control/lane_reference_offset_m'][10] += .02
    with h5py.File(path, 'r') as f:
        assert reference_replay(f)['status'] == 'mismatch'


def test_actual_camera_writer_records_sent_and_post_send_decision_targets(tmp_path):
    from tests.test_camera_feedback_writers import stack_fixture
    owner, raw, meta = stack_fixture()
    recorder = DataRecorder(str(tmp_path), recording_name='real_camera_writer')
    owner.recorder = recorder
    owner.topdown_recording_interval_frames = 0
    owner.bridge.get_latest_unity_feedback.return_value = None
    owner._pf_record = AVStack._pf_record.__get__(owner, AVStack)
    send = owner._pf_send_control
    def decide_after_send(command, *args, **kwargs):
        result = send(command, *args, **kwargs)
        assert owner.bridge.set_control_command.call_args.kwargs['target_lane_index'] == 2
        owner._lane_change_decision = SimpleNamespace(state='changing', reason='committed',
            target_lane=1, duration_s=5., length_m=60.)
        owner._lane_target_index = 1
        # A later model refresh must not relabel the command already sent.
        model = copy(owner._lane_model)
        object.__setattr__(model, 'target_lane_index', 1)
        owner._lane_model = model
        return result
    owner._pf_send_control = decide_after_send
    try:
        owner._process_frame(np.zeros((480,640,3), dtype=np.uint8), 10.013, raw,
                             camera_frame_id=21, camera_frame_meta=meta)
    finally:
        recorder.close()
    with h5py.File(recorder.output_file, 'r') as f:
        assert len(f['control/target_lane_index']) == 1
        assert f['control/target_lane_index'][0] == 2
        assert f['control/lane_change_target_lane_index'][0] == 1
        feedback = json.loads(f['control/lane_feedback_json'][0])
        assert feedback['target_lane_index'] == 2
        assert f['control/lane_change_reason'][0] == b'committed'


def test_legacy_control_command_api_defaults_logical_target_to_sent_target(tmp_path):
    recorder = DataRecorder(str(tmp_path), recording_name='legacy_api')
    command = ControlCommand(timestamp=0., steering=0., throttle=0., brake=0., target_lane_index=2)
    recorder.record_frame(RecordingFrame(timestamp=0., frame_id=0,
        vehicle_state=_vs(0), control_command=command))
    recorder.close()
    with h5py.File(recorder.output_file, 'r') as f:
        assert f['control/target_lane_index'][0] == 2
        assert f['control/lane_change_target_lane_index'][0] == 2


def test_malformed_logical_target_does_not_fall_back_to_command_target(tmp_path):
    path = fixture_file(tmp_path/'malformed.h5')
    with h5py.File(path, 'r+') as f:
        del f['control/lane_change_target_lane_index']
        f.create_dataset('control/lane_change_target_lane_index', data=[1.])
    with h5py.File(path, 'r') as f:
        with pytest.raises(ValueError, match='Complete finite'):
            decision_events(f)
