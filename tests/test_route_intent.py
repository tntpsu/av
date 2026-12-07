"""Passive route evidence, source isolation, persisted contracts and command parity."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import pytest
import yaml

from av_stack.road_topology import RoadTopology
from av_stack.route_intent import RouteIntentRecorder, resolved_route_config
from behavior.lane_change import LaneChangeConfig
from behavior.route_intent import PassiveRouteIntent, RouteObservation, TrafficCoverage
from route_intent_contract import route_label
from tools.route_intent import analyze_route_intent
from tests.test_route_topology import track, FIXTURE
from tests.test_physics_clock import snapshot


def config():
    cfg = yaml.safe_load(Path('config/av_stack_config.yaml').read_text())
    cfg['behavior']['route_intent'] = dict(enabled=True, mode='passive', connection_id='exit_1')
    cfg['perception']['lane_feedback']['observer']['max_unobserved_s'] = .2
    return cfg


def monitor(goal='exit_1', raw=None):
    return PassiveRouteIntent(RoadTopology.from_track(raw or track()), goal,
                              LaneChangeConfig.from_config(config()), max_input_age_s=.2)


def observation(**kwargs):
    obs = RouteObservation(time_s=10, road_id='main', lane_id='main/lane/0', station_m=0,
                           speed_mps=10, design_speed_mps=15, lane_feedback_source='camera_lane_map_context',
                           position_source='assisted_gnss_map_station', kappa_horizon=((0., 0.), (500., 0.)))
    return replace(obs, **kwargs)


def test_preparation_uses_existing_budget_lane_sequence_and_holding_model():
    m = monitor()
    start = m.step(observation())
    prep = start['preparation']
    assert start['state'] == 'approach'
    assert prep['required_changes'] == 2
    assert prep['holding_distance_m'] == pytest.approx(15**2 / (2 * m.cfg.idm.comfortable_decel_mps2))
    assert prep['preparation_distance_m'] > prep['lane_sequence_distance_m'] > 0
    station = 700 - prep['preparation_distance_m'] + 1
    assert m.step(observation(time_s=11, station_m=station))['state'] == 'prepare_exit'
    one = monitor().step(observation(lane_id='main/lane/1'))['preparation']
    assert one['required_changes'] == 1
    assert one['lane_sequence_distance_m'] == pytest.approx(prep['lane_sequence_distance_m'] / 2)
    assert monitor().step(observation(design_speed_mps=10))['preparation']['preparation_distance_m'] < prep['preparation_distance_m']
    assert start['assistance'] == ['assisted_gnss_map_station']
    assert start['command_authority'] is start['maneuver_authorized'] is False


def test_missed_exit_latches_and_never_becomes_a_late_crossing():
    m = monitor()
    missed = m.step(observation(station_m=701))
    assert missed['state'] == 'missed_exit'
    assert m.step(observation(time_s=11, station_m=702, lane_id='main/lane/2'))['state'] == 'missed_exit'
    m.reset()
    assert m.step(observation(station_m=750, lane_id='main/lane/2'))['state'] == 'exit_selected'
    assert m.step(observation(time_s=11, station_m=801, lane_id='main/lane/2'))['state'] == 'missed_exit'


def test_gore_or_solid_crossing_is_never_advised():
    raw = track()
    raw['route_topology']['no_cross_areas'][0].update(start_m=100, end_m=600)
    m = monitor(raw=raw)
    assert m.step(observation(station_m=90))['reason'] == 'waiting_for_permitted_boundary_crossing'
    assert m.step(observation(time_s=11, station_m=701))['state'] == 'missed_exit'
    raw = track()
    raw['route_topology']['roads']['main']['sections'][0]['crossable_boundary_ids'] = []
    assert monitor(raw=raw).step(observation())['reason'] == 'waiting_for_permitted_boundary_crossing'


@pytest.mark.parametrize('verified,expected', [(False, 'unavailable'), (True, 'completed')])
def test_exit_lane_is_not_branch_completion(verified, expected):
    m = monitor()
    assert m.step(observation(lane_id='main/lane/2', station_m=750))['state'] == 'exit_selected'
    row = m.step(observation(time_s=11, road_id='exit', lane_id='exit/lane/0', station_m=1,
                             road_frame_verified=verified))
    assert row['state'] == expected
    assert row['maneuver_authorized'] is False


@pytest.mark.parametrize('coverage,expected', [
    (TrafficCoverage(), 'merge_wait'),
    (TrafficCoverage('surround_tracks', 9, True, True, True, 'clear'), 'merge_wait'),
    (TrafficCoverage('surround_tracks', 11, True, True, True, 'clear'), 'merge_wait'),
    (TrafficCoverage('surround_tracks', 10, True, False, True, 'clear'), 'merge_wait'),
    (TrafficCoverage('surround_tracks', 10, True, True, False, 'clear'), 'merge_wait'),
    (TrafficCoverage('surround_tracks', 10, True, True, True, 'unknown'), 'merge_wait'),
    (TrafficCoverage('surround_tracks', 10, True, True, True, 'blocked'), 'merge_wait'),
    (TrafficCoverage('surround_tracks', 10, True, True, True, 'clear'), 'merge_ready'),
    (TrafficCoverage('gt_lane_table', 10, True, True, True, 'clear'), 'merge_ready')])
def test_merge_readiness_requires_fresh_front_side_rear_and_declared_gap(coverage, expected):
    m = monitor('merge_1')
    obs = observation(road_id='ramp', lane_id='ramp/lane/0', station_m=260, traffic=coverage)
    row = m.step(obs)
    assert row['state'] == expected
    assert row['maneuver_authorized'] is False
    assert ('gt_lane_table' in row['assistance']) == (coverage.source == 'gt_lane_table')


def test_executor_attribution_clock_and_input_immutability():
    m = monitor('merge_1')
    obs = observation(road_id='ramp', lane_id='ramp/lane/0', station_m=200)
    before = deepcopy(obs)
    assert m.step(obs)['state'] == 'merge_approach'
    assert obs == before
    row = m.step(obs)
    row['assistance'].clear()
    assert m.step(obs)['assistance']
    with pytest.raises(ValueError, match='Conflicting'): m.step(replace(obs, station_m=201))
    with pytest.raises(ValueError, match='reversed'): m.step(replace(obs, time_s=9))
    with pytest.raises(ValueError, match='Unrelated'):
        m.step(replace(obs, time_s=11, execution_connection_id='other', execution_state='committed'))
    for i, (state, expected) in enumerate([('committed', 'merge_committed'), ('abort', 'abort')]):
        assert m.step(replace(obs, time_s=12+i, execution_connection_id='merge_1', execution_state=state))['state'] == expected
    assert m.step(replace(obs, time_s=14, source_available=False))['state'] == 'unavailable'


def adapter_inputs():
    adapter = RouteIntentRecorder(config(), FIXTURE)
    owner = SimpleNamespace(config=config(), _track_odometer_m=0,
        _lane_model=SimpleNamespace(source='camera_lane_map_context', physical_lane_index=0, lane_count=3),
        _map_curvature_preview_horizon_distances=[0, 500], _map_curvature_preview_horizon_signed=[0, 0])
    command = dict(steering=.1, throttle=.2, brake=0, _command_trace_context=dict(feedback=dict(
        effective_source='camera_lane_map_context', local_candidate_eligible=True, controller_ready=True,
        state=dict(time_s=10))))
    raw = dict(speed=10, unityFrameCount=300,
               physicsClockJson=snapshot('vehicle', -1, 300, 9.98, simulation_time_s=10.013))
    for key in ('gtLaneLeaderGapM', 'gtLaneLeaderSpeedMps', 'gtLaneFollowerGapM', 'gtLaneFollowerSpeedMps'):
        raw[key] = [999, 999, 999]
    return adapter, owner, command, raw


def test_live_adapter_ignores_truth_pose_keeps_actual_traffic_epoch_and_never_invents_gap():
    a, owner, cmd, raw = adapter_inputs()
    original = deepcopy((owner, cmd, raw))
    clean = a.observe(owner, cmd, raw)
    assert clean['source_available']
    assert clean['traffic']['age_s'] == pytest.approx(.02)
    assert clean['traffic']['gap'] == 'unknown'
    assert clean['traffic']['decision_supported'] is False
    raw.update(roadFrameLateralOffset=-999, headingDeltaDeg=170, groundTruthEgoLaneIndex=2,
               groundTruthSelectedLaneIndex=2, groundTruthPathCurvature=99)
    assert a.observe(owner, cmd, raw) == clean
    assert owner.__dict__ == original[0].__dict__
    assert cmd == original[1]
    raw.pop('physicsClockJson')
    a.monitor.reset()
    assert a.observe(owner, cmd, raw)['traffic']['source'] == 'unavailable'
    cmd['_command_trace_context']['feedback']['controller_ready'] = False
    assert a.observe(owner, cmd, raw)['state'] == 'unavailable'


@pytest.mark.parametrize('bad', [dict(enabled='yes'), dict(enabled=True, mode='active', connection_id='exit_1'),
                               dict(enabled=True), dict(enabled=False, unknown=True)])
def test_configuration_is_passive_and_explicit(bad):
    with pytest.raises(ValueError): resolved_route_config(dict(behavior=dict(route_intent=bad)))


def test_recording_roundtrip_shared_lint_cli_and_labels(tmp_path):
    from data.formats.data_format import RecordingFrame, ControlCommand
    from data.recorder import DataRecorder
    from tests.test_recorder_lane_change_fields import _vs
    from tools.debug_visualizer.backend.invariant_lint import check_route_intent
    import subprocess, sys
    cfg = config()
    topology = RoadTopology.from_track(track())
    m = monitor()
    values = [m.step(observation(time_s=10+i, station_m=s, lane_id=l)) for i, (s,l) in enumerate(
        [(0, 'main/lane/0'), (500, 'main/lane/1'), (750, 'main/lane/2'), (801, 'main/lane/2')])]
    rec = DataRecorder(str(tmp_path), recording_name='routes')
    rec.write_runtime_config_snapshot(cfg, None, track=dict(route_topology=topology.snapshot()))
    for i, row in enumerate(values):
        cmd = ControlCommand(timestamp=float(i), steering=.1, throttle=.2, brake=0,
                             route_intent_json=json.dumps(row))
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, vehicle_state=_vs(i), control_command=cmd))
    rec.close()
    with h5py.File(rec.output_file, 'r') as f:
        result = analyze_route_intent(f)
        assert result['status'] == 'PASS', result
        assert result['states']['missed_exit'] == 1
        assert result['rows'] == values
        assert json.loads(f['meta/runtime_config_json'][0])['track']['route_topology'] == topology.snapshot()
        assert check_route_intent(f)['severity'] == 'PASS'
        assert 'Missed exit' in route_label(f['control/route_intent_json'][-1])
        assert '(passive)' in route_label(f['control/route_intent_json'][0])
    process = subprocess.run([sys.executable, 'tools/analyze/analyze_route_intent.py', rec.output_file, '--json'],
                             text=True, capture_output=True)
    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout)['status'] == 'PASS'
    with h5py.File(rec.output_file, 'r+') as f:
        false = deepcopy(values[0]); false['command_authority'] = True
        f['control/route_intent_json'][0] = json.dumps(false)
        assert analyze_route_intent(f)['status'] == 'FAIL'
        assert route_label(f['control/route_intent_json'][0]) == 'Route data invalid'


@pytest.mark.parametrize('defect', ['snapshot', 'age', 'completion', 'ready', 'lane', 'assistance'])
def test_reader_rejects_false_evidence(tmp_path, defect):
    cfg = config()
    cfg['track'] = dict(route_topology=RoadTopology.from_track(track()).snapshot())
    row = monitor().step(observation(traffic=TrafficCoverage('gt_lane_table', 10, True, True, True)))
    if defect == 'snapshot': cfg['track']['route_topology']['geometry_sha256'] = 'wrong'
    elif defect == 'age': row['traffic']['age_s'] = .1
    elif defect == 'completion': row['state'] = 'completed'
    elif defect == 'ready': row['state'] = 'merge_ready'
    elif defect == 'lane': row['lane_id'] = 'absent'
    else: row['assistance'] = []
    with h5py.File(tmp_path/'invalid.h5', 'w') as f:
        f.create_dataset('meta/runtime_config_json', data=[json.dumps(cfg)])
        f.create_dataset('control/timestamps', data=[0.])
        f.create_dataset('control/route_intent_json', data=[json.dumps(row)])
        assert analyze_route_intent(f)['status'] == 'FAIL'


def test_legacy_recordings_skip_and_empty_requested_recording_fails(tmp_path):
    with h5py.File(tmp_path/'legacy.h5', 'w') as f:
        assert analyze_route_intent(f)['status'] == 'not_requested'
        assert route_label('') == ''
        f.create_dataset('meta/runtime_config_json', data=[json.dumps(config())])
        assert analyze_route_intent(f)['status'] == 'FAIL'


def test_route_label_reaches_actual_video_export(tmp_path, monkeypatch):
    from tests.test_drive_video import make_drive
    from tools import drive_video
    import shutil
    if not shutil.which('ffmpeg'):
        pytest.skip('FFmpeg not installed')
    path = make_drive(tmp_path/'route.h5')
    row = monitor().step(observation(station_m=701))
    with h5py.File(path, 'r+') as f:
        f.create_dataset('control/route_intent_json', data=[json.dumps(row)] * 41)
    seen = []
    annotate = drive_video._annotate
    def capture(frame, track, seconds, speed, maneuver, font):
        seen.append((speed, maneuver))
        return annotate(frame, track, seconds, speed, maneuver, font)
    monkeypatch.setattr(drive_video, '_annotate', capture)
    drive_video.export_video([drive_video.Clip(path)], tmp_path/'route.mp4', labels=True, fps=10)
    assert seen and all(speed == 12 and 'Missed exit (passive)' in text for speed, text in seen)


@pytest.mark.parametrize('mode', ['stanley_startup', 'stanley_tight', 'lmpc', 'pp_fallback', 'blend_in', 'blend_out', 'nmpc'])
def test_passive_record_hook_runs_after_send_without_changing_any_controller(mode):
    import numpy as np
    from av_stack.orchestrator import AVStack
    from tests.test_camera_feedback_writers import stack_fixture, drive_camera
    baseline, expected = drive_camera(mode)
    owner, raw, meta = stack_fixture(mode)
    owner._route_intent_recorder = RouteIntentRecorder(config(), FIXTURE)
    del owner._pf_record  # Exercise the real post-send hook instead of fixture's capture.
    owner.recorder = SimpleNamespace()
    captured = {}
    def capture(*args, **kwargs):
        assert owner.bridge.set_control_command.call_count == 1
        captured.update(kwargs)
    owner._record_frame = capture
    owner._process_frame(np.zeros((480,640,3), dtype=np.uint8), 10.013, raw, camera_frame_id=21, camera_frame_meta=meta)
    actual = owner.bridge.set_control_command.call_args.kwargs
    for key in ('steering', 'throttle', 'brake'):
        assert actual[key] == pytest.approx(expected[key], abs=1e-10)
    assert actual['trace_context']['feedback'] == expected['trace_context']['feedback']
    assert owner._lane_target_index == baseline._lane_target_index
    row = json.loads(captured['route_intent_json'])
    assert row['command_authority'] is row['maneuver_authorized'] is False
    assert row['lane_feedback_source'] == 'camera_lane_map_context'
