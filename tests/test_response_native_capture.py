"""Capture scheduling, source and process contracts; no simulator is launched."""
from datetime import datetime,timedelta
import json
from pathlib import Path
import signal
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from tools import response_native_capture as capture
from tests.test_response_acquisition_contract import acquisition


@pytest.mark.parametrize('stamp,seconds,allowed',[
    ('2026-12-19T00:59:00-05:00',1800.,True),
    ('2026-12-19T01:29:00-05:00',60.,False),
    ('2026-12-19T01:30:00-05:00',350.,False),
    ('2026-12-19T05:29:59-05:00',350.,False),
    ('2026-12-19T05:30:00-05:00',950.,True),
    ('2026-12-19T06:29:00+00:00',60.,False),
    ('2026-12-19T10:30:00+00:00',950.,True),
])
def test_complete_capture_never_overlaps_protected_local_jobs(stamp,seconds,allowed):
    assert capture.fits_window(datetime.fromisoformat(stamp),seconds) is allowed


@pytest.mark.parametrize('seconds',[0.,-1.,float('nan'),float('inf'),True])
def test_window_requires_finite_positive_complete_reservation(seconds):
    with pytest.raises(ValueError):capture.fits_window(datetime.fromisoformat('2026-12-19T06:00:00-05:00'),seconds)


def test_window_rejects_clock_without_timezone():
    with pytest.raises(ValueError):capture.fits_window(datetime(2026,12,19,6),350.)


def test_actual_execution_reader_binds_world_model_assets_and_checkpoint(acquisition):
    registration,_,_,_,_=acquisition;cell=registration['cells'][0]
    value=capture.execution_contract(registration,cell)
    assert value['schema']=='response_native_capture_execution_v1'
    assert value['reservation_bytes']==2*1024**3


@pytest.mark.parametrize('fault',['overlay_bytes','native_bytes','checkpoint_bytes','world_identity','producer_identity',
    'extra_permission','output_budget','unfrozen_asset'])
def test_execution_refuses_changed_actual_launch_or_unfrozen_asset(acquisition,fault):
    registration,_,_,_,save=acquisition;cell=registration['cells'][0]
    execution=json.loads(Path(cell['collection']['execution']['path']).read_text())
    if fault.endswith('_bytes'):
        key={'overlay_bytes':'overlay','native_bytes':'native_manifest','checkpoint_bytes':'segmentation_checkpoint'}[fault]
        Path(execution[key]['path']).write_text('changed source bytes')
    elif fault=='world_identity':cell['world']['sha256']='b'*64
    elif fault=='producer_identity':cell['producer_model_identity']['config_sha256']='b'*64
    elif fault=='extra_permission':cell['permissions']['activation']=dict(path='/foreign',sha256='b'*64)
    elif fault=='unfrozen_asset':
        native=json.loads(Path(execution['native_manifest']['path']).read_text())
        del registration['source_sha256'][native['geometry']]
    else:
        execution['reservation_bytes']=0;cell['collection']['execution']=save('invalid-execution.json',execution)
    with pytest.raises(ValueError):capture.execution_contract(registration,cell)


def test_explicit_environment_preserves_real_duration_and_clears_inherited_authority(acquisition,monkeypatch):
    registration,plan,_,_,_=acquisition;cell=registration['cells'][0]
    execution=capture.execution_contract(registration,cell)
    command=capture.launch_command(registration,cell,plan['cells'][0],execution,350.)
    monkeypatch.setenv('AV_RESPONSE_QUALIFICATION','/old/qualification.json')
    monkeypatch.setenv('AV_RESPONSE_DEPARTURE_EXPERIMENT','/old/departure.json')
    monkeypatch.setenv('AV_DURATION_TARGET_S','0')
    env,public=capture.launch_environment(cell,execution,350.,command)
    assert env['AV_DURATION_TARGET_S']=='350.0' and public['AV_DURATION_TARGET_S']=='350.0'
    assert 'AV_RESPONSE_QUALIFICATION' not in env and 'AV_RESPONSE_DEPARTURE_EXPERIMENT' not in env
    assert env['AV_CONNECTED_ROAD_MANIFEST']==execution['native_manifest']['path']
    assert json.loads(env['AV_RUN_COMMAND'])==command


@pytest.mark.parametrize('regime,expected',[('awake',['caffeinate','-d','-u','-i']),('asleep',['caffeinate','-i'])])
def test_real_command_binds_original_private_app_duration_world_camera_and_output_folder(acquisition,regime,expected):
    registration,plan,_,_,_=acquisition;cell=registration['cells'][0];cell['regime']=regime
    execution=capture.execution_contract(registration,cell);entry=plan['cells'][0]
    command=capture.launch_command(registration,cell,entry,execution,350.)
    assert command[:len(expected)]==expected
    assert command[command.index('--render-clock')+1]==('display' if regime=='awake' else 'software')
    for flag,value in [('--unity-build-path','/never-launched/AVSimulation.app'),('--duration','350.0'),
            ('--duration-clock','recorded_physics'),
            ('--camera-stride','1'),('--recording_dir',entry['recording_directory']),('--track-yaml',cell['world']['path'])]:
        assert command[command.index(flag)+1]==value


@pytest.mark.parametrize('text,expected',[
    ('Jump Desktop Connect is installed but idle',False),
    ('pid7: PreventUserIdleDisplaySleep Jump Desktop Connect Remote Connection',True),
    ('pid7: PreventUserIdleSystemSleep Jump Desktop Connect virtual display active',True),
    ('pid8: PreventUserIdleDisplaySleep Codex Computer Use interaction',True),
])
def test_remote_connection_detection_distinguishes_installed_app_from_active_assertion(text,expected):
    assert capture.active_remote(text) is expected


def test_display_audit_uses_actual_local_timestamps_in_exact_acquisition_interval():
    start=datetime.fromisoformat('2026-12-18T02:00:00+00:00');finish=start+timedelta(seconds=350)
    lines=['2026-12-17 20:59:59 Display is turned on',
        '2026-12-17 21:01:00 Display is turned on',
        '2026-12-17 21:02:00 Created Jump Desktop Connect Remote Connection',
        '2026-12-17 21:06:00 Display is turned on']
    wakes,interactions=capture.display_events('\n'.join(lines),start,finish)
    assert wakes==[lines[1]] and interactions==[lines[2]]


@pytest.mark.parametrize('internal,external,budget,allowed',[
    (15,17,2,True),(14,100,2,False),(100,16,2,False),(15,15,0,True),
])
def test_existing_two_volume_floors_include_all_remaining_reserved_output(internal,external,budget,allowed):
    snapshot=dict(internal_available_bytes=internal*1024**3,external_available_bytes=external*1024**3)
    if allowed:capture.require_space(snapshot,budget*1024**3)
    else:
        with pytest.raises(OSError):capture.require_space(snapshot,budget*1024**3)


def test_unmounted_ssd_cannot_create_an_internal_capture_fallback(tmp_path,monkeypatch):
    mount=tmp_path/'absent-ssd';monkeypatch.setattr(capture,'MOUNT',mount)
    with pytest.raises(OSError,match='internal capture fallback is forbidden'):
        capture.storage_snapshot(mount/'AV/captures/new')
    assert not mount.exists()


def test_stop_targets_only_the_owned_new_process_group(monkeypatch):
    sent=[];state=dict(alive=True)
    def killpg(pid,sig):
        assert pid==12345
        sent.append((pid,sig))
        if sig==0 and not state['alive']:raise ProcessLookupError
    def wait(timeout):state['alive']=False;return 0
    monkeypatch.setattr(capture.os,'killpg',killpg)
    capture.stop_owned(SimpleNamespace(pid=12345,wait=wait))
    assert sent==[(12345,signal.SIGTERM),(12345,0)]


def test_coarse_power_log_cannot_hide_a_wake_in_first_partial_second():
    start=datetime.fromisoformat('2026-12-18T02:00:00.500000+00:00');finish=start+timedelta(seconds=350)
    line='2026-12-17 21:00:00 Display is turned on'
    assert capture.display_events(line,start,finish)==([line],[])


def test_no_request_declaration_is_explicit_exclusive_and_never_inherited(acquisition,monkeypatch):
    registration,plan,_,_,_=acquisition;cell=registration['cells'][0]
    execution=capture.execution_contract(registration,cell)
    command=capture.launch_command(registration,cell,plan['cells'][0],execution,350.)
    monkeypatch.setenv('AV_RESPONSE_NO_REQUEST_CONTROL','1')
    env,public=capture.launch_environment(cell,execution,350.,command)
    assert 'AV_RESPONSE_NO_REQUEST_CONTROL' not in env
    assert 'AV_RESPONSE_NO_REQUEST_CONTROL' not in public
    cell['design_kind']='off_no_request'
    cell['permissions']={'departure':dict(path='/forbidden',sha256='a'*64)}
    with pytest.raises(ValueError,match='cannot carry'):capture.launch_environment(cell,execution,350.,command)
    cell['permissions']={}
    env,public=capture.launch_environment(cell,execution,350.,command)
    assert env['AV_RESPONSE_NO_REQUEST_CONTROL']==public['AV_RESPONSE_NO_REQUEST_CONTROL']=='1'
    assert 'AV_RESPONSE_DEPARTURE_EXPERIMENT' not in env
    assert 'AV_RESPONSE_QUALIFICATION' not in env


@pytest.mark.parametrize('policy',[None,'recorded_vehicle_get_receipts_v1','recorded_vehicle_get_receipts_v2','recorded_vehicle_get_and_post_history_v3','unknown'])
def test_native_observation_capture_flag_comes_only_from_the_pinned_case(acquisition,policy):
    registration,plan,_,_,save=acquisition;cell=registration['cells'][0]
    case=json.loads(Path(cell['validation_case']['path']).read_bytes())
    if policy is not None:case['native_observation_policy']=policy
    cell['validation_case']=save('native-observation-case.json',case)
    execution=capture.execution_contract(registration,cell)
    if policy in ('unknown','recorded_vehicle_get_receipts_v1','recorded_vehicle_get_receipts_v2'):
        with pytest.raises(ValueError,match='Unknown prospectively bound'):
            capture.launch_command(registration,cell,plan['cells'][0],execution,350.)
    else:
        command=capture.launch_command(registration,cell,plan['cells'][0],execution,350.)
        assert ('--record-native-observations' in command) is (policy is not None)
    Path(cell['validation_case']['path']).write_text('{}')
    with pytest.raises(ValueError):
        capture.launch_command(registration,cell,plan['cells'][0],execution,350.)


@pytest.mark.parametrize('partition', ['independent_holdout', 'development'])
def test_pinned_single_owner_writer_is_independent_of_inherited_flags(acquisition, monkeypatch, partition):
    from data.native_observations import POLICY, ISOLATED_WRITER
    registration, plan, _, _, save = acquisition
    registration['partition'] = partition
    cell, entry = registration['cells'][0], plan['cells'][0]
    case = json.loads(Path(cell['validation_case']['path']).read_bytes())
    case.update(native_observation_policy=POLICY, native_recording_writer=ISOLATED_WRITER)
    cell['validation_case'] = save('single-owner.json', case)
    execution = capture.execution_contract(registration, cell)
    cmd = capture.launch_command(registration, cell, entry, execution, 350.)
    monkeypatch.setenv('AV_ISOLATED_HDF5_WRITER', '0')
    for env in capture.capture_environment(registration, entry, cell, execution, 350., cmd):
        assert env['AV_ISOLATED_HDF5_WRITER'] == '1'
        assert 'AV_DEVELOPMENT_PLAYER_LOG' not in env
    with pytest.raises(ValueError, match='requires native observations'):
        capture.capture_environment(registration, entry, cell, execution, 350., [])
    for i, invalid in enumerate([dict(native_observation_policy=None), dict(native_recording_writer='unknown')]):
        cell['validation_case'] = save(f'invalid-{i}.json', dict(case, **invalid))
        with pytest.raises(ValueError, match='Unknown writer'):
            capture.capture_environment(registration, entry, cell, execution, 350., cmd)
    Path(cell['validation_case']['path']).write_text('{}')
    with pytest.raises(ValueError, match='changed'):
        capture.capture_environment(registration, entry, cell, execution, 350., cmd)


@pytest.mark.parametrize('partition,purpose,buffered,isolated', [
    ('independent_holdout', 'isolated_recorder_development', False, False),
    ('development', 'unrelated', False, False),
    ('development', 'buffered_player_log_development', True, False),
    ('development', 'isolated_recorder_development', True, True),
])
def test_capture_environment_only_allows_registered_development_paths(
        acquisition, monkeypatch, partition, purpose, buffered, isolated):
    registration, plan, *_ = acquisition
    cell, entry = registration['cells'][0], plan['cells'][0]
    execution = capture.execution_contract(registration, cell)
    command = capture.launch_command(registration, cell, entry, execution, 350.)
    monkeypatch.setenv('AV_DEVELOPMENT_PLAYER_LOG', '/unregistered/player.log')
    monkeypatch.setenv('AV_ISOLATED_HDF5_WRITER', '1')
    registration = dict(registration, partition=partition, purpose=purpose)
    env, public = capture.capture_environment(registration, entry, cell, execution, 350., command)
    for values in (env, public):
        expected = str(Path(entry['receipt_path']).with_name('player.log')) if buffered else None
        assert values.get('AV_DEVELOPMENT_PLAYER_LOG') == expected
        assert values.get('AV_ISOLATED_HDF5_WRITER') == ('1' if isolated else None)
