"""Synthetic acquisition provenance checks, without any model/driving credit."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from behavior.coordination_evidence import file_sha,model_config,model_identity
from av_stack.config import load_config
from tools.response_native_capture import launch_command,launch_environment
from tools.response_holdout_qualification import _acquisition_manifest,verify_acquisition


@pytest.fixture
def acquisition(tmp_path):
    root=tmp_path/'synthetic-ssd';root.mkdir()
    pins={}
    def save(name,value):
        path=root/name;path.write_text(json.dumps(value,allow_nan=True))
        ref=dict(path=str(path),sha256=file_sha(path));pins[str(path)]=ref['sha256'];return ref
    import tools.response_native_capture as capture
    helper=Path(capture.__file__).resolve();pins[str(helper)]=file_sha(helper)
    def text_ref(name,value):
        path=root/name;path.write_text(value);pins[str(path)]=file_sha(path)
        return dict(path=str(path),sha256=file_sha(path))
    world=text_ref('world.yml','name: synthetic-non-driving-world\n')
    geometry=save('geometry.json',dict(synthetic=True));surface=save('surface.json',dict(synthetic=True))
    native=save('native.json',dict(schema_version='connected_road_driving_v1',track=world['path'],track_sha256=world['sha256'],
        geometry=geometry['path'],geometry_sha256=geometry['sha256'],surface=surface['path'],surface_sha256=surface['sha256']))
    overlay=save('overlay.json',dict(behavior=dict(route_intent=dict(requested=False,track_path=world['path'],
        track_sha256=world['sha256'],surface_sha256=surface['sha256'],response_prediction=dict(mode='off')))))
    checkpoint=text_ref('checkpoint.bin','Synthetic bytes, never loaded or executed')
    execution=save('execution.json',dict(schema='response_native_capture_execution_v1',overlay=overlay,
        native_manifest=native,segmentation_checkpoint=checkpoint,reservation_bytes=2*1024**3))
    cfg=load_config(overlay['path'])
    case=save('case.json',dict(duration_s=350.));player=save('player.json',dict(source='/never-launched/AVSimulation.app'))
    cells=[dict(id='synthetic-0',regime='awake',world=world,permissions={},model_configuration=model_config(cfg),
        producer_model_identity=model_identity(cfg),validation_case=case,collection=dict(private_player=player,execution=execution)),dict(id='synthetic-1')]
    registration=dict(partition='independent_holdout',created_at='2026-12-18T00:00:00+00:00',source_sha256=pins,cells=cells)
    p=dict(schema='driver_response_acquisition_contract_v1',partition='independent_holdout',registration_sha256='a'*64,
        created_at='2026-12-18T01:00:00+00:00',capture_root=str(root),capture_helper=dict(path=str(helper),sha256=file_sha(helper)),
        cells=[dict(id=c['id'],recording_directory=str(root/c['id']/'recordings'),receipt_path=str(root/c['id']/'receipt.json')) for c in cells])
    contract=save('acquisition.json',p)
    for c in p['cells']:
        folder=Path(c['recording_directory']);folder.mkdir(parents=True)
        (folder/'recording_generated_at_runtime.h5').write_bytes(b'Synthetic non-HDF fixture; cannot earn qualification')
    log=save('capture-log.json',dict(synthetic=True))
    actual_command=launch_command(registration,cells[0],p['cells'][0],json.loads(Path(execution['path']).read_text()),350.)
    command=save('command.json',actual_command)
    environment=save('environment.json',launch_environment(cells[0],json.loads(Path(execution['path']).read_text()),350.,actual_command)[1])
    display=text_ref('display.txt','')
    power_before=text_ref('power-before.txt','Synthetic inactive display connection\n')
    power_after=text_ref('power-after.txt','Synthetic inactive display connection\n')
    storage=save('storage.json',dict(volume_uuid='15561FB0-BAE9-3A7D-90C8-3E00B7E70D5E',capture_root=str(root),
        internal_available_bytes=20*1024**3,external_available_bytes=30*1024**3))
    entry=p['cells'][0];original=Path(entry['recording_directory'])/'recording_generated_at_runtime.h5'
    receipt=dict(schema='driver_response_whole_drive_acquisition_v1',partition='independent_holdout',case_id=entry['id'],registration_sha256='a'*64,
        acquisition_contract_sha256=contract['sha256'],prospective_case_sha256=case['sha256'],
        recording=dict(path=str(original),sha256=file_sha(original)),
        process_exit_code=0,stop_reason='duration',started_at='2026-12-18T02:00:00+00:00',
        finished_at='2026-12-18T02:05:50+00:00',requested_duration_s=350.,observed_wall_duration_s=350.,
        launch_command=command,capture_environment=environment,capture_log=log,storage_admission=storage,storage_completion=storage,
        display_events=display,power_before=power_before,power_after=power_after,acquisition_valid=True,failures=[],
        physical_display_wakes=[],external_display_interactions=[])
    Path(entry['receipt_path']).write_text(json.dumps(receipt))
    return registration,p,contract,receipt,save


def load_manifest(fixture):
    r,p,ref,_,_=fixture
    Path(ref['path']).write_text(json.dumps(p));ref['sha256']=file_sha(ref['path'])
    return _acquisition_manifest(ref['path'],ref['sha256'],r,'a'*64)


def check_receipt(fixture):
    r,p,ref,receipt,_=fixture;entry=p['cells'][0]
    Path(entry['receipt_path']).write_text(json.dumps(receipt,allow_nan=True))
    return verify_acquisition(r['cells'][0],entry,p,r,'a'*64,ref['sha256'])


def test_original_acquisition_contract_and_receipt_bind_exact_process_storage_and_bytes(acquisition):
    assert load_manifest(acquisition)==acquisition[1]
    assert check_receipt(acquisition)==acquisition[3]


@pytest.mark.parametrize('fault',['duplicate_recording','duplicate_receipt','cross_collision','symlink_alias','symlink_escape','helper_drift','missing_case'])
def test_manifest_rejects_reused_outputs_storage_escape_or_unbound_helper(acquisition,tmp_path,fault):
    _,p,_,_,_=acquisition;a,b=p['cells']
    if fault=='duplicate_recording':b['recording_directory']=a['recording_directory']
    elif fault=='duplicate_receipt':b['receipt_path']=a['receipt_path']
    elif fault=='cross_collision':b['recording_directory']=a['receipt_path']
    elif fault=='symlink_alias':
        alias=Path(p['capture_root'])/'alias.h5';alias.symlink_to(a['recording_directory'],target_is_directory=True);b['recording_directory']=str(alias)
    elif fault=='symlink_escape':
        outside=tmp_path/'internal';outside.mkdir()
        alias=Path(p['capture_root'])/'alias.h5';alias.symlink_to(outside,target_is_directory=True);b['recording_directory']=str(alias)
    elif fault=='helper_drift':p['capture_helper']['sha256']='b'*64
    else:p['cells'].pop()
    with pytest.raises(ValueError):load_manifest(acquisition)


@pytest.mark.parametrize('value',[349.99,float('nan'),float('inf'),True,'350'])
def test_observed_duration_must_be_complete_and_finite(acquisition,value):
    acquisition[3]['observed_wall_duration_s']=value
    with pytest.raises(ValueError,match='complete finite acquisition duration'):check_receipt(acquisition)


@pytest.mark.parametrize('fault',['raw_changed','wrong_case','wrong_registration','wrong_contract','wrong_prospective_case',
    'process_failed','not_duration_stop','started_before_freeze','different_player','changed_log','wrong_volume','internal_floor','external_floor','nonfinite_floor'])
def test_receipt_rejects_foreign_incomplete_or_storage_invalid_acquisition(acquisition,fault):
    _,p,_,r,save=acquisition
    if fault=='raw_changed':Path(r['recording']['path']).write_bytes(b'changed')
    elif fault=='wrong_case':r['case_id']='other'
    elif fault=='wrong_registration':r['registration_sha256']='b'*64
    elif fault=='wrong_contract':r['acquisition_contract_sha256']='b'*64
    elif fault=='wrong_prospective_case':r['prospective_case_sha256']='b'*64
    elif fault=='process_failed':r['process_exit_code']=1
    elif fault=='not_duration_stop':r['stop_reason']='disk_floor'
    elif fault=='started_before_freeze':r['started_at']='2026-12-18T00:59:00+00:00'
    elif fault=='different_player':r['launch_command']=save('foreign-command.json',['launcher','--duration','350','--unity-build-path','/other/player.app'])
    elif fault=='changed_log':Path(r['capture_log']['path']).write_text('changed process log')
    else:
        storage=json.loads(Path(r['storage_admission']['path']).read_text())
        if fault=='wrong_volume':storage['volume_uuid']='other'
        elif fault=='internal_floor':storage['internal_available_bytes']=14*1024**3
        elif fault=='external_floor':storage['external_available_bytes']=14*1024**3
        else:storage['internal_available_bytes']=float('nan')
        r['storage_admission']=save('invalid-storage.json',storage)
    with pytest.raises(ValueError):check_receipt(acquisition)


def test_prospective_plan_does_not_guess_or_rename_runtime_recording_basename(acquisition):
    from tools.response_holdout_qualification import original_recording
    _,p,_,receipt,_=acquisition;entry=p['cells'][0]
    original=Path(receipt['recording']['path']);raw=original.read_bytes()
    assert 'recording_path' not in entry and original_recording(entry,receipt)==original
    assert original.name=='recording_generated_at_runtime.h5' and original.read_bytes()==raw


@pytest.mark.parametrize('fault',['extra_hdf','renamed_file','outside_folder','symlink_payload','overlapping_folders'])
def test_only_the_original_whole_payload_in_its_unique_planned_folder_can_be_bound(acquisition,tmp_path,fault):
    _,p,_,r,_=acquisition;path=Path(r['recording']['path'])
    if fault=='extra_hdf':(path.parent/'second.h5').write_bytes(b'extra')
    elif fault=='renamed_file':
        moved=path.parent/'renamed.h5';path.rename(moved);r['recording']['path']=str(moved)
    elif fault=='outside_folder':
        outside=tmp_path/'recording_foreign.h5';outside.write_bytes(path.read_bytes());r['recording']['path']=str(outside)
    elif fault=='symlink_payload':
        outside=tmp_path/'recording_foreign.h5';path.rename(outside);path.symlink_to(outside)
    else:
        p['cells'][1]['recording_directory']=str(path.parent/'nested')
        with pytest.raises(ValueError):load_manifest(acquisition)
        return
    with pytest.raises(ValueError):check_receipt(acquisition)


@pytest.mark.parametrize('fault',['invalid_mark','declared_failure','wrong_partition','duration_env','foreign_permission_env',
    'actual_wake','remote_connection','actual_interaction','hidden_traceback'])
def test_collector_replays_original_capture_evidence_instead_of_trusting_pass_label(acquisition,fault):
    _,p,_,receipt,save=acquisition
    if fault=='invalid_mark':receipt['acquisition_valid']=False
    elif fault=='declared_failure':receipt['failures']=['interrupted']
    elif fault=='wrong_partition':receipt['partition']='development'
    elif fault in ('duration_env','foreign_permission_env'):
        env=json.loads(Path(receipt['capture_environment']['path']).read_text())
        if fault=='duration_env':env['AV_DURATION_TARGET_S']='0'
        else:env['AV_RESPONSE_QUALIFICATION']='/foreign/permission.json'
        receipt['capture_environment']=save('changed-env.json',env)
    else:
        if fault=='actual_wake':
            acquisition[0]['cells'][0]['regime']='asleep'
            # Keep the true frozen launch/environment synchronized; only the
            # original wake evidence invalidates this acquisition.
            cell=acquisition[0]['cells'][0]
            execution=json.loads(Path(cell['collection']['execution']['path']).read_text())
            command=launch_command(acquisition[0],cell,p['cells'][0],execution,350.)
            receipt['launch_command']=save('asleep-command.json',command)
            receipt['capture_environment']=save('asleep-env.json',launch_environment(cell,execution,350.,command)[1])
            key='display_events';text='2026-12-17 21:02:00 Display is turned on\n'
        elif fault=='remote_connection':
            acquisition[0]['cells'][0]['regime']='asleep'
            cell=acquisition[0]['cells'][0];execution=json.loads(Path(cell['collection']['execution']['path']).read_text())
            command=launch_command(acquisition[0],cell,p['cells'][0],execution,350.)
            receipt['launch_command']=save('asleep-command.json',command)
            receipt['capture_environment']=save('asleep-env.json',launch_environment(cell,execution,350.,command)[1])
            key='power_before';text='pid7: PreventUserIdleDisplaySleep Jump Desktop Connect Remote Connection\n'
        elif fault=='actual_interaction':key='display_events';text='2026-12-17 21:02:00 Created Codex Computer Use interaction\n'
        else:key='capture_log';text='Traceback (most recent call last)\n'
        target=Path(receipt[key]['path']);target.write_text(text)
        receipt[key]=dict(path=str(target),sha256=file_sha(target))
    with pytest.raises(ValueError):check_receipt(acquisition)
