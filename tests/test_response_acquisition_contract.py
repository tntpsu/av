"""Synthetic acquisition provenance checks, without any model/driving credit."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from behavior.coordination_evidence import file_sha
from tools.response_holdout_qualification import _acquisition_manifest,verify_acquisition


@pytest.fixture
def acquisition(tmp_path):
    root=tmp_path/'synthetic-ssd';root.mkdir()
    pins={}
    def save(name,value):
        path=root/name;path.write_text(json.dumps(value,allow_nan=True))
        ref=dict(path=str(path),sha256=file_sha(path));pins[str(path)]=ref['sha256'];return ref
    helper=root/'capture.py';helper.write_text('# synthetic helper, never executed\n');pins[str(helper)]=file_sha(helper)
    case=save('case.json',dict(duration_s=350.));player=save('player.json',dict(source='/never-launched/AVSimulation.app'))
    cells=[dict(id='synthetic-0',validation_case=case,collection=dict(private_player=player)),dict(id='synthetic-1')]
    registration=dict(created_at='2026-12-18T00:00:00+00:00',source_sha256=pins,cells=cells)
    p=dict(schema='driver_response_acquisition_contract_v1',partition='independent_holdout',registration_sha256='a'*64,
        created_at='2026-12-18T01:00:00+00:00',capture_root=str(root),capture_helper=dict(path=str(helper),sha256=file_sha(helper)),
        cells=[dict(id=c['id'],recording_path=str(root/(c['id']+'.h5')),receipt_path=str(root/(c['id']+'-receipt.json'))) for c in cells])
    contract=save('acquisition.json',p)
    for c in p['cells']:Path(c['recording_path']).write_bytes(b'Synthetic non-HDF fixture; cannot earn qualification')
    log=save('capture-log.json',dict(synthetic=True))
    command=save('command.json',['synthetic-launcher','--duration','350','--unity-build-path','/never-launched/AVSimulation.app'])
    storage=save('storage.json',dict(volume_uuid='15561FB0-BAE9-3A7D-90C8-3E00B7E70D5E',capture_root=str(root),
        internal_available_bytes=20*1024**3,external_available_bytes=30*1024**3))
    entry=p['cells'][0]
    receipt=dict(schema='driver_response_whole_drive_acquisition_v1',case_id=entry['id'],registration_sha256='a'*64,
        acquisition_contract_sha256=contract['sha256'],prospective_case_sha256=case['sha256'],
        recording=dict(path=entry['recording_path'],sha256=file_sha(entry['recording_path'])),
        process_exit_code=0,stop_reason='duration',started_at='2026-12-18T02:00:00+00:00',
        finished_at='2026-12-18T02:05:50+00:00',requested_duration_s=350.,observed_wall_duration_s=350.,
        launch_command=command,capture_log=log,storage_admission=storage,storage_completion=storage)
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
    if fault=='duplicate_recording':b['recording_path']=a['recording_path']
    elif fault=='duplicate_receipt':b['receipt_path']=a['receipt_path']
    elif fault=='cross_collision':b['recording_path']=a['receipt_path']
    elif fault=='symlink_alias':
        alias=Path(p['capture_root'])/'alias.h5';alias.symlink_to(a['recording_path']);b['recording_path']=str(alias)
    elif fault=='symlink_escape':
        outside=tmp_path/'internal.h5';outside.write_text('wrong volume')
        alias=Path(p['capture_root'])/'alias.h5';alias.symlink_to(outside);b['recording_path']=str(alias)
    elif fault=='helper_drift':Path(p['capture_helper']['path']).write_text('# changed helper\n')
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
    if fault=='raw_changed':Path(p['cells'][0]['recording_path']).write_bytes(b'changed')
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
