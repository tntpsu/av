"""The SSD's AppleDouble metadata is retained; foreign HDFs still fail."""
from pathlib import Path
import struct

import h5py
import pytest

from behavior.coordination_evidence import file_sha
from tools.response_holdout_qualification import original_recording,recording_payloads


def metadata():
    return (struct.pack('>II16sH',0x00051607,0x00020000,b'Mac OS X',2)
        +struct.pack('>III',9,50,32)+struct.pack('>III',2,82,0)+bytes(32))


@pytest.fixture
def payload(tmp_path):
    path=tmp_path/'recording_generated_at_runtime.h5'
    with h5py.File(path,'w') as f:f.create_dataset('vehicle/speed',data=[0.,1.])
    receipt=dict(recording=dict(path=str(path),sha256=file_sha(path)))
    return path,dict(recording_directory=str(tmp_path)),receipt


def test_valid_mac_metadata_is_not_an_extra_recording_and_all_bytes_stay_original(payload):
    path,entry,receipt=payload;side=path.with_name('._'+path.name);side.write_bytes(metadata())
    original=path.read_bytes();before=side.read_bytes()
    assert recording_payloads(path.parent)==[path]
    assert original_recording(entry,receipt)==path
    assert path.read_bytes()==original and side.read_bytes()==before


@pytest.mark.parametrize('fault',['hidden_actual_hdf','magic','version','short_header','missing_table',
    'outside_entry','overlap','duplicate_id','orphan','symlink'])
def test_foreign_or_unproven_hidden_payloads_still_prevent_whole_recording_credit(payload,fault,tmp_path):
    path,entry,receipt=payload;side=path.with_name('._'+path.name);raw=bytearray(metadata())
    if fault=='hidden_actual_hdf':raw=bytearray(path.read_bytes())
    elif fault=='magic':raw[:4]=bytes(4)
    elif fault=='version':raw[4:8]=struct.pack('>I',1)
    elif fault=='short_header':raw=raw[:25]
    elif fault=='missing_table':raw=raw[:32]
    elif fault=='outside_entry':raw[30:34]=struct.pack('>I',10000)
    elif fault=='overlap':raw[42:50]=struct.pack('>II',50,10)
    elif fault=='duplicate_id':raw[38:42]=struct.pack('>I',9)
    elif fault=='orphan':side=path.parent/'._recording_not_present.h5'
    if fault=='symlink':
        target=tmp_path/'outside-metadata.bin';target.write_bytes(raw);side.symlink_to(target)
    else:side.write_bytes(raw)
    assert path in recording_payloads(path.parent)
    with pytest.raises(ValueError,match='Exactly one original whole recording'):
        original_recording(entry,receipt)


def test_mac_metadata_does_not_hide_a_second_real_recording(payload):
    path,entry,receipt=payload
    for original in (path,path.parent/'recording_second.h5'):
        if original!=path:original.write_bytes(path.read_bytes())
        original.with_name('._'+original.name).write_bytes(metadata())
    assert set(recording_payloads(path.parent))=={path,path.parent/'recording_second.h5'}
    with pytest.raises(ValueError,match='Exactly one original whole recording'):original_recording(entry,receipt)
