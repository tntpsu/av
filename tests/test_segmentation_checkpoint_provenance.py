"""Recorded provenance describes the exact serialized weights that were loaded."""
import hashlib
import json
from pathlib import Path

import h5py
import torch

from data.recorder import DataRecorder
from perception.models.segmentation_model import SimpleSegNet,load_segmentation_model,segmentation_checkpoint_metadata


def test_loaded_parameters_and_predictions_are_unchanged(tmp_path):
    torch.manual_seed(7)
    original=SimpleSegNet().eval();path=tmp_path/'weights.pt';torch.save(original.state_dict(),path)
    expected=hashlib.sha256(path.read_bytes()).hexdigest()
    loaded=load_segmentation_model(str(path),torch.device('cpu'))
    image=torch.rand(1,3,32,64)
    with torch.no_grad():assert torch.equal(original(image),loaded(image))
    assert segmentation_checkpoint_metadata(loaded)=={'segmentation_checkpoint_loaded':True,
        'segmentation_checkpoint_sha256':expected,'segmentation_checkpoint_resolved_path':str(path.resolve())}
    # A later filesystem change cannot rewrite the model's recorded identity.
    path.write_bytes(b'replaced')
    assert segmentation_checkpoint_metadata(loaded)['segmentation_checkpoint_sha256']==expected


def test_checkpoint_identity_survives_recording_round_trip(tmp_path):
    path=tmp_path/'weights.pt';torch.save(SimpleSegNet().state_dict(),path)
    model=load_segmentation_model(str(path),torch.device('cpu'))
    rec=DataRecorder(str(tmp_path/'recordings'),recording_name='provenance')
    rec.metadata.update(segmentation_checkpoint_metadata(model));rec.close()
    with h5py.File(rec.output_file,'r') as f:
        meta=json.loads(f.attrs['metadata'])
        assert meta['segmentation_checkpoint_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
        assert meta['segmentation_checkpoint_loaded'] is True


def test_no_loaded_model_has_no_invented_fingerprint():
    assert segmentation_checkpoint_metadata(None)=={'segmentation_checkpoint_loaded':False}
