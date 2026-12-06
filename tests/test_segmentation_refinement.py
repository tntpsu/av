"""Image-detail candidates preserve the base and declare their checkpoint format."""
import hashlib
import pytest
import torch
from perception.models.segmentation_model import (
    REFINED_FORMAT, SimpleSegNet, RgbRefinedSegNet, load_segmentation_model,
    refinement_candidate, segmentation_checkpoint_metadata, segmentation_checkpoint_payload,
)
from training.utils.segmentation_loss import SegmentationLoss


@pytest.mark.parametrize('freeze_base',[True,False])
def test_zero_refinement_exactly_preserves_base_predictions(freeze_base):
    torch.manual_seed(7)
    base = SimpleSegNet().eval()
    model = refinement_candidate(base,freeze_base=freeze_base).eval()
    image = torch.rand(2, 3, 32, 64)
    with torch.no_grad():
        assert torch.equal(base(image), model(image))
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == (467 if freeze_base else sum(p.numel() for p in model.parameters()))
    assert all(p.requires_grad==(not freeze_base) for p in model.encoder.parameters())
    assert all(p.requires_grad==(not freeze_base) for p in model.decoder.parameters())


def test_joint_training_updates_base_and_full_resolution_detail():
    torch.manual_seed(8)
    model=refinement_candidate(SimpleSegNet(),freeze_base=False)
    before={k:v.clone() for k,v in model.state_dict().items()}
    image=torch.rand(2,3,32,64);truth=torch.zeros(2,32,64,dtype=torch.long);truth[:,12:24,20:24]=2
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    for _ in range(2):
        optimizer.zero_grad();SegmentationLoss('uniform_ce_iou',torch.ones(3))(model(image),truth).backward();optimizer.step()
    assert not torch.equal(before['encoder.0.weight'],model.encoder[0].weight)
    assert not torch.equal(before['refiner.0.weight'],model.refiner[0].weight)
    assert not torch.equal(before['refiner.2.weight'],model.refiner[2].weight)


def test_optimizer_changes_only_refiner_and_checkpoint_round_trips(tmp_path):
    torch.manual_seed(8)
    model = refinement_candidate(SimpleSegNet())
    before = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith('refiner.')}
    image = torch.rand(2, 3, 32, 64)
    truth = torch.zeros(2, 32, 64, dtype=torch.long)
    truth[:, 12:24, 20:24] = 2
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.01)
    loss = SegmentationLoss('uniform_ce_iou', torch.ones(3))(model(image), truth)
    loss.backward(); optimizer.step()
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    assert torch.count_nonzero(model.refiner[-1].weight) > 0
    model.eval(); path = tmp_path/'refined.pt'
    torch.save(segmentation_checkpoint_payload(model), path)
    loaded = load_segmentation_model(str(path), torch.device('cpu'))
    with torch.no_grad():
        assert torch.equal(model(image), loaded(image))
    assert isinstance(loaded, RgbRefinedSegNet)
    meta = segmentation_checkpoint_metadata(loaded)
    assert meta['segmentation_checkpoint_architecture'] == REFINED_FORMAT
    assert meta['segmentation_checkpoint_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_legacy_payload_remains_a_plain_state_dictionary(tmp_path):
    model = SimpleSegNet().eval(); payload = segmentation_checkpoint_payload(model)
    assert 'format_version' not in payload and set(payload) == set(model.state_dict())
    path = tmp_path/'legacy.pt'; torch.save(payload, path)
    loaded = load_segmentation_model(str(path), torch.device('cpu'))
    assert type(loaded) is SimpleSegNet
    assert 'segmentation_checkpoint_architecture' not in segmentation_checkpoint_metadata(loaded)


@pytest.mark.parametrize('version', ['future_format', None])
def test_unknown_checkpoint_formats_fail_closed(tmp_path, version):
    path = tmp_path/'unknown.pt'
    torch.save({'format_version': version, 'state_dict': {}}, path)
    with pytest.raises(ValueError, match='Unsupported'):
        load_segmentation_model(str(path), torch.device('cpu'))


def test_incomplete_refined_state_fails_closed(tmp_path):
    path = tmp_path/'incomplete.pt'
    torch.save({'format_version': REFINED_FORMAT, 'state_dict': {}}, path)
    with pytest.raises(RuntimeError, match='Missing key'):
        load_segmentation_model(str(path), torch.device('cpu'))
