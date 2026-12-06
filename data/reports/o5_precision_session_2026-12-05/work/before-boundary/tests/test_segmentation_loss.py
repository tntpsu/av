"""Precision losses penalize extra paint and preserve ignore semantics."""
import pytest
import torch
from training.utils.segmentation_loss import LOSS_MODES, SegmentationLoss


@pytest.mark.parametrize("mode", LOSS_MODES)
def test_ignored_pixels_have_zero_gradient(mode):
    logits = torch.zeros((1, 3, 1, 3), requires_grad=True)
    truth = torch.tensor([[[0, 2, 255]]])
    loss = SegmentationLoss(mode, torch.tensor([.09, 1.76, 1.15]))(logits, truth)
    loss.backward()
    assert torch.isfinite(loss) and torch.all(logits.grad[:, :, :, 2] == 0)
    assert logits.grad[0, 2, 0, 0] > 0  # Reduce paint on a background pixel.
    assert logits.grad[0, 2, 0, 1] < 0  # Retain the true white marking.


@pytest.mark.parametrize("mode", LOSS_MODES)
def test_all_ignored_is_finite_zero_and_differentiable(mode):
    logits = torch.randn((1, 3, 4, 4), requires_grad=True)
    loss = SegmentationLoss(mode, torch.ones(3))(logits, torch.full((1, 4, 4), 255))
    loss.backward()
    assert loss.item() == 0 and torch.all(logits.grad == 0)


def test_uniform_ce_restores_background_penalty_relative_to_paint():
    truth = torch.tensor([[[0, 2]]])
    gradients = {}
    for mode in ["weighted_ce", "uniform_ce"]:
        logits = torch.zeros((1, 3, 1, 2), requires_grad=True)
        SegmentationLoss(mode, torch.tensor([.09, 1.76, 1.15]))(logits, truth).backward()
        gradients[mode] = abs(logits.grad[0, 2, 0, 0].item())
    assert gradients['uniform_ce'] > gradients['weighted_ce'] * 5


def test_overlap_objective_penalizes_a_thick_line():
    truth = torch.tensor([[[0, 0, 2, 0, 0]]])
    exact = torch.full((1, 3, 1, 5), -20.)
    exact[:, 0] = 20.; exact[0, 0, 0, 2] = -20.; exact[0, 2, 0, 2] = 20.
    thick = exact.clone(); thick[0, 0, 0, 1:4] = -20.; thick[0, 2, 0, 1:4] = 20.
    criterion = SegmentationLoss('uniform_ce_iou', torch.ones(3))
    assert criterion(exact, truth) < 1e-4
    assert criterion(thick, truth) > .5
