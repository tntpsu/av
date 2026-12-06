"""Paint training objectives; ignored pixels never supply gradients or overlap."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

LOSS_MODES = ("weighted_ce", "uniform_ce", "uniform_ce_iou")


class SegmentationLoss(nn.Module):
    def __init__(self, mode: str, class_weights: torch.Tensor, ignore_index: int = 255):
        super().__init__()
        if mode not in LOSS_MODES:
            raise ValueError(f"Unknown segmentation loss: {mode}")
        self.mode = mode
        self.ignore_index = ignore_index
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
        valid = truth != self.ignore_index
        if not torch.any(valid):
            return logits.sum() * 0.0
        weights = self.class_weights if self.mode == "weighted_ce" else None
        ce = F.cross_entropy(logits, truth, weight=weights, ignore_index=self.ignore_index)
        if self.mode != "uniform_ce_iou":
            return ce
        # Foreground is either paint class; this is the metric the active
        # class-agnostic nearest-pair decoder needs. CE retains paint colour.
        foreground = 1.0 - logits.float().softmax(dim=1)[:, 0]
        target = ((truth > 0) & valid).to(foreground.dtype)
        foreground = foreground * valid
        intersection = (foreground * target).sum()
        union = (foreground + target - foreground * target).sum()
        overlap_loss = 1.0 - (intersection + 1e-6) / (union + 1e-6)
        return ce + overlap_loss
