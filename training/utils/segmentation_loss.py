"""Paint training objectives; ignored pixels never supply gradients or overlap."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

LOSS_MODES = ("weighted_ce", "uniform_ce", "uniform_ce_iou", "uniform_ce_iou_boundary")


class SegmentationLoss(nn.Module):
    def __init__(self, mode: str, class_weights: torch.Tensor, ignore_index: int = 255):
        super().__init__()
        if mode not in LOSS_MODES:
            raise ValueError(f"Unknown segmentation loss: {mode}")
        self.mode = mode
        self.ignore_index = ignore_index
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits: torch.Tensor, truth: torch.Tensor,
                boundary_ids: torch.Tensor | None = None) -> torch.Tensor:
        if self.mode == "uniform_ce_iou_boundary":
            if boundary_ids is None or boundary_ids.shape != truth.shape:
                raise ValueError("Boundary recall needs aligned geometric boundary IDs")
        valid = truth != self.ignore_index
        if not torch.any(valid):
            return logits.sum() * 0.0
        weights = self.class_weights if self.mode == "weighted_ce" else None
        ce = F.cross_entropy(logits, truth, weight=weights, ignore_index=self.ignore_index)
        if self.mode not in ("uniform_ce_iou", "uniform_ce_iou_boundary"):
            return ce
        # Foreground is either paint class; this is the metric the active
        # class-agnostic nearest-pair decoder needs. CE retains paint colour.
        foreground = 1.0 - logits.float().softmax(dim=1)[:, 0]
        target = ((truth > 0) & valid).to(foreground.dtype)
        foreground = foreground * valid
        intersection = (foreground * target).sum()
        union = (foreground + target - foreground * target).sum()
        overlap_loss = 1.0 - (intersection + 1e-6) / (union + 1e-6)
        loss = ce + overlap_loss
        if self.mode == "uniform_ce_iou_boundary":
            # Equal attention to each visible boundary, including thin distant
            # ones. IDs are supervision only; the network still receives RGB.
            recalls, eligible = [], []
            for identity in range(1, 6):  # At most four lanes / five boundaries.
                pixels = (boundary_ids == identity) & (target > 0)
                counts = pixels.sum(dim=(-2, -1))
                recalls.append((foreground * pixels).sum(dim=(-2, -1)) / counts.clamp_min(1))
                eligible.append(counts >= 3)
            recalls = torch.stack(recalls)
            eligible = torch.stack(eligible)
            if torch.any(eligible):
                loss = loss + .1 * (1.0 - recalls[eligible]).mean()
        return loss
