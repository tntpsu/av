"""
Lightweight segmentation model for lane masks.
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import io
from typing import Optional

import torch
import torch.nn as nn


class SimpleSegNet(nn.Module):
    """Small encoder-decoder segmentation model (3 classes)."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(16, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = self.decoder(x)
        return x


def load_segmentation_model(
    checkpoint_path: str,
    device: torch.device,
    num_classes: int = 3,
) -> SimpleSegNet:
    """Load a segmentation model checkpoint."""
    checkpoint = Path(checkpoint_path)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Segmentation checkpoint not found: {checkpoint}")
    model = SimpleSegNet(num_classes=num_classes).to(device)
    payload = checkpoint.read_bytes()
    model.load_state_dict(torch.load(io.BytesIO(payload), map_location=device, weights_only=True))
    # Fingerprint the very bytes loaded, rather than reopening a mutable path.
    model.checkpoint_sha256 = hashlib.sha256(payload).hexdigest()
    model.checkpoint_resolved_path = str(checkpoint.resolve())
    model.eval()
    return model


def segmentation_checkpoint_metadata(model: Optional[SimpleSegNet]) -> dict:
    digest = getattr(model, 'checkpoint_sha256', None)
    path = getattr(model, 'checkpoint_resolved_path', None)
    loaded = isinstance(digest, str) and len(digest) == 64 and isinstance(path, str)
    result = {'segmentation_checkpoint_loaded': loaded}
    if loaded:
        result.update(segmentation_checkpoint_sha256=digest, segmentation_checkpoint_resolved_path=path)
    return result
