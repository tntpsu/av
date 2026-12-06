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


REFINED_FORMAT = "segnet_rgb_refine_v1"


class RgbRefinedSegNet(SimpleSegNet):
    """Retain coarse semantics and learn paint edges from input-resolution RGB."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__(num_classes)
        self.refiner = nn.Sequential(
            nn.Conv2d(3 + num_classes, 8, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, num_classes, 1),
        )
        # The new branch is an exact identity until its output layer learns.
        nn.init.zeros_(self.refiner[-1].weight)
        nn.init.zeros_(self.refiner[-1].bias)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        coarse = super().forward(image)
        detail = torch.cat((image, coarse.softmax(dim=1)), dim=1)
        return coarse + self.refiner(detail)


def refinement_candidate(base: SimpleSegNet, *, freeze_base: bool = True) -> RgbRefinedSegNet:
    """Training-only conversion; frozen-base behavior remains the default."""
    if isinstance(base, RgbRefinedSegNet):
        model = base
    else:
        model = RgbRefinedSegNet(base.decoder[-1].out_channels).to(next(base.parameters()).device)
        missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
        expected = {"refiner." + key for key in model.refiner.state_dict()}
        if set(missing) != expected or unexpected:
            raise ValueError("Base checkpoint does not match the refinement architecture")
    model.encoder.requires_grad_(not freeze_base)
    model.decoder.requires_grad_(not freeze_base)
    model.refiner.requires_grad_(True)
    return model


def segmentation_checkpoint_payload(model: SimpleSegNet) -> dict:
    """Portable state; new architectures use an explicit, fail-closed format tag."""
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    if isinstance(model, RgbRefinedSegNet):
        return {"format_version": REFINED_FORMAT, "state_dict": state}
    return state


def load_segmentation_model(
    checkpoint_path: str,
    device: torch.device,
    num_classes: int = 3,
) -> SimpleSegNet:
    """Load a segmentation model checkpoint."""
    checkpoint = Path(checkpoint_path)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Segmentation checkpoint not found: {checkpoint}")
    payload = checkpoint.read_bytes()
    state = torch.load(io.BytesIO(payload), map_location=device, weights_only=True)
    if isinstance(state, dict) and "format_version" in state:
        if state["format_version"] != REFINED_FORMAT or not isinstance(state.get("state_dict"), dict):
            raise ValueError("Unsupported segmentation checkpoint format")
        model = RgbRefinedSegNet(num_classes=num_classes).to(device)
        state = state["state_dict"]
    else:
        model = SimpleSegNet(num_classes=num_classes).to(device)
    model.load_state_dict(state)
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
        if isinstance(model, RgbRefinedSegNet):
            result["segmentation_checkpoint_architecture"] = REFINED_FORMAT
    return result
