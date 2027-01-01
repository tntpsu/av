"""Experimental RGB-only vehicle foreground network for offline camera studies."""
from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np
import torch
from torch import nn


@dataclass(frozen=True, order=True, slots=True)
class Box:
    """Image pixels, half-open corners. Score is a mask statistic, not a probability."""
    x0: int
    y0: int
    x1: int
    y1: int
    score: float

    def __post_init__(self):
        if (any(type(c) is not int for c in (self.x0, self.y0, self.x1, self.y1))
                or not 0 <= self.x0 < self.x1 or not 0 <= self.y0 < self.y1
                or type(self.score) is not float or not isfinite(self.score) or not 0 <= self.score <= 1):
            raise ValueError("Invalid image detection")

    @property
    def center(self):
        return ((self.x0+self.x1)/2, (self.y0+self.y1)/2)

    @property
    def size(self):
        return (self.x1-self.x0, self.y1-self.y0)


def vehicle_net(*, separate=False):
    layers = []
    channels = 3
    # Preserve native resolution for distant vehicles only a few pixels wide.
    width = 16 if separate else 12
    for dilation in (1, 1, 2, 4, 8, 2, 1):
        layers += [nn.Conv2d(channels, width, 3, padding=dilation, dilation=dilation, bias=False),
                   nn.BatchNorm2d(width), nn.ReLU()]
        channels = width
    return nn.Sequential(*layers, nn.Conv2d(channels, 2 if separate else 1, 1))


def _parts(region, contact):
    """Split only along a learned contact with two independently supported interiors."""
    if contact is None or not (region & contact).any():
        return [region]
    core = region & ~contact
    _, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
    parts = [labels == i for i in range(1, len(stats)) if stats[i, cv2.CC_STAT_AREA] >= 6]
    if len(parts) < 2:
        return [region]
    # Return one border pixel only to a unique adjacent interior. Never count
    # shared pixels twice, grow outside measured foreground or bridge a gap.
    rims = [cv2.dilate(p.astype(np.uint8), None).astype(bool) & region & contact for p in parts]
    exclusive = np.sum(rims, axis=0) == 1
    return [part | (rim & exclusive) for part, rim in zip(parts, rims, strict=True)]


def components(scores, contact=None):
    for image in (scores,) if contact is None else (scores, contact):
        if (image.ndim != 2 or image.shape != scores.shape or not image.size
                or not np.isfinite(image).all() or image.min() < 0 or image.max() > 1):
            raise ValueError("Expected finite, aligned score maps")
    n, labels, boxes, _ = cv2.connectedComponentsWithStats((scores >= .5).astype(np.uint8))
    detections = []
    for index in range(1, n):
        x, y, w, h, area = map(int, boxes[index])
        if area < 6:
            continue
        region = np.s_[y:y+h, x:x+w]
        edge = None if contact is None else contact[region] >= .5
        for part in _parts(labels[region] == index, edge):
            dx, dy, width, height = cv2.boundingRect(part.astype(np.uint8))
            score = float(scores[region][part].mean())
            detections.append(Box(x+dx, y+dy, x+dx+width, y+dy+height, score))
    return tuple(sorted(detections))


class VehicleDetector:
    def __init__(self, weights, device="cpu", *, separate=False):
        self.device = device
        self.model = vehicle_net(separate=separate)
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.to(device).eval()

    @torch.inference_mode()
    def detect(self, rgb, *, balanced_side=False):
        if (type(rgb) is not np.ndarray or rgb.dtype != np.uint8
                or rgb.shape not in (((240, 480, 3),) if balanced_side else ((480, 640, 3), (240, 320, 3)))):
            raise ValueError("Expected a calibrated RGB image")
        image = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device)
        tensor = image.permute(2, 0, 1)[None].contiguous().float()/127.5-1
        maps = self.model(tensor)[0].sigmoid().cpu().numpy()
        return components(*maps)
