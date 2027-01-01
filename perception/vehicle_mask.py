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


def vehicle_net():
    layers = []
    channels = 3
    # Preserve native resolution for distant vehicles only a few pixels wide.
    for dilation in (1, 1, 2, 4, 8, 2, 1):
        layers += [nn.Conv2d(channels, 12, 3, padding=dilation, dilation=dilation, bias=False),
                   nn.BatchNorm2d(12), nn.ReLU()]
        channels = 12
    return nn.Sequential(*layers, nn.Conv2d(channels, 1, 1))


def components(scores):
    if (scores.ndim != 2 or not np.isfinite(scores).all()
            or scores.min() < 0 or scores.max() > 1):
        raise ValueError("Expected a finite mask score map")
    n, labels, boxes, _ = cv2.connectedComponentsWithStats((scores >= .5).astype(np.uint8))
    detections = []
    for index in range(1, n):
        x, y, w, h, area = map(int, boxes[index])
        if area < 6:
            continue
        region = np.s_[y:y+h, x:x+w]
        score = float(scores[region][labels[region] == index].mean())
        detections.append(Box(x, y, x+w, y+h, score))
    return tuple(sorted(detections))


class VehicleDetector:
    def __init__(self, weights, device="cpu"):
        self.device = device
        self.model = vehicle_net()
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.to(device).eval()

    @torch.inference_mode()
    def detect(self, rgb):
        if (type(rgb) is not np.ndarray or rgb.dtype != np.uint8
                or rgb.shape not in ((480, 640, 3), (240, 320, 3))):
            raise ValueError("Expected a calibrated RGB image")
        image = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device)
        tensor = image.permute(2, 0, 1)[None].contiguous().float()/127.5-1
        return components(self.model(tensor)[0, 0].sigmoid().cpu().numpy())
