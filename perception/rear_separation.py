"""Second look at small, wide rear-camera masks in the offline 640 × 480 rig."""
import cv2
import numpy as np
import torch

from perception.vehicle_mask import Box, components


def candidate(box):
    # Restrict work to distant detections fully contained in the optical center crop.
    width, height = box.size
    return (235 <= box.x0 and box.x1 < 405 and 195 <= box.y0 and box.y1 < 285
            and 8 <= height <= 25 and width >= 1.6*height)


def _iou(a, b):
    def area(p):
        w, h = p.size
        return w*h

    both = max(0, min(a.x1, b.x1)-max(a.x0, b.x0))*max(0, min(a.y1, b.y1)-max(a.y0, b.y0))
    return both/(area(a)+area(b)-both)


def split(box, original, mirrored):
    """Require two matching parts under reflection, with support at both outer edges."""
    def inside(group):
        return [b for b in group if box.x0 <= b.center[0] < box.x1 and box.y0 <= b.center[1] < box.y1]

    first, second = inside(original), inside(mirrored)
    if len(first) != 2 or len(second) != 2 or any(_iou(p, q) < .6 for p, q in zip(first, second)):
        return [box]
    for left, right in (first, second):
        if (min(*left.size, *right.size) < 5 or left.x1-right.x0 > 3
                or abs(left.x0-box.x0) > 3 or abs(right.x1-box.x1) > 3):
            return [box]
    return first


@torch.inference_mode()
def separate(detector, rgb, boxes):
    """Use the frozen RGB model at a second scale, without masks or radar metadata."""
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected rear RGB at native size")
    crop = cv2.resize(rgb[190:290, 230:410], (108, 60), interpolation=cv2.INTER_AREA)
    images = torch.from_numpy(np.stack((crop, crop[:, ::-1]))).to(detector.device)
    tensor = images.permute(0, 3, 1, 2).contiguous().float()/127.5-1
    normal, reverse = detector.model(tensor).sigmoid().cpu().numpy()

    def decode(maps):
        return [Box(230+round(p.x0/.6), 190+round(p.y0/.6), 230+round(p.x1/.6), 190+round(p.y1/.6), p.score)
                for p in components(*maps)]

    first, second = decode(normal), decode(reverse[:, :, ::-1].copy())
    return [p for t in boxes for p in (split(t, first, second) if candidate(t) else [t])]
