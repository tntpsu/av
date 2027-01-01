"""Offline development rig, exposure schedule and faults. No vehicle or control API."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from tools.benchmarks.camera_pipeline import CAMERAS, schedule
from tools.benchmarks.camera_readiness import AGE_NS
from tools.benchmarks.surround_budget import require, sha

TRAIN = range(4)
REVIEW = range(4, 8)
TICKS = 12*60
ARMS = ("clean", "auxiliary", "compound")


@dataclass(frozen=True)
class Exposure:
    scene: int
    tick: int
    view: str

    @property
    def key(self):
        return f"{self.scene}-{self.tick:04d}-{self.view}"

    @property
    def shape(self):
        return (480, 640) if self.view == "front" else (240, 320)

    @property
    def capture_ns(self):
        return self.tick*10**9//60

    def rgb(self, root):
        frame = cv2.imread(str(root / "rgb" / (self.key+".jpg")))
        require(frame is not None and frame.shape == (*self.shape, 3), "missing/bad RGB "+self.key)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def exposures(scene):
    for tick in range(TICKS):
        for view, _ in schedule(3, tick):
            yield Exposure(scene, tick, CAMERAS[view])


def delay_ms(frame, arm):
    """Faults apply to whole images. Use capture-relative times, including late arrivals."""
    require(arm in ARMS, "unknown arm")
    t = frame.tick
    if arm != "clean":
        if ((frame.view == "right" and 120 <= t < 240)
                or (frame.view == "rear" and 360 <= t < 480)):
            return None
        if frame.view == "left" and 240 <= t < 360:
            return 180
    if arm == "compound":
        if 540 <= t < 600 or (frame.view == "front" and (180 <= t < 210 or t == 300)):
            return None
        if frame.view == "front" and 480 <= t < 492:
            return 180
    return 20


def deliveries(scene, arm):
    """Walk arrival order. A lost exposure generates a missing slot, never a copy of an image."""
    queue = []
    for frame in exposures(scene):
        delay = delay_ms(frame, arm)
        # The observer knows the exposure schedule. Report loss at the age budget.
        arrival = frame.capture_ns + (AGE_NS if delay is None else delay*10**6)
        queue.append((arrival, frame, delay is None))
    newest = {}
    for now, frame, missing in sorted(queue, key=lambda e: e[0]):
        if missing:
            state = "missing"
        elif now-frame.capture_ns >= AGE_NS:
            state = "expired"
        elif frame.tick <= newest.get(frame.view, -1):
            state = "reordered"
        else:
            newest[frame.view] = frame.tick
            state = "received"
        yield now, frame, state


def counts(scene, arm):
    return dict(Counter(f"{f.view}/{state}" for _, f, state in deliveries(scene, arm)))


def truth(root, frame):
    """Scoring / supervision only. Bits RGB encode the two dividers and five mesh instances."""
    bgr = cv2.imread(str(root / "labels" / (frame.key+".png")))
    require(bgr is not None and bgr.shape == (*frame.shape, 3), "missing/bad label "+frame.key)
    b, g, r = cv2.split(bgr)
    ids = (r > 127).astype(np.uint8) + 2*(g > 127).astype(np.uint8) + 4*(b > 127).astype(np.uint8)
    if frame.scene in (3, 7):
        require(ids.max() < 3, "vehicle label in empty scene "+frame.key)
    return ids


def inventory(root, scenes=(*TRAIN, *REVIEW)):
    require((root/"finished.txt").read_text() == "edit-mode-only", "incomplete editor run")
    digest = {}
    for part, ext in (("rgb", ".jpg"), ("labels", ".png")):
        keys = [f.key+ext for scene in scenes for f in exposures(scene)]
        require(sorted(keys) == sorted(p.name for p in (root/part).iterdir()), "wrong file set")
        h = hashlib.sha256()
        for key in keys:
            h.update((key+" "+sha(root/part/key)+"\n").encode())
        digest[part] = h.hexdigest()
    return digest


def save(path, obj):
    with Path(path).open("x") as stream:
        json.dump(obj, stream, allow_nan=False, indent=2)
