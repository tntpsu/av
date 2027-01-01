"""Train on separate scripted episodes. Never use scene labels in detector or tracker inference."""
import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from perception.vehicle_mask import VehicleDetector, vehicle_net
from tools.benchmarks.moving_camera import (TRAIN, REVIEW, exposures, inventory, save, truth)
from tools.benchmarks.surround_budget import require, sha

SEED = 42706
SIDE = 80
STEPS = 1400


def patches(root, rng):
    crops = []
    for scene in TRAIN:
        for frame in exposures(scene):
            label = truth(root, frame)
            im = frame.rgb(root)
            height, width = label.shape
            # Sample background and color edges in the near field. Training only.
            centers = [(rng.integers(width), rng.integers(height))]
            if frame.view == "front":
                centers.append((rng.integers(width), rng.integers(height//2, height)))
                # Hard negatives include the ego body and high-contrast paint. Do not
                # mask any image region at inference or condition on a camera ID.
                rows, cols = np.nonzero(cv2.Canny(im[height//2:], 50, 100))
                if len(rows):
                    for i in rng.integers(len(rows), size=3):
                        centers.append((cols[i], rows[i]+height//2))
            for instance in range(3, 8):
                x, y, w, h = cv2.boundingRect((label == instance).astype(np.uint8))
                if w:
                    centers.append((x+rng.integers(w), y+rng.integers(h)))
            for cx, cy in centers:
                x = int(np.clip(cx-rng.integers(12, SIDE-12), 0, width-SIDE))
                y = int(np.clip(cy-rng.integers(12, SIDE-12), 0, height-SIDE))
                area = np.s_[y:y+SIDE, x:x+SIDE]
                crops.append(np.dstack((im[area], label[area] >= 3)))
    return np.stack(crops)


def train(root, out, device):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    samples = patches(root, rng)
    model = vehicle_net().to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.0002)
    weight = torch.tensor(2., device=device)
    losses = []
    start = perf_counter()
    print("Training patches", len(samples), device, flush=True)
    for step in range(STEPS):
        batch = samples[rng.integers(len(samples), size=24)]
        batch[:12] = batch[:12, :, ::-1].copy()
        pixels = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).contiguous().float()
        image = pixels[:, :3].contiguous()/127.5-1
        target = pixels[:, 3:4].contiguous()
        brightness = torch.from_numpy(rng.uniform(-.08, .08, (24, 1, 1, 1)).astype("f")).to(device)
        logits = model((image+brightness).clamp(-1, 1))
        loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 99 or step == 0:
            losses.append([step+1, loss.item()])
            print(losses[-1], round(perf_counter()-start, 1), flush=True)
        schedule.step()
    weights = out/"vehicle.pt"
    torch.save(model.cpu().state_dict(), weights)
    return dict(parameters=sum(p.numel() for p in model.parameters()), crops=len(samples),
                seed=SEED, steps=STEPS, losses=losses, weights=sha(weights))


def infer(root, out, device, weights, *, separate=False):
    detector = VehicleDetector(weights, device, separate=separate)
    rows = {}
    for scene in REVIEW:
        for frame in exposures(scene):
            image = frame.rgb(root)
            start = perf_counter()
            detected = detector.detect(image)
            ms = (perf_counter()-start)*1000
            rows[frame.key] = dict(ms=ms, boxes=[asdict(box) for box in detected])
        print("Detected through scene", scene, flush=True)
    save(out/"detections.json", rows)


def run(root, out, device, frozen=None):
    out.mkdir()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    data = inventory(root) if frozen is None else inventory(root, REVIEW)
    plan = dict(dataset=data, training=list(TRAIN) if frozen is None else [], review=list(REVIEW),
                code=sha(Path(__file__)), device=device, torch_version=str(torch.__version__))
    if frozen is not None:
        source = json.loads((frozen/"finished.json").read_text())
        require(sha(frozen/"vehicle.pt") == source["weights"], "wrong transfer weights")
        plan["frozen"] = source["weights"]
    save(out/"plan.json", plan)
    if frozen is None:
        record = train(root, out, device)
        save(out/"training.json", record)
    else:
        shutil.copyfile(frozen/"vehicle.pt", out/"vehicle.pt")
        record = {"weights": source["weights"]}
    infer(root, out, device, out/"vehicle.pt")
    require((inventory(root) if frozen is None else inventory(root, REVIEW)) == plan["dataset"]
            and sha(out/"vehicle.pt") == record["weights"], "inputs or weights changed")
    save(out/"finished.json", dict(detections=sha(out/"detections.json"), **record))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("render", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--frozen", type=Path, help="Transfer an existing result, no training")
    args = parser.parse_args()
    run(args.render, args.out, args.device, args.frozen)
