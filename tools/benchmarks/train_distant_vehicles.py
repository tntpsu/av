"""Native-scale training for distant instances. Use only the two development training partitions."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from perception.vehicle_mask import vehicle_net
from tools.benchmarks.moving_camera import REVIEW, TRAIN, exposures, inventory, save, truth
from tools.benchmarks.surround_budget import require, sha

SEED = 72917
SIDE = 72
STEPS = 3200


def training_maps(label):
    """Mark contacts between instances, and weight both sides of small silhouettes."""
    weight = np.ones(label.shape, dtype=np.uint8)
    neighbors = np.zeros_like(weight)
    boxes = []
    for instance in range(3, 8):
        mask = (label == instance).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(mask)
        if not w:
            continue
        small = max(w, h) < 10
        boxes.append((x, y, w, h, small))
        if small:
            weight[max(0, y-3):y+h+3, max(0, x-3):x+w+3] = 6
        neighbors += cv2.dilate(mask, None)
    contact = neighbors >= 2
    return np.dstack((label >= 3, contact, weight)), boxes


def training_patches(root, rng):
    for scene in TRAIN:
        for frame in exposures(scene):
            image = frame.rgb(root)
            labels, boxes = training_maps(truth(root, frame))
            height, width = frame.shape
            points = [(rng.integers(width), rng.integers(height))]
            if frame.view == "front":
                # Include near-field ego body edges and distant road markings.
                rows, cols = np.nonzero(cv2.Canny(image, 50, 100))
                if len(rows):
                    points.extend((cols[i], rows[i]) for i in rng.integers(len(rows), size=3))
            for x, y, w, h, small in boxes:
                for _ in range(2 if small else 1):
                    points.append((x+rng.integers(w), y+rng.integers(h)))
            for cx, cy in points:
                x = int(np.clip(cx-rng.integers(14, SIDE-14), 0, width-SIDE))
                y = int(np.clip(cy-rng.integers(14, SIDE-14), 0, height-SIDE))
                area = np.s_[y:y+SIDE, x:x+SIDE]
                yield np.dstack((image[area], labels[area]))


def train(original, extra, pairs, out, device):
    out.mkdir()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    # The new roots contain only episodes 0–3. Only TRAIN is sampled in the
    # original development folder, which also has review episodes.
    def inputs():
        return [inventory(original, (*TRAIN, *REVIEW)), inventory(extra, TRAIN), inventory(pairs, TRAIN)]

    data = inputs()
    require(len({v["rgb"] for v in data}) == 3, "duplicate training roots")
    save(out/"plan.json", dict(sources=data, episodes=list(TRAIN), seed=SEED, steps=STEPS,
                               device=device, code=sha(Path(__file__)), torch=str(torch.__version__)))
    samples = list(training_patches(original, rng))
    samples.extend(training_patches(extra, rng))
    samples.extend(training_patches(pairs, rng))
    contact = [s for s in samples if s[:, :, 4].any()]
    require(len(contact) > 0, "missing contact examples")
    print("patches", len(samples), "contact", len(contact), flush=True)
    model = vehicle_net(separate=True).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00012)
    positive = torch.tensor(1.35, device=device)
    boundary = torch.tensor(5., device=device)
    losses = []
    for step in range(STEPS):
        batch = np.stack([pool[i] for pool, size in ((samples, 20), (contact, 4))
                          for i in rng.integers(len(pool), size=size)])
        batch[:12] = batch[:12, :, ::-1].copy()
        pixels = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).contiguous().float()
        brightness = torch.from_numpy(rng.uniform(-.08, .08, (24, 1, 1, 1)).astype("f")).to(device)
        rgb = pixels[:, :3].contiguous()/127.5-1
        logits = model((rgb+brightness).clamp(-1, 1))
        fg, edge, weight = [pixels[:, i:i+1].contiguous() for i in (3, 4, 5)]
        mask_loss = F.binary_cross_entropy_with_logits(
            logits[:, :1].contiguous(), fg, weight=weight, pos_weight=positive)
        edge_loss = F.binary_cross_entropy_with_logits(
            logits[:, 1:].contiguous(), edge, weight=weight, pos_weight=boundary)
        loss = mask_loss + edge_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step == 0 or (step+1) % 200 == 0:
            losses.append([step+1, mask_loss.item(), edge_loss.item()])
            print(losses[-1], flush=True)
    require(data == inputs(), "training image drift")
    torch.save(model.cpu().state_dict(), out/"vehicle.pt")
    save(out/"trained.json", dict(weights=sha(out/"vehicle.pt"), losses=losses,
                                  patches=len(samples), contacts=len(contact)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("extra", type=Path)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    train(args.original, args.extra, args.pairs, args.out, args.device)
