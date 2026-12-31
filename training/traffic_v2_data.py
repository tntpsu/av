"""Generate the new release without changing the source-bound v1 dataset or loader."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from training.traffic_audit import read, require
from training.traffic_dataset import (ANCHORS, FEATURES, FILES, HORIZONS, PAST, features, labels,
                                      recipe, sha, validate_paths)
from training.traffic_scenarios import DURATION, HZ, MODES, RAW, ROOT
from training.traffic_train import write
from training.traffic_v2_scenarios import DELAYS, FAMILIES, draw, simulate

SCHEMA = "synthetic_adjacent_motion_v2"
SCOPE = dict(synthetic=True, qualification_credit=False, command_authority=False)
SOURCES = ("training/traffic_v2_data.py", "training/traffic_v2_scenarios.py",
           "training/traffic_train.py", "training/traffic_audit.py")


def design(seed, worlds):
    plan = recipe(seed, worlds)
    plan.update(schema=SCHEMA, families=FAMILIES, delay_sets_s=DELAYS)
    plan["sources"].update({name: sha(ROOT/name) for name in SOURCES})
    return json.loads(json.dumps(plan))


def generate(folder, split, seed, n):
    folder.mkdir()
    count = n*len(FAMILIES[split])
    raw = np.empty((count, len(MODES), DURATION*HZ+1, len(RAW)), dtype="<f8")
    with (folder/"scenes.jsonl").open("x") as f:
        for j, name in enumerate(FAMILIES[split]):
            print(split, name, n, flush=True)
            for i in range(n):
                s = draw(split, name, seed, i)
                k = j*n+i
                for b, mode in enumerate(MODES):
                    raw[k, b] = simulate(s, mode)
                validate_paths(raw[k], s)
                row = dict(index=k, draw=i, group=s.group, scene=asdict(s))
                print(json.dumps(row, sort_keys=True, allow_nan=False), file=f)
    paths = raw.reshape(-1, DURATION*HZ+1, len(RAW))
    ticks = np.asarray(ANCHORS)[:, None]+PAST[None, :]
    x = features(paths[:, ticks]).reshape(-1, len(PAST), len(FEATURES))
    y, c = labels(paths)
    np.savez_compressed(folder/"paths.npz", paths=raw)
    np.save(folder/"history.npy", x, allow_pickle=False)
    np.savez_compressed(folder/"outcomes.npz", motion=y.reshape(-1, len(HORIZONS), 3),
                        separation=c.reshape(-1, len(HORIZONS)))
    return dict(worlds=count, trajectories=len(paths), examples=len(x),
                files={k: sha(folder/k) for k in FILES})


def build(root, seed, worlds):
    plan = design(seed, worlds)
    root.mkdir(parents=True, exist_ok=False)
    write(root/"design.json", plan)
    splits = {s: generate(root/s, s, seed, worlds) for s in FAMILIES}
    require(plan == read(root/"design.json") == design(seed, worlds), "Design changed during build")
    write(root/"manifest.json", dict(schema=SCHEMA, design_sha256=sha(root/"design.json"),
                                     splits=splits, **SCOPE))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, default=2026123102)
    p.add_argument("--worlds", type=int, default=160)
    args = p.parse_args()
    build(args.root, args.seed, args.worlds)
