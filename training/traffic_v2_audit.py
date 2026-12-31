"""Rebuild every target and path, and check for shared inputs across releases."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from behavior.coordinated_prediction import _actor_step_python
from training.traffic_audit import check_arrays, check_manifest, read, require, separated
from training.traffic_dataset import ANCHORS, FILES, sha, validate_paths
from training.traffic_scenarios import MODES
from training.traffic_train import write
from training.traffic_v2_data import SCHEMA, SCOPE, design
from training.traffic_v2_scenarios import DELAYS, FAMILIES, draw, simulate


def inputs(root):
    plan, m = read(root/"design.json"), read(root/"manifest.json")
    n = plan["worlds_per_family"]
    require(plan == design(plan["seed"], n) and m["schema"] == SCHEMA
            and m["design_sha256"] == sha(root/"design.json") and set(m["splits"]) == set(FAMILIES)
            and all(m[k] is v for k, v in SCOPE.items()), "Changed or incomplete design")
    for split, families in FAMILIES.items():
        count = n*len(families)
        paths = [root/split/f for f in FILES]
        require(all(p.resolve().parent == root.resolve()/split and not p.is_symlink() for p in paths),
                "Unexpected data link")
        require(m["splits"][split] == dict(worlds=count, trajectories=count*len(MODES),
                                           examples=count*len(MODES)*len(ANCHORS),
                                           files={p.name: sha(p) for p in paths}), "Changed split "+split)
    return plan, m


def array_set(x):
    return {hashlib.sha256(row.tobytes()).digest() for row in x}


def audit(root, previous):
    source = sha(root/"manifest.json")
    original = sha(previous/"manifest.json")
    verifier = sha(Path(__file__))
    plan, m = inputs(root)
    old, _ = check_manifest(previous)
    histories, initial, groups = set(), set(), set()
    names = {name for families in old["families"].values() for name in families}
    delays = set(old["delay_sets_s"]["train"])
    # Inspect the prior inputs for overlap only. No prior held-out outcomes are needed.
    for split in old["families"]:
        folder = previous/split
        histories.update(array_set(np.load(folder/"history.npy", allow_pickle=False)))
        with np.load(folder/"paths.npz", allow_pickle=False) as data:
            initial.update(array_set(data["paths"][:, 0, 0]))
    counts = {}
    n = plan["worlds_per_family"]
    for split, families in FAMILIES.items():
        print("Replaying", split, flush=True)
        separated(names, set(families), "family")
        separated(delays, set(DELAYS[split]), "response timing")
        folder = root/split
        rows = [json.loads(line) for line in (folder/"scenes.jsonl").read_text().splitlines()]
        count = len(families)*n
        require(len(rows) == count, "Missing worlds")
        with np.load(folder/"paths.npz", allow_pickle=False) as data:
            raw = data["paths"]
        x = np.load(folder/"history.npy", allow_pickle=False)
        with np.load(folder/"outcomes.npz", allow_pickle=False) as data:
            check_arrays(raw, x, data["motion"], data["separation"], count)
        h = array_set(x)
        starts = array_set(raw[:, 0, 0])
        keys = {row["group"] for row in rows}
        require(len(starts) == len(keys) == count, "Duplicate world")
        separated(groups, keys, "world")
        separated(initial, starts, "initial condition")
        separated(histories, h, "history")
        for i, row in enumerate(rows):
            s = draw(split, families[i//n], plan["seed"], i % n)
            expected = dict(index=i, draw=i % n, group=s.group, scene=asdict(s))
            require(row == json.loads(json.dumps(expected)), "World differs from seeded draw")
            validate_paths(raw[i], s)
            for j, mode in enumerate(MODES):
                replay = simulate(s, mode, step=_actor_step_python)
                require(np.array_equal(replay, raw[i, j]), "Scalar replay failed at "+s.group)
        counts[split] = dict(worlds=count, trajectories=count*len(MODES), examples=len(x),
                             distinct_histories=len(h))
    require(source == sha(root/"manifest.json") and original == sha(previous/"manifest.json")
            and (plan, m) == inputs(root) and old == check_manifest(previous)[0]
            and verifier == sha(Path(__file__)), "Data or checker changed")
    return dict(schema=SCHEMA, manifest_sha256=source, prior_manifest_sha256=original,
                verifier_sha256=verifier, splits=counts, cross_split_overlaps=0,
                replayed_all_with_scalar_reference=True, **SCOPE)


def verified(root, proof, previous):
    plan, m = inputs(root)
    a = read(proof)
    require(a["schema"] == SCHEMA and a["manifest_sha256"] == sha(root/"manifest.json")
            and a["prior_manifest_sha256"] == sha(previous/"manifest.json")
            and a["verifier_sha256"] == sha(Path(__file__)) and a["cross_split_overlaps"] == 0
            and a["replayed_all_with_scalar_reference"] is True and all(a[k] is v for k, v in SCOPE.items())
            and all(a["splits"][s][k] == e[k] for s, e in m["splits"].items()
                    for k in ("worlds", "trajectories", "examples")), "Full matching replay required")
    return plan


def development(root, proof, previous, split):
    require(split in ("train", "validation"), "Only development splits are allowed")
    verified(root, proof, previous)
    x = np.load(root/split/"history.npy", allow_pickle=False)
    with np.load(root/split/"outcomes.npz", allow_pickle=False) as f:
        return x, f["motion"], f["separation"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("proof", type=Path)
    args = p.parse_args()
    result = audit(args.root, args.previous)
    write(args.proof, result)
    print(result["splits"])
