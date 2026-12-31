"""Verify a synthetic release, reconstruct its rows and replay with the scalar reference."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from behavior.coordinated_prediction import _actor_step_python
from training.traffic_dataset import (ANCHORS, BAND_M, CLASSES, FEATURES, FILES, HORIZONS,
                                      OUTCOMES, PAST, SCHEMA, recipe, sha, validate_paths)
from training.traffic_scenarios import (DURATION, FAMILIES, HZ, MODES, RAW, draw, simulate)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def check_manifest(root):
    manifest = read(root/'manifest.json')
    require(manifest['schema'] == SCHEMA and manifest['qualification_credit'] is False
            and manifest['command_authority'] is False and manifest['design_sha256'] == sha(root/'design.json')
            and set(manifest['splits']) == set(FAMILIES), 'Incomplete or unbound offline design')
    plan = read(root/'design.json')
    expected = json.loads(json.dumps(recipe(plan['seed'], plan['worlds_per_family'])))
    require(plan == expected, 'Generator, scenario or configuration differs from the pinned design')
    for split, entry in manifest['splits'].items():
        paths = [root/split/name for name in FILES]
        require(set(entry['files']) == set(FILES)
                and all(p.resolve().parent == root.resolve()/split and not p.is_symlink()
                        and sha(p) == entry['files'][p.name] for p in paths), 'Data changed in '+split)
    return plan, manifest


def check_arrays(raw, history, motion, kinds, worlds):
    paths = worlds*len(MODES)
    n = paths*len(ANCHORS)
    require(raw.shape == (worlds, len(MODES), DURATION*HZ+1, len(RAW))
            and history.shape == (n, len(PAST), len(FEATURES))
            and motion.shape == (n, len(HORIZONS), len(OUTCOMES))
            and kinds.shape == (n, len(HORIZONS)), 'Unexpected dimensions or row count')
    require(raw.dtype == '<f8' and history.dtype == motion.dtype == '<f4' and kinds.dtype == 'u1'
            and all(np.isfinite(x).all() for x in (raw, history, motion))
            and np.all(kinds < len(CLASSES)), 'Invalid values or precision')
    # Reconstruct features and endpoints independently from unrounded simulator paths.
    r = raw.reshape(paths, DURATION*HZ+1, len(RAW))
    for anchor, t in enumerate(ANCHORS):
        select = slice(anchor, None, len(ANCHORS))
        context = r[:, t-2*HZ:t+1:2]
        expected = context[:, :, [1, 2, 3, 4, 5, 2, 7, 8, 9]].copy()
        expected[:, :, 1] -= context[:, :, 0]
        expected[:, :, 3] -= context[:, :, 2]
        expected[:, :, 5] -= context[:, :, 6]
        require(np.array_equal(history[select], expected.astype('<f4')), 'Noncausal or misaligned history')
        for j, horizon in enumerate(HORIZONS):
            last = t+horizon*HZ
            interval = r[:, t:last+1, 2]-r[:, t:last+1, 0]
            truth = np.column_stack((r[:, last, 2]-r[:, t, 2], r[:, last, 3], interval[:, -1]))
            require(np.array_equal(motion[select, j], truth.astype('<f4')), 'Incorrect forecast targets')
            growth = np.abs(interval[:, -1])-np.abs(interval[:, 0])
            codes = np.ones(paths, dtype='u1')
            codes[growth < -BAND_M], codes[growth > BAND_M] = 0, 2
            crosses = (interval.min(axis=1) <= 0) & (interval.max(axis=1) >= 0)
            codes[crosses & (np.ptp(interval, axis=1) > 0)] = 3
            require(np.array_equal(kinds[select, j], codes), 'Incorrect gap outcome')


def separated(seen, items, label):
    require(not seen.intersection(items), 'Cross-split '+label+' overlap')
    seen.update(items)


def audit(root, *, replay=True):
    source = sha(root/'manifest.json')
    plan, manifest = check_manifest(root)
    seed, n = plan['seed'], plan['worlds_per_family']
    counts = {}
    groups, starts, histories, mechanisms, delays = set(), set(), set(), set(), set()
    for split, families in FAMILIES.items():
        folder = root/split
        print('Verifying', split, flush=True)
        separated(mechanisms, set(families), 'scenario family')
        separated(delays, set(plan['delay_sets_s'][split]), 'response delay')
        rows = [json.loads(line) for line in (folder/'scenes.jsonl').read_text().splitlines()]
        with np.load(folder/'paths.npz', allow_pickle=False) as data:
            raw = data['paths']
        with np.load(folder/'outcomes.npz', allow_pickle=False) as data:
            motion, kinds = data['motion'], data['separation']
        history = np.load(folder/'history.npy', allow_pickle=False)
        require(len(rows) == len(families)*n, 'Missing world')
        check_arrays(raw, history, motion, kinds, len(rows))
        world_keys = set()
        for i, row in enumerate(rows):
            s = draw(split, families[i//n], seed, i % n)
            require(row == dict(index=i, group=s.group, draw=i % n, scene=asdict(s)), 'World changed')
            world_keys.add(s.group)
            validate_paths(raw[i], s)
            if replay:
                for j, mode in enumerate(MODES):
                    reference = simulate(s, mode, step=_actor_step_python)
                    require(np.array_equal(reference, raw[i, j]), 'Scalar replay disagreement at '+s.group)
        initial = {x.tobytes() for x in raw[:, 0, 0]}
        require(len(initial) == len(world_keys) == len(rows), 'Duplicate initial scene')
        separated(groups, world_keys, 'world')
        separated(starts, initial, 'initial condition')
        h = {hashlib.sha256(row.tobytes()).digest() for row in history}
        separated(histories, h, 'input history')
        summary = dict(worlds=len(rows), trajectories=len(rows)*len(MODES), examples=len(history))
        require(all(manifest['splits'][split][k] == v for k, v in summary.items()), 'Incorrect manifest counts')
        counts[split] = dict(**summary, distinct_histories=len(h), future_points=int(kinds.size))
    require(sha(root/'manifest.json') == source and check_manifest(root) == (plan, manifest),
            'Files changed during verification')
    return dict(schema=SCHEMA, manifest_sha256=source, verifier_sha256=sha(Path(__file__)),
                replayed_all_with_scalar_reference=replay, cross_split_overlaps=0, splits=counts,
                qualification_credit=False, command_authority=False)


def load_development(root, audit_path, split='train'):
    """Return only numeric learning arrays. Keep the final challenge set out of model iteration."""
    if split not in ('train', 'validation'):
        raise ValueError('Only train and validation are for development')
    proof = read(audit_path)
    require(proof['manifest_sha256'] == sha(root/'manifest.json')
            and proof['verifier_sha256'] == sha(Path(__file__))
            and proof['replayed_all_with_scalar_reference'] is True and proof['cross_split_overlaps'] == 0
            and proof['qualification_credit'] is False and proof['command_authority'] is False,
            'A matching full replay is required')
    check_manifest(root)
    inputs = np.load(root/split/'history.npy', allow_pickle=False)
    with np.load(root/split/'outcomes.npz', allow_pickle=False) as targets:
        return inputs, targets['motion'], targets['separation']


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    proof = audit(args.root)
    with args.output.open('x') as f:
        json.dump(proof, f, indent=2, sort_keys=True)
    print(proof['splits'])
