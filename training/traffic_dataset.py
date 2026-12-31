"""Build bounded, reproducible synthetic traffic examples without opening any capture."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from behavior.actor_motion_kernel import IDENTITY
from training.traffic_scenarios import (DELAYS, DURATION, FAMILIES, HZ, MODES, RAW, ROOT,
                                        START, config, draw, simulate)

SCHEMA = 'synthetic_adjacent_motion_v1'
ANCHORS = (40, 70, 110, 140)
PAST = np.arange(-2*HZ, 1, HZ//10)
HORIZONS = (1, 3, 5)
FEATURES = ('ego_mps', 'actor_minus_ego_m', 'actor_mps', 'leader_minus_actor_m',
            'leader_mps', 'actor_minus_follower_m', 'follower_mps', 'ego_signal_toward_actor',
            'lane_delta')
OUTCOMES = ('actor_displacement_m', 'actor_mps', 'actor_minus_ego_m')
CLASSES = ('narrowing', 'steady', 'widening', 'crossed')
BAND_M = 1.0  # Descriptive bin for change in center separation. No maneuver thresholds.
SOURCES = ('training/traffic_scenarios.py', 'training/traffic_dataset.py',
           'behavior/coordinated_prediction.py', 'behavior/driver_response_model.py',
           'behavior/lane_change.py', 'behavior/exit_yield.py', 'control/acc_controller.py',
           'behavior/actor_motion_kernel.py', 'behavior/_actor_motion_native.c',
           'config/av_stack_config.yaml')
FILES = ('scenes.jsonl', 'paths.npz', 'history.npy', 'outcomes.npz')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def recipe(seed, worlds):
    if (type(seed) is not int or not 0 <= seed < 2**63 or type(worlds) is not int
            or worlds not in range(4, 257, 4)):
        raise ValueError('Use a nonnegative seed and 4–256 worlds per family in multiples of four')
    return dict(schema=SCHEMA, seed=seed, worlds_per_family=worlds, synthetic=True, training_only=True,
                qualification_credit=False, command_authority=False, human_reviewed=False,
                source='offline_idm_conditional_response', observation='simulator_assisted',
                families=FAMILIES, delay_sets_s=DELAYS, variants=MODES, history_features=FEATURES,
                trajectory_channels=RAW, step_hz=HZ, duration_s=DURATION, anchor_ticks=ANCHORS,
                history_tick_offsets=PAST.tolist(), horizons_s=HORIZONS, motion=OUTCOMES,
                separation_codes=CLASSES, separation_band_m=BAND_M,
                order='family, world, variant, anchor', backend=IDENTITY,
                idm=asdict(config().idm), sources={k: sha(ROOT/k) for k in SOURCES})


def validate_paths(paths, s):
    if paths.shape != (len(MODES), DURATION*HZ+1, len(RAW)) or not np.isfinite(paths).all():
        raise ValueError('Incomplete trajectory')
    if not np.all(paths[:, :, 9] == s.side) or s.side not in (-1, 1):
        raise ValueError('Lane identity changed')
    if not np.all(paths[:, :START+1, :8] == paths[0, :START+1, :8]):
        raise ValueError('Matched histories differ before the signal')
    if (np.any(paths[0, :, 8]) or not np.all(paths[1:, START, 8] == 1)
            or np.any(paths[:, :START, 8]) or not np.all(paths[1:, :, 8] == paths[1, :, 8])
            or not np.all(np.isin(paths[:, :, 8], (0., 1.)))):
        raise ValueError('Signal or control mismatch')
    if not np.array_equal(paths[0, :, :8], paths[MODES.index('hold'), :, :8]):
        raise ValueError('Neutral response changed physical motion')
    if not np.all(paths[:, :, :2] == paths[0, :, :2]):
        raise ValueError('Ego policy changed between branches')
    speeds = paths[:, :, 1:8:2]
    if (np.any(speeds < 0) or np.any(speeds[:, :, 0] > 12.)
            or not np.allclose(np.diff(paths[:, :, :8:2], axis=1)*HZ, speeds[:, 1:], atol=1e-9, rtol=0)):
        raise ValueError('Broken clock or speed integration')
    acc = np.diff(speeds[:, :, 1:], axis=1)*HZ
    if acc.max() > config().idm.max_accel_mps2+1e-9 or acc.min() < -4*config().idm.comfortable_decel_mps2-1e-9:
        raise ValueError('Actor acceleration inconsistent with the simulator')
    if np.any(paths[:, :, 4]-paths[:, :, 2] <= 4.43) or np.any(paths[:, :, 2]-paths[:, :, 6] <= 4.43):
        raise ValueError('Target-lane body overlap or actor order reversal')


def features(rows):
    """Only measured contemporaneous quantities, no IDs, driver state or route plan."""
    ego, v, actor, u, front, w, rear, z, lit, side = np.moveaxis(rows, -1, 0)
    return np.stack((v, actor-ego, u, front-actor, w, actor-rear, z, lit, side), axis=-1).astype('<f4')


def labels(paths, ticks=ANCHORS):
    """Future positions at exact ticks. A pass is distinct from increasing a gap."""
    gap = paths[:, :, 2] - paths[:, :, 0]
    future = np.empty((len(paths), len(ticks), len(HORIZONS), len(OUTCOMES)), dtype='<f4')
    kinds = np.empty(future.shape[:-1], dtype='u1')
    for i, start in enumerate(ticks):
        g = gap[:, start]
        for j, seconds in enumerate(HORIZONS):
            end = start+seconds*HZ
            future[:, i, j] = np.stack((paths[:, end, 2]-paths[:, start, 2],
                                         paths[:, end, 3], gap[:, end]), axis=-1)
            change = abs(gap[:, end])-abs(g)
            crossed = np.any(np.sign(gap[:, start+1:end+1]) != np.sign(g[:, None]), axis=1)
            kinds[:, i, j] = np.select((crossed, change < -BAND_M, change > BAND_M), (3, 0, 2), default=1)
    return future, kinds


def build_split(out, split, seed, n):
    folder = out/split
    folder.mkdir()
    total = len(FAMILIES[split])*n
    raw = np.empty((total, len(MODES), DURATION*HZ+1, len(RAW)), dtype='<f8')
    with (folder/'scenes.jsonl').open('x') as file:
        index = 0
        for family in FAMILIES[split]:
            print(split, family, n, flush=True)
            for i in range(n):
                scene = draw(split, family, seed, i)
                for j, mode in enumerate(MODES):
                    raw[index, j] = simulate(scene, mode)
                validate_paths(raw[index], scene)
                row = dict(index=index, group=scene.group, draw=i, scene=asdict(scene))
                print(json.dumps(row, allow_nan=False, sort_keys=True), file=file)
                index += 1
    paths = raw.reshape((-1, DURATION*HZ+1, len(RAW)))
    ticks = np.asarray(ANCHORS)[:, None]+PAST[None, :]
    history = features(paths[:, ticks]).reshape(-1, len(PAST), len(FEATURES))
    future, kinds = labels(paths)
    np.savez_compressed(folder/'paths.npz', paths=raw)
    np.save(folder/'history.npy', history, allow_pickle=False)
    np.savez_compressed(folder/'outcomes.npz', motion=future.reshape(-1, len(HORIZONS), len(OUTCOMES)),
                        separation=kinds.reshape(-1, len(HORIZONS)))
    return dict(worlds=total, trajectories=len(paths), examples=len(history),
                files={k: sha(folder/k) for k in FILES})


def build(out, seed, worlds):
    """No existing files are reused. The manifest is the last file published."""
    plan = recipe(seed, worlds)
    out.mkdir(parents=True, exist_ok=False)
    with (out/'design.json').open('x') as f:
        json.dump(plan, f, sort_keys=True, allow_nan=False, indent=2)
    splits = {split: build_split(out, split, seed, worlds) for split in FAMILIES}
    if recipe(seed, worlds) != plan or json.loads((out/'design.json').read_bytes()) != json.loads(json.dumps(plan)):
        raise ValueError('Design changed during generation')
    with (out/'manifest.json').open('x') as f:
        json.dump(dict(schema=SCHEMA, design_sha256=sha(out/'design.json'), splits=splits,
                       qualification_credit=False, command_authority=False), f, sort_keys=True, indent=2)
    return splits


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--seed', default=20261231, type=int)
    p.add_argument('--worlds', default=192, type=int, help='Draws per family')
    args = p.parse_args()
    build(args.output, args.seed, args.worlds)
