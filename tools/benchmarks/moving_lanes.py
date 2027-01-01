"""Paired lane fits on identical segmentation, with independent, visible-paint scoring."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.benchmarks.camera_pipeline import MODEL_SHA, new_model
from tools.benchmarks.moving_camera import (ARMS, REVIEW, counts, deliveries, exposures,
                                            inventory, save, truth)
from tools.benchmarks.surround_budget import require, sha

MODES = ("nearest_pair", "nearest_pair_unambiguous")


def fit(model, mask, mode, seed):
    model.lane_assignment = mode
    # The production RANSAC instantiates a fresh RNG per fit. Pair that draw in this
    # single-threaded offline comparison only. Never change the runtime's seed.
    rng = np.random.default_rng(seed)
    with patch.object(np.random, "default_rng", lambda: rng):
        lanes, left, right, _ = model._mask_to_lane_data(mask, (480, 640))
    result = []
    for line, points in zip(lanes, (left, right), strict=True):
        if line is None:
            result.append(None)
            continue
        ys = [p[1] for p in points]
        require(len(ys) and np.isfinite(line).all(), "invalid line")
        result.append([line.tolist(), int(min(ys)), int(max(ys))])
    return result


def replay(root, model, scene, arm):
    results = {}
    modes = MODES if arm == "clean" else MODES[1:]
    for _, frame, status in deliveries(scene, arm):
        if frame.view != "front" or status != "received":
            continue
        mask = model._predict_mask(frame.rgb(root))
        require(mask is not None, "segmentation failure")
        seed = 10203 + 1000*scene + frame.tick
        results[frame.key] = [fit(model, mask, mode, seed) for mode in modes]
    return results


def residuals(label, pairs, side):
    """Signed fit error by row. Same divider and same support for both decoders."""
    lines = [p[side] for p in pairs]
    if None in lines:
        return {}
    lo, hi = max(line[1] for line in lines), min(line[2] for line in lines)
    ys, xs = np.nonzero(label[lo:hi+1] == side+1)
    if len(ys) == 0:
        return {}
    y, start, n = np.unique(ys, return_index=True, return_counts=True)
    centers = np.add.reduceat(xs, start)/n
    y = y+lo
    pred = np.stack([np.polyval(line[0], y) for line in lines], axis=1)
    return dict(zip(y.tolist(), pred-centers[:, None], strict=True))


def stats(values):
    if not values:
        return {"n": 0}
    a = np.abs(np.array(values))
    return dict(n=len(a), mean=a.mean(axis=0).tolist(), p95=np.percentile(a, 95, axis=0).tolist(),
                p99=np.percentile(a, 99, axis=0).tolist(), peak=a.max(axis=0).tolist())


def score(root, scenes, fits):
    errors, changed_errors, jitter = [], [], []
    worse = better = 0
    visible = np.zeros(2, int)
    missing = np.zeros(2, int)
    changed = no_common = noncomparable = frames = 0
    for scene in scenes:
        prev = None
        for frame in exposures(scene):
            if frame.view != "front":
                continue
            frames += 1
            pairs = fits[frame.key]
            label = truth(root, frame)
            current = []
            shift = []
            for side in (0, 1):
                for k, pair in enumerate(pairs):
                    if pair[side] is None:
                        missing[k] += 1
                    else:
                        _, a, b = pair[side]
                        visible[k] += np.any(label[a:b+1] == side+1, axis=1).sum()
                rows = residuals(label, pairs, side)
                current.append(rows)
                if not rows:
                    no_common += 1
                errors.extend(rows.values())
                if pairs[0][side] != pairs[1][side]:
                    changed += 1
                    changed_errors.extend(rows.values())
                    if rows:
                        before, after = np.abs(list(rows.values())).mean(axis=0)
                        worse += int(after > before)
                        better += int(after < before)
                if prev is not None:
                    overlap = rows.keys() & prev[side].keys()
                    if overlap:
                        shift.append(np.max([abs(rows[y]-prev[side][y]) for y in overlap], axis=0))
            if prev is not None:
                if len(shift) == 2:
                    jitter.append(np.max(shift, axis=0))
                else:
                    noncomparable += 1
            prev = current
    return dict(frames=frames, missing_sides=missing.tolist(), no_shared_side=no_common,
                visible_rows=visible.tolist(), changed_sides=changed, better=better, worse=worse, error=stats(errors),
                changed_error=stats(changed_errors), motion_corrected_peak_per_pair=stats(jitter),
                noncomparable_pairs=noncomparable)


def run(root, out, transfer=False):
    out.mkdir()
    data = inventory(root, REVIEW) if transfer else inventory(root)
    model, options = new_model()
    require(options["lane_assignment"] == MODES[0], "incumbent changed")
    summary = dict(inputs=data, model=MODEL_SHA, device=str(model.device), modes=MODES,
                   code=sha(Path(__file__)), arms={}, scenes={})
    clean = {}
    for arm in ARMS:
        rows = {}
        for scene in REVIEW:
            rows.update(replay(root, model, scene, arm))
        if arm == "clean":
            clean = rows
        save(out/(arm+".json"), rows)
        summary["arms"][arm] = dict(per_scene=counts(4, arm), processed=len(rows),
            both=sum(None not in p[-1] for p in rows.values()),
            mismatches=sum(p[-1] != clean[k][-1] for k, p in rows.items()))
        print(arm, summary["arms"][arm], flush=True)
    for scene in REVIEW:
        summary["scenes"][scene] = score(root, [scene], clean)
    summary["all"] = score(root, REVIEW, clean)
    require((inventory(root, REVIEW) if transfer else inventory(root)) == data, "input drift")
    save(out/"summary.json", summary)
    print(summary["all"], flush=True)
    for arm, result in summary["arms"].items():
        expected = len(REVIEW)*result["per_scene"]["front/received"]
        require(result["processed"] == expected and result["mismatches"] == 0,
                "loss, stale substitution or fit mismatch in "+arm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("render", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--transfer", action="store_true")
    args = parser.parse_args()
    run(args.render, args.out, args.transfer)
