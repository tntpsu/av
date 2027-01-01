"""Compare lane assignments on identical static-scene masks without driving."""
from __future__ import annotations

import argparse
from pathlib import Path
import struct

import numpy as np

from tools.benchmarks.camera_pipeline import META, MODEL_SHA, new_model, verify_journal
from tools.benchmarks.camera_player_memory import read
from tools.benchmarks.camera_shadow import MODE, save
from tools.benchmarks.run_camera_player import ORDER
from tools.benchmarks.surround_budget import require, sha
from tools.review_camera_shadow import stats

BASELINE = "nearest_pair"


def lane_fit(model, prediction, shape, mode):
    model.lane_assignment = mode
    coeffs, left, right, mask = model._mask_to_lane_data(prediction, shape)
    spans = [(min(p[1] for p in s), max(p[1] for p in s)) if s else None for s in (left, right)]
    require(all(c is None or np.isfinite(c).all() for c in coeffs), "invalid fit")
    return (coeffs, spans), mask


def shift(first, second):
    """Maximum horizontal change over rows covered by both fits of each line."""
    differences = []
    for a, b, sa, sb in zip(first[0], second[0], first[1], second[1], strict=True):
        if a is None or b is None or not sa or not sb:
            return None
        rows = np.arange(max(sa[0], sb[0]), min(sa[1], sb[1])+1)
        if not rows.size:
            return None
        differences.append(np.max(np.abs(np.polyval(a, rows)-np.polyval(b, rows))))
    return float(max(differences))


def summary(values):
    deltas = [shift(a, b) for a, b in zip(values, values[1:])]
    comparable = [v for v in deltas if v is not None]
    return dict(frames=len(values), two_lines=sum(all(c is not None for c in v[0]) for v in values),
                missing_pairs=len(deltas)-len(comparable), over_one_pixel=sum(v > 1 for v in comparable),
                horizontal_px=stats(comparable) if comparable else None)


def replay(run, result, model):
    import hashlib
    from bridge.server import _decode_camera_pixels
    for key in ("render/packets.bin", "observations.json", "observer.json"):
        require(sha(run/key) == result["output_hashes"][key], "changed input")
    observer = read(run/"observer.json")
    require(observer["model"] == MODEL_SHA and observer["device"] == str(model.device),
            "checkpoint or device mismatch")
    original_mode = observer["options"]["lane_assignment"]
    require(original_mode in (MODE, BASELINE), "unknown live fit")
    rows = read(run/"observations.json")
    journal = run/"render/packets.bin"
    verify_journal(journal, rows)
    fits = {k: [] for k in (BASELINE, MODE)}
    different, skipped = 0, 0
    with journal.open("rb") as stream:
        for row in rows:
            size, = struct.unpack("!I", stream.read(4))
            message = stream.read(size)
            if row["view"] != 0:
                continue
            rgb = _decode_camera_pixels(message[META.size:])
            require(rgb.shape == (480, 640, 3), "wrong resolution")
            pred = model._predict_mask(rgb)
            for mode, values in fits.items():
                value, mask = lane_fit(model, pred, rgb.shape[:2], mode)
                require(hashlib.sha256(mask).hexdigest() == row["mask"], "different segmentation")
                values.append(value)
                if mode == MODE:
                    skipped += model.last_shared_lane_clusters
                if mode == original_mode and "coeffs" in row:
                    different += int(any(not np.array_equal(c, observed)
                                         for c, observed in zip(value[0], row["coeffs"], strict=True)))
    require(len(fits[MODE]) == result["front"] == 2880, "incomplete front replay")
    return dict(arm=run.name, abstentions=skipped,
                differing_live_fits=different if original_mode == MODE else None,
                baseline=summary(fits[BASELINE]), candidate=summary(fits[MODE]))


def compare(folder):
    receipt = folder/"standalone-checks.json"
    if not receipt.exists():
        receipt = folder/"comparison.json"
    results = read(receipt)["runs"]
    require([r["arm"] for r in results] == list(ORDER), "paired static runs required")
    model, opts = new_model()
    output = []
    for i, r in enumerate(results):
        run = folder/f"{i}-{r['arm']}"
        recorded = dict(read(run/"observer.json")["options"], lane_assignment=BASELINE)
        require(recorded == opts, "unmatched model options")
        arm = replay(run, r, model)
        print(arm, flush=True)
        output.append(arm)
    return dict(source=sha(receipt), analysis=sha(Path(__file__)), checkpoint=MODEL_SHA,
                runs=output, command_authority=False, qualification_credit=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    require(not args.output.exists(), "new output required")
    save(args.output, compare(args.folder))
