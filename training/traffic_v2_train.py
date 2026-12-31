"""Fit a correction to observed-state IDM and a data-only control. Offline use only."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import platform

import numpy as np
from sklearn import __version__ as sklearn_version

from behavior.driver_response_model import ResponseMode
from training import traffic_forest as forest, traffic_math as math
from training import traffic_v2_audit as release
from training.traffic_audit import load_development, read, require
from training.traffic_dataset import sha
from training.traffic_evaluate import verify_freeze
from training.traffic_train import TRAIN_FILES, pins, verified, write
from training.traffic_v2_data import SCOPE

V1_FREEZE = "97b6aefcbca46d1c40de83c0cc0e61ecd70f5ca9a7a10a5653e07eadafffa853"
SOURCES = TRAIN_FILES + ("training/traffic_v2_train.py", "training/traffic_v2_audit.py",
                         "training/traffic_evaluate.py", "training/traffic_scores.py")
RECIPE = dict(trees=64, leaf=6, seed=20261231)
FORMAT = "adjacent_idm_residual_v2"


@dataclass(frozen=True)
class Study:
    old_data: Path
    old_proof: Path
    old_run: Path
    data: Path
    proof: Path
    run: Path
    v1_freeze: str = V1_FREEZE

    def baseline(self):
        args = (self.old_data, self.old_proof, self.old_run)
        verify_freeze(*args, self.v1_freeze)
        return verified(*args)

    def inputs(self):
        release.verified(self.data, self.proof, self.old_data)
        return dict(sources=pins(SOURCES), v1_freeze=self.v1_freeze,
                    v1_model_sha256=sha(self.old_run/"forest.npz"),
                    v1_train_manifest=sha(self.old_data/"manifest.json"), v1_audit=sha(self.old_proof),
                    manifest=sha(self.data/"manifest.json"), audit=sha(self.proof),
                    python=platform.python_version(), numpy=np.__version__, sklearn=sklearn_version)

    def development(self, split):
        return release.development(self.data, self.proof, self.old_data, split)


def neutral(x):
    """The same causal hold branch used by the mathematical comparator, without other branches."""
    x = math.checked(x)
    distinct, ids = np.unique(x.reshape(len(x), -1), axis=0, return_inverse=True)
    result = np.empty((len(distinct), len(math.STEPS), 3))
    for i, row in enumerate(distinct):
        h = row.reshape(x.shape[1:])
        result[i] = math._branch(h, ResponseMode.HOLD, math._preferences(h))[math.STEPS-1]
    return result[ids]


def fit(x, y, codes, recipe):
    # The v1 trainer internally subtracts constant speed. Recenter its targets so the
    # stored residuals now measure departures from IDM instead. No driver labels as inputs.
    base = neutral(x)
    model = forest.fit(x, y-base+math.straight_line(x), codes, **recipe)
    require(np.allclose(model["residual"], y-base, rtol=0., atol=1e-11), "Wrong residual reference")
    model["reference"] = np.array(FORMAT)
    return model


def predict(model, x):
    return _project(model, x, neutral(x))


def _project(model, x, base):
    """For paired evaluation reuse the already computed neutral branch exactly."""
    require(model["reference"].item() == FORMAT, "Expected the IDM correction checkpoint")
    z = forest.features(x)
    groups = model["nodes"][forest.leaves(model, z), 3:]
    q = np.empty((len(x), 3, len(math.STEPS), 3))
    p = np.empty((len(x), len(math.STEPS), 4))
    for i, group in enumerate(groups):
        q[i], p[i] = forest.distribution(model, group[:, 0], group[:, 1], x[i, -1, 1], base[i])
    q += base[:, None]
    q[..., :2] = np.maximum(q[..., :2], 0.)
    return q, p


def train(study):
    inputs = study.inputs()
    study.baseline()
    old = load_development(study.old_data, study.old_proof, "train")
    new = study.development("train")
    x, y, c = (np.concatenate(pair) for pair in zip(old, new, strict=True))
    out = study.run
    out.mkdir(parents=True, exist_ok=False)
    print("Fit expanded-data control", len(x), flush=True)
    control = out/"data_only.npz"
    forest.save(control, forest.fit(x, y, c, **RECIPE))
    print("Fit IDM corrections", len(x), flush=True)
    model = fit(x, y, c, RECIPE)
    path = out/"forest.npz"
    forest.save(path, model)
    probe = x[::257]
    before, after = predict(model, probe), predict(forest.load(path), probe)
    require(all(np.array_equal(a, b) for a, b in zip(before, after, strict=True)), "Checkpoint drift")
    require(inputs == study.inputs(), "Training inputs changed")
    record = dict(schema=FORMAT, fit_splits=["v1/train", "v2/train"], inputs=inputs,
                  counts=[len(old[0]), len(new[0])], recipe=RECIPE, model_sha256=sha(path),
                  validation_control_sha256=sha(control), **SCOPE)
    write(out/"training.json", record)
    return record


def models(study):
    record = read(study.run/"training.json")
    path, control = study.run/"forest.npz", study.run/"data_only.npz"
    require(record["schema"] == FORMAT and record["fit_splits"] == ["v1/train", "v2/train"]
            and all(record[k] is v for k, v in SCOPE.items()) and record["recipe"] == RECIPE
            and record["inputs"] == study.inputs() and record["model_sha256"] == sha(path)
            and record["validation_control_sha256"] == sha(control), "Changed model or data")
    return study.baseline(), forest.load(path)


def add_paths(p):
    for name in ("old_data", "old_proof", "old_run", "data", "proof", "run"):
        p.add_argument(name, type=Path)
    p.add_argument("--v1-freeze", default=V1_FREEZE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    result = train(Study(**vars(parser.parse_args())))
    print(result["counts"], result["model_sha256"])
