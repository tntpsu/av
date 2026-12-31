"""Paired holdout for the frozen first model, mathematical laws and second model."""
import argparse
from pathlib import Path

import numpy as np

from training import traffic_forest as forest, traffic_math, traffic_scores as scoring
from training.traffic_audit import read, require
from training.traffic_dataset import HORIZONS, sha
from training.traffic_evaluate import artifacts
from training.traffic_train import write
from training.traffic_v2_data import SCOPE
from training.traffic_v2_scenarios import FAMILIES
from training.traffic_v2_train import Study, _project, add_paths, models

SCHEMA = "adjacent_paired_v2"
MAIN = ("constant", "idm", "response", "v1", "v2")
PRIMARY = "Paired mean absolute distance errors at 1, 3 and 5 seconds by whole world"
VALIDATION_ONLY = "data_only"


def predict(study, pair, x, split):
    values = traffic_math.comparisons(x)
    values["v1"] = forest.predict(pair[0], x)
    values["v2"] = _project(pair[1], x, values["idm"][0][:, 1])
    if split == "validation":
        values[VALIDATION_ONLY] = forest.predict(forest.load(study.run/"data_only.npz"), x)
    return values


def comparison(values, key):
    # Reuse the original scoring and probability invariants for each learned method.
    return dict(constant=values["constant"], idm=values["idm"],
                response=values["response"], learned=values[key])


def calibrate(values, y):
    out = {}
    for key in ("v1", "v2", VALIDATION_ONLY):
        margins = scoring.padding(comparison(values, key), y)
        out[key] = margins.pop("learned")
        out.update(margins)
    return out


def score(split, x, y, codes, values, margins):
    names = FAMILIES[split]
    expected = set(MAIN) | ({VALIDATION_ONLY} if split == "validation" else set())
    require(set(values) == set(margins) == expected, "Wrong methods")
    for key in expected - {"constant", "idm", "response"}:
        scoring.validate(comparison(values, key), len(y))
    require(len(x) == len(y) == len(codes) and len(x) % (len(names)*scoring.PER_WORLD) == 0,
            "Expected balanced whole worlds")
    groups = dict(all=np.arange(len(x)))
    groups.update(zip(names, np.split(groups["all"], len(names)), strict=True))
    groups["fast_rear"] = np.flatnonzero((x[:, -1, 1] < 0) & (x[:, -1, 2]-x[:, -1, 0] > 3.))
    groups["braking"] = np.flatnonzero(y[:, 1, 1] < x[:, -1, 2]-2.)
    groups["signal_onset"] = np.flatnonzero((x[:, -1, 7] == 1.) & (x[:, :-1, 7].sum(1) == 0))
    scopes, worlds = {}, {}
    for name, idx in groups.items():
        worlds[name] = int(len(np.unique(idx//scoring.PER_WORLD)))
        scopes[name] = {key: scoring.summary(x[idx], y[idx], codes[idx], (q[idx], p[idx]), np.array(margins[key]))
                        for key, (q, p) in values.items()} if len(idx) else None
    paired = {key: scoring.paired_difference(values["v2"][0], q, y, len(names))
              for key, (q, _) in values.items() if key != "v2"}
    return dict(schema=SCHEMA, split=split, primary=PRIMARY, horizons_s=HORIZONS, worlds=worlds,
                scopes=scopes, v2_minus_reference=paired, **SCOPE)


def pins(study):
    return dict(inputs=study.inputs(), training_sha256=sha(study.run/"training.json"),
                evaluation_sha256=sha(Path(__file__)))


def freeze(study):
    before = pins(study)
    pair = models(study)
    x, y, codes = study.development("validation")
    folder = study.run/"validation"
    folder.mkdir()
    values = predict(study, pair, x, "validation")
    margins = calibrate(values, y)
    files = artifacts(folder, score("validation", x, y, codes, values, margins), values)
    require(before == pins(study), "Changed validation inputs")
    path = study.run/"freeze.json"
    write(path, dict(schema=SCHEMA, primary=PRIMARY, pins=before, validation_files=files,
                     methods=MAIN, pad_m={k: margins[k] for k in MAIN},
                     calibration="Same validation worlds for all methods, 90% marginal coverage",
                     selection="validation", final="test", **SCOPE))
    return sha(path)


def verify(study, expected):
    path = study.run/"freeze.json"
    require(sha(path) == expected, "Frozen digest required")
    receipt = read(path)
    require(receipt["schema"] == SCHEMA and receipt["pins"] == pins(study)
            and receipt["primary"] == PRIMARY and receipt["methods"] == list(MAIN)
            and receipt["selection"] == "validation" and receipt["final"] == "test"
            and all(receipt[k] is v for k, v in SCOPE.items())
            and receipt["validation_files"] == {k: sha(study.run/"validation"/k)
                                                 for k in ("metrics.json", "predictions.npz")},
            "Frozen protocol changed")
    return receipt


def challenge(study, expected):
    receipt = verify(study, expected)
    pair = models(study)
    folder = study.run/"test"
    folder.mkdir()  # Exclusive reservation precedes test access and survives an interruption.
    write(folder/"started.json", dict(freeze_sha256=expected, **SCOPE))
    test = study.data/"test"
    x = np.load(test/"history.npy", allow_pickle=False)
    values = predict(study, pair, x, "test")
    with np.load(test/"outcomes.npz", allow_pickle=False) as f:
        scores = score("test", x, f["motion"], f["separation"], values, receipt["pad_m"])
    files = artifacts(folder, scores, values)
    verify(study, expected)
    models(study)
    write(folder/"completed.json", dict(freeze_sha256=expected, files=files, **SCOPE))
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "challenge"))
    add_paths(parser)
    parser.add_argument("--freeze-sha256", default="")
    args = vars(parser.parse_args())
    action, expected = args.pop("action"), args.pop("freeze_sha256")
    study = Study(**args)
    if action == "freeze":
        print(freeze(study))
    else:
        result = challenge(study, expected)
        for method, row in result["scopes"]["all"].items():
            print(method, row["displacement_mae_m"])
