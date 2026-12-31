"""Train the first distributional actor forecast on the audited synthetic train fold only."""
import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np
from sklearn import __version__ as sklearn_version

from training import traffic_forest, traffic_math
from training.traffic_audit import load_development, read, require
from training.traffic_dataset import FEATURES, HORIZONS, sha
from training.traffic_scenarios import ROOT

FORMAT = 'b05_offline_forest_v1'
RECIPE = dict(trees=64, leaf=6, seed=20261231)
TRAIN_FILES = ('training/traffic_train.py', 'training/traffic_forest.py', 'training/traffic_math.py',
               'training/traffic_audit.py', 'behavior/response_hypotheses.py')


def pins(names):
    return {k: sha(ROOT/k) for k in names}


def write(path, data):
    with path.open('x') as f:
        json.dump(data, f, allow_nan=False, indent=2, sort_keys=True)
        f.write('\n')


def train(root, audit, out):
    hashes = pins(TRAIN_FILES)
    dataset = sha(root/'manifest.json')
    verification = sha(audit)
    x, y, codes = load_development(root, audit, 'train')
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    model = traffic_forest.fit(x, y, codes, **RECIPE)
    duration = time.monotonic()-start
    path = out/'forest.npz'
    traffic_forest.save(path, model)
    before = traffic_forest.predict(model, x[::257])
    after = traffic_forest.predict(traffic_forest.load(path), x[::257])
    require(all(np.array_equal(a, b) for a, b in zip(before, after, strict=True)), 'Checkpoint drift')
    require(hashes == pins(TRAIN_FILES) and dataset == sha(root/'manifest.json') and verification == sha(audit),
            'Training inputs changed')
    record = dict(schema=FORMAT, qualification_credit=False, command_authority=False, source='synthetic',
                  fit_split='train', model_sha256=sha(path), source_sha256=hashes, audit_sha256=verification,
                  dataset_sha256=dataset, recipe=RECIPE, features=FEATURES, horizons_s=HORIZONS,
                  samples=len(x), duration_s=duration, trees=len(model['roots']), nodes=len(model['nodes']),
                  python=platform.python_version(), numpy=np.__version__, sklearn=sklearn_version)
    write(out/'training.json', record)
    return record


def verified(root, audit, out):
    r = read(out/'training.json')
    require(r['schema'] == FORMAT and r['source'] == 'synthetic' and r['fit_split'] == 'train'
            and r['qualification_credit'] is False and r['command_authority'] is False
            and r['recipe'] == RECIPE and r['source_sha256'] == pins(TRAIN_FILES)
            and r['dataset_sha256'] == sha(root/'manifest.json') and r['audit_sha256'] == sha(audit)
            and r['model_sha256'] == sha(out/'forest.npz'), 'Training chain changed')
    return traffic_forest.load(out/'forest.npz')


def predictions(model, histories):
    values = traffic_math.comparisons(histories)
    values['learned'] = traffic_forest.predict(model, histories)
    return values


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path)
    p.add_argument('audit', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    record = train(args.dataset, args.audit, args.output)
    print(record['samples'], 'training histories,', record['trees'], 'trees,', record['nodes'], 'nodes')
