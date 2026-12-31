"""Compare on validation, freeze the analysis and evaluate a fixed synthetic test split."""
import argparse
from pathlib import Path
import platform

import numpy as np

from training.traffic_audit import check_manifest, load_development, read, require
from training.traffic_dataset import sha
from training.traffic_scores import padding, score
from training.traffic_train import pins, predictions, verified, write

SCHEMA = 'adjacent_motion_evaluation_v1'
EVALUATORS = ('training/traffic_evaluate.py', 'training/traffic_scores.py')
SCOPE = dict(qualification_credit=False, command_authority=False, synthetic=True)


def inputs(root, audit, out):
    return dict(dataset_sha256=sha(root/'manifest.json'), audit_sha256=sha(audit),
                training_sha256=sha(out/'training.json'), model_sha256=sha(out/'forest.npz'),
                evaluation_code=pins(EVALUATORS), python=platform.python_version(), numpy=np.__version__)


def artifacts(folder, scores, values):
    """Keep each model's predictions for paired review, without copying labels."""
    write(folder/'metrics.json', scores)
    arrays = {}
    for name, (q, p) in values.items():
        arrays[name+'_motion'] = q
        arrays[name+'_probability'] = p
    with (folder/'predictions.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    return {k: sha(folder/k) for k in ('metrics.json', 'predictions.npz')}


def freeze(root, audit, out):
    spec = inputs(root, audit, out)
    model = verified(root, audit, out)
    x, y, codes = load_development(root, audit, 'validation')
    folder = out/'validation'
    folder.mkdir(exist_ok=False)
    values = predictions(model, x)
    margins = padding(values, y)
    result = score('validation', x, y, codes, values, margins)
    files = artifacts(folder, result, values)
    require(spec == inputs(root, audit, out), 'Inputs changed during validation')
    path = out/'freeze.json'
    write(path, dict(schema=SCHEMA, inputs=spec, validation_files=files,
                     selection_split='validation', final_split='test', pad_m=margins,
                     primary='paired displacement MAE at 1, 3 and 5 seconds',
                     method='64-tree conditional empirical forest with present-gap projection',
                     comparator='observed-state conditional IDM median, along with fixed speed and neutral IDM',
                     **SCOPE))
    return sha(path)


def verify_freeze(root, audit, out, expected):
    path = out/'freeze.json'
    require(len(expected) == 64 and sha(path) == expected, 'Frozen digest required')
    frozen = read(path)
    require(frozen['schema'] == SCHEMA and frozen['inputs'] == inputs(root, audit, out)
            and frozen['selection_split'] == 'validation' and frozen['final_split'] == 'test'
            and all(frozen[k] is v for k, v in SCOPE.items())
            and frozen['validation_files'] == {k: sha(out/'validation'/k)
                                                for k in ('metrics.json', 'predictions.npz')},
            'Frozen training or analysis changed')
    return frozen


def challenge(root, audit, out, expected):
    """Only the frozen evaluator reads test labels. The training loader still rejects them."""
    frozen = verify_freeze(root, audit, out, expected)
    model = verified(root, audit, out)
    plan, manifest = check_manifest(root)
    require(plan['synthetic'] is True and plan['training_only'] is True
            and read(audit)['replayed_all_with_scalar_reference'] is True, 'Expected verified synthetic data')
    folder = out/'test'
    # Reserve the one evaluation before loading any test array. Preserve interruptions.
    folder.mkdir(exist_ok=False)
    write(folder/'started.json', dict(freeze_sha256=expected, **SCOPE))
    x = np.load(root/'test/history.npy', allow_pickle=False)
    require(len(x) == manifest['splits']['test']['examples'], 'Incomplete challenge inputs')
    values = predictions(model, x)
    with np.load(root/'test/outcomes.npz', allow_pickle=False) as f:
        scores = score('test', x, f['motion'], f['separation'], values, frozen['pad_m'])
    files = artifacts(folder, scores, values)
    verify_freeze(root, audit, out, expected)
    require(check_manifest(root) == (plan, manifest), 'Dataset changed during evaluation')
    write(folder/'completed.json', dict(freeze_sha256=expected, files=files, **SCOPE))
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'challenge'))
    parser.add_argument('dataset', type=Path)
    parser.add_argument('audit', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('--freeze-sha256', default='')
    args = parser.parse_args()
    if args.action == 'freeze':
        print(freeze(args.dataset, args.audit, args.run))
    else:
        result = challenge(args.dataset, args.audit, args.run, args.freeze_sha256)
        for method, row in result['scopes']['all'].items():
            print(method, row['displacement_mae_m'])
