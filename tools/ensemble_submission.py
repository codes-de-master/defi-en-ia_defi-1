"""Compare six ensembles on common validation, then export a challenge CSV.

No leaderboard or test labels are used for selection. Run from the project root:
python tools/ensemble_submission.py --output results/ensemble-20261127 --device mps
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CLASSES = ['fire', 'no_fire', 'start_fire']
STUDY = ROOT / 'results/experiments-20261115'
WEIGHTS = ROOT / 'runs/modeles-colab-20261115'
CANDIDATES = [
    ['convnextv2_tiny-A', 'vit_b_16-A'],
    ['convnextv2_tiny-A', 'vit_b_16-A', 'vgg16-A'],
    ['convnextv2_tiny-A', 'vit_b_16-A', 'resnet18-A'],
    ['convnextv2_tiny-A', 'convnextv2_tiny-lr-high', 'vit_b_16-A'],
    ['convnextv2_tiny-A', 'convnextv2_tiny-lr-high', 'convnextv2_tiny-finetune', 'vit_b_16-A'],
    ['convnextv2_tiny-A', 'vit_b_16-A', 'resnet18-B', 'resnet18-C'],
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def read_predictions(path):
    with Path(path).open() as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r['path'])
    keys = [r['path'] for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate validation paths')
    y = np.array([CLASSES.index(r['true']) for r in rows])
    p = np.array([[float(r['p_' + c]) for c in CLASSES] for r in rows])
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError('Invalid probabilities')
    return keys, y, p


def aligned_predictions(paths):
    datasets = [read_predictions(p) for p in paths]
    keys, y, _ = datasets[0]
    if any(k != keys or not np.array_equal(t, y) for k, t, _ in datasets):
        raise ValueError('Validation images or labels differ between models')
    return keys, y, [p for _, _, p in datasets]


def metrics(y, probabilities):
    pred = probabilities.argmax(1)
    confusion = np.zeros((3, 3), dtype=int)
    np.add.at(confusion, (y, pred), 1)
    per_class = {}
    for i, c in enumerate(CLASSES):
        tp = confusion[i, i]
        precision = float(tp / confusion[:, i].sum()) if confusion[:, i].sum() else 0.
        recall = float(tp / confusion[i].sum()) if confusion[i].sum() else 0.
        per_class[c] = dict(precision=precision, recall=recall,
                            f1=2 * precision * recall / (precision + recall) if precision + recall else 0.)
    return dict(accuracy=float(np.mean(y == pred)),
                macro_f1=float(np.mean([m['f1'] for m in per_class.values()])),
                loss=float(-np.log(probabilities[np.arange(len(y)), y].clip(1e-12)).mean()),
                confusion=confusion.tolist(), per_class=per_class)


def select(output):
    names = sorted({n for candidate in CANDIDATES for n in candidate})
    locations = {}
    for n in names:
        matches = list(STUDY.glob(f'*/{n}/validation/predictions.csv'))
        if len(matches) != 1:
            raise ValueError(f'Ambiguous model: {n}')
        locations[n] = matches[0]
    keys, y, arrays = aligned_predictions([locations[n] for n in names])
    if len(keys) != 300 or np.bincount(y).tolist() != [100, 100, 100]:
        raise ValueError('Expected common balanced validation')
    probabilities = dict(zip(names, arrays))
    candidates = [dict(members=members, weights=[1 / len(members)] * len(members),
                       validation=metrics(y, np.mean([probabilities[n] for n in members], axis=0)))
                  for members in CANDIDATES]
    candidates.sort(key=lambda c: (-c['validation']['macro_f1'], c['validation']['loss']))
    chosen = candidates[0]
    chosen['model_paths'] = [str(WEIGHTS / locations[n].relative_to(STUDY).parent.parent / 'model.pth') for n in chosen['members']]
    chosen['model_sha256'] = [sha(p) for p in chosen['model_paths']]
    chosen['validation_id'] = json.loads((STUDY / 'protocol.json').read_text())['validation_id']
    chosen['selection_rule'] = 'Six equal-probability ensembles; common validation macro-F1, then cross-entropy. Selection before challenge inference and upload.'
    chosen['selection_after_initial_kaggle_score'] = True
    chosen['limitations'] = 'Adaptive follow-up after first public score; repeated use of 300-image validation, single seed, no independent new holdout. No claim of unbiased performance.'
    # Store only the comparison fields, without referencing the chosen dict itself.
    chosen['candidates'] = [dict(members=c['members'], weights=c['weights'], validation=c['validation']) for c in candidates]
    chosen['validation_sources'] = {n: dict(path=str(p.relative_to(ROOT)), sha256=sha(p)) for n, p in locations.items()}
    write_json(output / 'selection.json', chosen)
    p = np.mean([probabilities[n] for n in chosen['members']], axis=0)
    write_csv(output / 'validation-predictions.csv', keys, p, y)
    return chosen, keys, y, probabilities, locations


def write_csv(path, ids, probabilities, y=None):
    columns = ['path', 'true', 'predicted'] if y is not None else ['id', 'label']
    columns += ['p_' + c for c in CLASSES]
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for i, (key, p) in enumerate(zip(ids, probabilities)):
            row = dict(path=key, true=CLASSES[y[i]], predicted=CLASSES[p.argmax()]) if y is not None else dict(id=key, label=CLASSES[p.argmax()])
            row.update({'p_' + c: float(v) for c, v in zip(CLASSES, p)})
            writer.writerow(row)


def infer(chosen, keys, references, locations, output, device):
    import gc
    import time
    import torch
    from firelab.data import load_manifest, row_path, EXTENSIONS
    from firelab.learning import load_artifact, preprocessing, open_rgb, sync
    images = sorted(p for p in (ROOT / 'data/raw/kaggle/test').rglob('*') if p.suffix.lower() in EXTENSIONS)
    ids = [p.stem for p in images]
    if len(images) != 400 or len(set(ids)) != 400:
        raise ValueError('Expected 400 unique challenge IDs')
    total = np.zeros((400, 3), dtype=np.float64)
    checks = []
    for n, artifact_path, expected_sha, weight in zip(chosen['members'], chosen['model_paths'], chosen['model_sha256'], chosen['weights']):
        if sha(artifact_path) != expected_sha:
            raise ValueError('Model changed after selection')
        model, artifact = load_artifact(artifact_path, device)
        actual_device = next(model.parameters()).device
        base = n.rsplit('-', 1)[-1]
        if base not in ['A', 'B', 'C', 'D']:
            base = 'A'
        manifest = load_manifest(STUDY / f'manifests/manifest-{base}.json')
        if artifact['manifest_id'] != manifest['id']:
            raise ValueError('Artifact trained with another manifest')
        val_rows = sorted([r for r in manifest['rows'] if r['split'] == 'val'], key=lambda r: r['path'])
        if [r['path'] for r in val_rows] != keys:
            raise ValueError('Local validation does not match probability cache')
        transform = preprocessing(artifact['preprocessing'])
        def forward(paths):
            result = []
            with torch.inference_mode():
                for start in range(0, len(paths), 16):
                    x = torch.stack([transform(open_rgb(p)) for p in paths[start:start + 16]]).to(actual_device)
                    result.append(model(x).softmax(1).cpu().numpy())
            return np.concatenate(result)
        start = time.perf_counter()
        val = forward([row_path(manifest, r) for r in val_rows])
        delta = float(np.max(np.abs(val - references[n])))
        identical = int((val.argmax(1) == references[n].argmax(1)).sum())
        if delta > 1e-3 or identical != 300:
            raise ValueError(f'Reload mismatch: {n}: {delta=}, {identical=}')
        probabilities = forward(images)
        if not np.isfinite(probabilities).all():
            raise ValueError('Nonfinite inference')
        total += weight * probabilities
        write_csv(output / f'{n}-challenge-probabilities.csv', ids, probabilities)
        sync(actual_device)
        checks.append(dict(member=n, validation_max_absolute_error=delta,
                           validation_decisions_identical=identical, seconds=time.perf_counter()-start,
                           device=str(actual_device)))
        print(json.dumps(checks[-1]), flush=True)
        del model, artifact
        gc.collect()
        if actual_device.type == 'mps':
            torch.mps.empty_cache()
    write_csv(output / 'challenge-probabilities.csv', ids, total)
    with (output / 'submission.csv').open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['id', 'label'])
        writer.writerows((key, CLASSES[p.argmax()]) for key, p in zip(ids, total))
    write_json(output / 'inference-verification.json', dict(members=checks, rows=400,
               sha256=sha(output / 'submission.csv'), classes=CLASSES,
               challenge_image_hashes={str(p.relative_to(ROOT)):sha(p) for p in images}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--select-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'submission.csv').exists():
        raise FileExistsError('Existing submission; use a new output directory')
    chosen, keys, _, references, locations = select(args.output)
    print(json.dumps({k:chosen[k] for k in ['members','validation','selection_rule']}), flush=True)
    if not args.select_only:
        infer(chosen, keys, references, locations, args.output, args.device)


if __name__ == '__main__':
    main()
